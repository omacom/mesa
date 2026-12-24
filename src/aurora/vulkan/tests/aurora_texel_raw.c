// SPDX-License-Identifier: MIT
/* aurora-texel-raw: storage texel buffers that G17P reads and writes as memory.
 *
 * On G17P a texel buffer view of an unsigned integer format longer than
 * 2^28 - 16384 texels has an AGX_G17P_BUFFER_TEXTURE_RAW_LONG_* kind and is
 * loaded and stored as plain memory at its address by libagx_buffer_raw_load()
 * and libagx_buffer_raw_store(). Every view here has VIEW_TEXELS texels, within
 * maxTexelBufferElements (2^28 - 15): descriptor-buffer storage views into one
 * sparse-residency buffer, of which only the pages the test touches are bound.
 * For each of the ten formats this checks, against the bytes in memory, every
 * texel a view loads (missing channels read 0, 0, 1), the bytes a store writes
 * (saturated to the channel width, as a PBE store), and that a store writes no
 * byte outside its texel. Once with a uniform view index and once with a
 * different view in each thread (aurora_texel_raw.comp).
 *
 * It prints the metadata kind of each storage view, which must be the format's
 * raw kind for the memory path to be the one tested.
 *
 * usage: aurora-texel-raw
 */
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "aurora/lib/agx_abi.h"
#include "aurora_texel_raw_shaders.h"

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#define FORMATS      10u
#define TEXELS       64u
#define REGION       4096u /* bytes per view in the src, dst and dst2 buffers */
#define SENTINEL     0xa5u
#define VIEW_TEXELS  ((1u << 28) - 16)

static void
die(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   fputs("FATAL ", stdout);
   vprintf(fmt, ap);
   fputc('\n', stdout);
   va_end(ap);
   exit(2);
}

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS)                                                    \
         die("%s:%d %s = %d", __FILE__, __LINE__, #call, (int)r_);             \
   } while (0)

static const struct {
   VkFormat format;
   const char *name;
   uint32_t kind;
   unsigned chan_bytes, count; /* count 0: 10/10/10/2 bits in one word */
} formats[FORMATS] = {
   {VK_FORMAT_R8_UINT, "R8", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8, 1, 1},
   {VK_FORMAT_R8G8_UINT, "RG8", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG8, 1, 2},
   {VK_FORMAT_R8G8B8A8_UINT, "RGBA8", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA8, 1,
    4},
   {VK_FORMAT_R16_UINT, "R16", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R16, 2, 1},
   {VK_FORMAT_R16G16_UINT, "RG16", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG16, 2, 2},
   {VK_FORMAT_R16G16B16A16_UINT, "RGBA16",
    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA16, 2, 4},
   {VK_FORMAT_R32_UINT, "R32", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 4, 1},
   {VK_FORMAT_R32G32_UINT, "RG32", AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 4, 2},
   {VK_FORMAT_R32G32B32A32_UINT, "RGBA32",
    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4, 4},
   {VK_FORMAT_A2B10G10R10_UINT_PACK32, "RGB10A2",
    AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGB10A2, 4, 0},
};

static unsigned
texel_bytes(unsigned f)
{
   return formats[f].count ? formats[f].chan_bytes * formats[f].count : 4;
}

/* The texel at p as a load returns it */
static void
decode(unsigned f, const uint8_t *p, uint32_t v[4])
{
   v[0] = 0, v[1] = 0, v[2] = 0, v[3] = 1;
   if (!formats[f].count) {
      uint32_t w;
      memcpy(&w, p, 4);
      v[0] = w & 0x3ff, v[1] = (w >> 10) & 0x3ff, v[2] = (w >> 20) & 0x3ff;
      v[3] = w >> 30;
      return;
   }
   for (unsigned c = 0; c < formats[f].count; ++c) {
      v[c] = 0;
      memcpy(&v[c], p + c * formats[f].chan_bytes, formats[f].chan_bytes);
   }
}

/* The bytes a store of v writes */
static void
encode(unsigned f, const uint32_t v[4], uint8_t *p)
{
   if (!formats[f].count) {
      const uint32_t m[4] = {0x3ff, 0x3ff, 0x3ff, 0x3};
      uint32_t s[4];
      for (unsigned c = 0; c < 4; ++c)
         s[c] = v[c] < m[c] ? v[c] : m[c];
      const uint32_t w = s[0] | (s[1] << 10) | (s[2] << 20) | (s[3] << 30);
      memcpy(p, &w, 4);
      return;
   }
   const unsigned bytes = formats[f].chan_bytes;
   const uint32_t max = bytes == 4 ? UINT32_MAX : (1u << (8 * bytes)) - 1;
   for (unsigned c = 0; c < formats[f].count; ++c) {
      const uint32_t s = v[c] < max ? v[c] : max;
      memcpy(p + c * bytes, &s, bytes);
   }
}

/* A host-visible, coherent memory type out of `bits` */
static uint32_t
host_memory_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits)
{
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < mp->memoryTypeCount; ++i)
      if ((bits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & want) == want)
         return i;
   die("no host-visible memory");
   return 0;
}

static VkDeviceMemory
bind_memory(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
            VkBuffer buf, void **map)
{
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   const VkMemoryAllocateFlagsInfo fi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fi,
      .allocationSize = mr.size,
      .memoryTypeIndex = host_memory_type(mp, mr.memoryTypeBits)};
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, map));
   return mem;
}

static VkBuffer
make_buffer(VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage)
{
   const VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &bi, NULL, &buf));
   return buf;
}

static VkDeviceAddress
address_of(VkDevice dev, VkBuffer buf)
{
   const VkBufferDeviceAddressInfo i = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buf};
   return vkGetBufferDeviceAddress(dev, &i);
}

int
main(void)
{
   const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                  .apiVersion = VK_API_VERSION_1_3};
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app};
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   VkResult er = vkEnumeratePhysicalDevices(inst, &n, &pdev);
   if ((er != VK_SUCCESS && er != VK_INCOMPLETE) || n == 0)
      die("no Vulkan device");

   VkPhysicalDeviceDescriptorBufferPropertiesEXT dbp = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &dbp};
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("device %s, driver 0x%x\n", props.properties.deviceName,
          props.properties.driverVersion);

   uint32_t nq = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, NULL);
   VkQueueFamilyProperties qf[16];
   if (nq > ARRAY_LEN(qf))
      nq = ARRAY_LEN(qf);
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, qf);
   uint32_t qfam = UINT32_MAX;
   for (uint32_t i = 0; i < nq && qfam == UINT32_MAX; ++i)
      if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
          (qf[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT))
         qfam = i;
   if (qfam == UINT32_MAX)
      die("no compute queue with sparse binding");
   if (props.properties.limits.maxTexelBufferElements < VIEW_TEXELS)
      die("maxTexelBufferElements %u < %u",
          props.properties.limits.maxTexelBufferElements, VIEW_TEXELS);

   VkPhysicalDeviceDescriptorBufferFeaturesEXT dbf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE};
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &dbf,
      .bufferDeviceAddress = VK_TRUE,
      .shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE};
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
      .features = {.shaderStorageImageReadWithoutFormat = VK_TRUE,
                   .shaderStorageImageWriteWithoutFormat = VK_TRUE,
                   .sparseBinding = VK_TRUE,
                   .sparseResidencyBuffer = VK_TRUE}};
   static const char *const exts[] = {VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qfam,
      .queueCount = 1,
      .pQueuePriorities = &prio};
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_LEN(exts),
      .ppEnabledExtensionNames = exts};
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qfam, 0, &queue);

#define PROC(name) PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
   PROC(vkGetDescriptorSetLayoutSizeEXT);
   PROC(vkGetDescriptorSetLayoutBindingOffsetEXT);
   PROC(vkGetDescriptorEXT);
   PROC(vkCmdBindDescriptorBuffersEXT);
   PROC(vkCmdSetDescriptorBufferOffsetsEXT);
#undef PROC
   if (!vkGetDescriptorEXT || !vkCmdBindDescriptorBuffersEXT)
      die("no VK_EXT_descriptor_buffer entry points");

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);

   /* Regions 0-2 of the sparse buffer: src, the texels loaded; dst/dst2, the
    * stores of the uniform and the divergent pass, over sentinel bytes. Each
    * view runs VIEW_TEXELS texels from its region into unbound pages. out:
    * what each thread loaded. */
   const VkDeviceSize region_size = (VkDeviceSize)FORMATS * REGION;
   const VkDeviceSize out_size = 2ull * FORMATS * TEXELS * 16;
   const VkDeviceSize sparse_size = 3 * region_size + VIEW_TEXELS * 16ull;
   if (sparse_size > props.properties.limits.sparseAddressSpaceSize)
      die("sparse address space too small");
   const VkBufferCreateInfo sbi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
               VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
      .size = sparse_size,
      .usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
   VkBuffer sparse;
   CHECK(vkCreateBuffer(dev, &sbi, NULL, &sparse));
   VkMemoryRequirements smr;
   vkGetBufferMemoryRequirements(dev, sparse, &smr);
   const VkDeviceSize bound =
      (3 * region_size + smr.alignment - 1) / smr.alignment * smr.alignment;
   const VkMemoryAllocateInfo sai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bound,
      .memoryTypeIndex = host_memory_type(&mp, smr.memoryTypeBits)};
   VkDeviceMemory smem;
   CHECK(vkAllocateMemory(dev, &sai, NULL, &smem));
   const VkSparseMemoryBind bind = {.resourceOffset = 0,
                                    .size = bound,
                                    .memory = smem};
   const VkSparseBufferMemoryBindInfo bbi = {.buffer = sparse,
                                             .bindCount = 1,
                                             .pBinds = &bind};
   const VkBindSparseInfo bsi = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
                                 .bufferBindCount = 1,
                                 .pBufferBinds = &bbi};
   CHECK(vkQueueBindSparse(queue, 1, &bsi, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   uint8_t *smap;
   CHECK(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, (void **)&smap));
   const VkDeviceAddress sparse_addr = address_of(dev, sparse);

   uint8_t *maps[4];
   for (unsigned b = 0; b < 3; ++b)
      maps[b] = smap + b * region_size;
   VkBuffer out =
      make_buffer(dev, out_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkDeviceMemory out_mem = bind_memory(dev, &mp, out, (void **)&maps[3]);
   for (unsigned j = 0; j < region_size; ++j)
      maps[0][j] = (uint8_t)(j * 37u + (j >> 9) * 11u + 5u);
   memset(maps[1], SENTINEL, region_size);
   memset(maps[2], SENTINEL, region_size);
   memset(maps[3], 0xee, out_size);

   VkDescriptorSetLayoutBinding bindings[4];
   for (unsigned b = 0; b < 4; ++b) {
      bindings[b] = (VkDescriptorSetLayoutBinding){
         .binding = b,
         .descriptorType = b == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                  : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
         .descriptorCount = b == 3 ? 1 : FORMATS,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
   }
   const VkDescriptorSetLayoutCreateInfo dsli = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
      .bindingCount = 4,
      .pBindings = bindings};
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dsli, NULL, &dsl));
   VkDeviceSize set_size;
   vkGetDescriptorSetLayoutSizeEXT(dev, dsl, &set_size);

   VkBuffer dbuf = make_buffer(
      dev, set_size, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT);
   uint8_t *dmap;
   VkDeviceMemory dmem = bind_memory(dev, &mp, dbuf, (void **)&dmap);
   const size_t tsize = dbp.storageTexelBufferDescriptorSize;
   unsigned wrong_kind = 0;
   for (unsigned b = 0; b < 3; ++b) {
      VkDeviceSize offset;
      vkGetDescriptorSetLayoutBindingOffsetEXT(dev, dsl, b, &offset);
      for (unsigned f = 0; f < FORMATS; ++f) {
         const VkDescriptorAddressInfoEXT ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            .address = sparse_addr + b * region_size + f * REGION,
            .range = (VkDeviceSize)VIEW_TEXELS * texel_bytes(f),
            .format = formats[f].format};
         const VkDescriptorGetInfoEXT gi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            .data.pStorageTexelBuffer = &ai};
         uint8_t *desc = dmap + offset + f * tsize;
         vkGetDescriptorEXT(dev, &gi, tsize, desc);
         if (b == 0) {
            uint32_t kind = 0;
            if (tsize >= AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET + 4)
               memcpy(&kind, desc + AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET, 4);
            printf("%-8s view kind %u (raw %u)\n", formats[f].name, kind,
                   formats[f].kind);
            wrong_kind += kind != formats[f].kind;
         }
      }
   }
   {
      VkDeviceSize offset;
      vkGetDescriptorSetLayoutBindingOffsetEXT(dev, dsl, 3, &offset);
      const VkDescriptorAddressInfoEXT ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = address_of(dev, out),
         .range = out_size};
      const VkDescriptorGetInfoEXT gi = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .data.pStorageBuffer = &ai};
      vkGetDescriptorEXT(dev, &gi, dbp.storageBufferDescriptorSize,
                         dmap + offset);
   }

   const VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                    .offset = 0,
                                    .size = 8};
   const VkPipelineLayoutCreateInfo pli = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &layout));
   VkShaderModule sm;
   const VkShaderModuleCreateInfo smi = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(texel_raw),
      .pCode = texel_raw};
   CHECK(vkCreateShaderModule(dev, &smi, NULL, &sm));
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main"},
      .layout = layout};
   VkPipeline pipe;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

   const VkCommandPoolCreateInfo cpi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = qfam};
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &cpi, NULL, &pool));
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1};
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
   const VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
   CHECK(vkBeginCommandBuffer(cb, &cbbi));
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   const VkDescriptorBufferBindingInfoEXT dbbi = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = address_of(dev, dbuf),
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
   vkCmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
   const uint32_t index = 0;
   const VkDeviceSize zero = 0;
   vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      layout, 0, 1, &index, &zero);
   for (uint32_t f = 0; f < FORMATS; ++f) {
      const uint32_t push[2] = {f, 0};
      vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), push);
      vkCmdDispatch(cb, 1, 1, 1);
   }
   const uint32_t push[2] = {0, 1};
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                      push);
   vkCmdDispatch(cb, FORMATS, 1, 1);
   const VkMemoryBarrier host = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0,
                        NULL);
   CHECK(vkEndCommandBuffer(cb));
   const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(dev, &fci, NULL, &fence));
   const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1,
                            .pCommandBuffers = &cb};
   CHECK(vkQueueSubmit(queue, 1, &si, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10ull * 1000 * 1000 * 1000));

   unsigned load_fails = 0, store_fails = 0;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const uint8_t *dst = maps[1 + pass];
      for (unsigned f = 0; f < FORMATS; ++f) {
         const unsigned tb = texel_bytes(f);
         for (unsigned i = 0; i < TEXELS; ++i) {
            const uint8_t *s = maps[0] + f * REGION + i * tb;
            uint32_t want[4], got[4];
            decode(f, s, want);
            memcpy(got, maps[3] + ((pass * FORMATS + f) * TEXELS + i) * 16, 16);
            if (memcmp(want, got, 16)) {
               if (load_fails++ < 20)
                  printf("LOAD %s %-8s texel %2u: %08x %08x %08x %08x, want "
                         "%08x %08x %08x %08x\n",
                         pass ? "divergent" : "uniform", formats[f].name, i,
                         got[0], got[1], got[2], got[3], want[0], want[1],
                         want[2], want[3]);
            }

            uint8_t expect[16];
            memset(expect, SENTINEL, tb);
            if (!(i & 1)) {
               uint32_t v[4];
               for (unsigned c = 0; c < 4; ++c)
                  v[c] = want[c] | ((i & 2) ? 0xffff0000u : 0);
               encode(f, v, expect);
            }
            const uint8_t *d = dst + f * REGION + i * tb;
            if (memcmp(expect, d, tb) && store_fails++ < 20)
               printf("STORE %s %-8s texel %2u: bytes differ (first %02x, want "
                      "%02x)\n",
                      pass ? "divergent" : "uniform", formats[f].name, i, d[0],
                      expect[0]);
         }
         /* Nothing past the stored texels */
         for (unsigned j = TEXELS * tb; j < REGION; ++j) {
            if (dst[f * REGION + j] != SENTINEL) {
               if (store_fails++ < 20)
                  printf("STORE %s %-8s wrote byte %u past the stored texels\n",
                         pass ? "divergent" : "uniform", formats[f].name, j);
               break;
            }
         }
      }
   }

   printf("views not raw %u, load mismatches %u, store mismatches %u\n",
          wrong_kind, load_fails, store_fails);
   const bool ok = !wrong_kind && !load_fails && !store_fails;
   printf("%s\n", ok ? "PASS" : "FAIL");

   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyShaderModule(dev, sm, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyBuffer(dev, dbuf, NULL);
   vkFreeMemory(dev, dmem, NULL);
   vkDestroyBuffer(dev, out, NULL);
   vkFreeMemory(dev, out_mem, NULL);
   vkDestroyBuffer(dev, sparse, NULL);
   vkFreeMemory(dev, smem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return ok ? 0 : 1;
}
