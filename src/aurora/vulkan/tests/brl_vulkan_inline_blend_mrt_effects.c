/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The merged (inline-blend) program of a fragment shader that writes memory
 * inside control flow, then writes depth and two blended colour targets: the
 * shape of a vkd3d-proton pixel shader with UAV writes and SV_Depth into two
 * render targets. A split program runs the main part (memory writes, depth)
 * before the linked epilog's colour transaction; the merged program must
 * produce exactly what the split one does.
 *
 * The pipeline leaves the sample count dynamic, so its first draw links the
 * split program and the merged one is compiled in the background
 * (brl-vulkan-inline-blend-async). With the disk cache off, the test:
 * 1. draws once with the split program;
 * 2. waits for the merged program, which AURORA_MESA_DEBUG=perf must report
 *    as compiled and not refused; on a device that builds no merged program
 *    for the shader, steps 3 and 4 still run and the test then skips;
 * 3. draws again with the merged program;
 * 4. compares both colour targets, depth, the storage image and the atomic
 *    counter of the two draws with each other and with a CPU reference.
 *
 * With "discard", the fragment shader instead demotes twice after its loop and
 * writes neither depth nor memory, the shape of an alpha-tested vkd3d-proton
 * pixel shader: both kills and the final coverage update precede the merged
 * program's colour transaction. Demoted pixels keep the clear values.
 *
 * Usage: brl-vulkan-inline-blend-mrt-effects [discard]
 * Exit status 0 = pass, 77 = skip.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_inline_blend_mrt_effects_shaders.h"
#include "vulkan_compile_count.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s: %d\n", #call, r);                                   \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#define W 64
#define H 64
#define ITERATIONS 3

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static PFN_vkCmdSetRasterizationSamplesEXT set_samples;
static const VkFormat colour_format = VK_FORMAT_R8G8B8A8_UNORM;
static const VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
static const float clear[2][4] = {{0.25f, 0.5f, 0.75f, 1.0f},
                                  {0.75f, 0.25f, 0.5f, 1.0f}};

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(pdev, &m);
  for (uint32_t i = 0; i < m.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags & want) == want)
      return i;
  fprintf(stderr, "no memory type\n");
  exit(2);
}

static VkShaderModule module(const uint32_t *code, size_t size) {
  VkShaderModule m;
  CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
      .pCode = code}, NULL, &m));
  return m;
}

struct image {
  VkImage image;
  VkImageView view;
  VkDeviceMemory memory;
};

static struct image image(VkFormat format, VkImageUsageFlags usage,
                          VkImageAspectFlags aspect) {
  struct image i;
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = format, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage}, NULL, &i.image));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, i.image, &mr);
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits, 0)}, NULL, &i.memory));
  CHECK(vkBindImageMemory(dev, i.image, i.memory, 0));
  CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1}}, NULL, &i.view));
  return i;
}

static void destroy_image(struct image *i) {
  vkDestroyImageView(dev, i->view, NULL);
  vkDestroyImage(dev, i->image, NULL);
  vkFreeMemory(dev, i->memory, NULL);
}

struct buffer {
  VkBuffer buffer;
  VkDeviceMemory memory;
  void *map;
};

static struct buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
  struct buffer b;
  CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
      .usage = usage}, NULL, &b.buffer));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.buffer, &mr);
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
      NULL, &b.memory));
  CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
  CHECK(vkMapMemory(dev, b.memory, 0, size, 0, &b.map));
  return b;
}

static void destroy_buffer(struct buffer *b) {
  vkDestroyBuffer(dev, b->buffer, NULL);
  vkFreeMemory(dev, b->memory, NULL);
}

/* What one draw leaves behind, read back to the host. */
struct result {
  struct buffer colour[2], depth, marks;
};

static struct image colour[2], depth, marks;
static struct buffer counter;
static VkPipelineLayout layout;
static VkDescriptorSet set;

static void barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                    VkImageLayout from, VkImageLayout to,
                    VkAccessFlags src, VkAccessFlags dst) {
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1,
                       &(VkImageMemoryBarrier){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = src, .dstAccessMask = dst,
      .oldLayout = from, .newLayout = to, .image = img,
      .subresourceRange = {aspect, 0, 1, 0, 1}});
}

/* Clears everything, records one draw and reads everything back. Returns the
 * shaders compiled by the draw; counts on into background after it. */
static unsigned draw(VkCommandPool pool, VkPipeline p, struct result *out,
                     struct compile_count *background) {
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1}, &cmd));
  CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));

  const VkAccessFlags rw = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  for (unsigned i = 0; i < 2; i++)
    barrier(cmd, colour[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            0, rw);
  barrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, 0, rw);
  barrier(cmd, marks.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_GENERAL, 0, rw);
  vkCmdClearColorImage(cmd, marks.image, VK_IMAGE_LAYOUT_GENERAL,
                       &(VkClearColorValue){.uint32 = {0}}, 1,
                       &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
  vkCmdFillBuffer(cmd, counter.buffer, 0, VK_WHOLE_SIZE, 0);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1,
                       &(VkMemoryBarrier){VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, rw},
                       0, NULL, 0, NULL);

  VkRenderingAttachmentInfo colour_att[2];
  for (unsigned i = 0; i < 2; i++)
    colour_att[i] = (VkRenderingAttachmentInfo){
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = colour[i].view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue.color.float32 = {clear[i][0], clear[i][1], clear[i][2],
                                     clear[i][3]}};
  vkCmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}}, .layerCount = 1,
      .colorAttachmentCount = 2, .pColorAttachments = colour_att,
      .pDepthAttachment = &(VkRenderingAttachmentInfo){
          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView = depth.view,
          .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
          .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .clearValue.depthStencil = {1.0f, 0}}});
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                          &set, 0, NULL);
  const uint32_t iterations = ITERATIONS;
  vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                     sizeof(iterations), &iterations);
  vkCmdSetViewport(cmd, 0, 1, &(VkViewport){0, 0, W, H, 0, 1});
  vkCmdSetScissor(cmd, 0, 1, &(VkRect2D){{0, 0}, {W, H}});
  set_samples(cmd, VK_SAMPLE_COUNT_1_BIT);
  struct compile_count count;
  compile_count_begin(&count);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  const unsigned n = compile_count_end(&count);
  if (background)
    compile_count_begin(background);
  vkCmdEndRendering(cmd);

  for (unsigned i = 0; i < 2; i++)
    barrier(cmd, colour[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rw, VK_ACCESS_TRANSFER_READ_BIT);
  barrier(cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rw, VK_ACCESS_TRANSFER_READ_BIT);
  barrier(cmd, marks.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rw, VK_ACCESS_TRANSFER_READ_BIT);
  const VkBufferImageCopy colour_copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1}};
  for (unsigned i = 0; i < 2; i++)
    vkCmdCopyImageToBuffer(cmd, colour[i].image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           out->colour[i].buffer, 1, &colour_copy);
  vkCmdCopyImageToBuffer(cmd, depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         out->depth.buffer, 1, &(VkBufferImageCopy){
      .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1}});
  vkCmdCopyImageToBuffer(cmd, marks.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         out->marks.buffer, 1, &colour_copy);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                       &(VkMemoryBarrier){VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                                          rw, VK_ACCESS_HOST_READ_BIT},
                       0, NULL, 0, NULL);
  CHECK(vkEndCommandBuffer(cmd));
  CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
  CHECK(vkQueueWaitIdle(queue));
  vkFreeCommandBuffers(dev, pool, 1, &cmd);
  return n;
}

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint8_t unorm8(float x) {
  x = x < 0 ? 0 : x > 1 ? 1 : x;
  return (uint8_t)lrintf(x * 255.0f);
}

static unsigned absdiff(unsigned a, unsigned b) { return a > b ? a - b : b - a; }

int main(int argc, char **argv) {
  const bool discard = argc > 1 && !strcmp(argv[1], "discard");
  /* Every run must compile: a cached program would skip what is tested. */
  setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
  /* Reports each inline-blend program as compiled or refused. */
  setenv("AURORA_MESA_DEBUG", "perf", 1);
  compile_count_enable();

  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
          .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
          .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
  uint32_t n = 1;
  vkEnumeratePhysicalDevices(inst, &n, &pdev);
  if (n == 0) {
    fprintf(stderr, "no Vulkan device\n");
    return 2;
  }
  VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
  VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &eds3};
  VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &vk13};
  vkGetPhysicalDeviceFeatures2(pdev, &features);
  if (!eds3.extendedDynamicState3RasterizationSamples ||
      !features.features.fragmentStoresAndAtomics ||
      (discard && !vk13.shaderDemoteToHelperInvocation)) {
    printf("SKIP: no dynamic rasterization samples, fragment stores or "
           "demote\n");
    return 77;
  }
  CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
          .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
          .dynamicRendering = VK_TRUE,
          .shaderDemoteToHelperInvocation = discard,
          .pNext = &(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT){
              .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
              .extendedDynamicState3RasterizationSamples = VK_TRUE}},
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
          .fragmentStoresAndAtomics = VK_TRUE},
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = (const char *[]){
          VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME},
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
          .pQueuePriorities = (float[]){1}}}, NULL, &dev));
  vkGetDeviceQueue(dev, 0, 0, &queue);
  set_samples = (PFN_vkCmdSetRasterizationSamplesEXT)vkGetDeviceProcAddr(
      dev, "vkCmdSetRasterizationSamplesEXT");

  for (unsigned i = 0; i < 2; i++)
    colour[i] = image(colour_format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT);
  depth = image(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT);
  marks = image(VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
  counter = buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  struct result result[2];
  uint32_t hits[2];
  for (unsigned d = 0; d < 2; d++) {
    for (unsigned i = 0; i < 2; i++)
      result[d].colour[i] = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    result[d].depth = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    result[d].marks = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  }

  VkDescriptorSetLayout set_layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = (VkDescriptorSetLayoutBinding[]){
          {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
          {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL}}},
      NULL, &set_layout));
  VkDescriptorPool dpool;
  CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = (VkDescriptorPoolSize[]){
          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}}}, NULL, &dpool));
  CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool, .descriptorSetCount = 1,
      .pSetLayouts = &set_layout}, &set));
  vkUpdateDescriptorSets(dev, 2, (VkWriteDescriptorSet[]){
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
       .dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
       .pImageInfo = &(VkDescriptorImageInfo){
           .imageView = marks.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL}},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
       .dstBinding = 1, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &(VkDescriptorBufferInfo){counter.buffer, 0, 4}}},
      0, NULL);
  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
          VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4}}, NULL, &layout));

  VkShaderModule vs = module(mrt_effects_vert, sizeof(mrt_effects_vert));
  VkShaderModule fs =
      discard ? module(mrt_discard_frag, sizeof(mrt_discard_frag))
              : module(mrt_effects_frag, sizeof(mrt_effects_frag));
  const VkPipelineColorBlendAttachmentState blend = {
      .blendEnable = VK_TRUE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xf};
  VkPipeline p;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
          .colorAttachmentCount = 2,
          .pColorAttachmentFormats = (VkFormat[]){colour_format, colour_format},
          .depthAttachmentFormat = depth_format},
      .stageCount = 2,
      .pStages = (VkPipelineShaderStageCreateInfo[]){
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}},
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
          .viewportCount = 1, .scissorCount = 1},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
          .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
          .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
          .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
          .depthCompareOp = VK_COMPARE_OP_ALWAYS},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
          .attachmentCount = 2,
          .pAttachments = (VkPipelineColorBlendAttachmentState[]){blend, blend}},
      /* A dynamic sample count keeps Borealis from pre-linking the
       * fragment shader at creation (hk_prelink_pipeline_fragment()). */
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
          .dynamicStateCount = 3,
          .pDynamicStates = (VkDynamicState[]){
              VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
              VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT}},
      .layout = layout}, NULL, &p));
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

  /* 1. The split program. */
  struct compile_count bg;
  const unsigned first = draw(pool, p, &result[0], &bg);
  hits[0] = *(uint32_t *)counter.map;

  /* 2. The merged program, compiled in the background. A refusal would
   * leave the next draw on the split program, testing nothing. */
  static const char *const outcome[2] = {"inline-blend program compiled",
                                         "inline-blend program refused"};
  unsigned seen[2] = {0, 0};
  unsigned background = compile_count_end_find(&bg, outcome, seen, 2);
  const double t0 = now();
  while (!seen[0] && !seen[1] && now() - t0 < 10.0) {
    compile_count_begin(&bg);
    usleep(20000);
    background += compile_count_end_find(&bg, outcome, seen, 2);
  }
  const unsigned compiled = seen[0], refused = seen[1];
  const unsigned expected_hits = discard ? 0 : W * H / 2;

  /* 3. The merged program. */
  const unsigned second = draw(pool, p, &result[1], NULL);
  hits[1] = *(uint32_t *)counter.map;

  /* 4. Compare. Colour c0 = (x, y, acc / 4, 1/2) / 2 and
   * c1 = (acc / 8, y, x, 1/4) / 4 at p = pixel centre / 2, blended ONE,
   * ONE_MINUS_SRC_ALPHA over the clear colours; depth x / 2 + 1/4; marks
   * y * 64 + x + 1 in even columns. The discard shader leaves rows with
   * y % 4 == 1 and columns with x % 8 == 2 at the clear values, has depth 0
   * elsewhere and writes no marks. */
  unsigned colour_ab = 0, colour_ref = 0, depth_ab = 0, depth_ref = 0;
  unsigned marks_ab = 0, marks_ref = 0;
  for (unsigned y = 0; y < H; y++) {
    for (unsigned x = 0; x < W; x++) {
      const unsigned i = y * W + x;
      const bool killed = discard && ((y & 3) == 1 || (x & 7) == 2);
      const float px = (x + 0.5f) / W * 0.5f, py = (y + 0.5f) / H * 0.5f;
      const float acc = 0.0625f * (ITERATIONS + (x & 3));
      const float src[2][4] = {
          {px * 0.5f, py * 0.5f, acc * 0.125f, 0.25f},
          {acc * 0.03125f, py * 0.25f, px * 0.25f, 0.0625f}};
      for (unsigned t = 0; t < 2; t++) {
        for (unsigned c = 0; c < 4; c++) {
          const uint8_t a = ((uint8_t *)result[0].colour[t].map)[i * 4 + c];
          const uint8_t b = ((uint8_t *)result[1].colour[t].map)[i * 4 + c];
          const uint8_t ref =
              killed ? unorm8(clear[t][c])
                     : unorm8(src[t][c] + clear[t][c] * (1.0f - src[t][3]));
          colour_ab += absdiff(a, b) > 0;
          colour_ref += absdiff(a, ref) > 1 || absdiff(b, ref) > 1;
        }
      }
      const float za = ((float *)result[0].depth.map)[i];
      const float zb = ((float *)result[1].depth.map)[i];
      const float zref = killed ? 1.0f : discard ? 0.0f : px * 0.5f + 0.25f;
      depth_ab += za != zb;
      depth_ref += fabsf(za - zref) > 1e-5f || fabsf(zb - zref) > 1e-5f;
      const uint32_t ma = ((uint32_t *)result[0].marks.map)[i];
      const uint32_t mb = ((uint32_t *)result[1].marks.map)[i];
      const uint32_t mref = (discard || (x & 1)) ? 0 : y * 64 + x + 1;
      marks_ab += ma != mb;
      marks_ref += ma != mref || mb != mref;
    }
  }

  printf("shaders compiled by vkCmdDraw: split draw %u, merged draw %u\n",
         first, second);
  printf("background: %u shader(s), inline-blend programs compiled %u, "
         "refused %u\n", background, compiled, refused);
  printf("values differing between the split and the merged draw: colour %u, "
         "depth %u, storage image %u\n", colour_ab, depth_ab, marks_ab);
  printf("values off the reference: colour %u, depth %u, storage image %u\n",
         colour_ref, depth_ref, marks_ref);
  printf("atomic counter: split %u, merged %u, expected %u\n", hits[0],
         hits[1], expected_hits);

  vkDestroyCommandPool(dev, pool, NULL);
  vkDestroyPipeline(dev, p, NULL);
  vkDestroyShaderModule(dev, vs, NULL);
  vkDestroyShaderModule(dev, fs, NULL);
  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyDescriptorPool(dev, dpool, NULL);
  vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
  for (unsigned d = 0; d < 2; d++) {
    for (unsigned i = 0; i < 2; i++)
      destroy_buffer(&result[d].colour[i]);
    destroy_buffer(&result[d].depth);
    destroy_buffer(&result[d].marks);
  }
  destroy_buffer(&counter);
  for (unsigned i = 0; i < 2; i++)
    destroy_image(&colour[i]);
  destroy_image(&depth);
  destroy_image(&marks);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);

  bool ok = true;
  if (first || second) {
    fprintf(stderr, "FAIL: a draw compiled a shader\n");
    ok = false;
  }
  /* A device may build no merged program for this shader at all (AGX2, for
   * one, merges only constant colours); one that tries must succeed. */
  if (refused) {
    fprintf(stderr, "FAIL: the merged program was not compiled\n");
    ok = false;
  }
  if (colour_ab || depth_ab || marks_ab || hits[0] != hits[1]) {
    fprintf(stderr, "FAIL: the split and the merged draw differ\n");
    ok = false;
  }
  if (colour_ref || depth_ref || marks_ref || hits[0] != expected_hits) {
    fprintf(stderr, "FAIL: a draw is off the reference\n");
    ok = false;
  }
  if (ok && !compiled) {
    printf("SKIP: this device builds no merged program for this shader\n");
    return 77;
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
