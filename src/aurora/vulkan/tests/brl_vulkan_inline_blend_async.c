/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A blended draw whose pipeline leaves the sample count dynamic, as
 * vkd3d-proton's multisampled pipelines do. Borealis cannot pre-link such a
 * pipeline's fragment shader at creation, so its first draw builds the linked
 * program. On native AGX3 that program is the inline-blend one, a full
 * backend compile of the fragment shader; the draw must not wait for it.
 * Every Borealis device builds one for a fragment shader with a constant
 * colour; AGX2 builds none for a colour that varies per pixel.
 *
 * With the disk cache off, for a constant and a varying colour, the test:
 * 1. records a draw and counts the shaders compiled in vkCmdDraw
 *    (vulkan_compile_count.h): must be 0, the draw links the split program;
 * 2. waits up to 10 s for the inline-blend program to be compiled in the
 *    background (one shader compiled after recording): required for the
 *    constant colour, reported for the varying one;
 * 3. records the same draw again: must compile nothing;
 * 4. compares both images with each other and with a CPU reference;
 * 5. records the fragment shader in a pass without attachments: the draw
 *    must compile nothing, and no inline-blend program may be compiled for
 *    it only to be refused for its pixel protocol (AURORA_MESA_DEBUG=perf
 *    reports each refusal; watched for 2 s, a hundred times this shader's
 *    compile): a program that touches neither colour nor depth has nothing
 *    to carry the final pixel release, which is known before compiling it;
 * 6. records a draw with a new blend state and destroys its pipeline and the
 *    device while that compile may still be queued or running.
 *
 * Usage: brl-vulkan-inline-blend-async   Exit status 0 = pass, 77 = skip.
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

#include "agx3b_vulkan_gpl_fast_link_shaders.h"
#include "brl_vulkan_inline_blend_async_shaders.h"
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

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkPipelineLayout layout;
static VkShaderModule vs, fs;
/* Mapped readback buffers of the two draws. */
static uint8_t *pix[2];
static const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
static const float clear[4] = {0.25f, 0.5f, 0.75f, 1.0f};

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

static VkPipeline pipeline(VkBlendFactor src_alpha_factor,
                           uint32_t colour_count) {
  VkPipeline p;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
          .colorAttachmentCount = colour_count,
          .pColorAttachmentFormats = &format},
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
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
          .attachmentCount = colour_count,
          .pAttachments = &(VkPipelineColorBlendAttachmentState){
              .blendEnable = VK_TRUE,
              .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
              .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
              .colorBlendOp = VK_BLEND_OP_ADD,
              .srcAlphaBlendFactor = src_alpha_factor,
              .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
              .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xf}},
      /* A dynamic sample count keeps Borealis from pre-linking the
       * fragment shader at creation (hk_prelink_pipeline_fragment()). */
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
          .dynamicStateCount = 3,
          .pDynamicStates = (VkDynamicState[]){
              VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
              VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT}},
      .layout = layout}, NULL, &p));
  return p;
}

static PFN_vkCmdSetRasterizationSamplesEXT set_samples;
static double now(void);
static double record_ms;

/* Records clear + one blended draw + readback, returns the shaders compiled
 * by the draw. With buf, submits and waits. */
static unsigned draw(VkCommandPool pool, VkImage img, VkImageView view,
                     VkPipeline p, VkBuffer buf,
                     struct compile_count *background) {
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1}, &cmd));
  CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1,
                       &(VkImageMemoryBarrier){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
  vkCmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}}, .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView = view,
          .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .clearValue.color.float32 = {clear[0], clear[1], clear[2], clear[3]}}});
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
  vkCmdSetViewport(cmd, 0, 1, &(VkViewport){0, 0, W, H, 0, 1});
  vkCmdSetScissor(cmd, 0, 1, &(VkRect2D){{0, 0}, {W, H}});
  set_samples(cmd, VK_SAMPLE_COUNT_1_BIT);
  /* The draw links its fragment program. Count only there: a background
   * compile of this small shader can finish before the recording ends. */
  struct compile_count count;
  compile_count_begin(&count);
  const double t0 = now();
  vkCmdDraw(cmd, 3, 1, 0, 0);
  record_ms = (now() - t0) * 1e3;
  unsigned n = compile_count_end(&count);
  /* Anything compiled from here on is background work. */
  if (background)
    compile_count_begin(background);
  vkCmdEndRendering(cmd);
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                       &(VkImageMemoryBarrier){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
  if (buf)
    vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
                           &(VkBufferImageCopy){
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1}});
  CHECK(vkEndCommandBuffer(cmd));
  if (buf) {
    CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
        .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
  }
  vkFreeCommandBuffers(dev, pool, 1, &cmd);
  return n;
}

/* One draw in a pass without attachments, submitted and waited for. Returns
 * the shaders compiled by the draw; counts on into background after it. */
static unsigned draw_attachmentless(VkCommandPool pool, VkPipeline p,
                                    struct compile_count *background) {
  VkCommandBuffer cmd;
  CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1}, &cmd));
  CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
  vkCmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {W, H}}, .layerCount = 1});
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
  vkCmdSetViewport(cmd, 0, 1, &(VkViewport){0, 0, W, H, 0, 1});
  vkCmdSetScissor(cmd, 0, 1, &(VkRect2D){{0, 0}, {W, H}});
  set_samples(cmd, VK_SAMPLE_COUNT_1_BIT);
  struct compile_count count;
  compile_count_begin(&count);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  unsigned n = compile_count_end(&count);
  compile_count_begin(background);
  vkCmdEndRendering(cmd);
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

struct result {
  unsigned first, second, background, diff_ab, diff_ref;
  double first_ms, second_ms, waited;
};

/* Steps 1-4 for one fragment shader. */
static struct result run(VkCommandPool pool, VkImage img, VkImageView view,
                         const VkBuffer buf[2], VkShaderModule frag,
                         bool constant) {
  struct result r = {0};
  fs = frag;
  VkPipeline p = pipeline(VK_BLEND_FACTOR_ONE, 1);

  /* 1. First draw. */
  struct compile_count bg;
  r.first = draw(pool, img, view, p, buf[0], &bg);
  r.first_ms = record_ms;

  /* 2. The background compile prints its statistics line when it is done. */
  r.background = compile_count_end(&bg);
  const double t0 = now();
  while (r.background == 0 && now() - t0 < 10.0) {
    compile_count_begin(&bg);
    usleep(20000);
    r.background += compile_count_end(&bg);
  }
  r.waited = now() - t0;

  /* 3. Same draw again. */
  r.second = draw(pool, img, view, p, buf[1], NULL);
  r.second_ms = record_ms;
  vkDestroyPipeline(dev, p, NULL);

  /* 4. Images. Fragment colour c = (0.125, 0.25, 0.375, 0.5) or
   * (x, y, 0.5, 0.5) * 0.5 (premultiplied), blend ONE, ONE_MINUS_SRC_ALPHA
   * over the clear colour. */
  for (unsigned y = 0; y < H; y++) {
    for (unsigned x = 0; x < W; x++) {
      /* The triangle covers the whole target: p = pixel centre * 0.25. */
      const float px = (x + 0.5f) / W * 0.5f, py = (y + 0.5f) / H * 0.5f;
      const float src[4] = {constant ? 0.125f : px * 0.5f,
                            constant ? 0.25f : py * 0.5f,
                            constant ? 0.375f : 0.25f,
                            constant ? 0.5f : 0.25f};
      for (unsigned c = 0; c < 4; c++) {
        const uint8_t a = pix[0][(y * W + x) * 4 + c];
        const uint8_t b = pix[1][(y * W + x) * 4 + c];
        const uint8_t ref = unorm8(src[c] + clear[c] * (1.0f - src[3]));
        const unsigned dab = a > b ? a - b : b - a;
        const unsigned dra = a > ref ? a - ref : ref - a;
        const unsigned drb = b > ref ? b - ref : ref - b;
        r.diff_ab = dab > r.diff_ab ? dab : r.diff_ab;
        r.diff_ref = dra > r.diff_ref ? dra : r.diff_ref;
        r.diff_ref = drb > r.diff_ref ? drb : r.diff_ref;
      }
    }
  }
  return r;
}

static void report(const char *name, const struct result *r) {
  printf("%s: shaders compiled by vkCmdDraw: first draw %u, after the "
         "background compile %u\n", name, r->first, r->second);
  printf("%s: vkCmdDraw time: first draw %.3f ms, second draw %.3f ms\n",
         name, r->first_ms, r->second_ms);
  printf("%s: background compiles seen: %u (%.0f ms)\n", name, r->background,
         r->waited * 1e3);
  printf("%s: max channel difference: first vs second draw %u, vs reference "
         "%u\n", name, r->diff_ab, r->diff_ref);
}

int main(void) {
  /* Every run must compile: a cached program would skip what is tested. */
  setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
  /* Reports each inline-blend program as compiled or refused, and why. */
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
  vkGetPhysicalDeviceFeatures2(pdev, &(VkPhysicalDeviceFeatures2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &eds3});
  if (!eds3.extendedDynamicState3RasterizationSamples) {
    printf("SKIP: no dynamic rasterization samples\n");
    return 77;
  }
  CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
          .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
          .dynamicRendering = VK_TRUE,
          .pNext = &(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT){
              .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
              .extendedDynamicState3RasterizationSamples = VK_TRUE}},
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

  VkImage img;
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = format, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT}, NULL, &img));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, img, &mr);
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits, 0)}, NULL, &mem));
  CHECK(vkBindImageMemory(dev, img, mem, 0));
  VkImageView view;
  CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, &view));

  VkBuffer buf[2];
  VkDeviceMemory bmem[2];
  for (unsigned i = 0; i < 2; i++) {
    CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = W * H * 4,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buf[i]));
    vkGetBufferMemoryRequirements(dev, buf[i], &mr);
    CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = memory_type(mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
        NULL, &bmem[i]));
    CHECK(vkBindBufferMemory(dev, buf[i], bmem[i], 0));
    CHECK(vkMapMemory(dev, bmem[i], 0, W * H * 4, 0, (void **)&pix[i]));
  }

  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}, NULL, &layout));
  vs = module(gpl_fast_link_vert, sizeof(gpl_fast_link_vert));
  const VkShaderModule varying_fs =
     module(gpl_fast_link_frag, sizeof(gpl_fast_link_frag));
  const VkShaderModule constant_fs =
     module(constant_frag, sizeof(constant_frag));
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

  struct result constant = run(pool, img, view, buf, constant_fs, true);
  struct result varying = run(pool, img, view, buf, varying_fs, false);
  fs = varying_fs;

  /* 5. No attachments. */
  struct compile_count bg;
  VkPipeline p3 = pipeline(VK_BLEND_FACTOR_ONE, 0);
  const unsigned colourless = draw_attachmentless(pool, p3, &bg);
  static const char *const protocol_refusal[1] = {"refused by pixel protocol"};
  unsigned colourless_bg = 0, colourless_refused = 0;
  for (const double t1 = now(); now() - t1 < 2.0;) {
    colourless_bg +=
        compile_count_end_find(&bg, protocol_refusal, &colourless_refused, 1);
    compile_count_begin(&bg);
    usleep(20000);
  }
  colourless_bg +=
      compile_count_end_find(&bg, protocol_refusal, &colourless_refused, 1);
  vkDestroyPipeline(dev, p3, NULL);

  /* 6. A new key, then teardown while its compile may be queued or running.
   * The constant colour queues it on every device. */
  fs = constant_fs;
  VkPipeline p2 = pipeline(VK_BLEND_FACTOR_ZERO, 1);
  const unsigned third = draw(pool, img, view, p2, VK_NULL_HANDLE, NULL);
  vkDestroyPipeline(dev, p2, NULL);

  report("constant colour", &constant);
  report("varying colour", &varying);
  printf("new key: shaders compiled by vkCmdDraw %u\n", third);
  printf("no attachments: shaders compiled by vkCmdDraw %u, in the "
         "background %u, refused after compiling for the pixel protocol %u\n",
         colourless, colourless_bg, colourless_refused);

  vkDestroyCommandPool(dev, pool, NULL);
  vkDestroyShaderModule(dev, vs, NULL);
  vkDestroyShaderModule(dev, varying_fs, NULL);
  vkDestroyShaderModule(dev, constant_fs, NULL);
  vkDestroyPipelineLayout(dev, layout, NULL);
  for (unsigned i = 0; i < 2; i++) {
    vkDestroyBuffer(dev, buf[i], NULL);
    vkFreeMemory(dev, bmem[i], NULL);
  }
  vkDestroyImageView(dev, view, NULL);
  vkDestroyImage(dev, img, NULL);
  vkFreeMemory(dev, mem, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);

  bool ok = true;
  if (constant.first || constant.second || varying.first || varying.second ||
      third || colourless) {
    fprintf(stderr, "FAIL: a draw compiled a shader\n");
    ok = false;
  }
  if (!constant.background) {
    fprintf(stderr, "FAIL: no background compile within 10 s\n");
    ok = false;
  }
  if (colourless_refused) {
    fprintf(stderr,
            "FAIL: a program without pixel release was compiled and refused\n");
    ok = false;
  }
  /* Merged and split programs round the same blend the same way. */
  if (constant.diff_ab > 1 || constant.diff_ref > 1 || varying.diff_ab > 1 ||
      varying.diff_ref > 1) {
    fprintf(stderr, "FAIL: images differ\n");
    ok = false;
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
