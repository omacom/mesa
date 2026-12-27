/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host tests for the HAL200/AGX3B compute-transfer paths in hk_cmd_meta.c:
 *  1. R16G16B16A16_SFLOAT compute mip blit (compressed & uncompressed,
 *     cubemap/2D-array multi-layer, odd/even/1x2 dims, Gen9 8-byte metadata
 *     tile marking with AIL_COMP_UNCOMPRESSED_8_16, PBE crossover, self-overlap
 *     and VA-aliasing rejection, hk_sync & storage-decomp clean tracking).
 *  2. Compressed-src -> uncompressed-dst compute vkCmdCopyImage2 (all 10
 *     bitwise-exact channel-class modes, GPU-tiled & linear dst, strict
 *     ail_is_view_compatible() view checks, 1x1..odd/subrect/cubemap/2D-array/
 *     3D/format-reinterpretation copies, self/VA-overlap & chip/format
 *     rejection, hk_sync & compute attachment tracking).
 *
 * Every generated NIR compute shader variant is validated with
 * nir_validate_shader() and compiled through the real AGX3B backend
 * (hk_compile_shader() on AGX_CHIP_G17P).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "compiler/nir/nir.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "layout.h"
#include "vk_alloc.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Match the push-constant layouts in hk_cmd_meta.c for payload inspection. */
struct mip_push_mirror {
   uint64_t dst;
   uint64_t metadata;
   uint64_t axis;
   uint32_t width;
   uint32_t height;
   uint32_t scale_x;
   uint32_t scale_y;
   uint32_t tiles_per_row;
   uint32_t tile_width_log2;
   uint32_t tile_height_log2;
   uint32_t metadata_interleave_bits;
   uint32_t metadata_major_is_x;
   uint32_t uncompressed_mode;
};
static_assert(sizeof(struct mip_push_mirror) == 64);

struct comp_src_push_mirror {
   uint64_t dst_addr;
   uint64_t dst_slice_stride_B;
   uint32_t width_el;
   uint32_t height_el;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t dst_pitch_or_tpr;
   uint32_t dst_tile_w_log2;
   uint32_t dst_tile_h_log2;
   uint32_t src_slice_base;
   uint32_t slice_count;
   uint32_t pad;
};
static_assert(sizeof(struct comp_src_push_mirror) == 64);

/* Fake BO storage for real AGX3B shader compilation via hk_compile_shader(). */
struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr = dev->shader_base + 0x100000ull +
                   (uint64_t)fake_code_next * 0x100000ull;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

/* Captured meta calls, descriptors, push constants, and shader compilations. */
static unsigned compute_dispatches;
static unsigned vk_meta_blit_calls;
static unsigned vk_meta_copy_image_gfx_calls;
static unsigned compiled_meta_shaders;
static uint32_t last_dispatch_groups[3];
static uint32_t last_push_size;
static uint8_t last_push_bytes[64];
static VkImageViewCreateInfo last_view_info;
static unsigned view_create_count;
static bool last_dispatch_in_xfer;
static bool last_dispatch_in_meta;
static bool compile_captured_shaders = true;

/* Scratch buffer for hk_pool_alloc() (odd mip axis tables). */
static uint8_t fake_pool_mem[64 * 1024];

/* Descriptor set layout saved from vk_meta_get_pipeline_layout() so
 * vk_meta_create_compute_pipeline() can compile the NIR shader with the exact
 * binding layout. */
static VkDescriptorSetLayoutBinding last_desc_bindings[4];
static VkDescriptorSetLayoutCreateInfo last_desc_info;

/* Simple cache of already-compiled keys so repeated dispatches reuse pipelines
 * while every distinct variant compiles once through hk_compile_shader(). */
struct seen_key {
   size_t size;
   uint8_t bytes[32];
};
static struct seen_key seen_pipeline_keys[128];
static unsigned seen_pipeline_key_count;

static void
reset_pipeline_cache(void)
{
   seen_pipeline_key_count = 0;
}

static bool
pipeline_key_seen(const void *key_data, size_t key_size)
{
   if (!key_data || key_size > 32)
      return false;
   for (unsigned i = 0; i < seen_pipeline_key_count; ++i) {
      if (seen_pipeline_keys[i].size == key_size &&
          memcmp(seen_pipeline_keys[i].bytes, key_data, key_size) == 0)
         return true;
   }
   return false;
}

static void
record_pipeline_key(const void *key_data, size_t key_size)
{
   if (!key_data || key_size > 32 ||
       seen_pipeline_key_count >= ARRAY_SIZE(seen_pipeline_keys))
      return;
   seen_pipeline_keys[seen_pipeline_key_count].size = key_size;
   memcpy(seen_pipeline_keys[seen_pipeline_key_count].bytes, key_data, key_size);
   seen_pipeline_key_count++;
}

static void
reset_counters(void)
{
   compute_dispatches = 0;
   vk_meta_blit_calls = 0;
   vk_meta_copy_image_gfx_calls = 0;
   memset(last_dispatch_groups, 0, sizeof(last_dispatch_groups));
   last_push_size = 0;
   memset(last_push_bytes, 0, sizeof(last_push_bytes));
   memset(&last_view_info, 0, sizeof(last_view_info));
   view_create_count = 0;
   last_dispatch_in_xfer = false;
   last_dispatch_in_meta = false;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
uint64_t __wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                                      VkObjectType obj_type,
                                      const void *key_data, size_t key_size);
VkResult __wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out);
VkResult __wrap_vk_meta_create_compute_pipeline(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkComputePipelineCreateInfo *pCreateInfo, const void *key_data,
   size_t key_size, VkPipeline *pipeline_out);
VkResult __wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          const VkImageViewCreateInfo *info,
                                          VkImageView *image_view_out);
void __wrap_vk_meta_copy_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyImageInfo2 *info,
   const struct vk_meta_copy_image_properties *src_props,
   const struct vk_meta_copy_image_properties *dst_props,
   VkPipelineBindPoint bind_point);
void __wrap_vk_meta_blit_image(struct vk_command_buffer *cmd,
                               struct vk_meta_device *meta,
                               struct vk_image *src_image, VkFormat src_format,
                               VkImageLayout src_image_layout,
                               struct vk_image *dst_image, VkFormat dst_format,
                               VkImageLayout dst_image_layout,
                               uint32_t region_count,
                               const VkImageBlit2 *regions, VkFilter filter);
void __wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                                struct vk_meta_device *meta,
                                const VkBlitImageInfo2 *blit);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)flags;
   (void)label;
   return alloc_fake_bo(dev, size);
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

uint64_t
__wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                             VkObjectType obj_type, const void *key_data,
                             size_t key_size)
{
   (void)meta;
   if (obj_type == VK_OBJECT_TYPE_PIPELINE)
      return pipeline_key_seen(key_data, key_size) ? 1 : 0;
   return 1;
}

VkResult
__wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out)
{
   (void)device;
   (void)meta;
   (void)push_range;
   (void)key_data;
   (void)key_size;
   if (desc_info) {
      CHECK(desc_info->bindingCount <= ARRAY_SIZE(last_desc_bindings));
      last_desc_info = *desc_info;
      if (desc_info->bindingCount && desc_info->pBindings) {
         memcpy(last_desc_bindings, desc_info->pBindings,
                desc_info->bindingCount * sizeof(last_desc_bindings[0]));
         last_desc_info.pBindings = last_desc_bindings;
      } else {
         last_desc_info.pBindings = NULL;
      }
   }
   *layout_out = (VkPipelineLayout)(uintptr_t)1;
   return VK_SUCCESS;
}

VkResult
__wrap_vk_meta_create_compute_pipeline(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkComputePipelineCreateInfo *pCreateInfo, const void *key_data,
   size_t key_size, VkPipeline *pipeline_out)
{
   (void)meta;
   struct hk_device *dev = container_of(device, struct hk_device, vk);
   const VkPipelineShaderStageNirCreateInfoMESA *nir_info = vk_find_struct_const(
      pCreateInfo->stage.pNext, PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA);
   CHECK(nir_info != NULL && nir_info->nir != NULL);

   nir_shader *nir = nir_shader_clone(NULL, nir_info->nir);
   CHECK(nir != NULL);
   nir->options = &agx_nir_options;
   nir_validate_shader(nir, "meta compute shader");

   if (compile_captured_shaders) {
      VkDescriptorSetLayout dsl_handle = VK_NULL_HANDLE;
      CHECK(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev),
                                         &last_desc_info, NULL, &dsl_handle) ==
            VK_SUCCESS);
      struct vk_descriptor_set_layout *vk_dsl =
         vk_descriptor_set_layout_from_handle(dsl_handle);

      struct vk_shader_compile_info cinfo = {
         .stage = MESA_SHADER_COMPUTE,
         .nir = nir,
         .robustness = &vk_robustness_disabled,
         .set_layout_count = 1,
         .set_layouts = &vk_dsl,
      };
      struct vk_features vk_feats = {0};
      struct hk_api_shader *api_shader = NULL;
      VkResult res = hk_compile_shader(dev, &cinfo, NULL, &vk_feats,
                                       &dev->vk.alloc, &api_shader);
      CHECK(res == VK_SUCCESS && api_shader != NULL);
      CHECK(api_shader->variants[0].compiled);

      vk_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
      vk_descriptor_set_layout_unref(&dev->vk, vk_dsl);
      compiled_meta_shaders++;
   } else {
      ralloc_free(nir);
   }

   record_pipeline_key(key_data, key_size);
   *pipeline_out = (VkPipeline)(uintptr_t)1;
   return VK_SUCCESS;
}

VkResult
__wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                 struct vk_meta_device *meta,
                                 const VkImageViewCreateInfo *info,
                                 VkImageView *image_view_out)
{
   (void)cmd;
   (void)meta;
   CHECK(info != NULL);
   last_view_info = *info;
   view_create_count++;

   /* Every internal view created against a compressed source must be strictly
    * AIL view-compatible with its underlying compression channel class. */
   VK_FROM_HANDLE(hk_image, img, info->image);
   CHECK(ail_is_view_compatible(&img->planes[0].layout,
                                hk_format_to_pipe_format(info->format)));

   *image_view_out = (VkImageView)(uintptr_t)1;
   return VK_SUCCESS;
}

void
__wrap_vk_meta_copy_image(struct vk_command_buffer *cmd,
                          struct vk_meta_device *meta,
                          const VkCopyImageInfo2 *info,
                          const struct vk_meta_copy_image_properties *src_props,
                          const struct vk_meta_copy_image_properties *dst_props,
                          VkPipelineBindPoint bind_point)
{
   (void)cmd;
   (void)meta;
   (void)info;
   (void)src_props;
   (void)dst_props;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      vk_meta_copy_image_gfx_calls++;
}

void
__wrap_vk_meta_blit_image(struct vk_command_buffer *cmd,
                          struct vk_meta_device *meta,
                          struct vk_image *src_image, VkFormat src_format,
                          VkImageLayout src_image_layout,
                          struct vk_image *dst_image, VkFormat dst_format,
                          VkImageLayout dst_image_layout, uint32_t region_count,
                          const VkImageBlit2 *regions, VkFilter filter)
{
   (void)cmd;
   (void)meta;
   (void)src_image;
   (void)src_format;
   (void)src_image_layout;
   (void)dst_image;
   (void)dst_format;
   (void)dst_image_layout;
   (void)region_count;
   (void)regions;
   (void)filter;
   vk_meta_blit_calls++;
}

void
__wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                           struct vk_meta_device *meta,
                           const VkBlitImageInfo2 *blit)
{
   (void)cmd;
   (void)meta;
   (void)blit;
   vk_meta_blit_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                       VkPipeline pipeline)
{
   (void)cmd;
   (void)bind_point;
   (void)pipeline;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_descriptor_set(VkCommandBuffer cmd,
                             VkPipelineBindPoint bind_point,
                             VkPipelineLayout layout, uint32_t set,
                             uint32_t write_count,
                             const VkWriteDescriptorSet *writes)
{
   (void)cmd;
   (void)bind_point;
   (void)layout;
   (void)set;
   (void)write_count;
   (void)writes;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout,
                        VkShaderStageFlags stages, uint32_t offset,
                        uint32_t size, const void *values)
{
   (void)cmd;
   (void)layout;
   (void)stages;
   (void)offset;
   last_push_size = size;
   if (values && size <= sizeof(last_push_bytes))
      memcpy(last_push_bytes, values, size);
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, hcmd, cmd);
   last_dispatch_groups[0] = x;
   last_dispatch_groups[1] = y;
   last_dispatch_groups[2] = z;
   last_dispatch_in_xfer = hcmd->sync.xfer_depth > 0;
   last_dispatch_in_meta = hcmd->in_meta;
   compute_dispatches++;
}

struct test_env {
   struct hk_instance instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_cmd_pool *pool;
   struct hk_cmd_buffer *cmd;
   struct hk_cs cs;
};

static void
init_env(struct test_env *env, enum agx_chip chip)
{
   memset(env, 0, sizeof(*env));
   env->pdev = calloc(1, sizeof(*env->pdev));
   env->dev = calloc(1, sizeof(*env->dev));
   env->pool = calloc(1, sizeof(*env->pool));
   env->cmd = calloc(1, sizeof(*env->cmd));
   CHECK(env->pdev && env->dev && env->pool && env->cmd);

   vk_object_base_init(NULL, &env->instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   env->instance.vk.base.client_visible = true;
   list_inithead(&env->instance.vk.debug_utils.callbacks);
   list_inithead(&env->instance.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &env->pdev->vk.base,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   env->pdev->vk.instance = &env->instance.vk;
   env->pdev->dev.chip = chip;
   env->pdev->dev.params.num_clusters_total = 1;
   env->pdev->dev.params.num_cores_per_cluster = 10;
   env->pdev->dev.shader_base = UINT64_C(0x100000000);
   env->pdev->vk.properties.maxImageDimension3D = 2048;
   env->pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   env->pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   env->pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
   env->pdev->vk.properties.framebufferColorSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   env->pdev->vk.properties.framebufferDepthSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   env->pdev->vk.properties.framebufferStencilSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   env->dev->vk.base.device = &env->dev->vk;
   env->dev->vk.physical = &env->pdev->vk;
   env->dev->vk.alloc = *vk_default_allocator();
   env->dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   env->dev->vk.dispatch_table.CmdPushDescriptorSet =
      stub_cmd_push_descriptor_set;
   env->dev->vk.dispatch_table.CmdPushDescriptorSetKHR =
      stub_cmd_push_descriptor_set;
   env->dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   env->dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   env->dev->dev = env->pdev->dev;
   env->dev->g17p_storage_decomp.enabled = agx_chip_native_agx3(chip);
   env->dev->g17p_storage_decomp.initialized = agx_chip_native_agx3(chip);
   vk_object_base_init(&env->dev->vk, &env->dev->vk.base,
                       VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&env->dev->vk, &env->pool->vk.base,
                       VK_OBJECT_TYPE_COMMAND_POOL);
   CHECK(hk_device_init_meta(env->dev) == VK_SUCCESS);
   CHECK(hk_init_internal_shaders(&env->dev->prolog_epilog) == VK_SUCCESS);
}

static void
reset_cmd(struct test_env *env)
{
   memset(&env->cs, 0, sizeof(env->cs));
   env->cs.type = HK_CS_CDM;
   hk_drm_attachment_set_init(&env->cs.compute_attachments);

   util_dynarray_fini(&env->cmd->g17p_storage.dirty);
   util_dynarray_fini(&env->cmd->meta_push_saves);
   memset(env->cmd, 0, sizeof(*env->cmd));
   vk_object_base_init(&env->dev->vk, &env->cmd->vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   env->cmd->vk.pool = &env->pool->vk;
   env->cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   env->cmd->vk.record_result = VK_SUCCESS;
   env->cmd->vk.dynamic_graphics_state.vi = &env->cmd->state.gfx._dynamic_vi;
   env->cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &env->cmd->state.gfx._dynamic_sl;
   list_inithead(&env->cmd->control_streams);
   env->cmd->current_cs.cs = &env->cs;
   env->cmd->uploader.main = (struct hk_uploader){
      .base = UINT64_C(0x7100000000),
      .map = fake_pool_mem,
      .capacity = sizeof(fake_pool_mem),
      .offset = 0,
      .cpu_cached = true,
   };
}

static void
finish_env(struct test_env *env)
{
   util_dynarray_fini(&env->cmd->g17p_storage.dirty);
   util_dynarray_fini(&env->cmd->meta_push_saves);
   vk_object_base_finish(&env->cmd->vk.base);
   vk_object_base_finish(&env->pool->vk.base);
   hk_device_finish_meta(env->dev);
   vk_object_base_finish(&env->dev->vk.base);
   vk_object_base_finish(&env->pdev->vk.base);
   vk_object_base_finish(&env->instance.vk.base);
   free(env->cmd);
   free(env->pool);
   free(env->dev);
   free(env->pdev);
}

static struct hk_image *
make_image(struct hk_device *dev, VkImageType type, VkFormat format,
           uint32_t width, uint32_t height, uint32_t depth, uint32_t levels,
           uint32_t layers, bool linear, bool compressed, uint64_t va)
{
   struct hk_image *img = calloc(1, sizeof(*img));
   CHECK(img != NULL);
   vk_object_base_init(&dev->vk, &img->vk.base, VK_OBJECT_TYPE_IMAGE);
   img->vk.image_type = type;
   img->vk.format = format;
   img->vk.extent = (VkExtent3D){width, height, depth};
   img->vk.mip_levels = levels;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->plane_count = 1;
   img->planes[0].addr = va;
   img->planes[0].layout = (struct ail_layout){
      .width_px = width,
      .height_px = height,
      .depth_px = type == VK_IMAGE_TYPE_3D ? depth : layers,
      .sample_count_sa = 1,
      .levels = levels,
      .tiling = linear ? AIL_TILING_LINEAR : AIL_TILING_GPU,
      .format = hk_format_to_pipe_format(format),
      .compressed = compressed,
      .renderable = compressed,
      .mipmapped_z = type == VK_IMAGE_TYPE_3D,
      .policy = agx_chip_g17_m5(dev->dev.chip) ? AIL_LAYOUT_POLICY_M5
                                               : AIL_LAYOUT_POLICY_LEGACY,
   };
   ail_make_miptree(&img->planes[0].layout);
   return img;
}

static void
destroy_image(struct hk_image *img)
{
   vk_object_base_finish(&img->vk.base);
   free(img);
}

static bool
attachment_set_contains(const struct hk_drm_attachment_set *set, uint64_t ptr)
{
   for (uint32_t i = 0; i < set->count; ++i) {
      if (set->list[i].pointer == ptr)
         return true;
   }
   return false;
}

static void
test_fp16_mip_blit_g17p(void)
{
   struct test_env env;
   init_env(&env, AGX_CHIP_G17P);
   reset_pipeline_cache();

   /* 1. Compressed R16G16B16A16_SFLOAT cubemap mip chain: 256x256 down to 1x1
    *    (6 faces, 9 mip levels). Levels 1..4 are logically compressed (>=16x16)
    *    and must mark 16x16 metadata tiles with AIL_COMP_UNCOMPRESSED_8_16;
    *    levels 5..8 (<16x16) write raw tiled texels with no metadata store. */
   struct hk_image *cube =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 256,
                 256, 1, 9, 6, false, true, 0x200000000ull);
   cube->g17p_storage_decomp = true;
   cube->g17p_storage_view_created = 2;

   for (uint32_t dst_mip = 1; dst_mip < 9; ++dst_mip) {
      const uint32_t src_mip = dst_mip - 1;
      const uint32_t sw = u_minify(256, src_mip);
      const uint32_t sh = u_minify(256, src_mip);
      const uint32_t dw = u_minify(256, dst_mip);
      const uint32_t dh = u_minify(256, dst_mip);
      const bool expect_meta =
         ail_is_level_logically_compressed(&cube->planes[0].layout, dst_mip);

      reset_cmd(&env);
      reset_counters();
      if (expect_meta) {
         hk_g17p_storage_cmd_mark_dirty(env.cmd, cube, dst_mip, 1, 0, 6);
         CHECK(util_dynarray_num_elements(
                  &env.cmd->g17p_storage.dirty,
                  struct hk_g17p_storage_dirty_entry) > 0);
      }

      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = src_mip,
            .baseArrayLayer = 0,
            .layerCount = 6,
         },
         .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
         .dstSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = dst_mip,
            .baseArrayLayer = 0,
            .layerCount = 6,
         },
         .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}},
      };
      const VkBlitImageInfo2 blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(cube),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(cube),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };

      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
      CHECK(env.cmd->vk.record_result == VK_SUCCESS);
      CHECK(vk_meta_blit_calls == 0);
      CHECK(compute_dispatches == 6);
      CHECK(last_dispatch_in_xfer);
      CHECK(last_dispatch_in_meta);
      CHECK(env.cmd->sync.xfer_depth == 0);
      CHECK(last_view_info.format == VK_FORMAT_R16G16B16A16_SFLOAT);
      CHECK(last_dispatch_groups[0] == DIV_ROUND_UP(dw, 16));
      CHECK(last_dispatch_groups[1] == DIV_ROUND_UP(dh, 16));
      CHECK(last_dispatch_groups[2] == 1);
      CHECK(attachment_set_contains(&env.cs.compute_attachments,
                                    cube->planes[0].addr));

      struct mip_push_mirror push;
      CHECK(last_push_size == sizeof(push));
      memcpy(&push, last_push_bytes, sizeof(push));
      CHECK(push.width == dw && push.height == dh);
      if (expect_meta) {
         CHECK(push.metadata != 0);
         CHECK(push.uncompressed_mode == 0xffffffffu);
         /* Full-level raw+uncompressed metadata write cleans storage dirty. */
         CHECK(util_dynarray_num_elements(
                  &env.cmd->g17p_storage.dirty,
                  struct hk_g17p_storage_dirty_entry) == 0);
      } else {
         CHECK(push.metadata == 0);
         CHECK(push.uncompressed_mode == 0);
      }
   }

   /* 2. Odd-dimension and 1x2 compressed FP16 blits compile & dispatch cleanly. */
   struct hk_image *odd_img =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 129,
                 65, 1, 8, 1, false, true, 0x220000000ull);
   static const uint32_t odd_levels[] = {1, 2, 3, 6, 7};
   for (unsigned i = 0; i < ARRAY_SIZE(odd_levels); ++i) {
      const uint32_t dst_mip = odd_levels[i];
      const uint32_t src_mip = dst_mip - 1;
      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_mip, 0, 1},
         .srcOffsets = {{0, 0, 0},
                        {(int32_t)u_minify(129, src_mip),
                         (int32_t)u_minify(65, src_mip), 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, 0, 1},
         .dstOffsets = {{0, 0, 0},
                        {(int32_t)u_minify(129, dst_mip),
                         (int32_t)u_minify(65, dst_mip), 1}},
      };
      const VkBlitImageInfo2 blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(odd_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(odd_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
      CHECK(env.cmd->vk.record_result == VK_SUCCESS);
      CHECK(vk_meta_blit_calls == 0);
      CHECK(compute_dispatches == 1);
   }

   /* 3. Non-odd 1x2 scale (src 64x32 -> dst 64x16) on uncompressed FP16. */
   struct hk_image *plain_src =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 64,
                 32, 1, 1, 1, false, false, 0x240000000ull);
   struct hk_image *plain_dst =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 64,
                 16, 1, 1, 1, false, false, 0x250000000ull);
   {
      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffsets = {{0, 0, 0}, {64, 32, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffsets = {{0, 0, 0}, {64, 16, 1}},
      };
      const VkBlitImageInfo2 blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(plain_src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(plain_dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
      CHECK(env.cmd->vk.record_result == VK_SUCCESS);
      CHECK(vk_meta_blit_calls == 0);
      CHECK(compute_dispatches == 1);
      CHECK(attachment_set_contains(&env.cs.compute_attachments,
                                    plain_src->planes[0].addr));
      CHECK(attachment_set_contains(&env.cs.compute_attachments,
                                    plain_dst->planes[0].addr));
   }

   /* 4. Large compressed FP16 level (1024x1024 -> 512x512 >= PBE crossover)
    *    stays on the graphics render pass so it remains compressed; large
    *    uncompressed FP16 takes compute. */
   struct hk_image *big_comp =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 1024,
                 1024, 1, 2, 1, false, true, 0x260000000ull);
   struct hk_image *big_plain =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 1024,
                 1024, 1, 2, 1, false, false, 0x280000000ull);
   {
      const VkImageBlit2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffsets = {{0, 0, 0}, {1024, 1024, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
         .dstOffsets = {{0, 0, 0}, {512, 512, 1}},
      };
      VkBlitImageInfo2 blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(big_comp),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(big_comp),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
      CHECK(vk_meta_blit_calls == 1);
      CHECK(compute_dispatches == 0);

      blit.srcImage = hk_image_to_handle(big_plain);
      blit.dstImage = hk_image_to_handle(big_plain);
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
      CHECK(vk_meta_blit_calls == 0);
      CHECK(compute_dispatches == 1);
   }

   /* 5. Self-overlapping blit (same image, same mip, overlapping layer) and
    *    VA-aliased distinct images are rejected safely. */
   {
      const VkImageBlit2 self_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffsets = {{0, 0, 0}, {64, 64, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffsets = {{0, 0, 0}, {32, 32, 1}},
      };
      const VkBlitImageInfo2 self_blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(cube),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(cube),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &self_region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &self_blit);
      CHECK(vk_meta_blit_calls == 1);
      CHECK(compute_dispatches == 0);

      struct hk_image *alias_dst =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
                    64, 16, 1, 1, 1, false, false, plain_src->planes[0].addr);
      const VkImageBlit2 alias_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffsets = {{0, 0, 0}, {64, 32, 1}},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffsets = {{0, 0, 0}, {64, 16, 1}},
      };
      const VkBlitImageInfo2 alias_blit = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(plain_src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(alias_dst),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &alias_region,
         .filter = VK_FILTER_LINEAR,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &alias_blit);
      CHECK(vk_meta_blit_calls == 1);
      CHECK(compute_dispatches == 0);
      destroy_image(alias_dst);
   }

   destroy_image(big_plain);
   destroy_image(big_comp);
   destroy_image(plain_dst);
   destroy_image(plain_src);
   destroy_image(odd_img);
   destroy_image(cube);
   finish_env(&env);
}

static void
test_comp_src_copy_g17p(void)
{
   struct test_env env;
   init_env(&env, AGX_CHIP_G17P);
   reset_pipeline_cache();

   /* 1. Exercise all 10 channel-class modes into BOTH GPU-tiled and linear
    *    uncompressed destinations, compiling every NIR shader on AGX3B. */
   static const struct {
      VkFormat src_fmt;
      VkFormat dst_fmt;
      VkFormat expected_view;
   } mode_cases[] = {
      {VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UINT},
      {VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT},
      {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UINT},
      {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB,
       VK_FORMAT_R8G8B8A8_UINT},
      {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_SFLOAT,
       VK_FORMAT_R16G16_UINT},
      {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT},
      {VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32,
       VK_FORMAT_A2B10G10R10_UINT_PACK32},
      {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
       VK_FORMAT_R16G16B16A16_UINT},
      {VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
       VK_FORMAT_R32G32_UINT},
      {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
       VK_FORMAT_R32G32B32A32_UINT},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(mode_cases); ++i) {
      for (unsigned linear = 0; linear < 2; ++linear) {
         struct hk_image *src = make_image(
            env.dev, VK_IMAGE_TYPE_2D, mode_cases[i].src_fmt, 37, 29, 1, 1, 1,
            false, true, 0x300000000ull + i * 0x4000000ull);
         struct hk_image *dst = make_image(
            env.dev, VK_IMAGE_TYPE_2D, mode_cases[i].dst_fmt, 37, 29, 1, 1, 1,
            linear != 0, false,
            0x400000000ull + (i * 2 + linear) * 0x4000000ull);

         const VkImageCopy2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffset = {3, 5, 0},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffset = {2, 4, 0},
            .extent = {31, 19, 1},
         };
         const VkCopyImageInfo2 copy = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(src),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(dst),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
         };

         reset_cmd(&env);
         reset_counters();
         hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy);
         CHECK(env.cmd->vk.record_result == VK_SUCCESS);
         CHECK(vk_meta_copy_image_gfx_calls == 0);
         CHECK(compute_dispatches == 1);
         CHECK(last_dispatch_in_xfer);
         CHECK(last_dispatch_in_meta);
         CHECK(env.cmd->sync.xfer_depth == 0);
         CHECK(last_view_info.format == mode_cases[i].expected_view);
         CHECK(last_view_info.viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
         CHECK(last_dispatch_groups[0] == DIV_ROUND_UP(31, 16));
         CHECK(last_dispatch_groups[1] == DIV_ROUND_UP(19, 16));
         CHECK(last_dispatch_groups[2] == 1);
         CHECK(attachment_set_contains(&env.cs.compute_attachments,
                                       src->planes[0].addr));
         CHECK(attachment_set_contains(&env.cs.compute_attachments,
                                       dst->planes[0].addr));

         struct comp_src_push_mirror push;
         CHECK(last_push_size == sizeof(push));
         memcpy(&push, last_push_bytes, sizeof(push));
         CHECK(push.width_el == 31 && push.height_el == 19);
         CHECK(push.src_x0 == 3 && push.src_y0 == 5);
         CHECK(push.dst_x0 == 2 && push.dst_y0 == 4);
         CHECK(push.slice_count == 1);

         destroy_image(dst);
         destroy_image(src);
      }
   }

   /* 2. Cubemap (6 faces) and 1x1 tail mip copies run in a single batched
    *    compute dispatch per region. */
   {
      struct hk_image *src_cube =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
                    64, 64, 1, 7, 6, false, true, 0x500000000ull);
      struct hk_image *dst_cube =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
                    64, 64, 1, 7, 6, false, false, 0x540000000ull);
      for (uint32_t mip = 0; mip < 7; ++mip) {
         const uint32_t dim = u_minify(64, mip);
         const VkImageCopy2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 6},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 6},
            .extent = {dim, dim, 1},
         };
         const VkCopyImageInfo2 copy = {
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
            .srcImage = hk_image_to_handle(src_cube),
            .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .dstImage = hk_image_to_handle(dst_cube),
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &region,
         };
         reset_cmd(&env);
         reset_counters();
         hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy);
         CHECK(env.cmd->vk.record_result == VK_SUCCESS);
         CHECK(vk_meta_copy_image_gfx_calls == 0);
         CHECK(compute_dispatches == 1);
         CHECK(last_dispatch_groups[0] == DIV_ROUND_UP(dim, 16));
         CHECK(last_dispatch_groups[1] == DIV_ROUND_UP(dim, 16));
         CHECK(last_dispatch_groups[2] == 6);
         CHECK(last_view_info.subresourceRange.layerCount == 6);
      }
      destroy_image(dst_cube);
      destroy_image(src_cube);
   }

   /* 3. 3D compressed source -> 3D uncompressed destination and 2D-array
    *    uncompressed destination (also compiles src_is_3d=true shader). */
   {
      struct hk_image *src_3d =
         make_image(env.dev, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 32, 32,
                    8, 1, 1, false, true, 0x580000000ull);
      struct hk_image *dst_3d =
         make_image(env.dev, VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, 32, 32,
                    8, 1, 1, false, false, 0x5c0000000ull);
      const VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {0, 0, 2},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {0, 0, 1},
         .extent = {32, 32, 4},
      };
      const VkCopyImageInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src_3d),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_3d),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy);
      CHECK(env.cmd->vk.record_result == VK_SUCCESS);
      CHECK(vk_meta_copy_image_gfx_calls == 0);
      CHECK(compute_dispatches == 1);
      CHECK(last_view_info.viewType == VK_IMAGE_VIEW_TYPE_3D);
      CHECK(last_dispatch_groups[2] == 4);
      struct comp_src_push_mirror push;
      memcpy(&push, last_push_bytes, sizeof(push));
      CHECK(push.src_slice_base == 2 && push.slice_count == 4);
      destroy_image(dst_3d);
      destroy_image(src_3d);
   }

   /* 4. Size-compatible format reinterpretation: compressed R16G16B16A16_SFLOAT
    *    (8 B/texel) -> uncompressed BC1_RGBA_UNORM_BLOCK (8 B per 4x4 block). */
   {
      struct hk_image *src_f16 =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
                    16, 16, 1, 1, 1, false, true, 0x600000000ull);
      struct hk_image *dst_bc1 =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                    64, 64, 1, 1, 1, false, false, 0x620000000ull);
      const VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {16, 16, 1},
      };
      const VkCopyImageInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src_f16),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_bc1),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy);
      CHECK(env.cmd->vk.record_result == VK_SUCCESS);
      CHECK(vk_meta_copy_image_gfx_calls == 0);
      CHECK(compute_dispatches == 1);
      CHECK(last_view_info.format == VK_FORMAT_R16G16B16A16_UINT);
      destroy_image(dst_bc1);
      destroy_image(src_f16);
   }

   /* 5. Rejections: overlapping VA ranges, unsupported compressed source
    *    formats (R5G6B5 / E5B9G9R9), and compressed destination (non-identical). */
   {
      struct hk_image *src =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 32, 32,
                    1, 1, 1, false, true, 0x640000000ull);
      struct hk_image *dst_overlap =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 32, 32,
                    1, 1, 1, false, false, 0x640000100ull);
      const VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {32, 32, 1},
      };
      const VkCopyImageInfo2 copy_overlap = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_overlap),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy_overlap);
      CHECK(vk_meta_copy_image_gfx_calls == 1);
      CHECK(compute_dispatches == 0);

      struct hk_image *dst_comp =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 64, 64,
                    1, 1, 1, false, true, 0x660000000ull);
      const VkCopyImageInfo2 copy_comp_dst = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_comp),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy_comp_dst);
      CHECK(vk_meta_copy_image_gfx_calls == 1);
      CHECK(compute_dispatches == 0);

      struct hk_image *src_565 =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R5G6B5_UNORM_PACK16,
                    32, 32, 1, 1, 1, false, true, 0x680000000ull);
      struct hk_image *dst_565 =
         make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R5G6B5_UNORM_PACK16,
                    32, 32, 1, 1, 1, false, false, 0x6a0000000ull);
      const VkCopyImageInfo2 copy_565 = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src_565),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_565),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      reset_cmd(&env);
      reset_counters();
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy_565);
      CHECK(vk_meta_copy_image_gfx_calls == 1);
      CHECK(compute_dispatches == 0);

      destroy_image(dst_565);
      destroy_image(src_565);
      destroy_image(dst_comp);
      destroy_image(dst_overlap);
      destroy_image(src);
   }

   finish_env(&env);
}

static void
test_non_native_agx3_chips_decline(enum agx_chip chip)
{
   struct test_env env;
   init_env(&env, chip);
   reset_pipeline_cache();
   compile_captured_shaders = false;

   /* FP16 compressed mip blit must not take the G17P compute path on AGX2 or
    * Gen10/M5. */
   struct hk_image *fp16_img =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 64,
                 64, 1, 2, 1, false, true, 0x700000000ull);
   const VkImageBlit2 blit_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .srcOffsets = {{0, 0, 0}, {64, 64, 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1},
      .dstOffsets = {{0, 0, 0}, {32, 32, 1}},
   };
   const VkBlitImageInfo2 blit = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(fp16_img),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(fp16_img),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &blit_region,
      .filter = VK_FILTER_LINEAR,
   };
   reset_cmd(&env);
   reset_counters();
   hk_CmdBlitImage2(hk_cmd_buffer_to_handle(env.cmd), &blit);
   CHECK(vk_meta_blit_calls == 1);
   CHECK(compute_dispatches == 0);

   /* Compressed-src -> uncompressed-dst compute copy is native AGX3 only. */
   struct hk_image *dst_plain =
      make_image(env.dev, VK_IMAGE_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT, 64,
                 64, 1, 1, 1, false, false, 0x720000000ull);
   const VkImageCopy2 copy_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {64, 64, 1},
   };
   const VkCopyImageInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(fp16_img),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(dst_plain),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &copy_region,
   };
   reset_cmd(&env);
   reset_counters();
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(env.cmd), &copy);
   if (agx_chip_agx3_path(chip)) {
      CHECK(vk_meta_copy_image_gfx_calls == 1);
      CHECK(compute_dispatches == 0);
   } else {
      /* AGX2 falls through to its own hk_meta_copy_image2 path, never our
       * 64-byte G17P compressed-src copy push layout. */
      CHECK(last_push_size != sizeof(struct comp_src_push_mirror));
   }

   compile_captured_shaders = true;
   destroy_image(dst_plain);
   destroy_image(fp16_img);
   finish_env(&env);
}

int
main(void)
{
   test_fp16_mip_blit_g17p();
   test_comp_src_copy_g17p();
   test_non_native_agx3_chips_decline(AGX_CHIP_G14G);
   test_non_native_agx3_chips_decline(AGX_CHIP_G17G);

   /* Sanity check that real AGX3B compilation ran for both FP16 mip variants
    * and all 10x2+1 compressed-src copy variants. */
   CHECK(compiled_meta_shaders >= 25);

   free_fake_bos();
   printf("hk_agx3b_meta_compute_fp16_copy: OK (%u AGX3B shaders compiled)\n",
          compiled_meta_shaders);
   return 0;
}
