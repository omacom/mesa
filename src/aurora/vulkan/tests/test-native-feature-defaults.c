/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_tilebuffer.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_private.h"
#include "hk_queue.h"
#include "hk_shader.h"
#include "hk_nir_lower_mesh.h"
#include "vk_graphics_state.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static void
test_zls_depth_only(void)
{
   static_assert(DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY == (1ULL << 58),
                 "DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY matches kernel UAPI");

   static const struct {
      enum agx_chip chip;
      uint64_t features;
      bool enabled;
   } devices[] = {
      {AGX_CHIP_G15G, 0, false},
      {AGX_CHIP_G15G, DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY, true},
      {AGX_CHIP_G15S, 0, false},
      {AGX_CHIP_G15S, DRM_ASAHI_FEATURE_RAY_QUERY_RESOURCES, false},
      {AGX_CHIP_G15S, DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY, true},
      {AGX_CHIP_G15C, 0, false},
      {AGX_CHIP_G15C, DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY, true},
      {AGX_CHIP_G16G, 0, false},
      {AGX_CHIP_G16G, DRM_ASAHI_FEATURE_RAY_QUERY_RESOURCES, false},
      {AGX_CHIP_G16G, DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY, true},
      {AGX_CHIP_G17P, 0, true},
      {AGX_CHIP_G17S, 0, true},
      {AGX_CHIP_G18G, 0, true},
   };
   static const struct {
      bool eligible, no_depth, stencil, color, writes_memory;
      unsigned sample_size_B, samples;
   } passes[] = {
      {.samples = 1, .eligible = true},
      {.samples = 1, .no_depth = true},
      {.samples = 1, .stencil = true},
      /* A spilled colour attachment can use zero tilebuffer bytes. */
      {.samples = 1, .color = true},
      {.samples = 1, .sample_size_B = 4},
      {.samples = 1, .writes_memory = true},
      {.samples = 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i) {
      const struct agx_device dev = {
         .chip = devices[i].chip,
         .params.features = devices[i].features,
      };
      for (unsigned j = 0; j < ARRAY_SIZE(passes); ++j) {
         const struct hk_cs cs = {
            .cr.depth.buffer = passes[j].no_depth ? 0 : 0x10000,
            .cr.stencil.buffer = passes[j].stencil ? 0x20000 : 0,
            .tib.logical_format[1] =
               passes[j].color ? PIPE_FORMAT_R8G8B8A8_UNORM : PIPE_FORMAT_NONE,
            .tib.sample_size_B = passes[j].sample_size_B,
            .m5_shader_writes_memory = passes[j].writes_memory,
         };
         struct drm_asahi_cmd_render cmd = {.samples = passes[j].samples};
         for (unsigned mask = 0; mask < 4; ++mask) {
            agx_pack(&cmd.zls_ctrl, ZLS_CONTROL, cfg) {
               cfg.z_load = (mask & 1) != 0;
               cfg.z_store = (mask & 2) != 0;
            }
            const uint64_t original = cmd.zls_ctrl;
            const bool expected =
               devices[i].enabled && passes[j].eligible && mask != 0;
            hk_apply_zls_depth_only(&dev, &cs, &cmd);
            assert(cmd.zls_ctrl == (original | expected));
         }
      }
   }
}

int
main(void)
{
   test_zls_depth_only();

   struct agx_device dev = {0};
   dev.chip = AGX_CHIP_G17P;
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(hk_g17p_rt_enabled(&dev));

   /* A stale environment from an older driver cannot hide an implemented
    * feature. Missing kernel support still must. */
   setenv("ASAHI_G17P_RT_DISABLE", "1", 1);
   assert(hk_g17p_rt_enabled(&dev));
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_g17p_rt_enabled(&dev));

   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                         DRM_ASAHI_FEATURE_BOUNDED_AS_BUILD;
   static const uint32_t g17p_ids[] = {0x6040, 0x6041, 0x8140};
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_ids); ++i) {
      dev.params.chip_id = g17p_ids[i];
      assert(hk_gen1_as_only_enabled(&dev));
      assert(!hk_g17p_rt_enabled(&dev));
   }
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_gen1_as_only_enabled(&dev));
   dev.chip = AGX_CHIP_G13G;
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(!hk_g17p_rt_enabled(&dev));
   assert(!hk_gen1_as_only_enabled(&dev));
   unsetenv("ASAHI_G17P_RT_DISABLE");

   /* G16G decides GEN1 ray tracing directly from kernel features. */
   dev = (struct agx_device){0};
   dev.chip = AGX_CHIP_G16G;
   dev.params.chip_id = 0x8132;
   dev.params.gpu_generation = 16;
   dev.params.gpu_variant = 'G';
   dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   assert(!hk_g17p_rt_enabled(&dev) && !hk_gen1_as_only_enabled(&dev) &&
          !hk_gen1_mesh_exposed(&dev));
   dev.params.features = HK_G17P_RT_KERNEL_FEATURES;
   assert(hk_g17p_rt_enabled(&dev) && !hk_gen1_mesh_exposed(&dev));
   dev.params.features = DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
   assert(hk_gen1_mesh_exposed(&dev) && !hk_g17p_rt_enabled(&dev));

   /* G15 parts (G15G, G15S, G15C) expose GEN1 mesh shaders iff the kernel
    * advertises DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT. */
   static const enum agx_chip g15_mesh_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(g15_mesh_chips); ++i) {
      dev = (struct agx_device){0};
      dev.chip = g15_mesh_chips[i];
      dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      assert(!hk_gen1_mesh_exposed(&dev));
      dev.params.features = DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
      assert(hk_gen1_mesh_exposed(&dev));
   }

   assert(!hk_m5_task_record(0));
   assert(hk_m5_task_record(DRM_ASAHI_FEATURE_TASK_MESH_STORAGE));

   /* requiredSubgroupSizeStages includes TASK/MESH for both GEN1 mesh chips
    * and M5 when the corresponding feature bit is enabled, and omits TASK on
    * M5 when meshShader is exposed without taskShader. */
   const VkShaderStageFlags task_and_mesh =
      VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
   static const enum agx_chip subgroup_mesh_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(subgroup_mesh_chips); ++i) {
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   false, false) == 0);
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   false, true) ==
             VK_SHADER_STAGE_MESH_BIT_EXT);
      assert(hk_required_subgroup_size_mesh_stages(subgroup_mesh_chips[i],
                                                   true, true) ==
             task_and_mesh);
   }
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G13G, true, true) == 0);
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G14X, true, true) == 0);
   assert(hk_required_subgroup_size_mesh_stages(AGX_CHIP_G18G, true, true) == 0);

   /* Application compute dispatch barrier elision defaults on for every chip
    * sharing the AGX3 CDM dispatch paths (G15, G16G/G17P HAL200, M5
    * G17G/G17S/G17C/G17D HAL300, and G18G), and off on AGX2. */
   static const enum agx_chip elide_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C,
      AGX_CHIP_G16G, AGX_CHIP_G17P,
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_elide_app_dispatch_barrier(elide_chips[i]));

   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G13G));
   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G14X));
   assert(!agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G15P));

   /* Dynamic attachment feedback loop state tracks the shared depth/stencil
    * twin and draw-time selection across native AGX3, M5, and G18G. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_feedback_loop_dynamic_state(elide_chips[i]));
   assert(agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G18G));
   assert(agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G13G));
   assert(agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G13X));
   assert(agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G14G));
   assert(agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G14X));
   assert(!agx_chip_has_feedback_loop_dynamic_state(AGX_CHIP_G15P));

   /* NIR-lowered VK_EXT_depth_clip_control is enabled across AGX2, native
    * AGX3, M5, and AGX3D (G18G). */
   assert(agx_chip_has_depth_clip_control(AGX_CHIP_G13G));
   assert(agx_chip_has_depth_clip_control(AGX_CHIP_G14X));
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_depth_clip_control(elide_chips[i]));
   assert(agx_chip_has_depth_clip_control(AGX_CHIP_G18G));

   /* VK_KHR_unified_image_layouts is enabled on native AGX3 (G15/G16/G17P),
    * M5 (G17G/S/C/D), G18G (M6), and G13G (M1); other AGX2 parts stay off
    * until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_unified_image_layouts(elide_chips[i]));
   assert(agx_chip_has_unified_image_layouts(AGX_CHIP_G18G));
   assert(agx_chip_has_unified_image_layouts(AGX_CHIP_G13G));
   assert(agx_chip_has_unified_image_layouts(AGX_CHIP_G13X));
   assert(agx_chip_has_unified_image_layouts(AGX_CHIP_G14G));
   assert(agx_chip_has_unified_image_layouts(AGX_CHIP_G14X));
   assert(!agx_chip_has_unified_image_layouts(AGX_CHIP_G15P));

   /* Shader-reconstructed packed 4:2:2 YCbCr and 10/12-bit plane UNORM range
    * normalization apply across native AGX3, M5, AGX3D (G18G), and
    * hardware-verified G13G (M1), keeping other AGX2 parts off. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_packed_ycbcr(elide_chips[i]));
   assert(agx_chip_has_packed_ycbcr(AGX_CHIP_G13G));
   assert(agx_chip_has_packed_ycbcr(AGX_CHIP_G13X));
   assert(agx_chip_has_packed_ycbcr(AGX_CHIP_G14G));
   assert(agx_chip_has_packed_ycbcr(AGX_CHIP_G14X));
   assert(!agx_chip_has_packed_ycbcr(AGX_CHIP_G15P));
   assert(agx_chip_has_packed_ycbcr(AGX_CHIP_G18G));

   /* AGX2 compute meta-copies map subsampled 4:2:2 packed formats to raw 32- or
    * 64-bit integer word formats matching each 2x1 block size, while retaining
    * existing compressed and plain format canonicalization. */
   static const struct {
      VkFormat format;
      enum pipe_format expected;
   } packed_copy_cases[] = {
      {VK_FORMAT_G8B8G8R8_422_UNORM, PIPE_FORMAT_R32_UINT},
      {VK_FORMAT_B8G8R8G8_422_UNORM, PIPE_FORMAT_R32_UINT},
      {VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16, PIPE_FORMAT_R32G32_UINT},
      {VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16, PIPE_FORMAT_R32G32_UINT},
      {VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16, PIPE_FORMAT_R32G32_UINT},
      {VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16, PIPE_FORMAT_R32G32_UINT},
      {VK_FORMAT_G16B16G16R16_422_UNORM, PIPE_FORMAT_R32G32_UINT},
      {VK_FORMAT_B16G16R16G16_422_UNORM, PIPE_FORMAT_R32G32_UINT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(packed_copy_cases); ++i) {
      enum pipe_format p_fmt = hk_format_to_pipe_format(packed_copy_cases[i].format);
      enum pipe_format canonical = hk_canonical_copy_format_pipe(p_fmt);
      assert(canonical == packed_copy_cases[i].expected);
      assert(ail_is_valid_pixel_format(canonical));
      assert(ail_pixel_format[canonical].renderable != PIPE_FORMAT_NONE);
      assert(util_format_get_blocksize(canonical) ==
             util_format_get_blocksize(p_fmt));
   }
   assert(hk_canonical_copy_format_pipe(PIPE_FORMAT_R8G8B8A8_UNORM) ==
          PIPE_FORMAT_R8G8B8A8_UINT);
   assert(hk_canonical_copy_format_pipe(PIPE_FORMAT_DXT1_RGBA) ==
          PIPE_FORMAT_R32G32_UINT);
   assert(hk_canonical_copy_format_pipe(PIPE_FORMAT_BPTC_RGBA_UNORM) ==
          PIPE_FORMAT_R32G32B32A32_UINT);

   /* VK_EXT_ycbcr_2plane_444_formats is enabled on native AGX3 (G15/G16/G17P),
    * M5 (G17G/S/C/D), G18G (M6), and G13G (M1); other AGX2 parts stay off
    * until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_ycbcr_2plane_444(elide_chips[i]));
   assert(agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G18G));
   assert(agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G13G));
   assert(agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G13X));
   assert(agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G14G));
   assert(agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G14X));
   assert(!agx_chip_has_ycbcr_2plane_444(AGX_CHIP_G15P));

   /* VK_EXT_ycbcr_image_arrays is enabled on native AGX3 (G15/G16/G17P),
    * M5 (G17G/S/C/D), G18G (M6), and G13G (M1); other AGX2 parts stay off
    * until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_ycbcr_image_arrays(elide_chips[i]));
   assert(agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G18G));
   assert(agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G13G));
   assert(agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G13X));
   assert(agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G14G));
   assert(agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G14X));
   assert(!agx_chip_has_ycbcr_image_arrays(AGX_CHIP_G15P));

   /* VK_KHR_maintenance7 separateDepthStencilAttachmentAccess relies on split
    * depth/stencil planes and per-aspect ZLS store elision across native AGX3,
    * M5, AGX3D (G18G), and hardware-verified G13G (M1), keeping unverified
    * AGX2 parts off. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_separate_ds_attachment_access(elide_chips[i]));
   assert(agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G18G));
   assert(agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G13G));
   assert(agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G13X));
   assert(agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G14G));
   assert(agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G14X));
   assert(!agx_chip_has_separate_ds_attachment_access(AGX_CHIP_G15P));

   /* Background programs skip spilled attachment clears on every AGX3 path
    * (including G18G), so hk_begin_rendering() must emit draw-based clears
    * for spilled attachments on those exact same chips. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i) {
      assert(hk_chip_clears_spilled_attachments_by_draw(elide_chips[i]));
      assert(hk_chip_prune_fragmentless_varyings(elide_chips[i]));
   }
   assert(hk_chip_clears_spilled_attachments_by_draw(AGX_CHIP_G18G));
   assert(hk_chip_prune_fragmentless_varyings(AGX_CHIP_G18G));
   assert(!hk_chip_clears_spilled_attachments_by_draw(AGX_CHIP_G13G));
   assert(!hk_chip_clears_spilled_attachments_by_draw(AGX_CHIP_G14X));
   assert(!hk_chip_clears_spilled_attachments_by_draw(AGX_CHIP_G15P));
   assert(!hk_chip_prune_fragmentless_varyings(AGX_CHIP_G13G));
   assert(!hk_chip_prune_fragmentless_varyings(AGX_CHIP_G14X));
   assert(!hk_chip_prune_fragmentless_varyings(AGX_CHIP_G15P));

   /* AGX3 path chips (native AGX3, M5, and G18G) and G13G derive border color
    * swizzling from the VkImageView without requiring a sampler component
    * mapping; other AGX2 chips stay false. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_border_color_swizzle_from_image(elide_chips[i]));
   assert(agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G18G));
   assert(agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G13G));
   assert(agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G13X));
   assert(agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G14G));
   assert(agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G14X));
   assert(!agx_chip_has_border_color_swizzle_from_image(AGX_CHIP_G15P));

   /* Multisampled storage images use the AGX2 PBE words 4/5 or Gen9/Gen10
    * linear buffer PBE and tile-geometry sideband on AGX3 path chips (native
    * AGX3, M5, and G18G) and G13G (M1); other AGX2 chips stay off until
    * qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_storage_image_multisample(elide_chips[i]));
   assert(agx_chip_has_storage_image_multisample(AGX_CHIP_G18G));
   assert(agx_chip_has_storage_image_multisample(AGX_CHIP_G13G));
   assert(agx_chip_has_storage_image_multisample(AGX_CHIP_G13X));
   assert(agx_chip_has_storage_image_multisample(AGX_CHIP_G14G));
   assert(agx_chip_has_storage_image_multisample(AGX_CHIP_G14X));
   assert(!agx_chip_has_storage_image_multisample(AGX_CHIP_G15P));

   /* VK_EXT_conditional_rendering is enabled on native AGX3 (G15/G16/G17P),
    * M5 (G17G/S/C/D), G18G (M6), and G13G (M1); other AGX2 parts stay off
    * until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_conditional_rendering(elide_chips[i]));
   assert(agx_chip_has_conditional_rendering(AGX_CHIP_G18G));
   assert(agx_chip_has_conditional_rendering(AGX_CHIP_G13G));
   assert(agx_chip_has_conditional_rendering(AGX_CHIP_G13X));
   assert(agx_chip_has_conditional_rendering(AGX_CHIP_G14G));
   assert(agx_chip_has_conditional_rendering(AGX_CHIP_G14X));
   assert(!agx_chip_has_conditional_rendering(AGX_CHIP_G15P));

   /* Vulkan 1.0 variableMultisampleRate splits attachmentless render control
    * streams when rasterizationSamples changes mid-pass. Exposed on AGX3 path
    * chips (native AGX3, M5, and G18G) and G13G; other AGX2 parts stay off
    * until hardware-verified on their boards. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_variable_multisample_rate(elide_chips[i]));
   assert(agx_chip_has_variable_multisample_rate(AGX_CHIP_G18G));
   assert(agx_chip_has_variable_multisample_rate(AGX_CHIP_G13G));
   assert(agx_chip_has_variable_multisample_rate(AGX_CHIP_G13X));
   assert(agx_chip_has_variable_multisample_rate(AGX_CHIP_G14G));
   assert(agx_chip_has_variable_multisample_rate(AGX_CHIP_G14X));
   assert(!agx_chip_has_variable_multisample_rate(AGX_CHIP_G15P));

   /* VK_EXT_memory_budget is enabled on native AGX3 (G15/G16/G17P), M5
    * (G17G/S/C/D), G18G (M6), and G13G (M1); other AGX2 parts stay off until
    * qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_memory_budget(elide_chips[i]));
   assert(agx_chip_has_memory_budget(AGX_CHIP_G18G));
   assert(agx_chip_has_memory_budget(AGX_CHIP_G13G));
   assert(agx_chip_has_memory_budget(AGX_CHIP_G13X));
   assert(agx_chip_has_memory_budget(AGX_CHIP_G14G));
   assert(agx_chip_has_memory_budget(AGX_CHIP_G14X));
   assert(!agx_chip_has_memory_budget(AGX_CHIP_G15P));

   /* VK_EXT_sample_locations::variableSampleLocations is enabled on native
    * AGX3, M5, and G13G; other AGX2 parts and G18G stay off. */
   static const enum agx_chip vsl_on[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G15S,
      AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S,
      AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vsl_on); ++i)
      assert(agx_chip_has_variable_sample_locations(vsl_on[i]));
   assert(agx_chip_has_variable_sample_locations(AGX_CHIP_G14X));
   assert(!agx_chip_has_variable_sample_locations(AGX_CHIP_G15P));
   assert(!agx_chip_has_variable_sample_locations(AGX_CHIP_G18G));

   /* G18G custom sample locations are gated on kernel feature bit 54 so older
    * G18G kernels that refuse non-default sample positions stay gated off. */
   static_assert(DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS == (1ULL << 54),
                 "DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS matches kernel UAPI");
   {
      struct agx_device g18_old = {
         .chip = AGX_CHIP_G18G,
         .params.features = 0,
      };
      struct agx_device g18_new = {
         .chip = AGX_CHIP_G18G,
         .params.features = DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS,
      };
      struct agx_device g15p_bit = {
         .chip = AGX_CHIP_G15P,
         .params.features = DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS,
      };
      assert(!hk_dev_has_sample_locations(&g18_old));
      assert(!hk_dev_has_variable_sample_locations(&g18_old));
      assert(hk_dev_has_sample_locations(&g18_new));
      assert(hk_dev_has_variable_sample_locations(&g18_new));
      assert(hk_dev_has_sample_locations(&g15p_bit));
      assert(!hk_dev_has_variable_sample_locations(&g15p_bit));
   }

   /* G18G layered 48-byte MSAA tile budget is gated on kernel feature bit 55
    * so older G18G kernels preserve 16-byte layouts (e.g. 2x RGB565 + RGBA8
    * packs as 6+6+4 = 16B under 32B/32 KiB instead of 8+8+4 -> 24B -> 48B). */
   static_assert(DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B == (1ULL << 55),
                 "DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B matches kernel UAPI");
   {
      struct agx_device g18_old = {
         .chip = AGX_CHIP_G18G,
         .params.features = 0,
      };
      struct agx_device g18_new = {
         .chip = AGX_CHIP_G18G,
         .params.features = DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B,
      };
      struct agx_device g17g_bit = {
         .chip = AGX_CHIP_G17G,
         .params.features = DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B,
      };
      assert(!hk_dev_has_g18_layered_msaa_48b(&g18_old));
      assert(hk_dev_has_g18_layered_msaa_48b(&g18_new));
      assert(!hk_dev_has_g18_layered_msaa_48b(&g17g_bit));
   }

   /* G18G precise final ZLS store elision (zls_precise) is gated on kernel
    * feature bit 56 so older G18G kernels without forced partial depth stores
    * retain forced depth stores on passes that may overflow TVB. */
   static_assert(DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE == (1ULL << 56),
                 "DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE matches kernel UAPI");
   {
      struct agx_device g18_old = {
         .chip = AGX_CHIP_G18G,
         .params.features = 0,
      };
      struct agx_device g18_new = {
         .chip = AGX_CHIP_G18G,
         .params.features = DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE,
      };
      struct agx_device g17g_bit = {
         .chip = AGX_CHIP_G17G,
         .params.features = DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE,
      };
      assert(!hk_dev_has_g18_partial_depth_store(&g18_old));
      assert(hk_dev_has_g18_partial_depth_store(&g18_new));
      assert(!hk_dev_has_g18_partial_depth_store(&g17g_bit));
   }
   {

      const enum pipe_format mixed_565[3] = {
         PIPE_FORMAT_R5G6B5_UNORM,
         PIPE_FORMAT_R5G6B5_UNORM,
         PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      for (unsigned samples = 2; samples <= 4; samples += 2) {
         struct agx_tilebuffer_layout old_tib =
            agx_build_tilebuffer_layout_resident(mixed_565, 3, samples, true,
                                                 32, 32768, 2048, 0);
         struct agx_tilebuffer_layout new_tib =
            agx_build_tilebuffer_layout_resident(mixed_565, 3, samples, true,
                                                 48, 98304, 2048, 0);
         assert(!agx_tilebuffer_spills(&old_tib) && old_tib.sample_size_B == 16);
         assert(!agx_tilebuffer_spills(&new_tib) && new_tib.sample_size_B == 24);
      }
   }

   /* Hardware ASTC HDR decode is enabled across AGX2, native AGX3, M5,
    * and AGX3D (G18G). */
   assert(agx_chip_has_astc_hdr(AGX_CHIP_G13G));
   assert(agx_chip_has_astc_hdr(AGX_CHIP_G14X));
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_astc_hdr(elide_chips[i]));
   assert(agx_chip_has_astc_hdr(AGX_CHIP_G18G));

   /* Kernel-feature-gated cumulative signals and sibling compute queues apply
    * uniformly across G16G, G17P, and M5 (G17G/G17S/G17C/G17D) without chip
    * forks. */
   const uint64_t sib_features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                                 DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                                 DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
   const enum agx_chip sib_chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S,
      AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sib_chips); ++i) {
      struct agx_device qdev = {
         .chip = sib_chips[i],
         .params.features = sib_features,
      };
      assert(hk_queue_uses_cumulative_signals(&qdev));
      assert(hk_queue_kernel_cumulative_supported(&qdev, true, false, 1));
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, true, 1));
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, false, 0));
      assert(hk_queue_sibling_compute_supported(&qdev, true));
      assert(!hk_queue_sibling_compute_supported(&qdev, false));

      qdev.is_virtio = true;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.is_virtio = false;

      qdev.debug = AGX_DBG_1QUEUE;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.debug = 0;

      /* A kernel that fans compute out itself gets no sibling queues. */
      qdev.params.features =
         sib_features | DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      assert(hk_queue_uses_cumulative_signals(&qdev));
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
      qdev.params.features = sib_features;

      qdev.params.features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                             DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
      assert(!hk_queue_kernel_cumulative_supported(&qdev, true, false, 1));
      assert(!hk_queue_sibling_compute_supported(&qdev, true));

      qdev.params.features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                             DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS;
      assert(!hk_queue_sibling_compute_supported(&qdev, true));
   }

   /* Legacy serialized AGX2 queues have exact_prior == false and never open
    * siblings (aurora_v2 AGX2 queues pass exact_prior == true and open
    * siblings); chips without INDEPENDENT_QUEUES (other than legacy G17P) stay
    * off. */
   struct agx_device g16_no_indep = {
      .chip = AGX_CHIP_G16G,
      .params.features = DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                         DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS,
   };
   assert(!hk_queue_uses_cumulative_signals(&g16_no_indep));
   assert(!hk_queue_sibling_compute_supported(&g16_no_indep, true));
   struct agx_device g13_dev = {
      .chip = AGX_CHIP_G13G,
      .params.features = sib_features,
   };
   assert(!hk_queue_sibling_compute_supported(&g13_dev, false));

   /* Memory scope on every compute and transfer dependency: an M5 device of
    * more than one die, where the scoped ordering record is grounded (the M5
    * Ultra). There it holds on a device through which no memory can alias;
    * one-die M5 devices keep the plain flush there. */
   static const struct {
      enum agx_chip chip;
      unsigned dies;
      bool scoped;
   } scope[] = {
      {AGX_CHIP_G17D, 2, true},  {AGX_CHIP_G17D, 1, false},
      {AGX_CHIP_G17G, 1, false}, {AGX_CHIP_G17S, 1, false},
      {AGX_CHIP_G17C, 1, false}, {AGX_CHIP_G17C, 2, false},
      {AGX_CHIP_G17P, 1, false}, {AGX_CHIP_G18G, 1, false},
      {AGX_CHIP_G16G, 1, false}, {AGX_CHIP_G13X, 2, false},
   };
   static struct hk_device hkdev;
   for (unsigned i = 0; i < ARRAY_SIZE(scope); ++i) {
      hkdev.dev.chip = scope[i].chip;
      hkdev.dev.params.num_dies = scope[i].dies;
      assert(agx_cdm_ordering_memory_scope(&hkdev.dev) == scope[i].scoped);
      if (!agx_chip_g17_m5(scope[i].chip))
         continue;
      hkdev.may_alias_memory = false;
      assert(hk_cdm_alias_scope(&hkdev) == scope[i].scoped);
      hkdev.may_alias_memory = true;
      assert(hk_cdm_alias_scope(&hkdev));
   }

   /* On devices without advancedBlendCoherentOperations (the default for
    * non-CTS workloads), static-equation pipelines must not have
    * CB_BLEND_ADVANCED forced dynamic: both pipeline fragment prelinking and
    * static blend_op restoration after a dynamic vkCmdSetColorBlendAdvancedEXT
    * rely on CB_BLEND_ADVANCED staying static unless COLOR_BLEND_ADVANCED_EXT
    * or COLOR_BLEND_EQUATION_EXT was requested dynamic. */
   for (unsigned coherent = 0; coherent < 2; ++coherent) {
      struct vk_device vdev = {0};
      vdev.enabled_features.advancedBlendCoherentOperations = coherent != 0;

      BITSET_DECLARE(dyn_static, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_static, NULL, &vdev);
      assert(!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
      assert(!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS));

      const VkDynamicState full_cb_states[] = {
         VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
         VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
         VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
      };
      const VkPipelineDynamicStateCreateInfo full_cb_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = ARRAY_SIZE(full_cb_states),
         .pDynamicStates = full_cb_states,
      };
      BITSET_DECLARE(dyn_full_cb, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_full_cb, &full_cb_info, &vdev);
      if (!coherent) {
         assert(BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
         assert(BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT));
      } else {
         assert(!BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
         assert(!BITSET_TEST(dyn_full_cb, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT));
      }

      /* Simulate P0 (dynamic COLOR_BLEND_ADVANCED_EXT, static CB_BLEND_EQUATIONS)
       * -> vkCmdSetColorBlendAdvancedEXT(MULTIPLY) -> bind P0 (preserves
       * MULTIPLY) -> bind P1 (ordinary static ADD pipeline, restores ADD). */
      const VkDynamicState adv_states[] = {
         VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT,
      };
      const VkPipelineDynamicStateCreateInfo adv_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = ARRAY_SIZE(adv_states),
         .pDynamicStates = adv_states,
      };
      BITSET_DECLARE(dyn_p0, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(dyn_p0, &adv_info, &vdev);
      assert(BITSET_TEST(dyn_p0, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED));
      assert(!BITSET_TEST(dyn_p0, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS));

      struct vk_dynamic_graphics_state cmd_dyn, p0_dyn, p1_dyn;
      vk_dynamic_graphics_state_init(&cmd_dyn);
      vk_dynamic_graphics_state_init(&p0_dyn);
      vk_dynamic_graphics_state_init(&p1_dyn);

      p0_dyn.cb.attachment_count = 1;
      p0_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_ADD;
      p0_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
      BITSET_SET(p0_dyn.set, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT);
      BITSET_SET(p0_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
      /* CB_BLEND_ADVANCED is dynamic in P0, so unset in p0_dyn.set. */

      p1_dyn.cb.attachment_count = 1;
      p1_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_ADD;
      p1_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_ADD;
      BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_ATTACHMENT_COUNT);
      BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
      if (!BITSET_TEST(dyn_static, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED))
         BITSET_SET(p1_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

      cmd_dyn.cb.attachment_count = 1;
      cmd_dyn.cb.attachments[0].color_blend_op = VK_BLEND_OP_MULTIPLY_EXT;
      cmd_dyn.cb.attachments[0].alpha_blend_op = VK_BLEND_OP_MULTIPLY_EXT;
      BITSET_SET(cmd_dyn.set, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED);

      vk_dynamic_graphics_state_copy(&cmd_dyn, &p0_dyn);
      assert(cmd_dyn.cb.attachments[0].color_blend_op == VK_BLEND_OP_MULTIPLY_EXT);
      assert(cmd_dyn.cb.attachments[0].alpha_blend_op == VK_BLEND_OP_MULTIPLY_EXT);

      vk_dynamic_graphics_state_copy(&cmd_dyn, &p1_dyn);
      assert(cmd_dyn.cb.attachments[0].color_blend_op == VK_BLEND_OP_ADD);
      assert(cmd_dyn.cb.attachments[0].alpha_blend_op == VK_BLEND_OP_ADD);
   }

   /* vulkanMemoryModelAvailabilityVisibilityChains is qualified on AGX3 path
    * chips (native AGX3, M5, and G18G) and G13G; other AGX2 parts stay off
    * until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_vmm_avail_vis_chains(elide_chips[i]));
   assert(agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G18G));
   assert(agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G13G));
   assert(agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G13X));
   assert(agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G14G));
   assert(agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G14X));
   assert(!agx_chip_has_vmm_avail_vis_chains(AGX_CHIP_G15P));

   /* VK_EXT_shader_atomic_float2 16-bit float atomics are qualified on AGX3
    * path chips (native AGX3, M5, and G18G) and G13G; other AGX2 parts stay
    * off until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_shader_atomic_float16(elide_chips[i]));
   assert(agx_chip_has_shader_atomic_float16(AGX_CHIP_G18G));
   assert(agx_chip_has_shader_atomic_float16(AGX_CHIP_G13G));
   assert(agx_chip_has_shader_atomic_float16(AGX_CHIP_G13X));
   assert(agx_chip_has_shader_atomic_float16(AGX_CHIP_G14G));
   assert(agx_chip_has_shader_atomic_float16(AGX_CHIP_G14X));
   assert(!agx_chip_has_shader_atomic_float16(AGX_CHIP_G15P));

   /* Sparse R32_SFLOAT image atomics are enabled on native AGX3, M5, G13G,
    * and G18G; other AGX2 parts stay off until qualified on hardware. */
   static const enum agx_chip sparse_f32_on[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G15S,
      AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S,
      AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sparse_f32_on); ++i)
      assert(agx_chip_has_sparse_image_float32_atomics(sparse_f32_on[i]));
   assert(agx_chip_has_sparse_image_float32_atomics(AGX_CHIP_G14X));
   assert(!agx_chip_has_sparse_image_float32_atomics(AGX_CHIP_G15P));

   /* dynamicRenderingLocalReadDepthStencilAttachments is qualified on AGX3
    * path chips (native AGX3, M5, and G18G) and G13G (M1); other AGX2 chips
    * stay off until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_local_read_depth_stencil(elide_chips[i]));
   assert(agx_chip_has_local_read_depth_stencil(AGX_CHIP_G18G));
   assert(agx_chip_has_local_read_depth_stencil(AGX_CHIP_G13G));
   assert(agx_chip_has_local_read_depth_stencil(AGX_CHIP_G13X));
   assert(agx_chip_has_local_read_depth_stencil(AGX_CHIP_G14G));
   assert(agx_chip_has_local_read_depth_stencil(AGX_CHIP_G14X));
   assert(!agx_chip_has_local_read_depth_stencil(AGX_CHIP_G15P));

   /* cooperativeMatrixRobustBufferAccess is qualified on AGX3 path chips
    * (native AGX3, M5, and G18G) and G13G (M1); other AGX2 chips stay off
    * until hardware-verified on their boards. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_cooperative_matrix_robust_buffer_access(elide_chips[i]));
   assert(agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G18G));
   assert(agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G13G));
   assert(agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G13X));
   assert(agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G14G));
   assert(agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G14X));
   assert(!agx_chip_has_cooperative_matrix_robust_buffer_access(AGX_CHIP_G15P));

   /* Robust cooperative matrix SSBO lowering must stay off when pipeline
    * storage-buffer robustness (or nullDescriptor) is active without the
    * cooperativeMatrixRobustBufferAccess feature enabled, so ordinary robust
    * workloads keep packed/vectorized matrix loads. */
   const struct vk_pipeline_robustness_state rs_disabled = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = false,
   };
   const struct vk_pipeline_robustness_state rs_rba = {
      .storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .null_storage_buffer_descriptor = false,
   };
   const struct vk_pipeline_robustness_state rs_rba2 = {
      .storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .null_storage_buffer_descriptor = true,
   };
   const struct vk_pipeline_robustness_state rs_null_only = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = true,
   };
   assert(!hk_cmat_robust_ssbo(false, &rs_disabled));
   assert(!hk_cmat_robust_ssbo(false, &rs_rba));
   assert(!hk_cmat_robust_ssbo(false, &rs_rba2));
   assert(!hk_cmat_robust_ssbo(false, &rs_null_only));
   assert(!hk_cmat_robust_ssbo(true, &rs_disabled));
   assert(hk_cmat_robust_ssbo(true, &rs_rba));
   assert(hk_cmat_robust_ssbo(true, &rs_rba2));
   assert(hk_cmat_robust_ssbo(true, &rs_null_only));

   /* VK_EXT_primitive_topology_list_restart::primitiveTopologyPatchListRestart
    * is enabled on AGX3 path chips (native AGX3, M5, and G18G) and G13G; other
    * AGX2 parts stay off until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_patch_list_restart(elide_chips[i]));
   assert(agx_chip_has_patch_list_restart(AGX_CHIP_G18G));
   assert(agx_chip_has_patch_list_restart(AGX_CHIP_G13G));
   assert(agx_chip_has_patch_list_restart(AGX_CHIP_G13X));
   assert(agx_chip_has_patch_list_restart(AGX_CHIP_G14G));
   assert(agx_chip_has_patch_list_restart(AGX_CHIP_G14X));
   assert(!agx_chip_has_patch_list_restart(AGX_CHIP_G15P));

   /* sparseResidency2Samples / sparseResidency4Samples are qualified on all
    * admitted GPUs (AGX2, native AGX3, M5, and G18G). */
   static const enum agx_chip sparse_msaa_on[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sparse_msaa_on); ++i)
      assert(agx_chip_has_sparse_residency_msaa(sparse_msaa_on[i]));

   assert(!agx_chip_has_sparse_residency_msaa(AGX_CHIP_G15P));

   /* stippledBresenhamLines and extendedDynamicState3LineStippleEnable are
    * enabled on native AGX3 (G15/G16/G17P), M5 (G17G/S/C/D), G18G (M6), and
    * G13G (M1); other AGX2 parts stay off until qualified on their hardware. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_line_stipple(elide_chips[i]));
   assert(agx_chip_has_line_stipple(AGX_CHIP_G18G));
   assert(agx_chip_has_line_stipple(AGX_CHIP_G13G));
   assert(agx_chip_has_line_stipple(AGX_CHIP_G13X));
   assert(agx_chip_has_line_stipple(AGX_CHIP_G14G));
   assert(agx_chip_has_line_stipple(AGX_CHIP_G14X));
   assert(!agx_chip_has_line_stipple(AGX_CHIP_G15P));

   /* 64-bit integer and float shared-memory atomics are enabled across all
    * admitted Apple Silicon chips (AGX2 and AGX3). */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i) {
      assert(agx_chip_has_shared_int64_atomics(elide_chips[i]));
      assert(agx_chip_has_shared_float64_atomics(elide_chips[i]));
   }
   assert(agx_chip_has_shared_int64_atomics(AGX_CHIP_G18G));
   assert(agx_chip_has_shared_int64_atomics(AGX_CHIP_G13G));
   assert(agx_chip_has_shared_int64_atomics(AGX_CHIP_G13X));
   assert(agx_chip_has_shared_int64_atomics(AGX_CHIP_G14G));
   assert(agx_chip_has_shared_int64_atomics(AGX_CHIP_G14X));
   assert(!agx_chip_has_shared_int64_atomics(AGX_CHIP_G15P));
   assert(!agx_chip_has_shared_int64_atomics(AGX_CHIP_UNKNOWN));
   assert(agx_chip_has_shared_float64_atomics(AGX_CHIP_G18G));
   assert(agx_chip_has_shared_float64_atomics(AGX_CHIP_G13G));
   assert(agx_chip_has_shared_float64_atomics(AGX_CHIP_G13X));
   assert(agx_chip_has_shared_float64_atomics(AGX_CHIP_G14G));
   assert(agx_chip_has_shared_float64_atomics(AGX_CHIP_G14X));
   assert(!agx_chip_has_shared_float64_atomics(AGX_CHIP_G15P));
   assert(!agx_chip_has_shared_float64_atomics(AGX_CHIP_UNKNOWN));

   /* G18G enables VK_EXT_descriptor_buffer only when the kernel advertises
    * DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH for spilling graphics shaders. */
   struct agx_device g18_db_off = {.chip = AGX_CHIP_G18G};
   struct agx_device g18_db_on = {
      .chip = AGX_CHIP_G18G,
      .params.features = DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH,
   };
   struct agx_device g17g_db = {.chip = AGX_CHIP_G17G};
   struct agx_device g13g_db = {.chip = AGX_CHIP_G13G};
   assert(!agx_has_descriptor_buffer(&g18_db_off));
   assert(agx_has_descriptor_buffer(&g18_db_on));
   assert(agx_has_descriptor_buffer(&g17g_db));
   assert(agx_has_descriptor_buffer(&g13g_db));

   /* storageInputOutput16 is enabled on AGX2, native AGX3, M5, and G18G. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i)
      assert(agx_chip_has_storage_input_output_16(elide_chips[i]));
   assert(agx_chip_has_storage_input_output_16(AGX_CHIP_G13G));
   assert(agx_chip_has_storage_input_output_16(AGX_CHIP_G18G));

   /* Standalone compute alternates and queue-level compute pair fusion are
    * enabled on AGX2, native AGX3, M5, and G18G. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i) {
      assert(hk_compute_alt_chip(elide_chips[i]));
      assert(hk_compute_pair_fusion_chip(elide_chips[i]));
   }
   assert(hk_compute_alt_chip(AGX_CHIP_G13G));
   assert(hk_compute_pair_fusion_chip(AGX_CHIP_G13G));
   assert(hk_compute_alt_chip(AGX_CHIP_G18G));
   assert(hk_compute_pair_fusion_chip(AGX_CHIP_G18G));

   /* Graphics uniform DMA is enabled on every AGX3 path chip (native AGX3, M5,
    * and G18G) and off on AGX2; graphics trimmed root uploads apply on both
    * AGX2 and AGX3 path chips. */
   for (unsigned i = 0; i < ARRAY_SIZE(elide_chips); ++i) {
      assert(hk_chip_gfx_uniform_dma(elide_chips[i]));
      assert(hk_chip_gfx_trimmed_root(elide_chips[i]));
      assert(hk_chip_raw_vbo_fetch(elide_chips[i]));
   }
   assert(hk_chip_gfx_uniform_dma(AGX_CHIP_G18G));
   assert(hk_chip_gfx_trimmed_root(AGX_CHIP_G18G));
   assert(hk_chip_raw_vbo_fetch(AGX_CHIP_G18G));
   assert(!hk_chip_gfx_uniform_dma(AGX_CHIP_G13G));
   assert(!hk_chip_gfx_uniform_dma(AGX_CHIP_G14X));
   assert(!hk_chip_raw_vbo_fetch(AGX_CHIP_G13G));
   assert(!hk_chip_raw_vbo_fetch(AGX_CHIP_G14X));
   assert(hk_chip_gfx_trimmed_root(AGX_CHIP_G13G));
   assert(hk_chip_gfx_trimmed_root(AGX_CHIP_G14X));

   /* Cooperative matrix FP16 accumulation is advertised only where the
    * compiler lowers it to a native FP16 accumulator (8x8 matmad, or 16x16
    * tiled from 8x8 when hardware GEMM16 is absent). */
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX2, false, 8));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3B, false, 8));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3B, false, 16));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3D, false, 8));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3D, false, 16));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3C, true, 8));
   assert(!hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3C, true, 16));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3C, false, 8));
   assert(hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_AGX3C, false, 16));
   assert(!hk_cmat_has_native_f16_accum(AGX_ISA_ENCODING_UNKNOWN, false, 8));

   /* G16G (M4) shares AGX3B ISA + HAL200 CS with G17P, while event-wait GPU
    * polling stays G17P-only and VDM indirect index bounds cover all AGX3
    * path chips (including G17D per agx_chip_vdm_indirect_index_bounds). */
   assert(agx_chip_isa_encoding(AGX_CHIP_G16G) == AGX_ISA_ENCODING_AGX3B);
   assert(agx_chip_isa_encoding(AGX_CHIP_G17P) == AGX_ISA_ENCODING_AGX3B);
   assert(agx_chip_isa_encoding(AGX_CHIP_G15S) == AGX_ISA_ENCODING_AGX3B);
   assert(agx_chip_isa_encoding(AGX_CHIP_G17G) == AGX_ISA_ENCODING_AGX3C);
   assert(agx_chip_native_hal200(AGX_CHIP_G16G));
   assert(agx_chip_native_hal200(AGX_CHIP_G17P));
   assert(!agx_chip_native_hal200(AGX_CHIP_G15S));
   assert(!agx_chip_native_hal200(AGX_CHIP_G17G));
   assert(hk_chip_event_wait_polls(AGX_CHIP_G17P));
   assert(!hk_chip_event_wait_polls(AGX_CHIP_G16G));
   assert(!hk_chip_event_wait_polls(AGX_CHIP_G15S));
   assert(!hk_chip_event_wait_polls(AGX_CHIP_G15C));
   assert(!hk_chip_event_wait_polls(AGX_CHIP_G17G));
   assert(!hk_chip_event_wait_polls(AGX_CHIP_G18G));
   assert(agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G16G));
   assert(agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G17P));
   assert(agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G15S));
   assert(agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G17S));
   assert(agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G17D));
   assert(!agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G13G));

   /* Ordered tile reduction uses native AGX3 simdbfly shuffles (AGX3B/C/D). */
   assert(hk_encoding_uses_ordered_tile_reduction(AGX_ISA_ENCODING_AGX3B));
   assert(hk_encoding_uses_ordered_tile_reduction(AGX_ISA_ENCODING_AGX3C));
   assert(hk_encoding_uses_ordered_tile_reduction(AGX_ISA_ENCODING_AGX3D));
   assert(!hk_encoding_uses_ordered_tile_reduction(AGX_ISA_ENCODING_AGX2));
   assert(!hk_encoding_uses_ordered_tile_reduction(AGX_ISA_ENCODING_UNKNOWN));

   puts("native feature defaults: ok");
   return 0;
}
