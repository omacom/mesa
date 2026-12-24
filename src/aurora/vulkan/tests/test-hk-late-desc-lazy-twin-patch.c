/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify late-sampled-descriptor (UPDATE_AFTER_BIND / VK_EXT_descriptor_buffer)
 * lazy custom-border and image-view minLod twin compilation plus submit-time
 * command-buffer patching across AGX2 (G14G), native AGX3 (G17P), and M5 (G17S):
 *
 *  1. Before any custom-border sampler or minLod > base image view exists,
 *     late-descriptor CS/VS/FS shaders compile the fast non-emulating twin
 *     (late_desc_lazy_twin == true, zero border/minLod instruction bloat).
 *  2. Recording direct + indirect compute dispatches (including G17P fast
 *     direct-dispatch inline path) BEFORE flipping border_emulation /
 *     min_lod_emulation_mask records exact CDM patch sites; submit-time
 *     hk_submit_patch_lazy_twin_sites() is a no-op until a flag flips, then
 *     cleanly patches every recorded CDM record to the emulating twin's new
 *     program VA / USC address while preserving indirect mode/address words.
 *  3. Simultaneous-use double submit is idempotent (no second patch / pack_gen
 *     bump), and incremental border -> border+minLod upgrades patch cleanly.
 *  4. Graphics VS (AGX2_VDM_VS, AGX3_VDM_VS) and FS (LEGACY_PPP_FS,
 *     HAL200_PPP_FS, HAL300_PPP_FS) patch sites upgrade cleanly on flip.
 *  5. Edge cases: alias_host_wait (vkCmdWaitEvents) eager full patch,
 *     hk_cs_merge_cdm_until() CDM patch-site relocation, and
 *     hk_api_shader_destroy() refcount safety (zero UAF).
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_queue.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo_slot {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_bo_slot fake_bos[512];
static unsigned fake_bo_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      free(fake_bos[i].data);
      fake_bos[i].data = NULL;
   }
   fake_bo_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size, enum agx_bo_flags flags)
{
   CHECK(fake_bo_next < ARRAY_SIZE(fake_bos));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_bo_slot *slot = &fake_bos[fake_bo_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   /* Keep LOW_VA / USC BOs within 32-bit offset from shader_base so both AGX2
    * agx_usc_addr() and AGX3 48-bit Ioto VAs stay valid. */
   const uint64_t base =
      (flags & (AGX_BO_LOW_VA | AGX_BO_EXEC)) ? dev->shader_base
                                              : dev->shader_base + 0x20000000ull;
   slot->va.addr = base + 0x100000ull + (uint64_t)fake_bo_next * 0x40000ull;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   slot->bo.flags = flags;
   /* Hold a fixture reference until free_fake_bos() releases storage. */
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size, AGX_BO_EXEC | AGX_BO_LOW_VA);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   return alloc_fake_bo(dev, size, flags);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   (void)dev;
   return VK_SUCCESS;
}

static struct hk_descriptor_set_layout *
create_late_sampler_layout(struct hk_physical_device *pdev,
                           VkDescriptorSetLayoutCreateFlags set_flags,
                           VkDescriptorBindingFlags binding_flags)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.flags = set_flags;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
   layout->has_update_after_bind = binding_flags != 0;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = binding_flags,
      .array_size = 1,
      .offset = 0,
      .stride = stride,
   };
   return layout;
}

static nir_shader *
build_sampled_2d_compute_shader_wg(uint16_t wg_x, uint16_t wg_y, uint16_t wg_z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late desc lazy twin cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = wg_y;
   b.shader->info.workgroup_size[2] = wg_z;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, tid, tid)), 0.0625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *addr = nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)), 1);
   return b.shader;
}

static nir_shader *
build_sampled_2d_compute_shader(void)
{
   return build_sampled_2d_compute_shader_wg(32, 1, 1);
}

static nir_shader *
build_sampled_2d_vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "late desc lazy twin vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, vid, vid)), 0.125f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_var(&b, pos, &txl->def, 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "late desc lazy twin fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_var(&b, out, &txl->def, 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .next_stage_mask =
         stage == MESA_SHADER_VERTEX ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

struct patch_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_bo *sampler_bo;
   struct agx_bo *ioto_bo;
   struct agx_bo *main_bo;
   struct agx_bo *root_bo;
   struct agx_bo *usc_bo;
   struct agx_bo *cdm_bo;
   struct agx_bo *vdm_bo;
   struct hk_cs cs;
   struct hk_cs gfx_cs;
};

static void
fixture_init(struct patch_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.app_info.api_version = VK_API_VERSION_1_4;
   f->inst.vk.alloc = *vk_default_allocator();
   f->inst.drirc.misc.image_view_min_lod = true;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.dev.shader_base = shader_base;
   f->pdev.dev.params.num_clusters_total = 1;
   f->pdev.dev.params.num_cores_per_cluster = 10;
   f->pdev.dev.params.core_masks[0] = 0x3ff;
   if (agx_chip_g17_m5(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }
   if (agx_chip_is_agx3d(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH;
   }
   if (agx_chip_native_g15(chip))
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   f->pdev.vk.properties.subgroupSize = 32;
   f->pdev.vk.properties.minSubgroupSize = 32;
   f->pdev.vk.properties.maxSubgroupSize = 32;
   f->pdev.vk.properties.subgroupSupportedOperations = 0x1ff;
   f->pdev.vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT |
      VK_SHADER_STAGE_FRAGMENT_BIT;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;
   f->pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   memset(&f->pdev.vk.supported_features, 1,
          sizeof(f->pdev.vk.supported_features));
   memset(&f->pdev.vk.supported_extensions, 1,
          sizeof(f->pdev.vk.supported_extensions));

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.shader_ops = &hk_device_shader_ops;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.robustness_state = vk_robustness_disabled;
   f->dev.vk.enabled_features.customBorderColors = true;
   f->dev.vk.enabled_features.customBorderColorWithoutFormat = true;
   f->dev.vk.enabled_features.minLod = true;
   f->dev.vk.enabled_features.descriptorBuffer = true;
   f->dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      true;
   f->dev.dev = f->pdev.dev;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.scratch.lock, mtx_plain);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.vs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.fs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.cs);
   simple_mtx_init(&f->dev.lazy_twin_patch_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
   hk_cmd_pending_init(&f->dev);

   f->sampler_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->dev.next_pack_gen = 1;
   f->cmd.pack_gen = 1;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_sites, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_minmax_uab_sets, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->cdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->vdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = f->ioto_bo,
      .map = f->ioto_bo->_map,
      .base = f->ioto_bo->va->addr,
      .capacity = f->ioto_bo->size,
   };
   f->cmd.uploader.main = (struct hk_uploader){
      .map = f->main_bo->_map,
      .base = f->main_bo->va->addr,
      .capacity = f->main_bo->size,
   };
   list_inithead(&f->cmd.uploader.main.bos);
   f->cmd.uploader.root = (struct hk_uploader){
      .map = f->root_bo->_map,
      .base = f->root_bo->va->addr,
      .capacity = f->root_bo->size,
   };
   list_inithead(&f->cmd.uploader.root.bos);
   f->cmd.uploader.usc = (struct hk_uploader){
      .map = f->usc_bo->_map,
      .base = f->usc_bo->va->addr,
      .capacity = f->usc_bo->size,
   };
   list_inithead(&f->cmd.uploader.usc.bos);

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   util_dynarray_init(&f->cs.pending_indirect, NULL);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.cs = &f->cs;

   f->gfx_cs.cmd = &f->cmd;
   f->gfx_cs.type = HK_CS_VDM;
   f->gfx_cs.start = f->vdm_bo->_map;
   f->gfx_cs.current = f->vdm_bo->_map;
   f->gfx_cs.end = (uint8_t *)f->vdm_bo->_map + f->vdm_bo->size;
   f->gfx_cs.chunk.cpu = f->vdm_bo->_map;
   f->gfx_cs.chunk.gpu = f->vdm_bo->va->addr;
   util_dynarray_init(&f->gfx_cs.render_resources, NULL);
   list_addtail(&f->gfx_cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.gfx = &f->gfx_cs;
}

static void
fixture_finish(struct patch_fixture *f)
{
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   util_dynarray_fini(&f->cmd.lazy_twin_sites);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   util_dynarray_fini(&f->gfx_cs.render_resources);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.lazy_twin_patch_lock);
   simple_mtx_destroy(&f->dev.scratch.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free_fake_bos();
}

static uint64_t
decode_agx3_cdm_program_va(const uint8_t *rec)
{
   uint32_t w1, w2;
   memcpy(&w1, rec + 4, 4);
   memcpy(&w2, rec + 8, 4);
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   return (((uint64_t)(w1 >> 22) & 0x3ffu) << 38) | ((uint64_t)w2 << 6);
}

static void
test_compute_end_to_end(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compile with both border and minLod active. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *eager = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned eager_instrs = hk_only_variant(eager)->b.info.stats.instrs;

   /* Compile with device flags = 0: must get fast non-emulating lazy twin. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned fast_instrs = hk_only_variant(cs_api)->b.info.stats.instrs;
   CHECK(cs_api->late_desc_lazy_twin);
   CHECK(cs_api->lazy_twin_ref != NULL);
   CHECK(cs_api->border_source != NULL);
   CHECK(cs_api->min_lod_source != NULL);
   CHECK(!cs_api->border_emulating && !cs_api->min_lod_emulating);
   CHECK(fast_instrs < eager_instrs);

   /* Bind shader + descriptor set buffer address and record TWO direct
    * dispatches (exercising steady-state fast direct dispatch on G17P) plus
    * an indirect dispatch BEFORE any custom-border sampler or minLod view. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 8, 1, 1);

   /* Also record an indirect dispatch (local mode so G17P doesn't need a
    * precompiled grid helper shader in this standalone fixture). */
   struct agx_grid ind = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x76000000),
   };
   struct hk_shader *cs_s = hk_only_variant(cs_api);
   struct agx_workgroup wg =
      agx_workgroup(cs_s->b.info.workgroup_size[0],
                    cs_s->b.info.workgroup_size[1],
                    cs_s->b.info.workgroup_size[2]);
   struct agx_ptr g18_ind_tmpl = {0};
   if (agx_chip_g17_m5(chip)) {
      hk_dispatch_m5_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else if (agx_chip_is_agx3d(chip)) {
      /* Standalone fixture has no precompiled libagx_g18_indirect_launch
       * helper; seed a 48-byte G18G indirect template (matching
       * hk_g18_emit_indirect_launch()) and register its INDIRECT site. */
      g18_ind_tmpl = hk_pool_alloc(&f->cmd, 48, 16);
      CHECK(g18_ind_tmpl.cpu != NULL);
      memcpy(g18_ind_tmpl.cpu, f->cs.start, 40);
      uint32_t w0 = 0;
      memcpy(&w0, g18_ind_tmpl.cpu, sizeof(w0));
      w0 = util_cpu_to_le32(util_le32_to_cpu(w0) | UINT32_C(0x10000000));
      memcpy(g18_ind_tmpl.cpu, &w0, sizeof(w0));
      struct hk_lazy_twin_site ind_site = {
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT,
         .ref = cs_api->lazy_twin_ref,
         .cs = &f->cs,
         .record = g18_ind_tmpl.cpu,
         .needs_border = cs_api->border_source != NULL,
         .needs_minmax = cs_api->minmax_source != NULL,
         .lod_bias_trigger_mask = cs_api->lod_bias_source ? cs_api->lod_bias_trigger_mask : 0,
         .needs_long_texel = cs_api->long_texel_source != NULL,
         .min_lod_unemulated_mask =
            cs_api->min_lod_source
               ? (cs_api->min_lod_candidate_mask &
                  ~cs_api->min_lod_emulated_mask)
               : 0,
         .root_gpu = f->cmd.state.cs.descriptors.uploaded_root.gpu,
         .root_cpu = f->cmd.state.cs.descriptors.uploaded_root.cpu,
         .root_size = f->cmd.state.cs.descriptors.uploaded_root_size,
         .comp = {
            .local_size = {wg.x, wg.y, wg.z},
            .cdm_mode = (uint8_t)ind.mode,
         },
      };
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &ind_site);
   } else if (agx_chip_native_agx3(chip)) {
      hk_dispatch_g17p_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else {
      f->cs.last_agx2_cdm_launch = NULL;
      hk_dispatch_with_local_size(&f->cmd, &f->cs, cs_s, ind, wg);
      CHECK(f->cs.last_agx2_cdm_launch != NULL);
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX2_CDM,
         .ref = cs_api->lazy_twin_ref,
         .cs = &f->cs,
         .record = f->cs.last_agx2_cdm_launch,
         .needs_border = true,
         .min_lod_unemulated_mask =
            cs_api->min_lod_candidate_mask & ~cs_api->min_lod_emulated_mask,
         .root_gpu = f->cmd.state.cs.descriptors.uploaded_root.gpu,
         .root_cpu = f->cmd.state.cs.descriptors.uploaded_root.cpu,
         .root_size = f->cmd.state.cs.descriptors.uploaded_root_size,
         .comp = {
            .local_size = {wg.x, wg.y, wg.z},
            .cdm_mode = (uint8_t)ind.mode,
         },
      };
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   }

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const unsigned n_sites =
      util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                 struct hk_lazy_twin_site);
   CHECK(n_sites == 3);
   CHECK(f->cs.lazy_twin_sites == 3);
   CHECK(f->cmd.lazy_twin_needs_border);
   CHECK((f->cmd.lazy_twin_min_lod_mask & min_lod_2d_float) != 0);

   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   uint8_t before[3][40];
   for (unsigned i = 0; i < 3; ++i)
      memcpy(before[i], sites[i].record, 40);

   /* Submitting before any custom-border sampler or minLod view is a no-op. */
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(before[i], sites[i].record, 40) == 0);

   /* Simulate vkCreateSampler(CUSTOM_BORDER) AFTER CB recording. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) == 0);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   CHECK(f->cmd.lazy_twin_bos.size > 0);

   uint8_t after_border[3][40];
   for (unsigned i = 0; i < 3; ++i) {
      memcpy(after_border[i], sites[i].record, 40);
      if (agx_chip_is_agx2(chip)) {
         /* AGX2: word 1 (USC pipeline addr) must point to new patch BO. */
         CHECK(memcmp(before[i] + 4, after_border[i] + 4, 4) != 0);
      } else {
         /* AGX3/M5: decoded Ioto program VA must move to new patch BO. */
         const uint64_t va_before = decode_agx3_cdm_program_va(before[i]);
         const uint64_t va_after = decode_agx3_cdm_program_va(after_border[i]);
         CHECK(va_before != 0 && va_after != 0 && va_after != va_before);
         if (sites[i].kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT) {
            /* Mode bits (top 5 bits of word 0) and indirect pointer words 4..5
             * must remain intact. */
            uint32_t w0_b, w0_a;
            memcpy(&w0_b, before[i], 4);
            memcpy(&w0_a, after_border[i], 4);
            CHECK((util_le32_to_cpu(w0_b) & ~UINT32_C(0x07ffffff)) ==
                  (util_le32_to_cpu(w0_a) & ~UINT32_C(0x07ffffff)));
            CHECK(memcmp(before[i] + 16, after_border[i] + 16, 8) == 0);
         }
      }
   }

   /* Second submit of an already-patched CB is idempotent (no redundant
    * re-patch). */
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(after_border[i], sites[i].record, 40) == 0);

   /* Later vkCreateImageView(minLod > 0) upgrades the already-patched CB. */
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK((p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) &
          min_lod_2d_float) == min_lod_2d_float);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
   for (unsigned i = 0; i < 3; ++i) {
      if (agx_chip_is_agx2(chip)) {
         CHECK(memcmp(after_border[i] + 4, sites[i].record + 4, 4) != 0);
      } else {
         CHECK(decode_agx3_cdm_program_va(after_border[i]) !=
               decode_agx3_cdm_program_va(sites[i].record));
      }
   }

   /* Verify the resolved border+minLod twin matches the eager instruction count. */
   struct hk_api_shader *resolved =
      hk_resolve_emulation_twin(&f->dev, cs_api, false);
   CHECK(resolved && resolved->border_emulating && resolved->min_lod_emulating);
   CHECK(hk_only_variant(resolved)->b.info.stats.instrs == eager_instrs);

   if (agx_chip_is_agx3d(chip)) {
      CHECK(f->cs.g18_compute_resources.version == 2);
      CHECK(f->cs.g18_compute_resources.registers_16 >=
            hk_only_variant(resolved)->only_linked->b.nr_gprs);
      CHECK((f->cs.g18_compute_resources.flags & ((1u << 0) | (1u << 3))) ==
            ((1u << 0) | (1u << 3)));
   }

   fprintf(stderr,
           "chip %u CS late-desc lazy twin: fast=%u eager=%u (-%u instrs), "
           "patched 3 CDM sites OK\n",
           chip, fast_instrs, eager_instrs, eager_instrs - fast_instrs);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_graphics_vs_fs_patching(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};
   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compiles. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *vs_eager = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_eager = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_eager_instrs =
      vs_eager->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_eager_instrs =
      hk_fs_variant(fs_eager, 1)->b.info.stats.instrs;

   /* Compile VS & FS with device flags = 0 -> fast non-emulating twins. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_fast_instrs =
      vs_api->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_fast_instrs =
      hk_fs_variant(fs_api, 1)->b.info.stats.instrs;
   CHECK(vs_api->late_desc_lazy_twin && vs_api->lazy_twin_ref);
   CHECK(vs_api->border_source && vs_api->min_lod_source);
   CHECK(vs_fast_instrs < vs_eager_instrs);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->lazy_twin_ref);
   CHECK(fs_api->border_source && fs_api->min_lod_source);
   CHECK(fs_fast_instrs < fs_eager_instrs);

   /* Upload a valid graphics root table. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);

   /* Prepare initial VS and FS stream records and register patch sites. */
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));

   struct hk_lazy_twin_site vs_site = {
      .kind = agx_chip_is_agx2(chip) ? HK_LAZY_TWIN_SITE_AGX2_VDM_VS
                                     : HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         vs_api->min_lod_candidate_mask & ~vs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {
            .prolog = {
               .hw = true,
               .sw_index_size_B = 0,
            },
         },
         .use_only_linked = false,
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .provoking = 0,
         .primitive_id = false,
         .ordinary = true,
         .selector_valid = true,
         .selector = 0,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_is_agx2(chip)     ? HK_LAZY_TWIN_SITE_LEGACY_PPP_FS
            : agx_chip_hal300_path(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                         : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {
               .api_sample_mask = 0xff,
               .nr_samples = agx_chip_agx3_path(chip) ? 1 : 0,
            },
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = agx_chip_agx3_path(chip),
               .g17p_tile_formats = agx_chip_agx3_path(chip),
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .resource_counts = 0,
            .varying_table = 0,
            .stage_program = f->dev.dev.shader_base + 0x10000,
            .stage_program_template = 0,
            .flags = 0,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   uint8_t vs_before[sizeof(vs_rec)];
   uint8_t fs_before[sizeof(fs_rec)];
   memcpy(vs_before, vs_rec, sizeof(vs_rec));
   memcpy(fs_before, fs_rec, sizeof(fs_rec));

   /* Flip border_emulation = 1 and min_lod_emulation_mask, then patch. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   if (agx_chip_is_agx2(chip)) {
      CHECK(memcmp(vs_before, vs_rec, 8) != 0);
      CHECK(memcmp(fs_before, fs_rec, 8) != 0);
   } else if (agx_chip_hal300_path(chip)) {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      /* HAL300 PPP: bytes 0..11 untouched, bytes 12..23 (staging + pair)
       * patched cleanly. */
      CHECK(memcmp(fs_before, fs_rec, 12) == 0);
      CHECK(memcmp(fs_before + 12, fs_rec + 12, 12) != 0);
      if (agx_chip_is_agx3d(chip)) {
         CHECK(f->gfx_cs.g18_render_resources.version == 1u);
         CHECK((f->gfx_cs.g18_render_resources.flags & 3u) == 3u);
         CHECK(f->gfx_cs.g18_render_resources.vertex_registers_16 > 0);
         CHECK(f->gfx_cs.g18_render_resources.fragment_registers_16 > 0);
      }
   } else {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      CHECK(memcmp(fs_before, fs_rec, 28) != 0);
   }

   fprintf(stderr,
           "chip %u VS/FS late-desc lazy twin: VS %u->%u FS %u->%u, "
           "patched VDM+PPP OK\n",
           chip, vs_fast_instrs, vs_eager_instrs, fs_fast_instrs,
           fs_eager_instrs);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_eager->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_edge_cases_g17p(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin && cs_api->lazy_twin_ref);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* 1. Test hk_cs_merge_cdm_until() moves patch sites to destination CS. */
   struct agx_bo *cdm_b_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_b = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_b_bo->_map,
      .current = cdm_b_bo->_map,
      .end = (uint8_t *)cdm_b_bo->_map + cdm_b_bo->size,
      .chunk = {.cpu = cdm_b_bo->_map, .gpu = cdm_b_bo->va->addr},
   };
   util_dynarray_init(&cs_b.compute_resources, NULL);
   util_dynarray_init(&cs_b.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_b;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_b.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *site = f->cmd.lazy_twin_sites.data;
   CHECK(site->cs == &cs_b);
   void *old_rec = site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_b, cs_b.current));
   CHECK(f->cs.lazy_twin_sites == 1);
   CHECK(site->cs == &f->cs);
   CHECK(site->record != old_rec);
   CHECK((uint8_t *)site->record >= (uint8_t *)f->cs.start &&
         (uint8_t *)site->record < (uint8_t *)f->cs.current);

   /* 1b. Test hk_cs_merge_cdm_until() jump branch retargets site->cs without
    * moving site->record, and updates a->lazy_twin_sites. */
   struct agx_bo *cdm_jump_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_jump = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_jump_bo->_map,
      .current = cdm_jump_bo->_map,
      .end = (uint8_t *)cdm_jump_bo->_map + cdm_jump_bo->size,
      .chunk = {.cpu = cdm_jump_bo->_map, .gpu = cdm_jump_bo->va->addr},
      .addr = cdm_jump_bo->va->addr,
      .stream_linked = true,
   };
   util_dynarray_init(&cs_jump.compute_resources, NULL);
   util_dynarray_init(&cs_jump.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_jump;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_jump.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *jump_site =
      util_dynarray_element(&f->cmd.lazy_twin_sites, struct hk_lazy_twin_site,
                            1);
   CHECK(jump_site->cs == &cs_jump);
   void *jump_old_rec = jump_site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_jump, cs_jump.current));
   CHECK(f->cs.stream_linked);
   CHECK(f->cs.lazy_twin_sites == 2);
   CHECK(jump_site->cs == &f->cs);
   CHECK(jump_site->record == jump_old_rec);

   /* 2. Test alias_host_wait eager full patch while device flags are still 0. */
   site = util_dynarray_element(&f->cmd.lazy_twin_sites,
                                struct hk_lazy_twin_site, 0);
   const uint64_t va_before = decode_agx3_cdm_program_va(site->record);
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(&f->cmd, true) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   CHECK(decode_agx3_cdm_program_va(site->record) != va_before);

   /* 2b. Test SIMULTANEOUS_USE CB eagerly patches at vkEndCommandBuffer() and
    * performs zero in-place patching at submit time. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.stream_linked = false;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.current_cs.gfx = NULL;
   f->cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);
   struct hk_lazy_twin_site *sim_site = f->cmd.lazy_twin_sites.data;
   const uint64_t sim_va_before = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&f->cmd)) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   const uint64_t sim_va_after = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(sim_va_after != 0 && sim_va_after != sim_va_before);

   uint8_t sim_rec_snapshot[40];
   memcpy(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot));
   const uint32_t sim_gen = p_atomic_read(&f->cmd.pack_gen);
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask,
                HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT));
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == sim_gen);
   CHECK(memcmp(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot)) ==
         0);

   /* 2c. Test cross-CB and cross-queue pending host-wait tracking forces full
    * patch until the host-wait submission's timeline point is signalled. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);
   p_atomic_set(&q.drm.signalled_value, 3);
   p_atomic_set(&q.drm.pending_host_wait_point, 5);
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, true) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   hk_queue_note_signalled(&q, 5);
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_host_wait_point) == 0);
   list_inithead(&f->dev.vk.queues);

   /* 3. Test shader destruction before patching (zero UAF). */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);

   /* Patching after shader destruction must skip cleanly with zero UAF. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   util_dynarray_fini(&cs_jump.compute_resources);
   util_dynarray_fini(&cs_jump.pending_indirect);
   util_dynarray_fini(&cs_b.compute_resources);
   util_dynarray_fini(&cs_b.pending_indirect);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_no_helper_scratch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);

   /* Pre-resolve emulating twins and force spill sizes on all stages to verify
    * AGX3/M5 patching NEVER sets cs->scratch.{cs,vs,fs}.{main,preamble}. */
   struct hk_api_shader *cs_twin =
      hk_resolve_emulation_twin(&f->dev, cs_api, true);
   struct hk_api_shader *vs_twin =
      hk_resolve_emulation_twin(&f->dev, vs_api, true);
   struct hk_api_shader *fs_twin =
      hk_resolve_emulation_twin(&f->dev, fs_api, true);
   CHECK(cs_twin && vs_twin && fs_twin);
   hk_only_variant(cs_twin)->b.info.scratch_size = 64;
   hk_only_variant(cs_twin)->b.info.preamble_scratch_size = 32;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.scratch_size = 64;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.preamble_scratch_size = 32;
   hk_fs_variant(fs_twin, 1)->b.info.scratch_size = 64;
   hk_fs_variant(fs_twin, 1)->b.info.preamble_scratch_size = 32;

   /* Record CS dispatch site. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   /* Record VS and FS sites. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));
   struct hk_lazy_twin_site vs_site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {.prolog = {.hw = true}},
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .ordinary = true,
         .selector_valid = true,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                    : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {.api_sample_mask = 0xff, .nr_samples = 1},
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = true,
               .g17p_tile_formats = true,
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .stage_program = f->dev.dev.shader_base + 0x10000,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   /* AGX3/M5 must NEVER set helper scratch flags on control streams. */
   CHECK(!f->cs.scratch.cs.main && f->cs.scratch.cs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.fs.main && f->gfx_cs.scratch.fs.preamble == 0);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_g17p_fast_direct_set_rebind(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   const uint64_t set_a_va = UINT64_C(0x75000000);
   const uint64_t set_b_va = UINT64_C(0x76000000);

   /* Dispatch 1 with descriptor set A: arms the G17P fast direct dispatch
    * cache. Because late_lazy disables want_set_dma, desc_rebind_ready must
    * NOT be falsely armed when set_mask != 0. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = set_a_va;
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   /* Rebind descriptor set B and dispatch again. */
   f->cmd.state.cs.descriptors.root.sets[0] = set_b_va;
   f->cmd.state.cs.descriptors.non_push_generation++;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);
   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;

   /* Both sites must have their own root_cpu reflecting set A and set B
    * respectively (never stale set A on dispatch 2). */
   CHECK(sites[0].root_cpu != NULL && sites[1].root_cpu != NULL);
   const struct hk_root_descriptor_table *root0 = sites[0].root_cpu;
   const struct hk_root_descriptor_table *root1 = sites[1].root_cpu;
   CHECK(root0->sets[0] == set_a_va);
   CHECK(root1->sets[0] == set_b_va);
   CHECK(sites[0].root_gpu != sites[1].root_gpu);

   /* The emitted CDM program VA for dispatch 2 must differ from dispatch 1's
    * IOTO/root binding (different uploaded root / IOTO table). */
   const uint64_t va0 = decode_agx3_cdm_program_va(sites[0].record);
   const uint64_t va1 = decode_agx3_cdm_program_va(sites[1].record);
   CHECK(va0 != 0 && va1 != 0 && va0 != va1);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
decode_cdm_direct_grid_local(enum agx_chip chip, const uint8_t *rec,
                             uint32_t global_out[3], uint32_t local_out[3])
{
   const size_t global_off = agx_chip_is_agx2(chip)
                                ? (chip == AGX_CHIP_G14X ? 12u : 8u)
                                : 16u;
   const size_t local_off = global_off + 12u;
   for (unsigned i = 0; i < 3; ++i) {
      uint32_t g, l;
      memcpy(&g, rec + global_off + i * 4u, 4);
      memcpy(&l, rec + local_off + i * 4u, 4);
      global_out[i] = util_le32_to_cpu(g);
      local_out[i] = util_le32_to_cpu(l);
   }
}

static void
test_compute_workgroup_split_mismatch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   /* Case A: original fast shader launches with workgroup-split launch_size
    * (16x16x1 for API 16x32x1), while the compiled emulation twin is unsplit
    * (launch_size == {0,0,0}) and must launch with full 16x32x1. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_split = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_split->late_desc_lazy_twin);
   struct hk_shader *orig_split = hk_only_variant(cs_split);
   CHECK(orig_split->b.info.workgroup_size[0] == 16 &&
         orig_split->b.info.workgroup_size[1] == 32 &&
         orig_split->b.info.workgroup_size[2] == 1);
   if (agx_chip_agx3bc_path(chip)) {
      CHECK(orig_split->b.info.launch_size[0] == 16 &&
            orig_split->b.info.launch_size[1] == 16 &&
            orig_split->b.info.launch_size[2] == 1);
   } else {
      orig_split->b.info.launch_size[0] = 16;
      orig_split->b.info.launch_size[1] = 16;
      orig_split->b.info.launch_size[2] = 1;
   }

   f->cmd.state.cs.shader = cs_split;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* Two dispatches so G17P exercises both hk_dispatch_g17p_native() and the
    * steady-state fast direct dispatch path. */
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);

   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(sites[i].comp.split_local);
      CHECK(sites[i].comp.local_size[0] == 16 &&
            sites[i].comp.local_size[1] == 32 &&
            sites[i].comp.local_size[2] == 1);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   /* Flip border_emulation, resolve the twin, and disqualify workgroup
    * splitting on it before submit-time patching. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   struct hk_api_shader *twin_unsplit =
      hk_resolve_emulation_twin(&f->dev, cs_split, false);
   CHECK(twin_unsplit != NULL && twin_unsplit != cs_split);
   struct hk_shader *twin_unsplit_s = hk_only_variant(twin_unsplit);
   twin_unsplit_s->b.info.launch_size[0] = 0;
   twin_unsplit_s->b.info.launch_size[1] = 0;
   twin_unsplit_s->b.info.launch_size[2] = 0;

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   /* Case B (reverse): original fast shader is unsplit (launch_size == {0}),
    * while the emulating twin has launch_size == {16, 16, 1}. Patching must
    * switch the CDM local_size to the twin's split launch_size. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   f->cmd.g17p_cs_cache.valid = false;
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   struct hk_api_shader *cs_unsplit = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_unsplit->late_desc_lazy_twin);
   struct hk_shader *orig_unsplit = hk_only_variant(cs_unsplit);
   orig_unsplit->b.info.launch_size[0] = 0;
   orig_unsplit->b.info.launch_size[1] = 0;
   orig_unsplit->b.info.launch_size[2] = 0;
   orig_unsplit->info.agx3_root_reads &= ~HK_ROOT_PROVEN_WG_COALESCE_SAFE;

   f->cmd.state.cs.shader = cs_unsplit;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 2);

   sites = f->cmd.lazy_twin_sites.data;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(!sites[i].comp.split_local);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct hk_api_shader *twin_split =
      hk_resolve_emulation_twin(&f->dev, cs_unsplit, false);
   CHECK(twin_split != NULL && twin_split != cs_unsplit);
   struct hk_shader *twin_split_s = hk_only_variant(twin_split);
   twin_split_s->b.info.launch_size[0] = 16;
   twin_split_s->b.info.launch_size[1] = 16;
   twin_split_s->b.info.launch_size[2] = 1;

   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   hk_api_shader_destroy(&f->dev.vk, &cs_split->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_unsplit->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_unsignaled_external_wait_patching(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   struct vk_queue_submit submit_plain = {
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   bool has_host = true, has_ext = true;
   CHECK(!hk_submit_has_external_wait(&f->dev, &submit_plain));
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q, &submit_plain,
                                           &has_host, &has_ext));
   CHECK(!has_host && !has_ext);

   /* 1. Direct submit with an unsignaled timeline semaphore wait must set
    *    submit_has_external_wait = true and force full lazy-twin patching. */
   struct vk_sync_type tl_type = {
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_CPU_WAIT,
   };
   struct vk_sync unsignaled_tl = {
      .type = &tl_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync_wait tl_wait = {
      .sync = &unsignaled_tl,
      .wait_value = 1,
   };
   struct vk_queue_submit submit_wait = {
      .wait_count = 1,
      .waits = &tl_wait,
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   CHECK(hk_submit_has_external_wait(&f->dev, &submit_wait));
   const bool force_direct = hk_submit_forces_full_lazy_twins(
      &f->dev, &q, &submit_wait, &has_host, &has_ext);
   CHECK(force_direct && !has_host && has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_direct) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* 2. Subsequent submit on the same or another queue while q's external-wait
    *    timeline point is still unsignaled must also force full patching. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   f->cmd.g17p_cs_cache.valid = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   p_atomic_set(&q.drm.signalled_value, 4);
   p_atomic_set(&q.drm.pending_external_wait_point, 7);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   const bool force_cross = hk_submit_forces_full_lazy_twins(
      &f->dev, &q_other, &submit_plain, &has_host, &has_ext);
   CHECK(force_cross && !has_host && !has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_cross) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* Once q's pending external-wait timeline point retires, the pending point
    * clears atomically and subsequent submits stop forcing full patching. */
   hk_queue_note_signalled(&q, 7);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_external_wait_point) == 0);
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                           &has_host, &has_ext));

   /* Empty wait-only external wait point also forces full patching across
    * queues until cleared. */
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 2);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                          &has_host, &has_ext));
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 0);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));

   list_inithead(&f->dev.vk.queues);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static struct hk_descriptor_set_layout *
create_late_sampler_and_dynbuf_layout(struct hk_physical_device *pdev)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 2 * sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 2;
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
   layout->has_update_after_bind = true;
   layout->vk.dynamic_descriptor_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = stride,
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .array_size = 1,
      .dynamic_buffer_index = 0,
      .stride = 16,
   };
   return layout;
}

static nir_shader *
build_sampled_2d_dynbuf_push_vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options,
      "late desc lazy twin dynbuf push vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, vid, vid)), 0.125f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *ubo_idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *ubo_desc = nir_load_vulkan_descriptor(
      &b, 4, 32, ubo_idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo_deref = nir_build_deref_cast_with_alignment(
      &b, ubo_desc, nir_var_mem_ubo, glsl_vec4_type(), 16, 16, 0);
   nir_def *ubo_val = nir_load_deref_with_access(
      &b, ubo_deref, ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *push_val = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                              .base = 0, .range = 16);
   nir_def *out = nir_fadd(&b, nir_fadd(&b, &txl->def, ubo_val), push_val);
   nir_store_var(&b, pos, out, 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_mesh_per_prim_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "late desc lazy twin mesh prim fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *prim_in = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "prim_color");
   prim_in->data.location = VARYING_SLOT_VAR0;
   prim_in->data.per_primitive = true;
   prim_in->data.interpolation = INTERP_MODE_FLAT;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *prim = nir_load_var(&b, prim_in);
   nir_store_var(&b, out, nir_fadd(&b, &txl->def, prim), 0xf);
   return b.shader;
}

static struct hk_fast_link_key_fs
make_rgba8_fs_link_key(const struct hk_shader *fs)
{
   return (struct hk_fast_link_key_fs){
      .prolog = {.api_sample_mask = 0xff, .nr_samples = 1},
      .epilog = {
         .link = fs->info.fs.epilog_key,
         .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
         .blend = {.rt = {{
            .colormask = 0xf,
            .mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
         }}},
         .nr_samples = 1,
         .native_epilog = true,
         .g17p_tile_formats = true,
      },
   };
}

static void
test_m5_graphics_spilling_twin_render_resources(bool v2)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17S);
   if (!v2) {
      f->pdev.dev.params.features &= ~DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
      f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(vs_api->late_desc_lazy_twin && fs_api->late_desc_lazy_twin);

   /* Pre-resolve border twins (matching border_emulation=1 with min_lod=0)
    * and mark them spilling on M5 (primary + preamble). */
   struct hk_api_shader *vs_twin = hk_border_twin(&f->dev, vs_api);
   struct hk_api_shader *fs_twin = hk_border_twin(&f->dev, fs_api);
   CHECK(vs_twin && fs_twin);
   struct hk_shader *vs_twin_s = &vs_twin->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs_twin_s = hk_fs_variant(fs_twin, 1);
   vs_twin_s->b.info.scratch_size = 128;
   vs_twin_s->b.info.preamble_scratch_size = 32;
   fs_twin_s->b.info.scratch_size = 256;

   f->gfx_cs.tile_resources.threadgroup_bytes = 64;
   f->gfx_cs.tile_resources.imageblock_bytes = 128;
   f->gfx_cs.tile_resources.multisample_bytes = 32;
   CHECK(!f->gfx_cs.m5_vertex_tps);
   CHECK(f->gfx_cs.render_resources.size == 0);

   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);

   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));
   struct hk_lazy_twin_site vs_site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {.prolog = {.hw = true}},
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .ordinary = true,
         .selector_valid = true,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = HK_LAZY_TWIN_SITE_HAL300_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = make_rgba8_fs_link_key(hk_fs_variant(fs_api, 1)),
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   /* M5 must set m5_vertex_tps and append VS + FS render_resources records
    * without touching AGX2 helper scratch flags. */
   CHECK(f->gfx_cs.m5_vertex_tps);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.fs.main && f->gfx_cs.scratch.fs.preamble == 0);

   const size_t entry_bytes = v2 ? sizeof(struct drm_asahi_render_program_v2)
                                 : sizeof(struct drm_asahi_render_program);
   CHECK(f->gfx_cs.render_resources.size == 2 * entry_bytes);
   bool saw_vs = false, saw_fs = false;
   for (size_t off = 0; off < f->gfx_cs.render_resources.size;
        off += entry_bytes) {
      struct drm_asahi_render_program leg;
      memcpy(&leg, (const uint8_t *)f->gfx_cs.render_resources.data + off,
             sizeof(leg));
      if (leg.stage == 0) {
         CHECK(leg.primary_bytes >= 128);
         CHECK(leg.secondary_bytes > 0);
         saw_vs = true;
      } else if (leg.stage == 1) {
         CHECK(leg.primary_bytes >= 256);
         CHECK(leg.threadgroup_bytes == 64);
         CHECK(leg.imageblock_bytes == 128);
         CHECK(leg.multisample_bytes == 32);
         saw_fs = true;
      }
   }
   CHECK(saw_vs && saw_fs);

   /* Preamble-only VS scratch (primary == 0, preamble_scratch_size > 0) must
    * still set cs->m5_vertex_tps = true on M5. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->gfx_cs.lazy_twin_sites = 0;
   f->gfx_cs.m5_vertex_tps = false;
   util_dynarray_clear(&f->gfx_cs.render_resources);
   vs_twin_s->b.info.scratch_size = 0;
   vs_twin_s->b.info.preamble_scratch_size = 32;
   if (vs_twin_s->only_linked) {
      vs_twin_s->only_linked->b.scratch_size = 0;
      vs_twin_s->only_linked->b.agx3_spectpr_scratch_size = 0;
   }
   struct hk_fast_link_key_vs vs_k = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, vs_twin_s, &vs_k);
   CHECK(linked_vs);
   linked_vs->b.scratch_size = 0;
   linked_vs->b.agx3_spectpr_scratch_size = 0;
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(f->gfx_cs.m5_vertex_tps);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(enum agx_chip chip,
                                                    bool force_dma_launch)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   if (chip == AGX_CHIP_G15G) {
      /* Legacy G15 without spill-launch disables graphics preambles, compiling
       * sampled FS directly with AGX3_UNIFORM_DMA_POINTER (root_dirty_deps == 0
       * && !root_sets_only). */
      f->pdev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   }

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(fs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_fast_link_key_fs fs_key = make_rgba8_fs_link_key(fs);
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   struct hk_linked_shader *linked_fs =
      hk_get_fast_linked(&f->dev, fs, &fs_key);
   CHECK(linked_vs && linked_fs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = linked_fs;
   gfx->fast_link_fs.key = fs_key;
   gfx->fast_link_fs.valid = true;

   const uint64_t set_a_va = UINT64_C(0x75000000);
   const uint64_t set_b_va = UINT64_C(0x76000000);
   const uint64_t set_c_va = UINT64_C(0x77000000);
   const enum hk_lazy_twin_site_kind site_kind =
      agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                            : HK_LAZY_TWIN_SITE_HAL200_PPP_FS;

   /* Draw 1 (Set A): slow path calls hk_agx3_fragment_root(), populating
    * gfx->fs_root = R1 and caching the FS launch (root_dirty_deps == 0). */
   desc->root.sets[0] = set_a_va;
   desc->buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0 && gfx->root_cpu != NULL);
   hk_root_mark_clean(desc);
   const uint64_t r1 = gfx->root;
   const struct hk_root_descriptor_table *r1_cpu = gfx->root_cpu;
   const uint32_t r1_size = gfx->root_size;

   const uint64_t vs_prog1 = hk_upload_usc_words(&f->cmd, hw_vs, linked_vs);
   const uint64_t fs_prog1 = hk_upload_usc_words(&f->cmd, fs, linked_fs);
   CHECK(vs_prog1 != 0 && fs_prog1 != 0);
   CHECK(gfx->fs_root == r1 && gfx->lazy_fs_root_gpu == r1);

   /* Find the active FS launch slot. */
   struct hk_g17p_launch *fs_launch = NULL;
   for (unsigned s = 0; s < ARRAY_SIZE(gfx->g17p_launch[1]); ++s) {
      if (hk_g17p_launch_slot_valid(gfx, 1, s)) {
         fs_launch = &gfx->g17p_launch[1][s];
         break;
      }
   }
   CHECK(fs_launch != NULL);
   if (force_dma_launch) {
      /* Exercise the direct-DMA replay case where hk_agx3_fragment_root() is
       * skipped and gfx->root is passed directly. */
      fs_launch->root_dirty_deps = 0;
      fs_launch->root_sets_only = false;
      fs_launch->set_mask |= BITFIELD_BIT(0);
   } else if (chip == AGX_CHIP_G15G) {
      CHECK(fs_launch->root_dirty_deps == 0 && !fs_launch->root_sets_only);
      CHECK(fs_launch->set_mask & BITFIELD_BIT(0));
   }
   const bool skips_fs_root =
      fs_launch->root_dirty_deps == 0 && !fs_launch->root_sets_only;

   uint8_t rec1[32] = {0}, rec2[32] = {0}, rec3[32] = {0};
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec1, NULL);

   /* Draw 2 (Set B): upload R2 and re-upload FS through the launch replay fast
    * path, which skips hk_agx3_fragment_root() when root_dirty_deps == 0 and
    * !root_sets_only. The site must record R2 (Set B), NEVER stale R1 (Set A). */
   desc->root.sets[0] = set_b_va;
   hk_root_mark_sets_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0 && gfx->root != r1 && gfx->root_cpu != r1_cpu);
   hk_root_mark_clean(desc);
   const uint64_t r2 = gfx->root;
   const struct hk_root_descriptor_table *r2_cpu = gfx->root_cpu;

   const uint64_t fs_prog2 = hk_upload_usc_words(&f->cmd, fs, linked_fs);
   CHECK(fs_prog2 != 0);
   if (skips_fs_root)
      CHECK(gfx->fs_root == 0);
   else
      CHECK(gfx->fs_root == r2);
   CHECK(gfx->lazy_fs_root_gpu == r2 && gfx->lazy_fs_root_cpu == r2_cpu);
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec2, NULL);

   /* Draw 3 (Set C): exercise hk_agx3_fast_desc_rebind_programs() with stale
    * gfx->fs_root seeded to R1. Must invalidate stale fs_root (when skipping
    * hk_agx3_fragment_root()) and record R3 (Set C). */
   gfx->fs_root = r1;
   gfx->fs_root_cpu = r1_cpu;
   gfx->fs_root_size = r1_size;
   desc->root.sets[0] = set_c_va;
   desc->fast_sets_dirty = BITFIELD_BIT(0);
   hk_root_mark_sets_dirty(desc);

   struct hk_agx3_direct_draw_fast fast = {
      .hw_vs = hw_vs,
      .linked_vs = linked_vs,
      .fs = fs,
      .linked_fs = linked_fs,
      .last_vs_program = vs_prog1,
      .root_growth_ok = true,
   };
   uint64_t vs_prog3 = 0, fs_prog3 = 0;
   bool uploaded_root = false;
   CHECK(hk_agx3_fast_desc_rebind_programs(&f->cmd, &fast, false, false, false,
                                           fs_prog2, &vs_prog3, &fs_prog3,
                                           &uploaded_root));
   CHECK(uploaded_root && fs_prog3 != 0 && fs_prog3 != fs_prog2);
   CHECK(gfx->root != r1 && gfx->root != r2);
   if (skips_fs_root)
      CHECK(gfx->fs_root == 0);
   else
      CHECK(gfx->fs_root == gfx->root);
   CHECK(gfx->lazy_fs_root_gpu == gfx->root &&
         gfx->lazy_fs_root_cpu == gfx->root_cpu);
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec3, NULL);

   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 3);
   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   CHECK(sites[0].root_gpu == r1 &&
         ((const struct hk_root_descriptor_table *)sites[0].root_cpu)->sets[0] ==
            set_a_va);
   CHECK(sites[1].root_gpu == r2 &&
         ((const struct hk_root_descriptor_table *)sites[1].root_cpu)->sets[0] ==
            set_b_va);
   CHECK(sites[2].root_gpu == gfx->root &&
         ((const struct hk_root_descriptor_table *)sites[2].root_cpu)->sets[0] ==
            set_c_va);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_indirect_multi_declines_late_lazy_vs(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(vs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   f->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   const uint64_t indirect_buf = UINT64_C(0x78000000);
   const uint32_t stride = sizeof(VkDrawIndirectCommand);
   struct agx_draw tpl = agx_draw_indirect(indirect_buf);

   /* Both AGX3/M5 multi-draw indirect fast paths must decline when a
    * late_desc_lazy_twin VS is bound (including when republishing). */
   linked_vs->b.uses_base_param = true;
   CHECK(hk_agx3_emit_indirect_multi(&f->cmd, &tpl, indirect_buf, stride, 1, 4,
                                     NULL) == 1);
   CHECK(!hk_agx3_draw_indirect_gpu(&f->cmd, indirect_buf, 0, 8, stride, false,
                                    false));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   /* Also verify non-republishing indirect multi-draw declines cleanly. */
   linked_vs->b.uses_base_param = false;
   CHECK(hk_agx3_emit_indirect_multi(&f->cmd, &tpl, indirect_buf, stride, 1, 4,
                                     NULL) == 1);
   CHECK(!hk_agx3_draw_indirect_gpu(&f->cmd, indirect_buf, 0, 8, stride, false,
                                    false));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_dynbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_dynbuf_push_vertex_shader(),
      1, layouts);
   CHECK(vs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;

   desc->root.sets[0] = UINT64_C(0x75000000);
   desc->buffer_active = BITFIELD_BIT(0);
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x79000000),
      .size = 256,
   };
   memset(desc->root.push, 0x11, 16);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   /* Warm the VS launch cache via slow upload. */
   CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);

   /* 1. Push-only dirty still succeeds for late_desc_lazy_twin VS (push is
    *    snapshotted in gfx->lazy_vs_bypass). */
   memset(desc->root.push, 0x22, 16);
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) != 0);
   CHECK(gfx->lazy_vs_bypass.active);
   hk_root_mark_clean(desc);

   /* 2. HK_ROOT_DIRTY_DYNBUF must be declined for late_desc_lazy_twin VS so
    *    the updated dynamic buffer descriptor is uploaded into a fresh root. */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x7a000000);
   hk_root_mark_dynbuf_dirty(desc, 1ull);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) == 0);

   /* 3. Combined PUSH + DYNBUF must also be declined. */
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) == 0);

   /* 4. Control: without late_desc_lazy_twin, DYNBUF-only bypass succeeds,
    *    proving our guard is what declined the late_desc_lazy_twin VS. */
   hk_root_mark_clean(desc);
   hk_root_mark_dynbuf_dirty(desc, 1ull);
   vs_api->late_desc_lazy_twin = false;
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) != 0);
   vs_api->late_desc_lazy_twin = true;

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_fbl_and_mesh_fs_twins_preserve_layout_on_late_lazy(void)
{
   /* Part A: Feedback-loop (zs_self_dep) twin on G17P and G17S. */
   const enum agx_chip fbl_chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};
   for (unsigned c = 0; c < ARRAY_SIZE(fbl_chips); ++c) {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, fbl_chips[c]);

      struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
         &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      struct hk_api_shader *fs_api = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
         layouts);
      CHECK(fs_api->late_desc_lazy_twin);
      CHECK(fs_api->border_source != NULL && fs_api->min_lod_source != NULL);
      CHECK(fs_api->fbl_source != NULL);
      CHECK(!hk_fs_variant(fs_api, 1)->info.fs.may_kill);

      struct hk_api_shader *fbl_twin = hk_fbl_twin(&f->dev, fs_api);
      CHECK(fbl_twin != NULL && fbl_twin != fs_api);
      CHECK(!fbl_twin->late_desc_lazy_twin);
      CHECK(fbl_twin->border_source == NULL && fbl_twin->min_lod_source == NULL);
      CHECK(fbl_twin->border_emulating && fbl_twin->min_lod_emulating);
      CHECK(fbl_twin->min_lod_emulated_mask == fbl_twin->min_lod_candidate_mask);
      /* zs_self_dep inserts nir_discard_if(false), setting may_kill. */
      CHECK(hk_fs_variant(fbl_twin, 1)->info.fs.may_kill);

      /* Flipping minLod/border or calling hk_resolve_emulation_twin(..., true)
       * must never replace fbl_twin with a non-zs_self_dep shader. */
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.min_lod_emulation_mask,
                   fbl_twin->min_lod_candidate_mask);
      struct hk_api_shader *resolved =
         hk_resolve_emulation_twin(&f->dev, fbl_twin, true);
      CHECK(resolved == fbl_twin);
      CHECK(hk_fs_variant(resolved, 1)->info.fs.may_kill);

      hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }

   /* Part B: Gen1 mesh per-primitive FS twin on G17P. */
   {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, AGX_CHIP_G17P);
      f->dev.vk.enabled_features.meshShader = true;

      struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
         &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      struct hk_api_shader *fs_api = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_sampled_2d_mesh_per_prim_fragment_shader(), 1, layouts);
      CHECK(fs_api->late_desc_lazy_twin);
      CHECK(fs_api->border_source != NULL && fs_api->min_lod_source != NULL);
      CHECK(fs_api->mesh_source != NULL);

      struct hk_shader fake_mesh = {0};
      fake_mesh.g17p_mesh_primitive_comps[VARYING_SLOT_VAR0] = 4;
      struct hk_api_shader *mesh_twin = NULL;
      CHECK(hk_mesh_fs_twin(&f->dev, fs_api, &fake_mesh, &mesh_twin) ==
            VK_SUCCESS);
      CHECK(mesh_twin != NULL && mesh_twin != fs_api);
      CHECK(!mesh_twin->late_desc_lazy_twin);
      CHECK(mesh_twin->mesh_source == NULL);
      CHECK(mesh_twin->border_source == NULL &&
            mesh_twin->min_lod_source == NULL);
      CHECK(mesh_twin->border_emulating && mesh_twin->min_lod_emulating);
      CHECK(mesh_twin->min_lod_emulated_mask ==
            mesh_twin->min_lod_candidate_mask);

      /* Flipping minLod/border or calling hk_resolve_emulation_twin(..., true)
       * must never replace mesh_twin with a non-mesh-layout shader. */
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.min_lod_emulation_mask,
                   mesh_twin->min_lod_candidate_mask);
      struct hk_api_shader *resolved =
         hk_resolve_emulation_twin(&f->dev, mesh_twin, true);
      CHECK(resolved == mesh_twin);

      hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }
}

static nir_shader *
build_plain_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fs2cs plain vs");
   b.shader->info.internal = false;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *uv_out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec2_type(), "uv");
   uv_out->data.location = VARYING_SLOT_VAR0;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *p = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, x, 2.0f), -1.0f),
                         nir_fadd_imm(&b, nir_fmul_imm(&b, y, 2.0f), -1.0f),
                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_var(&b, pos, p, 0xf);
   nir_store_var(&b, uv_out, nir_vec2(&b, x, y), 0x3);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_fs2cs_sampled_and_tbuf_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs late lazy fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_UINT),
      "fs_tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 1;

   nir_variable *uv_in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec2_type(), "uv");
   uv_in->data.location = VARYING_SLOT_VAR0;
   uv_in->data.interpolation = INTERP_MODE_SMOOTH;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *uv = nir_load_var(&b, uv_in);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *smp = nir_tex_instr_create(b.shader, 3);
   smp->op = nir_texop_tex;
   smp->sampler_dim = GLSL_SAMPLER_DIM_2D;
   smp->coord_components = 2;
   smp->dest_type = nir_type_float32;
   smp->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   smp->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   smp->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&smp->instr, &smp->def, 4, 32);
   nir_builder_instr_insert(&b, &smp->instr);

   nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, uv, 0));
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_type_uint32;
   txf->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tbuf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, idx);
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_def *sum = nir_fadd(&b, &smp->def, nir_u2f32(&b, &txf->def));
   nir_store_var(&b, out, sum, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_descriptor_set_layout *
create_late_sampler_and_tbuf_layout(struct hk_physical_device *pdev)
{
   struct hk_descriptor_set_layout *layout = calloc(
      1, sizeof(*layout) + 2 * sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t s_stride = 0, s_align = 0, t_stride = 0, t_align = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &s_stride,
      &s_align);
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, NULL, &t_stride, &t_align);
   CHECK(s_stride > 0 && t_stride > 0);
   const uint32_t b1_off = ALIGN_POT(s_stride, MAX2(t_align, 1u));
   const uint32_t total = b1_off + t_stride;
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 2;
   layout->non_variable_descriptor_buffer_size = total;
   layout->max_buffer_size = total;
   layout->has_update_after_bind = true;

   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = s_stride,
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = b1_off,
      .stride = t_stride,
   };
   return layout;
}

static void
test_fs2cs_late_desc_lazy_twin_patch_for_chip(enum agx_chip chip,
                                              enum hk_fs2cs_block_fmt block_fmt)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   hk_fs2cs_cache_init(&f->dev);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_tbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.minmax_emulation, 0);
   p_atomic_set(&f->pdev.lod_bias_emulation, 0);
   p_atomic_set(&f->pdev.long_texel_buffer, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   /* Plain fullscreen VS (no lazy_twin_ref initially) + late-desc lazy-twin FS
    * with border, min_lod, minmax, and long_texel sources. */
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 1,
                    layouts);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT,
                    build_fs2cs_sampled_and_tbuf_fs(), 1, layouts);
   CHECK(!vs_api->late_desc_lazy_twin && vs_api->lazy_twin_ref == NULL);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->lazy_twin_ref != NULL);
   CHECK(fs_api->border_source != NULL);
   CHECK(fs_api->min_lod_source != NULL);
   CHECK(fs_api->long_texel_source != NULL);
   CHECK(vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir != NULL);
   CHECK(fs_api->variants[0].fs2cs_nir != NULL);

   /* hk_fs2cs_get_bound_shaders() MUST admit the late-desc lazy-twin FS! */
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_VERTEX, vs_api);
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_api);
   struct hk_shader *vs_s = NULL, *fs_s = NULL;
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(vs_s == &vs_api->variants[HK_VS_VARIANT_HW] &&
         fs_s == &fs_api->variants[0]);

   /* Build FS2CS key, compile fast FS2CS compute shader, and emit an M5 CDM
    * direct dispatch + HK_LAZY_TWIN_SITE_FS2CS. */
   struct hk_fs2cs_key key = {0};
   key.vs_id = vs_s->fs2cs_id;
   key.fs_id = fs_s->fs2cs_id;
   key.num_verts = 3;
   key.topology = HK_FS2CS_TOPO_TRI_LIST;
   key.rt_count = 1;
   key.pbe_set = 1;
   key.block_fmt = (uint8_t)block_fmt;
   key.rts[0].base_type = HK_FS2CS_RT_FLOAT;
   key.rts[0].clamp_mode =
      block_fmt == HK_FS2CS_BLOCK_F16_4 ? HK_FS2CS_CLAMP_NONE
                                        : HK_FS2CS_CLAMP_UNORM;
   key.rts[0].write_mask = 0xf;
   key.rts[0].fs_loc = 0;

   struct hk_shader *fs2cs_cs =
      hk_fs2cs_get_or_compile(&f->dev, vs_s, fs_s, &key, NULL);
   CHECK(fs2cs_cs != NULL && fs2cs_cs->only_linked != NULL);
   if (block_fmt != HK_FS2CS_BLOCK_NONE)
      CHECK(fs2cs_cs->b.info.imageblock_stride ==
            hk_fs2cs_block_fmt_stride_B(block_fmt));

   struct agx_ptr root_alloc =
      hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
   CHECK(root_alloc.cpu && root_alloc.gpu);
   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = root_alloc.gpu;
   root_copy.sets[0] = UINT64_C(0x75000000);
   root_copy.sets[1] = UINT64_C(0x76000000);
   root_copy.draw.geometry_params = UINT64_C(0x77000000);
   memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

   void *record = NULL;
   const uint32_t tiles_x = 8, tiles_y = 8;
   const uint32_t wg_sz = block_fmt != HK_FS2CS_BLOCK_NONE ? 16 : 8;
   if (agx_chip_hal300_path(chip)) {
      CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                 root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                 &record));
   } else {
      CHECK(hk_fs2cs_dispatch_g17p(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                   root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                   &record));
   }
   CHECK(record != NULL);

   struct hk_lazy_twin_ref *vs_ref = hk_api_shader_get_lazy_twin_ref(vs_api);
   struct hk_lazy_twin_ref *fs_ref = hk_api_shader_get_lazy_twin_ref(fs_api);
   CHECK(vs_ref != NULL && fs_ref != NULL && vs_ref != fs_ref);

   const uint32_t min_lod_mask =
      fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask;
   CHECK(min_lod_mask != 0);

   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_FS2CS,
      .cs = &f->cs,
      .record = record,
      .needs_border = fs_api->border_source != NULL,
      .needs_minmax = fs_api->minmax_source != NULL,
      .lod_bias_trigger_mask = fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0,
      .needs_long_texel = fs_api->long_texel_source != NULL,
      .min_lod_unemulated_mask = min_lod_mask,
      .root_gpu = root_alloc.gpu,
      .root_cpu = root_alloc.cpu,
      .root_size = sizeof(root_copy),
      .fs2cs = {
         .vs_ref = vs_ref,
         .fs_ref = fs_ref,
         .key = key,
         .global_size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
         .local_size = {wg_sz, wg_sz, 1u},
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                    struct hk_lazy_twin_site) == 1);
   CHECK(f->cs.lazy_twin_sites == 1);
   CHECK(f->cmd.lazy_twin_needs_border && f->cmd.lazy_twin_needs_long_texel);
   CHECK((f->cmd.lazy_twin_min_lod_mask & min_lod_mask) == min_lod_mask);

   uint8_t before[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   memcpy(before, record, sizeof(before));
   const uint64_t va_before = decode_agx3_cdm_program_va(before);
   CHECK(va_before != 0);

   /* 1. Fast path: submitting before any emulation flag activates is a no-op. */
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   CHECK(memcmp(before, record, sizeof(before)) == 0);

   /* 2. Flip long_texel_buffer AFTER vkEndCommandBuffer(): patches FS2CS CDM
    * dispatch to the long-texel promoted twin cleanly. */
   p_atomic_set(&f->pdev.long_texel_buffer, 1);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_long_texel) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 0);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   CHECK(f->cmd.lazy_twin_bos.size > 0);
   uint8_t after_long[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   memcpy(after_long, record, sizeof(after_long));
   const uint64_t va_long = decode_agx3_cdm_program_va(after_long);
   CHECK(va_long != 0 && va_long != va_before);

   /* Idempotent repeat submit. */
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   CHECK(memcmp(after_long, record, sizeof(after_long)) == 0);

   /* 3. Flip border_emulation + min_lod_emulation_mask later: upgrades the
    * already-patched FS2CS site (exercising nir_tex_src_lod_bias_min_agx
    * lowering in hk_nir_fs2cs.c end-to-end!). */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_mask);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK((p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) &
          min_lod_mask) == min_lod_mask);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
   const uint64_t va_full = decode_agx3_cdm_program_va(record);
   CHECK(va_full != 0 && va_full != va_long && va_full != va_before);

   /* 4. Stream move/retarget helper updates HK_LAZY_TWIN_SITE_FS2CS too. */
   uint8_t moved_buf[256] = {0};
   struct hk_cs dst_cs = {0};
   const size_t rec_off = (uint8_t *)record - (uint8_t *)f->cs.start;
   memcpy(moved_buf, (uint8_t *)f->cs.start + rec_off, sizeof(before));
   hk_cmd_buffer_move_lazy_twin_sites(&f->cmd, &f->cs, &dst_cs,
                                      f->cs.start, f->cs.current,
                                      moved_buf, rec_off);
   struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
   CHECK(sites[0].cs == &dst_cs && sites[0].record == moved_buf);

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   hk_fs2cs_cache_finish(&f->dev);
   fixture_finish(f);
   free(f);
}

/* On G18G, agx_chip_direct_compute_uniform_dma() is true, so FS2CS must skip
 * compute-bind-point DMA spans in hk_g17p_compute_uniform_ranges() and append
 * each graphics-bind-point DMA span exactly once. */
static void
test_g18g_fs2cs_uniform_dma_no_duplicate(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   CHECK(agx_chip_direct_compute_uniform_dma(f->dev.dev.chip));

   struct hk_shader shader = {0};
   shader.info.stage = MESA_SHADER_COMPUTE;
   shader.info.agx3_root_uniform = 0;
   shader.b.info.agx3_uniform_dma_count = 1;
   shader.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* root + 4 -> descriptor set 0 */
      .offset_B = 16,
      .dest = 32,
      .halfs = 8,
   };

   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = UINT64_C(0x74000000);
   root_copy.sets[0] = UINT64_C(0x77000000);
   f->cmd.state.gfx.descriptors.root.sets[0] = UINT64_C(0x77000000);

   const uint64_t compute_cases[2] = {0, UINT64_C(0x55000000)};
   for (unsigned ci = 0; ci < 2; ++ci) {
      f->cmd.state.cs.descriptors.root.sets[0] = compute_cases[ci];

      struct agx3_ioto_uniform_range ranges[16];
      size_t count = 0;
      CHECK(hk_fs2cs_build_uniform_ranges(&f->cmd, &root_copy, &shader,
                                          root_copy.root_desc_addr, 0, ranges,
                                          ARRAY_SIZE(ranges), &count));

      unsigned dma_matches = 0;
      for (unsigned i = 0; i < count; ++i) {
         if (ranges[i].start_halfs == 32) {
            dma_matches++;
            CHECK(ranges[i].size_halfs == 8);
            CHECK(ranges[i].address == UINT64_C(0x77000010));
         }
      }
      CHECK(dma_matches == 1);
   }

   fixture_finish(f);
   free(f);
}

/* On G18G, consecutive independent FS2CS dispatches elide the preceding
 * launch's trailing flags=5 CDM barrier, matching standalone G18G app
 * dispatches (#3227) and M5 FS2CS. Clearing app_dispatch_end (barrier or
 * overlapping attachment) or pinning the barrier (alias_pin) preserves it, and
 * hitting HK_G18_BATCH_LAUNCHES seals the stream and disarms app_dispatch_end. */
static void
test_g18g_fs2cs_barrier_elision(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   CHECK(agx_chip_elide_app_dispatch_barrier(f->dev.dev.chip));

   struct agx_bo *code_bo =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_EXEC | AGX_BO_LOW_VA);
   struct hk_linked_shader linked = {0};
   linked.b.bo = code_bo;
   linked.b.size = 64;
   linked.b.nr_gprs = 16;

   struct hk_shader shader = {0};
   shader.info.stage = MESA_SHADER_COMPUTE;
   shader.b.info.stage = MESA_SHADER_COMPUTE;
   shader.b.info.agx3_staging_known = true;
   shader.info.agx3_root_uniform = 0;
   shader.only_linked = &linked;

   struct agx_ptr root_alloc =
      hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
   CHECK(root_alloc.cpu && root_alloc.gpu);
   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = root_alloc.gpu;
   memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

   /* 1. First FS2CS dispatch emits launch + trailing flags=5 strong barrier and
    *    arms app_dispatch_end. */
   void *rec1 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec1));
   CHECK(rec1 == f->cs.start);
   uint8_t *after1 = (uint8_t *)f->cs.current;
   const size_t one_len = (size_t)(after1 - (uint8_t *)f->cs.start);
   CHECK(one_len > AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.strong_flush_end == after1);
   CHECK(f->cs.app_dispatch_end == after1);
   CHECK(f->cs.memory_flush_end == NULL);
   CHECK(f->cs.stats.cmds == 1);

   /* 2. Consecutive independent FS2CS dispatch rewinds the 4-byte trailing
    *    barrier from dispatch 1 and re-arms app_dispatch_end. */
   void *rec2 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec2));
   CHECK(rec2 == after1 - AGX3_CDM_BARRIER_SIZE);
   uint8_t *after2 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after2 - after1) == one_len - AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.strong_flush_end == after2);
   CHECK(f->cs.app_dispatch_end == after2);
   CHECK(f->cs.stats.cmds == 2);

   /* 3. Disarming app_dispatch_end (as a barrier or overlapping FS2CS pass
    *    does) keeps dispatch 2's trailing flags=5 barrier intact. */
   f->cs.app_dispatch_end = NULL;
   void *rec3 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec3));
   CHECK(rec3 == after2);
   uint8_t *after3 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after3 - after2) == one_len);
   CHECK(f->cs.strong_flush_end == after3);
   CHECK(f->cs.app_dispatch_end == after3);
   CHECK(f->cs.stats.cmds == 3);

   /* 4. Pinning the trailing barrier with alias_pin also preserves it. */
   f->cs.alias_pin = after3;
   void *rec4 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec4));
   CHECK(rec4 == after3);
   uint8_t *after4 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after4 - after3) == one_len);
   CHECK(f->cs.strong_flush_end == after4);
   CHECK(f->cs.app_dispatch_end == after4);
   CHECK(f->cs.stats.cmds == 4);

   /* 5. Reaching HK_G18_BATCH_LAUNCHES seals the stream, appends terminate,
    *    and disarms app_dispatch_end. */
   f->cs.stats.cmds = HK_G18_BATCH_LAUNCHES - 1;
   void *rec5 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec5));
   CHECK(rec5 == after4 - AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.g18_dispatch_sealed);
   CHECK(f->cs.app_dispatch_end == NULL);
   CHECK((uint8_t *)f->cs.current ==
         (uint8_t *)f->cs.strong_flush_end + AGX3_CDM_STREAM_TERMINATE_SIZE);

   fixture_finish(f);
   free(f);
}

static void
test_g18g_preamble_hoist_dispatch(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   f->dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION |
                                 DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;

   struct agx_bo *code_bo =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_EXEC | AGX_BO_LOW_VA);
   struct hk_linked_shader linked = {0};
   linked.b.bo = code_bo;
   linked.b.size = 64;
   linked.b.nr_gprs = 16;

   struct hk_shader preamble_cs = {0};
   preamble_cs.info.stage = MESA_SHADER_COMPUTE;
   preamble_cs.b.info.stage = MESA_SHADER_COMPUTE;
   preamble_cs.b.info.agx3_staging_known = true;
   preamble_cs.b.info.agx3_staging_halfs = 8;
   preamble_cs.only_linked = &linked;

   f->cmd.current_cs.pre_gfx = &f->cs;
   const uint64_t root_va = UINT64_C(0x76000000);
   const uint64_t out_va = UINT64_C(0x76001000);

   /* 1. With visible completion, G18G emits a memory-scoped flags=5 strong
    *    flush, marks pre_gfx_writes_preamble, and merges g18 resources. */
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 1);
   CHECK(f->cs.strong_flush_end == f->cs.current);
   CHECK(f->cs.memory_flush_end == f->cs.strong_flush_end);
   CHECK(f->cs.pre_gfx_writes_preamble);
   CHECK(f->cs.g18_compute_resources.version == 2);
   CHECK(f->cs.g18_compute_resources.registers_16 == 16);
   CHECK(f->cs.g18_compute_resources.staging_16 == 8);
   CHECK(f->cs.g18_compute_resources.local_size[0] == 1 &&
         f->cs.g18_compute_resources.local_size[1] == 1 &&
         f->cs.g18_compute_resources.local_size[2] == 1);
   CHECK(!f->cs.g18_dispatch_sealed);

   /* 2. Without visible completion or alias scope, memory_flush_end stays NULL
    *    while strong_flush_end still tracks the trailing barrier. */
   f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 2);
   CHECK(f->cs.strong_flush_end == f->cs.current);
   CHECK(f->cs.memory_flush_end == NULL);

   /* 3. Scratch without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES is refused. */
   linked.b.scratch_size = 256;
   f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   CHECK(!hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 2);
   linked.b.scratch_size = 0;
   f->dev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;

   /* 4. Reaching HK_G18_BATCH_LAUNCHES seals the stream and appends terminate. */
   f->cs.stats.cmds = HK_G18_BATCH_LAUNCHES - 1;
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.g18_dispatch_sealed);
   CHECK((uint8_t *)f->cs.current ==
         (uint8_t *)f->cs.strong_flush_end + AGX3_CDM_STREAM_TERMINATE_SIZE);

   f->cmd.current_cs.pre_gfx = NULL;
   fixture_finish(f);
   free(f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_compute_end_to_end(AGX_CHIP_G14G);
   test_compute_end_to_end(AGX_CHIP_G17P);
   test_compute_end_to_end(AGX_CHIP_G17S);
   test_compute_end_to_end(AGX_CHIP_G18G);
   test_graphics_vs_fs_patching(AGX_CHIP_G14G);
   test_graphics_vs_fs_patching(AGX_CHIP_G17P);
   test_graphics_vs_fs_patching(AGX_CHIP_G17S);
   test_graphics_vs_fs_patching(AGX_CHIP_G18G);
   test_agx3_no_helper_scratch(AGX_CHIP_G17P);
   test_agx3_no_helper_scratch(AGX_CHIP_G17S);
   test_edge_cases_g17p();
   test_g17p_fast_direct_set_rebind();
   test_compute_workgroup_split_mismatch(AGX_CHIP_G14G);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17P);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17S);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G18G);
   test_unsignaled_external_wait_patching();
   test_m5_graphics_spilling_twin_render_resources(true);
   test_m5_graphics_spilling_twin_render_resources(false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G15G, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17P, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17P, true);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17S, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17S, true);
   test_agx3_indirect_multi_declines_late_lazy_vs(AGX_CHIP_G17P);
   test_agx3_indirect_multi_declines_late_lazy_vs(AGX_CHIP_G17S);
   test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(AGX_CHIP_G17P);
   test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(AGX_CHIP_G17S);
   test_fbl_and_mesh_fs_twins_preserve_layout_on_late_lazy();
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17S,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G18G,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_U8NORM_4);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_F16_4);
   test_g18g_fs2cs_uniform_dma_no_duplicate();
   test_g18g_fs2cs_barrier_elision();
   test_g18g_preamble_hoist_dispatch();
   glsl_type_singleton_decref();
   printf("PASS hk_late_desc_lazy_twin_patch_test\n");
   return 0;
}
