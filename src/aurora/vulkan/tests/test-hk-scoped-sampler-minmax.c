/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify descriptor-scoped sampler MIN/MAX emulation on pre-Gen5 chips
 * (G13G, G15S, G16G, G17P) and native-minmax bypass on Gen5 (G17S):
 *
 *  1. Creating a non-point MIN/MAX sampler sets pdev->minmax_emulation = 1,
 *     yet fresh graphics and compute shader compiles stay lean
 *     (!minmax_emulating, minmax_source != NULL, exact minmax_set_mask) and
 *     round-trip through binary serialize/deserialize without eager promotion.
 *  2. Descriptor propagation sets has_minmax_sampler across ordinary writes,
 *     vkCopyDescriptorSets, immutable samplers, push descriptors (including
 *     hk_meta_begin/end save/restore), embedded immutable samplers, and
 *     non-embedded descriptor buffers (hk_GetDescriptorEXT).
 *  3. Compute dispatch and graphics FS2CS/draw promotion activate
 *     hk_minmax_twin ONLY when a MIN/MAX sampler is bound in a descriptor set
 *     intersecting shader->minmax_set_mask; binding a MIN/MAX sampler in an
 *     unrelated set keeps the lean shader bound.
 *  4. UPDATE_AFTER_BIND submit-time lazy-twin patching patches ONLY the site
 *     whose UAB set later receives a MIN/MAX sampler, leaves sibling non-minmax
 *     UAB sites unpatched, preserves minmax across subsequent border patching,
 *     and marks lazy_twin_patched_minmax only once all minmax sites are patched.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_sampler_minmax.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_queue.h"
#include "aurora/vulkan/hk_sampler.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_layout.h"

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

static struct hk_rc_sampler fake_samplers[64];
static unsigned fake_sampler_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      free(fake_bos[i].data);
      fake_bos[i].data = NULL;
   }
   fake_bo_next = 0;
   fake_sampler_next = 0;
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
   const uint64_t base =
      (flags & (AGX_BO_LOW_VA | AGX_BO_EXEC)) ? dev->shader_base
                                              : dev->shader_base + 0x20000000ull;
   slot->va.addr = base + 0x100000ull + (uint64_t)fake_bo_next * 0x40000ull;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);
__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;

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

VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   (void)dev;
   CHECK(fake_sampler_next < ARRAY_SIZE(fake_samplers));
   struct hk_rc_sampler *rc = &fake_samplers[fake_sampler_next++];
   memset(rc, 0, sizeof(*rc));
   rc->index = fake_sampler_next;
   memcpy(&rc->key, desc->opaque, sizeof(rc->key));
   *out = rc;
   return VK_SUCCESS;
}

void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   (void)dev;
   CHECK(rc >= &fake_samplers[0] &&
         rc < &fake_samplers[ARRAY_SIZE(fake_samplers)]);
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static uint64_t
decode_agx3_cdm_program_va(const uint8_t *record)
{
   uint32_t w1, w2, w3;
   memcpy(&w1, record + 4, 4);
   memcpy(&w2, record + 8, 4);
   memcpy(&w3, record + 12, 4);
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   w3 = util_le32_to_cpu(w3);
   return ((uint64_t)w2 << 6) | ((uint64_t)((w1 >> 22) & 0x3u) << 38) |
          ((uint64_t)(w3 & 0xffu) << 40);
}

static nir_shader *
build_sampled_2d_compute_shader_on_set(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "scoped minmax cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = desc_set;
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
build_plain_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "scoped minmax vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *pos = nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1, .write_mask = 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_fs_on_set(unsigned desc_set)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "scoped minmax fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = desc_set;
   tex->data.binding = 0;

   nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *uv = nir_fmul_imm(&b, xy, 0.0078125f);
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

   nir_store_output(&b, &txl->def, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1, .write_mask = 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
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

struct scoped_fixture {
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
   struct hk_cs cs;
};

static void
fixture_init(struct scoped_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.app_info.api_version = VK_API_VERSION_1_4;
   f->inst.vk.alloc = *vk_default_allocator();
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
   f->dev.vk.enabled_features.samplerFilterMinmax = true;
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
   hk_fs2cs_cache_init(&f->dev);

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
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->cdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);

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
   f->cs.current = f->cs.start;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   util_dynarray_init(&f->cs.pending_indirect, NULL);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.cs = &f->cs;
}

static void
fixture_finish(struct scoped_fixture *f)
{
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.lazy_twin_sites);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      if (f->cmd.state.cs.descriptors.push[s])
         vk_free(&f->pool.vk.alloc, f->cmd.state.cs.descriptors.push[s]);
      if (f->cmd.state.gfx.descriptors.push[s])
         vk_free(&f->pool.vk.alloc, f->cmd.state.gfx.descriptors.push[s]);
   }
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   hk_fs2cs_cache_finish(&f->dev);
   hk_cmd_pending_finish(&f->dev);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.lazy_twin_patch_lock);
   simple_mtx_destroy(&f->dev.scratch.lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&f->cmd.vk.base);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
   free_fake_bos();
}

static VkSampler
create_test_sampler(struct hk_device *dev, VkFilter filter,
                    VkSamplerReductionMode mode)
{
   const VkSamplerReductionModeCreateInfo red = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = mode,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &red,
      .magFilter = filter,
      .minFilter = filter,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
   };
   VkSampler samp = VK_NULL_HANDLE;
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &samp) ==
         VK_SUCCESS);
   return samp;
}

static VkDescriptorSetLayout
create_set_layout(struct hk_device *dev, VkDescriptorType type,
                  VkDescriptorSetLayoutCreateFlags flags,
                  VkDescriptorBindingFlags binding_flags,
                  const VkSampler *immutable_sampler)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = type,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
      .pImmutableSamplers = immutable_sampler,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &binding_flags,
   };
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = binding_flags ? &bf : NULL,
      .flags = flags,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &ci, NULL,
                                      &layout) == VK_SUCCESS);
   return layout;
}

static VkPipelineLayout
create_pipeline_layout(struct hk_device *dev, uint32_t count,
                       const VkDescriptorSetLayout *layouts)
{
   const VkPipelineLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = count,
      .pSetLayouts = layouts,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   CHECK(vk_common_CreatePipelineLayout(hk_device_to_handle(dev), &ci, NULL,
                                        &pl) == VK_SUCCESS);
   return pl;
}

static void
write_sampler_to_set(struct hk_device *dev, VkDescriptorSet set,
                     VkDescriptorType type, VkSampler sampler)
{
   const VkDescriptorImageInfo img = {
      .sampler = sampler,
      .imageView = VK_NULL_HANDLE,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = type,
      .pImageInfo = &img,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &w, 0, NULL);
}

static void
test_chip_scoped_minmax(enum agx_chip chip)
{
   struct scoped_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);
   VkCommandBuffer vk_cmd = hk_cmd_buffer_to_handle(&f->cmd);
   const bool native_minmax = hk_chip_has_native_sampler_minmax(chip);

   /* 1. Sampler creation: ordinary vs non-point MIN/MAX. */
   VkSampler normal_samp = create_test_sampler(
      &f->dev, VK_FILTER_LINEAR, VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE);
   CHECK(p_atomic_read(&f->pdev.minmax_emulation) == 0);

   VkSampler minmax_samp = create_test_sampler(
      &f->dev, VK_FILTER_LINEAR, VK_SAMPLER_REDUCTION_MODE_MIN);
   CHECK(p_atomic_read(&f->pdev.minmax_emulation) == (native_minmax ? 0 : 1));
   CHECK(p_atomic_read(&f->pdev.minmax_desc_buffer_used) == 0);

   /* 2. Compile CS (set 1) & FS (set 0) while minmax_emulation is active:
    *    both must stay lean and record exact minmax_set_mask. */
   VkDescriptorSetLayout ord_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, NULL);
   VkDescriptorSetLayout two_vk_layouts[2] = {ord_layout, ord_layout};
   struct vk_descriptor_set_layout *two_layouts[2] = {
      vk_descriptor_set_layout_from_handle(ord_layout),
      vk_descriptor_set_layout_from_handle(ord_layout),
   };

   p_atomic_set(&f->pdev.minmax_emulation, 0);
   struct hk_api_shader *cs_ref_lean = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader_on_set(1),
      2, two_layouts);
   const unsigned lean_cs_instrs = instrs(cs_ref_lean);

   if (!native_minmax)
      p_atomic_set(&f->pdev.minmax_emulation, 1);

   struct hk_api_shader *cs_set1 = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader_on_set(1),
      2, two_layouts);
   struct hk_api_shader *vs_plain = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 2, two_layouts);
   struct hk_api_shader *fs_set0 = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fs_on_set(0),
      2, two_layouts);

   CHECK(!cs_set1->minmax_emulating);
   CHECK(!fs_set0->minmax_emulating);
   CHECK(instrs(cs_set1) == lean_cs_instrs);

   if (native_minmax) {
      CHECK(cs_set1->minmax_source == NULL);
      CHECK(fs_set0->minmax_source == NULL);
   } else {
      CHECK(cs_set1->minmax_source != NULL);
      CHECK(cs_set1->minmax_set_mask == BITFIELD_BIT(1));
      CHECK(fs_set0->minmax_source != NULL);
      CHECK(fs_set0->minmax_set_mask == BITFIELD_BIT(0));
      CHECK(vs_plain->minmax_source == NULL);
      CHECK(vs_plain->minmax_set_mask == 0);

      /* Serialize + deserialize while minmax_emulation == 1: must stay lean
       * and preserve minmax_set_mask without eager promotion. */
      struct blob b;
      blob_init(&b);
      CHECK(cs_set1->vk.ops->serialize(&f->dev.vk, &cs_set1->vk, &b));
      struct blob_reader r;
      blob_reader_init(&r, b.data, b.size);
      struct vk_shader *vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(&f->dev.vk, &r,
                                             hk_shader_binary_version(chip),
                                             &f->dev.vk.alloc,
                                             &vk_deser) == VK_SUCCESS);
      struct hk_api_shader *cs_deser =
         container_of(vk_deser, struct hk_api_shader, vk);
      CHECK(!cs_deser->minmax_emulating);
      CHECK(cs_deser->minmax_source != NULL);
      CHECK(cs_deser->minmax_set_mask == BITFIELD_BIT(1));
      CHECK(instrs(cs_deser) == lean_cs_instrs);
      hk_api_shader_destroy(&f->dev.vk, &cs_deser->vk, &f->dev.vk.alloc);
      blob_finish(&b);
   }

   /* 3. Descriptor propagation: immutable-sampler layout hash, ordinary write,
    *    update template, copy, immutable, push, meta, embedded samplers, and
    *    non-embedded descriptor buffers. */
   VkDescriptorSetLayout imm_norm_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, &normal_samp);
   VkDescriptorSetLayout imm_mm_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, 0, &minmax_samp);
   struct hk_descriptor_set_layout *hk_imm_norm =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_norm_layout));
   struct hk_descriptor_set_layout *hk_imm_mm =
      vk_to_hk_descriptor_set_layout(
         vk_descriptor_set_layout_from_handle(imm_mm_layout));
   CHECK(!hk_imm_norm->has_minmax_immutable_sampler);
   CHECK(hk_imm_mm->has_minmax_immutable_sampler == !native_minmax);
   /* Two layouts differing only in immutable sampler reduction mode MUST hash
    * differently on pre-Gen5 so a shader compiled against the weighted-average
    * layout (with MIN/MAX lowering elided) cannot be reused for a MIN/MAX
    * immutable sampler layout. */
   const bool imm_hash_equal =
      memcmp(hk_imm_norm->vk.blake3, hk_imm_mm->vk.blake3,
             sizeof(hk_imm_norm->vk.blake3)) == 0;
   CHECK(imm_hash_equal == native_minmax);
   {
      struct vk_descriptor_set_layout *imm_norm_l[1] = {&hk_imm_norm->vk};
      struct vk_descriptor_set_layout *imm_mm_l[1] = {&hk_imm_mm->vk};
      struct hk_api_shader *cs_imm_norm = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE,
         build_sampled_2d_compute_shader_on_set(0), 1, imm_norm_l);
      struct hk_api_shader *cs_imm_mm = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE,
         build_sampled_2d_compute_shader_on_set(0), 1, imm_mm_l);
      CHECK(cs_imm_norm->minmax_source == NULL &&
            cs_imm_norm->minmax_set_mask == 0);
      if (native_minmax) {
         CHECK(cs_imm_mm->minmax_source == NULL &&
               cs_imm_mm->minmax_set_mask == 0);
      } else {
         CHECK(cs_imm_mm->minmax_source != NULL &&
               cs_imm_mm->minmax_set_mask == BITFIELD_BIT(0));
      }
      hk_api_shader_destroy(&f->dev.vk, &cs_imm_norm->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &cs_imm_mm->vk, &f->dev.vk.alloc);
   }

   VkDescriptorSetLayout push_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT, 0, NULL);

   VkDescriptorSetLayout embed_normal_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      0, &normal_samp);
   VkDescriptorSetLayout embed_mm_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      0, &minmax_samp);
   VkDescriptorSetLayout desc_buf_layout = create_set_layout(
      &f->dev, VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, NULL);

   /* Embedded immutable samplers must NOT globally flag minmax_desc_buffer_used. */
   CHECK(p_atomic_read(&f->pdev.minmax_desc_buffer_used) == 0);

   const VkDescriptorPoolSize pool_sizes[2] = {
      {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 8},
      {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 8},
   };
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 8,
      .poolSizeCount = 2,
      .pPoolSizes = pool_sizes,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorPool(vk_dev, &pool_ci, NULL, &dpool) == VK_SUCCESS);

   VkDescriptorSetLayout alloc_layouts[5] = {
      ord_layout, ord_layout, ord_layout, imm_mm_layout, ord_layout,
   };
   VkDescriptorSet dsets[5] = {0};
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 5,
      .pSetLayouts = alloc_layouts,
   };
   CHECK(hk_AllocateDescriptorSets(vk_dev, &alloc_info, dsets) == VK_SUCCESS);
   struct hk_descriptor_set *set_norm = hk_descriptor_set_from_handle(dsets[0]);
   struct hk_descriptor_set *set_mm = hk_descriptor_set_from_handle(dsets[1]);
   struct hk_descriptor_set *set_copy = hk_descriptor_set_from_handle(dsets[2]);
   struct hk_descriptor_set *set_imm = hk_descriptor_set_from_handle(dsets[3]);
   struct hk_descriptor_set *set_tpl = hk_descriptor_set_from_handle(dsets[4]);

   write_sampler_to_set(&f->dev, dsets[0],
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, normal_samp);
   write_sampler_to_set(&f->dev, dsets[1],
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, minmax_samp);
   const VkCopyDescriptorSet copy_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = dsets[1],
      .srcBinding = 0,
      .dstSet = dsets[2],
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &copy_info);

   const VkDescriptorUpdateTemplateEntry tpl_entry = {
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .offset = 0,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   const VkDescriptorUpdateTemplateCreateInfo tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 1,
      .pDescriptorUpdateEntries = &tpl_entry,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = ord_layout,
   };
   VkDescriptorUpdateTemplate tpl = VK_NULL_HANDLE;
   CHECK(vk_common_CreateDescriptorUpdateTemplate(vk_dev, &tpl_ci, NULL,
                                                  &tpl) == VK_SUCCESS);
   const VkDescriptorImageInfo tpl_img_mm = {
      .sampler = minmax_samp,
      .imageView = VK_NULL_HANDLE,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   hk_UpdateDescriptorSetWithTemplate(vk_dev, dsets[4], tpl, &tpl_img_mm);
   vk_common_DestroyDescriptorUpdateTemplate(vk_dev, tpl, NULL);

   CHECK(!set_norm->has_minmax_sampler);
   CHECK(set_mm->has_minmax_sampler == !native_minmax);
   CHECK(set_copy->has_minmax_sampler == !native_minmax);
   CHECK(set_imm->has_minmax_sampler == !native_minmax);
   CHECK(set_tpl->has_minmax_sampler == !native_minmax);

   VkPipelineLayout pl_two = create_pipeline_layout(&f->dev, 2, two_vk_layouts);
   VkPipelineLayout pl_push = create_pipeline_layout(&f->dev, 1, &push_layout);
   VkDescriptorSetLayout db_layouts[2] = {embed_normal_layout, desc_buf_layout};
   VkPipelineLayout pl_db = create_pipeline_layout(&f->dev, 2, db_layouts);
   VkPipelineLayout pl_embed_mm =
      create_pipeline_layout(&f->dev, 1, &embed_mm_layout);

   if (!native_minmax) {
      /* 4. Compute dispatch selective promotion:
       *    cs_set1 samples ONLY set 1. Binding minmax on set 0 + normal on set 1
       *    must keep cs_set1 lean! */
      const VkDescriptorSet bind_s0_mm[2] = {dsets[1], dsets[0]};
      const VkBindDescriptorSetsInfo bind_info_0 = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_two,
         .firstSet = 0,
         .descriptorSetCount = 2,
         .pDescriptorSets = bind_s0_mm,
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_info_0);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) ==
            BITFIELD_BIT(0));

      hk_cmd_bind_compute_shader(&f->cmd, cs_set1);
      hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 1, 1, 1);
      CHECK(f->cmd.state.cs.shader == cs_set1);
      CHECK(!f->cmd.state.cs.shader->minmax_emulating);

      /* Now bind minmax on set 1 (from vkCopyDescriptorSets!) -> promotes! */
      const VkDescriptorSet bind_s1_mm[2] = {dsets[0], dsets[2]};
      const VkBindDescriptorSetsInfo bind_info_1 = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_two,
         .firstSet = 0,
         .descriptorSetCount = 2,
         .pDescriptorSets = bind_s1_mm,
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_info_1);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) ==
            BITFIELD_BIT(1));

      hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 1, 1, 1);
      CHECK(f->cmd.state.cs.shader != cs_set1);
      CHECK(f->cmd.state.cs.shader->minmax_emulating);
      CHECK(instrs(f->cmd.state.cs.shader) > lean_cs_instrs);

      /* 5. Graphics bind + FS2CS selective promotion:
       *    fs_set0 samples ONLY set 0. Bind-time must stay lean even while
       *    minmax_emulation == 1. */
      hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_VERTEX, vs_plain);
      hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_set0);
      CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs_set0);
      CHECK(!f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT]->minmax_emulating);
      CHECK(f->cmd.state.gfx.minmax_free_stages &
            BITFIELD_BIT(MESA_SHADER_FRAGMENT));

      /* Set 0 normal, set 1 minmax -> FS2CS keeps lean fs_set0! */
      const VkBindDescriptorSetsInfo gfx_bind_s1 = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = pl_two,
         .firstSet = 0,
         .descriptorSetCount = 2,
         .pDescriptorSets = bind_s1_mm,
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &gfx_bind_s1);
      struct hk_shader *vs_s = NULL, *fs_s = NULL;
      CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
      CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == fs_set0);

      /* Set 0 minmax -> FS2CS promotes ONLY fs_set0 to minmax twin! */
      const VkBindDescriptorSetsInfo gfx_bind_s0 = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = pl_two,
         .firstSet = 0,
         .descriptorSetCount = 2,
         .pDescriptorSets = bind_s0_mm,
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &gfx_bind_s0);
      CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
      CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] != fs_set0);
      CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT]->minmax_emulating);
      CHECK(f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] == vs_plain);

      /* 6. Push descriptors + hk_meta_begin/end save/restore. */
      const VkDescriptorImageInfo push_img_mm = {
         .sampler = minmax_samp,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet push_w_mm = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &push_img_mm,
      };
      const VkPushDescriptorSetInfo push_info_mm = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_push,
         .set = 0,
         .descriptorWriteCount = 1,
         .pDescriptorWrites = &push_w_mm,
      };
      hk_CmdPushDescriptorSet2KHR(vk_cmd, &push_info_mm);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) &
            BITFIELD_BIT(0));

      struct hk_meta_save save = {0};
      hk_meta_begin(&f->cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      const VkDescriptorImageInfo push_img_norm = {
         .sampler = normal_samp,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet push_w_norm = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &push_img_norm,
      };
      const VkPushDescriptorSetInfo push_info_norm = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_push,
         .set = 0,
         .descriptorWriteCount = 1,
         .pDescriptorWrites = &push_w_norm,
      };
      hk_CmdPushDescriptorSet2KHR(vk_cmd, &push_info_norm);
      CHECK(!(hk_descriptor_state_minmax_mask(&f->pdev,
                                              &f->cmd.state.cs.descriptors) &
              BITFIELD_BIT(0)));
      hk_meta_end(&f->cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) &
            BITFIELD_BIT(0));
      CHECK(f->cmd.state.cs.descriptors.push[0]->has_minmax_sampler);

      /* 7. Embedded immutable samplers vs non-embedded descriptor buffer. */
      const VkDescriptorBufferBindingInfoEXT buf_bind = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
         .address = UINT64_C(0x90000000),
         .usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
      };
      hk_CmdBindDescriptorBuffersEXT(vk_cmd, 1, &buf_bind);
      const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_norm = {
         .sType =
            VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_db,
         .set = 0,
      };
      hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_norm);
      const uint32_t buf_idx = 0;
      const VkDeviceSize buf_off = 0;
      const VkSetDescriptorBufferOffsetsInfoEXT set_off = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_db,
         .firstSet = 1,
         .setCount = 1,
         .pBufferIndices = &buf_idx,
         .pOffsets = &buf_off,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(vk_cmd, &set_off);

      /* Before vkGetDescriptorEXT with a MIN/MAX sampler: neither set triggers. */
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) == 0);

      /* Embedded MIN/MAX sampler on set 0 sets bit 0 without touching
       * minmax_desc_buffer_used. */
      const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_mm = {
         .sType =
            VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_embed_mm,
         .set = 0,
      };
      hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_mm);
      CHECK(p_atomic_read(&f->pdev.minmax_desc_buffer_used) == 0);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) ==
            BITFIELD_BIT(0));

      /* Rebind normal embedded sampler on set 0, then call hk_GetDescriptorEXT
       * with MIN/MAX sampler: ONLY non-embedded set 1 triggers, NOT set 0! */
      hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(vk_cmd, &emb_norm);
      uint8_t raw_desc[64] = {0};
      const VkDescriptorGetInfoEXT get_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .data.pSampler = &minmax_samp,
      };
      hk_GetDescriptorEXT(vk_dev, &get_info, sizeof(raw_desc), raw_desc);
      CHECK(p_atomic_read(&f->pdev.minmax_desc_buffer_used) == 1);
      CHECK(hk_descriptor_state_minmax_mask(&f->pdev,
                                            &f->cmd.state.cs.descriptors) ==
            BITFIELD_BIT(1));
   }

   /* 8. UAB submit-time lazy-twin patching (AGX3 native G17P). */
   if (chip == AGX_CHIP_G17P) {
      hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.minmax_emulation, 1);
      p_atomic_set(&f->pdev.minmax_desc_buffer_used, 0);

      VkDescriptorSetLayout uab_layout = create_set_layout(
         &f->dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, NULL);
      struct vk_descriptor_set_layout *uab_layouts[1] = {
         vk_descriptor_set_layout_from_handle(uab_layout),
      };
      VkPipelineLayout pl_uab =
         create_pipeline_layout(&f->dev, 1, &uab_layout);
      VkDescriptorSetLayout uab_alloc_layouts[2] = {uab_layout, uab_layout};
      VkDescriptorSet uab_sets[2] = {0};
      const VkDescriptorSetAllocateInfo uab_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 2,
         .pSetLayouts = uab_alloc_layouts,
      };
      CHECK(hk_AllocateDescriptorSets(vk_dev, &uab_ai, uab_sets) == VK_SUCCESS);
      write_sampler_to_set(&f->dev, uab_sets[0],
                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                           normal_samp);
      write_sampler_to_set(&f->dev, uab_sets[1],
                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                           normal_samp);

      struct hk_api_shader *uab_cs = compile_stage(
         &f->dev, MESA_SHADER_COMPUTE,
         build_sampled_2d_compute_shader_on_set(0), 1, uab_layouts);
      CHECK(uab_cs->late_desc_lazy_twin && uab_cs->minmax_source != NULL &&
            uab_cs->minmax_set_mask == BITFIELD_BIT(0));
      struct hk_shader *uab_s = hk_only_variant(uab_cs);
      CHECK(uab_s && uab_s->only_linked);

      /* Record Site A (uab_sets[0]) and Site B (uab_sets[1]) as real G17P
       * CDM dispatches via hk_CmdDispatchBase(). */
      hk_cmd_bind_compute_shader(&f->cmd, uab_cs);
      const VkBindDescriptorSetsInfo bind_uab_a = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_uab,
         .firstSet = 0,
         .descriptorSetCount = 1,
         .pDescriptorSets = &uab_sets[0],
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_uab_a);
      hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 1, 1, 1);

      const VkBindDescriptorSetsInfo bind_uab_b = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_uab,
         .firstSet = 0,
         .descriptorSetCount = 1,
         .pDescriptorSets = &uab_sets[1],
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_uab_b);
      hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 2, 1, 1);

      /* Record Site C with ordinary non-UAB set 0: must NOT set needs_minmax. */
      const VkBindDescriptorSetsInfo bind_ord = {
         .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .layout = pl_two,
         .firstSet = 0,
         .descriptorSetCount = 1,
         .pDescriptorSets = &dsets[0],
      };
      hk_CmdBindDescriptorSets2KHR(vk_cmd, &bind_ord);
      hk_CmdDispatchBase(vk_cmd, 0, 0, 0, 3, 1, 1);

      CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_sites,
                                       struct hk_lazy_twin_site) == 3);
      struct hk_lazy_twin_site *sites = f->cmd.lazy_twin_sites.data;
      CHECK(sites[0].minmax_scoped && sites[0].needs_minmax &&
            sites[0].minmax_uab_count == 1);
      CHECK(sites[1].minmax_scoped && sites[1].needs_minmax &&
            sites[1].minmax_uab_count == 1);
      CHECK(sites[2].minmax_scoped && !sites[2].needs_minmax &&
            sites[2].minmax_uab_count == 0);

      const uint64_t va_a0 = decode_agx3_cdm_program_va(sites[0].record);
      const uint64_t va_b0 = decode_agx3_cdm_program_va(sites[1].record);
      const uint64_t va_c0 = decode_agx3_cdm_program_va(sites[2].record);
      CHECK(va_a0 && va_b0 && va_c0);

      struct vk_command_buffer *cmd_vk = &f->cmd.vk;
      const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);

      /* Verify combined border-only -> border+minmax twin resolution keeps
       * minmax_emulating off until need_minmax == true (when border lazy twin
       * is active for this chip). */
      if (cs_set1->border_source != NULL) {
         p_atomic_set(&f->pdev.border_emulation, 1);
         struct hk_api_shader *cs_border_only =
            hk_resolve_emulation_twin_ex(&f->dev, cs_set1, false, false);
         CHECK(cs_border_only && cs_border_only != cs_set1);
         CHECK(cs_border_only->border_emulating &&
               !cs_border_only->minmax_emulating);
         CHECK(cs_border_only->minmax_source != NULL &&
               cs_border_only->minmax_set_mask == BITFIELD_BIT(1));
         struct hk_api_shader *cs_border_mm =
            hk_resolve_emulation_twin_ex(&f->dev, cs_border_only, false, true);
         CHECK(cs_border_mm && cs_border_mm != cs_border_only);
         CHECK(cs_border_mm->border_emulating &&
               cs_border_mm->minmax_emulating);
         p_atomic_set(&f->pdev.border_emulation, 0);
      }

      /* Submit #1: minmax_emulation == 1, but neither UAB set has a MIN/MAX
       * sampler -> MUST be a complete no-op and cache checked_gen for O(1)
       * repeat submits! */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
      const uint32_t checked1 =
         p_atomic_read(&f->cmd.lazy_twin_minmax_checked_gen);
      CHECK(checked1 != 0);
      CHECK(decode_agx3_cdm_program_va(sites[0].record) == va_a0);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) == va_b0);
      CHECK(decode_agx3_cdm_program_va(sites[2].record) == va_c0);

      /* Update ONLY uab_sets[0] with MIN/MAX sampler -> bumps update_gen so
       * Submit #2 patches ONLY Site A, leaving Site B and Site C untouched! */
      const uint32_t ugen_before =
         p_atomic_read(&f->pdev.minmax_desc_update_gen);
      write_sampler_to_set(&f->dev, uab_sets[0],
                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                           minmax_samp);
      CHECK(p_atomic_read(&f->pdev.minmax_desc_update_gen) == ugen_before + 1);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(sites[0].patched_minmax);
      CHECK(!sites[1].patched_minmax);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_minmax) == 0);
      const uint64_t va_a1 = decode_agx3_cdm_program_va(sites[0].record);
      CHECK(va_a1 != va_a0);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) == va_b0);
      CHECK(decode_agx3_cdm_program_va(sites[2].record) == va_c0);

      /* Repeat submit without changes -> idempotent no-op and caches new gen. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_minmax_checked_gen) != checked1);

      /* Flip border_emulation -> Submit #3 upgrades all 3 sites for border,
       * keeping Site A on border+minmax (not downgrading!) while Site B stays
       * unpatched for minmax. */
      p_atomic_set(&f->pdev.border_emulation, 1);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_minmax) == 0);
      CHECK(sites[0].patched_minmax && !sites[1].patched_minmax);
      const uint64_t va_a2 = decode_agx3_cdm_program_va(sites[0].record);
      const uint64_t va_b2 = decode_agx3_cdm_program_va(sites[1].record);
      CHECK(va_a2 != va_a1 && va_b2 != va_b0);

      /* Finally update uab_sets[1] with MIN/MAX sampler -> Submit #4 patches
       * Site B for border+minmax and sets lazy_twin_patched_minmax == 1! */
      write_sampler_to_set(&f->dev, uab_sets[1],
                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                           minmax_samp);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 3);
      CHECK(sites[1].patched_minmax);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_minmax) == 1);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) != va_b2);

      hk_api_shader_destroy(&f->dev.vk, &uab_cs->vk, &f->dev.vk.alloc);
      vk_common_DestroyPipelineLayout(vk_dev, pl_uab, NULL);
      vk_common_DestroyDescriptorSetLayout(vk_dev, uab_layout, NULL);
   }

   hk_api_shader_destroy(&f->dev.vk, &cs_ref_lean->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_set1->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_plain->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_set0->vk, &f->dev.vk.alloc);

   vk_common_DestroyPipelineLayout(vk_dev, pl_two, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_push, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_db, NULL);
   vk_common_DestroyPipelineLayout(vk_dev, pl_embed_mm, NULL);
   hk_DestroyDescriptorPool(vk_dev, dpool, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, ord_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_norm_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, imm_mm_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, push_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, embed_normal_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, embed_mm_layout, NULL);
   vk_common_DestroyDescriptorSetLayout(vk_dev, desc_buf_layout, NULL);
   hk_DestroySampler(vk_dev, normal_samp, NULL);
   hk_DestroySampler(vk_dev, minmax_samp, NULL);

   fixture_finish(f);
   free(f);
}

static nir_tex_instr *
build_bindless_tex_sample(nir_builder *b, enum glsl_sampler_dim dim,
                          bool is_array, nir_def *coord, uint32_t tex_off_B,
                          uint32_t samp_off_B, uint32_t backend_flags)
{
   nir_def *tex_h =
      nir_bindless_image_agx(b, nir_imm_int(b, tex_off_B), .desc_set = 0);
   nir_def *samp_h = nir_bindless_sampler_agx(
      b, nir_imm_int(b, samp_off_B), nir_imm_intN_t(b, 0, 16), .desc_set = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->dest_type = nir_type_float32;
   tex->coord_components = coord->num_components;
   tex->backend_flags = backend_flags;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static void
test_minmax_border_guard_and_fp16_coords(void)
{
   static const nir_shader_compiler_options opts = {0};

   /* 1. Candidate sample inside nir_if->else_list whose merge phi pairs it
    *    with a clamp-to-0 sample in then_list must NOT hoist !is_minmax onto
    *    nif->condition (would reference a non-dominating is_minmax and fail
    *    NIR dominance validation). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &opts, "minmax_dom_if");
      nir_def *cond = nir_ine_imm(&b, nir_load_subgroup_invocation(&b), 0);
      nir_def *uv = nir_imm_vec2(&b, 0.25f, 0.75f);

      nir_if *nif = nir_push_if(&b, cond);
      nir_tex_instr *t_then = build_bindless_tex_sample(
         &b, GLSL_SAMPLER_DIM_2D, false, uv, 0, 0, AGX_TEXTURE_FLAG_CLAMP_TO_0);
      nir_push_else(&b, nif);
      nir_tex_instr *t_else =
         build_bindless_tex_sample(&b, GLSL_SAMPLER_DIM_2D, false, uv, 64, 64, 0);
      nir_pop_if(&b, nif);

      nir_def *res = nir_if_phi(&b, &t_then->def, &t_else->def);
      nir_store_output(&b, res, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "before minmax dom");

      CHECK(hk_nir_lower_sampler_minmax(b.shader, AGX_CHIP_G16G, true));
      nir_validate_shader(b.shader, "after minmax dom");
      CHECK(nif->condition.ssa == cond);
      ralloc_free(b.shader);
   }

   /* 2. Unrelated user if whose then_list contains a clamp-to-0 sample of a
    *    different texture and whose empty else merges a dominating candidate
    *    sample must NOT have its condition corrupted by !is_minmax. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "minmax_unrelated_if");
      nir_def *user_cond = nir_ine_imm(&b, nir_load_subgroup_invocation(&b), 0);
      nir_def *uv = nir_imm_vec2(&b, 0.25f, 0.75f);

      nir_tex_instr *tex_a =
         build_bindless_tex_sample(&b, GLSL_SAMPLER_DIM_2D, false, uv, 0, 0, 0);

      nir_if *user_if = nir_push_if(&b, user_cond);
      nir_tex_instr *tex_b_c0 = build_bindless_tex_sample(
         &b, GLSL_SAMPLER_DIM_2D, false, uv, 64, 64, AGX_TEXTURE_FLAG_CLAMP_TO_0);
      nir_pop_if(&b, user_if);

      nir_def *res = nir_if_phi(&b, &tex_b_c0->def, &tex_a->def);
      nir_store_output(&b, res, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "before minmax unrelated if");

      CHECK(hk_nir_lower_sampler_minmax(b.shader, AGX_CHIP_G16G, true));
      nir_validate_shader(b.shader, "after minmax unrelated if");
      CHECK(user_if->condition.ssa == user_cond);
      ralloc_free(b.shader);
   }

   /* 3. Genuine custom-border wrapper (same texture handle + coord, empty else
    *    feeding merge phi) MUST still be guarded with has_custom && !is_minmax. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "minmax_real_border_if");
      nir_def *has_custom = nir_ine_imm(&b, nir_load_subgroup_invocation(&b), 0);
      nir_def *uv = nir_imm_vec2(&b, 0.25f, 0.75f);

      nir_tex_instr *orig =
         build_bindless_tex_sample(&b, GLSL_SAMPLER_DIM_2D, false, uv, 0, 0, 0);

      nir_if *border_if = nir_push_if(&b, has_custom);
      nir_tex_instr *clamp0 = build_bindless_tex_sample(
         &b, GLSL_SAMPLER_DIM_2D, false, uv, 0, 0, AGX_TEXTURE_FLAG_CLAMP_TO_0);
      nir_def *blended =
         nir_flrp(&b, &clamp0->def, &orig->def, nir_imm_vec4(&b, 0, 0, 0, 1));
      nir_pop_if(&b, border_if);

      nir_def *res = nir_if_phi(&b, blended, &orig->def);
      nir_store_output(&b, res, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "before minmax real border if");

      CHECK(hk_nir_lower_sampler_minmax(b.shader, AGX_CHIP_G16G, true));
      nir_validate_shader(b.shader, "after minmax real border if");
      CHECK(border_if->condition.ssa != has_custom);
      ralloc_free(b.shader);
   }

   /* 4. 16-bit (fp16 / mediump) coordinates for 2D, 2D array, and CUBE must
    *    widen cleanly to fp32 inside min/max emulation without NIR validation
    *    bit-size mismatches. */
   const struct {
      enum glsl_sampler_dim dim;
      bool is_array;
      unsigned comps;
   } fp16_cases[] = {
      {GLSL_SAMPLER_DIM_2D, false, 2},
      {GLSL_SAMPLER_DIM_2D, true, 3},
      {GLSL_SAMPLER_DIM_CUBE, false, 3},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(fp16_cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "minmax_fp16_coord");
      nir_def *c16[3] = {
         nir_imm_float16(&b, 0.25f),
         nir_imm_float16(&b, 0.75f),
         nir_imm_float16(&b, 0.5f),
      };
      nir_def *coord16 = nir_vec(&b, c16, fp16_cases[i].comps);
      nir_tex_instr *tex = build_bindless_tex_sample(
         &b, fp16_cases[i].dim, fp16_cases[i].is_array, coord16, 0, 0, 0);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "before minmax fp16");

      CHECK(hk_nir_lower_sampler_minmax(b.shader, AGX_CHIP_G16G, false));
      nir_validate_shader(b.shader, "after minmax fp16");
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_minmax_border_guard_and_fp16_coords();
   test_chip_scoped_minmax(AGX_CHIP_G13G);
   test_chip_scoped_minmax(AGX_CHIP_G15S);
   test_chip_scoped_minmax(AGX_CHIP_G16G);
   test_chip_scoped_minmax(AGX_CHIP_G17P);
   test_chip_scoped_minmax(AGX_CHIP_G17S);
   return 0;
}
