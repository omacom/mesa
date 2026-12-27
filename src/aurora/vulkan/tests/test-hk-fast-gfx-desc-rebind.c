/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast graphics descriptor rebinds inside
 * hk_agx3_try_fast_direct_draw_indexed(), hk_agx3_arm_direct_draw_fast(),
 * and hk_agx3_fast_desc_rebind_programs():
 *   1. FS-only descriptor set rebind using a narrow 24-byte sets-only slice:
 *      zero full-root uploads, VS skipped completely (only FS PPP + draw
 *      emitted), desc_rebind_launched set while keeping hk_root_dirty() true
 *      for other pipelines, followed by a plain identical draw (28B only).
 *   2. VS+FS descriptor set rebind with zero full-root upload, followed by
 *      push-constant updates exercising root clean and lazy
 *      hk_agx3_fast_sync_vs_template() (verifying updated set 0 UBO survives
 *      subsequent push-only bypass draws).
 *   3. Preamble-using VS (has_preamble == true) arming direct_draw_fast and
 *      taking descriptor-buffer offset rebinds via shared 24-byte sets-only
 *      slice with automatic independent bypass-loader promotion.
 *   4. Simultaneous VB + IB + descriptor-set + push-constant rebind in one
 *      fast draw (uploading gfx->root once and clearing HK_DIRTY_VB).
 *   5. Guardrails and declines: local_read_nir, combined samplers, VS image
 *      reads, gen1_fragment_rq, hoisted preamble, patch_draw_params +
 *      desc_rebind, invalid draw_params host copy, pending push descriptors,
 *      insufficient CS space, and bypass uploader-exhaustion non-fallback.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_hal200_draw_state.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_ppp_state_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct vk_pipeline_layout pl;
   struct hk_descriptor_set_layout dsl0;
   struct hk_descriptor_set_layout dsl1;
   struct hk_descriptor_set set0_a;
   struct hk_descriptor_set set0_b;
   struct hk_descriptor_set set1_a;
   struct hk_descriptor_set set1_b;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   struct agx_va vdm_up_va;
   struct agx_bo vdm_up_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *vdm_up_map;
   uint8_t *vdm_buf;
   uint8_t set0_a_mem[64];
   uint8_t set0_b_mem[64];
   uint8_t set1_a_mem[64];
   uint8_t set1_b_mem[64];
   uint8_t shader_code[512];
   struct hk_cs cs;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_linked_shader linked_vs;
   struct hk_linked_shader linked_fs;
};

static void
init_ubo_set(struct hk_device *dev, struct hk_descriptor_set *set,
             struct hk_descriptor_set_layout *layout, uint64_t set_addr,
             uint8_t *set_mem, uint64_t ubo_addr, uint32_t ubo_size)
{
   memset(set, 0, sizeof(*set));
   vk_object_base_init(&dev->vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   set->addr = set_addr;
   set->mapped_ptr = set_mem;
   set->size = 64;
   struct hk_buffer_address ba = {
      .base_addr = ubo_addr,
      .size = ubo_size,
   };
   memcpy(set_mem, &ba, sizeof(ba));
}

static void
fixture_init(struct test_fixture *f, bool vs_preamble_descbuf)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;
   const size_t vdm_up_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->vdm_up_map = calloc(1, vdm_up_cap);
   f->vdm_buf = calloc(1, 16384);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->vdm_up_map &&
         f->vdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   f->dev.dev.debug = AGX_DBG_PERF;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = 1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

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
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.vdm.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl0.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl1.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   f->pl.set_count = 2;
   f->pl.set_layouts[0] = &f->dsl0.vk;
   f->pl.set_layouts[1] = &f->dsl1.vk;
   f->dsl0.max_buffer_size = 64;
   f->dsl1.max_buffer_size = 64;

   init_ubo_set(&f->dev, &f->set0_a, &f->dsl0, UINT64_C(0x30001000),
                f->set0_a_mem, UINT64_C(0x40001000), 64);
   init_ubo_set(&f->dev, &f->set0_b, &f->dsl0, UINT64_C(0x30002000),
                f->set0_b_mem, UINT64_C(0x40002000), 64);
   init_ubo_set(&f->dev, &f->set1_a, &f->dsl1, UINT64_C(0x30011000),
                f->set1_a_mem, UINT64_C(0x40011000), 64);
   init_ubo_set(&f->dev, &f->set1_b, &f->dsl1, UINT64_C(0x30012000),
                f->set1_b_mem, UINT64_C(0x40012000), 64);

   f->arena_va =
      (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->root_va = (struct agx_va){.addr = UINT64_C(0x60000000), .size_B = root_cap};
   f->root_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->root_va, .size = root_cap, .refcnt = 1};
   /* VDM draw-state pool must sit in the low 32-bit compact VA range. */
   f->vdm_up_va =
      (struct agx_va){.addr = UINT64_C(0x00800000), .size_B = vdm_up_cap};
   f->vdm_up_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->vdm_up_va, .size = vdm_up_cap, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.vdm.map = f->vdm_up_map;
   f->cmd.uploader.vdm.base = f->vdm_up_va.addr;
   f->cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f->cmd.uploader.vdm.capacity = vdm_up_cap;
   f->cmd.uploader.vdm.offset = 0;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 16384;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = 0x900000;
   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = 0x12340;
   f->cs.tib.sample_size_B = 8;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cmd.current_cs.gfx = &f->cs;

   f->vs_api =
      calloc(1, sizeof(*f->vs_api) +
                   (HK_VS_VARIANT_HW + 1) * sizeof(f->vs_api->variants[0]));
   f->fs_api = calloc(1, sizeof(*f->fs_api) + sizeof(f->fs_api->variants[0]));
   CHECK(f->vs_api != NULL && f->fs_api != NULL);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->bo = &f->shader_bo;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 2;
   hw_vs->root_descriptor_size = hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_preamble_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_halfs_valid = true;
   hw_vs->b.info.agx3_staging_known = true;
   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
   hw_vs->info.vs.use_prolog = true;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   if (vs_preamble_descbuf) {
      /* Descriptor-buffer style VS with a native preamble reading set 0
       * (uniforms 12..15 = root_uniform + 4..+7) plus a 20B push span. */
      hw_vs->b.info.has_preamble = true;
      hw_vs->code_ptr = f->shader_code;
      hw_vs->code_size = sizeof(f->shader_code);
      hw_vs->b.info.preamble_offset = 0x100;
      hw_vs->b.info.preamble_size = 64;
      hw_vs->b.info.binary_size = sizeof(f->shader_code);
      hw_vs->b.info.nr_preamble_gprs = 8;
      hw_vs->b.info.agx3_preamble_staging_known = true;
      hw_vs->b.info.agx3_preamble_in_base_half = 12;
      hw_vs->b.info.agx3_preamble_in_size_halfs = 4;
      hw_vs->b.info.agx3_preamble_out_start_half = 32;
      hw_vs->b.info.agx3_preamble_out_size_halfs = 8;
      hw_vs->b.info.agx3_uniform_halfs[0] = BITFIELD64_RANGE(12, 4);
      hw_vs->b.info.agx3_uniform_dma_count = 1;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   } else {
      /* Descriptor-set VS: set 0 UBO promoted directly via uniform DMA +
       * 20B push span; no general root range at all. */
      hw_vs->b.info.agx3_uniform_halfs[0] = 0;
      hw_vs->b.info.agx3_uniform_dma_count = 2;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform + 4, /* set 0 */
         .descriptor_B = 0,
         .offset_B = 0,
         .dest = 32,
         .halfs = 8,
      };
      hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   }

   /* FS reads only set 1 (uniforms 20..23 = AGX_ABI_FUNI_ROOT + 4 + 4*1)
    * through a sets-only offset-0 ROOT range (never reads root_desc_addr). */
   struct hk_shader *fs = &f->fs_api->variants[0];
   fs->compiled = true;
   fs->bo = &f->shader_bo;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_uses_root = false;
   fs->info.agx3_root_uniform = AGX_ABI_FUNI_ROOT;
   fs->info.set_count = 2;
   fs->root_descriptor_size = 72;
   fs->b.info.agx3_uniform_halfs_valid = true;
   fs->b.info.agx3_staging_known = true;
   fs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(AGX_ABI_FUNI_ROOT + 4 + 4 * 1, 4);
   fs->b.info.agx3_colour_link.entry_emitted = true;
   fs->b.info.agx3_colour_link.colour_classes = 1;

   f->linked_vs.b.bo = &f->shader_bo;
   f->linked_vs.b.entry_offset = 0x80;
   f->linked_vs.b.size = 256;
   f->linked_vs.b.nr_gprs = 16;
   f->linked_vs.b.g17p_compiler_d_valid = true;
   f->linked_vs.b.g17p_compiler_d = 16;

   f->linked_fs.b.bo = &f->shader_bo;
   f->linked_fs.b.entry_offset = 0x400;
   f->linked_fs.b.size = 256;
   f->linked_fs.b.nr_gprs = 16;
   f->linked_fs.b.g17p_compiler_d_valid = true;
   f->linked_fs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   f->cmd.used_gfx = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.first_draw_seen = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->shaders[MESA_SHADER_VERTEX] = f->vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &f->linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &f->linked_fs;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;

   gfx->g17p_vdm_update_memo.valid = true;
   gfx->g17p_vdm_update_memo.encoded.length = AGX_VDM_STATE_UPDATE_LENGTH;
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = f->cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;

   struct vk_vertex_input_state *vi = f->cmd.vk.dynamic_graphics_state.vi;
   vi->bindings_valid = BITFIELD_BIT(0);
   vi->attributes_valid = BITFIELD_BIT(0);
   vi->attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0};
   f->cmd.vk.dynamic_graphics_state.vi_binding_strides[0] = 16;

   const struct hk_addr_range vb0 = {.addr = UINT64_C(0x70000000), .range = 1024};
   gfx->vb[0] = vb0;
   gfx->descriptors.root.draw.attrib_base[0] = vb0.addr;
   gfx->descriptors.root.draw.attrib_clamps[0] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 16, 0,
                              &gfx->descriptors.root.draw.attrib_base[0]);
   gfx->index.buffer = (struct hk_addr_range){.addr = UINT64_C(0x10000000), .range = 1024};
   gfx->index.size = AGX_INDEX_SIZE_U16;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_fs);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->vs_api);
   free(f->fs_api);
   free(f->vdm_buf);
   free(f->vdm_up_map);
   free(f->root_map);
   free(f->main_map);
   free(f->ioto_map);
}

static void
bind_initial_and_arm(struct test_fixture *f, bool use_descbuf)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];

   if (use_descbuf) {
      cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
      uint32_t bidxs[2] = {0, 0};
      VkDeviceSize offs[2] = {0, 0x100};
      VkSetDescriptorBufferOffsetsInfoEXT oi = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = vk_pipeline_layout_to_handle(&f->pl),
         .firstSet = 0,
         .setCount = 2,
         .pBufferIndices = bidxs,
         .pOffsets = offs,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   } else {
      VkDescriptorSet sets[2] = {
         hk_descriptor_set_to_handle(&f->set0_a),
         hk_descriptor_set_to_handle(&f->set1_a),
      };
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->pl), 0, 2, sets,
                               0, NULL);
   }

   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   const uint64_t vs_prog = hk_upload_usc_words(cmd, hw_vs, &f->linked_vs);
   const uint64_t fs_prog = hk_upload_usc_words(cmd, fs, &f->linked_fs);
   CHECK(vs_prog != 0 && fs_prog != 0);
   f->cs.g17p_bind_tail.fs_program = fs_prog;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog;
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_program = fs_prog;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;

   struct agx_draw draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f->cs, 0, draw, false, false, false,
                                false);
}

static void
test_vertex_uniform_prefixes(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const uint64_t root = f.root_va.addr;
   size_t count = 0;

   /* Four attributes, with only the first and third bases read. The
    * preamble needs set 0 but the pipeline also declares set 1. */
   BITSET_SET_RANGE(vs->info.vs.attrib_components_read, 0, 15);
   vs->info.vs.use_prolog = false;
   vs->info.agx3_root_uniform = 36;
   vs->b.info.agx3_preamble_in_base_half = 40;
   vs->b.info.agx3_preamble_out_start_half = 48;
   vs->b.info.agx3_uniform_dma[0].pointer = 36;
   vs->b.info.agx3_uniform_dma[0].dest = 56;
   vs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(0, 4) | BITFIELD64_RANGE(8, 4) | BITFIELD64_RANGE(40, 4);
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                         ranges, &count, sources));
   CHECK(count == 3 && sources[0] == HK_G17P_RANGE_SOURCE_ATTRIB_BASE);
   CHECK(ranges[0].size_halfs == 12);
   CHECK(sources[1] == HK_G17P_RANGE_SOURCE_ROOT && ranges[1].size_halfs == 8);
   CHECK(sources[2] == HK_G17P_RANGE_SOURCE_PUSH);

   /* Even half of the second clamp keeps both dwords at the original
    * location, after all four base slots. */
   vs->b.info.agx3_uniform_halfs[0] |= BITFIELD64_BIT(19);
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                         ranges, &count, sources));
   CHECK(count == 4 && sources[1] == HK_G17P_RANGE_SOURCE_ATTRIB_CLAMP);
   CHECK(ranges[1].start_halfs == 16 && ranges[1].size_halfs == 4);
   CHECK(ranges[1].address == root + hk_root_descriptor_offset(draw.attrib_clamps));

   /* A separate prolog keeps both tables. Unknown reads also keep every
    * descriptor-set pointer. */
   for (unsigned prolog = 0; prolog <= 1; ++prolog) {
      vs->info.vs.use_prolog = prolog;
      vs->b.info.agx3_uniform_halfs_valid = prolog;
      CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                            ranges, &count, sources));
      CHECK(count == 4 && ranges[0].size_halfs == 16);
      CHECK(ranges[1].size_halfs == 8);
      CHECK(ranges[2].size_halfs == (prolog ? 8 : 12));
   }
   fixture_fini(&f);
}

static void
test_fs_only_sets_rebind_and_zero_root_upload(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   CHECK(fast->valid && fast->desc_rebind_ready);
   CHECK(fast->push_bypass_ready && fast->vb_base_bypass_ready);
   CHECK(desc->fast_sets_dirty == 0);

   const uint64_t root0 = gfx->root;
   const uint64_t vs_prog0 = fast->last_vs_program;
   const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. FS-only set 1 rebind: zero full-root upload, VS skipped completely,
    * only 24-byte sets slice + 12B FS PPP + 28B draw emitted. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   CHECK(!desc->root_change.other_non_sets_dirty);
   CHECK(desc->fast_sets_dirty == BITFIELD_BIT(1));

   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program == vs_prog0);
   CHECK(!fast->vs_template_stale);
   CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == f.set0_a.addr);
   CHECK(uploaded_sets[2] == f.set1_b.addr);
   CHECK(hk_root_dirty(desc));
   CHECK(desc->root_change.desc_rebind_launched);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(desc->fast_sets_dirty == 0);

   /* 2. Plain identical draw immediately after skipped-root rebind takes the
    * 28-byte zero-upload path via desc_rebind_launched_clean. */
   vdm_before = f.cs.current;
   const uint32_t main_before_plain = cmd->uploader.main.offset;
   const uint32_t ioto_before_plain = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == 28);
   CHECK(cmd->uploader.main.offset == main_before_plain);
   CHECK(cmd->ioto.cursor == ioto_before_plain);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);

   /* 3. VS+FS rebind (set0_b + set1_a): still zero full-root upload, updates
    * both VS (set 0 UBO) and FS (24B slice), marks vs_template_stale lazily. */
   VkDescriptorSet pair[2] = {
      hk_descriptor_set_to_handle(&f.set0_b),
      hk_descriptor_set_to_handle(&f.set1_a),
   };
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 2, pair, 0,
                            NULL);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program != vs_prog0);
   CHECK(fast->vs_template_stale);
   /* Confirm cached VS loader_ranges now references set0_b's UBO address. */
   bool saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   /* 4. Push-constant update after skipped-root rebind uploads a fresh clean
    * gfx->root once; the following push-constant update takes bypass and runs
    * lazy hk_agx3_fast_sync_vs_template(), preserving set0_b's UBO address. */
   const uint32_t pc1[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), pc1);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK(gfx->root != root0 && fast->root == gfx->root);
   CHECK(fast->vs_template_stale);

   const uint32_t pc2[5] = {6, 7, 8, 9, 10};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!fast->vs_template_stale);
   CHECK(desc->root_change.bypass_launched);
   saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   fixture_fini(&f);
   printf("PASS test_fs_only_sets_rebind_and_zero_root_upload\n");
}

static void
test_preamble_vs_descbuf_and_full_obj_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   bind_initial_and_arm(&f, true);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   /* Preamble-using VS must now arm direct_draw_fast + desc_rebind_ready. */
   CHECK(fast->valid && fast->desc_rebind_ready);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. Descriptor-buffer offset rebind: both VS and FS share one 24B
    * sets-only slice with zero full-root upload and promote VS to an
    * independent loader on first split. */
   uint32_t bidxs[2] = {0, 0};
   VkDeviceSize offs1[2] = {0x40, 0x140};
   VkSetDescriptorBufferOffsetsInfoEXT oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .setCount = 2,
      .pBufferIndices = bidxs,
      .pOffsets = offs1,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == UINT64_C(0x31000040));
   CHECK(uploaded_sets[2] == UINT64_C(0x31000140));
   CHECK(desc->root_change.desc_rebind_launched);

   /* 2. Simultaneous VB + IB + desc-buffer + push-constant rebind uploads
    * gfx->root once, clears HK_DIRTY_VB, updates IB, and cleans root_change. */
   const struct hk_addr_range vb1 = {.addr = UINT64_C(0x70010000), .range = 512};
   const struct hk_addr_range ib1 = {.addr = UINT64_C(0x10002000), .range = 256};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
   gfx->index.buffer = ib1;
   VkDeviceSize offs2[2] = {0x80, 0x180};
   oi.pOffsets = offs2;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t pc[5] = {11, 22, 33, 44, 55};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(desc->root.draw.attrib_base[0] == vb1.addr);
   CHECK(fast->index_buffer.addr == ib1.addr);
   CHECK(fast->root == gfx->root && gfx->root != root0);

   fixture_fini(&f);
   printf("PASS test_preamble_vs_descbuf_and_full_obj_rebind\n");
}

static void
test_declines_and_guardrails(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   struct agx_draw draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };

   /* Arm declines desc_rebind_ready on combined samplers, VS image reads,
    * gen1_fragment_rq, and local_read_nir. */
   fs->info.agx3_combined_sampler_valid = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->info.agx3_combined_sampler_valid = false;

   hw_vs->info.reads_images = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   hw_vs->info.reads_images = false;

   fs->info.agx3_gen1_fragment_rq = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->info.agx3_gen1_fragment_rq = false;

   fs->local_read_nir = (void *)0x1;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->local_read_nir = NULL;

   /* Hoist-requested / hoisted preamble declines arming direct_draw_fast. */
   gfx->g17p_hoist_preamble_requested = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);
   gfx->g17p_hoist_preamble_requested = false;

   /* Host-evaluated fragment uniforms decline arming direct_draw_fast so push
    * constant updates always re-run the host evaluator before root upload. */
   gfx->linked[MESA_SHADER_FRAGMENT]->g16_host.n_out = 1;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);
   gfx->linked[MESA_SHADER_FRAGMENT]->g16_host.n_out = 0;

   /* Re-arm cleanly. */
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready);

   /* Even if already armed, a host-evaluated FS declines fast direct-draw
    * replay cleanly. */
   gfx->linked[MESA_SHADER_FRAGMENT]->g16_host.n_out = 1;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->linked[MESA_SHADER_FRAGMENT]->g16_host.n_out = 0;

   /* Pending push descriptors decline desc rebind. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   desc->push_dirty = BITFIELD_BIT(0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   desc->push_dirty = 0;

   /* patch_draw_params alongside desc_rebind now succeeds on the fast path,
    * updating draw_params and last_base_vertex/instance cleanly. */
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   gfx->g17p_draw_params_host_valid = true;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 5, 2));
   CHECK((uint8_t *)f.cs.current > vdm_before);
   CHECK(fast->last_base_vertex == 5u && fast->last_base_instance == 2u);
   CHECK(gfx->g17p_draw_params_host_valid && gfx->draw_params != 0);
   CHECK(gfx->g17p_draw_params_value[0] == 5u &&
         gfx->g17p_draw_params_value[1] == 2u);

   /* uses_base_param with invalid host draw_params re-uploads cleanly on
    * desc_rebind (e.g. after inline_imm patched draw_params without uploading). */
   VkDescriptorSet s1a_tmp = hk_descriptor_set_to_handle(&f.set1_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a_tmp,
                            0, NULL);
   gfx->g17p_draw_params_host_valid = false;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 7, 3));
   CHECK((uint8_t *)f.cs.current > vdm_before);
   CHECK(fast->last_base_vertex == 7u && fast->last_base_instance == 3u);
   CHECK(gfx->g17p_draw_params_host_valid && gfx->draw_params != 0);
   CHECK(gfx->g17p_draw_params_value[0] == 7u &&
         gfx->g17p_draw_params_value[1] == 3u);
   fast->uses_base_param = false;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   vdm_before = f.cs.current;

   /* Insufficient CS space declines without advancing VDM cursor. */
   uint8_t *saved_end = f.cs.end;
   f.cs.end = f.cs.current + 32;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   f.cs.end = saved_end;

   /* Clean up the set rebind, then verify bypass uploader.main exhaustion
    * declines instead of falling through into desc_rebind. */
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint32_t pc[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!hk_root_dirty(desc));

   const uint32_t pc2[5] = {2, 3, 4, 5, 6};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   const uint32_t saved_main_off = cmd->uploader.main.offset;
   const uint64_t root_uploads_before = cmd->state.upload_stats.root_uploads;
   vdm_before = f.cs.current;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads_before);
   cmd->uploader.main.offset = saved_main_off;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));

   /* Allocated push descriptor flushes inline on fast draw without marking
    * other_non_sets_dirty, keeping desc_rebind active (including VS
    * AGX3_UNIFORM_DMA_BUFFER reads from pushed set 0). */
   struct hk_push_descriptor_set push_set = {0};
   push_set.size = 32;
   push_set.data_dirty = true;
   const struct hk_buffer_address push_cbv = {
      .base_addr = UINT64_C(0x8c000000),
      .size = 256,
   };
   memcpy(push_set.data, &push_cbv, sizeof(push_cbv));
   desc->push[0] = &push_set;
   desc->push_active = BITFIELD_BIT(0);
   desc->push_dirty = BITFIELD_BIT(0);
   const uint64_t prev_set0 = desc->root.sets[0];
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(desc->push_dirty == 0);
   CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != prev_set0);
   CHECK(!desc->root_change.other_non_sets_dirty);
   CHECK(desc->fast_sets_dirty == 0);
   desc->push[0] = NULL;

   /* Embedded immutable samplers use the layout's device-lifetime BO (zero
    * uploader traffic) and early-out when re-bound unchanged. */
   uint8_t emb_bytes[64] = {0};
   struct agx_va emb_va = {.addr = UINT64_C(0x9e000000), .size_B = 4096};
   struct agx_bo emb_bo = {.dev = &f.dev.dev, .va = &emb_va, .size = 4096, .refcnt = 1};
   f.dsl1.non_variable_descriptor_buffer_size = 64;
   f.dsl1.embedded_samplers = emb_bytes;
   f.dsl1.embedded_samplers_bo = &emb_bo;
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .set = 1,
   };
   const uint32_t main_before_emb = cmd->uploader.main.offset;
   const uint64_t gen_before_emb = desc->generation;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(desc->root.sets[1] == emb_va.addr);
   CHECK(desc->set_sizes[1] == 64);
   CHECK(cmd->uploader.main.offset == main_before_emb);
   CHECK(desc->generation == gen_before_emb + 1);
   CHECK(emb_bo.refcnt == 2);

   const uint64_t gen_after_first_emb = desc->generation;
   const uint64_t np_after_first_emb = desc->non_push_generation;
   const uint64_t nd_after_first_emb = desc->non_dynbuf_generation;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(desc->generation == gen_after_first_emb);
   CHECK(desc->non_push_generation == np_after_first_emb);
   CHECK(desc->non_dynbuf_generation == nd_after_first_emb);
   CHECK(cmd->uploader.main.offset == main_before_emb);
   f.dsl1.embedded_samplers = NULL;
   f.dsl1.embedded_samplers_bo = NULL;

   fixture_fini(&f);
   printf("PASS test_declines_and_guardrails\n");
}

/* Decode a standalone 8-byte VDM PPP_STATE_UPDATE record into its compact
 * GPU pointer and payload byte length, then locate its bytes in vdm_up_map. */
static const uint8_t *
decode_ppp_record(const struct test_fixture *f, const uint8_t *vdm_rec,
                  size_t *len_out)
{
   uint64_t ptr = 0;
   uint32_t words = 0;
   CHECK(agx_vdm_ppp_state_core_unpack(AGX_CHIP_G17P, vdm_rec,
                                       AGX_VDM_PPP_STATE_CORE_LENGTH, &ptr,
                                       &words));
   uint32_t base = (uint32_t)f->vdm_up_va.addr;
   if (hk_g17p_vdm_low_window_enabled(&f->dev.dev)) {
      uint32_t alias_base = 0;
      if (agx_g17p_vdm_alias_compact_inline(f->cmd.uploader.vdm.vdm_alias,
                                            &alias_base))
         base = alias_base;
   }
   CHECK(ptr >= base);
   const uint32_t off = (uint32_t)(ptr - base);
   const size_t len = (size_t)words * 4u;
   CHECK(off + len <= f->cmd.uploader.vdm.capacity);
   *len_out = len;
   return f->vdm_up_map + off;
}

static void
test_fast_ppp_word_parity_and_dyn_desc_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   /* Set up a complete render + dynamic state with stencil enabled and a
    * depth attachment so scissor_enable stays true when depth_bias toggles. */
   struct hk_image_view depth_iv = {0};
   gfx->render.cr.width = 128;
   gfx->render.cr.height = 128;
   gfx->render.area = (VkRect2D){{0, 0}, {128, 128}};
   gfx->render.layer_count = 1;
   gfx->render.tilebuffer.nr_samples = 1;
   gfx->render.depth_att.iview = &depth_iv;
   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   gfx->render.active_depth = true;
   gfx->render.stencil_att.iview = &depth_iv;
   gfx->render.stencil_att.vk_format = VK_FORMAT_S8_UINT;
   gfx->render.active_stencil = true;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;

   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.line.width = 1.0f;
   dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_TRUE;
   dyn->rs.depth_bias.enable = false;
   dyn->rs.depth_bias.constant_factor = 0.0f;
   dyn->rs.depth_bias.slope_factor = 0.0f;
   dyn->rs.depth_bias.clamp = 0.0f;
   dyn->ms.rasterization_samples = 1;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_REPLACE,
             .depth_fail = VK_STENCIL_OP_KEEP, .compare = VK_COMPARE_OP_ALWAYS},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 0x11,
   };
   dyn->ds.stencil.back = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_INVERT,
             .depth_fail = VK_STENCIL_OP_KEEP, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xaa, .write_mask = 0x55, .reference = 0x22,
   };
   desc->root.line_y_bias = 1.0f / (32.0f * 64.0f);
   desc->root.fs_depth_clamp[0] = 0.0f;
   desc->root.fs_depth_clamp[1] = 1.0f;
   bind_initial_and_arm(&f, false);

   /* Build ground-truth baseline HAL200 draw state via slow packer. */
   struct agx_hal200_draw_state ds_ref = {
      .fragment_program = f.cs.g17p_bind_tail.fs_program,
      .vertex_output_size = 4,
      .viewport_count = 1,
      .depth_clip = true,
      .scissor_enable = true,
      .depth_bias_enable = false,
      .viewports = {{
         .min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64,
         .min_z_raw = 0, .max_z_raw = 0x3f800000u,
         .transform = {
            .translate_x = fui(32.0f), .scale_x = fui(32.0f),
            .translate_y = fui(32.0f), .scale_y = fui(32.0f),
            .translate_z = fui(0.0f), .scale_z = fui(1.0f),
         },
      }},
      .stencil_test = true,
      .stencil_front = {.enabled = true, .compare = VK_COMPARE_OP_ALWAYS,
                        .fail = VK_STENCIL_OP_KEEP,
                        .depth_fail = VK_STENCIL_OP_KEEP,
                        .pass = VK_STENCIL_OP_REPLACE,
                        .compare_mask = 0xff, .write_mask = 0xff,
                        .reference = 0x11},
      .stencil_back = {.enabled = true, .compare = VK_COMPARE_OP_EQUAL,
                       .fail = VK_STENCIL_OP_KEEP,
                       .depth_fail = VK_STENCIL_OP_KEEP,
                       .pass = VK_STENCIL_OP_INVERT,
                       .compare_mask = 0xaa, .write_mask = 0x55,
                       .reference = 0x22},
      .line_width = agx_pack_line_width(1.0f),
      .polygon_mode = VK_POLYGON_MODE_FILL,
      .object_type = AGX_OBJECT_TYPE_TRIANGLE,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .front_face_ccw = true,
   };
   struct agx_hal200_draw_state_packed packed0 = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed0));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed0));

   util_dynarray_init(&f.cs.scissor, NULL);
   util_dynarray_init(&f.cs.depth_bias, NULL);
   memcpy(util_dynarray_grow_bytes(&f.cs.scissor, 1, AGX_SCISSOR_LENGTH),
          packed0.scissors, AGX_SCISSOR_LENGTH);
   memcpy(util_dynarray_grow_bytes(&f.cs.depth_bias, 1, AGX_DEPTH_BIAS_LENGTH),
          packed0.depth_bias, AGX_DEPTH_BIAS_LENGTH);
   f.cs.g17p_draw_state.offset = 0x1000;
   f.cs.g17p_draw_state.scissor_size = f.cs.scissor.size;
   f.cs.g17p_draw_state.depth_bias_size = f.cs.depth_bias.size;
   f.cs.g17p_draw_state.viewport_count = 1;

   const uint16_t init_ref = 0x2211u;
   const uint32_t init_masks =
      0xffu | (0xffu << 8) | (0x55u << 16) | (0xaau << 24);
   f.cs.g17p_bind_tail.valid = true;
   f.cs.g17p_bind_tail.state_compact = 0x12340;
   f.cs.g17p_bind_tail.cull_word = packed0.cull;
   f.cs.g17p_bind_tail.stencil_ref = init_ref;
   f.cs.g17p_bind_tail.stencil_masks = init_masks;
   f.cs.g17p_bind_tail.depth_bias_enable = false;
   f.cs.g17p_bind_tail.scissor_size = f.cs.scissor.size;
   f.cs.g17p_bind_tail.depth_bias_size = f.cs.depth_bias.size;
   f.cs.g17p_bind_tail.viewport_count = 1;

   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = f.cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program =
      f.cs.g17p_bind_tail.fs_program;
   gfx->g17p_bind_tail_memo.cull_word = packed0.cull;
   gfx->g17p_bind_tail_memo.stencil_ref = init_ref;
   gfx->g17p_bind_tail_memo.stencil_masks = init_masks;
   gfx->g17p_bind_tail_memo.depth_bias_enable = false;
   gfx->g17p_bind_tail_memo.raster_fragment_control = packed0.raster_control;
   memcpy(gfx->g17p_bind_tail_memo.primary_face_words, packed0.primary_face,
          sizeof(packed0.primary_face));

   /* Capture dynamic state snapshot matching baseline. */
   gfx->g17p_bind_tail_dyn.viewport_count = 1;
   gfx->g17p_bind_tail_dyn.scissor_count = 1;
   gfx->g17p_bind_tail_dyn.viewports[0] = dyn->vp.viewports[0];
   gfx->g17p_bind_tail_dyn.scissors[0] = dyn->vp.scissors[0];
   gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
   gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
   gfx->g17p_bind_tail_dyn.polygon_mode = dyn->rs.polygon_mode;
   gfx->g17p_bind_tail_dyn.line_width_raw = fui(dyn->rs.line.width);
   gfx->g17p_bind_tail_dyn.depth_clip_enable = dyn->rs.depth_clip_enable;
   gfx->g17p_bind_tail_dyn.rasterization_samples = dyn->ms.rasterization_samples;
   gfx->g17p_bind_tail_dyn.stencil_test_enable = dyn->ds.stencil.test_enable;
   gfx->g17p_bind_tail_dyn.stencil_front = dyn->ds.stencil.front;
   gfx->g17p_bind_tail_dyn.stencil_back = dyn->ds.stencil.back;

   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_shader = fs;
   gfx->g17p_bind_tail.fragment_program = f.cs.g17p_bind_tail.fs_program;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;
   gfx->g17p_bind_tail.linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   gfx->g17p_bind_tail.linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   gfx->g17p_bind_tail.cull_word = packed0.cull;
   gfx->g17p_bind_tail.stencil_ref = init_ref;
   gfx->g17p_bind_tail.stencil_masks = init_masks;
   gfx->g17p_bind_tail.depth_bias_enable = false;
   gfx->g17p_bind_tail.render_samples = 1;
   gfx->g17p_bind_tail.viewport_count = 1;
   gfx->g17p_bind_tail.dynamic_generation = dyn->generation;
   gfx->g17p_bind_tail.descriptor_generation = desc->generation;
   gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
      desc->non_dynbuf_generation;
   gfx->g17p_bind_tail.vertex_buffer_generation = gfx->vertex_buffer_generation;

   /* Exercise hk_g17p_flush_dynamic_state_fast() via hk_CmdDraw() with
    * direct_draw_fast disarmed so hk_draw_impl() -> hk_flush_gfx_state() ->
    * hk_g17p_flush_dynamic_state_fast() runs directly. */
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   hk_agx3_direct_draw_fast_drop(gfx);

   /* 1. Viewport update: must stay on fast path and match slow-path VIEWPORT
    *    payload and scissor record word-for-word. */
   dyn->vp.viewports[0] = (VkViewport){16.0f, 16.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   uint8_t *vdm0 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm0) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.viewports[0].min_x = 16;
   ds_ref.viewports[0].min_y = 16;
   ds_ref.viewports[0].max_x = 64;
   ds_ref.viewports[0].max_y = 64;
   ds_ref.viewports[0].transform.translate_x = fui(48.0f);
   ds_ref.viewports[0].transform.translate_y = fui(48.0f);
   struct agx_hal200_draw_state_packed packed_vp = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_vp));
   size_t vp_len = 0;
   const uint8_t *vp_rec = decode_ppp_record(&f, vdm0, &vp_len);
   CHECK(vp_len == packed_vp.viewport.length);
   CHECK(memcmp(vp_rec, packed_vp.viewport.bytes, vp_len) == 0);
   CHECK(memcmp((const uint8_t *)f.cs.scissor.data + f.cs.scissor.size -
                   AGX_SCISSOR_LENGTH,
                packed_vp.scissors[0], AGX_SCISSOR_LENGTH) == 0);

   /* 2. Redundant identical viewport+scissor re-set: 0 PPP bytes emitted! */
   hk_agx3_direct_draw_fast_drop(gfx);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   uint8_t *vdm1 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm1) == 16u);

   /* 3. Scissor-only update: matches slow-path VIEWPORT + scissor word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->vp.scissors[0] = (VkRect2D){{24, 24}, {32, 32}};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   uint8_t *vdm2 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm2) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.viewports[0].min_x = 24;
   ds_ref.viewports[0].min_y = 24;
   ds_ref.viewports[0].max_x = 56;
   ds_ref.viewports[0].max_y = 56;
   struct agx_hal200_draw_state_packed packed_sc = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_sc));
   vp_rec = decode_ppp_record(&f, vdm2, &vp_len);
   CHECK(vp_len == packed_sc.viewport.length);
   CHECK(memcmp(vp_rec, packed_sc.viewport.bytes, vp_len) == 0);
   CHECK(memcmp((const uint8_t *)f.cs.scissor.data + f.cs.scissor.size -
                   AGX_SCISSOR_LENGTH,
                packed_sc.scissors[0], AGX_SCISSOR_LENGTH) == 0);

   /* 4. Depth-bias enable + factors update: emits selector PPP + PRIMARY_FACE
    *    (NO viewport PPP!) and matches slow-path PRIMARY_FACE + depth_bias
    *    record word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->rs.depth_bias.enable = true;
   dyn->rs.depth_bias.constant_factor = 2.0f;
   dyn->rs.depth_bias.slope_factor = 1.5f;
   dyn->rs.depth_bias.clamp = 0.25f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
   dyn->generation++;
   uint8_t *vdm3 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(f.cs.g17p_bind_tail.depth_bias_enable);
   CHECK((size_t)((uint8_t *)f.cs.current - vdm3) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.depth_bias_enable = true;
   ds_ref.depth_bias_raw = fui(2.0f);
   ds_ref.slope_scale_raw = fui(1.5f);
   ds_ref.depth_bias_clamp_raw = fui(0.25f);
   struct agx_hal200_draw_state_packed packed_db = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_db));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed_db));
   CHECK(memcmp((const uint8_t *)f.cs.depth_bias.data + f.cs.depth_bias.size -
                   AGX_DEPTH_BIAS_LENGTH,
                packed_db.depth_bias[0], AGX_DEPTH_BIAS_LENGTH) == 0);
   size_t pf_len = 0;
   const uint8_t *pf_rec =
      decode_ppp_record(&f, vdm3 + AGX_VDM_PPP_STATE_CORE_LENGTH, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_db.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 5. Stencil compare_mask + write_mask update: emits 1 PRIMARY_FACE PPP
    *    record matching slow-path PRIMARY_FACE word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->ds.stencil.front.compare_mask = 0x0fu;
   dyn->ds.stencil.front.write_mask = 0xf0u;
   dyn->ds.stencil.back.compare_mask = 0x33u;
   dyn->ds.stencil.back.write_mask = 0xccu;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   uint8_t *vdm4 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm4) ==
         1u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.stencil_front.compare_mask = 0x0fu;
   ds_ref.stencil_front.write_mask = 0xf0u;
   ds_ref.stencil_back.compare_mask = 0x33u;
   ds_ref.stencil_back.write_mask = 0xccu;
   struct agx_hal200_draw_state_packed packed_st = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_st));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed_st));
   pf_rec = decode_ppp_record(&f, vdm4, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_st.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 6. Combined dyn_moved (stencil mask) + desc_rebind + patch_draw_params
    *    on the fast direct-draw path! */
   struct agx_draw arm_draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, arm_draw, false, false, false,
                                false);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   CHECK(fast->valid && fast->desc_rebind_ready);
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   gfx->g17p_draw_params_host_valid = true;

   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   dyn->ds.stencil.front.reference = 0x7eu;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   dyn->generation++;
   uint8_t *vdm5 = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(fast->last_base_vertex == 9u && fast->last_base_instance == 4u);
   CHECK(f.cs.g17p_bind_tail.stencil_ref == 0x227eu);
   CHECK((uint8_t *)f.cs.current > vdm5);
   ds_ref.stencil_front.reference = 0x7eu;
   struct agx_hal200_draw_state_packed packed_comb = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref,
                                              &packed_comb));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref,
                                               &packed_comb));
   pf_rec = decode_ppp_record(&f, vdm5, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_comb.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 7. Regression test (Bug 1): republishes_base_param == true with
    *    MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE toggle (false -> true and
    *    true -> false) must emit PRIMARY_FACE.DEPTH_BIAS and update
    *    cs->g17p_bind_tail.depth_bias_enable. */
   {
      struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
      const bool orig_uses_base_param = linked_vs->b.uses_base_param;
      const bool orig_ctx_valid = f.cs.agx3_active_context_selector_valid;
      fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
      gfx->g17p_bind_tail.root = gfx->root;
      gfx->g17p_bind_tail.descriptor_generation = desc->generation;
      gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
         desc->non_dynbuf_generation;
      gfx->g17p_bind_tail.vertex_buffer_generation =
         gfx->vertex_buffer_generation;
      linked_vs->b.uses_base_param = true;
      f.cs.agx3_active_context_selector_valid = true;

      for (int step = 0; step < 2; step++) {
         const bool enable = (step != 0);
         hk_agx3_direct_draw_fast_drop(gfx);
         dyn->rs.depth_bias.enable = enable;
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
         dyn->generation++;
         uint8_t *vdm_db = f.cs.current;
         hk_CmdDraw(cb, 3, 1, 0, 0);
         CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
         CHECK(f.cs.g17p_bind_tail.depth_bias_enable == enable);
         CHECK(gfx->g17p_bind_tail.depth_bias_enable == enable);

         ds_ref.depth_bias_enable = enable;
         struct agx_hal200_draw_state_packed packed_db = {0};
         CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref,
                                                    &packed_db));
         CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref,
                                                     &packed_db));
         bool found_pf = false;
         for (uint8_t *p = vdm_db;
              p + AGX_VDM_PPP_STATE_CORE_LENGTH <= (uint8_t *)f.cs.current;
              p += 4) {
            uint64_t ptr = 0;
            uint32_t words = 0;
            if (!agx_vdm_ppp_state_core_unpack(AGX_CHIP_G17P, p,
                                               AGX_VDM_PPP_STATE_CORE_LENGTH,
                                               &ptr, &words) ||
                (size_t)words * 4u != AGX_PPP_HAL200_PRIMARY_FACE_LENGTH)
               continue;
            size_t rec_len = 0;
            const uint8_t *rec = decode_ppp_record(&f, p, &rec_len);
            if (rec_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH &&
                memcmp(rec,
                       packed_db.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                       rec_len) == 0) {
               found_pf = true;
               break;
            }
         }
         CHECK(found_pf);
      }
      linked_vs->b.uses_base_param = orig_uses_base_param;
      f.cs.agx3_active_context_selector_valid = orig_ctx_valid;
   }

   /* 8. Regression test (Bug 2): rollback atomicity of
    *    gfx->g17p_bind_tail_memo.raster_fragment_control when a fallible step
    *    after hk_g17p_emit_viewport_ppp_update() fails. */
   {
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, arm_draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready);
      const uint32_t saved_rc =
         gfx->g17p_bind_tail_memo.raster_fragment_control;
      const bool saved_needs_bt = fast->needs_bind_tail_on_vdm_update;
      const uint32_t saved_ds_off = fast->draw_state_offset;
      fast->needs_bind_tail_on_vdm_update = true;
      fast->draw_state_offset = 0;

      VkDescriptorSet s1a = hk_descriptor_set_to_handle(&f.set1_a);
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a,
                               0, NULL);
      dyn->rs.depth_bias.enable = false;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
      dyn->generation++;

      uint8_t *vdm_rb = f.cs.current;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
      CHECK(f.cs.current == vdm_rb);
      CHECK(f.cs.g17p_bind_tail.depth_bias_enable);
      CHECK(gfx->g17p_bind_tail_memo.raster_fragment_control == saved_rc);

      fast->needs_bind_tail_on_vdm_update = saved_needs_bt;
      fast->draw_state_offset = saved_ds_off;
      dyn->rs.depth_bias.enable = true;
      vk_dynamic_graphics_state_clear_dirty(dyn);
   }

   /* 9. Early-reject FS + DS_STENCIL_WRITE_MASK must decline fast path cleanly
    *    without clearing dirty bits. */
   fs->b.info.writes_sample_mask = true;
   fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
   dyn->ds.stencil.front.write_mask = 0x00u;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   uint8_t *vdm6 = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
   CHECK(f.cs.current == vdm6);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));

   util_dynarray_fini(&f.cs.scissor);
   util_dynarray_fini(&f.cs.depth_bias);
   fixture_fini(&f);
   printf("PASS test_fast_ppp_word_parity_and_dyn_desc_rebind\n");
}

static void
test_descbuf_noop_does_not_split_m5_pass_merge(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* Simulate an open M5 ordered continuation requiring an attachment split on
    * graphics descriptor set changes without layout proof. */
   cmd->current_cs.gfx = &f.cs;
   f.cs.m5_ordered_needs_att_split = true;
   f.cs.m5_layout_proof = false;

   const uint32_t buf_idx = 0;
   VkDeviceSize off_a = 0x100;
   VkDeviceSize off_b = 0x200;
   VkSetDescriptorBufferOffsetsInfoEXT oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &off_a,
   };

   /* 1. Changing graphics descriptor-buffer offset MUST trigger split. */
   cmd->state.m5_ordered_split = false;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(cmd->state.m5_ordered_split);

   /* 2. Rebinding identical descriptor-buffer offset (no-op) must NOT split. */
   cmd->state.m5_ordered_split = false;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(!cmd->state.m5_ordered_split);

   /* 3. Changing to a different offset MUST trigger split. */
   oi.pOffsets = &off_b;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(cmd->state.m5_ordered_split);

   /* 4. Compute-only descriptor-buffer offset change must NOT split gfx merge. */
   cmd->state.m5_ordered_split = false;
   VkSetDescriptorBufferOffsetsInfoEXT cs_oi = oi;
   cs_oi.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
   cs_oi.pOffsets = &off_a;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &cs_oi);
   CHECK(!cmd->state.m5_ordered_split);

   /* 5. Embedded immutable samplers: initial bind triggers split, identical
    *    rebind does NOT split, switching to a new BO triggers split. */
   uint8_t emb_bytes[64] = {0};
   struct agx_va emb_va1 = {.addr = UINT64_C(0x9e100000), .size_B = 4096};
   struct agx_bo emb_bo1 = {.dev = &f.dev.dev, .va = &emb_va1, .size = 4096, .refcnt = 1};
   struct agx_va emb_va2 = {.addr = UINT64_C(0x9e200000), .size_B = 4096};
   struct agx_bo emb_bo2 = {.dev = &f.dev.dev, .va = &emb_va2, .size = 4096, .refcnt = 1};
   f.dsl1.non_variable_descriptor_buffer_size = 64;
   f.dsl1.embedded_samplers = emb_bytes;
   f.dsl1.embedded_samplers_bo = &emb_bo1;

   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .set = 1,
   };

   cmd->state.m5_ordered_split = false;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(cmd->state.m5_ordered_split);

   cmd->state.m5_ordered_split = false;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(!cmd->state.m5_ordered_split);

   f.dsl1.embedded_samplers_bo = &emb_bo2;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(cmd->state.m5_ordered_split);

   f.dsl1.embedded_samplers = NULL;
   f.dsl1.embedded_samplers_bo = NULL;
   fixture_fini(&f);
   printf("PASS test_descbuf_noop_does_not_split_m5_pass_merge\n");
}

static void
test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier(void)
{
   /* Verify that hk_agx3_fast_direct_draw_desc_rebind() updates
    * cs->sync.read_img_bloom and materializes deferred frag_img_barriers[]
    * across descriptor-set, descriptor-buffer, and inline push-descriptor
    * rebinds, restoring render-start USC invalidation and preserving WAR order
    * for a later render targeting the rebound image. */
   struct test_fixture f;
   fixture_init(&f, false);
   f.dev.load_hazard_frag = true;
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *fs = &f.fs_api->variants[0];
   fs->info.reads_images = true;

   const uint64_t va_a = UINT64_C(0x80000000);
   uint64_t va_b = UINT64_C(0x81000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += 0x10000ull;
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);
   uint64_t va_c = va_b + 0x1000000ull;
   while (hk_sync_image_bloom(va_c) & (bloom_a | bloom_b))
      va_c += 0x10000ull;
   const uint64_t bloom_c = hk_sync_image_bloom(va_c);
   uint64_t va_out = va_c + 0x1000000ull;
   while (hk_sync_image_bloom(va_out) & (bloom_a | bloom_b | bloom_c))
      va_out += 0x10000ull;
   const uint64_t bloom_out = hk_sync_image_bloom(va_out);

   struct hk_image img_b = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_c = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_c}},
   };
   struct hk_image img_out = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_out}},
   };
   const VkRect2D area = {{0, 0}, {64, 64}};

   /* 1. Render Pass A (r1) writes img_b and ends with an attachment -> fragment
    *    read barrier, which defers into cmd->sync.frag_img_barriers[]. */
   struct hk_cs r1 = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_b.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_b,
                                   va_b + 0x10000ull, va_b, va_b + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_b;
   list_addtail(&r1.node, &cmd->control_streams);
   struct hk_cs *r1_slot = &r1;
   hk_sync_stream_created(cmd, &r1, &r1_slot, false);
   hk_sync_end_rendering(cmd, false);

   const VkImageMemoryBarrier2 att_to_frag_b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo dep_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_b, true);
   CHECK(cmd->sync.frag_img_barrier_count == 1);
   CHECK(cmd->sync.frag_img_barrier_max_vdm == &r1);

   /* 2. Render Pass B (f.cs) renders to img_out. Draw 1 binds set1_a (TexA),
    *    which does not overlap img_b, leaving f.cs without a wait on r1 and
    *    with USC invalidation elided. */
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_out.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_out,
                                   va_out + 0x10000ull, va_out,
                                   va_out + 0x10000ull, 0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_out;
   list_addtail(&f.cs.node, &cmd->control_streams);
   hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.gfx, false);

   f.set1_a.gfx_img_bloom = bloom_a;
   f.set1_b.gfx_img_bloom = bloom_b;

   bind_initial_and_arm(&f, false);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   CHECK(fast->valid && fast->desc_rebind_ready);
   hk_note_pre_raster_images_ex(cmd, &f.cs, true);
   CHECK(f.cs.sync.read_img_bloom == bloom_a);
   CHECK(f.cs.sync.dep[HK_SYNC_VDM].cut == NULL);
   uint32_t vdm_barrier_word = 0;
   f.cs.agx3_vdm_barrier_ptr = &vdm_barrier_word;
   f.cs.sync.usc_inval_elided = true;

   /* 3. Draw 2 rebinds set1_b (img_b) on the fast direct-draw path: must
    *    record bloom_b into read_img_bloom, materialize RAW wait on r1, and
    *    restore render-start USC invalidation. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((f.cs.sync.read_img_bloom & bloom_b) == bloom_b);
   CHECK(f.cs.sync.dep[HK_SYNC_VDM].cut == &r1);
   CHECK(!f.cs.sync.usc_inval_elided);
   CHECK((vdm_barrier_word & AGX_VDM_BARRIER_CORE_USC_INVAL) != 0);
   hk_sync_end_rendering(cmd, false);

   /* 4. Render Pass C (r3) transitions img_b back to COLOR_ATTACHMENT_OPTIMAL
    *    via a narrowed attachment-only barrier and writes img_b: WAR wait on
    *    Render Pass B (f.cs) must be preserved via f.cs.sync.read_img_bloom. */
   const VkImageMemoryBarrier2 frag_to_att_b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo dep_war_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &frag_to_att_b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_war_b, true);

   struct hk_cs r3 = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_b.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_b,
                                   va_b + 0x10000ull, va_b, va_b + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_b;
   list_addtail(&r3.node, &cmd->control_streams);
   struct hk_cs *r3_slot = &r3;
   hk_sync_stream_created(cmd, &r3, &r3_slot, false);
   CHECK(r3.sync.dep[HK_SYNC_VDM].cut == &f.cs);
   hk_sync_end_rendering(cmd, false);

   /* 5. Push-descriptor inline rebind and descriptor-buffer offset rebind on
    *    the fast direct-draw path: both must track read_img_bloom and
    *    materialize deferred frag_img_barriers[]. */
   uint64_t va_d = va_out + 0x1000000ull;
   while (hk_sync_image_bloom(va_d) & (bloom_a | bloom_b | bloom_c | bloom_out))
      va_d += 0x10000ull;
   const uint64_t bloom_d = hk_sync_image_bloom(va_d);
   uint64_t va_out2 = va_d + 0x1000000ull;
   while (hk_sync_image_bloom(va_out2) &
          (bloom_a | bloom_b | bloom_c | bloom_out | bloom_d))
      va_out2 += 0x10000ull;
   const uint64_t bloom_out2 = hk_sync_image_bloom(va_out2);

   struct hk_image img_d = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_d}},
   };
   struct hk_image img_out2 = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_out2}},
   };

   struct hk_cs r_c = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_c.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_c,
                                   va_c + 0x10000ull, va_c, va_c + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_c;
   list_addtail(&r_c.node, &cmd->control_streams);
   struct hk_cs *r_c_slot = &r_c;
   hk_sync_stream_created(cmd, &r_c, &r_c_slot, false);
   hk_sync_end_rendering(cmd, false);

   VkImageMemoryBarrier2 att_to_frag_c = att_to_frag_b;
   att_to_frag_c.image = hk_image_to_handle(&img_c);
   const VkDependencyInfo dep_c = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_c,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_c, true);

   struct hk_cs r_d = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_d.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_d,
                                   va_d + 0x10000ull, va_d, va_d + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_d;
   list_addtail(&r_d.node, &cmd->control_streams);
   struct hk_cs *r_d_slot = &r_d;
   hk_sync_stream_created(cmd, &r_d, &r_d_slot, false);
   hk_sync_end_rendering(cmd, false);

   VkImageMemoryBarrier2 att_to_frag_d = att_to_frag_b;
   att_to_frag_d.image = hk_image_to_handle(&img_d);
   const VkDependencyInfo dep_d = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_d,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_d, true);

   struct hk_cs r4 = f.cs;
   memset(&r4.sync, 0, sizeof(r4.sync));
   r4.current = f.vdm_buf;
   r4.start = f.vdm_buf;
   r4.end = f.vdm_buf + 16384;
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_out2.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_out2,
                                   va_out2 + 0x10000ull, va_out2,
                                   va_out2 + 0x10000ull, 0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_out2;
   list_addtail(&r4.node, &cmd->control_streams);
   cmd->current_cs.gfx = &r4;
   hk_sync_stream_created(cmd, &r4, &cmd->current_cs.gfx, false);

   /* Re-arm fast draw on r4 with set1_a (TexA). */
   VkDescriptorSet s1a = hk_descriptor_set_to_handle(&f.set1_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a, 0,
                            NULL);
   struct hk_descriptor_state *desc = &gfx->descriptors;
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);
   struct agx_draw arm_draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &r4, 0, arm_draw, false, false, false,
                                false);
   CHECK(fast->valid && fast->desc_rebind_ready);
   hk_note_pre_raster_images_ex(cmd, &r4, true);
   CHECK(r4.sync.read_img_bloom == bloom_a);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == NULL);

   /* Inline push-descriptor rebind referencing img_c waits on r_c (not r_d). */
   struct hk_push_descriptor_set push1 = {
      .size = 64,
      .data_dirty = true,
      .gfx_img_bloom = bloom_c,
   };
   memset(push1.data, 0x5a, 64);
   desc->push[1] = &push1;
   desc->push_active |= BITFIELD_BIT(1);
   desc->push_dirty |= BITFIELD_BIT(1);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((r4.sync.read_img_bloom & bloom_c) == bloom_c);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == &r_c);
   desc->push[1] = NULL;
   desc->push_active &= ~BITFIELD_BIT(1);

   /* Descriptor-buffer offset rebind fails closed to UINT64_MAX and waits on
    * the latest deferred barrier (r_d). */
   cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
   const uint32_t db_idx = 0;
   const VkDeviceSize db_off = 0x200;
   const VkSetDescriptorBufferOffsetsInfoEXT db_oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 1,
      .setCount = 1,
      .pBufferIndices = &db_idx,
      .pOffsets = &db_off,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &db_oi);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(r4.sync.read_img_bloom == UINT64_MAX);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == &r_d);
   hk_sync_end_rendering(cmd, false);

   fixture_fini(&f);
   printf("PASS test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier\n");
}

int
main(void)
{
   test_vertex_uniform_prefixes();
   test_fs_only_sets_rebind_and_zero_root_upload();
   test_preamble_vs_descbuf_and_full_obj_rebind();
   test_declines_and_guardrails();
   test_fast_ppp_word_parity_and_dyn_desc_rebind();
   test_descbuf_noop_does_not_split_m5_pass_merge();
   test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier();
   return 0;
}
