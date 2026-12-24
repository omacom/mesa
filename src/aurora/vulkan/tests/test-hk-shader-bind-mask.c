/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify:
 * 1. hk_api_shader_update_fast_bind() computes fast_bind_only accurately for
 *    clean shaders vs shaders with lazy-emulation sources, Tier-0/1 reopt
 *    hooks, or folded_passthrough_gs.
 * 2. hk_cmd_bind_graphics_shader() takes the fast_bind_only early-out on
 *    unchanged rebinds without dirtying shaders or clearing
 *    last_graphics_pipeline, and clears all *_free_stages bits when replacing
 *    a slow-bind shader with a fast_bind_only shader.
 * 3. cmd->state.gfx.non_vs_fs_stage_mask tracks bound non-VS/FS graphics
 *    stages (TCS, TES, GS, TASK, MESH), excludes folded_passthrough_gs, and
 *    is cleared by hk_cmd_invalidate_graphics_state().
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static struct hk_api_shader *
alloc_shader(mesa_shader_stage stage)
{
   const unsigned n = hk_num_variants(stage);
   struct hk_api_shader *s =
      calloc(1, sizeof(*s) + n * sizeof(struct hk_shader));
   assert(s != NULL);
   s->vk.stage = stage;
   s->variant_flags_valid = true;
   hk_api_shader_update_fast_bind(s);
   return s;
}

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);
   f->dev.null_fs = alloc_shader(MESA_SHADER_FRAGMENT);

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

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
}

static void
fixture_fini(struct fixture *f)
{
   free(f->dev.null_fs);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
}

static void
test_fast_bind_flag(void)
{
   struct hk_api_shader *s = alloc_shader(MESA_SHADER_FRAGMENT);
   assert(s->fast_bind_only);

   int dummy = 0;

   s->folded_passthrough_gs = true;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->folded_passthrough_gs = false;

   s->tier0_origin = (struct hk_api_shader *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->tier0_origin = NULL;

   s->tier1_reopt = (struct hk_tier1_reopt *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->tier1_reopt = NULL;

   s->border_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->border_source = NULL;

   s->minmax_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->minmax_source = NULL;

   s->min_lod_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->min_lod_source = NULL;

   s->sparse_bda_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->sparse_bda_source = NULL;

   s->lod_bias_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->lod_bias_source = NULL;

   s->long_texel_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(s);
   assert(!s->fast_bind_only);
   s->long_texel_source = NULL;

   hk_api_shader_update_fast_bind(s);
   assert(s->fast_bind_only);

   free(s);
   printf("PASS test_fast_bind_flag\n");
}

static void
test_non_vs_fs_mask_and_rebind(void)
{
   struct fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   struct hk_api_shader *vs = alloc_shader(MESA_SHADER_VERTEX);
   struct hk_api_shader *fs = alloc_shader(MESA_SHADER_FRAGMENT);
   struct hk_api_shader *fs_slow = alloc_shader(MESA_SHADER_FRAGMENT);
   struct hk_api_shader *tcs = alloc_shader(MESA_SHADER_TESS_CTRL);
   struct hk_api_shader *tes = alloc_shader(MESA_SHADER_TESS_EVAL);
   struct hk_api_shader *gs = alloc_shader(MESA_SHADER_GEOMETRY);
   struct hk_api_shader *gs_folded = alloc_shader(MESA_SHADER_GEOMETRY);
   struct hk_api_shader *task = alloc_shader(MESA_SHADER_TASK);
   struct hk_api_shader *mesh = alloc_shader(MESA_SHADER_MESH);

   int dummy = 0;
   fs_slow->border_source = (struct hk_border_source *)&dummy;
   hk_api_shader_update_fast_bind(fs_slow);
   assert(!fs_slow->fast_bind_only);

   gs_folded->folded_passthrough_gs = true;
   hk_api_shader_update_fast_bind(gs_folded);
   assert(!gs_folded->fast_bind_only);

   /* VS + FS keep non_vs_fs_stage_mask == 0. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs);
   assert(gfx->non_vs_fs_stage_mask == 0);
   assert(gfx->shaders[MESA_SHADER_VERTEX] == vs);
   assert(gfx->shaders[MESA_SHADER_FRAGMENT] == fs);

   /* Identical fast_bind_only rebind returns early without dirtying or
    * clearing last_graphics_pipeline. */
   const struct vk_pipeline *sentinel =
      (const struct vk_pipeline *)(uintptr_t)0x12340000ULL;
   cmd->vk.last_graphics_pipeline = sentinel;
   gfx->shaders_dirty = 0;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs);
   assert(gfx->shaders_dirty == 0);
   assert(cmd->vk.last_graphics_pipeline == sentinel);

   /* Null FS binds dev->null_fs and rebinding NULL FS is a fast no-op. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
   assert(gfx->shaders[MESA_SHADER_FRAGMENT] == f.dev.null_fs);
   cmd->vk.last_graphics_pipeline = sentinel;
   gfx->shaders_dirty = 0;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, NULL);
   assert(gfx->shaders_dirty == 0);
   assert(cmd->vk.last_graphics_pipeline == sentinel);

   /* Slow-bind FS sets border_free_stages; replacing with fast_bind_only FS
    * clears it cleanly. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_slow);
   assert(gfx->border_free_stages == BITFIELD_BIT(MESA_SHADER_FRAGMENT));
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs);
   assert(gfx->border_free_stages == 0);

   /* Binding each non-VS/FS stage sets its exact bit; unbinding clears it. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_CTRL, tcs);
   assert(gfx->non_vs_fs_stage_mask == BITFIELD_BIT(MESA_SHADER_TESS_CTRL));

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_EVAL, tes);
   assert(gfx->non_vs_fs_stage_mask ==
          (BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |
           BITFIELD_BIT(MESA_SHADER_TESS_EVAL)));

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, gs);
   assert(gfx->non_vs_fs_stage_mask ==
          (BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |
           BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |
           BITFIELD_BIT(MESA_SHADER_GEOMETRY)));

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TASK, task);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_MESH, mesh);
   assert(gfx->non_vs_fs_stage_mask == HK_NON_VS_FS_GFX_STAGE_MASK);

   /* Folded passthrough GS clears MESA_SHADER_GEOMETRY bit and sets folded_gs. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, gs_folded);
   assert(gfx->folded_gs);
   assert(gfx->shaders[MESA_SHADER_GEOMETRY] == NULL);
   assert((gfx->non_vs_fs_stage_mask & BITFIELD_BIT(MESA_SHADER_GEOMETRY)) == 0);

   /* Unbinding folded GS clears folded_gs and keeps bit clear. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);
   assert(!gfx->folded_gs);
   assert((gfx->non_vs_fs_stage_mask & BITFIELD_BIT(MESA_SHADER_GEOMETRY)) == 0);

   /* Unbinding remaining non-VS/FS stages returns mask to 0. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_CTRL, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_EVAL, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TASK, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_MESH, NULL);
   assert(gfx->non_vs_fs_stage_mask == 0);

   /* hk_cmd_invalidate_graphics_state() zeroes non_vs_fs_stage_mask. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, gs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_MESH, mesh);
   assert(gfx->non_vs_fs_stage_mask ==
          (BITFIELD_BIT(MESA_SHADER_GEOMETRY) |
           BITFIELD_BIT(MESA_SHADER_MESH)));
   hk_cmd_invalidate_graphics_state(cmd);
   assert(gfx->non_vs_fs_stage_mask == 0);
   assert(gfx->shaders[MESA_SHADER_GEOMETRY] == NULL);
   assert(gfx->shaders[MESA_SHADER_MESH] == NULL);

   free(mesh);
   free(task);
   free(gs_folded);
   free(gs);
   free(tes);
   free(tcs);
   free(fs_slow);
   free(fs);
   free(vs);
   fixture_fini(&f);
   printf("PASS test_non_vs_fs_mask_and_rebind\n");
}

int
main(void)
{
   test_fast_bind_flag();
   test_non_vs_fs_mask_and_rebind();
   return 0;
}
