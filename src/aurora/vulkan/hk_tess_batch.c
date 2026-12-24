/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_tess_batch.h"
#include "aurora/libagx/tessellator.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"

static bool
stage_batch_open(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                 unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (!stages[i])
         stages[i] = hk_cs_create(cmd, true);

      if (!stages[i]) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
   }

   return true;
}

/* No launch followed the last drop (an empty grid): the barrier, still in
 * place behind current, comes back before anything else follows. */
static void
stage_batch_restore(struct hk_device *dev, struct hk_cs **stages,
                    void **dropped, bool *dropped_mem, unsigned stage)
{
   struct hk_cs *cs = stages[stage];
   if (dropped[stage] &&
       (uint8_t *)cs->current + AGX3_CDM_BARRIER_SIZE == dropped[stage]) {
      cs->current = dropped[stage];
      if (agx_chip_is_agx3d(dev->dev.chip)) {
         cs->strong_flush_end = cs->current;
         if (dropped_mem && dropped_mem[stage])
            cs->memory_flush_end = cs->current;
      } else {
         cs->weak_barrier_end = cs->current;
      }
   }
   dropped[stage] = NULL;
   if (dropped_mem)
      dropped_mem[stage] = false;
}

static bool
stage_batch_g18_needs_flush(struct hk_cs **stages, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *cs = stages[i];
      if (!cs || !cs->stats.cmds)
         continue;
      /* Keep every G18G side stream strictly below HK_G18_BATCH_LAUNCHES
       * and within its single root chunk so neither hk_dispatch_g17g_native()
       * nor hk_dispatch_precomp() appends a mid-stream terminate record or
       * emits a chunk link. */
      if (cs->stats.cmds + 1 >= HK_G18_BATCH_LAUNCHES ||
          (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current) <= 0x2000)
         return true;
   }
   return false;
}

static struct hk_cs *
stage_batch_prepare(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                    void **dropped, bool *dropped_mem, unsigned stage,
                    bool allow_drop)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *cs = stages[stage];
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);

   stage_batch_restore(dev, stages, dropped, dropped_mem, stage);

   /* stage_batch_prepare() solely controls intra-stage barrier elision;
    * clear dispatch-level overlap markers so a non-overlapping launch
    * cannot have its trailing barrier rewound by the emitter. */
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = NULL;

   if (g18) {
      if (allow_drop && cs->stats.cmds &&
          cs->current == cs->strong_flush_end &&
          cs->current != cs->alias_pin) {
         dropped[stage] = cs->current;
         if (dropped_mem)
            dropped_mem[stage] = (cs->current == cs->memory_flush_end);
         cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
         cs->strong_flush_end = NULL;
         cs->memory_flush_end = NULL;
      }
      return cs;
   }

   /* Before the tail goes: a chunk link must still follow a barrier. */
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   if (allow_drop && cs->stats.cmds && cs->current == cs->weak_barrier_end &&
       cs->current != cs->alias_pin) {
      dropped[stage] = cs->current;
      cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
      cs->weak_barrier_end = NULL;
   }

   return cs;
}

static void
stage_batch_flush(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                  void **dropped, bool *dropped_mem, bool *last_overlap,
                  unsigned count, bool weak_inter_stage)
{
   /* Created by the first batched draw, and kept open until after this. */
   struct hk_cs *cs = cmd->current_cs.pre_gfx;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);

   int last_nonempty = -1;
   for (unsigned i = 0; i < count; ++i) {
      if (stages[i] && stages[i]->stats.cmds)
         last_nonempty = (int)i;
   }

   for (unsigned i = 0; i < count; ++i) {
      /* Every stage then ends in its last launch's trailing barrier, which the
       * flush below either strengthens in place or keeps (inline flags=5 on
       * G18G, or weak pure-SSBO ordering on coherent single-die AGX3B/C). */
      stage_batch_restore(dev, stages, dropped, dropped_mem, i);
      if (last_overlap)
         last_overlap[i] = false;
      struct hk_cs *stage = stages[i];
      stages[i] = NULL;

      /* An empty stream has no barrier at its end to take over. */
      if (stage->stats.cmds) {
         if (g18) {
            const size_t stage_bytes =
               (size_t)((uint8_t *)stage->current - (uint8_t *)stage->start);
            const bool need_rotate =
               !cs || cs->g18_dispatch_sealed || cs->stream_linked ||
               cs->stats.cmds + stage->stats.cmds > HK_G18_BATCH_LAUNCHES ||
               !hk_cs_space_fits(
                  (size_t)((uint8_t *)cs->end - (uint8_t *)cs->current),
                  stage_bytes, AGX_CDM_STREAM_LINK_LENGTH);
            if (need_rotate) {
               if (cs)
                  hk_cmd_buffer_end_compute_internal(cmd,
                                                     &cmd->current_cs.pre_gfx);
               cs = hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx,
                                                 true);
            }
            if (cs) {
               assert(!stage->stream_linked && !stage->g18_dispatch_sealed);
               if (!hk_cs_merge_cdm(cs, stage))
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_HOST_MEMORY);
               assert(cs->current == cs->strong_flush_end);
               if (hk_cmd_alias_scope(cmd)) {
                  if (cs->current != cs->memory_flush_end)
                     hk_cdm_cache_flush(dev, cs);
               } else {
                  hk_cdm_note_alias_site(cmd, cs);
               }
               if (cs->stats.cmds >= HK_G18_BATCH_LAUNCHES) {
                  hk_cmd_buffer_end_compute_internal(cmd,
                                                     &cmd->current_cs.pre_gfx);
                  cs = NULL;
               }
            }
         } else if (cs) {
            /* Copy a one-chunk stage into the current chunk, so its root takes
             * the next batch instead of fresh roots on every flush.
             * hk_cs_merge_cdm() copies only into an unlinked stream, but the
             * copy needs no more than room in the chunk being written. */
            const bool copy = !stage->stream_linked;
            if (copy)
               hk_ensure_cs_has_space(
                  cmd, cs, (uint8_t *)stage->current - (uint8_t *)stage->start);
            const bool linked = cs->stream_linked;
            cs->stream_linked &= !copy;
            if (!hk_cs_merge_cdm(cs, stage))
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_HOST_MEMORY);
            cs->stream_linked |= linked;

            /* The next stage reads what this one wrote. No chunk link may come
             * between the copy and this, which needs no room. */
            assert(cs->current == cs->weak_barrier_end);
            if (!weak_inter_stage || (int)i == last_nonempty) {
               hk_cdm_cache_flush(dev, cs);
            } else {
               cs->app_dispatch_end = NULL;
               cs->overlap_precomp_end = NULL;
               hk_cdm_note_alias_site(cmd, cs);
            }
         }
      }

      /* A stage the merge linked to instead is part of cs now. */
      const struct agx_ptr root = stage->chunk;
      const bool reuse =
         !stage->stream_linked && (!cs || root.cpu != cs->chunk.cpu);
      hk_cs_destroy(stage);
      if (reuse)
         stages[i] = hk_cs_create_at(cmd, true, root);
   }
}

static void
stage_batch_reset(struct hk_cs **stages, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (stages[i])
         hk_cs_destroy(stages[i]);
   }
}

bool
hk_tess_batch_open(struct hk_cmd_buffer *cmd)
{
   return stage_batch_open(cmd, cmd->tess_batch.stages, HK_TESS_STAGES);
}

struct hk_cs *
hk_tess_batch_stage(struct hk_cmd_buffer *cmd, enum hk_tess_stage stage)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_tess_batch *batch = &cmd->tess_batch;
   const bool allow_drop = !HK_PERF(dev, FULLCDMBARRIER);
   return stage_batch_prepare(cmd, batch->stages, batch->dropped,
                              batch->dropped_mem, stage, allow_drop);
}

static bool
grid_is_empty_direct(struct agx_grid grid)
{
   return !agx_is_indirect(grid) &&
          (!grid.count[0] || !grid.count[1] || !grid.count[2]);
}

static void
stage_batch_dispatch_shader(struct hk_cmd_buffer *cmd, struct hk_cs **stages,
                            void **dropped, bool *dropped_mem,
                            bool *last_overlap, unsigned stage,
                            struct hk_shader *shader, struct agx_grid grid,
                            struct agx_workgroup wg, bool m5)
{
   if (agx_is_shader_empty(&shader->b) || grid_is_empty_direct(grid))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   const bool direct = !agx_is_indirect(grid);
   const struct hk_linked_shader *linked = shader->only_linked;
   if (!linked && shader->info.stage == MESA_SHADER_VERTEX)
      linked = cmd->state.gfx.linked[MESA_SHADER_VERTEX];
   const uint32_t scratch =
      MAX2(MAX2(shader->b.info.scratch_size,
                shader->b.info.agx3_spectpr_scratch_size),
           linked ? MAX2(linked->b.scratch_size,
                         linked->b.agx3_spectpr_scratch_size)
                  : 0);
   const bool mode_ok =
      direct || (!g18 && grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL &&
                 agx_chip_elide_app_dispatch_barrier(dev->dev.chip));
   const bool can_overlap =
      mode_ok && !HK_PERF(dev, FULLCDMBARRIER) &&
      !shader->b.info.uses_ray_traversal &&
      scratch <= HK_M5_OVERLAP_MAX_SCRATCH_B;

   struct hk_cs *cs = stage_batch_prepare(
      cmd, stages, dropped, dropped_mem, stage,
      can_overlap && last_overlap[stage]);
   const uint32_t cmds_before = cs->stats.cmds;
   if (g18) {
      hk_dispatch_g17g_native(cmd, cs, shader, grid, wg);
   } else if (m5) {
      hk_dispatch_m5_native(cmd, cs, shader, grid, wg);
   } else {
      hk_reserve_scratch(cmd, cs, shader);
      hk_dispatch_g17p_native(cmd, cs, shader, grid, wg);
   }
   /* Only update last_overlap when a launch actually landed, so an early-return
    * error or empty dispatch cannot overwrite a preceding non-overlapping
    * launch's last_overlap=false and drop its required trailing barrier. */
   if (cs->stats.cmds != cmds_before)
      last_overlap[stage] = can_overlap;
}

void
hk_launch_tess_batched(struct hk_cmd_buffer *cmd, struct hk_shader *vs,
                       struct hk_shader *tcs, struct agx_grid grid_vs,
                       struct agx_grid grid_tcs, struct agx_grid grid_tess,
                       struct hk_tess_info info, uint64_t state)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_tess_batch *batch = &cmd->tess_batch;
   if (g18 && batch->draws &&
       stage_batch_g18_needs_flush(batch->stages, HK_TESS_STAGES))
      hk_tess_batch_flush(cmd);
   if (!hk_tess_batch_open(cmd))
      return;

   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   /* As hk_dispatch_with_local_size(), without its flush. */
   if (!agx_is_shader_empty(&vs->b)) {
      if (vs->info.writes_images || vs->b.info.uses_ray_traversal)
         batch->writes_images = true;
      stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                                  batch->dropped_mem, batch->last_overlap,
                                  HK_TESS_STAGE_VS, vs, grid_vs,
                                  agx_workgroup(64, 1, 1), m5);
   }
   if (!agx_is_shader_empty(&tcs->b)) {
      if (tcs->info.writes_images || tcs->b.info.uses_ray_traversal)
         batch->writes_images = true;
      const struct agx_workgroup wg =
         agx_workgroup(tcs->info.tess.tcs_output_patch_size, 1, 1);
      stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                                  batch->dropped_mem, batch->last_overlap,
                                  HK_TESS_STAGE_TCS, tcs, grid_tcs, wg, m5);
   }

   /* Precompiled kernels record into the pre-graphics stream: stand each
    * stage's side stream in for it. Batched draws count nothing, so the
    * prefix sum has no counters to increment. */
   struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
   batch->recording = true;

   cmd->current_cs.pre_gfx = hk_tess_batch_stage(cmd, HK_TESS_STAGE_COUNT);
   libagx_tessellate(cmd, grid_tess, AGX_PREGFX, info.mode,
                     POLY_TESS_MODE_COUNT, state);
   cmd->current_cs.pre_gfx = hk_tess_batch_stage(cmd, HK_TESS_STAGE_PREFIX_SUM);
   libagx_prefix_sum_tess(cmd, agx_1d(1024), AGX_PREGFX, state, 0, 0, 0,
                          false);
   cmd->current_cs.pre_gfx = hk_tess_batch_stage(cmd, HK_TESS_STAGE_TESSELLATE);
   libagx_tessellate(cmd, grid_tess, AGX_PREGFX, info.mode,
                     POLY_TESS_MODE_WITH_COUNTS, state);

   cmd->current_cs.pre_gfx = pre_gfx;
   batch->recording = false;
   batch->draws++;
}

void
hk_launch_gs_batched(struct hk_cmd_buffer *cmd,
                     const struct libagx_gs_setup_indirect_args *gsi,
                     struct hk_shader *vs, struct hk_shader *main,
                     struct agx_grid grid_vs, struct agx_grid grid_gs,
                     struct agx_workgroup wg)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_gs_batch *batch = &cmd->gs_batch;
   /* Pack 2-stage direct GS batches at HK_G18_BATCH_LAUNCHES / 2 draws so
    * VS + GS fit together in a single 64-launch G18G CDM stream without
    * splitting across an extra submit. */
   if (g18 && batch->draws &&
       (batch->draws >= HK_G18_BATCH_LAUNCHES / 2 ||
        stage_batch_g18_needs_flush(batch->stages, HK_GS_STAGES)))
      hk_tess_batch_flush(cmd);
   if (!stage_batch_open(cmd, batch->stages, HK_GS_STAGES))
      return;

   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   if (gsi) {
      struct libagx_gs_setup_indirect_job *job = util_dynarray_grow(
         &batch->setup_jobs, struct libagx_gs_setup_indirect_job, 1);
      if (unlikely(job == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }

      *job = (struct libagx_gs_setup_indirect_job){
         .index_buffer = gsi->index_buffer,
         .draw = gsi->draw,
         .vp = gsi->vp,
         .p = gsi->p,
         .heap = gsi->heap,
         .vs_outputs = gsi->vs_outputs,
         .index_size_B = gsi->index_size_B,
         .index_buffer_range_el = gsi->index_buffer_range_el,
         .prim = gsi->prim,
         .is_prefix_summing = gsi->is_prefix_summing,
         .max_indices = gsi->max_indices,
         .shape = gsi->shape,
      };
   }

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                               batch->dropped_mem, batch->last_overlap,
                               HK_GS_STAGE_VS, vs, grid_vs, wg, m5);
   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped,
                               batch->dropped_mem, batch->last_overlap,
                               HK_GS_STAGE_GS, main, grid_gs, wg, m5);

   batch->draws++;
}

void
hk_launch_mesh_cons_batched(
   struct hk_cmd_buffer *cmd,
   const struct libagx_mesh_conservative_prep_job *prep_job,
   const struct libagx_mesh_conservative_finish_job *finish_job,
   struct hk_shader *mesh_sw, struct hk_shader *cons_main,
   struct agx_grid grid_mesh, struct agx_workgroup wg_mesh,
   struct agx_grid grid_gs)
{
   struct hk_mesh_cons_batch *batch = &cmd->mesh_cons_batch;
   if (!stage_batch_open(cmd, batch->stages, HK_MESH_CONS_STAGES))
      return;

   struct libagx_mesh_conservative_prep_job *pj = util_dynarray_grow(
      &batch->prep_jobs, struct libagx_mesh_conservative_prep_job, 1);
   if (unlikely(pj == NULL)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct libagx_mesh_conservative_finish_job *fj = util_dynarray_grow(
      &batch->finish_jobs, struct libagx_mesh_conservative_finish_job, 1);
   if (unlikely(fj == NULL)) {
      batch->prep_jobs.size -= sizeof(*pj);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *pj = *prep_job;
   *fj = *finish_job;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped, NULL,
                               batch->last_overlap, HK_MESH_CONS_STAGE_MESH,
                               mesh_sw, grid_mesh, wg_mesh, m5);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   stage_batch_dispatch_shader(cmd, batch->stages, batch->dropped, NULL,
                               batch->last_overlap, HK_MESH_CONS_STAGE_GS,
                               cons_main, grid_gs, agx_workgroup(64, 1, 1), m5);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   batch->draws++;
}

void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_tess_batch *tess = &cmd->tess_batch;
   if (tess->draws && !tess->recording) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool weak_inter_stage =
         agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) && !hk_cmd_alias_scope(cmd) &&
         !tess->writes_images;
      tess->draws = 0;
      tess->writes_images = false;
      stage_batch_flush(cmd, tess->stages, tess->dropped, tess->dropped_mem,
                        tess->last_overlap, HK_TESS_STAGES, weak_inter_stage);
   }

   struct hk_gs_batch *gs = &cmd->gs_batch;
   if (gs->draws && !gs->recording) {
      gs->draws = 0;
      const uint32_t setup_count = util_dynarray_num_elements(
         &gs->setup_jobs, struct libagx_gs_setup_indirect_job);
      if (setup_count) {
         struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
         gs->recording = true;
         cmd->current_cs.pre_gfx = gs->stages[HK_GS_STAGE_SETUP];
         if (setup_count == 1) {
            const struct libagx_gs_setup_indirect_job *j = gs->setup_jobs.data;
            const struct libagx_gs_setup_indirect_args single = {
               .index_buffer = j->index_buffer,
               .draw = j->draw,
               .vp = j->vp,
               .p = j->p,
               .heap = j->heap,
               .vs_outputs = j->vs_outputs,
               .index_size_B = j->index_size_B,
               .index_buffer_range_el = j->index_buffer_range_el,
               .prim = j->prim,
               .is_prefix_summing = j->is_prefix_summing,
               .max_indices = j->max_indices,
               .shape = j->shape,
            };
            libagx_gs_setup_indirect_struct(cmd, agx_1d(1), AGX_PREGFX, single);
         } else {
            const size_t bytes =
               (size_t)setup_count * sizeof(struct libagx_gs_setup_indirect_job);
            const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
            if (!jobs.cpu) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            } else {
               memcpy(jobs.cpu, gs->setup_jobs.data, bytes);
               libagx_gs_setup_indirect_batch(cmd, agx_1d(setup_count),
                                              AGX_PREGFX, jobs.gpu,
                                              setup_count);
            }
         }
         cmd->current_cs.pre_gfx = pre_gfx;
         gs->recording = false;
         util_dynarray_clear(&gs->setup_jobs);
      }
      stage_batch_flush(cmd, gs->stages, gs->dropped, gs->dropped_mem,
                        gs->last_overlap, HK_GS_STAGES, false);
   }

   struct hk_mesh_cons_batch *mc = &cmd->mesh_cons_batch;
   if (mc->draws && !mc->recording) {
      mc->draws = 0;
      struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
      mc->recording = true;

      const uint32_t prep_count = util_dynarray_num_elements(
         &mc->prep_jobs, struct libagx_mesh_conservative_prep_job);
      if (prep_count) {
         cmd->current_cs.pre_gfx = mc->stages[HK_MESH_CONS_STAGE_PREP];
         if (prep_count == 1) {
            const struct libagx_mesh_conservative_prep_job *j =
               mc->prep_jobs.data;
            libagx_mesh_conservative_prep(cmd, agx_1d(1), AGX_PREGFX,
                                          j->params, j->vp, j->out_dispatch,
                                          j->heap, j->info);
         } else {
            const size_t bytes =
               (size_t)prep_count *
               sizeof(struct libagx_mesh_conservative_prep_job);
            const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
            if (!jobs.cpu) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            } else {
               memcpy(jobs.cpu, mc->prep_jobs.data, bytes);
               libagx_mesh_conservative_prep_batch(cmd, agx_1d(prep_count),
                                                   AGX_PREGFX, jobs.gpu,
                                                   prep_count);
            }
         }
         util_dynarray_clear(&mc->prep_jobs);
      }

      const uint32_t finish_count = util_dynarray_num_elements(
         &mc->finish_jobs, struct libagx_mesh_conservative_finish_job);
      if (finish_count) {
         cmd->current_cs.pre_gfx = mc->stages[HK_MESH_CONS_STAGE_FINISH];
         if (finish_count == 1) {
            const struct libagx_mesh_conservative_finish_job *j =
               mc->finish_jobs.data;
            libagx_mesh_conservative_finish(cmd, agx_1d(1), AGX_PREGFX,
                                            j->draw_cmd, j->vp, j->p, j->heap,
                                            j->max_indices, j->shape_u32,
                                            j->prim_u32);
         } else {
            const size_t bytes =
               (size_t)finish_count *
               sizeof(struct libagx_mesh_conservative_finish_job);
            const struct agx_ptr jobs = hk_pool_alloc(cmd, bytes, 8);
            if (!jobs.cpu) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
            } else {
               memcpy(jobs.cpu, mc->finish_jobs.data, bytes);
               libagx_mesh_conservative_finish_batch(cmd, agx_1d(finish_count),
                                                     AGX_PREGFX, jobs.gpu,
                                                     finish_count);
            }
         }
         util_dynarray_clear(&mc->finish_jobs);
      }

      cmd->current_cs.pre_gfx = pre_gfx;
      mc->recording = false;
      stage_batch_flush(cmd, mc->stages, mc->dropped, NULL, mc->last_overlap,
                        HK_MESH_CONS_STAGES, false);
   }
}

void
hk_tess_batch_reset(struct hk_cmd_buffer *cmd)
{
   stage_batch_reset(cmd->tess_batch.stages, HK_TESS_STAGES);
   cmd->tess_batch = (struct hk_tess_batch){0};

   util_dynarray_fini(&cmd->gs_batch.setup_jobs);
   stage_batch_reset(cmd->gs_batch.stages, HK_GS_STAGES);
   cmd->gs_batch = (struct hk_gs_batch){0};

   util_dynarray_fini(&cmd->mesh_cons_batch.prep_jobs);
   util_dynarray_fini(&cmd->mesh_cons_batch.finish_jobs);
   stage_batch_reset(cmd->mesh_cons_batch.stages, HK_MESH_CONS_STAGES);
   cmd->mesh_cons_batch = (struct hk_mesh_cons_batch){0};
}
