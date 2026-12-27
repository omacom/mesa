/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only regression tests for AGX3B compact 88B vs candidate 304B ray-query
 * CDM stream splitting, control-stream merge gating, indirect SCS contract
 * validation, and shader-binary deserialization gating. */
#undef NDEBUG
#include <assert.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_compile.h"
#include "agx_nir_gen1_ray_query.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "aurora/lib/agx_abi.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "util/blob.h"
#include "vk_alloc.h"

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_bo state_bo;
   struct agx_bo compact_bo;
   uint8_t streams_buf[16 * 1024 * 64];
};

static struct fixture g_fixture;

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.params.gpu_generation = 17;
   f->pdev.dev.params.num_clusters_total = 2;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.gpu_generation = 17;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.gen1_native_rq = true;
   f->dev.gen1_rq_instances = true;
   f->dev.gen1_rq_candidates = true;
   f->dev.gen1_rq_state = &f->state_bo;
   f->dev.gen1_rq_compact_state = &f->compact_bo;
   u_rwlock_init(&f->dev.host_alias.patch_lock);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.control_streams);
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;
   f->cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f->cmd.large_bos = UTIL_DYNARRAY_INIT;
   f->cmd.uploader.streams.map = f->streams_buf;
   f->cmd.uploader.streams.capacity = sizeof(f->streams_buf);
   f->cmd.uploader.streams.base = UINT64_C(0x20000000);
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
}

static struct hk_cs *
alloc_cdm_cs(struct hk_cmd_buffer *cmd, uint8_t *buf, size_t cap, size_t used,
             uint32_t cmds, bool gen1_rq, bool compact)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = buf;
   cs->current = buf + used;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;
   cs->sync.kind = HK_SYNC_COMPUTE;
   cs->gen1_native_rq = gen1_rq;
   cs->gen1_native_rq_compact = compact;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
test_agx3b_rq_stream_split_and_sync_cut(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   /* 1. Start with a compact 88B ray-query dispatch on cs1. */
   struct hk_cs *cs1 = hk_cmd_buffer_get_cs(&f->cmd, true);
   assert(cs1 != NULL);
   cs1->gen1_native_rq = true;
   cs1->gen1_native_rq_compact = true;
   cs1->stats.cmds = 1;
   cs1->stats.calls = 1;
   cs1->current = (uint8_t *)cs1->start + 64;

   /* Same-profile compact dispatch and non-RQ dispatch stay in cs1. */
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs1,
                                            true, true) == cs1);
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs1,
                                            false, false) == cs1);
   assert(list_length(&f->cmd.control_streams) == 1);

   /* 2. Switching to a candidate 304B ray-query dispatch splits into cs2 with
    * an explicit sync cut waiting on cs1. */
   struct hk_cs *cs2 = hk_cmd_buffer_agx3b_rq_profile_cs(
      &f->cmd, &f->cmd.current_cs.cs, cs1, true, false);
   assert(cs2 != NULL && cs2 != cs1);
   assert(f->cmd.current_cs.cs == cs2);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(!cs2->gen1_native_rq && !cs2->gen1_native_rq_compact);
   assert(cs2->sync.dep[hk_sync_sq(cs1)].cut == cs1);

   cs2->gen1_native_rq = true;
   cs2->gen1_native_rq_compact = false;
   cs2->stats.cmds = 1;
   cs2->stats.calls = 1;
   cs2->current = (uint8_t *)cs2->start + 64;

   /* Same-profile candidate dispatch stays in cs2. */
   assert(hk_cmd_buffer_agx3b_rq_profile_cs(&f->cmd, &f->cmd.current_cs.cs, cs2,
                                            true, false) == cs2);
   assert(list_length(&f->cmd.control_streams) == 2);

   /* 3. Switching back to compact 88B splits into cs3 waiting on cs2. */
   struct hk_cs *cs3 = hk_cmd_buffer_agx3b_rq_profile_cs(
      &f->cmd, &f->cmd.current_cs.cs, cs2, true, true);
   assert(cs3 != NULL && cs3 != cs2 && cs3 != cs1);
   assert(f->cmd.current_cs.cs == cs3);
   assert(list_length(&f->cmd.control_streams) == 3);
   assert(!cs3->gen1_native_rq && !cs3->gen1_native_rq_compact);
   assert(cs3->sync.dep[hk_sync_sq(cs2)].cut == cs2);

   cs3->gen1_native_rq = true;
   cs3->gen1_native_rq_compact = true;
   cs3->stats.cmds = 1;
   cs3->stats.calls = 1;
   cs3->current = (uint8_t *)cs3->start + 64;

   hk_cmd_buffer_end_compute(&f->cmd);
   assert(f->cmd.current_cs.cs == NULL);

   /* 4. vkEndCommandBuffer's merge pass must keep all three alternating-profile
    * streams unmerged and preserve their distinct gen1_native_rq_compact flags. */
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 3);

   struct hk_cs *seen[3] = {NULL, NULL, NULL};
   unsigned idx = 0;
   list_for_each_entry(struct hk_cs, it, &f->cmd.control_streams, node) {
      assert(idx < 3);
      seen[idx++] = it;
   }
   assert(seen[0] == cs1 && seen[0]->gen1_native_rq &&
          seen[0]->gen1_native_rq_compact);
   assert(seen[1] == cs2 && seen[1]->gen1_native_rq &&
          !seen[1]->gen1_native_rq_compact);
   assert(seen[2] == cs3 && seen[2]->gen1_native_rq &&
          seen[2]->gen1_native_rq_compact);

   /* 5. Submit-time sync resolution emits explicit CDM barriers across cuts. */
   struct hk_queue queue = {0};
   struct hk_cmd_buffer *cmds[] = {&f->cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));
   assert(cs1->sync.resolved.index == 1);
   assert(cs2->sync.resolved.index == 2);
   assert(cs3->sync.resolved.index == 3);
   assert(cs2->sync.resolved.barrier[HK_SYNC_CDM] == cs1->sync.resolved.index);
   assert(cs3->sync.resolved.barrier[HK_SYNC_CDM] == cs2->sync.resolved.index);

   fixture_fini(f);
}

static void
test_agx3b_rq_merge_control_streams_matrix(void)
{
   struct fixture *f = &g_fixture;
   static uint8_t buf_a[0x1000], buf_b[0x1000], buf_c[0x1000];

   /* 1. [compact, candidate] stay separate. */
   fixture_init(f);
   struct hk_cs *a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   struct hk_cs *b = alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(b->gen1_native_rq && !b->gen1_native_rq_compact);
   fixture_fini(f);

   /* 2. [candidate, compact] stay separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, false);
   b = alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->gen1_native_rq && !a->gen1_native_rq_compact);
   assert(b->gen1_native_rq && b->gen1_native_rq_compact);
   fixture_fini(f);

   /* 3. [compact, compact] merge into one compact stream. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 1);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   fixture_fini(f);

   /* 4. [candidate, candidate] merge into one candidate stream. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 1);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && !a->gen1_native_rq_compact);
   fixture_fini(f);

   /* 5. [compact, non-RQ, candidate]: first two merge as compact, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, true, true);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, false, false);
   struct hk_cs *c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && !c->gen1_native_rq_compact);
   fixture_fini(f);

   /* 6. [non-RQ, compact, candidate]: first two merge as compact, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, false, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, true);
   c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, false);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && !c->gen1_native_rq_compact);
   fixture_fini(f);

   /* 7. [non-RQ, candidate, compact]: first two merge as candidate, third stays separate. */
   fixture_init(f);
   a = alloc_cdm_cs(&f->cmd, buf_a, sizeof(buf_a), 64, 1, false, false);
   alloc_cdm_cs(&f->cmd, buf_b, sizeof(buf_b), 64, 1, true, false);
   c = alloc_cdm_cs(&f->cmd, buf_c, sizeof(buf_c), 64, 1, true, true);
   hk_cmd_buffer_merge_control_streams(&f->cmd);
   assert(list_length(&f->cmd.control_streams) == 2);
   assert(a->stats.cmds == 2 && a->gen1_native_rq && !a->gen1_native_rq_compact);
   assert(c->stats.cmds == 1 && c->gen1_native_rq && c->gen1_native_rq_compact);
   fixture_fini(f);
}

static void
test_agx3b_rq_indirect_contract(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   struct hk_gen1_rt_indirect_contract compact = {0};
   const uint64_t compact_layout =
      hk_gen1_ray_query_scs_layout_for(&f->dev, false);
   assert(compact_layout == HK_GEN1_RT_COMPACT_LAYOUT);
   assert(hk_gen1_rt_indirect_contract_init(compact_layout, &compact));
   assert(compact.cliques == 96);
   assert(compact.physical_slots == HK_GEN1_RQ_PHYSICAL_SLOTS);
   assert(compact.query_base == 0x2f8000);
   assert(compact.query_stride == 88u * 32u);
   assert(compact.driver_end == 0x2f8000 + 96u * 88u * 32u);

   struct hk_gen1_rt_indirect_contract candidate = {0};
   const uint64_t candidate_layout =
      hk_gen1_ray_query_scs_layout_for(&f->dev, true);
   assert(candidate_layout == HK_GEN1_RT_CANDIDATE_LAYOUT);
   assert(hk_gen1_rt_indirect_contract_init(candidate_layout, &candidate));
   assert(candidate.cliques == 96);
   assert(candidate.physical_slots == HK_GEN1_RQ_PHYSICAL_SLOTS);
   assert(candidate.query_base == 0x2f8000);
   assert(candidate.query_stride == 304u * 32u);
   assert(candidate.driver_end == 0x2f8000 + 96u * 304u * 32u);

   /* Every native AGX3B libagx table must satisfy the indirect trace-rays
    * setup metadata contract (including when rodata folds away and push_count
    * equals AGX_ABI_AGX3_PRECOMP_ARG_HALFS + sizeof(args) / 2 == 24). */
   const uint32_t *const *agx3b_tables[] = {
      libagx_g15g,
      libagx_g15s,
      libagx_g16g,
      libagx_g17p,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_tables); ++i) {
      const struct agx_precompiled_kernel_info *setup_info =
         (const void *)agx3b_tables[i][LIBAGX_TRACE_RAYS_INDIRECT_SETUP];
      assert(hk_gen1_trace_rays_indirect_setup_info_valid(setup_info));
   }

   struct agx_precompiled_kernel_info synth =
      *(const struct agx_precompiled_kernel_info *)
         libagx_g16g[LIBAGX_TRACE_RAYS_INDIRECT_SETUP];
   synth.push_count = AGX_ABI_AGX3_PRECOMP_ARG_HALFS +
                      sizeof(struct libagx_trace_rays_indirect_setup_args) / 2;
   assert(hk_gen1_trace_rays_indirect_setup_info_valid(&synth));
   synth.push_count--;
   assert(!hk_gen1_trace_rays_indirect_setup_info_valid(&synth));
   assert(!hk_gen1_trace_rays_indirect_setup_info_valid(NULL));

   /* Reject unsupported layouts and NULL out pointer. */
   assert(!hk_gen1_rt_indirect_contract_init(0, &compact));
   assert(!hk_gen1_rt_indirect_contract_init(UINT64_C(0x0028000060000070),
                                             &compact));
   assert(!hk_gen1_rt_indirect_contract_init(compact_layout, NULL));

   fixture_fini(f);
}

static void
test_agx3b_rq_deserialize_requires_compact_state(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);

   struct hk_shader *in = calloc(1, sizeof(*in));
   struct hk_shader *out = calloc(1, sizeof(*out));
   assert(in && out);

   /* 1. Compact-RQ shader rejects when gen1_rq_compact_state is absent. */
   in->info.stage = MESA_SHADER_COMPUTE;
   in->info.agx3b_gen1_rq_compact = true;
   in->b.info.uses_ray_traversal = true;

   struct blob blob;
   blob_init(&blob);
   hk_shader_serialize(&f->dev.vk, in, &blob);
   assert(!blob.out_of_memory);

   f->dev.gen1_rq_compact_state = NULL;
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* 2. Same compact-RQ shader succeeds when gen1_rq_compact_state is present. */
   f->dev.gen1_rq_compact_state = &f->compact_bo;
   memset(out, 0, sizeof(*out));
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_SUCCESS);
   assert(out->info.agx3b_gen1_rq_compact);
   blob_finish(&blob);

   /* 3. Candidate-RQ shader succeeds even when gen1_rq_compact_state is NULL. */
   memset(in, 0, sizeof(*in));
   in->info.stage = MESA_SHADER_COMPUTE;
   in->info.agx3b_gen1_rq_compact = false;
   in->b.info.uses_ray_traversal = true;
   blob_init(&blob);
   hk_shader_serialize(&f->dev.vk, in, &blob);
   assert(!blob.out_of_memory);

   f->dev.gen1_rq_compact_state = NULL;
   memset(out, 0, sizeof(*out));
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_deserialize_shader(&f->dev, &reader, out, true, false) ==
          VK_SUCCESS);
   assert(!out->info.agx3b_gen1_rq_compact);
   blob_finish(&blob);

   free(out);
   free(in);
   fixture_fini(f);
}

static nir_shader *
build_compact_rq_shader(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "agx3b_compact_rq_layout_test");
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_rq_initialize(&b, &qd->def, nir_imm_int64(&b, 0x100000000ull),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                     nir_imm_float(&b, 0.001f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                     nir_imm_float(&b, 100.0f));
   nir_push_loop(&b);
   nir_def *more = nir_rq_proceed(&b, 1, &qd->def);
   nir_push_if(&b, nir_inot(&b, more));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *t = nir_rq_load(&b, 1, 32, &qd->def, .committed = true,
                            .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(&b, t, nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4, .write_mask = 1);
   return b.shader;
}

static void
test_agx3b_rq_compact_layout_all_agx3b_chips(void)
{
   struct fixture *f = &g_fixture;
   fixture_init(f);
   glsl_type_singleton_init_or_ref();

   nir_shader *cs = build_compact_rq_shader(MESA_SHADER_COMPUTE);
   nir_shader *fs = build_compact_rq_shader(MESA_SHADER_FRAGMENT);
   nir_shader *vs = build_compact_rq_shader(MESA_SHADER_VERTEX);

   /* Every native AGX3B chip (M3/M3 Pro/M3 Max/M4/M4 Pro/Max/A18 Pro) uses
    * the compact 88 B/thread Profile 1 layout for eligible compute queries. */
   const enum agx_chip agx3b_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3b_chips); ++i) {
      f->dev.dev.chip = agx3b_chips[i];
      f->pdev.dev.chip = agx3b_chips[i];

      const struct agx_gen1_ray_query_layout cs_layout =
         hk_gen1_ray_query_layout(&f->dev, cs, 0);
      assert(cs_layout.instance_traversal);
      assert(!cs_layout.candidates);
      assert(cs_layout.launch_header == 0x110000);
      assert(cs_layout.payload_uniform == 124);
      assert(cs_layout.status_uniform == 130);

      /* Graphics stages stay on the 304 B/thread candidate layout. */
      const struct agx_gen1_ray_query_layout fs_layout =
         hk_gen1_ray_query_layout(&f->dev, fs, 0);
      assert(fs_layout.candidates);
      assert(fs_layout.launch_header == 0x210000);

      const struct agx_gen1_ray_query_layout vs_layout =
         hk_gen1_ray_query_layout(&f->dev, vs, VK_SHADER_STAGE_FRAGMENT_BIT);
      assert(vs_layout.candidates);
      assert(vs_layout.launch_header == 0x210000);
   }

   /* Non-AGX3B chips do not select the AGX3B compact SCS layout. */
   const enum agx_chip non_agx3b_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_agx3b_chips); ++i) {
      f->dev.dev.chip = non_agx3b_chips[i];
      f->pdev.dev.chip = non_agx3b_chips[i];

      const struct agx_gen1_ray_query_layout cs_layout =
         hk_gen1_ray_query_layout(&f->dev, cs, 0);
      assert(cs_layout.candidates);
      assert(cs_layout.launch_header == 0x210000);
   }

   /* Without instance traversal enabled, compact SCS is not selected. */
   f->dev.dev.chip = AGX_CHIP_G15G;
   f->dev.gen1_rq_instances = false;
   f->dev.gen1_rq_candidates = false;
   const struct agx_gen1_ray_query_layout no_inst =
      hk_gen1_ray_query_layout(&f->dev, cs, 0);
   assert(!no_inst.instance_traversal);
   assert(!no_inst.candidates);
   assert(no_inst.status_uniform == 128);

   ralloc_free(vs);
   ralloc_free(fs);
   ralloc_free(cs);
   glsl_type_singleton_decref();
   fixture_fini(f);
}

static struct hk_api_shader *
alloc_test_api_shader(mesa_shader_stage stage, unsigned sample_variants)
{
   struct hk_api_shader *api = calloc(1, hk_api_shader_size(stage, sample_variants));
   assert(api != NULL);
   api->vk.stage = stage;
   api->g17p_sample_variants = sample_variants;
   return api;
}

static void
test_agx3b_rt_pipeline_rq_profile(void)
{
   struct hk_api_shader *no_rq = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *compact = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *candidate = alloc_test_api_shader(MESA_SHADER_COMPUTE, 0);
   struct hk_api_shader *mixed_var = alloc_test_api_shader(MESA_SHADER_COMPUTE, 2);

   compact->variants[0].b.info.uses_ray_traversal = true;
   compact->variants[0].info.agx3b_gen1_rq_compact = true;

   candidate->variants[0].b.info.uses_ray_traversal = true;
   candidate->variants[0].info.agx3b_gen1_rq_compact = false;

   mixed_var->variants[0].b.info.uses_ray_traversal = true;
   mixed_var->variants[0].info.agx3b_gen1_rq_compact = true;
   mixed_var->variants[1].b.info.uses_ray_traversal = true;
   mixed_var->variants[1].info.agx3b_gen1_rq_compact = false;

   struct hk_rt_kernel kernels[2] = {0};
   struct hk_ray_tracing_pipeline pipeline = {
      .kernel_count = 2,
      .kernels = kernels,
   };

   /* 1. No traversal across kernels. */
   kernels[0].shader = no_rq;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_NONE);

   /* 2. Uniform compact (including when one kernel doesn't traverse). */
   kernels[0].shader = no_rq;
   kernels[1].shader = compact;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_COMPACT);

   /* 3. gen1_rq_instances == false collapses compact to candidate. */
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, false) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 4. Uniform candidate (including with non-traversing kernel). */
   kernels[0].shader = candidate;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 5. Mixed compact + candidate across kernels rejects to multi-dispatch. */
   kernels[0].shader = compact;
   kernels[1].shader = candidate;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_MIXED);
   /* With gen1_rq_instances == false both collapse to candidate. */
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, false) ==
          HK_RT_RQ_PROFILE_CANDIDATE);

   /* 6. Mixed variants within one kernel also reject to multi-dispatch. */
   kernels[0].shader = mixed_var;
   kernels[1].shader = no_rq;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_MIXED);

   /* 7. NULL kernel entry is ignored safely. */
   kernels[0].shader = NULL;
   kernels[1].shader = compact;
   assert(hk_rt_pipeline_agx3b_rq_profile(&pipeline, true) ==
          HK_RT_RQ_PROFILE_COMPACT);

   free(mixed_var);
   free(candidate);
   free(compact);
   free(no_rq);
}

int
main(void)
{
   test_agx3b_rq_stream_split_and_sync_cut();
   test_agx3b_rq_merge_control_streams_matrix();
   test_agx3b_rq_indirect_contract();
   test_agx3b_rq_deserialize_requires_compact_state();
   test_agx3b_rq_compact_layout_all_agx3b_chips();
   test_agx3b_rt_pipeline_rq_profile();
   printf("PASS: test-hk-agx3b-rq-stream-split\n");
   return 0;
}
