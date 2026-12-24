/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX3B per-shader compact 88 B/thread Profile 1 SCS eligibility,
 * lowering invariants, candidate-ABI fallback, and compact intersector
 * body generation.
 */

#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_clique.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_runtime_tables.h"
#include "agx3_rt_gen1_triangle.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "agx_test_check.h"

#include <stdio.h>
#include <string.h>

enum rq_test_kind {
   RQ_EMPTY_LOOP,
   RQ_ALPHA_TEST_CONFIRM,
   RQ_PROCEDURAL_GENERATE,
   RQ_CANDIDATE_LOAD_ONLY,
   RQ_SINGLE_STEP_PROCEED,
   RQ_MIXED_TWO_QUERIES,
   RQ_REINITIALIZED,
};

static nir_shader *
build_rq_shader(enum rq_test_kind kind, uint32_t const_flags, bool dynamic_flags,
                bool load_instance_and_uv, bool load_positions)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_compact_rq_test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_deref_instr *qd = nir_build_deref_var(&b, q);

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_def *flags = nir_imm_int(&b, const_flags);
   if (dynamic_flags)
      flags = nir_ior(&b, nir_iand_imm(&b, gid, 0xffu), flags);
   nir_def *mask = nir_imm_int(&b, 0xff);
   nir_def *origin = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *dir = nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f);
   nir_def *tmin = nir_imm_float(&b, 0.001f);
   nir_def *tmax = nir_imm_float(&b, 100.0f);

   nir_rq_initialize(&b, &qd->def, as, flags, mask, origin, tmin, dir, tmax);

   if (kind == RQ_REINITIALIZED) {
      /* One possible initializer allows procedural hits. */
      nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
      nir_rq_initialize(&b, &qd->def, as, nir_imm_int(&b, 1), mask,
                        origin, tmin, dir, tmax);
      nir_pop_if(&b, NULL);
   }

   if (kind == RQ_SINGLE_STEP_PROCEED || kind == RQ_REINITIALIZED) {
      (void)nir_rq_proceed(&b, 1, &qd->def);
   } else {
      nir_push_loop(&b);
      nir_def *more = nir_rq_proceed(&b, 1, &qd->def);
      nir_push_if(&b, nir_inot(&b, more));
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      if (kind == RQ_ALPHA_TEST_CONFIRM) {
         nir_def *cand_type = nir_rq_load(&b, 1, 32, &qd->def,
            .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(&b, nir_ieq_imm(&b, cand_type, 0));
         nir_rq_confirm_intersection(&b, &qd->def);
         nir_pop_if(&b, NULL);
      } else if (kind == RQ_PROCEDURAL_GENERATE) {
         nir_rq_generate_intersection(&b, &qd->def, nir_imm_float(&b, 2.5f));
      } else if (kind == RQ_CANDIDATE_LOAD_ONLY) {
         nir_def *ct = nir_rq_load(&b, 1, 32, &qd->def,
            .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_t);
         nir_store_global(&b, ct, nir_imm_int64(&b, 0x200000000ull),
                          .align_mul = 4, .write_mask = 1);
      }
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
   }

   if (kind == RQ_MIXED_TWO_QUERIES) {
      nir_variable *q2 = nir_local_variable_create(b.impl, glsl_uint_type(), "rq2");
      q2->data.ray_query = true;
      nir_deref_instr *q2d = nir_build_deref_var(&b, q2);
      nir_rq_initialize(&b, &q2d->def, as, nir_imm_int(&b, 0), mask,
                        origin, tmin, dir, tmax);
      nir_push_loop(&b);
      nir_def *m2 = nir_rq_proceed(&b, 1, &q2d->def);
      nir_push_if(&b, nir_inot(&b, m2));
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      nir_rq_confirm_intersection(&b, &q2d->def);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, NULL);
   }

   nir_def *hit_t = nir_rq_load(&b, 1, 32, &qd->def,
      .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_def *out = hit_t;
   if (load_instance_and_uv) {
      nir_def *uv = nir_rq_load(&b, 2, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics);
      nir_def *inst_id = nir_rq_load(&b, 1, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_id);
      nir_def *cust = nir_rq_load(&b, 1, 32, &qd->def,
         .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_custom_index);
      nir_def *o2w = nir_rq_load(&b, 3, 32, &qd->def,
         .committed = true, .column = 0,
         .ray_query_value = nir_ray_query_value_intersection_object_to_world);
      out = nir_iadd(&b, out, nir_channel(&b, uv, 0));
      out = nir_iadd(&b, out, inst_id);
      out = nir_iadd(&b, out, cust);
      out = nir_iadd(&b, out, nir_channel(&b, o2w, 0));
   }
   if (load_positions) {
      nir_def *pos = nir_rq_load(&b, 3, 32, &qd->def,
         .committed = true, .column = 0,
         .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions);
      out = nir_iadd(&b, out, nir_channel(&b, pos, 0));
   }
   nir_store_global(&b, out, nir_imm_int64(&b, 0x200000100ull),
                    .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "build_rq_shader");
   return b.shader;
}

static void
check_compact_lowering(enum rq_test_kind kind, uint32_t flags,
                       uint32_t expected_control,
                       bool load_instance_and_uv, bool load_positions)
{
   nir_shader *nir = build_rq_shader(kind, flags, false,
                                     load_instance_and_uv, load_positions);
   CHECK(agx3b_nir_ray_query_can_use_compact_scs(nir, load_positions));
   if (load_positions)
      CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, false));

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 124,
      .bvh_uniform = 96,
      .status_uniform = 130,
      .instance_traversal = true,
      .candidates = false,
      .as_table_first = 2048,
      .launch_header = 0x110000,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .position_fetch = load_positions,
   };
   CHECK(agx_nir_lower_gen1_ray_query(nir, &layout));
   nir_validate_shader(nir, "compact_lowered");

   unsigned intersects = 0;
   unsigned refill_continues = 0;
   unsigned sweep_touches = 0;
   bool saw_mask_1792 = false;
   bool saw_inst_2432 = false;
   bool saw_control = false;
   bool saw_candidate_offset = false;
   const bool expect_level1_dist =
      (flags & 0x4u) && !(flags & 0x2u) && ((flags & 0xc0u) != 0xc0u);

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
               CHECK(nir_intrinsic_base(intr) == 126);
               intersects++;
            } else if (intr->intrinsic == nir_intrinsic_continue_ray_gen1_agx) {
               if (nir_intrinsic_base(intr) == 1)
                  refill_continues++;
            } else if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx) {
               const unsigned base = nir_intrinsic_base(intr);
               if (base == 1792)
                  saw_mask_1792 = true;
               if (base == 8320 || base == 8960 || base == 9152)
                  saw_candidate_offset = true;
               if (base == 0 && nir_src_is_const(intr->src[0])) {
                  if ((uint32_t)nir_src_comp_as_uint(intr->src[0], 0) ==
                      expected_control)
                     saw_control = true;
               } else if (base == 0 &&
                          nir_def_instr(intr->src[0].ssa)->type == nir_instr_type_alu) {
                  nir_alu_instr *vec = nir_instr_as_alu(nir_def_instr(intr->src[0].ssa));
                  if (vec->op == nir_op_vec2 && nir_src_is_const(vec->src[0].src) &&
                      (uint32_t)nir_src_as_uint(vec->src[0].src) == expected_control)
                     saw_control = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx) {
               const unsigned base = nir_intrinsic_base(intr);
               if (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)
                  sweep_touches++;
               if (base == 2432)
                  saw_inst_2432 = true;
               if (base == 8320 || base == 8960 || base == 9152)
                  saw_candidate_offset = true;
            }
         }
      }
   }

   CHECK(intersects == 1);
   CHECK(refill_continues == 0);
   CHECK(saw_mask_1792);
   CHECK(saw_control);
   CHECK(!saw_candidate_offset);
   CHECK(sweep_touches == 12);
   CHECK(saw_inst_2432 == (load_instance_and_uv || load_positions));

   /* After SSA + constant folding, only flag16 queries (TerminateOnFirstHit
    * without NoOpaque or dual opacity cull) select the level-1 (+0x20000)
    * distance payload on hit. */
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   bool saw_level1_dist = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_uniform_agx &&
                nir_intrinsic_base(intr) == 24) {
               nir_instr *idx_instr = nir_def_instr(intr->src[1].ssa);
               if (idx_instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(idx_instr)->op == nir_op_iadd) {
                  nir_alu_instr *add = nir_instr_as_alu(idx_instr);
                  if ((nir_src_is_const(add->src[0].src) &&
                       nir_src_as_uint(add->src[0].src) == 0x20000u) ||
                      (nir_src_is_const(add->src[1].src) &&
                       nir_src_as_uint(add->src[1].src) == 0x20000u))
                     saw_level1_dist = true;
               } else if (idx_instr->type == nir_instr_type_alu &&
                          nir_instr_as_alu(idx_instr)->op == nir_op_bcsel) {
                  nir_alu_instr *sel = nir_instr_as_alu(idx_instr);
                  for (unsigned s = 1; s <= 2; s++) {
                     nir_instr *arm = nir_def_instr(sel->src[s].src.ssa);
                     if (arm->type == nir_instr_type_alu &&
                         nir_instr_as_alu(arm)->op == nir_op_iadd) {
                        nir_alu_instr *add = nir_instr_as_alu(arm);
                        if ((nir_src_is_const(add->src[0].src) &&
                             nir_src_as_uint(add->src[0].src) == 0x20000u) ||
                            (nir_src_is_const(add->src[1].src) &&
                             nir_src_as_uint(add->src[1].src) == 0x20000u))
                           saw_level1_dist = true;
                     }
                  }
               }
            }
         }
      }
   }
   CHECK(saw_level1_dist == expect_level1_dist);
   ralloc_free(nir);
}

static void
check_candidate_fallback(enum rq_test_kind kind, uint32_t flags,
                         bool dynamic_flags)
{
   /* Without barycentric reads, the load at 1928 can only be a box entry. */
   const bool check_box_t = kind == RQ_REINITIALIZED ||
                            (kind == RQ_SINGLE_STEP_PROCEED && dynamic_flags);
   nir_shader *nir = build_rq_shader(kind, flags, dynamic_flags, !check_box_t,
                                     false);
   CHECK(!agx3b_nir_ray_query_can_use_compact_scs(nir, true));

   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .instance_traversal = true,
      .candidates = true,
      .as_table_first = 2048,
      .launch_header = 0x210000,
      .context_uniform = 160,
      .as_table_uniform = 164,
   };
   CHECK(agx_nir_lower_gen1_ray_query(nir, &layout));
   nir_validate_shader(nir, "candidate_lowered");

   unsigned intersects = 0;
   bool saw_box_t = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
                nir_intrinsic_base(intr) == 1928)
               saw_box_t = true;
            if (intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx) {
               CHECK(nir_intrinsic_base(intr) == 123);
               intersects++;
            }
         }
      }
   }
   CHECK(intersects >= 1);
   if (check_box_t)
      CHECK(saw_box_t == (kind == RQ_REINITIALIZED || !(flags & 0x200u)));
   ralloc_free(nir);
}

static void
check_compact_runtime_bodies(void)
{
   uint8_t compact[0x4000], cand[0x4000];
   size_t compact_len = 0, cand_len = 0;

   CHECK(agx3b_rt_gen1_compact_triangle_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_triangle_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len > 64 && compact_len < cand_len);

   CHECK(agx3b_rt_gen1_compact_aabb_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_aabb_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len > 64 && compact_len < cand_len);

   CHECK(agx3b_rt_gen1_compact_instance_push_body_generate(compact, sizeof(compact), &compact_len));
   CHECK(agx3_rt_gen1_instance_push_body_generate(cand, sizeof(cand), &cand_len));
   CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) != 0);

   unsigned clique_count = 0;
   for (unsigned i = 0, slot, source_slot;
        agx3b_rt_gen1_compact_clique_slot(i, &slot, &source_slot); ++i) {
      CHECK(agx3b_rt_gen1_compact_clique_body_generate(slot, compact, sizeof(compact), &compact_len));
      CHECK(agx3_rt_gen1_clique_body_generate(source_slot, cand, sizeof(cand), &cand_len));
      CHECK(compact_len > 64);
      if (slot == 140u)
         CHECK(compact_len < cand_len);
      else if (slot == 147u)
         CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) != 0);
      else
         CHECK(compact_len == cand_len && memcmp(compact, cand, compact_len) == 0);
      clique_count++;
   }
   CHECK(clique_count == 6);
}

int
main(void)
{
   /* Opaque-only & safe-flag empty-loop ray queries use compact 88 B/thread SCS. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x1u, 0x4922u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x1u | 0x4u | 0x8u | 0x200u,
                          0x4922u, true, true);
   /* No ForceOpaque with empty proceed loop commits opaque hits via 0x0122
    * and cleanly ignores non-opaque triangles and AABBs. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x0u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x4u | 0x200u, 0x0122u, true, false);

   /* A single Proceed can finish immediately whenever hardware can never
    * suspend for a candidate: SkipAABB plus Opaque / CullNoOpaque / SkipTriangles
    * (with NoOpaque clear and not both opacity culls set). */
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x201u, 0x4922u, true, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x205u, 0x4922u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x211u, 0x4922u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x280u, 0x00040122u, false, false);
   check_compact_lowering(RQ_SINGLE_STEP_PROCEED, 0x300u, 0x40000122u, false, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x200u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x203u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x2c1u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x0u, true);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x200u, true);
   check_candidate_fallback(RQ_REINITIALIZED, 0x201u, false);

   /* Candidate-inspecting, confirm/generate, and mixed shaders
    * stay on the 304 B/thread candidate-queue ABI. */
   check_candidate_fallback(RQ_ALPHA_TEST_CONFIRM, 0x0u, false);
   check_candidate_fallback(RQ_PROCEDURAL_GENERATE, 0x0u, false);
   check_candidate_fallback(RQ_CANDIDATE_LOAD_ONLY, 0x0u, false);
   check_candidate_fallback(RQ_SINGLE_STEP_PROCEED, 0x1u, false);
   check_candidate_fallback(RQ_MIXED_TWO_QUERIES, 0x1u, false);

   /* Empty-loop queries never observe Proceed or candidates, so hardware
    * flags (facing cull, opacity cull, SkipTriangles, NoOpaque, dynamic flags)
    * all qualify for compact Profile 1. */
   check_compact_lowering(RQ_EMPTY_LOOP, 0x10u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x20u, 0x0122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x40u, 0x00020122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x80u, 0x00040122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x100u, 0x40000122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0x2u, 0x9122u, false, false);
   check_compact_lowering(RQ_EMPTY_LOOP, 0xc0u, 0x40009122u, false, false);

   check_compact_runtime_bodies();
   puts("agx3b_compact_rq: PASS");
   return 0;
}
