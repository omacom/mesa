/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

static void
clean_nir(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "affine_iv_sr test");
}

static nir_loop *
find_first_loop_in_list(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_loop *found = find_first_loop_in_list(&nif->then_list);
         if (found)
            return found;
         found = find_first_loop_in_list(&nif->else_list);
         if (found)
            return found;
      }
   }
   return NULL;
}

static nir_loop *
find_first_loop(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   return find_first_loop_in_list(&impl->body);
}

static nir_if *
find_first_if(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static unsigned
count_loop_phis(nir_loop *loop)
{
   unsigned n = 0;
   nir_block *header = nir_loop_first_block(loop);
   nir_foreach_phi(phi, header)
      n++;
   return n;
}

static unsigned
count_loop_alu(nir_loop *loop, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_loop_alu_total(nir_loop *loop)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu)
            n++;
      }
   }
   return n;
}

/* Full IV replacement with positive constant scale, bounds test, and post-loop
 * exit use: zero extra phis, in-loop scale/bias eliminated, bounds test
 * transformed, and post-loop iv recovered outside the loop. */
TEST(AffineIvSr, FullReplacementPositiveConstScaleWithBoundsAndExitUse)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "const_sr");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 4);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, init);
   nir_def *iv = &iv_phi->def;

   nir_def *t0 = iv;
   nir_def *t1 = nir_fadd(&b, iv, dx);
   nir_def *t2 = nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), iv);
   nir_def *t3 = nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), iv);

   nir_def *u0 = nir_ffma(&b, t0, nir_imm_float(&b, 2.0f), bias);
   nir_def *u1 = nir_ffma(&b, t1, nir_imm_float(&b, 2.0f), bias);
   nir_def *u2 = nir_ffma(&b, t2, nir_imm_float(&b, 2.0f), bias);
   nir_def *u3 = nir_ffma(&b, t3, nir_imm_float(&b, 2.0f), bias);

   nir_store_global(&b, nir_vec4(&b, u0, u1, u2, u3), ptr, .align_mul = 16);

   nir_def *iv_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), iv);
   nir_def *diff = nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f));
   nir_def *adiff = nir_fabs(&b, diff);
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *in_bounds = nir_flt(&b, adiff, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, in_bounds));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit use of original iv. */
   nir_def *exit_val = nir_ffma(&b, nir_imm_float(&b, 0.25f), dx, iv);
   nir_store_global(&b, exit_val, ptr, .align_mul = 4);

   clean_nir(b.shader);
   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   /* Zero extra loop phis: original iv phi was fully replaced. */
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   /* Bounds test |u - u_mid| < u_half rewritten to u_lo < u && u < u_hi (no fabs). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);
   /* All 4 tap ffmas (a * t_k + b) are gone inside the loop. */
   EXPECT_LT(count_loop_alu_total(post_loop), alu_before - 3u);
   /* 3 ffmas remain in loop: t2, t3, latch (down from 7). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_ffma), 3u);

   ralloc_free(b.shader);
}

enum class SiblingScale { Uniform, Recovered, VaryingExit };

static void
check_sibling_guard(SiblingScale kind)
{
   const bool divergent = kind == SiblingScale::Recovered;
   const bool varying_exit = kind == SiblingScale::VaryingExit;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sibling_scale");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   b.shader->info.workgroup_size[0] = 32;
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lane = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *init = varying_exit ? nir_imm_float(&b, 0.0f) : one;
   nir_def *stop = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *scale = divergent
      ? nir_bcsel(&b, nir_feq_imm(&b, lane, 0.0f), nir_imm_float(&b, 41.0f), one)
      : nir_imm_float(&b, 2.0f);

   for (unsigned i = 0; i < 2; ++i) {
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), i ? lane : init);
      nir_def *iv = &phi->def;
      nir_def *next = nir_fadd(&b, iv, one);
      nir_def *a = nir_fmul(&b, iv, scale);
      nir_def *tap = nir_fmul(&b, nir_fadd(&b, iv, one), scale);
      nir_def *val = i ? nir_read_first_invocation(&b, a) : a;
      nir_store_global(&b, nir_vec2(&b, val, tap), ptr, .align_mul = 8);
      /* An IV can be uniform at each iteration and still leave the
       * loop with different values when lanes exit at different times.
       */
      nir_push_if(&b, !i && varying_exit ? nir_fge(&b, iv, lane)
                                         : nir_ine_imm(&b, stop, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
      nir_pop_loop(&b, loop);
      /* The original exit and its add are uniform. With stop = 1,
       * recovering 1 via 41 * rcp(41) gives the float just below 1.
       * Subtracting that value gives 0 on lane 0 and 2^-24 elsewhere.
       */
      scale = !i && divergent ? nir_fadd_imm(&b, iv, -0x1.fffffep-1f) : iv;
   }
   nir_store_global(&b, nir_fadd(&b, scale, one), ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "before sibling loop reduction");
   bool progress = agx_nir_opt_affine_iv_sr(b.shader);
   nir_validate_shader(b.shader, "sibling loop scale");
   if (!varying_exit) {
      EXPECT_TRUE(progress);
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_fmul), 0u);
   }
   nir_if *guard = find_first_if(b.shader);
   EXPECT_EQ(guard != nullptr, kind == SiblingScale::Uniform);
   if (guard) {
      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(guard->condition.ssa->divergent);
   }
   ralloc_free(b.shader);
}

/* Splitting the second loop on a per-lane guard would change the active
 * mask for readFirstInvocation. A genuinely uniform scale still versions.
 */
TEST(AffineIvSr, RecheckRecoveredSiblingScale)
{
   check_sibling_guard(SiblingScale::Recovered);
   check_sibling_guard(SiblingScale::Uniform);
   check_sibling_guard(SiblingScale::VaryingExit);
}

TEST(AffineIvSr, BoundsConjunctionUsesSelectedChannel)
{
   for (bool select : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bounds_channel");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *mask = nir_ieq_imm(&b, lid, 0);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *step = nir_imm_float(&b, 0.125f);
      nir_def *scale = nir_imm_float(&b, 2.0f);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, pre, init);
      nir_def *iv = &phi->def;
      nir_def *next = nir_fadd(&b, iv, step);
      nir_store_global(&b, nir_fmul(&b, iv, scale), ptr, .align_mul = 4);
      nir_def *diff = nir_fadd_imm(&b, next, -0.5f);
      nir_def *cmp = nir_flt_imm(&b, nir_fabs(&b, diff), 0.5f);
      nir_def *other = nir_channel(&b, mask, 1);
      nir_def *cond = select ? nir_bcsel(&b, other, cmp, nir_imm_false(&b))
                             : nir_iand(&b, cmp, other);
      nir_alu_src_rewrite_scalar(&nir_instr_as_alu(nir_def_instr(cond))->src[!select],
                                 nir_get_scalar(mask, 1));
      nir_if *exit = nir_push_if(&b, cond);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, exit);
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before bounds rewrite");
      ASSERT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
      ASSERT_EQ(exit->condition.ssa->num_components, 1u);
      nir_validate_shader(b.shader, "after bounds rewrite");
      nir_scalar outer = nir_get_scalar(exit->condition.ssa, 0);
      ASSERT_EQ(nir_scalar_alu_op(outer), nir_op_iand);
      nir_scalar inner = nir_scalar_chase_alu_src(outer, 1);
      ASSERT_EQ(nir_scalar_alu_op(inner), nir_op_iand);
      nir_scalar used = nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
      EXPECT_EQ(used.def, mask);
      EXPECT_EQ(used.comp, 1u);
      ralloc_free(b.shader);
   }
}

TEST(AffineIvSr, UnsafeScaleProductCannotJustifyAnInverse)
{
   for (float factor : {1e-18f, 1e18f}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scale_product");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *init = nir_imm_float(&b, 1.0f);
      nir_def *step = nir_imm_float(&b, 0.125f);
      nir_def *k = nir_imm_float(&b, factor);
      nir_def *scale = nir_fmul(&b, nir_fmul(&b, k, k), k);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, pre, init);
      nir_def *iv = &phi->def;
      nir_def *next = nir_fadd(&b, iv, step);
      nir_def *a = nir_fmul(&b, iv, scale);
      nir_def *bval = nir_fmul(&b, nir_fadd(&b, iv, step), scale);
      nir_store_global(&b, nir_vec2(&b, a, bval), ptr, .align_mul = 8);
      nir_push_if(&b, nir_flt(&b, a, init));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
      nir_pop_loop(&b, loop);
      nir_store_global(&b, nir_fadd(&b, iv, step), ptr, .align_mul = 4);

      agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "unsafe product after strength reduction");
      nir_foreach_block(block, b.impl) {
         if (block->cf_node.parent != &b.impl->cf_node)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               EXPECT_NE(nir_instr_as_alu(instr)->op, nir_op_frcp);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(AffineIvSr, PreserveExactZBiasExit)
{
   for (bool in_break : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "exact_z_exit");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *init = nir_imm_float(&b, 1.0f);
      nir_def *step = nir_imm_float(&b, 2.0f);
      nir_def *bias = nir_imm_float(&b, 33554432.0f);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, pre, init);
      nir_def *z = &phi->def;
      nir_def *tap = nir_fadd(&b, bias, nir_fneg(&b, z));
      nir_store_global(&b, tap, ptr, .align_mul = 4);
      nir_intrinsic_instr *store = nullptr;
      nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), tap));
      if (in_break)
         store = nir_store_global(&b, z, ptr, .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *next = nir_fadd(&b, z, step);
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
      nir_pop_loop(&b, loop);
      if (!in_break)
         store = nir_store_global(&b, z, ptr, .align_mul = 4);

      agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "exact exit after strength reduction");
      EXPECT_EQ(store->src[0].ssa, z);
      ralloc_free(b.shader);
   }
}

TEST(AffineIvSr, RecoverStepOnlyForRelaxedUses)
{
   for (bool guarded : {false, true}) {
      for (bool exact : {false, true}) {
         SCOPED_TRACE(testing::Message() << "guarded=" << guarded
                                         << " exact=" << exact);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "step_exit");
         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *init = nir_imm_float(&b, 1.0f);
         nir_def *lid = nir_load_local_invocation_id(&b);
         nir_def *step = nir_u2f32(&b, nir_channel(&b, lid, 0));
         /* With step = 1, 41 * round_f32(1 / 41) rounds below 1. */
         nir_def *scale = guarded ? nir_load_preamble(&b, 1, 32, .base = 4)
                                  : nir_imm_float(&b, 41.0f);
         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);
         nir_phi_instr *phi = nir_phi_instr_create(b.shader);
         nir_def_init(&phi->instr, &phi->def, 1, 32);
         nir_phi_instr_add_src(phi, pre, init);
         nir_def *iv = &phi->def;
         nir_def *next = nir_fadd(&b, iv, step);
         nir_def *a = nir_fmul(&b, iv, scale);
         nir_def *tap = nir_fmul(&b, nir_fadd(&b, iv, step), scale);
         nir_store_global(&b, nir_vec2(&b, a, tap), ptr, .align_mul = 8);
         nir_push_if(&b, nir_flt(&b, a, init));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_phi_instr_add_src(phi, nir_cursor_current_block(b.cursor), next);
         nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
         nir_pop_loop(&b, loop);

         /* A relaxed IV exit also forces versioning for the runtime scale. */
         nir_def *sum = nir_fadd(&b, step, iv);
         nir_store_global(&b, sum, ptr, .align_mul = 4);
         nir_intrinsic_instr *store = nullptr;
         if (exact)
            store = nir_store_global(&b, step, ptr, .align_mul = 4);

         ASSERT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
         nir_validate_shader(b.shader, "step after strength reduction");
         EXPECT_EQ(find_first_if(b.shader) != nullptr, guarded);
         nir_def *used = nir_instr_as_alu(nir_def_instr(sum))->src[0].src.ssa;
         if (exact) {
            EXPECT_EQ(store->src[0].ssa, step);
            EXPECT_EQ(used, step);
         } else {
            EXPECT_NE(used, step);
         }
         nir_loop *fast = find_first_loop(b.shader);
         ASSERT_NE(fast, nullptr);
         EXPECT_EQ(count_loop_phis(fast), 1u);
         EXPECT_EQ(count_loop_alu(fast, nir_op_fmul), 0u);
         ralloc_free(b.shader);
      }
   }
}

/* Z-bias folding: bias - (z + k*dz) -> z_b + k*(-dz) with zero extra phis and
 * bias no longer referenced inside the loop. */
TEST(AffineIvSr, ZBiasFoldingStandaloneFourTaps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "zbias");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *z_init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dz = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *bias = nir_u2f32(&b, nir_channel(&b, lid, 2));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z_init);
   nir_def *z = &z_phi->def;

   nir_def *z1 = nir_fadd(&b, z, dz);
   nir_def *z2 = nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z);
   nir_def *z3 = nir_ffma(&b, dz, nir_imm_float(&b, 3.0f), z);

   nir_def *d0 = nir_fadd(&b, bias, nir_fneg(&b, z));
   nir_def *d1 = nir_fadd(&b, bias, nir_fneg(&b, z1));
   nir_def *d2 = nir_fadd(&b, bias, nir_fneg(&b, z2));
   nir_def *d3 = nir_fadd(&b, bias, nir_fneg(&b, z3));

   nir_store_global(&b, nir_vec4(&b, d0, d1, d2, d3), ptr, .align_mul = 16);

   nir_def *z_next = nir_ffma(&b, dz, nir_imm_float(&b, 4.0f), z);
   nir_push_if(&b, nir_flt(&b, d3, nir_imm_float(&b, 0.0f)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Use a distinct relaxed exit expression so CSE cannot reuse tap 1. */
   nir_def *exit_z = nir_ffma(&b, dz, nir_imm_float(&b, 0.25f), z);
   nir_store_global(&b, exit_z, ptr, .align_mul = 4);

   clean_nir(b.shader);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   /* No fneg inside loop anymore (all 4 bias - z_k folded into z_b IV). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fneg), 0u);
   /* Only 1 fadd in loop (z_b + dz_b; down from 5). */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fadd), 1u);

   ralloc_free(b.shader);
}

/* HeavyMarch 4-tap pattern: uniform affine bcsel + runtime uniform scale on x,
 * runtime uniform scale on y, Z-bias on z, bounds tests on x/y, post-loop hit
 * computation on x/y. */
TEST(AffineIvSr, HeavyMarchFourTapPattern)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "march");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x_init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y_init = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z_init = nir_u2f32(&b, nir_channel(&b, lid, 2));
   nir_def *dx = nir_fmul_imm(&b, x_init, 0.01f);
   nir_def *dy = nir_fmul_imm(&b, y_init, 0.01f);
   nir_def *dz = nir_fmul_imm(&b, z_init, 0.01f);
   nir_def *z_bias = nir_fneg(&b, nir_fmax(&b, nir_fabs(&b, dz), nir_imm_float(&b, 1e-4f)));

   nir_def *u_flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x_init);

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y_init);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z_init);

   nir_def *x = &x_phi->def;
   nir_def *y = &y_phi->def;
   nir_def *z = &z_phi->def;

   /* Uniform preamble loads inside loop header, matching HeavyMarch. */
   nir_def *u_xoff = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *u_uv_scale = nir_load_preamble(&b, 4, 32, .base = 8);
   nir_def *sx = nir_channel(&b, u_uv_scale, 2);
   nir_def *sy = nir_channel(&b, u_uv_scale, 3);

   nir_def *xs[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x),
      nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x),
   };
   nir_def *ys[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_ffma(&b, dy, nir_imm_float(&b, 2.0f), y),
      nir_ffma(&b, dy, nir_imm_float(&b, 3.0f), y),
   };
   nir_def *zs[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z),
      nir_ffma(&b, dz, nir_imm_float(&b, 3.0f), z),
   };

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xh = nir_fmul_imm(&b, nir_fadd(&b, xs[k], u_xoff), 0.5f);
      nir_def *xsel = nir_bcsel(&b, u_flag, xs[k], xh);
      nir_def *u = nir_fmul(&b, sx, xsel);
      nir_def *v = nir_fmul(&b, sy, ys[k]);
      nir_def *zb = nir_fadd(&b, z_bias, nir_fneg(&b, zs[k]));
      acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, u, v), zb));
   }
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
   nir_def *y_next = nir_ffma(&b, dy, nir_imm_float(&b, 4.0f), y);
   nir_def *z_next = nir_ffma(&b, dz, nir_imm_float(&b, 4.0f), z);

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, x_ok, y_ok)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit uses of x and y (hit coordinate). */
   nir_def *hx = nir_ffma(&b, nir_imm_float(&b, 1.0f), dx, x);
   nir_def *hy = nir_ffma(&b, nir_imm_float(&b, 1.0f), dy, y);
   nir_store_global(&b, nir_vec2(&b, hx, hy), ptr, .align_mul = 8);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean_nir(b.shader);

   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));
   unsigned fmul_before = count_loop_alu(find_first_loop(b.shader), nir_op_fmul);
   EXPECT_GE(fmul_before, 12u);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *guard = find_first_if(b.shader);
   ASSERT_NE(guard, nullptr);
   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(guard->condition.ssa->divergent);

   nir_loop *post_loop = find_first_loop_in_list(&guard->then_list);
   ASSERT_NE(post_loop, nullptr);
   nir_loop *fallback_loop = find_first_loop_in_list(&guard->else_list);
   ASSERT_NE(fallback_loop, nullptr);
   /* Zero extra loop phis in BOTH fast loop and cold fallback! */
   EXPECT_EQ(count_loop_phis(post_loop), 3u);
   EXPECT_EQ(count_loop_phis(fallback_loop), 3u);
   /* Bounds rewritten to u_lo < u && u < u_hi: zero fabs inside fast loop. */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 0u);
   /* All 12 in-loop fmuls (4*k_mul + 4*sx + 4*sy) are completely eliminated! */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fmul), 0u);
   /* Net loop ALU drops substantially (at least 14 ops/iter). */
   EXPECT_LE(count_loop_alu_total(post_loop), alu_before - 14u);

   ralloc_free(b.shader);
}

/* Exact / no_contract / preserve_signed_zero FP ops must never be transformed. */
TEST(AffineIvSr, RejectsExactAndStrictFpOps)
{
   const uint32_t strict_ctrls[] = {
      nir_fp_exact,
      nir_fp_no_contract,
      nir_fp_preserve_signed_zero,
      nir_fp_preserve_inf,
      nir_fp_preserve_nan,
   };

   for (uint32_t ctrl : strict_ctrls) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "exact");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      b.fp_math_ctrl = ctrl;
      nir_def *u0 = nir_fmul_imm(&b, iv, 2.0f);
      nir_def *u1 = nir_fmul_imm(&b, nir_fadd(&b, iv, dx), 2.0f);
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);
      nir_def *iv_next = nir_fadd(&b, iv, dx);
      nir_push_if(&b, nir_flt(&b, iv_next, nir_imm_float(&b, 10.0f)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      ralloc_free(b.shader);
   }
}

/* Real HeavyMarch pre-FMA-fusion 4-tap inner loop (cs-9b305065):
 * At the point agx_nir_opt_affine_iv_sr runs (right after
 * agx_nir_opt_uniform_affine_bcsel, before agx_nir_fuse_algebraic_late),
 * latch updates are unfused `fadd(iv, fmul(dz, 4.0))` in a non-header latch
 * block after an early-break `if`, and taps 2/3 are unfused
 * `fadd(iv, fmul(dz, 2.0/3.0))`. All 3 IVs (x, y, z) must still transform! */
TEST(AffineIvSr, HeavyMarchPreFmaUnfusedFourTapLoop)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "hm_unfused");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y0 = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z0 = nir_u2f32(&b, nir_channel(&b, lid, 2));
   nir_def *dx = nir_fmul_imm(&b, x0, 0.01f);
   nir_def *dy = nir_fmul_imm(&b, y0, 0.01f);
   nir_def *dz = nir_fmul_imm(&b, z0, 0.01f);
   nir_def *bias = nir_fneg(&b, nir_fmax(&b, nir_fmul_imm(&b, nir_fabs(&b, dz), 2.0f),
                                         nir_imm_float(&b, 1e-8f)));
   nir_def *flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *off_x = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *scales = nir_load_preamble(&b, 4, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 12);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x0);
   nir_def *x = &x_phi->def;

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y0);
   nir_def *y = &y_phi->def;

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z0);
   nir_def *z = &z_phi->def;

   /* Unfused taps: iv, iv + d, iv + (d * 2.0), iv + (d * 3.0). */
   nir_def *tx[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 2.0f)),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 3.0f)),
   };
   nir_def *ty[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 2.0f)),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 3.0f)),
   };
   nir_def *tz[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 2.0f)),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 3.0f)),
   };

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xb = nir_bcsel(&b, flag, tx[k],
                              nir_fmul_imm(&b, nir_fadd(&b, tx[k], off_x), 0.5f));
      nir_def *u = nir_fmul(&b, nir_channel(&b, scales, 2), xb);
      nir_def *v = nir_fmul(&b, nir_channel(&b, scales, 3), ty[k]);
      nir_def *zb = nir_fadd(&b, bias, nir_fneg(&b, tz[k]));
      acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, u, v), zb));
   }
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   /* Early break splits latch updates into a non-header block (like b18). */
   nir_push_if(&b, nir_flt(&b, nir_fabs(&b, acc), nir_imm_float(&b, 0.01f)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Unfused latch updates `iv + fmul(d, 4.0)` in the non-header latch block! */
   nir_def *x_next = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 4.0f));
   nir_def *y_next = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 4.0f));
   nir_def *z_next = nir_fadd(&b, z, nir_fmul_imm(&b, dz, 4.0f));

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_push_if(&b, nir_inot(&b, nir_iand(&b, x_ok, y_ok)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Post-loop exit uses of x and y (hit coordinate, distinct from tap 1 so
    * nir_opt_cse doesn't alias the exit expression with tx[1]). */
   nir_def *hx = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 0.5f));
   nir_def *hy = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 0.5f));
   nir_store_global(&b, nir_vec2(&b, hx, hy), ptr, .align_mul = 8);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean_nir(b.shader);

   unsigned alu_before = count_loop_alu_total(find_first_loop(b.shader));
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_if *guard = find_first_if(b.shader);
   ASSERT_NE(guard, nullptr);
   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(guard->condition.ssa->divergent);

   nir_loop *post_loop = find_first_loop_in_list(&guard->then_list);
   ASSERT_NE(post_loop, nullptr);
   /* Zero extra loop phis (u_phi, v_phi, zb_phi only). */
   EXPECT_EQ(count_loop_phis(post_loop), 3u);
   /* Only the early-break fabs(acc) remains; both bounds fabs are eliminated. */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fabs), 1u);
   /* No in-loop fneg remains (Z-bias folded onto -dz) and loop ALU drops sharply! */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fneg), 0u);
   EXPECT_LE(count_loop_alu_total(post_loop), alu_before - 12u);

   ralloc_free(b.shader);
}

/* Negative, zero, Inf, and NaN constant scales must be rejected. */
TEST(AffineIvSr, RejectsNegativeAndZeroScale)
{
   const float bad_scales[] = {0.0f, -0.0f, -2.0f, INFINITY, NAN};

   for (float scale : bad_scales) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "bad");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, init);
      nir_def *iv = &iv_phi->def;

      nir_def *t1 = nir_fadd(&b, iv, dx);
      nir_def *u0 = nir_fmul_imm(&b, iv, scale);
      nir_def *u1 = nir_fmul_imm(&b, t1, scale);
      nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

      nir_def *iv_next = nir_fadd(&b, iv, dx);
      nir_def *in_bounds = nir_flt(
         &b, nir_fabs(&b, nir_fadd(&b, iv_next, nir_imm_float(&b, -0.5f))),
         nir_imm_float(&b, 0.5f));
      nir_push_if(&b, nir_inot(&b, in_bounds));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      ralloc_free(b.shader);
   }
}

/* Countdown loop counter optimization: i = 0; i += 4; i < u_max_steps becomes
 * rem = u_max_steps; rem -= 4; 4 < rem, eliminating the uniform bound from
 * inside the loop. Non-power-of-two steps, non-zero inits, and inline bounds
 * <= 255 are left untouched. */
TEST(AffineIvSr, CountdownLoopCounterEliminatesUniformBound)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "countdown");
   nir_def *u_max = nir_iand_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0xffff);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);

   nir_store_global(&b, nir_imm_int(&b, 1), ptr, .align_mul = 4);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
   nir_def *keep_going = nir_ult(&b, i_next, u_max);
   nir_push_if(&b, nir_inot(&b, keep_going));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   clean_nir(b.shader);
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_phis(post_loop), 1u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_isub), 1u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_ult), 1u);

   /* Verify u_max is no longer referenced inside the loop body. */
   nir_foreach_block_in_cf_node(blk, &post_loop->cf_node) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_phi)
            continue;
         nir_foreach_src(instr, [](nir_src *src, void *data) {
            EXPECT_NE(src->ssa, data);
            return true;
         }, u_max);
      }
   }

   /* Verify exact iteration count equivalence for N in {0, 1, 4, 5, 8, 9, 64}. */
   for (uint32_t n : {0u, 1u, 4u, 5u, 8u, 9u, 64u}) {
      uint32_t orig_iters = 0, i = 0;
      do {
         orig_iters++;
         i += 4;
      } while (i < n);

      uint32_t cd_iters = 0, rem = n;
      bool cont;
      do {
         cd_iters++;
         cont = 4u < rem;
         rem -= 4u;
      } while (cont);
      EXPECT_EQ(cd_iters, orig_iters) << "N=" << n;
   }
   ralloc_free(b.shader);

   /* Also cover an unbounded N with a direct break (mode 4). */
   for (unsigned mode = 0; mode < 5; ++mode) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cd_reject");
      nir_def *n_max = mode == 2 ? nir_imm_int(&nb, 64)
                                 : nir_load_preamble(&nb, 1, 32, .base = 0);
      nir_def *nptr = nir_load_preamble(&nb, 1, 64, .base = 2);

      nir_def *ninit = nir_imm_int(&nb, mode == 1 ? 4 : 0);
      nir_block *npre = nir_cursor_current_block(nb.cursor);
      nir_loop *nloop = nir_push_loop(&nb);
      nir_block *nhdr = nir_loop_first_block(nloop);

      nir_phi_instr *p = nir_phi_instr_create(nb.shader);
      nir_def_init(&p->instr, &p->def, 1, 32);
      nir_phi_instr_add_src(p, npre, ninit);

      nir_store_global(&nb, nir_imm_int(&nb, 1), nptr, .align_mul = 4);
      nir_def *inext = nir_iadd_imm(&nb, &p->def, mode == 0 ? 3 : 4);
      nir_def *limit = mode == 3 ? nir_imm_int(&nb, 257) : n_max;
      nir_def *test = nir_ult(&nb, inext, limit);
      if (mode == 3)
         test = nir_ior(&nb, test, nir_ine_imm(&nb, n_max, 0));
      nir_push_if(&nb, nir_inot(&nb, test));
      nir_jump(&nb, nir_jump_break);
      nir_pop_if(&nb, NULL);

      nir_phi_instr_add_src(p, nir_cursor_current_block(nb.cursor), inext);
      nir_instr_insert(nir_before_block(nhdr), &p->instr);
      nir_pop_loop(&nb, nloop);

      clean_nir(nb.shader);
      EXPECT_EQ(agx_nir_opt_affine_iv_sr(nb.shader), mode == 4) << "mode=" << mode;
      if (mode == 4) {
         EXPECT_EQ(count_loop_alu(nloop, nir_op_ine), 1u);
         EXPECT_EQ(count_loop_alu(nloop, nir_op_isub), 1u);
         nir_validate_shader(nb.shader, "wrapping countdown");
      }
      ralloc_free(nb.shader);
   }
}

/* Pressure gate on do_derived: a divergent runtime scale (unversionable)
 * succeeds when loop pressure has headroom, but is strictly rejected near an
 * occupancy cliff so derived IVs never cross an occupancy boundary. */
TEST(AffineIvSr, DerivedIvPressureGateBlocksOccupancyCliff)
{
   for (bool high_pressure : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         high_pressure ? "derived_cliff" : "derived_ok");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_fmul_imm(&b, x0, 0.01f);
      /* Divergent runtime scale -> cannot uniform-version, must test do_derived. */
      nir_def *div_scale = nir_u2f32(&b, nir_channel(&b, lid, 1));
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      /* Create live-through divergent values across the loop: 56 scalars = 112
       * halves (+ 6 halves loop state + 8 reserve = 126 -> 128-half t832 cliff). */
      const unsigned n_live = high_pressure ? 56u : 4u;
      nir_def *live[64];
      nir_def *cur = x0;
      for (unsigned i = 0; i < n_live; ++i) {
         cur = nir_fadd_imm(&b, nir_fmul(&b, cur, div_scale), (float)(i + 1));
         live[i] = cur;
      }

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
      nir_phi_instr_add_src(x_phi, pre, x0);
      nir_def *x = &x_phi->def;

      nir_def *u0 = nir_fmul(&b, div_scale, x);
      nir_def *u1 = nir_fmul(&b, div_scale, nir_fadd(&b, x, dx));
      nir_def *u2 = nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 2.0f), x));
      nir_def *u3 = nir_fmul(&b, div_scale, nir_ffma(&b, dx, nir_imm_float(&b, 3.0f), x));
      nir_store_global(&b, nir_vec4(&b, u0, u1, u2, u3), ptr, .align_mul = 16);

      nir_def *x_next = nir_ffma(&b, dx, nir_imm_float(&b, 4.0f), x);
      nir_def *x_ok = nir_flt(
         &b, nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f))),
         nir_imm_float(&b, 0.5f));
      nir_push_if(&b, nir_inot(&b, x_ok));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_phi_instr_add_src(x_phi, nir_cursor_current_block(b.cursor), x_next);
      nir_instr_insert(nir_before_block(header), &x_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *sum = x;
      for (unsigned i = 0; i < n_live; ++i)
         sum = nir_fadd(&b, sum, live[i]);
      nir_store_global(&b, sum, ptr, .align_mul = 4);

      clean_nir(b.shader);
      bool changed = agx_nir_opt_affine_iv_sr(b.shader);
      clean_nir(b.shader);

      if (high_pressure) {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 1u);
      } else {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_loop_phis(find_first_loop(b.shader)), 2u);
      }
      ralloc_free(b.shader);
   }
}

/* End-to-end M5 (AGX3C) compile of a HeavyMarch-shaped shader under high
 * ambient register pressure (~92 live-through halves + 4-tap march loop with
 * runtime uniform scales, Z-bias, bounds tests, countdown counter, exit phi,
 * and post-loop hit reconstruction using dx/dy): uniform-guarded full IV
 * replacement + dz recovery must keep nr_gprs <= 128 (t832, 0 spills). */
TEST(AffineIvSr, HeavyMarchHighPressureStaysWithin128HalvesM5Compile)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "hm_m5_occ");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *u_flag = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *u_xoff = nir_load_preamble(&b, 1, 32, .base = 18);
   nir_def *u_scales = nir_load_preamble(&b, 4, 32, .base = 20);
   nir_def *u_max = nir_load_preamble(&b, 1, 32, .base = 28);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 30);

   nir_def *x0 = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y0 = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *z0 = nir_u2f32(&b, nir_channel(&b, lid, 2));
   /* Independent scalar per-lane ray direction (like HeavyMarch's %452/%453/%454),
    * not a constant multiple of (x0, y0, z0) and not tied to a live vec4. */
   nir_def *lane_off = nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, lid, 0), 4));
   nir_def *ray = nir_load_global(&b, 4, 32, nir_iadd(&b, ptr, lane_off),
                                  .align_mul = 16);
   nir_def *inv_len = nir_frsq(&b, nir_fadd_imm(&b, nir_channel(&b, ray, 3), 1.0f));
   nir_def *dx = nir_fmul(&b, nir_channel(&b, ray, 0), inv_len);
   nir_def *dy = nir_fmul(&b, nir_channel(&b, ray, 1), inv_len);
   nir_def *dz = nir_fmul(&b, nir_channel(&b, ray, 2), inv_len);
   nir_def *bias = nir_fneg(
      &b, nir_fmax(&b, nir_fmul_imm(&b, nir_fabs(&b, dz), 2.0f),
                   nir_imm_float(&b, 1e-8f)));

   /* Hold 43 non-rematerializable divergent scalars (86 halves) live across the
    * inner loop so baseline sits right at the 128-half t832 cliff (~124-127h),
    * matching HeavyMarch's g=127 baseline where do_derived blew up to g=159. */
   const unsigned n_live = 43u;
   nir_def *live[48];
   nir_def *acc_live = nir_fadd(&b, inv_len, x0);
   for (unsigned i = 0; i < n_live; ++i) {
      acc_live = nir_ffma(&b, acc_live, y0,
                          nir_load_preamble(&b, 1, 32, .base = (int)(34 + 2 * i)));
      live[i] = acc_live;
   }

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *c_false = nir_imm_false(&b);
   nir_def *c_true = nir_imm_true(&b);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);

   nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
   nir_phi_instr_add_src(x_phi, pre, x0);

   nir_phi_instr *y_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&y_phi->instr, &y_phi->def, 1, 32);
   nir_phi_instr_add_src(y_phi, pre, y0);

   nir_phi_instr *z_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&z_phi->instr, &z_phi->def, 1, 32);
   nir_phi_instr_add_src(z_phi, pre, z0);

   nir_def *x = &x_phi->def;
   nir_def *y = &y_phi->def;
   nir_def *z = &z_phi->def;

   nir_def *tx[4] = {
      x,
      nir_fadd(&b, x, dx),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 2.0f)),
      nir_fadd(&b, x, nir_fmul_imm(&b, dx, 3.0f)),
   };
   nir_def *ty[4] = {
      y,
      nir_fadd(&b, y, dy),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 2.0f)),
      nir_fadd(&b, y, nir_fmul_imm(&b, dy, 3.0f)),
   };
   nir_def *tz[4] = {
      z,
      nir_fadd(&b, z, dz),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 2.0f)),
      nir_fadd(&b, z, nir_fmul_imm(&b, dz, 3.0f)),
   };

   nir_def *d_min = nir_imm_float(&b, 1e10f);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *xb = nir_bcsel(&b, u_flag, tx[k],
                              nir_fmul_imm(&b, nir_fadd(&b, tx[k], u_xoff), 0.5f));
      nir_def *u = nir_fmul(&b, nir_channel(&b, u_scales, 2), xb);
      nir_def *v = nir_fmul(&b, nir_channel(&b, u_scales, 3), ty[k]);
      nir_def *zb = nir_fadd(&b, bias, nir_fneg(&b, tz[k]));
      nir_def *d = nir_fabs(&b, nir_ffma(&b, u, v, zb));
      d_min = nir_fmin(&b, d_min, d);
   }

   nir_if *hit_if = nir_push_if(&b, nir_flt(&b, d_min, nir_imm_float(&b, 0.01f)));
   nir_block *hit_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, hit_if);

   nir_def *x_next = nir_fadd(&b, x, nir_fmul_imm(&b, dx, 4.0f));
   nir_def *y_next = nir_fadd(&b, y, nir_fmul_imm(&b, dy, 4.0f));
   nir_def *z_next = nir_fadd(&b, z, nir_fmul_imm(&b, dz, 4.0f));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
   nir_def *i_ok = nir_ult(&b, i_next, u_max);

   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *x_abs = nir_fabs(&b, nir_fadd(&b, x_next, nir_imm_float(&b, -0.5f)));
   nir_def *y_abs = nir_fabs(&b, nir_fadd(&b, y_next, nir_imm_float(&b, -0.5f)));
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *x_ok = nir_flt(&b, x_abs, nir_imm_float(&b, 0.5f));
   nir_def *y_ok = nir_flt(&b, y_abs, nir_imm_float(&b, 0.5f));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_if *oob_if = nir_push_if(
      &b, nir_inot(&b, nir_iand(&b, y_ok, nir_iand(&b, i_ok, x_ok))));
   nir_block *oob_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, oob_if);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(x_phi, latch, x_next);
   nir_phi_instr_add_src(y_phi, latch, y_next);
   nir_phi_instr_add_src(z_phi, latch, z_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &x_phi->instr);
   nir_instr_insert(nir_before_block(header), &y_phi->instr);
   nir_instr_insert(nir_before_block(header), &z_phi->instr);
   nir_pop_loop(&b, loop);

   /* Exit phi like HeavyMarch's %554 (hit vs miss) + post-loop dx/dy hit coord. */
   nir_block *after = nir_cursor_current_block(b.cursor);
   nir_phi_instr *miss_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&miss_phi->instr, &miss_phi->def, 1, 1);
   nir_phi_instr_add_src(miss_phi, hit_brk, c_false);
   nir_phi_instr_add_src(miss_phi, oob_brk, c_true);
   nir_instr_insert(nir_before_block(after), &miss_phi->instr);
   b.cursor = nir_after_phis(after);

   nir_def *k_hit = nir_bcsel(&b, nir_flt(&b, d_min, nir_imm_float(&b, 0.005f)),
                              nir_imm_float(&b, 0.5f), nir_imm_float(&b, 1.5f));
   nir_def *hx = nir_bcsel(&b, &miss_phi->def, x0, nir_ffma(&b, k_hit, dx, x));
   nir_def *hy = nir_bcsel(&b, &miss_phi->def, y0, nir_ffma(&b, k_hit, dy, y));
   nir_def *out = nir_fadd(&b, hx, hy);
   for (unsigned i = 0; i < n_live; ++i)
      out = nir_fadd(&b, out, live[i]);
   nir_store_global(&b, out, ptr, .align_mul = 4);

   agx_preprocess_nir_m5(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.optional_spills = true;
   key.max_scratch_B = 4096;
   key.reserved_preamble = 140;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   EXPECT_LE(part.info.nr_gprs, 128u);
   EXPECT_GE(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             832u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

/* Multi-exit hit/miss loop: when an IV's post-loop use is masked away by
 * `bcsel(miss, fallback, expr(iv))` on the miss exit (which sits after the IV
 * update), route the IV's post-loop use through an exit phi taking `iv_next`
 * on the miss edge so `iv` dies at its update and needs no latch phi copy.
 * When `iv` IS observed on the miss edge, leave its post-loop uses alone. */
TEST(AffineIvSr, PrunesDeadOnMissHeaderIvExit)
{
   for (bool observe_on_miss : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dead-on-miss-iv");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x0 = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *dx = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *c_false = nir_imm_false(&b);
      nir_def *c_true = nir_imm_true(&b);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_cursor_current_block(b.cursor);

      nir_phi_instr *x_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&x_phi->instr, &x_phi->def, 1, 32);
      nir_phi_instr_add_src(x_phi, pre, x0);
      nir_def *x = &x_phi->def;

      nir_def *val = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);
      nir_if *hit_if = nir_push_if(&b, nir_flt(&b, nir_fadd(&b, x, val),
                                               nir_imm_float(&b, 0.1f)));
      nir_block *hit_brk = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, hit_if);

      nir_def *x_next = nir_fadd(&b, x, dx);
      nir_if *miss_if =
         nir_push_if(&b, nir_fge(&b, x_next, nir_imm_float(&b, 10.0f)));
      nir_block *miss_brk = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, miss_if);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(x_phi, latch, x_next);
      nir_instr_insert(nir_before_block(header), &x_phi->instr);
      nir_pop_loop(&b, loop);

      nir_block *after = nir_cursor_current_block(b.cursor);
      nir_phi_instr *miss_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&miss_phi->instr, &miss_phi->def, 1, 1);
      nir_phi_instr_add_src(miss_phi, hit_brk, c_false);
      nir_phi_instr_add_src(miss_phi, miss_brk, c_true);
      nir_instr_insert(nir_before_block(after), &miss_phi->instr);
      b.cursor = nir_after_phis(after);

      nir_def *hit_expr = nir_fmul_imm(&b, x, 2.0f);
      nir_def *miss_expr = observe_on_miss ? nir_fadd_imm(&b, x, 1.0f) : x0;
      nir_def *out = nir_bcsel(&b, &miss_phi->def, miss_expr, hit_expr);
      nir_store_global(&b, out, ptr, .align_mul = 4);

      bool progress = agx_nir_opt_affine_iv_sr(b.shader);
      nir_validate_shader(b.shader, "after dead-on-miss-iv");
      EXPECT_EQ(progress, !observe_on_miss);

      unsigned exit_iv_phis = 0;
      nir_foreach_phi(phi, after) {
         if (phi == miss_phi)
            continue;
         bool saw_hit_x = false, saw_miss_next = false;
         nir_foreach_phi_src(psrc, phi) {
            if (psrc->pred == hit_brk && psrc->src.ssa == x)
               saw_hit_x = true;
            if (psrc->pred == miss_brk && psrc->src.ssa == x_next)
               saw_miss_next = true;
         }
         if (saw_hit_x && saw_miss_next)
            exit_iv_phis++;
      }
      EXPECT_EQ(exit_iv_phis, observe_on_miss ? 0u : 1u);
      ralloc_free(b.shader);
   }
}

/* Non-candidate loops (phi-less, vector-only phi, or no back-edge) must skip
 * metadata computation (block_index, dominance, divergence) completely. */
TEST(AffineIvSr, NonCandidateLoopsSkipMetadataAndDivergence)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(testing::Message() << "mode=" << mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "non_cand_loop");
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *v0 = nir_vec2(&b, nir_u2f32(&b, nir_channel(&b, lid, 0)),
                             nir_u2f32(&b, nir_channel(&b, lid, 1)));

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      if (mode == 0) {
         /* Phi-less loop with back-edge. */
         nir_def *val = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);
         nir_push_if(&b, nir_ieq_imm(&b, val, 0));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_global(&b, val, ptr, .align_mul = 4);
      } else if (mode == 1) {
         /* Vector-only header phi with back-edge. */
         nir_phi_instr *vphi = nir_phi_instr_create(b.shader);
         nir_def_init(&vphi->instr, &vphi->def, 2, 32);
         nir_phi_instr_add_src(vphi, pre, v0);
         nir_def *vnext = nir_fadd(&b, &vphi->def, v0);
         nir_store_global(&b, vnext, ptr, .align_mul = 8);
         nir_push_if(&b, nir_flt(&b, nir_channel(&b, vnext, 0),
                                 nir_imm_float(&b, 10.0f)));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_phi_instr_add_src(vphi, nir_cursor_current_block(b.cursor), vnext);
         nir_instr_insert(nir_before_block(header), &vphi->instr);
      } else {
         /* Loop with scalar 32-bit value but no back-edge (unconditional break). */
         nir_def *val = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);
         nir_store_global(&b, val, ptr, .align_mul = 4);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, loop);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
      EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                           (nir_metadata_block_index | nir_metadata_dominance |
                            nir_metadata_divergence)),
                0u);
      nir_validate_shader(b.shader, "non-candidate loop");
      ralloc_free(b.shader);
   }
}

/* Multi-exit loop whose only scalar header phi is 64-bit (non-32-bit) must
 * still be pruned by prune_dead_on_exit_header_ivs_loop() without triggering
 * divergence analysis. */
TEST(AffineIvSr, PrunesNon32BitScalarHeaderPhiWithoutDivergence)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dead-on-miss-i64");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *p0 = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *c_false = nir_imm_false(&b);
   nir_def *c_true = nir_imm_true(&b);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);

   nir_phi_instr *p_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&p_phi->instr, &p_phi->def, 1, 64);
   nir_phi_instr_add_src(p_phi, pre, p0);
   nir_def *p = &p_phi->def;

   nir_def *val = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_if *hit_if = nir_push_if(&b, nir_ieq_imm(&b, val, 0));
   nir_block *hit_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, hit_if);

   nir_def *p_next = nir_iadd_imm(&b, p, 4);
   nir_if *miss_if = nir_push_if(&b, nir_uge(&b, p_next, ptr));
   nir_block *miss_brk = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, miss_if);

   nir_phi_instr_add_src(p_phi, nir_cursor_current_block(b.cursor), p_next);
   nir_instr_insert(nir_before_block(header), &p_phi->instr);
   nir_pop_loop(&b, loop);

   nir_block *after = nir_cursor_current_block(b.cursor);
   nir_phi_instr *miss_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&miss_phi->instr, &miss_phi->def, 1, 1);
   nir_phi_instr_add_src(miss_phi, hit_brk, c_false);
   nir_phi_instr_add_src(miss_phi, miss_brk, c_true);
   nir_instr_insert(nir_before_block(after), &miss_phi->instr);
   b.cursor = nir_after_phis(after);

   nir_def *out = nir_bcsel(&b, &miss_phi->def, p0, nir_iadd_imm(&b, p, 8));
   nir_store_global(&b, out, ptr, .align_mul = 8);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   EXPECT_EQ((unsigned)(b.impl->valid_metadata & nir_metadata_divergence), 0u);
   nir_validate_shader(b.shader, "non-32-bit dead-on-miss prune");
   ralloc_free(b.shader);
}

/* Many sequential loops exercising generation-stamped inv_gen cache reuse,
 * epoch isolation across loops, and heap fallback + growth past 2048 SSA defs. */
TEST(AffineIvSr, MultiLoopGenCacheReuseAndHeapGrowth)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "multi_loop_gen_cache");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *init = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dx = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_max = nir_iand_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0xffff);
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 4);

   /* Push ssa_alloc well past INV_GEN_STACK_SSA (2048) before loops so the
    * generation cache exercises heap allocation + dynamic growth on rewrites. */
   nir_def *pad = init;
   for (unsigned k = 0; k < 2100; ++k)
      pad = nir_fadd_imm(&b, pad, 0.25f);

   nir_def *acc = pad;
   constexpr unsigned nr_loops = 48;
   for (unsigned l = 0; l < nr_loops; ++l) {
      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      if ((l % 3) == 0) {
         /* Positive constant-scale affine IV loop. */
         nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
         nir_phi_instr_add_src(iv_phi, pre, acc);
         nir_def *iv = &iv_phi->def;

         nir_def *u0 = nir_ffma(&b, iv, nir_imm_float(&b, 2.0f), bias);
         nir_def *u1 = nir_ffma(&b, nir_fadd(&b, iv, dx), nir_imm_float(&b, 2.0f), bias);
         nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);

         nir_def *iv_next = nir_fadd(&b, iv, dx);
         nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 100.0f), u1));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
         nir_instr_insert(nir_before_block(header), &iv_phi->instr);
         nir_pop_loop(&b, loop);
         acc = u0;
      } else if ((l % 3) == 1) {
         /* Countdown integer counter loop. */
         nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
         nir_phi_instr_add_src(i_phi, pre, nir_imm_int(&b, 0));
         nir_store_global(&b, acc, ptr, .align_mul = 4);
         nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 4);
         nir_push_if(&b, nir_inot(&b, nir_ult(&b, i_next, u_max)));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_phi_instr_add_src(i_phi, nir_cursor_current_block(b.cursor), i_next);
         nir_instr_insert(nir_before_block(header), &i_phi->instr);
         nir_pop_loop(&b, loop);
      } else {
         /* Non-transformable scalar loop (loop-varying scale) verifying stale
          * hoistability results from earlier loops never leak across epochs. */
         nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
         nir_phi_instr_add_src(iv_phi, pre, acc);
         nir_def *iv = &iv_phi->def;
         nir_def *lv = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);
         nir_def *u0 = nir_fmul(&b, iv, lv);
         nir_def *u1 = nir_fmul(&b, nir_fadd(&b, iv, dx), lv);
         nir_store_global(&b, nir_vec2(&b, u0, u1), ptr, .align_mul = 8);
         nir_def *iv_next = nir_fadd(&b, iv, dx);
         nir_push_if(&b, nir_flt(&b, nir_imm_float(&b, 100.0f), u1));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
         nir_instr_insert(nir_before_block(header), &iv_phi->instr);
         nir_pop_loop(&b, loop);
      }
   }
   nir_store_global(&b, acc, ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_affine_iv_sr(b.shader));
   clean_nir(b.shader);

   /* Verify every countdown loop got rewritten (16 isub ops across the 16
    * countdown loops) and every affine loop dropped its in-loop ffma taps. */
   unsigned total_isub = 0;
   unsigned total_ffma = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *lp = nir_cf_node_as_loop(node);
      total_isub += count_loop_alu(lp, nir_op_isub);
      total_ffma += count_loop_alu(lp, nir_op_ffma);
   }
   EXPECT_EQ(total_isub, nr_loops / 3u);
   EXPECT_EQ(total_ffma, 0u);
   ralloc_free(b.shader);
}
