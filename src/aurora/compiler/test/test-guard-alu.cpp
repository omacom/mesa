/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

static void
check_guard(bool true_arm, bool divergent, unsigned depth, bool shared)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "guard");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *cond = nir_ine_imm(&b, divergent ? id : flag, 0);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *y = x;
   for (unsigned i = 0; i < depth; ++i)
      y = nir_ffma(&b, y, y, x);
   nir_def *rcp = nir_frcp(&b, y);
   nir_def *expensive = nir_fmul(&b, rcp, y);
   nir_def *yes = true_arm ? expensive : x;
   nir_def *no = true_arm ? x : expensive;
   nir_def *value = nir_bcsel(&b, cond, yes, no);
   nir_store_global(&b, shared ? nir_fadd(&b, value, y) : value, address,
                    .align_mul = 4);

   bool changed = agx_nir_opt_guard_alu(b.shader);
   nir_validate_shader(b.shader, "guard alu");
   EXPECT_EQ(changed, !divergent && depth >= 16 && !shared);
   if (changed) {
      nir_if *nif = nir_block_get_following_if(nir_def_block(x));
      ASSERT_NE(nif, nullptr);
      EXPECT_EQ(nif->condition.ssa, cond);
      nir_block *t = nir_if_first_then_block(nif);
      nir_block *f = nir_if_first_else_block(nif);
      EXPECT_EQ(nir_def_block(rcp), true_arm ? t : f);
      EXPECT_EQ(nir_def_block(y), true_arm ? t : f);
      nir_instr *first = nir_block_first_instr(nir_cf_node_as_block(
         nir_cf_node_next(&nif->cf_node)));
      ASSERT_EQ(first->type, nir_instr_type_phi);
      nir_phi_instr *phi = nir_instr_as_phi(first);
      EXPECT_EQ(nir_phi_get_src_from_block(phi, t)->src.ssa, yes);
      EXPECT_EQ(nir_phi_get_src_from_block(phi, f)->src.ssa, no);
   }
   ralloc_free(b.shader);
}

TEST(GuardAlu, TrueAndFalse)
{
   check_guard(true, false, 20, false);
   check_guard(false, false, 20, false);
}

TEST(GuardAlu, RejectDivergentCheapOrShared)
{
   check_guard(true, true, 20, false);
   check_guard(true, false, 4, false);
   check_guard(true, false, 20, true);
}

TEST(GuardAlu, G18GComputeGuardsExpensiveUniformSelect)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "guard_g18g");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *cond = nir_ine_imm(&b, flag, 0);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *y = x;
   for (unsigned i = 0; i < 20; ++i)
      y = nir_ffma(&b, y, y, x);
   nir_def *rcp = nir_frcp(&b, y);
   nir_def *expensive = nir_fmul(&b, rcp, x);
   nir_def *value = nir_bcsel(&b, cond, expensive, x);
   nir_store_global(&b, value, address, .align_mul = 4);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = true;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.binary_size, 0u);

   /* Confirm agx_nir_opt_guard_alu() actually ran during G18G compilation by
    * checking that the NIR now contains an if-statement guarding the FP chain. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   bool has_if = false;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         has_if = true;
   }
   EXPECT_TRUE(has_if);

   free(part.binary);
   ralloc_free(b.shader);
}

static unsigned
count_shader_alu(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

/* Two-arm uniform bcsel guarding (VolFogMain Loop4 & TileLight Loop0 light
 * falloff pattern): true arm computes inverse-square falloff (frcp + ALU) and
 * false arm computes linear falloff (fsqrt + ALU). Both arms move into an
 * if/else on the uniform flag while shared dist2 stays before the branch. */
TEST(GuardAlu, TwoArmUniformLightFalloff)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "falloff");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *inv_radius = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *dist2 = nir_fmul(&b, nir_u2f32(&b, id), nir_u2f32(&b, id));

   /* False arm: linear falloff with fsqrt. */
   nir_def *dist = nir_fsqrt(&b, dist2);
   nir_def *lin_t = nir_fsat(&b, nir_fmul(&b, dist, inv_radius));
   nir_def *lin_atten = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, lin_t));

   /* True arm: inverse-square falloff with frcp. */
   nir_def *inv_r2 = nir_fmul(&b, inv_radius, inv_radius);
   nir_def *d2r2 = nir_fmul(&b, dist2, inv_r2);
   nir_def *rcp = nir_frcp(&b, nir_fmax_agx(&b, dist2, nir_imm_float(&b, 1e-4f)));
   nir_def *w = nir_fadd(&b, nir_imm_float(&b, 1.0f),
                         nir_fneg(&b, nir_fsat(&b, nir_fmul(&b, d2r2, d2r2))));
   nir_def *inv_sq_atten = nir_fmul(&b, rcp, nir_fmul(&b, w, w));

   nir_def *cond = nir_ine_imm(&b, nir_ubitfield_extract_imm(&b, flags, 8, 1), 0);
   nir_def *atten = nir_bcsel(&b, cond, inv_sq_atten, lin_atten);
   nir_store_global(&b, atten, address, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_guard_alu(b.shader));
   nir_validate_shader(b.shader, "two-arm light falloff");

   nir_if *nif = nir_block_get_following_if(nir_def_block(dist2));
   ASSERT_NE(nif, nullptr);
   EXPECT_EQ(nif->condition.ssa, cond);
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);

   /* Inverse-square frcp is in then; linear fsqrt is in else; dist2 stays before. */
   EXPECT_EQ(nir_def_block(rcp), then_blk);
   EXPECT_EQ(nir_def_block(dist), else_blk);
   EXPECT_NE(nir_def_block(dist2), then_blk);
   EXPECT_NE(nir_def_block(dist2), else_blk);
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 0u);

   ralloc_free(b.shader);
}

TEST(GuardAlu, TwoArmRejectsDivergentCondition)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "div_2arm");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_u2f32(&b, id);

   nir_def *arm_t = nir_fmul(&b, nir_frcp(&b, nir_fadd_imm(&b, x, 1.0f)), x);
   nir_def *arm_f = nir_fmul(&b, nir_fsqrt(&b, nir_fadd_imm(&b, x, 2.0f)), x);
   nir_def *cond = nir_ine_imm(&b, id, 0);
   nir_def *sel = nir_bcsel(&b, cond, arm_t, arm_f);
   nir_store_global(&b, sel, address, .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_guard_alu(b.shader));
   ralloc_free(b.shader);
}

/* fsqrt(x) / frsq(x) dedup when x > 0 is proven (fmax_agx(d2, 1e-4)): replaces
 * fsqrt with a single fmul(x, frsq(x)) without needing a zero guard, in both
 * frsq-before-fsqrt and fsqrt-before-frsq orders within the same block. */
TEST(GuardAlu, DedupSqrtRsqProvenPositiveBothOrders)
{
   for (bool sqrt_first : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "pos");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_fmax_agx(&b, nir_u2f32(&b, id), nir_imm_float(&b, 1e-4f));

      nir_def *sq, *rsq;
      if (sqrt_first) {
         sq = nir_fsqrt(&b, x);
         rsq = nir_frsq(&b, x);
      } else {
         rsq = nir_frsq(&b, x);
         sq = nir_fsqrt(&b, x);
      }
      nir_store_global(&b, nir_vec2(&b, sq, rsq), address, .align_mul = 8);

      EXPECT_TRUE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      nir_validate_shader(b.shader, "dedup pos");
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fmul), 1u);
      /* Proven > 0: no zero guard bcsel/feq emitted. */
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 0u);
      ralloc_free(b.shader);
   }
}

/* When x may be 0.0, fsqrt(x) -> (x == 0.0) ? 0.0 : x * frsq(x) so x == 0.0
 * evaluates to 0.0 instead of 0.0 * Inf = NaN. */
TEST(GuardAlu, DedupSqrtRsqGuardsZeroWhenNotProvenPositive)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "zero_grd");
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_fmax(&b, nir_u2f32(&b, id), nir_imm_float(&b, 0.0f));

   nir_def *rsq = nir_frsq(&b, x);
   nir_def *sq = nir_fsqrt(&b, x);
   nir_store_global(&b, nir_vec2(&b, sq, rsq), address, .align_mul = 8);

   EXPECT_TRUE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
   nir_validate_shader(b.shader, "dedup zero guard");
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_fmul), 1u);
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_feq), 1u);
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 1u);
   ralloc_free(b.shader);
}

/* Exact / strict FP controls and non-dominating frsq in a branch must never be
 * deduplicated. */
TEST(GuardAlu, DedupSqrtRsqRejectsExactAndNonDominating)
{
   const uint32_t strict_ctrls[] = {
      nir_fp_exact,
      nir_fp_preserve_inf,
      nir_fp_preserve_nan,
      nir_fp_preserve_signed_zero,
   };
   for (uint32_t ctrl : strict_ctrls) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "strict");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_fmax_agx(&b, nir_u2f32(&b, id), nir_imm_float(&b, 1e-4f));

      nir_def *rsq = nir_frsq(&b, x);
      b.fp_math_ctrl = ctrl;
      nir_def *sq = nir_fsqrt(&b, x);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_store_global(&b, nir_vec2(&b, sq, rsq), address, .align_mul = 8);

      EXPECT_FALSE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 1u);
      ralloc_free(b.shader);
   }

   /* Non-dominating frsq inside a later branch must not be hoisted. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "nondom");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_fmax_agx(&b, nir_u2f32(&b, id), nir_imm_float(&b, 1e-4f));

      nir_def *sq = nir_fsqrt(&b, x);
      nir_push_if(&b, nir_ine_imm(&b, id, 0));
      nir_def *rsq = nir_frsq(&b, x);
      nir_store_global(&b, nir_fadd(&b, sq, rsq), address, .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
      ralloc_free(b.shader);
   }
}

/* Real VolFogMain Loop4 pattern: two uniform bcsels in the SAME basic block:
 *  1) Tube-light distance bcsel: 18-op frcp true arm vs 3-op dot(L, L) false arm
 *     -> must single-arm guard true arm and keep else EMPTY (not 2-arm guard!).
 *  2) Immediately following light-falloff bcsel: frcp + 9 ALU vs fsqrt + 4 ALU
 *     -> must NOT be skipped after the first nir_push_if splits the block, and
 *     must 2-arm guard both arms! */
TEST(GuardAlu, BackToBackUniformSelectsTubeThenFalloff)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "volfog_2sel");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *inv_radius = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *address = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *lx = nir_u2f32(&b, id);
   nir_def *ly = nir_fadd_imm(&b, lx, 1.0f);
   nir_def *lz = nir_fadd_imm(&b, lx, 2.0f);

   /* First uniform bcsel: 18-op tube-light arm (with frcp) vs 3-op dot3 arm. */
   nir_def *dot3 = nir_ffma(&b, lx, lx, nir_ffma(&b, ly, ly, nir_fmul(&b, lz, lz)));
   nir_def *tube = lx;
   for (unsigned i = 0; i < 18; ++i)
      tube = nir_ffma(&b, tube, ly, lz);
   nir_def *tube_rcp = nir_frcp(&b, tube);
   nir_def *tube_dist2 = nir_fmul(&b, tube_rcp, tube);
   nir_def *is_tube = nir_ine_imm(&b, nir_ubitfield_extract_imm(&b, flags, 0, 1), 0);
   nir_def *dist2 = nir_bcsel(&b, is_tube, tube_dist2, dot3);

   /* Second uniform bcsel in the same block: inv-sq (frcp) vs linear (fsqrt). */
   nir_def *dist = nir_fsqrt(&b, dist2);
   nir_def *lin_t = nir_fsat(&b, nir_fmul(&b, dist, inv_radius));
   nir_def *lin_atten = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, lin_t));

   nir_def *inv_r2 = nir_fmul(&b, inv_radius, inv_radius);
   nir_def *d2r2 = nir_fmul(&b, dist2, inv_r2);
   nir_def *falloff_rcp =
      nir_frcp(&b, nir_fmax_agx(&b, dist2, nir_imm_float(&b, 1e-4f)));
   nir_def *w = nir_fadd(&b, nir_imm_float(&b, 1.0f),
                         nir_fneg(&b, nir_fsat(&b, nir_fmul(&b, d2r2, d2r2))));
   nir_def *inv_sq_atten = nir_fmul(&b, falloff_rcp, nir_fmul(&b, w, w));

   nir_def *is_invsq = nir_ine_imm(&b, nir_ubitfield_extract_imm(&b, flags, 8, 1), 0);
   nir_def *atten = nir_bcsel(&b, is_invsq, inv_sq_atten, lin_atten);
   nir_store_global(&b, atten, address, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_guard_alu(b.shader));
   nir_validate_shader(b.shader, "back to back uniform bcsels");

   /* Both bcsels must be converted into ifs (0 bcsels left). */
   EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 0u);

   /* First if (is_tube): else block must stay empty (dot3 stays before if). */
   nir_if *if_tube = nir_block_get_following_if(nir_def_block(dot3));
   ASSERT_NE(if_tube, nullptr);
   EXPECT_EQ(if_tube->condition.ssa, is_tube);
   EXPECT_EQ(nir_def_block(tube_rcp), nir_if_first_then_block(if_tube));
   EXPECT_TRUE(exec_list_is_empty(&nir_if_first_else_block(if_tube)->instr_list));

   /* Second if (is_invsq): falloff_rcp in then, dist (fsqrt) in else! */
   nir_block *after_tube =
      nir_cf_node_as_block(nir_cf_node_next(&if_tube->cf_node));
   nir_if *if_falloff = nir_block_get_following_if(after_tube);
   ASSERT_NE(if_falloff, nullptr);
   EXPECT_EQ(if_falloff->condition.ssa, is_invsq);
   EXPECT_EQ(nir_def_block(falloff_rcp), nir_if_first_then_block(if_falloff));
   EXPECT_EQ(nir_def_block(dist), nir_if_first_else_block(if_falloff));

   ralloc_free(b.shader);
}

/* fp16 fsqrt+frsq deduplication (both zero-guarded and bcsel-positive) plus
 * else-branch and compound-boolean non-zero guards (no redundant feq+bcsel). */
TEST(GuardAlu, DedupSqrtRsqHandlesFp16AndCompoundElseGuards)
{
   /* 1. fp16 fsqrt+frsq: zero-guarded when x may be 0, guard-free when bcsel
    *    selects between two positive fp16 values. */
   for (bool proven_pos : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "fp16_sq");
      nir_def *px = nir_channel(&b, nir_load_pixel_coord(&b), 0);
      nir_def *xf = nir_f2f16(&b, nir_u2f32(&b, px));
      nir_def *x = proven_pos
                      ? nir_bcsel(&b, nir_ine_imm(&b, px, 0),
                                  nir_fmax(&b, xf, nir_imm_float16(&b, 0.25f)),
                                  nir_imm_float16(&b, 0.5f))
                      : nir_fmax(&b, xf, nir_imm_float16(&b, 0.0f));
      nir_def *rsq = nir_frsq(&b, x);
      nir_def *sq = nir_fsqrt(&b, x);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_global(&b, nir_fadd(&b, sq, rsq), address, .align_mul = 2);

      EXPECT_TRUE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      nir_validate_shader(b.shader, "fp16 dedup");
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fmul), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_feq), proven_pos ? 0u : 1u);
      ralloc_free(b.shader);
   }

   /* 2. Enclosing else/compound/nonzero guards eliminate the zero-guard. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "guard_nz");
      nir_def *px = nir_channel(&b, nir_load_pixel_coord(&b), 0);
      nir_def *x = nir_u2f32(&b, px);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_def *cond = NULL;
      bool in_else = false;
      switch (mode) {
      case 0: /* else of (0.0 >= x)  ->  x > 0.0 */
         cond = nir_fge(&b, nir_imm_float(&b, 0.0f), x);
         in_else = true;
         break;
      case 1: /* else of (x < 1e-4)  ->  x >= 1e-4 */
         cond = nir_flt(&b, x, nir_imm_float(&b, 1e-4f));
         in_else = true;
         break;
      case 2: /* else of (x == 0.0)  ->  x != 0.0 */
         cond = nir_feq(&b, x, nir_imm_float(&b, 0.0f));
         in_else = true;
         break;
      case 3: /* then of (x != 0.0) */
         cond = nir_fneu(&b, x, nir_imm_float(&b, 0.0f));
         in_else = false;
         break;
      case 4: /* then of (0.0 < x && x < 100.0) */
         cond = nir_iand(&b, nir_flt(&b, nir_imm_float(&b, 0.0f), x),
                         nir_flt(&b, x, nir_imm_float(&b, 100.0f)));
         in_else = false;
         break;
      default: /* else of (0.0 >= x || 100.0 < x) */
         cond = nir_ior(&b, nir_fge(&b, nir_imm_float(&b, 0.0f), x),
                        nir_flt(&b, nir_imm_float(&b, 100.0f), x));
         in_else = true;
         break;
      }

      nir_if *nif = nir_push_if(&b, cond);
      if (in_else)
         nir_push_else(&b, nif);
      nir_def *sq = nir_fsqrt(&b, x);
      nir_def *rsq = nir_frsq(&b, x);
      nir_store_global(&b, nir_fadd(&b, sq, rsq), address, .align_mul = 4);
      nir_pop_if(&b, nif);

      EXPECT_TRUE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      nir_validate_shader(b.shader, "nonzero guard dedup");
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fmul), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 0u);
      ralloc_free(b.shader);
   }

   /* 3. Negative IEEE-754 NaN test: in else of (a < 1.0) or (0.0 >= a), `a`
    *    may be NaN, so fmax(a, 0.0) can evaluate to 0.0 (fmaxNum(NaN, 0.0)).
    *    The pass must keep the (x == 0.0) ? 0.0 : x * frsq(x) zero-guard. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "nan_fmax");
      nir_def *px = nir_channel(&b, nir_load_pixel_coord(&b), 0);
      nir_def *a = nir_u2f32(&b, px);
      nir_def *address = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *cond = mode == 0 ? nir_flt(&b, a, nir_imm_float(&b, 1.0f))
                                : nir_fge(&b, nir_imm_float(&b, 0.0f), a);
      nir_if *nif = nir_push_if(&b, cond);
      nir_push_else(&b, nif);
      nir_def *x = nir_fmax(&b, a, nir_imm_float(&b, 0.0f));
      nir_def *sq = nir_fsqrt(&b, x);
      nir_def *rsq = nir_frsq(&b, x);
      nir_store_global(&b, nir_fadd(&b, sq, rsq), address, .align_mul = 4);
      nir_pop_if(&b, nif);

      EXPECT_TRUE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      nir_validate_shader(b.shader, "nan fmax zero guard");
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_feq), 1u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_bcsel), 1u);
      ralloc_free(b.shader);
   }
}

/* End-to-end compile check: fragment shaders across AGX2, AGX3B, and AGX3C run
 * agx_nir_opt_dedup_sqrt_rsq() during agx_compile_shader_nir(). */
TEST(GuardAlu, DedupSqrtRsqRunsOnFragmentShadersAcrossGens)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      const char *name;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, "G13G"},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, "G16G"},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, "G17S"},
   };

   for (const auto &t : targets) {
      SCOPED_TRACE(t.name);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "fs_sq");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *px = nir_u2f32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
      nir_def *py = nir_u2f32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 1));
      nir_def *dist2 = nir_ffma(&b, px, px, nir_fmul(&b, py, py));

      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *cond = nir_iand(&b, nir_flt(&b, zero, dist2),
                               nir_flt(&b, dist2, nir_imm_float(&b, 100.0f)));
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *len = nir_fsqrt(&b, dist2);
      nir_def *inv = nir_frsq(&b, dist2);
      nir_def *lit = nir_fmul(&b, px, nir_fadd(&b, len, inv));
      nir_pop_if(&b, nif);

      nir_def *out = nir_if_phi(&b, lit, zero);
      nir_store_local_pixel_agx(&b, out, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 1,
                                .format = PIPE_FORMAT_R32_UINT);

      struct agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.enc;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_fsqrt), 0u);
      EXPECT_EQ(count_shader_alu(b.shader, nir_op_frsq), 1u);

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(GuardAlu, NoOpSkipsDivergenceAndDominance)
{
   /* 1. Plain shader without bcsel/fsqrt/frsq must not compute divergence,
    *    dominance, or block indices. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "noop");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_store_global(&b, nir_fadd_imm(&b, x, 1.0f), addr, .align_mul = 4);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_alu(b.shader));
      EXPECT_EQ(b.impl->valid_metadata &
                   (nir_metadata_divergence | nir_metadata_dominance |
                    nir_metadata_block_index),
                0u);
      nir_validate_shader(b.shader, "guard_alu noop");
      ralloc_free(b.shader);
   }

   /* 2. Constant-arm bcsel and standalone frsq (no fsqrt) must also skip
    *    divergence and dominance analysis. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "noop_bcsel_frsq");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0f), x);
      nir_def *sel =
         nir_bcsel(&b, cond, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 2.0f));
      nir_def *rsq = nir_frsq(&b, x);
      nir_store_global(&b, nir_fadd(&b, sel, rsq), addr, .align_mul = 4);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_opt_guard_alu(b.shader));
      EXPECT_EQ(b.impl->valid_metadata &
                   (nir_metadata_divergence | nir_metadata_dominance |
                    nir_metadata_block_index),
                0u);
      nir_validate_shader(b.shader, "guard_alu noop bcsel+frsq");
      ralloc_free(b.shader);
   }

   /* 3. Standalone fsqrt without frsq skips dominance in dedup_sqrt_rsq. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "noop_fsqrt");
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr);
      nir_store_global(&b, nir_fsqrt(&b, x), addr, .align_mul = 4);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      EXPECT_EQ(b.impl->valid_metadata &
                   (nir_metadata_dominance | nir_metadata_block_index),
                0u);
      nir_validate_shader(b.shader, "dedup_sqrt_rsq noop fsqrt");
      ralloc_free(b.shader);
   }
}

TEST(GuardAlu, FastOutsSkipMetadataWhenInapplicable)
{
   /* Shader with an if, a local-use load_global, and a standalone frsq (no
    * fsqrt, no scalar32 bcsel, no cross-block sinkable load or ALU root, and
    * no loop div/mod): all fast-out passes must skip metadata computation. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_local_if");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *rsq = nir_frsq(&b, v);
      nir_store_global(&b, rsq, addr, .align_mul = 4);

      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_if *nif = nir_push_if(&b, cond);
      nir_def *v2 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_store_global(&b, nir_fadd_imm(&b, v2, 1.0f), addr, .align_mul = 4);
      nir_pop_if(&b, nif);

      nir_validate_shader(b.shader, "before wave8 fast-outs");

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_guard_alu(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_dedup_sqrt_rsq(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_iv_divmod(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_sink_conditional_loads(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_sink_branch_alu(b.shader, false));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_uniform_idiv(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_lower_fp16_ftz(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      ralloc_free(b.shader);
   }

   /* Loop without any 32-bit scalar int div/mod: agx_nir_opt_iv_divmod must
    * skip dominance analysis completely. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_loop_no_divmod");
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_loop *loop = nir_push_loop(&b);
      nir_if *nif = nir_push_if(&b, nir_ige_imm(&b, n, 10));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, nif);
      nir_store_global(&b, nir_iadd_imm(&b, n, 1), addr, .align_mul = 4);
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before wave8 loop fast-out");
      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_FALSE(agx_nir_opt_iv_divmod(b.shader));
      EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

      ralloc_free(b.shader);
   }
}
