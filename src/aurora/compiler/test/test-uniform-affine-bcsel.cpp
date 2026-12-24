/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

static unsigned
count_divergent_alu(nir_shader *s, nir_op op)
{
   nir_divergence_analysis(s);
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble)
         continue;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == op && alu->def.divergent)
               n++;
         }
      }
   }
   return n;
}

static void
clean(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "uniform_affine_bcsel test");
}

TEST(UniformAffineBcsel, FoldsUniformSelectBeforeTrailingScale)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "affine");
   nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *u_flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *u_scale = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *cond = nir_ine_imm(&b, u_flag, 0);
   nir_def *shifted = nir_fadd(&b, x, u_bias);
   nir_def *scaled_half = nir_fmul_imm(&b, shifted, 0.5f);
   nir_def *sel = nir_bcsel(&b, cond, x, scaled_half);
   nir_def *out = nir_fmul(&b, u_scale, sel);
   nir_store_global(&b, out, ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   /* The condition moves to the two coefficients. Keep both scales after
    * the sum so that cancellation happens before either multiplication.
    */
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fadd), 1u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fmul), 2u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 0u);
   ralloc_free(b.shader);
}

TEST(UniformAffineBcsel, CascadesNestedUniformSelects)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "nested");
   nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *u1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *u2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *half_x = nir_fmul_imm(&b, x, 0.5f);
   nir_def *half_plus = nir_fadd_imm(&b, half_x, 0.5f);
   nir_def *inner = nir_bcsel(&b, u2, half_plus, half_x);
   nir_def *outer = nir_bcsel(&b, u1, x, inner);
   nir_store_global(&b, outer, ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 1u);
}

TEST(UniformAffineBcsel, FactorsSharedBiasNegatedSteps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "steps");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *z = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dz = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *z1 = nir_fadd(&b, z, dz);
   nir_def *z2 = nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z);
   nir_def *d0 = nir_fadd(&b, bias, nir_fneg(&b, z));
   nir_def *d1 = nir_fadd(&b, bias, nir_fneg(&b, z1));
   nir_def *d2 = nir_fadd(&b, bias, nir_fneg(&b, z2));
   nir_store_global(&b, nir_vec3(&b, d0, d1, d2), ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   /* d0 = bias - z, d1 = d0 - dz (2 fadds total instead of 4), d2 = ffma(-dz, 2, d0) */
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fadd), 2u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 1u);
}

TEST(UniformAffineBcsel, RejectsDivergentConditionAndExactOps)
{
   /* Divergent condition must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "divc");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, lid, 1), 0);
      nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *sel = nir_bcsel(&b, cond, x, nir_fadd(&b, x, u_bias));
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }

   /* Non-preamble-movable uniform (workgroup_id) must not fold into extra
    * main-shader ALU. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "wgid");
      nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *cond = nir_ine_imm(&b, wg, 0);
      nir_def *u_bias = nir_u2f32(&b, wg);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *sel = nir_bcsel(&b, cond, x, nir_fadd(&b, x, u_bias));
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }

   /* Exact / no-fast-math arithmetic must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "exact");
      nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *shifted = nir_fadd(&b, x, u_bias);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *sel = nir_bcsel(&b, cond, x, shifted);
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }
}

/* An identity arm must not run arbitrary bits through float arithmetic. */

static nir_alu_instr *
find_divergent_alu(nir_shader *s, nir_op op)
{
   nir_divergence_analysis(s);
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble)
         continue;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == op && alu->def.divergent)
               return alu;
         }
      }
   }
   return NULL;
}

enum arm_kind {
   ARM_FADD,         /* x + b */
   ARM_FMUL,         /* x * a */
   ARM_FFMA,         /* x * a + b */
   ARM_FADD_FMUL,    /* (x + b) * a */
};

struct affine_case {
   nir_builder b;
   nir_def *cond, *bias, *scale, *ptr;
};

static affine_case
make_case(const char *name)
{
   affine_case c;
   c.b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                        "%s", name);
   c.cond = nir_ine_imm(&c.b, nir_load_preamble(&c.b, 1, 32, .base = 0), 0);
   c.bias = nir_load_preamble(&c.b, 1, 32, .base = 2);
   c.scale = nir_load_preamble(&c.b, 1, 32, .base = 4);
   c.ptr = nir_load_preamble(&c.b, 1, 64, .base = 8);
   return c;
}

/* A 32-bit word with no float producer: 0x80000000 (-0.0) in lane zero. */
static nir_def *
raw_word(nir_builder *b)
{
   return nir_ixor(b, nir_load_local_invocation_index(b),
                   nir_imm_int(b, 0x80000000));
}

static nir_def *
build_arm(affine_case *c, nir_def *x, arm_kind kind)
{
   nir_builder *b = &c->b;
   switch (kind) {
   case ARM_FADD:
      return nir_fadd(b, x, c->bias);
   case ARM_FMUL:
      return nir_fmul(b, x, c->scale);
   case ARM_FFMA:
      return nir_ffma(b, x, c->scale, c->bias);
   case ARM_FADD_FMUL:
      return nir_fmul(b, nir_fadd(b, x, c->bias), c->scale);
   }
   UNREACHABLE("bad arm");
}

static nir_def *
build_identity_select(affine_case *c, nir_def *x, arm_kind kind,
                      bool identity_on_true)
{
   nir_def *arm = build_arm(c, x, kind);
   return identity_on_true ? nir_bcsel(&c->b, c->cond, x, arm)
                           : nir_bcsel(&c->b, c->cond, arm, x);
}

static const arm_kind all_arms[] = {ARM_FADD, ARM_FMUL, ARM_FFMA,
                                    ARM_FADD_FMUL};

TEST(UniformAffineBcsel, PreservesCancellationBeforeScaling)
{
   /* Rounding -3 * 0.1 before the add would leave -2^-27 instead of zero.
    * Evaluate the transformed NIR with lane 3 after matching divergent x.
    */
   for (bool fused : {false, true}) {
      for (bool scale_first : {false, true}) {
         affine_case c = make_case("cancel_scale");
         nir_builder *b = &c.b;
         nir_def *lane = nir_load_local_invocation_index(b);
         nir_def *x = nir_u2f32(b, lane);
         nir_def *sum = fused ? nir_ffma(b, x, nir_imm_float(b, 2.0f), c.bias)
                              : nir_fadd(b, x, c.bias);
         nir_def *out =
            scale_first ? nir_fmul(b, c.scale, sum) : nir_fmul(b, sum, c.scale);
         nir_intrinsic_instr *st = nir_store_global(b, out, c.ptr);

         EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b->shader));
         b->cursor = nir_before_impl(b->impl);
         nir_def_replace(lane, nir_imm_int(b, 3));
         nir_def_replace(c.bias, nir_imm_float(b, fused ? -6.0f : -3.0f));
         nir_def_replace(c.scale, nir_imm_float(b, 0.1f));
         clean(b->shader);
         ASSERT_TRUE(nir_src_is_const(st->src[0]));
         EXPECT_EQ(nir_src_as_uint(st->src[0]), 0u);
         ralloc_free(b->shader);
      }
   }
}

TEST(UniformAffineBcsel, SelectsBiasBeforeScaling)
{
   for (bool identity_on_true : {false, true}) {
      for (bool flag : {false, true}) {
         affine_case c = make_case("cancel_select");
         nir_builder *b = &c.b;
         nir_def *lane = nir_load_local_invocation_index(b);
         nir_def *x = nir_u2f32(b, lane);
         nir_def *sel =
            build_identity_select(&c, x, ARM_FADD_FMUL, identity_on_true);
         nir_intrinsic_instr *st = nir_store_global(b, sel, c.ptr);

         ASSERT_TRUE(agx_nir_opt_uniform_affine_bcsel(b->shader));
         EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel), 0u);
         b->cursor = nir_before_impl(b->impl);
         nir_def_replace(lane, nir_imm_int(b, 3));
         nir_def_replace(c.cond, nir_imm_bool(b, flag));
         nir_def_replace(c.bias, nir_imm_float(b, -3.0f));
         nir_def_replace(c.scale, nir_imm_float(b, 0.1f));
         clean(b->shader);
         ASSERT_TRUE(nir_src_is_const(st->src[0]));
         EXPECT_EQ(nir_src_as_uint(st->src[0]),
                   flag == identity_on_true ? fui(3.0f) : 0u);
         ralloc_free(b->shader);
      }
   }
}

TEST(UniformAffineBcsel, KeepsCancellationWithTwoScaledArms)
{
   /* Sharing the sum prevents any single-use rewrite of the multiplies.
    * The select matcher itself must not pre-scale the bias.
    */
   for (bool flag : {false, true}) {
      affine_case c = make_case("two_scales");
      nir_builder *b = &c.b;
      nir_def *lane = nir_load_local_invocation_index(b);
      nir_def *x = nir_u2f32(b, lane);
      nir_def *sum = nir_fadd(b, c.bias, x);
      nir_def *left = nir_fmul(b, c.scale, sum);
      nir_def *right = nir_fmul_imm(b, sum, 0.2f);
      nir_def *sel = nir_bcsel(b, c.cond, left, right);
      nir_intrinsic_instr *st = nir_store_global(b, sel, c.ptr);

      ASSERT_TRUE(agx_nir_opt_uniform_affine_bcsel(b->shader));
      EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel), 0u);
      b->cursor = nir_before_impl(b->impl);
      nir_def_replace(lane, nir_imm_int(b, 3));
      nir_def_replace(c.cond, nir_imm_bool(b, flag));
      nir_def_replace(c.bias, nir_imm_float(b, -3.0f));
      nir_def_replace(c.scale, nir_imm_float(b, 0.1f));
      clean(b->shader);
      ASSERT_TRUE(nir_src_is_const(st->src[0]));
      EXPECT_EQ(nir_src_as_uint(st->src[0]), 0u);
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, RejectsIncompatibleOperationOrders)
{
   for (bool fused : {false, true}) {
      affine_case c = make_case("mixed_orders");
      nir_builder *b = &c.b;
      nir_def *x = nir_u2f32(b, nir_load_local_invocation_index(b));
      nir_def *before = build_arm(&c, x, ARM_FADD_FMUL);
      nir_def *after = fused ? build_arm(&c, x, ARM_FFMA)
                             : nir_fadd(b, nir_fmul(b, x, c.scale), c.bias);
      nir_def *sel = nir_bcsel(b, c.cond, before, after);
      nir_store_global(b, sel, c.ptr);
      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b->shader));
      nir_validate_shader(b->shader, "mixed orders");
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, KeepsSharedSumWhenFoldingWouldNotSaveAnOp)
{
   for (bool through_move : {false, true}) {
      affine_case c = make_case("shared_sum");
      nir_builder *b = &c.b;
      nir_def *x = nir_u2f32(b, nir_load_local_invocation_index(b));
      nir_def *sum = nir_fadd(b, x, c.bias);
      if (through_move)
         sum = nir_mov(b, sum);
      nir_def *sel = nir_bcsel(b, c.cond, x, nir_fmul(b, sum, c.scale));
      nir_store_global(b, nir_vec2(b, sum, sel), c.ptr);
      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b->shader));
      nir_validate_shader(b->shader, "shared sum");
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, RejectsRawWordIdentityArmStoredAsBits)
{
   /* With lane zero and cond true, bcsel stores 0x80000000. Any of
    * x + 0.0, fma(x, 1.0, 0.0) and, for NaN or denormal words, x * 1.0 and
    * x + -0.0 may store different bits. */
   for (arm_kind kind : all_arms) {
      for (bool identity_on_true : {true, false}) {
         affine_case c = make_case("raw_word_store");
         nir_def *sel =
            build_identity_select(&c, raw_word(&c.b), kind, identity_on_true);
         nir_store_global(&c.b, sel, c.ptr, .align_mul = 4);

         EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(c.b.shader))
            << "arm " << kind << " identity_on_true " << identity_on_true;
         nir_validate_shader(c.b.shader, "raw_word_store");
         EXPECT_EQ(count_divergent_alu(c.b.shader, nir_op_bcsel), 1u)
            << "arm " << kind << " identity_on_true " << identity_on_true;
         ralloc_free(c.b.shader);
      }
   }
}

TEST(UniformAffineBcsel, RejectsIdentityArmWithAnyBitObservingUse)
{
   enum use_kind {
      USE_MIXED_FLOAT_AND_STORE,
      USE_FMUL_SIGNED_ZERO_PRESERVE,
      USE_FMUL_NAN_PRESERVE,
      USE_FMUL_EXACT,
      USE_FNEG,
      USE_FMIN,
      USE_FLT,
      USE_F2F16,
      USE_IADD,
      USE_VEC2_STORE,
      USE_BCSEL_DATA_STORE,
      USE_COUNT,
   };

   for (unsigned use = 0; use < USE_COUNT; ++use) {
      affine_case c = make_case("bit_use");
      nir_builder *b = &c.b;
      nir_def *sel = build_identity_select(&c, raw_word(b), ARM_FADD, true);
      nir_def *out = NULL;

      switch (use) {
      case USE_MIXED_FLOAT_AND_STORE:
         nir_store_global(b, sel, c.ptr, .align_mul = 4);
         out = nir_fmul(b, c.scale, sel);
         break;
      case USE_FMUL_SIGNED_ZERO_PRESERVE:
      case USE_FMUL_NAN_PRESERVE:
      case USE_FMUL_EXACT:
         b->fp_math_ctrl = use == USE_FMUL_SIGNED_ZERO_PRESERVE
                              ? nir_fp_preserve_signed_zero
                           : use == USE_FMUL_NAN_PRESERVE ? nir_fp_preserve_nan
                                                          : nir_fp_exact;
         out = nir_fmul(b, c.scale, sel);
         b->fp_math_ctrl = nir_fp_fast_math;
         break;
      case USE_FNEG:
         out = nir_fmul(b, c.scale, nir_fneg(b, sel));
         break;
      case USE_FMIN:
         out = nir_fmul(b, c.scale, nir_fmin(b, sel, c.bias));
         break;
      case USE_FLT:
         out = nir_b2i32(b, nir_flt(b, sel, c.bias));
         break;
      case USE_F2F16:
         out = nir_u2u32(b, nir_f2f16(b, sel));
         break;
      case USE_IADD:
         out = nir_iadd_imm(b, sel, 1);
         break;
      case USE_VEC2_STORE:
         nir_store_global(b, nir_vec2(b, sel, c.bias), c.ptr, .align_mul = 4);
         break;
      case USE_BCSEL_DATA_STORE: {
         nir_def *c2 =
            nir_ine_imm(b, nir_load_preamble(b, 1, 32, .base = 12), 0);
         out = nir_bcsel(b, c2, c.bias, sel);
         break;
      }
      }
      if (out)
         nir_store_global(b, out, c.ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b->shader))
         << "use " << use;
      EXPECT_GE(count_divergent_alu(b->shader, nir_op_bcsel), 1u)
         << "use " << use;
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, FoldsIdentityArmUsedOnlyByRelaxedFloatMath)
{
   /* Relaxed fadd/fmul/ffma users cannot see the identity op, even when x is
    * a raw word and the user is reached through mov, vec and select data. */
   for (arm_kind kind : all_arms) {
      for (bool identity_on_true : {true, false}) {
         affine_case c = make_case("relaxed_uses");
         nir_builder *b = &c.b;
         nir_def *sel =
            build_identity_select(&c, raw_word(b), kind, identity_on_true);

         nir_def *other =
            nir_u2f32(b, nir_channel(b, nir_load_local_invocation_id(b), 1));
         nir_def *c2 =
            nir_ine_imm(b, nir_load_preamble(b, 1, 32, .base = 12), 0);
         nir_def *pass = nir_bcsel(b, c2, other, nir_mov(b, sel));
         nir_def *v = nir_vec2(b, sel, pass);
         nir_def *sum = nir_fadd(b, nir_fmul(b, v, nir_imm_vec2(b, 2.0, 3.0)),
                                 nir_imm_vec2(b, 1.0, 1.0));
         nir_def *fma = nir_ffma(b, sel, c.scale, nir_channel(b, sum, 0));
         nir_store_global(b, nir_vec2(b, fma, nir_channel(b, sum, 1)), c.ptr,
                          .align_mul = 4);

         EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b->shader))
            << "arm " << kind << " identity_on_true " << identity_on_true;
         clean(b->shader);

         /* Only the pass-through select remains. */
         EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel), 1u);
         ralloc_free(b->shader);
      }
   }
}

TEST(UniformAffineBcsel, FoldsLoopPhiIdentityArmUsedByRelaxedFmul)
{
   /* Reflection-march shape: bcsel(c, t, (t + b) * 0.5) on a loop-carried
    * float, scaled into a coordinate. A raw store of the select must not
    * fold: a phi proves nothing about its bits. */
   for (bool raw_store : {false, true}) {
      affine_case c = make_case("march");
      nir_builder *b = &c.b;
      nir_def *lid = nir_load_local_invocation_id(b);
      nir_def *step = nir_u2f32(b, nir_channel(b, lid, 1));
      nir_variable *t_var =
         nir_local_variable_create(b->impl, glsl_float_type(), "t");
      nir_store_var(b, t_var, nir_u2f32(b, nir_channel(b, lid, 0)), 1);

      nir_push_loop(b);
      {
         nir_def *t = nir_load_var(b, t_var);
         nir_push_if(b, nir_flt(b, c.scale, t));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);

         nir_def *half =
            nir_fmul_imm(b, nir_fadd(b, t, c.bias), 0.5f);
         nir_def *sel = nir_bcsel(b, c.cond, t, half);
         nir_def *out = raw_store ? sel : nir_fmul(b, c.scale, sel);
         nir_store_global(b, out, c.ptr, .align_mul = 4);
         nir_store_var(b, t_var, nir_ffma(b, step, nir_imm_float(b, 4.0f), t), 1);
      }
      nir_pop_loop(b, NULL);

      nir_lower_vars_to_ssa(b->shader);
      nir_validate_shader(b->shader, "march");

      EXPECT_EQ(agx_nir_opt_uniform_affine_bcsel(b->shader), !raw_store);
      clean(b->shader);
      EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel),
                raw_store ? 1u : 0u);
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, KeepsTwoArithmeticArmsOnRawWord)
{
   /* Both arms are relaxed float ops on x, whose controls permit the rewrite
    * on their own lanes, whatever the use. */
   affine_case c = make_case("two_arms");
   nir_def *x = raw_word(&c.b);
   nir_def *sel = nir_bcsel(&c.b, c.cond, nir_fadd(&c.b, x, c.bias),
                            nir_fmul(&c.b, x, c.scale));
   nir_store_global(&c.b, sel, c.ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(c.b.shader));
   clean(c.b.shader);

   EXPECT_EQ(count_divergent_alu(c.b.shader, nir_op_bcsel), 0u);
   nir_alu_instr *ffma = find_divergent_alu(c.b.shader, nir_op_ffma);
   ASSERT_NE(ffma, nullptr);
   EXPECT_EQ(ffma->fp_math_ctrl, (unsigned)nir_fp_fast_math);
   ralloc_free(c.b.shader);
}

TEST(UniformAffineBcsel, KeepsPackedBiasForExactAddOnly)
{
   for (bool identity_on_true : {false, true}) {
      for (bool scaled : {false, true}) {
         for (bool relaxed : {false, true}) {
            affine_case c = make_case("packed_bias");
            nir_builder *b = &c.b;
            nir_def *x = nir_u2f32(b, nir_load_local_invocation_index(b));
            nir_def *bias = nir_load_preamble(b, 2, 32, .base = 12);
            c.bias = nir_channel(b, bias, 1);
            nir_def *sel = build_identity_select(
               &c, x, scaled ? ARM_FADD_FMUL : ARM_FADD, identity_on_true);
            nir_def *out = relaxed ? nir_fmul(b, sel, c.scale) : sel;
            nir_store_global(b, out, c.ptr, .align_mul = 4);

            bool fold = scaled || relaxed;
            EXPECT_EQ(agx_nir_opt_uniform_affine_bcsel(b->shader), fold);
            clean(b->shader);
            EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel),
                      fold ? 0u : 1u);
            ralloc_free(b->shader);
         }
      }
   }
}

TEST(UniformAffineBcsel, FoldsIntToFloatIdentityArmExactly)
{
   /* u2f32/i2f32 values are finite, not NaN and not denormal, so the identity
    * op is exact for them; the replacement must stay exact for a raw store. */
   static const nir_op ops[] = {nir_op_fadd, nir_op_fmul, nir_op_ffma,
                                nir_op_fmul};
   for (bool is_signed : {false, true}) {
      for (unsigned k = 0; k < ARRAY_SIZE(all_arms); ++k) {
         affine_case c = make_case("int_to_float");
         nir_def *lid = nir_channel(&c.b, nir_load_local_invocation_id(&c.b), 0);
         nir_def *x = is_signed ? nir_i2f32(&c.b, nir_iadd_imm(&c.b, lid, -8))
                                : nir_u2f32(&c.b, lid);
         nir_def *sel = build_identity_select(&c, x, all_arms[k], k & 1);
         nir_store_global(&c.b, sel, c.ptr, .align_mul = 4);

         EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(c.b.shader))
            << "arm " << all_arms[k] << " signed " << is_signed;
         clean(c.b.shader);

         EXPECT_EQ(count_divergent_alu(c.b.shader, nir_op_bcsel), 0u);
         nir_alu_instr *res = find_divergent_alu(c.b.shader, ops[k]);
         ASSERT_NE(res, nullptr) << "arm " << all_arms[k];
         EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(res));
         EXPECT_TRUE(nir_alu_instr_no_transform(res));

         /* Both operations must keep the controls of the identity arm. */
         if (all_arms[k] == ARM_FADD_FMUL) {
            nir_alu_instr *add = find_divergent_alu(c.b.shader, nir_op_fadd);
            ASSERT_NE(add, nullptr);
            EXPECT_EQ(res->src[0].src.ssa, &add->def);
            EXPECT_TRUE(nir_alu_instr_is_signed_zero_preserve(add));
            EXPECT_TRUE(nir_alu_instr_no_transform(add));
            res = add;
         }

         /* The identity lane adds -0.0, which keeps a -0.0 x. */
         if (all_arms[k] == ARM_FADD || all_arms[k] == ARM_FADD_FMUL) {
            nir_scalar k_add = nir_scalar_chase_movs(nir_get_scalar(
               res->src[1].src.ssa, res->src[1].swizzle[0]));
            ASSERT_TRUE(nir_scalar_is_alu(k_add));
            ASSERT_EQ(nir_scalar_alu_op(k_add), nir_op_bcsel);
            nir_scalar identity_add = nir_scalar_chase_movs(
               nir_scalar_chase_alu_src(k_add, (k & 1) ? 1 : 2));
            ASSERT_TRUE(nir_scalar_is_const(identity_add));
            EXPECT_EQ(nir_scalar_as_uint(identity_add), 0x80000000u);
         }
         ralloc_free(c.b.shader);
      }
   }
}

TEST(UniformAffineBcsel, FoldsFloatNegFlipAndFp16)
{
   /* 1. 32-bit UV flip: bcsel(u_cond, x, u_b - x) -> ffma(x, k_mul, k_add). */
   for (bool flag : {false, true}) {
      affine_case c = make_case("float_flip_f32");
      nir_builder *b = &c.b;
      nir_def *lane = nir_load_local_invocation_index(b);
      nir_def *x = nir_u2f32(b, lane);
      nir_def *flipped = nir_fadd(b, c.bias, nir_fneg(b, x));
      nir_def *sel = nir_bcsel(b, c.cond, x, flipped);
      nir_intrinsic_instr *st = nir_store_global(b, sel, c.ptr, .align_mul = 4);

      ASSERT_TRUE(agx_nir_opt_uniform_affine_bcsel(b->shader));
      EXPECT_EQ(count_divergent_alu(b->shader, nir_op_bcsel), 0u);
      b->cursor = nir_before_impl(b->impl);
      nir_def_replace(lane, nir_imm_int(b, 3));
      nir_def_replace(c.cond, nir_imm_bool(b, flag));
      nir_def_replace(c.bias, nir_imm_float(b, 10.0f));
      clean(b->shader);
      ASSERT_TRUE(nir_src_is_const(st->src[0]));
      EXPECT_EQ(nir_src_as_uint(st->src[0]), flag ? fui(3.0f) : fui(7.0f));
      ralloc_free(b->shader);
   }

   /* 2. 16-bit float affine select folds for u2f16 and rejects raw 16-bit bits. */
   for (bool raw : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_affine");
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *bias = nir_load_preamble(&b, 1, 16, .base = 2);
      nir_def *scale = nir_load_preamble(&b, 1, 16, .base = 4);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *x = raw ? nir_u2u16(&b, lid) : nir_u2f16(&b, lid);
      nir_def *arm = nir_ffma(&b, x, scale, bias);
      nir_def *sel = nir_bcsel(&b, cond, x, arm);
      nir_store_global(&b, sel, ptr, .align_mul = 2);

      EXPECT_EQ(agx_nir_opt_uniform_affine_bcsel(b.shader), !raw);
      clean(b.shader);
      EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), raw ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(UniformAffineBcsel, FoldsIntegerAffine32And16Bit)
{
   /* Test 32-bit and 16-bit integer affine selects across 4 patterns:
    * 0: bcsel(c, x, x + u_b)
    * 1: bcsel(c, x, u_b - x)                         (flip)
    * 2: bcsel(c, (x - u_b) * u_a, (u_b - x) * u_a)   (distributed signs)
    * 3: bcsel(c, (x + u_b) << 2, x * u_a + u_b)      (shift + mul/add) */
   for (unsigned bits : {32u, 16u}) {
      const uint32_t mask = bits == 16 ? 0xffffu : 0xffffffffu;
      for (int pat = 0; pat < 4; ++pat) {
         for (bool flag : {false, true}) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "int_affine");
            nir_def *cond =
               nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
            nir_def *u_b = nir_load_preamble(&b, 1, bits, .base = 4);
            nir_def *u_a = nir_load_preamble(&b, 1, bits, .base = 8);
            nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 16);
            nir_def *lid = nir_load_local_invocation_index(&b);
            nir_def *x = bits == 16 ? nir_u2u16(&b, lid) : lid;

            nir_def *t_arm = NULL, *f_arm = NULL;
            if (pat == 0) {
               t_arm = x;
               f_arm = nir_iadd(&b, x, u_b);
            } else if (pat == 1) {
               t_arm = x;
               f_arm = nir_isub(&b, u_b, x);
            } else if (pat == 2) {
               t_arm = nir_imul(&b, nir_isub(&b, x, u_b), u_a);
               f_arm = nir_imul(&b, nir_isub(&b, u_b, x), u_a);
            } else {
               t_arm = nir_ishl_imm(&b, nir_iadd(&b, x, u_b), 2);
               f_arm = nir_iadd(&b, nir_imul(&b, x, u_a), u_b);
            }
            nir_def *sel = nir_bcsel(&b, cond, t_arm, f_arm);
            nir_intrinsic_instr *st =
               nir_store_global(&b, sel, ptr, .align_mul = bits / 8);

            ASSERT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader))
               << "bits=" << bits << " pat=" << pat;
            EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), 0u)
               << "bits=" << bits << " pat=" << pat;

            const uint32_t xv = 11, bv = 27, av = 5;
            b.cursor = nir_before_impl(b.impl);
            nir_def_replace(lid, nir_imm_int(&b, xv));
            nir_def_replace(cond, nir_imm_bool(&b, flag));
            nir_def_replace(u_b, nir_imm_intN_t(&b, bv, bits));
            nir_def_replace(u_a, nir_imm_intN_t(&b, av, bits));
            clean(b.shader);

            uint32_t exp = 0;
            if (pat == 0)
               exp = flag ? xv : (xv + bv);
            else if (pat == 1)
               exp = flag ? xv : (bv - xv);
            else if (pat == 2)
               exp = flag ? ((xv - bv) * av) : ((bv - xv) * av);
            else
               exp = flag ? ((xv + bv) << 2) : (xv * av + bv);

            ASSERT_TRUE(nir_src_is_const(st->src[0]));
            EXPECT_EQ((uint32_t)nir_src_as_uint(st->src[0]) & mask, exp & mask)
               << "bits=" << bits << " pat=" << pat << " flag=" << flag;
            ralloc_free(b.shader);
         }
      }
   }

   /* Negative control: multi-use integer arms must not fold (dead == 0). */
   {
      affine_case c = make_case("int_multiuse");
      nir_builder *b = &c.b;
      nir_def *x = nir_load_local_invocation_index(b);
      nir_def *a = nir_iadd(b, x, c.bias);
      nir_def *sel = nir_bcsel(b, c.cond, x, a);
      nir_store_global(b, nir_vec2(b, a, sel), c.ptr, .align_mul = 4);
      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b->shader));
      nir_validate_shader(b->shader, "int_multiuse");
      ralloc_free(b->shader);
   }
}

TEST(UniformAffineBcsel, FactorsFp16SharedBiasSub)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_bias_sub");
   nir_def *bias = nir_load_preamble(&b, 1, 16, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *z = nir_u2f16(&b, nir_load_local_invocation_index(&b));
   nir_def *dz = nir_load_preamble(&b, 1, 16, .base = 2);
   nir_def *d0 = nir_fadd(&b, bias, nir_fneg(&b, z));
   nir_def *d1 = nir_fadd(&b, bias, nir_fneg(&b, nir_fadd(&b, z, dz)));
   nir_store_global(&b, nir_vec2(&b, d0, d1), ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);
   nir_validate_shader(b.shader, "fp16_bias_sub");
   ralloc_free(b.shader);
}
