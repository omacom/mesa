/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
#include "agx_compiler.h"
}

static inline nir_builder
make_compute_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static inline nir_def *
make_desc_base(nir_builder *b, int preamble_base)
{
   nir_def *set = nir_load_preamble(b, 1, 64, .base = preamble_base);
   nir_def *desc = nir_load_global_constant(
      b, 4, 32, set,
      .access = (gl_access_qualifier)ACCESS_CAN_SPECULATE,
      .align_mul = 16);
   return nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                 nir_channel(b, desc, 1));
}

static inline unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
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

TEST(IsfiniteFfmaCancel, ScalarIsfiniteAndOrderedNaN)
{
   nir_builder b = make_compute_shader("scalar-isfinite");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *x = nir_load_global(&b, 1, 32, base, .align_mul = 4);
   nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4), .align_mul = 4);

   b.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
   nir_def *inf = nir_imm_float(&b, INFINITY);
   nir_def *not_inf = nir_fneu(&b, nir_fabs(&b, x), inf);
   nir_def *lt_lim = nir_flt(&b, x, nir_imm_float(&b, 1.0e9f));
   nir_def *and1 = nir_bcsel(&b, lt_lim, not_inf, nir_imm_false(&b));
   nir_def *not_nan = nir_feq(&b, x, x);
   nir_def *fin_lt = nir_bcsel(&b, not_nan, and1, nir_imm_false(&b));

   nir_def *ord = nir_bcsel(&b, nir_feq(&b, y, y), nir_flt(&b, y, x), nir_imm_false(&b));
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *res = nir_bcsel(&b, nir_ior(&b, fin_lt, ord), nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_store_global(&b, res, out, .align_mul = 4);
   nir_validate_shader(b.shader, "scalar setup");

   bool changed = agx_nir_fuse_algebraic_late(b.shader);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "scalar lowered");

   EXPECT_TRUE(changed);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fneu), 0u);
   /* 3 flt: |x| < +inf, x < 1e9, y < x */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 3u);
   ralloc_free(b.shader);
}

TEST(IsfiniteFfmaCancel, Vec4AllFiniteGuard)
{
   nir_builder b = make_compute_shader("vec4-all-finite");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *v = nir_load_global(&b, 4, 32, base, .align_mul = 16);
   nir_def *cond = nir_ine_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16), .align_mul = 4), 0);

   nir_def *x = nir_channel(&b, v, 0);
   nir_def *y = nir_channel(&b, v, 1);
   nir_def *z = nir_channel(&b, v, 2);
   nir_def *w = nir_channel(&b, v, 3);
   nir_def *inf = nir_imm_float(&b, INFINITY);

   b.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
   nir_def *inf_wz = nir_bcsel(&b, nir_feq(&b, nir_fabs(&b, w), inf), nir_imm_true(&b),
                               nir_feq(&b, nir_fabs(&b, z), inf));
   nir_def *inf_ywz = nir_bcsel(&b, nir_feq(&b, nir_fabs(&b, y), inf), nir_imm_true(&b), inf_wz);
   nir_def *any_inf = nir_bcsel(&b, nir_feq(&b, nir_fabs(&b, x), inf), nir_imm_true(&b), inf_ywz);

   nir_def *nan_wz = nir_bcsel(&b, nir_fneu(&b, w, w), nir_imm_true(&b), nir_fneu(&b, z, z));
   nir_def *nan_ywz = nir_bcsel(&b, nir_fneu(&b, y, y), nir_imm_true(&b), nan_wz);
   nir_def *any_nan = nir_bcsel(&b, nir_fneu(&b, x, x), nir_imm_true(&b), nan_ywz);
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *g1 = nir_bcsel(&b, any_inf, nir_imm_false(&b), cond);
   nir_def *g2 = nir_bcsel(&b, any_nan, nir_imm_false(&b), g1);
   nir_store_global(&b, nir_bcsel(&b, g2, nir_imm_int(&b, 1), nir_imm_int(&b, 0)), out, .align_mul = 4);
   nir_validate_shader(b.shader, "vec4 setup");

   bool changed = agx_nir_fuse_algebraic_late(b.shader);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "vec4 lowered");

   EXPECT_TRUE(changed);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_feq), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fneu), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_flt), 4u);
   ralloc_free(b.shader);
}

TEST(IsfiniteFfmaCancel, FfmaOffsetFractCancelRespectsExact)
{
   const unsigned ctrls[4] = {
      nir_fp_fast_math,
      nir_fp_exact,
      nir_fp_preserve_signed_zero,
      nir_fp_preserve_nan | nir_fp_preserve_inf,
   };
   const char *names[4] = {
      "ffma-cancel-fast-math",
      "ffma-cancel-exact",
      "ffma-cancel-preserve-sz",
      "ffma-cancel-preserve-nan-inf",
   };
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = make_compute_shader(names[mode]);
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *u = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4), .align_mul = 4);

      b.fp_math_ctrl = ctrls[mode];
      nir_def *shifted_lo = nir_ffma(&b, u, scale, nir_imm_float(&b, -0.5f));
      nir_def *fl = nir_ffloor(&b, shifted_lo);
      nir_def *frac = nir_fadd(&b, shifted_lo, nir_fneg(&b, fl));
      nir_def *shifted_hi = nir_ffma(&b, u, scale, nir_imm_float(&b, 0.5f));
      nir_def *snapped = nir_fadd(&b, nir_fneg(&b, frac), shifted_hi);
      b.fp_math_ctrl = nir_fp_fast_math;

      /* Keep frac live too (mirrors bilinear PCF gather weight usage). */
      nir_store_global(&b, nir_vec2(&b, snapped, frac), out, .align_mul = 8);
      nir_validate_shader(b.shader, "ffma cancel setup");

      bool changed = agx_nir_fuse_algebraic_late(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "ffma cancel lowered");

      if (mode == 0) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 1u);
      } else {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ffma), 2u);
      }
      ralloc_free(b.shader);
   }
}
