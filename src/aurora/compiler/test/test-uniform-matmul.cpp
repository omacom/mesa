/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
#include "agx_compiler.h"
}

static nir_def *
load_u32_f(nir_builder *b, unsigned offset)
{
   return nir_load_ubo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 4, .range_base = 0, .range = 1024);
}

static void
mat4_mul_vec4(nir_builder *b, unsigned ubo_base, nir_def *in[4],
              nir_def *out[4])
{
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *acc = nir_fmul(b, load_u32_f(b, ubo_base + (r * 4 + 0) * 4), in[0]);
      for (unsigned c = 1; c < 4; ++c) {
         acc = nir_ffma(b, load_u32_f(b, ubo_base + (r * 4 + c) * 4), in[c], acc);
      }
      out[r] = acc;
   }
}

static unsigned
count_main_float_alu(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_fadd || alu->op == nir_op_fmul ||
             alu->op == nir_op_ffma || alu->op == nir_op_fneg)
            n++;
      }
   }
   return n;
}

TEST(UniformMatmul, CollapsesChainedMat4AndHoistsToPreamble)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "chained-mat4");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *v0[4] = {
      nir_channel(&b, pos, 0),
      nir_channel(&b, pos, 1),
      nir_channel(&b, pos, 2),
      nir_imm_float(&b, 1.0f),
   };
   nir_def *v1[4], *v2[4], *v3[4];
   mat4_mul_vec4(&b, 0, v0, v1);
   mat4_mul_vec4(&b, 64, v1, v2);
   mat4_mul_vec4(&b, 128, v2, v3);

   for (unsigned i = 0; i < 4; ++i)
      nir_store_uvs_agx(&b, v3[i], nir_imm_intN_t(&b, i, 16));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   nir_validate_shader(b.shader, "after agx_nir_opt_uniform_matmul");
   nir_opt_dce(b.shader);

   unsigned preamble_sizes[3] = {0, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, preamble_sizes, false, false, NULL));
   nir_validate_shader(b.shader, "after agx_nir_opt_preamble");
   nir_opt_dce(b.shader);

   /* 3x4x4 chained multiply (48 per-vertex ops) collapses to 4x3 = 12 ops
    * over the 3-component divergent basis (x, y, z) plus preamble-hoisted
    * combined matrix + bias. */
   EXPECT_LE(count_main_float_alu(b.shader), 12u);
   EXPECT_GT(preamble_sizes[0], 0u);
   ralloc_free(b.shader);
}

TEST(UniformMatmul, RespectsExactFpMathCtrl)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "exact-mat4");
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *v0[4] = {
      nir_channel(&b, pos, 0),
      nir_channel(&b, pos, 1),
      nir_channel(&b, pos, 2),
      nir_imm_float(&b, 1.0f),
   };
   nir_def *v1[4], *v2[4];
   mat4_mul_vec4(&b, 0, v0, v1);
   mat4_mul_vec4(&b, 64, v1, v2);
   for (unsigned i = 0; i < 4; ++i)
      nir_store_uvs_agx(&b, v2[i], nir_imm_intN_t(&b, i, 16));

   EXPECT_FALSE(agx_nir_opt_uniform_matmul(b.shader, false));
   ralloc_free(b.shader);
}

TEST(UniformMatmul, SkipsScalarSingleBasisChains)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "scalar-chain");
   nir_def *t = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *acc = t;
   for (unsigned k = 0; k < 8; ++k)
      acc = nir_ffma(&b, acc, load_u32_f(&b, k * 4), t);
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

   EXPECT_FALSE(agx_nir_opt_uniform_matmul(b.shader, true));
   ralloc_free(b.shader);
}

TEST(UniformMatmul, SkipsBasisExceedingFour)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "five-basis");
   nir_def *a = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *e = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1);
   nir_def *v[5] = {
      nir_channel(&b, a, 0), nir_channel(&b, a, 1),
      nir_channel(&b, a, 2), nir_channel(&b, a, 3), e,
   };
   nir_def *s = nir_fmul(&b, v[0], load_u32_f(&b, 0));
   for (unsigned i = 1; i < 5; ++i)
      s = nir_ffma(&b, v[i], load_u32_f(&b, i * 4), s);
   nir_def *s2 = nir_ffma(&b, s, load_u32_f(&b, 20), load_u32_f(&b, 24));
   nir_def *s3 = nir_ffma(&b, s2, load_u32_f(&b, 28), load_u32_f(&b, 32));
   nir_store_uvs_agx(&b, s3, nir_imm_intN_t(&b, 0, 16));

   EXPECT_FALSE(agx_nir_opt_uniform_matmul(b.shader, false));
   ralloc_free(b.shader);
}

TEST(UniformMatmul, CrossComponentSharedUexprDominates)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "cross-comp-dom");
   nir_def *p0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *p1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 1);

   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);

   /* Component A starts earlier, but its final sink is emitted AFTER Component B. */
   nir_def *a0 = nir_ffma(&b, nir_channel(&b, p0, 0), u0,
                          nir_fmul(&b, nir_channel(&b, p0, 1), u1));
   nir_def *a1 = nir_ffma(&b, a0, u2, nir_fmul(&b, nir_channel(&b, p0, 0), u3));

   /* Component B shares the exact same (u0*u2 + u3) uniform coefficient and
    * finishes earlier in program order than Component A's sink. */
   nir_def *b0 = nir_ffma(&b, nir_channel(&b, p1, 0), u0,
                          nir_fmul(&b, nir_channel(&b, p1, 1), u1));
   nir_def *b1 = nir_ffma(&b, b0, u2, nir_fmul(&b, nir_channel(&b, p1, 0), u3));
   nir_def *b2 = nir_ffma(&b, b1, u0, nir_fmul(&b, nir_channel(&b, p1, 1), u2));
   nir_def *b3 = nir_ffma(&b, b2, u1, nir_fmul(&b, nir_channel(&b, p1, 0), u0));
   nir_store_uvs_agx(&b, b3, nir_imm_intN_t(&b, 0, 16));

   nir_def *a2 = nir_ffma(&b, a1, u0, nir_fmul(&b, nir_channel(&b, p0, 1), u2));
   nir_def *a3 = nir_ffma(&b, a2, u1, nir_fmul(&b, nir_channel(&b, p0, 0), u0));
   nir_store_uvs_agx(&b, a3, nir_imm_intN_t(&b, 1, 16));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   /* nir_validate_shader verifies strict SSA dominance of all shared uexprs. */
   nir_validate_shader(b.shader, "cross-component dominance");
   ralloc_free(b.shader);
}

TEST(UniformMatmul, CollapsesFourChainedMat4)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "chained-4x-mat4");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_def *pos = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *v0[4] = {
      nir_channel(&b, pos, 0),
      nir_channel(&b, pos, 1),
      nir_channel(&b, pos, 2),
      nir_imm_float(&b, 1.0f),
   };
   nir_def *v1[4], *v2[4], *v3[4], *v4[4];
   mat4_mul_vec4(&b, 0, v0, v1);
   mat4_mul_vec4(&b, 64, v1, v2);
   mat4_mul_vec4(&b, 128, v2, v3);
   mat4_mul_vec4(&b, 192, v3, v4);

   for (unsigned i = 0; i < 4; ++i)
      nir_store_uvs_agx(&b, v4[i], nir_imm_intN_t(&b, i, 16));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   nir_validate_shader(b.shader, "after 4x mat4 uniform_matmul");
   nir_opt_dce(b.shader);

   unsigned preamble_sizes[3] = {0, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, preamble_sizes, false, false, NULL));
   nir_validate_shader(b.shader, "after 4x mat4 preamble");
   nir_opt_dce(b.shader);

   EXPECT_LE(count_main_float_alu(b.shader), 12u);
   EXPECT_GT(preamble_sizes[0], 0u);
   ralloc_free(b.shader);
}

TEST(UniformMatmul, SharedIntermediateUexprDominatesAcrossComponents)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "shared-intermediate-dom");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_def *p0 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *p1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 1);
   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);
   nir_def *u4 = load_u32_f(&b, 16);

   /* Component A starts first, finishes last; uses shared intermediate (u0*u2 + u3)
    * scaled by u4. */
   nir_def *a0 = nir_ffma(&b, nir_channel(&b, p0, 0), u0,
                          nir_fmul(&b, nir_channel(&b, p0, 1), u1));
   nir_def *a1 = nir_ffma(&b, a0, u2, nir_fmul(&b, nir_channel(&b, p0, 0), u3));

   /* Component B starts later, finishes earlier; shares the exact intermediate
    * node (u0*u2 + u3) inside a different outer uniform scale (u1). */
   nir_def *b0 = nir_ffma(&b, nir_channel(&b, p1, 0), u0,
                          nir_fmul(&b, nir_channel(&b, p1, 1), u1));
   nir_def *b1 = nir_ffma(&b, b0, u2, nir_fmul(&b, nir_channel(&b, p1, 0), u3));
   nir_def *b2 = nir_ffma(&b, b1, u1, nir_fmul(&b, nir_channel(&b, p1, 1), u4));
   nir_def *b3 = nir_ffma(&b, b2, u0, nir_fmul(&b, nir_channel(&b, p1, 0), u2));
   nir_store_uvs_agx(&b, b3, nir_imm_intN_t(&b, 0, 16));

   nir_def *a2 = nir_ffma(&b, a1, u4, nir_fmul(&b, nir_channel(&b, p0, 1), u2));
   nir_def *a3 = nir_ffma(&b, a2, u1, nir_fmul(&b, nir_channel(&b, p0, 0), u0));
   nir_store_uvs_agx(&b, a3, nir_imm_intN_t(&b, 1, 16));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   nir_validate_shader(b.shader, "shared intermediate uexpr dominance");
   ralloc_free(b.shader);
}

TEST(UniformMatmul, PrivateMultiuseLeafPreservedAcrossChainedMat4)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options,
                                                  "private-leaf-mat4");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_def *local = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0), .base = 0);
   nir_def *chunk = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0), .base = 1);
   nir_def *scale = load_u32_f(&b, 256);

   /* Each axis sums two single-use divergent scalars (local*scale + chunk*16 + off).
    * Keeping pos[0..2] as opaque basis leaves prevents 6-basis expansion and lets
    * M2 * M1 * pos collapse cleanly to 12 matrix FMAs plus the 6 leaf ops. */
   nir_def *v0[4];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *off = load_u32_f(&b, 260 + 4 * i);
      nir_def *li = nir_f2f32(&b, nir_channel(&b, local, i));
      nir_def *ci = nir_f2f32(&b, nir_channel(&b, chunk, i));
      /* Make scalar single-use values matching scalarized vertex unpack. */
      nir_def *ls = nir_u2f32(&b, nir_f2u32(&b, li));
      nir_def *cs = nir_u2f32(&b, nir_f2u32(&b, ci));
      v0[i] = nir_ffma(&b, cs, nir_imm_float(&b, 16.0f),
                       nir_ffma(&b, ls, scale, off));
   }
   v0[3] = nir_imm_float(&b, 1.0f);

   nir_def *v1[4], *v2[4];
   mat4_mul_vec4(&b, 0, v0, v1);
   mat4_mul_vec4(&b, 64, v1, v2);
   for (unsigned i = 0; i < 4; ++i)
      nir_store_uvs_agx(&b, v2[i], nir_imm_intN_t(&b, i, 16));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   nir_validate_shader(b.shader, "after private-leaf mat4");
   nir_opt_dce(b.shader);

   unsigned preamble_sizes[3] = {0, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, preamble_sizes, false, false, NULL));
   nir_validate_shader(b.shader, "after private-leaf preamble");
   nir_opt_dce(b.shader);

   /* 6 ops for pos[0..2] + <= 12 ops for collapsed (M2 * M1) * pos. */
   EXPECT_LE(count_main_float_alu(b.shader), 18u);
   ralloc_free(b.shader);
}

static void
build_fanout_shader(nir_builder *b, unsigned nr_sinks)
{
   nir_def *lid = nir_load_local_invocation_id(b);
   nir_def *x = nir_u2f32(b, nir_channel(b, lid, 0));
   nir_def *y = nir_u2f32(b, nir_channel(b, lid, 1));
   nir_def *z = nir_u2f32(b, nir_channel(b, lid, 2));

   /* Give x and y a non-affine second use so `base` is not treated as an
    * opaque private multi-use leaf and stays connected to all sinks. */
   nir_store_global(b, nir_fmax(b, x, y), nir_imm_int64(b, 0x2000));

   /* One connected component with nr_sinks sinks over 3 basis scalars (x,y,z):
    * old_ops = 2 + nr_sinks * 4, new_ops = nr_sinks * 3 (saved = 2 + nr_sinks),
    * synthesizing 4 * nr_sinks distinct preamble uniform outputs. */
   nir_def *base = nir_ffma(b, y, load_u32_f(b, 4),
                            nir_fmul(b, x, load_u32_f(b, 0)));
   nir_def *sum = nir_imm_float(b, 0.0f);
   for (unsigned i = 0; i < nr_sinks; ++i) {
      unsigned off = 64 + i * 32;
      nir_def *p = nir_ffma(b, base, load_u32_f(b, off),
                            nir_fmul(b, z, load_u32_f(b, off + 4)));
      nir_def *q = nir_ffma(b, p, load_u32_f(b, off + 8),
                            load_u32_f(b, off + 12));
      nir_def *r = nir_ffma(b, q, load_u32_f(b, off + 16),
                            load_u32_f(b, off + 20));
      sum = nir_fmax(b, sum, r);
   }
   nir_store_global(b, sum, nir_imm_int64(b, 0x1000));
}

TEST(UniformMatmul, SkipsHighFanoutLowRoiUniformExpansion)
{
   /* Positive control at the threshold: 6 sinks -> saved = 8 (>= 4),
    * new_uexpr_outputs = 24 (not > 24), so the component is accepted. */
   nir_builder b_ok = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "fanout-at-cap");
   build_fanout_shader(&b_ok, 6);
   EXPECT_TRUE(agx_nir_opt_uniform_matmul(b_ok.shader, false));
   nir_validate_shader(b_ok.shader, "fanout-at-cap");
   ralloc_free(b_ok.shader);

   /* Above threshold: 10 sinks -> saved = 12 (>= 4), dag_uexpr_ops <= 512,
    * new_uexpr_outputs = 40 (> 24 and > 2 * 12 = 24), rejected by the cap. */
   nir_builder b_skip = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                       &agx_nir_options,
                                                       "fanout-over-cap");
   build_fanout_shader(&b_skip, 10);
   EXPECT_FALSE(agx_nir_opt_uniform_matmul(b_skip.shader, false));
   ralloc_free(b_skip.shader);
}

TEST(UniformMatmul, ResetsConstantUexprCacheAcrossSiblingBlocks)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "sibling-const-uexpr");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, lid, 2), 0);

   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);

   auto emit_branch = [&](uint64_t addr_pos, uint64_t addr_neg,
                          nir_def **out_pos, nir_def **out_neg) {
      /* Winning 2-basis affine chain (10 ops -> 4 ops across two sinks) whose
       * biases emit both UEXPR_ONE (1.0f) and UEXPR_NEG_ONE (-1.0f) in Pass 4. */
      nir_def *t0 = nir_ffma(&b, x, u0, nir_fmul(&b, y, u1));
      nir_def *t1 = nir_ffma(&b, t0, u2, nir_fmul(&b, x, u3));
      nir_def *t2 = nir_ffma(&b, t1, u0, nir_fmul(&b, y, u2));
      nir_def *t3 = nir_ffma(&b, t2, u1, nir_fmul(&b, x, u3));
      nir_def *r_pos = nir_fadd(&b, t3, nir_imm_float(&b, 1.0f));
      nir_def *r_neg = nir_fadd(&b, t3, nir_imm_float(&b, -1.0f));
      nir_store_global(&b, r_pos, nir_imm_int64(&b, addr_pos));
      nir_store_global(&b, r_neg, nir_imm_int64(&b, addr_neg));
      *out_pos = r_pos;
      *out_neg = r_neg;
   };

   nir_def *then_pos = NULL, *then_neg = NULL;
   nir_def *else_pos = NULL, *else_neg = NULL;

   nir_push_if(&b, cond);
   emit_branch(0x1000, 0x1010, &then_pos, &then_neg);
   nir_push_else(&b, NULL);
   emit_branch(0x2000, 0x2010, &else_pos, &else_neg);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   EXPECT_TRUE(nir_def_is_unused(then_pos));
   EXPECT_TRUE(nir_def_is_unused(then_neg));
   EXPECT_TRUE(nir_def_is_unused(else_pos));
   EXPECT_TRUE(nir_def_is_unused(else_neg));
   nir_validate_shader(b.shader, "sibling blocks constant uexpr dominance");
   ralloc_free(b.shader);
}

TEST(UniformMatmul, SkipsBlockWithFewerThanSixCandidateOps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "sub-threshold-block");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);

   /* Exactly 5 candidate fast-math scalar FP32 ops: cannot reach nr_nodes >= 6. */
   nir_def *t0 = nir_fmul(&b, x, u0);
   nir_def *t1 = nir_ffma(&b, y, u1, t0);
   nir_def *t2 = nir_ffma(&b, t1, u2, u3);
   nir_def *t3 = nir_fadd(&b, t2, u0);
   nir_def *t4 = nir_fneg(&b, t3);
   nir_store_global(&b, t4, nir_imm_int64(&b, 0x1000));

   nir_metadata_require(b.impl, nir_metadata_block_index | nir_metadata_dominance);
   nir_metadata before = b.impl->valid_metadata;
   EXPECT_FALSE(agx_nir_opt_uniform_matmul(b.shader, false));
   EXPECT_EQ(b.impl->valid_metadata, before);
   nir_validate_shader(b.shader, "sub-threshold block");
   ralloc_free(b.shader);
}

TEST(UniformMatmul, MultiComponentRewriteAndUexprPoolGrowth)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "multi-comp-pool-growth");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));

   /* Emit 24 independent winning 2-basis components in one block, each using
    * distinct UBO coefficients so nr_uexpr exceeds the 256-entry stack pool
    * (triggering heap growth of pool, seen_gen, and seen_out_gen) and
    * exercising generation-stamped DAG counting across many components. */
   constexpr unsigned nr_comps = 24;
   nir_def *sinks[nr_comps];
   for (unsigned c = 0; c < nr_comps; ++c) {
      unsigned base = (c * 16) & 511u;
      nir_def *u0 = load_u32_f(&b, base + 0);
      nir_def *u1 = load_u32_f(&b, base + 4);
      nir_def *u2 = load_u32_f(&b, base + 8);
      nir_def *u3 = load_u32_f(&b, base + 12);

      nir_def *t0 = nir_fmul(&b, x, u0);
      nir_def *t1 = nir_ffma(&b, y, u1, t0);
      nir_def *t2 = nir_ffma(&b, t1, u2, u3);
      nir_def *t3 = nir_ffma(&b, t2, u0, u1);
      nir_def *t4 = nir_ffma(&b, t3, u2, u3);
      nir_def *t5 = nir_ffma(&b, t4, u1, u0);
      nir_def *t6 = nir_ffma(&b, t5, u3, u2);
      nir_def *t7 = nir_ffma(&b, t6, u0, u2);
      sinks[c] = t7;
      nir_store_global(&b, t7, nir_imm_int64(&b, 0x1000 + c * 16));
   }

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   for (unsigned c = 0; c < nr_comps; ++c)
      EXPECT_TRUE(nir_def_is_unused(sinks[c])) << "comp=" << c;
   nir_validate_shader(b.shader, "multi-component pool growth");
   nir_opt_dce(b.shader);

   /* Each of the 24 components collapses from 8 divergent ops (192 total) to 2
    * divergent ops over (x, y) plus hoisted uniform coefficients. */
   unsigned preamble_sizes[3] = {0, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, preamble_sizes, false, false, NULL));
   nir_opt_dce(b.shader);
   EXPECT_LE(count_main_float_alu(b.shader), nr_comps * 2u);
   ralloc_free(b.shader);
}

TEST(UniformMatmul, LargeBlockManyDisjointChainsLinearScan)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "large-disjoint-chains");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);
   nir_def *ptr = nir_imm_int64(&b, 0x1000);

   /* 1000 disjoint short 2-op FP32 chains (2000+ matched nodes, ssa_alloc >
    * 2048, nr_nodes > 256) that do not save enough ops to rewrite, followed by
    * one winning 2-basis component that MUST still be rewritten cleanly. */
   nir_def *acc_out = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 1000; ++i) {
      nir_def *seed = nir_fmax(&b, x, nir_imm_float(&b, (float)i));
      nir_def *c0 = nir_fmul(&b, seed, u0);
      nir_def *c1 = nir_ffma(&b, c0, u1, u2);
      acc_out = nir_fmax(&b, acc_out, c1);
   }

   nir_def *w0 = nir_fmul(&b, x, u0);
   nir_def *w1 = nir_ffma(&b, y, u1, w0);
   nir_def *w2 = nir_ffma(&b, w1, u2, u3);
   nir_def *w3 = nir_ffma(&b, w2, u0, u1);
   nir_def *w4 = nir_ffma(&b, w3, u2, u3);
   nir_def *w5 = nir_ffma(&b, w4, u1, u0);
   nir_def *w6 = nir_ffma(&b, w5, u3, u2);
   nir_def *w7 = nir_ffma(&b, w6, u0, u2);

   nir_store_global(&b, nir_fmax(&b, acc_out, w7), ptr);

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   EXPECT_TRUE(nir_def_is_unused(w7));
   nir_validate_shader(b.shader, "large block 2000+ disjoint chains");
   ralloc_free(b.shader);
}

TEST(UniformMatmul, ShortBlockPopulatesPreambleCacheIdenticallyToUpstream)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "short-block-pm-cache");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, lid, 0), 0);
   nir_def *u0 = load_u32_f(&b, 0);
   nir_def *u1 = load_u32_f(&b, 4);
   nir_def *u2 = load_u32_f(&b, 8);
   nir_def *u3 = load_u32_f(&b, 12);
   nir_def *ptr = nir_imm_int64(&b, 0x1000);

   /* Build a 13-deep uniform iadd chain ending in i2f32. At depth 16 from the
    * 1-op then-block's fmul, is_preamble_movable hits its depth limit and
    * caches this value as non-movable (matching upstream block-order traversal). */
   nir_def *ival = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 16), .align_mul = 4,
                                .range_base = 16, .range = 4);
   for (unsigned i = 0; i < 13; ++i)
      ival = nir_iadd_imm(&b, ival, 1);
   nir_def *chain_f = nir_i2f32(&b, ival);

   nir_push_if(&b, cond);
   {
      nir_def *t = nir_fmul(&b, x, chain_f);
      nir_store_global(&b, t, ptr);
   }
   nir_pop_if(&b, NULL);

   /* Merge block with >= 6 candidate ops using chain_f and a 2-basis affine
    * chain over (x, y). Because the preceding 1-op then-block ran Pass 1,
    * chain_f stays cached as non-movable (matching upstream bit-for-bit). */
   nir_def *m0 = nir_fmul(&b, x, chain_f);
   nir_def *w0 = nir_fmul(&b, x, u0);
   nir_def *w1 = nir_ffma(&b, y, u1, w0);
   nir_def *w2 = nir_ffma(&b, w1, u2, u3);
   nir_def *w3 = nir_ffma(&b, w2, u0, u1);
   nir_def *w4 = nir_ffma(&b, w3, u2, u3);
   nir_def *w5 = nir_ffma(&b, w4, u1, u0);
   nir_def *w6 = nir_ffma(&b, w5, u3, u2);
   nir_def *w7 = nir_ffma(&b, w6, u0, m0);

   nir_store_global(&b, w7, nir_imm_int64(&b, 0x2000));

   ASSERT_TRUE(agx_nir_opt_uniform_matmul(b.shader, false));
   /* m0 = fmul(x, chain_f) must remain a live non-hoisted fmul. */
   EXPECT_FALSE(nir_def_is_unused(m0));
   nir_validate_shader(b.shader, "short block pm_state cache parity");
   ralloc_free(b.shader);
}
