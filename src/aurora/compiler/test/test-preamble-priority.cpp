/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

/* Uniform slots go to what every fragment runs before what an if may skip. */
static nir_def *
ubo_load(nir_builder *b, unsigned comps, unsigned offset)
{
   return nir_load_ubo(b, comps, 32, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 4, .range = 1 << 16);
}

static void
consume(nir_builder *b, nir_def *v)
{
   nir_store_global(b, v, nir_imm_int64(b, 0x1000));
}

static unsigned
main_loads(nir_shader *s, unsigned comps)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         n += intr->intrinsic == nir_intrinsic_load_ubo &&
              intr->def.num_components == comps;
      }
   }
   return n;
}

class PreamblePriority : public testing::Test {
 protected:
   PreamblePriority()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~PreamblePriority()
   {
      glsl_type_singleton_decref();
   }
};

static nir_shader *
cold_branch_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "cold");
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   /* Scalars alone overflow the 480 halves, and cost less per half. */
   for (unsigned i = 0; i < 300; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));
   nir_pop_if(&b, NULL);
   for (unsigned i = 0; i < 8; ++i)
      consume(&b, ubo_load(&b, 4, 16 * (i + 1)));
   return b.shader;
}

/* agx_optimize_nir's nir_opt_peephole_select after the constant program. */
static const nir_opt_peephole_select_options flatten = {
   .limit = 64,
   .expensive_alu_ok = true,
};

TEST_F(PreamblePriority, EveryFragmentBeatsAColdBranch)
{
   for (bool agx3c : {false, true}) {
      SCOPED_TRACE(agx3c ? "AGX3C" : "AGX3B");
      nir_shader *s = cold_branch_shader();
      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, agx3c, &flatten));
      EXPECT_EQ(main_loads(s, 4), 0u);
      EXPECT_GT(main_loads(s, 1), 0u);
      ralloc_free(s);
   }
}

/* Older AGX2 encoding keeps the plain unweighted order. */
TEST_F(PreamblePriority, UnweightedOnAGX2)
{
   nir_shader *s = cold_branch_shader();
   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, false, false, &flatten));
   EXPECT_GT(main_loads(s, 4), 0u);
   ralloc_free(s);
}

/* An if whose arms become selects once their loads move runs for every
 * fragment, so its loads keep their full value. */
static nir_shader *
select_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "select");
   nir_def *zero = nir_imm_int(&b, 0), *loads[100];
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   for (unsigned i = 0; i < 100; ++i)
      loads[i] = ubo_load(&b, 1, 4096 + 4 * i);
   nir_pop_if(&b, NULL);
   for (unsigned i = 0; i < 100; ++i)
      loads[i] = nir_if_phi(&b, loads[i], zero);
   for (unsigned i = 0; i < 100; ++i)
      consume(&b, loads[i]);
   /* With the scalars, overflows the 480 halves. */
   for (unsigned i = 0; i < 40; ++i)
      consume(&b, ubo_load(&b, 4, 16 * (i + 1)));
   return b.shader;
}

TEST_F(PreamblePriority, AnIfThatBecomesSelectsIsNotCold)
{
   nir_shader *s = select_shader();
   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(s, 1), 0u);
   EXPECT_GT(main_loads(s, 4), 0u);
   ralloc_free(s);

   /* Without the select pass the if stays, and its loads give way. */
   s = select_shader();
   unsigned sizes_branch[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(s, sizes_branch, true, false, NULL));
   EXPECT_GT(main_loads(s, 1), 0u);
   ralloc_free(s);
}

TEST_F(PreamblePriority, FreeSlotsStillTakeDeepCode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "deep");
   nir_def *c = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);
   nir_push_if(&b, c);
   nir_push_if(&b, c);
   nir_push_if(&b, c);
   /* The store needs a move out of the uniform, the weight must not hide it. */
   consume(&b, ubo_load(&b, 4, 16));
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, FreeSlotsStillTakeAUniformSelect)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "phi");
   nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
   nir_def *x = ubo_load(&b, 4, 16);
   nir_push_else(&b, NULL);
   nir_def *y = ubo_load(&b, 4, 32);
   nir_pop_if(&b, NULL);
   consume(&b, nir_if_phi(&b, x, y));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   ralloc_free(b.shader);
}

/* Uniform loads executed or used inside a loop outbid top-level scalar loads
 * when the uniform file overflows on AGX3B. */
TEST_F(PreamblePriority, LoopBeatsTopLevelOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "loop");
   for (unsigned i = 0; i < 280; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   /* Pre-loop vec4 load used inside the loop. */
   nir_def *pre_vec = ubo_load(&b, 4, 16);

   nir_push_loop(&b);
   consume(&b, pre_vec);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 32 + 16 * i),
                                .access = ACCESS_CAN_SPECULATE,
                                .align_mul = 4, .range = 1 << 16);
      consume(&b, v);
   }
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   ralloc_free(b.shader);
}

/* On AGX3B fragment shaders, agx_opt_promote_constants stops at
 * AGX3_FRAGMENT_UNIFORM_END (252), so the preamble can expand past 480 halves
 * while reserving the trailing 12 halves (500..512) for the Borealis fragment
 * epilog's eMRT spill heap pointer (4 halves) and relocated blend constants
 * (8 halves). */
TEST_F(PreamblePriority, FragmentReservesEpilogTailOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "frag500");
   for (unsigned i = 0; i < 252; ++i)
      consume(&b, ubo_load(&b, 1, 4 * i));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   EXPECT_GT(sizes[0], 480u);
   EXPECT_LE(sizes[0], AGX3B_FRAGMENT_PREAMBLE_LIMIT);
   EXPECT_LE(ALIGN_POT(sizes[0], 4u), AGX3B_FRAGMENT_PREAMBLE_LIMIT);
   ralloc_free(b.shader);
}

/* Relocating a high preamble handle or flag must never grow an AGX3B fragment
 * shader's allocated uniform size past AGX3B_FRAGMENT_PREAMBLE_LIMIT (500)
 * through alignment padding. */
TEST_F(PreamblePriority, FragmentHandleRelocationRespectsEpilogTailOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "reloc500");
   nir_function *pre = nir_function_create(b.shader, "preamble");
   nir_function_impl *pre_impl = nir_function_impl_create(pre);
   b.impl->preamble = pre;

   /* Layout inside [8, 500):
    * - 8..12:   4-half 64-bit export (align 4)
    * - 12..496: 242 2-half 32-bit exports (484 halves, even count)
    * - 496..498: 2-half 32-bit flag export (above 256 -> triggers relocation)
    * - 498..500: 2-half 32-bit export
    * Moving the 2-half flag to 8 puts the 4-aligned 64-bit export at 12 (2
    * halves of padding), growing the layout to 502 > 500. */
   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_store_preamble(&pb, nir_imm_int64(&pb, 1), .base = 8,
                      .preamble_class = nir_preamble_class_general);
   for (int base = 12; base < 496; base += 2) {
      nir_store_preamble(&pb, nir_imm_int(&pb, base), .base = base,
                         .preamble_class = nir_preamble_class_general);
   }
   nir_store_preamble(&pb, nir_imm_int(&pb, 1), .base = 496,
                      .preamble_class = nir_preamble_class_general);
   nir_store_preamble(&pb, nir_imm_int(&pb, 2), .base = 498,
                      .preamble_class = nir_preamble_class_general);

   /* Consume the exports in main, using base 496 as a branch condition so
    * branch_flags relocation wants to move it low. */
   nir_def *u64 = nir_load_preamble(&b, 1, 64, .base = 8,
                                    .preamble_class = nir_preamble_class_general);
   nir_def *flag_word =
      nir_load_preamble(&b, 1, 32, .base = 496,
                        .preamble_class = nir_preamble_class_general);
   nir_def *tail = nir_load_preamble(&b, 1, 32, .base = 498,
                                     .preamble_class = nir_preamble_class_general);
   nir_push_if(&b, nir_ine_imm(&b, flag_word, 0));
   consume(&b, nir_u2u32(&b, u64));
   nir_push_else(&b, NULL);
   consume(&b, tail);
   nir_pop_if(&b, NULL);

   /* With the 500-half fragment limit, relocation must refuse rather than
    * growing allocated to 502. */
   unsigned allocated = 500;
   EXPECT_FALSE(agx_nir_place_preamble_handles_low(
      b.shader, 8, allocated, &allocated, AGX3B_FRAGMENT_PREAMBLE_LIMIT, false,
      false, true, true, false));
   EXPECT_EQ(allocated, 500u);

   /* With a 512-half limit (non-fragment), the exact same layout relocates and
    * grows to 502, proving the test exercises the growth path. */
   EXPECT_TRUE(agx_nir_place_preamble_handles_low(
      b.shader, 8, allocated, &allocated, 512u, false, false, true, true,
      false));
   EXPECT_EQ(allocated, 502u);

   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, FragmentRespectsMaxGeneralUniformCapOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "frag480");
   for (unsigned i = 0; i < 252; ++i)
      consume(&b, ubo_load(&b, 1, 4 * i));

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(
      agx_nir_opt_preamble_capped(b.shader, sizes, true, false, false, false,
                                  480u, &flatten));
   EXPECT_GT(sizes[0], 0u);
   EXPECT_LE(sizes[0], 480u);
   ralloc_free(b.shader);
}

TEST_F(PreamblePriority, SaturatedAGX3BPreambleReservesForHotLoopConstants)
{
   /* Saturated AGX3B fragment shader with 12 distinct hot loop float constants
    * reserves 24 halves below the 500-half fragment promotion ceiling (<= 476). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "frag_res");
      nir_def *acc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      for (unsigned i = 0; i < 252; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.375f + 0.125f * i),
                        nir_imm_float(&b, 0.25f));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      consume(&b, acc);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_GT(sizes[0], 400u);
      EXPECT_LE(sizes[0], 476u);
      ralloc_free(b.shader);
   }

   /* Saturated AGX3B compute shader with 12 distinct hot loop float constants
    * reserves 24 halves below 512 (<= 488). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "cs_res");
      nir_def *acc = nir_u2f32(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      for (unsigned i = 0; i < 252; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4 * i));

      nir_push_loop(&b);
      for (unsigned i = 0; i < 12; ++i)
         acc = nir_fadd(&b, acc, nir_imm_float(&b, 2.375f + 0.125f * i));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000), .write_mask = 1);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_GT(sizes[0], 400u);
      EXPECT_LE(sizes[0], 488u);
      ralloc_free(b.shader);
   }
}

static unsigned
main_const_agx_loads(nir_shader *s, unsigned comps)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         n += intr->intrinsic == nir_intrinsic_load_constant_agx &&
              intr->def.num_components == comps;
      }
   }
   return n;
}

static unsigned
main_alu_op_count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

/* Under a saturated AGX3B preamble, multi-use cross-block load_constant_agx
 * vectors must outbid single-use 1-cycle uniform ALU (fmul/fadd/bcsel/fneg)
 * even when the cheap ALU sits inside a loop. */
TEST_F(PreamblePriority, SaturatedPreambleFavorsCrossBlockUboOverSingleUseUniformAlu)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "sat_alu");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u0 = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *u1 = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *div = nir_u2f32(&b, gid);

   /* 8 vec4 load_constant_agx (64 halves) used across >= 4 distinct blocks. */
   nir_def *vecs[8];
   for (unsigned i = 0; i < 8; ++i) {
      vecs[i] = nir_load_constant_agx(
         &b, 4, 32, base, nir_imm_int(&b, i * 4),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }

   for (unsigned blk = 0; blk < 5; ++blk) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << blk), 0));
      nir_def *acc = div;
      for (unsigned i = 0; i < 8; ++i)
         acc = nir_fadd(&b, acc, nir_channel(&b, vecs[i], blk & 3));
      consume(&b, acc);
      nir_pop_if(&b, NULL);
   }

   /* 260 single-use uniform fmuls inside a loop (520 halves > 504 limit). */
   nir_push_loop(&b);
   nir_def *loop_acc = div;
   for (unsigned i = 0; i < 260; ++i) {
      nir_def *m = nir_fmul(&b, u0, nir_imm_float(&b, (float)(i + 1) * 0.25f));
      loop_acc = nir_fadd(&b, loop_acc, m);
   }
   /* Also mix in single-use uniform fadd so both opcodes are exercised. */
   nir_def *fa = nir_fadd(&b, u0, u1);
   loop_acc = nir_fadd(&b, loop_acc, fa);
   consume(&b, loop_acc);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);

   unsigned sizes[] = {16, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_const_agx_loads(b.shader, 4), 0u);
   EXPECT_GT(main_alu_op_count(b.shader, nir_op_fmul), 0u);
   ralloc_free(b.shader);
}

/* A single top-level compute bounds guard (`if (gid < dims)`) wrapping > 80%
 * of main's blocks must not incur the /8 cold-branch penalty: its loads keep
 * full weight against entry-block loads while speculative inner branches still
 * lose priority. */
TEST_F(PreamblePriority, TopLevelComputeGuardNotPenalizedOnAGX3B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "compute_guard");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *dims = ubo_load(&b, 1, 0);

   /* 240 single-use scalar loads in the entry block (480 halves). If the top-
    * level compute guard were penalized /8, these entry-block loads would
    * outbid the guard body's multi-use cross-block vec4 loads. */
   for (unsigned i = 0; i < 240; ++i)
      consume(&b, ubo_load(&b, 1, 4096 + 4 * i));

   /* Single top-level bounds guard wrapping > 80% of main's blocks (5 inner
    * branches = 15 blocks inside then_list vs 3 outside -> 88.9% wrapped). */
   nir_push_if(&b, nir_ult(&b, gid, dims));
   nir_def *hot_vecs[4];
   for (unsigned i = 0; i < 4; ++i) {
      hot_vecs[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 16 * (i + 1)),
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 4, .range = 1 << 16);
   }

   for (unsigned k = 0; k < 5; ++k) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, gid, 1u << k), 0));
      for (unsigned i = 0; i < 4; ++i)
         consume(&b, nir_channel(&b, hot_vecs[i], k & 3));
      if (k == 0) {
         /* Speculative inner branch scalars must still be penalized /8. */
         for (unsigned j = 0; j < 60; ++j) {
            nir_def *s = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 8192 + 4 * j),
                                      .access = ACCESS_CAN_SPECULATE,
                                      .align_mul = 4, .range = 1 << 16);
            consume(&b, s);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   unsigned sizes[] = {0, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
   EXPECT_EQ(main_loads(b.shader, 4), 0u);
   EXPECT_GT(main_loads(b.shader, 1), 0u);
   ralloc_free(b.shader);
}

/* Verify the clone-skipping fast-path in surviving_branches() preserves exact
 * branch survival semantics for:
 *  1. Divergent-ALU-limit cold branches (exceeding flatten.limit),
 *  2. Nested collapsible ifs (nir_opt_collapse_if collapses outer into inner
 *     so the collapsible pair keeps /8 weight and beats a non-collapsible
 *     2-level nested branch at /64 weight). */
TEST_F(PreamblePriority, SurvivingBranchFastPathMatchesExactFlattenSemantics)
{
   /* 1. Single-block if with > flatten.limit (64) divergent ALU ops stays cold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "div_alu");
      nir_def *div = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_ine_imm(&b, ubo_load(&b, 1, 0), 0));
      nir_def *acc = div;
      for (unsigned i = 0; i < 260; ++i)
         acc = nir_fadd(&b, acc, ubo_load(&b, 1, 4096 + 4 * i));
      nir_pop_if(&b, NULL);
      consume(&b, nir_if_phi(&b, acc, zero));

      for (unsigned i = 0; i < 8; ++i)
         consume(&b, ubo_load(&b, 4, 16 * (i + 1)));

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_loads(b.shader, 1), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Collapsible nested if (`if (c1) { if (c2) { ... } }`, /8 after collapse)
    *    beats non-collapsible 2-level nested if (`if (c1) { store; if (c2) ... }`,
    *    /64) under saturated AGX3B preamble. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &agx_nir_options, "collapse");
      nir_def *c1 = nir_ine_imm(&b, ubo_load(&b, 1, 0), 0);
      nir_def *c2 = nir_ine_imm(&b, ubo_load(&b, 1, 4), 0);

      /* Non-collapsible 2-level branch (store in outer then block): /64 weight. */
      nir_push_if(&b, c1);
      consume(&b, nir_imm_int(&b, 1));
      nir_push_if(&b, c2);
      for (unsigned i = 0; i < 260; ++i)
         consume(&b, ubo_load(&b, 1, 4096 + 4 * i));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      /* Collapsible 2-level branch (empty outer then/else): collapses to 1 level (/8). */
      nir_push_if(&b, c1);
      nir_push_if(&b, c2);
      for (unsigned i = 0; i < 8; ++i)
         consume(&b, ubo_load(&b, 4, 16 * (i + 1)));
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      unsigned sizes[] = {0, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, &flatten));
      EXPECT_EQ(main_loads(b.shader, 4), 0u);
      EXPECT_GT(main_loads(b.shader, 1), 0u);
      ralloc_free(b.shader);
   }
}
