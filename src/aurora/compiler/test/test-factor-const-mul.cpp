/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_nir.h"
}

static unsigned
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

TEST(FactorConstMul, SymmetricGaussian32)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-gaussian-32");

   nir_def *vals[5];
   for (unsigned i = 0; i < 5; ++i)
      vals[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

   /* Symmetric 5-tap weights: 16, 86, 342, 86, 16 plus rounding bias 32768. */
   nir_def *acc = nir_imm_int(&b, 32768);
   acc = nir_iadd(&b, acc, nir_ishl_imm(&b, vals[0], 4));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[1], 86));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[2], 342));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[3], 86));
   acc = nir_iadd(&b, acc, nir_ishl_imm(&b, vals[4], 4));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 3u);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);

   /* 86*v1 + 86*v3 factors to (v1 + v3)*86 -> 2 multiplies instead of 3. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);
   /* 16*v0 + 16*v4 also factors into a single shift-by-4. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 1u);

   nir_validate_shader(b.shader, "factor-gaussian-32");
   ralloc_free(b.shader);
}

TEST(FactorConstMul, Symmetric16Bit)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-16bit");

   nir_def *a = nir_u2u16(&b, nir_load_push_constant(&b, 1, 32,
                                                     nir_imm_int(&b, 0),
                                                     .range = 4));
   nir_def *c = nir_u2u16(&b, nir_load_push_constant(&b, 1, 32,
                                                     nir_imm_int(&b, 4),
                                                     .range = 4));
   nir_def *sum = nir_iadd(&b, nir_imul(&b, a, nir_imm_intN_t(&b, 1052, 16)),
                           nir_imul(&b, c, nir_imm_intN_t(&b, 1052, 16)));
   nir_store_global(&b, nir_u2u32(&b, sum), nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);

   nir_validate_shader(b.shader, "factor-16bit");
   ralloc_free(b.shader);
}

TEST(FactorConstMul, SkipsSmallPow2Only)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "skip-small-pow2");

   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *sum = nir_iadd(&b, nir_ishl_imm(&b, a, 2), nir_ishl_imm(&b, c, 2));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   /* Small power-of-two shifts (1..4) already fold into single-cycle shifted iadd. */
   EXPECT_FALSE(agx_nir_opt_factor_const_mul(b.shader));

   nir_validate_shader(b.shader, "skip-small-pow2");
   ralloc_free(b.shader);
}

TEST(FactorConstMul, SkipsMultiUseProduct)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "skip-multi-use");

   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *pa = nir_imul_imm(&b, a, 342);
   nir_def *pc = nir_imul_imm(&b, c, 342);
   nir_def *sum = nir_iadd(&b, pa, pc);
   nir_store_global(&b, pa, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_store_global(&b, sum, nir_imm_int64(&b, 4), .align_mul = 4);

   /* pa has another consumer so factoring would not eliminate its multiply. */
   EXPECT_FALSE(agx_nir_opt_factor_const_mul(b.shader));

   nir_validate_shader(b.shader, "skip-multi-use");
   ralloc_free(b.shader);
}

TEST(FactorConstMul, LargeShiftFactors)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-large-shift");

   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *sum = nir_iadd(&b, nir_ishl_imm(&b, a, 8), nir_ishl_imm(&b, c, 8));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 1u);

   nir_validate_shader(b.shader, "factor-large-shift");
   ralloc_free(b.shader);
}

static uint32_t
eval_push_const_u32(const nir_shader *orig, const uint32_t *inputs,
                    unsigned num_inputs)
{
   nir_shader *s = nir_shader_clone(NULL, orig);
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_push_constant)
               continue;
            unsigned idx = nir_src_as_uint(intr->src[0]) / 4;
            EXPECT_LT(idx, num_inputs);
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, inputs[idx]));
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dce(s);
   } while (progress);

   uint32_t out = 0;
   bool found = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            EXPECT_TRUE(nir_src_is_const(intr->src[0]));
            out = nir_src_as_uint(intr->src[0]);
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(s);
   return out;
}

TEST(FactorConstMul, SkipsMultiUseMovAndVecChains)
{
   /* 1. Leaf imul reached through a multi-use mov must not be duplicated. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip-multi-use-mov-leaf");
      nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      nir_def *pa = nir_imul_imm(&b, a, 342);
      nir_def *mv = nir_mov(&b, pa);
      nir_def *pc = nir_imul_imm(&b, c, 342);
      nir_def *sum = nir_iadd(&b, mv, pc);
      nir_store_global(&b, mv, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_store_global(&b, sum, nir_imm_int64(&b, 4), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_const_mul(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);
      nir_validate_shader(b.shader, "skip-multi-use-mov-leaf");
      ralloc_free(b.shader);
   }

   /* 2. Leaf imul reached through a vec2 must not be duplicated. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip-vec-leaf");
      nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      nir_def *pa = nir_imul_imm(&b, a, 342);
      nir_def *vec = nir_vec2(&b, pa, a);
      nir_def *pc = nir_imul_imm(&b, c, 342);
      nir_def *sum = nir_iadd(&b, nir_channel(&b, vec, 0), pc);
      nir_store_global(&b, vec, nir_imm_int64(&b, 0), .align_mul = 8);
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_const_mul(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);
      nir_validate_shader(b.shader, "skip-vec-leaf");
      ralloc_free(b.shader);
   }

   /* 3. Interior iadd reached through a multi-use mov must not be flattened. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "skip-multi-use-mov-iadd");
      nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
      nir_def *inner = nir_iadd(&b, nir_imul_imm(&b, a, 342),
                                nir_imul_imm(&b, x, 86));
      nir_def *mv = nir_mov(&b, inner);
      nir_def *outer = nir_iadd(&b, mv, nir_imul_imm(&b, c, 342));
      nir_store_global(&b, mv, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_store_global(&b, outer, nir_imm_int64(&b, 4), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_factor_const_mul(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 3u);
      nir_validate_shader(b.shader, "skip-multi-use-mov-iadd");
      ralloc_free(b.shader);
   }
}

TEST(FactorConstMul, ValueEquivalence16BitWrap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-16bit-wrap-val");

   nir_def *a = nir_u2u16(&b, nir_load_push_constant(&b, 1, 32,
                                                     nir_imm_int(&b, 0),
                                                     .range = 4));
   nir_def *c = nir_u2u16(&b, nir_load_push_constant(&b, 1, 32,
                                                     nir_imm_int(&b, 4),
                                                     .range = 4));
   nir_def *sum = nir_iadd(&b, nir_imul(&b, a, nir_imm_intN_t(&b, 0xffff, 16)),
                           nir_imul(&b, c, nir_imm_intN_t(&b, 0xffff, 16)));
   nir_store_global(&b, nir_u2u32(&b, sum), nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);

   const uint32_t cases[][2] = {
      {0x8000u, 0x8000u},
      {0xffffu, 0xffffu},
      {0x7fffu, 0x0001u},
      {0x1234u, 0xabcdu},
      {0x0000u, 0x8000u},
   };
   for (const auto &v : cases) {
      uint32_t expected = eval_push_const_u32(orig, v, 2);
      uint32_t actual = eval_push_const_u32(b.shader, v, 2);
      uint16_t ref = (uint16_t)((uint16_t)(v[0] * 0xffffu) +
                                (uint16_t)(v[1] * 0xffffu));
      EXPECT_EQ(actual, expected);
      EXPECT_EQ(actual, (uint32_t)ref);
   }

   nir_validate_shader(b.shader, "factor-16bit-wrap-val");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, ValueEquivalenceIshl33MergesWithImul2)
{
   /* ishl(x, 33) masks the shift count to 33 & 31 = 1 (factor 2) and must
    * merge with imul(y, 2) in the same tree when another group makes the tree
    * profitable. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-ishl33-imul2");

   nir_def *vals[4];
   for (unsigned i = 0; i < 4; ++i)
      vals[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

   nir_def *t0 = nir_ishl(&b, vals[0], nir_imm_int(&b, 33));
   nir_def *t1 = nir_imul_imm(&b, vals[1], 2);
   nir_def *t2 = nir_imul_imm(&b, vals[2], 86);
   nir_def *t3 = nir_imul_imm(&b, vals[3], 86);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, t0, t1), nir_iadd(&b, t2, t3));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 1u);

   const uint32_t cases[][4] = {
      {1u, 2u, 3u, 4u},
      {0x80000001u, 0x7fffffffu, 0xffffffffu, 0x12345678u},
      {0xffffffffu, 0xffffffffu, 0x80000000u, 0x80000000u},
   };
   for (const auto &v : cases) {
      uint32_t expected = eval_push_const_u32(orig, v, 4);
      uint32_t actual = eval_push_const_u32(b.shader, v, 4);
      EXPECT_EQ(actual, expected);
   }

   nir_validate_shader(b.shader, "factor-ishl33-imul2");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, ValueEquivalenceSymmetricGaussian32)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-gaussian-32-val");

   nir_def *vals[5];
   for (unsigned i = 0; i < 5; ++i)
      vals[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

   nir_def *acc = nir_imm_int(&b, 32768);
   acc = nir_iadd(&b, acc, nir_ishl_imm(&b, vals[0], 4));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[1], 86));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[2], 342));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[3], 86));
   acc = nir_iadd(&b, acc, nir_ishl_imm(&b, vals[4], 4));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);

   const uint32_t cases[][5] = {
      {0u, 0u, 0u, 0u, 0u},
      {255u, 255u, 255u, 255u, 255u},
      {0x80000000u, 0xffffffffu, 0x12345678u, 0x7fffffffu, 0xfedcba98u},
   };
   for (const auto &v : cases) {
      EXPECT_EQ(eval_push_const_u32(b.shader, v, 5),
                eval_push_const_u32(orig, v, 5));
   }

   nir_validate_shader(b.shader, "factor-gaussian-32-val");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, SignedOppositeAndIsubValueEquivalence32)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-signed-isub-32");

   nir_def *vals[5];
   for (unsigned i = 0; i < 5; ++i)
      vals[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

   /* 100 + 6*v0 - 6*v1 + (-11)*v2 - 11*v3 + (-6)*v4
    * -> factors magnitude 6 (v0 - v1 - v4) and magnitude 11 (-(v2 + v3)). */
   nir_def *acc = nir_imm_int(&b, 100);
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[0], 6));
   acc = nir_isub(&b, acc, nir_imul_imm(&b, vals[1], 6));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[2], -11));
   acc = nir_isub(&b, acc, nir_imul_imm(&b, vals[3], 11));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, vals[4], -6));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 5u);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);

   const uint32_t cases[][5] = {
      {0u, 0u, 0u, 0u, 0u},
      {1u, 2u, 3u, 4u, 5u},
      {0x80000000u, 0xffffffffu, 0x12345678u, 0x7fffffffu, 0xfedcba98u},
   };
   for (const auto &v : cases) {
      EXPECT_EQ(eval_push_const_u32(b.shader, v, 5),
                eval_push_const_u32(orig, v, 5));
   }

   nir_validate_shader(b.shader, "factor-signed-isub-32");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, FuseAllImulAddsMultiUseAndImadChains32)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-all-imul-adds-32");

   nir_def *v[6];
   for (unsigned i = 0; i < 6; ++i)
      v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                    .range = 4);

   /* Multi-use const imul consumed by:
    *   1. imadshl_agx -> imsubshl_agx chain merged via iadd with v[3]
    *   2. direct isub(v[4], t) (negated const multiply)
    *   3. imsubshl_agx chain merged via isub(..., v[5]) */
   nir_def *t = nir_imul_imm(&b, v[0], 17);
   nir_def *c0 = nir_imadshl_agx(&b, v[1], nir_imm_int(&b, 5), t, nir_imm_int(&b, 0));
   nir_def *c1 = nir_imsubshl_agx(&b, v[2], nir_imm_int(&b, 9), c0, nir_imm_int(&b, 0));
   nir_def *r0 = nir_iadd(&b, c1, v[3]);

   nir_def *r1 = nir_isub(&b, v[4], t);

   nir_def *c2 = nir_imsubshl_agx(&b, v[1], nir_imm_int(&b, -3), t, nir_imm_int(&b, 0));
   nir_def *r2 = nir_isub(&b, c2, v[5]);

   nir_def *out = nir_ixor(&b, nir_iadd(&b, r0, r1), r2);
   nir_store_global(&b, out, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);
   EXPECT_TRUE(agx_nir_fuse_all_imul_adds(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 0u);
   nir_validate_shader(b.shader, "fuse-all-imul-adds-32");

   const uint32_t cases[][6] = {
      {0u, 0u, 0u, 0u, 0u, 0u},
      {1u, 2u, 3u, 4u, 5u, 6u},
      {0xffffffffu, 0x80000000u, 0x12345678u, 0x9abcdef0u, 7u, 0x7fffffffu},
   };
   for (const auto &vals : cases) {
      uint32_t a0 = vals[0], a1 = vals[1], a2 = vals[2],
               a3 = vals[3], a4 = vals[4], a5 = vals[5];
      uint32_t pt = a0 * 17u;
      uint32_t er0 = (a2 * 9u - (a1 * 5u + pt)) + a3;
      uint32_t er1 = a4 - pt;
      uint32_t er2 = (a1 * (uint32_t)(-3) - pt) - a5;
      uint32_t expected = (er0 + er1) ^ er2;
      EXPECT_EQ(eval_push_const_u32(b.shader, vals, 6), expected);
   }

   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, FuseAllImulAddsDirectRewriteFeedsLaterChainAndPreservesIndices)
{
   /* Case 1: direct imul rewrite produces a new ALU instruction after an
    * earlier imadshl_agx chain belonging to a later imul; the rewritten output
    * is then used as the addend of that later chain. The pass must detect live
    * block order and sink the chain past the rewritten addend. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-all-imul-direct-then-chain");

      nir_def *v[5];
      for (unsigned i = 0; i < 5; ++i)
         v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

      nir_def *t1 = nir_imul(&b, v[0], v[1]);
      nir_def *t2 = nir_imul(&b, v[2], v[3]);

      /* Chain on t2 is defined BEFORE direct consumer r1 of t1. */
      nir_def *c0 = nir_imadshl_agx(&b, v[1], nir_imm_int(&b, 7), t2,
                                    nir_imm_int(&b, 0));
      /* Direct consumer of t1 (rewritten in-place before t2 is processed). */
      nir_def *r1 = nir_iadd(&b, t1, v[4]);
      /* Chained consumer of t2 using r1 (the newly created ALU def) as addend. */
      nir_def *r2 = nir_iadd(&b, c0, r1);

      nir_store_global(&b, r2, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);
      EXPECT_TRUE(agx_nir_fuse_all_imul_adds(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 0u);
      nir_validate_shader(b.shader, "fuse-all-imul-direct-then-chain");

      const uint32_t cases[][5] = {
         {0u, 0u, 0u, 0u, 0u},
         {3u, 5u, 7u, 11u, 13u},
         {0xffffffffu, 0x80000001u, 0x12345678u, 0x9abcdef0u, 0x7fffffffu},
      };
      for (const auto &vals : cases) {
         uint32_t pt1 = vals[0] * vals[1];
         uint32_t pt2 = vals[2] * vals[3];
         uint32_t ec0 = vals[1] * 7u + pt2;
         uint32_t er1 = pt1 + vals[4];
         uint32_t expected = ec0 + er1;
         EXPECT_EQ(eval_push_const_u32(b.shader, vals, 5), expected);
      }

      ralloc_free(b.shader);
   }

   /* Case 2: when no imul can be fused, valid nir_metadata_instr_index and
    * per-instruction indices across multiple blocks must remain untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-all-imul-preserve-index");

      nir_def *v0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                           .range = 4);
      nir_def *v1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4),
                                           .range = 4);
      nir_def *cond = nir_ine_imm(&b, v0, 0);
      nir_push_if(&b, cond);
      nir_def *t = nir_imul(&b, v0, v1);
      nir_def *x = nir_ixor(&b, t, v1);
      nir_store_global(&b, x, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_instr_index);

      std::vector<unsigned> expected_indices;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            expected_indices.push_back(instr->index);
      }
      ASSERT_FALSE(expected_indices.empty());

      EXPECT_FALSE(agx_nir_fuse_all_imul_adds(b.shader));
      EXPECT_TRUE(impl->valid_metadata & nir_metadata_instr_index);

      size_t pos = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            ASSERT_LT(pos, expected_indices.size());
            EXPECT_EQ(instr->index, expected_indices[pos++]);
         }
      }
      EXPECT_EQ(pos, expected_indices.size());

      nir_validate_shader(b.shader, "fuse-all-imul-preserve-index");
      ralloc_free(b.shader);
   }
}

TEST(FactorConstMul, NegByteSignSplitAndImsub)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-neg-byte-sign-split");

   nir_def *v[5];
   for (unsigned i = 0; i < 5; ++i)
      v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                    .range = 4);

   /* Small negative weights (-11, -12, -19) paired with positive weight (6)
    * and accumulator v[4]. Splitting negative weights into a positive chain
    * subtracted once avoids 32-bit negative-constant materializations. */
   nir_def *acc = v[4];
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, v[0], (uint32_t)-11));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, v[1], (uint32_t)-12));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, v[2], 6u));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, v[3], (uint32_t)-19));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "factor-neg-byte-sign-split");

   /* Every remaining constant imul multiplier must fit in unsigned 8-bit. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_imul)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(alu->src[s].src)) {
                  uint32_t c = nir_alu_src_as_uint(alu->src[s]);
                  EXPECT_LE(c, 255u);
               }
            }
         }
      }
   }
   EXPECT_GE(count_alu_op(b.shader, nir_op_isub), 1u);

   const uint32_t cases[][5] = {
      {0u, 0u, 0u, 0u, 0u},
      {1u, 2u, 3u, 4u, 5u},
      {127u, 255u, 1024u, 65535u, 42u},
      {0xffffffffu, 0x80000001u, 0x12345678u, 0x9abcdef0u, 0x7fffffffu},
   };
   for (const auto &vals : cases) {
      uint32_t expected = vals[4] + vals[0] * (uint32_t)-11 +
                          vals[1] * (uint32_t)-12 + vals[2] * 6u +
                          vals[3] * (uint32_t)-19;
      EXPECT_EQ(eval_push_const_u32(b.shader, vals, 5), expected);
   }

   ralloc_free(b.shader);
}

TEST(FactorConstMul, FlattensNestedImadshlAndImsubshl)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-flatten-imadshl");

   nir_def *v[4];
   for (unsigned i = 0; i < 4; ++i)
      v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                    .range = 4);

   /* Nested imadshl_agx / imsubshl_agx subtrees with repeated factor 37 and
    * negative-byte factors (-13, -17) should flatten and factor cleanly. */
   nir_def *lhs = nir_imadshl_agx(&b, v[0], nir_imm_int(&b, 37),
                                  nir_imul_imm(&b, v[1], (uint32_t)-13),
                                  nir_imm_int(&b, 0));
   nir_def *rhs = nir_imsubshl_agx(&b, v[2], nir_imm_int(&b, 37),
                                   nir_imul_imm(&b, v[3], 17u),
                                   nir_imm_int(&b, 0));
   nir_def *root = nir_iadd(&b, lhs, rhs);
   nir_store_global(&b, root, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "factor-flatten-imadshl");

   /* v[0]*37 + v[2]*37 factored into a single multiply by 37, plus 13 and 17. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 3u);

   const uint32_t cases[][4] = {
      {0u, 0u, 0u, 0u},
      {5u, 7u, 11u, 13u},
      {0xffffffffu, 0x80000001u, 0x13579bdfu, 0x2468ace0u},
   };
   for (const auto &vals : cases) {
      uint32_t lhs_e = vals[0] * 37u + vals[1] * (uint32_t)-13;
      uint32_t rhs_e = vals[2] * 37u - vals[3] * 17u;
      EXPECT_EQ(eval_push_const_u32(b.shader, vals, 4), lhs_e + rhs_e);
   }

   ralloc_free(b.shader);
}

TEST(FactorConstMul, FuseAllImulAddsLargeConstAddend)
{
   /* Case 1: multi-use imul with >255 constant addend fuses into imadshl_agx
    * because >255 already needs a register materialization. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-imul-large-const");

      nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);

      nir_def *prod = nir_imul_imm(&b, a, 37);
      nir_def *u0 = nir_iadd_imm(&b, prod, 1024);
      nir_def *u1 = nir_iadd(&b, prod, d);
      nir_store_global(&b, nir_ixor(&b, u0, u1), nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_TRUE(agx_nir_fuse_all_imul_adds(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imadshl_agx), 2u);
      nir_validate_shader(b.shader, "fuse-imul-large-const");

      const uint32_t vals[2] = {17u, 0x12345678u};
      uint32_t p = vals[0] * 37u;
      EXPECT_EQ(eval_push_const_u32(b.shader, vals, 2), (p + 1024u) ^ (p + vals[1]));
      ralloc_free(b.shader);
   }

   /* Case 2: multi-use imul with <=255 constant addend stays unfused so it
    * keeps the cheaper immediate iadd rather than duplicating imad. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-imul-small-const-skip");

      nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);

      nir_def *prod = nir_imul_imm(&b, a, 37);
      nir_def *u0 = nir_iadd_imm(&b, prod, 16);
      nir_def *u1 = nir_iadd(&b, prod, d);
      nir_store_global(&b, nir_ixor(&b, u0, u1), nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_FALSE(agx_nir_fuse_all_imul_adds(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);
      nir_validate_shader(b.shader, "fuse-imul-small-const-skip");
      ralloc_free(b.shader);
   }
}

TEST(HoistFaninAlu, HoistsDeferredPackConeOutOfLateBlock)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-pack");

   nir_def *v[5];
   for (unsigned i = 0; i < 5; ++i)
      v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                    .range = 4);

   /* Entry block computes 4 values that stay live across an intervening branch. */
   nir_def *p0 = nir_iand_imm(&b, v[0], 0xff);
   nir_def *p1 = nir_iand_imm(&b, v[1], 0xff);
   nir_def *p2 = nir_iand_imm(&b, v[2], 0xff);
   nir_def *p3 = nir_iand_imm(&b, v[3], 0xff);
   nir_def *cond = nir_ine_imm(&b, v[4], 0);

   /* Intervening branch so the merge block is strictly dominated by entry. */
   nir_push_if(&b, cond);
   nir_store_global(&b, v[4], nir_imm_int64(&b, 16), .align_mul = 4);
   nir_pop_if(&b, NULL);

   /* Late block packs all 4 values (8 halves) into a single 32-bit word
    * (2 halves): net live-range savings of 6 halves >= 2. */
   nir_def *packed = nir_ior(
      &b, nir_ior(&b, p0, nir_ishl_imm(&b, p1, 8)),
      nir_ior(&b, nir_ishl_imm(&b, p2, 16), nir_ishl_imm(&b, p3, 24)));
   nir_store_global(&b, packed, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *entry = nir_start_block(impl);
   nir_instr *packed_instr = nir_def_instr(packed);
   EXPECT_NE(packed_instr->block, entry);

   EXPECT_TRUE(agx_nir_opt_hoist_fanin_alu(b.shader));
   nir_validate_shader(b.shader, "hoist-fanin-pack");
   EXPECT_EQ(packed_instr->block, entry);

   ralloc_free(b.shader);
}

TEST(HoistFaninAlu, SkipsNonReducingAndLoopCones)
{
   /* Case 1: 1-to-1 ALU (0 net half reduction) must not hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-skip-1to1");

      nir_def *v0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *v1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);

      nir_push_if(&b, nir_ine_imm(&b, v1, 0));
      nir_def *r = nir_iadd_imm(&b, v0, 7);
      nir_store_global(&b, r, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_hoist_fanin_alu(b.shader));
      nir_validate_shader(b.shader, "hoist-fanin-skip-1to1");
      ralloc_free(b.shader);
   }

   /* Case 2: fan-in inside a loop must never be hoisted across loop headers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-skip-loop");

      nir_def *v[4];
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                       .range = 4);

      nir_loop *loop = nir_push_loop(&b);
      (void)loop;
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, v[0], v[1]),
                              nir_iadd(&b, v[2], v[3]));
      nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_hoist_fanin_alu(b.shader));
      nir_validate_shader(b.shader, "hoist-fanin-skip-loop");
      ralloc_free(b.shader);
   }
}

TEST(HoistFaninAlu, MultiConeSequentialHoistSameDestBlock)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-multi-cone");

   const unsigned num_cones = 12;
   nir_def *vals[12][4];
   for (unsigned c = 0; c < num_cones; ++c) {
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *v = nir_load_push_constant(
            &b, 1, 32, nir_imm_int(&b, (c * 4 + k) * 4), .range = 4);
         vals[c][k] = nir_iand_imm(&b, v, 0xff);
      }
   }
   nir_def *cond_src = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, num_cones * 16), .range = 4);

   nir_push_if(&b, nir_ine_imm(&b, cond_src, 0));
   nir_store_global(&b, cond_src, nir_imm_int64(&b, 256), .align_mul = 4);
   nir_pop_if(&b, NULL);

   /* 12 sequential fan-in cones all hoist into entry, followed by a combining
    * cone that consumes earlier hoisted cones in the same destination block. */
   nir_def *packed[12];
   for (unsigned c = 0; c < num_cones; ++c) {
      nir_def *lo = nir_ior(&b, vals[c][0], nir_ishl_imm(&b, vals[c][1], 8));
      nir_def *hi = nir_ior(&b, nir_ishl_imm(&b, vals[c][2], 16),
                            nir_ishl_imm(&b, vals[c][3], 24));
      packed[c] = nir_ior(&b, lo, hi);
   }

   nir_def *merged = packed[0];
   for (unsigned c = 1; c < num_cones; ++c)
      merged = nir_ixor(&b, merged, packed[c]);
   nir_store_global(&b, merged, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *entry = nir_start_block(impl);
   EXPECT_NE(nir_def_instr(merged)->block, entry);

   EXPECT_TRUE(agx_nir_opt_hoist_fanin_alu(b.shader));
   nir_validate_shader(b.shader, "hoist-fanin-multi-cone");
   EXPECT_FALSE(impl->valid_metadata & nir_metadata_instr_index);
   for (unsigned c = 0; c < num_cones; ++c)
      EXPECT_EQ(nir_def_instr(packed[c])->block, entry);
   EXPECT_EQ(nir_def_instr(merged)->block, entry);

   ralloc_free(b.shader);
}

TEST(HoistFaninAlu, FourIterationChainedHoist)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-4iter");

   /* Four cascaded cones ordered s3..s0 in the late block:
    * - iter 0 hoists s0 (kills x0, y0; moves use of x1 into entry)
    * - iter 1 hoists s1 (kills x1, y1; moves use of x2 into entry)
    * - iter 2 hoists s2 (kills x2, y2; moves use of x3 into entry)
    * - iter 3 hoists s3 (kills x3, y3) */
   nir_def *x[4], *y[4];
   for (unsigned i = 0; i < 4; ++i) {
      x[i] = nir_iand_imm(&b,
                          nir_load_push_constant(&b, 1, 32,
                                                 nir_imm_int(&b, (i * 2) * 4),
                                                 .range = 4),
                          0xffff);
      y[i] = nir_iand_imm(&b,
                          nir_load_push_constant(
                             &b, 1, 32, nir_imm_int(&b, (i * 2 + 1) * 4),
                             .range = 4),
                          0xffff);
   }
   nir_def *cond_src =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 32), .range = 4);

   nir_push_if(&b, nir_ine_imm(&b, cond_src, 0));
   nir_store_global(&b, cond_src, nir_imm_int64(&b, 64), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_def *z0 = nir_imm_int(&b, 0);
   nir_def *s3 = nir_iadd(&b, x[3], y[3]);
   nir_def *s2 = nir_imadshl_agx(&b, x[2], y[2], x[3], z0);
   nir_def *s1 = nir_imadshl_agx(&b, x[1], y[1], x[2], z0);
   nir_def *s0 = nir_imadshl_agx(&b, x[0], y[0], x[1], z0);

   nir_store_global(&b, s3, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_store_global(&b, s2, nir_imm_int64(&b, 4), .align_mul = 4);
   nir_store_global(&b, s1, nir_imm_int64(&b, 8), .align_mul = 4);
   nir_store_global(&b, s0, nir_imm_int64(&b, 12), .align_mul = 4);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *entry = nir_start_block(impl);
   EXPECT_NE(nir_def_instr(s0)->block, entry);
   EXPECT_NE(nir_def_instr(s3)->block, entry);

   EXPECT_TRUE(agx_nir_opt_hoist_fanin_alu(b.shader));
   nir_validate_shader(b.shader, "hoist-fanin-4iter");
   EXPECT_EQ(nir_def_instr(s0)->block, entry);
   EXPECT_EQ(nir_def_instr(s1)->block, entry);
   EXPECT_EQ(nir_def_instr(s2)->block, entry);
   EXPECT_EQ(nir_def_instr(s3)->block, entry);
   EXPECT_FALSE(agx_nir_opt_hoist_fanin_alu(b.shader));

   ralloc_free(b.shader);
}

TEST(HoistFaninAlu, ManyConesAndManyBlocksHeapFallback)
{
   /* Case 1: 240 hoistable cones (>2048 SSA defs -> heap earliest/in_cone). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-240-cones");

      const unsigned num_cones = 240;
      std::vector<nir_def *> vals(num_cones * 4);
      for (unsigned i = 0; i < num_cones * 4; ++i) {
         nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, i * 4),
                                             .range = 4);
         vals[i] = nir_iand_imm(&b, v, 0xff);
      }
      nir_def *cond_src = nir_load_push_constant(
         &b, 1, 32, nir_imm_int(&b, num_cones * 16), .range = 4);

      nir_push_if(&b, nir_ine_imm(&b, cond_src, 0));
      nir_store_global(&b, cond_src, nir_imm_int64(&b, 4096), .align_mul = 4);
      nir_pop_if(&b, NULL);

      std::vector<nir_def *> roots(num_cones);
      for (unsigned c = 0; c < num_cones; ++c) {
         nir_def *p0 = vals[c * 4 + 0];
         nir_def *p1 = vals[c * 4 + 1];
         nir_def *p2 = vals[c * 4 + 2];
         nir_def *p3 = vals[c * 4 + 3];
         roots[c] = nir_ior(
            &b, nir_ior(&b, p0, nir_ishl_imm(&b, p1, 8)),
            nir_ior(&b, nir_ishl_imm(&b, p2, 16), nir_ishl_imm(&b, p3, 24)));
         nir_store_global(&b, roots[c], nir_imm_int64(&b, c * 4),
                          .align_mul = 4);
      }

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_block *entry = nir_start_block(impl);
      EXPECT_GT(impl->ssa_alloc, 2048u);

      EXPECT_TRUE(agx_nir_opt_hoist_fanin_alu(b.shader));
      nir_validate_shader(b.shader, "hoist-fanin-240-cones");
      for (unsigned c = 0; c < num_cones; ++c)
         EXPECT_EQ(nir_def_instr(roots[c])->block, entry);

      ralloc_free(b.shader);
   }

   /* Case 2: >256 blocks (-> heap loop_depth/block_next_idx). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist-fanin-many-blocks");

      nir_def *v[4];
      for (unsigned i = 0; i < 4; ++i)
         v[i] = nir_iand_imm(&b,
                             nir_load_push_constant(&b, 1, 32,
                                                    nir_imm_int(&b, i * 4),
                                                    .range = 4),
                             0xff);
      nir_def *cond_src =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16), .range = 4);
      nir_def *cond = nir_ine_imm(&b, cond_src, 0);

      for (unsigned i = 0; i < 100; ++i) {
         nir_push_if(&b, cond);
         nir_store_global(&b, cond_src, nir_imm_int64(&b, (i + 1) * 4),
                          .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      nir_def *packed = nir_ior(
         &b, nir_ior(&b, v[0], nir_ishl_imm(&b, v[1], 8)),
         nir_ior(&b, nir_ishl_imm(&b, v[2], 16), nir_ishl_imm(&b, v[3], 24)));
      nir_store_global(&b, packed, nir_imm_int64(&b, 0), .align_mul = 4);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index);
      EXPECT_GT(impl->num_blocks, 256u);

      nir_block *entry = nir_start_block(impl);
      EXPECT_TRUE(agx_nir_opt_hoist_fanin_alu(b.shader));
      nir_validate_shader(b.shader, "hoist-fanin-many-blocks");
      EXPECT_EQ(nir_def_instr(packed)->block, entry);

      ralloc_free(b.shader);
   }
}

TEST(FactorConstMul, Agx3bEndToEndWideningAndNegWeights)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-e2e-neg-weights");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *v[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *addr = nir_iadd_imm(&b, base, i * 4);
      v[i] = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   }

   /* Mix signed 16-bit half inputs (widening IMAD + shifted half IADD) with
    * small negative constant weights to exercise the full AGX3B pipeline. */
   nir_def *h0 = nir_i2i32(&b, nir_u2u16(&b, v[0]));
   nir_def *h1 = nir_i2i32(&b, nir_u2u16(&b, v[1]));
   nir_def *acc = nir_iadd(&b, nir_imul_imm(&b, h0, (uint32_t)-11),
                           nir_imul_imm(&b, h1, (uint32_t)-12));
   acc = nir_iadd(&b, acc, nir_imul_imm(&b, v[2], 37u));
   acc = nir_iadd(&b, acc, nir_ishl_imm(&b, h0, 2));
   acc = nir_iadd(&b, acc, v[3]);
   nir_store_global(&b, acc, base, .align_mul = 4);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 8;
   key.no_preamble = true;

   agx_preprocess_nir(b.shader);

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.binary_size, 4u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, MultiUseInBlockLinearExpansion)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-multi-use-linear");

   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *pa = nir_imul_imm(&b, a, 7);
   nir_def *s0 = nir_iadd(&b, pa, nir_imul_imm(&b, c, 7));
   nir_def *s1 = nir_iadd(&b, pa, nir_imul_imm(&b, d, 7));
   nir_def *out = nir_ixor(&b, s0, s1);
   nir_store_global(&b, out, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 2u);

   const uint32_t inputs[][3] = {
      {0, 0, 0},
      {1, 2, 3},
      {0xfffffffeu, 17, 0x12345678u},
   };
   for (const auto &in : inputs) {
      EXPECT_EQ(eval_push_const_u32(b.shader, in, 3),
                eval_push_const_u32(orig, in, 3));
   }

   nir_validate_shader(b.shader, "factor-multi-use-linear");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, SeedNegWithPlainPosFoldsIntoImsub)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-seed-neg-plain-pos");

   nir_def *p0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *res = nir_iadd(&b, nir_iadd(&b, p0, nir_imul_imm(&b, c, 11)),
                           nir_imul_imm(&b, a, (uint32_t)-19));
   nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);

   const uint32_t inputs[][3] = {
      {0, 0, 0},
      {100, 3, 7},
      {0x80000001u, 0xffffff80u, 29},
   };
   for (const auto &in : inputs) {
      EXPECT_EQ(eval_push_const_u32(b.shader, in, 3),
                eval_push_const_u32(orig, in, 3));
   }

   nir_validate_shader(b.shader, "factor-seed-neg-plain-pos");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(FactorConstMul, MidPow2UsesImulForEightBitImmediate)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "factor-mid-pow2-imul");

   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *c = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_ishl_imm(&b, a, 6),
                                        nir_ishl_imm(&b, c, 6)), d);
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_factor_const_mul(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imul), 1u);

   const uint32_t inputs[][3] = {
      {0, 0, 0},
      {5, 9, 13},
      {0xffffffffu, 0x01020304u, 77},
   };
   for (const auto &in : inputs) {
      EXPECT_EQ(eval_push_const_u32(b.shader, in, 3),
                eval_push_const_u32(orig, in, 3));
   }

   nir_validate_shader(b.shader, "factor-mid-pow2-imul");
   ralloc_free(orig);
   ralloc_free(b.shader);
}
