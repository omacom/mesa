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

static nir_def *
pc_level(nir_builder *b, nir_def *v, uint32_t m, unsigned s)
{
   return nir_iadd(b, nir_iand_imm(b, v, m),
                   nir_iand_imm(b, nir_ushr_imm(b, v, s), m));
}

TEST(PopcountIdiom, TreeAndMultiplyForms)
{
   for (unsigned form = 0; form < 3; ++form) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-idiom");
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(x), 4);
      nir_def *r;
      if (form == 0) {
         /* Full 5-level SWAR tree with final mask on both halves. */
         nir_def *v = pc_level(&b, x, 0x55555555, 1);
         v = pc_level(&b, v, 0x33333333, 2);
         v = pc_level(&b, v, 0x0f0f0f0f, 4);
         v = pc_level(&b, v, 0x00ff00ff, 8);
         r = pc_level(&b, v, 0x0000ffff, 16);
      } else if (form == 1) {
         /* Unmasked final right-shift form with commuted operands. */
         nir_def *v = pc_level(&b, x, 0x55555555, 1);
         v = pc_level(&b, v, 0x33333333, 2);
         v = pc_level(&b, v, 0x0f0f0f0f, 4);
         v = pc_level(&b, v, 0x00ff00ff, 8);
         r = nir_iadd(&b, nir_ushr_imm(&b, v, 16), nir_iand_imm(&b, v, 0xffff));
      } else {
         /* Multiply-by-0x01010101 form. */
         nir_def *v = nir_isub(&b, x, nir_iand_imm(&b, nir_ushr_imm(&b, x, 1), 0x55555555));
         v = pc_level(&b, v, 0x33333333, 2);
         v = nir_iand_imm(&b, nir_iadd(&b, nir_ushr_imm(&b, v, 4), v), 0x0f0f0f0f);
         r = nir_ushr_imm(&b, nir_imul_imm(&b, v, 0x01010101), 24);
      }
      nir_intrinsic_instr *store =
         nir_store_global(&b, r, nir_imm_int64(&b, 0));
      nir_intrinsic_set_align(store, 4, 0);

      EXPECT_TRUE(agx_nir_opt_popcount_idiom(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "popcount-idiom");

      nir_scalar out = nir_scalar_resolved(store->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(out));
      EXPECT_EQ(nir_scalar_alu_op(out), nir_op_bit_count);
      EXPECT_EQ(nir_scalar_chase_alu_src(out, 0).def, x);
      ralloc_free(b.shader);
   }

   /* Verify bit-exactness of the multiply idiom over 100k pseudo-random inputs. */
   uint32_t v = 0x9e3779b9u;
   for (unsigned i = 0; i < 100000; ++i) {
      v = v * 1664525u + 1013904223u;
      uint32_t t = v - ((v >> 1) & 0x55555555u);
      t = (t & 0x33333333u) + ((t >> 2) & 0x33333333u);
      t = (((t + (t >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
      ASSERT_EQ(t, (uint32_t)__builtin_popcount(v));
   }
}

TEST(PopcountIdiom, RejectsMismatchedMaskOrShift)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-negative");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_intrinsic_set_range(nir_def_as_intrinsic(x), 4);

   /* Wrong mask at first level (0x55555554 instead of 0x55555555). */
   nir_def *v = pc_level(&b, x, 0x55555554, 1);
   v = pc_level(&b, v, 0x33333333, 2);
   v = pc_level(&b, v, 0x0f0f0f0f, 4);
   v = pc_level(&b, v, 0x00ff00ff, 8);
   nir_def *r1 = pc_level(&b, v, 0x0000ffff, 16);

   /* Wrong final shift in multiply form (25 instead of 24). */
   nir_def *u = nir_isub(&b, x, nir_iand_imm(&b, nir_ushr_imm(&b, x, 1), 0x55555555));
   u = pc_level(&b, u, 0x33333333, 2);
   u = nir_iand_imm(&b, nir_iadd(&b, u, nir_ushr_imm(&b, u, 4)), 0x0f0f0f0f);
   nir_def *r2 = nir_ushr_imm(&b, nir_imul_imm(&b, u, 0x01010101), 25);

   nir_intrinsic_set_align(
      nir_store_global(&b, nir_iadd(&b, r1, r2), nir_imm_int64(&b, 0)), 4, 0);

   EXPECT_FALSE(agx_nir_opt_popcount_idiom(b.shader));
   nir_validate_shader(b.shader, "popcount-negative");
   ralloc_free(b.shader);
}

TEST(PopcountIdiom, HackersDelightUnmaskedTreeAndAlgebraicShiftForms)
{
   /* Hacker's Delight unmasked levels 4 & 5 with final mask in {0x3f, 0x7f, 0xff},
    * plus pre-masked multiply form using ((v & (m << sh)) >> sh) shifts. */
   for (unsigned form = 0; form < 4; ++form) {
      SCOPED_TRACE(form);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-hd");
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(x), 4);
      nir_def *r;
      if (form < 3) {
         const uint32_t masks[3] = {0x3fu, 0x7fu, 0xffu};
         nir_def *v = nir_isub(
            &b, x, nir_ushr_imm(&b, nir_iand_imm(&b, x, 0xaaaaaaaau), 1));
         v = nir_iadd(
            &b, nir_iand_imm(&b, v, 0x33333333u),
            nir_ushr_imm(&b, nir_iand_imm(&b, v, 0xccccccccu), 2));
         v = nir_iand_imm(&b, nir_iadd(&b, v, nir_ushr_imm(&b, v, 4)),
                          0x0f0f0f0fu);
         v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 8));
         v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 16));
         r = nir_iand_imm(&b, v, masks[form]);
      } else {
         /* Pre-masked level 1 + pre-masked level 3 feeding multiply form. */
         nir_def *v = pc_level(&b, x, 0x55555555u, 1);
         v = pc_level(&b, v, 0x33333333u, 2);
         v = pc_level(&b, v, 0x0f0f0f0fu, 4);
         r = nir_ushr_imm(&b, nir_imul_imm(&b, v, 0x01010101u), 24);
      }

      nir_intrinsic_instr *store =
         nir_store_global(&b, r, nir_imm_int64(&b, 0));
      nir_intrinsic_set_align(store, 4, 0);

      EXPECT_TRUE(agx_nir_opt_popcount_idiom(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "popcount-hd");

      nir_scalar out = nir_scalar_resolved(store->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(out));
      EXPECT_EQ(nir_scalar_alu_op(out), nir_op_bit_count);
      EXPECT_EQ(nir_scalar_chase_alu_src(out, 0).def, x);
      ralloc_free(b.shader);
   }

   /* Negative: unmasked level 4 with & 0xffff leaks byte-1 garbage, and & 0x1f
    * truncates popcount(UINT32_MAX) == 32 to 0. Both must be rejected. */
   for (uint32_t bad_mask : {0xffffu, 0x1fu}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-hd-neg");
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(x), 4);
      nir_def *v = nir_isub(
         &b, x, nir_iand_imm(&b, nir_ushr_imm(&b, x, 1), 0x55555555u));
      v = pc_level(&b, v, 0x33333333u, 2);
      v = nir_iand_imm(&b, nir_iadd(&b, v, nir_ushr_imm(&b, v, 4)), 0x0f0f0f0fu);
      v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 8));
      v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 16));
      nir_def *r = nir_iand_imm(&b, v, bad_mask);
      nir_intrinsic_set_align(nir_store_global(&b, r, nir_imm_int64(&b, 0)),
                              4, 0);

      EXPECT_FALSE(agx_nir_opt_popcount_idiom(b.shader)) << bad_mask;
      ralloc_free(b.shader);
   }
}

TEST(PopcountIdiom, Supports16BitAnd64BitSwarIdioms)
{
   /* 16-bit SWAR: tree, Hacker's Delight & 0x1f, and multiply * 0x0101 >> 8. */
   for (unsigned form = 0; form < 3; ++form) {
      SCOPED_TRACE(form);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-16bit");
      nir_def *x = nir_load_push_constant(&b, 1, 16, nir_imm_int(&b, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(x), 4);
      nir_def *v = nir_isub(
         &b, x, nir_iand_imm(&b, nir_ushr_imm(&b, x, 1), 0x5555u));
      v = nir_iadd(&b, nir_iand_imm(&b, v, 0x3333u),
                   nir_iand_imm(&b, nir_ushr_imm(&b, v, 2), 0x3333u));
      v = nir_iand_imm(&b, nir_iadd(&b, v, nir_ushr_imm(&b, v, 4)), 0x0f0fu);
      nir_def *r;
      if (form == 0)
         r = nir_iadd(&b, nir_iand_imm(&b, v, 0x00ffu), nir_ushr_imm(&b, v, 8));
      else if (form == 1)
         r = nir_iand_imm(&b, nir_iadd(&b, v, nir_ushr_imm(&b, v, 8)), 0x1fu);
      else
         r = nir_ushr_imm(&b, nir_imul_imm(&b, v, 0x0101u), 8);

      nir_intrinsic_instr *store =
         nir_store_global(&b, r, nir_imm_int64(&b, 0));
      nir_intrinsic_set_align(store, 2, 0);

      EXPECT_TRUE(agx_nir_opt_popcount_idiom(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "popcount-16bit");

      nir_scalar out = nir_scalar_resolved(store->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(out));
      EXPECT_EQ(nir_scalar_alu_op(out), nir_op_u2u16);
      nir_scalar cnt = nir_scalar_chase_alu_src(out, 0);
      ASSERT_TRUE(nir_scalar_is_alu(cnt));
      EXPECT_EQ(nir_scalar_alu_op(cnt), nir_op_bit_count);
      EXPECT_EQ(nir_scalar_chase_alu_src(cnt, 0).def, x);
      ralloc_free(b.shader);
   }

   /* Exhaustive 16-bit bit-exactness check over all 65,536 inputs. */
   for (uint32_t i = 0; i <= 0xffffu; ++i) {
      uint16_t v = (uint16_t)i;
      v = (uint16_t)(v - ((v >> 1) & 0x5555u));
      v = (uint16_t)((v & 0x3333u) + ((v >> 2) & 0x3333u));
      v = (uint16_t)((v + (v >> 4)) & 0x0f0fu);
      uint16_t mul_res = (uint16_t)(((uint16_t)(v * 0x0101u)) >> 8);
      uint16_t hd_res = (uint16_t)((v + (v >> 8)) & 0x1fu);
      ASSERT_EQ(mul_res, (uint16_t)__builtin_popcount(i));
      ASSERT_EQ(hd_res, (uint16_t)__builtin_popcount(i));
   }

   /* 64-bit SWAR: Hacker's Delight & 0x7f, multiply >> 56, and negative & 0x3f. */
   for (unsigned form = 0; form < 3; ++form) {
      SCOPED_TRACE(form);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "popcount-64bit");
      nir_def *x = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
      nir_intrinsic_set_range(nir_def_as_intrinsic(x), 8);
      nir_def *v = nir_isub(
         &b, x,
         nir_iand_imm(&b, nir_ushr_imm(&b, x, 1), UINT64_C(0x5555555555555555)));
      v = nir_iadd(
         &b, nir_iand_imm(&b, v, UINT64_C(0x3333333333333333)),
         nir_iand_imm(&b, nir_ushr_imm(&b, v, 2), UINT64_C(0x3333333333333333)));
      v = nir_iand_imm(&b, nir_iadd(&b, v, nir_ushr_imm(&b, v, 4)),
                       UINT64_C(0x0f0f0f0f0f0f0f0f));
      nir_def *r;
      if (form == 0) {
         r = nir_ushr_imm(
            &b, nir_imul_imm(&b, v, UINT64_C(0x0101010101010101)), 56);
      } else {
         v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 8));
         v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 16));
         v = nir_iadd(&b, v, nir_ushr_imm(&b, v, 32));
         /* form == 1: valid 0x7f; form == 2: invalid 0x3f (truncates 64->0). */
         r = nir_iand_imm(&b, v, form == 1 ? 0x7fu : 0x3fu);
      }

      nir_intrinsic_instr *store =
         nir_store_global(&b, r, nir_imm_int64(&b, 0));
      nir_intrinsic_set_align(store, 8, 0);

      const bool expect = (form != 2);
      EXPECT_EQ(agx_nir_opt_popcount_idiom(b.shader), expect);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "popcount-64bit");

      if (expect) {
         nir_scalar out = nir_scalar_resolved(store->src[0].ssa, 0);
         ASSERT_TRUE(nir_scalar_is_alu(out));
         EXPECT_EQ(nir_scalar_alu_op(out), nir_op_u2u64);
         nir_scalar sum = nir_scalar_chase_alu_src(out, 0);
         ASSERT_TRUE(nir_scalar_is_alu(sum));
         EXPECT_EQ(nir_scalar_alu_op(sum), nir_op_iadd);
         EXPECT_EQ(nir_scalar_alu_op(nir_scalar_chase_alu_src(sum, 0)),
                   nir_op_bit_count);
         EXPECT_EQ(nir_scalar_alu_op(nir_scalar_chase_alu_src(sum, 1)),
                   nir_op_bit_count);
      }
      ralloc_free(b.shader);
   }
}
