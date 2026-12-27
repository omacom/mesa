/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class Agx3bFaddHalfZero : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

struct HalfZeroCase {
   const char *name;
   bool neg_reg;
   bool abs_reg;
   bool sat;
   uint16_t zero_bits;
};

static void
compile_case(enum agx_chip chip, enum agx_isa_encoding enc,
             const HalfZeroCase &tc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fadd16-%s", tc.name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.float_controls_execution_mode =
      
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

   nir_def *in_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lane = nir_u2u64(&b, nir_load_subgroup_invocation(&b));
   nir_def *off = nir_ishl_imm(&b, lane, 1);

   nir_def *x = nir_load_global(&b, 1, 16, nir_iadd(&b, in_addr, off),
                                .align_mul = 2);
   if (tc.abs_reg)
      x = nir_fabs(&b, x);
   if (tc.neg_reg)
      x = nir_fneg(&b, x);

   b.fp_math_ctrl = nir_fp_exact;
   nir_def *z = nir_imm_intN_t(&b, tc.zero_bits, 16);
   nir_def *res = nir_fadd(&b, x, z);
   if (tc.sat)
      res = nir_fsat(&b, res);
   b.fp_math_ctrl = 0;

   nir_store_global(&b, res, nir_iadd(&b, out_addr, off), .align_mul = 2);

   struct agx_shader_key key = {};
   key.dev.chip = chip;
   key.dev.encoding = enc;
   key.reserved_preamble = 16;

   agx_preprocess_nir_g17p(b.shader);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(Agx3bFaddHalfZero, HalfSignedZeroImmediatesPackCleanly)
{
   const HalfZeroCase cases[] = {
      {"pos_reg_plus_neg_zero", false, false, false, 0x8000},
      {"pos_reg_plus_pos_zero", false, false, false, 0x0000},
      {"neg_reg_plus_neg_zero", true, false, false, 0x8000},
      {"neg_reg_plus_pos_zero", true, false, false, 0x0000},
      {"abs_reg_plus_neg_zero", false, true, false, 0x8000},
      {"neg_abs_reg_plus_neg_zero", true, true, false, 0x8000},
      {"sat_neg_reg_plus_neg_zero", true, false, true, 0x8000},
      {"sat_pos_reg_plus_neg_zero", false, false, true, 0x8000},
   };

   for (const HalfZeroCase &tc : cases) {
      SCOPED_TRACE(std::string("G16G_") + tc.name);
      compile_case(AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, tc);
      SCOPED_TRACE(std::string("G17G_") + tc.name);
      compile_case(AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C, tc);
   }
}

} /* namespace */
