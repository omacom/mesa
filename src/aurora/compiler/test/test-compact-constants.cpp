/*
 * Copyright 2021 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>

#define CASE(instr, expected, size)                                            \
   INSTRUCTION_CASE(                                                           \
      {                                                                        \
         UNUSED agx_index out = agx_temp(b->shader, AGX_SIZE_##size);          \
         instr;                                                                \
         agx_unit_test(b, out);                                                \
      },                                                                       \
      {                                                                        \
         UNUSED agx_index out = agx_temp(b->shader, AGX_SIZE_##size);          \
         expected;                                                             \
         agx_unit_test(b, out);                                                \
      },                                                                       \
      agx_opt_compact_constants)

#define NEGCASE(instr, size)    CASE(instr, instr, size)
#define CASE32(instr, expected) CASE(instr, expected, 32)
#define NEGCASE32(instr)        NEGCASE(instr, 32)

class CompactConstants : public testing::Test {
 protected:
   CompactConstants()
   {
      mem_ctx = ralloc_context(NULL);

      wx = agx_register(0, AGX_SIZE_32);
   }

   ~CompactConstants()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
   agx_index wx;
};

TEST_F(CompactConstants, FP32)
{
   CASE32(agx_fadd_to(b, out, wx, agx_mov_imm(b, 32, fui(32768.0))),
          agx_fadd_to(b, out, wx, agx_mov_imm(b, 16, 0x7800)));
}

TEST_F(CompactConstants, InexactFP32)
{
   NEGCASE32(agx_fadd_to(b, out, wx, agx_mov_imm(b, 32, fui(32769.0))));
}

/* An AGX3 f32 add takes at most one half register (f32 + f16), so a constant
 * added to a half there keeps its 32 bits, in either operand order. Beside a
 * word register it still compacts: that is the mixed f32 + f16 form. Returns
 * the width the constant ends up with. */
static enum agx_size
compacted_constant_size(void *mem_ctx, enum agx_isa_encoding enc,
                        bool half_operand, bool constant_first)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = enc;
   b->shader->key = key;

   agx_index x = agx_preload(
      b, agx_register(0, half_operand ? AGX_SIZE_16 : AGX_SIZE_32));
   agx_index c = agx_mov_imm(b, 32, fui(5.15625));
   agx_index out = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *add = constant_first ? agx_fadd_to(b, out, c, x)
                                   : agx_fadd_to(b, out, x, c);
   agx_unit_test(b, out);

   agx_opt_compact_constants(b->shader);

   const agx_index read = add->src[constant_first ? 0 : 1];
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         EXPECT_EQ(I->dest[0].size, read.size);
   }
   return read.size;
}

TEST_F(CompactConstants, Agx3HalfAddKeepsWordConstant)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (bool constant_first : {false, true}) {
         EXPECT_EQ(compacted_constant_size(mem_ctx, enc, true, constant_first),
                   AGX_SIZE_32)
            << enc << " " << constant_first;
      }
   }
}

TEST_F(CompactConstants, Agx3WordAddCompactsConstant)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (bool constant_first : {false, true}) {
         EXPECT_EQ(compacted_constant_size(mem_ctx, enc, false, constant_first),
                   AGX_SIZE_16)
            << enc << " " << constant_first;
      }
   }
}

TEST_F(CompactConstants, Agx3ModifiedSrsqrtKeepsWordConstant)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned mod = 0; mod <= 3; ++mod) {
         agx_builder *b = agx_test_builder(mem_ctx);
         agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
         key->dev.encoding = enc;
         b->shader->key = key;

         agx_index c = agx_mov_imm(b, 32, fui(5.15625f));
         c.abs = (mod & 1) != 0;
         c.neg = (mod & 2) != 0;
         agx_index out = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *step = agx_srsqrt_to(b, out, c);
         agx_unit_test(b, out);

         agx_opt_compact_constants(b->shader);
         EXPECT_EQ(step->src[0].size, mod ? AGX_SIZE_32 : AGX_SIZE_16)
            << enc << " mod=" << mod;
      }
   }
}

TEST_F(CompactConstants, PromoteConstantsPacksHalfIntoAlignmentHole)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX2;
   struct agx_shader_info info = {};
   b->shader->key = key;
   b->shader->out = &info;

   agx_index x16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index x32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   /* Priority order: h1 (3 uses) -> u0, w (2 uses) -> aligned to u2 (leaving
    * u1 as a 16-bit alignment hole), h2 (1 use) -> packs into u1 instead of
    * growing push_count/rodata.size_16 to 5. */
   agx_index h1 = agx_mov_imm(b, 16, 0x3c00);
   agx_index w = agx_mov_imm(b, 32, 0x41200000);
   agx_index h2 = agx_mov_imm(b, 16, 0x4000);

   agx_index a16 = agx_hadd(b, x16, h1);
   a16 = agx_hadd(b, a16, h1);
   a16 = agx_hadd(b, a16, h1);
   agx_index a32 = agx_fadd(b, x32, w);
   a32 = agx_fadd(b, a32, w);
   a16 = agx_hadd(b, a16, h2);
   agx_unit_test(b, a16);
   agx_unit_test(b, a32);

   agx_opt_promote_constants(b->shader);

   EXPECT_EQ(info.rodata.base_uniform, 0u);
   EXPECT_EQ(info.rodata.size_16, 4u);
   EXPECT_EQ(info.push_count, 4u);
   EXPECT_EQ(b->shader->rodata[0], 0x3c00u);
   EXPECT_EQ(b->shader->rodata[1], 0x4000u);
   uint32_t word_val = 0;
   memcpy(&word_val, &b->shader->rodata[2], sizeof(word_val));
   EXPECT_EQ(word_val, 0x41200000u);
}

TEST_F(CompactConstants, FastOutNonCompactableAndSingleBlockCfPasses)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->shader->key = key;

   /* Non-exact-f16 float immediate must stay 32-bit via the fast-out path. */
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index c = agx_mov_imm(b, 32, fui(0.33333334f));
   agx_index sum = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *add = agx_fadd_to(b, sum, x, c);
   agx_unit_test(b, sum);

   agx_opt_compact_constants(b->shader);
   EXPECT_EQ(add->src[1].size, AGX_SIZE_32);

   /* Single-block straight-line shader: CF opt passes must be clean no-ops. */
   agx_opt_empty_else(b->shader);
   agx_opt_break_if(b->shader);
   agx_opt_jmp_none(b->shader);

   unsigned jmps = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_JMP_EXEC_NONE ||
          I->op == AGX_OPCODE_JMP_EXEC_NONE_AFTER)
         jmps++;
   }
   EXPECT_EQ(jmps, 0u);
}

TEST_F(CompactConstants, PromoteConstantsOverInlineTableCapacity)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX2;
   struct agx_shader_info info = {};
   b->shader->key = key;
   b->shader->out = &info;

   /* >256 unique constants force const_table heap growth and heap flat array;
    * >1024 total SSA values also exercise heap values/ssa_to_entry/bitset. */
   const unsigned N = 300;
   agx_index acc = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index imm[N];
   for (unsigned i = 0; i < N; ++i)
      imm[i] = agx_mov_imm(b, 16, 0x3c00u + i);

   /* Give two late entries higher use counts to check sorting + first-use ties. */
   for (unsigned i = 0; i < N; ++i) {
      acc = agx_hadd(b, acc, imm[i]);
      acc = agx_hadd(b, acc, imm[i]);
      acc = agx_hadd(b, acc, imm[i]);
   }
   acc = agx_hadd(b, acc, imm[290]);
   acc = agx_hadd(b, acc, imm[290]);
   acc = agx_hadd(b, acc, imm[280]);
   agx_unit_test(b, acc);

   ASSERT_GT(b->shader->alloc, 1024u);
   agx_opt_promote_constants(b->shader);

   EXPECT_EQ(info.rodata.base_uniform, 0u);
   EXPECT_EQ(info.rodata.size_16, N);
   EXPECT_EQ(info.push_count, N);
   EXPECT_EQ(b->shader->rodata[0], 0x3c00u + 290u);
   EXPECT_EQ(b->shader->rodata[1], 0x3c00u + 280u);

   unsigned slot = 2;
   for (unsigned i = 0; i < N; ++i) {
      if (i == 290 || i == 280)
         continue;
      EXPECT_EQ(b->shader->rodata[slot], 0x3c00u + i) << "i=" << i;
      slot++;
   }
}

TEST_F(CompactConstants, LateM5FloatMixedWidthSubwordRodataReuse)
{
   /* Case 1: 32-bit constant placed first, then a 16-bit constant matching its
    * high half must still reuse rodata[1] when rodata started empty. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
      key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
      struct agx_shader_info info = {};
      b->shader->key = key;
      b->shader->out = &info;

      agx_index x32 = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index w = agx_mov_imm(b, 32, 0x41203c00u);
      agx_index h = agx_mov_imm(b, 16, 0x4120u);

      /* w: 3 uses * inv_size(2) = 6; h: 1 use * inv_size(4) = 4 -> w first. */
      agx_index a32 = agx_fadd(b, x32, w);
      a32 = agx_fadd(b, a32, w);
      a32 = agx_fadd(b, a32, w);
      agx_instr *add16 = agx_hadd_to(b, agx_temp(b->shader, AGX_SIZE_16), x16, h);
      agx_unit_test(b, a32);
      agx_unit_test(b, add16->dest[0]);

      agx_opt_promote_m5_float_constants(b->shader);

      EXPECT_EQ(info.rodata.base_uniform, 0u);
      EXPECT_EQ(info.rodata.size_16, 2u);
      EXPECT_EQ(info.push_count, 2u);
      EXPECT_EQ(add16->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add16->src[1].value, 1u);
   }

   /* Case 2: two 16-bit constants placed first, then a 32-bit constant whose
    * two halves match them must reuse rodata[0..1] (cross-width widening). */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
      key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
      struct agx_shader_info info = {};
      b->shader->key = key;
      b->shader->out = &info;

      agx_index x32 = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x16 = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index h0 = agx_mov_imm(b, 16, 0x3c00u);
      agx_index h1 = agx_mov_imm(b, 16, 0x4120u);
      agx_index w = agx_mov_imm(b, 32, 0x41203c00u);

      /* h0: priority 12, h1: priority 8, w: priority 2 -> h0, h1, w. */
      agx_index a16 = agx_hadd(b, x16, h0);
      a16 = agx_hadd(b, a16, h0);
      a16 = agx_hadd(b, a16, h0);
      a16 = agx_hadd(b, a16, h1);
      a16 = agx_hadd(b, a16, h1);
      agx_instr *add32 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x32, w);
      agx_unit_test(b, a16);
      agx_unit_test(b, add32->dest[0]);

      agx_opt_promote_m5_float_constants(b->shader);

      EXPECT_EQ(info.rodata.base_uniform, 0u);
      EXPECT_EQ(info.rodata.size_16, 2u);
      EXPECT_EQ(info.push_count, 2u);
      EXPECT_EQ(add32->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add32->src[1].value, 0u);
   }

   /* Case 3: 64-bit constant in Pass-1 rodata reused by both 32-bit and 16-bit
    * sub-word loads in late_m5_float without growing rodata. */
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
      key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
      struct agx_shader_info info = {};
      b->shader->key = key;
      b->shader->out = &info;

      agx_index off = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index x16 = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index addr64 = agx_mov_imm(b, 64, 0x41203c003f800000ull);
      agx_index loaded = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, loaded, addr64, off, AGX_FORMAT_I32, 0x1, 0, false);
      agx_unit_test(b, loaded);

      agx_opt_promote_constants(b->shader);
      ASSERT_EQ(info.rodata.base_uniform, 0u);
      ASSERT_EQ(info.rodata.size_16, 4u);

      agx_index w_lo = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index h_hi = agx_mov_imm(b, 16, 0x4120u);
      agx_instr *add32 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x32, w_lo);
      agx_instr *add16 = agx_hadd_to(b, agx_temp(b->shader, AGX_SIZE_16), x16, h_hi);
      agx_unit_test(b, add32->dest[0]);
      agx_unit_test(b, add16->dest[0]);

      agx_opt_promote_m5_float_constants(b->shader);

      EXPECT_EQ(info.rodata.size_16, 4u);
      EXPECT_EQ(info.push_count, 4u);
      EXPECT_EQ(add32->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add32->src[1].value, 0u);
      EXPECT_EQ(add16->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add16->src[1].value, 3u);
   }
}

TEST_F(CompactConstants, LateM5FloatReusesPass1Rodata)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   struct agx_shader_info info = {};
   b->shader->key = key;
   b->shader->out = &info;

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index c1 = agx_mov_imm(b, 32, fui(1.5f));
   agx_index c2 = agx_mov_imm(b, 32, fui(2.5f));
   agx_instr *i1 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x, c1);
   agx_instr *i2 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), i1->dest[0], c2);
   agx_unit_test(b, i2->dest[0]);

   agx_opt_promote_constants(b->shader);
   ASSERT_EQ(info.rodata.base_uniform, 0u);
   ASSERT_EQ(info.rodata.size_16, 4u);
   ASSERT_EQ(i1->src[1].type, AGX_INDEX_UNIFORM);
   const unsigned c1_uniform = i1->src[1].value;

   /* Late pass introduces a fresh MOV_IMM matching Pass-1 c1 plus a new c3. */
   agx_index c1_late = agx_mov_imm(b, 32, fui(1.5f));
   agx_index c3_late = agx_mov_imm(b, 32, fui(3.5f));
   agx_instr *i3 =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), i2->dest[0], c1_late);
   agx_instr *i4 =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), i3->dest[0], c3_late);
   agx_unit_test(b, i4->dest[0]);

   agx_opt_promote_m5_float_constants(b->shader);

   EXPECT_EQ(info.rodata.base_uniform, 0u);
   EXPECT_EQ(info.rodata.size_16, 6u);
   EXPECT_EQ(info.push_count, 6u);
   EXPECT_EQ(i3->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(i3->src[1].value, c1_uniform);
   EXPECT_EQ(i4->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(i4->src[1].value, 4u);
}

TEST_F(CompactConstants, PromoteConstantsRejectsNarrowSlotInAgx3bIcmpsel)
{
   /* AGX3B ICMPSEL with two immediate comparands: gather picks src[1]
    * (w_other, which does not fit in the remaining 2 uniform halves), while
    * src[0] (32-bit 0x00000000) shares its 64-bit key with a 16-bit 0x0000
    * entry packed at even u510 beside 0x3c00 at u511. Apply must NOT promote
    * src[0] to u510..u511 (which holds 0x3c000000, not 0x00000000). */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   struct agx_shader_info info = {};
   info.push_count = 510;
   b->shader->key = key;
   b->shader->out = &info;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index x16 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index y16 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index r0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index r1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index h_zero = agx_mov_imm(b, 16, 0x0000u);
   agx_index h_hi = agx_mov_imm(b, 16, 0x3c00u);
   agx_index w_zero = agx_mov_imm(b, 32, 0x00000000u);
   agx_index w_other = agx_mov_imm(b, 32, 0x12345678u);

   agx_index a16 = x16;
   for (unsigned i = 0; i < 3; ++i)
      a16 = agx_fcmpsel(b, a16, y16, h_zero, y16, AGX_FCOND_LT);
   for (unsigned i = 0; i < 2; ++i)
      a16 = agx_fcmpsel(b, a16, y16, h_hi, y16, AGX_FCOND_LT);
   agx_instr *isel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    w_zero, w_other, r0, r1, AGX_ICOND_UEQ);
   agx_unit_test(b, a16);
   agx_unit_test(b, isel->dest[0]);

   agx_opt_promote_constants(b->shader);

   ASSERT_EQ(info.rodata.base_uniform, 510u);
   ASSERT_EQ(b->shader->rodata[0], 0x0000u);
   ASSERT_EQ(b->shader->rodata[1], 0x3c00u);
   if (isel->src[0].type == AGX_INDEX_UNIFORM) {
      unsigned off = isel->src[0].value - info.rodata.base_uniform;
      ASSERT_LE(off + 2u, info.rodata.size_16);
      uint32_t actual = 0;
      memcpy(&actual, &b->shader->rodata[off], sizeof(actual));
      EXPECT_EQ(actual, 0x00000000u);
   }
}

TEST_F(CompactConstants, PromoteConstantsRejectsNarrowSlotInAgx3cIcmpsel)
{
   /* AGX3C (M5) ICMPSEL with two immediate comparands: gather masks off src[0]
    * when both cmp0 and cmp1 are immediate (m5_isel_best_mask), so src[0]
    * (32-bit 0x00000000) is not recorded with align_16=2. Fill u0..u1 with
    * high-priority 16-bit 0x0000 and 0x3c00 and u2..u511 with higher-priority
    * 32-bit constants so src[1] does not fit. Apply must NOT promote src[0]
    * onto the 16-bit 0x0000 slot at u0 beside 0x3c00 at u1. */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   struct agx_shader_info info = {};
   b->shader->key = key;
   b->shader->out = &info;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index r0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index r1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index h_zero = agx_mov_imm(b, 16, 0x0000u);
   agx_index h_hi = agx_mov_imm(b, 16, 0x3c00u);
   agx_index w_zero = agx_mov_imm(b, 32, 0x00000000u);
   agx_index w_other = agx_mov_imm(b, 32, 0x12345678u);

   agx_index acc32 = r0;
   for (unsigned i = 0; i < 3; ++i)
      acc32 = agx_ffma(b, acc32, h_zero, r1);
   for (unsigned i = 0; i < 2; ++i)
      acc32 = agx_ffma(b, acc32, h_hi, r1);

   for (unsigned i = 0; i < 255; ++i) {
      agx_index filler = agx_mov_imm(b, 32, 0x3f800000u + i);
      acc32 = agx_fadd(b, acc32, filler);
      acc32 = agx_fadd(b, acc32, filler);
   }

   agx_instr *isel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    w_zero, w_other, r0, r1, AGX_ICOND_UEQ);
   agx_unit_test(b, acc32);
   agx_unit_test(b, isel->dest[0]);

   agx_opt_promote_constants(b->shader);

   ASSERT_EQ(info.rodata.base_uniform, 0u);
   ASSERT_EQ(b->shader->rodata[0], 0x0000u);
   ASSERT_EQ(b->shader->rodata[1], 0x3c00u);
   for (unsigned s = 0; s < 2; ++s) {
      if (isel->src[s].type == AGX_INDEX_UNIFORM) {
         unsigned off = isel->src[s].value - info.rodata.base_uniform;
         ASSERT_LE(off + 2u, info.rodata.size_16);
         uint32_t actual = 0;
         memcpy(&actual, &b->shader->rodata[off], sizeof(actual));
         EXPECT_EQ(actual, 0x00000000u) << "s=" << s;
      }
   }
}

TEST_F(CompactConstants, PromoteConstantsRejectsNarrowSlotFor64BitRead)
{
   /* AGX3B / AGX3C with push_count=2 (2-mod-4): a 64-bit constant
    * 0x0000000000000000 rejected at probe_uniform=2 must NOT promote onto a
    * 32-bit 0x00000000 entry placed at 4-aligned u4 beside 0x40000000 at u6. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_shader_key *key = rzalloc(mem_ctx, agx_shader_key);
      key->dev.encoding = enc;
      struct agx_shader_info info = {};
      info.push_count = 2;
      b->shader->key = key;
      b->shader->out = &info;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x32 = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index off = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index w_first = agx_mov_imm(b, 32, 0x3f800000u);
      agx_index w_zero = agx_mov_imm(b, 32, 0x00000000u);
      agx_index w_after = agx_mov_imm(b, 32, 0x40000000u);
      agx_index addr64 = agx_mov_imm(b, 64, 0x0000000000000000ull);

      agx_index a32 = agx_fadd(b, x32, w_first);
      a32 = agx_fadd(b, a32, w_first);
      a32 = agx_fadd(b, a32, w_first);
      a32 = agx_fadd(b, a32, w_zero);
      a32 = agx_fadd(b, a32, w_zero);
      a32 = agx_fadd(b, a32, w_after);
      agx_instr *ld = agx_device_load_to(
         b, agx_temp(b->shader, AGX_SIZE_32), addr64, off, AGX_FORMAT_I32,
         0x1, 0, false);
      agx_unit_test(b, a32);
      agx_unit_test(b, ld->dest[0]);

      agx_opt_promote_constants(b->shader);

      ASSERT_EQ(info.rodata.base_uniform, 2u);
      if (ld->src[0].type == AGX_INDEX_UNIFORM) {
         unsigned uoff = ld->src[0].value - info.rodata.base_uniform;
         ASSERT_LE(uoff + 4u, info.rodata.size_16);
         uint64_t actual = 0;
         memcpy(&actual, &b->shader->rodata[uoff], sizeof(actual));
         EXPECT_EQ(actual, 0x0000000000000000ull) << "enc=" << enc;
      }
   }
}
