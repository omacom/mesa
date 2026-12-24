/* SPDX-License-Identifier: MIT */
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"

static unsigned
count_uniform_copies(agx_context *ctx, unsigned uniform)
{
   unsigned count = 0;
   agx_foreach_instr_global(ctx, I) {
      count += I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM &&
               I->src[0].value == uniform;
   }
   return count;
}

TEST(PressureCSE, SharesOverlappingCopies)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index a = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index c = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_instr *use_a = agx_unit_test(b, a);
   agx_instr *use_c = agx_unit_test(b, c);
   agx_opt_cse_pressure(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 1u);
   EXPECT_TRUE(agx_is_equiv(use_a->src[0], use_c->src[0]));
   ralloc_free(mem);
}

TEST(PressureCSE, PreservesCopiesAcrossFullPressureGap)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_index x = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
   agx_index y = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_unit_test(b, x);
   agx_unit_test(b, y);
   agx_index next = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index last = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_instr *use_next = agx_unit_test(b, next);
   agx_instr *use_last = agx_unit_test(b, last);
   agx_opt_cse_pressure(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 2u);
   EXPECT_TRUE(agx_is_equiv(use_next->src[0], use_last->src[0]));
   ralloc_free(mem);
}

TEST(PressureCSE, DoesNotExtendLifetimesIntoPressureHeadroom)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(10, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_index x = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_index y = agx_mov(b, agx_uniform(14, AGX_SIZE_32));
   agx_index z = agx_mov(b, agx_uniform(16, AGX_SIZE_32));
   agx_unit_test(b, x);
   agx_unit_test(b, y);
   agx_unit_test(b, z);
   agx_opt_cse_pressure(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 2u);
   ralloc_free(mem);
}

TEST(PressureCSE, PreservesIndependentBlockDefinitions)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_block *block = agx_test_block(b->shader);
   b->cursor = agx_after_block(block);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_opt_cse_pressure(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 2u);
   ralloc_free(mem);
}

static unsigned
peak_pressure(agx_context *ctx)
{
   std::vector<unsigned> first(ctx->alloc, ~0u), last(ctx->alloc, 0),
      width(ctx->alloc, 0);
   unsigned position = 0;
   agx_foreach_instr_global(ctx, I) {
      ++position;
      agx_foreach_ssa_dest(I, d) {
         first[I->dest[d].value] = position;
         width[I->dest[d].value] = agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s)
         last[I->src[s].value] = position;
   }
   unsigned peak = 0;
   for (unsigned p = 1; p <= position; ++p) {
      unsigned live = 0;
      for (unsigned v = 0; v < ctx->alloc; ++v)
         if (first[v] <= p && p <= last[v])
            live += width[v];
      peak = MAX2(peak, live);
   }
   return peak;
}

static std::vector<unsigned>
observe_uniforms(agx_context *ctx)
{
   std::vector<unsigned> values(ctx->alloc, ~0u), observed;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV) {
         EXPECT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
         values[I->dest[0].value] = I->src[0].value;
      } else if (I->op == AGX_OPCODE_UNIT_TEST) {
         observed.push_back(values[I->src[0].value]);
      }
   }
   return observed;
}

TEST(PressureCSE, RandomizedValuesAndPressureInvariant)
{
   for (unsigned seed = 1; seed <= 128; ++seed) {
      SCOPED_TRACE(seed);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      std::vector<agx_index> values;
      unsigned state = seed;
      auto random = [&state]() {
         state = state * 1664525u + 1013904223u;
         return state;
      };
      for (unsigned i = 0; i < 64; ++i) {
         auto size = random() & 1 ? AGX_SIZE_16 : AGX_SIZE_32;
         values.push_back(agx_mov(b, agx_uniform(2 * (random() % 8), size)));
         if (random() & 3)
            agx_unit_test(b, values[random() % values.size()]);
      }
      for (unsigned i = 0; i < 32; ++i)
         agx_unit_test(b, values[random() % values.size()]);
      auto expected = observe_uniforms(b->shader);
      unsigned pressure = peak_pressure(b->shader);
      agx_opt_cse_pressure(b->shader);
      agx_dce(b->shader, true);
      EXPECT_EQ(observe_uniforms(b->shader), expected);
      EXPECT_LE(peak_pressure(b->shader), pressure);
      ralloc_free(mem);
   }
}

TEST(PressureCSE, ReplacementRangesStayWithinTheirBlock)
{
   for (unsigned gap : {0u, 31u, 4095u}) {
      for (bool empty_middle : {false, true}) {
         SCOPED_TRACE(gap);
         SCOPED_TRACE(empty_middle);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_block *first =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_index a = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
         agx_index c = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
         agx_instr *local_c = agx_unit_test(b, c);
         b->shader->alloc += gap;
         agx_index d = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
         agx_index e = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
         agx_instr *local_e = agx_unit_test(b, e);

         agx_block *next = agx_test_block(b->shader);
         first->successors[0] = next;
         util_dynarray_append(&next->predecessors, first);
         if (empty_middle) {
            agx_block *last = agx_test_block(b->shader);
            next->successors[0] = last;
            util_dynarray_append(&last->predecessors, next);
            next = last;
         }
         b->cursor = agx_after_block(next);
         agx_instr *external_c = agx_unit_test(b, c);
         agx_instr *external_e = agx_unit_test(b, e);

         agx_opt_cse(b->shader);
         EXPECT_TRUE(agx_is_equiv(local_c->src[0], a));
         EXPECT_TRUE(agx_is_equiv(local_e->src[0], d));
         EXPECT_TRUE(agx_is_equiv(external_c->src[0], c));
         EXPECT_TRUE(agx_is_equiv(external_e->src[0], e));
         ralloc_free(mem);
      }
   }
}

TEST(PressureCSE, ReplacementKeyZeroAndRepeatedEmptyBlocks)
{
   for (unsigned gap : {0u, 31u, 4095u}) {
      for (bool pressure : {false, true}) {
         SCOPED_TRACE(gap);
         SCOPED_TRACE(pressure);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_block *last =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_index c = agx_temp(b->shader, AGX_SIZE_32);
         agx_index a = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
         agx_mov_to(b, c, agx_uniform(8, AGX_SIZE_32));
         agx_unit_test(b, a);
         agx_instr *local_c = agx_unit_test(b, c);
         b->shader->alloc += gap;
         agx_index d = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
         agx_index e = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
         agx_unit_test(b, d);
         agx_instr *local_e = agx_unit_test(b, e);

         for (unsigned n = 0; n < 3; ++n) {
            agx_block *next = agx_test_block(b->shader);
            last->successors[0] = next;
            util_dynarray_append(&next->predecessors, last);
            last = next;
         }
         b->cursor = agx_after_block(last);
         agx_instr *external_c = pressure ? NULL : agx_unit_test(b, c);
         agx_instr *external_e = pressure ? NULL : agx_unit_test(b, e);
         agx_index f = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
         agx_index g = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
         agx_unit_test(b, f);
         agx_instr *local_g = agx_unit_test(b, g);

         if (pressure)
            agx_opt_cse_pressure(b->shader);
         else
            agx_opt_cse(b->shader);
         EXPECT_TRUE(agx_is_equiv(local_c->src[0], a));
         EXPECT_TRUE(agx_is_equiv(local_e->src[0], d));
         EXPECT_TRUE(agx_is_equiv(local_g->src[0], f));
         if (!pressure) {
            EXPECT_TRUE(agx_is_equiv(external_c->src[0], c));
            EXPECT_TRUE(agx_is_equiv(external_e->src[0], e));
         }
         ralloc_free(mem);
      }
   }
}

TEST(PressureCSE, BoundedSharesCopiesBelowThePeak)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index x = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_index y = agx_mov(b, agx_uniform(14, AGX_SIZE_32));
   agx_index z = agx_mov(b, agx_uniform(16, AGX_SIZE_32));
   agx_unit_test(b, x);
   agx_unit_test(b, y);
   agx_unit_test(b, z);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(10, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   unsigned pressure = peak_pressure(b->shader);
   agx_opt_cse_bounded(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 1u);
   EXPECT_LE(peak_pressure(b->shader), pressure);
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedKeepsCopiesAcrossThePeak)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_index x = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_index y = agx_mov(b, agx_uniform(14, AGX_SIZE_32));
   agx_unit_test(b, x);
   agx_unit_test(b, y);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_opt_cse_bounded(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 2u);
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedRandomizedValuesAndPressureInvariant)
{
   for (unsigned seed = 1; seed <= 128; ++seed) {
      SCOPED_TRACE(seed);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      std::vector<agx_index> values;
      unsigned state = seed;
      auto random = [&state]() {
         state = state * 1664525u + 1013904223u;
         return state;
      };
      for (unsigned i = 0; i < 64; ++i) {
         auto size = random() & 1 ? AGX_SIZE_16 : AGX_SIZE_32;
         values.push_back(agx_mov(b, agx_uniform(2 * (random() % 8), size)));
         if (random() & 3)
            agx_unit_test(b, values[random() % values.size()]);
      }
      for (unsigned i = 0; i < 32; ++i)
         agx_unit_test(b, values[random() % values.size()]);
      auto expected = observe_uniforms(b->shader);
      unsigned pressure = peak_pressure(b->shader);
      agx_opt_cse_bounded(b->shader);
      agx_dce(b->shader, true);
      EXPECT_EQ(observe_uniforms(b->shader), expected);
      EXPECT_LE(peak_pressure(b->shader), pressure);
      ralloc_free(mem);
   }
}

TEST(PressureCSE, BoundedMultiBlockPressureReuse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *b0 = list_first_entry(&b->shader->blocks, agx_block, link);

   /* Block 0 establishes a high global pressure peak (4 x 32-bit = 8 halves). */
   agx_index p0 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index p1 = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_index p2 = agx_mov(b, agx_uniform(4, AGX_SIZE_32));
   agx_index p3 = agx_mov(b, agx_uniform(6, AGX_SIZE_32));
   agx_unit_test(b, p0);
   agx_unit_test(b, p1);
   agx_unit_test(b, p2);
   agx_unit_test(b, p3);

   /* Block 1 has low pressure, so extending uniform 8 across uniform 10 fits
    * strictly under block 0's peak. */
   agx_block *b1 = agx_test_block(b->shader);
   b0->successors[0] = b1;
   util_dynarray_append(&b1->predecessors, b0);
   b->cursor = agx_after_block(b1);
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(10, AGX_SIZE_32)));
   agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));

   /* Block 2 reaches the global peak between two copies of uniform 12, so it
    * must not merge them across the peak. */
   agx_block *b2 = agx_test_block(b->shader);
   b1->successors[0] = b2;
   util_dynarray_append(&b2->predecessors, b1);
   b->cursor = agx_after_block(b2);
   agx_unit_test(b, agx_mov(b, agx_uniform(12, AGX_SIZE_32)));
   agx_index q0 = agx_mov(b, agx_uniform(14, AGX_SIZE_32));
   agx_index q1 = agx_mov(b, agx_uniform(16, AGX_SIZE_32));
   agx_index q2 = agx_mov(b, agx_uniform(18, AGX_SIZE_32));
   agx_index q3 = agx_mov(b, agx_uniform(20, AGX_SIZE_32));
   agx_unit_test(b, q0);
   agx_unit_test(b, q1);
   agx_unit_test(b, q2);
   agx_unit_test(b, q3);
   agx_unit_test(b, agx_mov(b, agx_uniform(12, AGX_SIZE_32)));

   agx_opt_cse_bounded(b->shader);
   agx_dce(b->shader, true);
   EXPECT_EQ(count_uniform_copies(b->shader, 8), 1u);
   EXPECT_EQ(count_uniform_copies(b->shader, 12), 2u);
   ralloc_free(mem);
}

/* Note: the incremental-vs-reference delta cross-check inside
 * agx_pressure_schedule() is compiled under #ifndef NDEBUG, so this test
 * verifies exact delta equivalence in assert builds and non-regressing peak
 * pressure in both assert and release builds. */
TEST(PressureSchedule, IncrementalDeltaMatchesWithDuplicateModifierSources)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->key = &key;

   /* Build an interleaved high-pressure sequence that also exercises same-SSA
    * operands with different float modifiers (fadd x, -x), which are not
    * agx_is_equiv duplicates. */
   agx_index a = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index c = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_index d = agx_mov(b, agx_uniform(4, AGX_SIZE_32));
   agx_index e = agx_mov(b, agx_uniform(6, AGX_SIZE_32));
   agx_index s0 = agx_fadd(b, a, agx_neg(a));
   agx_index s1 = agx_fadd(b, c, c);
   agx_index s2 = agx_fmul(b, d, agx_abs(d));
   agx_index s3 = agx_fadd(b, s0, e);
   agx_index s4 = agx_fadd(b, s1, s2);
   agx_index out = agx_fadd(b, s3, s4);
   agx_unit_test(b, out);

   unsigned before = peak_pressure(b->shader);
   agx_pressure_schedule(b->shader);
   EXPECT_LE(peak_pressure(b->shader), before);
   ralloc_free(mem);
}

#ifndef NDEBUG
TEST(PressureSchedule, DoesNotRetainPreviousDags)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->key = &key;
   agx_index x = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   for (unsigned i = 0; i < 128; ++i)
      x = agx_fadd(b, x, x);
   agx_unit_test(b, x);

   agx_pressure_schedule(b->shader);
   const size_t retained = ralloc_total_size(b->shader);
   agx_pressure_schedule(b->shader);
   EXPECT_EQ(ralloc_total_size(b->shader), retained);
   ralloc_free(mem);
}
#endif

static void
check_fixed_suffix_pressure(bool branch)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->key = &key;

   /* Both sums share a.  Ignoring suffix uses makes the scheduler sink the
    * definition of x past the second sum.  Then a, c, that sum and x are
    * live together approaching the first sum instead of just a, x and c.
    */
   agx_index a = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index x = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_index c = agx_mov(b, agx_uniform(4, AGX_SIZE_32));
   agx_index first = agx_fadd(b, a, x);
   agx_index second = agx_fadd(b, a, c);

   if (branch) {
      /* Only first is live out. The comparison also needs c and second. */
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(agx_start_block(b->shader), exit);
      agx_if_fcmp(b, c, second, 1, AGX_FCOND_LT, false, exit);
      b->cursor = agx_after_block(exit);
      agx_pop_exec(b, 1);
      agx_export(b, first, 10);
   } else {
      agx_export(b, c, 8);
      agx_export(b, first, 10);
      agx_export(b, second, 12);
   }
   agx_stop(b);

   /* peak_pressure includes both sources and the result of an add. */
   EXPECT_EQ(peak_pressure(b->shader), 8u);
   agx_pressure_schedule(b->shader);
   EXPECT_LE(peak_pressure(b->shader), 8u);
   ralloc_free(mem);
}

TEST(PressureSchedule, AccountsForFixedExportUses)
{
   check_fixed_suffix_pressure(false);
}

TEST(PressureSchedule, AccountsForFixedBranchUses)
{
   check_fixed_suffix_pressure(true);
}

TEST(RegisterAllocate, FindRegsSimpleWordBoundaryMasks)
{
   auto ref_find = [](const BITSET_WORD *used, unsigned count, unsigned align,
                      unsigned minimum, unsigned limit, unsigned *out) -> bool {
      unsigned start = ALIGN_POT(minimum, align);
      for (unsigned reg = start; reg + count <= limit; reg += align) {
         if (!BITSET_TEST_COUNT(used, reg, count)) {
            *out = reg;
            return true;
         }
      }
      return false;
   };

   const BITSET_WORD patterns[][3] = {
      {0x00000000u, 0x00000000u, 0x00000000u},
      {0xffffffffu, 0x00000000u, 0xffffffffu},
      {0x7fffffffu, 0xffffffffu, 0x7fffffffu}, /* only bit 31 free in word 0/2 */
      {0x0000ffffu, 0xffff0000u, 0x00010000u}, /* align-16 half-word boundaries */
      {0x00010001u, 0x80008000u, 0x00000000u}, /* single bit blocks each 16-slot */
      {0x55555555u, 0xaaaaaaaau, 0xf0f0f0f0u},
      {0x80000001u, 0x00008000u, 0x00010000u},
   };
   const unsigned aligns[] = {1, 2, 4, 8, 16};
   const unsigned minimums[] = {0, 1, 7, 15, 16, 17, 30, 31, 32, 33, 48, 63};
   const unsigned limits[] = {16, 31, 32, 33, 47, 48, 63, 64, 80, 96};

   for (const auto &pat : patterns) {
      BITSET_DECLARE(used, 96);
      used[0] = pat[0];
      used[1] = pat[1];
      used[2] = pat[2];

      for (unsigned align : aligns) {
         for (unsigned min : minimums) {
            for (unsigned lim : limits) {
               unsigned got = 0xdeadbeefu, ref = 0xdeadbeefu;
               bool ok = agx_ra_find_regs_simple(used, align, align, min, lim,
                                                 &got);
               bool ref_ok = ref_find(used, align, align, min, lim, &ref);
               ASSERT_EQ(ok, ref_ok)
                  << "align=" << align << " min=" << min << " lim=" << lim;
               if (ok) {
                  ASSERT_EQ(got, ref)
                     << "align=" << align << " min=" << min << " lim=" << lim;
               }
            }
         }
      }

      /* Also check the count != align fallback path across word boundaries. */
      for (unsigned min : {0u, 15u, 30u, 31u, 32u}) {
         for (unsigned lim : {32u, 35u, 64u, 96u}) {
            unsigned got = 0xdeadbeefu, ref = 0xdeadbeefu;
            bool ok = agx_ra_find_regs_simple(used, 3, 2, min, lim, &got);
            bool ref_ok = ref_find(used, 3, 2, min, lim, &ref);
            ASSERT_EQ(ok, ref_ok) << "count=3 align=2 min=" << min << " lim=" << lim;
            if (ok)
               ASSERT_EQ(got, ref);
         }
      }
   }
}

TEST(PressureCSE, NormfltDistinguishesFormatAndChannels)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index src = agx_preload(b, agx_register(0, AGX_SIZE_16));

   agx_index u8_pair_a = agx_temp(b->shader, AGX_SIZE_16);
   u8_pair_a.channels_m1 = 1;
   agx_normflt_agx3_to(b, u8_pair_a, src, AGX_FORMAT_U8NORM);

   agx_index u8_pair_b = agx_temp(b->shader, AGX_SIZE_16);
   u8_pair_b.channels_m1 = 1;
   agx_normflt_agx3_to(b, u8_pair_b, src, AGX_FORMAT_U8NORM);

   agx_index s8_pair = agx_temp(b->shader, AGX_SIZE_16);
   s8_pair.channels_m1 = 1;
   agx_normflt_agx3_to(b, s8_pair, src, AGX_FORMAT_S8NORM);

   agx_index u8_scalar = agx_temp(b->shader, AGX_SIZE_16);
   u8_scalar.channels_m1 = 0;
   agx_normflt_agx3_to(b, u8_scalar, src, AGX_FORMAT_U8NORM);

   agx_instr *use_a = agx_unit_test(b, u8_pair_a);
   agx_instr *use_b = agx_unit_test(b, u8_pair_b);
   agx_instr *use_s8 = agx_unit_test(b, s8_pair);
   agx_instr *use_scalar = agx_unit_test(b, u8_scalar);

   agx_opt_cse(b->shader);
   agx_dce(b->shader, true);

   /* Identical normflt ops merge; differing format or channels_m1 stay distinct. */
   EXPECT_TRUE(agx_is_equiv(use_a->src[0], use_b->src[0]));
   EXPECT_FALSE(agx_is_equiv(use_a->src[0], use_s8->src[0]));
   EXPECT_FALSE(agx_is_equiv(use_a->src[0], use_scalar->src[0]));

   unsigned normflt_count = 0;
   agx_foreach_instr_global(b->shader, I)
      normflt_count += I->op == AGX_OPCODE_NORMFLT_AGX3;
   EXPECT_EQ(normflt_count, 3u);
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedCapHandlesMemoryOpsAndDemandCeiling)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index s = agx_preload(b, agx_register(0, AGX_SIZE_32));

   /* Two distinct spill stores of the same GPR must never CSE. */
   agx_index m0 = agx_temp(b->shader, AGX_SIZE_32);
   m0.memory = true;
   agx_index m1 = agx_temp(b->shader, AGX_SIZE_32);
   m1.memory = true;
   agx_mov_to(b, m0, s);
   agx_mov_to(b, m1, s);

   /* Two identical fills in a low-pressure region merge when below cap (6h). */
   agx_index f0 = agx_mov(b, m0);
   agx_unit_test(b, f0);
   agx_index mid = agx_mov_imm(b, 32, 0x11111111u);
   agx_unit_test(b, mid);
   agx_index f1 = agx_mov(b, m0);
   agx_unit_test(b, f1);

   /* Two identical constants separated by a 6h peak must not merge under cap=6. */
   agx_index k0 = agx_mov_imm(b, 32, 0x22222222u);
   agx_unit_test(b, k0);
   agx_index p0 = agx_mov_imm(b, 32, 0x33333333u);
   agx_index p1 = agx_mov_imm(b, 32, 0x44444444u);
   agx_index p2 = agx_mov_imm(b, 32, 0x55555555u);
   agx_unit_test(b, p0);
   agx_unit_test(b, p1);
   agx_unit_test(b, p2);
   agx_index k1 = agx_mov_imm(b, 32, 0x22222222u);
   agx_unit_test(b, k1);

   /* Keep m1 live so DCE does not drop the second store. */
   agx_unit_test(b, agx_mov(b, m1));

   EXPECT_TRUE(agx_opt_cse_bounded_cap(b->shader, 6));
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 6u);

   unsigned stores = 0, fills_m0 = 0, k22 = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
         stores++;
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory &&
          I->src[0].value == m0.value)
         fills_m0++;
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x22222222u)
         k22++;
   }
   EXPECT_EQ(stores, 2u);
   EXPECT_EQ(fills_m0, 1u);
   EXPECT_EQ(k22, 2u);
   ralloc_free(mem);
}

static agx_index
test_vec(agx_builder *b, enum agx_size size, unsigned n, uint32_t base)
{
   agx_index v = agx_vec_temp(b->shader, size, n);
   agx_instr *collect = agx_collect_to(b, v, n);
   for (unsigned i = 0; i < n; ++i)
      collect->src[i] = agx_mov_imm(b, agx_size_align_16(size) * 16, base + i);
   return v;
}

/* Two accumulating matmad16_agx3 with the same accumulator each overwrite
 * their own copy of it (agx_lower_agx3_matrix_sources()). The post-spill CSE
 * must keep both copies: merged, the first matmad16 would overwrite a value
 * the second one still reads, and RA refuses the shader (M5 J813,
 * matrixmuladd_stride0 floate4m3_float32 tensorlayout). */
TEST(PressureCSE, BoundedCapKeepsMatmad16AccumulatorCopies)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index acc = test_vec(b, AGX_SIZE_32, 8, 0x100);
   agx_index a0 = test_vec(b, AGX_SIZE_16, 8, 0x200);
   agx_index a1 = test_vec(b, AGX_SIZE_16, 8, 0x300);
   agx_index mb = test_vec(b, AGX_SIZE_16, 8, 0x400);

   agx_index t0 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_index t1 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_mov_to(b, t0, acc);
   agx_mov_to(b, t1, acc);
   agx_index r0 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_index r1 = agx_vec_temp(b->shader, AGX_SIZE_32, 8);
   agx_instr *m0 = agx_matmad16_agx3_to(b, r0, a0, mb, t0, 0x11);
   agx_instr *m1 = agx_matmad16_agx3_to(b, r1, a1, mb, t1, 0x11);
   agx_unit_test(b, r0);
   agx_unit_test(b, r1);

   agx_opt_cse_bounded_cap(b->shader, 256);
   EXPECT_FALSE(agx_is_equiv(m0->src[2], m1->src[2]));

   unsigned copies = 0;
   agx_foreach_instr_global(b->shader, I) {
      copies += I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_NORMAL &&
                I->src[0].value == acc.value;
   }
   EXPECT_EQ(copies, 2u);
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedCapRespectsUniformWritesTexStagingAndMultiDest)
{
   /* 1. uniforms_written blocks CSE of uniform reads, and staged texture-coord
    *    producers must never CSE. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->uniforms_written = true;

      agx_index u0 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_index u1 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_unit_test(b, u0);
      agx_unit_test(b, u1);

      agx_index c0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *st0 = agx_mov_imm_to(b, c0, 0x3f800000u);
      st0->agx3_tex_coord_stage = true;
      agx_index c1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *st1 = agx_mov_imm_to(b, c1, 0x3f800000u);
      st1->agx3_tex_coord_stage = true;
      agx_unit_test(b, c0);
      agx_unit_test(b, c1);

      EXPECT_FALSE(agx_opt_cse_bounded_cap(b->shader, 16));
      EXPECT_EQ(count_uniform_copies(b->shader, 8), 2u);
      ralloc_free(mem);
   }

   /* 2. Extending both destinations of a 2-dest SPLIT checks their combined
    *    pressure (4h), not each destination (2h) in isolation. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index vec = agx_preload(b, agx_register(0, AGX_SIZE_32));
      vec.channels_m1 = 1;

      agx_instr *sp0 = agx_split(b, 2, vec);
      sp0->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp0->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, sp0->dest[0]);
      agx_unit_test(b, sp0->dest[1]);

      /* vec(4h) + mid(2h) = 6h at mid; extending one 2h dest would fit <= 8h,
       * but extending both (4h) would reach 10h > 8h. */
      agx_index mid = agx_mov_imm(b, 32, 0x77777777u);
      agx_unit_test(b, mid);

      agx_instr *sp1 = agx_split(b, 2, vec);
      sp1->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp1->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, sp1->dest[0]);
      agx_unit_test(b, sp1->dest[1]);

      EXPECT_FALSE(agx_opt_cse_bounded_cap(b->shader, 8));
      EXPECT_LE(agx_calc_register_demand(b->shader, false), 8u);
      ralloc_free(mem);
   }
}

TEST(PressureCSE, PostSpillRaMergesDuplicateRematerializedConstants)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_shader_info out = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   key.optional_spills = true;
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   /* Define a constant used by two repeatable ALU values v0 and v1. */
   agx_index s0 = agx_rcp(b, agx_uniform(0, AGX_SIZE_32));
   agx_index s1 = agx_rcp(b, agx_uniform(2, AGX_SIZE_32));
   agx_index k = agx_mov_imm(b, 32, 0x3f801234u);
   agx_index v0 = agx_fadd(b, s0, k);
   agx_index v1 = agx_fadd(b, s1, k);

   /* Exceed AGX3B's 192-half budget (208h > 192h) to trigger spilling:
    * spike[90] (180h) + s0/s1 (4h) = 184h fit in the spiller's working set,
    * while v0, v1, k, and cold[10] are evicted. */
   agx_index spike[90];
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      spike[i] = agx_rcp(b, agx_uniform(4 + 2 * (i % 60), AGX_SIZE_32));
   agx_index cold[10];
   for (unsigned i = 0; i < ARRAY_SIZE(cold); ++i)
      cold[i] = agx_rcp(b, agx_uniform(4 + 2 * ((i + 30) % 60), AGX_SIZE_32));
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      agx_unit_test(b, spike[i]);
   agx_unit_test(b, s0);
   agx_unit_test(b, s1);

   /* In the low-pressure tail, reloading v0 and v1 by repeat each rematerializes
    * k independently; post-spill bounded CSE collapses the duplicate MOV_IMM. */
   agx_unit_test(b, v0);
   agx_unit_test(b, v1);
   agx_unit_test(b, s0);
   agx_unit_test(b, s1);
   for (unsigned i = 0; i < ARRAY_SIZE(cold); ++i)
      agx_unit_test(b, cold[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned k_defs = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x3f801234u)
         k_defs++;
   }
   EXPECT_EQ(k_defs, 1u);
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedCapRespectsReservedRegisterBank)
{
   /* Reproduce the AGX3C 16-half reserved cube-scratch bank + coalescing split
    * case: before k0, a killed coalescing 4x32-bit (8h) split alongside 36
    * live 32-bit values (72h) has allocator demand 16 + 72 + 8 = 96h, while
    * unreserved CSE sees 72 + 8 + 8 = 88h (or 96h with 8h vec4 + 80h live).
    * Between k0 and k1, 40 live 32-bit values (80h) sit at 16 + 80 = 96h;
    * bounded CSE must account for the 16-half reserve and keep both immediates
    * so allocator demand stays <= 96h instead of rising to 98h. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->agx3_cem_low_scratch = true;
   b->shader->compute_split_remat = true;

   /* Establish a 96-half peak via a killed coalescing split of an 8h vec4
    * (16 reserved + 72 live + 8 coalesced = 96h; unreserved CSE counts 88h ->
    * use two 8h splits or a 16h vec8 split so unreserved peak >= 88h > 82h). */
   agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_mov_to(b, vec, agx_uniform(0, AGX_SIZE_32));
   agx_index pre[36];
   for (unsigned i = 0; i < ARRAY_SIZE(pre); ++i)
      pre[i] = agx_mov(b, agx_uniform(2 * (i + 1), AGX_SIZE_32));
   agx_instr *sp = agx_split(b, 4, vec);
   for (unsigned c = 0; c < 4; ++c)
      sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 0; c < 4; ++c)
      agx_unit_test(b, sp->dest[c]);
   for (unsigned i = 0; i < ARRAY_SIZE(pre); ++i)
      agx_unit_test(b, pre[i]);

   agx_index k0 = agx_mov_imm(b, 32, 0x3f801234u);
   agx_unit_test(b, k0);

   agx_index live[40];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_mov(b, agx_uniform(2 * (i + 40), AGX_SIZE_32));
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      agx_unit_test(b, live[i]);

   agx_index k1 = agx_mov_imm(b, 32, 0x3f801234u);
   agx_unit_test(b, k1);

   agx_compute_liveness(b->shader);
   ASSERT_EQ(agx_calc_register_demand(b->shader, false), 96u);

   EXPECT_FALSE(agx_opt_cse_bounded_cap(b->shader, 96));
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 96u);

   unsigned k_defs = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x3f801234u)
         k_defs++;
   }
   EXPECT_EQ(k_defs, 2u);
   ralloc_free(mem);
}

TEST(PressureCSE, DedupPhisCollapsesDuplicatesAndCascades)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then1 = agx_test_block(b->shader);
   agx_block *els1 = agx_test_block(b->shader);
   agx_block *merge1 = agx_test_block(b->shader);
   agx_block *els2 = agx_test_block(b->shader);
   agx_block *merge2 = agx_test_block(b->shader);

   agx_block_add_successor(entry, then1);
   agx_block_add_successor(entry, els1);
   agx_block_add_successor(then1, merge1);
   agx_block_add_successor(els1, merge1);
   agx_block_add_successor(merge1, els2);
   agx_block_add_successor(merge1, merge2);
   agx_block_add_successor(els2, merge2);

   b->cursor = agx_after_block(els1);
   agx_index x = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index y = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_index h = agx_mov(b, agx_uniform(4, AGX_SIZE_16));

   /* merge1 has two identical phi(undef, x), one distinct phi(undef, y), and a
    * 16-bit phi(undef, h) that must remain distinct. */
   b->cursor = agx_after_block(merge1);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi1 = agx_phi_to(b, p1, 2);
   phi1->src[0] = agx_undef(AGX_SIZE_32);
   phi1->src[1] = x;

   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi2 = agx_phi_to(b, p2, 2);
   phi2->src[0] = agx_undef(AGX_SIZE_32);
   phi2->src[1] = x;

   agx_index p3 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi3 = agx_phi_to(b, p3, 2);
   phi3->src[0] = agx_undef(AGX_SIZE_32);
   phi3->src[1] = y;

   agx_index ph = agx_temp(b->shader, AGX_SIZE_16);
   agx_instr *phih = agx_phi_to(b, ph, 2);
   phih->src[0] = agx_undef(AGX_SIZE_16);
   phih->src[1] = h;

   /* merge2 cascades: q1 = phi(p1, z) and q2 = phi(p2, z) become identical once
    * p2 collapses into p1. q3 = phi(p1, p2) becomes trivial -> p1! */
   b->cursor = agx_after_block(els2);
   agx_index z = agx_mov(b, agx_uniform(6, AGX_SIZE_32));

   b->cursor = agx_after_block(merge2);
   agx_index q1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *qphi1 = agx_phi_to(b, q1, 2);
   qphi1->src[0] = p1;
   qphi1->src[1] = z;

   agx_index q2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *qphi2 = agx_phi_to(b, q2, 2);
   qphi2->src[0] = p2;
   qphi2->src[1] = z;

   agx_index q3 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *qphi3 = agx_phi_to(b, q3, 2);
   qphi3->src[0] = p1;
   qphi3->src[1] = p2;

   agx_instr *u1 = agx_unit_test(b, q1);
   agx_instr *u2 = agx_unit_test(b, q2);
   agx_instr *u3 = agx_unit_test(b, q3);
   agx_unit_test(b, p3);
   agx_unit_test(b, ph);

   EXPECT_TRUE(agx_opt_dedup_phis(b->shader));

   unsigned merge1_phis = 0, merge2_phis = 0;
   agx_foreach_phi_in_block(merge1, I)
      merge1_phis++;
   agx_foreach_phi_in_block(merge2, I)
      merge2_phis++;

   EXPECT_EQ(merge1_phis, 3u);
   EXPECT_EQ(merge2_phis, 1u);
   EXPECT_TRUE(agx_is_equiv(u1->src[0], q1));
   EXPECT_TRUE(agx_is_equiv(u2->src[0], q1));
   EXPECT_TRUE(agx_is_equiv(u3->src[0], p1));

   /* Second call is a no-op fixpoint. */
   EXPECT_FALSE(agx_opt_dedup_phis(b->shader));
   ralloc_free(mem);
}

TEST(PressureCSE, CommutativeAluAndSymmetricBitopCse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *blk = agx_start_block(b->shader);
   b->cursor = agx_after_block(blk);

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));

   /* Commutative FADD, FFMA, IADD(shift=0), and symmetric BITOP(AND) collapse. */
   agx_index fa1 = agx_fadd(b, x, y);
   agx_index fa2 = agx_fadd(b, y, x);
   agx_index ff1 = agx_ffma(b, x, y, z);
   agx_index ff2 = agx_ffma(b, y, x, z);
   agx_index ia1 = agx_iadd(b, x, y, 0);
   agx_index ia2 = agx_iadd(b, y, x, 0);
   agx_index ba1 = agx_bitop(b, x, y, UTIL_LUT2(a & b));
   agx_index ba2 = agx_bitop(b, y, x, UTIL_LUT2(a & b));

   /* Non-commutative IADD(shift=2) and asymmetric BITOP(a & ~b) must stay distinct. */
   agx_index is1 = agx_iadd(b, x, y, 2);
   agx_index is2 = agx_iadd(b, y, x, 2);
   agx_index bn1 = agx_bitop(b, x, y, UTIL_LUT2(a & ~b));
   agx_index bn2 = agx_bitop(b, y, x, UTIL_LUT2(a & ~b));

   agx_instr *u_fa = agx_unit_test(b, fa2);
   agx_instr *u_ff = agx_unit_test(b, ff2);
   agx_instr *u_ia = agx_unit_test(b, ia2);
   agx_instr *u_ba = agx_unit_test(b, ba2);
   agx_instr *u_is = agx_unit_test(b, is2);
   agx_instr *u_bn = agx_unit_test(b, bn2);
   agx_unit_test(b, fa1);
   agx_unit_test(b, ff1);
   agx_unit_test(b, ia1);
   agx_unit_test(b, ba1);
   agx_unit_test(b, is1);
   agx_unit_test(b, bn1);

   agx_opt_cse(b->shader);

   EXPECT_TRUE(agx_is_equiv(u_fa->src[0], fa1));
   EXPECT_TRUE(agx_is_equiv(u_ff->src[0], ff1));
   EXPECT_TRUE(agx_is_equiv(u_ia->src[0], ia1));
   EXPECT_TRUE(agx_is_equiv(u_ba->src[0], ba1));
   EXPECT_TRUE(agx_is_equiv(u_is->src[0], is2));
   EXPECT_TRUE(agx_is_equiv(u_bn->src[0], bn2));
   ralloc_free(mem);
}

TEST(PressureCSE, CanonicalizesComparisonsBitopAndBf16)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *blk = agx_start_block(b->shader);
   b->cursor = agx_after_block(blk);

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index t = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index f = agx_preload(b, agx_register(8, AGX_SIZE_32));

   /* Asymmetric BITOP with transposed truth table collapses:
    * (x & ~y) == (~y & x), (x | ~y) == (~y | x). */
   agx_index bn_and1 = agx_bitop(b, x, y, UTIL_LUT2(a & ~b));
   agx_index bn_and2 = agx_bitop(b, y, x, UTIL_LUT2(~a & b));
   agx_index bn_or1 = agx_bitop(b, x, y, UTIL_LUT2(a | ~b));
   agx_index bn_or2 = agx_bitop(b, y, x, UTIL_LUT2(~a | b));

   /* ICMP with swapped comparands and flipped condition collapses. */
   agx_index ic1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index ic2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmp_to(b, ic1, x, y, AGX_ICOND_ULT, false);
   agx_icmp_to(b, ic2, y, x, AGX_ICOND_UGT, false);

   agx_index ics1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index ics2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmp_to(b, ics1, x, y, AGX_ICOND_SLT, true);
   agx_icmp_to(b, ics2, y, x, AGX_ICOND_SGT, true);

   /* ICMPSEL with swapped comparands, and with invert_cond + swapped selects. */
   agx_index isel1 = agx_icmpsel(b, x, y, t, f, AGX_ICOND_ULT);
   agx_index isel2 = agx_icmpsel(b, y, x, t, f, AGX_ICOND_UGT);
   agx_index isel3 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *isel3_i = agx_icmpsel_to(b, isel3, y, x, f, t, AGX_ICOND_UGT);
   isel3_i->invert_cond = true;

   /* FCMP with swapped comparands collapses (ordered and 2-src unordered). */
   agx_index fc1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index fc2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_fcmp_to(b, fc1, x, y, AGX_FCOND_LT, false);
   agx_fcmp_to(b, fc2, y, x, AGX_FCOND_GT, false);

   agx_index fcn1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index fcn2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_fcmp_to(b, fcn1, x, y, AGX_FCOND_LTN, false);
   agx_fcmp_to(b, fcn2, y, x, AGX_FCOND_GTN, false);

   /* FCMPSEL with ordered conditions collapses across comparand swap and
    * invert_cond + select swap. */
   agx_index fsel1 = agx_fcmpsel(b, x, y, t, f, AGX_FCOND_LE);
   agx_index fsel2 = agx_fcmpsel(b, y, x, t, f, AGX_FCOND_GE);
   agx_index fsel3 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *fsel3_i = agx_fcmpsel_to(b, fsel3, y, x, f, t, AGX_FCOND_GE);
   fsel3_i->invert_cond = true;

   /* Commutative BF16 ops collapse. */
   agx_index bf_add1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index bf_add2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_fadd_bf16_agx3_to(b, bf_add1, x, y);
   agx_fadd_bf16_agx3_to(b, bf_add2, y, x);

   agx_index bf_fma1 = agx_temp(b->shader, AGX_SIZE_16);
   agx_index bf_fma2 = agx_temp(b->shader, AGX_SIZE_16);
   agx_ffma_bf16_agx3_to(b, bf_fma1, x, y, z);
   agx_ffma_bf16_agx3_to(b, bf_fma2, y, x, z);

   /* Negative NaN/sign-safety cases that must stay distinct:
    * - LT vs GE with swapped selects differ on NaN;
    * - tied FCMPSEL LTN (minNum) vs untied GTN differ on NaN;
    * - UEQ vs SEQ differ for mixed-width extension. */
   agx_index nan_lt = agx_fcmpsel(b, x, y, t, f, AGX_FCOND_LT);
   agx_index nan_ge = agx_fcmpsel(b, x, y, f, t, AGX_FCOND_GE);
   agx_index min_ltn = agx_fcmpsel(b, x, y, x, y, AGX_FCOND_LTN);
   agx_index min_gtn = agx_fcmpsel(b, y, x, x, y, AGX_FCOND_GTN);
   agx_index ueq = agx_temp(b->shader, AGX_SIZE_16);
   agx_index seq = agx_temp(b->shader, AGX_SIZE_16);
   agx_icmp_to(b, ueq, x, y, AGX_ICOND_UEQ, false);
   agx_icmp_to(b, seq, x, y, AGX_ICOND_SEQ, false);

   agx_instr *u_bn_and = agx_unit_test(b, bn_and2);
   agx_instr *u_bn_or = agx_unit_test(b, bn_or2);
   agx_instr *u_ic = agx_unit_test(b, ic2);
   agx_instr *u_ics = agx_unit_test(b, ics2);
   agx_instr *u_isel2 = agx_unit_test(b, isel2);
   agx_instr *u_isel3 = agx_unit_test(b, isel3);
   agx_instr *u_fc = agx_unit_test(b, fc2);
   agx_instr *u_fcn = agx_unit_test(b, fcn2);
   agx_instr *u_fsel2 = agx_unit_test(b, fsel2);
   agx_instr *u_fsel3 = agx_unit_test(b, fsel3);
   agx_instr *u_bf_add = agx_unit_test(b, bf_add2);
   agx_instr *u_bf_fma = agx_unit_test(b, bf_fma2);
   agx_instr *u_nan_ge = agx_unit_test(b, nan_ge);
   agx_instr *u_min_gtn = agx_unit_test(b, min_gtn);
   agx_instr *u_seq = agx_unit_test(b, seq);

   agx_unit_test(b, bn_and1);
   agx_unit_test(b, bn_or1);
   agx_unit_test(b, ic1);
   agx_unit_test(b, ics1);
   agx_unit_test(b, isel1);
   agx_unit_test(b, fc1);
   agx_unit_test(b, fcn1);
   agx_unit_test(b, fsel1);
   agx_unit_test(b, bf_add1);
   agx_unit_test(b, bf_fma1);
   agx_unit_test(b, nan_lt);
   agx_unit_test(b, min_ltn);
   agx_unit_test(b, ueq);

   agx_opt_cse(b->shader);

   EXPECT_TRUE(agx_is_equiv(u_bn_and->src[0], bn_and1));
   EXPECT_TRUE(agx_is_equiv(u_bn_or->src[0], bn_or1));
   EXPECT_TRUE(agx_is_equiv(u_ic->src[0], ic1));
   EXPECT_TRUE(agx_is_equiv(u_ics->src[0], ics1));
   EXPECT_TRUE(agx_is_equiv(u_isel2->src[0], isel1));
   EXPECT_TRUE(agx_is_equiv(u_isel3->src[0], isel1));
   EXPECT_TRUE(agx_is_equiv(u_fc->src[0], fc1));
   EXPECT_TRUE(agx_is_equiv(u_fcn->src[0], fcn1));
   EXPECT_TRUE(agx_is_equiv(u_fsel2->src[0], fsel1));
   EXPECT_TRUE(agx_is_equiv(u_fsel3->src[0], fsel1));
   EXPECT_TRUE(agx_is_equiv(u_bf_add->src[0], bf_add1));
   EXPECT_TRUE(agx_is_equiv(u_bf_fma->src[0], bf_fma1));

   EXPECT_TRUE(agx_is_equiv(u_nan_ge->src[0], nan_ge));
   EXPECT_TRUE(agx_is_equiv(u_min_gtn->src[0], min_gtn));
   EXPECT_TRUE(agx_is_equiv(u_seq->src[0], seq));
   ralloc_free(mem);
}

TEST(PressureCSE, InstrsEqualChecksConditionAndTextureFields)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *blk = agx_start_block(b->shader);
   b->cursor = agx_after_block(blk);

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index t = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index f = agx_preload(b, agx_register(6, AGX_SIZE_32));

   agx_instr *ic_ult = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                      t, f, AGX_ICOND_ULT);
   agx_instr *ic_ugt = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                      t, f, AGX_ICOND_UGT);
   agx_instr *ic_slt = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                      t, f, AGX_ICOND_SLT);
   agx_instr *ic_swap = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), y,
                                       x, t, f, AGX_ICOND_UGT);
   EXPECT_FALSE(agx_instrs_equal_for_cse(ic_ult, ic_ugt));
   EXPECT_FALSE(agx_instrs_equal_for_cse(ic_ult, ic_slt));
   EXPECT_TRUE(agx_instrs_equal_for_cse(ic_ult, ic_swap));

   agx_instr *fc_lt = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                     t, f, AGX_FCOND_LT);
   agx_instr *fc_le = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                     t, f, AGX_FCOND_LE);
   agx_instr *fc_ltn = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y,
                                      x, y, AGX_FCOND_LTN);
   agx_instr *fc_gtn_swapped = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                              y, x, x, y, AGX_FCOND_GTN);
   EXPECT_FALSE(agx_instrs_equal_for_cse(fc_lt, fc_le));
   EXPECT_FALSE(agx_instrs_equal_for_cse(fc_ltn, fc_gtn_swapped));

   agx_index d0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_index d1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_index coord = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *tex_a = agx_texture_sample_to(
      b, d0, coord, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), agx_immediate(0), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_R, false);
   agx_instr *tex_b = agx_texture_sample_to(
      b, d1, coord, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), agx_immediate(0), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_G, false);
   EXPECT_FALSE(agx_instrs_equal_for_cse(tex_a, tex_b));

   tex_b->gather = AGX_GATHER_R;
   EXPECT_TRUE(agx_instrs_equal_for_cse(tex_a, tex_b));

   tex_b->query_lod = true;
   EXPECT_FALSE(agx_instrs_equal_for_cse(tex_a, tex_b));
   tex_b->query_lod = false;

   tex_b->sparse = true;
   EXPECT_FALSE(agx_instrs_equal_for_cse(tex_a, tex_b));
   ralloc_free(mem);
}

TEST(PressureCSE, CanonicalizesShiftedImadBallotComparesAndKillBit)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *blk = agx_start_block(b->shader);
   b->cursor = agx_after_block(blk);

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));

   /* IMAD computes src[0] * src[1] + (src[2] << shift): src[0] and src[1]
    * commute even when shift != 0, while IADD with shift != 0 must not. */
   agx_index mad1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index mad2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_imad_to(b, mad1, x, y, z, 2);
   agx_imad_to(b, mad2, y, x, z, 2);
   agx_instr *u_mad = agx_unit_test(b, mad2);

   agx_index add1 = agx_iadd(b, x, y, 2);
   agx_index add2 = agx_iadd(b, y, x, 2);
   agx_instr *u_add = agx_unit_test(b, add2);

   /* Ballot comparisons commute with flipped condition while keeping
    * invert_cond identical. */
   agx_index ib1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index ib2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_icmp_ballot_to(b, ib1, x, y, AGX_ICOND_ULT, false);
   agx_icmp_ballot_to(b, ib2, y, x, AGX_ICOND_UGT, false);
   agx_instr *u_ib = agx_unit_test(b, ib2);

   agx_index iqb1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index iqb2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_icmp_quad_ballot_to(b, iqb1, x, y, AGX_ICOND_SLT, true);
   agx_icmp_quad_ballot_to(b, iqb2, y, x, AGX_ICOND_SGT, true);
   agx_instr *u_iqb = agx_unit_test(b, iqb2);

   agx_index fb1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index fb2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fcmp_ballot_to(b, fb1, x, y, AGX_FCOND_LTN, false);
   agx_fcmp_ballot_to(b, fb2, y, x, AGX_FCOND_GTN, false);
   agx_instr *u_fb = agx_unit_test(b, fb2);

   agx_index fqb1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index fqb2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_fcmp_quad_ballot_to(b, fqb1, x, y, AGX_FCOND_LE, true);
   agx_fcmp_quad_ballot_to(b, fqb2, y, x, AGX_FCOND_GE, true);
   agx_instr *u_fqb = agx_unit_test(b, fqb2);

   /* Differing invert_cond on ballot compares must not merge. */
   agx_index ib_inv = agx_temp(b->shader, AGX_SIZE_32);
   agx_icmp_ballot_to(b, ib_inv, y, x, AGX_ICOND_UGT, true);
   agx_instr *u_ib_inv = agx_unit_test(b, ib_inv);

   /* Differing .kill liveness hints on sources must not block CSE. */
   agx_index y_kill = y;
   y_kill.kill = true;
   agx_index k1 = agx_fadd(b, x, y);
   agx_index k2 = agx_fadd(b, x, y_kill);
   agx_instr *u_k = agx_unit_test(b, k2);

   agx_unit_test(b, mad1);
   agx_unit_test(b, add1);
   agx_unit_test(b, ib1);
   agx_unit_test(b, iqb1);
   agx_unit_test(b, fb1);
   agx_unit_test(b, fqb1);
   agx_unit_test(b, k1);

   agx_opt_cse(b->shader);

   EXPECT_TRUE(agx_is_equiv(u_mad->src[0], mad1));
   EXPECT_TRUE(agx_is_equiv(u_add->src[0], add2));
   EXPECT_TRUE(agx_is_equiv(u_ib->src[0], ib1));
   EXPECT_TRUE(agx_is_equiv(u_iqb->src[0], iqb1));
   EXPECT_TRUE(agx_is_equiv(u_fb->src[0], fb1));
   EXPECT_TRUE(agx_is_equiv(u_fqb->src[0], fqb1));
   EXPECT_TRUE(agx_is_equiv(u_ib_inv->src[0], ib_inv));
   EXPECT_TRUE(agx_is_equiv(u_k->src[0], k1));
   ralloc_free(mem);
}

TEST(PressureCSE, BoundedCapPreservesKillBitsWhenUnchanged)
{
   /* 2+ CSE candidates, no duplicate: liveness stays intact without re-running. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));

      agx_index a = agx_iadd(b, x, y, 0);
      agx_index c = agx_iadd(b, a, agx_immediate(1), 0);
      agx_instr *u = agx_unit_test(b, c);

      EXPECT_FALSE(agx_opt_cse_bounded_cap(b->shader, 16));
      EXPECT_TRUE(u->src[0].kill);
      ralloc_free(mem);
   }

   /* < 2 CSE candidates fast-out: bounded_cap still guarantees valid liveness. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));

      agx_index a = agx_iadd(b, x, y, 0);
      agx_instr *u = agx_unit_test(b, a);

      EXPECT_FALSE(agx_opt_cse_bounded_cap(b->shader, 16));
      EXPECT_TRUE(u->src[0].kill);
      ralloc_free(mem);
   }
}
