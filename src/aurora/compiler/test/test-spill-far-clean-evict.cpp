/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"

/*
 * Outside loops, a value already spilled to scratch whose next use is much
 * farther than that of every value the spiller could reload by repeating its
 * arithmetic is evicted first: evicting it needs no store, and the repeatable
 * value stays in its register. When it is not much farther, the repeatable
 * value goes first as before.
 */

namespace {

class SpillFarClean : public testing::Test {
 protected:
   SpillFarClean()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~SpillFarClean()
   {
      ralloc_free(mem);
   }

   agx_index u(unsigned i)
   {
      return agx_uniform(2 * i, AGX_SIZE_32);
   }

   /* A value that cannot be computed again */
   agx_index leaf(unsigned i)
   {
      return agx_dfdx(b, u(i));
   }

   void pad(unsigned n)
   {
      if (!n)
         return;
      agx_index f = leaf(40);
      for (unsigned i = 0; i < n; ++i)
         agx_unit_test(b, f);
   }

   /*
    * v is evicted at a first peak (it is read last) and filled for a read,
    * so it is in a register and already in scratch. At a second peak of
    * nine 32-bit values against a 16-half budget, one value has to go: t =
    * s * u20, which can be computed again from s (read first after the peak
    * and again after t), read after t_gap more instructions, or v, read v_gap
    * instructions after t.
    */
   void build(unsigned t_gap, unsigned v_gap)
   {
      v = leaf(0);
      agx_index a[8];
      for (unsigned i = 0; i < 8; ++i)
         a[i] = leaf(1 + i);
      for (unsigned i = 0; i < 8; ++i)
         agx_unit_test(b, a[i]);
      agx_unit_test(b, v);

      agx_index s = leaf(17);
      t = agx_fmul(b, s, u(20));
      agx_index p[6];
      for (unsigned i = 0; i < 6; ++i)
         p[i] = leaf(10 + i);
      agx_unit_test(b, s);
      for (unsigned i = 0; i < 6; ++i)
         agx_unit_test(b, p[i]);

      pad(t_gap);
      agx_unit_test(b, t);
      agx_unit_test(b, s);
      pad(v_gap);
      agx_unit_test(b, v);
   }

   void build_in_loop(unsigned t_gap, unsigned v_gap)
   {
      agx_block *entry = agx_start_block(b->shader);
      agx_block *loop = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(loop);
      build(t_gap, v_gap);
      b->cursor = agx_after_block(exit);
      agx_stop(b);
   }

   /* Spill to 16 halves: k = 24 less the 8 kept for memory swaps */
   void spill()
   {
      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, false);
      agx_compute_liveness(b->shader);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   }

   unsigned fills()
   {
      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I)
         n += I->op == AGX_OPCODE_MOV && I->src[0].memory;
      return n;
   }

   unsigned stores()
   {
      unsigned n = 0;
      agx_foreach_instr_global(b->shader, I)
         n += I->op == AGX_OPCODE_MOV && I->dest[0].memory;
      return n;
   }

   /* Whether t is computed before the second peak, as written */
   bool t_computed_early()
   {
      bool seen_t = false;
      unsigned leaves_after = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL)
            seen_t = true;
         else if (seen_t && I->op == AGX_OPCODE_DFDX)
            leaves_after++;
      }
      /* p0..p5 follow t only if t stayed where it was */
      return seen_t && leaves_after >= 6;
   }

   void *mem;
   agx_builder *b;
   agx_shader_key key = {};
   agx_index v, t;
};

} // namespace

TEST_F(SpillFarClean, EvictsFarSpilledValueBeforeNearRepeat)
{
   build(0, 120);
   spill();

   /* v is stored once and filled twice; t is neither stored nor computed
    * again. */
   EXPECT_EQ(stores(), 1u);
   EXPECT_EQ(fills(), 2u);
   EXPECT_TRUE(t_computed_early());
}

TEST_F(SpillFarClean, KeepsRepeatFirstWhenNotMuchFarther)
{
   build(40, 10);
   spill();

   /* t is computed again after the peak, v stays in its register */
   EXPECT_EQ(fills(), 1u);
   EXPECT_FALSE(t_computed_early());
}

TEST_F(SpillFarClean, Agx3bFragmentLoopEvictsVeryFarSpilledValueFirst)
{
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16S;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   build_in_loop(0, 120);
   spill();

   /* Inside a long AGX3B fragment loop, already-spilled v is past both the
    * 3x repeat distance and the 64-IP in-loop floor, so it is cleanly evicted
    * while near repeatable t stays in its register. */
   EXPECT_EQ(stores(), 1u);
   EXPECT_EQ(fills(), 2u);
   EXPECT_TRUE(t_computed_early());
}

TEST_F(SpillFarClean, Agx3bFragmentLoopRespectsMinDistFloor)
{
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16S;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   build_in_loop(0, 10);
   spill();

   /* v is below the 64-IP in-loop distance floor, so t is evicted first. */
   EXPECT_EQ(fills(), 1u);
   EXPECT_FALSE(t_computed_early());
}

TEST_F(SpillFarClean, Agx3bComputeLoopDoesNotPromoteInLoopCleanEviction)
{
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16S;
   b->shader->stage = MESA_SHADER_COMPUTE;

   build_in_loop(0, 120);
   spill();

   /* Compute loops keep existing repeat-first eviction order. */
   EXPECT_EQ(fills(), 1u);
   EXPECT_FALSE(t_computed_early());
}
