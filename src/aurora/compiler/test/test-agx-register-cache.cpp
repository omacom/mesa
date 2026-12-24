/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "util/lut.h"
#include "util/u_dynarray.h"
#include "agx_test.h"

/* Register cache hints (agx_opt_register_cache). On AGX3 a last-use hint
 * releases the register for the whole SIMD-group, so a register that any
 * thread reads again never gets one. */

namespace {

struct Shader {
   void *mem;
   agx_builder *b;
   agx_shader_key key;

   Shader(enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3B)
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key = {};
      key.dev.encoding = encoding;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
   }

   ~Shader() { ralloc_free(mem); }
};

agx_index
reg(unsigned r)
{
   return agx_register(r, AGX_SIZE_32);
}

/* The first source of the first instruction in `block` that reads `r`. */
agx_index *
read_of(agx_block *block, unsigned r)
{
   agx_foreach_instr_in_block(block, I) {
      agx_foreach_reg_src(I, s) {
         if (I->src[s].value == r)
            return &I->src[s];
      }
   }
   return NULL;
}

} // namespace

/* A uniform loop whose `if (c) break;` agx_opt_break_if fused into the block
 * after the if: the edge to the exit stays on the emptied then block. The
 * break's compare source is read again after the loop, so it is not a last
 * use, in a uniform loop and in a divergent one. */
TEST(RegisterCache, FusedBreakKeepsTheExitsValue)
{
   for (int divergent = 0; divergent < 2; ++divergent) {
      Shader s;
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *header = agx_test_block(b->shader);
      agx_block *then_ = agx_test_block(b->shader);
      agx_block *else_ = agx_test_block(b->shader);
      agx_block *after = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      agx_block_add_successor(entry, header);
      agx_block_add_successor(header, then_);
      agx_block_add_successor(header, else_);
      agx_block_add_successor(then_, exit);
      agx_block_add_successor(else_, after);
      agx_block_add_successor(after, header);
      header->loop_header = true;
      /* A divergent loop takes AGX3's physical liveness. */
      header->cf_divergent = then_->cf_divergent = else_->cf_divergent =
         after->cf_divergent = divergent;

      b->cursor = agx_after_block(entry);
      agx_mov_imm_to(b, reg(2), 0);
      b->cursor = agx_after_block(header);
      agx_iadd_to(b, reg(0), reg(2), reg(2), 0);
      b->cursor = agx_after_block(after);
      agx_instr *brk = agx_break_if_icmp(b, reg(0), agx_immediate(9), 1, false,
                                         AGX_ICOND_UEQ, exit);
      agx_iadd_to(b, reg(2), reg(2), agx_immediate(1), 0);
      b->cursor = agx_after_block(exit);
      agx_unit_test(b, reg(0));

      agx_opt_register_cache(b->shader);
      EXPECT_FALSE(brk->src[0].discard) << "divergent " << divergent;
   }
}

/* Last-use hints in divergent control flow, on AGX3. A last use releases the
 * register for the whole SIMD-group, so a register that a masked-off thread
 * still needs never gets one. */

/* entry: v -> r0. A divergent if: the then side reuses r0 for its own
 * temporaries, the else side reads v. The then side's reads of r0 must keep
 * it (the else threads, masked off, still need v); the else side's read is
 * the last one for every thread. */
TEST(DivergentLastUse, ThenSideKeepsTheElseSidesRegister)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(0), 7);

   b->cursor = agx_after_block(then_);
   agx_mov_imm_to(b, reg(0), 3);                 /* u, then only */
   agx_iadd_to(b, reg(2), reg(0), reg(0), 0);    /* last read of u */
   agx_mov_imm_to(b, reg(0), 5);                 /* t, then only */
   agx_iadd_to(b, reg(4), reg(0), reg(2), 0);    /* last read of t, r2 */

   b->cursor = agx_after_block(else_);
   agx_iadd_to(b, reg(4), reg(0), agx_immediate(1), 0); /* reads v */

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(4));

   agx_opt_register_cache(b->shader);

   /* u's last read: r0 still holds v for the else threads. */
   EXPECT_FALSE(read_of(then_, 0)->discard);
   /* r2 is read nowhere else: its last use in a divergent block is marked. */
   EXPECT_TRUE(read_of(then_, 2)->discard);
   /* v's read on the else side is the last read of r0 for every thread. */
   EXPECT_TRUE(read_of(else_, 0)->discard);
}

/* A loop whose break is divergent: threads that broke out wait at the exit
 * with their value of r6 while the others keep iterating and reuse r6 for a
 * temporary. The loop body must not release r6. */
TEST(DivergentLastUse, LoopKeepsTheExitedThreadsRegister)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *brk = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, brk);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(brk, exit);
   agx_block_add_successor(latch, body);
   body->loop_header = true;
   body->cf_divergent = brk->cf_divergent = latch->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(brk);
   agx_iadd_to(b, reg(6), reg(8), agx_immediate(2), 0); /* y, needed at exit */

   b->cursor = agx_after_block(latch);
   agx_mov_imm_to(b, reg(6), 9);                        /* temporary in r6 */
   agx_iadd_to(b, reg(8), reg(6), reg(8), 0);           /* its last read */

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, reg(6));

   agx_opt_register_cache(b->shader);

   /* The temporary's read must not release r6: exited threads hold y in it. */
   EXPECT_FALSE(read_of(latch, 6)->discard);
}

/* Nested divergent loops:
 * - Threads that broke out of the outer loop wait at outer_exit with r6 while
 *   the inner loop runs again; outer_brk is after the inner loop, so r6 is
 *   kept in inner_latch only via the loop-propagation step.
 * - Threads that broke out of the inner loop wait at inner_exit with r10 while
 *   inner_latch runs again, so inner_latch must keep r10; after inner_exit,
 *   r10 is dead (and re-initialized at outer_hdr), so inner_exit and a later
 *   reuse in outer_latch must still get their last-use hints. */
TEST(DivergentLastUse, NestedLoopKeepsOuterExitAndReleasesInnerExit)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *outer_hdr = agx_test_block(b->shader);
   agx_block *inner_hdr = agx_test_block(b->shader);
   agx_block *inner_brk = agx_test_block(b->shader);
   agx_block *inner_latch = agx_test_block(b->shader);
   agx_block *inner_exit = agx_test_block(b->shader);
   agx_block *outer_brk = agx_test_block(b->shader);
   agx_block *outer_latch = agx_test_block(b->shader);
   agx_block *outer_exit = agx_test_block(b->shader);

   agx_block_add_successor(entry, outer_hdr);
   agx_block_add_successor(outer_hdr, inner_hdr);
   agx_block_add_successor(inner_hdr, inner_brk);
   agx_block_add_successor(inner_hdr, inner_latch);
   agx_block_add_successor(inner_brk, inner_exit);
   agx_block_add_successor(inner_latch, inner_hdr);
   agx_block_add_successor(inner_exit, outer_brk);
   agx_block_add_successor(inner_exit, outer_latch);
   agx_block_add_successor(outer_brk, outer_exit);
   agx_block_add_successor(outer_latch, outer_hdr);

   outer_hdr->loop_header = true;
   inner_hdr->loop_header = true;
   outer_hdr->cf_divergent = inner_hdr->cf_divergent =
      inner_brk->cf_divergent = inner_latch->cf_divergent =
         inner_exit->cf_divergent = outer_brk->cf_divergent =
            outer_latch->cf_divergent = true;

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(outer_hdr);
   agx_mov_imm_to(b, reg(10), 0);

   b->cursor = agx_after_block(inner_hdr);
   agx_mov_imm_to(b, reg(10), 7);                         /* temporary in r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* must keep r10 via inner loop step */

   b->cursor = agx_after_block(inner_brk);
   agx_iadd_to(b, reg(10), reg(8), agx_immediate(3), 0); /* needed at inner_exit */

   b->cursor = agx_after_block(inner_latch);
   agx_mov_imm_to(b, reg(6), 9);                          /* temporary in r6 */
   agx_iadd_to(b, reg(8), reg(6), reg(8), 0);             /* must keep r6 */
   agx_mov_imm_to(b, reg(10), 11);                        /* temporary in r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* must keep r10 */

   b->cursor = agx_after_block(inner_exit);
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* last read of r10 */

   b->cursor = agx_after_block(outer_brk);
   agx_iadd_to(b, reg(6), reg(8), agx_immediate(2), 0);   /* needed at outer_exit */

   b->cursor = agx_after_block(outer_latch);
   agx_mov_imm_to(b, reg(10), 13);                        /* post-exit reuse of r10 */
   agx_iadd_to(b, reg(8), reg(10), reg(8), 0);            /* last read of r10 */

   b->cursor = agx_after_block(outer_exit);
   agx_unit_test(b, reg(6));

   agx_opt_register_cache(b->shader);

   /* Outer-exited threads hold r6 while the inner loop runs again. */
   EXPECT_FALSE(read_of(inner_latch, 6)->discard);
   /* Inner-exited threads hold r10 while the inner loop runs again
    * (inner_hdr gets inner_exit solely from the inner loop propagation step). */
   EXPECT_FALSE(read_of(inner_hdr, 10)->discard);
   EXPECT_FALSE(read_of(inner_latch, 10)->discard);
   /* r10 is live only into inner_exit, so it is released at and after inner_exit. */
   EXPECT_TRUE(read_of(inner_exit, 10)->discard);
   EXPECT_TRUE(read_of(outer_latch, 10)->discard);
   /* outer_exit is the final read of r6 for every thread. */
   EXPECT_TRUE(read_of(outer_exit, 6)->discard);
}

/* A register reused on one side of a divergent if, which no masked-off
 * thread needs (the else side and the code after never read it): each value
 * it holds gets its last use, as in uniform control flow. */
TEST(DivergentLastUse, ReuseNoMaskedThreadNeedsIsMarked)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;

   b->cursor = agx_after_block(then_);
   agx_mov_imm_to(b, reg(0), 3);                     /* u */
   agx_instr *u_read = agx_iadd_to(b, reg(2), reg(0), agx_immediate(1), 0);
   agx_mov_imm_to(b, reg(0), 5);                     /* t, same register */
   agx_iadd_to(b, reg(4), reg(0), reg(2), 0);

   b->cursor = agx_after_block(else_);
   agx_mov_imm_to(b, reg(4), 1);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(4));

   agx_opt_register_cache(b->shader);

   EXPECT_TRUE(u_read->src[0].discard);
}

/* The rule follows the instruction set: AGX3B and AGX3C (Dynamic Caching) mark
 * the last use of ReuseNoMaskedThreadNeedsIsMarked, while AGX2 (register-cache
 * discard only) and AGX3D (static register count, unverified) keep no hints in
 * divergent control flow. */
TEST(DivergentLastUse, FollowsTheInstructionSet)
{
   const struct {
      enum agx_isa_encoding encoding;
      bool emit_agx3d;
      bool marked;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, false, true},
      {AGX_ISA_ENCODING_AGX3C, false, true},
      {AGX_ISA_ENCODING_AGX3C, true, false},
      {AGX_ISA_ENCODING_AGX2, false, false},
   };

   for (const auto &c : cases) {
      Shader s(c.encoding);
      s.key.dev.emit_agx3d = c.emit_agx3d;
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *then_ = agx_test_block(b->shader);
      agx_block *else_ = agx_test_block(b->shader);
      agx_block *merge = agx_test_block(b->shader);
      agx_block_add_successor(entry, then_);
      agx_block_add_successor(entry, else_);
      agx_block_add_successor(then_, merge);
      agx_block_add_successor(else_, merge);
      then_->cf_divergent = else_->cf_divergent = true;

      b->cursor = agx_after_block(then_);
      agx_mov_imm_to(b, reg(0), 3);
      agx_instr *u_read = agx_iadd_to(b, reg(2), reg(0), agx_immediate(1), 0);
      agx_mov_imm_to(b, reg(0), 5);
      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);

      b->cursor = agx_after_block(else_);
      agx_mov_imm_to(b, reg(4), 1);

      b->cursor = agx_after_block(merge);
      agx_unit_test(b, reg(4));

      agx_opt_register_cache(b->shader);

      EXPECT_EQ(u_read->src[0].discard, c.marked)
         << "encoding " << c.encoding << " emit_agx3d " << c.emit_agx3d;
   }
}

/* subgroupShuffle in divergent control flow: each register lane index goes
 * through the scratch register of agx_lower_divergent_shuffle, which must
 * stay zero in every masked-off thread (the hardware adds the index up over
 * the whole quad). No read of it may release it. */
TEST(DivergentLastUse, ShuffleScratchKeepsMaskedLanesZero)
{
   Shader s;
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_ = agx_test_block(b->shader);
   agx_block *else_ = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_);
   agx_block_add_successor(entry, else_);
   agx_block_add_successor(then_, merge);
   agx_block_add_successor(else_, merge);
   then_->cf_divergent = else_->cf_divergent = true;
   b->shader->any_quad_divergent_shuffle = true;

   const agx_index scratch = reg(2);

   b->cursor = agx_after_block(entry);
   agx_mov_imm_to(b, scratch, 0);
   agx_mov_imm_to(b, reg(4), 1);
   agx_mov_imm_to(b, reg(6), 0);
   agx_mov_imm_to(b, reg(8), 1);

   b->cursor = agx_after_block(then_);
   agx_mov_to(b, scratch, reg(6));
   agx_instr *s0 = agx_shuffle_to(b, reg(10), reg(4), scratch);
   agx_mov_to(b, scratch, reg(8));
   agx_instr *s1 = agx_shuffle_to(b, reg(12), reg(4), scratch);
   agx_mov_imm_to(b, scratch, 0);
   agx_iadd_to(b, reg(14), reg(10), reg(12), 0);

   b->cursor = agx_after_block(else_);
   agx_mov_imm_to(b, reg(14), 0);

   b->cursor = agx_after_block(merge);
   agx_unit_test(b, reg(14));

   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(s0->src[1].discard);
   EXPECT_FALSE(s1->src[1].discard);
}

/* Overwriting only the low half of a multi-half source must not mark the
 * source as a last use while its upper half remains live. On AGX3B and AGX3C
 * (Dynamic Caching), a discard on r0 releases both r0l and r0h; on AGX2 it is
 * a register-cache hint that likewise applies to the whole source register. */
TEST(RegisterCache, PartialOverwriteKeepsLiveUpperHalf)
{
   for (enum agx_isa_encoding enc : {AGX_ISA_ENCODING_AGX3C,
                                     AGX_ISA_ENCODING_AGX3B,
                                     AGX_ISA_ENCODING_AGX2}) {
      SCOPED_TRACE(enc);
      Shader s(enc);
      agx_builder *b = s.b;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      const agx_index r0 = agx_register(0, AGX_SIZE_32);
      const agx_index r0l = agx_register(0, AGX_SIZE_16);
      const agx_index r0h = agx_register(1, AGX_SIZE_16);
      const agx_index r2 = agx_register(4, AGX_SIZE_32);

      agx_mov_imm_to(b, r0, 0x01000000);
      agx_mov_imm_to(b, r2, 1);
      agx_instr *partial = agx_icmpsel_to(b, r0l, r2, r0, agx_immediate(1),
                                          agx_immediate(0), AGX_ICOND_UEQ);
      agx_unit_test(b, r0l);
      agx_unit_test(b, r0h);

      agx_opt_register_cache(b->shader);

      EXPECT_FALSE(partial->src[1].discard);
   }
}

TEST(RegisterCache, Agx3bRemovesRedundantPhysicalCopiesAllStages)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      SCOPED_TRACE(stage);
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(0), 7);
      agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_instr *use1 = agx_iadd_to(b, reg(8), reg(4), reg(0), 0);
      agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
      agx_instr *use2 = agx_iadd_to(b, reg(10), reg(4), reg(8), 0);
      agx_mov_imm_to(b, reg(6), 0x1234);
      agx_instr *imm_use1 = agx_iadd_to(b, reg(12), reg(6), reg(10), 0);
      agx_mov_imm_to(b, reg(6), 0x1234);
      agx_instr *imm_use2 = agx_iadd_to(b, reg(14), reg(6), reg(12), 0);
      agx_unit_test(b, reg(14));

      agx_opt_register_cache(b->shader);

      unsigned movs = 0, mov_imms = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x1234)
            mov_imms++;
      }
      EXPECT_EQ(movs, 1u);
      EXPECT_EQ(mov_imms, 1u);
      EXPECT_FALSE(use1->src[0].discard);
      EXPECT_TRUE(use2->src[0].discard);
      EXPECT_FALSE(imm_use1->src[0].discard);
      EXPECT_TRUE(imm_use2->src[0].discard);
   }

   /* Preambles are skipped on AGX3B. */
   Shader preamble(AGX_ISA_ENCODING_AGX3B);
   preamble.b->shader->is_preamble = true;
   agx_block *pb = agx_start_block(preamble.b->shader);
   preamble.b->cursor = agx_after_block(pb);
   agx_mov_imm_to(preamble.b, reg(0), 9);
   agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_iadd_to(preamble.b, reg(8), reg(4), reg(0), 0);
   agx_bitop_to(preamble.b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_unit_test(preamble.b, reg(4));
   agx_opt_register_cache(preamble.b->shader);
   unsigned pmoves = 0;
   agx_foreach_instr_in_block(pb, I) {
      if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
         pmoves++;
   }
   EXPECT_EQ(pmoves, 2u);
}

TEST(RegisterCache, Agx3cComputeKeepsRedundantPhysicalCopies)
{
   Shader s(AGX_ISA_ENCODING_AGX3C);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;
   agx_block *entry = agx_start_block(b->shader);
   b->cursor = agx_after_block(entry);

   agx_mov_imm_to(b, reg(0), 7);
   agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_iadd_to(b, reg(8), reg(4), reg(0), 0);
   agx_bitop_to(b, reg(4), reg(0), agx_immediate(0), UTIL_LUT2(a));
   agx_unit_test(b, reg(4));

   agx_opt_register_cache(b->shader);

   unsigned movs = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
         movs++;
   }
   EXPECT_EQ(movs, 2u);
}

TEST(RegisterCache, Agx3bCubeSampleInvalidatesPhysicalCopyCache)
{
   /* AGX3B cube samples write undeclared physical CEM scratch GPRs during
    * packing (src[6]/+4/+6 and fixed r0/r7/r2 for immediate-descriptor cubes).
    * An identical MOV_IMM or register copy after a cube sample must NOT be
    * eliminated by agx3_remove_redundant_physical_copies(). */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      SCOPED_TRACE(stage);
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(0), 0x1234);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(8), reg(0), reg(6), 0);

      agx_texture_sample_to(b, agx_register(12, AGX_SIZE_16),
                            agx_register(16, AGX_SIZE_32), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_CUBE,
                            AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);

      /* Identical copies to r0 (immediate-descriptor CEM target) and r6 after
       * the cube sample must both survive. */
      agx_mov_imm_to(b, reg(0), 0x1234);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(0), reg(6), 0);
      agx_unit_test(b, reg(10));

      agx_opt_register_cache(b->shader);

      unsigned mov_imms = 0, movs = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x1234)
            mov_imms++;
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
      }
      EXPECT_EQ(mov_imms, 2u);
      EXPECT_EQ(movs, 2u);
   }
}

TEST(RegisterCache, Agx3bBoundsCacheWindowInLongBlock)
{
   Shader s(AGX_ISA_ENCODING_AGX3B);
   agx_builder *b = s.b;
   agx_block *entry = agx_start_block(b->shader);
   b->cursor = agx_after_block(entry);

   /* r0 is read 20 ALU instructions later (cold); r2 is read 2 instructions
    * later (hot). AGX3B caches r2 and leaves r0 uncached. */
   agx_instr *cold_def = agx_iadd_to(b, reg(0), reg(4), reg(6), 0);
   agx_instr *hot_def = agx_iadd_to(b, reg(2), reg(4), reg(6), 0);
   agx_iadd_to(b, reg(8), reg(10), reg(12), 0);
   agx_iadd_to(b, reg(14), reg(2), reg(8), 0);
   for (unsigned i = 0; i < 18; ++i)
      agx_iadd_to(b, reg(16), reg(16), reg(14), 0);
   agx_iadd_to(b, reg(18), reg(0), reg(16), 0);
   agx_unit_test(b, reg(18));

   agx_opt_register_cache(b->shader);

   EXPECT_FALSE(cold_def->dest[0].cache);
   EXPECT_TRUE(hot_def->dest[0].cache);
}

TEST(RegisterCache, Agx2RemovesRedundantPhysicalCopiesAllStages)
{
   struct {
      enum agx_isa_encoding enc;
      mesa_shader_stage stage;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT},
      {AGX_ISA_ENCODING_AGX2, MESA_SHADER_VERTEX},
   };

   for (const auto &c : cases) {
      Shader s(c.enc);
      agx_builder *b = s.b;
      b->shader->stage = c.stage;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* Back-to-back identical MOV_IMM and BITOP(UTIL_LUT2(a)) copies should
       * each collapse to a single instruction without extending live ranges. */
      agx_mov_imm_to(b, reg(0), 0x4242);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(8), reg(0), reg(6), 0);
      agx_mov_imm_to(b, reg(0), 0x4242);
      agx_bitop_to(b, reg(6), reg(4), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(8), reg(0), 0);
      agx_iadd_to(b, reg(12), reg(10), reg(6), 0);
      agx_unit_test(b, reg(12));

      agx_opt_register_cache(b->shader);

      unsigned mov_imms = 0, movs = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x4242)
            mov_imms++;
         if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            movs++;
      }
      EXPECT_EQ(mov_imms, 1u);
      EXPECT_EQ(movs, 1u);
   }
}

TEST(RegisterCache, Agx2CachesLoopCompareCounterAcrossBackEdge)
{
   Shader s(AGX_ISA_ENCODING_AGX2);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit);

   b->cursor = agx_after_block(pre);
   agx_mov_imm_to(b, reg(0), 0);
   agx_mov_imm_to(b, reg(2), 16);

   b->cursor = agx_after_block(hdr);
   agx_iadd_to(b, reg(0), reg(0), agx_immediate(1), 0);
   agx_instr *cmp =
      agx_while_icmp(b, reg(0), reg(2), 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, reg(0));
   agx_stop(b);

   agx_opt_register_cache(b->shader);

   EXPECT_TRUE(cmp->src[0].cache);
   EXPECT_FALSE(cmp->src[0].discard);
}

TEST(RegisterCache, StaticTpsSpillFillForwardingAndRedundantElimination)
{
   const struct {
      enum agx_isa_encoding enc;
      mesa_shader_stage stage;
      bool pack_agx3;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, MESA_SHADER_VERTEX, true},
      {AGX_ISA_ENCODING_AGX3C, MESA_SHADER_FRAGMENT, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.enc);
      SCOPED_TRACE(c.stage);
      Shader s(c.enc);
      agx_builder *b = s.b;
      b->shader->stage = c.stage;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* 32-bit spill store, redundant duplicate store, redundant self-load,
       * and fill into another live register (forwarded to BITOP copy). */
      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_instr *first_use = agx_iadd_to(b, reg(6), reg(4), reg(2), 0);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(10), reg(8), reg(6), 0);

      /* Live-in TPS slot: first load stays, self-load & re-spill are removed,
       * and load to a second register forwards to a physical register copy. */
      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(14), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(16), reg(14), reg(10), 0);

      /* 16-bit half spill/fill forwarding. */
      const agx_index h20 = agx_register(20, AGX_SIZE_16);
      const agx_index h21 = agx_register(21, AGX_SIZE_16);
      agx_stack_store(b, h20, agx_immediate(80), AGX_FORMAT_I16, 1);
      agx_stack_load_to(b, h21, agx_immediate(80), AGX_FORMAT_I16, 1);
      agx_stop(b);

      agx_opt_register_cache(b->shader);

      unsigned stores = 0, loads = 0, reg_copies = 0;
      agx_instr *copy_from_r4 = NULL;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_STORE)
            stores++;
         else if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
         else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a) &&
                  I->src[0].type == AGX_INDEX_REGISTER) {
            reg_copies++;
            if (I->dest[0].value == 8 && I->src[0].value == 4)
               copy_from_r4 = I;
         }
      }

      /* Expect 2 stores (32-bit @32, 16-bit @80), 1 live-in load (@64), and
       * 3 forwarded physical copies (r8<-r4, r14<-r12, h21<-h20). */
      EXPECT_EQ(stores, 2u);
      EXPECT_EQ(loads, 1u);
      EXPECT_EQ(reg_copies, 3u);
      ASSERT_NE(copy_from_r4, nullptr);
      /* Register-cache liveness recomputation must keep r4 live until the
       * forwarded copy, then discard it there. */
      EXPECT_FALSE(first_use->src[0].discard);
      EXPECT_TRUE(copy_from_r4->src[0].discard);

      if (c.pack_agx3) {
         struct util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << "AGX3 pack failed: " << agx3_last_pack_refusal();
         EXPECT_GT(bin.size, 0u);
         util_dynarray_fini(&bin);
      }
   }
}

TEST(RegisterCache, StaticTpsForwardsImmediatesAndUniformsAcrossClobbersAndTexture)
{
   Shader s(AGX_ISA_ENCODING_AGX3B);
   agx_builder *b = s.b;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = false;
   agx_block *entry = agx_start_block(b->shader);
   b->cursor = agx_after_block(entry);

   /* Store immediate, uniform, and dynamic register values to TPS. */
   agx_mov_imm_to(b, reg(4), 0x3f800000);
   agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);

   agx_bitop_to(b, reg(6), agx_uniform(10, AGX_SIZE_32), agx_zero(),
                UTIL_LUT2(a));
   agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);

   agx_iadd_to(b, reg(12), reg(0), reg(2), 0);
   agx_stack_store(b, reg(12), agx_immediate(48), AGX_FORMAT_I32, 1);

   /* Clobber r4 and r6, then issue a cube texture sample (which resets GPR
    * value tracking because packing can clobber undeclared GPRs, while TPS
    * contents remain intact). */
   agx_iadd_to(b, reg(4), reg(0), reg(0), 0);
   agx_iadd_to(b, reg(6), reg(2), reg(2), 0);
   agx_texture_sample_to(b, agx_register(20, AGX_SIZE_16),
                         agx_register(24, AGX_SIZE_32), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_immediate(0),
                         agx_null(), AGX_DIM_CUBE, AGX_LOD_MODE_AUTO_LOD, 0xf,
                         false, false, false, AGX_GATHER_NONE, false);

   /* Reloads of immediate and uniform slots forward even across clobbers and
    * texture samples; reload of the dynamic slot must stay a STACK_LOAD. */
   agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
   agx_stack_load_to(b, reg(14), agx_immediate(48), AGX_FORMAT_I32, 1);
   agx_iadd_to(b, reg(16), reg(8), reg(10), 0);
   agx_iadd_to(b, reg(18), reg(16), reg(14), 0);
   agx_stop(b);

   agx_opt_register_cache(b->shader);

   unsigned loads = 0;
   bool saw_imm_forward = false;
   bool saw_uni_forward = false;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_STACK_LOAD) {
         loads++;
         EXPECT_EQ(I->dest[0].value, 14u);
      } else if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 8 &&
                 I->imm == 0x3f800000) {
         saw_imm_forward = true;
      } else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a) &&
                 I->dest[0].value == 10 &&
                 I->src[0].type == AGX_INDEX_UNIFORM && I->src[0].value == 10) {
         saw_uni_forward = true;
      }
   }

   EXPECT_EQ(loads, 1u);
   EXPECT_TRUE(saw_imm_forward);
   EXPECT_TRUE(saw_uni_forward);

   /* Verify forwarded MOV_IMM and uniform copies pack cleanly on AGX3B. */
   {
      Shader p(AGX_ISA_ENCODING_AGX3B);
      agx_builder *pb = p.b;
      pb->shader->stage = MESA_SHADER_COMPUTE;
      pb->shader->any_cf = false;
      agx_block *blk = agx_start_block(pb->shader);
      pb->cursor = agx_after_block(blk);

      agx_mov_imm_to(pb, reg(4), 0x3f800000);
      agx_stack_store(pb, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_bitop_to(pb, reg(6), agx_uniform(10, AGX_SIZE_32), agx_zero(),
                   UTIL_LUT2(a));
      agx_stack_store(pb, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_iadd_to(pb, reg(4), reg(0), reg(2), 0);
      agx_iadd_to(pb, reg(6), reg(0), reg(2), 0);
      agx_stack_load_to(pb, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(pb, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_iadd_to(pb, reg(12), reg(8), reg(10), 0);
      agx_stop(pb);

      agx_opt_register_cache(pb->shader);

      unsigned rem_loads = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            rem_loads++;
      }
      EXPECT_EQ(rem_loads, 0u);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(pb->shader, &bin))
         << "AGX3B pack failed after imm/uni TPS forward: "
         << agx3_last_pack_refusal();
      EXPECT_GT(bin.size, 0u);
      util_dynarray_fini(&bin);
   }
}

TEST(RegisterCache, StaticTpsPartialOverwriteAndHazardsInvalidate)
{
   /* 1. Partial 16-bit overwrite of upper half invalidates 32-bit forwarding. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, agx_register(6, AGX_SIZE_16), agx_immediate(34),
                      AGX_FORMAT_I16, 1);
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(8));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, 1u);
   }

   /* 2. Dynamic STACK_STORE and STACK_ADJUST invalidate TPS tracking. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x1234);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(6), reg(2), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);

      agx_mov_imm_to(b, reg(8), 0x5678);
      agx_stack_store(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_stack_adjust(b, 16);
      agx_stack_load_to(b, reg(8), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(4));
      agx_unit_test(b, reg(8));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, 2u);
   }

   /* 3. DEVICE_LOAD preserves unrelated GPRs & TPS, invalidates its own dest. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_iadd_to(b, reg(4), reg(0), reg(2), 0);
      agx_iadd_to(b, reg(6), reg(0), reg(4), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_store(b, reg(6), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_device_load_to(b, reg(6), agx_uniform(0, AGX_SIZE_64),
                         agx_immediate(0), AGX_FORMAT_I32, 0x1, 0, false);
      /* r4 survived DEVICE_LOAD -> forwards to copy; r6 was overwritten -> stays load. */
      agx_stack_load_to(b, reg(8), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(10), agx_immediate(40), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(8));
      agx_unit_test(b, reg(10));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      bool forwarded_r4 = false;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD) {
            loads++;
            EXPECT_EQ(I->dest[0].value, 10u);
         } else if (I->op == AGX_OPCODE_BITOP &&
                    I->truth_table == UTIL_LUT2(a) &&
                    I->dest[0].value == 8 && I->src[0].value == 4) {
            forwarded_r4 = true;
         }
      }
      EXPECT_EQ(loads, 1u);
      EXPECT_TRUE(forwarded_r4);
   }

   /* 4. Preambles and AGX3C compute keep static TPS ops untouched. */
   for (bool is_preamble : {true, false}) {
      Shader s(is_preamble ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->is_preamble = is_preamble;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x4242);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_unit_test(b, reg(4));

      agx_opt_register_cache(b->shader);

      unsigned loads = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
      }
      EXPECT_EQ(loads, 1u);
   }

   /* 5. AGX2 inserts scoreboard waits before agx_opt_register_cache(). Back-to-
    *    back live-in loads of the same TPS offset into disjoint registers must
    *    stay separate STACK_LOADs so no synchronous copy reads before WAIT. */
   {
      Shader s(AGX_ISA_ENCODING_AGX2);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_stack_load_to(b, reg(12), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_stack_load_to(b, reg(14), agx_immediate(64), AGX_FORMAT_I32, 1);
      agx_iadd_to(b, reg(16), reg(14), reg(10), 0);
      agx_iadd_to(b, reg(18), reg(12), reg(16), 0);
      agx_stop(b);

      agx_insert_waits(b->shader);
      agx_opt_register_cache(b->shader);

      unsigned loads = 0, copies = 0, waits = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD)
            loads++;
         else if (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a))
            copies++;
         else if (I->op == AGX_OPCODE_WAIT)
            waits++;
      }
      EXPECT_EQ(loads, 2u);
      EXPECT_EQ(copies, 0u);
      EXPECT_GE(waits, 1u);
   }
}

TEST(RegisterCache, BitopAndIaddPhysicalCopyAndImmediateTracking)
{
   /* 1. BITOP identities, immediate/const LUT2, UTIL_LUT2(b), live-in self-copy,
    *    IADD-by-zero/imm folding, and TPS immediate forwarding from BITOP. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      /* Live-in self-copies removed. */
      agx_bitop_to(b, reg(0), reg(0), agx_immediate(0), UTIL_LUT2(a | b));
      agx_iadd_to(b, reg(0), reg(0), agx_immediate(0), 0);

      /* UTIL_LUT2(b) copy + duplicate removed. */
      agx_bitop_to(b, reg(2), agx_immediate(0), reg(0), UTIL_LUT2(b));
      agx_bitop_to(b, reg(2), reg(0), agx_immediate(0), UTIL_LUT2(a));

      /* Constant zero via a ^ a -> redundant mov_imm 0 removed + TPS forwards to MOV_IMM. */
      agx_bitop_to(b, reg(4), reg(0), reg(0), UTIL_LUT2(a ^ b));
      agx_mov_imm_to(b, reg(4), 0);
      agx_stack_store(b, reg(4), agx_immediate(32), AGX_FORMAT_I32, 1);
      agx_mov_imm_to(b, reg(4), 99);
      agx_stack_load_to(b, reg(6), agx_immediate(32), AGX_FORMAT_I32, 1);

      /* Known-immediate IADD + BITOP folding -> redundant mov_imm removed. */
      agx_bitop_to(b, reg(8), agx_immediate(0x10), agx_immediate(0), UTIL_LUT2(a));
      agx_iadd_to(b, reg(10), reg(8), agx_immediate(5), 0);
      agx_mov_imm_to(b, reg(10), 0x15);

      /* Partial-half zero tracking: bitop.32 r12, r0, #0xff, a & b clears high half r13h. */
      agx_bitop_to(b, reg(12), reg(0), agx_immediate(0xff), UTIL_LUT2(a & b));
      agx_mov_imm_to(b, agx_register(13, AGX_SIZE_16), 0);

      agx_unit_test(b, reg(2));
      agx_unit_test(b, reg(6));
      agx_unit_test(b, reg(10));
      agx_unit_test(b, reg(12));

      agx_opt_register_cache(b->shader);

      unsigned live_in_self_ops = 0;
      unsigned r2_copies = 0;
      unsigned r4_mov0 = 0;
      unsigned stack_loads = 0;
      bool r6_forwarded_imm0 = false;
      unsigned r10_mov15 = 0;
      unsigned r13h_mov0 = 0;

      agx_foreach_instr_in_block(entry, I) {
         if (I->nr_dests == 1 && I->dest[0].value == 0)
            live_in_self_ops++;
         if (I->op == AGX_OPCODE_BITOP && I->dest[0].value == 2)
            r2_copies++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 4 && I->imm == 0)
            r4_mov0++;
         if (I->op == AGX_OPCODE_STACK_LOAD)
            stack_loads++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 6 && I->imm == 0)
            r6_forwarded_imm0 = true;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 10 && I->imm == 0x15)
            r10_mov15++;
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 13 &&
             I->dest[0].size == AGX_SIZE_16 && I->imm == 0)
            r13h_mov0++;
      }

      EXPECT_EQ(live_in_self_ops, 0u);
      EXPECT_EQ(r2_copies, 1u);
      EXPECT_EQ(r4_mov0, 0u);
      EXPECT_EQ(stack_loads, 0u);
      EXPECT_TRUE(r6_forwarded_imm0);
      EXPECT_EQ(r10_mov15, 0u);
      EXPECT_EQ(r13h_mov0, 0u);
   }

   /* 2. Negative controls: tex_staged copies and shifted/negated/widening IADDs
    *    must never be eliminated. */
   {
      Shader s(AGX_ISA_ENCODING_AGX3B);
      agx_builder *b = s.b;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = false;
      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);

      agx_mov_imm_to(b, reg(4), 0x77);
      agx_instr *staged = agx_mov_imm_to(b, reg(4), 0x77);
      staged->agx3_tex_coord_stage = true;
      staged->agx3_tex_coord_start = true;

      /* Shifted IADD by 0 is (r0 << 1), NOT a no-op. */
      agx_iadd_to(b, reg(0), reg(0), agx_immediate(0), 1);
      /* Widening 16->32 IADD by 0 is NOT a 32-bit self-copy. */
      agx_iadd_to(b, reg(2), agx_register(2, AGX_SIZE_16), agx_immediate(0), 0);
      /* Negated src0 (-r6 + 0) is NOT a no-op. */
      agx_iadd_to(b, reg(6), agx_neg(reg(6)), agx_immediate(0), 0);

      agx_unit_test(b, reg(0));
      agx_unit_test(b, reg(2));
      agx_unit_test(b, reg(4));
      agx_unit_test(b, reg(6));

      agx_opt_register_cache(b->shader);

      unsigned mov77 = 0, iadds = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == 4 && I->imm == 0x77)
            mov77++;
         if (I->op == AGX_OPCODE_IADD)
            iadds++;
      }
      EXPECT_EQ(mov77, 2u);
      EXPECT_EQ(iadds, 3u);
   }
}
