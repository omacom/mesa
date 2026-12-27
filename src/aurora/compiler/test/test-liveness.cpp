/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <random>
#include <vector>
#include <gtest/gtest.h>

/* Large CFGs (blocks x SSA words past the dense slab cap) take the word-wise
 * path of agx_compute_liveness(). Check it against a plain round-robin solve
 * of the same equations on a random CFG with loops and phis: live_in,
 * live_out and every source's kill flag. Then move the extra uses and solve
 * again, which rebuilds every live set from the nodes of the old one. */
TEST(Liveness, LargeCfgMatchesReference)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   std::mt19937 rng(1234);

   const unsigned nr_blocks = 1100;
   std::vector<agx_block *> blocks = {agx_start_block(ctx)};
   for (unsigned i = 1; i < nr_blocks; ++i)
      blocks.push_back(agx_test_block(ctx));

   for (unsigned i = 0; i + 1 < nr_blocks; ++i) {
      agx_block_add_successor(blocks[i], blocks[i + 1]);
      if (rng() % 4 == 0) {
         unsigned j = rng() % nr_blocks;
         if (j != i + 1)
            agx_block_add_successor(blocks[i], blocks[j]);
      }
   }

   /* Spread the values over the whole SSA space (>1M block x word slab). */
   std::vector<agx_index> vals;
   for (unsigned i = 0; i < 400; ++i) {
      b->cursor = agx_after_block(blocks[0]);
      vals.push_back(agx_mov_imm(b, 32, i));
      for (unsigned k = 0; k < 80; ++k)
         agx_temp(ctx, AGX_SIZE_32);
   }
   auto pick = [&]() { return vals[rng() % vals.size()]; };

   for (unsigned i = 1; i < nr_blocks; ++i) {
      agx_block *blk = blocks[i];
      unsigned nr_preds = util_dynarray_num_elements(&blk->predecessors,
                                                     agx_block *);
      b->cursor = agx_after_block(blk);
      if (nr_preds >= 2 && rng() % 2) {
         agx_index dst = agx_temp(ctx, AGX_SIZE_32);
         agx_instr *phi = agx_phi_to(b, dst, nr_preds);
         for (unsigned p = 0; p < nr_preds; ++p)
            phi->src[p] = pick();
         vals.push_back(dst);
      }
      for (unsigned k = rng() % 4; k > 0; --k)
         vals.push_back(agx_iadd(b, pick(), pick(), 0));
      if (rng() % 3 == 0)
         agx_unit_test(b, pick());
   }
   ASSERT_GT((uint64_t)ctx->num_blocks * BITSET_WORDS(ctx->alloc), 1048576u);

   auto check = [&]() {
      /* Reference: iterate every block until nothing changes. */
      const unsigned n = ctx->alloc;
      std::vector<std::vector<bool>> in(nr_blocks, std::vector<bool>(n)),
         out(nr_blocks, std::vector<bool>(n));
      auto walk = [&](agx_block *blk, std::vector<bool> live, bool mark) {
         agx_foreach_instr_in_block_rev(blk, I) {
            if (I->op == AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(I, d)
               live[I->dest[d].value] = false;
            agx_foreach_ssa_src(I, s) {
               if (mark) {
                  EXPECT_EQ(I->src[s].kill, !live[I->src[s].value]);
               }
               live[I->src[s].value] = true;
            }
         }
         return live;
   };
   for (bool progress = true; progress;) {
      progress = false;
      for (agx_block *blk : blocks) {
         std::vector<bool> o(n);
         agx_foreach_successor(blk, succ) {
            std::vector<bool> prop = in[succ->index];
            agx_foreach_phi_in_block(succ, phi)
               prop[phi->dest[0].value] = false;
            unsigned p = agx_predecessor_index(succ, blk);
            agx_foreach_phi_in_block(succ, phi)
               prop[phi->src[p].value] = true;
            for (unsigned v = 0; v < n; ++v)
               o[v] = o[v] || prop[v];
         }
         std::vector<bool> i = walk(blk, o, false);
         if (o != out[blk->index] || i != in[blk->index]) {
            out[blk->index] = o;
            in[blk->index] = i;
            progress = true;
         }
      }
   }

   for (agx_block *blk : blocks) {
      std::vector<bool> got_in(n), got_out(n);
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_in, v)
         got_in[v] = true;
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v)
         got_out[v] = true;
      EXPECT_EQ(got_in, in[blk->index]) << "live_in of block " << blk->index;
      EXPECT_EQ(got_out, out[blk->index]) << "live_out of block " << blk->index;
      walk(blk, out[blk->index], true);
      agx_foreach_phi_in_block(blk, phi) {
         agx_foreach_src(phi, s)
            EXPECT_FALSE(phi->src[s].kill);
      }
   }
   };

   agx_compute_liveness(ctx);
   check();

   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op == AGX_OPCODE_UNIT_TEST)
         agx_remove_instruction(I);
   }
   for (unsigned i = 1; i < nr_blocks; ++i) {
      if (rng() % 3 == 0) {
         b->cursor = agx_after_block(blocks[i]);
         agx_unit_test(b, pick());
      }
   }
   agx_compute_liveness(ctx);
   check();

   ralloc_free(mem);
}

/* Keep a loop's phi, back-edge operand and invariant in the same word.
 * Removing the exit use should drop only the invariant from the cycle,
 * including when the previous sparse nodes are reused. */
TEST(Liveness, LargeCfgLoopWordMasks)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   agx_index init = agx_mov_imm(b, 32, 1);
   agx_index invariant = agx_mov_imm(b, 32, 2);
   agx_index carried = agx_temp(ctx, AGX_SIZE_32);
   agx_index next = agx_temp(ctx, AGX_SIZE_32);
   b->cursor = agx_after_block(loop);
   agx_instr *phi = agx_phi_to(b, carried, 2);
   phi->src[0] = init;
   phi->src[1] = next;
   agx_instr *add = agx_iadd_to(b, next, carried, carried, 0);
   b->cursor = agx_after_block(exit);
   agx_instr *use = agx_unit_test(b, invariant);

   /* Pad with an empty tail and unused values to cross the dense slab cap. */
   agx_block *tail = exit;
   while (ctx->num_blocks < 1024) {
      agx_block *block = agx_test_block(ctx);
      agx_block_add_successor(tail, block);
      tail = block;
   }
   while (ctx->alloc < 32769)
      agx_temp(ctx, AGX_SIZE_32);
   ASSERT_GT((uint64_t)ctx->num_blocks * BITSET_WORDS(ctx->alloc), 1048576u);

   for (bool needed : {true, false}) {
      if (!needed)
         agx_remove_instruction(use);
      agx_compute_liveness(ctx);
      EXPECT_TRUE(u_sparse_bitset_test(&entry->live_out, init.value));
      EXPECT_FALSE(u_sparse_bitset_test(&entry->live_out, carried.value));
      EXPECT_TRUE(u_sparse_bitset_test(&loop->live_in, carried.value));
      EXPECT_FALSE(u_sparse_bitset_test(&loop->live_in, next.value));
      EXPECT_FALSE(u_sparse_bitset_test(&loop->live_out, carried.value));
      EXPECT_TRUE(u_sparse_bitset_test(&loop->live_out, next.value));
      EXPECT_EQ(u_sparse_bitset_test(&loop->live_in, invariant.value), needed);
      EXPECT_EQ(u_sparse_bitset_test(&loop->live_out, invariant.value), needed);
      EXPECT_FALSE(phi->src[0].kill);
      EXPECT_FALSE(phi->src[1].kill);
      EXPECT_TRUE(add->src[0].kill);
      EXPECT_FALSE(add->src[1].kill);
   }
   ralloc_free(mem);
}

/* Grow, shrink, move and empty the sparse node ranges between solves.
 * A new prefix can temporarily sort after the old unused suffix. Check
 * both in-order iteration and key lookup after every transition. */
TEST(Liveness, LargeCfgRewriteSparseNodes)
{
   void *mem = ralloc_context(NULL);
   auto *b = agx_test_builder(mem);
   auto *ctx = b->shader;
   auto *entry = agx_start_block(ctx);
   auto *middle = agx_test_block(ctx);
   auto *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, middle);
   agx_block_add_successor(middle, exit);
   std::vector<agx_index> vals;
   for (unsigned i = 0; i < 64; ++i) {
      while (ctx->alloc < 1024 * i)
         agx_temp(ctx, AGX_SIZE_32);
      vals.push_back(agx_mov_imm(b, 32, i));
   }

   while (ctx->num_blocks < 544)
      agx_test_block(ctx);
   ASSERT_GT((uint64_t)ctx->num_blocks * BITSET_WORDS(ctx->alloc), 1048576u);

   for (unsigned n : {64u, 5u, 1u, 17u, 0u, 3u, 64u}) {
      b->cursor = agx_after_block(exit);
      std::vector<agx_instr *> uses;
      for (unsigned i = 64 - n; i < 64; ++i)
         uses.push_back(agx_unit_test(b, vals[i]));
      agx_compute_liveness(ctx);

      for (auto *set : {&entry->live_out, &middle->live_in, &middle->live_out,
                        &exit->live_in}) {
         unsigned index = 64 - n;
         U_SPARSE_BITSET_FOREACH_SET(set, v) {
            ASSERT_LT(index, 64u);
            EXPECT_EQ(v, vals[index++].value);
            EXPECT_TRUE(u_sparse_bitset_test(set, v));
         }
         EXPECT_EQ(index, 64u);
      }

      for (auto *use : uses) {
         EXPECT_TRUE(use->src[0].kill);
         agx_remove_instruction(use);
      }
   }
   ralloc_free(mem);
}

/* Exercise the dense 64-bit TLS slab path with >64 sparse-bitset nodes
 * (>65536 SSA indices) so liveness_recycle_nodes() hits its overflow free
 * path, and verify selective [min, max) TLS slab clearing leaves no stale
 * bits for subsequent shaders on the same thread. */
TEST(Liveness, DenseTlsSlabAndNodePoolOverflow)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;

   agx_block *b0 = agx_start_block(ctx);
   agx_block *b1 = agx_test_block(ctx);
   agx_block *b2 = agx_test_block(ctx);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   /* 72 values spaced 1024 SSA indices apart -> 72 distinct 1024-bit nodes
    * (> 64-entry node_pool), while 3 * BITSET_WORDS(73728) << 1048576 stays on
    * the dense TLS slab path (slab_words64 > 2048 stack slab). */
   std::vector<agx_index> vals;
   b->cursor = agx_after_block(b0);
   for (unsigned i = 0; i < 72; ++i) {
      vals.push_back(agx_mov_imm(b, 32, i));
      for (unsigned k = 0; k < 1023; ++k)
         agx_temp(ctx, AGX_SIZE_32);
   }

   b->cursor = agx_after_block(b2);
   for (agx_index v : vals)
      agx_unit_test(b, v);

   ASSERT_LE((uint64_t)ctx->num_blocks * BITSET_WORDS(ctx->alloc), 1048576u);

   /* First solve populates 72 nodes in b1->live_in and b1->live_out (144 total
    * recycled nodes on the second solve, overflowing the 64-entry pool). */
   agx_compute_liveness(ctx);
   agx_compute_liveness(ctx);

   unsigned count_in = 0, count_out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&b1->live_in, v) {
      EXPECT_EQ(v % 1024u, 0u);
      count_in++;
   }
   U_SPARSE_BITSET_FOREACH_SET(&b1->live_out, v) {
      EXPECT_EQ(v % 1024u, 0u);
      count_out++;
   }
   EXPECT_EQ(count_in, vals.size());
   EXPECT_EQ(count_out, vals.size());
   ralloc_free(mem);

   /* Follow-up shader reusing the same TLS slab with disjoint live indices. */
   mem = ralloc_context(NULL);
   b = agx_test_builder(mem);
   ctx = b->shader;
   b0 = agx_start_block(ctx);
   b1 = agx_test_block(ctx);
   b2 = agx_test_block(ctx);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   b->cursor = agx_after_block(b0);
   for (unsigned k = 0; k < 500; ++k)
      agx_temp(ctx, AGX_SIZE_32);
   agx_index kept = agx_mov_imm(b, 32, 0x1234);
   for (unsigned k = 0; k < 40000; ++k)
      agx_temp(ctx, AGX_SIZE_32);

   b->cursor = agx_after_block(b2);
   agx_unit_test(b, kept);

   agx_compute_liveness(ctx);

   std::vector<unsigned> got_in, got_out;
   U_SPARSE_BITSET_FOREACH_SET(&b1->live_in, v)
      got_in.push_back(v);
   U_SPARSE_BITSET_FOREACH_SET(&b1->live_out, v)
      got_out.push_back(v);
   ASSERT_EQ(got_in.size(), 1u);
   ASSERT_EQ(got_out.size(), 1u);
   EXPECT_EQ(got_in[0], kept.value);
   EXPECT_EQ(got_out[0], kept.value);
   ralloc_free(mem);
}

TEST(Liveness, OversizedSlabDoesNotGrowTlsCap)
{
   /* Build a multi-block shader whose dense liveness slab exceeds the 256 KiB
    * per-thread TLS cap (64 blocks x 16384 SSAs -> words64=256, total64=16384,
    * slab_words64=65792 -> 514 KiB) while still staying under the dense fast
    * path threshold (64 * 512 = 32768 <= 1048576). Verify exact liveness and
    * that the retained TLS slab stays bounded at <= 256 KiB. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   const unsigned nblocks = 64;
   agx_block *blocks[64];
   blocks[0] = agx_start_block(b->shader);
   for (unsigned i = 1; i < nblocks; ++i) {
      blocks[i] = agx_test_block(b->shader);
      agx_block_add_successor(blocks[i - 1], blocks[i]);
   }

   b->cursor = agx_after_block(blocks[0]);
   agx_index live_a = agx_mov_imm(b, 32, 0x1111);
   for (unsigned k = 0; k < 8000; ++k)
      agx_temp(b->shader, AGX_SIZE_32);
   agx_index live_b = agx_mov_imm(b, 32, 0x2222);
   for (unsigned k = 0; k < 8384; ++k)
      agx_temp(b->shader, AGX_SIZE_32);

   b->cursor = agx_after_block(blocks[nblocks - 1]);
   agx_unit_test(b, live_a);
   agx_unit_test(b, live_b);

   const size_t words64 = DIV_ROUND_UP(b->shader->alloc, 64u);
   const size_t slab_bytes = (4u * nblocks * words64 + words64) * sizeof(uint64_t);
   ASSERT_GT(slab_bytes, 256u * 1024u);
   ASSERT_LE((uint64_t)b->shader->num_blocks * BITSET_WORDS(b->shader->alloc), 1048576u);

   agx_compute_liveness(b->shader);

   EXPECT_LE(agx_liveness_tls_slab_bytes(), 256u * 1024u);

   for (unsigned i = 1; i < nblocks - 1; ++i) {
      EXPECT_TRUE(u_sparse_bitset_test(&blocks[i]->live_in, live_a.value));
      EXPECT_TRUE(u_sparse_bitset_test(&blocks[i]->live_in, live_b.value));
      EXPECT_TRUE(u_sparse_bitset_test(&blocks[i]->live_out, live_a.value));
      EXPECT_TRUE(u_sparse_bitset_test(&blocks[i]->live_out, live_b.value));
   }

   /* Follow-up medium shader must still allocate/reuse the bounded TLS slab
    * cleanly and compute exact liveness. */
   void *mem2 = ralloc_context(NULL);
   agx_builder *b2 = agx_test_builder(mem2);
   agx_block *m0 = agx_start_block(b2->shader);
   agx_block *m1 = agx_test_block(b2->shader);
   agx_block *m2 = agx_test_block(b2->shader);
   agx_block_add_successor(m0, m1);
   agx_block_add_successor(m1, m2);

   b2->cursor = agx_after_block(m0);
   agx_index kept = agx_mov_imm(b2, 32, 0x4242);
   for (unsigned k = 0; k < 20000; ++k)
      agx_temp(b2->shader, AGX_SIZE_32);
   b2->cursor = agx_after_block(m2);
   agx_unit_test(b2, kept);

   agx_compute_liveness(b2->shader);

   EXPECT_GT(agx_liveness_tls_slab_bytes(), 0u);
   EXPECT_LE(agx_liveness_tls_slab_bytes(), 256u * 1024u);
   EXPECT_TRUE(u_sparse_bitset_test(&m1->live_in, kept.value));
   EXPECT_TRUE(u_sparse_bitset_test(&m1->live_out, kept.value));
   ralloc_free(mem2);
   ralloc_free(mem);
}
