/*
 * Copyright 2026 AxxzyWasTaken
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>

/* A context cloned after instruction selection must map NIR blocks to its own
 * blocks, exactly as the source context maps them to its blocks:
 * agx_reconverged_mrt_tail() looks the fragment tail up through that table.
 */
TEST(ClonePreIlp, KeepsNirBlockMap)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_context *ctx = rzalloc(mem_ctx, agx_context);
   list_inithead(&ctx->blocks);

   agx_block *blocks[3];
   for (unsigned i = 0; i < 3; ++i) {
      agx_block *blk = rzalloc(ctx, agx_block);
      blk->index = i;
      blk->predecessors = UTIL_DYNARRAY_INIT;
      list_inithead(&blk->instructions);
      list_addtail(&blk->link, &ctx->blocks);
      blocks[i] = blk;
   }
   blocks[0]->successors[0] = blocks[1];
   blocks[1]->successors[0] = blocks[2];
   ctx->num_blocks = 3;

   for (unsigned i = 0; i < 3; ++i) {
      agx_builder b = agx_init_builder(ctx, agx_after_block(blocks[i]));
      agx_mov_imm_to(&b, agx_register(2 * i, AGX_SIZE_32), i);
   }

   /* NIR block 0 -> AIR 0, NIR 1 -> AIR 2, NIR 2 -> none, NIR 3 -> AIR 1 */
   ctx->num_indexed_nir_blocks = 4;
   ctx->indexed_nir_blocks = rzalloc_array(ctx, agx_block *, 4);
   ctx->indexed_nir_blocks[0] = blocks[0];
   ctx->indexed_nir_blocks[1] = blocks[2];
   ctx->indexed_nir_blocks[3] = blocks[1];

   agx_context *clone = agx_clone_pre_ilp_ctx(ctx, NULL, NULL, NULL);
   ASSERT_NE(clone, nullptr);
   ASSERT_NE(clone->indexed_nir_blocks, nullptr);
   EXPECT_EQ(clone->num_indexed_nir_blocks, 4u);

   agx_block *cloned[3] = {NULL};
   agx_foreach_block(clone, blk) {
      ASSERT_LT(blk->index, 3u);
      cloned[blk->index] = blk;
   }

   for (unsigned i = 0; i < 4; ++i) {
      const agx_block *orig = ctx->indexed_nir_blocks[i];
      if (!orig) {
         EXPECT_EQ(clone->indexed_nir_blocks[i], nullptr);
         continue;
      }
      EXPECT_EQ(clone->indexed_nir_blocks[i], cloned[orig->index]);
      EXPECT_NE(clone->indexed_nir_blocks[i], orig);
   }

   ralloc_free(clone);
   ralloc_free(mem_ctx);
}
