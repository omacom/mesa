/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>
#include <vector>

static unsigned
count_ssa_uses_in_block(agx_block *blk, unsigned ssa)
{
   unsigned uses = 0;
   agx_foreach_instr_in_block(blk, I) {
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].value == ssa)
            uses++;
      }
   }
   return uses;
}

static unsigned
count_iadd_imm_in_block(agx_block *blk, unsigned imm)
{
   unsigned count = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_IADD && I->src[1].type == AGX_INDEX_IMMEDIATE &&
          I->src[1].value == imm)
         count++;
   }
   return count;
}

static agx_index
emit_load_burst(agx_builder *b, agx_index base, agx_index acc, unsigned count)
{
   std::vector<agx_index> vals;
   vals.reserve(count);
   for (unsigned i = 0; i < count; ++i) {
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, dst, base, agx_immediate((i % 32) * 4),
                         AGX_FORMAT_I32, 1, 0, false);
      vals.push_back(dst);
   }
   for (agx_index v : vals)
      acc = agx_iadd(b, acc, v, 0);
   return acc;
}

TEST(RematHighPressureChains, SingleUseChain)
{
   const enum agx_isa_encoding encodings[] = {
      AGX_ISA_ENCODING_AGX2,
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
   };

   for (enum agx_isa_encoding enc : encodings) {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = enc;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      /* 3-op single-use chain with a dead auxiliary constant def. */
      agx_index c = agx_mov_imm(&b, 32, 0x12345678u);
      agx_index s1 = agx_iadd(&b, root, agx_immediate(7), 0);
      agx_index s2 = agx_xor(&b, s1, c);
      agx_index derived = agx_iadd(&b, s2, agx_immediate(13), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *consumer = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc,
                                        derived, 0);
      agx_index out = agx_iadd(&b, consumer->dest[0], root, 0);
      agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(&b);

      agx_validate(ctx, "before single-use chain remat");
      ASSERT_EQ(count_ssa_uses_in_block(b0, derived.value), 1u);

      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after single-use chain remat");

      EXPECT_NE(consumer->src[1].value, derived.value);
      EXPECT_FALSE(consumer->src[1].kill);
      EXPECT_EQ(count_ssa_uses_in_block(b0, derived.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 7), 2u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 13), 2u);

      ralloc_free(mem);
   }
}

TEST(RematHighPressureChains, TiedSingleInstructionUses)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v2 = agx_iadd(&b, root, agx_immediate(5), 0);
   agx_index v3 = agx_iadd(&b, root, agx_immediate(9), 0);

   agx_index acc = emit_load_burst(&b, base, root, 48);

   /* Both operands reference v2 (use_count == 2 in one instruction). */
   agx_instr *tied2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), v2, v2, 0);
   /* All three operands reference v3 (use_count == 3 in one instruction). */
   agx_instr *tied3 =
      agx_ffma_to(&b, agx_temp(ctx, AGX_SIZE_32), v3, v3, v3);

   agx_index out = agx_iadd(&b, acc, tied2->dest[0], 0);
   out = agx_iadd(&b, out, tied3->dest[0], 0);
   out = agx_iadd(&b, out, root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before tied-use remat");
   ASSERT_EQ(count_ssa_uses_in_block(b0, v2.value), 2u);
   ASSERT_EQ(count_ssa_uses_in_block(b0, v3.value), 3u);

   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after tied-use remat");

   EXPECT_NE(tied2->src[0].value, v2.value);
   EXPECT_EQ(tied2->src[0].value, tied2->src[1].value);
   EXPECT_FALSE(tied2->src[0].kill);
   EXPECT_FALSE(tied2->src[1].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v2.value), 0u);

   EXPECT_NE(tied3->src[0].value, v3.value);
   EXPECT_EQ(tied3->src[0].value, tied3->src[1].value);
   EXPECT_EQ(tied3->src[0].value, tied3->src[2].value);
   EXPECT_FALSE(tied3->src[0].kill);
   EXPECT_FALSE(tied3->src[1].kill);
   EXPECT_FALSE(tied3->src[2].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v3.value), 0u);

   EXPECT_EQ(count_iadd_imm_in_block(b0, 5), 2u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 9), 2u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, MultiUsePrefixPreservedAndSuffixRewritten)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v = agx_iadd(&b, root, agx_immediate(19), 0);

   /* Immediate early use before any high-pressure region. */
   agx_instr *u0 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), root, v, 0);

   /* High-pressure burst between u0 and u1. */
   agx_index acc = emit_load_burst(&b, base, u0->dest[0], 48);

   /* Multiple suffix uses after the burst, including tied operands. */
   agx_instr *u1 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v, 0);
   agx_instr *u2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), v, v, 0);

   agx_index out = agx_iadd(&b, u1->dest[0], u2->dest[0], 0);
   out = agx_iadd(&b, out, root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before multi-use suffix remat");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after multi-use suffix remat");

   /* Prefix use stays on original v; every suffix use shares the clone. */
   EXPECT_EQ(u0->src[1].value, v.value);
   EXPECT_NE(u1->src[1].value, v.value);
   EXPECT_EQ(u2->src[0].value, u1->src[1].value);
   EXPECT_EQ(u2->src[1].value, u1->src[1].value);
   EXPECT_FALSE(u1->src[1].kill);
   EXPECT_FALSE(u2->src[0].kill);
   EXPECT_FALSE(u2->src[1].kill);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v.value), 1u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 19), 2u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, MultiUseTwoGapsReinspection)
{
   void *mem = ralloc_context(NULL);
   agx_builder *tb = agx_test_builder(mem);
   agx_context *ctx = tb->shader;
   struct agx_shader_key key = {};
   struct agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   ctx->key = &key;
   ctx->out = &info;
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->occupancy_remat_cap = 24;

   agx_block *b0 = agx_start_block(ctx);
   agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
   agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
   agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

   agx_index v = agx_iadd(&b, root, agx_immediate(11), 0);

   /* First high-pressure gap [def(v) .. u0]. */
   agx_index acc1 = emit_load_burst(&b, base, root, 40);
   agx_instr *u0 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc1, v, 0);

   /* Second, higher-pressure gap [u0 .. u1] selected first, triggering
    * re-inspection on shortened last_use[v] == pos(u0). */
   agx_index acc2 = emit_load_burst(&b, base, u0->dest[0], 56);
   agx_instr *u1 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc2, v, 0);
   agx_instr *u2 = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), u1->dest[0], v, 0);

   agx_index out = agx_iadd(&b, u2->dest[0], root, 0);
   agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&b);

   agx_validate(ctx, "before multi-gap reinspection remat");
   EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
   agx_validate(ctx, "after multi-gap reinspection remat");

   /* Both gaps split: u1/u2 share one clone, u0 uses a distinct second clone,
    * and original v has zero remaining uses. */
   EXPECT_NE(u0->src[1].value, v.value);
   EXPECT_NE(u1->src[1].value, v.value);
   EXPECT_NE(u0->src[1].value, u1->src[1].value);
   EXPECT_EQ(u2->src[1].value, u1->src[1].value);
   EXPECT_EQ(count_ssa_uses_in_block(b0, v.value), 0u);
   EXPECT_EQ(count_iadd_imm_in_block(b0, 11), 3u);

   ralloc_free(mem);
}

TEST(RematHighPressureChains, ControlFlowPinnedOutNotRewritten)
{
   /* Case 1: Live-out across a branch into successor block pins v in b0. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b1 = agx_test_block(ctx);
      agx_block_add_successor(b0, b1);

      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      agx_index v_pinned = agx_iadd(&b, root, agx_immediate(23), 0);
      agx_index v_local = agx_iadd(&b, root, agx_immediate(29), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *u_pinned =
         agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v_pinned, 0);
      agx_instr *u_local = agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32),
                                       u_pinned->dest[0], v_local, 0);
      agx_index keep_root = agx_iadd(&b, u_local->dest[0], root, 0);
      agx_device_store(&b, keep_root, base, agx_immediate(128), AGX_FORMAT_I32,
                       1, 0, false);

      agx_builder b_succ = agx_init_builder(ctx, agx_after_block(b1));
      agx_device_store(&b_succ, v_pinned, base, agx_immediate(132),
                       AGX_FORMAT_I32, 1, 0, false);
      agx_stop(&b_succ);

      agx_validate(ctx, "before cross-block pinned remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after cross-block pinned remat");

      /* v_pinned is live-out to b1 so intra-block remat leaves u_pinned alone;
       * v_local is strictly intra-block single-use so it is rematerialized. */
      EXPECT_EQ(u_pinned->src[1].value, v_pinned.value);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 23), 1u);
      EXPECT_NE(u_local->src[1].value, v_local.value);
      EXPECT_EQ(count_ssa_uses_in_block(b0, v_local.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 29), 2u);

      ralloc_free(mem);
   }

   /* Case 2: Self-loop PHI back-edge pins v via live_out. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      agx_block *exit_blk = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit_blk);

      agx_builder eb = agx_init_builder(ctx, agx_after_block(entry));
      agx_index base = agx_preload(&eb, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&eb, agx_register(4, AGX_SIZE_32));
      agx_index init = agx_mov_imm(&eb, 32, 0);

      agx_builder lb = agx_init_builder(ctx, agx_after_block(loop));
      agx_instr *phi = agx_phi_to(&lb, agx_temp(ctx, AGX_SIZE_32), 2);
      agx_index v_loop = agx_iadd(&lb, root, agx_immediate(31), 0);
      phi->src[0] = init;
      phi->src[1] = v_loop;

      agx_index acc = emit_load_burst(&lb, base, phi->dest[0], 48);
      agx_instr *u_loop =
         agx_iadd_to(&lb, agx_temp(ctx, AGX_SIZE_32), acc, v_loop, 0);
      agx_index out = agx_iadd(&lb, u_loop->dest[0], root, 0);
      agx_device_store(&lb, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_if_icmp(&lb, out, agx_zero(), 1, AGX_ICOND_UEQ, false, exit_blk);

      agx_builder xb = agx_init_builder(ctx, agx_after_block(exit_blk));
      agx_stop(&xb);

      agx_validate(ctx, "before self-loop phi remat");
      EXPECT_FALSE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after self-loop phi remat");

      EXPECT_EQ(phi->src[1].value, v_loop.value);
      EXPECT_EQ(u_loop->src[1].value, v_loop.value);
      EXPECT_EQ(count_iadd_imm_in_block(loop, 31), 1u);

      ralloc_free(mem);
   }

   /* Case 3: Trailing control-flow instruction (after logical end) pins its
    * operand while allowing an unrelated single-use value before logical end
    * to rematerialize cleanly. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->occupancy_remat_cap = 24;

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b1 = agx_test_block(ctx);
      agx_block *b2 = agx_test_block(ctx);
      agx_block_add_successor(b0, b1);
      agx_block_add_successor(b0, b2);

      agx_builder b = agx_init_builder(ctx, agx_after_block(b0));
      agx_index base = agx_preload(&b, agx_register(0, AGX_SIZE_64));
      agx_index root = agx_preload(&b, agx_register(4, AGX_SIZE_32));

      agx_index v_branch = agx_iadd(&b, root, agx_immediate(37), 0);
      agx_index v_body = agx_iadd(&b, root, agx_immediate(41), 0);

      agx_index acc = emit_load_burst(&b, base, root, 48);
      agx_instr *u_body =
         agx_iadd_to(&b, agx_temp(ctx, AGX_SIZE_32), acc, v_body, 0);
      agx_index out = agx_iadd(&b, u_body->dest[0], root, 0);
      agx_device_store(&b, out, base, agx_immediate(128), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_instr *br =
         agx_if_icmp(&b, v_branch, agx_zero(), 1, AGX_ICOND_UEQ, false, b2);

      agx_builder b1b = agx_init_builder(ctx, agx_after_block(b1));
      agx_stop(&b1b);
      agx_builder b2b = agx_init_builder(ctx, agx_after_block(b2));
      agx_stop(&b2b);

      agx_validate(ctx, "before trailing-branch remat");
      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after trailing-branch remat");

      EXPECT_EQ(br->src[0].value, v_branch.value);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 37), 1u);
      EXPECT_NE(u_body->src[1].value, v_body.value);
      EXPECT_EQ(count_ssa_uses_in_block(b0, v_body.value), 0u);
      EXPECT_EQ(count_iadd_imm_in_block(b0, 41), 2u);

      ralloc_free(mem);
   }
}
