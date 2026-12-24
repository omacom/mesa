/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"

/* try_kill_early_sources() checks whether the free tail [region_end, dest_end)
 * after a killed source region is unoccupied so the destination can reuse the
 * source's aligned slot in place. BITSET_TEST_RANGE() is inclusive of its end
 * bit, so passing dest_end erroneously tested the register immediately after
 * the destination (and read one bit past the 256-bit GPR bitset when
 * dest_end == AGX_NUM_REGS).
 */
TEST(RAEarlyKill, DoesNotTestBitAtDestEnd)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Killed 2x32-bit coordinates in r0..r1 (halves 0..3), r2..r3 (4..7) free,
    * live 32-bit guard at r4 (halves 8..9 == dest_end).
    */
   agx_index phys_coords = agx_register(0, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index guard = agx_preload(b, agx_register(8, AGX_SIZE_32));

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   agx_unit_test(b, guard);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 0u);
      }
   }
   EXPECT_EQ(samples, 1u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, DestEndingAtRegFileBoundDoesNotReadOOB)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill r2..r123 (halves 4..247) with live values, leaving only a 4-half gap
    * at r0..r1 (too small for the 8-half destination), place killed 2x32-bit
    * coordinates at r124..r125 (halves 248..251), leave r126..r127 (252..255)
    * free, and sample into a 4x32-bit destination spanning halves [248, 256).
    * Total demand is 244 + 4 + 8 = 256 (no spilling), and dest_end ==
    * AGX_NUM_REGS (256) sits right at the end of used_regs_gpr.
    */
   agx_index live[122];
   for (unsigned i = 0; i < 122; ++i)
      live[i] = agx_preload(b, agx_register(4 + 2 * i, AGX_SIZE_32));

   agx_index phys_coords = agx_register(248, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys_coords);

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_unit_test(b, dst);
   for (unsigned i = 0; i < 122; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned samples = 0;
   unsigned moves = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         ++samples;
         EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_EQ(I->dest[0].value, 248u);
      } else if (I->op == AGX_OPCODE_MOV) {
         ++moves;
      }
   }
   EXPECT_EQ(samples, 1u);
   EXPECT_EQ(moves, 0u);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionSkipsPendingAsyncResult)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Fill halves 4..127 (r2..r63) with live non-async 32-bit values and leave
    * only r1 (halves 2..3) free in the AGX3B 128-half low texture bank (r0 is
    * reserved). First sample lands in r1; the second independent sample must
    * evict a non-async value rather than copying r1 (which would stall the
    * scoreboard waiting for the first sample before issuing the second).
    */
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index live[60];
   for (unsigned i = 0; i < 60; ++i)
      live[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));

   agx_index s1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s1, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index s2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_texture_sample_to(b, s2, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index sum = agx_fadd(b, s1, s2);
   agx_unit_test(b, sum);
   for (unsigned i = 0; i < 60; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned s1_reg = ~0u;
   unsigned s2_reg = ~0u;
   bool stalled_on_s1 = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (s1_reg == ~0u)
            s1_reg = I->dest[0].value;
         else
            s2_reg = I->dest[0].value;
      } else if (s1_reg != ~0u && s2_reg == ~0u && I->op == AGX_OPCODE_MOV) {
         if (I->src[0].type == AGX_INDEX_REGISTER && I->src[0].value == s1_reg)
            stalled_on_s1 = true;
      }
   }
   ASSERT_NE(s1_reg, ~0u);
   ASSERT_NE(s2_reg, ~0u);
   EXPECT_LT(s1_reg, 128u);
   EXPECT_LT(s2_reg, 128u);
   EXPECT_NE(s1_reg, s2_reg);
   EXPECT_FALSE(stalled_on_s1);
   ralloc_free(mem);
}

TEST(RAEarlyKill, LowBankTextureEvictionFallsBackWhenAllPending)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   /* Issue 64 independent scalar samples so the entire 128-half low bank is
    * filled with pending async results, forcing fallback eviction of a pending
    * value without failing allocation.
    */
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index phys_coords = agx_register(4, AGX_SIZE_32);
   phys_coords.channels_m1 = 1;
   agx_preload_to(b, coords, phys_coords);

   agx_index samples[64];
   for (unsigned i = 0; i < 64; ++i) {
      samples[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, samples[i], coords, agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   for (unsigned i = 0; i < 64; ++i)
      agx_unit_test(b, samples[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}

TEST(RAEarlyKill, Agx2LoopRmwPhiCoalescesBackEdgeWithoutCopy)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, latch);
   agx_block_add_successor(hdr, exit);
   agx_block_add_successor(latch, hdr);

   /* Pre-header init value stays live past the loop so phi_web cannot alias
    * the loop-header phi with init; rmw_phi must still keep the RMW chain
    * (acc -> t1 -> t2) in the loop-header phi register so back-edge parallel
    * copy lowering emits zero permutation moves in latch. */
   b->cursor = agx_after_block(pre);
   agx_index init = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(4, AGX_SIZE_32));

   b->cursor = agx_after_block(hdr);
   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_acc = agx_phi_to(b, acc, 2);
   agx_index idx = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_idx = agx_phi_to(b, idx, 2);
   agx_while_icmp(b, idx, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index tmp0 = agx_fadd(b, step, limit);
   agx_index t1 = agx_fadd(b, acc, tmp0);
   agx_index t2 = agx_fmul(b, t1, step);
   agx_index next_idx = agx_iadd(b, idx, agx_immediate(1), 0);

   phi_acc->src[0] = init;
   phi_acc->src[1] = t2;
   phi_idx->src[0] = agx_zero();
   phi_idx->src[1] = next_idx;

   b->cursor = agx_after_block(exit);
   agx_index out = agx_fadd(b, acc, init);
   agx_unit_test(b, out);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   /* Back-edge parallel copy lowering must emit 0 register-to-register copies
    * in latch because t2 and next_idx coalesced into their loop-header phi
    * registers. */
   unsigned loop_copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         loop_copies++;
   }
   EXPECT_EQ(loop_copies, 0u);
   ralloc_free(mem);
}

/* Allocate a loop with two loop-carried values and return the number of
 * register copies left on its back edge:
 *
 *    header:  acc = phi(init, next), h = phi(seed, next_h)
 *    body:    t = acc * step       <- last use of acc, its register is free
 *             leave the loop depending on h and limit
 *    latch:   next = t + limit     <- t is still live
 *             next_h = h + t
 *
 * t is the first value allocated after acc dies, and acc's register is then
 * the lowest free one. If t takes it, next cannot be allocated to the phi's
 * register and is copied there on every iteration. Two dead pre-header values
 * leave free registers below the high-water mark that t can take instead.
 *
 * With phi_only_header, the body is a block of its own and the header holds
 * nothing but the phis. Otherwise the body is the rest of the header.
 */
static unsigned
agx2_loop_phi_target_back_edge_copies(bool phi_only_header)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *body = phi_only_header ? agx_test_block(b->shader) : hdr;
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   if (phi_only_header)
      agx_block_add_successor(hdr, body);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(body, exit);
   agx_block_add_successor(latch, hdr);

   b->cursor = agx_after_block(pre);
   agx_index init = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index seed = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index dead0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index dead1 = agx_preload(b, agx_register(10, AGX_SIZE_32));
   agx_unit_test(b, dead0);
   agx_unit_test(b, dead1);

   b->cursor = agx_after_block(hdr);
   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_acc = agx_phi_to(b, acc, 2);
   agx_index h = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_h = agx_phi_to(b, h, 2);

   b->cursor = agx_after_block(body);
   agx_index t = agx_fmul(b, acc, step);
   agx_while_icmp(b, h, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index next = agx_fadd(b, t, limit);
   agx_index next_h = agx_fadd(b, h, t);

   phi_acc->src[0] = init;
   phi_acc->src[1] = next;
   phi_h->src[0] = seed;
   phi_h->src[1] = next_h;

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, h);
   agx_stop(b);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);

   unsigned copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         copies++;
   }
   ralloc_free(mem);
   return copies;
}

/* The header's phi registers must be protected for the rest of the header. */
TEST(RAEarlyKill, Agx2LoopHeaderPhiTargetProtectedInHeader)
{
   EXPECT_EQ(agx2_loop_phi_target_back_edge_copies(false), 0u);
}

/* A header holding only phis must still protect them in the loop's blocks. */
TEST(RAEarlyKill, Agx2PhiOnlyLoopHeaderPhiTargetProtectedInLoop)
{
   EXPECT_EQ(agx2_loop_phi_target_back_edge_copies(true), 0u);
}

/* Two loop-carried values that are each read twice in the loop. The second
 * read is the last one, and its result is the only input of the value's next
 * iteration:
 *
 *    header:  p1 = phi(init1, s1), p2 = phi(init2, s2)
 *             c = p1 + p2, leave the loop depending on c and limit
 *    latch:   t1 = p1 * step, t2 = p2 * step
 *             s1 = t1 + limit, s2 = t2 + limit
 *
 * Only one register outside the phi targets is free in the latch. If target
 * protection moves t1 there, t2 finds no free register but p1's, and s1 is
 * then copied on every iteration. t1 and t2 belong in the registers of the
 * phis they return to.
 */
TEST(RAEarlyKill, Agx2LoopPhiWithTwoUsesKeepsChainInPhiRegister)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, latch);
   agx_block_add_successor(hdr, exit);
   agx_block_add_successor(latch, hdr);

   b->cursor = agx_after_block(pre);
   agx_index init1 = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index init2 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index step = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index limit = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index dead = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_unit_test(b, dead);

   b->cursor = agx_after_block(hdr);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi1 = agx_phi_to(b, p1, 2);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi2 = agx_phi_to(b, p2, 2);
   agx_index c = agx_fadd(b, p1, p2);
   agx_while_icmp(b, c, limit, 1, AGX_ICOND_ULT, false, exit);

   b->cursor = agx_after_block(latch);
   agx_index t1 = agx_fmul(b, p1, step);
   agx_index t2 = agx_fmul(b, p2, step);
   agx_index s1 = agx_fadd(b, t1, limit);
   agx_index s2 = agx_fadd(b, t2, limit);

   phi1->src[0] = init1;
   phi1->src[1] = s1;
   phi2->src[0] = init2;
   phi2->src[1] = s2;

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, limit);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   unsigned copies = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV ||
          (I->op == AGX_OPCODE_BITOP && I->truth_table == UTIL_LUT2(a)))
         copies++;
   }
   EXPECT_EQ(copies, 0u);
   ralloc_free(mem);
}
