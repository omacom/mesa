/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"
#include "agx_test_check.h"

#include <gtest/gtest.h>

namespace {

struct frag_schedule_shader {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *entry;
   agx_block *body;
};

static void
frag_shader_init(frag_schedule_shader *s, bool loop, bool split_entry = false)
{
   s->mem = ralloc_context(NULL);
   s->key = {};
   s->key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   s->key.dev.chip = AGX_CHIP_G17S;

   s->b = agx_test_builder(s->mem);
   s->b->shader->key = &s->key;
   s->b->shader->out = rzalloc(s->mem, agx_shader_info);
   s->b->shader->stage = MESA_SHADER_FRAGMENT;
   s->b->shader->nir = rzalloc(s->mem, nir_shader);
   s->b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;
   s->entry = agx_start_block(s->b->shader);
   s->body = s->entry;
   if (loop) {
      s->body = agx_test_block(s->b->shader);
      agx_block *latch = agx_test_block(s->b->shader);
      agx_block *exit = agx_test_block(s->b->shader);
      s->body->loop_header = true;
      agx_block_add_successor(s->entry, s->body);
      agx_block_add_successor(s->body, latch);
      agx_block_add_successor(s->body, exit);
      agx_block_add_successor(latch, s->body);
   } else if (split_entry) {
      s->body = agx_test_block(s->b->shader);
      agx_block_add_successor(s->entry, s->body);
   }
}

/* Emit n independent 2D texture loads each immediately consumed by an FADD. */
static void
emit_serialized_loads(frag_schedule_shader *s, unsigned n,
                      unsigned extra_live_scalars, bool add_discard,
                      bool add_zs_emit, bool add_wait_pix_before)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index live[48];
   CHECK(extra_live_scalars <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < extra_live_scalars; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s->body);
   if (add_wait_pix_before)
      agx_wait_pix(b, 0x0001);

   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate(i % 16), agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      sum = agx_fadd(b, sum, agx_fadd(b, t0, t1));
   }

   for (unsigned i = 0; i < extra_live_scalars; ++i)
      sum = agx_fadd(b, sum, live[i]);

   if (add_discard) {
      agx_index mask = agx_mov_imm(b, 16, 0x1);
      agx_sample_mask_agx3(b, agx_immediate(1), mask, 0);
   }
   if (add_zs_emit) {
      agx_index z = agx_mov_imm(b, 32, 0x3f000000u);
      agx_zs_emit_agx3(b, z, 1);
   }

   agx_unit_test(b, sum);
}

static unsigned
loads_before_first_fadd(agx_block *block)
{
   unsigned loads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      loads += I->op == AGX_OPCODE_TEXTURE_LOAD;
   }
   return loads;
}

} /* namespace */

TEST(M5FragSampleSchedule, LoopSamplesHoistInsideOccupancyCap)
{
   frag_schedule_shader s;
   frag_shader_init(&s, true);
   emit_serialized_loads(&s, 4, 0, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, StepDownWindowFitsTightOccupancyCap)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   /* 26 live 32-bit values = 52 halves + coords(4) + reserved(12) = 68 halves.
    * Hoisting all 8 vec4 loads at once needs 68 + 64 = 132 > 96, while
    * bounded loads_in_flight step-down (window=2) fits strictly inside 1024T. */
   emit_serialized_loads(&s, 8, 26, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   const unsigned hoisted = loads_before_first_fadd(s.body);
   EXPECT_GE(hoisted, 2u);
   EXPECT_LT(hoisted, 8u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, LoopSafetyGuardsBlockHoisting)
{
   /* Discard / SAMPLE_MASK_AGX3 */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, true, false, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* ZS_EMIT_AGX3 */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, false, true, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* WAIT_PIX before sample */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, false, false, true);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* Interlock */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      s.b->shader->any_interlock = true;
      emit_serialized_loads(&s, 4, 0, false, false, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }
}

TEST(M5FragSampleSchedule, ZeroHeadroomSkipsHoisting)
{
   /* 35 live 32-bit values = 70 halves + coords(4) + reserved(12) + 1 in-flight
    * texel(8) = 94 halves, leaving only 2 halves below the 96-half step cap
    * (104-half 1024T ceiling) -- less than one vec4 texture return (8 halves).
    * Hoisting must be skipped so register-tight shaders stay in pressure order. */
   frag_schedule_shader s;
   frag_shader_init(&s, true);
   emit_serialized_loads(&s, 4, 35, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, LowerPressureLoopHoistsWhenOtherBlockNearStepTop)
{
   /* Entry block peaks near the 104-half ceiling (35 live 32-bit values = 70
    * halves + coords(4) + reserved(12) + 8-half texel = 94 halves), while the
    * subsequent loop block itself has low local pressure. Per-block headroom
    * lets the loop body hoist its 4 texture loads strictly inside the 104-half
    * occupancy tier without dropping occupancy. */
   frag_schedule_shader s;
   frag_shader_init(&s, true);

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_mov_imm_to(b, coords, 0);

   agx_index live[35];
   for (unsigned i = 0; i < 35; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   agx_index pre_tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, pre_tex, coords, agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_zero(),
                       agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                       0xf, false, false);
   agx_instr *pre_sp = agx_split(b, 4, pre_tex);
   for (unsigned c = 0; c < 4; ++c)
      pre_sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index acc = agx_fadd(b, pre_sp->dest[0], pre_sp->dest[1]);
   acc = agx_fadd(b, acc, agx_fadd(b, pre_sp->dest[2], pre_sp->dest[3]));
   for (unsigned i = 0; i < 35; ++i)
      acc = agx_fadd(b, acc, live[i]);

   /* Loop body has only acc + coords live, plus 4 serialized texture loads. */
   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate((i + 1) % 16), agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      acc = agx_fadd(b, acc, agx_fadd(b, t0, t1));
   }
   agx_unit_test(b, acc);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, ChainedBindlessDescriptorSampleBatch)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   b->cursor = agx_after_block(s.body);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      /* Bindless descriptor fetch -> texture load interleaved with an
       * independent material device_load and ALU consumer. */
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_index mat = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, mat, mat_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], mat);
      sum = agx_fadd(b, sum, t0);
   }
   agx_unit_test(b, sum);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, ChainedBindlessBatchesWhenOtherBlockAtStepTop)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   agx_builder *b = s.b;

   /* Push entry block's peak close to the 112-half occupancy step boundary so
    * shader-wide occupancy_cap is 0, while s.body itself stays well below 112. */
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index pressure[48];
   for (unsigned i = 0; i < 48; ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 48; ++i)
      acc = agx_fadd(b, acc, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_index mat = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, mat, mat_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      acc = agx_fadd(b, acc, agx_fadd(b, sp->dest[0], mat));
   }
   agx_unit_test(b, acc);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 112u);
   ralloc_free(s.mem);
}

static void
check_chained_bindless(bool interlock, bool wait)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   agx_builder *b = s.b;

   /* Push entry block's peak close to the 112-half occupancy step boundary so
    * shader-wide occupancy_cap is 0, while s.body itself stays well below 112. */
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index pressure[48];
   for (unsigned i = 0; i < 48; ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 48; ++i)
      acc = agx_fadd(b, acc, pressure[i]);

   b->cursor = agx_after_block(s.body);
   b->shader->any_interlock = interlock;
   agx_index desc[4];
   for (unsigned i = 0; i < 4; ++i) {
      desc[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc[i], desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
   }

   if (wait)
      agx_wait_pix(b, 0xc);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc[i], agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
   }
   agx_device_store(b, acc, mat_base, agx_immediate(64), AGX_FORMAT_I32, 1,
                    0, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   if (wait) {
      bool acquired = false;
      unsigned reads = 0;
      agx_foreach_instr_in_block(s.body, I) {
         acquired |= I->op == AGX_OPCODE_WAIT_PIX;
         if (I->op == AGX_OPCODE_TEXTURE_LOAD) {
            EXPECT_TRUE(acquired);
            reads++;
         }
      }
      EXPECT_EQ(reads, 4u);
   } else {
      EXPECT_EQ(loads_before_first_fadd(s.body), interlock ? 1u : 4u);
   }

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 112u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, ChainedBindlessRespectsAcquire)
{
   for (bool interlock : {false, true}) {
      for (bool wait : {false, true}) {
         SCOPED_TRACE(interlock);
         SCOPED_TRACE(wait);
         check_chained_bindless(interlock, wait);
      }
   }
}

TEST(M5FragSampleSchedule, ChainedBindless12TapBatchInsideStepCap)
{
   /* 12-tap bindless descriptor-to-sample block (e.g. PCF shadow filter /
    * multi-layer PBR) with another block near the 112-half step ceiling:
    * lifting the samples <= 6 cap lets bounded windows batch >= 2 samples
    * ahead of the first consumer without crossing the 112-half step. */
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index pressure[48];
   for (unsigned i = 0; i < 48; ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 48; ++i)
      acc = agx_fadd(b, acc, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 12; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
   }
   agx_unit_test(b, acc);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 2u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 112u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, LoopWithNonCoherentDeviceLoadHoistsSamples)
{
   for (bool coherent : {false, true}) {
      SCOPED_TRACE(coherent);
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      agx_builder *b = s.b;

      b->cursor = agx_after_block(s.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index ubo_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      b->cursor = agx_after_block(s.body);
      agx_index weight = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ld = agx_device_load_to(b, weight, ubo_base, agx_immediate(0),
                                         AGX_FORMAT_I32, 0x1, 0, 0);
      ld->coherent = coherent;

      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, texel, coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                             0xf, false, false);
         agx_instr *sp = agx_split(b, 4, texel);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
         sum = agx_fadd(b, sum, agx_fmul(b, sp->dest[0], weight));
      }
      agx_unit_test(b, sum);

      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      agx_ilp_schedule(s.b->shader);
      if (coherent)
         EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      else
         EXPECT_GE(loads_before_first_fadd(s.body), 4u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
      ralloc_free(s.mem);
   }
}

TEST(M5FragSampleSchedule, SpillingFragSubPeakLightLoopBatchesDeviceLoads)
{
   /* A spilling M5 fragment shader (g=247 in entry block) with a lower-pressure
    * light-loop block doing 6 device_loads should batch 2..4 device_loads in
    * flight strictly below the spill threshold without adding spills. */
   auto build_spilling_loop = [](frag_schedule_shader *sh) {
      frag_shader_init(sh, true);
      sh->key.has_scratch = true;
      agx_builder *b = sh->b;

      b->cursor = agx_after_block(sh->entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index pressure[128];
      for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
         pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
         acc = agx_fadd(b, acc, pressure[i]);

      b->cursor = agx_after_block(sh->body);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0x1, 0, 0);
         acc = agx_fadd(b, acc, v);
      }
      agx_unit_test(b, acc);
   };

   auto count_stack_ops = [](agx_context *ctx) {
      unsigned n = 0;
      agx_foreach_instr_global(ctx, I) {
         n += (I->op == AGX_OPCODE_STACK_LOAD ||
               I->op == AGX_OPCODE_STACK_STORE);
      }
      return n;
   };

   frag_schedule_shader base_s;
   build_spilling_loop(&base_s);
   agx_ra(base_s.b->shader);
   EXPECT_FALSE(base_s.b->shader->ra_failed);
   const unsigned base_scratch = base_s.b->shader->scratch_size_B;
   const unsigned base_stack_ops = count_stack_ops(base_s.b->shader);
   ralloc_free(base_s.mem);

   frag_schedule_shader s;
   build_spilling_loop(&s);
   agx_builder *b = s.b;

   auto dev_loads_before_fadd = [](agx_block *blk) {
      unsigned n = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         n += I->op == AGX_OPCODE_DEVICE_LOAD;
      }
      return n;
   };

   EXPECT_EQ(dev_loads_before_fadd(s.body), 1u);
   agx_ilp_schedule(b->shader);
   const unsigned batched = dev_loads_before_fadd(s.body);
   EXPECT_GE(batched, 2u);
   EXPECT_LE(batched, 4u);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(b->shader->scratch_size_B, base_scratch);
   EXPECT_LE(count_stack_ops(b->shader), base_stack_ops);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, SubPeakRegionInsidePeakBlockBatchesAtZeroGrowth)
{
   /* A fragment loop block whose later region peaks near the 104-half 1024T
    * occupancy ceiling (leaving < 8 halves of headroom) still has low live
    * pressure across its 4 early serialized texture loads. Zero-growth
    * sub-peak scheduling must batch those loads without raising register count
    * or dropping occupancy on both AGX3C and AGX3B. */
   const enum agx_isa_encoding encs[] = {
      AGX_ISA_ENCODING_AGX3C,
      AGX_ISA_ENCODING_AGX3B,
   };
   const enum agx_chip chips[] = {
      AGX_CHIP_G17S,
      AGX_CHIP_G17P,
   };
   for (unsigned e = 0; e < ARRAY_SIZE(encs); ++e) {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      s.key.dev.encoding = encs[e];
      s.key.dev.chip = chips[e];

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      b->cursor = agx_after_block(s.body);
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, texel, coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i % 16),
                             agx_zero(), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
         agx_instr *sp = agx_split(b, 4, texel);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
         agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
         sum = agx_fadd(b, sum, agx_fadd(b, t0, t1));
      }

      /* Later peak inside the same block: 40 live 32-bit values = 80 halves +
       * reserved/sum (~94 halves, inside the 104-half 1024T step with < 8h
       * headroom). */
      agx_index late[40];
      for (unsigned i = 0; i < ARRAY_SIZE(late); ++i)
         late[i] = agx_fadd(b, sum, agx_mov_imm(b, 32, 0x3f800000u + i));
      for (unsigned i = 0; i < ARRAY_SIZE(late); ++i)
         sum = agx_fadd(b, sum, late[i]);
      agx_unit_test(b, sum);

      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      agx_ilp_schedule(b->shader);
      EXPECT_GE(loads_before_first_fadd(s.body), 4u);

      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_LE(b->shader->max_reg + 1u, 104u);
      ralloc_free(s.mem);
   }
}

TEST(M5FragSampleSchedule, NonLoopTwoSampleSfuBlockBatchesOnAgx3C)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   b->cursor = agx_after_block(s.body);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 2; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate(i), agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index r0 = agx_rcp(b, sp->dest[0]);
      agx_index r1 = agx_rsqrt(b, sp->dest[1]);
      sum = agx_fadd(b, sum, agx_fadd(b, r0, r1));
   }
   agx_unit_test(b, sum);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 2u);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, ChainedBindlessRespects48HalfGranule)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   b->cursor = agx_after_block(s.body);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_index mat = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, mat, mat_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], mat);
      sum = agx_fadd(b, sum, t0);
   }
   agx_unit_test(b, sum);

   /* Program peak is <= 48 halves, so AGX3B clamps chained batching inside
    * the 48-half register granule rather than expanding into 104 halves. */
   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 2u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 48u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, ChainedBindlessDescriptorSampleBatch)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Place entry block in the 49..104 half granule so s.body can batch all 4
    * chained descriptor->texture loads inside the 104-half 1024-thread step. */
   agx_index pressure[24];
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      sum = agx_fadd(b, sum, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_index mat = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, mat, mat_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], mat);
      sum = agx_fadd(b, sum, t0);
   }
   agx_unit_test(b, sum);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, ChainedBindlessBatchesWhenOtherBlockAtStepTop)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index mat_base = agx_preload(b, agx_register(8, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Push entry block's peak close to the 112-half step ceiling so
    * shader-wide agx3b_frag_cap is 0 while s.body stays sub-peak. */
   agx_index pressure[48];
   for (unsigned i = 0; i < 48; ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 48; ++i)
      acc = agx_fadd(b, acc, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_index mat = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, mat, mat_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], mat);
      acc = agx_fadd(b, acc, t0);
   }
   agx_unit_test(b, acc);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 112u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, SpillingFragSubPeakLightLoopBatchesDeviceLoads)
{
   auto build_spilling_loop = [](frag_schedule_shader *sh) {
      frag_shader_init(sh, true);
      sh->key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      sh->key.dev.chip = AGX_CHIP_G17P;
      sh->key.has_scratch = true;
      agx_builder *b = sh->b;

      /* Push entry block past AGX3B's 192-half register file so the shader
       * spills while the loop body stays well below the spill ceiling. */
      b->cursor = agx_after_block(sh->entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index pressure[100];
      for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
         pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
         acc = agx_fadd(b, acc, pressure[i]);

      b->cursor = agx_after_block(sh->body);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0x1, 0, 0);
         acc = agx_fadd(b, acc, v);
      }
      agx_unit_test(b, acc);
   };

   auto count_stack_ops = [](agx_context *ctx) {
      unsigned n = 0;
      agx_foreach_instr_global(ctx, I) {
         n += (I->op == AGX_OPCODE_STACK_LOAD ||
               I->op == AGX_OPCODE_STACK_STORE);
      }
      return n;
   };

   frag_schedule_shader base_s;
   build_spilling_loop(&base_s);
   agx_ra(base_s.b->shader);
   EXPECT_FALSE(base_s.b->shader->ra_failed);
   const unsigned base_scratch = base_s.b->shader->scratch_size_B;
   const unsigned base_stack_ops = count_stack_ops(base_s.b->shader);
   ralloc_free(base_s.mem);

   frag_schedule_shader s;
   build_spilling_loop(&s);
   agx_builder *b = s.b;

   auto dev_loads_before_fadd = [](agx_block *blk) {
      unsigned n = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         n += I->op == AGX_OPCODE_DEVICE_LOAD;
      }
      return n;
   };

   EXPECT_EQ(dev_loads_before_fadd(s.body), 1u);
   agx_ilp_schedule(b->shader);
   const unsigned batched = dev_loads_before_fadd(s.body);
   EXPECT_GE(batched, 2u);
   EXPECT_LE(batched, 4u);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(b->shader->scratch_size_B, base_scratch);
   EXPECT_LE(count_stack_ops(b->shader), base_stack_ops);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, SubPeakFlatFragBatchesDeviceLoadsAtStepTop)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = s.b;

   /* Peak entry block near the 112-half step ceiling so agx3b_frag_cap == 0
    * while s.body has only 4 device loads and 0 samples. */
   b->cursor = agx_after_block(s.entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index pressure[52];
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      acc = agx_fadd(b, acc, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index v = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                         0x1, 0, 0);
      acc = agx_fadd(b, acc, v);
   }
   agx_unit_test(b, acc);

   auto dev_loads_before_fadd = [](agx_block *blk) {
      unsigned n = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         n += I->op == AGX_OPCODE_DEVICE_LOAD;
      }
      return n;
   };

   EXPECT_EQ(dev_loads_before_fadd(s.body), 1u);
   agx_ilp_schedule(b->shader);
   EXPECT_GE(dev_loads_before_fadd(s.body), 2u);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(b->shader->max_reg + 1u, 112u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragSampleSchedule, ChainedBindlessSkipsNonRelocatableSamples)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = s.b;

   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index reg_lod = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index desc_base = agx_preload(b, agx_register(6, AGX_SIZE_64));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Peak entry block at the 112-half step boundary so only the chained or
    * subpeak paths could run on s.body, confirming neither hoists
    * non-relocatable register-LOD texture loads. */
   agx_index pressure[48];
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      pressure[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      sum = agx_fadd(b, sum, pressure[i]);

   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index desc = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 0x1, 0, 0);

      /* Register-LOD TEXTURE_LOAD is non-relocatable on AGX3B. */
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, reg_lod,
                          agx_immediate(0), desc, agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      sum = agx_fadd(b, sum, sp->dest[0]);
   }
   agx_unit_test(b, sum);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   ralloc_free(s.mem);
}
