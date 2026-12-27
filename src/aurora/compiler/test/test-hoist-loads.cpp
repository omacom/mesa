/*
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>
#include <vector>

static void
pass(agx_context *ctx)
{
   agx_hoist_loads(ctx);
   agx_reindex_ssa(ctx);
}

#define CASE(instr, expected) INSTRUCTION_CASE(instr, expected, pass)
#define NEGCASE(instr)        INSTRUCTION_CASE(instr, instr, pass)

class HoistLoads : public testing::Test {
 protected:
   HoistLoads()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~HoistLoads()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
};

static agx_index
load(agx_builder *b, agx_index off, bool coherent)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64), off, AGX_FORMAT_I32, 1,
                      0, coherent);
   return v;
}

TEST_F(HoistLoads, AboveAluAndThreadgroupBarrier)
{
   CASE(
      {
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsPureAddrProducerChain)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsTwoStepAddrChainPreservingOrder)
{
   CASE(
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, AddrProducerNeverMovesDownward)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      });
}

TEST_F(HoistLoads, NotAboveDeviceStore)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_device_store(b, x, agx_uniform(0, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveMemoryBarrier)
{
   NEGCASE({
      agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
      agx_memory_barrier(b);
      agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDoorbell)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_doorbell(b, 1);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveUniformStoreConflict)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_uniform_store(b, x, agx_immediate(20), 1);
      agx_index off = agx_iadd(b, agx_uniform(20, AGX_SIZE_32), agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, AboveUniformStoreDisjoint)
{
   CASE(
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, CoherentLoadStays)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, true);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
   });
}

TEST_F(HoistLoads, ComputeSyncCrossesThreadgroupBarrierStopsAtMemoryBarrier)
{
   /* In compute shaders, threadgroup_barrier synchronizes threadgroup/shared
    * execution only (not global device memory), so an independent non-coherent
    * device_load may hoist across it. A preceding memory_barrier orders global
    * memory and must stop the load from crossing past the memory boundary.
    */
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
      });
}

/* M5 vertex and fragment programs run the hoist with an AGX3 key. */
static agx_shader_key m5_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   return key;
}();

/* AGX2 runs the hoist on compute programs. */
static agx_shader_key agx2_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   return key;
}();

static agx_index
load_base(agx_builder *b, unsigned base, unsigned off)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, v, agx_uniform(base, AGX_SIZE_64),
                      agx_immediate(off), AGX_FORMAT_I32, 1, 0, false);
   return v;
}

TEST_F(HoistLoads, Agx3SameBaseAscendingKeepsOrder)
{
   /* An ascending same-base pair keeps its order: the higher-offset load moves
    * above intervening ALU and consumers, stopping right behind the lower load
    * so both stay in flight in ascending order without a scoreboard wait. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseDescendingSortsAscending)
{
   /* A strictly lower disjoint load from the same base crosses a higher-offset
    * load, turning a descending pair into an ascending one so scoreboard
    * assignment can keep both in flight without waits. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_index v = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index v = load_base(b, 0, 0);
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseSameRegIdxDescendingSortsAscending)
{
   /* Same base + same SSA index with strictly lower memory_byte_offset flips
    * into ascending order too (the vertex-attribute pattern). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         agx_index y = agx_fadd(b, a, a);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         la->memory_index_is_bytes = true;
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         la->memory_index_is_bytes = true;
         agx_index y = agx_fadd(b, a, a);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseOverlappingOrDynamicKeepsOrder)
{
   /* Overlapping ranges ([0, 16) vs [4, 8)) or incomparable dynamic indices
    * do not flip past an earlier same-base load. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index v = load_base(b, 0, 1);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });

   NEGCASE({
      b->shader->key = &m5_key;
      agx_index i0 = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index a = load(b, i0, false);
      agx_index i1 = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_index v = load(b, i1, false);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx3OtherBaseLoadKeepsOrder)
{
   /* Non-same-base loads in compute/fragment preserve issue order instead of
    * reversing when hoisted, keeping the earliest-consumed load issued first. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index a = load_base(b, 0, 4);
      agx_index v = load_base(b, 8, 0);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx2SameBaseLoadCrosses)
{
   /* On AGX2 the order of loads is free. */
   CASE(
      {
         b->shader->key = &agx2_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      },
      {
         b->shader->key = &agx2_key;
         agx_index v = load_base(b, 0, 4);
         agx_index a = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, Agx3HoistsAcrossSameBaseSplitAndCollectConsumers)
{
   /* Ascending loads hoist across consumers of earlier same-base loads, even
    * through splits and mixed collects (the scoreboard pass orders any
    * remaining non-ascending pair after register allocation). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_index v = load_base(b, 0, 4);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3OtherBaseConsumerCrossed)
{
   /* A later load from another base crosses intervening consumers of an
    * earlier load and stops behind that earlier load, preserving earliest-use
    * order across multi-load batches. */
   CASE(
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index y = agx_fadd(b, a, a);
         agx_index v = load_base(b, 0, 0);
         agx_index z = agx_fadd(b, v, y);
         agx_index w = load_base(b, 16, 0);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      },
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index v = load_base(b, 0, 0);
         agx_index w = load_base(b, 16, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index z = agx_fadd(b, v, y);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      });
}

TEST_F(HoistLoads, Agx3NotAboveCoverageInput)
{
   /* The fragment-input entry marker sits on an opening coverage read. */
   const enum agx_sr srs[] = {AGX_SR_INPUT_SAMPLE_MASK, AGX_SR_COVERAGE_MASK};
   for (unsigned i = 0; i < ARRAY_SIZE(srs); ++i) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index c = agx_temp(b->shader, AGX_SIZE_16);
         agx_get_sr_to(b, c, srs[i]);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
      });
   }
}

TEST_F(HoistLoads, Agx3NotAboveScopedBarrier)
{
   for (unsigned scope = AGX3_BARRIER_SCOPE_EXECUTION;
        scope <= AGX3_BARRIER_SCOPE_SCS_PUBLISH; ++scope) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_scoped_barrier_agx3(b, (enum agx3_barrier_scope)scope);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      });
   }
}

TEST_F(HoistLoads, NotAbovePixelWait)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_wait_pix(b, 0x0001);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveSampleMask)
{
   /* A load never moves above a discard, so no lane killed before it loads. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index mask = agx_mov_imm(b, 16, 1);
      agx_sample_mask(b, agx_immediate(0xff), mask);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveNativeDiscard)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index word = agx_mov_imm(b, 16, 1);
      agx_sample_mask_agx3(b, agx_mov_imm(b, 16, 1), word, 2);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDerivative)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      agx_dfdx_to(b, d, x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
      agx_unit_test(b, d);
   });
}

TEST_F(HoistLoads, NotAboveVertexOutput)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_st_vary(b, agx_immediate(4), x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveStoreToOtherBase)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_device_store(b, x, agx_uniform(8, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

static agx_index
tex_sample(agx_builder *b, agx_index coords, enum agx_lod_mode lod_mode)
{
   agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, lod_mode, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   return v;
}

TEST_F(HoistLoads, Agx3HoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3TextureOpsDoNotCrossThreadgroupBarrierOrAutoLod)
{
   /* Explicit-LOD texture sample must not cross threadgroup_barrier. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_threadgroup_barrier(b);
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
   });

   /* Implicit-LOD samples (including AUTO_LOD_BIAS_MIN) stay in place. */
   for (enum agx_lod_mode mode :
        {AGX_LOD_MODE_AUTO_LOD, AGX_LOD_MODE_AUTO_LOD_BIAS,
         AGX_LOD_MODE_AUTO_LOD_BIAS_MIN}) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, mode);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
   }

   /* Fragment texture ops must not hoist ahead of coefficient interpolation,
    * preserving interpolation-before-pixel-entry order. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index interp = agx_temp(b->shader, AGX_SIZE_32);
      agx_interp_agx3_to(b, interp, agx_immediate(0), agx_null(),
                         AGX_INTERPOLATION_CENTER, false);
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
      agx_unit_test(b, interp);
   });
}

static agx_shader_key g18g_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   return key;
}();

TEST_F(HoistLoads, G18GHoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   CASE(
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &g18g_key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

static agx_shader_key agx3b_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   return key;
}();

TEST_F(HoistLoads, Agx3BHoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, RetryRefusedHoistedCompile)
{
   /* Both the initial compile and rematerialization trials leave the
    * distance at zero on refusal. Retry once with hoisting disabled.
    */
   EXPECT_TRUE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, false, 0));
   EXPECT_FALSE(agx_needs_unhoisted_trial(0, false, 0));

   /* On success only an actual move can change the unhoisted result. */
   EXPECT_FALSE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, true, 0));
   EXPECT_TRUE(agx_needs_unhoisted_trial(AGX_HOIST_WINDOW, true, 1));
}

TEST_F(HoistLoads, ReturnsMovedStatus)
{
   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
      EXPECT_TRUE(agx_hoist_loads(b->shader));
   }

   {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, true);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
      EXPECT_FALSE(agx_hoist_loads(b->shader));
   }
}

static void
compile_agx3_chained_loads(enum agx_chip chip, bool emit_agx3d,
                           mesa_shader_stage stage, unsigned num_loads,
                           agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3 hoist occupancy/spill guard test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   /* Build a chain of independent vec4 global loads each immediately consumed
    * into an accumulator. Hoisting all loads ahead of their consumers inflates
    * live-value pressure across occupancy tiers (and into spilling for large
    * num_loads); keeping them unhoisted holds only one vec4 load at a time. */
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *stride = nir_u2u64(&b, nir_imul_imm(&b, idx, num_loads * 16));
   nir_def *row_base = nir_iadd(&b, base, stride);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *val = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
      /* Mix lanes with non-linear ops so NIR won't reassociate/eliminate loads. */
      nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * i));
      acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
   }

   nir_intrinsic_instr *store =
      nir_store_global(&b, acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_m5(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = chip;
   key.dev.emit_agx3d = emit_agx3d;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

static void
compile_m5_chained_loads(mesa_shader_stage stage, unsigned num_loads,
                         agx_shader_info *info_out)
{
   compile_agx3_chained_loads(AGX_CHIP_G17S, false, stage, num_loads, info_out);
}

TEST_F(HoistLoads, M5FragmentHoistGuardPreservesOccupancy)
{
   /* 20 hoisted vec4 loads would require >160 halves (below the 832-thread
    * threshold); the M5 fragment unhoist guard falls back to the unhoisted
    * schedule, keeping 1024 threads and zero spills/scratch without adding
    * wait carriers. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_FRAGMENT, 20, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, M5FragmentHoistKeepsHighOccupancyShader)
{
   /* When hoisting stays at or above 832 threads, the M5 fragment guard leaves
    * the hoisted schedule intact. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_FRAGMENT, 4, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GFragmentHoistGuardPreservesOccupancy)
{
   /* G18G (AGX3D) shares the fragment unhoist guard below 832 threads. */
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, true, MESA_SHADER_FRAGMENT, 20,
                              &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GFragmentHoistKeepsHighOccupancyShader)
{
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, true, MESA_SHADER_FRAGMENT, 4,
                              &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, G18GVertexHoistLadderImprovesOccupancy)
{
   /* Stepping down the VS hoist window ladder avoids the full-window occupancy
    * cliff on G18G (AGX3D) vertex shaders with chained device loads. */
   agx_shader_info info = {};
   compile_agx3_chained_loads(AGX_CHIP_G18G, true, MESA_SHADER_VERTEX, 14,
                              &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 896u);
}

TEST_F(HoistLoads, RespectsHoistWindowCapAndTracksMaxDist)
{
   /* Build a block with 4 independent ALU ops before a device load.
    * With m5_hoist_window == 2, the load moves across only 2 ops and records
    * m5_hoist_max_dist == 2; with default window, it moves across all 4. */
   agx_builder *b1 = agx_test_builder(mem_ctx);
   b1->shader->m5_hoist_window = 2;
   agx_index x0 = agx_mov_imm(b1, AGX_SIZE_32, 1);
   agx_index x1 = agx_mov_imm(b1, AGX_SIZE_32, 2);
   agx_index x2 = agx_mov_imm(b1, AGX_SIZE_32, 3);
   agx_index x3 = agx_mov_imm(b1, AGX_SIZE_32, 4);
   agx_index v1 = load(b1, agx_immediate(0), false);
   agx_unit_test(b1, v1);
   agx_unit_test(b1, x0);
   agx_unit_test(b1, x1);
   agx_unit_test(b1, x2);
   agx_unit_test(b1, x3);

   agx_hoist_loads(b1->shader);
   EXPECT_EQ(b1->shader->m5_hoist_max_dist, 2u);

   unsigned load_pos_capped = 0, idx = 0;
   agx_foreach_instr_global(b1->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         load_pos_capped = idx;
      idx++;
   }
   EXPECT_EQ(load_pos_capped, 2u);

   agx_builder *b2 = agx_test_builder(mem_ctx);
   agx_index y0 = agx_mov_imm(b2, AGX_SIZE_32, 1);
   agx_index y1 = agx_mov_imm(b2, AGX_SIZE_32, 2);
   agx_index y2 = agx_mov_imm(b2, AGX_SIZE_32, 3);
   agx_index y3 = agx_mov_imm(b2, AGX_SIZE_32, 4);
   agx_index v2 = load(b2, agx_immediate(0), false);
   agx_unit_test(b2, v2);
   agx_unit_test(b2, y0);
   agx_unit_test(b2, y1);
   agx_unit_test(b2, y2);
   agx_unit_test(b2, y3);

   agx_hoist_loads(b2->shader);
   EXPECT_EQ(b2->shader->m5_hoist_max_dist, 4u);

   unsigned load_pos_full = 0;
   idx = 0;
   agx_foreach_instr_global(b2->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         load_pos_full = idx;
      idx++;
   }
   EXPECT_EQ(load_pos_full, 0u);
}

TEST_F(HoistLoads, Agx3BAllTierCliffBandAndAcceptanceHelpers)
{
   /* Out-of-range and max-occupancy tier (<= 104 halves) are never cliffs. */
   EXPECT_FALSE(agx3b_in_register_cliff_band(0));
   EXPECT_FALSE(agx3b_in_register_cliff_band(64));
   EXPECT_FALSE(agx3b_in_register_cliff_band(104));
   EXPECT_FALSE(agx3b_in_register_cliff_band(193));

   /* 105..112 (above 104 -> 1024 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(105));
   EXPECT_TRUE(agx3b_in_register_cliff_band(111));
   EXPECT_TRUE(agx3b_in_register_cliff_band(112));

   /* 113..128 (above 112 -> 896 threads): <= 8 above cliff is true, interior false. */
   EXPECT_TRUE(agx3b_in_register_cliff_band(113));
   EXPECT_TRUE(agx3b_in_register_cliff_band(120));
   EXPECT_FALSE(agx3b_in_register_cliff_band(121));
   EXPECT_FALSE(agx3b_in_register_cliff_band(128));

   /* 129..136 (above 128 -> 832 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(129));
   EXPECT_TRUE(agx3b_in_register_cliff_band(135));
   EXPECT_TRUE(agx3b_in_register_cliff_band(136));

   /* 137..144 (above 136 -> 768 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(137));
   EXPECT_TRUE(agx3b_in_register_cliff_band(143));
   EXPECT_TRUE(agx3b_in_register_cliff_band(144));

   /* 145..160 (above 144 -> 704 threads, 16-half margin covers full band). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(145));
   EXPECT_TRUE(agx3b_in_register_cliff_band(153));
   EXPECT_TRUE(agx3b_in_register_cliff_band(155));
   EXPECT_TRUE(agx3b_in_register_cliff_band(159));
   EXPECT_TRUE(agx3b_in_register_cliff_band(160));

   /* 161..184 (above 160 -> 640 threads): <= 16 above cliff is true, interior false. */
   EXPECT_TRUE(agx3b_in_register_cliff_band(161));
   EXPECT_TRUE(agx3b_in_register_cliff_band(176));
   EXPECT_FALSE(agx3b_in_register_cliff_band(177));
   EXPECT_FALSE(agx3b_in_register_cliff_band(184));

   /* 185..192 (above 184 -> 576 threads). */
   EXPECT_TRUE(agx3b_in_register_cliff_band(185));
   EXPECT_TRUE(agx3b_in_register_cliff_band(192));

   agx_shader_info base = {};
   base.nr_gprs = 143;
   base.stats.instrs = 1000;
   base.stats.native = 1000;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;

   /* Strictly lifts occupancy (704 -> 768) with 0 spills and <= 3% instrs. */
   agx_shader_info good_136 = base;
   good_136.nr_gprs = 136;
   good_136.stats.instrs = 1030;
   good_136.stats.native = 1030;
   EXPECT_TRUE(agx3b_cliff_unhoist_better(&base, &good_136));

   /* Higher-tier cliff lifts: 111 -> 104, 153 -> 144, 159 -> 144, 176 -> 160. */
   const struct {
      unsigned from;
      unsigned to;
   } tier_lifts[] = {
      {111, 104},
      {135, 128},
      {143, 136},
      {153, 144},
      {159, 144},
      {176, 160},
      {192, 184},
   };
   for (const auto &lift : tier_lifts) {
      agx_shader_info b_info = base;
      b_info.nr_gprs = lift.from;
      agx_shader_info c_info = b_info;
      c_info.nr_gprs = lift.to;
      c_info.stats.instrs = 1025;
      c_info.stats.native = 1025;
      EXPECT_TRUE(agx3b_cliff_unhoist_better(&b_info, &c_info))
         << "from=" << lift.from << " to=" << lift.to;
   }

   /* Reject when occupancy tier does not strictly improve. */
   agx_shader_info same_tier = base;
   same_tier.nr_gprs = 137;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &same_tier));

   /* Reject any spill or scratch. */
   agx_shader_info spilled = good_136;
   spilled.stats.spills = 1;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &spilled));

   agx_shader_info filled = good_136;
   filled.stats.fills = 1;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &filled));

   agx_shader_info scratch = good_136;
   scratch.stats.scratch = 4;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &scratch));

   /* Reject > 3% AIR or native instruction overhead. */
   agx_shader_info over_air = good_136;
   over_air.stats.instrs = 1031;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &over_air));

   agx_shader_info over_native = good_136;
   over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &over_native));

   /* Reject cf_drains or loop_cf_drains regression. */
   agx_shader_info bad_cf = good_136;
   bad_cf.stats.cf_drains = 3;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &bad_cf));

   agx_shader_info bad_loop_cf = good_136;
   bad_loop_cf.stats.loop_cf_drains = 2;
   EXPECT_FALSE(agx3b_cliff_unhoist_better(&base, &bad_loop_cf));
}

static void
compile_agx3b_looping_fragment(unsigned num_loads, agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "AGX3B looping cliff unhoist test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *iters = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, fc, 0));

   nir_variable *acc_var = nir_local_variable_create(
      b.impl, glsl_vec4_type(), "acc");
   nir_variable *i_var = nir_local_variable_create(
      b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 0x1);

   nir_push_loop(&b);
   {
      nir_def *iv = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, iv, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *row_off = nir_u2u64(
         &b, nir_imul_imm(&b, nir_iadd(&b, idx, iv), num_loads * 16));
      nir_def *row_base = nir_iadd(&b, base, row_off);
      for (unsigned k = 0; k < num_loads; ++k) {
         nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)k * 16);
         nir_def *val = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
         nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * k));
         acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
      }
      nir_store_var(&b, acc_var, acc, 0xf);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_acc = nir_load_var(&b, acc_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BLoopingFragmentCliffRescueAndNoRegression)
{
   /* Small looping fragment shader already at max occupancy: must compile
    * cleanly with zero spills and full occupancy. */
   agx_shader_info small_info = {};
   compile_agx3b_looping_fragment(3, &small_info);

   EXPECT_EQ(small_info.stats.spills, 0u);
   EXPECT_GT(small_info.stats.instrs, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(small_info.nr_gprs).max_threads,
             1024u);

   /* Larger looping fragment shaders with chained loads: cliff-band unhoist
    * path must compile cleanly without introducing spills or crashing. */
   bool saw_max_occupancy = false;
   for (unsigned n : {10u, 11u, 12u, 13u, 14u}) {
      agx_shader_info info = {};
      compile_agx3b_looping_fragment(n, &info);

      const unsigned threads =
         agx_occupancy_for_register_count(info.nr_gprs).max_threads;
      EXPECT_GT(threads, 0u) << "num_loads=" << n;
      EXPECT_GT(info.stats.instrs, 0u) << "num_loads=" << n;
      if (threads == 1024u)
         saw_max_occupancy = true;
   }
   EXPECT_TRUE(saw_max_occupancy);
}

TEST_F(HoistLoads, Agx3cVertexTrialReusesKilledSplitOnly)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_VERTEX;
   agx_index pair = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_device_load_to(b, pair, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                      AGX_FORMAT_I32, 0x3, 0, false);
   agx_instr *split = agx_split(b, 2, pair);
   for (unsigned i = 0; i < 2; ++i) {
      split->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, split->dest[i]);
   }
   agx_compute_liveness(ctx);
   ASSERT_TRUE(split->src[0].kill);
   const unsigned normal = agx_calc_register_demand(ctx, false);
   ctx->occupancy_remat_cap = 104;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->occupancy_remat_cap = 0;
   ctx->compute_split_remat = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->occupancy_remat_cap = 104;
   EXPECT_TRUE(agx_trial_coalesces_split(ctx, split));
   EXPECT_EQ(agx_calc_register_demand(ctx, false) + 4, normal);

   split->src[0].kill = false;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   split->src[0].kill = true;
   ctx->is_preamble = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   ctx->is_preamble = false;
   key.is_helper = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   key.is_helper = false;
   key.dev.emit_agx3d = true;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
   key.dev.emit_agx3d = false;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   EXPECT_FALSE(agx_trial_coalesces_split(ctx, split));
}

TEST_F(HoistLoads, Agx3cVertexTrialRequiresCleanOccupancyLift)
{
   agx_shader_info base = {};
   base.stats.instrs = base.stats.native = 100;
   base.device_loads = 4;
   base.nr_gprs = 104;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 0u);
   base.nr_gprs = 128;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 0u);
   base.nr_gprs = 144;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 136u);
   base.nr_gprs = 112;
   EXPECT_EQ(agx3c_vertex_remat_target(&base), 104u);
   agx_shader_info win = base;
   win.nr_gprs = 104;
   win.stats.instrs = win.stats.native = 103;
   EXPECT_TRUE(agx3c_vertex_remat_better(&base, &win));
   EXPECT_FALSE(agx3c_vertex_remat_better(&base, &base));

   for (auto change : std::initializer_list<void (*)(agx_shader_info &)>{
           [](agx_shader_info &i) { i.stats.spills++; },
           [](agx_shader_info &i) { i.stats.fills++; },
           [](agx_shader_info &i) { i.ra_spill_ops++; },
           [](agx_shader_info &i) { i.ra_spill_bytes++; },
           [](agx_shader_info &i) { i.scratch_size = 16; },
           [](agx_shader_info &i) { i.stats.texture_operations++; },
           [](agx_shader_info &i) { i.stats.carriers++; },
           [](agx_shader_info &i) { i.stats.cf_drains++; },
           [](agx_shader_info &i) { i.stats.loop_cf_drains++; },
        }) {
      agx_shader_info dirty = base;
      change(dirty);
      EXPECT_EQ(agx3c_vertex_remat_target(&dirty), 0u);
      dirty.nr_gprs = win.nr_gprs;
      EXPECT_FALSE(agx3c_vertex_remat_better(&base, &dirty));
   }
   for (auto change : std::initializer_list<void (*)(agx_shader_info &)>{
           [](agx_shader_info &i) { i.device_loads++; },
           [](agx_shader_info &i) { i.device_loads--; },
           [](agx_shader_info &i) { i.shared_loads++; },
           [](agx_shader_info &i) { i.stats.staging_copies++; },
           [](agx_shader_info &i) { i.stats.instrs++; },
           [](agx_shader_info &i) { i.stats.native++; },
        }) {
      agx_shader_info trial = win;
      change(trial);
      EXPECT_FALSE(agx3c_vertex_remat_better(&base, &trial));
   }
}

TEST_F(HoistLoads, Agx3cVertexTrialPreservesEveryOutstandingLoad)
{
   agx_vs_event events[] = {
      {1, AGX_OPCODE_DEVICE_LOAD, 1, 0},
      {4, AGX_OPCODE_DEVICE_LOAD, 1, 0},
      {5, AGX_OPCODE_DEVICE_LOAD, 2, 0},
      {9, AGX_OPCODE_FADD, 0, 3},
   };
   agx_vs_schedule base = {events, ARRAY_SIZE(events)};
   std::vector<agx_vs_event> copy(std::begin(events), std::end(events));
   agx_vs_schedule trial = {copy.data(), base.count};
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   copy[3].pos = 8;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   /* A later wait still loses overlap if the first of two loads sharing
    * the same slot moved by more than the wait did.
    */
   copy[3].pos = 10;
   copy[0].pos = 3;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[0].pos = 2;
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   copy[2].wait = 1;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[2].wait = 0;
   copy[2].slot = 1;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
   copy[2].slot = 2;
   EXPECT_TRUE(agx_vs_preserves_loads(&base, &trial));
   trial.count--;
   EXPECT_FALSE(agx_vs_preserves_loads(&base, &trial));
}

TEST_F(HoistLoads, Agx3BGfxSplitRematEligibilityAndAcceptance)
{
   /* Null or zero-GPR info is ineligible. */
   EXPECT_FALSE(agx3b_should_try_gfx_split_remat(NULL));
   agx_shader_info zero = {};
   EXPECT_FALSE(agx3b_should_try_gfx_split_remat(&zero));

   /* Clean low-register and safe tier-interior shaders are skipped (0% cost). */
   for (unsigned g : {64u, 104u, 121u, 128u, 177u, 184u}) {
      agx_shader_info clean = {};
      clean.nr_gprs = g;
      EXPECT_FALSE(agx3b_should_try_gfx_split_remat(&clean)) << "g=" << g;
   }

   /* Non-spilling shaders in any AGX3B cliff band are eligible. */
   for (unsigned g : {105u, 112u, 120u, 135u, 143u, 153u, 155u, 159u, 176u, 192u}) {
      agx_shader_info cliff = {};
      cliff.nr_gprs = g;
      EXPECT_TRUE(agx3b_should_try_gfx_split_remat(&cliff)) << "g=" << g;
   }

   /* Clean cliff-band baseline (g=143, 704 threads): strict occupancy lift with
    * zero spills/scratch and <= 3% AIR/native overhead passes. */
   agx_shader_info clean_base = {};
   clean_base.nr_gprs = 143;
   clean_base.stats.instrs = 1000;
   clean_base.stats.native = 1000;
   clean_base.stats.cf_drains = 2;
   clean_base.stats.loop_cf_drains = 1;

   agx_shader_info lifted = clean_base;
   lifted.nr_gprs = 136;
   lifted.stats.instrs = 1030;
   lifted.stats.native = 1030;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&clean_base, &lifted));

   /* Reject > 3% AIR or native overhead. */
   agx_shader_info over_air = lifted;
   over_air.stats.instrs = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &over_air));

   agx_shader_info over_native = lifted;
   over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &over_native));

   /* Reject any newly introduced spill, fill, or scratch. */
   agx_shader_info new_spill = lifted;
   new_spill.stats.spills = 1;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_spill));

   agx_shader_info new_fill = lifted;
   new_fill.stats.fills = 1;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_fill));

   agx_shader_info new_scratch = lifted;
   new_scratch.stats.scratch = 4;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &new_scratch));

   /* Reject same-tier reduction without spilling. */
   agx_shader_info same_tier = clean_base;
   same_tier.nr_gprs = 137;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &same_tier));

   /* Reject scoreboard drain regressions. */
   agx_shader_info bad_cf = lifted;
   bad_cf.stats.cf_drains = 3;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &bad_cf));

   agx_shader_info bad_loop_cf = lifted;
   bad_loop_cf.stats.loop_cf_drains = 2;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&clean_base, &bad_loop_cf));

   /* Spilling baseline (e.g. fs sp=16, sc=28 at g=192): accept strict spill
    * reduction with scratch <= base and <= 3% overhead, or spill elimination
    * with occupancy lift. */
   agx_shader_info spill_base = {};
   spill_base.nr_gprs = 192;
   spill_base.stats.spills = 8;
   spill_base.stats.fills = 8;
   spill_base.stats.scratch = 28;
   spill_base.stats.instrs = 1000;
   spill_base.stats.native = 1000;
   spill_base.stats.cf_drains = 3;
   spill_base.stats.loop_cf_drains = 1;

   agx_shader_info fewer_spills = spill_base;
   fewer_spills.stats.spills = 5;
   fewer_spills.stats.fills = 5;
   fewer_spills.stats.instrs = 1030;
   fewer_spills.stats.native = 1030;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&spill_base, &fewer_spills));

   agx_shader_info cleared_spills = spill_base;
   cleared_spills.nr_gprs = 184;
   cleared_spills.stats.spills = 0;
   cleared_spills.stats.fills = 0;
   cleared_spills.stats.scratch = 0;
   EXPECT_TRUE(agx3b_gfx_split_remat_better(&spill_base, &cleared_spills));

   /* Reject scratch increase even when spill ops decrease. */
   agx_shader_info bigger_scratch = fewer_spills;
   bigger_scratch.stats.scratch = 32;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &bigger_scratch));

   /* Reject spill increase. */
   agx_shader_info more_spills = spill_base;
   more_spills.stats.spills = 9;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &more_spills));

   /* Reject > 3% native overhead even when spills drop. */
   agx_shader_info spill_over_native = fewer_spills;
   spill_over_native.stats.native = 1031;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &spill_over_native));

   /* Reject occupancy tier regression even when spills drop. */
   agx_shader_info spill_base_184 = spill_base;
   spill_base_184.nr_gprs = 184;
   agx_shader_info occ_regress = spill_base_184;
   occ_regress.nr_gprs = 192;
   occ_regress.stats.spills = 4;
   occ_regress.stats.fills = 4;
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base_184, &occ_regress));

   /* Reject no-op (same spills, same occupancy). */
   EXPECT_FALSE(agx3b_gfx_split_remat_better(&spill_base, &spill_base));
}

static void
compile_agx3b_split_remat_gfx(mesa_shader_stage stage, unsigned live_vecs,
                              agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3B gfx split_remat test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *cond_val = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   /* Create live_vecs vec4 values before a branch, then consume them across
    * the branch to create controllable register pressure (cliff bands through
    * spilling) with rematerializable address/scale arithmetic. */
   nir_def *row_base =
      nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, idx, live_vecs * 16)));
   std::vector<nir_def *> vals;
   vals.reserve(live_vecs);
   for (unsigned i = 0; i < live_vecs; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *v = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(v), 16, 0);
      vals.push_back(v);
   }

   nir_variable *res_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
   nir_store_var(&b, res_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_def *branch_cond = nir_ine_imm(&b, nir_iand(&b, idx, cond_val), 0);
   nir_push_if(&b, branch_cond);
   {
      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < live_vecs; ++i) {
         nir_def *s = nir_fmul(&b, vals[i], nir_imm_float(&b, 1.0f + 0.03f * i));
         acc = nir_fadd(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *acc = nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
      for (unsigned i = live_vecs; i > 0; --i) {
         nir_def *s =
            nir_fsub(&b, vals[i - 1], nir_imm_float(&b, 0.02f * (i - 1)));
         acc = nir_fmax(&b, acc, s);
      }
      nir_store_var(&b, res_var, acc, 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_def *final_res = nir_load_var(&b, res_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_res, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BGfxSplitRematFragmentAndVertexCompile)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      /* Low-pressure shader: clean compile at max occupancy with 0 spills. */
      agx_shader_info low = {};
      compile_agx3b_split_remat_gfx(stage, 4, &low);
      EXPECT_EQ(low.stats.spills, 0u) << "stage=" << stage;
      EXPECT_EQ(low.stats.fills, 0u) << "stage=" << stage;
      EXPECT_EQ(agx_occupancy_for_register_count(low.nr_gprs).max_threads,
                1024u)
         << "stage=" << stage;

      /* High-pressure cliff-band & spilling shaders: compile cleanly across
       * the bounded split_remat trials with valid register usage. */
      bool saw_cliff_or_spill = false;
      for (unsigned n : {16u, 20u, 26u}) {
         agx_shader_info info = {};
         compile_agx3b_split_remat_gfx(stage, n, &info);
         EXPECT_GT(info.stats.instrs, 0u) << "stage=" << stage << " n=" << n;
         EXPECT_LE(info.nr_gprs, AGX3B_NUM_REGS)
            << "stage=" << stage << " n=" << n;
         if (agx3b_should_try_gfx_split_remat(&info) || info.nr_gprs > 104u)
            saw_cliff_or_spill = true;
      }
      EXPECT_TRUE(saw_cliff_or_spill) << "stage=" << stage;
   }
}

TEST_F(HoistLoads, RespectsPerBlockRaDemandCap)
{
   /* Four live 32-bit values (8 halves) plus the first fadd result (10 halves
    * peak at s0) cross the upper half of the block; hoisting the 32-bit device
    * load (2 halves) above s0 raises peak demand to 12 halves. Under
    * m5_hoist_ra_cap == 10, the load stops below s0 (above s1, keeping peak
    * <= 10), whereas uncapped hoisting moves it to the top of the block. */
   agx_shader_key m5_key = {};
   m5_key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   m5_key.dev.chip = AGX_CHIP_G17S;

   auto build = [&](unsigned ra_cap) {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_VERTEX;
      b->shader->m5_hoist_ra_cap = ra_cap;
      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index v = load(b, agx_immediate(0), false);
      agx_unit_test(b, s2);
      agx_unit_test(b, v);
      agx_hoist_loads(b->shader);
      unsigned pos = 0, idx = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            pos = idx;
         idx++;
      }
      return pos;
   };

   const unsigned uncapped_pos = build(0);
   const unsigned capped_pos = build(10);
   EXPECT_EQ(uncapped_pos, 0u);
   EXPECT_EQ(capped_pos, 5u);
}

TEST_F(HoistLoads, M5VertexHoistCapRecoversOccupancyCliff)
{
   /* 20 chained vec4 loads push M5 vertex shaders past the 104-half
    * (1024-thread) cliff even after window / 2 and window / 4 retries.
    * Per-block RA-demand-capped load hoisting recovers 1024 threads with
    * zero spills, zero scratch, and zero wait carriers. */
   agx_shader_info info = {};
   compile_m5_chained_loads(MESA_SHADER_VERTEX, 20, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_EQ(info.stats.carriers, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
}

TEST_F(HoistLoads, Agx3BAllTierCliffRescueHelperAndLoopingCompute)
{
   auto check_cliff = [](unsigned gprs, unsigned spills = 0,
                         unsigned scratch = 0) {
      agx_shader_info info = {};
      info.nr_gprs = gprs;
      info.stats.spills = spills;
      info.stats.scratch = scratch;
      return agx3b_should_try_cliff_rescue(&info);
   };

   /* Out-of-range, max-occupancy (<= 104), and spilling/scratch shaders. */
   EXPECT_FALSE(agx3b_should_try_cliff_rescue(NULL));
   EXPECT_FALSE(check_cliff(0));
   EXPECT_FALSE(check_cliff(64));
   EXPECT_FALSE(check_cliff(104));
   EXPECT_FALSE(check_cliff(193));
   EXPECT_FALSE(check_cliff(111, 1, 0));
   EXPECT_FALSE(check_cliff(111, 0, 16));

   /* Every AGX3B occupancy cliff band (104/112/128/136/144/160/184) is
    * covered, while wide tier interiors (121..128, 177..184) are skipped. */
   EXPECT_TRUE(check_cliff(105));
   EXPECT_TRUE(check_cliff(112));
   EXPECT_TRUE(check_cliff(113));
   EXPECT_TRUE(check_cliff(120));
   EXPECT_FALSE(check_cliff(121));
   EXPECT_FALSE(check_cliff(128));
   EXPECT_TRUE(check_cliff(129));
   EXPECT_TRUE(check_cliff(136));
   EXPECT_TRUE(check_cliff(137));
   EXPECT_TRUE(check_cliff(144));
   EXPECT_TRUE(check_cliff(145));
   EXPECT_TRUE(check_cliff(160));
   EXPECT_TRUE(check_cliff(161));
   EXPECT_TRUE(check_cliff(176));
   EXPECT_FALSE(check_cliff(177));
   EXPECT_FALSE(check_cliff(184));
   EXPECT_TRUE(check_cliff(185));
   EXPECT_TRUE(check_cliff(192));

   /* End-to-end AGX3B looping SSBO compute shader near an occupancy cliff:
    * compiles cleanly with zero spills through the compute cliff-rescue path. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "AGX3B looping compute cliff rescue test");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *iters = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *i_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 0x1);

   nir_push_loop(&b);
   {
      nir_def *iv = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, iv, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *row_off =
         nir_u2u64(&b, nir_imul_imm(&b, nir_iadd(&b, gid, iv), 12 * 16));
      nir_def *row_base = nir_iadd(&b, base, row_off);
      for (unsigned k = 0; k < 12; ++k) {
         nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)k * 16);
         nir_def *val = nir_load_global(&b, 4, 32, addr);
         nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
         nir_def *scaled =
            nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * k));
         acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
      }
      nir_store_var(&b, acc_var, acc, 0xf);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_acc = nir_load_var(&b, acc_var);
   nir_intrinsic_instr *store = nir_store_global(
      &b, final_acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, gid, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 10;
   key.has_scratch = true;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_GT(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3DefersIndependentLiveOutLoadBeforeLoadDependentIf)
{
   /* Block 0 ends in an IF_ICMP whose condition depends on load `cond_ld`.
    * `indep_ld` is an independent load that is NOT consumed in block 0 (only
    * live-out into block 1). On AGX3, agx_hoist_loads() must keep `cond_ld`
    * hoistable while NOT hoisting `indep_ld` above earlier ALU/cond_ld. */
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index base_a = agx_uniform(0, AGX_SIZE_64);
   agx_index base_b = agx_uniform(4, AGX_SIZE_64);
   agx_index x0 = agx_mov_imm(b, AGX_SIZE_32, 1);
   agx_index x1 = agx_mov_imm(b, AGX_SIZE_32, 2);
   agx_index x2 = agx_mov_imm(b, AGX_SIZE_32, 3);
   agx_index cond_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *cond_ld = agx_device_load_to(b, cond_val, base_a,
                                           agx_immediate(0), AGX_FORMAT_I32,
                                           1, 0, false);
   agx_index alu_mid = agx_iadd(b, x0, x1, 0);
   agx_index alu_mid2 = agx_iadd(b, alu_mid, x2, 0);
   agx_index indep_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *indep_ld = agx_device_load_to(b, indep_val, base_b,
                                            agx_immediate(0), AGX_FORMAT_I32,
                                            1, 0, false);
   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_if_icmp(b, cond_val, agx_immediate(0), 1, AGX_ICOND_UEQ, true, then_blk);

   agx_builder tb = agx_init_builder(b->shader, agx_after_block(then_blk));
   agx_unit_test(&tb, agx_iadd(&tb, indep_val, alu_mid2, 0));
   agx_pop_exec(&tb, 1);
   agx_stop(&tb);

   EXPECT_TRUE(agx_hoist_loads(b->shader));

   int pos = 0, cond_pos = -1, alu2_pos = -1, indep_pos = -1;
   agx_foreach_instr_in_block(entry, I) {
      if (I == cond_ld)
         cond_pos = pos;
      else if (I->nr_dests && I->dest[0].value == alu_mid2.value)
         alu2_pos = pos;
      else if (I == indep_ld)
         indep_pos = pos;
      pos++;
   }
   /* cond_ld hoists to the top of the block, while indep_ld stays after alu_mid2. */
   EXPECT_EQ(cond_pos, 0);
   EXPECT_GT(indep_pos, alu2_pos);
   agx_validate(b->shader, "pre-branch independent load deferral");
}

TEST_F(HoistLoads, OrderSampleConsumersFifoWithAddends)
{
   /* Four texture samples issued as s0, s1, s2, s3 followed by reverse-LIFO
    * consumers (s3, add2+s2, add1+s1, add0+s0) and a reduction tree.
    * agx_order_sample_consumers() should reorder the first-level consumer
    * groups into FIFO sample order (add0+s0, add1+s1, add2+s2, s3) while
    * keeping all four sample issues and the trailing reduction untouched on
    * AGX3B across compute and fragment stages. */
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      mesa_shader_stage stage;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_COMPUTE},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, MESA_SHADER_FRAGMENT},
   };

   for (const auto &tc : cases) {
      agx_shader_key key = {};
      key.dev.encoding = tc.enc;
      key.dev.chip = tc.chip;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = tc.stage;

      agx_index base = agx_mov_imm(b, 32, 1);
      agx_index step = agx_mov_imm(b, 32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = base;
      col->src[1] = step;

      auto sample = [&](agx_index c) {
         agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                               agx_zero(), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                               AGX_GATHER_NONE, false);
         return dst;
      };

      agx_index s0 = sample(coords);
      agx_index s1 = sample(coords);
      agx_index s2 = sample(coords);
      agx_index s3 = sample(coords);

      /* Reverse LIFO consumption */
      agx_index c3 = agx_ffma(b, s3, s3, base);
      agx_index a2 = agx_fadd(b, base, step);
      agx_index c2 = agx_ffma(b, s2, s2, a2);
      agx_index a1 = agx_ffma(b, step, base, base);
      agx_index c1 = agx_ffma(b, s1, s1, a1);
      agx_index a0 = agx_ffma(b, step, step, base);
      agx_index c0 = agx_ffma(b, s0, s0, a0);

      agx_index r0 = agx_fadd(b, c0, c1);
      agx_index r1 = agx_fadd(b, c2, c3);
      agx_index r2 = agx_fadd(b, r0, r1);
      agx_unit_test(b, r2);

      EXPECT_TRUE(agx_order_sample_consumers(b->shader));
      agx_validate(b->shader, "order sample consumers fifo");

      unsigned pos_c0 = 0, pos_c1 = 0, pos_c2 = 0, pos_c3 = 0;
      unsigned pos_a0 = 0, pos_a1 = 0, pos_a2 = 0, pos_r0 = 0;
      unsigned idx = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL) {
            const unsigned v = I->dest[0].value;
            if (v == c0.value) pos_c0 = idx;
            if (v == c1.value) pos_c1 = idx;
            if (v == c2.value) pos_c2 = idx;
            if (v == c3.value) pos_c3 = idx;
            if (v == a0.value) pos_a0 = idx;
            if (v == a1.value) pos_a1 = idx;
            if (v == a2.value) pos_a2 = idx;
            if (v == r0.value) pos_r0 = idx;
         }
         idx++;
      }

      EXPECT_LT(pos_a0, pos_c0);
      EXPECT_LT(pos_c0, pos_a1);
      EXPECT_LT(pos_a1, pos_c1);
      EXPECT_LT(pos_c1, pos_a2);
      EXPECT_LT(pos_a2, pos_c2);
      EXPECT_LT(pos_c2, pos_c3);
      EXPECT_LT(pos_c3, pos_r0);

      /* Already in FIFO order: second call must be a no-op. */
      EXPECT_FALSE(agx_order_sample_consumers(b->shader));
   }
}

TEST_F(HoistLoads, OrderSampleConsumersVec4SplitFifoOnAgx3B)
{
   /* Vec4 texture samples immediately followed by SPLITs and reverse-LIFO
    * consumers should still be recognized and reordered into FIFO order
    * without moving any SPLIT or sample instruction. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index base = agx_mov_imm(b, 32, 1);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = base;
   col->src[1] = base;
   agx_index s[4], x[4];
   for (unsigned i = 0; i < 4; ++i) {
      s[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, s[i], coords, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   for (unsigned i = 0; i < 4; ++i) {
      x[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sp = agx_split(b, 4, s[i]);
      sp->dest[0] = x[i];
      sp->dest[1] = agx_null();
      sp->dest[2] = agx_null();
      sp->dest[3] = agx_null();
   }

   agx_index c3 = agx_ffma(b, x[3], x[3], base);
   agx_index c2 = agx_ffma(b, x[2], x[2], base);
   agx_index c1 = agx_ffma(b, x[1], x[1], base);
   agx_index c0 = agx_ffma(b, x[0], x[0], base);
   agx_index r = agx_fadd(b, agx_fadd(b, c0, c1), agx_fadd(b, c2, c3));
   agx_unit_test(b, r);

   EXPECT_TRUE(agx_order_sample_consumers(b->shader));
   agx_validate(b->shader, "order sample consumers vec4 split agx3b");

   unsigned pos_c[4] = {};
   unsigned idx = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL) {
         const unsigned v = I->dest[0].value;
         if (v == c0.value) pos_c[0] = idx;
         if (v == c1.value) pos_c[1] = idx;
         if (v == c2.value) pos_c[2] = idx;
         if (v == c3.value) pos_c[3] = idx;
      }
      idx++;
   }

   EXPECT_LT(pos_c[0], pos_c[1]);
   EXPECT_LT(pos_c[1], pos_c[2]);
   EXPECT_LT(pos_c[2], pos_c[3]);
   EXPECT_FALSE(agx_order_sample_consumers(b->shader));
}

TEST_F(HoistLoads, OrderSampleConsumersRespectsDependencies)
{
   /* When the consumer of the older sample depends on the consumer of the
    * newer sample, agx_order_sample_consumers() must keep the original order. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index base = agx_mov_imm(b, 32, 1);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = base;
   col->src[1] = base;
   auto sample = [&](agx_index c) {
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                            AGX_GATHER_NONE, false);
      return dst;
   };

   agx_index s0 = sample(coords);
   agx_index s1 = sample(coords);
   agx_index c1 = agx_ffma(b, s1, s1, base);
   agx_index c0 = agx_ffma(b, s0, s0, c1);
   agx_unit_test(b, c0);

   EXPECT_FALSE(agx_order_sample_consumers(b->shader));
   agx_validate(b->shader, "order sample consumers dep preserved");
}

TEST_F(HoistLoads, OrderSampleConsumersRespectsDerivativesBarriersAndSubgroups)
{
   /* Consumers separated by a derivative (dfdx), barrier, discard/sample_mask,
    * or subgroup ballot must never be reordered across the boundary. */
   enum boundary_kind {
      BOUNDARY_DFDX,
      BOUNDARY_BARRIER,
      BOUNDARY_BALLOT,
      BOUNDARY_SAMPLE_MASK,
   };

   for (enum boundary_kind kind :
        {BOUNDARY_DFDX, BOUNDARY_BARRIER, BOUNDARY_BALLOT,
         BOUNDARY_SAMPLE_MASK}) {
      SCOPED_TRACE(kind);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage =
         kind == BOUNDARY_BARRIER ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT;

      agx_index base = agx_mov_imm(b, 32, 1);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = base;
      col->src[1] = base;
      auto sample = [&](agx_index c) {
         agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_sample_to(b, dst, c, agx_zero(), agx_zero(), agx_zero(),
                               agx_zero(), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 0x1, false, false, false,
                               AGX_GATHER_NONE, false);
         return dst;
      };

      agx_index s0 = sample(coords);
      agx_index s1 = sample(coords);
      agx_index c1 = agx_ffma(b, s1, s1, base);

      agx_index extra = base;
      if (kind == BOUNDARY_DFDX) {
         extra = agx_temp(b->shader, AGX_SIZE_32);
         agx_dfdx_to(b, extra, base);
      } else if (kind == BOUNDARY_BARRIER) {
         agx_threadgroup_barrier(b);
      } else if (kind == BOUNDARY_BALLOT) {
         extra = agx_temp(b->shader, AGX_SIZE_32);
         agx_ballot_to(b, extra, agx_icmp(b, base, agx_immediate(0), AGX_ICOND_UEQ, false));
      } else {
         agx_sample_mask_agx3(b, agx_mov_imm(b, 16, 1), agx_mov_imm(b, 16, 1), 2);
      }

      agx_index c0 = agx_ffma(b, s0, s0, base);
      agx_index out = agx_fadd(b, agx_fadd(b, c1, c0), extra);
      agx_unit_test(b, out);

      EXPECT_FALSE(agx_order_sample_consumers(b->shader));
      agx_validate(b->shader, "order sample consumers boundary safety");
   }
}

TEST_F(HoistLoads, OrderSampleConsumersEndToEndAgx3BCompile)
{
   /* Compile multi-tap sampled fragment and compute shaders on AGX3B through
    * the full backend pipeline with agx_order_sample_consumers() active. */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options, "agx3b-fifo-sample-consumers");
      if (stage == MESA_SHADER_COMPUTE) {
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
      }

      nir_def *coord =
         stage == MESA_SHADER_FRAGMENT
            ? nir_trim_vector(&b, nir_load_frag_coord(&b), 2)
            : nir_trim_vector(&b, nir_load_global_invocation_id(&b, 32), 2);
      nir_def *taps[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *uv =
            stage == MESA_SHADER_FRAGMENT
               ? nir_fadd(&b, coord, nir_imm_vec2(&b, 0.25f * i, 0.125f * i))
               : nir_iadd(&b, coord, nir_imm_ivec2(&b, i, i));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = stage == MESA_SHADER_FRAGMENT ? nir_texop_tex : nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->texture_index = 0;
         tex->sampler_index = 0;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         taps[i] = &tex->def;
      }

      /* Consume in reverse order */
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int i = 3; i >= 0; --i) {
         nir_def *c = nir_channel(&b, taps[i], 0);
         acc = nir_ffma(&b, c, c, acc);
      }

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_agx(&b, acc, ptr, nir_imm_int(&b, 0), .base = 0,
                    .format = PIPE_FORMAT_R32_UINT);
      agx_preprocess_nir_g17p(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 4;
      key.has_scratch = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_GT(part.info.stats.instrs, 0u);
      EXPECT_EQ(part.info.stats.texture_operations, 4u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

static void
compile_agx3b_chained_loads(mesa_shader_stage stage, unsigned num_loads,
                            agx_shader_info *info_out)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &agx_nir_options, "AGX3B hoist ladder/cap test");

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *idx;
   if (stage == MESA_SHADER_VERTEX) {
      idx = nir_load_vertex_id(&b);
   } else {
      nir_def *fc = nir_load_frag_coord(&b);
      idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   }

   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   nir_def *stride = nir_u2u64(&b, nir_imul_imm(&b, idx, num_loads * 16));
   nir_def *row_base = nir_iadd(&b, base, stride);
   for (unsigned i = 0; i < num_loads; ++i) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)i * 16);
      nir_def *val = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(val), 16, 0);
      nir_def *scaled = nir_fmul(&b, val, nir_imm_float(&b, 1.0f + 0.01f * i));
      acc = nir_fadd(&b, acc, nir_fmax(&b, scaled, acc));
   }

   nir_intrinsic_instr *store = nir_store_global(
      &b, acc, nir_iadd(&b, out, nir_u2u64(&b, nir_imul_imm(&b, idx, 16))));
   nir_intrinsic_set_align(store, 16, 0);

   agx_preprocess_nir_g17p(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);

   *info_out = part.info;
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BPerBlockRaDemandCapPreservesNonPeakHoisting)
{
   /* In the same AGX3B shader under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, 10 halves at s0) stops hoisting its device load
    *   below s0 (pos 5) instead of crossing the cap.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE}) {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = stage;
      b->shader->m5_hoist_ra_cap = 10;

      agx_block *peak_blk = agx_start_block(b->shader);
      agx_block *nonpeak_blk = agx_test_block(b->shader);
      agx_block_add_successor(peak_blk, nonpeak_blk);

      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s2);
      agx_unit_test(b, v0);

      agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
      agx_index y0 = agx_mov_imm(&nb, 32, 10);
      agx_index y1 = agx_mov_imm(&nb, 32, 20);
      agx_index t0 = agx_fadd(&nb, y0, y1);
      agx_index t1 = agx_fadd(&nb, t0, y0);
      agx_index t2 = agx_fadd(&nb, t1, y1);
      agx_index v1 = load(&nb, agx_immediate(4), false);
      agx_unit_test(&nb, t2);
      agx_unit_test(&nb, v1);

      EXPECT_TRUE(agx_hoist_loads(b->shader)) << "stage=" << stage;
      EXPECT_GT(b->shader->m5_hoist_max_dist, 0u) << "stage=" << stage;

      unsigned peak_pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(peak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            peak_pos = idx;
         idx++;
      }
      unsigned nonpeak_pos = ~0u;
      idx = 0;
      agx_foreach_instr_in_block(nonpeak_blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nonpeak_pos = idx;
         idx++;
      }

      EXPECT_EQ(peak_pos, 5u) << "stage=" << stage;
      EXPECT_EQ(nonpeak_pos, 0u) << "stage=" << stage;
      agx_validate(b->shader, "agx3b per-block hoist ra cap");
   }
}

TEST_F(HoistLoads, Agx3BVertexAndFragmentHoistCapRecoverOccupancy)
{
   /* AGX3B vertex window ladder + per-block RA-capped hoisting recovers 1024
    * threads on 20 chained vec4 loads without spilling or adding carriers. */
   {
      agx_shader_info info = {};
      compile_agx3b_chained_loads(MESA_SHADER_VERTEX, 20, &info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(info.stats.scratch, 0u);
      EXPECT_EQ(info.stats.carriers, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
   }

   /* AGX3B fragment near-104-half cliff recovers 1024 threads cleanly. */
   {
      agx_shader_info info = {};
      compile_agx3b_chained_loads(MESA_SHADER_FRAGMENT, 14, &info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(info.stats.scratch, 0u);
      EXPECT_EQ(info.stats.carriers, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
   }
}

TEST_F(HoistLoads, Agx3CFsSpillRaHoistBetterGuards)
{
   agx_shader_info base = {};
   base.nr_gprs = 247;
   base.device_loads = 24;
   base.shared_loads = 4;
   base.stats.texture_operations = 12;
   base.stats.spills = 6;
   base.stats.fills = 6;
   base.stats.scratch = 24;
   base.stats.carriers = 4;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;
   base.stats.instrs = 1600;
   base.stats.native = 1600;
   base.stats.staging_copies = 64;

   /* Clean spill elimination at equal occupancy and metrics passes. */
   agx_shader_info rescued = base;
   rescued.stats.spills = 0;
   rescued.stats.fills = 0;
   rescued.stats.scratch = 0;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &rescued, 8));

   /* Strict partial spill reduction within 1/32 AIR/native and 1/8 staging
    * slack also passes. */
   agx_shader_info partial = base;
   partial.stats.spills = 5;
   partial.stats.fills = 5;
   partial.stats.instrs = base.stats.instrs + base.stats.instrs / 32;
   partial.stats.native = base.stats.native + base.stats.native / 32;
   partial.stats.staging_copies =
      base.stats.staging_copies + base.stats.staging_copies / 8;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &partial, 4));

   /* Reject if hoisting disappeared (trial_max_dist == 0). */
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &rescued, 0));

   /* Reject non-spilling baseline or no spill-op reduction. */
   agx_shader_info no_spill_base = rescued;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&no_spill_base, &rescued, 8));
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &base, 8));

   /* Reject fills increase even if total spills+fills decreased. */
   agx_shader_info more_fills = base;
   more_fills.stats.spills = 4;
   more_fills.stats.fills = 7;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &more_fills, 8));

   /* Reject scratch increase. */
   agx_shader_info more_scratch = partial;
   more_scratch.stats.scratch = base.stats.scratch + 4;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &more_scratch, 8));

   /* Reject occupancy drop. */
   agx_shader_info lower_occ = rescued;
   lower_occ.nr_gprs = 247;
   agx_shader_info base_higher_occ = base;
   base_higher_occ.nr_gprs = 200;
   EXPECT_FALSE(
      agx3c_fs_spill_ra_hoist_better(&base_higher_occ, &lower_occ, 8));

   /* Reject memory load, texture, carrier, or CF drain regressions. */
   agx_shader_info bad = rescued;
   bad.device_loads = base.device_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.cf_drains = base.stats.cf_drains + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = rescued;
   bad.stats.loop_cf_drains = base.stats.loop_cf_drains + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   /* Reject instruction, native, and staging slack overruns. */
   bad = partial;
   bad.stats.instrs += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = partial;
   bad.stats.native += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));

   bad = partial;
   bad.stats.staging_copies += 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 8));
}

TEST_F(HoistLoads, Agx3CPerBlockRaCapPreservesNonPeakHoistingAboveCap)
{
   /* On AGX3C (M5) fragment shaders under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, original demand 12 > cap 10) gets block_eff_cap = 12
    *   so hoisting stops below the peak instead of raising peak demand.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->m5_hoist_ra_cap = 10;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 10);
   agx_index y1 = agx_mov_imm(&nb, 32, 20);
   agx_index t0 = agx_fadd(&nb, y0, y1);
   agx_index t1 = agx_fadd(&nb, t0, y0);
   agx_index t2 = agx_fadd(&nb, t1, y1);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, t2);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));
   EXPECT_GT(b->shader->m5_hoist_max_dist, 0u);

   unsigned peak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   unsigned nonpeak_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3c per-block hoist ra cap above cap");

   /* Control without m5_hoist_ra_cap hoists the peak-block load all the way
    * to pos 0, confirming the cap is what holds it back. */
   agx_builder *cb = agx_test_builder(mem_ctx);
   cb->shader->key = &key;
   cb->shader->stage = MESA_SHADER_FRAGMENT;
   cb->shader->m5_hoist_ra_cap = 0;

   agx_block *ctrl_blk = agx_start_block(cb->shader);
   agx_index cx0 = agx_mov_imm(cb, 32, 1);
   agx_index cx1 = agx_mov_imm(cb, 32, 2);
   agx_index cx2 = agx_mov_imm(cb, 32, 3);
   agx_index cx3 = agx_mov_imm(cb, 32, 4);
   agx_index cx4 = agx_mov_imm(cb, 32, 5);
   agx_index cs0 = agx_fadd(cb, cx0, cx1);
   agx_index cs1 = agx_fadd(cb, cx2, cx3);
   agx_index cs2 = agx_fadd(cb, cs0, cs1);
   agx_index cs3 = agx_fadd(cb, cs2, cx4);
   agx_index cv0 = load(cb, agx_immediate(0), false);
   agx_unit_test(cb, cs3);
   agx_unit_test(cb, cv0);

   EXPECT_TRUE(agx_hoist_loads(cb->shader));
   unsigned ctrl_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(ctrl_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         ctrl_pos = idx;
      idx++;
   }
   EXPECT_EQ(ctrl_pos, 0u);
   agx_validate(cb->shader, "agx3c uncapped hoist control");
}

TEST_F(HoistLoads, Agx3CFragSinkRescuedTieBetter)
{
   agx_shader_info base = {};
   base.nr_gprs = 247;
   base.device_loads = 24;
   base.shared_loads = 2;
   base.stats.texture_operations = 24;
   base.stats.carriers = 4;
   base.stats.cf_drains = 1;
   base.stats.loop_cf_drains = 0;
   base.stats.instrs = 2150;
   base.stats.native = 2250;

   /* Fewer carriers wins (even within 1/32 instr/native slack). */
   agx_shader_info fewer_carriers = base;
   fewer_carriers.stats.carriers = 1;
   fewer_carriers.stats.cf_drains = 0;
   fewer_carriers.stats.instrs = base.stats.instrs + base.stats.instrs / 32;
   fewer_carriers.stats.native = base.stats.native + base.stats.native / 32;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_carriers));

   /* Equal carriers, fewer cf_drains wins. */
   agx_shader_info fewer_cf = base;
   fewer_cf.stats.cf_drains = 0;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_cf));

   /* Equal carriers and cf_drains: fewer instrs with native <= wins. */
   agx_shader_info fewer_instrs = base;
   fewer_instrs.stats.instrs = base.stats.instrs - 1;
   EXPECT_TRUE(agx3c_frag_sink_rescued_tie_better(&base, &fewer_instrs));

   agx_shader_info higher_native = fewer_instrs;
   higher_native.stats.native = base.stats.native + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &higher_native));

   /* Identical metrics tie -> reject. */
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &base));

   /* Reject regressions in loop_cf_drains, loads, tex ops, or slack. */
   agx_shader_info bad = fewer_carriers;
   bad.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.device_loads = base.device_loads + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.instrs += 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.stats.native += 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   /* Reject unequal spills or scratch. */
   bad = fewer_carriers;
   bad.stats.spills = 1;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));

   bad = fewer_carriers;
   bad.scratch_size = 4;
   EXPECT_FALSE(agx3c_frag_sink_rescued_tie_better(&base, &bad));
}

TEST_F(HoistLoads, AgxFsOccTrialBetterGuards)
{
   agx_shader_info base = {};
   base.nr_gprs = 159;
   base.device_loads = 16;
   base.shared_loads = 2;
   base.stats.texture_operations = 12;
   base.stats.carriers = 9;
   base.stats.cf_drains = 1;
   base.stats.loop_cf_drains = 0;
   base.stats.instrs = 640;
   base.stats.native = 640;
   base.stats.staging_copies = 32;

   /* Strict tier lift (640 -> 832) passes on both AGX3B and M5. */
   agx_shader_info lifted = base;
   lifted.nr_gprs = 127;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &lifted, false));
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &lifted, true));

   /* Extra device or shared loads are rejected on M5 but permitted on AGX3B
    * (where remat-only may re-issue loads for an occupancy lift). */
   agx_shader_info extra_dev = lifted;
   extra_dev.device_loads = base.device_loads + 1;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &extra_dev, false));
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &extra_dev, true));

   agx_shader_info extra_shared = lifted;
   extra_shared.shared_loads = base.shared_loads + 1;
   EXPECT_TRUE(agx_fs_occ_trial_better(&base, &extra_shared, false));
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &extra_shared, true));

   /* Reject same-tier GPR reduction without occupancy lift. */
   agx_shader_info same_tier = base;
   same_tier.nr_gprs = 152;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &same_tier, true));

   /* Reject carriers, cf_drains, loop_cf_drains, texture_operations, spills,
    * and scratch regressions. */
   agx_shader_info bad = lifted;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.cf_drains = base.stats.cf_drains + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.loop_cf_drains = base.stats.loop_cf_drains + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.texture_operations = base.stats.texture_operations + 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.stats.spills = 1;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));

   bad = lifted;
   bad.scratch_size = 4;
   EXPECT_FALSE(agx_fs_occ_trial_better(&base, &bad, true));
}

TEST_F(HoistLoads, Agx3BPerBlockRaCapPreservesNonPeakHoistingAboveCap)
{
   /* On AGX3B (G17P) fragment shaders under m5_hoist_ra_cap == 10:
    * - Block 0 (peak block, original demand > cap 10) gets block_eff_cap =
    *   orig_demand so hoisting stops below the peak instead of raising demand.
    * - Block 1 (non-peak block, <= 6 halves) retains full hoisting to pos 0. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->m5_hoist_ra_cap = 10;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 10);
   agx_index y1 = agx_mov_imm(&nb, 32, 20);
   agx_index t0 = agx_fadd(&nb, y0, y1);
   agx_index t1 = agx_fadd(&nb, t0, y0);
   agx_index t2 = agx_fadd(&nb, t1, y1);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, t2);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));
   EXPECT_GT(b->shader->m5_hoist_max_dist, 0u);

   unsigned peak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   unsigned nonpeak_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3b per-block hoist ra cap above cap");

   /* Uncapped control hoists the peak-block load all the way to pos 0. */
   agx_builder *cb = agx_test_builder(mem_ctx);
   cb->shader->key = &key;
   cb->shader->stage = MESA_SHADER_FRAGMENT;
   cb->shader->m5_hoist_ra_cap = 0;

   agx_block *ctrl_blk = agx_start_block(cb->shader);
   agx_index cx0 = agx_mov_imm(cb, 32, 1);
   agx_index cx1 = agx_mov_imm(cb, 32, 2);
   agx_index cx2 = agx_mov_imm(cb, 32, 3);
   agx_index cx3 = agx_mov_imm(cb, 32, 4);
   agx_index cx4 = agx_mov_imm(cb, 32, 5);
   agx_index cs0 = agx_fadd(cb, cx0, cx1);
   agx_index cs1 = agx_fadd(cb, cx2, cx3);
   agx_index cs2 = agx_fadd(cb, cs0, cs1);
   agx_index cs3 = agx_fadd(cb, cs2, cx4);
   agx_index cv0 = load(cb, agx_immediate(0), false);
   agx_unit_test(cb, cs3);
   agx_unit_test(cb, cv0);

   EXPECT_TRUE(agx_hoist_loads(cb->shader));
   unsigned ctrl_pos = ~0u;
   idx = 0;
   agx_foreach_instr_in_block(ctrl_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         ctrl_pos = idx;
      idx++;
   }
   EXPECT_EQ(ctrl_pos, 0u);
   agx_validate(cb->shader, "agx3b uncapped hoist control");
}

TEST_F(HoistLoads, Agx3HoistLoadsRespectsOccupancyRematCap)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      struct agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip =
         enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;

      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->m5_hoist_ra_cap = 0;
      b->shader->occupancy_remat_cap = 6;

      agx_block *blk = agx_start_block(b->shader);
      agx_index x0 = agx_mov_imm(b, 32, 1);
      agx_index x1 = agx_mov_imm(b, 32, 2);
      agx_index x2 = agx_mov_imm(b, 32, 3);
      agx_index x3 = agx_mov_imm(b, 32, 4);
      agx_index x4 = agx_mov_imm(b, 32, 5);
      agx_index s0 = agx_fadd(b, x0, x1);
      agx_index s1 = agx_fadd(b, x2, x3);
      agx_index s2 = agx_fadd(b, s0, s1);
      agx_index s3 = agx_fadd(b, s2, x4);
      agx_index v0 = load(b, agx_immediate(0), false);
      agx_unit_test(b, s3);
      agx_unit_test(b, v0);

      agx_hoist_loads(b->shader);
      unsigned pos = ~0u, idx = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            pos = idx;
         idx++;
      }
      /* Cap of 6 halves stops hoisting before x0..x4 peak (10 halves), so load
       * must not hoist all the way to pos 0 as uncapped hoisting would. */
      EXPECT_GT(pos, 0u);
      agx_validate(b->shader, "agx3 occupancy_remat_cap hoist cap");
   }
}

TEST_F(HoistLoads, Agx3BFsSpillRaHoistBetterGate)
{
   /* Verify agx3c_fs_spill_ra_hoist_better() accepts strict spill reductions
    * at AGX3B's 191-half (512-thread) register-file ceiling while rejecting
    * occupancy, scratch, load, or scoreboard regressions. */
   agx_shader_info base = {};
   base.nr_gprs = 191;
   base.device_loads = 40;
   base.shared_loads = 0;
   base.stats.texture_operations = 24;
   base.stats.spills = 18;
   base.stats.fills = 24;
   base.stats.scratch = 72;
   base.stats.carriers = 12;
   base.stats.cf_drains = 2;
   base.stats.loop_cf_drains = 1;
   base.stats.instrs = 3200;
   base.stats.native = 3400;
   base.stats.staging_copies = 64;

   agx_shader_info cand = base;
   cand.stats.spills = 14;
   cand.stats.fills = 19;
   cand.stats.scratch = 56;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 16));

   /* Zero hoist distance means hoisting was lost -> reject. */
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 0));

   /* Regressing scratch or carriers -> reject. */
   agx_shader_info bad = cand;
   bad.stats.scratch = base.stats.scratch + 4;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 16));

   bad = cand;
   bad.stats.carriers = base.stats.carriers + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad, 16));
}

TEST_F(HoistLoads, Agx3BComputeSpillRaCapHoist)
{
   /* Verify per-block RA-capped load hoisting on spilling AGX3B compute
    * shaders (AGX_HOIST_RA_CAP_TIER_SAFE): a peak block stays capped while a
    * non-peak block still hoists loads to its start. */
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;

   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->m5_hoist_ra_cap = 8;

   agx_block *peak_blk = agx_start_block(b->shader);
   agx_block *nonpeak_blk = agx_test_block(b->shader);
   agx_block_add_successor(peak_blk, nonpeak_blk);

   agx_index x0 = agx_mov_imm(b, 32, 1);
   agx_index x1 = agx_mov_imm(b, 32, 2);
   agx_index x2 = agx_mov_imm(b, 32, 3);
   agx_index x3 = agx_mov_imm(b, 32, 4);
   agx_index x4 = agx_mov_imm(b, 32, 5);
   agx_index s0 = agx_fadd(b, x0, x1);
   agx_index s1 = agx_fadd(b, x2, x3);
   agx_index s2 = agx_fadd(b, s0, s1);
   agx_index s3 = agx_fadd(b, s2, x4);
   agx_index v0 = load(b, agx_immediate(0), false);
   agx_unit_test(b, s3);
   agx_unit_test(b, v0);

   agx_builder nb = agx_init_builder(b->shader, agx_after_block(nonpeak_blk));
   agx_index y0 = agx_mov_imm(&nb, 32, 7);
   agx_index v1 = load(&nb, agx_immediate(4), false);
   agx_unit_test(&nb, y0);
   agx_unit_test(&nb, v1);

   EXPECT_TRUE(agx_hoist_loads(b->shader));

   unsigned peak_pos = ~0u, nonpeak_pos = ~0u, idx = 0;
   agx_foreach_instr_in_block(peak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         peak_pos = idx;
      idx++;
   }
   idx = 0;
   agx_foreach_instr_in_block(nonpeak_blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nonpeak_pos = idx;
      idx++;
   }

   EXPECT_GT(peak_pos, 0u);
   EXPECT_EQ(nonpeak_pos, 0u);
   agx_validate(b->shader, "agx3b compute per-block hoist ra cap");

   /* Also verify agx3c_fs_spill_ra_hoist_better() guards compute shared_loads
    * regressions while accepting strict compute spill reductions. */
   agx_shader_info base = {};
   base.nr_gprs = 191;
   base.device_loads = 64;
   base.shared_loads = 16;
   base.stats.spills = 40;
   base.stats.fills = 48;
   base.stats.scratch = 120;
   base.stats.carriers = 20;
   base.stats.instrs = 16000;
   base.stats.native = 16500;

   agx_shader_info cand = base;
   cand.stats.spills = 32;
   cand.stats.fills = 38;
   cand.stats.scratch = 108;
   EXPECT_TRUE(agx3c_fs_spill_ra_hoist_better(&base, &cand, 16));

   agx_shader_info bad_shared = cand;
   bad_shared.shared_loads = base.shared_loads + 1;
   EXPECT_FALSE(agx3c_fs_spill_ra_hoist_better(&base, &bad_shared, 16));
}

TEST_F(HoistLoads, Agx2SpillingComputeRetriesWithPressureSchedule)
{
   /* Build a 1024-thread workgroup AGX2 (G15S) compute shader (104-half file
    * limit) that keeps 9 vec4 accumulators live across a series of global
    * loads + SFU math. On the default AGX2 compute pass (no pressure schedule,
    * agx_hoist_loads enabled), hoisting loads pushes live pressure past 104
    * halves and forces spills. The AGX2 compute spill-retry re-runs from the
    * pre-ILP snapshot with agx_pressure_schedule() enabled and load hoisting
    * disabled, strictly reducing spills without regressing occupancy. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "agx2_spilling_compute_pressure_retry");
   b.shader->info.workgroup_size[0] = 1024;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *lane_off = nir_u2u64(&b, nir_imul_imm(&b, gid, 4096));
   nir_def *row_base = nir_iadd(&b, in_base, lane_off);

   constexpr unsigned A = 9;
   nir_def *acc[A];
   for (unsigned a = 0; a < A; ++a) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)a * 16);
      acc[a] = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(acc[a]), 16, 0);
   }

   for (unsigned step = 0; step < 12; ++step) {
      nir_def *addr = nir_iadd_imm(&b, row_base, (uint64_t)(A + step) * 16);
      nir_def *ld = nir_load_global(&b, 4, 32, addr);
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 16, 0);
      nir_def *t = nir_fexp2(&b, nir_fmul(&b, ld, nir_imm_float(&b, 1.0f + 0.03f * step)));
      for (unsigned a = 0; a < A; ++a)
         acc[a] = nir_fadd(&b, acc[a], nir_fmul(&b, t, nir_imm_float(&b, 0.5f + 0.05f * a)));
   }

   for (unsigned a = 0; a < A; ++a) {
      nir_def *dst = nir_iadd(&b, out_base,
                              nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, gid, A * 16), a * 16)));
      nir_intrinsic_instr *store = nir_store_global(&b, acc[a], dst);
      nir_intrinsic_set_align(store, 16, 0);
   }

   agx_preprocess_nir(b.shader);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.has_scratch = true;

   /* Compile with fast_compile=true (default AGX2 pass, no spill retry) vs
    * fast_compile=false (enables AGX2 compute pressure-first spill retry). */
   agx_shader_key key_base = key;
   key_base.fast_compile = true;
   agx_shader_part base = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_base, &base))
      << agx_last_compile_refusal();
   ASSERT_NE(base.binary, nullptr);

   agx_shader_key key_opt = key;
   agx_shader_part opt = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key_opt, &opt))
      << agx_last_compile_refusal();
   ASSERT_NE(opt.binary, nullptr);

   ASSERT_GT(base.info.stats.spills + base.info.stats.fills, 0u);
   EXPECT_LT(opt.info.stats.spills + opt.info.stats.fills,
             base.info.stats.spills + base.info.stats.fills);
   EXPECT_LE(opt.info.scratch_size, base.info.scratch_size);
   EXPECT_GE(agx_occupancy_for_register_count(opt.info.nr_gprs).max_threads,
             agx_occupancy_for_register_count(base.info.nr_gprs).max_threads);

   free(base.binary);
   free(opt.binary);
   ralloc_free(b.shader);
}

/* On M5 (AGX3C), texture/image coordinate vectors must land in the low
 * 128-half texture_gpr bank (r0..r63). In a vertex copy block where live
 * texture_gpr coordinates already occupy most of the 128-half bank, ILP
 * copy-block scheduling overlaps several additional image_load coordinate
 * vectors and overflows the 128-half bank while total register demand stays
 * below the 256-half spill threshold, causing RA to fail even when scratch is
 * available. Verify that agx_compile_shader_nir() retries pressure-first with
 * load hoisting disabled and compiles cleanly with zero spills. */
TEST_F(HoistLoads, M5VertexCopyBlockRetriesPressureFirstOnTextureGprRaFailure)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options,
      "m5-vs-texture-gpr-ra-pressure-first-retry");

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *handle_rd = nir_bindless_image_agx(
      &b, agx_test_load_preamble(&b, 1, 32, 0), .desc_set = 0);
   nir_def *out = agx_test_load_preamble(&b, 1, 64, 8);
   nir_def *dyn_x = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *dyn_y = agx_test_load_preamble(&b, 1, 32, 14);

   nir_def *in_buf = agx_test_load_preamble(&b, 1, 64, 18);

   /* Pin 13 non-rematerializable 3x32 texture_gpr coordinate vectors (104
    * aligned halves in r0..r63) live across a guarded unrolled sequence of 40
    * volatile 2d_ms_array image_loads interleaved with stores and image
    * barriers. Under ILP copy-block scheduling, pure-ALU 3-component
    * coordinate collects hoist ahead of the earlier barriers and overflow
    * AGX3C's 128-half texture_gpr bank, forcing ra_budget_cut spilling (when
    * has_scratch=true) or compilation refusal (when has_scratch=false). Under
    * pressure-first with load hoisting disabled, each collect stays next to
    * its image_load and compiles cleanly with zero spills. */
   nir_def *acc = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *saved_coords[13];
   for (unsigned i = 0; i < 13; ++i) {
      saved_coords[i] = nir_load_agx(
         &b, 3, 32, in_buf, nir_iadd_imm(&b, vid, i * 4), .base = 0,
         .format = PIPE_FORMAT_R32_UINT);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->dest_type = nir_type_int32;
      tex->coord_components = 3;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, saved_coords[i]);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_iadd(&b, acc, &tex->def);
   }

   nir_def *acc_before = acc;
   nir_def *acc_if = acc_before;
   nir_push_if(&b, nir_ine_imm(&b, vid, 0x7fffffff));
   for (unsigned i = 0; i < 40; ++i) {
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, vid, i),
                             nir_iadd_imm(&b, dyn_x, i * 3 + 1),
                             nir_imm_int(&b, i + 7));
      nir_def *y = nir_iadd_imm(&b, dyn_y, i * 5 + 2);
      nir_def *z = nir_imm_int(&b, i & 7);
      nir_def *coord = nir_vec4(&b, x, y, z, nir_imm_int(&b, 0));
      nir_def *val = agx_test_bindless_image_load(
         &b, 4, 32, handle_rd, coord, nir_imm_intN_t(&b, i & 3, 16),
         nir_imm_intN_t(&b, 0, 16), GLSL_SAMPLER_DIM_MS, PIPE_FORMAT_R32_SINT,
         ACCESS_VOLATILE, nir_type_int32);
      nir_intrinsic_set_image_array(nir_def_as_intrinsic(val), true);
      nir_store_agx(&b, val, out, nir_iadd_imm(&b, vid, i * 4),
                    .base = 0, .format = PIPE_FORMAT_R32_UINT);
      nir_barrier(&b, .execution_scope = SCOPE_NONE,
                  .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      acc_if = nir_iadd(&b, acc_if, val);
   }
   nir_pop_if(&b, NULL);
   acc = nir_if_phi(&b, acc_if, acc_before);

   for (unsigned i = 0; i < 13; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      tex->dest_type = nir_type_int32;
      tex->coord_components = 3;
      tex->texture_index = 1;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, saved_coords[i]);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_ixor(&b, acc, &tex->def);
   }

   nir_store_agx(&b, acc, out, nir_imm_int(&b, 0), .base = 0,
                 .format = PIPE_FORMAT_R32_UINT);
   agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17G);

   for (bool has_scratch : {true, false}) {
      nir_shader *clone = nir_shader_clone(NULL, b.shader);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17G;
      key.no_preamble = true;
      key.reserved_preamble = 24;
      key.has_scratch = has_scratch;
      key.max_scratch_B = has_scratch ? 16384 : 0;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(clone, &key, &part))
         << "has_scratch=" << has_scratch << ": " << agx_last_compile_refusal();
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.scratch_size, 0u) << "has_scratch=" << has_scratch;
      EXPECT_EQ(part.info.stats.spills + part.info.stats.fills, 0u)
         << "has_scratch=" << has_scratch;

      free(part.binary);
      ralloc_free(clone);
   }
   ralloc_free(b.shader);
}

TEST_F(HoistLoads, Agx3BFragmentNonCliffUnhoistRecoversOccupancy)
{
   /* A non-spilling AGX3B fragment shader with many chained vec4 global loads
    * whose hoisted schedule lands below the 832-thread occupancy tier
    * (nr_gprs > 128, including non-cliff tier interiors where
    * agx3b_in_register_cliff_band() is false) should trigger the unhoisted
    * occupancy-recovery check and recover full occupancy cleanly. */
   EXPECT_FALSE(agx3b_in_register_cliff_band(180));

   agx_shader_info info = {};
   compile_agx3b_chained_loads(MESA_SHADER_FRAGMENT, 24, &info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.stats.scratch, 0u);
   EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
             agx_occupancy_for_register_count(128).max_threads);
}

TEST_F(HoistLoads, FogKeepsTextureLoadsInReductionOrder)
{
   static const uint8_t module[32] = {
      0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
      0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
      0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
      0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
   };
   for (bool fog : {false, true}) {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      nir_builder n = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog");
      n.shader->info.internal = false;
      if (fog)
         memcpy(n.shader->info.source_blake3, module, sizeof(module));
      b->shader->nir = n.shader;

      agx_index coords = agx_uniform(0, AGX_SIZE_64);
      auto tap = [&]() {
         agx_instr *I = agx_texture_sample_to(
            b, agx_temp(b->shader, AGX_SIZE_32), coords, agx_zero(), agx_zero(),
            agx_zero(), agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD,
            0x1, false, false, false, AGX_GATHER_NONE, false);
         I->op = AGX_OPCODE_TEXTURE_LOAD;
         return I;
      };
      agx_instr *first = tap();
      agx_index alu = agx_fadd(b, first->dest[0], first->dest[0]);
      agx_instr *second = tap();
      agx_unit_test(b, agx_fadd(b, alu, second->dest[0]));
      ASSERT_TRUE(agx_hoist_loads(b->shader));
      EXPECT_EQ(fog ? first->link.next : second->link.next,
                fog ? &second->link : &first->link);
      ralloc_free(n.shader);
   }
}
