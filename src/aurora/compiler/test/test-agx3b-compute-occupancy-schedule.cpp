/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx3_matrix_core.h"
}

#include <gtest/gtest.h>

static int
block_peak_halves(agx_context *ctx, agx_block *block)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   int out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      out += size16[v];
   }
   int pressure = 0, peak = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      int delta = 0;
      agx_foreach_ssa_dest(I, d) {
         if (live[I->dest[d].value])
            delta -= agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s) {
         bool dupe = false;
         for (unsigned i = 0; i < s; ++i) {
            if (agx_is_equiv(I->src[i], I->src[s])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !live[I->src[s].value])
            delta += agx_index_size_16(I->src[s]);
      }
      pressure += delta;
      peak = MAX2(peak, pressure);
      agx_foreach_ssa_dest(I, d)
         live[I->dest[d].value] = false;
      agx_foreach_ssa_src(I, s)
         live[I->src[s].value] = true;
   }
   return out + peak;
}

class Agx3bComputeOccupancySchedule : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);

   ~Agx3bComputeOccupancySchedule()
   {
      ralloc_free(mem);
   }

   agx_builder *make_compute_shader(agx_shader_key *key,
                                    enum agx_isa_encoding encoding,
                                    enum agx_chip chip, unsigned wg_x)
   {
      *key = {};
      key->dev.encoding = encoding;
      key->dev.chip = chip;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = wg_x;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->nir->info.workgroup_size_variable = false;
      return b;
   }

   agx_block *build_device_load_loop(agx_builder *b, unsigned held_f32_count,
                                     unsigned num_loads)
   {
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      body->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < held_f32_count; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < num_loads; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_index out = held[0];
      for (unsigned i = 1; i < held.size(); ++i)
         out = agx_fadd(b, out, held[i]);
      agx_unit_test(b, out);

      return body;
   }
};

/* AGX3B compute shaders bound dynamic load-hoist register growth inside their
 * current occupancy step (chained_step_cap) when at least
 * AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain in the step, so memory-bound
 * kernels keep multi-load windows without dropping resident threads per core. */
TEST_F(Agx3bComputeOccupancySchedule, StaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);
   const unsigned threads_before =
      agx_occupancy_for_register_count(before).max_threads;
   EXPECT_EQ(threads_before, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads,
             threads_before);
}

/* When fewer than AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain below the
 * occupancy-step ceiling, clamping load_growth starves the load window down
 * to single serialized loads; keep dynamic hoisting instead. */
TEST_F(Agx3bComputeOccupancySchedule, LowHeadroomKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 40, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_GT(before, 80);
   ASSERT_LE(before, 104);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 2u);
}

/* When the shader has register headroom inside its current occupancy step,
 * AGX3B compute still hoists device loads ahead of consumers while staying
 * within the step ceiling. */
TEST_F(Agx3bComputeOccupancySchedule, HoistsWithinOccupancyStepHeadroom)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 16, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LT(before, 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 4u);
}

/* AGX3C (M5) compute is unaffected by the AGX3B occupancy-step bound and keeps
 * its existing dynamic load-hoist growth. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);
}

/* Straight-line AGX3C compute blocks with device loads keep their occupancy
 * step under allocator-compatible RA demand (m5_cs_ra_cap) rather than
 * dropping resident threads per core across the whole dispatch. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeStraightLineStaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 32; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, entry);
   ASSERT_LE(before, 80);
   ASSERT_EQ(agx_occupancy_for_register_count(before).max_threads, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, entry);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);
}

/* When a sampled AGX3C compute shader is compiled under the tight sampled-cap
 * budget (144 halves), dynamic load hoisting bounds its growth to that active
 * RA cap instead of expanding against the full 240-half file and causing
 * avoidable scratch spills. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeSampledCapBoundsLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
   key.has_scratch = true;
   key.optional_spills = true;
   agx_context *ctx = b->shader;
   ctx->sampled_cap_level = AGX_SAMPLED_CAP_TIGHT;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index c0 = agx_mov_imm(b, 32, 0);
   agx_index c1 = agx_mov_imm(b, 32, 0);
   agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coord, 2);
   col->src[0] = c0;
   col->src[1] = c1;

   agx_index tex_acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index t = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, t, coord, agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, t);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      tex_acc = agx_fadd(b, tex_acc, sp->dest[0]);
   }

   /* Hold 56 f32s (112 halves) across the loop so pre-ILP peak is ~128 halves,
    * right inside the 144-half tight sampled cap. */
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 56; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x40000000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index out = tex_acc;
   for (agx_index h : held)
      out = agx_fadd(b, out, h);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 144);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 144);
}


TEST_F(Agx3bComputeOccupancySchedule, ShmemBoundedCoopLoopWidensLoadHoisting)
{
   /* On AGX3B, a cooperative-matrix compute loop whose shared_size already
    * caps resident workgroups below a lower-occupancy register tier (e.g.
    * 10752 B -> 3 workgroups x 128 threads = 384 threads <= 576 threads at
    * 184 halves) can widen flat device-load hoisting up to that occupancy-free
    * register budget without losing residency. With small shared_size (256 B),
    * the shader stays inside its tighter occupancy step. */
   for (unsigned wide = 0; wide < 2; ++wide) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G16S, 128);
      agx_context *ctx = b->shader;
      ctx->nir->info.cs.has_cooperative_matrix = true;
      ctx->nir->info.shared_size = wide ? 10752 : 256;

      agx_block *body = build_device_load_loop(b, 30, 8);
      /* Add a local_load in the loop body (matching tiled matmul) so
       * device_loads != loads. */
      b->cursor = agx_before_block(body);
      agx_index sm = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, sm, agx_immediate(0), agx_immediate(0),
                        AGX_FORMAT_I32, 1);
      agx_unit_test(b, sm);

      agx_validate(ctx, "before shmem coop ilp");
      const int before = block_peak_halves(ctx, body);
      ASSERT_LE(before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after shmem coop ilp");

      const int after = block_peak_halves(ctx, body);
      unsigned hoisted_before_first_fadd = 0;
      agx_foreach_instr_in_block(body, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            hoisted_before_first_fadd++;
      }

      if (wide) {
         EXPECT_GT(after, 104);
         EXPECT_LE(after, 184);
         EXPECT_GE(hoisted_before_first_fadd, 6u);
      } else {
         EXPECT_LE(after, 104);
         EXPECT_LE(hoisted_before_first_fadd, 4u);
      }
   }

   /* Regression: when shared_size is small (256 B at wg=128 -> does NOT cap
    * occupancy below 1024 threads) and baseline peak is in 89..95 halves,
    * ilp_agx3b_shmem_free_cap() must return 0 rather than 96, so the schedule
    * matches shared_size == 0 identically (agx3b_coop_load_loop stays false
    * and window stays <= 4). */
   {
      int after_peaks[2] = {0, 0};
      unsigned hoisted[2] = {0, 0};
      for (unsigned use_shmem = 0; use_shmem < 2; ++use_shmem) {
         struct agx_shader_key key;
         agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                              AGX_CHIP_G16S, 128);
         agx_context *ctx = b->shader;
         ctx->nir->info.cs.has_cooperative_matrix = true;
         ctx->nir->info.shared_size = use_shmem ? 256 : 0;

         agx_block *body = build_device_load_loop(b, 39, 8);
         b->cursor = agx_before_block(body);
         agx_index sm = agx_temp(ctx, AGX_SIZE_32);
         agx_local_load_to(b, sm, agx_immediate(0), agx_immediate(0),
                           AGX_FORMAT_I32, 1);
         agx_unit_test(b, sm);

         agx_validate(ctx, "before small-shmem cliff ilp");
         const int before = block_peak_halves(ctx, body);
         ASSERT_GE(before, 89);
         ASSERT_LE(before, 95);

         agx_ilp_schedule(ctx);
         agx_validate(ctx, "after small-shmem cliff ilp");

         after_peaks[use_shmem] = block_peak_halves(ctx, body);
         agx_foreach_instr_in_block(body, I) {
            if (I->op == AGX_OPCODE_FADD)
               break;
            if (I->op == AGX_OPCODE_DEVICE_LOAD)
               hoisted[use_shmem]++;
         }
      }
      EXPECT_EQ(after_peaks[1], after_peaks[0]);
      EXPECT_EQ(hoisted[1], hoisted[0]);
      EXPECT_LE(hoisted[1], 4u);
   }
}


TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleReordersIndepLoadsWhenSpilling)
{
   /* A block with many wide independent non-coherent local loads followed by
    * consumers exceeds the register budget when loads stay serialized, forcing
    * spills. Allowing independent load reordering when peak demand exceeds the
    * budget lets agx_pressure_schedule sink loads next to their consumers. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C,
                                        AGX_CHIP_G17S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   const unsigned N = 36;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(b, loads[i], agx_immediate(i * 16), agx_immediate(0),
                        AGX_FORMAT_I32, 0xf);
   }
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, loads[i]);
      acc = agx_iadd(b, acc, sp->dest[0], 0);
      acc = agx_iadd(b, acc, sp->dest[1], 0);
      acc = agx_iadd(b, acc, sp->dest[2], 0);
      acc = agx_iadd(b, acc, sp->dest[3], 0);
   }
   agx_local_store(b, acc, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 1);

   const int before_peak = block_peak_halves(ctx, blk);
   agx_pressure_schedule(ctx);
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_GT(before_peak, 240);
   EXPECT_LT(after_peak, 64);
}

static int64_t
block_excess_halves(agx_context *ctx, agx_block *block, int budget)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   int out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      out += size16[v];
   }
   int pressure = 0;
   int64_t excess = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      int delta = 0;
      agx_foreach_ssa_dest(I, d) {
         if (live[I->dest[d].value])
            delta -= agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s) {
         bool dupe = false;
         for (unsigned i = 0; i < s; ++i) {
            if (agx_is_equiv(I->src[i], I->src[s])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !live[I->src[s].value])
            delta += agx_index_size_16(I->src[s]);
      }
      pressure += delta;
      if (out + pressure > budget)
         excess += (int64_t)(out + pressure - budget);
      agx_foreach_ssa_dest(I, d)
         live[I->dest[d].value] = false;
      agx_foreach_ssa_src(I, s)
         live[I->src[s].value] = true;
   }
   return excess;
}

static std::vector<agx_instr *>
block_instr_order(agx_block *block)
{
   std::vector<agx_instr *> order;
   agx_foreach_instr_in_block(block, I)
      order.push_back(I);
   return order;
}

TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleIndepLoadRetryAppliesToAgx2AndAgx3)
{
   /* Wide independent non-coherent device loads consumed in reverse order
    * cannot be sunk while loads stay serialized in the DAG. Spilling blocks
    * retry with independent load reordering on AGX2 as well as AGX3B/AGX3C. */
   struct target_case {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      mesa_shader_stage stage;
      bool expect_reorder;
   };
   const target_case cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE, true},
   };

   for (const target_case &tc : cases) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, tc.encoding, tc.chip, 64);
      agx_context *ctx = b->shader;
      ctx->stage = tc.stage;
      ctx->nir->info.stage = tc.stage;
      agx_block *blk = agx_start_block(ctx);

      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      const unsigned N = 36;
      agx_index loads[N];
      for (unsigned i = 0; i < N; ++i) {
         loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, loads[i], base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 0xf, 0, false);
      }
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = N; i-- > 0;) {
         agx_instr *sp = agx_split(b, 4, loads[i]);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_iadd(b, acc, sp->dest[c], 0);
      }
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      const auto before_order = block_instr_order(blk);
      const int before_peak = block_peak_halves(ctx, blk);
      ASSERT_GT(before_peak, 256);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after");

      const auto after_order = block_instr_order(blk);
      const int after_peak = block_peak_halves(ctx, blk);

      if (tc.expect_reorder) {
         EXPECT_LT(after_peak, 64);
         EXPECT_NE(after_order, before_order);
      } else {
         EXPECT_EQ(after_peak, before_peak);
         EXPECT_EQ(after_order, before_order);
      }
   }
}

TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleEqualPeakTieBreakAppliesToAgx2AndAgx3)
{
   /* A block with an irreducible live-in peak above the register budget and
    * a separate grouped-def range hits the exact same peak under bottom-up
    * scheduling, but with lower integrated spill-budget excess. Equal-peak
    * tie-breaking applies to spilling AGX2 blocks as well as AGX3B/AGX3C. */
   struct target_case {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      mesa_shader_stage stage;
      bool expect_tiebreak;
   };
   const target_case cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, MESA_SHADER_COMPUTE, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_FRAGMENT, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, MESA_SHADER_COMPUTE, true},
   };

   for (const target_case &tc : cases) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, tc.encoding, tc.chip, 64);
      agx_context *ctx = b->shader;
      ctx->stage = tc.stage;
      ctx->nir->info.stage = tc.stage;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, exit);

      /* Hold 135 32-bit values (270 halves > 256) live across body, plus 10
       * live-in values (20 halves) that pin body's irreducible peak. */
      b->cursor = agx_after_block(entry);
      std::vector<agx_index> held;
      for (unsigned i = 0; i < 135; ++i)
         held.push_back(agx_mov_imm(b, 32, 1000 + i));
      std::vector<agx_index> pin;
      for (unsigned i = 0; i < 10; ++i)
         pin.push_back(agx_mov_imm(b, 32, 2000 + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (agx_index v : pin)
         acc = agx_iadd(b, acc, v, 0);

      /* 6 grouped defs (+12 halves < +20 pin peak) whose sinking keeps peak
       * tied while reducing integrated excess above the spill budget. */
      std::vector<agx_index> grouped;
      for (unsigned i = 0; i < 6; ++i)
         grouped.push_back(agx_mov_imm(b, 32, 3000 + i));
      for (agx_index v : grouped)
         acc = agx_iadd(b, acc, v, 0);

      b->cursor = agx_after_block(exit);
      agx_index out = acc;
      for (agx_index h : held)
         out = agx_iadd(b, out, h, 0);
      agx_unit_test(b, out);

      agx_validate(ctx, "before");
      const auto before_order = block_instr_order(body);
      const int before_peak = block_peak_halves(ctx, body);
      const int64_t before_excess = block_excess_halves(ctx, body, 256);
      ASSERT_GT(before_peak, 256);

      agx_pressure_schedule(ctx);
      agx_validate(ctx, "after");

      const auto after_order = block_instr_order(body);
      const int after_peak = block_peak_halves(ctx, body);
      const int64_t after_excess = block_excess_halves(ctx, body, 256);

      EXPECT_EQ(after_peak, before_peak);
      if (tc.expect_tiebreak) {
         EXPECT_LT(after_excess, before_excess);
         EXPECT_NE(after_order, before_order);
      } else {
         EXPECT_EQ(after_excess, before_excess);
         EXPECT_EQ(after_order, before_order);
      }
   }
}

TEST_F(Agx3bComputeOccupancySchedule, SpillModeDrainsReadyTextureSamplesAndCollects)
{
   /* A spilling block with many texture samples reading shared 64-bit texture
    * and sampler handles plus a grid of coordinate collects: the first sample
    * has delta = -8 + 4(coord) + 4(tex) + 4(sampler) = +4, which exceeds the
    * +2 delta of fadd reductions. In spill mode, agx_pressure_schedule must
    * drain ready multi-word texture samples and eager-schedule collects rather
    * than opening all sample outputs simultaneously. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G16G, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index tex_lo = agx_temp(ctx, AGX_SIZE_32);
   agx_local_load_to(b, tex_lo, agx_immediate(0), agx_immediate(0),
                     AGX_FORMAT_I32, 0x1);
   agx_index tex_hi = agx_temp(ctx, AGX_SIZE_32);
   agx_local_load_to(b, tex_hi, agx_immediate(4), agx_immediate(0),
                     AGX_FORMAT_I32, 0x1);
   agx_index tex_h = agx_temp(ctx, AGX_SIZE_64);
   agx_instr *tc = agx_collect_to(b, tex_h, 2);
   tc->src[0] = tex_lo;
   tc->src[1] = tex_hi;
   agx_index smp_h = agx_mov(b, agx_uniform(20, AGX_SIZE_64));

   /* 4 X and 4 Y scalars forming a 4x4 grid of 16 coordinate collects. */
   agx_index xs[4], ys[4];
   for (unsigned i = 0; i < 4; ++i) {
      xs[i] = agx_fadd(b, agx_uniform(2 * i, AGX_SIZE_32), agx_immediate_f(1.0f));
      ys[i] = agx_fadd(b, agx_uniform(8 + 2 * i, AGX_SIZE_32), agx_immediate_f(2.0f));
   }

   /* 32 independent accumulators so baseline pressure exceeds the 192h budget. */
   const unsigned N = 32;
   agx_index samples[N];
   for (unsigned i = 0; i < N; ++i) {
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = xs[i & 3];
      col->src[1] = ys[(i >> 2) & 3];
      samples[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, samples[i], coord, agx_immediate(0),
                            agx_immediate(0), tex_h, smp_h, agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, samples[i]);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   agx_unit_test(b, acc);

   const int before_peak = block_peak_halves(ctx, blk);
   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after spill-mode pressure schedule");
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_GT(before_peak, 192);
   EXPECT_LT(after_peak, 64);
}

TEST_F(Agx3bComputeOccupancySchedule, OccupancyCliffPressureSchedulePromotesTier)
{
   /* A non-spilling AGX3C compute block whose independent device loads sit
    * above the 104-half (1024-thread) occupancy cliff when kept in program
    * order. Occupancy-cliff pressure scheduling reorders the independent loads
    * so the block strictly crosses into the 1024-thread tier (<= 100 halves
    * with 4-half ILP/RA headroom). */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C,
                                        AGX_CHIP_G17S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index base = agx_uniform(0, AGX_SIZE_64);
   const unsigned N = 15;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, loads[i], base, agx_immediate(i * 16),
                         AGX_FORMAT_I32, 0xf, 0, false);
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, loads[i]);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   agx_unit_test(b, acc);

   const int before_peak = block_peak_halves(ctx, blk);
   ASSERT_GT(before_peak, 104);
   ASSERT_LT(before_peak, 248);

   agx_pressure_schedule(ctx);
   agx_validate(ctx, "after occupancy-cliff pressure schedule");
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_LE(after_peak, 100);
   EXPECT_LT(after_peak, before_peak);
}

TEST_F(Agx3bComputeOccupancySchedule, StraightLineLoadHoistRespectsRaStepClamp)
{
   /* Straight-line AGX3B compute block near the 128-half (832-thread) step
    * with < AGX_ILP_M5_LOAD_HEADROOM (16 halves) left in the step. Without
    * the RA-size occupancy step clamp on AGX3B, dynamic load hoisting grows
    * across the 128-half occupancy cliff into a lower-occupancy tier. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 50; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before straight-line agx3b step clamp");
   const int before = block_peak_halves(ctx, blk);
   ASSERT_LE(before, 124);
   ASSERT_GT(before, 108);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after straight-line agx3b step clamp");

   const int after = block_peak_halves(ctx, blk);
   EXPECT_LE(after, 124);
}

TEST_F(Agx3bComputeOccupancySchedule, SpillingComputeSkipsZeroGrowthLoadHoist)
{
   /* When an AGX3B compute shader already exceeds its dynamic register budget
    * (ilp_dynamic_growth() == 0), agx_ilp_schedule() must not run a
    * zero-growth load-hoisting pass that perturbs pressure-scheduled blocks
    * and widens live ranges into extra spills. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                        AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *blk = agx_test_block(ctx);
   agx_block_add_successor(entry, blk);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 96; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   std::vector<agx_index> blk_live_in;
   for (unsigned i = 0; i < 20; ++i)
      blk_live_in.push_back(agx_mov_imm(b, 32, i + 1));

   b->cursor = agx_after_block(blk);
   /* Establish a local peak from live-ins at the top of blk, then compute a
    * dependent index so the subsequent load chain sits in a lower-pressure
    * tail where a zero-growth ilp_schedule_block() pass still hoists loads. */
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : blk_live_in)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   agx_validate(ctx, "before spilling agx3b ilp");
   ASSERT_GT(block_peak_halves(ctx, entry), 192);

   std::vector<agx_instr *> before_order;
   agx_foreach_instr_in_block(blk, I)
      before_order.push_back(I);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after spilling agx3b ilp");

   std::vector<agx_instr *> after_order;
   agx_foreach_instr_in_block(blk, I)
      after_order.push_back(I);
   EXPECT_EQ(after_order, before_order);
}

static void
build_near_tier_loop_compute(nir_builder *b, unsigned nr_live, bool with_tex)
{
   b->shader->info.workgroup_size[0] = 32;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *base_addr = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(b, 1, 32, 4);
   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);

   /* Keep nr_live non-rematable loads live through the loop plus 6 distinct
    * non-minifloat 32-bit constants (hoisted across the loop by NIR/LICM) so
    * the initial compile lands in 105..120 halves (960/896T), while remat_cap
    * rematerializes the constants to reach <= 104 halves (1024T) with 0 spills
    * and identical scoreboard drains/carriers. */
   std::vector<nir_def *> live;
   live.reserve(nr_live);
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *off = nir_imul_imm(b, nir_iadd_imm(b, tid, i * 17), 4);
      nir_def *ld =
         nir_load_global(b, 1, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   nir_def *consts[6];
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      consts[k] = nir_imm_int(b, 0x3f800123u + k * 0x101u);

   nir_variable *acc_var =
      nir_local_variable_create(b->impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(b, 0.0f);
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      init_acc = nir_ffma(b, init_acc, consts[k], live[k]);
   nir_store_var(b, acc_var, init_acc, 1);
   nir_store_var(b, iter_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iter_var);
      nir_push_if(b, nir_uge(b, i, count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *acc = nir_load_var(b, acc_var);
      if (with_tex) {
         nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                           nir_vec2(b, tid, i));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(b, &tex->instr);
         nir_def *s0 = nir_fadd(b, nir_channel(b, &tex->def, 0),
                                nir_channel(b, &tex->def, 1));
         nir_def *s1 = nir_fadd(b, nir_channel(b, &tex->def, 2),
                                nir_channel(b, &tex->def, 3));
         acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      } else {
         nir_def *off = nir_imul_imm(b, nir_iadd(b, tid, i), 16);
         nir_def *vec =
            nir_load_global(b, 4, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
         nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
         nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
         nir_def *s0 = nir_fadd(b, nir_channel(b, vec, 0), nir_channel(b, vec, 1));
         nir_def *s1 = nir_fadd(b, nir_channel(b, vec, 2), nir_channel(b, vec, 3));
         acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      }
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(b, acc, consts[k % ARRAY_SIZE(consts)], live[k]);
      nir_store_var(b, acc_var, acc, 1);
      nir_store_var(b, iter_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *res = nir_load_var(b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(b, res, consts[k % ARRAY_SIZE(consts)], live[k]);

   nir_def *dst =
      nir_iadd(b, base_addr, nir_u2u64(b, nir_imul_imm(b, tid, 4)));
   nir_intrinsic_instr *st = nir_store_global(b, res, dst);
   nir_intrinsic_set_align(st, 4, 0);
}

TEST_F(Agx3bComputeOccupancySchedule, TextureComputeLiftsOccupancyTierOnAgx3b)
{
   /* Non-spilling AGX3B compute shaders that land within 16 halves of the next
    * occupancy tier retry under remat_cap to reach that tier with zero scratch
    * (and zero extra memory loads for buffer-only kernels). */
   auto compile = [](unsigned nr_live, bool with_tex,
                     struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_tier_lift");
      build_near_tier_loop_compute(&b, nr_live, with_tex);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   struct agx_shader_info tex_info = {};
   ASSERT_TRUE(compile(41, true, &tex_info));
   EXPECT_GT(tex_info.stats.texture_operations, 0u);
   EXPECT_EQ(tex_info.stats.spills, 0u);
   EXPECT_EQ(tex_info.stats.fills, 0u);
   EXPECT_EQ(tex_info.scratch_size, 0u);
   EXPECT_LE(tex_info.nr_gprs, 112u);

   struct agx_shader_info buf_info = {};
   ASSERT_TRUE(compile(41, false, &buf_info));
   EXPECT_EQ(buf_info.stats.texture_operations, 0u);
   EXPECT_EQ(buf_info.stats.spills, 0u);
   EXPECT_EQ(buf_info.stats.fills, 0u);
   EXPECT_EQ(buf_info.scratch_size, 0u);
   EXPECT_LE(buf_info.nr_gprs, 112u);
}

TEST_F(Agx3bComputeOccupancySchedule, FragmentLiftsOccupancyTierOnAgx3b)
{
   /* A non-spilling fragment shader on AGX3B that lands within 16 halves of
    * the next occupancy tier retries under remat_cap to reach that tier with
    * zero scratch. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_fs_tier_lift");
   nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);

   std::vector<nir_def *> live;
   for (unsigned i = 0; i < 38; ++i) {
      nir_def *ld = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, base_addr, 64 * i));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   nir_def *consts[10];
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      consts[k] = nir_imm_int(&b, 0x3f800123u + k * 0x101u);

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
      init_acc = nir_ffma(&b, init_acc, consts[k], live[k]);
   nir_store_var(&b, acc_var, init_acc, 1);
   nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter_var);
      nir_push_if(&b, nir_uge(&b, i, count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *off = nir_imul_imm(&b, i, 16);
      nir_def *vec =
         nir_load_global(&b, 4, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      nir_def *s0 = nir_fadd(&b, nir_channel(&b, vec, 0), nir_channel(&b, vec, 1));
      nir_def *s1 = nir_fadd(&b, nir_channel(&b, vec, 2), nir_channel(&b, vec, 3));
      acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(&b, acc, consts[k % ARRAY_SIZE(consts)], live[k]);
      nir_store_var(&b, acc_var, acc, 1);
      nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(&b, res, consts[k % ARRAY_SIZE(consts)], live[k]);

   nir_def *v = nir_f2f16(&b, res);
   agx_test_store_local_pixel_agx(
      &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
      nir_undef(&b, 2, 16), 0, 0xf, PIPE_FORMAT_R16_FLOAT);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

   agx_preprocess_nir(b.shader);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.fs.nr_samples = 1;
   BITSET_SET(key.g17p_tile_partitions, 0);

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 104u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(Agx3bComputeOccupancySchedule, TextureComputeLifts24HalfStepTo160OnAgx3b)
{
   /* The 184-half (576-thread) to 160-half (640-thread) occupancy step spans
    * 24 halves. A non-spilling texture-sampling compute shader landing in
    * 177..184 halves must still retry under remat_cap = 160 and reach <= 160
    * halves with zero scratch. */
   auto compile = [](bool with_tex, struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_tier_lift_184_160");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      std::vector<nir_def *> live;
      for (unsigned i = 0; i < 62; ++i) {
         nir_def *off = nir_imul_imm(&b, nir_iadd_imm(&b, tid, i * 17), 4);
         nir_def *ld = nir_load_global(
            &b, 1, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
         nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
         live.push_back(ld);
      }

      nir_def *consts[18];
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         consts[k] = nir_imm_int(&b, 0x3f800123u + k * 0x101u);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *iter_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_def *init_acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         init_acc = nir_ffma(&b, init_acc, consts[k], live[k]);
      nir_store_var(&b, acc_var, init_acc, 1);
      nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iter_var);
         nir_push_if(&b, nir_uge(&b, i, count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *acc = nir_load_var(&b, acc_var);
         if (with_tex) {
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
            tex->op = nir_texop_txf;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                              nir_vec2(&b, tid, i));
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            nir_def *s0 = nir_fadd(&b, nir_channel(&b, &tex->def, 0),
                                   nir_channel(&b, &tex->def, 1));
            nir_def *s1 = nir_fadd(&b, nir_channel(&b, &tex->def, 2),
                                   nir_channel(&b, &tex->def, 3));
            acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
         } else {
            nir_def *off = nir_imul_imm(&b, nir_iadd(&b, tid, i), 16);
            nir_def *vec = nir_load_global(
               &b, 4, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
            nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
            nir_intrinsic_set_access(nir_def_as_intrinsic(vec),
                                       ACCESS_NON_WRITEABLE);
            nir_def *s0 = nir_fadd(&b, nir_channel(&b, vec, 0),
                                   nir_channel(&b, vec, 1));
            nir_def *s1 = nir_fadd(&b, nir_channel(&b, vec, 2),
                                   nir_channel(&b, vec, 3));
            acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
         }
         for (unsigned k = 0; k < live.size(); ++k) {
            if (k < ARRAY_SIZE(consts))
               acc = nir_ffma(&b, acc, consts[k], live[k]);
            else
               acc = nir_fadd(&b, acc, live[k]);
         }
         for (unsigned pass = 0; pass < 10; ++pass) {
            for (unsigned k = 0; k < live.size(); ++k)
               acc = nir_ffma(&b, acc, live[k], live[(k + pass + 1) % live.size()]);
         }
         nir_store_var(&b, acc_var, acc, 1);
         nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *res = nir_load_var(&b, acc_var);
      for (unsigned k = 0; k < live.size(); ++k) {
         if (k < ARRAY_SIZE(consts))
            res = nir_ffma(&b, res, consts[k], live[k]);
         else
            res = nir_fadd(&b, res, live[k]);
      }

      nir_def *dst =
         nir_iadd(&b, base_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 4)));
      nir_intrinsic_instr *st = nir_store_global(&b, res, dst);
      nir_intrinsic_set_align(st, 4, 0);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   struct agx_shader_info tex_info = {};
   ASSERT_TRUE(compile(true, &tex_info));
   EXPECT_GT(tex_info.stats.texture_operations, 0u);
   EXPECT_EQ(tex_info.stats.spills, 0u);
   EXPECT_EQ(tex_info.stats.fills, 0u);
   EXPECT_EQ(tex_info.scratch_size, 0u);
   EXPECT_LE(tex_info.nr_gprs, 160u);

   struct agx_shader_info buf_info = {};
   ASSERT_TRUE(compile(false, &buf_info));
   EXPECT_EQ(buf_info.stats.texture_operations, 0u);
   EXPECT_GT(buf_info.nr_gprs, 176u);
}

TEST_F(Agx3bComputeOccupancySchedule, M5NonMatmadLoopKeepsZeroGrowthLoadIlp)
{
   /* When a full-budget AGX3C (M5) compute shader exceeds budget - slack
    * (ilp_dynamic_growth() == 0), a non-MATMAD compute loop block (such as a
    * Q4_K dequant loop before its barrier) still runs zero-growth load/ALU
    * interleaving so independent loads hoist ahead of earlier consumers
    * without raising raw or modeled RA register pressure. */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 126; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 20; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, entry_acc);

   agx_validate(ctx, "before m5 non-matmad loop ilp");
   ASSERT_GT(block_peak_halves(ctx, entry), 240);
   const int loop_peak_before = block_peak_halves(ctx, loop);

   auto loads_before_first_fadd = [](agx_block *blk) {
      unsigned count = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            count++;
      }
      return count;
   };
   ASSERT_EQ(loads_before_first_fadd(loop), 1u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 non-matmad loop ilp");

   EXPECT_GE(loads_before_first_fadd(loop), 2u);
   EXPECT_LE(block_peak_halves(ctx, loop), loop_peak_before);
}

TEST_F(Agx3bComputeOccupancySchedule, M5MatmadLoopSkipsZeroGrowthLoadHoist)
{
   /* Unlike pure dequant loops, an M5 compute loop containing NAX MATMAD
    * instructions (both 16x16 and 8x8 forms) is already hand-pipelined with
    * its operand loads; skipping zero-growth load hoisting when
    * ilp_dynamic_growth() == 0 preserves its schedule and avoids stalling the
    * matrix unit. */
   for (bool use_matmad16 : {true, false}) {
      struct agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
      agx_context *ctx = b->shader;
      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> peak_vals;
      for (unsigned i = 0; i < 126; ++i)
         peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
      agx_index entry_acc = agx_mov_imm(b, 32, 0);
      for (agx_index v : peak_vals)
         entry_acc = agx_fadd(b, entry_acc, v);
      agx_unit_test(b, entry_acc);

      b->cursor = agx_after_block(loop);
      std::vector<agx_index> local_peak;
      for (unsigned i = 0; i < 20; ++i)
         local_peak.push_back(agx_mov_imm(b, 32, i + 1));
      agx_index idx = agx_mov_imm(b, 32, 0);
      for (agx_index v : local_peak)
         idx = agx_iadd(b, idx, v, 0);

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }

      const unsigned bf16_type =
         AGX3_MATRIX_INPUT_BF16 | (AGX3_MATRIX_INPUT_BF16 << 4) |
         AGX3_MATRIX_ZERO_ACCUM;
      const unsigned in_ch = use_matmad16 ? 8u : 2u;
      const unsigned out_ch = use_matmad16 ? 8u : 2u;
      std::vector<agx_index> a_elems, b_elems;
      for (unsigned c = 0; c < in_ch; ++c)
         a_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_a = agx_vec_temp(ctx, AGX_SIZE_16, in_ch);
      agx_instr *col_a = agx_collect_to(b, mat_a, in_ch);
      for (unsigned c = 0; c < in_ch; ++c)
         col_a->src[c] = a_elems[c];
      for (unsigned c = 0; c < in_ch; ++c)
         b_elems.push_back(agx_mov_imm(b, 16, 0x3f80u + c));
      agx_index mat_b = agx_vec_temp(ctx, AGX_SIZE_16, in_ch);
      agx_instr *col_b = agx_collect_to(b, mat_b, in_ch);
      for (unsigned c = 0; c < in_ch; ++c)
         col_b->src[c] = b_elems[c];

      agx_index mm_dst = agx_vec_temp(ctx, AGX_SIZE_32, out_ch);
      if (use_matmad16) {
         agx_matmad16_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
      } else {
         agx_matmad8_agx3_to(b, mm_dst, mat_a, mat_b, agx_null(), bf16_type);
      }
      agx_instr *mm_sp = agx_split(b, out_ch, mm_dst);
      for (unsigned c = 0; c < out_ch; ++c)
         mm_sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, mm_sp->dest[0]);
      agx_unit_test(b, acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, entry_acc);

      agx_validate(ctx, "before m5 matmad loop ilp");
      ASSERT_GT(block_peak_halves(ctx, entry), 240);

      std::vector<agx_instr *> before_order;
      agx_foreach_instr_in_block(loop, I)
         before_order.push_back(I);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after m5 matmad loop ilp");

      std::vector<agx_instr *> after_order;
      agx_foreach_instr_in_block(loop, I)
         after_order.push_back(I);
      EXPECT_EQ(after_order, before_order)
         << (use_matmad16 ? "MATMAD16_AGX3" : "MATMAD8_AGX3");
   }
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5NonMatmadLoopSkipsZeroGrowthIlpOnRaBudgetCut)
{
   /* When RA explicitly cuts the register file on a retry (ctx->ra_budget_cut),
    * agx_ilp_effective_register_budget() bypasses the sampled cap and returns
    * the physical budget; the full-budget M5 loop exception must stay disabled
    * so the retry keeps its pressure schedule. */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   ctx->ra_budget_cut = true;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> peak_vals;
   for (unsigned i = 0; i < 126; ++i)
      peak_vals.push_back(agx_mov_imm(b, 32, 0x40000000u + i));
   agx_index entry_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : peak_vals)
      entry_acc = agx_fadd(b, entry_acc, v);
   agx_unit_test(b, entry_acc);

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 20; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, entry_acc);

   agx_validate(ctx, "before m5 ra_budget_cut loop");
   ASSERT_GT(block_peak_halves(ctx, entry), 240);

   std::vector<agx_instr *> before_order;
   agx_foreach_instr_in_block(loop, I)
      before_order.push_back(I);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 ra_budget_cut loop");

   std::vector<agx_instr *> after_order;
   agx_foreach_instr_in_block(loop, I)
      after_order.push_back(I);
   EXPECT_EQ(after_order, before_order);
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5NonMatmadLoopZeroGrowthPreservesRaDemand)
{
   /* Zero growth in raw SSA liveness must not accept a schedule that increases
    * power-of-two-rounded allocator demand across the register budget (for
    * example, hoisting vec3 loads whose 6-half SSA vectors occupy 8-half RA
    * slots over a high live-through baseline). */
   struct agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *loop = agx_test_block(ctx);
   loop->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, loop);
   agx_block_add_successor(loop, loop);
   agx_block_add_successor(loop, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> live_through;
   for (unsigned i = 0; i < 104; ++i)
      live_through.push_back(agx_mov_imm(b, 32, 0x40000000u + i));

   b->cursor = agx_after_block(loop);
   std::vector<agx_index> local_peak;
   for (unsigned i = 0; i < 15; ++i)
      local_peak.push_back(agx_mov_imm(b, 32, i + 1));
   agx_index idx = agx_mov_imm(b, 32, 0);
   for (agx_index v : local_peak)
      idx = agx_iadd(b, idx, v, 0);

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index off = agx_iadd(b, idx, agx_immediate(i * 4), 0);
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 3);
      agx_device_load_to(b, v, base, off, AGX_FORMAT_I32, 0x7, 0, false);
      agx_instr *sp = agx_split(b, 3, v);
      for (unsigned c = 0; c < 3; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 3; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index exit_acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : live_through)
      exit_acc = agx_fadd(b, exit_acc, v);
   agx_unit_test(b, exit_acc);

   agx_validate(ctx, "before m5 vec3 near-budget loop");

   auto block_ra_peak = [](agx_context *c, agx_block *blk) {
      agx_compute_liveness(c);
      std::vector<uint8_t> ra_sz(MAX2(c->alloc, 1u), 0);
      agx_foreach_instr_global(c, I) {
         agx_foreach_ssa_dest(I, d)
            ra_sz[I->dest[d].value] = util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
      std::vector<bool> live(MAX2(c->alloc, 1u), false);
      int out = 0;
      U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, v) {
         live[v] = true;
         out += ra_sz[v];
      }
      int pressure = 0, peak = 0;
      agx_foreach_instr_in_block_rev(blk, I) {
         int delta = 0;
         agx_foreach_ssa_dest(I, d) {
            if (live[I->dest[d].value])
               delta -= ra_sz[I->dest[d].value];
         }
         agx_foreach_ssa_src(I, s) {
            bool dupe = false;
            for (unsigned i = 0; i < s; ++i) {
               if (agx_is_equiv(I->src[i], I->src[s])) {
                  dupe = true;
                  break;
               }
            }
            if (!dupe && !live[I->src[s].value])
               delta += ra_sz[I->src[s].value];
         }
         pressure += delta;
         peak = MAX2(peak, pressure);
         agx_foreach_ssa_dest(I, d)
            live[I->dest[d].value] = false;
         agx_foreach_ssa_src(I, s)
            live[I->src[s].value] = true;
      }
      return out + peak;
   };

   const int raw_before = block_peak_halves(ctx, loop);
   const int ra_before = block_ra_peak(ctx, loop);
   ASSERT_GT(raw_before, 240);
   ASSERT_LE(ra_before, 248);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after m5 vec3 near-budget loop");

   EXPECT_LE(block_peak_halves(ctx, loop), raw_before);
   EXPECT_LE(block_ra_peak(ctx, loop), ra_before);
}

TEST_F(Agx3bComputeOccupancySchedule,
       M5SampledCapSpillingComputeBatchesSubPeakChainedTextures)
{
   /* When a hot loop pushes an M5 sampled-compute shader past its tight
    * sampled register cap (144 halves -> spilling in RA, dyn_growth == 0),
    * a low-pressure non-loop pre-loop block with bindless
    * device_load -> texture_load chains must still batch its texture fetches
    * strictly below load_budget - margin without increasing spills or GPRs. */
   auto build_case = [&](struct agx_shader_key *key, agx_block **entry_out,
                         agx_block **loop_out) -> agx_context * {
      agx_builder *b =
         make_compute_shader(key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
      agx_context *ctx = b->shader;
      key->has_scratch = true;
      key->optional_spills = true;
      ctx->nir->info.workgroup_size[0] = 8;
      ctx->nir->info.workgroup_size[1] = 8;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->nir->info.textures_used[0] = 0x3fu;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, latch);
      agx_block_add_successor(loop, exit);
      agx_block_add_successor(latch, loop);

      /* Pre-loop low-pressure block: 6 serialized bindless
       * device_load -> texture_load -> split -> fadd pairs. */
      b->cursor = agx_after_block(entry);
      agx_index desc_base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index cx = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_index gbuf_acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index desc = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(b, desc, desc_base, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 0x1, 0, 0);
         agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_texture_load_to(b, texel, coords, agx_immediate(0),
                             agx_immediate(0), desc, agx_zero(), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_instr *sp = agx_split(b, 4, texel);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
         agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
         gbuf_acc = agx_fadd(b, gbuf_acc, agx_fadd(b, t0, t1));
      }

      /* High-pressure loop body exceeding the 144-half sampled cap so
       * program_peak > 136 (dyn_growth == 0) and RA spills under tight cap. */
      b->cursor = agx_after_block(loop);
      std::vector<agx_index> vals;
      for (unsigned i = 0; i < 74; ++i)
         vals.push_back(agx_fadd(b, gbuf_acc, agx_mov_imm(b, 32, 0x3f800000u + i)));
      agx_index loop_acc = gbuf_acc;
      for (agx_index v : vals)
         loop_acc = agx_fadd(b, loop_acc, v);
      agx_unit_test(b, loop_acc);

      b->cursor = agx_after_block(exit);
      agx_unit_test(b, loop_acc);

      *entry_out = entry;
      *loop_out = loop;
      return ctx;
   };

   auto tex_before_first_fadd = [](agx_block *blk) {
      unsigned count = 0;
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_TEXTURE_LOAD)
            count++;
      }
      return count;
   };

   for (auto mode : {agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT,
                     agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST}) {
      struct agx_shader_key base_key, sched_key;
      agx_block *base_entry = NULL, *base_loop = NULL;
      agx_block *sched_entry = NULL, *sched_loop = NULL;
      agx_context *base_ctx = build_case(&base_key, &base_entry, &base_loop);
      agx_context *sched_ctx = build_case(&sched_key, &sched_entry, &sched_loop);
      base_ctx->sample_sched_mode = mode;
      sched_ctx->sample_sched_mode = mode;

      unsigned lvl = AGX_SAMPLED_CAP_TIGHT;
      ASSERT_EQ(agx_sampled_compute_cap_for_ctx(sched_ctx, &lvl), 144u);
      ASSERT_GT(block_peak_halves(sched_ctx, sched_loop), 144);
      ASSERT_LT(block_peak_halves(sched_ctx, sched_entry), 80);
      ASSERT_EQ(tex_before_first_fadd(sched_entry), 1u);

      const auto loop_before = block_instr_order(sched_loop);
      agx_ilp_schedule(sched_ctx);
      agx_validate(sched_ctx, "after m5 sampled-cap subpeak chained schedule");
      EXPECT_GE(tex_before_first_fadd(sched_entry), 4u);
      EXPECT_LE(block_peak_halves(sched_ctx, sched_entry), 136);
      if (mode == agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST)
         EXPECT_EQ(block_instr_order(sched_loop), loop_before);

      agx_ra(base_ctx);
      agx_ra(sched_ctx);
      EXPECT_FALSE(base_ctx->ra_failed);
      EXPECT_FALSE(sched_ctx->ra_failed);
      EXPECT_LE(sched_ctx->out->stats.spills, base_ctx->out->stats.spills);
      EXPECT_LE(sched_ctx->max_reg, base_ctx->max_reg);
   }
}

/* Non-loop AGX3B compute blocks with 2-3 independent device loads overlap
 * fetches strictly inside the shader's current occupancy step (agx3_cs_step_ra_cap),
 * while near-file-limit shaders (~186+ halves) stay in pressure order. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeNonLoopSubpeakSmallLoads)
{
   auto run_case = [&](unsigned extra_held_32, int *peak_out) -> unsigned {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < extra_held_32; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 3; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(i * 8),
                                            AGX_FORMAT_I32, 0x3, 0, false);
         ld->memory_can_reorder = true;
         agx_instr *sp = agx_split(b, 2, v);
         sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp->dest[0]);
         acc = agx_fadd(b, acc, sp->dest[1]);
      }
      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after");
      *peak_out = block_peak_halves(ctx, entry);

      unsigned loads_before_fadd = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_fadd++;
      }
      return loads_before_fadd;
   };

   /* Positive control: 3 non-loop loads overlap inside the 104-half tier. */
   int peak_lo = 0;
   EXPECT_GE(run_case(16, &peak_lo), 2u);
   EXPECT_LE(peak_lo, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(peak_lo).max_threads, 1024u);

   /* Negative control: near AGX3B's 192-half file ceiling refuses growth. */
   int peak_hi = 0;
   EXPECT_EQ(run_case(92, &peak_hi), 1u);
}

/* AGX3B compute blocks with 2-3 texture fetches (0 device loads) overlap
 * textures inside agx3_cs_step_ra_cap without crossing an occupancy step. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeSmallSampleCountOverlaps)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   std::vector<agx_index> held;
   for (unsigned i = 0; i < 16; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 3; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(), AGX_DIM_2D,
                          AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, entry);
   ASSERT_LE(before, 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   unsigned tex_before_fadd = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_LOAD)
         tex_before_fadd++;
   }
   EXPECT_GE(tex_before_fadd, 2u);
   const int after = block_peak_halves(ctx, entry);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);
}

/* When a high-pressure AGX3B compute loop forces dyn_growth == 0, a sub-peak
 * multi-sample block still overlaps textures via the bounded {6, 4, 3, 2}
 * sample fallback ladder strictly inside agx3_cs_step_ra_cap. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bComputeSampleFallbackLadderSubPeak)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, 64);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *hot = agx_test_block(ctx);
   hot->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, hot);
   agx_block_add_successor(hot, hot);
   agx_block_add_successor(hot, exit);

   /* Pre-loop sub-peak block with 6 texture loads (each vec4 = 8 halves). */
   b->cursor = agx_after_block(entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index texel = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(), AGX_DIM_2D,
                          AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
      acc = agx_fadd(b, acc, sp->dest[1]);
      acc = agx_fadd(b, acc, sp->dest[2]);
      acc = agx_fadd(b, acc, sp->dest[3]);
   }

   /* High-pressure loop pushing program_peak > 176 (so dyn_growth == 0 against
    * AGX3B's 192-half file), while entry stays well below agx3_cs_step_ra_cap
    * (184 halves). */
   b->cursor = agx_after_block(hot);
   std::vector<agx_index> vals;
   for (unsigned i = 0; i < 88; ++i)
      vals.push_back(agx_fadd(b, acc, agx_mov_imm(b, 32, 0x3f800000u + i)));
   agx_index loop_acc = acc;
   for (agx_index v : vals)
      loop_acc = agx_fadd(b, loop_acc, v);
   agx_unit_test(b, loop_acc);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, loop_acc);

   agx_validate(ctx, "before");
   ASSERT_GT(block_peak_halves(ctx, hot), 176);
   ASSERT_LT(block_peak_halves(ctx, entry), 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   unsigned tex_before_fadd = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_TEXTURE_LOAD)
         tex_before_fadd++;
   }
   EXPECT_GE(tex_before_fadd, 2u);
   EXPECT_LE(block_peak_halves(ctx, entry), 184);
}

/* Straight-line AGX3B vertex blocks with >= 8 independent device loads overlap
 * fetches strictly inside the shader's current occupancy step (never crossing
 * a tier or AGX_ILP_AGX3B_MAX_HALVES = 184). */
TEST_F(Agx3bComputeOccupancySchedule, Agx3bFlatVertexOverlapsWithinOccupancyStep)
{
   auto run_vertex = [&](unsigned extra_held_32, int *peak_out) -> unsigned {
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_VERTEX;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_VERTEX;

      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> held;
      for (unsigned i = 0; i < extra_held_32; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 8; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(i * 8),
                                            AGX_FORMAT_I32, 0x3, 0, false);
         ld->memory_can_reorder = true;
         agx_instr *sp = agx_split(b, 2, v);
         sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
         sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp->dest[0]);
         acc = agx_fadd(b, acc, sp->dest[1]);
      }
      for (agx_index h : held)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);

      agx_validate(ctx, "before");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after");
      *peak_out = block_peak_halves(ctx, entry);

      unsigned loads_before_fadd = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_FADD)
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            loads_before_fadd++;
      }
      return loads_before_fadd;
   };

   /* Positive control: straight-line vertex with 8 loads batches inside 104h. */
   int peak_lo = 0;
   EXPECT_GE(run_vertex(24, &peak_lo), 2u);
   EXPECT_LE(peak_lo, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(peak_lo).max_threads, 1024u);

   /* Negative control: near AGX3B's 184/192-half ceiling refuses batching. */
   int peak_hi = 0;
   EXPECT_EQ(run_vertex(90, &peak_hi), 1u);
}

/* AGX3B occupancy lifting steps beyond 2 tiers while each trial remains clean,
 * and allows bounded scoreboard wait-carrier slack (1 per 512 native
 * instructions, clamped to [2, 32]) only when spills, scratch, loop drains and
 * control-flow drains do not regress. */
TEST_F(Agx3bComputeOccupancySchedule, MultiStepOccupancyAndCarrierSlackGate)
{
   EXPECT_EQ(agx_occupancy_lift_max_steps(true), 6u);
   EXPECT_EQ(agx_occupancy_lift_max_steps(false), 2u);

   struct agx_shader_info base = {};
   struct agx_shader_info cand = {};
   base.stats.native = 256;
   base.stats.cf_drains = 1;
   cand.stats.cf_drains = 1;

   /* Minimum floor of 2 carriers on small clean lifts. */
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             2u);

   /* Proportional scaling (1 carrier per 512 native instructions). */
   base.stats.native = 4096;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             8u);

   /* Hard cap at 32 carriers on very large shaders. */
   base.stats.native = 30000;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                576, 704),
             32u);

   /* Reject non-AGX3B, target == 0, spilling base, or non-increasing threads. */
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(false, 144, false, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 0, false, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, true, &base, &cand,
                                                576, 704),
             0u);
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &cand,
                                                704, 704),
             0u);

   /* Reject candidate spills, scratch, loop drains, or extra cf_drains. */
   struct agx_shader_info bad = cand;
   bad.stats.spills = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.fills = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.scratch_size = 16;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.loop_cf_drains = 1;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);

   bad = cand;
   bad.stats.cf_drains = 2;
   EXPECT_EQ(agx3b_occupancy_lift_carrier_slack(true, 144, false, &base, &bad,
                                                576, 704),
             0u);
}

TEST_F(Agx3bComputeOccupancySchedule, Agx2SpillingBlockRetriesLoadReordering)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   ctx->stage = MESA_SHADER_COMPUTE;

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G15S;
   key.has_scratch = true;
   ctx->key = &key;

   agx_block *blk = list_first_entry(&ctx->blocks, agx_block, link);
   agx_index base = agx_mov_imm(b, 64, 0x10000);
   agx_index out_base = agx_mov_imm(b, 64, 0x20000);

   /* 36 independent vec4 device loads = 36 * 8 = 288 halves (> AGX_NUM_REGS).
    * Without load reordering they all stay live together before the consumer
    * chain; with AGX2 spill-budget recovery, agx_pressure_schedule() reorders
    * independent loads next to their consumers so peak pressure drops well
    * below AGX_NUM_REGS. */
   constexpr unsigned N = 36;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      agx_index dst = agx_temp(ctx, AGX_SIZE_32);
      dst.channels_m1 = 3;
      agx_device_load_to(b, dst, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                         BITFIELD_MASK(4), 0, 0);
      loads[i] = dst;
   }

   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_index ch[4] = {
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
         agx_temp(ctx, AGX_SIZE_32),
      };
      agx_instr *sp = agx_split(b, 4, loads[i]);
      for (unsigned k = 0; k < 4; ++k)
         sp->dest[k] = ch[k];
      acc = agx_fadd(b, acc, ch[0]);
      acc = agx_fadd(b, acc, ch[1]);
      acc = agx_fadd(b, acc, ch[2]);
      acc = agx_fadd(b, acc, ch[3]);
   }
   agx_device_store(b, acc, out_base, agx_immediate(0), AGX_FORMAT_I32,
                    BITFIELD_MASK(1), 0, 0);
   agx_stop(b);

   agx_pressure_schedule(ctx);

   /* Verify that loads were interleaved with their consumers rather than all
    * 36 loads remaining hoisted at the top of the block. */
   unsigned max_consecutive_loads = 0;
   unsigned cur_loads = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         cur_loads++;
         if (cur_loads > max_consecutive_loads)
            max_consecutive_loads = cur_loads;
      } else if (I->op == AGX_OPCODE_FADD) {
         cur_loads = 0;
      }
   }
   EXPECT_LT(max_consecutive_loads, N / 2);

   ralloc_free(memctx);
}

/* On AGX3B compute, a low-headroom block near the 1024-thread ceiling (~102
 * halves) with pure threadgroup local_loads (device_loads == 0 && samples == 0)
 * must stay inside the 104-half occupancy step instead of hoisting multiple
 * vec4 local_loads past 128 halves (768 threads). A matching block with
 * device_loads > 0 retains the existing low-headroom multi-load hoisting. */
TEST_F(Agx3bComputeOccupancySchedule, PureLocalLoadBlockStaysInOccupancyStep)
{
   for (unsigned use_device = 0; use_device < 2; ++use_device) {
      struct agx_shader_key key;
      agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B,
                                           AGX_CHIP_G17P, 64);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *body = agx_test_block(ctx);
      body->loop_header = true;
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      /* Hold live 32-bit values across the loop so baseline peak is ~102 halves
       * (inside the 104-half 1024-thread tier with tight step headroom). */
      const unsigned nr_held = use_device ? 44 : 46;
      std::vector<agx_index> held;
      for (unsigned i = 0; i < nr_held; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         if (use_device) {
            agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                               0xf, 0, false);
         } else {
            agx_local_load_to(b, v, agx_immediate(i * 16), agx_immediate(0),
                              AGX_FORMAT_I32, 0xf);
         }
         agx_instr *sp = agx_split(b, 4, v);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         for (unsigned c = 0; c < 4; ++c)
            acc = agx_fadd(b, acc, sp->dest[c]);
      }
      agx_unit_test(b, acc);
      agx_jmp_exec_any(b, body);

      b->cursor = agx_after_block(exit);
      agx_index out = acc;
      for (unsigned i = 0; i < nr_held; ++i)
         out = agx_fadd(b, out, held[i]);
      agx_unit_test(b, out);
      agx_stop(b);

      agx_validate(ctx, "before agx3b local_load step clamp");
      const int before = block_peak_halves(ctx, body);
      ASSERT_GE(before, 98);
      ASSERT_LE(before, 104);

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after agx3b local_load step clamp");

      const int after = block_peak_halves(ctx, body);
      if (!use_device) {
         EXPECT_LE(after, 104);
      } else {
         EXPECT_GT(after, 104);
      }
   }
}

/* A single tap plus a buffer read misses both multi-read thresholds.
 * Keep them in flight together and fill their latency with independent ALU.
 */
TEST_F(Agx3bComputeOccupancySchedule, FogOverlapsSingleTapAndBufferRead)
{
   static const uint8_t module[32] = {
      0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
      0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
      0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
      0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
   };
   for (bool fog : {false, true}) {
      agx_shader_key key;
      agx_builder *b =
         make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
      agx_context *ctx = b->shader;
      if (fog)
         memcpy(ctx->nir->info.source_blake3, module, sizeof(module));
      agx_block *block = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index x = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(3, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = x;
      col->src[1] = y;
      agx_index tap = agx_temp(ctx, AGX_SIZE_32);
      agx_texture_sample_to(b, tap, coord, agx_zero(), agx_zero(), agx_zero(),
                            agx_zero(), agx_null(), AGX_DIM_2D,
                            AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
                            AGX_GATHER_NONE, false);
      agx_index a = agx_fmul(b, tap, x);
      agx_index v = y;
      for (unsigned i = 0; i < 16; ++i)
         v = agx_ffma(b, v, x, y);
      agx_index data = agx_temp(ctx, AGX_SIZE_32);
      agx_device_load_to(b, data, base, agx_zero(), AGX_FORMAT_I32, 1, 0, false);
      agx_unit_test(b, agx_ffma(b, data, a, v));

      agx_validate(ctx, "before fog scheduling");
      const int before = block_peak_halves(ctx, block);
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after fog scheduling");
      agx_sample_overlap_stats stats = {};
      agx_measure_sample_overlaps(ctx, &stats);
      EXPECT_EQ(stats.nonloop_mem_overlaps, unsigned(fog));
      if (fog)
         EXPECT_GT(stats.nonloop_issue_dist, 8u);
      else
         EXPECT_EQ(stats.nonloop_issue_dist, 1u);
      EXPECT_LE(block_peak_halves(ctx, block),
                agx_occupancy_for_register_count(before).max_registers);
   }
}
