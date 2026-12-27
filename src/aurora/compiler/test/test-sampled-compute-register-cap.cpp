/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx3c_rt_core.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

static unsigned
cap_for(enum agx_isa_encoding encoding, bool emit_agx3d = false)
{
   agx_device_key dev = {};
   dev.encoding = encoding;
   dev.emit_agx3d = emit_agx3d;
   return agx_sampled_compute_register_cap(&dev);
}

static unsigned
tight_cap_for(enum agx_isa_encoding encoding, bool emit_agx3d = false)
{
   agx_device_key dev = {};
   dev.encoding = encoding;
   dev.emit_agx3d = emit_agx3d;
   return agx_sampled_compute_register_cap_tight(&dev);
}

/* The cap follows from static TPS support, the register file, and the
 * occupancy steps, not from the chip it was tuned on. */
TEST(SampledComputeRegisterCap, DerivedFromFileAndOccupancy)
{
   /* G17C (AGX3C): static TPS + 252-half file -> 160 halves (384 -> 640). */
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_AGX3C), 160u);
   EXPECT_EQ(agx_occupancy_for_register_count(160).max_threads, 640u);
   agx_device_key g17c = {};
   g17c.encoding = AGX_ISA_ENCODING_AGX3C;
   g17c.chip = AGX_CHIP_G17C;
   EXPECT_EQ(agx_register_file_halves(&g17c), 252u);
   EXPECT_EQ(agx_occupancy_for_register_count(252).max_threads, 384u);

   /* AGX2 uses helper-backed device-memory stack spills with explicit 2-slot
    * scoreboard waits rather than static TPS: no optional spill cap. */
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_AGX2), 0u);
   /* AGX3B reaches 512 threads uncapped: too small a step for the spills. */
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_AGX3B), 0u);

   /* AGX3D also has static TPS and a 252-half file; launches without
    * optional_spills keep the cap off. */
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_AGX3C, true), 160u);
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_AGX3D), 160u);

   /* No register file, no cap. */
   EXPECT_EQ(cap_for(AGX_ISA_ENCODING_UNKNOWN), 0u);

   /* The tight budget is the next occupancy step: 144 halves -> 704. */
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_AGX3C), 144u);
   EXPECT_EQ(agx_occupancy_for_register_count(144).max_threads, 704u);
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_AGX3C, true), 144u);
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_AGX3D), 144u);
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_AGX2), 0u);
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_AGX3B), 0u);
   EXPECT_EQ(tight_cap_for(AGX_ISA_ENCODING_UNKNOWN), 0u);
}

/* A compute program with configurable live halves and texture reads:
 * with >= 4 texture reads, the first allocation spills to fit the cap; the
 * retry after a failed allocation (ra_budget_cut / sampled_cap_level) or a
 * launch without optional_spills works from the whole file. */
static void
build_sampled_compute_air(void *mem, agx_builder **b_out, agx_shader_key *key,
                          enum agx_isa_encoding encoding, enum agx_chip chip,
                          bool emit_agx3d, unsigned ra_budget_cut,
                          unsigned sampled_cap_level, bool optional_spills,
                          unsigned tex_loads, unsigned live_vals)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = encoding;
   key->dev.chip = chip;
   key->dev.emit_agx3d = emit_agx3d;
   key->has_scratch = true;
   key->optional_spills = optional_spills;
   b->shader->key = key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   b->shader->ra_budget_cut = ra_budget_cut;
   b->shader->sampled_cap_level = sampled_cap_level;

   agx_index texels[4] = {};
   for (unsigned i = 0; i < tex_loads; ++i) {
      texels[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_index x = agx_mov(b, agx_uniform(8 + 4 * i, AGX_SIZE_32));
      agx_index y = agx_mov(b, agx_uniform(10 + 4 * i, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *collect = agx_collect_to(b, coords, 2);
      collect->src[0] = x;
      collect->src[1] = y;
      agx_texture_load_to(b, texels[i], coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate(0), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
                          false, false);
   }

   agx_index prev = agx_uniform(160, AGX_SIZE_32);
   agx_index *values = ralloc_array(mem, agx_index, live_vals);
   /* Each value depends on the previous one, so none rematerializes. */
   for (unsigned i = 0; i < live_vals; ++i) {
      values[i] = agx_fadd(b, prev,
                           agx_uniform(32 + 2 * (i % 64), AGX_SIZE_32));
      prev = values[i];
   }
   for (unsigned i = 0; i < live_vals; ++i)
      agx_unit_test(b, values[i]);
   for (unsigned i = 0; i < tex_loads; ++i) {
      agx_instr *split = agx_split(b, 4, texels[i]);
      agx_foreach_dest(split, d) {
         split->dest[d] = agx_temp(b->shader, AGX_SIZE_32);
         agx_unit_test(b, split->dest[d]);
      }
   }

   *b_out = b;
}

static void
allocate_sampled_compute(enum agx_isa_encoding encoding, enum agx_chip chip,
                         unsigned ra_budget_cut, unsigned *max_reg,
                         unsigned *scratch_B, bool optional_spills = true,
                         unsigned tex_loads = 4, bool emit_agx3d = false)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = NULL;
   agx_shader_key key = {};
   build_sampled_compute_air(mem, &b, &key, encoding, chip, emit_agx3d,
                             ra_budget_cut, false, optional_spills, tex_loads,
                             84);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   *max_reg = b->shader->max_reg;
   *scratch_B = b->shader->scratch_size_B;
   ralloc_free(mem);
}

TEST(SampledComputeRegisterCap, RetryAfterFailedAllocationUsesWholeFile)
{
   unsigned max_reg, scratch_B;

   ASSERT_NO_FATAL_FAILURE(allocate_sampled_compute(
      AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, 0, &max_reg, &scratch_B));
   EXPECT_LT(max_reg, 160u);
   EXPECT_GT(scratch_B, 0u);

   ASSERT_NO_FATAL_FAILURE(allocate_sampled_compute(
      AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, 16, &max_reg, &scratch_B));
   EXPECT_GE(max_reg, 160u);
   EXPECT_EQ(scratch_B, 0u);
}

/* A launch that cannot take the cap's spills keeps the whole file. */
TEST(SampledComputeRegisterCap, NoCapWithoutOptionalSpills)
{
   struct {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const auto &t : targets) {
      SCOPED_TRACE(t.chip);
      unsigned max_reg, scratch_B;

      ASSERT_NO_FATAL_FAILURE(allocate_sampled_compute(
         t.encoding, t.chip, 0, &max_reg, &scratch_B, false, 4, t.emit_agx3d));
      EXPECT_GE(max_reg, 160u);
      EXPECT_EQ(scratch_B, 0u);
   }
}

/* Compute programs below four texture reads (0 and 3) keep the whole file. */
TEST(SampledComputeRegisterCap, NoCapBelowTextureThreshold)
{
   for (unsigned tex_loads : {0u, 3u}) {
      SCOPED_TRACE(tex_loads);
      unsigned max_reg, scratch_B;

      ASSERT_NO_FATAL_FAILURE(allocate_sampled_compute(
         AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, 0, &max_reg, &scratch_B, true,
         tex_loads));
      EXPECT_GE(max_reg, 160u);
      EXPECT_EQ(scratch_B, 0u);
   }
}

static bool
lower_test_descriptor_set(nir_builder *b, nir_intrinsic_instr *intr, void *)
{
   if (intr->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(
      &intr->def,
      nir_load_preamble(b, 1, 64, .base = (int)(4 * nir_intrinsic_desc_set(intr))));
   return true;
}

static nir_shader *
build_agx3c_sampled_compute_nir(unsigned n_tex, unsigned n_live)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sampled cap test");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid =
      nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *addr =
      nir_iadd(&b, nir_imm_int64(&b, 0x10000), nir_imul_imm(&b, gid, 8));
   nir_def *base = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *delta =
      nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);

   nir_def *tex_sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < n_tex; ++i) {
      nir_def *texture =
         nir_bindless_image_agx(&b, nir_imm_int(&b, (i % 4) * 64), .desc_set = 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1,
                                        nir_imm_ivec2(&b, i, 0));
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_intN_t(&b, 0, 16));
      tex->src[2] =
         nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      tex_sum = nir_fadd(&b, tex_sum, nir_channel(&b, &tex->def, 0));
   }

   std::vector<nir_def *> vals(n_live);
   nir_def *prev = base;
   for (unsigned i = 0; i < n_live; ++i) {
      prev = nir_fadd(&b, prev, delta);
      vals[i] = prev;
   }
   /* Consume in reverse order so all n_live values stay live simultaneously. */
   nir_def *sum = tex_sum;
   for (int i = (int)n_live - 1; i >= 0; --i)
      sum = nir_fadd(&b, nir_fmul_imm(&b, sum, 1.5f), vals[i]);
   nir_store_global(&b, sum, addr, .align_mul = 4);

   if (!agx_nir_lower_g17p_indexed_samplers(b.shader, true))
      return NULL;
   NIR_PASS(_, b.shader, nir_shader_intrinsics_pass, lower_test_descriptor_set,
            nir_metadata_control_flow, NULL);
   agx_preprocess_nir(b.shader);
   return b.shader;
}

/* Compile on G17C with optional spills and a 4 KiB spill bound. */
static void
compile_g17c_sampled(nir_shader *nir, agx_shader_part *part)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.optional_spills = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, part))
      << agx_last_compile_refusal();
}

/* When the 160-half cap pushes spill demand past the RA_MEM bound (4 KiB),
 * compilation drops the cap and retries from the whole register file instead
 * of refusing a program that fits there. */
TEST(SampledComputeRegisterCap, RetryOnSpillExhaustionUsesWholeFile)
{
   /* Direct agx_ra() check on AGX3C with a 4 KiB spill bound: 1115 live 32-bit
    * values (~2230 halves) exceed the 2048-half spill bound under the 160-half
    * cap, but fit cleanly in the 252-half file. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = NULL;
      agx_shader_key key = {};
      build_sampled_compute_air(mem, &b, &key, AGX_ISA_ENCODING_AGX3C,
                                AGX_CHIP_G17C, false, 0, false, true, 4, 1115);
      key.max_scratch_B = 4096;
      agx_ra(b->shader);
      EXPECT_TRUE(b->shader->ra_failed);
      EXPECT_TRUE(b->shader->ra_mem_exhausted);
      EXPECT_TRUE(b->shader->sampled_cap_applied);
      ralloc_free(mem);

      mem = ralloc_context(NULL);
      build_sampled_compute_air(mem, &b, &key, AGX_ISA_ENCODING_AGX3C,
                                AGX_CHIP_G17C, false, 0, AGX_SAMPLED_CAP_OFF,
                                true, 4, 1115);
      key.max_scratch_B = 4096;
      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_FALSE(b->shader->ra_mem_exhausted);
      EXPECT_FALSE(b->shader->sampled_cap_applied);
      EXPECT_GE(b->shader->max_reg, 160u);
      EXPECT_GT(b->shader->scratch_size_B, 0u);
      ralloc_free(mem);
   }

   /* Full agx_compile_shader_nir() retry path on G17C with a 4 KiB bound. */
   nir_shader *nir = build_agx3c_sampled_compute_nir(4, 1115);
   ASSERT_NE(nir, nullptr);

   agx_shader_part part = {};
   ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir, &part));
   EXPECT_GT(part.info.nr_gprs, 160u);
   EXPECT_GT(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(nir);
}

/* ALU-heavy sampled compute shaders where capping to 160 halves forces
 * excessive optional spills drop the cap and compile from the whole file. */
TEST(SampledComputeRegisterCap, ExcessiveSpillsRetryUsesWholeFile)
{
   /* 4 texture loads and 100 live 32-bit values (~200 halves): fits uncapped
    * in G17C's 252-half file with zero scratch, whereas capping to 160 halves
    * exceeds both the spill-to-sample ratio and spill budget. */
   nir_shader *nir = build_agx3c_sampled_compute_nir(4, 100);
   ASSERT_NE(nir, nullptr);

   agx_shader_part part = {};
   ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir, &part));
   EXPECT_GT(part.info.nr_gprs, 160u);
   EXPECT_EQ(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(nir);
}

/* Texture-heavy sampled compute shaders with moderate optional spills keep
 * an occupancy cap (the tight 144-half one for this shape). */
TEST(SampledComputeRegisterCap, ModerateSpillsKeepSampledCap)
{
   /* 16 texture loads and 86 live 32-bit values (~172 halves): spills ~16
    * values (~64 B) under the 160-half cap, well within both the spill budget
    * and spill-to-sample ratio. */
   nir_shader *nir = build_agx3c_sampled_compute_nir(16, 86);
   ASSERT_NE(nir, nullptr);

   agx_shader_part part = {};
   ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir, &part));
   EXPECT_LE(part.info.nr_gprs, 160u);
   EXPECT_GT(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(nir);
}

/* M5 rejects dense and tight caps on any RA spill/fill in a loop even with
 * ample in-loop texture ops, while out-of-loop spills remain bounded by the
 * per-sample ratio and 48-scalar ceiling and NIR scratch accesses below
 * spill_base_B (even in loops) are ignored. */
TEST(SampledComputeRegisterCap, LoopSpillsWeightedAgainstLoopTextures)
{
   for (bool tex_in_loop : {false, true}) {
      SCOPED_TRACE(tex_in_loop);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->spill_base_B = 64;
      ctx->scratch_size_B = 80; /* 16 B RA spill frame above 64 B NIR scratch */

      agx_block *entry = agx_start_block(ctx);
      entry->index = 0;

      agx_block *loop_hdr = rzalloc(ctx, agx_block);
      loop_hdr->index = 1;
      loop_hdr->loop_header = true;
      list_inithead(&loop_hdr->instructions);
      list_addtail(&loop_hdr->link, &ctx->blocks);

      /* Two distinct backedges (continue + latch) to the same loop header. */
      agx_block *loop_latch = rzalloc(ctx, agx_block);
      loop_latch->index = 2;
      list_inithead(&loop_latch->instructions);
      list_addtail(&loop_latch->link, &ctx->blocks);

      agx_block_add_successor(entry, loop_hdr);
      agx_block_add_successor(loop_hdr, loop_hdr);
      agx_block_add_successor(loop_hdr, loop_latch);
      agx_block_add_successor(loop_latch, loop_hdr);

      /* NIR scratch accesses below spill_base_B (64 B) must not count even
       * inside a loop. */
      b->cursor = agx_after_block(loop_latch);
      for (unsigned i = 0; i < 64; ++i) {
         agx_stack_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                         AGX_FORMAT_I32, 0xf);
         agx_stack_load_to(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                           AGX_FORMAT_I32, 0xf);
      }

      /* Emit 4 texture loads either outside or inside the loop. */
      b->cursor = agx_after_block(tex_in_loop ? loop_hdr : entry);
      for (unsigned i = 0; i < 4; ++i) {
         agx_texture_load_to(b, agx_register(0, AGX_SIZE_32),
                             agx_register(4, AGX_SIZE_32), agx_immediate(0),
                             agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      }

      /* Out-of-loop spills are allowed up to 8 ops per weighted sample
       * (4 * 8 = 32 when textures are outside; 32 * 8 = 256 when inside). */
      b->cursor = agx_after_block(entry);
      for (unsigned i = 0; i < 16; ++i) {
         agx_stack_store(b, agx_register(0, AGX_SIZE_32),
                         agx_immediate(64 + (i % 4) * 4), AGX_FORMAT_I32, 0x1);
         agx_stack_load_to(b, agx_register(0, AGX_SIZE_32),
                           agx_immediate(64 + (i % 4) * 4), AGX_FORMAT_I32,
                           0x1);
      }
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));

      agx_stack_store(b, agx_register(0, AGX_SIZE_64), agx_immediate(72),
                      AGX_FORMAT_I32, 0x3); /* 34 > 32 when tex outside */
      EXPECT_EQ(agx_sampled_cap_spills_excessive(ctx), !tex_in_loop);
      ralloc_free(mem);
   }

   /* Scalar spill-count ceiling boundary with 64-bit spills (mask=0x3):
    * 24 * 2 = 48 scalar stores passes; 25 * 2 = 50 rejects even with ample
    * texture loads and small scratch footprint. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->spill_base_B = 16;
      ctx->scratch_size_B = 80; /* 64 B RA spill frame (<= 192 B) */

      agx_block *blk = agx_start_block(ctx);
      blk->index = 0;
      b->cursor = agx_after_block(blk);
      for (unsigned i = 0; i < 32; ++i) {
         agx_texture_load_to(b, agx_register(0, AGX_SIZE_32),
                             agx_register(4, AGX_SIZE_32), agx_immediate(0),
                             agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      }
      for (unsigned i = 0; i < 24; ++i) {
         agx_stack_store(b, agx_register(0, AGX_SIZE_64), agx_immediate(16),
                         AGX_FORMAT_I32, 0x3);
      }
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));

      agx_stack_store(b, agx_register(0, AGX_SIZE_64), agx_immediate(16),
                      AGX_FORMAT_I32, 0x3); /* 50 > 48 */
      EXPECT_TRUE(agx_sampled_cap_spills_excessive(ctx));
      ralloc_free(mem);
   }

   /* Even a single in-loop RA spill or fill at depth 1 or depth 2 must reject
    * the optional cap regardless of how many texture loads execute in the loop. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      /* 0: depth-1 store, 1: depth-1 fill, 2: depth-2 store, 3: depth-2 fill */
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->spill_base_B = 16;
      ctx->scratch_size_B = 32; /* 16 B RA spill frame */
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->sampled_cap_applied_level = AGX_SAMPLED_CAP_TIGHT;

      agx_block *outer = agx_start_block(ctx);
      util_dynarray_init(&outer->predecessors, outer);
      outer->index = 0;
      outer->loop_header = true;

      agx_block *target = outer;
      if (mode >= 2) {
         agx_block *inner = agx_test_block(ctx);
         inner->loop_header = true;
         agx_block_add_successor(outer, inner);
         agx_block_add_successor(inner, inner);
         agx_block_add_successor(inner, outer);
         target = inner;
      } else {
         agx_block_add_successor(outer, outer);
      }

      b->cursor = agx_after_block(target);
      for (unsigned i = 0; i < 32; ++i) {
         agx_texture_load_to(b, agx_register(0, AGX_SIZE_32),
                             agx_register(4, AGX_SIZE_32), agx_immediate(0),
                             agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      }
      /* NIR scratch below spill_base_B inside the loop still passes. */
      agx_stack_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                      AGX_FORMAT_I32, 0x1);
      agx_stack_load_to(b, agx_register(0, AGX_SIZE_32), agx_immediate(0),
                        AGX_FORMAT_I32, 0x1);
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));

      if (mode & 1) {
         agx_stack_load_to(b, agx_register(0, AGX_SIZE_32), agx_immediate(16),
                           AGX_FORMAT_I32, 0x1);
      } else {
         agx_stack_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(16),
                         AGX_FORMAT_I32, 0x1);
      }
      EXPECT_TRUE(agx_sampled_cap_spills_excessive(ctx));
      key.dev.emit_agx3d = true;
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));
      key.dev.emit_agx3d = false;
      ctx->sampled_cap_applied_level = AGX_SAMPLED_CAP_LOOSE;
      EXPECT_TRUE(agx_sampled_cap_spills_excessive(ctx));
      key.dev.emit_agx3d = true;
      EXPECT_FALSE(agx_sampled_cap_spills_excessive(ctx));
      key.dev.emit_agx3d = false;
      ralloc_free(mem);
   }
}

/* A program whose spills are excessive at the tight budget but not at the
 * loose one retries at the loose cap, not the whole file: it keeps 640
 * threads rather than dropping to 384-448. */
TEST(SampledComputeRegisterCap, ExcessiveTightSpillsRetryAtLooseCap)
{
   /* 4 texture loads and 86 live 32-bit values (~172 halves): at 144 halves
    * the spill traffic exceeds the per-sample budget, at 160 it fits. */
   nir_shader *nir = build_agx3c_sampled_compute_nir(4, 86);
   ASSERT_NE(nir, nullptr);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.optional_spills = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   key.reserved_preamble = 16;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part))
      << agx_last_compile_refusal();
   EXPECT_GT(part.info.nr_gprs, 144u);
   EXPECT_LE(part.info.nr_gprs, 160u);
   EXPECT_GT(part.info.scratch_size, 0u);

   free(part.binary);
   ralloc_free(nir);
}

/* A program with moderate spills at the tight budget keeps it (704 threads). */
TEST(SampledComputeRegisterCap, ModerateSpillsKeepTightCap)
{
   nir_shader *nir = build_agx3c_sampled_compute_nir(4, 76);
   ASSERT_NE(nir, nullptr);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.optional_spills = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   key.reserved_preamble = 16;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part))
      << agx_last_compile_refusal();
   EXPECT_LE(part.info.nr_gprs, 144u);
   EXPECT_GT(part.info.scratch_size, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             704u);

   free(part.binary);
   ralloc_free(nir);
}

/* Texture-dense AGX3C compute shaders (>= 6 texture ops or loop-nested
 * texture ops with <= 80 weighted instructions per weighted sample) try the
 * 136-half (768-thread) dense cap first, falling back to 144 halves when 136
 * spills too heavily. */
TEST(SampledComputeRegisterCap, DenseTextureShaderUses136HalfCap)
{
   nir_shader *nir = build_agx3c_sampled_compute_nir(8, 72);
   ASSERT_NE(nir, nullptr);

   agx_shader_part part = {};
   ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir, &part));
   EXPECT_LE(part.info.nr_gprs, 136u);
   EXPECT_EQ(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             768u);

   free(part.binary);
   ralloc_free(nir);
}

/* A dense shader carrying a >8-half SSA vector (e.g. a 6-component 3D
 * textureGrad gradient, requiring 16-half file alignment) must skip the
 * 8-half-aligned 136-half tier and fall through to 144 halves rather than
 * tripping the demand <= max_possible_regs invariant when demand is 129..136. */
TEST(SampledComputeRegisterCap, DenseCapSkips136When16HalfAlignmentRequired)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.optional_spills = true;
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   b->shader->sampled_cap_level = AGX_SAMPLED_CAP_DENSE;

   /* 6 texture loads (dense eligible) + 6-component 32-bit (12-half) vector +
    * live 32-bit values pushing raw demand into 129..136 halves. */
   agx_index texels[6] = {};
   for (unsigned i = 0; i < 6; ++i) {
      texels[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 1);
      agx_index x = agx_mov(b, agx_uniform(8 + 4 * i, AGX_SIZE_32));
      agx_index y = agx_mov(b, agx_uniform(10 + 4 * i, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *collect = agx_collect_to(b, coords, 2);
      collect->src[0] = x;
      collect->src[1] = y;
      agx_texture_load_to(b, texels[i], coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate(0), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                          false, false);
   }

   /* 6-component 32-bit vector -> 16-half RA alignment; 59 live 32-bit values
    * push raw demand into (128, 136] halves so an unaligned 136-half cap would
    * trip demand <= max_possible_regs. */
   agx_index wide = agx_vec_temp(b->shader, AGX_SIZE_32, 6);
   agx_instr *wcol = agx_collect_to(b, wide, 6);
   for (unsigned c = 0; c < 6; ++c)
      wcol->src[c] = texels[c];

   agx_index vals[59];
   agx_index prev = agx_uniform(160, AGX_SIZE_32);
   for (unsigned i = 0; i < 59; ++i) {
      vals[i] = agx_fadd(b, prev, agx_uniform(32 + 2 * i, AGX_SIZE_32));
      prev = vals[i];
   }
   agx_unit_test(b, wide);
   for (unsigned i = 0; i < 59; ++i)
      agx_unit_test(b, vals[i]);

   agx_compute_liveness(b->shader);
   const unsigned raw_demand = agx_calc_register_demand(b->shader, false);
   ASSERT_GT(raw_demand, 128u);
   ASSERT_LE(raw_demand, 136u);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(b->shader->sampled_cap_applied);
   EXPECT_EQ(b->shader->sampled_cap_applied_level, AGX_SAMPLED_CAP_TIGHT);
   EXPECT_LE(b->shader->max_reg, 144u);
   ralloc_free(mem);

   /* G18G (AGX3C + emit_agx3d) skips the 136-half dense tier and reports
    * AGX_SAMPLED_CAP_TIGHT so a retry advances directly to LOOSE (160). */
   {
      void *g18_mem = ralloc_context(NULL);
      agx_builder *gb = NULL;
      agx_shader_key gkey = {};
      build_sampled_compute_air(g18_mem, &gb, &gkey, AGX_ISA_ENCODING_AGX3C,
                                AGX_CHIP_G18G, true, 0, AGX_SAMPLED_CAP_DENSE,
                                true, 4, 80);
      unsigned lvl = AGX_SAMPLED_CAP_DENSE;
      EXPECT_EQ(agx_sampled_compute_cap_for_ctx(gb->shader, &lvl), 144u);
      EXPECT_EQ(lvl, AGX_SAMPLED_CAP_TIGHT);
      ralloc_free(g18_mem);
   }
}

/* Pre-loop single-root pure ALU (such as uniform selects driven by one live
 * scalar) used in an outer loop block (depth 1) and live-through a nested
 * high-pressure inner loop (depth 2) should be sunk into the outer loop block
 * when extended cross-block remat runs, while values used inside the inner
 * bottleneck itself (depth 2) must not be sunk into it. */
TEST(SampledComputeRegisterCap,
     RematSinksSingleRootPureAluIntoOuterLoopAcrossInnerBottleneck)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   ctx->key = &key;
   ctx->out = rzalloc(mem, struct agx_shader_info);
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->nir = rzalloc(mem, nir_shader);
   ctx->nir->info.stage = MESA_SHADER_COMPUTE;
   ctx->nir->info.workgroup_size[0] = 32;
   ctx->nir->info.workgroup_size[1] = 1;
   ctx->nir->info.workgroup_size[2] = 1;
   ctx->occupancy_remat_cap = 128;
   ctx->compute_split_remat = true;

   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *outer_hdr = agx_test_block(ctx);
   outer_hdr->loop_header = true;
   agx_block *inner = agx_test_block(ctx);
   inner->loop_header = true;
   agx_block *outer_latch = agx_test_block(ctx);
   agx_block *exit = agx_test_block(ctx);

   agx_block_add_successor(entry, outer_hdr);
   agx_block_add_successor(outer_hdr, inner);
   agx_block_add_successor(inner, inner);
   agx_block_add_successor(inner, outer_latch);
   agx_block_add_successor(outer_latch, outer_hdr);
   agx_block_add_successor(outer_latch, exit);

   b->cursor = agx_after_block(entry);
   agx_index cond = agx_preload(b, agx_register(0, AGX_SIZE_32));
   /* 12 pre-loop selects used only in outer_latch (depth 1), plus 1 used in
    * inner (depth 2). */
   agx_index outer_sels[12];
   for (unsigned i = 0; i < 12; ++i) {
      outer_sels[i] = agx_icmpsel(b, cond, agx_immediate(0),
                                  agx_uniform(16 + 2 * i, AGX_SIZE_32),
                                  agx_uniform(64 + 2 * i, AGX_SIZE_32),
                                  AGX_ICOND_UEQ);
   }
   agx_index inner_sel = agx_icmpsel(b, cond, agx_immediate(0),
                                     agx_uniform(112, AGX_SIZE_32),
                                     agx_uniform(114, AGX_SIZE_32),
                                     AGX_ICOND_UEQ);

   b->cursor = agx_after_block(outer_hdr);
   agx_unit_test(b, cond);

   /* Inner loop: 56 live 32-bit values (112 halves) + 12 outer_sels (24h) +
    * inner_sel (2h) + cond (2h) = 140 halves (> 128-half remat_cap). */
   b->cursor = agx_after_block(inner);
   agx_index prev = inner_sel;
   agx_index inner_vals[56];
   for (unsigned i = 0; i < 56; ++i) {
      prev = agx_fadd(b, prev, agx_uniform(128 + 2 * (i % 32), AGX_SIZE_32));
      inner_vals[i] = prev;
   }
   for (int i = 55; i >= 0; --i)
      agx_unit_test(b, inner_vals[i]);

   b->cursor = agx_after_block(outer_latch);
   agx_index sum = outer_sels[0];
   for (unsigned i = 1; i < 12; ++i)
      sum = agx_fadd(b, sum, outer_sels[i]);
   agx_unit_test(b, sum);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, cond);

   agx_validate(ctx, "before");
   agx_remat_high_pressure_chains(ctx);
   agx_validate(ctx, "after");

   unsigned outer_latch_sels = 0;
   agx_foreach_instr_in_block(outer_latch, I) {
      if (I->op == AGX_OPCODE_ICMPSEL)
         outer_latch_sels++;
   }
   unsigned inner_sels = 0;
   agx_foreach_instr_in_block(inner, I) {
      if (I->op == AGX_OPCODE_ICMPSEL)
         inner_sels++;
   }
   EXPECT_GT(outer_latch_sels, 0u);
   EXPECT_EQ(inner_sels, 0u);
   ralloc_free(mem);
}

/* Extended remat must not sink pre-loop selects into an unrelated shallower
 * loop that does not enclose the hot inner bottleneck. */
TEST(SampledComputeRegisterCap, ExtendedRematDoesNotSinkIntoUnrelatedLoop)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   ctx->key = &key;
   ctx->out = rzalloc(mem, struct agx_shader_info);
   ctx->stage = MESA_SHADER_COMPUTE;
   ctx->nir = rzalloc(mem, nir_shader);
   ctx->nir->info.stage = MESA_SHADER_COMPUTE;
   ctx->nir->info.workgroup_size[0] = 32;
   ctx->nir->info.workgroup_size[1] = 1;
   ctx->nir->info.workgroup_size[2] = 1;
   ctx->occupancy_remat_cap = 128;
   ctx->compute_split_remat = true;

   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *outer1_hdr = agx_test_block(ctx);
   outer1_hdr->loop_header = true;
   agx_block *inner1 = agx_test_block(ctx);
   inner1->loop_header = true;
   agx_block *outer1_latch = agx_test_block(ctx);
   agx_block *loop2 = agx_test_block(ctx);
   loop2->loop_header = true;
   agx_block *exit = agx_test_block(ctx);

   agx_block_add_successor(entry, outer1_hdr);
   agx_block_add_successor(outer1_hdr, inner1);
   agx_block_add_successor(inner1, inner1);
   agx_block_add_successor(inner1, outer1_latch);
   agx_block_add_successor(outer1_latch, outer1_hdr);
   agx_block_add_successor(outer1_latch, loop2);
   agx_block_add_successor(loop2, loop2);
   agx_block_add_successor(loop2, exit);

   b->cursor = agx_after_block(entry);
   agx_index cond = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index later_sels[12];
   for (unsigned i = 0; i < 12; ++i) {
      later_sels[i] = agx_icmpsel(b, cond, agx_immediate(0),
                                  agx_uniform(16 + 2 * i, AGX_SIZE_32),
                                  agx_uniform(64 + 2 * i, AGX_SIZE_32),
                                  AGX_ICOND_UEQ);
   }

   b->cursor = agx_after_block(outer1_hdr);
   agx_unit_test(b, cond);

   b->cursor = agx_after_block(inner1);
   agx_index prev = cond;
   agx_index inner_vals[56];
   for (unsigned i = 0; i < 56; ++i) {
      prev = agx_fadd(b, prev, agx_uniform(128 + 2 * (i % 32), AGX_SIZE_32));
      inner_vals[i] = prev;
   }
   for (int i = 55; i >= 0; --i)
      agx_unit_test(b, inner_vals[i]);

   b->cursor = agx_after_block(outer1_latch);
   agx_unit_test(b, cond);

   /* Separate depth-1 loop that does NOT enclose inner1. */
   b->cursor = agx_after_block(loop2);
   agx_index sum = later_sels[0];
   for (unsigned i = 1; i < 12; ++i)
      sum = agx_fadd(b, sum, later_sels[i]);
   agx_unit_test(b, sum);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, cond);

   agx_validate(ctx, "before");
   agx_remat_high_pressure_chains(ctx);
   agx_validate(ctx, "after");

   unsigned loop2_sels = 0;
   agx_foreach_instr_in_block(loop2, I) {
      if (I->op == AGX_OPCODE_ICMPSEL)
         loop2_sels++;
   }
   EXPECT_EQ(loop2_sels, 0u);
   ralloc_free(mem);
}

/* A texture-dense AGX3C compute shader whose initial dense-cap compile lands
 * at 768 threads (136 halves) because pre-loop uniform selects stay live
 * across a hot inner loop lifts cleanly via m5_dense_tex_remat to <= 128
 * halves (832 threads) with zero spills. */
TEST(SampledComputeRegisterCap, DenseTextureShaderRematTierLiftReaches832Threads)
{
   auto build_nir = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dense remat tier lift");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_u2u64(
         &b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      nir_def *addr =
         nir_iadd(&b, nir_imm_int64(&b, 0x10000), nir_imul_imm(&b, gid, 16));
      nir_def *cond_u32 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *cond = nir_ieq_imm(&b, cond_u32, 0);
      nir_def *base = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4),
                                      .align_mul = 4);
      nir_def *delta = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8),
                                       .align_mul = 4);
      nir_def *trip = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12),
                                      .align_mul = 4);

      /* 12 pre-loop uniform selects used in the outer loop and live across
       * the nested high-pressure inner loop. */
      nir_def *sels[12];
      for (unsigned i = 0; i < 12; ++i) {
         nir_def *u_a =
            nir_load_preamble(&b, 1, 32, .base = (int)(16 + 2 * i));
         nir_def *u_b =
            nir_load_preamble(&b, 1, 32, .base = (int)(48 + 2 * i));
         sels[i] = nir_bcsel(&b, cond, u_a, u_b);
      }

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
      nir_variable *oi_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "oi");
      nir_store_var(&b, oi_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *oi = nir_load_var(&b, oi_var);
         nir_push_if(&b, nir_uge(&b, oi, trip));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_variable *ii_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "ii");
         nir_store_var(&b, ii_var, nir_imm_int(&b, 0), 1);

         nir_push_loop(&b);
         {
            nir_def *ii = nir_load_var(&b, ii_var);
            nir_push_if(&b, nir_uge(&b, ii, trip));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *tex_sum = nir_load_var(&b, acc_var);
            for (unsigned i = 0; i < 6; ++i) {
               nir_def *texture = nir_bindless_image_agx(
                  &b, nir_imm_int(&b, (i % 4) * 64), .desc_set = 0);
               nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
               tex->op = nir_texop_txf;
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
               tex->coord_components = 2;
               tex->dest_type = nir_type_float32;
               tex->src[0] = nir_tex_src_for_ssa(
                  nir_tex_src_backend1,
                  nir_vec2(&b, nir_iadd_imm(&b, ii, i), oi));
               tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                                 nir_imm_intN_t(&b, 0, 16));
               tex->src[2] =
                  nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
               nir_def_init(&tex->instr, &tex->def, 4, 32);
               nir_builder_instr_insert(&b, &tex->instr);
               tex_sum = nir_fadd(&b, tex_sum, nir_channel(&b, &tex->def, 0));
            }

            /* 40 live non-rematerializable floats (80h) + 12 selects (24h) +
             * loop/tex state (~30h) exceed 128 halves unless the 12 selects are
             * sunk into the outer loop after this inner loop. */
            std::vector<nir_def *> vals(40);
            nir_def *prev = nir_fadd(&b, base, nir_u2f32(&b, ii));
            for (unsigned i = 0; i < 40; ++i) {
               prev = nir_fadd(&b, prev, delta);
               vals[i] = prev;
            }
            for (int i = 39; i >= 0; --i)
               tex_sum = nir_fadd(&b, nir_fmul_imm(&b, tex_sum, 1.5f), vals[i]);
            nir_store_var(&b, acc_var, tex_sum, 1);
            nir_store_var(&b, ii_var, nir_iadd_imm(&b, ii, 1), 1);
         }
         nir_pop_loop(&b, NULL);

         /* Scale between adds so the 12 selects cannot be reassociated into
          * one loop-invariant sum that LICM would hoist out of the outer
          * loop; each select must stay live across the inner loop. */
         nir_def *outer_sum = nir_load_var(&b, acc_var);
         for (unsigned i = 0; i < 12; ++i)
            outer_sum =
               nir_fadd(&b, nir_fmul_imm(&b, outer_sum, 1.5f), sels[i]);
         nir_store_var(&b, acc_var, outer_sum, 1);
         nir_store_var(&b, oi_var, nir_iadd_imm(&b, oi, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      /* Keep cond live past the outer loop so rematerializing sels in the
       * outer loop adds zero live-through pressure across the inner loop. */
      nir_def *final_val =
         nir_bcsel(&b, cond, nir_load_var(&b, acc_var),
                   nir_fneg(&b, nir_load_var(&b, acc_var)));
      nir_store_global(&b, final_val, addr, .align_mul = 4);

      if (!agx_nir_lower_g17p_indexed_samplers(b.shader, true))
         return (nir_shader *)NULL;
      NIR_PASS(_, b.shader, nir_shader_intrinsics_pass,
               lower_test_descriptor_set, nir_metadata_control_flow, NULL);
      agx_preprocess_nir(b.shader);
      return b.shader;
   };

   /* Without optional_spills (no sampled_cap_dense), the near-occupancy-cliff
    * NIR sink lifts the shader from 768 to 832 threads (<= 128 halves) with
    * zero spills, while still remaining above 112 halves (896 threads). */
   {
      nir_shader *nir = build_nir();
      ASSERT_NE(nir, nullptr);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17C;
      key.has_scratch = true;
      key.optional_spills = false;
      key.max_scratch_B = 4096;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_GT(part.info.nr_gprs, 112u);
      EXPECT_LE(part.info.nr_gprs, 128u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }

   /* With optional_spills + dense texture cap, m5_dense_tex_remat lifts the
    * shader to <= 128 halves (832 threads) with zero spills. */
   {
      nir_shader *nir = build_nir();
      ASSERT_NE(nir, nullptr);
      agx_shader_part part = {};
      ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir, &part));
      /* With optional_spills, m5_dense_tex_remat lifts step 0 to <= 128 halves
       * (832 threads) and clears sampled_cap_dense, allowing the follow-up
       * m5_loose_tex_remat step 1 to lift cleanly to 896 threads with zero
       * spills. */
      EXPECT_LE(part.info.nr_gprs, 112u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
                896u);
      free(part.binary);
      ralloc_free(nir);
   }
}

/* Straight-line multi-tap dense-texture AGX3C compute shaders rely on
 * agx_ilp_schedule to keep independent texture fetches overlapped. The
 * m5_dense_tex_remat occupancy trial must not enable pressure-first scheduling
 * (which skips agx_ilp_schedule and serializes the fetches to chase a higher
 * occupancy tier). */
TEST(SampledComputeRegisterCap,
     DenseTextureRematPreservesIlpScheduleOnStraightLineMultiTap)
{
   auto build_nir = []() {
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                        "dense_tex_straightline_ilp");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base_x = nir_channel(&b, gid, 0);
      nir_def *base_y = nir_channel(&b, gid, 1);
      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);

      /* Load 6 vec4 filter parameters (48 halves) used both to offset the tap
       * coordinates and after the accumulation so raw demand exceeds the
       * 136-half dense cap (activating sampled_cap_dense) while keeping
       * agx_ilp_schedule's overlapping texture fetches at 0 spills. Enabling
       * pressure-first would serialize the fetches down to <= 104 halves
       * (1024 threads). */
      nir_def *params[6];
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *paddr = nir_iadd_imm(&b, addr, (i + 1) * 16);
         params[i] = nir_load_global(&b, 4, 32, paddr, .align_mul = 16);
      }

      nir_def *taps[16];
      for (unsigned i = 0; i < 16; ++i) {
         nir_def *texture = nir_bindless_image_agx(
            &b, nir_imm_int(&b, (i % 4) * 64), .desc_set = 0);
         nir_def *off_x = nir_f2i32(&b, nir_channel(&b, params[i % 6], 0));
         nir_def *off_y = nir_f2i32(&b, nir_channel(&b, params[i % 6], 1));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(
            nir_tex_src_backend1,
            nir_vec2(&b, nir_iadd(&b, nir_iadd_imm(&b, base_x, i), off_x),
                     nir_iadd(&b, nir_iadd_imm(&b, base_y, i >> 2), off_y)));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                           nir_imm_intN_t(&b, 0, 16));
         tex->src[2] =
            nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         taps[i] = &tex->def;
      }

      nir_def *sum = taps[0];
      for (unsigned i = 1; i < 16; ++i)
         sum = nir_fadd(&b, sum, taps[i]);
      for (unsigned i = 0; i < 6; ++i)
         sum = nir_ffma(&b, sum, params[i], params[5 - i]);

      nir_def *out = nir_fadd(&b,
                              nir_fadd(&b, nir_channel(&b, sum, 0),
                                       nir_channel(&b, sum, 1)),
                              nir_fadd(&b, nir_channel(&b, sum, 2),
                                       nir_channel(&b, sum, 3)));
      nir_store_global(&b, out, addr, .align_mul = 4);

      if (!agx_nir_lower_g17p_indexed_samplers(b.shader, true))
         return (nir_shader *)NULL;
      NIR_PASS(_, b.shader, nir_shader_intrinsics_pass,
               lower_test_descriptor_set, nir_metadata_control_flow, NULL);
      agx_preprocess_nir(b.shader);
      return b.shader;
   };

   nir_shader *nir_dense = build_nir();
   ASSERT_NE(nir_dense, nullptr);
   agx_shader_part part_dense = {};
   ASSERT_NO_FATAL_FAILURE(compile_g17c_sampled(nir_dense, &part_dense));

   /* Dense-texture remat must not serialize the straight-line texture fetches
    * via pressure-first scheduling (which would collapse demand to <= 96
    * halves / 1024 threads by skipping agx_ilp_schedule). */
   EXPECT_TRUE(part_dense.info.sampled_cap_dense);
   EXPECT_GT(part_dense.info.nr_gprs, 112u);
   EXPECT_LE(part_dense.info.nr_gprs, 136u);
   EXPECT_LT(agx_occupancy_for_register_count(part_dense.info.nr_gprs).max_threads,
             896u);

   free(part_dense.binary);
   ralloc_free(nir_dense);
}

TEST(M5ComputeRegisterRetry, OccupancyTiers)
{
   EXPECT_EQ(agx_occupancy_for_register_count(128).max_threads, 832u);
   EXPECT_EQ(agx_occupancy_for_register_count(144).max_threads, 704u);
   EXPECT_EQ(agx_occupancy_for_register_count(160).max_threads, 640u);
   EXPECT_EQ(agx_occupancy_for_register_count(176).max_threads, 576u);
   EXPECT_EQ(agx_occupancy_for_register_count(184).max_threads, 576u);
   EXPECT_EQ(agx_occupancy_for_register_count(192).max_threads, 512u);
   EXPECT_EQ(agx_occupancy_for_register_count(208).max_threads, 512u);
}

TEST(M5ComputeRegisterRetry, RtStepUp)
{
   static const unsigned step_up[] = AGX_M5_RT_STEP_UP_BUDGETS;
   EXPECT_EQ(agx_occupancy_for_register_count(step_up[0]).max_threads, 704u);
   EXPECT_EQ(agx_occupancy_for_register_count(step_up[1]).max_threads, 832u);

   agx_shader_info base = {};
   base.nr_gprs = 160;
   base.stats.gprs = 159;

   agx_shader_info trial = {};
   trial.nr_gprs = 144;
   trial.stats.gprs = 143;
   EXPECT_TRUE(agx_m5_rt_step_up_worthwhile(&base, &trial));

   agx_shader_info current = {};
   current.nr_gprs = 144;
   current.stats.gprs = 143;
   current.ra_spill_ops = 4;
   current.ra_spill_bytes = 4;
   trial = current;
   trial.nr_gprs = 128;
   trial.stats.gprs = 127;
   EXPECT_TRUE(agx_m5_rt_step_up_worthwhile(&current, &trial));

   /* Mandatory fixed NIR scratch (>= 64 B, many stack ops) with zero
    * register-allocator spills must NOT disqualify stepping up to 144/128
    * halves (704/832 threads). */
   agx_shader_info fixed_nir_base = base;
   fixed_nir_base.scratch_size = 64;
   fixed_nir_base.stats.scratch = 64;
   fixed_nir_base.stats.spills = 20;
   fixed_nir_base.stats.fills = 20;
   agx_shader_info fixed_nir_144 = fixed_nir_base;
   fixed_nir_144.nr_gprs = 144;
   fixed_nir_144.stats.gprs = 143;
   EXPECT_TRUE(agx_m5_rt_step_up_worthwhile(&fixed_nir_base, &fixed_nir_144));
   agx_shader_info fixed_nir_128 = fixed_nir_144;
   fixed_nir_128.nr_gprs = 128;
   fixed_nir_128.stats.gprs = 127;
   EXPECT_TRUE(agx_m5_rt_step_up_worthwhile(&fixed_nir_144, &fixed_nir_128));

   agx_shader_info heavy = {};
   heavy.nr_gprs = 144;
   heavy.stats.gprs = 143;
   heavy.ra_spill_ops = 39;
   heavy.ra_spill_bytes = 44;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &heavy));

   agx_shader_info edge = {};
   edge.nr_gprs = 144;
   edge.stats.gprs = 143;
   edge.ra_spill_ops = AGX_M5_RT_640_SPILL_OPS;
   edge.ra_spill_bytes = AGX_M5_RT_640_SCRATCH_B;
   EXPECT_TRUE(agx_m5_rt_step_up_worthwhile(&base, &edge));
   edge.ra_spill_ops++;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &edge));
   edge.ra_spill_ops--;
   edge.ra_spill_bytes++;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &edge));
   edge.ra_spill_bytes--;
   edge.innermost_loop_ra_spill_ops = AGX_M5_RT_640_INNER_LOOP_SPILL_OPS;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &edge));

   trial = {};
   trial.nr_gprs = 152;
   trial.stats.gprs = 151;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &trial));
   trial.nr_gprs = 160;
   trial.stats.gprs = 159;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &trial));

   trial.nr_gprs = 0;
   trial.stats.gprs = 0;
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(&base, &trial));
   EXPECT_FALSE(agx_m5_rt_step_up_worthwhile(NULL, &trial));
}

TEST(M5ComputeRegisterRetry, TraversalThresholds)
{
   /* Fixed NIR RT payload scratch (>= 64 B, heavy stack traffic) with zero
    * allocator spills must NEVER trigger stepping up to 176/184/192/208. */
   agx_shader_info fixed_nir_only = {};
   fixed_nir_only.nr_gprs = 160;
   fixed_nir_only.stats.gprs = 159;
   fixed_nir_only.scratch_size = 96;
   fixed_nir_only.stats.scratch = 96;
   fixed_nir_only.stats.spills = 32;
   fixed_nir_only.stats.fills = 32;
   fixed_nir_only.ra_spill_ops = 0;
   fixed_nir_only.ra_spill_bytes = 0;
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 176, &fixed_nir_only));
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 184, &fixed_nir_only));
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 192, &fixed_nir_only));
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 208, &fixed_nir_only));

   agx_shader_info current = {};
   current.nr_gprs = 160;
   current.stats.gprs = 159;
   current.ra_spill_ops = 16;
   current.ra_spill_bytes = 16;
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 176, &current));
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 184, &current));
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 192, &current));
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 208, &current));

   agx_shader_info edge = {};
   edge.nr_gprs = 160;
   edge.stats.gprs = 159;
   edge.ra_spill_ops = AGX_M5_RT_640_SPILL_OPS;
   edge.ra_spill_bytes = AGX_M5_RT_640_SCRATCH_B;
   EXPECT_FALSE(agx_m5_compute_retry_needed(true, 176, &edge));
   edge.ra_spill_ops++;
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 176, &edge));
   edge.ra_spill_ops--;
   edge.ra_spill_bytes++;
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 176, &edge));
   edge.ra_spill_bytes--;
   edge.innermost_loop_ra_spill_ops = AGX_M5_RT_640_INNER_LOOP_SPILL_OPS;
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 176, &edge));

   agx_shader_info heavy = {};
   heavy.nr_gprs = 160;
   heavy.stats.gprs = 159;
   heavy.scratch_size = 128;
   heavy.stats.scratch = 128;
   heavy.stats.spills = 40;
   heavy.stats.fills = 62;
   heavy.ra_spill_ops = 62;
   heavy.ra_spill_bytes = 64;
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 176, &heavy));
   agx_shader_info trial = {};
   trial.nr_gprs = 176;
   trial.stats.gprs = 175;
   trial.scratch_size = 96;
   trial.stats.scratch = 96;
   trial.stats.spills = 30;
   trial.stats.fills = 35;
   trial.ra_spill_ops = 25;
   trial.ra_spill_bytes = 32;
   EXPECT_TRUE(agx_m5_compute_retry_worthwhile(true, 176, &heavy, &trial));

   /* 184 shares the 576-thread occupancy ceiling with 176: any allocator spill
    * reduction from 176 -> 184 is needed and worthwhile at zero occupancy cost. */
   EXPECT_TRUE(agx_m5_compute_retry_needed(true, 184, &trial));
   agx_shader_info trial184 = trial;
   trial184.nr_gprs = 184;
   trial184.stats.gprs = 183;
   trial184.ra_spill_ops = 20;
   trial184.ra_spill_bytes = 24;
   EXPECT_TRUE(agx_m5_compute_retry_worthwhile(true, 184, &trial, &trial184));

   /* If 192 was rejected (still at 576 threads), 208 (512 threads) must not
    * drop occupancy for a tiny 1-spill improvement. */
   agx_shader_info trial208_tiny = trial184;
   trial208_tiny.nr_gprs = 208;
   trial208_tiny.stats.gprs = 207;
   trial208_tiny.ra_spill_ops = 19;
   EXPECT_FALSE(
      agx_m5_compute_retry_worthwhile(true, 208, &trial184, &trial208_tiny));
}

/* End-to-end M5 RT compute shader with >= 64 B mandatory fixed NIR payload
 * scratch and zero allocator spills: must NOT step up past 160 halves to 512
 * threads and CAN step down to <= 144 / <= 128 halves (704 / 832 threads). */
TEST(M5ComputeRegisterRetry, FixedNirScratchDoesNotPenalizeRtStepUp)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 rt fixed nir scratch");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->scratch_size = 512;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base = nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 6)),
                                0x100000ull);

   /* Dynamically indexed 512 B NIR scratch array (above the 256 B promotion
    * ceiling, simulating a live RT payload/continuation frame) so scratch stays
    * live past NIR optimization and forces >= 64 B total scratch_size plus
    * > 24 stack load/store ops with 0 allocator spills. */
   nir_def *dyn_idx = nir_ishl_imm(&b, nir_iand_imm(&b, gid, 0x7f), 2);
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      nir_def *off = nir_iand_imm(&b, nir_iadd_imm(&b, dyn_idx, i * 4), 508);
      nir_store_scratch(&b, v, off, .align_mul = 4, .write_mask = 1);
   }

   /* Keep 68 32-bit values live across traversal (~136+ half-registers) so
    * register allocation lands above 128 halves and exercises the 160 -> 144
    * step-up and the 160 -> 176/192/208 retry gate. */
   nir_def *live[68];
   nir_def *acc = nir_load_global(&b, 1, 32, base, .align_mul = 4);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
      acc = nir_ixor(&b, nir_imul_imm(&b, acc, 0x9e3779b1u + 2u * i),
                     nir_imm_int(&b, 0x10001u + i));
      live[i] = acc;
   }

   nir_enter_query_agx(&b);
   nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                         nir_imm_int64(&b, 0x200),
                         nir_imm_int(&b, AGX3_RT_M5_QUERY_HEADER_INSTANCE),
                         nir_imm_int(&b, 0), gid);

   nir_def *sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      sum = nir_iadd(&b, sum, live[i]);
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *off = nir_iand_imm(&b, nir_iadd_imm(&b, dyn_idx, i * 4), 508);
      nir_def *v = nir_load_scratch(&b, 1, 32, off, .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }

   nir_store_global(&b, sum, base, .write_mask = 1, .align_mul = 4);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   EXPECT_TRUE(part.info.uses_ray_traversal);
   EXPECT_TRUE(part.info.ray_traversal_depth_nonzero);
   EXPECT_GE(part.info.scratch_size, 64u);
   EXPECT_GT(part.info.stats.spills + part.info.stats.fills,
             AGX_M5_RT_640_SPILL_OPS);
   EXPECT_EQ(part.info.ra_spill_bytes, 0u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_LE(part.info.nr_gprs, 144u);
   EXPECT_GE(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             704u);

   free(part.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(M5ComputeRegisterRetry, RtFixedFrameRematAcceptance)
{
   /* Raygen-like M5 traversal shader at 207h (512t) with 128 B fixed payload
    * frame + 11 RA spill ops (20 B). */
   agx_shader_info base = {};
   base.uses_ray_traversal = true;
   base.spill_base_B = 128;
   base.nr_gprs = 207;
   base.stats.gprs = 207;
   base.stats.instrs = 5273;
   base.stats.native = 5400;
   base.stats.spills = 40;
   base.stats.fills = 43;
   base.stats.scratch = 148;
   base.scratch_size = 148;
   base.ra_spill_ops = 11;
   base.ra_spill_bytes = 20;
   base.device_loads = 24;
   base.shared_loads = 4;
   base.stats.carriers = 12;
   base.stats.cf_drains = 4;
   base.stats.loop_cf_drains = 1;

   /* Lifting to 184h (576t) with identical 128 B fixed frame and 0 RA spills
    * must be accepted. */
   agx_shader_info cand = base;
   cand.nr_gprs = 184;
   cand.stats.gprs = 183;
   cand.stats.spills = 35;
   cand.stats.fills = 37;
   cand.stats.scratch = 128;
   cand.scratch_size = 128;
   cand.ra_spill_ops = 0;
   cand.ra_spill_bytes = 0;
   EXPECT_TRUE(agx_m5_rt_fixed_frame_remat_fits(&base, &cand, 184));

   /* Already zero-RA-spill fixed-frame RT shader lifting 183h (576t) -> 160h
    * (640t) with unchanged fixed scratch must also be accepted. */
   agx_shader_info base_zero_ra = cand;
   base_zero_ra.nr_gprs = 183;
   base_zero_ra.stats.gprs = 183;
   agx_shader_info cand_640 = base_zero_ra;
   cand_640.nr_gprs = 160;
   cand_640.stats.gprs = 159;
   EXPECT_TRUE(agx_m5_rt_fixed_frame_remat_fits(&base_zero_ra, &cand_640, 160));

   /* Non-traversal or zero fixed frame must not use this path. */
   agx_shader_info non_rt = base;
   non_rt.uses_ray_traversal = false;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&non_rt, &cand, 184));
   agx_shader_info zero_base = base;
   zero_base.spill_base_B = 0;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&zero_base, &cand, 184));

   /* Target exceeded or same/lower thread tier rejected. */
   agx_shader_info bad = cand;
   bad.nr_gprs = 185;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = base_zero_ra;
   bad.nr_gprs = 176; /* still 576 threads */
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base_zero_ra, &bad, 176));

   /* Any remaining RA spill ops or bytes rejected. */
   bad = cand;
   bad.ra_spill_ops = 1;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.ra_spill_bytes = 4;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));

   /* Changed fixed frame base (larger or smaller) rejected. */
   bad = cand;
   bad.spill_base_B = 144;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.spill_base_B = 112;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));

   /* Added residual stack loads/stores or larger effective scratch rejected. */
   bad = base_zero_ra;
   bad.nr_gprs = 160;
   bad.stats.gprs = 159;
   bad.stats.spills++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base_zero_ra, &bad, 160));
   bad = base_zero_ra;
   bad.nr_gprs = 160;
   bad.stats.gprs = 159;
   bad.stats.fills++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base_zero_ra, &bad, 160));
   bad = cand_640;
   bad.scratch_size += 4;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base_zero_ra, &bad, 160));

   /* Added device/shared loads, carriers, CF drains, or code growth rejected. */
   bad = cand;
   bad.device_loads++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.shared_loads++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.stats.carriers++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.stats.cf_drains++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.stats.loop_cf_drains++;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.stats.instrs = base.stats.instrs + MAX2(8u, base.stats.instrs / 32u) + 1;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
   bad = cand;
   bad.stats.native = base.stats.native + MAX2(8u, base.stats.native / 32u) + 1;
   EXPECT_FALSE(agx_m5_rt_fixed_frame_remat_fits(&base, &bad, 184));
}

/* End-to-end M5 RT compute shader with a nonzero fixed NIR payload scratch
 * frame plus rematerializable constants live across traversal: remat_cap lifts
 * the shader into a higher occupancy tier while keeping the fixed scratch base
 * identical and register-allocator spills at zero. */
TEST(M5ComputeRegisterRetry, EndToEndFixedScratchRtRematTierLift)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 rt fixed scratch remat lift");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->scratch_size = 512;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base = nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 6)),
                                0x100000ull);
   nir_def *cond = nir_ieq_imm(
      &b, nir_load_global(&b, 1, 32, base, .align_mul = 4), 0);
   nir_def *trip = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4),
                                   .align_mul = 4);

   /* Mandatory fixed 512 B dynamically-indexed NIR scratch frame. */
   nir_def *dyn_idx = nir_ishl_imm(&b, nir_iand_imm(&b, gid, 0x7f), 2);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8 + i * 4),
                                   .align_mul = 4);
      nir_def *off = nir_iand_imm(&b, nir_iadd_imm(&b, dyn_idx, i * 4), 508);
      nir_store_scratch(&b, v, off, .align_mul = 4, .write_mask = 1);
   }

   /* 12 rematerializable pre-loop uniform selects carried across the traversal
    * loop; rematerializing them past the loop saves 24 halves. */
   nir_def *sels[12];
   for (unsigned i = 0; i < 12; ++i) {
      nir_def *u_a = nir_load_preamble(&b, 1, 32, .base = (int)(16 + 2 * i));
      nir_def *u_b = nir_load_preamble(&b, 1, 32, .base = (int)(48 + 2 * i));
      sels[i] = nir_bcsel(&b, cond, u_a, u_b);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
   nir_variable *i_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *iv = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, iv, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* 68 non-rematerializable 32-bit values (136 halves) live across
       * traversal + 12 selects (24 halves) + loop/query state push raw demand
       * into (160, 184] halves (576 threads) unless sels are rematerialized
       * outside the loop to reach <= 160 halves (640 threads) with 0 RA
       * spills. */
      nir_def *live[68];
      nir_def *x = nir_iadd(&b, nir_load_var(&b, acc_var), iv);
      for (unsigned k = 0; k < ARRAY_SIZE(live); ++k) {
         x = nir_ixor(&b, nir_imul_imm(&b, x, 0x9e3779b1u + 2u * k),
                      nir_imm_int(&b, 0x10001u + k));
         live[k] = x;
      }

      nir_enter_query_agx(&b);
      nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                            nir_imm_int64(&b, 0x200),
                            nir_imm_int(&b, AGX3_RT_M5_QUERY_HEADER_INSTANCE),
                            nir_imm_int(&b, 0), iv);

      nir_def *s = nir_load_var(&b, acc_var);
      for (unsigned k = 0; k < ARRAY_SIZE(live); ++k)
         s = nir_iadd(&b, s, live[k]);
      nir_store_var(&b, acc_var, s, 1);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *sum = nir_load_var(&b, acc_var);
   for (unsigned i = 0; i < 12; ++i)
      sum = nir_iadd(&b, nir_imul_imm(&b, sum, 3), sels[i]);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *off = nir_iand_imm(&b, nir_iadd_imm(&b, dyn_idx, i * 4), 508);
      sum = nir_iadd(&b, sum, nir_load_scratch(&b, 1, 32, off, .align_mul = 4));
   }
   sum = nir_bcsel(&b, cond, sum, nir_inot(&b, sum));
   nir_store_global(&b, sum, base, .write_mask = 1, .align_mul = 4);

   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   key.reserved_preamble = 16;

   /* Pin RT budget at 184h (disabling step_up) so only retry_remat can lift
    * the fixed-frame RT shader from the 184h (576t) tier to <= 160h (640t). */
   const char *prev_env = getenv("HK_M5_RT_REG_BUDGET");
   std::string saved_env = prev_env ? prev_env : "";
   setenv("HK_M5_RT_REG_BUDGET", "184", 1);

   struct agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);

   if (prev_env)
      setenv("HK_M5_RT_REG_BUDGET", saved_env.c_str(), 1);
   else
      unsetenv("HK_M5_RT_REG_BUDGET");

   ASSERT_TRUE(ok) << agx_last_compile_refusal();
   EXPECT_TRUE(part.info.uses_ray_traversal);
   EXPECT_EQ(part.info.spill_base_B, 512u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.ra_spill_bytes, 0u);
   EXPECT_LE(part.info.nr_gprs, 160u);
   EXPECT_GE(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
             640u);

   free(part.binary);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}


TEST(M5ComputeRegisterRetry, CrossArchAgx3bAgx3cAgx3dRtBudgetAndGen1Depth)
{
   glsl_type_singleton_init_or_ref();

   /* 1. agx3b (G15S / G16G / G17P) Gen1 RT compute shader with
    *    nir_intersect_ray_gen1_agx and nir->info.ray_queries == 0 must recover
    *    info.ray_traversal_depth_nonzero == true and compile within
    *    AGX3B_NUM_REGS (192 halves) using RT register-budget retries. */
   const enum agx_chip agx3b_chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(agx3b_chips); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_gen1_rt_budget");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.ray_queries = 0;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 4)),
                                   0x200000000ull);
      nir_def *live[24];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
         live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      }
      nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 1),
                                 nir_load_preamble(&b, 1, 64, .base = 12),
                                 nir_iadd_imm(&b, gid, 0x210000),
                                 nir_imm_int(&b, 0), .base = 123);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = nir_iadd(&b, sum, live[i]);
      nir_store_global(&b, sum, base, .write_mask = 1, .align_mul = 4);

      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = agx3b_chips[c];
      key.has_scratch = true;
      key.max_scratch_B = 4096;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_TRUE(part.info.uses_ray_traversal);
      EXPECT_TRUE(part.info.ray_traversal_depth_nonzero);
      EXPECT_LE(part.info.nr_gprs, (unsigned)AGX3B_NUM_REGS);
      EXPECT_LE(part.info.nr_gprs, AGX_AGX3B_RT_REGISTER_BUDGET);

      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. agx3c (G17C) and agx3d (G18G) RT compute shaders compile cleanly
    *    through RT register-budget retries within their register ceilings. */
   const struct {
      enum agx_chip chip;
      bool emit_agx3d;
      unsigned max_regs;
   } m5_m6[] = {
      {AGX_CHIP_G17C, false, AGX3C_NUM_REGS},
      {AGX_CHIP_G18G, true, AGX3D_NUM_REGS},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(m5_m6); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3cd_rt_budget");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *base = nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, gid, 4)),
                                   0x200000000ull);
      nir_def *live[24];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i) {
         live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, i * 4),
                                   .align_mul = 4);
      }
      nir_intersect_ray_agx(&b, nir_imm_int64(&b, 0x100),
                            nir_imm_int64(&b, 0x200),
                            nir_imm_int(&b, AGX3_RT_M5_QUERY_HEADER_INSTANCE),
                            nir_imm_int(&b, 0), gid);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = nir_iadd(&b, sum, live[i]);
      nir_store_global(&b, sum, base, .write_mask = 1, .align_mul = 4);

      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = m5_m6[c].chip;
      key.dev.emit_agx3d = m5_m6[c].emit_agx3d;
      key.has_scratch = true;
      key.max_scratch_B = 4096;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_TRUE(part.info.uses_ray_traversal);
      EXPECT_TRUE(part.info.ray_traversal_depth_nonzero);
      EXPECT_LE(part.info.nr_gprs, m5_m6[c].max_regs);

      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}

/* Non-dense (loose) sampled AGX3C compute shaders with optional_spills retry
 * occupancy rematerialization at the next tier without pressure-first
 * scheduling, while optional_spills=false, G18G (emit_agx3d), and pure
 * non-texture compute shaders stay untouched. */
TEST(SampledComputeRegisterCap, LooseSampledComputeRematGatesOnAgx3C)
{
   glsl_type_singleton_init_or_ref();

   auto build_loose_nir = [](bool with_tex) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loose sampled remat");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_u2u64(
         &b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      nir_def *addr =
         nir_iadd(&b, nir_imm_int64(&b, 0x10000), nir_imul_imm(&b, gid, 16));
      nir_def *cond_u32 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *cond = nir_ieq_imm(&b, cond_u32, 0);
      nir_def *base = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4),
                                      .align_mul = 4);
      nir_def *delta = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8),
                                       .align_mul = 4);
      nir_def *trip = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12),
                                      .align_mul = 4);

      nir_def *sels[12];
      for (unsigned i = 0; i < ARRAY_SIZE(sels); ++i) {
         nir_def *u_a =
            nir_load_preamble(&b, 1, 32, .base = (int)(16 + 2 * i));
         nir_def *u_b =
            nir_load_preamble(&b, 1, 32, .base = (int)(48 + 2 * i));
         sels[i] = nir_bcsel(&b, cond, u_a, u_b);
      }

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
      nir_variable *oi_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "oi");
      nir_store_var(&b, oi_var, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *oi = nir_load_var(&b, oi_var);
         nir_push_if(&b, nir_uge(&b, oi, trip));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_variable *ii_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "ii");
         nir_store_var(&b, ii_var, nir_imm_int(&b, 0), 1);

         nir_push_loop(&b);
         {
            nir_def *ii = nir_load_var(&b, ii_var);
            nir_push_if(&b, nir_uge(&b, ii, trip));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *tex_sum = nir_load_var(&b, acc_var);
            /* Single texture op (high ALU-to-tex ratio) so sampled_cap_dense
             * stays false and only m5_loose_tex_remat can lift the tier. */
            if (with_tex) {
               nir_def *texture =
                  nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
               nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
               tex->op = nir_texop_txf;
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
               tex->coord_components = 2;
               tex->dest_type = nir_type_float32;
               tex->src[0] = nir_tex_src_for_ssa(
                  nir_tex_src_backend1, nir_vec2(&b, ii, oi));
               tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                                 nir_imm_intN_t(&b, 0, 16));
               tex->src[2] =
                  nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture);
               nir_def_init(&tex->instr, &tex->def, 4, 32);
               nir_builder_instr_insert(&b, &tex->instr);
               tex_sum = nir_fadd(&b, tex_sum, nir_channel(&b, &tex->def, 0));
            }

            std::vector<nir_def *> vals(40);
            nir_def *prev = nir_fadd(&b, base, nir_u2f32(&b, ii));
            for (unsigned i = 0; i < vals.size(); ++i) {
               prev = nir_fadd(&b, prev, delta);
               vals[i] = prev;
            }
            for (int i = (int)vals.size() - 1; i >= 0; --i)
               tex_sum = nir_fadd(&b, nir_fmul_imm(&b, tex_sum, 1.5f), vals[i]);
            nir_store_var(&b, acc_var, tex_sum, 1);
            nir_store_var(&b, ii_var, nir_iadd_imm(&b, ii, 1), 1);
         }
         nir_pop_loop(&b, NULL);

         nir_def *outer_sum = nir_load_var(&b, acc_var);
         for (unsigned i = 0; i < ARRAY_SIZE(sels); ++i)
            outer_sum =
               nir_fadd(&b, nir_fmul_imm(&b, outer_sum, 1.5f), sels[i]);
         nir_store_var(&b, acc_var, outer_sum, 1);
         nir_store_var(&b, oi_var, nir_iadd_imm(&b, oi, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *final_val =
         nir_bcsel(&b, cond, nir_load_var(&b, acc_var),
                   nir_fneg(&b, nir_load_var(&b, acc_var)));
      nir_store_global(&b, final_val, addr, .align_mul = 4);

      if (with_tex) {
         if (!agx_nir_lower_g17p_indexed_samplers(b.shader, true))
            return (nir_shader *)NULL;
         NIR_PASS(_, b.shader, nir_shader_intrinsics_pass,
                  lower_test_descriptor_set, nir_metadata_control_flow, NULL);
      }
      agx_preprocess_nir(b.shader);
      return b.shader;
   };

   auto compile = [&](bool with_tex, bool opt_spills, bool emit_agx3d,
                      agx_shader_part *part) {
      nir_shader *nir = build_loose_nir(with_tex);
      ASSERT_NE(nir, nullptr);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = emit_agx3d ? AGX_CHIP_G18G : AGX_CHIP_G17C;
      key.dev.emit_agx3d = emit_agx3d;
      key.has_scratch = true;
      key.optional_spills = opt_spills;
      key.max_scratch_B = 4096;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, part))
         << agx_last_compile_refusal();
      ralloc_free(nir);
   };

   agx_shader_part base = {}, loose = {}, g18g_base = {}, g18g_opt = {},
                   notex_base = {}, notex_opt = {};
   ASSERT_NO_FATAL_FAILURE(compile(true, false, false, &base));
   ASSERT_NO_FATAL_FAILURE(compile(true, true, false, &loose));
   ASSERT_NO_FATAL_FAILURE(compile(true, false, true, &g18g_base));
   ASSERT_NO_FATAL_FAILURE(compile(true, true, true, &g18g_opt));
   ASSERT_NO_FATAL_FAILURE(compile(false, false, false, &notex_base));
   ASSERT_NO_FATAL_FAILURE(compile(false, true, false, &notex_opt));

   EXPECT_FALSE(base.info.sampled_cap_dense);
   EXPECT_FALSE(loose.info.sampled_cap_dense);
   EXPECT_EQ(loose.info.scratch_size, 0u);
   EXPECT_EQ(loose.info.stats.spills, 0u);
   EXPECT_EQ(loose.info.stats.fills, 0u);
   EXPECT_LE(loose.info.stats.texture_operations,
             base.info.stats.texture_operations);
   EXPECT_LE(loose.info.device_loads, base.info.device_loads);
   EXPECT_LE(loose.info.stats.carriers, base.info.stats.carriers);
   EXPECT_LE(loose.info.stats.cf_drains, base.info.stats.cf_drains);
   EXPECT_GT(agx_occupancy_for_register_count(loose.info.nr_gprs).max_threads,
             agx_occupancy_for_register_count(base.info.nr_gprs).max_threads);
   /* G18G and pure non-texture AGX3C compute must remain untouched. */
   EXPECT_EQ(g18g_opt.info.nr_gprs, g18g_base.info.nr_gprs);
   EXPECT_EQ(notex_opt.info.nr_gprs, notex_base.info.nr_gprs);

   free(base.binary);
   free(loose.binary);
   free(g18g_base.binary);
   free(g18g_opt.binary);
   free(notex_base.binary);
   free(notex_opt.binary);

   glsl_type_singleton_decref();
}

TEST(SampledComputeRegisterCap, Agx3NonTextureComputeRematLiftsTierZeroLoads)
{
   /* Non-texture AGX3 compute shader whose non-constant live demand sits
    * slightly above the 104-half (1024-thread) tier due to source-free
    * system-value ALU and source-covered pure ALU. With AGX3 remat-only
    * headroom + repeat enabled (and zero device_load eviction in remat_only),
    * both AGX3B and AGX3C must lift cleanly to 1024 threads with zero spills
    * and zero scratch. */
   glsl_type_singleton_init_or_ref();

   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C},
   };

   for (const auto &t : targets) {
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                        "agx3_ssbo_remat_lift");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_pack_64_2x32_split(
         &b, nir_load_preamble(&b, 1, 32, .base = 0),
         nir_load_preamble(&b, 1, 32, .base = 2));
      nir_def *off = nir_u2u64(&b, nir_ishl_imm(&b, gid, 2));
      nir_def *base = nir_load_global(&b, 1, 32, nir_iadd(&b, addr, off),
                                      .align_mul = 4);
      nir_def *delta =
         nir_load_global(&b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, addr, off), 4),
                         .align_mul = 4);

      /* System-value + preamble pure ALU trees and source-covered pure ALU
       * live across the high-pressure chain below. */
      nir_def *sr_alu[6];
      for (unsigned i = 0; i < ARRAY_SIZE(sr_alu); ++i) {
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)(8 + 2 * i));
         sr_alu[i] = nir_iadd(&b, gid, u);
      }
      nir_def *src_alu[6];
      for (unsigned i = 0; i < ARRAY_SIZE(src_alu); ++i) {
         nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)(24 + 2 * i));
         src_alu[i] = nir_fmul(&b, base, u);
      }

      /* 44 live non-rematerializable floats (88h) + 12 ALU values (24h) = 112h
       * peak without remat (> 104h, 896 threads). */
      nir_def *vals[44];
      nir_def *prev = nir_fadd(&b, base, delta);
      for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i) {
         prev = nir_fadd(&b, prev, delta);
         vals[i] = prev;
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (int i = (int)ARRAY_SIZE(vals) - 1; i >= 0; --i)
         acc = nir_fadd(&b, nir_fmul_imm(&b, acc, 1.25f), vals[i]);

      for (unsigned i = 0; i < ARRAY_SIZE(src_alu); ++i)
         acc = nir_fadd(&b, nir_fmul_imm(&b, acc, 1.5f), src_alu[i]);
      nir_def *iacc = nir_f2u32(&b, acc);
      for (unsigned i = 0; i < ARRAY_SIZE(sr_alu); ++i)
         iacc = nir_iadd(&b, iacc, sr_alu[i]);
      iacc = nir_iadd(&b, iacc, nir_f2u32(&b, base));

      nir_store_global(&b, iacc, nir_iadd(&b, addr, off), .align_mul = 4);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      key.dev.encoding = t.enc;
      key.dev.chip = t.chip;
      key.has_scratch = true;
      key.max_scratch_B = 4096;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << agx_last_compile_refusal();
      EXPECT_LE(part.info.nr_gprs, 104u);
      EXPECT_EQ(agx_occupancy_for_register_count(part.info.nr_gprs).max_threads,
                1024u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_LE(part.info.device_loads, 2u);

      free(part.binary);
      ralloc_free(b.shader);
   }

   glsl_type_singleton_decref();
}
