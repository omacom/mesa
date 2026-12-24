/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
#include "agx_test_check.h"
extern "C" {
#include "agx3_transcode.h"
#include "util/u_dynarray.h"
}

/* A cube sample gets its own CEM scratch: an undefined four-word vector it
 * reads, defined right before it, so RA places the scratch rather than the
 * packer stacking it above the allocation. */
static agx_instr *
cube_sample(agx_builder *b, enum agx_dim dim, enum agx_lod_mode lod)
{
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   return agx_texture_sample_to(b, agx_temp(b->shader, AGX_SIZE_16), coords,
                                agx_immediate(0), agx_immediate(0),
                                agx_immediate(0), agx_immediate(0),
                                agx_null(), dim, lod, 0xf, false, false, false,
                                AGX_GATHER_NONE, false);
}

TEST(AGX3CubeScratch, CubeSamplesReadAnUndefinedScratchVector)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   cube_sample(b, AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_AUTO_LOD);
   cube_sample(b, AGX_DIM_CUBE, AGX_LOD_MODE_AUTO_LOD);
   /* The bias with minimum keeps the shared scratch and the capped file. */
   cube_sample(b, AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_AUTO_LOD_BIAS_MIN);
   cube_sample(b, AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD);

   ASSERT_TRUE(agx3_reserve_cube_scratch(b->shader));

   agx_instr *collect = NULL;
   unsigned samples = 0, own = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_COLLECT) {
         collect = I;
         continue;
      }
      ASSERT_EQ(I->op, AGX_OPCODE_TEXTURE_SAMPLE);
      ++samples;
      const bool expect_own = (I->dim == AGX_DIM_CUBE ||
                               I->dim == AGX_DIM_CUBE_ARRAY) &&
                              I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS_MIN;
      if (!expect_own) {
         EXPECT_EQ(I->nr_srcs, 6u);
         continue;
      }
      ++own;
      ASSERT_EQ(I->nr_srcs, 7u);
      ASSERT_NE(collect, nullptr);
      EXPECT_EQ(collect->dest[0].value, I->src[6].value);
      EXPECT_EQ(agx_index_size_16(I->src[6]), 8u);
      ASSERT_EQ(collect->nr_srcs, 4u);
      agx_foreach_src(collect, s)
         EXPECT_EQ(collect->src[s].type, AGX_INDEX_UNDEF);
      collect = NULL;
   }
   EXPECT_EQ(samples, 4u);
   EXPECT_EQ(own, 2u);

   /* RA may be retried after a failed allocation: no second scratch. */
   EXPECT_FALSE(agx3_reserve_cube_scratch(b->shader));
   ralloc_free(mem);
}

/* A cube sample that reads its scratch is valid IR: the scratch source is
 * four words wide. agx_validate checks only in builds with assertions. */
TEST(AGX3CubeScratch, ScratchSourceValidates)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   for (unsigned array = 0; array < 2; ++array) {
      const unsigned comps = 3 + array;
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, comps);
      agx_instr *collect = agx_collect_to(b, coords, comps);
      agx_foreach_src(collect, c)
         collect->src[c] = agx_undef(AGX_SIZE_32);
      agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_16, 4), coords,
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            array ? AGX_DIM_CUBE_ARRAY : AGX_DIM_CUBE,
                            AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                            AGX_GATHER_NONE, false);
   }
   agx_validate(b->shader, "cube sample test shader");
   ASSERT_TRUE(agx3_reserve_cube_scratch(b->shader));
   agx_validate(b->shader, "cube-array scratch");
   ralloc_free(mem);
}

/* On AGX3C, cube sampling reserves halves 8..15 for the low CEM scratch bank.
 * Linked shaders may preload ABI inputs in halves 8..15 and keep them live
 * across a cube sample; RA must evict those preloads out of 8..15 at entry so
 * CEM cannot clobber them. */
TEST(AGX3CubeScratch, Agx3cEvictsPreloadsOutOfLowCemBank)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   agx_index p4 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index p6 = agx_preload(b, agx_register(12, AGX_SIZE_32));

   agx_index c_vals[3];
   for (unsigned c = 0; c < 3; ++c)
      c_vals[c] = agx_mov_imm(b, 32, 0x3f800000);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(b, coords, 3);
   for (unsigned c = 0; c < 3; ++c)
      collect->src[c] = c_vals[c];

   agx_index sampled = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, sampled, coords, agx_immediate(0),
                         agx_immediate(0), agx_uniform(0, AGX_SIZE_64),
                         agx_uniform(4, AGX_SIZE_64), agx_null(), AGX_DIM_CUBE,
                         AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   agx_instr *split = agx_split(b, 4, sampled);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index sum = agx_iadd(b, p4, p6, 0);
   agx_instr *final_add = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      sum, split->dest[0], 0);
   agx_export(b, final_add->dest[0], 16);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ASSERT_TRUE(b->shader->agx3_cem_low_scratch);
   agx_validate(b->shader, "agx3c cem preload eviction");

   /* After the entry eviction moves, the live operands consumed after the cube
    * sample must not sit in halves 8..15. */
   bool saw_sum = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_IADD && I->src[0].type == AGX_INDEX_REGISTER &&
          I->src[1].type == AGX_INDEX_REGISTER) {
         saw_sum = true;
         EXPECT_GE(I->src[0].value, 16u);
         EXPECT_GE(I->src[1].value, 16u);
      }
   }
   EXPECT_TRUE(saw_sum);
   ralloc_free(mem);
}

static agx_builder *
build_agx3b_cube_pressure_shader(void *mem, agx_shader_key *key,
                                 agx_shader_info *out, enum agx_dim dim,
                                 enum agx_lod_mode lod_mode, bool reg_lod,
                                 unsigned nr_live_words)
{
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G17P;
   key->has_scratch = true;
   key->optional_spills = true;
   *out = {};

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = key;
   b->shader->out = out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   agx_index base = agx_uniform(0, AGX_SIZE_64);
   agx_index live[160];
   CHECK(nr_live_words <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < nr_live_words; ++i) {
      live[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, live[i], base, agx_immediate(i), AGX_FORMAT_I32,
                         0x1, 0, false);
   }

   const unsigned comps = dim == AGX_DIM_CUBE_ARRAY ? 4 : 3;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, comps);
   agx_instr *collect = agx_collect_to(b, coords, comps);
   for (unsigned c = 0; c < comps; ++c)
      collect->src[c] = live[c];

   agx_index lod = reg_lod ? agx_mov_imm(b, 16, 0x3c00) : agx_immediate(0);
   agx_index sampled = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, sampled, coords, lod, agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(), dim,
                         lod_mode, 0xf, false, false, false, AGX_GATHER_NONE,
                         false);
   agx_instr *split = agx_split(b, 4, sampled);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index acc = split->dest[0];
   for (unsigned i = 0; i < nr_live_words; ++i)
      acc = agx_iadd(b, acc, live[i], 0);
   agx_device_store(b, acc, base, agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                    false);
   agx_stop(b);

   EXPECT_TRUE(agx3_reserve_cube_scratch(b->shader));
   return b;
}

TEST(AGX3CubeScratch, Agx3bOwnScratchHardwareAndOptionalBudgets)
{
   /* Plain cube with own scratch needs nothing above the allocation: full
    * 192-half hardware budget, bypassing the optional 184-half cap directly
    * when demand far exceeds it (no wasted double-compile). */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info out;
      agx_builder *b = build_agx3b_cube_pressure_shader(
         mem, &key, &out, AGX_DIM_CUBE, AGX_LOD_MODE_LOD_MIN, false, 120);
      EXPECT_EQ(agx3_register_budget(b->shader), (unsigned)AGX3B_NUM_REGS);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_FALSE(b->shader->sampled_cap_applied);
      EXPECT_GT(b->shader->max_reg, 175u);
      EXPECT_LT(b->shader->max_reg, (unsigned)AGX3B_NUM_REGS);
      agx_validate(b->shader, "agx3b high-pressure plain cube");
      ralloc_free(mem);
   }

   /* Own-scratch cube-array with register LOD reuses cem_scratch[1] for its
    * packed layer word, so nothing sits above the allocation: full 192-half
    * hardware budget, matching plain cube. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info out;
      agx_builder *b = build_agx3b_cube_pressure_shader(
         mem, &key, &out, AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_LOD_MIN, true, 120);
      EXPECT_EQ(agx3_register_budget(b->shader), (unsigned)AGX3B_NUM_REGS);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_FALSE(b->shader->sampled_cap_applied);
      EXPECT_GT(b->shader->max_reg, 183u);
      EXPECT_LT(b->shader->max_reg, (unsigned)AGX3B_NUM_REGS);
      agx_validate(b->shader, "agx3b high-pressure cube array");
      ralloc_free(mem);
   }

   /* Moderate-pressure own-scratch cube-array with register LOD (demand <=
    * 184 + 24) retains the optional 184-half cap (keeping total <= 184 for
    * 576 threads with zero ms_array_scratch bump). */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info out;
      agx_builder *b = build_agx3b_cube_pressure_shader(
         mem, &key, &out, AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_LOD_MIN, true, 84);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_TRUE(b->shader->sampled_cap_applied);
      EXPECT_LT(b->shader->max_reg, (unsigned)(AGX3B_NUM_REGS - 8));
      agx_validate(b->shader, "agx3b moderate-pressure cube array");
      ralloc_free(mem);
   }

   /* Plain cube with own scratch combined with a runtime-offset 2D-array sample
    * still reserves headroom for ms_array_scratch (<= 184 halves) so
    * agx3_pack_binary does not overflow half 190. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info out;
      agx_builder *b = build_agx3b_cube_pressure_shader(
         mem, &key, &out, AGX_DIM_CUBE, AGX_LOD_MODE_LOD_MIN, false, 120);
      agx_block *blk = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_instr *stop_i = list_last_entry(&blk->instructions, agx_instr, link);
      b->cursor = agx_before_instr(stop_i);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *col = agx_collect_to(b, coords, 3);
      for (unsigned c = 0; c < 3; ++c)
         col->src[c] = agx_undef(AGX_SIZE_32);
      agx_index off = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_imm_to(b, off, 0);
      agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, dst, coords, agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), off,
                            AGX_DIM_2D_ARRAY, AGX_LOD_MODE_LOD_MIN, 0xf,
                            true, false, false, AGX_GATHER_NONE, false);
      EXPECT_EQ(agx3_register_budget(b->shader), (unsigned)(AGX3B_NUM_REGS - 8));
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_LT(b->shader->max_reg, (unsigned)(AGX3B_NUM_REGS - 8));
      agx_validate(b->shader, "agx3b cube plus 2d-array offset");
      ralloc_free(mem);
   }
}

/* On G18G (AGX3D), 2D multisample-array loads need four scratch halves below
 * half 128 for normalized layer and 32-bit sample staging. Reserving the
 * AGX3C low scratch bank lets high-pressure shaders keep the full register
 * file while still packing and transcoding cleanly. */
TEST(AGX3CubeScratch, G18GMsArrayUsesLowScratchUnderHighPressure)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index p4 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index p6 = agx_preload(b, agx_register(12, AGX_SIZE_32));

   /* Push live register pressure above half 128 across the MS-array load. */
   const unsigned nr_live = 72;
   agx_index live[72];
   for (unsigned i = 0; i < nr_live; ++i)
      live[i] = agx_iadd(b, p4, agx_immediate(i + 1), 0);

   agx_index c_vals[3];
   for (unsigned c = 0; c < 3; ++c)
      c_vals[c] = agx_mov_imm(b, 32, c);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(b, coords, 3);
   for (unsigned c = 0; c < 3; ++c)
      collect->src[c] = c_vals[c];

   agx_index loaded = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, loaded, coords, agx_immediate(0),
                       agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       agx_immediate(0), agx_null(), AGX_DIM_2D_MS_ARRAY,
                       AGX_LOD_MODE_AUTO_LOD, 0xf, false, false);
   agx_instr *split = agx_split(b, 4, loaded);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index acc = agx_iadd(b, p4, p6, 0);
   acc = agx_iadd(b, acc, split->dest[0], 0);
   for (unsigned i = 0; i < nr_live; ++i)
      acc = agx_iadd(b, acc, live[i], 0);
   agx_export(b, acc, 16);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ASSERT_TRUE(b->shader->agx3_cem_low_scratch);
   EXPECT_GE(b->shader->max_reg, 128u);
   agx_validate(b->shader, "g18g ms-array high pressure");
   agx_lower_pseudo(b->shader);

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "G18G MS-array pack failed: " << agx3_last_pack_refusal();
   const char *why = NULL;
   unsigned fail_off = 0;
   EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
      << "G18G MS-array transcode failed: " << (why ? why : "?");
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

TEST(Agx3CubeScratch, Agx3cOwnCubeScratchAvoidsGlobalReserveAndPacksHighPressure)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   /* Push live register pressure above half 128 across the cube sample so
    * RA must place own CEM scratch (src[6]) below half 128 via texture_gpr. */
   const unsigned nr_live = 72;
   agx_index live[72];
   for (unsigned i = 0; i < nr_live; ++i)
      live[i] = agx_iadd(b, base, agx_immediate(i + 1), 0);

   agx_index c_vals[3];
   for (unsigned c = 0; c < 3; ++c)
      c_vals[c] = agx_mov_imm(b, 32, c);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(b, coords, 3);
   for (unsigned c = 0; c < 3; ++c)
      collect->src[c] = c_vals[c];

   agx_index sampled = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, sampled, coords, agx_immediate(0),
                         agx_immediate(0), agx_uniform(0, AGX_SIZE_64),
                         agx_uniform(4, AGX_SIZE_64), agx_null(), AGX_DIM_CUBE,
                         AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   agx_instr *split = agx_split(b, 4, sampled);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index acc = split->dest[0];
   for (unsigned i = 0; i < nr_live; ++i)
      acc = agx_iadd(b, acc, live[i], 0);
   agx_export(b, acc, 16);
   agx_stop(b);

   ASSERT_TRUE(agx3_reserve_cube_scratch(b->shader));
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_FALSE(b->shader->agx3_cem_low_scratch);
   EXPECT_GE(b->shader->max_reg, 128u);

   bool saw_own = false;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_CUBE) {
         ASSERT_EQ(I->nr_srcs, 7u);
         ASSERT_EQ(I->src[6].type, AGX_INDEX_REGISTER);
         EXPECT_LE(I->src[6].value + 8u, 128u);
         saw_own = true;
      }
   }
   ASSERT_TRUE(saw_own);

   agx_validate(b->shader, "agx3c own cube scratch high pressure");
   agx_lower_pseudo(b->shader);

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "AGX3C own cube scratch pack failed: " << agx3_last_pack_refusal();
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

TEST(Agx3CubeScratch, Agx3cCubeArrayRegisterLodKeepsSharedScratch)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index c_vals[4];
   for (unsigned c = 0; c < 4; ++c)
      c_vals[c] = agx_mov_imm(b, 32, c);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *collect = agx_collect_to(b, coords, 4);
   for (unsigned c = 0; c < 4; ++c)
      collect->src[c] = c_vals[c];
   agx_index lod = agx_mov_imm(b, 16, 0x3c00);

   agx_index sampled = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, sampled, coords, lod,
                         agx_immediate(0), agx_uniform(0, AGX_SIZE_64),
                         agx_uniform(4, AGX_SIZE_64), agx_null(), AGX_DIM_CUBE_ARRAY,
                         AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   agx_instr *split = agx_split(b, 4, sampled);
   for (unsigned c = 0; c < 4; ++c)
      split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   agx_export(b, split->dest[0], 16);
   agx_stop(b);

   ASSERT_TRUE(agx3_reserve_cube_scratch(b->shader));
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_TRUE(b->shader->agx3_cem_low_scratch);
   agx_validate(b->shader, "agx3c cube array reg lod");
   agx_lower_pseudo(b->shader);

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
      << "AGX3C cube array reg lod pack failed: " << agx3_last_pack_refusal();
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

/* On AGX3B, cube-array register-LOD coordinate vectors carry tex_low128 so
 * coords + 6 stays within the 7-bit layer register field of
 * agx3_tex_stage_cube_array_lod(). Verify RA preserves that bound across
 * register shuffling when live demand exceeds half 128 and an intervening
 * low-bank-constrained sample forces eviction from the low 128 halves. */
TEST(Agx3CubeScratch, Agx3bCubeArrayRegisterLodPreservesLow128UnderPressure)
{
   for (agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      agx_shader_info out = {};
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;

      agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

      /* Define cube-array coordinates early so they occupy the low bank
       * before high pressure and intervening low-bank destinations arrive. */
      agx_index c_vals[4];
      for (unsigned c = 0; c < 4; ++c)
         c_vals[c] = agx_iadd(b, base, agx_immediate(c), 0);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *collect = agx_collect_to(b, coords, 4);
      for (unsigned c = 0; c < 4; ++c)
         collect->src[c] = c_vals[c];
      agx_index lod = agx_mov_imm(b, 16, 0x3c00);

      /* Fill > 128 halves with live scalars across the samples. */
      const unsigned nr_live = 72;
      agx_index live[72];
      for (unsigned i = 0; i < nr_live; ++i)
         live[i] = agx_iadd(b, base, agx_immediate(i + 8), 0);

      /* Emit an intervening 2D texture sample whose vec4 destination is
       * constrained below half 128, forcing low-bank eviction while coords
       * remains live. */
      agx_index c2_vals[2] = {base, live[0]};
      agx_index coords2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col2 = agx_collect_to(b, coords2, 2);
      col2->src[0] = c2_vals[0];
      col2->src[1] = c2_vals[1];
      agx_index tex2d = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, tex2d, coords2, agx_immediate(0),
                            agx_immediate(0), agx_uniform(0, AGX_SIZE_64),
                            agx_uniform(4, AGX_SIZE_64), agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *split2 = agx_split(b, 4, tex2d);
      for (unsigned c = 0; c < 4; ++c)
         split2->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index sampled = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, sampled, coords, lod, agx_immediate(0),
                            agx_uniform(0, AGX_SIZE_64),
                            agx_uniform(4, AGX_SIZE_64), agx_null(),
                            AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_LOD_MIN, 0xf,
                            false, false, false, AGX_GATHER_NONE, false);
      agx_instr *split = agx_split(b, 4, sampled);
      for (unsigned c = 0; c < 4; ++c)
         split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index acc = agx_iadd(b, split->dest[0], split2->dest[0], 0);
      for (unsigned i = 0; i < nr_live; ++i)
         acc = agx_iadd(b, acc, live[i], 0);
      agx_export(b, acc, 16);
      agx_stop(b);

      ASSERT_TRUE(agx3_reserve_cube_scratch(b->shader));
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed) << "chip " << chip;
      EXPECT_GE(b->shader->max_reg, 128u) << "chip " << chip;

      bool saw_cube_array = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
             I->dim == AGX_DIM_CUBE_ARRAY) {
            ASSERT_EQ(I->src[0].type, AGX_INDEX_REGISTER);
            EXPECT_LE(I->src[0].value + 8u, 128u) << "chip " << chip;
            saw_cube_array = true;
         }
      }
      ASSERT_TRUE(saw_cube_array);

      agx_validate(b->shader, "agx3b cube array reg lod high pressure");
      agx_lower_pseudo(b->shader);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "chip " << chip << " pack failed: " << agx3_last_pack_refusal();
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }
}

/* Own-scratch AGX3B cube-array register-LOD samples reuse cem_scratch[1] for
 * their packed layer word: packing must succeed up to max_reg = 191 with zero
 * ms_array_scratch bump, keep max_reg = 183 inside the 576-thread occupancy
 * tier (<= 184 halves), and still allocate ms_array_scratch safely when a
 * cube-array register-LOD sample has no own scratch. */
TEST(Agx3CubeScratch, Agx3bCubeArrayOwnScratchReusesCemScratchForPackedLayer)
{
   /* 1. Own-scratch cube-array register-LOD at max_reg = 191 and max_reg = 183:
    * both pack cleanly without bumping ctx->max_reg. */
   for (unsigned high_reg : {182u, 190u}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      agx_shader_info out = {};
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;

      agx_index coords = agx_register(0, AGX_SIZE_32);
      coords.channels_m1 = 3;
      agx_index lod = agx_register(8, AGX_SIZE_16);
      agx_index own = agx_register(16, AGX_SIZE_32);
      own.channels_m1 = 3;
      agx_index dst = agx_register(24, AGX_SIZE_32);
      dst.channels_m1 = 3;

      agx_instr *samp = agx_alloc_instr(b, AGX_OPCODE_TEXTURE_SAMPLE, 1, 7);
      samp->dest[0] = dst;
      samp->src[0] = coords;
      samp->src[1] = lod;
      samp->src[2] = agx_immediate(0);
      samp->src[3] = agx_immediate(0);
      samp->src[4] = agx_immediate(0);
      samp->src[5] = agx_null();
      samp->src[6] = own;
      samp->dim = AGX_DIM_CUBE_ARRAY;
      samp->lod_mode = AGX_LOD_MODE_LOD_MIN;
      samp->mask = 0xf;
      agx_builder_insert(&b->cursor, samp);

      /* Pin observed_max_reg to high_reg + 1 (183 or 191). */
      agx_mov_imm_to(b, agx_register(high_reg, AGX_SIZE_32), 1);
      agx_stop(b);
      b->shader->max_reg = high_reg + 1;

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "high_reg=" << high_reg
         << " pack failed: " << agx3_last_pack_refusal();
      EXPECT_EQ(b->shader->max_reg, high_reg + 1);
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }

   /* 2. Non-own-scratch cube-array register-LOD (6 sources) still allocates
    * both shared CEM scratch and ms_array_scratch above observed_max_reg. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      agx_shader_info out = {};
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = &out;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;

      agx_index coords = agx_register(0, AGX_SIZE_32);
      coords.channels_m1 = 3;
      agx_index lod = agx_register(8, AGX_SIZE_16);
      agx_index dst = agx_register(16, AGX_SIZE_32);
      dst.channels_m1 = 3;

      agx_texture_sample_to(b, dst, coords, lod, agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_LOD_MIN, 0xf,
                            false, false, false, AGX_GATHER_NONE, false);
      agx_mov_imm_to(b, agx_register(90, AGX_SIZE_32), 1);
      agx_stop(b);
      b->shader->max_reg = 91;

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
         << "non-own-scratch pack failed: " << agx3_last_pack_refusal();
      /* Shared CEM scratch occupies 92..99, ms_array_scratch occupies 100..101. */
      EXPECT_GE(b->shader->max_reg, 101u);
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }
}

/* On AGX3C, agx_ra() scans instructions for cube samples needing shared CEM
 * low scratch. Non-sample instructions (such as 0-source MOV_IMM whose union
 * immediate aliases AGX_LOD_MODE_LOD_MIN / AGX_LOD_MODE_AUTO_LOD_BIAS) must
 * not have texture-only fields or src[1] read before checking the opcode. */
TEST(Agx3CubeScratch, Agx3cScanIgnoresNonSampleImmediateAliasingLodMode)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = &out;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index a = agx_mov_imm(b, 32, AGX_LOD_MODE_AUTO_LOD_BIAS);
   agx_index c = agx_mov_imm(b, 32, AGX_LOD_MODE_LOD_MIN);
   agx_index d = agx_mov_imm(b, 32, AGX_LOD_MODE_AUTO_LOD_BIAS_MIN);
   agx_index sum = agx_iadd(b, agx_iadd(b, a, c, 0), d, 0);
   agx_export(b, sum, 16);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_FALSE(b->shader->agx3_cem_low_scratch);
   agx_validate(b->shader, "agx3c non-sample lod_mode alias");
   ralloc_free(mem);
}
