/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx3_local_tps_core.h"
#include "agx3_mem_core.h"
#include "agx3_tex_core.h"
#include "agx_compile.h"
#include "util/half_float.h"
}

static agx_builder *
make_agx3c_cs_builder(void *mem, agx_shader_key *key, agx_shader_info *info)
{
   agx_builder *b = agx_test_builder(mem);
   memset(key, 0, sizeof(*key));
   memset(info, 0, sizeof(*info));
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key->dev.chip = AGX_CHIP_G17S;
   b->shader->key = key;
   b->shader->out = info;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   return b;
}

TEST(DceDeviceLoad, NarrowsTrailingDeadChannelsAndEncodes)
{
   const struct {
      enum agx_format fmt;
      enum agx_size sz;
      enum agx3_mem_width w;
      unsigned orig_n;
      unsigned live_mask; /* bitmask of live split dests */
      unsigned exp_n;
      unsigned exp_mask;
   } cases[] = {
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x7, 3, 0x7},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x3, 2, 0x3},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x1, 1, 0x1},
      /* Internal dead channel (.y) + dead trailing (.w) -> contiguous xyz. */
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x5, 3, 0x7},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 3, 0x3, 2, 0x3},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 4, 0x7, 3, 0x7},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 4, 0x1, 1, 0x1},
   };

   for (const auto &tc : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, tc.sz, tc.orig_n);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            tc.fmt, BITFIELD_MASK(tc.orig_n), 2, false);
      agx_instr *sp = agx_split(b, tc.orig_n, vec);
      for (unsigned i = 0; i < tc.orig_n; ++i) {
         sp->dest[i] = agx_temp(ctx, tc.sz);
         if (tc.live_mask & (1u << i))
            agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);

      EXPECT_EQ(ld->mask, tc.exp_mask);
      EXPECT_EQ(agx_channels(ld->dest[0]), tc.exp_n);
      EXPECT_EQ(sp->nr_dests, tc.exp_n);
      EXPECT_EQ(agx_channels(sp->src[0]), tc.exp_n);
      agx_validate(ctx, "dce narrow device_load");

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);

      /* Verify resulting mask is natively encodable on AGX3B and AGX3C. */
      struct agx3_mem_desc desc = {};
      desc.data = ld->dest[0].value;
      desc.width = tc.w;
      desc.mask = ld->mask;
      desc.shift = ld->shift + tc.w;
      desc.base_is_uniform = true;
      desc.base = 0;
      desc.idx_kind = AGX3_MEM_IDX_IMM;
      desc.byte_off = 0;
      desc.slot = 1;
      uint8_t out[AGX3_MEM_MAX_LENGTH];
      uint8_t len = 0;
      EXPECT_TRUE(agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3C, &desc, out, &len));
      EXPECT_TRUE(agx3_mem_encode_load(AGX_ISA_ENCODING_AGX3B, &desc, out, &len));

      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, NegativeCasesRemainUntouched)
{
   /* 1. All channels live -> stays xyzw. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
         agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(agx_channels(ld->dest[0]), 4u);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 2. Coherent load -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, true);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 3. Non-contiguous input mask (0x5) -> never touched. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0x5, 0, false);
      agx_instr *sp = agx_split(b, 2, vec);
      sp->dest[0] = agx_temp(ctx, AGX_SIZE_32);
      sp->dest[1] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0x5u);
      EXPECT_EQ(sp->nr_dests, 2u);
      ralloc_free(mem);
   }

   /* 4. Non-split second use of vector -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);
      agx_unit_test(b, vec);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* 5. Partial == false -> never narrowed. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld =
         agx_device_load_to(b, vec, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                            AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, false);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, NarrowsLocalLoadTrailingDeadChannelsAndEncodes)
{
   const struct {
      enum agx_format fmt;
      enum agx_size sz;
      enum agx3_mem_width w;
      unsigned orig_n;
      unsigned live_mask;
      unsigned exp_n;
      unsigned exp_mask;
   } cases[] = {
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x7, 3, 0x7},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x3, 2, 0x3},
      {AGX_FORMAT_I32, AGX_SIZE_32, AGX3_MEM_W32, 4, 0x1, 1, 0x1},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 4, 0x3, 2, 0x3},
      {AGX_FORMAT_I16, AGX_SIZE_16, AGX3_MEM_W16, 3, 0x1, 1, 0x1},
   };

   for (const auto &tc : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index base = agx_mov_imm(b, 16, 0);
      agx_index vec = agx_vec_temp(ctx, tc.sz, tc.orig_n);
      agx_instr *ld =
         agx_local_load_to(b, vec, base, agx_immediate(0), tc.fmt,
                           BITFIELD_MASK(tc.orig_n));
      agx_instr *sp = agx_split(b, tc.orig_n, vec);
      for (unsigned i = 0; i < tc.orig_n; ++i) {
         sp->dest[i] = agx_temp(ctx, tc.sz);
         if (tc.live_mask & (1u << i))
            agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);

      EXPECT_EQ(ld->mask, tc.exp_mask);
      EXPECT_EQ(agx_channels(ld->dest[0]), tc.exp_n);
      EXPECT_EQ(sp->nr_dests, tc.exp_n);
      EXPECT_EQ(agx_channels(sp->src[0]), tc.exp_n);
      agx_validate(ctx, "dce narrow local_load");

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);

      struct agx3_local_desc desc = {};
      desc.data = ld->dest[0].value;
      desc.width = tc.w;
      desc.mask = ld->mask;
      desc.shift = tc.w;
      desc.base_kind = AGX3_LOCAL_BASE_IMMEDIATE;
      desc.base = 0;
      desc.index_immediate = true;
      desc.slot = 1;
      uint8_t out[AGX3_LOCAL_TPS_MAX_LENGTH];
      uint8_t len = 0;
      EXPECT_TRUE(agx3_local_encode_load(AGX_ISA_ENCODING_AGX3B, &desc, out, &len));
      EXPECT_TRUE(agx3_local_encode_load(AGX_ISA_ENCODING_AGX3C, &desc, out, &len));

      ralloc_free(mem);
   }

   /* Packed local_load must remain untouched. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index base = agx_mov_imm(b, 16, 0);
      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_16, 4);
      agx_instr *ld =
         agx_local_load_to(b, vec, base, agx_immediate(0), AGX_FORMAT_I8, 0xf);
      ld->memory_is_packed = true;
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_16);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, NarrowsAgx3TextureSampleAndLoadAndGuardsNegatives)
{
   /* 1. AGX3B (G16G) and non-G18G AGX3C (G17S) TEXTURE_SAMPLE narrow 0xf -> 0x7/0x3/0x1. */
   const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17S};
   const enum agx_isa_encoding encs[] = {AGX_ISA_ENCODING_AGX3B,
                                         AGX_ISA_ENCODING_AGX3C};
   const unsigned live_masks[] = {0x7, 0x3, 0x1};
   const unsigned exp_ns[] = {3, 2, 1};

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      for (unsigned mi = 0; mi < ARRAY_SIZE(live_masks); ++mi) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key;
         agx_shader_info info;
         agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
         key.dev.chip = chips[ci];
         key.dev.encoding = encs[ci];
         agx_context *ctx = b->shader;

         agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_index cx = agx_mov_imm(b, 32, 0);
         agx_index cy = agx_mov_imm(b, 32, 0);
         agx_instr *col = agx_collect_to(b, coord, 2); col->src[0] = cx; col->src[1] = cy;

         agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_instr *tex = agx_texture_sample_to(
            b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
            agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
            0xf, false, false, false, AGX_GATHER_NONE, false);
         agx_instr *sp = agx_split(b, 4, vec);
         for (unsigned i = 0; i < 4; ++i) {
            sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
            if (live_masks[mi] & (1u << i))
               agx_unit_test(b, sp->dest[i]);
         }

         agx_dce(ctx, true);

         EXPECT_EQ(tex->mask, live_masks[mi]);
         EXPECT_EQ(agx_channels(tex->dest[0]), exp_ns[mi]);
         EXPECT_EQ(sp->nr_dests, exp_ns[mi]);
         EXPECT_EQ(agx_channels(sp->src[0]), exp_ns[mi]);
         EXPECT_EQ(agx_index_size_16(tex->dest[0]), exp_ns[mi] * 2u);
         agx_validate(ctx, "dce narrow texture_sample");

         agx_ra(ctx);
         ASSERT_FALSE(ctx->ra_failed);

         struct agx3_tex_sample_desc desc = {};
         desc.dest = tex->dest[0].value;
         desc.coord = 0;
         desc.width = AGX3_TEX_W32;
         desc.mask = tex->mask;
         desc.lod = AGX3_TEX_LOD_AUTO;
         desc.slot = 1;
         uint8_t out[AGX3_TEX_MAX_LENGTH];
         uint8_t len = 0;
         EXPECT_TRUE(agx3_tex_encode_sample(encs[ci], &desc, out, &len));

         ralloc_free(mem);
      }
   }

   /* 2. AGX3B TEXTURE_LOAD narrows; AGX3C TEXTURE_LOAD and G18G/AGX2/sparse/
    *    gather/shadow/16-bit TEXTURE_SAMPLE stay untouched. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2); col->src[0] = cx; col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld = agx_texture_load_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);
      agx_unit_test(b, sp->dest[1]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0x3u);
      EXPECT_EQ(agx_channels(ld->dest[0]), 2u);
      EXPECT_EQ(sp->nr_dests, 2u);
      agx_validate(ctx, "dce narrow agx3b texture_load");

      struct agx3_tex_fetch_desc fdesc = {};
      fdesc.dest = 0;
      fdesc.coord = 0;
      fdesc.width = AGX3_TEX_W32;
      fdesc.mask = ld->mask;
      fdesc.slot = 1;
      uint8_t out[AGX3_TEX_MAX_LENGTH];
      uint8_t len = 0;
      EXPECT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3B, &fdesc, out, &len));
      ralloc_free(mem);
   }

   /* AGX3C TEXTURE_LOAD must NOT narrow (M5 fetch restricts non-15 masks). */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2); col->src[0] = cx; col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld = agx_texture_load_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);
      agx_unit_test(b, sp->dest[1]);

      agx_dce(ctx, true);
      EXPECT_EQ(ld->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }

   /* G18G TEXTURE_SAMPLE must NOT narrow. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      ASSERT_TRUE(agx_is_g18g(&key.dev));
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2); col->src[0] = cx; col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[0]);

      agx_dce(ctx, true);
      EXPECT_EQ(tex->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, CompactConstantsStackAndHeapBitsets)
{
   /* Exercise both <=4096 stack path and >4096 heap BITSET_CALLOC path. */
   const unsigned base_allocs[] = {0, 4200};
   for (unsigned base : base_allocs) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;
      if (base)
         ctx->alloc = base;

      agx_index c = agx_mov_imm(b, 32, fui(1.5f));
      agx_index x = agx_temp(ctx, AGX_SIZE_32);
      agx_mov_imm_to(b, x, fui(2.0f));
      agx_index sum = agx_fadd(b, x, c);
      agx_unit_test(b, sum);

      agx_opt_compact_constants(ctx);
      agx_dce(ctx, true);

      bool found_f16_const = false;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].value == c.value) {
            EXPECT_EQ(I->dest[0].size, AGX_SIZE_16);
            EXPECT_EQ(I->imm, _mesa_float_to_half(1.5f));
            found_f16_const = true;
         }
      }
      EXPECT_TRUE(found_f16_const);
      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, CompactsSparseTextureSampleMasks)
{
   const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17S};
   const enum agx_isa_encoding encs[] = {AGX_ISA_ENCODING_AGX3B,
                                         AGX_ISA_ENCODING_AGX3C};
   const struct {
      unsigned orig_mask;
      unsigned live_packed; /* bitmask of live SPLIT outputs */
      unsigned exp_mask;
      unsigned exp_n;
   } cases[] = {
      /* .w only -> 0x8 (1 GPR instead of 4) */
      {0xf, 0x8, 0x8, 1},
      /* .g only -> 0x2 (1 GPR instead of 4) */
      {0xf, 0x2, 0x2, 1},
      /* .gb (ORM roughness/metallic) -> 0x6 (2 GPRs instead of 3/4) */
      {0xf, 0x6, 0x6, 2},
      /* .rb -> 0x5 (2 GPRs instead of 3/4) */
      {0xf, 0x5, 0x5, 2},
      /* .ba -> 0xc (2 GPRs instead of 4) */
      {0xf, 0xc, 0xc, 2},
      /* Already-sparse .rba (0xd, 3 packed chans) losing .r -> .ba (0xc) */
      {0xd, 0x6, 0xc, 2},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      for (const auto &tc : cases) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key;
         agx_shader_info info;
         agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
         key.dev.chip = chips[ci];
         key.dev.encoding = encs[ci];
         agx_context *ctx = b->shader;

         const unsigned orig_n = util_bitcount(tc.orig_mask);
         agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
         agx_index cx = agx_mov_imm(b, 32, 0);
         agx_index cy = agx_mov_imm(b, 32, 0);
         agx_instr *col = agx_collect_to(b, coord, 2);
         col->src[0] = cx;
         col->src[1] = cy;

         agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, orig_n);
         agx_instr *tex = agx_texture_sample_to(
            b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
            agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
            tc.orig_mask, false, false, false, AGX_GATHER_NONE, false);
         agx_instr *sp = agx_split(b, orig_n, vec);
         agx_index live_defs[4] = {};
         unsigned n_live = 0;
         for (unsigned i = 0; i < orig_n; ++i) {
            sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
            if (tc.live_packed & (1u << i)) {
               live_defs[n_live++] = sp->dest[i];
               agx_unit_test(b, sp->dest[i]);
            }
         }

         agx_dce(ctx, true);

         EXPECT_EQ(tex->mask, tc.exp_mask);
         EXPECT_EQ(agx_channels(tex->dest[0]), tc.exp_n);
         EXPECT_EQ(sp->nr_dests, tc.exp_n);
         EXPECT_EQ(agx_channels(sp->src[0]), tc.exp_n);
         for (unsigned i = 0; i < tc.exp_n; ++i)
            EXPECT_EQ(sp->dest[i].value, live_defs[i].value);
         agx_validate(ctx, "dce sparse texture_sample");

         agx_ra(ctx);
         ASSERT_FALSE(ctx->ra_failed);

         struct agx3_tex_sample_desc desc = {};
         desc.dest = tex->dest[0].value;
         desc.coord = 0;
         desc.width = AGX3_TEX_W32;
         desc.mask = tex->mask;
         desc.lod = AGX3_TEX_LOD_AUTO;
         desc.slot = 1;
         uint8_t out[AGX3_TEX_MAX_LENGTH];
         uint8_t len = 0;
         EXPECT_TRUE(agx3_tex_encode_sample(encs[ci], &desc, out, &len));

         ralloc_free(mem);
      }
   }

   /* Multiple SPLITs consuming disjoint channels (.g and .a) -> union 0xa. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = cx;
      col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false, false, AGX_GATHER_NONE, false);
      agx_instr *sp1 = agx_split(b, 4, vec);
      agx_instr *sp2 = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         sp1->dest[i] = agx_temp(ctx, AGX_SIZE_32);
         sp2->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      }
      const agx_index g = sp1->dest[1];
      const agx_index a = sp2->dest[3];
      agx_unit_test(b, g);
      agx_unit_test(b, a);

      agx_dce(ctx, true);

      EXPECT_EQ(tex->mask, 0xau);
      EXPECT_EQ(agx_channels(tex->dest[0]), 2u);
      ASSERT_EQ(sp1->nr_dests, 2u);
      ASSERT_EQ(sp2->nr_dests, 2u);
      EXPECT_EQ(sp1->dest[0].value, g.value);
      EXPECT_EQ(sp1->dest[1].type, AGX_INDEX_NULL);
      EXPECT_EQ(sp2->dest[0].type, AGX_INDEX_NULL);
      EXPECT_EQ(sp2->dest[1].value, a.value);
      agx_validate(ctx, "dce multi-split sparse texture_sample");

      ralloc_free(mem);
   }
}

TEST(DceDeviceLoad, NarrowsAgx3bImageLoadAndSparseTextureLoad)
{
   /* 1. AGX3B IMAGE_LOAD narrows trailing, leading, and internal dead channels. */
   const struct {
      unsigned live_mask;
      unsigned exp_n;
   } cases[] = {
      {0x1, 1},
      {0x8, 1},
      {0x6, 2},
      {0x5, 2},
   };

   for (const auto &tc : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = cx;
      col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *img = agx_image_load_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i) {
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
         if (tc.live_mask & (1u << i))
            agx_unit_test(b, sp->dest[i]);
      }

      agx_dce(ctx, true);

      EXPECT_EQ(img->mask, tc.live_mask);
      EXPECT_EQ(agx_channels(img->dest[0]), tc.exp_n);
      EXPECT_EQ(sp->nr_dests, tc.exp_n);
      agx_validate(ctx, "dce narrow agx3b image_load");

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);

      struct agx3_tex_fetch_desc fdesc = {};
      fdesc.dest = img->dest[0].value;
      fdesc.coord = 0;
      fdesc.width = AGX3_TEX_W32;
      fdesc.mask = img->mask;
      fdesc.slot = 1;
      uint8_t out[AGX3_TEX_MAX_LENGTH];
      uint8_t len = 0;
      EXPECT_TRUE(
         agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3B, &fdesc, out, &len));

      ralloc_free(mem);
   }

   /* 2. AGX3B TEXTURE_LOAD sparse compaction (.w -> 0x8). */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      key.dev.chip = AGX_CHIP_G16G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = cx;
      col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *ld = agx_texture_load_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      const agx_index w = sp->dest[3];
      agx_unit_test(b, w);

      agx_dce(ctx, true);

      EXPECT_EQ(ld->mask, 0x8u);
      EXPECT_EQ(agx_channels(ld->dest[0]), 1u);
      ASSERT_EQ(sp->nr_dests, 1u);
      EXPECT_EQ(sp->dest[0].value, w.value);
      agx_validate(ctx, "dce sparse agx3b texture_load");

      ralloc_free(mem);
   }

   /* 3. AGX3C IMAGE_LOAD must NOT narrow. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_shader_info info;
      agx_builder *b = make_agx3c_cs_builder(mem, &key, &info);
      agx_context *ctx = b->shader;

      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_index cx = agx_mov_imm(b, 32, 0);
      agx_index cy = agx_mov_imm(b, 32, 0);
      agx_instr *col = agx_collect_to(b, coord, 2);
      col->src[0] = cx;
      col->src[1] = cy;

      agx_index vec = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *img = agx_image_load_to(
         b, vec, coord, agx_immediate(0), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
         0xf, false, false, false);
      agx_instr *sp = agx_split(b, 4, vec);
      for (unsigned i = 0; i < 4; ++i)
         sp->dest[i] = agx_temp(ctx, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[3]);

      agx_dce(ctx, true);

      EXPECT_EQ(img->mask, 0xfu);
      EXPECT_EQ(sp->nr_dests, 4u);
      ralloc_free(mem);
   }
}
