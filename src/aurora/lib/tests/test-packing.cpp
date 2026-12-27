/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_pack.h"
#include "agx_uvs.h"
#include "aurora/compiler/agx_compile.h"
#include "agx_vdm_mesh_core.h"
#include "util/format/format_utils.h"
#include <cstring>
#include <array>

#include <gtest/gtest.h>

extern "C" void agx_pack_border(struct agx_border_packed *out,
                                const uint32_t in[4],
                                enum pipe_format format);

const struct {
   float f;
   uint16_t encoded;
   bool inexact;
} lod_cases[] = {
   /* Lower bound clamp */
   {-INFINITY, 0x00, true},
   {-0.1, 0x00, true},
   {-0.0, 0x00, true},

   /* Exact bounds */
   {0.0, 0x00},
   {14.0, 0x380},

   /* A positive clamp below one step still minifies */
   {0.01, 0x01, true},
   {1.0 / 64.0, 0x01},

   /* Upper bound clamp */
   {14.1, 0x380, true},
   {18.1, 0x380, true},
   {INFINITY, 0x380, true},
};

const struct {
   uint32_t group_size;
   uint32_t length;
   uint32_t value;
   uint32_t encoded;
} group_cases[] = {
   /* Groups of 16 in a 4-bit word */
   {16, 4, 0, 0x1},   {16, 4, 1, 0x1},   {16, 4, 16, 0x1},  {16, 4, 17, 0x2},
   {16, 4, 31, 0x2},  {16, 4, 32, 0x2},  {16, 4, 33, 0x3},  {16, 4, 239, 0xF},
   {16, 4, 240, 0xF}, {16, 4, 241, 0x0}, {16, 4, 255, 0x0}, {16, 4, 256, 0x0},
};

TEST(LODClamp, Encode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(lod_cases); ++i)
      ASSERT_EQ(__gen_pack_lod(lod_cases[i].f, 0, 9), lod_cases[i].encoded);
}

TEST(LODClamp, Decode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(lod_cases); ++i) {
      if (lod_cases[i].inexact)
         continue;

      uint32_t cl;
      memcpy(&cl, &lod_cases[i].encoded, sizeof(lod_cases[i].encoded));

      ASSERT_EQ(__gen_unpack_lod(&cl, 0, 10), lod_cases[i].f);
   }
}

TEST(Groups, Encode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(group_cases); ++i) {
      ASSERT_EQ(__gen_to_groups(group_cases[i].value, group_cases[i].group_size,
                                group_cases[i].length),
                group_cases[i].encoded);
   }
}

TEST(Groups, Decode)
{
   for (unsigned i = 0; i < ARRAY_SIZE(group_cases); ++i) {
      unsigned expected =
         ALIGN_POT(group_cases[i].value, group_cases[i].group_size);

      /* Clamp to minimum encodable */
      if (group_cases[i].value == 0)
         expected = group_cases[i].group_size;

      ASSERT_EQ(
         __gen_from_groups(group_cases[i].encoded, group_cases[i].group_size,
                           group_cases[i].length),
         expected);
   }
}


TEST(M5MeshLimits, MatchesNativePackets)
{
   struct { uint32_t vertices, primitives, words, prefix, prim_limit, vert_limit; } cases[] = {
      {6, 2, 4, 0x504, 0x1, 0x9},
      {6, 2, 5, 0x605, 0x1, 0xb},
      {192, 64, 4, 0x504, 0x3003f, 0xc1},
   };
   for (const auto &c : cases) {
      agx_vdm_mesh_state_info info = {};
      ASSERT_TRUE(agx_vdm_m5_mesh_set_output_limits(&info, c.vertices, c.primitives, c.words));
      EXPECT_EQ(info.raw_prefix[0], c.prefix);
      EXPECT_EQ(info.raw_tail[1], c.prim_limit);
      EXPECT_EQ(info.raw_tail[4], c.vert_limit);
   }
}

/* The mesh dispatch record is an Index List block whose Primitive field
 * (bits 8..15) names the mesh output topology; native triangle meshes
 * carry 6 (0x70000600). */
TEST(M5MeshDispatch, PrimitiveFollowsTopology)
{
   for (const auto &c : {std::array<uint32_t, 2>{0, 0x70000000}, {1, 0x70000100},
                        {6, 0x70000600}}) {
      agx_vdm_mesh_dispatch_info info = {};
      for (unsigned i = 0; i < 3; ++i)
         info.threads[i] = info.local_size[i] = i ? 1 : 3;
      info.primitive = c[0];
      uint8_t bytes[AGX_VDM_MESH_DISPATCH_LENGTH];
      ASSERT_TRUE(agx_vdm_mesh_dispatch_pack(AGX_CHIP_G17S, &info, bytes));
      uint32_t header;
      memcpy(&header, bytes, 4);
      EXPECT_EQ(header, c[1]);
      agx_vdm_mesh_dispatch_info back;
      ASSERT_TRUE(agx_vdm_mesh_dispatch_unpack(AGX_CHIP_G17S, bytes, sizeof(bytes), &back));
      EXPECT_EQ(back.primitive, c[0]);
   }
   agx_vdm_mesh_dispatch_info info = {};
   for (unsigned i = 0; i < 3; ++i)
      info.threads[i] = info.local_size[i] = 1;
   info.primitive = 3; /* line strip: no mesh topology */
   uint8_t bytes[AGX_VDM_MESH_DISPATCH_LENGTH];
   EXPECT_FALSE(agx_vdm_mesh_dispatch_pack(AGX_CHIP_G17S, &info, bytes));
}

/* G16G writes G17P's HAL200 records: its mesh state and dispatch records
 * pack to the same bytes, and other AGX3B identities stay refused. */
TEST(Gen1Mesh, G16GPacksG17PRecords)
{
   agx_vdm_mesh_state_info state = {};
   ASSERT_TRUE(agx_vdm_m5_mesh_set_output_limits(&state, 64, 126, 8));
   state.raw_prefix[1] = 0x30;
   state.object_pipeline = UINT64_C(0x10000128000);
   state.mesh_pipeline = UINT64_C(0x10000129000);
   state.raw_mesh_template = 0x40;
   uint8_t g17p[AGX_VDM_MESH_STATE_LENGTH], g16g[AGX_VDM_MESH_STATE_LENGTH];
   ASSERT_TRUE(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &state, g17p));
   ASSERT_TRUE(agx_vdm_mesh_state_pack(AGX_CHIP_G16G, &state, g16g));
   EXPECT_EQ(memcmp(g17p, g16g, sizeof(g17p)), 0);
   agx_vdm_mesh_state_info back;
   ASSERT_TRUE(agx_vdm_mesh_state_unpack(AGX_CHIP_G16G, g16g, sizeof(g16g), &back));
   EXPECT_EQ(back.mesh_pipeline, state.mesh_pipeline);
   /* The GEN1 state requires the 0x10 prefix bit on both. */
   state.raw_prefix[1] = 0;
   EXPECT_FALSE(agx_vdm_mesh_state_pack(AGX_CHIP_G16G, &state, g16g));
   EXPECT_FALSE(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &state, g17p));

   agx_vdm_mesh_dispatch_info dispatch = {};
   dispatch.threads[0] = 96, dispatch.threads[1] = dispatch.threads[2] = 1;
   dispatch.local_size[0] = 32, dispatch.local_size[1] = dispatch.local_size[2] = 1;
   dispatch.primitive = 6;
   uint8_t d17[AGX_VDM_MESH_DISPATCH_LENGTH], d16[AGX_VDM_MESH_DISPATCH_LENGTH];
   ASSERT_TRUE(agx_vdm_mesh_dispatch_pack(AGX_CHIP_G17P, &dispatch, d17));
   ASSERT_TRUE(agx_vdm_mesh_dispatch_pack(AGX_CHIP_G16G, &dispatch, d16));
   EXPECT_EQ(memcmp(d17, d16, sizeof(d17)), 0);

   for (agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C}) {
      EXPECT_TRUE(agx_chip_gen1_mesh(chip));
      ASSERT_TRUE(agx_vdm_mesh_dispatch_pack(chip, &dispatch, d16));
      EXPECT_EQ(memcmp(d17, d16, sizeof(d17)), 0);
   }
   for (agx_chip chip : {AGX_CHIP_G15P, AGX_CHIP_G16S, AGX_CHIP_G13G}) {
      EXPECT_FALSE(agx_vdm_mesh_dispatch_pack(chip, &dispatch, d16));
      EXPECT_FALSE(agx_chip_gen1_mesh(chip));
   }
   EXPECT_TRUE(agx_chip_gen1_mesh(AGX_CHIP_G16G) && agx_chip_gen1_mesh(AGX_CHIP_G17P));
   for (agx_chip chip : {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G18G})
      EXPECT_FALSE(agx_chip_gen1_mesh(chip));
}

TEST(M5MeshLimits, RejectsInvalidLimitsWithoutMutation)
{
   for (const auto &c : {std::array<uint32_t, 3>{0, 1, 4}, {1, 0, 4},
                        {257, 1, 4}, {1, 257, 4}, {1, 1, 3}, {1, 1, 256}}) {
      agx_vdm_mesh_state_info info;
      memset(&info, 0x5a, sizeof(info));
      const auto before = info;
      EXPECT_FALSE(agx_vdm_m5_mesh_set_output_limits(&info, c[0], c[1], c[2]));
      EXPECT_EQ(memcmp(&info, &before, sizeof(info)), 0);
   }
}

TEST(M5MeshTaskPayload, SizesSlotStrideAndRoundTrips)
{
   const struct {
      uint32_t payload_size_B;
      uint32_t expected_blocks;
   } cases[] = {
      {0, 1},
      {16, 1},
      {1024, 1},
      {1025, 2},
      {1040, 2},
      {2048, 2},
      {16400, 17},
   };

   for (const auto &c : cases) {
      agx_vdm_mesh_state_info info = {};
      info.object_pipeline = UINT64_C(0x100000);
      info.mesh_pipeline = UINT64_C(0x200000);
      info.raw_mesh_template = 0x40;
      ASSERT_TRUE(agx_vdm_m5_mesh_set_output_limits(&info, 192, 64, 8));
      ASSERT_TRUE(agx_vdm_m5_mesh_set_task_payload(&info, c.payload_size_B));
      EXPECT_EQ(info.raw_tail[0], c.expected_blocks);

      for (enum agx_chip chip :
           {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D}) {
         uint8_t bytes[AGX_VDM_MESH_STATE_LENGTH];
         ASSERT_TRUE(agx_vdm_mesh_state_pack(chip, &info, bytes));

         uint32_t packed_tail0 = 0;
         memcpy(&packed_tail0, bytes + 36, sizeof(packed_tail0));
         EXPECT_EQ(packed_tail0, c.expected_blocks);

         agx_vdm_mesh_state_info unpacked = {};
         ASSERT_TRUE(
            agx_vdm_mesh_state_unpack(chip, bytes, sizeof(bytes), &unpacked));
         EXPECT_EQ(unpacked.raw_tail[0], c.expected_blocks);
         EXPECT_EQ(unpacked.raw_tail[1], info.raw_tail[1]);
         EXPECT_EQ(unpacked.raw_tail[4], info.raw_tail[4]);
      }
   }
}

TEST(M5MeshTaskPayload, RejectsInvalidPayloadWithoutMutation)
{
   EXPECT_FALSE(agx_vdm_m5_mesh_set_task_payload(nullptr, 1024));

   for (uint32_t bad : {AGX_VDM_M5_MESH_MAX_TASK_PAYLOAD_BYTES + 1u,
                        UINT32_C(32768), UINT32_MAX}) {
      agx_vdm_mesh_state_info info;
      memset(&info, 0x5a, sizeof(info));
      const auto before = info;
      EXPECT_FALSE(agx_vdm_m5_mesh_set_task_payload(&info, bad));
      EXPECT_EQ(memcmp(&info, &before, sizeof(info)), 0);
   }
}

TEST(Packing, CfBindingsSelectPerspective)
{
   struct agx_varyings_fs fs = {};
   fs.nr_bindings = 3;
   fs.bindings[0] = { .cf_base = 0, .count = 4, .smooth = true, .perspective = true };
   fs.bindings[1] = { .cf_base = 4, .count = 4, .smooth = true, .perspective = false };
   fs.bindings[2] = { .cf_base = 8, .count = 4, .smooth = false, .perspective = false };

   uint8_t buf[AGX_CF_BINDING_HEADER_LENGTH + 3 * AGX_CF_BINDING_LENGTH] = {};
   struct agx_cf_binding_packed *packed =
      (struct agx_cf_binding_packed *)(buf + AGX_CF_BINDING_HEADER_LENGTH);

   packed[0].opaque[0] = (AGX_SHADE_MODEL_PERSPECTIVE << 2) | (0x123u << 5);
   packed[1].opaque[0] = (AGX_SHADE_MODEL_LINEAR << 2) | (0x456u << 5);
   packed[2].opaque[0] = (AGX_SHADE_MODEL_FLAT_VERTEX_0 << 2) | (0x789u << 5);

   agx_cf_bindings_select_perspective(buf, &fs);

   EXPECT_EQ((packed[0].opaque[0] >> 2) & 0x7u, 5u);
   EXPECT_EQ(packed[0].opaque[0] & ~BITFIELD_RANGE(2, 3), 0x123u << 5);
   EXPECT_EQ((packed[1].opaque[0] >> 2) & 0x7u, (unsigned)AGX_SHADE_MODEL_LINEAR);
   EXPECT_EQ(packed[1].opaque[0] & ~BITFIELD_RANGE(2, 3), 0x456u << 5);
   EXPECT_EQ((packed[2].opaque[0] >> 2) & 0x7u, (unsigned)AGX_SHADE_MODEL_FLAT_VERTEX_0);
   EXPECT_EQ(packed[2].opaque[0] & ~BITFIELD_RANGE(2, 3), 0x789u << 5);
}

TEST(Packing, LinkVaryingsBarycentric)
{
   struct agx_varyings_vs vs = {};
   vs.slots[VARYING_SLOT_VAR0] = 4;

   struct agx_varyings_fs fs = {};
   fs.nr_cf = 9;
   fs.nr_bindings = 4;
   fs.reads_barycentrics = true;
   fs.bindings[0] = {
      .cf_base = 0, .slot = VARYING_SLOT_POS, .offset = 3, .count = 1,
      .smooth = true, .perspective = false,
   };
   fs.bindings[1] = {
      .cf_base = 1, .slot = AGX_BARYCENTRIC_PERSP_SLOT, .offset = 0, .count = 2,
      .smooth = true, .perspective = true, .barycentric = 1,
   };
   fs.bindings[2] = {
      .cf_base = 3, .slot = AGX_BARYCENTRIC_LINEAR_SLOT, .offset = 0, .count = 2,
      .smooth = true, .perspective = false, .barycentric = 1,
   };
   fs.bindings[3] = {
      .cf_base = 5, .slot = VARYING_SLOT_VAR0, .offset = 0, .count = 4,
      .smooth = false, .perspective = false,
   };

   const enum agx_shade_model flat[3] = {
      AGX_SHADE_MODEL_FLAT_VERTEX_0,
      AGX_SHADE_MODEL_FLAT_VERTEX_1,
      AGX_SHADE_MODEL_FLAT_VERTEX_2,
   };

   for (unsigned prov = 0; prov < 3; ++prov) {
      uint8_t buf[AGX_CF_BINDING_HEADER_LENGTH + 4 * AGX_CF_BINDING_LENGTH] = {};
      bool gen_prim_id = true;
      agx_link_varyings_vs_fs(buf, &vs, 4, &fs, prov, 0, &gen_prim_id);
      EXPECT_FALSE(gen_prim_id);

      const uint8_t *p = buf + AGX_CF_BINDING_HEADER_LENGTH;

      agx_unpack(stderr, p + 1 * AGX_CF_BINDING_LENGTH, CF_BINDING, bp);
      EXPECT_EQ(bp.source, AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD);
      EXPECT_EQ(bp.components, 2u);
      EXPECT_EQ(bp.base_slot, 1u);
      EXPECT_EQ(bp.base_coefficient_register, 1u);
      EXPECT_EQ(bp.shade_model, AGX_SHADE_MODEL_PERSPECTIVE);

      agx_unpack(stderr, p + 2 * AGX_CF_BINDING_LENGTH, CF_BINDING, bl);
      EXPECT_EQ(bl.source, AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD);
      EXPECT_EQ(bl.components, 2u);
      EXPECT_EQ(bl.base_slot, 1u);
      EXPECT_EQ(bl.base_coefficient_register, 3u);
      EXPECT_EQ(bl.shade_model, AGX_SHADE_MODEL_LINEAR);

      agx_unpack(stderr, p + 3 * AGX_CF_BINDING_LENGTH, CF_BINDING, fv);
      EXPECT_EQ(fv.source, AGX_COEFFICIENT_SOURCE_VARYING);
      EXPECT_EQ(fv.components, 4u);
      /* W, then the two barycentric words, then the user varyings. */
      EXPECT_EQ(fv.base_slot, 3u);
      EXPECT_EQ(fv.base_coefficient_register, 5u);
      EXPECT_EQ(fv.shade_model, flat[prov]);

      /* Verify HAL300 perspective rewrite only affects perspective barycentric */
      agx_cf_bindings_select_perspective(buf, &fs);
      const struct agx_cf_binding_packed *packed =
         (const struct agx_cf_binding_packed *)p;
      EXPECT_EQ((packed[1].opaque[0] >> 2) & 0x7u, 5u);
      EXPECT_EQ((packed[2].opaque[0] >> 2) & 0x7u, (unsigned)AGX_SHADE_MODEL_LINEAR);
      EXPECT_EQ((packed[3].opaque[0] >> 2) & 0x7u, (unsigned)flat[prov]);
   }
}

/* Without agx_chip_clipped_barycentrics(): the rasterizer's barycentric
 * planes and explicit-vertex flat bindings. */
TEST(Packing, LinkVaryingsBarycentricAndExplicitVertex)
{
   struct agx_varyings_vs vs = {};
   vs.slots[VARYING_SLOT_VAR0] = 4;

   struct agx_varyings_fs fs = {};
   fs.nr_cf = 17;
   fs.nr_bindings = 6;
   fs.bindings[0] = {
      .cf_base = 0, .slot = VARYING_SLOT_POS, .offset = 3, .count = 1,
      .smooth = true, .perspective = false,
   };
   fs.bindings[1] = {
      .cf_base = 1, .slot = AGX_BARYCENTRIC_PERSP_SLOT, .offset = 0, .count = 2,
      .smooth = true, .perspective = true, .barycentric = 1,
   };
   fs.bindings[2] = {
      .cf_base = 3, .slot = AGX_BARYCENTRIC_LINEAR_SLOT, .offset = 0, .count = 2,
      .smooth = true, .perspective = false, .barycentric = 1,
   };
   for (unsigned v = 0; v < 3; ++v) {
      fs.bindings[3 + v] = {
         .cf_base = (uint8_t)(5 + v * 4), .slot = VARYING_SLOT_VAR0,
         .offset = 0, .count = 4, .smooth = false, .perspective = false,
         .explicit_vertex = 1, .vertex = (uint8_t)v,
      };
   }

   const enum agx_shade_model expected_flat[3][3] = {
      /* provoking = 0: logical 0,1,2 -> hw 0,1,2 */
      {AGX_SHADE_MODEL_FLAT_VERTEX_0, AGX_SHADE_MODEL_FLAT_VERTEX_1, AGX_SHADE_MODEL_FLAT_VERTEX_2},
      /* provoking = 1 (first-provoking triangle fan): logical 0,1,2 -> hw 1,2,0 */
      {AGX_SHADE_MODEL_FLAT_VERTEX_1, AGX_SHADE_MODEL_FLAT_VERTEX_2, AGX_SHADE_MODEL_FLAT_VERTEX_0},
      /* provoking = 2 (last-provoking): logical 0,1,2 -> hw 0,1,2 */
      {AGX_SHADE_MODEL_FLAT_VERTEX_0, AGX_SHADE_MODEL_FLAT_VERTEX_1, AGX_SHADE_MODEL_FLAT_VERTEX_2},
   };

   for (unsigned prov = 0; prov < 3; ++prov) {
      uint8_t buf[AGX_CF_BINDING_HEADER_LENGTH + 6 * AGX_CF_BINDING_LENGTH] = {};
      bool gen_prim_id = true;
      agx_link_varyings_vs_fs(buf, &vs, 4, &fs, prov, 0, &gen_prim_id);
      EXPECT_FALSE(gen_prim_id);

      const uint8_t *p = buf + AGX_CF_BINDING_HEADER_LENGTH;

      agx_unpack(stderr, p + 1 * AGX_CF_BINDING_LENGTH, CF_BINDING, bp);
      EXPECT_EQ(bp.source, AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD);
      EXPECT_EQ(bp.components, 2u);
      EXPECT_EQ(bp.base_slot, 0u);
      EXPECT_EQ(bp.base_coefficient_register, 1u);
      EXPECT_EQ(bp.shade_model, AGX_SHADE_MODEL_PERSPECTIVE);

      agx_unpack(stderr, p + 2 * AGX_CF_BINDING_LENGTH, CF_BINDING, bl);
      EXPECT_EQ(bl.source, AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD);
      EXPECT_EQ(bl.components, 2u);
      EXPECT_EQ(bl.base_slot, 0u);
      EXPECT_EQ(bl.base_coefficient_register, 3u);
      EXPECT_EQ(bl.shade_model, AGX_SHADE_MODEL_LINEAR);

      for (unsigned v = 0; v < 3; ++v) {
         agx_unpack(stderr, p + (3 + v) * AGX_CF_BINDING_LENGTH, CF_BINDING, fv);
         EXPECT_EQ(fv.source, AGX_COEFFICIENT_SOURCE_VARYING);
         EXPECT_EQ(fv.components, 4u);
         EXPECT_EQ(fv.base_slot, 1u);
         EXPECT_EQ(fv.base_coefficient_register, 5u + v * 4u);
         EXPECT_EQ(fv.shade_model, expected_flat[prov][v]);
      }

      /* Verify HAL300 perspective rewrite only affects perspective barycentric */
      agx_cf_bindings_select_perspective(buf, &fs);
      const struct agx_cf_binding_packed *packed =
         (const struct agx_cf_binding_packed *)p;
      EXPECT_EQ((packed[1].opaque[0] >> 2) & 0x7u, 5u);
      EXPECT_EQ((packed[2].opaque[0] >> 2) & 0x7u, (unsigned)AGX_SHADE_MODEL_LINEAR);
      for (unsigned v = 0; v < 3; ++v) {
         EXPECT_EQ((packed[3 + v].opaque[0] >> 2) & 0x7u,
                   (unsigned)expected_flat[prov][v]);
      }
   }
}

TEST(Border, InverseSwizzleNonSelfInverseAndReplicated)
{
   const float r = 0.25f, g = 0.50f, b = 0.75f, a = 1.0f;
   const uint32_t in[4] = {fui(r), fui(g), fui(b), fui(a)};
   const uint32_t r8 = _mesa_float_to_unorm(r, 8);
   const uint32_t g8 = _mesa_float_to_unorm(g, 8);
   const uint32_t b8 = _mesa_float_to_unorm(b, 8);
   const uint32_t a8 = _mesa_float_to_unorm(a, 8);

   const struct {
      enum pipe_format format;
      uint32_t expected[4];
   } cases[] = {
      /* Self-inverse baselines */
      {PIPE_FORMAT_R8G8B8A8_UNORM, {r8, g8, b8, a8}},
      {PIPE_FORMAT_B8G8R8A8_UNORM, {b8, g8, r8, a8}},
      /* 4-cycle swizzle {Y, Z, W, X}: memory order is [A, R, G, B] */
      {PIPE_FORMAT_A8R8G8B8_UNORM, {a8, r8, g8, b8}},
      /* VOID chan 0 with non-self-inverse swizzles */
      {PIPE_FORMAT_X8R8G8B8_UNORM, {0, r8, g8, b8}},
      {PIPE_FORMAT_X8B8G8R8_UNORM, {0, b8, g8, r8}},
      /* Replicated luminance + alpha {X, X, X, Y}: memory order is [R, A, 0, 0] */
      {PIPE_FORMAT_L8A8_UNORM, {r8, a8, 0, 0}},
      /* Alpha-only {0, 0, 0, X}: memory order is [A, 0, 0, 0] */
      {PIPE_FORMAT_A8_UNORM, {a8, 0, 0, 0}},
   };

   for (const auto &c : cases) {
      struct agx_border_packed packed = {};
      agx_pack_border(&packed, in, c.format);
      agx_unpack(NULL, packed.opaque, BORDER, unpacked);
      EXPECT_EQ(unpacked.channel_0, c.expected[0]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_1, c.expected[1]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_2, c.expected[2]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_3, c.expected[3]) << util_format_name(c.format);
   }
}

TEST(Border, SrgbChannelPrecisionFollowsLogicalRgb)
{
   const float r = 0.25f, g = 0.50f, b = 0.75f, a = 1.0f;
   const uint32_t in[4] = {fui(r), fui(g), fui(b), fui(a)};
   const uint32_t a8 = _mesa_float_to_unorm(a, 8);
   const uint32_t r12 = _mesa_float_to_unorm(r, 12);
   const uint32_t g12 = _mesa_float_to_unorm(g, 12);
   const uint32_t b12 = _mesa_float_to_unorm(b, 12);

   const struct {
      enum pipe_format format;
      uint32_t expected[4];
   } cases[] = {
      /* Self-inverse baselines: RGB are 12-bit sRGB, alpha is 8-bit linear */
      {PIPE_FORMAT_R8G8B8A8_SRGB, {r12, g12, b12, a8}},
      {PIPE_FORMAT_B8G8R8A8_SRGB, {b12, g12, r12, a8}},
      /* Alpha is memory channel 0 (8-bit); R, G, B are channels 1..3 (12-bit) */
      {PIPE_FORMAT_A8R8G8B8_SRGB, {a8, r12, g12, b12}},
      /* VOID channel 0; R, G, B are channels 1..3 (all 12-bit sRGB) */
      {PIPE_FORMAT_X8R8G8B8_SRGB, {0, r12, g12, b12}},
      {PIPE_FORMAT_X8B8G8R8_SRGB, {0, b12, g12, r12}},
      /* L is memory channel 0 (12-bit sRGB); A is memory channel 1 (8-bit linear) */
      {PIPE_FORMAT_L8A8_SRGB, {r12, a8, 0, 0}},
   };

   for (const auto &c : cases) {
      struct agx_border_packed packed = {};
      agx_pack_border(&packed, in, c.format);
      agx_unpack(NULL, packed.opaque, BORDER, unpacked);
      EXPECT_EQ(unpacked.channel_0, c.expected[0]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_1, c.expected[1]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_2, c.expected[2]) << util_format_name(c.format);
      EXPECT_EQ(unpacked.channel_3, c.expected[3]) << util_format_name(c.format);
   }
}
