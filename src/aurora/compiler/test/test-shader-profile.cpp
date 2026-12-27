/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_shader_profile.h"
}

namespace {

TEST(ShaderProfile, LightingRequiresPrivateElectionAndIdleAccumulator)
{
   enum variant { valid, shared_ballot, shared_index, changed_skip };
   for (variant test : {valid, shared_ballot, shared_index, changed_skip}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "light list");
      static const uint8_t module[32] = {
         0xfb, 0x7b, 0xc8, 0xe9, 0x96, 0xab, 0xc0, 0x8e,
         0xb4, 0xc0, 0xf4, 0xa2, 0x5c, 0xad, 0xfb, 0x6b,
         0xa0, 0xf6, 0xc8, 0x93, 0x01, 0xf7, 0x21, 0x07,
         0xd7, 0xde, 0x04, 0xaf, 0x8f, 0x2d, 0x9c, 0x29,
      };
      b.shader->info.internal = false;
      memcpy(b.shader->info.source_blake3, module, sizeof(module));
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv = nir_load_preamble(&b, 2, 32, .base = 4);
      nir_def *lod = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *acc = nir_phi_instr_create(b.shader);
      nir_def_init(&acc->instr, &acc->def, 1, 32);
      nir_phi_instr_add_src(acc, nir_loop_predecessor_block(loop), zero);
      nir_def *lane = nir_load_active_subgroup_invocation_agx(&b, 16);
      nir_def *mask = nir_ballot(&b, 1, 32, nir_ieq_imm(&b, lane, 0));
      nir_def *index = nir_ufind_msb(&b, mask);
      nir_def *own = nir_ubfe(&b, &acc->def, zero, nir_imm_int(&b, 8));
      nir_def *pick = nir_read_invocation(&b, own, index);
      nir_if *hit = nir_push_if(&b, nir_ieq(&b, own, pick));
      nir_def *offset = nir_ishl_imm(&b, pick, 2);
      nir_def *sum = test == shared_ballot ? mask :
                     test == shared_index ? index : &acc->def;
      for (unsigned i = 0; i < 9; ++i) {
         nir_def *value = nir_load_agx(&b, 1, 32, base, offset,
                                       .access = ACCESS_NON_WRITEABLE,
                                       .format = PIPE_FORMAT_R32_UINT);
         sum = nir_iadd(&b, sum, value);
      }
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_iadd(&b, sum, nir_channel(&b, &tex->def, 0));
      nir_pop_if(&b, hit);
      nir_def *skip = test == changed_skip ? zero : &acc->def;
      nir_def *next = nir_if_phi(&b, sum, skip);
      nir_push_if(&b, nir_ige_imm(&b, next, 16));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_phi_instr_add_src(acc, nir_loop_last_block(loop), next);
      nir_block *header = nir_loop_first_block(loop);
      nir_instr_insert(nir_before_block(header), &acc->instr);
      nir_pop_loop(&b, loop);
      nir_store_global(&b, next, nir_imm_int64(&b, 4096), .align_mul = 4);
      nir_validate_shader(b.shader, "before lighting");
      agx_opt_profile_nir(b.shader);
      nir_validate_shader(b.shader, "after lighting");
      bool found = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(I, block) {
            found |= I->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(I)->intrinsic ==
                        nir_intrinsic_read_invocation;
         }
      }
      EXPECT_EQ(found, test != valid);
      ralloc_free(b.shader);
   }
}

TEST(ShaderProfile, RayUnrollHeadroom)
{
   agx_device_key dev = {};
   dev.encoding = AGX_ISA_ENCODING_AGX3B;
   EXPECT_FALSE(agx_ray_unroll_fits(&dev));
   dev.encoding = AGX_ISA_ENCODING_AGX3C;
   EXPECT_TRUE(agx_ray_unroll_fits(&dev));
   dev.emit_agx3d = true;
   EXPECT_TRUE(agx_ray_unroll_fits(&dev));
}

TEST(ShaderProfile, MatchModuleAndStage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "abddc9898e331cfc.dxil");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   EXPECT_FALSE(agx_profile_ray(nir));

   static const uint8_t module[32] = {
      0xce, 0xaf, 0x0f, 0xf8, 0x85, 0x4a, 0x19, 0x72,
      0x18, 0xd7, 0x34, 0xdd, 0x47, 0x75, 0xef, 0x70,
      0xe0, 0x91, 0xac, 0xfe, 0x0c, 0xee, 0x06, 0xb8,
      0x46, 0x1a, 0xa4, 0xab, 0x49, 0x7c, 0x1c, 0x23,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_RAY3);
   nir->info.internal = true;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.internal = false;
   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.stage = MESA_SHADER_COMPUTE;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_FALSE(agx_profile_ray(nir));
   ralloc_free(nir);
}

TEST(ShaderProfile, SkinnedShadowRequiresExactVertexModule)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shadow");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   static const uint8_t module[32] = {
      0x74, 0x31, 0x58, 0x1b, 0x17, 0x9c, 0xec, 0x61,
      0x23, 0x0c, 0x56, 0x54, 0x3f, 0x9f, 0x93, 0x55,
      0xbd, 0x58, 0x9e, 0xe3, 0xea, 0x89, 0x84, 0xfd,
      0x10, 0xb5, 0xa8, 0x8e, 0xc5, 0x65, 0x55, 0x57,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   const auto *profile = agx_shader_profile(nir);
   EXPECT_EQ(profile->kind, AGX_PROFILE_SHADOW);
   EXPECT_TRUE(profile->skin_shadow);
   EXPECT_TRUE(profile->keep_order);
   EXPECT_TRUE(profile->guard_descriptor);
   EXPECT_FALSE(profile->volume_shadow);

   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   nir->info.stage = MESA_SHADER_VERTEX;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   ralloc_free(nir);
}

TEST(ShaderProfile, TransparentFillPreservesQuadDependencies)
{
   for (bool barrier : {false, true}) {
      SCOPED_TRACE(barrier);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;
      auto sample = [&](unsigned i, unsigned channels) {
         return agx_texture_sample_to(
            b, agx_vec_temp(ctx, AGX_SIZE_32, channels), coord, agx_immediate(0),
            agx_immediate(i), agx_immediate(0), agx_immediate(0), agx_null(),
            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, BITFIELD_MASK(channels), false,
            false, false, AGX_GATHER_NONE, false);
      };
      sample(0, 1);
      agx_instr *a = sample(1, 2);
      agx_instr *split = agx_split(b, 2, a->dest[0]);
      split->dest[0] = agx_temp(ctx, AGX_SIZE_32);
      split->dest[1] = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *z = sample(2, 1);
      agx_instr *use = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   split->dest[0], z->dest[0]);
      agx_instr *dx = agx_dfdx_to(b, agx_temp(ctx, AGX_SIZE_32), x);
      if (barrier)
         agx_unit_test(b, x);
      agx_instr *dy = agx_dfdy_to(b, agx_temp(ctx, AGX_SIZE_32), use->dest[0]);
      agx_unit_test(b, dy->dest[0]);

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      agx_schedule_profile(ctx, &profile);
      EXPECT_EQ(a->link.next, &split->link);
      EXPECT_EQ(split->link.next, &z->link);
      EXPECT_EQ(z->link.next, barrier ? &use->link : &dx->link);
      if (!barrier) {
         EXPECT_EQ(dx->link.next, &use->link);
         EXPECT_EQ(use->link.next, &dy->link);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, TransparentVolumeIssuesBothBeforeFirstWait)
{
   enum variant { valid, early_use, skip_work, outside_use, reverse_edges };
   for (variant v : {valid, early_use, skip_work, outside_use, reverse_edges}) {
      SCOPED_TRACE(v);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->any_cf = true;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_block *head = agx_start_block(ctx);
      agx_block *take = agx_test_block(ctx);
      agx_block *skip = agx_test_block(ctx);
      agx_block *join = agx_test_block(ctx);
      agx_block_add_successor(head, take);
      agx_block_add_successor(head, skip);
      agx_block_add_successor(v == reverse_edges ? skip : take, join);
      agx_block_add_successor(v == reverse_edges ? take : skip, join);

      b->cursor = agx_after_block(head);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 3);
      agx_instr *xyz = agx_collect_to(b, coord, 3);
      xyz->src[0] = xyz->src[1] = xyz->src[2] = x;
      auto sample = [&]() {
         agx_index rgba = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_texture_sample_to(
            b, rgba, coord, agx_immediate(0), agx_immediate(0),
            agx_immediate(0), agx_immediate(0), agx_null(), AGX_DIM_3D,
            AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
            false);
         agx_instr *split = agx_split(b, 4, rgba);
         for (unsigned c = 0; c < 4; ++c)
            split->dest[c] = agx_temp(ctx, AGX_SIZE_32);
         return split;
      };
      agx_instr *first = sample();
      agx_index scaled[3], sum[3];
      for (unsigned c = 0; c < 3; ++c)
         scaled[c] = agx_fmul(b, first->dest[c], agx_uniform(2, AGX_SIZE_32));
      agx_if_fcmp(b, x, agx_zero(), 1, AGX_FCOND_LT, false, skip);

      b->cursor = agx_after_block(take);
      if (v == early_use)
         agx_unit_test(b, scaled[1]);
      agx_instr *second = sample();
      for (unsigned c = 0; c < 3; ++c)
         sum[c] = agx_fadd(b, scaled[c], second->dest[c]);

      b->cursor = agx_after_block(skip);
      agx_else_fcmp(b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, join);
      if (v == skip_work)
         agx_unit_test(b, x);
      agx_pop_exec(b, 1);

      b->cursor = agx_after_block(join);
      unsigned edge = agx_predecessor_index(join, skip);
      agx_instr *phi[3];
      for (unsigned c = 0; c < 3; ++c) {
         phi[c] = agx_phi_to(b, agx_temp(ctx, AGX_SIZE_32), 2);
         phi[c]->src[edge] = scaled[c];
         phi[c]->src[1 - edge] = sum[c];
      }
      for (unsigned c = 0; c < 3; ++c)
         agx_unit_test(b, phi[c]->dest[0]);
      if (v == outside_use)
         agx_unit_test(b, scaled[2]);

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      agx_schedule_profile(ctx, &profile);
      const bool changed = v == valid || v == reverse_edges;
      agx_instr *left = second, *right = agx_first_instr(skip);
      for (unsigned c = 0; c < 3; ++c) {
         EXPECT_TRUE(agx_is_equiv(phi[c]->src[1 - edge], sum[c]));
         EXPECT_EQ(!agx_is_equiv(phi[c]->src[edge], scaled[c]), changed);
         if (changed) {
            left = agx_next_op(left);
            right = agx_next_op(right);
            ASSERT_EQ(left->op, AGX_OPCODE_FMUL);
            ASSERT_EQ(right->op, AGX_OPCODE_FMUL);
            EXPECT_TRUE(agx_is_equiv(left->dest[0], scaled[c]));
            EXPECT_TRUE(agx_is_equiv(right->dest[0], phi[c]->src[edge]));
            EXPECT_TRUE(agx_is_equiv(right->src[0], first->dest[c]));
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, TransparentVolumeUniformDoesNotSplitArithmetic)
{
   for (bool uniform : {false, true}) {
      SCOPED_TRACE(uniform);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->out = rzalloc(mem, agx_shader_info);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));

      /* Neither side of the move is long enough to schedule on its own. */
      agx_index y = x;
      for (unsigned i = 0; i < 6; ++i)
         y = agx_fadd(b, y, x);
      agx_instr *move = agx_mov_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   uniform ? agx_uniform(2, AGX_SIZE_32) : x);
      agx_instr *use = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                                   move->dest[0], y);
      agx_index z = agx_rcp(b, x);
      agx_instr *first = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), z, x);
      z = agx_log2(b, first->dest[0]);
      agx_unit_test(b, agx_fmul(b, z, use->dest[0]));

      struct agx_shader_profile profile = {};
      profile.kind = AGX_PROFILE_TRANSPARENT;
      profile.special = 8;
      profile.simple = 2;
      profile.priority = 12;
      agx_schedule_profile(ctx, &profile);

      unsigned pos = 0, moved = 0, used = 0, rcp = 0, consumed = 0;
      agx_foreach_instr_global(ctx, I) {
         ++pos;
         if (I == move)
            moved = pos;
         if (I == use)
            used = pos;
         if (I->op == AGX_OPCODE_RCP)
            rcp = pos;
         if (I == first)
            consumed = pos;
      }
      EXPECT_LT(moved, used);
      if (uniform) {
         EXPECT_LT(rcp, moved);
         EXPECT_GT(consumed - rcp, 1u);
      } else {
         EXPECT_GT(rcp, used);
         EXPECT_EQ(consumed, rcp + 1);
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FillRayStepRespectsSampleDependencies)
{
   for (unsigned rays : {3u, 4u}) {
      SCOPED_TRACE(rays);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *header = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;

      agx_instr *sample[4], *consume[4], *early[4], *literal[4], *late[4];
      agx_block *tail[4];
      for (unsigned i = 0; i < rays; ++i) {
         agx_block *mid = agx_test_block(ctx);
         tail[i] = agx_test_block(ctx);
         agx_block *next = agx_test_block(ctx);
         agx_block *exit = agx_test_block(ctx);
         agx_block_add_successor(header, exit);
         agx_block_add_successor(header, mid);
         agx_block_add_successor(mid, tail[i]);
         agx_block_add_successor(tail[i], exit);
         agx_block_add_successor(tail[i], next);

         b->cursor = agx_after_block(header);
         for (unsigned j = 0; j < 4; ++j) {
            sample[i] = agx_texture_sample_to(
               b, agx_temp(ctx, AGX_SIZE_32), coord, agx_immediate(0),
               agx_immediate(j), agx_immediate(0), agx_immediate(0), agx_null(),
               AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
               AGX_GATHER_NONE, false);
         }
         consume[i] = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                  sample[i]->dest[0], x, x);
         b->cursor = agx_after_block(tail[i]);
         early[i] = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), x, x);
         agx_mov_imm(b, 32, 1);
         literal[i] = agx_last_instr(tail[i]);
         late[i] = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32),
                               consume[i]->dest[0], early[i]->dest[0]);
         header = next;
      }

      EXPECT_TRUE(agx_fill_ray_step(ctx, rays));
      for (unsigned i = 0; i < rays; ++i) {
         /* Only the first and last steps can afford the longer live range.
          * The dependent add must never move above its FFMA producer.
          */
         SCOPED_TRACE(i);
         const bool end = i == 0 || i == rays - 1;
         EXPECT_EQ(sample[i]->link.next, &early[i]->link);
         EXPECT_EQ(early[i]->link.next,
                   end ? &literal[i]->link : &consume[i]->link);
         EXPECT_EQ(agx_first_instr(tail[i]), end ? late[i] : literal[i]);
         EXPECT_EQ(agx_last_instr(tail[i]), late[i]);
         if (end) {
            EXPECT_EQ(literal[i]->link.next, &consume[i]->link);
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, RayDepthsStayAfterTheirInputs)
{
   enum Mode { Independent, HitInput, SampleInput, ShortBlock };
   for (Mode mode : {Independent, HitInput, SampleInput, ShortBlock}) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *header = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *mid = agx_test_block(ctx);
      agx_block *tail = agx_test_block(ctx);
      agx_block *next = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(header, exit);
      agx_block_add_successor(header, mid);
      agx_block_add_successor(mid, tail);
      agx_block_add_successor(tail, exit);
      agx_block_add_successor(tail, next);

      b->cursor = agx_after_block(header);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *xy = agx_collect_to(b, coord, 2);
      xy->src[0] = xy->src[1] = x;
      agx_index t[4];
      for (unsigned j = 0; j < 4; ++j) {
         t[j] = agx_temp(ctx, AGX_SIZE_32);
         agx_texture_sample_to(b, t[j], coord, agx_immediate(0),
                               agx_immediate(j), agx_immediate(0),
                               agx_immediate(0), agx_null(), AGX_DIM_2D,
                               AGX_LOD_MODE_AUTO_LOD, 1, false, false, false,
                               AGX_GATHER_NONE, false);
      }
      auto fma = [&](agx_index a, agx_index c) {
         return agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32), a, a, c);
      };
      agx_instr *first = fma(t[0], x);
      agx_instr *d1 = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), x, x);
      agx_instr *hit = fma(t[1], d1->dest[0]);
      agx_instr *d2 = fma(x, x);
      agx_instr *second = fma(t[2], d2->dest[0]);
      agx_instr *d3 = nullptr;
      if (mode != ShortBlock) {
         agx_index input = mode == HitInput ? hit->dest[0] :
                           mode == SampleInput ? t[3] : x;
         d3 = fma(x, input);
         fma(t[3], d3->dest[0]);
      }

      b->cursor = agx_after_block(tail);
      fma(x, x);
      agx_instr *prefix = fma(x, x);
      EXPECT_TRUE(agx_fill_ray_step(ctx, 3));
      EXPECT_EQ(hit->link.next, &d2->link);
      EXPECT_EQ(d2->link.next, &second->link);
      if (mode == Independent) {
         EXPECT_EQ(prefix->link.next, &d1->link);
         EXPECT_EQ(d1->link.next, &d3->link);
         EXPECT_EQ(d3->link.next, &first->link);
         EXPECT_EQ(first->link.next, &hit->link);
      } else {
         EXPECT_EQ(prefix->link.next, &first->link);
         EXPECT_EQ(first->link.next, &d1->link);
         if (d3) {
            EXPECT_EQ(second->link.next, &d3->link);
         }
      }
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, InterleaveSecondaryRayChecks)
{
   enum Mode { Valid, CrossedHit, CrossedBound, Staging, ShortBlock };
   for (Mode mode : {Valid, CrossedHit, CrossedBound, Staging, ShortBlock}) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *block = list_first_entry(&ctx->blocks, agx_block, link);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      auto temp = [&]() { return agx_temp(ctx, AGX_SIZE_32); };
      auto half = [&]() { return agx_temp(ctx, AGX_SIZE_16); };
      auto hit = [&](agx_index d) { return agx_ffma_to(b, temp(), x, x, d); };
      auto mag = [&](agx_instr *t) {
         return agx_fadd_to(b, temp(), agx_abs(t->dest[0]), agx_zero());
      };
      auto minimum = [&](agx_instr *a, agx_instr *c) {
         return agx_fcmpsel_to(b, temp(), a->dest[0], c->dest[0],
                               a->dest[0], c->dest[0], AGX_FCOND_LT);
      };

      agx_instr *h3 = hit(x);
      agx_instr *d2 = hit(x);
      agx_instr *h2 = hit(d2->dest[0]);
      agx_instr *d1 = agx_fadd_to(b, temp(), x, x);
      agx_instr *h1 = hit(d1->dest[0]);
      agx_instr *m3 = mag(mode == CrossedHit ? h2 : h3);
      agx_instr *m2 = mag(h2);
      agx_instr *h0 = hit(x);
      agx_instr *m32 = minimum(m3, m2);
      agx_instr *m0 = mag(h0);
      agx_instr *m320 = minimum(m32, m0);
      agx_instr *m1 = mag(h1);
      agx_instr *dist = minimum(m320, m1);
      agx_instr *test = agx_fcmp_to(b, half(), dist->dest[0], x,
                                    AGX_FCOND_LT, false);
      agx_instr *imm = agx_mov_imm_to(b, temp(), 0xcffffff);
      agx_index src = mode == CrossedBound ? imm->dest[0] : x;
      agx_instr *offset = agx_iadd_to(b, temp(), src, x, 0);
      agx_instr *cmp = agx_icmp_to(b, half(), offset->dest[0], imm->dest[0],
                                   AGX_ICOND_ULT, false);
      agx_instr *limit = agx_icmpsel_to(b, half(), x, x, cmp->dest[0],
                                        agx_zero(), AGX_ICOND_UEQ);
      if (mode == Staging)
         m1->agx3_tex_coord_stage = true;
      agx_instr *advance = mode == ShortBlock ? nullptr : hit(x);

      agx_instr *original[] = {h3, d2, h2, d1, h1, m3, m2, h0, m32, m0,
                               m320, m1, dist, test, imm, offset, cmp, limit,
                               advance};
      agx_instr *scheduled[] = {h3, d2, m3, h2, d1, h1, m2, m1, m32, h0,
                                offset, m0, imm, cmp, m320, limit, dist,
                                advance, test};
      EXPECT_EQ(agx_interleave_ray_checks(block, h3), mode == Valid);
      agx_instr **expected = mode == Valid ? scheduled : original;
      unsigned count = ARRAY_SIZE(original) - (mode == ShortBlock);
      for (unsigned i = 1; i < count; ++i)
         EXPECT_EQ(expected[i - 1]->link.next, &expected[i]->link);
      EXPECT_EQ(agx_last_instr(block), expected[count - 1]);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, RematerializeBeforeExportTail)
{
   for (unsigned padding : {0u, 41u}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, exit);
      ctx->alloc += padding;
      b->cursor = agx_after_block(entry);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index sum = agx_fadd(b, x, x);
      agx_index inv = agx_rcp(b, sum);
      b->cursor = agx_after_block(exit);
      agx_export(b, x, 8);
      agx_export(b, inv, 10);

      ASSERT_TRUE(agx_remat_profile(ctx, AGX_REMAT_RAY3));
      unsigned exports = 0, clones = 0;
      agx_foreach_instr_in_block(exit, I) {
         if (I->op == AGX_OPCODE_EXPORT) {
            if (++exports == 2) {
               EXPECT_NE(I->src[0].value, inv.value);
            }
         } else {
            EXPECT_EQ(exports, 0u);
            EXPECT_EQ(I->op, AGX_OPCODE_RCP);
            ++clones;
         }
      }
      EXPECT_EQ(exports, 2u);
      EXPECT_EQ(clones, 1u);
      ralloc_free(mem);
   }
}

TEST(ShaderProfile, FogRecordReverseOrder)
{
   for (bool vol : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog fields");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_loop *loop = nir_push_loop(&b);
      const unsigned access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER |
                              ACCESS_NON_WRITEABLE | ACCESS_ROBUST_PER_ELEMENT;
      auto field = [&](unsigned n, unsigned off, unsigned flags) {
         return nir_load_agx(&b, n, 32, base, idx,
                             .access = (enum gl_access_qualifier)flags,
                             .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                           (off << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                             .format = PIPE_FORMAT_R32_UINT);
      };
      nir_def *x = field(1, 60, access);
      nir_def *y = field(3, 48, vol ? ACCESS_VOLATILE : access);
      nir_intrinsic_instr *hi =
         nir_store_global(&b, x, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_intrinsic_instr *lo =
         nir_store_global(&b, y, nir_imm_int64(&b, 0x2000), .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      EXPECT_EQ(agx_pair_fog_loads(b.shader), !vol);
      nir_validate_shader(b.shader, "fog record load order");
      if (!vol) {
         nir_scalar last = nir_scalar_resolved(hi->src[0].ssa, 0);
         EXPECT_EQ(last.comp, 3u);
         EXPECT_EQ(last.def->num_components, 4);
         for (unsigned i = 0; i < 3; ++i) {
            nir_scalar v = nir_scalar_resolved(lo->src[0].ssa, i);
            EXPECT_EQ(v.def, last.def);
            EXPECT_EQ(v.comp, i);
         }
      }
      EXPECT_FALSE(agx_pair_fog_loads(b.shader));
      ralloc_free(b.shader);
   }
}

} // namespace
