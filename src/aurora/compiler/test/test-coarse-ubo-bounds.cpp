/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstdlib>
#include <gtest/gtest.h>
#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "agx_test.h"

extern "C" {
#include "agx_nir.h"
}

namespace {

unsigned
count_bounds_in_cf_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_bounds_agx)
               n++;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_bounds_in_cf_list(&nif->then_list);
         n += count_bounds_in_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_bounds_in_cf_list(&loop->body);
         break;
      }
      default:
         break;
      }
   }
   return n;
}

nir_if *
find_first_if(nir_function_impl *impl)
{
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

nir_def *
emit_ubo_desc(nir_builder *b, nir_def *tbl, uint32_t idx)
{
   return nir_load_constant_agx(
      b, 4, 32, tbl, nir_imm_int(b, idx),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                           ACCESS_BUFFER_DESCRIPTOR_AGX |
                                           ACCESS_BUFFER_BINDING_AGX),
      .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
}

nir_def *
emit_checked_ubo_sum(nir_builder *b, nir_def *desc, unsigned n_vecs,
                     uint32_t start_vec_idx)
{
   nir_def *base = nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                          nir_channel(b, desc, 1));
   nir_def *size = nir_channel(b, desc, 2);
   nir_def *acc = nir_imm_int(b, 0);
   for (unsigned i = 0; i < n_vecs; ++i) {
      uint32_t vec_idx = start_vec_idx + i;
      nir_def *v = nir_load_constant_agx(
         b, 4, 32, base, nir_imm_int(b, vec_idx),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      for (unsigned c = 0; c < 4; ++c) {
         uint32_t end = vec_idx * 16 + (c + 1) * 4;
         nir_def *w = nir_bounds_agx(b, nir_channel(b, v, c),
                                     nir_imm_int(b, end), size);
         acc = nir_iadd(b, acc, w);
      }
   }
   return acc;
}

struct agx_shader_key
make_g17p_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 32;
   return key;
}

TEST(CoarseUboBounds, ComputeTwoDescriptorsFastSlowSplit)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo compute");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
   nir_def *d1 = emit_ubo_desc(&b, tbl, 1);

   /* 3 vec4s (12 checks, max_end=0x230) + 3 vec4s (12 checks, max_end=0x130) = 24 checks */
   nir_def *s0 = emit_checked_ubo_sum(&b, d0, 3, 0x20);
   nir_def *s1 = emit_checked_ubo_sum(&b, d1, 3, 0x10);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *res = nir_iadd(&b, nir_iadd(&b, s0, s1), gid);
   nir_store_global(&b, res, nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))),
                    .write_mask = 1, .align_mul = 4);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
   EXPECT_TRUE(progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = find_first_if(impl);
   ASSERT_NE(nif, nullptr);

   /* Fast path drops all 24 bounds_agx; slow path preserves all 24 exact checks. */
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 24u);

   /* Verify full G17P AGX3B backend compilation succeeds cleanly. */
   struct agx_shader_key key = make_g17p_key();
   key.no_preamble = true;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, PreambleFlagAllocatedWhenFreeSlotsExist)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo preamble flag");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;

   /* Create an existing preamble using slots up to base=40 (plenty of room below 480). */
   nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);
   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *pv = nir_load_preamble(&pb, 1, 32, .base = 0);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, pv, 1), .base = 38);

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 1);
   nir_def *sum = emit_checked_ubo_sum(&b, d0, 5, 0x10); /* 20 checks */
   nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

   uint16_t pre_size = 40;
   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, &pre_size, true);
   EXPECT_TRUE(progress);
   EXPECT_EQ(pre_size, 42u);

   /* Verify store_preamble at base=40 was added to @preamble. */
   bool found_store = false;
   nir_foreach_block(blk, pre_impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble &&
                nir_intrinsic_base(intr) == 40)
               found_store = true;
         }
      }
   }
   EXPECT_TRUE(found_store);

   nir_if *nif = find_first_if(nir_shader_get_entrypoint(b.shader));
   ASSERT_NE(nif, nullptr);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 20u);

   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, FragmentTrailingExportsStayInExitBlock)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "coarse ubo fragment exports");
   b.shader->info.internal = false;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 3);
   nir_def *s0 = emit_checked_ubo_sum(&b, d0, 5, 0x20); /* 20 checks */
   nir_def *s1 = nir_iadd_imm(&b, s0, 7);

   /* Interleaved mov + export_agx at end of last block, matching fs-41f086e2. */
   nir_def *m0 = nir_mov(&b, s0);
   nir_export_agx(&b, m0, .base = 8);
   nir_def *m1 = nir_mov(&b, s1);
   nir_export_agx(&b, m1, .base = 10);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
   EXPECT_TRUE(progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = find_first_if(impl);
   ASSERT_NE(nif, nullptr);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 20u);

   /* All export_agx must remain in the exit block, wired through phis. */
   nir_block *last = nir_impl_last_block(impl);
   unsigned exports_in_last = 0, phis_in_last = 0;
   nir_foreach_instr(instr, last) {
      if (instr->type == nir_instr_type_phi)
         phis_in_last++;
      else if (instr->type == nir_instr_type_intrinsic &&
               nir_instr_as_intrinsic(instr)->intrinsic ==
                  nir_intrinsic_export_agx)
         exports_in_last++;
   }
   EXPECT_EQ(exports_in_last, 2u);
   EXPECT_EQ(phis_in_last, 2u);

   /* Verify full G17P AGX3B fragment compilation succeeds cleanly. */
   struct agx_shader_key key = make_g17p_key();
   key.no_preamble = true;
   key.fs.nr_samples = 1;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, ThresholdAndNegativeControls)
{
   /* 1. Below threshold (< 16 checks) does not split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo below threshold");
      b.shader->info.internal = false;
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      nir_def *s0 = emit_checked_ubo_sum(&b, d0, 3, 0x10); /* 12 < 16 */
      nir_store_global(&b, s0, out_ptr, .write_mask = 1, .align_mul = 4);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
      EXPECT_FALSE(progress);
      ralloc_free(b.shader);
   }

   /* 2. Internal meta shaders do not split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo internal");
      ASSERT_TRUE(b.shader->info.internal);
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      nir_def *s0 = emit_checked_ubo_sum(&b, d0, 5, 0x10);
      nir_store_global(&b, s0, out_ptr, .write_mask = 1, .align_mul = 4);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
      EXPECT_FALSE(progress);
      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, SharedMemoryAndBarrierComputeSplitsSafely)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo shared barrier");
   b.shader->info.internal = false;
   b.shader->info.shared_size = 256;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
   nir_def *s0 = emit_checked_ubo_sum(&b, d0, 5, 0x10); /* 20 checks */

   nir_def *sh_off = nir_ishl_imm(&b, lid, 2);
   nir_store_shared(&b, s0, sh_off, .write_mask = 1, .align_mul = 4);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *peer = nir_load_shared(
      &b, 1, 32, nir_ishl_imm(&b, nir_ixor(&b, lid, nir_imm_int(&b, 1)), 2),
      .align_mul = 4);
   nir_store_global(&b, nir_iadd(&b, s0, peer),
                    nir_iadd(&b, out_ptr, nir_u2u64(&b, sh_off)),
                    .write_mask = 1, .align_mul = 4);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
   EXPECT_TRUE(progress);

   nir_divergence_analysis(b.shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = find_first_if(impl);
   ASSERT_NE(nif, nullptr);
   /* all_ok must be strictly uniform so every thread in the workgroup takes
    * the same arm across the shared-memory barrier. */
   EXPECT_FALSE(nif->condition.ssa->divergent);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 20u);

   auto count_barriers = [](struct exec_list *cf_list) {
      unsigned n = 0;
      foreach_list_typed(nir_cf_node, node, node, cf_list) {
         if (node->type != nir_cf_node_block)
            continue;
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_barrier)
               n++;
         }
      }
      return n;
   };
   EXPECT_EQ(count_barriers(&nif->then_list), 1u);
   EXPECT_EQ(count_barriers(&nif->else_list), 1u);

   /* End-to-end AGX3B compilation with shared memory + barrier. */
   struct agx_shader_key key = make_g17p_key();
   key.no_preamble = true;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(UboGranuleZeroPage, Collapses64BGranulesAndRespectsBoundaryEdges)
{
   /* 1. 64 constant-offset UBO words across 4 64-byte granules (16 vec4 loads,
    * 64 bounds_agx) collapse to 4 zero-page pointer muxes and 0 bounds_agx
    * (-93.75% checks, -100% bounds_agx). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ubo granule 64 collapse");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, d0, 0),
                                             nir_channel(&b, d0, 1));
      nir_def *size = nir_channel(&b, d0, 2);

      nir_def *acc = nir_imm_int(&b, 0);
      for (unsigned vec = 0; vec < 16; ++vec) {
         const uint32_t granule = (vec * 16u) & ~63u;
         nir_def *v = nir_load_constant_agx(
            &b, 4, 32, base, nir_imm_int(&b, vec),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE |
                                                 ACCESS_UBO_GRANULE_64_AGX),
            .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *w = nir_bounds_agx(&b, nir_channel(&b, v, c),
                                        nir_imm_int(&b, granule + 1u), size);
            acc = nir_iadd(&b, acc, w);
         }
      }
      nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);

      EXPECT_EQ(count_bounds_in_cf_list(&b.impl->body), 64u);
      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_ubo_granule_zero_page);
      EXPECT_TRUE(progress);
      nir_validate_shader(b.shader, "after ubo granule zero page");
      EXPECT_EQ(count_bounds_in_cf_list(&b.impl->body), 0u);

      unsigned zero_page_muxes = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.bit_size == 64 &&
                nir_src_is_const(alu->src[2].src) &&
                nir_alu_src_as_uint(alu->src[2]) == AGX_ZERO_PAGE_ADDRESS) {
               zero_page_muxes++;
            }
         }
      }
      EXPECT_EQ(zero_page_muxes, 4u);

      /* End-to-end AGX3B compilation succeeds cleanly. */
      struct agx_shader_key key = make_g17p_key();
      key.no_preamble = true;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Exact 64B boundary edge cases (offsets 60, 64, 68 across sizes
    * 0, 64, 65, 128): verify zero-page redirect evaluates exact OOB behavior,
    * while unmarked SSBOs, boundary-straddling loads (offset 60 vec2), and
    * loads >= AGX_ZERO_PAGE_SIZE stay untouched. */
   const struct {
      uint32_t size;
      bool exp_60_valid;
      bool exp_64_valid;
      bool exp_68_valid;
   } cases[] = {
      {0u,   false, false, false},
      {64u,  true,  false, false},
      {65u,  true,  true,  true},
      {128u, true,  true,  true},
   };
   const uint64_t ubo_base = UINT64_C(0x400000000);
   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.size);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ubo granule boundary");
      b.shader->info.internal = false;

      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, d0, 0),
                                             nir_channel(&b, d0, 1));
      nir_def *size = nir_channel(&b, d0, 2);

      /* Granule 0: offsets 56 and 60 (both inside [0, 64)). */
      nir_def *l56 = nir_load_constant_agx(
         &b, 1, 32, base, nir_imm_int(&b, 14),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *l60 = nir_load_constant_agx(
         &b, 1, 32, base, nir_imm_int(&b, 15),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *w56 = nir_bounds_agx(&b, l56, nir_imm_int(&b, 1), size);
      nir_def *w60 = nir_bounds_agx(&b, l60, nir_imm_int(&b, 1), size);

      /* Granule 64: offsets 64 and 68 (both inside [64, 128)). */
      nir_def *l64 = nir_load_constant_agx(
         &b, 1, 32, base, nir_imm_int(&b, 16),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *l68 = nir_load_constant_agx(
         &b, 1, 32, base, nir_imm_int(&b, 17),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *w64 = nir_bounds_agx(&b, l64, nir_imm_int(&b, 65), size);
      nir_def *w68 = nir_bounds_agx(&b, l68, nir_imm_int(&b, 65), size);

      /* Negative controls:
       * (a) Unmarked read-only SSBO (no ACCESS_UBO_GRANULE_64_AGX) at offset 64/68
       * (b) Straddling vec2 at offset 60 (bytes [60, 68) crosses 64B boundary)
       * (c) Load at offset 65536 (>= AGX_ZERO_PAGE_SIZE) */
      nir_def *ssbo = nir_load_constant_agx(
         &b, 2, 32, base, nir_imm_int(&b, 16),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *ssbo0 = nir_bounds_agx(&b, nir_channel(&b, ssbo, 0),
                                      nir_imm_int(&b, 65), size);
      nir_def *ssbo1 = nir_bounds_agx(&b, nir_channel(&b, ssbo, 1),
                                      nir_imm_int(&b, 65), size);

      nir_def *straddle = nir_load_constant_agx(
         &b, 2, 32, base, nir_imm_int(&b, 15),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *st0 = nir_bounds_agx(&b, nir_channel(&b, straddle, 0),
                                    nir_imm_int(&b, 1), size);
      nir_def *st1 = nir_bounds_agx(&b, nir_channel(&b, straddle, 1),
                                    nir_imm_int(&b, 1), size);

      nir_def *past_zp = nir_load_constant_agx(
         &b, 2, 32, base, nir_imm_int(&b, AGX_ZERO_PAGE_SIZE / 4),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *pz0 = nir_bounds_agx(&b, nir_channel(&b, past_zp, 0),
                                    nir_imm_int(&b, AGX_ZERO_PAGE_SIZE + 1), size);
      nir_def *pz1 = nir_bounds_agx(&b, nir_channel(&b, past_zp, 1),
                                    nir_imm_int(&b, AGX_ZERO_PAGE_SIZE + 1), size);

      nir_def *sum = nir_iadd(&b, nir_iadd(&b, w56, w60), nir_iadd(&b, w64, w68));
      sum = nir_iadd(&b, sum, nir_iadd(&b, ssbo0, ssbo1));
      sum = nir_iadd(&b, sum, nir_iadd(&b, st0, st1));
      sum = nir_iadd(&b, sum, nir_iadd(&b, pz0, pz1));
      nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_ubo_granule_zero_page(b.shader));
      nir_validate_shader(b.shader, "ubo granule boundary cases");

      /* 4 valid UBO checks dropped; 6 negative-control checks preserved. */
      EXPECT_EQ(count_bounds_in_cf_list(&b.impl->body), 6u);

      /* Substitute concrete base & size and constant-fold to verify exact
       * zero-page address selection for offsets 60, 64, and 68! */
      b.cursor = nir_after_instr(nir_def_instr(d0));
      nir_def_rewrite_uses(base, nir_imm_int64(&b, ubo_base));
      nir_def_rewrite_uses(size, nir_imm_int(&b, tc.size));
      bool cf;
      do {
         cf = false;
         NIR_PASS(cf, b.shader, nir_opt_copy_prop);
         NIR_PASS(cf, b.shader, nir_opt_constant_folding);
         NIR_PASS(cf, b.shader, nir_opt_algebraic);
         NIR_PASS(cf, b.shader, nir_opt_dce);
      } while (cf);

      auto check_load_base = [&](nir_def *ld_def, bool expect_valid) {
         nir_intrinsic_instr *ld = nir_def_as_intrinsic(ld_def);
         ASSERT_TRUE(nir_src_is_const(ld->src[0]));
         uint64_t got = nir_src_as_uint(ld->src[0]);
         EXPECT_EQ(got, expect_valid ? ubo_base : AGX_ZERO_PAGE_ADDRESS);
      };
      check_load_base(l60, tc.exp_60_valid);
      check_load_base(l64, tc.exp_64_valid);
      check_load_base(l68, tc.exp_68_valid);

      ralloc_free(b.shader);
   }

   /* 3. Dynamic-offset aligned UBO granule collapse (64B ishl-6, 16B imul-0x50
    * + iadd-0x10) plus negative guards (non-16B-aligned stride, sign_extend=1,
    * check_off past granule_B). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "ubo granule dyn aligned");
      b.shader->info.internal = false;

      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, d0, 0),
                                             nir_channel(&b, d0, 1));
      nir_def *size = nir_channel(&b, d0, 2);

      const enum gl_access_qualifier ubo64 =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                    ACCESS_CAN_SPECULATE |
                                    ACCESS_UBO_GRANULE_64_AGX);

      nir_def *acc = nir_imm_int(&b, 0);

      /* (a) 64B-aligned dynamic index (tid << 6): 4 vec4s = 16 bounds_agx. */
      nir_def *idx64 = nir_ishl_imm(&b, tid, 6);
      nir_def *rem64 = nir_usub_sat(&b, size, idx64);
      for (unsigned v = 0; v < 4; ++v) {
         const unsigned field =
            AGX_NIR_MEMORY_INDEX_BYTES |
            ((v * 16u) << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
         nir_def *ld = nir_load_constant_agx(
            &b, 4, 32, base, idx64, .access = ubo64, .base = (int)field,
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *w = nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                        nir_imm_int(&b, v * 16u + c * 4u + 4u),
                                        rem64);
            acc = nir_iadd(&b, acc, w);
         }
      }

      /* (b) 16B-aligned dynamic index (tid * 0x50 + 0x10): 1 vec4 = 4 checks. */
      nir_def *idx16 = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 0x50), 0x10);
      nir_def *rem16 = nir_usub_sat(&b, size, idx16);
      nir_def *ld16 = nir_load_constant_agx(
         &b, 4, 32, base, idx16, .access = ubo64,
         .base = AGX_NIR_MEMORY_INDEX_BYTES, .format = PIPE_FORMAT_R32_UINT,
         .sign_extend = 0);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *w = nir_bounds_agx(&b, nir_channel(&b, ld16, c),
                                     nir_imm_int(&b, c * 4u + 4u), rem16);
         acc = nir_iadd(&b, acc, w);
      }

      /* Negative (c): 4B-aligned stride (tid * 12) -> must NOT collapse. */
      nir_def *idx12 = nir_imul_imm(&b, tid, 12);
      nir_def *rem12 = nir_usub_sat(&b, size, idx12);
      nir_def *ld12 = nir_load_constant_agx(
         &b, 4, 32, base, idx12, .access = ubo64,
         .base = AGX_NIR_MEMORY_INDEX_BYTES, .format = PIPE_FORMAT_R32_UINT,
         .sign_extend = 0);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *w = nir_bounds_agx(&b, nir_channel(&b, ld12, c),
                                     nir_imm_int(&b, c * 4u + 4u), rem12);
         acc = nir_iadd(&b, acc, w);
      }

      /* Negative (d): sign_extend=1 on dynamic index -> must NOT collapse. */
      nir_def *ld_se = nir_load_constant_agx(
         &b, 4, 32, base, idx64, .access = ubo64,
         .base = AGX_NIR_MEMORY_INDEX_BYTES, .format = PIPE_FORMAT_R32_UINT,
         .sign_extend = 1);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *w = nir_bounds_agx(&b, nir_channel(&b, ld_se, c),
                                     nir_imm_int(&b, c * 4u + 4u), rem64);
         acc = nir_iadd(&b, acc, w);
      }

      /* Negative (e): checks straddling a 16B granule boundary ({12,16,20,24})
       * -> must NOT collapse. */
      nir_def *ld_past = nir_load_constant_agx(
         &b, 4, 32, base, idx16, .access = ubo64,
         .base = AGX_NIR_MEMORY_INDEX_BYTES, .format = PIPE_FORMAT_R32_UINT,
         .sign_extend = 0);
      for (unsigned c = 0; c < 4; ++c) {
         nir_def *w = nir_bounds_agx(&b, nir_channel(&b, ld_past, c),
                                     nir_imm_int(&b, c * 4u + 12u), rem16);
         acc = nir_iadd(&b, acc, w);
      }

      nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);

      EXPECT_EQ(count_bounds_in_cf_list(&b.impl->body), 32u);
      EXPECT_TRUE(agx_nir_opt_ubo_granule_zero_page(b.shader));
      nir_validate_shader(b.shader, "after dynamic ubo granule zero page");
      /* 20 valid checks dropped (16 + 4); 12 negative controls preserved. */
      EXPECT_EQ(count_bounds_in_cf_list(&b.impl->body), 12u);

      /* End-to-end compilation succeeds cleanly. */
      struct agx_shader_key key = make_g17p_key();
      key.no_preamble = true;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, PeelsUsubSatWindowAndMergesDuplicateDesc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo usub_sat merge");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   /* Two separate loads of the exact same UBO descriptor (idx=2):
    * - d0_a uses direct bounds_agx up to 0x220 (8 checks)
    * - d0_b uses usub_sat(d0_b.z, 707) window with imm up to 61 => max_end=768 (12 checks) */
   nir_def *d0_a = emit_ubo_desc(&b, tbl, 2);
   nir_def *acc = emit_checked_ubo_sum(&b, d0_a, 2, 0x20); /* 8 checks, max_end=0x220 */

   nir_def *d0_b = emit_ubo_desc(&b, tbl, 2);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, d0_b, 0),
                                          nir_channel(&b, d0_b, 1));
   nir_def *rem = nir_usub_sat(&b, nir_channel(&b, d0_b, 2), nir_imm_int(&b, 707));
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *v = nir_load_constant_agx(
         &b, 4, 32, base, nir_imm_int(&b, 44 + i),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      for (unsigned c = 0; c < 4; ++c) {
         uint32_t imm = i * 16 + c * 4 + 17; /* max: 32 + 12 + 17 = 61 => 707+61=768 */
         nir_def *w = nir_bounds_agx(&b, nir_channel(&b, v, c),
                                     nir_imm_int(&b, imm), rem);
         acc = nir_iadd(&b, acc, w);
      }
   }
   nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
   EXPECT_TRUE(progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = find_first_if(impl);
   ASSERT_NE(nif, nullptr);

   /* Both duplicate descriptor loads merge into one coarse predicate:
    * uge(desc.z, 768), with 0 bounds_agx on fast path and all 20 on slow path. */
   nir_alu_instr *cond_alu = nir_def_as_alu_or_null(nif->condition.ssa);
   ASSERT_NE(cond_alu, nullptr);
   EXPECT_EQ(cond_alu->op, nir_op_uge);
   EXPECT_TRUE(nir_src_is_const(cond_alu->src[1].src));
   EXPECT_EQ(nir_alu_src_as_uint(cond_alu->src[1]), 768u);

   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 20u);

   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, VertexShaderSkipped)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "coarse ubo vertex skipped");
   b.shader->info.internal = false;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
   nir_def *s0 = emit_checked_ubo_sum(&b, d0, 5, 0x10); /* 20 checks */
   nir_store_output(&b, s0, nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 1,
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});

   EXPECT_FALSE(agx_nir_opt_coarse_ubo_bounds(b.shader, NULL, false));
   EXPECT_EQ(find_first_if(nir_shader_get_entrypoint(b.shader)), nullptr);

   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, FragmentDirectExportOfBoundsAgx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "coarse ubo direct bounds export");
   b.shader->info.internal = false;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 3);
   nir_def *s0 = emit_checked_ubo_sum(&b, d0, 4, 0x20); /* 16 checks */

   /* 17th check whose bounds_agx result is passed directly to export_agx. */
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, d0, 0),
                                          nir_channel(&b, d0, 1));
   nir_def *size = nir_channel(&b, d0, 2);
   nir_def *v = nir_load_constant_agx(
      &b, 1, 32, base, nir_imm_int(&b, 0x24),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
   nir_def *direct_bound =
      nir_bounds_agx(&b, v, nir_imm_int(&b, 0x24 * 16 + 4), size);

   nir_export_agx(&b, s0, .base = 8);
   nir_export_agx(&b, direct_bound, .base = 10);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, NULL, false);
   EXPECT_TRUE(progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *nif = find_first_if(impl);
   ASSERT_NE(nif, nullptr);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 17u);

   /* Verify the fast-path phi input is live and not the deleted bounds_agx,
    * and that end-to-end AGX3B compilation succeeds cleanly. */
   struct agx_shader_key key = make_g17p_key();
   key.fs.nr_samples = 1;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, CapsLargeShadersAndSparseBoundsDensity)
{
   /* 1. Large shader (> 2048 main instructions) must not clone whole body even
    * with dense bounds_agx checks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo over 2048");
      b.shader->info.internal = false;
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      /* 120 vec4s => 480 bounds_agx checks and > 2400 NIR instructions. */
      nir_def *sum = emit_checked_ubo_sum(&b, d0, 120, 0x10);
      nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

      unsigned main_instrs = 0;
      EXPECT_FALSE(agx_nir_opt_coarse_ubo_bounds_ex(b.shader, NULL, false, 0,
                                                    &main_instrs));
      EXPECT_EQ(main_instrs, 0u);
      EXPECT_EQ(find_first_if(nir_shader_get_entrypoint(b.shader)), nullptr);
      ralloc_free(b.shader);
   }

   /* 2. Sparse bounds_agx density (total_checks * 16 < main_instrs) must not
    * clone the whole shader body for a handful of checks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo sparse density");
      b.shader->info.internal = false;
      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
      /* 4 vec4s => 16 checks (threshold 16*16 = 256 instrs), padded with 350
       * non-bounds ALU ops so instr_count > 400. */
      nir_def *acc = emit_checked_ubo_sum(&b, d0, 4, 0x10);
      for (unsigned i = 0; i < 350; ++i)
         acc = nir_ixor(&b, acc, nir_iadd_imm(&b, gid, i + 1));
      nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_coarse_ubo_bounds(b.shader, NULL, false));
      EXPECT_EQ(find_first_if(nir_shader_get_entrypoint(b.shader)), nullptr);
      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, LargeShaderRollbackPredicateAndCompile)
{
   /* Verify rollback rejects occupancy drops, scratch growth, and spill growth,
    * while accepting equal-or-better compiles. */
   struct agx_shader_info base = {};
   base.nr_gprs = 96; /* 1024 threads */
   base.scratch_size = 0;
   base.stats.spills = 0;
   base.stats.fills = 0;
   base.ra_spill_ops = 0;

   struct agx_shader_info good = base;
   EXPECT_FALSE(agx_coarse_ubo_should_rollback(&base, &good));

   struct agx_shader_info lower_occ = base;
   lower_occ.nr_gprs = 128; /* drops occupancy tier */
   EXPECT_TRUE(agx_coarse_ubo_should_rollback(&base, &lower_occ));

   struct agx_shader_info more_scratch = base;
   more_scratch.scratch_size = 32;
   EXPECT_TRUE(agx_coarse_ubo_should_rollback(&base, &more_scratch));

   struct agx_shader_info more_spills = base;
   more_spills.stats.spills = 1;
   EXPECT_TRUE(agx_coarse_ubo_should_rollback(&base, &more_spills));

   struct agx_shader_info more_ra_spills = base;
   more_ra_spills.ra_spill_ops = 2;
   EXPECT_TRUE(agx_coarse_ubo_should_rollback(&base, &more_ra_spills));

   /* Build a shader with 1024 < instr_count <= 2048 and dense bounds_agx
    * (total_checks * 16 >= instr_count) so coarse fires and triggers the
    * >1024-instruction compile-result rollback verification path end to end. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coarse ubo large rollback e2e");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
   /* 64 vec4s => 256 bounds_agx checks (~1200-1400 NIR instrs). */
   nir_def *sum = emit_checked_ubo_sum(&b, d0, 64, 0x10);
   nir_def *res = nir_iadd(&b, sum, gid);
   nir_store_global(&b, res,
                    nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))),
                    .write_mask = 1, .align_mul = 4);

   /* First confirm coarse fires with > 1024 instrs on a clone. */
   nir_shader *probe = nir_shader_clone(NULL, b.shader);
   unsigned probe_instrs = 0;
   EXPECT_TRUE(agx_nir_opt_coarse_ubo_bounds_ex(probe, NULL, false, 0,
                                                &probe_instrs));
   EXPECT_GT(probe_instrs, 1024u);
   EXPECT_LE(probe_instrs, 2048u);
   ralloc_free(probe);

   /* End-to-end AGX3B compilation (with no_preamble so coarse runs on the
    * >1024-instr body and invokes the rollback guard). */
   struct agx_shader_key key = make_g17p_key();
   key.no_preamble = true;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, FragmentPreambleFlagUses496HalfLimit)
{
   /* 1. Fragment shader with preamble_size=300 (> old 252 limit) places the
    * coarse predicate flag in @preamble at 300 -> 302. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "frag preamble 300");
      b.shader->info.internal = false;

      nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_def *pv = nir_load_preamble(&pb, 1, 32, .base = 0);
      nir_store_preamble(&pb, nir_iadd_imm(&pb, pv, 1), .base = 298);

      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 1);
      nir_def *sum = emit_checked_ubo_sum(&b, d0, 5, 0x10); /* 20 checks */
      nir_export_agx(&b, sum, .base = 8);

      uint16_t pre_size = 300;
      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, &pre_size,
               true);
      EXPECT_TRUE(progress);
      EXPECT_EQ(pre_size, 302u);
      ralloc_free(b.shader);
   }

   /* 2. Fragment shader at 496 halves must not emit the preamble flag into
    * the reserved spill/blend tail above 496. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "frag preamble 496");
      b.shader->info.internal = false;

      nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
      nir_def *pv = nir_load_preamble(&pb, 1, 32, .base = 0);
      nir_store_preamble(&pb, nir_iadd_imm(&pb, pv, 1), .base = 494);

      nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
      nir_def *d0 = emit_ubo_desc(&b, tbl, 1);
      nir_def *sum = emit_checked_ubo_sum(&b, d0, 5, 0x10); /* 20 checks */
      nir_export_agx(&b, sum, .base = 8);

      uint16_t pre_size = 496;
      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_coarse_ubo_bounds, &pre_size,
               true);
      EXPECT_TRUE(progress);
      EXPECT_EQ(pre_size, 496u);
      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, OverflowingLargeShaderSplitsUpTo6144Instrs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "coarse ubo overflow >2048");
   b.shader->info.internal = false;

   nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);
   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *pv = nir_load_preamble(&pb, 1, 32, .base = 0);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, pv, 1), .base = 438);

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *d0 = emit_ubo_desc(&b, tbl, 0);
   /* 120 vec4s => 480 bounds_agx checks and > 2400 NIR instructions. */
   nir_def *sum = emit_checked_ubo_sum(&b, d0, 120, 0x10);
   nir_export_agx(&b, sum, .base = 8);

   uint16_t pre_size = 440; /* >= 400 overflow threshold */
   unsigned main_instrs = 0;
   EXPECT_TRUE(agx_nir_opt_coarse_ubo_bounds_ex(b.shader, &pre_size, true, 0,
                                                &main_instrs));
   EXPECT_GT(main_instrs, 2048u);
   EXPECT_LE(main_instrs, 6144u);
   EXPECT_EQ(pre_size, 442u);

   nir_if *nif = find_first_if(nir_shader_get_entrypoint(b.shader));
   ASSERT_NE(nif, nullptr);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->then_list), 0u);
   EXPECT_EQ(count_bounds_in_cf_list(&nif->else_list), 480u);

   ralloc_free(b.shader);
}

TEST(CoarseUboBounds, WordBoundsGranule64UpperBoundNoOob)
{
   /* Regression test: an 8-bit robust load at constant offset 1048512 has
    * exclusive end == 1048513 ((end & 63) == 1, ((end - 1) >> 6) == 16383),
    * which gives units = ((end - 1) >> 6) + 1 == 16384 -> window == 64.
    * agx_nir_lower_word_bounds() must exclude it so it never indexes past
    * windows[64] / window_words[64], while preserving exact bounds semantics
    * for both the excluded check and lower in-range 64B-granule checks. */
   const uint32_t test_sizes[] = {0u, 1048448u, 1048449u, 1048512u, 1048513u,
                                  UINT32_MAX};
   for (uint32_t sz : test_sizes) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "word bounds granule64 oob");
      b.shader->info.internal = false;

      nir_function_impl *pre_impl = nir_shader_get_preamble(b.shader);
      nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));

      nir_def *size = nir_load_preamble(&pb, 1, 32, .base = 0);
      nir_def *v0 = nir_imm_int(&pb, 0x1111u);
      nir_def *v1 = nir_imm_int(&pb, 0x2222u);
      nir_def *v2 = nir_imm_int(&pb, 0x3333u);
      nir_def *v3 = nir_imm_int(&pb, 0x4444u);
      nir_def *v_edge = nir_imm_int(&pb, 0x5555u);

      /* In-range 64B-granule checks (enough to make rewriting cheaper:
       * byte_cost = 5 > word_cost = 2 + 2 = 4): ends 257, 321, 385, 449
       * (window 0), plus max valid end 1048449 (units 16383, window 63). */
      nir_def *c0 = nir_bounds_agx(&pb, v0, nir_imm_int(&pb, 257u), size);
      nir_def *c1 = nir_bounds_agx(&pb, v1, nir_imm_int(&pb, 321u), size);
      nir_def *c2 = nir_bounds_agx(&pb, v2, nir_imm_int(&pb, 385u), size);
      nir_def *c3 = nir_bounds_agx(&pb, v3, nir_imm_int(&pb, 449u), size);
      nir_def *c4 = nir_bounds_agx(&pb, v3, nir_imm_int(&pb, 1048449u), size);

      /* Out-of-range 64B-granule check: end == 1048513 (offset 1048512, 8-bit). */
      nir_def *c_edge =
         nir_bounds_agx(&pb, v_edge, nir_imm_int(&pb, 1048513u), size);

      nir_def *sum = nir_iadd(&pb, nir_iadd(&pb, c0, c1),
                              nir_iadd(&pb, nir_iadd(&pb, c2, c3), c4));
      nir_store_preamble(&pb, sum, .base = 4);
      nir_store_preamble(&pb, c_edge, .base = 6);

      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
      nir_def *r0 = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *r1 = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_store_global(&b, nir_iadd(&b, r0, r1), out_ptr, .write_mask = 1,
                       .align_mul = 4);

      EXPECT_TRUE(agx_nir_lower_word_bounds(b.shader));
      nir_validate_shader(b.shader, "word bounds granule64 oob");

      /* The excluded end == 1048513 check must remain as an exact bounds_agx
       * with constant end == 1048513. */
      bool found_edge_bounds = false;
      nir_foreach_block(blk, pre_impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bounds_agx &&
                nir_src_is_const(alu->src[1].src) &&
                nir_alu_src_as_uint(alu->src[1]) == 1048513u) {
               found_edge_bounds = true;
            }
         }
      }
      EXPECT_TRUE(found_edge_bounds);

      /* Substitute concrete size and constant-fold to verify exact bounds for
       * the rewritten in-range checks (including window 63 at end == 1048449). */
      pb.cursor = nir_after_instr(nir_def_instr(size));
      nir_def_rewrite_uses(size, nir_imm_int(&pb, sz));
      bool cf;
      do {
         cf = false;
         NIR_PASS(cf, b.shader, nir_opt_copy_prop);
         NIR_PASS(cf, b.shader, nir_opt_constant_folding);
         NIR_PASS(cf, b.shader, nir_opt_algebraic);
         NIR_PASS(cf, b.shader, nir_opt_dce);
      } while (cf);

      /* Verify the rewritten sum stored at preamble base 4 matches exact
       * end <= sz semantics. */
      uint32_t expected_sum = (257u <= sz ? 0x1111u : 0u) +
                              (321u <= sz ? 0x2222u : 0u) +
                              (385u <= sz ? 0x3333u : 0u) +
                              (449u <= sz ? 0x4444u : 0u) +
                              (1048449u <= sz ? 0x4444u : 0u);
      bool checked_sum = false;
      nir_foreach_block(blk, pre_impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble &&
                nir_intrinsic_base(intr) == 4) {
               ASSERT_TRUE(nir_src_is_const(intr->src[0]));
               EXPECT_EQ(nir_src_as_uint(intr->src[0]), expected_sum);
               checked_sum = true;
            }
         }
      }
      EXPECT_TRUE(checked_sum);

      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, FastOutsSkipMetadataWhenInapplicable)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fastout_wave3_plain");
   b.shader->info.internal = false;
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *sum = nir_iadd(&b, x, y);
   nir_store_global(&b, sum, base, .align_mul = 4);
   nir_validate_shader(b.shader, "before wave3 fastouts");

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_coarse_ubo_bounds(b.shader, NULL, false));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_share_diamond_guarded_loads(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_narrow_u8_fadd_tree(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_half_bitfield_extract(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   b.impl->valid_metadata = nir_metadata_none;
   EXPECT_FALSE(agx_nir_opt_narrow_signed_half(b.shader));
   EXPECT_EQ(b.impl->valid_metadata, nir_metadata_none);

   ralloc_free(b.shader);
}

static nir_def *
emit_test_txl(nir_builder *b, nir_def *u, nir_def *v, nir_def *lod,
              nir_def *tex_off, nir_def *samp)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(b, u, v));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_ifs_in_cf_list(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += 1 + count_ifs_in_cf_list(&nif->then_list) +
              count_ifs_in_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_ifs_in_cf_list(&loop->body);
      }
   }
   return n;
}

TEST(BatchRaymarchTex, BatchesDeepTxlLadderAndRejectsShallowOrDependent)
{
   /* 8-step nested raymarch ladder -> 2 batched blocks with batch_size=4. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "raymarch ladder 8");
      /* A successful pass must also account for the untouched preamble. */
      nir_function_impl *pre = nir_shader_get_preamble(b.shader);
      nir_builder pb = nir_builder_at(nir_before_impl(pre));
      nir_store_preamble(&pb, nir_imm_float(&pb, 0.5f), .base = 0);
      nir_metadata_require(pre, nir_metadata_block_index);

      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *v = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *z = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *du = nir_load_preamble(&b, 1, 32, .base = 12);
      nir_def *dv = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *dz = nir_load_preamble(&b, 1, 32, .base = 20);
      nir_def *lod = nir_imm_float(&b, 0.0f);
      nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 24);
      nir_def *samp = nir_load_preamble(&b, 1, 32, .base = 28);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 32);
      nir_def *imm_true = nir_imm_true(&b);

      constexpr unsigned STEPS = 8;
      nir_if *ifs[STEPS] = {};
      nir_def *step_u[STEPS] = {}, *step_v[STEPS] = {}, *step_z[STEPS] = {};
      for (unsigned i = 0; i < STEPS; ++i) {
         u = nir_fadd(&b, u, du);
         v = nir_fadd(&b, v, dv);
         z = nir_fadd(&b, z, dz);
         nir_def *t = emit_test_txl(&b, u, v, lod, tex_off, samp);
         nir_def *hit = nir_flt(&b, z, nir_channel(&b, t, 0));
         step_u[i] = u;
         step_v[i] = v;
         step_z[i] = z;
         ifs[i] = nir_push_if(&b, hit);
         nir_push_else(&b, ifs[i]);
      }

      nir_def *res_u = u, *res_v = v, *res_z = z;
      nir_def *res_hit = nir_imm_false(&b);
      for (int i = (int)STEPS - 1; i >= 0; --i) {
         nir_pop_if(&b, ifs[i]);
         res_u = nir_if_phi(&b, step_u[i], res_u);
         res_v = nir_if_phi(&b, step_v[i], res_v);
         res_z = nir_if_phi(&b, step_z[i], res_z);
         res_hit = nir_if_phi(&b, imm_true, res_hit);
      }

      nir_def *out =
         nir_vec4(&b, res_u, res_v, res_z,
                  nir_bcsel(&b, res_hit, nir_imm_float(&b, 1.0f),
                            nir_imm_float(&b, 0.0f)));
      nir_store_global(&b, out, dst, .align_mul = 4);

      EXPECT_EQ(count_ifs_in_cf_list(&b.impl->body), 8u);
      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_batch_raymarch_tex, 4);
      EXPECT_TRUE(progress);
      EXPECT_TRUE(pre->valid_metadata & nir_metadata_block_index);
      nir_validate_shader(b.shader, "raymarch ladder 8");
      EXPECT_EQ(count_ifs_in_cf_list(&b.impl->body), 2u);
      ralloc_free(b.shader);
   }

   /* Negative: shallow 2-step ladder must not be touched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "raymarch shallow 2");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *v = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *du = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *lod = nir_imm_float(&b, 0.0f);
      nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 12);
      nir_def *samp = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 24);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *t0 = emit_test_txl(&b, u, v, lod, tex_off, samp);
      nir_if *if0 = nir_push_if(&b, nir_flt(&b, u, nir_channel(&b, t0, 0)));
      nir_push_else(&b, if0);
      nir_def *u1 = nir_fadd(&b, u, du);
      nir_def *t1 = emit_test_txl(&b, u1, v, lod, tex_off, samp);
      nir_if *if1 = nir_push_if(&b, nir_flt(&b, u1, nir_channel(&b, t1, 0)));
      nir_push_else(&b, if1);
      nir_pop_if(&b, if1);
      nir_def *r1 = nir_if_phi(&b, u1, zero);
      nir_pop_if(&b, if0);
      nir_def *r0 = nir_if_phi(&b, u, r1);
      nir_store_global(&b, r0, dst, .align_mul = 4);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_batch_raymarch_tex, 4);
      EXPECT_FALSE(progress);
      nir_validate_shader(b.shader, "raymarch shallow 2");
      ralloc_free(b.shader);
   }

   /* Negative: dependent step txl (coord uses previous txl.x) must not merge. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "raymarch dependent");
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *v = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lod = nir_imm_float(&b, 0.0f);
      nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 12);
      nir_def *samp = nir_load_preamble(&b, 1, 32, .base = 16);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 24);

      nir_if *ifs[5] = {};
      nir_def *su[5] = {};
      for (unsigned i = 0; i < 5; ++i) {
         nir_def *t = emit_test_txl(&b, u, v, lod, tex_off, samp);
         u = nir_fadd(&b, u, nir_channel(&b, t, 0)); /* dependent! */
         su[i] = u;
         ifs[i] = nir_push_if(&b, nir_flt(&b, u, nir_imm_float(&b, 0.5f)));
         nir_push_else(&b, ifs[i]);
      }
      nir_def *res = u;
      for (int i = 4; i >= 0; --i) {
         nir_pop_if(&b, ifs[i]);
         res = nir_if_phi(&b, su[i], res);
      }
      nir_store_global(&b, res, dst, .align_mul = 4);

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_opt_batch_raymarch_tex, 4);
      EXPECT_FALSE(progress);
      nir_validate_shader(b.shader, "raymarch dependent");
      ralloc_free(b.shader);
   }
}

TEST(CoarseUboBounds, UboGranuleZeroPageUnwrapsConstUsubSatAndBoundsLt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "const ubo usub_sat + bounds_lt");
   b.shader->info.internal = false;

   nir_def *tbl = nir_load_preamble(&b, 1, 64, .base = 16);
   nir_def *desc = emit_ubo_desc(&b, tbl, 0);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *size = nir_channel(&b, desc, 2);

   /* vec4 load at offset 16..31 (inside granule 0 = [0, 64)):
    * ch0 uses bounds_lt_agx(..., 16, size), ch1..3 use bounds_agx(..., 1/5/9,
    * usub_sat(size, 20)). All four share canonical bound = size, granule = 0. */
   nir_def *vec = nir_load_constant_agx(
      &b, 4, 32, base, nir_imm_int(&b, 1),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE |
                                           ACCESS_UBO_GRANULE_64_AGX),
      .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
   nir_def *rem20 = nir_usub_sat(&b, size, nir_imm_int(&b, 20));
   nir_def *c0 =
      nir_bounds_lt_agx(&b, nir_channel(&b, vec, 0), nir_imm_int(&b, 16), size);
   nir_def *c1 =
      nir_bounds_agx(&b, nir_channel(&b, vec, 1), nir_imm_int(&b, 1), rem20);
   nir_def *c2 =
      nir_bounds_agx(&b, nir_channel(&b, vec, 2), nir_imm_int(&b, 5), rem20);
   nir_def *c3 =
      nir_bounds_agx(&b, nir_channel(&b, vec, 3), nir_imm_int(&b, 9), rem20);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, c0, c1), nir_iadd(&b, c2, c3));

   /* Negative test: check_off + const_sub = 65 crosses out of granule 0. */
   nir_def *vec2 = nir_load_constant_agx(
      &b, 2, 32, base, nir_imm_int(&b, 0),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE |
                                           ACCESS_UBO_GRANULE_64_AGX),
      .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *rem64 = nir_usub_sat(&b, size, nir_imm_int(&b, 64));
   nir_def *n0 =
      nir_bounds_agx(&b, nir_channel(&b, vec2, 0), nir_imm_int(&b, 1), rem64);
   nir_def *n1 =
      nir_bounds_agx(&b, nir_channel(&b, vec2, 1), nir_imm_int(&b, 5), rem64);

   nir_store_global(&b, nir_iadd(&b, sum, nir_iadd(&b, n0, n1)),
                    nir_load_preamble(&b, 1, 64, .base = 32), .align_mul = 4);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_ubo_granule_zero_page);
   EXPECT_TRUE(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "const ubo usub_sat + bounds_lt");

   /* vec's 4 checks collapsed (0 remaining), while vec2's 2 cross-granule
    * checks stay untouched. */
   unsigned remaining = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_bounds_agx || alu->op == nir_op_bounds_lt_agx)
            remaining++;
      }
   }
   EXPECT_EQ(remaining, 2u);
   ralloc_free(b.shader);

   /* Regression: inside @preamble, load_preamble(base=16) reads caller input
    * uniforms even if @preamble also writes store_preamble(..., base=16).
    * Must never recurse back into @preamble or treat input slot 16 as a UBO
    * descriptor size. */
   {
      nir_builder b2 = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "preamble self-slot no cycle");
      b2.shader->info.internal = false;
      nir_function_impl *pre = nir_shader_get_preamble(b2.shader);
      nir_builder pb = nir_builder_at(nir_before_impl(pre));
      nir_def *in_sz = nir_load_preamble(&pb, 1, 32, .base = 16);
      nir_def *pbase = nir_load_preamble(&pb, 1, 64, .base = 20);
      nir_def *v = nir_load_constant_agx(
         &pb, 2, 32, pbase, nir_imm_int(&pb, 0),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      nir_def *rem = nir_usub_sat(&pb, in_sz, nir_imm_int(&pb, 16));
      nir_def *r0 =
         nir_bounds_agx(&pb, nir_channel(&pb, v, 0), nir_imm_int(&pb, 1), rem);
      nir_def *r1 =
         nir_bounds_agx(&pb, nir_channel(&pb, v, 1), nir_imm_int(&pb, 5), rem);
      nir_store_preamble(&pb, nir_iadd(&pb, r0, r1), .base = 16);
      nir_store_preamble(&pb, rem, .base = 16);

      nir_store_global(&b2, nir_load_preamble(&b2, 1, 32, .base = 16),
                       nir_load_preamble(&b2, 1, 64, .base = 32),
                       .align_mul = 4);

      bool p2 = false;
      NIR_PASS(p2, b2.shader, agx_nir_opt_ubo_granule_zero_page);
      EXPECT_FALSE(p2);
      nir_validate_shader(b2.shader, "preamble self-slot no cycle");
      ralloc_free(b2.shader);
   }

   /* Dynamic UBO load whose granule offset sits in the dynamic index
    * (e.g. idx = base_idx + 1 with base=2, byte_off=0, checks 20..32 against
    * usub_sat(desc.z, elem * 80)) collapses cleanly on granule 16. */
   {
      nir_builder b3 = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dyn ubo indexed granule");
      nir_def *root = nir_load_preamble(&b3, 1, 64, .base = 0);
      nir_def *desc = nir_load_constant_agx(
         &b3, 4, 32, root, nir_imm_int(&b3, 132),
         .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                              ACCESS_BUFFER_DESCRIPTOR_AGX),
         .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 1);
      nir_def *elem = nir_load_preamble(&b3, 1, 32, .base = 8);
      nir_def *sub = nir_imul_imm(&b3, elem, 80);
      nir_def *rem = nir_usub_sat(&b3, nir_channel(&b3, desc, 2), sub);
      nir_def *base = nir_pack_64_2x32_split(&b3, nir_channel(&b3, desc, 0),
                                             nir_channel(&b3, desc, 1));
      nir_def *idx = nir_iadd_imm(&b3, nir_imul_imm(&b3, elem, 5), 1);
      nir_def *v = nir_load_constant_agx(
         &b3, 4, 32, base, idx,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER |
                                              ACCESS_CAN_SPECULATE |
                                              ACCESS_UBO_GRANULE_64_AGX),
         .base = 2, .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      nir_def *c0 =
         nir_bounds_agx(&b3, nir_channel(&b3, v, 0), nir_imm_int(&b3, 20), rem);
      nir_def *c1 =
         nir_bounds_agx(&b3, nir_channel(&b3, v, 1), nir_imm_int(&b3, 24), rem);
      nir_def *c2 =
         nir_bounds_agx(&b3, nir_channel(&b3, v, 2), nir_imm_int(&b3, 28), rem);
      nir_def *c3 =
         nir_bounds_agx(&b3, nir_channel(&b3, v, 3), nir_imm_int(&b3, 32), rem);
      nir_store_global(&b3, nir_vec4(&b3, c0, c1, c2, c3),
                       nir_load_preamble(&b3, 1, 64, .base = 16),
                       .align_mul = 4);

      bool p3 = false;
      NIR_PASS(p3, b3.shader, agx_nir_opt_ubo_granule_zero_page);
      EXPECT_TRUE(p3);
      nir_validate_shader(b3.shader, "dyn ubo indexed granule");
      unsigned bounds_left = 0;
      nir_foreach_block(block, b3.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_bounds_agx)
               bounds_left++;
         }
      }
      EXPECT_EQ(bounds_left, 0u);
      ralloc_free(b3.shader);
   }
}

} // namespace
