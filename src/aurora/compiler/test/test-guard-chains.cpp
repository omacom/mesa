/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static struct agx_shader_key
g17p_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
agx3c_key(void)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17S;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.reserved_preamble = 16;
   return key;
}

static struct agx_shader_key
g18g_key(void)
{
   struct agx_shader_key key = agx3c_key();
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   return key;
}

static nir_def *
make_load_global(nir_builder *b, unsigned comps, unsigned bits, nir_def *addr,
                 unsigned align_mul, gl_access_qualifier access)
{
   nir_def *def = nir_load_global(b, comps, bits, addr);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(def);
   nir_intrinsic_set_align(intr, align_mul, 0);
   nir_intrinsic_set_access(intr, access);
   return def;
}

static void
make_store_global(nir_builder *b, nir_def *val, nir_def *addr,
                  unsigned align_mul)
{
   nir_intrinsic_instr *intr = nir_store_global(b, val, addr);
   nir_intrinsic_set_align(intr, align_mul, 0);
   nir_intrinsic_set_write_mask(intr, nir_component_mask(val->num_components));
}

/* `scalar | vec.chan`, reading the channel through the ALU source swizzle (as
 * copy propagation leaves it) rather than through a separate mov. */
static nir_def *
ior_channel(nir_builder *b, nir_def *scalar, nir_def *vec, unsigned chan)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_ior);
   alu->src[0].src = nir_src_for_ssa(scalar);
   alu->src[1].src = nir_src_for_ssa(vec);
   alu->src[1].swizzle[0] = chan;
   nir_def_init(&alu->instr, &alu->def, 1, scalar->bit_size);
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

/* pack_64_2x32 of channels `lo` and `hi` of `vec`, through the source
 * swizzle. */
static nir_def *
pack_64_2x32_channels(nir_builder *b, nir_def *vec, unsigned lo, unsigned hi)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_pack_64_2x32);
   alu->src[0].src = nir_src_for_ssa(vec);
   alu->src[0].swizzle[0] = lo;
   alu->src[0].swizzle[1] = hi;
   return nir_builder_alu_instr_finish_and_insert(b, alu);
}

static unsigned
count_ifs(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_if)
            n++;
      }
   }
   return n;
}

static unsigned
count_if_depth_in_list(const struct exec_list *list, unsigned depth,
                       unsigned *max_depth, unsigned *top_level_ifs)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         n++;
         if (depth == 0)
            (*top_level_ifs)++;
         if (depth + 1 > *max_depth)
            *max_depth = depth + 1;
         n += count_if_depth_in_list(&nif->then_list, depth + 1, max_depth,
                                     top_level_ifs);
         n += count_if_depth_in_list(&nif->else_list, depth + 1, max_depth,
                                     top_level_ifs);
      } else if (node->type == nir_cf_node_loop) {
         const nir_loop *loop = nir_cf_node_as_loop(node);
         n += count_if_depth_in_list(&loop->body, depth, max_depth,
                                     top_level_ifs);
      }
   }
   return n;
}

static bool
uses_zero_page_const(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size == 64 &&
                lc->value[0].u64 == AGX_ZERO_PAGE_ADDRESS)
               return true;
         }
      }
   }
   return false;
}

TEST(GuardChains, FuseNestedGuardWithDominatingLoadNoRedirect)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-dom");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *pos_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *vel_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 8);

   /* Dominating unconditional load of pos[wid]. */
   nir_def *self_addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, wid), 3));
   nir_def *self_pos =
      make_load_global(&b, 2, 32, self_addr, 8, (gl_access_qualifier)0);

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *izero = nir_imm_int(&b, 0);
   nir_def *acc_in = nir_imm_int(&b, 1);

   nir_push_if(&b, nir_ine(&b, tid, wid));
   nir_def *j_addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 3));
   nir_def *j_pos =
      make_load_global(&b, 2, 32, j_addr, 8, (gl_access_qualifier)0);
   nir_def *dx = nir_fsub(&b, nir_channel(&b, self_pos, 0),
                          nir_channel(&b, j_pos, 0));
   nir_def *cond = nir_flt(&b, nir_fmul(&b, dx, dx), nir_imm_float(&b, 4.0f));
   nir_push_if(&b, cond);
   nir_def *v_addr =
      nir_iadd(&b, vel_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 3));
   nir_def *vel =
      make_load_global(&b, 2, 32, v_addr, 8, (gl_access_qualifier)0);
   nir_def *fx = nir_fmul(&b, nir_frsq(&b, nir_fmul(&b, dx, dx)),
                          nir_channel(&b, vel, 0));
   nir_def *flag = nir_imm_int(&b, 8);
   nir_pop_if(&b, NULL);
   nir_def *inner_fx = nir_if_phi(&b, fx, zero);
   nir_def *inner_flag = nir_if_phi(&b, flag, izero);
   nir_def *ored = nir_ior(&b, acc_in, inner_flag);
   nir_pop_if(&b, NULL);

   nir_def *out_fx = nir_if_phi(&b, inner_fx, zero);
   nir_def *out_flag = nir_if_phi(&b, ored, acc_in);
   make_store_global(&b, nir_vec2(&b, out_fx, out_flag),
                     nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 3)),
                     8);

   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after fuse-dom");
   EXPECT_EQ(count_ifs(b.shader), 1u);
   /* Dominating load proved pos[tid] safe when tid == wid: no zero-page redirect. */
   EXPECT_FALSE(uses_zero_page_const(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardChains, FuseNestedGuardWithoutDominatingLoadRedirectsToZeroPage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-redir");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *pos_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_push_if(&b, nir_ult(&b, tid, nir_imm_int(&b, 16)));
   nir_def *addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_def *val =
      make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
   nir_push_if(&b, nir_flt(&b, val, nir_imm_float(&b, 1.0f)));
   nir_def *r = nir_frsq(&b, val);
   nir_pop_if(&b, NULL);
   nir_def *inner_r = nir_if_phi(&b, r, zero);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, inner_r, zero);
   make_store_global(&b, res,
                     nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
                     4);

   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after fuse-redir");
   EXPECT_EQ(count_ifs(b.shader), 1u);
   EXPECT_TRUE(uses_zero_page_const(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardChains, DominatingLoadProofComparesEveryPackedAddressChannel)
{
   /* pack_64_2x32 has one destination channel but reads two. With a high
    * word from a different channel (v.xz against v.xy), the dominating load
    * covers another address, so the guarded load must still be redirected.
    * With the same channels the proof holds and nothing is redirected. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      const bool same_hi = mode == 1;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-pack-channels");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *hi_a = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *hi_b = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *v_dom = nir_vec3(&b, nir_ishl_imm(&b, wid, 2), hi_a, hi_b);
      nir_def *self =
         make_load_global(&b, 1, 32, pack_64_2x32_channels(&b, v_dom, 0, 1), 4,
                          (gl_access_qualifier)0);

      nir_push_if(&b, nir_ine(&b, tid, wid));
      nir_def *v_pre = nir_vec3(&b, nir_ishl_imm(&b, tid, 2), hi_a, hi_b);
      nir_def *other = make_load_global(
         &b, 1, 32, pack_64_2x32_channels(&b, v_pre, 0, same_hi ? 1 : 2), 4,
         (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, other, self));
      nir_def *r = nir_frsq(&b, other);
      nir_pop_if(&b, NULL);
      nir_def *inner_r = nir_if_phi(&b, r, zero);
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, inner_r, zero);
      make_store_global(
         &b, res,
         nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fuse-pack-channels");
      EXPECT_EQ(count_ifs(b.shader), 1u);
      EXPECT_EQ(uses_zero_page_const(b.shader), !same_hi) << "mode " << mode;
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, FuseRejectsVectorInnerPhiReadByScalarSuffix)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-vector-phi");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *pos_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *acc_in = nir_imm_int(&b, 1);
   nir_def *zero2 = nir_imm_ivec2(&b, 0, 0);

   nir_push_if(&b, nir_ult(&b, tid, nir_imm_int(&b, 16)));
   nir_def *addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_def *val = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
   nir_push_if(&b, nir_flt(&b, val, nir_imm_float(&b, 1.0f)));
   nir_def *flags =
      nir_vec2(&b, nir_f2i32(&b, nir_frsq(&b, val)), nir_imm_int(&b, 4));
   nir_pop_if(&b, NULL);
   /* 32x2 inner phi whose .x feeds the scalar 32x1 suffix reduction. */
   nir_def *inner_flags = nir_if_phi(&b, flags, zero2);
   nir_def *ored = ior_channel(&b, acc_in, inner_flags, 0);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, ored, acc_in);
   make_store_global(
      &b, res, nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
      4);

   /* Fusing would rebuild the reduction from the 32x2 then-value and feed a
    * vector into the scalar merge phi: the guards must stay as they are. */
   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after fuse-vector-phi");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   ralloc_free(b.shader);
}

TEST(GuardChains, NegativeControlRejectsSideEffectsAndVolatile)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg-fuse");
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_ult(&b, tid, nir_imm_int(&b, 16)));
      const enum gl_access_qualifier acc =
         mode == 0 ? ACCESS_VOLATILE
                   : (mode == 2 ? ACCESS_COHERENT : (gl_access_qualifier)0);
      nir_def *val = make_load_global(&b, 1, 32, addr, 4, acc);
      if (mode == 1)
         make_store_global(&b, val, addr, 4);
      nir_push_if(&b, nir_flt(&b, val, nir_imm_float(&b, 1.0f)));
      nir_def *r = nir_frsq(&b, val);
      nir_pop_if(&b, NULL);
      nir_def *ir = nir_if_phi(&b, r, zero);
      nir_pop_if(&b, NULL);

      make_store_global(&b, nir_if_phi(&b, ir, zero), addr, 4);

      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after neg-fuse");
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, HoistAndCoalesceFourIterNBodyChain)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nbody-chain");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *pos_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *vel_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 8);
   nir_def *r2 = agx_test_load_preamble(&b, 1, 32, 12);

   nir_def *self_pos = make_load_global(
      &b, 2, 32,
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, wid), 3)), 8,
      (gl_access_qualifier)0);
   nir_def *self_vel = make_load_global(
      &b, 2, 32,
      nir_iadd(&b, vel_base, nir_ishl_imm(&b, nir_u2u64(&b, wid), 3)), 8,
      (gl_access_qualifier)0);

   nir_def *acc_x = nir_imm_float(&b, 0.0f);
   nir_def *acc_y = nir_imm_float(&b, 0.0f);
   nir_def *acc_f = nir_imm_int(&b, 0);
   nir_def *zero_i = nir_imm_int(&b, 0);

   for (unsigned k = 0; k < 4; ++k) {
      nir_def *j = k ? nir_iadd_imm(&b, tid, 32 * k) : tid;
      nir_push_if(&b, nir_ine(&b, j, wid));
      nir_def *j_pos = make_load_global(
         &b, 2, 32,
         nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, j), 3)), 8,
         (gl_access_qualifier)0);
      nir_def *dx = nir_fsub(&b, nir_channel(&b, self_pos, 0),
                             nir_channel(&b, j_pos, 0));
      nir_def *dy = nir_fsub(&b, nir_channel(&b, self_pos, 1),
                             nir_channel(&b, j_pos, 1));
      nir_def *d2 =
         nir_ffma(&b, dx, dx, nir_fmul(&b, dy, dy));
      nir_push_if(&b, nir_flt(&b, d2, r2));
      nir_def *j_vel = make_load_global(
         &b, 2, 32,
         nir_iadd(&b, vel_base, nir_ishl_imm(&b, nir_u2u64(&b, j), 3)), 8,
         (gl_access_qualifier)0);
      nir_def *inv = nir_frsq(&b, d2);
      nir_def *nx = nir_fmul(&b, dx, inv);
      nir_def *ny = nir_fmul(&b, dy, inv);
      nir_def *dvx = nir_fsub(&b, nir_channel(&b, self_vel, 0),
                              nir_channel(&b, j_vel, 0));
      nir_def *dvy = nir_fsub(&b, nir_channel(&b, self_vel, 1),
                              nir_channel(&b, j_vel, 1));
      nir_def *dot = nir_ffma(&b, dvx, nx, nir_fmul(&b, dvy, ny));
      nir_def *imp = nir_fmul(&b, dot, nir_imm_float(&b, -0.312f));
      nir_def *nx_acc = nir_ffma(&b, imp, nx, acc_x);
      nir_def *ny_acc = nir_ffma(&b, imp, ny, acc_y);
      nir_def *approaching = nir_flt(&b, dot, nir_imm_float(&b, 0.0f));
      nir_def *sx = nir_bcsel(&b, approaching, nx_acc, acc_x);
      nir_def *sy = nir_bcsel(&b, approaching, ny_acc, acc_y);
      nir_def *sf =
         nir_bcsel(&b, approaching, nir_imm_int(&b, 8), nir_imm_int(&b, 0));
      nir_pop_if(&b, NULL);
      nir_def *ix = nir_if_phi(&b, sx, acc_x);
      nir_def *iy = nir_if_phi(&b, sy, acc_y);
      nir_def *iflg = nir_if_phi(&b, sf, zero_i);
      nir_def *of = nir_ior(&b, acc_f, iflg);
      nir_pop_if(&b, NULL);

      acc_x = nir_if_phi(&b, ix, acc_x);
      acc_y = nir_if_phi(&b, iy, acc_y);
      acc_f = nir_if_phi(&b, of, acc_f);
   }

   make_store_global(
      &b, nir_vec3(&b, acc_x, acc_y, acc_f),
      nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 4)), 16);

   /* Before: 8 ifs (4 top-level nested pairs). */
   EXPECT_EQ(count_ifs(b.shader), 8u);
   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after nbody-chain");

   /* After: 1 top-level coalesced fast-path guard containing 4 inner ifs = 5 ifs total. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   unsigned max_depth = 0, top_ifs = 0;
   unsigned total_ifs = count_if_depth_in_list(&impl->body, 0, &max_depth, &top_ifs);
   EXPECT_EQ(top_ifs, 1u);
   EXPECT_EQ(total_ifs, 5u);
   EXPECT_EQ(max_depth, 2u);
   EXPECT_FALSE(uses_zero_page_const(b.shader));

   /* End-to-end compile on both G17P (AGX3B) and G17S (AGX3C) with zero spills. */
   nir_shader *copy = nir_shader_clone(NULL, b.shader);
   agx_preprocess_nir_g17p(b.shader);
   struct agx_shader_key k17p = g17p_key();
   struct agx_shader_part out17p = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &k17p, &out17p));
   EXPECT_EQ(out17p.info.stats.spills, 0u);
   free(out17p.binary);

   agx_preprocess_nir_m5(copy);
   struct agx_shader_key k3c = agx3c_key();
   struct agx_shader_part out3c = {};
   ASSERT_TRUE(agx_compile_shader_nir(copy, &k3c, &out3c));
   EXPECT_EQ(out3c.info.stats.spills, 0u);
   free(out3c.binary);

   ralloc_free(copy);
   ralloc_free(b.shader);
}

TEST(GuardChains, NegativeControlDoesNotHoistAcrossStoreOrSubgroup)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg-hoist");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_def *r0;
      if (mode == 0) {
         make_store_global(&b, v0, a0, 4);
         r0 = nir_frsq(&b, v0);
      } else {
         r0 = nir_shuffle_xor(&b, v0, nir_imm_int(&b, 1));
      }
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, r0, v0);

      /* Must NOT hoist v1 above the first if (mode 0 has store, mode 1 has subgroup). */
      nir_def *v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *r1 = nir_frsq(&b, v1);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, r1, v1);

      make_store_global(&b, nir_fadd(&b, p0, p1), a0, 4);

      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after neg-hoist");
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, NegativeControlDoesNotHoistAcrossStoreOrBarrierBetweenIfs)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg-mid-fence");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_def *r0 = nir_frsq(&b, v0);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, r0, v0);

      /* Side-effecting / non-reorderable instruction in `mid` between two pure
       * ifs: mode 0 has a global store to the same address loaded below; mode 1
       * has a workgroup memory+execution barrier before a shared load. Neither
       * subsequent load may hoist above the fence or the preceding if. */
      nir_def *v1;
      if (mode == 0) {
         make_store_global(&b, p0, a1, 4);
         v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      } else {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         v1 = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, tid, 2), .align_mul = 4);
      }

      nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *r1 = nir_frsq(&b, v1);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, r1, v1);

      make_store_global(&b, nir_fadd(&b, p0, p1), a0, 4);

      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after neg-mid-fence");
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, HoistPreservesDominanceAcrossUnhoistedMidBlock)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-unhoisted-mid");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_def *a2 =
      nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 64)), 2));

   nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
   nir_def *c0 = nir_flt(&b, v0, nir_imm_float(&b, 1.0f));
   nir_def *c1 = nir_flt(&b, v0, nir_imm_float(&b, 2.0f));

   nir_push_if(&b, c0);
   nir_def *r0 = nir_frsq(&b, v0);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, r0, v0);

   /* mid_1 has only a pure constant/ALU def (no load, not if_1's condition),
    * so mid_1 is not hoisted. Its def must still block dependent instructions
    * in mid_2 from hoisting above if_0. */
   nir_def *scale = nir_fmul(&b, v0, nir_imm_float(&b, 0.9f));

   nir_push_if(&b, c1);
   nir_def *r1 = nir_frsq(&b, p0);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, r1, p0);

   /* mid_2 loads v2 and computes a scaled value + condition depending on
    * `scale` (defined in mid_1). v2 itself is independent and may hoist, but
    * `scaled` and `c2` must remain dominated by `scale`. */
   nir_def *v2 = make_load_global(&b, 1, 32, a2, 4, (gl_access_qualifier)0);
   nir_def *scaled = nir_fmul(&b, v2, scale);
   nir_def *c2 = nir_flt(&b, scaled, nir_imm_float(&b, 1.0f));

   nir_push_if(&b, c2);
   nir_def *r2 = nir_frsq(&b, scaled);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, r2, p1);

   make_store_global(&b, p2, a0, 4);

   agx_nir_opt_guard_chains(b.shader);
   nir_validate_shader(b.shader, "after hoist-unhoisted-mid");
   ralloc_free(b.shader);
}

TEST(GuardChains, HoistSkipsLargeAndLoopContainingIfBodies)
{
   /* Only the wider policy admits a small live set across a large branch. */
   for (bool wide : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-skip-large-if");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 = nir_iadd(
         &b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_def *acc = v0;
      for (unsigned i = 0; i < 70; ++i)
         acc = nir_fmul(&b, acc, nir_imm_float(&b, 1.01f + 0.001f * i));
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, acc, v0);

      nir_def *v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *r1 = nir_frsq(&b, v1);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, r1, p0);

      make_store_global(&b, p1, a0, 4);

      if (wide)
         agx_nir_opt_guard_chains_wide(b.shader);
      else
         agx_nir_opt_guard_chains(b.shader);
      nir_validate_shader(b.shader, "after hoist-skip-large-if");

      nir_block *entry = nir_start_block(b.impl);
      unsigned entry_loads = 0;
      nir_foreach_instr(instr, entry) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global)
            entry_loads++;
      }
      EXPECT_EQ(entry_loads, wide ? 2u : 1u);
      ralloc_free(b.shader);
   }

   /* 2. Pure if body containing a loop must not be hoisted across. */
   for (bool wide : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-skip-loop-if");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 = nir_iadd(
         &b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_loop *loop = nir_push_loop(&b);
      nir_def *tmp = nir_fmul(&b, v0, nir_imm_float(&b, 0.5f));
      nir_break_if(&b, nir_flt(&b, tmp, nir_imm_float(&b, 0.25f)));
      nir_pop_loop(&b, loop);
      nir_pop_if(&b, NULL);

      nir_def *v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *r1 = nir_frsq(&b, v1);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, r1, v0);

      make_store_global(&b, p1, a0, 4);

      if (wide)
         agx_nir_opt_guard_chains_wide(b.shader);
      else
         agx_nir_opt_guard_chains(b.shader);
      nir_validate_shader(b.shader, "after hoist-skip-loop-if");

      nir_block *entry = nir_start_block(b.impl);
      unsigned entry_loads = 0;
      nir_foreach_instr(instr, entry) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global)
            entry_loads++;
      }
      EXPECT_EQ(entry_loads, 1u);
      ralloc_free(b.shader);
   }

   /* 3. Small (<= 64 instrs, loop-free) unrolled guard chain still hoists. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-allow-small-if");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 = nir_iadd(
         &b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_def *acc = v0;
      for (unsigned i = 0; i < 8; ++i)
         acc = nir_fmul(&b, acc, nir_imm_float(&b, 1.01f + 0.001f * i));
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, acc, v0);

      nir_def *v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *r1 = nir_frsq(&b, v1);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, r1, p0);

      make_store_global(&b, p1, a0, 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after hoist-allow-small-if");

      nir_block *entry = nir_start_block(b.impl);
      unsigned entry_loads = 0;
      nir_foreach_instr(instr, entry) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global)
            entry_loads++;
      }
      EXPECT_EQ(entry_loads, 2u);
      ralloc_free(b.shader);
   }
}

static unsigned
count_alu_op_in_block(const nir_block *block, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

TEST(GuardChains, CoalesceRelaxesIneAndBuildsFloatThreshTree)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coalesce-fthresh");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *thr = agx_test_load_preamble(&b, 1, 32, 8);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   nir_def *vals[4];
   nir_def *conds[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *idx = k == 0 ? tid : nir_iadd_imm(&b, tid, 32 * k);
      nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
      vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
      nir_def *neq = nir_ine(&b, idx, wid);
      nir_def *lt = nir_inot(&b, nir_fge(&b, vals[k], thr));
      conds[k] = nir_iand(&b, neq, lt);
   }

   for (unsigned k = 0; k < 4; ++k) {
      nir_push_if(&b, conds[k]);
      nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
      nir_pop_if(&b, NULL);
      acc = nir_if_phi(&b, r, acc);
   }

   make_store_global(
      &b, acc, nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after coalesce-fthresh");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *entry = nir_start_block(impl);
   /* Outer guard uses 3 bcsels (balanced selection tree over 4 floats), and all
    * 4 ine/iand instructions were sunk out of the hot entry block. */
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 3u);
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ine), 0u);
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_iand), 0u);
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ior), 0u);

   nir_cf_node *next = nir_cf_node_next(&entry->cf_node);
   ASSERT_NE(next, nullptr);
   ASSERT_EQ(next->type, nir_cf_node_if);
   nir_block *then_first = nir_if_first_then_block(nir_cf_node_as_if(next));
   EXPECT_EQ(count_alu_op_in_block(then_first, nir_op_ine), 4u);
   EXPECT_EQ(count_alu_op_in_block(then_first, nir_op_iand), 4u);

   /* End-to-end compile on G17P (AGX3B) and G17S (AGX3C) with zero spills. */
   nir_shader *copy = nir_shader_clone(NULL, b.shader);
   agx_preprocess_nir_g17p(b.shader);
   struct agx_shader_key k17p = g17p_key();
   struct agx_shader_part out17p = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &k17p, &out17p));
   EXPECT_EQ(out17p.info.stats.spills, 0u);
   free(out17p.binary);

   agx_preprocess_nir_m5(copy);
   struct agx_shader_key k3c = agx3c_key();
   struct agx_shader_part out3c = {};
   ASSERT_TRUE(agx_compile_shader_nir(copy, &k3c, &out3c));
   EXPECT_EQ(out3c.info.stats.spills, 0u);
   free(out3c.binary);

   ralloc_free(copy);
   ralloc_free(b.shader);
}

TEST(GuardChains, CoalesceFloatThreshTreeVariantsAndRefusals)
{
   /* Positive variants: flt(x, T) with k=3, and fge(T, x) (T on LHS) with k=4. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      const unsigned k_ifs = mode == 0 ? 3u : 4u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fthresh-variant");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);

      nir_def *vals[4];
      nir_def *conds[4];
      for (unsigned k = 0; k < k_ifs; ++k) {
         nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
         nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         conds[k] = mode == 0 ? nir_flt(&b, vals[k], thr)
                              : nir_fge(&b, thr, vals[k]);
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < k_ifs; ++k) {
         nir_push_if(&b, conds[k]);
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, r, acc);
      }
      make_store_global(
         &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fthresh-variant");
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), k_ifs - 1u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ior), 0u);
      ralloc_free(b.shader);
   }

   /* Negative controls: (0) different thresholds, (1) mixed cmp ops, (2) k == 2.
    * Coalescing still runs, but must fall back to ior without emitting bcsel. */
   for (unsigned neg = 0; neg < 3; ++neg) {
      const unsigned k_ifs = neg == 2 ? 2u : 4u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fthresh-refusal");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr0 = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *thr1 = agx_test_load_preamble(&b, 1, 32, 8);

      nir_def *vals[4];
      nir_def *conds[4];
      for (unsigned k = 0; k < k_ifs; ++k) {
         nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
         nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         nir_def *t = (neg == 0 && k == 3) ? thr1 : thr0;
         conds[k] = (neg == 1 && k == 3) ? nir_fge(&b, vals[k], t)
                                         : nir_flt(&b, vals[k], t);
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < k_ifs; ++k) {
         nir_push_if(&b, conds[k]);
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, r, acc);
      }
      make_store_global(
         &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fthresh-refusal");
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 0u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ior), k_ifs - 1u);
      ralloc_free(b.shader);
   }

   /* Negative control for sinking: an `ine` term with a use after `outer` must
    * stay in `entry` rather than sinking into `outer->then_list`. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fthresh-liveout-cond");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);

      nir_def *vals[4];
      nir_def *neqs[4];
      nir_def *conds[4];
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
         nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         neqs[k] = nir_ine(&b, idx, wid);
         conds[k] = nir_iand(&b, neqs[k], nir_flt(&b, vals[k], thr));
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         nir_push_if(&b, conds[k]);
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, r, acc);
      }
      nir_def *final_v = nir_bcsel(&b, neqs[0], acc, nir_imm_float(&b, 1.0f));
      make_store_global(
         &b, final_v, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fthresh-liveout-cond");
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ine), 1u);
      ralloc_free(b.shader);
   }

   /* Unwrap fge(fadd(x_m, bias), 0.0) -> fge(x_m, -bias) when fadd allows ninf
    * and is single-use, sinking the fadds out of the hot entry block. When
    * preserve_inf is set on fadd, keep the fadds in entry instead. */
   for (bool preserve_inf : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fthresh-zero-fadd");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *neg_thr = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *vals[4];
      nir_def *conds[4];
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
         nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         b.fp_math_ctrl = preserve_inf ? nir_fp_preserve_inf : nir_fp_fast_math;
         nir_def *diff = nir_fadd(&b, vals[k], neg_thr);
         b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
         conds[k] = nir_inot(&b, nir_fge(&b, diff, zero));
      }
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         nir_push_if(&b, conds[k]);
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, r, acc);
      }
      make_store_global(
         &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fthresh-zero-fadd");
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 3u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fadd),
                preserve_inf ? 4u : 0u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fneg),
                preserve_inf ? 0u : 1u);
      ralloc_free(b.shader);
   }

   /* Un-CSE'd per-if threshold expressions pulled out of separate nested ifs
    * by fusion+hoisting must be CSE'd before coalescing so try_unwrap_zero_fadd_bias
    * still matches the shared bias across all 4 guards. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fthresh-hoisted-cse-fadd");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *radius = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      /* Dominating unconditional load of pos[wid] so nested loads fuse without
       * zero-page redirect. */
      nir_def *self_addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, wid), 2));
      nir_def *self_v =
         make_load_global(&b, 1, 32, self_addr, 4, (gl_access_qualifier)0);

      nir_def *acc = self_v;
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *idx = k == 0 ? tid : nir_iadd_imm(&b, tid, 32 * k);
         nir_push_if(&b, nir_ine(&b, idx, wid));
         nir_def *addr =
            nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         nir_def *v =
            make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         nir_def *neg_thr = nir_fneg(&b, nir_fmul(&b, radius, radius));
         nir_def *diff = nir_fadd(&b, v, neg_thr);
         nir_push_if(&b, nir_inot(&b, nir_fge(&b, diff, zero)));
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, v));
         nir_pop_if(&b, NULL);
         nir_def *inner_phi = nir_if_phi(&b, r, acc);
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, inner_phi, acc);
      }
      make_store_global(
         &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after fthresh-hoisted-cse-fadd");
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 3u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fadd), 0u);
      /* Only the original hoisted neg_thr fneg remains; no double-fneg emitted. */
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fneg), 1u);
      ralloc_free(b.shader);
   }
}

/* Eight adjacent guarded ifs coalesce into one outer fast-path guard with a
 * 7-bcsel balanced float-threshold tree, and a compact-prefix guarded loop
 * unrolls by 8 (while >2 unconditional dwords/iter or unguarded bodies stay 4). */
TEST(GuardChains, CoalescesEightGuardedIfsAndCompactPrefixLoopUnrollsByEight)
{
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coalesce-8");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *neg_thr = nir_fneg(&b, thr);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *vals[8];
      nir_def *conds[8];
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
         nir_def *addr =
            nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
         vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
         nir_def *diff = nir_fadd(&b, vals[k], neg_thr);
         conds[k] = nir_inot(&b, nir_fge(&b, diff, zero));
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_push_if(&b, conds[k]);
         nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
         nir_pop_if(&b, NULL);
         acc = nir_if_phi(&b, r, acc);
      }
      make_store_global(
         &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
         4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      nir_validate_shader(b.shader, "after coalesce-8");
      EXPECT_EQ(count_ifs(b.shader), 9u);
      nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 7u);
      EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fadd), 0u);
      ralloc_free(b.shader);
   }

   auto run_loop_unroll = [](bool nested_if, unsigned top_load_comps) -> unsigned {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "guarded-unroll8");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *base2 = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *n = agx_test_load_preamble(&b, 1, 32, 8);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 10);
      nir_def *one = nir_imm_float(&b, 1.0f);

      nir_variable *iv_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_store_var(&b, iv_var, tid, 1);
      nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_def *iv = nir_load_var(&b, iv_var);
      nir_break_if(&b, nir_uge(&b, iv, n));
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, iv), 4));
      nir_def *v = make_load_global(&b, top_load_comps, 32, addr, 4,
                                    (gl_access_qualifier)0);
      nir_def *x = nir_channel(&b, v, 0);
      if (nested_if)
         nir_push_if(&b, nir_flt(&b, x, thr));
      nir_def *addr2 =
         nir_iadd(&b, base2, nir_ishl_imm(&b, nir_u2u64(&b, iv), 3));
      nir_def *v2 =
         make_load_global(&b, 2, 32, addr2, 8, (gl_access_qualifier)0);
      nir_def *v2x = nir_channel(&b, v2, 0);
      nir_def *v2y = nir_channel(&b, v2, 1);
      nir_def *t = nir_frsq(&b, x);
      for (unsigned i = 0; i < 32; ++i)
         t = nir_ffma(&b, t, (i & 1) ? v2y : v2x, one);
      nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), t), 1);
      if (nested_if)
         nir_pop_if(&b, NULL);
      nir_store_var(&b, iv_var, nir_iadd_imm(&b, iv, 32), 1);
      nir_pop_loop(&b, loop);

      make_store_global(
         &b, nir_load_var(&b, acc_var),
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);
      nir_lower_vars_to_ssa(b.shader);
      unsigned widest = 0;
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, &widest));
      nir_validate_shader(b.shader, "after guarded-unroll8");
      ralloc_free(b.shader);
      return widest;
   };

   /* Positive: compact guarded prefix (2 top-level dwords, ~48 total instrs) -> 8x. */
   EXPECT_EQ(run_loop_unroll(true, 2), 8u);
   /* Negative control: >2 unconditional top-level loaded dwords/iter stays at 4x. */
   EXPECT_EQ(run_loop_unroll(true, 3), 4u);
   /* Negative control: same size without a nested if stays at 4x. */
   EXPECT_EQ(run_loop_unroll(false, 2), 4u);
}

TEST(GuardChains, CoalesceDoesNotSinkEscapingPhiInitIntoOuterThen)
{
   /* Case 0: relax_ine_conjunction drops `neq` from the outer guard, while
    * `neq` is also the all-false initial value of an escaping phi.
    * Case 1: try_build_float_thresh_tree replaces `conds[0..2]` in the outer
    * guard, while `conds[0]` is also the all-false initial value of an
    * escaping phi.
    * In both cases, sinking superseded condition ALU before creating the outer
    * merge phis moves the all-false value into `outer->then_list`, breaking
    * SSA dominance on the `outer_else` phi edge. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "coalesce-sink-phi-init");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);

      const unsigned k = mode == 0 ? 2u : 3u;
      nir_def *vals[3];
      nir_def *conds[3];
      nir_def *init_bool = NULL;

      if (mode == 0) {
         nir_def *neq = nir_ine(&b, tid, wid);
         init_bool = neq;
         for (unsigned i = 0; i < k; ++i) {
            nir_def *idx = nir_iadd_imm(&b, tid, 32 * i);
            nir_def *addr =
               nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
            vals[i] =
               make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
            conds[i] = nir_iand(&b, neq, nir_flt(&b, vals[i], thr));
         }
      } else {
         for (unsigned i = 0; i < k; ++i) {
            nir_def *idx = nir_iadd_imm(&b, tid, 32 * i);
            nir_def *addr =
               nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
            vals[i] =
               make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
            conds[i] = nir_flt(&b, vals[i], thr);
         }
         init_bool = conds[0];
      }

      nir_def *flag = init_bool;
      for (unsigned i = 0; i < k; ++i) {
         nir_push_if(&b, conds[i]);
         nir_def *r = nir_flt(&b, nir_frsq(&b, vals[i]), thr);
         nir_pop_if(&b, NULL);
         flag = nir_if_phi(&b, r, flag);
      }

      make_store_global(
         &b, nir_b2i32(&b, flag),
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after coalesce-sink-phi-init");
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, SkipsUnreachableGuardRegions)
{
   /* Case 0: unreachable adjacent ifs where if[1]'s condition references a def
    * from inside if[0]'s then arm (valid NIR because unreachable blocks are
    * vacuously dominated).
    * Case 1: unreachable nested guard (try_fuse_nested_guard).
    * Case 2: unreachable hoistable block across a pure if. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unreachable-guards");
      b.shader->info.workgroup_size[0] = 32;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      /* Terminate both arms of an if inside a loop with `break` so the merge
       * block inside the loop is unreachable without ending in a jump itself
       * (and remains valid for nir_divergence_analysis). */
      nir_loop *loop = nir_push_loop(&b);
      nir_push_if(&b, nir_ult(&b, tid, nir_imm_int(&b, 16)));
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *addr0 =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *addr1 =
         nir_iadd(&b, base,
                  nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      if (mode == 0) {
         nir_def *v0 =
            make_load_global(&b, 1, 32, addr0, 4, (gl_access_qualifier)0);
         nir_push_if(&b, nir_flt(&b, v0, thr));
         nir_def *r0 = nir_frsq(&b, v0);
         nir_def *inner_c = nir_flt(&b, r0, thr);
         nir_pop_if(&b, NULL);
         nir_def *a0 = nir_if_phi(&b, r0, zero);

         nir_push_if(&b, inner_c);
         nir_def *r1 = nir_fadd(&b, a0, nir_frsq(&b, v0));
         nir_pop_if(&b, NULL);
         nir_def *a1 = nir_if_phi(&b, r1, a0);
         make_store_global(&b, a1, addr0, 4);
      } else if (mode == 1) {
         nir_push_if(&b, nir_ult(&b, tid, nir_imm_int(&b, 16)));
         nir_def *v =
            make_load_global(&b, 1, 32, addr0, 4, (gl_access_qualifier)0);
         nir_push_if(&b, nir_flt(&b, v, thr));
         nir_def *r = nir_frsq(&b, v);
         nir_pop_if(&b, NULL);
         nir_def *ir = nir_if_phi(&b, r, zero);
         nir_pop_if(&b, NULL);
         nir_def *res = nir_if_phi(&b, ir, zero);
         make_store_global(&b, res, addr0, 4);
      } else {
         nir_def *v0 =
            make_load_global(&b, 1, 32, addr0, 4, (gl_access_qualifier)0);
         nir_push_if(&b, nir_flt(&b, v0, thr));
         nir_def *r0 = nir_frsq(&b, v0);
         nir_pop_if(&b, NULL);
         nir_def *a0 = nir_if_phi(&b, r0, zero);

         nir_def *v1 =
            make_load_global(&b, 1, 32, addr1, 4, (gl_access_qualifier)0);
         nir_push_if(&b, nir_flt(&b, v1, thr));
         nir_def *r1 = nir_fadd(&b, a0, nir_frsq(&b, v1));
         nir_pop_if(&b, NULL);
         nir_def *a1 = nir_if_phi(&b, r1, a0);
         make_store_global(&b, a1, addr0, 4);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before unreachable-guards");
      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after unreachable-guards");
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, DominatingSpeculativeLoadDoesNotSkipZeroPageRedirect)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fuse-spec-dom");
   b.shader->info.workgroup_size[0] = 32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *pos_base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *out_base = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   /* Dominating soft-fault / speculative load: its address is NOT guaranteed
    * mapped, so it cannot prove a non-speculative guarded load fault-safe. */
   nir_def *self_addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, wid), 2));
   nir_def *self_pos =
      make_load_global(&b, 1, 32, self_addr, 4, ACCESS_CAN_SPECULATE);

   nir_push_if(&b, nir_ine(&b, tid, wid));
   nir_def *j_addr =
      nir_iadd(&b, pos_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_def *j_pos =
      make_load_global(&b, 1, 32, j_addr, 4, (gl_access_qualifier)0);
   nir_push_if(&b, nir_flt(&b, j_pos, self_pos));
   nir_def *r = nir_frsq(&b, j_pos);
   nir_pop_if(&b, NULL);
   nir_def *inner_r = nir_if_phi(&b, r, zero);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, inner_r, zero);
   make_store_global(
      &b, res,
      nir_iadd(&b, out_base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after fuse-spec-dom");
   EXPECT_EQ(count_ifs(b.shader), 1u);
   EXPECT_TRUE(uses_zero_page_const(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardChains, FloatThreshFaddBiasUnwrapSkippedUnderFtz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coalesce-ftz-bias");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *thr = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *neg_thr = nir_fneg(&b, thr);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *vals[3];
   nir_def *conds[3];
   for (unsigned k = 0; k < 3; ++k) {
      nir_def *idx = nir_iadd_imm(&b, tid, 32 * k);
      nir_def *addr =
         nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, idx), 2));
      vals[k] = make_load_global(&b, 1, 32, addr, 4, (gl_access_qualifier)0);
      nir_def *diff = nir_fadd(&b, vals[k], neg_thr);
      conds[k] = nir_inot(&b, nir_flt(&b, diff, zero));
   }

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 3; ++k) {
      nir_push_if(&b, conds[k]);
      nir_def *r = nir_fadd(&b, acc, nir_frsq(&b, vals[k]));
      nir_pop_if(&b, NULL);
      acc = nir_if_phi(&b, r, acc);
   }
   make_store_global(
      &b, acc, nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)), 4);

   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after coalesce-ftz-bias");
   EXPECT_EQ(count_ifs(b.shader), 4u);
   nir_block *entry = nir_start_block(nir_shader_get_entrypoint(b.shader));
   /* Under FP32 FTZ, fadd(x, bias) can flush a negative subnormal to -0.0 so
    * !(fadd(x, bias) < 0.0) is true while !(x < -bias) is false; the outer
    * guard must keep the fadd results rather than unwrapping them. */
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_fadd), 3u);
   ralloc_free(b.shader);
}

TEST(GuardUniformBlend, MovesOnlyPrivateArithmetic)
{
   enum scenario { NORMAL, DIVERGENT, EARLY_USE, CHEAP_ARM, SHARED };
   for (auto mode : {NORMAL, DIVERGENT, EARLY_USE, CHEAP_ARM, SHARED}) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "uniform blend");
      b.fp_math_ctrl = nir_fp_exact;
      nir_def *data = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *cond = nir_ine_imm(&b, mode == DIVERGENT ? data : u, 0);
      nir_def *base = nir_fadd(&b, data, u);
      nir_def *v[4];
      for (unsigned j = 0; j < 4; ++j) {
         nir_def *a = base, *d = base;
         for (unsigned i = 0; i < 4; ++i) {
            a = nir_ffma(&b, a, u, data);
            if (mode != CHEAP_ARM)
               d = nir_fmul(&b, d, u);
         }
         v[j] = nir_bcsel(&b, cond, a, d);
         if (mode == EARLY_USE && j == 0)
            nir_fmul(&b, v[j], u);
         if (mode == SHARED && j == 0)
            nir_fadd(&b, d, u);
      }
      nir_def *rgba = nir_vec4(&b, v[0], v[1], v[2], v[3]);
      make_store_global(&b, rgba, nir_load_preamble(&b, 1, 64, .base = 4), 4);
      EXPECT_EQ(agx_nir_guard_uniform_blend(b.shader), mode == NORMAL);
      nir_validate_shader(b.shader, "uniform blend");
      nir_block *entry = nir_start_block(b.impl);
      if (mode == NORMAL) {
         nir_if *branch = nir_block_get_following_if(entry);
         ASSERT_NE(branch, nullptr);
         EXPECT_EQ(branch->condition.ssa, cond);
         EXPECT_EQ(nir_def_instr(base)->block, entry);
         nir_block *left = nir_if_first_then_block(branch);
         nir_block *right = nir_if_first_else_block(branch);
         EXPECT_EQ(count_alu_op_in_block(left, nir_op_ffma), 16u);
         EXPECT_EQ(count_alu_op_in_block(right, nir_op_fmul), 16u);
         nir_foreach_instr(instr, left)
            EXPECT_EQ(nir_instr_as_alu(instr)->fp_math_ctrl, nir_fp_exact);
         for (unsigned j = 0; j < 4; j++) {
            nir_def *val = nir_def_as_alu(rgba)->src[j].src.ssa;
            EXPECT_EQ(nir_def_instr(val)->type, nir_instr_type_phi);
         }
      } else {
         EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 4u);
      }
      ralloc_free(b.shader);
   }
}

TEST(GuardUniformBlend, NestedSharedChannels)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nested channels");
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *v = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *outer = nir_ine_imm(&b, u, 0);
   nir_def *inner = nir_ine_imm(&b, v, 0);

   /* Independent use of the inner predicate outside the effect. */
   nir_def *base = nir_bcsel(&b, inner, x, u);
   base = nir_fadd(&b, base, x);
   nir_def *weight[3], *result[6];
   for (unsigned j = 0; j < 3; ++j) {
      nir_def *a = x, *d = x;
      for (unsigned i = 0; i < 6; ++i) {
         a = nir_ffma(&b, a, u, x);
         d = nir_fmul(&b, d, v);
      }
      weight[j] = nir_bcsel(&b, inner, a, d);
   }
   for (unsigned j = 0; j < 3; ++j)
      weight[j] = nir_ffloor(&b, weight[j]);
   for (unsigned j = 0; j < 6; ++j) {
      nir_def *channel = nir_fmul(&b, base, weight[j % 3]);
      result[j] = nir_bcsel(&b, outer, x, channel);
   }
   for (unsigned j = 0; j < 6; ++j)
      base = nir_fadd(&b, base, result[j]);
   make_store_global(&b, base, nir_load_preamble(&b, 1, 64, .base = 4), 4);

   ASSERT_TRUE(agx_nir_guard_uniform_blend(b.shader));
   nir_validate_shader(b.shader, "outer branch");
   ASSERT_TRUE(agx_nir_guard_uniform_blend(b.shader));
   nir_validate_shader(b.shader, "inner branch");
   EXPECT_FALSE(agx_nir_guard_uniform_blend(b.shader));
   nir_block *entry = nir_start_block(b.impl);
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_bcsel), 1u);
   nir_if *a = nir_block_get_following_if(entry);
   ASSERT_NE(a, nullptr);
   EXPECT_EQ(a->condition.ssa, outer);
   nir_if *d = nir_block_get_following_if(nir_if_first_else_block(a));
   ASSERT_NE(d, nullptr);
   EXPECT_EQ(d->condition.ssa, inner);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_then_block(d), nir_op_ffma), 18u);
   EXPECT_EQ(count_alu_op_in_block(nir_if_first_else_block(d), nir_op_fmul), 18u);
   EXPECT_EQ(count_alu_op_in_block(nir_if_last_else_block(a), nir_op_ffloor), 3u);
   ralloc_free(b.shader);
}

TEST(GuardUniformBlend, PrivateTransferFunction)
{
   for (bool shared : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "transfer function");
      b.fp_math_ctrl = nir_fp_exact;
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *cond = nir_ine_imm(&b, u, 0);
      nir_def *frag = nir_load_frag_coord(&b);
      nir_def *rgb[3];
      for (unsigned j = 0; j < 3; ++j) {
         nir_def *x = nir_channel(&b, frag, j);
         nir_def *log = nir_flog2(&b, x);
         nir_def *y = nir_fexp2(&b, nir_fmul(&b, log, u));
         rgb[j] = nir_bcsel(&b, cond, y, shared ? log : x);
      }
      make_store_global(&b, nir_vec3(&b, rgb[0], rgb[1], rgb[2]),
                        nir_load_preamble(&b, 1, 64, .base = 4), 4);
      EXPECT_EQ(agx_nir_guard_uniform_blend(b.shader), !shared);
      nir_validate_shader(b.shader, "transfer function");
      if (!shared) {
         nir_if *branch = nir_block_get_following_if(nir_start_block(b.impl));
         ASSERT_NE(branch, nullptr);
         nir_block *then_block = nir_if_first_then_block(branch);
         EXPECT_EQ(count_alu_op_in_block(then_block, nir_op_flog2), 3u);
         EXPECT_EQ(count_alu_op_in_block(then_block, nir_op_fexp2), 3u);
      }
      ralloc_free(b.shader);
   }
}

TEST(GuardUniformBlend, G18GCompilesGuardedFragment)
{
   /* Verify G18G (emit_agx3d=true) runs agx_nir_guard_uniform_blend on
    * fragment shaders during full compilation, introducing structured control
    * flow around the private transfer-function arm. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "g18g uniform blend");
   b.shader->info.internal = false;
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ine_imm(&b, u, 0);
   nir_def *frag = nir_load_frag_coord(&b);
   nir_def *rgb[3];
   for (unsigned j = 0; j < 3; ++j) {
      nir_def *x = nir_channel(&b, frag, j);
      nir_def *log = nir_flog2(&b, x);
      nir_def *y = nir_fexp2(&b, nir_fmul(&b, log, u));
      rgb[j] = nir_bcsel(&b, cond, y, x);
   }
   make_store_global(&b, nir_vec3(&b, rgb[0], rgb[1], rgb[2]),
                     nir_load_preamble(&b, 1, 64, .base = 4), 4);
   agx_preprocess_nir_m5(b.shader);

   struct agx_shader_key key = g18g_key();
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_NE(nir_block_get_following_if(nir_start_block(b.impl)), nullptr);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(GuardUniformBlend, Agx3bCompilesGuardedFragment)
{
   /* Verify AGX3B (G15/G16G/G17P) also runs agx_nir_guard_uniform_blend on
    * fragment shaders during full compilation. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b uniform blend");
   b.shader->info.internal = false;
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *u = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ine_imm(&b, u, 0);
   nir_def *frag = nir_load_frag_coord(&b);
   nir_def *rgb[3];
   for (unsigned j = 0; j < 3; ++j) {
      nir_def *x = nir_channel(&b, frag, j);
      nir_def *log = nir_flog2(&b, x);
      nir_def *y = nir_fexp2(&b, nir_fmul(&b, log, u));
      rgb[j] = nir_bcsel(&b, cond, y, x);
   }
   make_store_global(&b, nir_vec3(&b, rgb[0], rgb[1], rgb[2]),
                     nir_load_preamble(&b, 1, 64, .base = 4), 4);
   agx_preprocess_nir_g17p(b.shader);

   struct agx_shader_key key = g17p_key();
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_NE(nir_block_get_following_if(nir_start_block(b.impl)), nullptr);
   free(part.binary);
   ralloc_free(b.shader);
}

enum diamond_load_case {
   DIAMOND_MATCH_POSITIVE,
   DIAMOND_MATCH_LOAD_AGX_POSITIVE,
   DIAMOND_DIFF_HIGH_FALLBACK,
   DIAMOND_DIFF_RANGE_LIMIT,
   DIAMOND_ALIASING_STORE_THEN,
   DIAMOND_DISCARD_THEN,
   DIAMOND_BARRIER_THEN,
   DIAMOND_BAD_ACCESS_COHERENT,
   DIAMOND_BAD_ACCESS_VOLATILE,
   DIAMOND_MISSING_CAN_SPECULATE,
   DIAMOND_MISSING_NON_WRITEABLE,
   DIAMOND_MISSING_CAN_REORDER,
   DIAMOND_NON_EMPTY_ELSE,
   DIAMOND_VEC_UNCLONEABLE_OTHER_LANE,
};

static nir_def *
make_guarded_diamond_load(nir_builder *b, bool use_load_agx, nir_def *idx,
                          nir_def *limit, nir_def *base_lo, nir_def *base_hi,
                          uint32_t hi_fallback, int base_off,
                          gl_access_qualifier access)
{
   nir_def *scaled = nir_imul_imm(b, idx, 6);
   nir_def *elem = nir_iadd_imm(b, scaled, 256);
   nir_def *in_bounds = nir_ult(b, elem, limit);
   nir_def *hi = nir_bcsel(b, in_bounds, base_hi, nir_imm_int(b, hi_fallback));
   nir_def *lo = nir_bcsel(b, in_bounds, base_lo, nir_imm_int(b, 0));
   nir_def *ptr = nir_pack_64_2x32_split(b, lo, hi);
   nir_def *byte_off = nir_imul_imm(b, idx, 96);
   if (use_load_agx) {
      return nir_load_agx(b, 3, 32, ptr, byte_off, .access = access,
                          .base = base_off, .format = PIPE_FORMAT_R32_UINT,
                          .sign_extend = false);
   }
   return nir_load_constant_agx(b, 3, 32, ptr, byte_off, .access = access,
                                .base = base_off,
                                .format = PIPE_FORMAT_R32_UINT,
                                .sign_extend = false);
}

TEST(GuardChains, ShareDiamondGuardedLoadsPositiveAndNegativeCases)
{
   const enum diamond_load_case cases[] = {
      DIAMOND_MATCH_POSITIVE,          DIAMOND_MATCH_LOAD_AGX_POSITIVE,
      DIAMOND_DIFF_HIGH_FALLBACK,      DIAMOND_DIFF_RANGE_LIMIT,
      DIAMOND_ALIASING_STORE_THEN,     DIAMOND_DISCARD_THEN,
      DIAMOND_BARRIER_THEN,            DIAMOND_BAD_ACCESS_COHERENT,
      DIAMOND_BAD_ACCESS_VOLATILE,     DIAMOND_MISSING_CAN_SPECULATE,
      DIAMOND_MISSING_NON_WRITEABLE,   DIAMOND_MISSING_CAN_REORDER,
      DIAMOND_NON_EMPTY_ELSE,          DIAMOND_VEC_UNCLONEABLE_OTHER_LANE,
   };

   const gl_access_qualifier full_access =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                            ACCESS_CAN_SPECULATE);

   for (enum diamond_load_case tc : cases) {
      SCOPED_TRACE(tc);
      const bool use_load_agx = tc == DIAMOND_MATCH_LOAD_AGX_POSITIVE;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "diamond-guarded-loads");
      nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *limit_a = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *limit_b = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *base_lo = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *base_hi = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 14), 0);
      nir_def *w1 = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *w2 = nir_channel(&b, nir_load_frag_coord(&b), 1);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);

      gl_access_qualifier ld_access = full_access;
      if (tc == DIAMOND_BAD_ACCESS_COHERENT) {
         ld_access = (gl_access_qualifier)(full_access | ACCESS_COHERENT);
      } else if (tc == DIAMOND_BAD_ACCESS_VOLATILE) {
         ld_access = (gl_access_qualifier)(full_access | ACCESS_VOLATILE);
      } else if (tc == DIAMOND_MISSING_CAN_SPECULATE) {
         ld_access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      } else if (tc == DIAMOND_MISSING_NON_WRITEABLE) {
         ld_access = (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      } else if (tc == DIAMOND_MISSING_CAN_REORDER) {
         ld_access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE);
      }

      nir_if *nif = nir_push_if(&b, cond);
      if (tc == DIAMOND_ALIASING_STORE_THEN) {
         nir_store_agx(&b, idx, out_ptr, nir_imm_int(&b, 0),
                       .base = 0, .format = PIPE_FORMAT_R32_UINT);
      } else if (tc == DIAMOND_DISCARD_THEN) {
         nir_demote(&b);
      } else if (tc == DIAMOND_BARRIER_THEN) {
         nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                     .memory_scope = SCOPE_DEVICE,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
      }
      nir_def *t_idx = idx;
      if (tc == DIAMOND_VEC_UNCLONEABLE_OTHER_LANE) {
         nir_def *other = nir_load_agx(&b, 1, 32, out_ptr, nir_imm_int(&b, 8),
                                       .access = full_access, .base = 0,
                                       .format = PIPE_FORMAT_R32_UINT,
                                       .sign_extend = false);
         nir_def *pair = nir_vec2(&b, other, idx);
         t_idx = nir_channel(&b, pair, 1);
      }
      nir_def *t_ld = make_guarded_diamond_load(&b, use_load_agx, t_idx,
                                                limit_a, base_lo, base_hi,
                                                1, 16, ld_access);
      nir_def *t_val = nir_fmul(&b, nir_channel(&b, t_ld, 0), w1);

      nir_push_else(&b, nif);
      nir_def *e_val = zero_f;
      if (tc == DIAMOND_NON_EMPTY_ELSE)
         e_val = nir_fadd(&b, w1, w2);
      nir_pop_if(&b, nif);

      nir_def *merged = nir_if_phi(&b, t_val, e_val);
      nir_def *m_ld = make_guarded_diamond_load(
         &b, use_load_agx, idx,
         tc == DIAMOND_DIFF_RANGE_LIMIT ? limit_b : limit_a, base_lo, base_hi,
         tc == DIAMOND_DIFF_HIGH_FALLBACK ? 2 : 1, 16, ld_access);
      nir_def *sum = nir_ffma(&b, nir_channel(&b, m_ld, 0), w2, merged);
      nir_store_agx(&b, sum, out_ptr, nir_imm_int(&b, 4),
                    .base = 0, .format = PIPE_FORMAT_R32_UINT);

      const bool expect =
         tc == DIAMOND_MATCH_POSITIVE || tc == DIAMOND_MATCH_LOAD_AGX_POSITIVE;
      EXPECT_EQ(agx_nir_has_shareable_diamond_loads(b.shader), expect);
      EXPECT_EQ(agx_nir_opt_share_diamond_guarded_loads(b.shader), expect);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after diamond guarded loads");

      const nir_intrinsic_op target_op =
         use_load_agx ? nir_intrinsic_load_agx : nir_intrinsic_load_constant_agx;
      unsigned loads_total = 0;
      unsigned loads_in_pre = 0;
      nir_block *pre_blk = nir_start_block(b.impl);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == target_op) {
               loads_total++;
               if (block == pre_blk)
                  loads_in_pre++;
            }
         }
      }
      EXPECT_EQ(loads_total, expect ? 1u : 2u);
      EXPECT_EQ(loads_in_pre, expect ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(GuardChains, ShareDiamondGuardedLoadsAgx3BFragmentCompile)
{
   /* Verify the speculative diamond-load sharing trial runs on AGX3B main
    * fragment shaders and cuts instructions without regressing spills or
    * occupancy. */
   const gl_access_qualifier full_access =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                            ACCESS_CAN_SPECULATE);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b-diamond-guarded-loads");
   b.shader->info.internal = false;
   nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base_lo = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *base_hi = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *frag = nir_load_frag_coord(&b);
   nir_def *w1 = nir_channel(&b, frag, 0);
   nir_def *w2 = nir_channel(&b, frag, 1);
   nir_def *cond = nir_flt(&b, w1, w2);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *t_ld = make_guarded_diamond_load(&b, false, idx, limit, base_lo,
                                             base_hi, 1, 0, full_access);
   nir_def *t_sum = nir_fadd(&b, nir_channel(&b, t_ld, 0),
                             nir_fadd(&b, nir_channel(&b, t_ld, 1),
                                      nir_channel(&b, t_ld, 2)));
   nir_def *t_val = nir_fmul(&b, t_sum, w1);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);

   nir_def *merged = nir_if_phi(&b, t_val, zero_f);
   nir_def *m_ld = make_guarded_diamond_load(&b, false, idx, limit, base_lo,
                                             base_hi, 1, 0, full_access);
   nir_def *m_sum = nir_fadd(&b, nir_channel(&b, m_ld, 0),
                             nir_fadd(&b, nir_channel(&b, m_ld, 1),
                                      nir_channel(&b, m_ld, 2)));
   nir_def *sum = nir_ffma(&b, m_sum, w2, merged);
   nir_store_agx(&b, sum, out_ptr, nir_imm_int(&b, 0),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   ASSERT_TRUE(agx_nir_has_shareable_diamond_loads(b.shader));
   agx_preprocess_nir_g17p(b.shader);

   struct agx_shader_key key = g17p_key();
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.device_loads, 1u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(GuardChains, ShareDiamondGuardedLoadsRejectsDifferentUnpackComponents)
{
   const gl_access_qualifier full_access =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                            ACCESS_CAN_SPECULATE);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "diamond-unpack-components");
   nir_def *pair = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u = nir_unpack_64_2x32(&b, pair);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *base_lo = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *base_hi = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 14), 0);
   nir_def *w1 = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *w2 = nir_channel(&b, nir_load_frag_coord(&b), 1);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *t_ld = make_guarded_diamond_load(&b, false, nir_channel(&b, u, 0),
                                             limit, base_lo, base_hi, 1, 16,
                                             full_access);
   nir_def *t_val = nir_fmul(&b, nir_channel(&b, t_ld, 0), w1);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);

   nir_def *merged = nir_if_phi(&b, t_val, zero_f);
   nir_def *m_ld = make_guarded_diamond_load(&b, false, nir_channel(&b, u, 1),
                                             limit, base_lo, base_hi, 1, 16,
                                             full_access);
   nir_def *sum = nir_ffma(&b, nir_channel(&b, m_ld, 0), w2, merged);
   nir_store_agx(&b, sum, out_ptr, nir_imm_int(&b, 4),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   EXPECT_FALSE(agx_nir_has_shareable_diamond_loads(b.shader));
   EXPECT_FALSE(agx_nir_opt_share_diamond_guarded_loads(b.shader));
   nir_validate_shader(b.shader, "after diamond-unpack-components");
   ralloc_free(b.shader);
}

TEST(GuardChains, ShareDiamondGuardedLoadsBoundsCloneableDagBudget)
{
   const gl_access_qualifier full_access =
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                            ACCESS_CAN_SPECULATE);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "diamond-dag-budget");
   nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 12), 0);
   nir_def *w1 = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *w2 = nir_channel(&b, nir_load_frag_coord(&b), 1);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *t_idx = idx;
   for (unsigned i = 0; i < 13; ++i)
      t_idx = nir_bcsel(&b, cond, t_idx, t_idx);
   nir_def *t_ld = nir_load_constant_agx(&b, 1, 32, out_ptr, t_idx,
                                         .access = full_access, .base = 0,
                                         .format = PIPE_FORMAT_R32_UINT,
                                         .sign_extend = false);
   nir_def *t_val = nir_fmul(&b, t_ld, w1);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);

   nir_def *merged = nir_if_phi(&b, t_val, zero_f);
   nir_def *m_idx = idx;
   for (unsigned i = 0; i < 13; ++i)
      m_idx = nir_bcsel(&b, cond, m_idx, m_idx);
   nir_def *m_ld = nir_load_constant_agx(&b, 1, 32, out_ptr, m_idx,
                                         .access = full_access, .base = 0,
                                         .format = PIPE_FORMAT_R32_UINT,
                                         .sign_extend = false);
   nir_def *sum = nir_ffma(&b, m_ld, w2, merged);
   nir_store_agx(&b, sum, out_ptr, nir_imm_int(&b, 4),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   EXPECT_FALSE(agx_nir_has_shareable_diamond_loads(b.shader));
   EXPECT_FALSE(agx_nir_opt_share_diamond_guarded_loads(b.shader));
   nir_validate_shader(b.shader, "after diamond-dag-budget");
   ralloc_free(b.shader);
}

TEST(GuardChains, CoalesceIdenticalConditionEliminatesRedundantInnerIfs)
{
   /* Two adjacent expensive divergent ifs sharing the exact same condition
    * must not emit a redundant `ior(c, c)` in the outer guard, and
    * `nir_opt_if_evaluate_condition` + `nir_opt_dead_cf` must fold both
    * redundant inner `if (c)` blocks away, leaving a single `if (c)`. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coalesce-identical-cond");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ult_imm(&b, lid, 32);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_if *if0 = nir_push_if(&b, cond);
   nir_def *acc0 = nir_u2f32(&b, lid);
   for (unsigned i = 0; i < 14; ++i)
      acc0 = nir_ffma(&b, acc0, nir_imm_float(&b, 1.01f), nir_imm_float(&b, 0.25f));
   nir_pop_if(&b, if0);
   nir_def *p0 = nir_if_phi(&b, acc0, zero);

   nir_if *if1 = nir_push_if(&b, cond);
   nir_def *acc1 = p0;
   for (unsigned i = 0; i < 14; ++i)
      acc1 = nir_ffma(&b, acc1, nir_imm_float(&b, 0.99f), nir_imm_float(&b, 0.5f));
   nir_store_agx(&b, acc1, ptr, lid, .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, if1);

   nir_validate_shader(b.shader, "before identical-cond coalesce");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "after identical-cond coalesce");

   nir_block *entry = nir_start_block(b.impl);
   EXPECT_EQ(count_alu_op_in_block(entry, nir_op_ior), 0u);

   EXPECT_TRUE(nir_opt_if_evaluate_condition(b.shader));
   EXPECT_TRUE(nir_opt_dead_cf(b.shader));
   nir_validate_shader(b.shader, "after evaluate-condition cleanup");
   EXPECT_EQ(count_ifs(b.shader), 1u);

   ralloc_free(b.shader);
}

TEST(GuardChains, LazyMetadataPreservationFastPaths)
{
   /* Single-if loop-free shader (no nested ifs, no sibling ifs, no loops):
    * guard_chains, unswitch_affine_bounds, affine_iv_sr, and shifted_index
    * must all short-circuit without forcing dominance or divergence analyses. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "lazy-metadata-fastpaths");
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);

   nir_if *nif = nir_push_if(&b, nir_ult(&b, gid, limit));
   nir_store_global(&b, nir_iadd_imm(&b, gid, 1), out_ptr, .align_mul = 4);
   nir_pop_if(&b, nif);

   b.impl->valid_metadata = nir_metadata_none;

   EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
   EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                        (nir_metadata_dominance | nir_metadata_divergence)),
             0u);

   EXPECT_FALSE(agx_nir_opt_unswitch_affine_bounds(b.shader));
   EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                        (nir_metadata_dominance | nir_metadata_divergence)),
             0u);

   EXPECT_FALSE(agx_nir_opt_affine_iv_sr(b.shader));
   EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                        (nir_metadata_dominance | nir_metadata_divergence |
                         nir_metadata_block_index)),
             0u);

   EXPECT_FALSE(agx_nir_opt_shifted_index(b.shader, UINT64_C(1) << 31));
   nir_validate_shader(b.shader, "after lazy-metadata-fastpaths");
   ralloc_free(b.shader);
}

TEST(GuardChains, NonAdjacentAndTwoSidedIfsSkipDivergence)
{
   /* 1. Sibling one-sided ifs separated by a loop: neither adjacent for hoist
    * nor adjacent for coalesce, so neither dominance nor divergence runs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sibling-ifs-across-loop");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *n = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *c0 = nir_ult_imm(&b, tid, 16);
      nir_def *c1 = nir_ult_imm(&b, tid, 8);

      nir_if *if0 = nir_push_if(&b, c0);
      make_store_global(&b, tid, ptr, 4);
      nir_pop_if(&b, if0);

      nir_loop *loop = nir_push_loop(&b);
      nir_break_if(&b, nir_ieq_imm(&b, n, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);

      nir_if *if1 = nir_push_if(&b, c1);
      make_store_global(&b, n, ptr, 4);
      nir_pop_if(&b, if1);

      b.impl->valid_metadata = nir_metadata_none;
      n->divergent = true;
      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
      EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                           (nir_metadata_dominance | nir_metadata_divergence)),
                0u);
      EXPECT_TRUE(n->divergent);
      nir_validate_shader(b.shader, "after sibling-ifs-across-loop");
      ralloc_free(b.shader);
   }

   /* 2. Adjacent two-sided if/else blocks with no hoistable mid load: hoisting
    * runs (dominance only), coalescing skips divergence analysis completely. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "adjacent-two-sided-ifs");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *n = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *c0 = nir_ult_imm(&b, tid, 16);
      nir_def *c1 = nir_ult_imm(&b, tid, 8);

      nir_if *if0 = nir_push_if(&b, c0);
      nir_def *t0 = nir_iadd_imm(&b, tid, 1);
      nir_push_else(&b, if0);
      nir_def *e0 = nir_iadd_imm(&b, tid, 2);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, t0, e0);

      nir_if *if1 = nir_push_if(&b, c1);
      nir_def *t1 = nir_iadd(&b, p0, n);
      nir_push_else(&b, if1);
      nir_def *e1 = nir_isub(&b, p0, n);
      nir_pop_if(&b, if1);
      nir_def *p1 = nir_if_phi(&b, t1, e1);

      make_store_global(&b, p1, ptr, 4);

      b.impl->valid_metadata = nir_metadata_none;
      n->divergent = true;
      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
      EXPECT_EQ((unsigned)(b.impl->valid_metadata & nir_metadata_divergence), 0u);
      EXPECT_TRUE(n->divergent);
      nir_validate_shader(b.shader, "after adjacent-two-sided-ifs");
      ralloc_free(b.shader);
   }

   /* 3. if / else-if / else ladder: nested if inside else_list cannot fuse and
    * has no adjacent ifs, so neither dominance nor divergence runs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "else-if-ladder");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *n = agx_test_load_preamble(&b, 1, 32, 4);

      nir_if *if0 = nir_push_if(&b, nir_ult_imm(&b, tid, 8));
      nir_def *v0 = nir_iadd_imm(&b, tid, 1);
      nir_push_else(&b, if0);
      nir_if *if1 = nir_push_if(&b, nir_ult_imm(&b, tid, 16));
      nir_def *v1 = nir_iadd_imm(&b, tid, 2);
      nir_push_else(&b, if1);
      nir_def *v2 = nir_iadd_imm(&b, tid, 3);
      nir_pop_if(&b, if1);
      nir_def *p1 = nir_if_phi(&b, v1, v2);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, v0, p1);
      make_store_global(&b, nir_iadd(&b, p0, n), ptr, 4);

      b.impl->valid_metadata = nir_metadata_none;
      n->divergent = true;
      EXPECT_FALSE(agx_nir_opt_guard_chains(b.shader));
      EXPECT_EQ((unsigned)(b.impl->valid_metadata &
                           (nir_metadata_dominance | nir_metadata_divergence)),
                0u);
      EXPECT_TRUE(n->divergent);
      nir_validate_shader(b.shader, "after else-if-ladder");
      ralloc_free(b.shader);
   }

   /* 4. Adjacent two-sided if/else blocks with an independent load in between:
    * hoisting still fires identically while skipping divergence analysis. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hoist-across-two-sided-if");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *a0 = nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
      nir_def *a1 = nir_iadd(
         &b, base, nir_ishl_imm(&b, nir_u2u64(&b, nir_iadd_imm(&b, tid, 32)), 2));

      nir_def *v0 = make_load_global(&b, 1, 32, a0, 4, (gl_access_qualifier)0);
      nir_if *if0 = nir_push_if(&b, nir_flt(&b, v0, nir_imm_float(&b, 1.0f)));
      nir_def *t0 = nir_frsq(&b, v0);
      nir_push_else(&b, if0);
      nir_def *e0 = nir_fmul(&b, v0, nir_imm_float(&b, 2.0f));
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, t0, e0);

      nir_def *v1 = make_load_global(&b, 1, 32, a1, 4, (gl_access_qualifier)0);
      nir_if *if1 = nir_push_if(&b, nir_flt(&b, v1, nir_imm_float(&b, 1.0f)));
      nir_def *t1 = nir_frsq(&b, v1);
      nir_push_else(&b, if1);
      nir_def *e1 = nir_fmul(&b, v1, nir_imm_float(&b, 3.0f));
      nir_pop_if(&b, if1);
      nir_def *p1 = nir_if_phi(&b, t1, e1);

      make_store_global(&b, nir_fadd(&b, p0, p1), a0, 4);

      b.impl->valid_metadata = nir_metadata_none;
      EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
      EXPECT_EQ((unsigned)(b.impl->valid_metadata & nir_metadata_divergence), 0u);
      nir_validate_shader(b.shader, "after hoist-across-two-sided-if");

      /* Both global loads should now live in the entry block before if0. */
      nir_block *entry = nir_start_block(b.impl);
      unsigned entry_loads = 0;
      nir_foreach_instr(instr, entry) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global)
            entry_loads++;
      }
      EXPECT_EQ(entry_loads, 2u);
      ralloc_free(b.shader);
   }
}

} // namespace
