/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
extern "C" {
#include "aurora/lib/agx_abi.h"
#include "agx_nir.h"
}

namespace {

nir_builder
make_compute(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

nir_def *
load_preamble_base(nir_builder *b, unsigned comps, unsigned bits, unsigned base)
{
   nir_def *d = nir_load_preamble(b, comps, bits);
   nir_intrinsic_set_base(nir_def_as_intrinsic(d), base);
   return d;
}

nir_def *
load_push_u32(nir_builder *b, unsigned offset, unsigned range = 16)
{
   nir_def *d = nir_load_push_constant(b, 1, 32, nir_imm_int(b, offset));
   nir_intrinsic_set_range(nir_def_as_intrinsic(d), range);
   return d;
}

nir_def *
load_global_ex(nir_builder *b, unsigned comps, unsigned bits, nir_def *addr,
               unsigned align_mul, gl_access_qualifier access = (gl_access_qualifier)0)
{
   nir_def *d = nir_load_global(b, comps, bits, addr);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(d);
   nir_intrinsic_set_align(intr, align_mul, 0);
   nir_intrinsic_set_access(intr, access);
   return d;
}

void
store_global_ex(nir_builder *b, nir_def *val, nir_def *addr, unsigned align_mul)
{
   nir_intrinsic_instr *intr = nir_store_global(b, val, addr);
   nir_intrinsic_set_align(intr, align_mul, 0);
}

nir_def *
load_agx_r8(nir_builder *b, nir_def *base, nir_def *idx)
{
   nir_def *d = nir_load_agx(b, 1, 8, base, idx);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(d);
   nir_intrinsic_set_base(intr, 0);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R8_UINT);
   return d;
}

void
store_agx_r8(nir_builder *b, nir_def *val, nir_def *base, nir_def *idx)
{
   nir_intrinsic_instr *intr = nir_store_agx(b, val, base, idx);
   nir_intrinsic_set_base(intr, 0);
   nir_intrinsic_set_format(intr, PIPE_FORMAT_R8_UINT);
}

nir_def *
buffer_addr(nir_builder *b, nir_def *byte_offset, unsigned preamble_base = 4)
{
   nir_def *set = load_preamble_base(b, 1, 64, preamble_base);
   nir_def *desc = nir_load_global_constant(b, 4, 32, set);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(desc);
   nir_intrinsic_set_access(
      intr, (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                  ACCESS_BUFFER_BINDING_AGX));
   nir_intrinsic_set_align(intr, 16, 0);
   nir_def *base = nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                          nir_channel(b, desc, 1));
   return nir_iadd(b, base, nir_u2u64(b, byte_offset));
}

unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

unsigned
count_in_loops(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
            if (p->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

unsigned
count_alu_in_loops(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
            if (p->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

/* Build a balanced 16-entry select tree over byte leaves indexed by `idx`. */
nir_def *
build_byte_lut_tree(nir_builder *b, nir_def *idx, nir_def *const leaves[16],
                    unsigned lo, unsigned hi)
{
   if (lo == hi)
      return nir_u2u32(b, leaves[lo]);
   unsigned mid = (lo + hi + 1) / 2;
   nir_def *left = build_byte_lut_tree(b, idx, leaves, lo, mid - 1);
   nir_def *right = build_byte_lut_tree(b, idx, leaves, mid, hi);
   return nir_bcsel(b, nir_ult_imm(b, idx, mid), left, right);
}

uint32_t
eval_lut_expr(nir_scalar s, const uint8_t bytes[16], nir_def *const loads[16],
              nir_def *idx_def, uint32_t idx_val)
{
   if (s.def == idx_def)
      return idx_val;
   for (unsigned i = 0; i < 16; ++i) {
      if (s.def == loads[i])
         return bytes[i];
   }
   if (nir_scalar_is_const(s))
      return (uint32_t)nir_scalar_as_uint(s);
   EXPECT_TRUE(nir_scalar_is_alu(s));
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   const nir_op_info *info = &nir_op_infos[alu->op];
   nir_const_value src[4][NIR_MAX_VEC_COMPONENTS] = {};
   nir_const_value *srcs[4];
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      nir_scalar in = nir_scalar_chase_alu_src(s, i);
      uint32_t v = eval_lut_expr(in, bytes, loads, idx_def, idx_val);
      src[i][0] = nir_const_value_for_uint(v, in.def->bit_size);
      srcs[i] = src[i];
   }
   unsigned bit_size = 0;
   if (!nir_alu_type_get_type_size(info->output_type)) {
      bit_size = alu->def.bit_size;
   } else {
      for (unsigned i = 0; i < info->num_inputs; ++i) {
         if (!nir_alu_type_get_type_size(info->input_types[i])) {
            bit_size = alu->src[i].src.ssa->bit_size;
            break;
         }
      }
   }
   if (bit_size == 0)
      bit_size = 32;
   nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {};
   uint16_t poison = 0;
   nir_eval_const_opcode(alu->op, dest, &poison, 1, bit_size, srcs, 0);
   return (uint32_t)nir_const_value_as_uint(dest[0], alu->def.bit_size);
}

} // namespace

/* 16-entry loop-invariant byte LUT select tree packs into 4 words in preheader
 * and evaluates identically for every index 0..15. */
TEST(FeatureMatchingOpts, PackByteLutSelect16Exact)
{
   nir_builder b = make_compute("pack-byte-lut-16");
   nir_def *leaves[16];
   for (unsigned i = 0; i < 16; ++i)
      leaves[i] = load_global_ex(&b, 1, 8, buffer_addr(&b, nir_imm_int(&b, i)), 1);

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

   nir_def *idx_def = NULL;
   nir_def *lut_user = NULL;
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge_imm(&b, i, 24));
      nir_def *idx = nir_iand_imm(&b, i, 15);
      idx_def = idx;
      nir_def *v = build_byte_lut_tree(&b, idx, leaves, 0, 15);
      nir_def *sum = nir_iadd(&b, nir_load_var(&b, acc), v);
      lut_user = sum;
      nir_store_var(&b, acc, sum, 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 64)), 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);
   ASSERT_EQ(count_alu_op(b.shader, nir_op_bcsel), 15u);
   /* The loop position i (its phi, past the copy nir_lower_vars_to_ssa
    * leaves), from which idx = i & 15. */
   nir_def *i_def =
      nir_scalar_chase_movs(nir_get_scalar(nir_def_as_alu(idx_def)->src[0].src.ssa, 0)).def;

   EXPECT_TRUE(agx_nir_opt_pack_byte_lut_select(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "pack-byte-lut-16");

   /* 15 selects collapse to 3 word selects inside the loop. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 3u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_pack_32_2x16_split), 4u);

   /* Exhaustively check every loop position (the index is i & 15, so 16..23
    * wrap) against distinct byte values, evaluating from i itself: the packed
    * read may take its byte lane straight from i. */
   const uint8_t sample[16] = {
      0x13, 0xa7, 0x00, 0xff, 0x42, 0x89, 0x5c, 0xde,
      0x01, 0x7f, 0x80, 0x3b, 0xc4, 0x61, 0x9e, 0x28,
   };
   nir_alu_instr *sum_alu = nir_def_as_alu(lut_user);
   nir_scalar val_s = nir_scalar_resolved(sum_alu->src[1].src.ssa, 0);
   for (unsigned k = 0; k < 24; ++k) {
      EXPECT_EQ(eval_lut_expr(val_s, sample, leaves, i_def, k),
                sample[k & 15])
         << "position " << k;
   }

   /* One bitfield extract reads the byte: no variable shift and mask. */
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_ubitfield_extract), 1u);
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_ushr), 0u);
   ralloc_free(b.shader);
}

/* Unbounded index must NOT be packed (out-of-range index would read wrong byte). */
TEST(FeatureMatchingOpts, PackByteLutRefusesUnboundedIndex)
{
   nir_builder b = make_compute("pack-byte-lut-unbounded");
   nir_def *leaves[16];
   for (unsigned i = 0; i < 16; ++i)
      leaves[i] = load_global_ex(&b, 1, 8, buffer_addr(&b, nir_imm_int(&b, i)), 1);

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge_imm(&b, i, 24));
      nir_def *v = build_byte_lut_tree(&b, i, leaves, 0, 15);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 64)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_FALSE(agx_nir_opt_pack_byte_lut_select(b.shader));
   ralloc_free(b.shader);
}

/* Exact-bound specialization flattens inner descriptor loop and hoists
 * outer-invariant desc1 loads and loop-header count2 loads out of outer loop. */
TEST(FeatureMatchingOpts, SpecializeExactNestedAndHoistReadonlyLoads)
{
   nir_builder b = make_compute("knn-specialize-hoist");
   nir_def *stride = load_push_u32(&b, 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base1 = nir_imul(&b, gid, stride);

   nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
   nir_variable *best = nir_local_variable_create(b.impl, glsl_uint_type(), "best");
   nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, best, nir_imm_int(&b, 0xffffffff), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *j = nir_load_var(&b, jv);
      nir_def *count2 =
         load_global_ex(&b, 1, 32, buffer_addr(&b, nir_imm_int(&b, 0), 4), 4);
      nir_break_if(&b, nir_ige(&b, j, count2));

      nir_def *base2 = nir_imul(&b, j, stride);
      nir_variable *kv = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
      nir_variable *dist = nir_local_variable_create(b.impl, glsl_uint_type(), "d");
      nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, dist, nir_imm_int(&b, 0), 1);

      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, kv);
         nir_break_if(&b, nir_ige(&b, k, stride));
         nir_def *d1 = load_global_ex(
            &b, 1, 32, buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, base1, k), 2), 8),
            4);
         nir_def *d2 = load_global_ex(
            &b, 1, 32, buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, base2, k), 2), 12),
            4);
         nir_def *x = nir_bit_count(&b, nir_ixor(&b, d1, d2));
         nir_store_var(&b, dist, nir_iadd(&b, nir_load_var(&b, dist), x), 1);
         nir_store_var(&b, kv, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, inner);

      nir_store_var(&b, best, nir_umin(&b, nir_load_var(&b, best), nir_load_var(&b, dist)), 1);
      nir_store_var(&b, jv, nir_iadd_imm(&b, j, 1), 1);
   }
   nir_pop_loop(&b, outer);
   store_global_ex(&b, nir_load_var(&b, best),
                   buffer_addr(&b, nir_ishl_imm(&b, gid, 2), 16), 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);

   unsigned widest = 0;
   EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, &widest));
   EXPECT_EQ(widest, 8u);
   for (unsigned iter = 0; iter < 3; ++iter) {
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_remove_phis);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, nir_opt_dead_cf);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_loop_unroll);
   }
   nir_validate_shader(b.shader, "after exact specialize + unroll");

   /* Fallback else-arm inner loop must NOT be runtime-unrolled (at most 2
    * scalar loads inside the fallback inner loop, never 16). */
   unsigned fallback_loads = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         nir_foreach_block_in_cf_node(block, en) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_global)
                  fallback_loads++;
            }
         }
      }
   }
   EXPECT_LE(fallback_loads, 3u);

   EXPECT_TRUE(agx_nir_merge_global_words(b.shader));
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_TRUE(agx_nir_hoist_readonly_loop_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after hoist readonly loop loads");

   /* Count hoisted loads outside loops: count2 + 2x u32x4 desc1 = >= 3 loads
    * outside loops (plus the fallback arm's hoisted count2). */
   unsigned outside_loads = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
            if (p->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global)
               outside_loads++;
         }
      }
   }
   EXPECT_GE(outside_loads, 3u);
   ralloc_free(b.shader);
}

/* Loops with a memory store or volatile/coherent load must NOT hoist loads. */
TEST(FeatureMatchingOpts, HoistReadonlyLoopLoadsRefusesWritesAndVolatile)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = make_compute("hoist-refuse");
      nir_def *n = load_push_u32(&b, 0);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_break_if(&b, nir_ige(&b, i, n));
         gl_access_qualifier access =
            mode == 1 ? ACCESS_COHERENT : (gl_access_qualifier)0;
         nir_def *v = load_global_ex(
            &b, 1, 32, buffer_addr(&b, nir_imm_int(&b, 0)), 4, access);
         if (mode == 0)
            store_global_ex(&b, i, buffer_addr(&b, nir_ishl_imm(&b, i, 2)), 4);
         nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, loop);
      store_global_ex(&b, nir_load_var(&b, acc),
                      buffer_addr(&b, nir_imm_int(&b, 64)), 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);

      EXPECT_FALSE(agx_nir_hoist_readonly_loop_loads(b.shader)) << "mode " << mode;
      EXPECT_EQ(count_in_loops(b.shader, nir_intrinsic_load_global), 1u);
      ralloc_free(b.shader);
   }
}

/* Direct-body pure ALU (such as lowered trig inside a top-tested loop) hoists
 * cleanly while respecting occupancy budgets and refusing integer division. */
TEST(FeatureMatchingOpts, LicmDirectBodyPureAlu)
{
   nir_builder b = make_compute("licm-direct-body");
   nir_def *n = load_push_u32(&b, 0);
   nir_def *angle = load_push_u32(&b, 4);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));
      nir_def *s = nir_fsinc_agx3(&b, angle);
      nir_def *v = nir_fmul(&b, s, nir_u2f32(&b, i));
      nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), v), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);
   ASSERT_EQ(count_alu_in_loops(b.shader, nir_op_fsinc_agx3), 1u);

   EXPECT_TRUE(agx_nir_opt_licm(b.shader, 64, false));
   nir_validate_shader(b.shader, "licm-direct-body");
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_fsinc_agx3), 0u);
   ralloc_free(b.shader);
}

/* Direct-body integer division must NOT be speculatively hoisted out of a
 * top-tested loop (could trap on zero divisor when loop runs 0 iterations). */
TEST(FeatureMatchingOpts, LicmDirectBodyRefusesIdiv)
{
   nir_builder b = make_compute("licm-refuse-idiv");
   nir_def *n = load_push_u32(&b, 0);
   nir_def *num = load_push_u32(&b, 4);
   nir_def *den = load_push_u32(&b, 8);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));
      nir_def *q = nir_idiv(&b, num, den);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), q), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   agx_nir_opt_licm(b.shader, 64, false);
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_idiv), 1u);
   ralloc_free(b.shader);
}

/* AGX3C compute uniform-address atomic compiles cleanly with subgroup
 * aggregation enabled. */
TEST(FeatureMatchingOpts, Agx3cComputeUniformAtomicCompiles)
{
   nir_builder b = make_compute("agx3c-uniform-atomic");
   nir_def *old = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x1000),
                                    nir_imm_int(&b, 1));
   nir_intrinsic_set_atomic_op(nir_def_as_intrinsic(old), nir_atomic_op_iadd);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   store_global_ex(&b, old,
                   nir_iadd(&b, nir_imm_int64(&b, 0x2000),
                            nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))),
                   4);
   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

/* specialize_exact_nested() clones and folds pre-existing constant-derived
 * predicates of `bound` (such as `0 < bound` guarding the inner loop) inside
 * the fast arm so dead-CF removes the guard and exposes outer-invariant loads
 * directly in the outer loop body for agx_nir_hoist_readonly_loop_loads(). */
TEST(FeatureMatchingOpts, SpecializeExactNestedFoldsOuterBoundPredicate)
{
   nir_builder b = make_compute("spec-exact-outer-pred");
   nir_def *n_outer = load_push_u32(&b, 0);
   nir_def *stride = load_push_u32(&b, 4);
   nir_def *has_stride = nir_ilt(&b, nir_imm_int(&b, 0), stride);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *d1_base = nir_imul(&b, tid, stride);

   nir_variable *j_var = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
   nir_variable *best_var = nir_local_variable_create(b.impl, glsl_uint_type(), "best");
   nir_store_var(&b, j_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, best_var, nir_imm_int(&b, 9999), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *j = nir_load_var(&b, j_var);
      nir_break_if(&b, nir_ige(&b, j, n_outer));

      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

      /* Guarded by pre-computed `0 < stride` defined outside `outer`. */
      nir_push_if(&b, has_stride);
      {
         nir_def *d2_base = nir_imul(&b, j, stride);
         nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
         nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *k = nir_load_var(&b, k_var);
            nir_break_if(&b, nir_ige(&b, k, stride));
            nir_def *a1 = buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, d1_base, k), 2), 8);
            nir_def *a2 = buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, d2_base, k), 2), 12);
            nir_def *v1 = load_global_ex(&b, 1, 32, a1, 4);
            nir_def *v2 = load_global_ex(&b, 1, 32, a2, 4);
            nir_def *pop = nir_bit_count(&b, nir_ixor(&b, v1, v2));
            nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), pop), 1);
            nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
         }
         nir_pop_loop(&b, inner);
      }
      nir_pop_if(&b, NULL);

      nir_store_var(&b, best_var,
                    nir_imin(&b, nir_load_var(&b, best_var), nir_load_var(&b, acc_var)), 1);
      nir_store_var(&b, j_var, nir_iadd_imm(&b, j, 1), 1);
   }
   nir_pop_loop(&b, outer);
   store_global_ex(&b, nir_load_var(&b, best_var),
                   buffer_addr(&b, nir_ishl_imm(&b, tid, 2), 16), 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);

   unsigned widest = 0;
   ASSERT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, &widest));
   EXPECT_EQ(widest, 8u);
   for (unsigned i = 0; i < 4; ++i) {
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_remove_phis);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, nir_opt_dead_cf);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_loop_unroll);
   }
   EXPECT_TRUE(agx_nir_merge_global_words(b.shader));
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_TRUE(agx_nir_hoist_readonly_loop_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "spec-exact-outer-pred");

   /* Both u32x4 loads of desc1 must now be hoisted outside the specialized
    * outer loop (not trapped inside `if (0 < stride)`). */
   unsigned outside_vec4 = 0;
   nir_foreach_block(block, b.impl) {
      bool in_loop = false;
      for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
         if (n->type == nir_cf_node_loop)
            in_loop = true;
      }
      if (in_loop)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_global ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                intr->def.num_components == 4)
               outside_vec4++;
         }
      }
   }
   EXPECT_GE(outside_vec4, 2u);
   ralloc_free(b.shader);
}

/* Guard-chain coalescing wraps adjacent multi-block divergent border ifs with
 * pure condition-prep ops between them under one combined fast-path guard. */
TEST(FeatureMatchingOpts, GuardChainsCoalesceMultiBlockWithMidCondPrep)
{
   nir_builder b = make_compute("guard-chains-mid-prep");
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *w = load_push_u32(&b, 0);
   nir_def *border = load_push_u32(&b, 4);
   nir_def *val = nir_u2u8(&b, tid);

   nir_def *c0 = nir_ult(&b, tid, border);
   nir_push_if(&b, c0);
   {
      store_global_ex(&b, val, buffer_addr(&b, tid), 1);
      nir_push_if(&b, nir_ine_imm(&b, tid, 0));
      {
         store_global_ex(&b, val, buffer_addr(&b, nir_iadd_imm(&b, tid, 1)), 1);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Pure condition-prep ALU in the intermediate block between the two ifs. */
   nir_def *hi_start = nir_isub(&b, w, border);
   nir_def *c1 = nir_uge(&b, tid, hi_start);
   nir_push_if(&b, c1);
   {
      store_global_ex(&b, val, buffer_addr(&b, nir_iadd_imm(&b, tid, 2)), 1);
   }
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_guard_chains(b.shader));
   nir_validate_shader(b.shader, "guard-chains-mid-prep");

   /* Top-level CF list should now contain a single combined outer `if`. */
   unsigned top_ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
   }
   EXPECT_EQ(top_ifs, 1u);
   ralloc_free(b.shader);
}

/* Same-block straight-line store_agx -> load_agx forwarding eliminates a
 * redundant global reload of the identical address. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsSameBlockStraightLine)
{
   nir_builder b = make_compute("forward-straight-line");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *val = nir_u2u8(&b, idx);

   store_agx_r8(&b, val, base, idx);
   nir_def *reloaded = load_agx_r8(&b, base, idx);
   store_agx_r8(&b, reloaded, base, nir_iadd_imm(&b, idx, 1));

   EXPECT_TRUE(agx_nir_opt_forward_merge_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "forward-straight-line");

   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
            loads++;
      }
   }
   EXPECT_EQ(loads, 0u);
   ralloc_free(b.shader);
}

/* SFU-chain-only direct-body LICM hoists the invariant trig chain without
 * hoisting unrelated integer loop-invariant ALU. */
TEST(FeatureMatchingOpts, LicmDirectSfuChainKeepsUnrelatedIntAlu)
{
   nir_builder b = make_compute("licm-sfu-chain-only");
   nir_def *n = load_push_u32(&b, 0);
   nir_def *angle = load_push_u32(&b, 4);
   nir_def *stride = load_push_u32(&b, 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));
      nir_def *rad = nir_fmul_imm(&b, angle, 0.017453292f);
      nir_def *s = nir_fmul(&b, nir_fsinc_agx3(&b, rad), rad);
      /* Unrelated loop-invariant integer math that should stay unhoisted. */
      nir_def *row_off = nir_imul(&b, tid, stride);
      nir_def *addr = buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, row_off, i), 2));
      nir_def *w = load_global_ex(&b, 1, 32, addr, 4);
      nir_store_var(&b, acc,
                    nir_fadd(&b, nir_load_var(&b, acc), nir_fmul(&b, s, w)), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_TRUE(agx_nir_opt_licm_direct_sfu(b.shader, 56));
   nir_validate_shader(b.shader, "licm-sfu-chain-only");
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_fsinc_agx3), 0u);
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_imul), 1u);
   ralloc_free(b.shader);
}

/* Loop-varying SFU ops must NOT trigger speculative SFU-chain LICM or pull
 * unrelated loop constants out into registers. */
TEST(FeatureMatchingOpts, LicmDirectSfuIgnoresLoopVaryingSfu)
{
   nir_builder b = make_compute("licm-sfu-varying");
   nir_def *n = load_push_u32(&b, 0);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));
      nir_def *v = nir_frcp(&b, nir_fadd_imm(&b, nir_u2f32(&b, i), 1.0f));
      nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), v), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_FALSE(agx_nir_opt_licm_direct_sfu(b.shader, 56));
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_frcp), 1u);
   ralloc_free(b.shader);
}

/* Uniform 2-arm if inside nested loops unswitches out of the outer loop and
 * exposes loop-invariant arithmetic inside the surviving arm. */
TEST(FeatureMatchingOpts, UnswitchUniformIfOutOfNestedLoops)
{
   nir_builder b = make_compute("unswitch-uniform-if");
   nir_def *h = load_push_u32(&b, 4);
   nir_def *w = load_push_u32(&b, 8);
   nir_def *scale = load_push_u32(&b, 12);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);

   nir_variable *yv = nir_local_variable_create(b.impl, glsl_uint_type(), "y");
   nir_store_var(&b, yv, nir_channel(&b, gid, 1), 1);
   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *y = nir_load_var(&b, yv);
      nir_break_if(&b, nir_uge(&b, y, h));
      nir_variable *xv = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
      nir_store_var(&b, xv, nir_channel(&b, gid, 0), 1);
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, xv);
         nir_break_if(&b, nir_uge(&b, x, w));
         /* Compute uniform mode condition inside inner loop to exercise
          * rematerialization before outer-loop unswitching. */
         nir_def *mode = nir_ine_imm(&b, load_push_u32(&b, 0), 0);
         nir_if *nif = nir_push_if(&b, mode);
         {
            nir_def *yf = nir_fmul(&b, nir_u2f32(&b, y), scale);
            nir_def *xf = nir_fmul(&b, nir_u2f32(&b, x), scale);
            nir_def *v = nir_f2u32(&b, nir_fadd(&b, yf, xf));
            store_global_ex(
               &b, v,
               buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_imul(&b, y, w), x), 2), 4),
               4);
         }
         nir_push_else(&b, nif);
         {
            nir_def *idx = nir_iadd(&b, nir_imul(&b, y, w), x);
            nir_def *v = load_global_ex(
               &b, 1, 32, buffer_addr(&b, nir_ishl_imm(&b, idx, 2), 8), 4);
            store_global_ex(&b, v,
                            buffer_addr(&b, nir_ishl_imm(&b, idx, 2), 4), 4);
         }
         nir_pop_if(&b, nif);
         nir_store_var(&b, xv, nir_iadd_imm(&b, x, 32), 1);
      }
      nir_pop_loop(&b, inner);
      nir_store_var(&b, yv, nir_iadd_imm(&b, y, 32), 1);
   }
   nir_pop_loop(&b, outer);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "unswitch-uniform-if");

   /* The top-level body should now begin with the unswitched `if (mode)`. */
   unsigned top_ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
   }
   EXPECT_EQ(top_ifs, 1u);
   ralloc_free(b.shader);
}

/* Store-to-load forwarding propagates an unclobbered trailing store_agx into
 * the prefix of an immediately following `if` arm. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsIntoFollowingIfArm)
{
   nir_builder b = make_compute("forward-into-if");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *pvec = load_preamble_base(&b, 4, 32, 58);
   nir_def *border = load_preamble_base(&b, 1, 32, 64);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *val = nir_u2u8(&b, x);

   nir_def *row_s = nir_imadshl_agx(&b, nir_iadd(&b, y, nir_channel(&b, pvec, 3)),
                                    nir_channel(&b, pvec, 2),
                                    nir_channel(&b, pvec, 3), nir_imm_int(&b, 0));
   nir_def *idx_store = nir_iadd(&b, x, row_s);
   store_agx_r8(&b, val, base, idx_store);

   nir_def *idx_load = nir_iadd(&b, nir_iadd(&b, x, border),
                                nir_imul(&b, nir_iadd(&b, y, border),
                                         nir_channel(&b, pvec, 2)));
   nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, x, 4));
   {
      nir_def *reloaded = load_agx_r8(&b, base, idx_load);
      store_agx_r8(&b, reloaded, base, nir_iadd_imm(&b, idx_load, 1));
   }
   nir_pop_if(&b, nif);

   EXPECT_TRUE(agx_nir_opt_forward_merge_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "forward-into-if");

   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx)
            loads++;
      }
   }
   EXPECT_EQ(loads, 0u);
   ralloc_free(b.shader);
}

/* Narrowed 8-bit LUT trees consumed directly by u2u32 bypass u2u8->u2u32. */
TEST(FeatureMatchingOpts, PackByteLutBypassesU2u32RoundTrip)
{
   nir_builder b = make_compute("pack-byte-lut-u8");
   nir_def *leaves[8];
   for (unsigned i = 0; i < 8; ++i)
      leaves[i] = load_global_ex(&b, 1, 8, buffer_addr(&b, nir_imm_int(&b, i)), 1);

   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge_imm(&b, i, 16));
      nir_def *idx = nir_iand_imm(&b, i, 7);
      nir_def *s01 = nir_bcsel(&b, nir_ult_imm(&b, idx, 1), leaves[0], leaves[1]);
      nir_def *s23 = nir_bcsel(&b, nir_ult_imm(&b, idx, 3), leaves[2], leaves[3]);
      nir_def *s45 = nir_bcsel(&b, nir_ult_imm(&b, idx, 5), leaves[4], leaves[5]);
      nir_def *s67 = nir_bcsel(&b, nir_ult_imm(&b, idx, 7), leaves[6], leaves[7]);
      nir_def *s03 = nir_bcsel(&b, nir_ult_imm(&b, idx, 2), s01, s23);
      nir_def *s47 = nir_bcsel(&b, nir_ult_imm(&b, idx, 6), s45, s67);
      nir_def *v8 = nir_bcsel(&b, nir_ult_imm(&b, idx, 4), s03, s47);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), nir_u2u32(&b, v8)), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 64)), 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_TRUE(agx_nir_opt_pack_byte_lut_select(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "pack-byte-lut-u8");

   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_u2u8), 0u);
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_u2u32), 0u);
   ralloc_free(b.shader);
}

/* Backend MOV_IMM sinking moves a preheader immediate into its single outer-loop
 * consumer block when it would otherwise stay live across an enclosed inner loop. */
TEST(FeatureMatchingOpts, SinkImmediatesAcrossInnerLoop)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   agx_block *b0 = agx_start_block(ctx);
   agx_block *b_outer = agx_test_block(ctx);
   agx_block *b_inner = agx_test_block(ctx);
   agx_block *b_after = agx_test_block(ctx);
   agx_block *b_exit = agx_test_block(ctx);

   b_outer->loop_header = true;
   b_inner->loop_header = true;
   agx_block_add_successor(b0, b_outer);
   agx_block_add_successor(b_outer, b_inner);
   agx_block_add_successor(b_inner, b_inner);
   agx_block_add_successor(b_inner, b_after);
   agx_block_add_successor(b_after, b_outer);
   agx_block_add_successor(b_after, b_exit);

   b->cursor = agx_after_block(b0);
   agx_index c = agx_mov_imm(b, 32, 0xffffffffu);
   agx_index x = agx_mov_imm(b, 32, 1);

   b->cursor = agx_after_block(b_inner);
   agx_index y = agx_iadd(b, x, agx_immediate(1), 0);
   (void)y;

   b->cursor = agx_after_block(b_after);
   agx_index z = agx_and(b, x, c);
   (void)z;

   b->cursor = agx_after_block(b_exit);
   agx_stop(b);

   EXPECT_TRUE(agx_opt_sink_immediates(ctx));

   bool found_in_after = false;
   agx_foreach_instr_in_block(b_after, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0xffffffffu)
         found_in_after = true;
   }
   EXPECT_TRUE(found_in_after);
   ralloc_free(memctx);
}

/* Under high cross-block live-in pressure, rematerialize outer multi-block
 * mov_imm constants into each non-loop consumer block (including PHI
 * predecessors) so they do not occupy GPRs across unrelated blocks. */
TEST(FeatureMatchingOpts, SinkMultiBlockImmediatesUnderHighPressure)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   agx_block *b0 = agx_start_block(ctx);
   agx_block *b1 = agx_test_block(ctx);
   agx_block *b2 = agx_test_block(ctx);
   agx_block *b3 = agx_test_block(ctx);
   agx_block *b_exit = agx_test_block(ctx);

   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b0, b2);
   agx_block_add_successor(b1, b3);
   agx_block_add_successor(b2, b3);
   agx_block_add_successor(b3, b_exit);

   b->cursor = agx_after_block(b0);
   /* Create 36 live 32-bit values (72 half-regs >= 64 pressure floor) crossing
    * into b1/b2/b3 so multi-block immediate rematerialization activates. */
   agx_index live[36];
   for (unsigned i = 0; i < 36; ++i)
      live[i] = agx_preload(b, agx_register(i * 2, AGX_SIZE_32));
   agx_index c_alu = agx_mov_imm(b, 32, 0x3f4ccccdu);
   agx_index c_phi = agx_mov_imm(b, 32, 0x3eb33333u);

   b->cursor = agx_after_block(b1);
   agx_index u1 = agx_fadd(b, live[0], c_alu);

   b->cursor = agx_after_block(b2);
   agx_index u2 = agx_fmul(b, live[1], c_alu);

   b->cursor = agx_after_block(b3);
   agx_instr *phi = agx_phi_to(b, agx_temp(ctx, AGX_SIZE_32), 2);
   phi->src[0] = c_phi;
   phi->src[1] = u2;
   agx_index acc = agx_fadd(b, phi->dest[0], u1);
   for (unsigned i = 0; i < 36; ++i)
      acc = agx_fadd(b, acc, live[i]);

   b->cursor = agx_after_block(b_exit);
   agx_unit_test(b, acc);
   agx_stop(b);

   EXPECT_TRUE(agx_opt_sink_immediates(ctx));

   /* Original outer mov_imms should be removed from b0 and cloned into b1/b2. */
   unsigned b0_imms = 0, b1_alu = 0, b1_phi = 0, b2_alu = 0;
   agx_foreach_instr_in_block(b0, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         b0_imms++;
   }
   agx_foreach_instr_in_block(b1, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x3f4ccccdu)
         b1_alu++;
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x3eb33333u)
         b1_phi++;
   }
   agx_foreach_instr_in_block(b2, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x3f4ccccdu)
         b2_alu++;
   }
   EXPECT_EQ(b0_imms, 0u);
   EXPECT_EQ(b1_alu, 1u);
   EXPECT_EQ(b1_phi, 1u);
   EXPECT_EQ(b2_alu, 1u);
   EXPECT_NE(phi->src[0].value, c_phi.value);
   ralloc_free(memctx);
}

/* Under low cross-block pressure (< 64 half-regs), keep multi-block mov_imm
 * shared in its defining block rather than duplicating it. */
TEST(FeatureMatchingOpts, KeepMultiBlockImmediatesUnderLowPressure)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   agx_block *b0 = agx_start_block(ctx);
   agx_block *b1 = agx_test_block(ctx);
   agx_block *b2 = agx_test_block(ctx);
   agx_block *b_exit = agx_test_block(ctx);

   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b0, b2);
   agx_block_add_successor(b1, b_exit);
   agx_block_add_successor(b2, b_exit);

   b->cursor = agx_after_block(b0);
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index c = agx_mov_imm(b, 32, 0x3f4ccccdu);

   b->cursor = agx_after_block(b1);
   agx_index u1 = agx_fadd(b, x, c);
   (void)u1;

   b->cursor = agx_after_block(b2);
   agx_index u2 = agx_fmul(b, x, c);
   (void)u2;

   b->cursor = agx_after_block(b_exit);
   agx_stop(b);

   EXPECT_FALSE(agx_opt_sink_immediates(ctx));
   ralloc_free(memctx);
}

/* Never clone a multi-block mov_imm into a strictly deeper loop even under
 * high cross-block register pressure. */
TEST(FeatureMatchingOpts, DoNotCloneMultiBlockImmediateIntoLoop)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   agx_block *b0 = agx_start_block(ctx);
   agx_block *b_loop = agx_test_block(ctx);
   agx_block *b_exit = agx_test_block(ctx);

   b_loop->loop_header = true;
   agx_block_add_successor(b0, b_loop);
   agx_block_add_successor(b_loop, b_loop);
   agx_block_add_successor(b_loop, b_exit);

   b->cursor = agx_after_block(b0);
   agx_index live[36];
   for (unsigned i = 0; i < 36; ++i)
      live[i] = agx_preload(b, agx_register(i * 2, AGX_SIZE_32));
   agx_index c = agx_mov_imm(b, 32, 0x3f4ccccdu);

   b->cursor = agx_after_block(b_loop);
   agx_index y = agx_fadd(b, live[0], c);
   (void)y;

   b->cursor = agx_after_block(b_exit);
   agx_index acc = agx_fmul(b, live[1], c);
   for (unsigned i = 0; i < 36; ++i)
      acc = agx_fadd(b, acc, live[i]);
   agx_unit_test(b, acc);
   agx_stop(b);

   EXPECT_FALSE(agx_opt_sink_immediates(ctx));
   unsigned loop_imms = 0;
   agx_foreach_instr_in_block(b_loop, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         loop_imms++;
   }
   EXPECT_EQ(loop_imms, 0u);
   ralloc_free(memctx);
}

/* On AGX3 compute shaders under high cross-block pressure, rematerialize
 * thread-constant sysval expressions (e.g. gid = iadd(get_sr, u_base)) into
 * post-pressure consumers while keeping pre-pressure consumers on the original
 * definition. */
TEST(FeatureMatchingOpts, RematComputeSysvalAcrossHighPressureKeepsEarlyUse)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;

   agx_block *b0 = agx_start_block(ctx);
   agx_block *b1 = agx_test_block(ctx);
   agx_block *b_loop = agx_test_block(ctx);
   agx_block *b_post = agx_test_block(ctx);

   b_loop->loop_header = true;
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b_loop);
   agx_block_add_successor(b_loop, b_loop);
   agx_block_add_successor(b_loop, b_post);

   b->cursor = agx_after_block(b0);
   agx_index sr = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index gid = agx_iadd(b, sr, agx_uniform(4, AGX_SIZE_32), 0);

   b->cursor = agx_after_block(b1);
   /* Early pre-pressure consumer: must stay on original gid with no clone.
    * Create 36 non-rematerializable 32-bit live values here so b1 itself has
    * low live-in while b_loop/b_post exceed the 64-half pressure floor. */
   agx_index early = agx_iadd(b, gid, agx_immediate(1), 0);
   agx_index live[36];
   for (unsigned i = 0; i < 36; ++i)
      live[i] = agx_iadd(b, early, agx_uniform(8 + i * 2, AGX_SIZE_32), 0);

   b->cursor = agx_after_block(b_loop);
   agx_index loop_v = agx_fadd(b, live[0], live[1]);

   b->cursor = agx_after_block(b_post);
   agx_index acc = agx_iadd(b, gid, early, 0);
   acc = agx_fadd(b, acc, loop_v);
   for (unsigned i = 0; i < 36; ++i)
      acc = agx_fadd(b, acc, live[i]);
   agx_unit_test(b, acc);
   agx_stop(b);

   EXPECT_TRUE(agx_opt_sink_immediates(ctx));
   agx_validate(ctx, "test_remat_compute_sysval");

   unsigned b0_sr = 0, b0_iadd = 0, b1_sr = 0, post_sr = 0, post_iadd = 0;
   bool b1_uses_orig_gid = false;
   agx_foreach_instr_in_block(b0, I) {
      if (I->op == AGX_OPCODE_GET_SR)
         b0_sr++;
      if (I->op == AGX_OPCODE_IADD && I->dest[0].value == gid.value)
         b0_iadd++;
   }
   agx_foreach_instr_in_block(b1, I) {
      if (I->op == AGX_OPCODE_GET_SR)
         b1_sr++;
      if (I->op == AGX_OPCODE_IADD && I->src[0].type == AGX_INDEX_NORMAL &&
          I->src[0].value == gid.value)
         b1_uses_orig_gid = true;
   }
   agx_foreach_instr_in_block(b_post, I) {
      if (I->op == AGX_OPCODE_GET_SR &&
          I->sr == AGX_SR_THREAD_POSITION_IN_GRID_X)
         post_sr++;
      if (I->op == AGX_OPCODE_IADD && I->src[1].type == AGX_INDEX_UNIFORM &&
          I->src[1].value == 4)
         post_iadd++;
   }
   EXPECT_EQ(b0_sr, 1u);
   EXPECT_EQ(b0_iadd, 1u);
   EXPECT_TRUE(b1_uses_orig_gid);
   EXPECT_EQ(b1_sr, 0u);
   EXPECT_EQ(post_sr, 1u);
   EXPECT_EQ(post_iadd, 1u);
   ralloc_free(memctx);
}

/* Rematerialize a compute sysval consumed by IF_ICMP before any exec-mask
 * change in the block, inserting the clone at agx_after_block_logical().
 * Reject if POP_EXEC precedes IF_ICMP. */
TEST(FeatureMatchingOpts, RematComputeSysvalForIfIcmpRespectsExecMask)
{
   for (unsigned with_pop = 0; with_pop < 2; ++with_pop) {
      void *memctx = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(memctx);
      agx_context *ctx = b->shader;
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_COMPUTE;

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b_loop = agx_test_block(ctx);
      agx_block *b_post = agx_test_block(ctx);
      agx_block *b_exit = agx_test_block(ctx);

      b_loop->loop_header = true;
      agx_block_add_successor(b0, b_loop);
      agx_block_add_successor(b_loop, b_loop);
      agx_block_add_successor(b_loop, b_post);
      agx_block_add_successor(b_post, b_exit);

      b->cursor = agx_after_block(b0);
      agx_index live[36];
      for (unsigned i = 0; i < 36; ++i)
         live[i] = agx_preload(b, agx_register(i * 2, AGX_SIZE_32));
      agx_index sr = agx_get_sr(b, 16, AGX_SR_THREAD_INDEX_IN_SUBGROUP);
      agx_index lane = agx_mov(b, sr);

      b->cursor = agx_after_block(b_loop);
      agx_index acc = agx_fadd(b, live[0], live[1]);

      b->cursor = agx_after_block(b_post);
      for (unsigned i = 0; i < 36; ++i)
         acc = agx_fadd(b, acc, live[i]);
      agx_unit_test(b, acc);
      if (with_pop)
         agx_pop_exec(b, 1);
      agx_if_icmp(b, lane, agx_immediate(0), 1, AGX_ICOND_UEQ, false, b_exit);

      b->cursor = agx_after_block(b_exit);
      agx_stop(b);

      bool changed = agx_opt_sink_immediates(ctx);
      if (!with_pop) {
         EXPECT_TRUE(changed);
         agx_validate(ctx, "test_remat_if_icmp");
         unsigned post_sr = 0;
         agx_foreach_instr_in_block(b_post, I) {
            if (I->op == AGX_OPCODE_GET_SR &&
                I->sr == AGX_SR_THREAD_INDEX_IN_SUBGROUP)
               post_sr++;
         }
         EXPECT_EQ(post_sr, 1u);
      } else {
         EXPECT_FALSE(changed);
         unsigned post_sr = 0;
         agx_foreach_instr_in_block(b_post, I) {
            if (I->op == AGX_OPCODE_GET_SR)
               post_sr++;
         }
         EXPECT_EQ(post_sr, 0u);
      }
      ralloc_free(memctx);
   }
}

/* Reject sysval rematerialization for non-thread-constant SRs, shaders that
 * write uniforms (UNIFORM_STORE or uniform dest), preambles, non-compute
 * stages, and uses at strictly deeper loop depth on both AGX2 and AGX3C.
 * Positive AGX2 compute case (mode 3) rematerializes thread-constant SR+IADD
 * across the high-pressure loop. */
TEST(FeatureMatchingOpts, RejectUnsafeComputeSysvalRemat)
{
   for (unsigned mode = 0; mode < 7; ++mode) {
      void *memctx = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(memctx);
      agx_context *ctx = b->shader;
      struct agx_shader_key key = {};
      key.dev.encoding =
         mode == 3 ? AGX_ISA_ENCODING_AGX2 : AGX_ISA_ENCODING_AGX3C;
      ctx->key = &key;
      ctx->stage = mode == 2 ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE;
      ctx->is_preamble = (mode == 4);

      agx_block *b0 = agx_start_block(ctx);
      agx_block *b_loop = agx_test_block(ctx);
      agx_block *b_post = agx_test_block(ctx);

      b_loop->loop_header = true;
      agx_block_add_successor(b0, b_loop);
      agx_block_add_successor(b_loop, b_loop);
      agx_block_add_successor(b_loop, b_post);

      b->cursor = agx_after_block(b0);
      agx_index live[36];
      for (unsigned i = 0; i < 36; ++i)
         live[i] = agx_preload(b, agx_register(i * 2, AGX_SIZE_32));
      enum agx_sr sr_id =
         mode == 0 ? AGX_SR_ACTIVE_THREAD_INDEX_IN_SUBGROUP
                   : AGX_SR_THREAD_POSITION_IN_GRID_X;
      agx_index sr = agx_get_sr(b, 32, sr_id);
      agx_index gid = agx_iadd(b, sr, agx_uniform(4, AGX_SIZE_32), 0);
      if (mode == 1)
         agx_uniform_store(b, live[0], agx_immediate(4), 1);
      else if (mode == 5)
         agx_mov_imm_to(b, agx_uniform(4, AGX_SIZE_32), 0);

      b->cursor = agx_after_block(b_loop);
      agx_index acc = mode == 6 ? agx_iadd(b, gid, live[0], 0)
                                : agx_fadd(b, live[0], live[1]);

      b->cursor = agx_after_block(b_post);
      acc = agx_iadd(b, gid, acc, 0);
      for (unsigned i = 0; i < 36; ++i)
         acc = agx_fadd(b, acc, live[i]);
      agx_unit_test(b, acc);
      agx_stop(b);

      if (mode == 3) {
         EXPECT_TRUE(agx_opt_sink_immediates(ctx)) << "mode=" << mode;
         agx_validate(ctx, "test_agx2_sysval_remat");
         unsigned post_sr = 0;
         agx_foreach_instr_in_block(b_post, I) {
            if (I->op == AGX_OPCODE_GET_SR &&
                I->sr == AGX_SR_THREAD_POSITION_IN_GRID_X)
               post_sr++;
         }
         EXPECT_EQ(post_sr, 1u);
      } else {
         EXPECT_FALSE(agx_opt_sink_immediates(ctx)) << "mode=" << mode;
      }
      ralloc_free(memctx);
   }
}

/* Rematerialize IADD(uniform, neg(get_sr), shift) (SR in src1 with modifier
 * and non-zero shift) into PHI predecessors and consumer blocks, preserving
 * operand order, neg modifier, and shift. */
TEST(FeatureMatchingOpts, RematComputeSysvalPreservesModifiersShiftAndPhi)
{
   void *memctx = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(memctx);
   agx_context *ctx = b->shader;
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_COMPUTE;

   agx_block *b0 = agx_start_block(ctx);
   agx_block *b1 = agx_test_block(ctx);
   agx_block *b2 = agx_test_block(ctx);
   agx_block *b3 = agx_test_block(ctx);
   agx_block *b_exit = agx_test_block(ctx);

   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b0, b2);
   agx_block_add_successor(b1, b3);
   agx_block_add_successor(b2, b3);
   agx_block_add_successor(b3, b_exit);

   b->cursor = agx_after_block(b0);
   agx_index live[36];
   for (unsigned i = 0; i < 36; ++i)
      live[i] = agx_preload(b, agx_register(i * 2, AGX_SIZE_32));
   agx_index sr = agx_get_sr(b, 32, AGX_SR_THREADGROUP_POSITION_IN_GRID_Y);
   agx_index neg_sr = agx_neg(sr);
   agx_index expr = agx_iadd(b, agx_uniform(6, AGX_SIZE_32), neg_sr, 2);

   b->cursor = agx_after_block(b1);
   agx_index u1 = agx_fadd(b, live[0], live[1]);

   b->cursor = agx_after_block(b2);
   agx_index u2 = agx_iadd(b, expr, live[2], 0);

   b->cursor = agx_after_block(b3);
   agx_instr *phi = agx_phi_to(b, agx_temp(ctx, AGX_SIZE_32), 2);
   phi->src[0] = expr;
   phi->src[1] = u2;
   agx_index acc = agx_fadd(b, phi->dest[0], u1);
   for (unsigned i = 0; i < 36; ++i)
      acc = agx_fadd(b, acc, live[i]);

   b->cursor = agx_after_block(b_exit);
   agx_unit_test(b, acc);
   agx_stop(b);

   EXPECT_TRUE(agx_opt_sink_immediates(ctx));
   agx_validate(ctx, "test_remat_sr_modifiers_phi");

   EXPECT_NE(phi->src[0].value, expr.value);
   unsigned b1_clones = 0, b2_clones = 0;
   agx_foreach_instr_in_block(b1, I) {
      if (I->op == AGX_OPCODE_IADD && I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[0].value == 6 && I->src[1].neg && I->shift == 2)
         b1_clones++;
   }
   agx_foreach_instr_in_block(b2, I) {
      if (I->op == AGX_OPCODE_IADD && I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[0].value == 6 && I->src[1].neg && I->shift == 2)
         b2_clones++;
   }
   EXPECT_EQ(b1_clones, 1u);
   EXPECT_EQ(b2_clones, 1u);
   ralloc_free(memctx);
}

/* Pre-unroll direct-body constant-load LICM hoists speculatable bounded UBO
 * loads and their descriptor/bounds chains out of loops while leaving
 * unrelated loop-invariant integer math unhoisted. */
TEST(FeatureMatchingOpts, LicmDirectConstLoadsHoistsSpeculatableBoundedUbo)
{
   nir_builder b = make_compute("licm-const-load-chain");
   nir_def *n = load_push_u32(&b, 0);
   nir_def *stride = load_push_u32(&b, 4);
   nir_def *root = load_preamble_base(&b, 1, 64, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));

      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *bound = nir_usub_sat(&b, nir_channel(&b, desc, 2), nir_imm_int(&b, 3));
      nir_def *valid = nir_ult(&b, nir_imm_int(&b, 4), bound);
      nir_def *base = nir_bcsel(
         &b, valid,
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1)),
         nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *k = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 4),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                         ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .align_mul = 4);

      /* Unrelated loop-invariant integer math stays inside the loop. */
      nir_def *row_off = nir_imul(&b, tid, stride);
      nir_def *addr = buffer_addr(&b, nir_ishl_imm(&b, nir_iadd(&b, row_off, i), 2));
      nir_def *w = load_global_ex(&b, 1, 32, addr, 4);
      nir_store_var(&b, acc,
                    nir_fadd(&b, nir_load_var(&b, acc), nir_fmul(&b, k, w)), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_TRUE(agx_nir_opt_licm_direct_const_loads(b.shader, 56));
   nir_validate_shader(b.shader, "licm-const-load-chain");
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_usub_sat), 0u);
   EXPECT_EQ(count_alu_in_loops(b.shader, nir_op_imul), 1u);
   ralloc_free(b.shader);
}

/* Non-speculatable loads and descriptor-only loads (feeding a non-speculatable
 * read) must NOT trigger direct constant-load LICM. */
TEST(FeatureMatchingOpts, LicmDirectConstLoadsRejectsUnspeculatable)
{
   nir_builder b = make_compute("licm-const-load-reject");
   nir_def *n = load_push_u32(&b, 0);
   nir_def *root = load_preamble_base(&b, 1, 64, 0);
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_ige(&b, i, n));
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *base =
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));
      nir_def *k = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 4),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .align_mul = 4);
      nir_store_var(&b, acc, nir_fadd(&b, nir_load_var(&b, acc), k), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, loop);
   store_global_ex(&b, nir_load_var(&b, acc),
                   buffer_addr(&b, nir_imm_int(&b, 0)), 4);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);

   EXPECT_FALSE(agx_nir_opt_licm_direct_const_loads(b.shader, 56));
   ralloc_free(b.shader);
}

/* G17P bounded dynamic-UBO loads (bcsel onto AGX_ZERO_PAGE_ADDRESS) promote to
 * AGX3_UNIFORM_DMA_BUFFER in compute and vertex stages; mismatched bounds stay
 * in the software preamble. */
TEST(FeatureMatchingOpts, BoundedDynamicUboPromotesToUniformDma)
{
   auto make_bounded_read = [](nir_builder *b, nir_def *desc, uint32_t offset_B,
                               uint32_t sub_val) {
      nir_def *adj = nir_usub_sat(b, nir_channel(b, desc, 2), nir_imm_int(b, sub_val));
      nir_def *valid = nir_ult(b, nir_imm_int(b, offset_B), adj);
      nir_def *base = nir_bcsel(
         b, valid,
         nir_pack_64_2x32_split(b, nir_channel(b, desc, 0), nir_channel(b, desc, 1)),
         nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      return nir_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, base, offset_B),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                         ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .align_mul = 4);
   };

   /* 1. Vertex shader with bounded dynamic UBO load + 1 cheap ALU op drops its
    * entire software preamble once uniform DMA replaces the bounded read. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "agx3-bounded-ubo-vs");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *v0 = make_bounded_read(&b, desc, 0, 3);
      nir_def *v1 = make_bounded_read(&b, desc, 4, 3);
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *x = nir_fadd(&b, nir_u2f32(&b, nir_iadd(&b, vid, nir_ineg(&b, v0))), v1);
      nir_def *pos[4] = {x, v1, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, pos[c], nir_imm_intN_t(&b, c, 16));
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 4;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_buffers_B = 64;
      key.g17p_dma_buffer_count = 4;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_FALSE(part.info.has_preamble);
      ASSERT_EQ(part.info.agx3_uniform_dma_count, 1u);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].source, AGX3_UNIFORM_DMA_BUFFER);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].descriptor_B, 64u);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].offset_B, 0u);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].halfs, 4u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Negative control: wrong bounds subtraction (sub=7 instead of 3 for a
    * 4-byte load) must NOT be promoted to AGX3_UNIFORM_DMA_BUFFER. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "agx3-bounded-ubo-bad-bound");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *v = make_bounded_read(&b, desc, 4, 7);
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *x = nir_fadd(&b, nir_u2f32(&b, vid), v);
      nir_def *pos[4] = {x, v, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, pos[c], nir_imm_intN_t(&b, c, 16));
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 4;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_buffers_B = 64;
      key.g17p_dma_buffer_count = 4;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      bool has_buf_dma = false;
      for (unsigned i = 0; i < part.info.agx3_uniform_dma_count; ++i)
         has_buf_dma |= part.info.agx3_uniform_dma[i].source == AGX3_UNIFORM_DMA_BUFFER;
      EXPECT_FALSE(has_buf_dma);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Merged vec4 constant-offset UBO loads from hk_nir_g16_merge_bounded_loads()
 * use any_valid (ine(size, 0) at offset 0, ult(offset, size) at offset > 0)
 * plus per-component nir_bounds_agx(..., usub_sat(size, offset)). Both CS and
 * VS on G17P must promote them to AGX3_UNIFORM_DMA_BUFFER, drop their
 * redundant bounds_agx + usub_sat plumbing, and eliminate the preamble. */
TEST(FeatureMatchingOpts, MergedVec4BoundedUboPromotesToUniformDma)
{
   for (mesa_shader_stage stage : {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX}) {
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options,
         stage == MESA_SHADER_COMPUTE ? "agx3-merged-vec4-ubo-cs"
                                      : "agx3-merged-vec4-ubo-vs");
      b.shader->info.io_lowered = true;
      if (stage == MESA_SHADER_VERTEX)
         b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *desc_base = nir_pack_64_2x32_split(
         &b, nir_channel(&b, desc, 0), nir_channel(&b, desc, 1));
      nir_def *size = nir_channel(&b, desc, 2);

      /* Combine each loaded vec4 with a per-thread value so the uniform loads
       * (and their 5 usub_sat + 24 bounds_agx checks) hoist into a forwarding
       * preamble while the arithmetic stays in the main shader. */
      nir_def *thread_f =
         stage == MESA_SHADER_VERTEX
            ? nir_u2f32(&b, nir_load_vertex_id(&b))
            : nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *acc[4] = {thread_f, thread_f, thread_f, thread_f};
      for (unsigned k = 0; k < 6; ++k) {
         const uint32_t off = k * 16;
         nir_def *any_valid =
            off == 0 ? nir_ine_imm(&b, size, 0)
                     : nir_ult(&b, nir_imm_int(&b, off), size);
         nir_def *rem =
            off == 0 ? size : nir_usub_sat(&b, size, nir_imm_int(&b, off));
         nir_def *vbase = nir_bcsel(
            &b, any_valid, desc_base,
            nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
         nir_def *v = nir_load_global_constant(
            &b, 4, 32, off ? nir_iadd_imm(&b, vbase, off) : vbase,
            .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                            ACCESS_CAN_REORDER |
                                            ACCESS_CAN_SPECULATE),
            .align_mul = 16);
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *elem = nir_bounds_agx(&b, nir_channel(&b, v, c),
                                           nir_imm_int(&b, (c + 1) * 4), rem);
            acc[c] = nir_ffma(&b, acc[c], elem, thread_f);
         }
      }

      if (stage == MESA_SHADER_VERTEX) {
         for (unsigned c = 0; c < 4; ++c)
            nir_store_uvs_agx(&b, acc[c], nir_imm_intN_t(&b, c, 16));
      } else {
         nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_def *out = nir_vec4(&b, acc[0], acc[1], acc[2], acc[3]);
         nir_store_global(&b, out,
                          nir_iadd(&b, nir_imm_int64(&b, 0x200000000ull),
                                   nir_u2u64(&b, nir_ishl_imm(&b, lid, 4))),
                          .align_mul = 16);
      }
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 4;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_buffers_B = 64;
      key.g17p_dma_buffer_count = 4;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_FALSE(part.info.has_preamble) << "stage=" << stage;
      ASSERT_EQ(part.info.agx3_uniform_dma_count, 1u) << "stage=" << stage;
      EXPECT_EQ(part.info.agx3_uniform_dma[0].source, AGX3_UNIFORM_DMA_BUFFER);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].descriptor_B, 64u);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].offset_B, 0u);
      EXPECT_EQ(part.info.agx3_uniform_dma[0].halfs, 48u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* The G17P bounded-DMA matcher accepts only the known bounds predicates. A
 * bounded read whose condition is an unsupported unary op over the size word
 * must stay out of AGX3_UNIFORM_DMA_BUFFER; the matching ult form promotes. */
TEST(FeatureMatchingOpts, BoundedDmaDeclinesUnsupportedCondition)
{
   for (bool unary : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "agx3-bounded-ubo-unary");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *size = nir_channel(&b, desc, 2);
      nir_def *valid = unary
         ? nir_fisfinite(&b, size)
         : nir_ult(&b, nir_imm_int(&b, 4),
                   nir_usub_sat(&b, size, nir_imm_int(&b, 3)));
      nir_def *base = nir_bcsel(
         &b, valid,
         nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                nir_channel(&b, desc, 1)),
         nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *v = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 4),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                         ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .align_mul = 4);
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *x = nir_fadd(&b, nir_u2f32(&b, vid), v);
      nir_def *pos[4] = {x, v, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, pos[c], nir_imm_intN_t(&b, c, 16));
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 4;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_buffers_B = 64;
      key.g17p_dma_buffer_count = 4;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      bool has_buf_dma = false;
      for (unsigned i = 0; i < part.info.agx3_uniform_dma_count; ++i)
         has_buf_dma |= part.info.agx3_uniform_dma[i].source == AGX3_UNIFORM_DMA_BUFFER;
      EXPECT_EQ(has_buf_dma, !unary) << "unary=" << unary;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* A compute constant program that computes over a buffer keeps its loads
 * instead of promoting them into uniform DMA (which inflates declared
 * uniforms and preamble TPS imports), while a forwarding-only compute shader
 * still lowers into uniform DMA and drops its preamble. */
TEST(FeatureMatchingOpts, ComputeComputingPreambleSkipsUniformDma)
{
   for (bool computes : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         computes ? "agx3-cs-cprog-computes" : "agx3-cs-cprog-forwards");
      b.shader->info.io_lowered = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *desc = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 64),
         .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                         ACCESS_BUFFER_DESCRIPTOR_AGX),
         .align_mul = 16);
      nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *val;
      if (computes) {
         nir_def *acc = nir_imm_float(&b, 1.0f);
         for (unsigned i = 0; i < 8; ++i) {
            nir_def *v = nir_load_global_constant(
               &b, 2, 32, nir_iadd_imm(&b, base, i * 8),
               .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                               ACCESS_CAN_REORDER |
                                               ACCESS_CAN_SPECULATE),
               .align_mul = 8);
            acc = nir_ffma(&b, acc, nir_channel(&b, v, 0),
                           nir_channel(&b, v, 1));
         }
         val = acc;
      } else {
         val = nir_load_global_constant(
            &b, 1, 32, base,
            .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                            ACCESS_CAN_REORDER |
                                            ACCESS_CAN_SPECULATE),
            .align_mul = 4);
      }

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *res = nir_fadd(&b, val, nir_u2f32(&b, gid));
      nir_store_global(&b, res,
                       nir_iadd(&b, out_ptr, nir_u2u64(&b, nir_imul_imm(&b, gid, 4))),
                       .align_mul = 4);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 8;
      key.agx3_native_cprog = true;
      key.g17p_native_uniforms = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_buffers_B = 64;
      key.g17p_dma_buffer_count = 4;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      if (computes) {
         EXPECT_TRUE(part.info.has_preamble);
         EXPECT_EQ(part.info.agx3_uniform_dma_count, 0u);
         EXPECT_EQ(part.info.preamble_scratch_size,
                   part.info.agx3_preamble_inputs.storage_bytes);
      } else {
         EXPECT_FALSE(part.info.has_preamble);
         EXPECT_GE(part.info.agx3_uniform_dma_count, 1u);
      }
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Dead instructions after a guarded select root must not be pulled into the
 * guarded `then` branch (where referencing `root` or post-root live defs
 * violates SSA dominance). */
TEST(FeatureMatchingOpts, GuardSelectedLoadsIgnoresDeadUsesAfterRoot)
{
   nir_builder b = make_compute("guard-selected-loads-dead-after-root");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *base_val = nir_iadd_imm(&b, x, 1);
   nir_def *fallback = nir_imm_int(&b, 0);

   auto load_ro = [&](nir_def *idx) {
      nir_def *d = nir_load_agx(&b, 1, 32, base, idx);
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(d);
      nir_intrinsic_set_base(intr, 0);
      nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);
      nir_intrinsic_set_access(
         intr, (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE));
      return d;
   };

   nir_def *ld1 = load_ro(x);
   nir_def *ld2 = load_ro(nir_iadd_imm(&b, x, 1));
   nir_def *c1 = nir_ult_imm(&b, ld1, 100);
   nir_def *c2 = nir_ult_imm(&b, ld2, 100);
   nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
   nir_def *root = nir_bcsel(&b, c2, sel1, fallback);

   nir_def *after_live = nir_iadd_imm(&b, root, 7);
   nir_store_agx(&b, after_live, base, x, .format = PIPE_FORMAT_R32_UINT);

   /* Dead instructions after `root` referencing `root` and `after_live`. */
   (void)nir_iadd_imm(&b, root, 11);
   (void)nir_iadd_imm(&b, after_live, 13);

   nir_validate_shader(b.shader, "before guard_selected_loads dead_after_root");
   EXPECT_TRUE(agx_nir_opt_guard_selected_loads(b.shader));
   nir_validate_shader(b.shader, "after guard_selected_loads dead_after_root");

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if)
         ifs++;
   }
   EXPECT_EQ(ifs, 1u);
   ralloc_free(b.shader);
}

/* Unrelated dead readonly loads in the same block must not inflate the slice
 * load count and wrap a load-free select chain in a divergent guard branch. */
TEST(FeatureMatchingOpts, GuardSelectedLoadsIgnoresUnrelatedDeadLoads)
{
   nir_builder b = make_compute("guard-selected-loads-dead-loads");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *base_val = nir_iadd_imm(&b, x, 1);
   nir_def *fallback = nir_imm_int(&b, 0);

   auto load_ro = [&](nir_def *idx) {
      nir_def *d = nir_load_agx(&b, 1, 32, base, idx);
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(d);
      nir_intrinsic_set_base(intr, 0);
      nir_intrinsic_set_format(intr, PIPE_FORMAT_R32_UINT);
      nir_intrinsic_set_access(
         intr, (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE));
      return d;
   };

   /* Two unrelated dead readonly loads. */
   (void)load_ro(x);
   (void)load_ro(y);

   /* Pure ALU select chain with zero live loads. */
   nir_def *c1 = nir_ult_imm(&b, x, 16);
   nir_def *c2 = nir_ult_imm(&b, y, 16);
   nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
   nir_def *root = nir_bcsel(&b, c2, sel1, fallback);
   nir_store_agx(&b, root, base, x, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before guard_selected_loads dead_loads");
   EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
   nir_validate_shader(b.shader, "after guard_selected_loads dead_loads");

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if)
         ifs++;
   }
   EXPECT_EQ(ifs, 0u);
   ralloc_free(b.shader);
}

/* Atomic stores/loads must not be forwarded (straight-line or across if/else
 * merges), and intervening volatile or atomic loads must block forwarding. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsRespectsAtomicAndVolatileAccess)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = make_compute("forward-merge-atomic-volatile");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_iadd_imm(&b, idx, 7);

      if (mode == 0) {
         /* Straight-line atomic store/load pair must not be forwarded. */
         nir_store_agx(&b, val, base, idx, .access = ACCESS_ATOMIC,
                       .format = PIPE_FORMAT_R32_UINT);
         nir_def *ld = nir_load_agx(&b, 1, 32, base, idx,
                                    .access = ACCESS_ATOMIC,
                                    .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, ld, base, nir_iadd_imm(&b, idx, 1),
                       .format = PIPE_FORMAT_R32_UINT);
      } else if (mode == 1 || mode == 2) {
         /* Intervening volatile or atomic load must break forwarding. */
         enum gl_access_qualifier barrier_acc =
            mode == 1 ? ACCESS_VOLATILE : ACCESS_ATOMIC;
         nir_store_agx(&b, val, base, idx, .format = PIPE_FORMAT_R32_UINT);
         nir_def *obs = nir_load_agx(&b, 1, 32, base, nir_iadd_imm(&b, idx, 2),
                                     .access = barrier_acc,
                                     .format = PIPE_FORMAT_R32_UINT);
         nir_def *reloaded =
            nir_load_agx(&b, 1, 32, base, idx, .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, nir_iadd(&b, obs, reloaded), base,
                       nir_iadd_imm(&b, idx, 1),
                       .format = PIPE_FORMAT_R32_UINT);
      } else {
         /* Merge-diamond atomic stores/load must not be forwarded. */
         nir_push_if(&b, nir_ieq_imm(&b, idx, 0));
         {
            nir_store_agx(&b, nir_imm_int(&b, 10), base, idx,
                          .access = ACCESS_ATOMIC,
                          .format = PIPE_FORMAT_R32_UINT);
         }
         nir_push_else(&b, NULL);
         {
            nir_store_agx(&b, nir_imm_int(&b, 20), base, idx,
                          .access = ACCESS_ATOMIC,
                          .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&b, NULL);
         nir_def *ld = nir_load_agx(&b, 1, 32, base, idx,
                                    .access = ACCESS_ATOMIC,
                                    .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, ld, base, nir_iadd_imm(&b, idx, 1),
                       .format = PIPE_FORMAT_R32_UINT);
      }

      nir_validate_shader(b.shader, "before forward_merge_loads atomic/volatile");
      EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after forward_merge_loads atomic/volatile");
      ralloc_free(b.shader);
   }
}

/* An intervening coherent load_agx acts as an observable synchronization read
 * and must block store-to-load forwarding across it. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsDoesNotCrossCoherentLoad)
{
   nir_builder b = make_compute("forward-merge-coherent-load");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *flag_base = load_preamble_base(&b, 1, 64, 4);
   nir_def *idx = nir_load_local_invocation_index(&b);

   nir_store_agx(&b, nir_imm_int(&b, 42), base, idx,
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *flag = nir_load_agx(&b, 1, 32, flag_base, idx,
                                .access = ACCESS_COHERENT,
                                .format = PIPE_FORMAT_R32_UINT);
   nir_def *reloaded = nir_load_agx(&b, 1, 32, base, idx,
                                    .format = PIPE_FORMAT_R32_UINT);
   nir_store_agx(&b, nir_iadd(&b, flag, reloaded), base,
                 nir_iadd_imm(&b, idx, 1), .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before forward_merge_loads coherent");
   EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader));
   nir_validate_shader(b.shader, "after forward_merge_loads coherent");
   ralloc_free(b.shader);
}

/* Pure-integer formats whose per-channel widths do not match the SSA component
 * width (such as R10G10B10A2_UINT or R8G8B8X8_UINT with 4x8-bit values, or
 * R16G16_UINT with 1x32-bit values) are not lossless raw bit copies and must
 * not be forwarded. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsRejectsLossyPackedIntegerFormat)
{
   struct {
      enum pipe_format fmt;
      unsigned num_components;
      unsigned bit_size;
   } cases[] = {
      {PIPE_FORMAT_R10G10B10A2_UINT, 4, 8},
      {PIPE_FORMAT_R8G8B8X8_UINT, 4, 8},
      {PIPE_FORMAT_R16G16_UINT, 1, 32},
   };

   for (const auto &tc : cases) {
      nir_builder b = make_compute("forward-merge-packed-int-format");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val;
      if (tc.num_components == 4) {
         val = nir_vec4(&b, nir_imm_intN_t(&b, 1, tc.bit_size),
                        nir_imm_intN_t(&b, 2, tc.bit_size),
                        nir_imm_intN_t(&b, 3, tc.bit_size),
                        nir_imm_intN_t(&b, 255, tc.bit_size));
      } else {
         val = nir_imm_intN_t(&b, 0x12345678, tc.bit_size);
      }

      nir_store_agx(&b, val, base, idx, .format = tc.fmt);
      nir_def *reloaded = nir_load_agx(&b, tc.num_components, tc.bit_size,
                                       base, idx, .format = tc.fmt);
      nir_store_agx(&b, reloaded, base, nir_iadd_imm(&b, idx, 1),
                    .format = tc.fmt);

      nir_validate_shader(b.shader, "before forward_merge_loads packed fmt");
      EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader))
         << "fmt=" << util_format_short_name(tc.fmt);
      nir_validate_shader(b.shader, "after forward_merge_loads packed fmt");
      ralloc_free(b.shader);
   }
}

/* A cooperative-matrix call between store_agx and load_agx may read or write
 * memory and must block both straight-line and merge-diamond forwarding. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsDoesNotForwardAcrossCmatCall)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = make_compute("forward-merge-cmat-call");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_iadd_imm(&b, idx, 5);
      nir_function *callee = nir_function_create(b.shader, "cmat_cb");

      if (mode == 0) {
         nir_store_agx(&b, val, base, idx, .format = PIPE_FORMAT_R32_UINT);
         nir_cmat_call_instr *call = nir_cmat_call_instr_create(
            b.shader, nir_cmat_call_op_per_element_op, callee, NULL);
         nir_builder_instr_insert(&b, &call->instr);
      } else {
         nir_push_if(&b, nir_ieq_imm(&b, idx, 0));
         {
            nir_store_agx(&b, nir_imm_int(&b, 10), base, idx,
                          .format = PIPE_FORMAT_R32_UINT);
            nir_cmat_call_instr *call = nir_cmat_call_instr_create(
               b.shader, nir_cmat_call_op_per_element_op, callee, NULL);
            nir_builder_instr_insert(&b, &call->instr);
         }
         nir_push_else(&b, NULL);
         {
            nir_store_agx(&b, nir_imm_int(&b, 20), base, idx,
                          .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&b, NULL);
      }

      nir_def *reloaded =
         nir_load_agx(&b, 1, 32, base, idx, .format = PIPE_FORMAT_R32_UINT);
      nir_store_agx(&b, reloaded, base, nir_iadd_imm(&b, idx, 1),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_validate_shader(b.shader, "before forward_merge_loads cmat_call");
      EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader)) << "mode=" << mode;
      nir_validate_shader(b.shader, "after forward_merge_loads cmat_call");
      ralloc_free(b.shader);
   }
}

/* An unreachable `if (cond)` inside a reachable loop may reference a uniform
 * `cond` defined in a sibling `if` outside the loop. unswitch_uniform_ifs()
 * must verify dominance against the target loop's preheader and skip
 * unreachable candidates instead of hoisting a non-dominating def into the
 * reachable preheader. */
TEST(FeatureMatchingOpts, UnrollRuntimeLoopsUnswitchRejectsNonDominatingDeadCond)
{
   nir_builder b = make_compute("unswitch-non-dominating-dead-cond");
   nir_def *gate = nir_ine_imm(&b, load_push_u32(&b, 0), 0);
   nir_def *n = load_push_u32(&b, 4);
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_def *sibling_val = NULL;
   nir_push_if(&b, gate);
   {
      sibling_val = load_push_u32(&b, 8);
      store_global_ex(&b, sibling_val, base, 4);
   }
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_push_if(&b, nir_uge(&b, tid, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Keep the loop side-effectful so nir_opt_dead_cf cannot delete the
       * unswitched `if` after unswitch_uniform_ifs() hoists it into the
       * reachable preheader. */
      store_global_ex(&b, tid, base, 4);

      /* Both arms break, making the following merge block and `if` unreachable
       * while keeping the loop itself reachable. */
      nir_push_if(&b, gate);
      nir_jump(&b, nir_jump_break);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *dead_cond = nir_ine_imm(&b, sibling_val, 0);
      nir_push_if(&b, dead_cond);
      {
         nir_def *t0 = nir_iadd_imm(&b, tid, 1);
         nir_def *t1 = nir_imul_imm(&b, t0, 3);
         nir_def *t2 = nir_iadd(&b, t1, n);
         nir_def *t3 = nir_ior_imm(&b, t2, 7);
         store_global_ex(&b, t3, base, 4);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *e0 = nir_iadd_imm(&b, tid, 2);
         nir_def *e1 = nir_imul_imm(&b, e0, 5);
         nir_def *e2 = nir_iadd(&b, e1, n);
         nir_def *e3 = nir_ior_imm(&b, e2, 11);
         store_global_ex(&b, e3, base, 4);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before unswitch non-dominating dead cond");
   EXPECT_FALSE(agx_nir_unroll_runtime_loops(b.shader, 4, 256, NULL));
   nir_validate_shader(b.shader, "after unswitch non-dominating dead cond");
   ralloc_free(b.shader);
}

/* An unreachable block after a no-exit inner loop inside a reachable read-only
 * loop may load from an address defined in a sibling `if` outside the loop.
 * agx_nir_hoist_readonly_loop_loads() must verify dominance against the
 * preheader and skip unreachable blocks instead of hoisting a non-dominating
 * address into the reachable preheader. */
TEST(FeatureMatchingOpts, HoistReadonlyLoopLoadsRejectsNonDominatingDeadLoad)
{
   nir_builder b = make_compute("hoist-readonly-non-dominating-dead-load");
   nir_def *gate = nir_ine_imm(&b, load_push_u32(&b, 0), 0);
   nir_def *n = load_push_u32(&b, 4);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *sibling_addr = NULL;
   nir_push_if(&b, gate);
   {
      sibling_addr = load_preamble_base(&b, 1, 64, 0);
   }
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, nir_loop_predecessor_block(loop), zero);

      nir_push_if(&b, nir_uge(&b, &iv->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* No-exit inner loop makes the subsequent top-level block unreachable
       * while keeping the outer loop reachable and single-break. */
      nir_loop *inner_inf = nir_push_loop(&b);
      nir_pop_loop(&b, inner_inf);

      nir_def *val = load_global_ex(&b, 1, 32, sibling_addr, 4);
      nir_def *next = nir_iadd(&b, &iv->def, val);
      nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor), next);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &iv->instr);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before hoist non-dominating dead load");
   EXPECT_FALSE(agx_nir_hoist_readonly_loop_loads(b.shader));
   nir_validate_shader(b.shader, "after hoist non-dominating dead load");
   ralloc_free(b.shader);
}

/* A loop whose preheader ends in a jump (e.g. `break`) is dead. Unswitching
 * must not insert instructions or `if` nodes after a jump-terminated
 * preheader. */
TEST(FeatureMatchingOpts, UnrollRuntimeLoopsUnswitchRejectsJumpPreheader)
{
   nir_builder b = make_compute("unswitch-jump-preheader");
   nir_def *ucond = nir_ine_imm(&b, load_push_u32(&b, 0), 0);
   nir_def *n = load_push_u32(&b, 4);
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_jump(&b, nir_jump_break);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_push_if(&b, nir_uge(&b, tid, n));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_push_if(&b, ucond);
         {
            nir_def *t0 = nir_iadd_imm(&b, tid, 1);
            nir_def *t1 = nir_imul_imm(&b, t0, 3);
            nir_def *t2 = nir_iadd(&b, t1, n);
            nir_def *t3 = nir_ior_imm(&b, t2, 7);
            store_global_ex(&b, t3, base, 4);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *e0 = nir_iadd_imm(&b, tid, 2);
            nir_def *e1 = nir_imul_imm(&b, e0, 5);
            nir_def *e2 = nir_iadd(&b, e1, n);
            nir_def *e3 = nir_ior_imm(&b, e2, 11);
            store_global_ex(&b, e3, base, 4);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);
   }
   nir_pop_loop(&b, outer);

   nir_validate_shader(b.shader, "before unswitch jump preheader");
   EXPECT_FALSE(agx_nir_unroll_runtime_loops(b.shader, 4, 256, NULL));
   nir_validate_shader(b.shader, "after unswitch jump preheader");
   ralloc_free(b.shader);
}

/* agx_nir_hoist_readonly_loop_loads() must not hoist a global load out of a
 * dead loop past a jump-terminated preheader (which would place the load
 * before `return` and execute it unconditionally). */
TEST(FeatureMatchingOpts, HoistReadonlyLoopLoadsRejectsJumpPreheader)
{
   nir_builder b = make_compute("hoist-readonly-jump-preheader");
   nir_def *src = load_preamble_base(&b, 1, 64, 0);
   nir_def *n = load_push_u32(&b, 0);
   nir_def *tid = nir_load_local_invocation_index(&b);

   nir_jump(&b, nir_jump_return);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_def *val = load_global_ex(&b, 1, 32, src, 4);
      nir_push_if(&b, nir_uge(&b, nir_iadd(&b, tid, val), n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before hoist jump preheader");
   EXPECT_FALSE(agx_nir_hoist_readonly_loop_loads(b.shader));
   nir_validate_shader(b.shader, "after hoist jump preheader");
   ralloc_free(b.shader);
}

/* Volatile/atomic/coherent loads must never be hoisted as loop-invariant
 * conditions by unswitch_uniform_ifs() or by agx_nir_hoist_readonly_loop_loads(). */
TEST(FeatureMatchingOpts, UnrollAndHoistRejectVolatileAndAtomicLoads)
{
   /* Case 1: header_invariant() must not hoist an ACCESS_ATOMIC bound load
    * into the preheader even if ACCESS_CAN_REORDER is set. */
   {
      nir_builder b = make_compute("unroll-atomic-header-bound");
      nir_def *src = load_preamble_base(&b, 1, 64, 0);
      nir_def *dst = load_preamble_base(&b, 1, 64, 8);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_phi_instr *iv = nir_phi_instr_create(b.shader);
         nir_def_init(&iv->instr, &iv->def, 1, 32);
         nir_phi_instr_add_src(iv, nir_loop_predecessor_block(loop), zero);

         nir_def *bound = nir_load_global_constant(&b, 1, 32, src);
         nir_intrinsic_instr *bintr = nir_def_as_intrinsic(bound);
         nir_intrinsic_set_align(bintr, 4, 0);
         nir_intrinsic_set_access(
            bintr, (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_ATOMIC));

         nir_push_if(&b, nir_uge(&b, &iv->def, bound));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *addr = nir_iadd(&b, dst, nir_u2u64(&b, nir_ishl_imm(&b, &iv->def, 2)));
         store_global_ex(&b, &iv->def, addr, 4);

         nir_def *next = nir_iadd_imm(&b, &iv->def, 1);
         nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor), next);
         nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                          &iv->instr);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before unroll atomic header bound");
      EXPECT_FALSE(agx_nir_unroll_runtime_loops(b.shader, 4, 256, NULL));
      EXPECT_EQ(count_in_loops(b.shader, nir_intrinsic_load_global_constant), 1u);
      nir_validate_shader(b.shader, "after unroll atomic header bound");
      ralloc_free(b.shader);
   }

   /* Case 2: agx_nir_hoist_readonly_loop_loads() must not hoist ACCESS_ATOMIC
    * global loads out of a read-only loop. */
   {
      nir_builder b = make_compute("hoist-readonly-atomic-load");
      nir_def *src = load_preamble_base(&b, 1, 64, 0);
      nir_def *n = load_push_u32(&b, 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_phi_instr *iv = nir_phi_instr_create(b.shader);
         nir_def_init(&iv->instr, &iv->def, 1, 32);
         nir_phi_instr_add_src(iv, nir_loop_predecessor_block(loop), zero);

         nir_def *val = load_global_ex(&b, 1, 32, src, 4, ACCESS_ATOMIC);
         nir_push_if(&b, nir_uge(&b, nir_iadd(&b, &iv->def, val), n));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *next = nir_iadd_imm(&b, &iv->def, 1);
         nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor), next);
         nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                          &iv->instr);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "before hoist atomic load");
      EXPECT_FALSE(agx_nir_hoist_readonly_loop_loads(b.shader));
      nir_validate_shader(b.shader, "after hoist atomic load");
      ralloc_free(b.shader);
   }
}

/* Loops whose preheader is unreachable (e.g. after a no-exit loop) must not
 * be transformed by runtime unrolling or readonly loop-load hoisting. */
TEST(FeatureMatchingOpts, UnrollAndHoistRejectUnreachablePreheader)
{
   nir_builder b = make_compute("unroll-unreachable-preheader");
   nir_def *src = load_preamble_base(&b, 1, 64, 0);
   nir_def *n = load_push_u32(&b, 0);
   nir_def *zero = nir_imm_int(&b, 0);

   /* No-exit loop makes the following block unreachable without ending in a
    * jump. */
   nir_loop *inf = nir_push_loop(&b);
   nir_pop_loop(&b, inf);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_phi_instr *iv = nir_phi_instr_create(b.shader);
      nir_def_init(&iv->instr, &iv->def, 1, 32);
      nir_phi_instr_add_src(iv, nir_loop_predecessor_block(loop), zero);

      nir_def *val = load_global_ex(&b, 1, 32, src, 4);
      nir_push_if(&b, nir_uge(&b, &iv->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *next = nir_iadd(&b, &iv->def, val);
      (void)next;
      nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor),
                            nir_iadd_imm(&b, &iv->def, 1));
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &iv->instr);
   }
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before unreachable preheader");
   EXPECT_FALSE(agx_nir_hoist_readonly_loop_loads(b.shader));
   EXPECT_FALSE(agx_nir_unroll_runtime_loops(b.shader, 4, 256, NULL));
   nir_validate_shader(b.shader, "after unreachable preheader");
   ralloc_free(b.shader);
}

/* agx_nir_opt_forward_merge_loads must skip unreachable blocks rather than
 * mutating IR after a non-terminating loop. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsSkipsUnreachableBlock)
{
   nir_builder b = make_compute("forward-merge-unreachable");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *x = nir_load_local_invocation_index(&b);

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_store_agx(&b, x, base, x, .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_loop(&b, loop);

   /* Unreachable after the no-exit loop. */
   nir_store_agx(&b, nir_imm_int(&b, 42), base, x,
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *ld = nir_load_agx(&b, 1, 32, base, x,
                              .format = PIPE_FORMAT_R32_UINT);
   nir_store_agx(&b, ld, base, nir_iadd_imm(&b, x, 1),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before forward_merge_loads unreachable");
   EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader));
   nir_validate_shader(b.shader, "after forward_merge_loads unreachable");
   ralloc_free(b.shader);
}

/* Volatile, coherent, or atomic load_constant_agx must not be wrapped behind
 * a newly introduced guard branch. */
TEST(FeatureMatchingOpts, GuardSelectedLoadsRejectsVolatileLoadConstant)
{
   const enum gl_access_qualifier bad_flags[] = {
      ACCESS_VOLATILE,
      ACCESS_COHERENT,
      ACCESS_ATOMIC,
   };

   for (enum gl_access_qualifier flag : bad_flags) {
      nir_builder b = make_compute("guard-selected-volatile-const");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_iadd_imm(&b, x, 1);
      nir_def *base_val = nir_iadd_imm(&b, x, 100);
      nir_def *fallback = nir_imm_int(&b, 0);

      nir_def *l1 = nir_load_constant_agx(&b, 1, 32, base, x,
                                          .access = flag,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_def *l2 = nir_load_constant_agx(&b, 1, 32, base, y,
                                          .access = flag,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_def *c1 = nir_ult_imm(&b, l1, 16);
      nir_def *c2 = nir_ult_imm(&b, l2, 16);
      nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
      nir_def *root = nir_bcsel(&b, c2, sel1, fallback);
      nir_store_agx(&b, root, base, x, .format = PIPE_FORMAT_R32_UINT);

      nir_validate_shader(b.shader, "before guard_selected_loads const access");
      EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
      nir_validate_shader(b.shader, "after guard_selected_loads const access");
      ralloc_free(b.shader);
   }
}

/* Volatile, coherent, or atomic load_agx must not be wrapped behind a guard
 * branch even if ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE are also present. */
TEST(FeatureMatchingOpts, GuardSelectedLoadsRejectsVolatileAtomicCoherentLoadAgx)
{
   const enum gl_access_qualifier bad_flags[] = {
      ACCESS_VOLATILE,
      ACCESS_COHERENT,
      ACCESS_ATOMIC,
   };

   for (enum gl_access_qualifier flag : bad_flags) {
      nir_builder b = make_compute("guard-selected-volatile-agx");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_iadd_imm(&b, x, 1);
      nir_def *base_val = nir_iadd_imm(&b, x, 100);
      nir_def *fallback = nir_imm_int(&b, 0);

      enum gl_access_qualifier acc = (enum gl_access_qualifier)(
         ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE | flag);
      nir_def *l1 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *l2 = nir_load_agx(&b, 1, 32, base, y, .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *c1 = nir_ult_imm(&b, l1, 16);
      nir_def *c2 = nir_ult_imm(&b, l2, 16);
      nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
      nir_def *root = nir_bcsel(&b, c2, sel1, fallback);
      nir_store_agx(&b, root, base, x, .format = PIPE_FORMAT_R32_UINT);

      nir_validate_shader(b.shader, "before guard_selected_loads agx access");
      EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
      nir_validate_shader(b.shader, "after guard_selected_loads agx access");
      ralloc_free(b.shader);
   }
}

/* Unreachable blocks (e.g. after a no-exit loop) must not be rewritten by
 * agx_nir_opt_guard_selected_loads(). */
TEST(FeatureMatchingOpts, GuardSelectedLoadsSkipsUnreachableBlock)
{
   nir_builder b = make_compute("guard-selected-unreachable-block");
   nir_def *base = load_preamble_base(&b, 1, 64, 0);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *y = nir_iadd_imm(&b, x, 1);
   nir_def *base_val = nir_iadd_imm(&b, x, 100);
   nir_def *fallback = nir_imm_int(&b, 0);

   nir_loop *inf = nir_push_loop(&b);
   nir_pop_loop(&b, inf);

   enum gl_access_qualifier acc =
      (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   nir_def *l1 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                              .format = PIPE_FORMAT_R32_UINT);
   nir_def *l2 = nir_load_agx(&b, 1, 32, base, y, .access = acc,
                              .format = PIPE_FORMAT_R32_UINT);
   nir_def *c1 = nir_ult_imm(&b, l1, 16);
   nir_def *c2 = nir_ult_imm(&b, l2, 16);
   nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
   nir_def *root = nir_bcsel(&b, c2, sel1, fallback);
   nir_store_agx(&b, root, base, x, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before guard_selected_loads unreachable");
   EXPECT_FALSE(agx_nir_opt_guard_selected_loads(b.shader));
   nir_validate_shader(b.shader, "after guard_selected_loads unreachable");
   ralloc_free(b.shader);
}

/* Non-buffer 64-bit descriptors at 16-byte-aligned static-set offsets (such as
 * VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, which is an 8-byte GPU VA
 * with no trailing size dword and carries neither ACCESS_BUFFER_DESCRIPTOR_AGX
 * nor ACCESS_BUFFER_BINDING_AGX) must never promote to AGX3_UNIFORM_DMA_BUFFER;
 * otherwise hk_g17p_dma_buffer_in() reads size == 0 from trailing padding and
 * redirects BVH loads to AGX_ZERO_PAGE_ADDRESS. Buffer descriptors tagged with
 * ACCESS_BUFFER_BINDING_AGX at the same offset still promote. */
TEST(FeatureMatchingOpts, UniformDmaBufferRequiresBufferDescriptorAccess)
{
   for (int tagged = 0; tagged < 2; ++tagged) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options,
         tagged ? "agx3-dma-tagged-buf-desc" : "agx3-dma-untagged-as-desc");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *set0 = nir_load_preamble(&b, 1, 64, .base = 4);
      enum gl_access_qualifier acc = (enum gl_access_qualifier)(
         ACCESS_CAN_SPECULATE | (tagged ? ACCESS_BUFFER_BINDING_AGX : 0));
      nir_def *desc = nir_load_global_constant(
         &b, tagged ? 4 : 2, 32, nir_iadd_imm(&b, set0, 32),
         .access = acc, .align_mul = 16);
      nir_def *addr = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                             nir_channel(&b, desc, 1));
      nir_def *hdr = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, addr, 0x20),
         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                         ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .align_mul = 4);
      nir_def *x = nir_u2f32(&b, hdr);
      nir_def *pos[4] = {x, nir_imm_float(&b, 0.0f),
                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, pos[c], nir_imm_intN_t(&b, c, 16));
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G16G;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_set_mask = 1;
      key.g17p_dma_static_set_mask = 1;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      bool has_buf_dma = false;
      for (unsigned i = 0; i < part.info.agx3_uniform_dma_count; ++i)
         has_buf_dma |=
            part.info.agx3_uniform_dma[i].source == AGX3_UNIFORM_DMA_BUFFER;
      EXPECT_EQ(has_buf_dma, tagged != 0) << "tagged=" << tagged;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Verify that G18G (AGX3C + emit_agx3d) runs agx_nir_opt_forward_merge_loads
 * and agx_nir_opt_guard_selected_loads cleanly during agx_compile_shader_nir
 * with zero scratch and eliminates store->load round-trips. */
TEST(FeatureMatchingOpts, ForwardMergeAndGuardSelectedLoadsG18GCompile)
{
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.emit_agx3d = true;
   key.no_preamble = true;

   /* 1. Forward store->load merge on G18G: non-coherent store->load shrinks
    *    strictly below a coherent store->load that cannot be forwarded. */
   {
      auto compile_store_reload = [&](enum gl_access_qualifier acc) -> unsigned {
         nir_builder b = make_compute("g18g-forward-merge-compile");
         nir_def *base = load_preamble_base(&b, 1, 64, 0);
         nir_def *out = load_preamble_base(&b, 1, 64, 4);
         nir_def *x = nir_load_local_invocation_index(&b);
         nir_def *v = nir_iadd_imm(&b, x, 7);

         nir_store_agx(&b, v, base, x, .access = acc,
                       .format = PIPE_FORMAT_R32_UINT);
         nir_def *ld1 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                     .format = PIPE_FORMAT_R32_UINT);
         nir_def *ld2 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                     .format = PIPE_FORMAT_R32_UINT);
         nir_store_agx(&b, nir_iadd(&b, ld1, ld2), out, x,
                       .format = PIPE_FORMAT_R32_UINT);

         agx_preprocess_nir(b.shader);
         struct agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_EQ(part.info.scratch_size, 0u);
         unsigned size = part.info.binary_size;
         free(part.binary);
         ralloc_free(b.shader);
         return size;
      };

      unsigned forwarded_size = compile_store_reload((enum gl_access_qualifier)0);
      unsigned coherent_size = compile_store_reload(ACCESS_COHERENT);
      EXPECT_LT(forwarded_size, coherent_size);
   }

   /* 2. Guarded selected loads on G18G compute compile cleanly to AGX3D with
    *    zero scratch after guarding + if_merge + divergence analysis. */
   {
      nir_builder b = make_compute("g18g-guard-selected-loads-compile");
      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *out = load_preamble_base(&b, 1, 64, 4);
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_iadd_imm(&b, x, 1);

      enum gl_access_qualifier acc =
         (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      nir_def *base_val = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                       .format = PIPE_FORMAT_R32_UINT);
      nir_def *fallback = nir_imm_int(&b, 0);
      nir_def *l1 = nir_load_agx(&b, 1, 32, base, y, .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *l2 = nir_load_agx(&b, 1, 32, base, nir_iadd_imm(&b, x, 2),
                                 .access = acc, .format = PIPE_FORMAT_R32_UINT);
      nir_def *c1 = nir_ult_imm(&b, l1, 16);
      nir_def *c2 = nir_ult_imm(&b, l2, 16);
      nir_def *sel1 = nir_bcsel(&b, c1, base_val, fallback);
      nir_def *root = nir_bcsel(&b, c2, sel1, fallback);
      nir_store_agx(&b, root, out, x, .format = PIPE_FORMAT_R32_UINT);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Verify that G18G runs agx_nir_opt_guard_selected_loads on non-helper,
 * non-internal fragment and vertex shaders and inserts the fallback guard. */
TEST(FeatureMatchingOpts, GuardSelectedLoadsG18GFragmentAndVertex)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options, "g18g-guard-selected-loads-gfx");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      if (stage == MESA_SHADER_FRAGMENT)
         b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *flag = load_preamble_base(&b, 1, 32, 4);
      nir_def *x = stage == MESA_SHADER_FRAGMENT
                      ? nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
                      : nir_load_vertex_id(&b);
      nir_def *y = nir_iadd_imm(&b, x, 1);

      enum gl_access_qualifier acc =
         (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      nir_def *base_val = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                       .format = PIPE_FORMAT_R32_UINT);
      nir_def *fallback = nir_imm_int(&b, 0);
      nir_def *l1 = nir_load_agx(&b, 1, 32, base, y, .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *l2 = nir_load_agx(&b, 1, 32, base, nir_iadd_imm(&b, x, 2),
                                 .access = acc, .format = PIPE_FORMAT_R32_UINT);
      /* Two selects sharing fallback so nir_opt_algebraic keeps a chain. */
      nir_def *sel0 = nir_bcsel(&b, nir_ine_imm(&b, flag, 0), base_val, fallback);
      nir_def *c1 = nir_ult_imm(&b, l1, 16);
      nir_def *c2 = nir_ult_imm(&b, l2, 16);
      nir_def *sel1 = nir_bcsel(&b, c1, sel0, fallback);
      nir_def *root = nir_bcsel(&b, c2, sel1, fallback);

      if (stage == MESA_SHADER_FRAGMENT) {
         nir_store_local_pixel_agx(&b, root, nir_imm_intN_t(&b, 0xff, 16),
                                   nir_undef(&b, 2, 16), .base = 0,
                                   .write_mask = 1,
                                   .format = PIPE_FORMAT_R32_UINT);
      } else {
         nir_store_uvs_agx(&b, root, nir_imm_intN_t(&b, 0, 16));
      }

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.emit_agx3d = true;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);

      unsigned ifs = 0;
      foreach_list_typed(nir_cf_node, node, node,
                         &nir_shader_get_entrypoint(b.shader)->body) {
         if (node->type == nir_cf_node_if)
            ++ifs;
      }
      EXPECT_GE(ifs, 1u);

      free(part.binary);
      ralloc_free(b.shader);
   }
}


/* Verify that AGX2 runs agx_nir_opt_forward_merge_loads and
 * agx_nir_opt_guard_selected_loads on non-helper, non-internal fragment and
 * vertex shaders and inserts the fallback guard. */
TEST(FeatureMatchingOpts, GuardSelectedLoadsAgx2FragmentAndVertex)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      nir_builder b = nir_builder_init_simple_shader(
         stage, &agx_nir_options, "agx2-guard-selected-loads-gfx");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      if (stage == MESA_SHADER_FRAGMENT)
         b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *flag = load_preamble_base(&b, 1, 32, 4);
      nir_def *x = stage == MESA_SHADER_FRAGMENT
                      ? nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
                      : nir_load_vertex_id(&b);
      nir_def *y = nir_iadd_imm(&b, x, 1);

      enum gl_access_qualifier acc =
         (enum gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      nir_def *base_val = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                       .format = PIPE_FORMAT_R32_UINT);
      nir_def *fallback = nir_imm_int(&b, 0);
      nir_def *l1 = nir_load_agx(&b, 1, 32, base, y, .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *l2 = nir_load_agx(&b, 1, 32, base, nir_iadd_imm(&b, x, 2),
                                 .access = acc,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *sel0 = nir_bcsel(&b, nir_ine_imm(&b, flag, 0), base_val, fallback);
      nir_def *c1 = nir_ult_imm(&b, l1, 16);
      nir_def *c2 = nir_ult_imm(&b, l2, 16);
      nir_def *sel1 = nir_bcsel(&b, c1, sel0, fallback);
      nir_def *root = nir_bcsel(&b, c2, sel1, fallback);

      if (stage == MESA_SHADER_FRAGMENT) {
         nir_store_local_pixel_agx(&b, root, nir_imm_intN_t(&b, 0xff, 16),
                                   nir_undef(&b, 2, 16), .base = 0,
                                   .write_mask = 1,
                                   .format = PIPE_FORMAT_R32_UINT);
      } else {
         nir_store_uvs_agx(&b, root, nir_imm_intN_t(&b, 0, 16));
      }

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G14G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);

      unsigned ifs = 0;
      foreach_list_typed(nir_cf_node, node, node,
                         &nir_shader_get_entrypoint(b.shader)->body) {
         if (node->type == nir_cf_node_if)
            ++ifs;
      }
      EXPECT_GE(ifs, 1u);

      free(part.binary);
      ralloc_free(b.shader);
   }
}


/* Verify that AGX2 fragment/vertex shaders run agx_nir_opt_forward_merge_loads
 * on non-coherent store->load round trips. */
TEST(FeatureMatchingOpts, ForwardMergeLoadsAgx2Fragment)
{
   auto compile_store_reload = [&](enum gl_access_qualifier acc) -> unsigned {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2-forward-merge-fs");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *base = load_preamble_base(&b, 1, 64, 0);
      nir_def *x = nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0));
      nir_def *v = nir_iadd_imm(&b, x, 7);

      nir_store_agx(&b, v, base, x, .access = acc,
                    .format = PIPE_FORMAT_R32_UINT);
      nir_def *ld1 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                  .format = PIPE_FORMAT_R32_UINT);
      nir_def *ld2 = nir_load_agx(&b, 1, 32, base, x, .access = acc,
                                  .format = PIPE_FORMAT_R32_UINT);
      nir_def *root = nir_iadd(&b, ld1, ld2);
      nir_store_local_pixel_agx(&b, root, nir_imm_intN_t(&b, 0xff, 16),
                                nir_undef(&b, 2, 16), .base = 0,
                                .write_mask = 1,
                                .format = PIPE_FORMAT_R32_UINT);

      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G14G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.scratch_size, 0u);
      unsigned size = part.info.binary_size;
      free(part.binary);
      ralloc_free(b.shader);
      return size;
   };

   unsigned forwarded_size = compile_store_reload((gl_access_qualifier)0);
   unsigned coherent_size = compile_store_reload(ACCESS_COHERENT);
   EXPECT_LT(forwarded_size, coherent_size);
}

/* G18G compute forms no constant program, so enabling g17p_uniform_dma lowers
 * constant-offset root/push loads into launch-time uniform DMA spans and packs
 * cleanly as AGX3D without leaving a main-shader root uniform dependency. */
TEST(AGX3FeatureMatchingOpts, G18gComputeUniformDmaLowersRootLoads)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   key.no_preamble = true;
   key.g17p_uniform_dma = true;
   key.g17p_dma_root = 0;
   key.reserved_preamble = 8;

   nir_builder b = make_compute("g18g-uniform-dma-cs");
   nir_def *root = load_preamble_base(&b, 1, 64, 0);
   nir_def *out = load_preamble_base(&b, 1, 64, 4);
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *push = nir_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, root, 768), .align_mul = 4);
   nir_store_agx(&b, nir_iadd(&b, idx, push), out, idx,
                 .format = PIPE_FORMAT_R32_UINT);

   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_FALSE(part.info.has_preamble);
   EXPECT_GT(part.info.binary_size, 0u);
   ASSERT_EQ(part.info.agx3_uniform_dma_count, 1u);
   EXPECT_EQ(part.info.agx3_uniform_dma[0].source, AGX3_UNIFORM_DMA_POINTER);
   EXPECT_EQ(part.info.agx3_uniform_dma[0].offset_B, 768u);
   EXPECT_EQ(part.info.agx3_uniform_dma[0].halfs, 2u);
   EXPECT_TRUE(part.info.agx3_root_uniform_usage_valid);
   EXPECT_FALSE(part.info.agx3_main_uses_root_uniform);
   free(part.binary);
   ralloc_free(b.shader);
}

/* G18G graphics stages (VS and FS) form no constant program, so enabling
 * g17p_uniform_dma lowers constant-offset root/push and static-set UBO loads
 * into launch-time uniform DMA spans and packs cleanly as AGX3D without
 * leaving a main-shader root uniform dependency. */
TEST(AGX3FeatureMatchingOpts, G18gGraphicsUniformDmaLowersRootAndStaticUboLoads)
{
   /* 1. Hardware vertex shader reading push constant + static set 0 UBO. */
   {
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.emit_agx3d = true;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      key.g17p_dma_set_mask = 1u;
      key.g17p_dma_static_set_mask = 1u;
      key.reserved_preamble = 8;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "g18g-uniform-dma-vs");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = VARYING_BIT_POS;

      nir_def *root = load_preamble_base(&b, 1, 64, 0);
      nir_def *push = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, root, 768), .align_mul = 4);
      nir_def *ubo_ptr = buffer_addr(&b, nir_imm_int(&b, 0), 4);
      nir_def *ubo_val = nir_load_global_constant(&b, 1, 32, ubo_ptr, .align_mul = 4);
      nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_def *vx = nir_fadd(&b, vid, nir_fadd(&b, push, ubo_val));
      nir_def *pos[4] = {vx, push, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)};
      for (unsigned c = 0; c < 4; ++c)
         nir_store_uvs_agx(&b, pos[c], nir_imm_intN_t(&b, c, 16));

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_FALSE(part.info.has_preamble);
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      ASSERT_EQ(part.info.agx3_uniform_dma_count, 2u);
      bool saw_root_push = false, saw_static_ubo = false;
      for (unsigned i = 0; i < part.info.agx3_uniform_dma_count; ++i) {
         const struct agx3_uniform_dma_span *sp = &part.info.agx3_uniform_dma[i];
         if (sp->source == AGX3_UNIFORM_DMA_POINTER && sp->pointer == 0 &&
             sp->offset_B == 768u && sp->halfs == 2u)
            saw_root_push = true;
         if (sp->source == AGX3_UNIFORM_DMA_BUFFER && sp->pointer == 4 &&
             sp->descriptor_B == 0u && sp->offset_B == 0u && sp->halfs == 2u)
            saw_static_ubo = true;
      }
      EXPECT_TRUE(saw_root_push);
      EXPECT_TRUE(saw_static_ubo);
      EXPECT_TRUE(part.info.agx3_root_uniform_usage_valid);
      EXPECT_FALSE(part.info.agx3_main_uses_root_uniform);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Fragment shader reading push constant + static set 0 UBO. */
   {
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G18G;
      key.dev.emit_agx3d = true;
      key.no_preamble = true;
      key.no_stop = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = AGX_ABI_FUNI_ROOT;
      key.g17p_dma_set_mask = 1u;
      key.g17p_dma_static_set_mask = 1u;
      key.reserved_preamble = AGX_ABI_FUNI_ROOT + 8;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "g18g-uniform-dma-fs");
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

      nir_def *root = load_preamble_base(&b, 1, 64, AGX_ABI_FUNI_ROOT);
      nir_def *push = nir_load_global_constant(
         &b, 4, 32, nir_iadd_imm(&b, root, 768), .align_mul = 4);
      nir_def *ubo_ptr = buffer_addr(&b, nir_imm_int(&b, 0), AGX_ABI_FUNI_ROOT + 4);
      nir_def *ubo_val = nir_load_global_constant(&b, 4, 32, ubo_ptr, .align_mul = 4);
      nir_export_agx(&b, nir_fadd(&b, push, ubo_val), .base = 0);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_FALSE(part.info.has_preamble);
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      ASSERT_EQ(part.info.agx3_uniform_dma_count, 2u);
      bool saw_root_push = false, saw_static_ubo = false;
      for (unsigned i = 0; i < part.info.agx3_uniform_dma_count; ++i) {
         const struct agx3_uniform_dma_span *sp = &part.info.agx3_uniform_dma[i];
         if (sp->source == AGX3_UNIFORM_DMA_POINTER &&
             sp->pointer == AGX_ABI_FUNI_ROOT &&
             sp->offset_B == 768u && sp->halfs == 8u)
            saw_root_push = true;
         if (sp->source == AGX3_UNIFORM_DMA_BUFFER &&
             sp->pointer == AGX_ABI_FUNI_ROOT + 4 &&
             sp->descriptor_B == 0u && sp->offset_B == 0u && sp->halfs == 8u)
            saw_static_ubo = true;
      }
      EXPECT_TRUE(saw_root_push);
      EXPECT_TRUE(saw_static_ubo);
      EXPECT_TRUE(part.info.agx3_root_uniform_usage_valid);
      EXPECT_FALSE(part.info.agx3_main_uses_root_uniform);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Repeated one-armed sibling uniform ifs guarding loads inside a nested loop
 * unswitch out of the outer loop, and agx_nir_hoist_readonly_loop_loads()
 * hoists > 16 dwords of nested invariant loads out of BOTH unswitched copies
 * without charging uniform load_global_constant against the divergent budget. */
TEST(FeatureMatchingOpts, UnswitchRepeatedLoadUniformIfAndHoistNestedLoads)
{
   nir_builder b = make_compute("unswitch-repeated-load-if-nested-hoist");
   nir_def *nblocks = load_push_u32(&b, 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *q_base = load_preamble_base(&b, 1, 64, 8);
   nir_def *w_base = load_preamble_base(&b, 1, 64, 16);
   nir_def *c_base = load_preamble_base(&b, 1, 64, 24);
   nir_def *out_base = load_preamble_base(&b, 1, 64, 32);

   nir_variable *accv = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *blkv = nir_local_variable_create(b.impl, glsl_uint_type(), "blk");
   nir_store_var(&b, accv, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, blkv, nir_imm_int(&b, 0), 1);

   nir_if *enter = nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 0), nblocks));
   {
      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *blk = nir_load_var(&b, blkv);

         nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
         nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *j = nir_load_var(&b, jv);
            nir_def *cand_off = nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, blk, 4), j), 7);
            nir_def *flags = load_push_u32(&b, 4);
            nir_def *use_weights = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
            nir_def *acc = nir_load_var(&b, accv);

            for (unsigned k = 0; k < 8; ++k) {
               nir_def *q_addr = nir_iadd(
                  &b, q_base,
                  nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 7), k * 16)));
               nir_def *qv = load_global_ex(&b, 4, 32, q_addr, 16);

               nir_variable *wv =
                  nir_local_variable_create(b.impl, glsl_vec4_type(), "wv");
               nir_store_var(&b, wv, nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f), 0xf);
               nir_if *nif = nir_push_if(&b, use_weights);
               {
                  nir_def *w_addr = nir_iadd(
                     &b, w_base,
                     nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, gid, 15), 7),
                                                k * 16)));
                  nir_store_var(&b, wv, load_global_ex(&b, 4, 32, w_addr, 16), 0xf);
               }
               nir_pop_if(&b, nif);

               nir_def *c_addr = nir_iadd(
                  &b, c_base, nir_u2u64(&b, nir_iadd_imm(&b, cand_off, k * 16)));
               nir_def *cv = load_global_ex(&b, 4, 32, c_addr, 16);
               nir_def *d = nir_fmul(&b, nir_fsub(&b, qv, cv), nir_load_var(&b, wv));
               for (unsigned c = 0; c < 4; ++c)
                  acc = nir_ffma(&b, nir_channel(&b, d, c), nir_channel(&b, d, c), acc);
            }

            nir_store_var(&b, accv, acc, 1);
            nir_def *next_j = nir_iadd_imm(&b, j, 1);
            nir_store_var(&b, jv, next_j, 1);
            nir_break_if(&b, nir_uge_imm(&b, next_j, 16));
         }
         nir_pop_loop(&b, inner);
         nir_def *next_blk = nir_iadd_imm(&b, blk, 1);
         nir_store_var(&b, blkv, next_blk, 1);
         nir_break_if(&b, nir_uge(&b, next_blk, nblocks));
      }
      nir_pop_loop(&b, outer);
   }
   nir_pop_if(&b, enter);

   store_global_ex(&b, nir_load_var(&b, accv),
                   nir_iadd(&b, out_base, nir_u2u64(&b, nir_ishl_imm(&b, gid, 2))), 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "before unswitch-repeated-load-if");

   ASSERT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after unswitch-repeated-load-if");

   /* The outer loop inside `enter->then_list` should be wrapped by the
    * unswitched `if (use_weights)`. */
   unsigned nested_unswitched_ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &enter->then_list) {
      if (node->type == nir_cf_node_if)
         nested_unswitched_ifs++;
   }
   EXPECT_EQ(nested_unswitched_ifs, 1u);

   ASSERT_TRUE(agx_nir_hoist_readonly_loop_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after hoist-nested-loads");

   /* Every query load (8x vec4 = 32 dw) in both arms and every weight load
    * (8x vec4 = 32 dw) in the taken arm must hoist out of both loops (24
    * hoisted vec4 loads total outside loops), leaving only the 8 candidate
    * loads inside each unswitched inner loop (16 total). */
   unsigned outside_loads = 0;
   nir_foreach_block(block, b.impl) {
      bool in_loop = false;
      for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
         if (p->type == nir_cf_node_loop) {
            in_loop = true;
            break;
         }
      }
      if (in_loop)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_global)
            outside_loads++;
      }
   }
   EXPECT_EQ(outside_loads, 24u);
   EXPECT_EQ(count_in_loops(b.shader, nir_intrinsic_load_global), 16u);
   ralloc_free(b.shader);
}

/* Negative tests for repeated-sibling unswitching and single-level hoisting:
 * 1. Repeated uniform one-armed ifs without memory loads must not unswitch.
 * 2. Repeated divergent one-armed ifs with memory loads must not unswitch.
 * 3. Single-level (non-nested) read-only loops stay capped at 16 dwords. */
TEST(FeatureMatchingOpts, UnswitchAndNestedHoistNegativeGuards)
{
   /* Case 1: pure ALU repeated sibling uniform ifs (no memory loads). */
   {
      nir_builder b = make_compute("unswitch-no-loads-neg");
      nir_def *n = load_push_u32(&b, 0);
      nir_def *flag = nir_ine_imm(&b, load_push_u32(&b, 4), 0);
      nir_def *out = load_preamble_base(&b, 1, 64, 8);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *av = nir_local_variable_create(b.impl, glsl_uint_type(), "a");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, av, nir_imm_int(&b, 1), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_break_if(&b, nir_uge(&b, i, n));
         for (unsigned k = 0; k < 3; ++k) {
            nir_if *nif = nir_push_if(&b, flag);
            nir_store_var(&b, av, nir_iadd_imm(&b, nir_load_var(&b, av), k + 1), 1);
            nir_pop_if(&b, nif);
         }
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, loop);
      store_global_ex(&b, nir_load_var(&b, av), out, 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);

      agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL);
      /* Pure ALU repeated sibling ifs must never unswitch `flag` to top level. */
      unsigned top_ifs_on_flag = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if &&
             nir_cf_node_as_if(node)->condition.ssa == flag)
            top_ifs_on_flag++;
      }
      EXPECT_EQ(top_ifs_on_flag, 0u);
      ralloc_free(b.shader);
   }

   /* Case 2: divergent repeated sibling ifs guarding memory loads. */
   {
      nir_builder b = make_compute("unswitch-divergent-loads-neg");
      nir_def *n = load_push_u32(&b, 0);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
      nir_def *src = load_preamble_base(&b, 1, 64, 8);
      nir_def *out = load_preamble_base(&b, 1, 64, 16);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *av = nir_local_variable_create(b.impl, glsl_uint_type(), "a");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, av, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_break_if(&b, nir_uge(&b, i, n));
         for (unsigned k = 0; k < 3; ++k) {
            nir_if *nif = nir_push_if(&b, cond);
            nir_def *v = load_global_ex(&b, 1, 32, nir_iadd_imm(&b, src, k * 4), 4);
            nir_store_var(&b, av, nir_iadd(&b, nir_load_var(&b, av), v), 1);
            nir_pop_if(&b, nif);
         }
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, loop);
      store_global_ex(&b, nir_load_var(&b, av), out, 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);

      agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL);
      /* Divergent condition must never be hoisted as a top-level if. */
      unsigned top_ifs_on_cond = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if &&
             nir_cf_node_as_if(node)->condition.ssa == cond)
            top_ifs_on_cond++;
      }
      EXPECT_EQ(top_ifs_on_cond, 0u);
      ralloc_free(b.shader);
   }

   /* Case 3: single-level loop stays capped at 16 dwords (4 of 6 vec4s). */
   {
      nir_builder b = make_compute("hoist-single-level-16dw-cap");
      nir_def *n = load_push_u32(&b, 0);
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *src = load_preamble_base(&b, 1, 64, 8);
      nir_def *out = load_preamble_base(&b, 1, 64, 16);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *av = nir_local_variable_create(b.impl, glsl_float_type(), "a");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, av, nir_imm_float(&b, 0.0f), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_def *acc = nir_load_var(&b, av);
         for (unsigned k = 0; k < 6; ++k) {
            nir_def *addr = nir_iadd(
               &b, src, nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 7), k * 16)));
            nir_def *v = load_global_ex(&b, 4, 32, addr, 16);
            acc = nir_fadd(&b, acc, nir_channel(&b, v, 0));
         }
         nir_store_var(&b, av, acc, 1);
         nir_def *next_i = nir_iadd_imm(&b, i, 1);
         nir_store_var(&b, iv, next_i, 1);
         nir_break_if(&b, nir_uge(&b, next_i, n));
      }
      nir_pop_loop(&b, loop);
      store_global_ex(&b, nir_load_var(&b, av), out, 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);

      ASSERT_TRUE(agx_nir_hoist_readonly_loop_loads(b.shader));
      nir_validate_shader(b.shader, "single-level-16dw-cap");
      /* 4 vec4s (16 dwords) hoist; 2 vec4s remain in the single-level loop. */
      EXPECT_EQ(count_in_loops(b.shader, nir_intrinsic_load_global), 2u);
      ralloc_free(b.shader);
   }
}

/* Pressure check for nested non-texture read-only load hoisting:
 * - Low live pressure (1 accumulator, desc_search shape) keeps the full
 *   64-dword budget (all 24 vec4s hoisted outside loops across both arms).
 * - High live pressure (16 / 32 live accumulators) scales the extra nested
 *   allowance back to the baseline 16 dwords per arm (8 vec4s hoisted total),
 *   preventing register spills and occupancy drops across AGX2/AGX3C/AGX3D.
 * - Nested texture loops stay strictly capped at 16 dwords per arm regardless
 *   of live pressure. */
TEST(FeatureMatchingOpts, NestedHoistAccumulatorPressureBounds)
{
   auto make_nested_acc_shader = [&](unsigned n_acc, bool with_tex) {
      nir_builder b = make_compute("nested-hoist-pressure");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *nblocks = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *use_weights =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
      nir_def *q_base = load_preamble_base(&b, 1, 64, 8);
      nir_def *w_base = load_preamble_base(&b, 1, 64, 16);
      nir_def *c_base = load_preamble_base(&b, 1, 64, 24);
      nir_def *out_base = load_preamble_base(&b, 1, 64, 32);
      nir_def *gid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      nir_variable *blkv = nir_local_variable_create(b.impl, glsl_uint_type(), "blk");
      nir_variable *jv = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
      nir_store_var(&b, blkv, nir_imm_int(&b, 0), 1);

      std::vector<nir_variable *> accs;
      for (unsigned a = 0; a < n_acc; ++a) {
         nir_variable *v = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_store_var(&b, v, nir_fadd_imm(&b, nir_u2f32(&b, gid), (float)(a + 1)), 1);
         accs.push_back(v);
      }

      nir_if *enter = nir_push_if(&b, nir_ine_imm(&b, nblocks, 0));
      {
         nir_loop *outer = nir_push_loop(&b);
         {
            nir_def *blk = nir_load_var(&b, blkv);
            nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
            nir_loop *inner = nir_push_loop(&b);
            {
               nir_def *j = nir_load_var(&b, jv);
               nir_def *cand_off =
                  nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, blk, 4), j), 7);

               nir_def *tex_scale = nir_imm_float(&b, 1.0f);
               if (with_tex) {
                  nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
                  tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
                  tex->op = nir_texop_txl;
                  tex->dest_type = nir_type_float32;
                  tex->coord_components = 2;
                  tex->texture_index = 0;
                  tex->sampler_index = 0;
                  nir_def *uv = nir_vec2(&b, nir_u2f32(&b, gid), nir_u2f32(&b, j));
                  tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
                  tex->src[1] = nir_tex_src_for_ssa(
                     nir_tex_src_lod, nir_imm_floatN_t(&b, 0.0f, 16));
                  nir_def_init(&tex->instr, &tex->def, 4, 32);
                  nir_builder_instr_insert(&b, &tex->instr);
                  tex_scale = nir_channel(&b, &tex->def, 0);
               }

               nir_def *dot_sum = nir_imm_float(&b, 0.0f);
               for (unsigned k = 0; k < 8; ++k) {
                  nir_def *q_addr = nir_iadd(
                     &b, q_base,
                     nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 7), k * 16)));
                  nir_def *qv = load_global_ex(&b, 4, 32, q_addr, 16);

                  nir_variable *wv = nir_local_variable_create(b.impl, glsl_vec4_type(), "wv");
                  nir_store_var(&b, wv, nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f), 0xf);
                  nir_if *nif = nir_push_if(&b, use_weights);
                  {
                     nir_def *w_addr = nir_iadd(
                        &b, w_base,
                        nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, gid, 15), 7),
                                                   k * 16)));
                     nir_store_var(&b, wv, load_global_ex(&b, 4, 32, w_addr, 16), 0xf);
                  }
                  nir_pop_if(&b, nif);

                  nir_def *c_addr = nir_iadd(
                     &b, c_base, nir_u2u64(&b, nir_iadd_imm(&b, cand_off, k * 16)));
                  nir_def *cv = load_global_ex(&b, 4, 32, c_addr, 16);
                  nir_def *d = nir_fmul(&b, nir_fsub(&b, qv, cv), nir_load_var(&b, wv));
                  for (unsigned c = 0; c < 4; ++c)
                     dot_sum = nir_ffma(&b, nir_channel(&b, d, c), nir_channel(&b, d, c), dot_sum);
               }

               dot_sum = nir_fmul(&b, dot_sum, tex_scale);
               for (unsigned a = 0; a < n_acc; ++a) {
                  nir_def *cur = nir_load_var(&b, accs[a]);
                  nir_def *coef = nir_imm_float(&b, 1.0f + 0.03125f * (float)a);
                  nir_store_var(&b, accs[a], nir_ffma(&b, dot_sum, coef, cur), 1);
               }

               nir_def *next_j = nir_iadd_imm(&b, j, 1);
               nir_store_var(&b, jv, next_j, 1);
               nir_break_if(&b, nir_uge_imm(&b, next_j, 16));
            }
            nir_pop_loop(&b, inner);
            nir_def *next_blk = nir_iadd_imm(&b, blk, 1);
            nir_store_var(&b, blkv, next_blk, 1);
            nir_break_if(&b, nir_uge(&b, next_blk, nblocks));
         }
         nir_pop_loop(&b, outer);
      }
      nir_pop_if(&b, enter);

      for (unsigned a = 0; a < n_acc; ++a) {
         nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, gid, 6), a * 4));
         store_global_ex(&b, nir_load_var(&b, accs[a]), nir_iadd(&b, out_base, off), 4);
      }

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      agx_preprocess_nir(b.shader);
      return b.shader;
   };

   struct case_expect {
      bool with_tex;
      unsigned n_acc;
      unsigned expected_moved;
      unsigned expected_in_loop;
      unsigned max_gprs_agx3d;
   } cases[] = {
      {false, 1u, 24u, 16u, 168u},
      {false, 16u, 8u, 32u, 136u},
      {false, 32u, 8u, 32u, 168u},
      {true, 8u, 8u, 32u, 128u},
   };

   struct target_cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool emit_agx3d;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const auto &c : cases) {
      nir_shader *ns = make_nested_acc_shader(c.n_acc, c.with_tex);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(ns, 8, 320, NULL));
      NIR_PASS(_, ns, nir_opt_dead_cf);
      NIR_PASS(_, ns, nir_opt_cse);
      NIR_PASS(_, ns, nir_opt_dce);
      ASSERT_TRUE(agx_nir_hoist_readonly_loop_loads(ns));
      NIR_PASS(_, ns, nir_opt_dce);
      nir_validate_shader(ns, "nested-hoist-pressure");

      unsigned outside = 0;
      nir_function_impl *impl = nir_shader_get_entrypoint(ns);
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent)
            if (p->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         if (in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global)
               outside++;
         }
      }
      EXPECT_EQ(outside, c.expected_moved)
         << "tex=" << c.with_tex << " acc=" << c.n_acc;
      EXPECT_EQ(count_in_loops(ns, nir_intrinsic_load_global),
                c.expected_in_loop)
         << "tex=" << c.with_tex << " acc=" << c.n_acc;
      ralloc_free(ns);

      for (const auto &t : targets) {
         nir_shader *s = make_nested_acc_shader(c.n_acc, c.with_tex);
         struct agx_shader_key key = {};
         key.dev.encoding = t.enc;
         key.dev.chip = t.chip;
         key.dev.emit_agx3d = t.emit_agx3d;
         key.dev.soft_fault = (t.enc != AGX_ISA_ENCODING_AGX2);
         key.no_preamble = (t.enc != AGX_ISA_ENCODING_AGX2);
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part))
            << "tex=" << c.with_tex << " acc=" << c.n_acc;
         EXPECT_EQ(part.info.stats.spills, 0u)
            << "tex=" << c.with_tex << " acc=" << c.n_acc;
         EXPECT_EQ(part.info.scratch_size, 0u)
            << "tex=" << c.with_tex << " acc=" << c.n_acc;
         if (t.emit_agx3d) {
            EXPECT_LE(part.info.stats.gprs, c.max_gprs_agx3d)
               << "tex=" << c.with_tex << " acc=" << c.n_acc;
         }
         free(part.binary);
         ralloc_free(s);
      }
   }
}
