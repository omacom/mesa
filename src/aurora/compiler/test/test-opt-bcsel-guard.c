/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Check the surviving operands as well as the number of selects. Swizzles,
 * overlapping guards and escapes can all make the wrong arm look cheaper.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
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

static void
test_nested_intra_block_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_nested");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *sum = nir_iadd(&b, inner, x);
   nir_def *outer = nir_bcsel(&b, cond, x, sum);

   nir_intrinsic_instr *store = nir_store_agx(
      &b, outer, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "nested");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(store->src[0].ssa == outer);
   CHECK(nir_def_as_alu(outer)->src[1].src.ssa == x);
   CHECK(nir_def_as_alu(outer)->src[2].src.ssa == sum);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == z);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == x);

   ralloc_free(b.shader);
}

static void
test_boolean_implication(nir_op op, bool value, bool const_then)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_implication");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *c1 = nir_ine_imm(&b, x, 0);
   nir_def *c2 = nir_ine_imm(&b, y, 0);

   /* Observe the sum only when guard == value. A constant arm with the
    * opposite value forces the other arm to be selected.
    */
   nir_def *guard;
   if (op == nir_op_bcsel) {
      nir_def *k = nir_imm_bool(&b, !value);
      guard = const_then ? nir_bcsel(&b, c1, k, c2) : nir_bcsel(&b, c1, c2, k);
   } else {
      guard = nir_build_alu2(&b, op, c1, c2);
   }

   nir_def *lhs = nir_bcsel(&b, c1, x, z);
   nir_def *rhs = nir_bcsel(&b, nir_inot(&b, c2), y, lhs);
   nir_def *sum = nir_iadd(&b, lhs, rhs);
   nir_def *outer =
      value ? nir_bcsel(&b, guard, sum, x) : nir_bcsel(&b, guard, x, sum);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, outer, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "implication");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == (op == nir_op_bcsel ? 2 : 1));
   CHECK(store->src[0].ssa == outer);
   CHECK(nir_def_as_alu(outer)->src[value ? 1 : 2].src.ssa == sum);
   bool c1_value = op == nir_op_bcsel ? !const_then : value;
   nir_def *expected = c1_value ? x : z;
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == expected);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == (value ? expected : y));

   ralloc_free(b.shader);
}

static void
test_enclosing_if_guard(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_if");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_intrinsic_instr *then_store, *else_store;
   nir_push_if(&b, cond);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      then_store = nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      else_store = nir_store_agx(&b, sel, base, nir_imm_int(&b, 1),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "if_guard");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(then_store->src[0].ssa == y);
   CHECK(else_store->src[0].ssa == z);

   ralloc_free(b.shader);
}

static void
test_escape(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_safety");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, inner, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, inner, x);
   nir_def *outer = nir_bcsel(&b, cond, x, sum);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 1),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "escape");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(store->src[0].ssa == inner);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == inner);

   ralloc_free(b.shader);
}

static void
test_mixed_uses(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_mixed_uses");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *guarded = nir_bcsel(&b, cond, inner, x);
   nir_def *sum = nir_iadd(&b, guarded, inner);
   nir_store_agx(&b, sum, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   /* The unguarded ALU use must remove cond from the intersection. */
   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "mixed uses");
   CHECK(nir_def_as_alu(guarded)->src[1].src.ssa == inner);
   CHECK(nir_def_as_alu(sum)->src[1].src.ssa == inner);
   ralloc_free(b.shader);
}

static void
test_else_loop_subgroup(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_else_loop");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *other = nir_ine_imm(&b, y, 0);

   nir_push_if(&b, cond);
   nir_push_else(&b, NULL);
   nir_push_loop(&b);
   /* The enclosing guard holds in the producing lane. A guard on the
    * consumer of a subgroup read cannot be propagated to that lane.
    */
   nir_def *known = nir_bcsel(&b, cond, y, z);
   nir_def *unknown = nir_bcsel(&b, other, x, y);
   nir_def *first = nir_read_first_invocation(&b, known);
   nir_def *second = nir_read_first_invocation(&b, unknown);
   nir_def *outer = nir_bcsel(&b, other, first, second);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "else loop subgroup");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(nir_def_as_intrinsic(first)->src[0].ssa == z);
   CHECK(nir_def_as_intrinsic(second)->src[0].ssa == unknown);
   ralloc_free(b.shader);
}

static void
test_swizzled_arm(bool constant, bool shared)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_swizzle");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 0), 0);
   nir_def *arm =
      constant ? nir_imm_ivec3(&b, 3, 5, 7) : nir_iadd_imm(&b, gid, 1);
   nir_def *inner = nir_bcsel(&b, cond, arm, gid);
   nir_alu_src *selected = &nir_def_as_alu(inner)->src[1];
   selected->swizzle[0] = 1;
   selected->swizzle[1] = 2;
   selected->swizzle[2] = 0;
   nir_def *sum = nir_iadd(&b, inner, gid);
   nir_alu_src *use = &nir_def_as_alu(sum)->src[0];
   use->swizzle[0] = 2;
   use->swizzle[1] = 1;
   use->swizzle[2] = 0;
   nir_def *outer = nir_bcsel(&b, cond, sum, gid);
   nir_store_agx(&b, nir_channel(&b, outer, 0), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *extra = NULL;
   if (shared) {
      extra = nir_channel(&b, inner, 1);
      nir_store_agx(&b, extra, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   }

   /* The selected arm is yzx, read as zyx. Deleting the select must
    * compose these to xzy. If another use keeps it live, only the
    * constant arm can bypass it here.
    */
   bool rewrite = !shared || constant;
   nir_validate_shader(b.shader, "before swizzle");
   CHECK(agx_nir_opt_bcsel_guard(b.shader) == rewrite);
   nir_validate_shader(b.shader, "after swizzle");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == (shared ? 2 : 1));
   CHECK(use->src.ssa == (rewrite ? arm : inner));
   CHECK(use->swizzle[0] == (rewrite ? 0 : 2));
   CHECK(use->swizzle[1] == (rewrite ? 2 : 1));
   CHECK(use->swizzle[2] == (rewrite ? 1 : 0));
   if (shared) {
      CHECK(nir_def_as_alu(extra)->src[0].src.ssa == inner);
      CHECK(nir_def_as_alu(extra)->src[0].swizzle[0] == 1);
   }
   ralloc_free(b.shader);
}

static void
test_swizzled_store(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_store");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 0), 0);
   nir_push_if(&b, cond);
   nir_def *sel = nir_bcsel(&b, cond, gid, nir_imm_ivec3(&b, 1, 2, 3));
   nir_alu_src *arm = &nir_def_as_alu(sel)->src[1];
   arm->swizzle[0] = 2;
   arm->swizzle[1] = 0;
   arm->swizzle[2] = 1;
   nir_intrinsic_instr *store = nir_store_agx(
      &b, sel, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
   nir_pop_if(&b, NULL);

   /* A store cannot carry an ALU swizzle. Keep the original component
    * order at the store by materializing it before the removed select.
    */
   nir_validate_shader(b.shader, "before swizzled store");
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "after swizzled store");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   nir_alu_instr *mov = nir_def_as_alu(store->src[0].ssa);
   CHECK(mov->op == nir_op_mov);
   CHECK(mov->src[0].src.ssa == gid);
   CHECK(mov->src[0].swizzle[0] == 2);
   CHECK(mov->src[0].swizzle[1] == 0);
   CHECK(mov->src[0].swizzle[2] == 1);
   ralloc_free(b.shader);
}

static void
test_conflicting_facts(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_conflict");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));
   nir_def *inner = nir_bcsel(&b, cond, nir_imm_int(&b, 1), nir_imm_int(&b, 2));
   nir_def *outer = nir_bcsel(&b, never, inner, x);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "conflicting facts");
   CHECK(nir_def_as_alu(outer)->src[1].src.ssa == inner);
   ralloc_free(b.shader);
}

static void
test_identical_arms_bcsel_guard(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_identical_arms");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *sel = nir_bcsel(&b, cond, u, u);
   nir_intrinsic_instr *store = nir_store_agx(
      &b, sel, base, nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "identical arms");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(store->src[0].ssa == u);
   ralloc_free(b.shader);
}

static void
test_trivial_bcsel_clears_non_uniform(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "trivial_bcsel_non_uniform");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h_off = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, coord, 0), 0);

   /* Identical-arm bcsel makes the handle artificially divergent. */
   nir_def *sel_off = nir_bcsel(&b, cond, h_off, h_off);
   nir_def *tex_h = nir_load_constant_agx(&b, 1, 32, base, sel_off);
   nir_def *samp_h = nir_load_constant_agx(&b, 1, 32, base,
                                           nir_iadd_imm(&b, sel_off, 4));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_non_uniform = true;
   tex->sampler_non_uniform = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_u2f32(&b, coord));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_agx(&b, &tex->def, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   CHECK(agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cleared non_uniform");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(!tex->texture_non_uniform);
   CHECK(!tex->sampler_non_uniform);
   CHECK(!tex_h->divergent);
   CHECK(!samp_h->divergent);
   ralloc_free(b.shader);
}

static void
test_divergent_handle_keeps_non_uniform(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "divergent_keeps_non_uniform");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h0 = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h1 = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, coord, 0), 0);

   nir_def *sel_h = nir_bcsel(&b, cond, h0, h1);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_non_uniform = true;
   tex->sampler_non_uniform = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_u2f32(&b, coord));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, sel_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_agx(&b, &tex->def, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   /* sampler_non_uniform has no divergent sampler handle so it clears,
    * while genuinely divergent texture_non_uniform must remain set. */
   CHECK(agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   nir_validate_shader(b.shader, "keeps texture_non_uniform");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(tex->texture_non_uniform);
   CHECK(!tex->sampler_non_uniform);
   /* Re-running is a no-op once sampler_non_uniform has cleared. */
   CHECK(!agx_nir_opt_trivial_bcsel_and_non_uniform(b.shader));
   ralloc_free(b.shader);
}

static nir_def *
build_6elem_lut(nir_builder *b, nir_def *idx)
{
   nir_def *c2 = nir_ilt_imm(b, idx, 2);
   nir_def *s0 = nir_bcsel(b, c2, nir_imm_float(b, 0.25f),
                           nir_imm_float(b, -0.25f));
   nir_def *c4 = nir_ilt_imm(b, idx, 4);
   nir_def *s1 = nir_bcsel(b, c4, nir_imm_float(b, -0.25f),
                           nir_imm_float(b, -0.125f));
   nir_def *c6 = nir_ilt_imm(b, idx, 6);
   nir_def *s2 = nir_bcsel(b, c6, nir_imm_float(b, -0.375f),
                           nir_imm_float(b, 0.375f));
   nir_def *c5 = nir_ilt_imm(b, idx, 5);
   nir_def *s3 = nir_bcsel(b, c5, s1, s2);
   nir_def *c3 = nir_ilt_imm(b, idx, 3);
   return nir_bcsel(b, c3, s0, s3);
}

static void
test_aligned_cmp_even_odd_lut_tree(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "aligned_cmp_lut");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_load_preamble(&b, 1, 32, .base = 4);

   /* Matches lowered vec2[] LUT indexing: even = (0 * 1) + (idx << 1),
    * odd = even + 1. */
   nir_def *even =
      nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1), idx,
                      nir_imm_int(&b, 1));
   nir_def *odd = nir_iadd_imm(&b, even, 1);

   nir_def *vx = build_6elem_lut(&b, even);
   nir_def *vy = build_6elem_lut(&b, odd);
   nir_store_agx(&b, nir_vec2(&b, vx, vy), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32G32_FLOAT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 10);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 10);

   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_lut");

   /* Even tree: c3==c4 and c5==c6 collapse s1 & s2 -> 3 bcsels, 3 ilts.
    * Odd tree: c2==c3 and c4==c5 collapse s0 & s1 -> 3 bcsels, 3 ilts. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 6);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 6);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_stride4_and_overflow_guards(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_stride4");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx = nir_load_subgroup_invocation(&b);
   nir_def *m4 = nir_ishl_imm(&b, idx, 2);

   /* m4 < 1, m4 < 2, m4 < 3 all canonicalize to m4 < 4. */
   nir_def *a = nir_ilt_imm(&b, m4, 1);
   nir_def *c = nir_ilt_imm(&b, m4, 3);
   /* Impossible equality: (m4 & 3) == 0 != 2 -> false. */
   nir_def *eq = nir_ieq_imm(&b, m4, 2);
   /* LHS const: 3 < m4 -> 0 < m4. */
   nir_def *lhs = nir_ilt(&b, nir_imm_int(&b, 3), m4);
   /* Overflow guard: m4 < INT32_MAX must not wrap to INT32_MIN. */
   nir_def *ovf = nir_ilt_imm(&b, m4, INT32_MAX);

   nir_def *res = nir_iand(&b, nir_ior(&b, a, c),
                           nir_iand(&b, nir_inot(&b, eq),
                                    nir_iand(&b, lhs, ovf)));
   nir_store_agx(&b, nir_b2i32(&b, res), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_stride4");

   /* eq folded away; a and c CSEd into one ilt(m4, 4); lhs became ilt(0, m4);
    * ovf stayed ilt(m4, INT32_MAX). */
   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(count_alu_op(b.shader, nir_op_ilt) == 3);
   CHECK(nir_src_as_int(nir_def_as_alu(lhs)->src[0].src) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(ovf)->src[1].src) == INT32_MAX);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_compound_boolean_queries(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_compound_bool");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *ca = nir_ine_imm(&b, x, 0);
   nir_def *cb = nir_ine_imm(&b, y, 0);

   nir_intrinsic_instr *st_or, *st_and_not, *st_and, *st_xor;
   nir_push_if(&b, ca);
   {
      nir_def *s_or = nir_bcsel(&b, nir_ior(&b, ca, cb), x, y);
      st_or = nir_store_agx(&b, s_or, base, nir_imm_int(&b, 0),
                            .format = PIPE_FORMAT_R32_UINT);

      nir_def *s_an = nir_bcsel(&b, nir_iand(&b, nir_inot(&b, ca), cb), x, y);
      st_and_not = nir_store_agx(&b, s_an, base, nir_imm_int(&b, 1),
                                 .format = PIPE_FORMAT_R32_UINT);

      nir_push_if(&b, cb);
      {
         nir_def *s_and = nir_bcsel(&b, nir_iand(&b, ca, cb), x, z);
         st_and = nir_store_agx(&b, s_and, base, nir_imm_int(&b, 2),
                                .format = PIPE_FORMAT_R32_UINT);
         nir_def *s_xor = nir_bcsel(&b, nir_ixor(&b, ca, cb), x, z);
         st_xor = nir_store_agx(&b, s_xor, base, nir_imm_int(&b, 3),
                                .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "compound_bool");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(st_or->src[0].ssa == x);
   CHECK(st_and_not->src[0].ssa == y);
   CHECK(st_and->src[0].ssa == x);
   CHECK(st_xor->src[0].ssa == z);
   ralloc_free(b.shader);
}

static void
test_comparison_implication_int_and_float_nan_safety(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cmp_impl");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *fx = nir_u2f32(&b, x);
   nir_def *fy = nir_u2f32(&b, y);

   nir_intrinsic_instr *st_ige, *st_ieq, *st_ine, *st_swap_ige, *st_ult;
   nir_push_if(&b, nir_ilt(&b, x, y));
   {
      st_ige = nir_store_agx(&b, nir_bcsel(&b, nir_ige(&b, x, y), x, z), base,
                             nir_imm_int(&b, 0),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ieq = nir_store_agx(&b, nir_bcsel(&b, nir_ieq(&b, x, y), x, z), base,
                             nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ine = nir_store_agx(&b, nir_bcsel(&b, nir_ine(&b, x, y), x, z), base,
                             nir_imm_int(&b, 2),
                             .format = PIPE_FORMAT_R32_UINT);
      st_swap_ige = nir_store_agx(&b, nir_bcsel(&b, nir_ige(&b, y, x), x, z),
                                  base, nir_imm_int(&b, 3),
                                  .format = PIPE_FORMAT_R32_UINT);
      /* Signed ilt must NOT imply unsigned ult. */
      st_ult = nir_store_agx(&b, nir_bcsel(&b, nir_ult(&b, x, y), x, z), base,
                             nir_imm_int(&b, 4),
                             .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_intrinsic_instr *st_fge_t, *st_fge_swap, *st_fneu_t, *st_fge_nan;
   nir_push_if(&b, nir_flt(&b, fx, fy));
   {
      st_fge_t = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fx, fy), x, z),
                               base, nir_imm_int(&b, 5),
                               .format = PIPE_FORMAT_R32_UINT);
      st_fge_swap = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fy, fx), x, z),
                                  base, nir_imm_int(&b, 6),
                                  .format = PIPE_FORMAT_R32_UINT);
      st_fneu_t = nir_store_agx(&b, nir_bcsel(&b, nir_fneu(&b, fx, fy), x, z),
                                base, nir_imm_int(&b, 7),
                                .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* flt == false must NOT prove fge == true (both are false on NaN). */
      st_fge_nan = nir_store_agx(&b, nir_bcsel(&b, nir_fge(&b, fx, fy), x, z),
                                 base, nir_imm_int(&b, 8),
                                 .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 9);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cmp_implication");

   /* Only st_ult and st_fge_nan survive (2 bcsels). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(st_ige->src[0].ssa == z);
   CHECK(st_ieq->src[0].ssa == z);
   CHECK(st_ine->src[0].ssa == x);
   CHECK(st_swap_ige->src[0].ssa == x);
   CHECK(nir_def_is_alu(st_ult->src[0].ssa) &&
         nir_def_as_alu(st_ult->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_fge_t->src[0].ssa == z);
   CHECK(st_fge_swap->src[0].ssa == x);
   CHECK(st_fneu_t->src[0].ssa == x);
   CHECK(nir_def_is_alu(st_fge_nan->src[0].ssa) &&
         nir_def_as_alu(st_fge_nan->src[0].ssa)->op == nir_op_bcsel);
   ralloc_free(b.shader);
}

static void
test_cross_block_zero_pressure_bypass(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cross_block");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, x, 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *sel = nir_bcsel(&b, cond, zero, x);
   nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_def *sum = NULL;
   nir_push_if(&b, cond);
   {
      sum = nir_iadd(&b, sel, y);
      nir_store_agx(&b, sum, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_validate_shader(b.shader, "cross_block_bypass");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
   CHECK(nir_def_as_alu(sum)->src[0].src.ssa == zero);
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_16_and_64bit_and_swizzle(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_16_64_swz");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);

   /* 16-bit stride-4 alignment + signed overflow guard at INT16_MAX. */
   nir_def *m4_16 = nir_ishl_imm(&b, nir_u2u16(&b, nir_channel(&b, gid, 0)), 2);
   nir_def *lt16 = nir_ilt(&b, m4_16, nir_imm_intN_t(&b, 3, 16));
   nir_def *eq16 = nir_ieq(&b, m4_16, nir_imm_intN_t(&b, 2, 16));
   nir_def *ovf16 = nir_ilt(&b, m4_16, nir_imm_intN_t(&b, INT16_MAX, 16));

   /* 64-bit stride-8 alignment + unsigned overflow guard at UINT64_MAX. */
   nir_def *m8_64 = nir_ishl_imm(&b, nir_u2u64(&b, nir_channel(&b, gid, 0)), 3);
   nir_def *lt64 = nir_ult(&b, m8_64, nir_imm_int64(&b, 5));
   nir_def *eq64 = nir_ieq(&b, m8_64, nir_imm_int64(&b, 4));
   nir_def *ovf64 = nir_ult(&b, m8_64, nir_imm_intN_t(&b, UINT64_MAX, 64));

   /* Non-zero vector swizzle component: (gid << 2).y < 3 -> < 4. */
   nir_def *v4 = nir_ishl_imm(&b, gid, 2);
   nir_def *lt_swz =
      nir_ult(&b, nir_channel(&b, v4, 1), nir_imm_int(&b, 3));

   nir_def *all =
      nir_iand(&b, nir_iand(&b, lt16, nir_iand(&b, nir_inot(&b, eq16), ovf16)),
               nir_iand(&b, nir_iand(&b, lt64, nir_iand(&b, nir_inot(&b, eq64), ovf64)),
                        lt_swz));
   nir_store_agx(&b, nir_b2i32(&b, all), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_opt_copy_prop(b.shader);
   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_16_64_swz");

   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(lt16)->src[1].src) == 4);
   CHECK(nir_src_as_int(nir_def_as_alu(ovf16)->src[1].src) == INT16_MAX);
   CHECK(nir_src_as_uint(nir_def_as_alu(lt64)->src[1].src) == 8);
   CHECK(nir_src_as_uint(nir_def_as_alu(ovf64)->src[1].src) == UINT64_MAX);
   CHECK(nir_src_as_uint(nir_def_as_alu(lt_swz)->src[1].src) == 4);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_aligned_cmp_rich_known_mod(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "aligned_cmp_rich_mod");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);

   /* (4*x + 1) * 3 == 3 (mod 4) */
   nir_def *mul_odd =
      nir_amul(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, x, 2), 1),
               nir_imm_int(&b, 3));
   nir_def *c_mul = nir_ilt_imm(&b, mul_odd, 2);

   /* (x << 2) & 0xff == 0 (mod 4) */
   nir_def *masked = nir_iand_imm(&b, nir_ishl_imm(&b, x, 2), 0xff);
   nir_def *c_and = nir_ult_imm(&b, masked, 3);

   /* x | 1 == 1 (mod 2) even for unknown x */
   nir_def *odd_or = nir_ior_imm(&b, x, 1);
   nir_def *c_or = nir_ieq_imm(&b, odd_or, 0);

   /* bcsel(cond, 4*x, 4*y + 2) == 0 (mod 2) */
   nir_def *sel_even =
      nir_bcsel(&b, nir_ine_imm(&b, x, 0), nir_ishl_imm(&b, x, 2),
                nir_iadd_imm(&b, nir_ishl_imm(&b, y, 2), 2));
   nir_def *c_sel = nir_ieq_imm(&b, sel_even, 3);

   /* u2u32(ishl16(x16, 2)) == 0 (mod 4) */
   nir_def *casted = nir_u2u32(&b, nir_ishl_imm(&b, nir_u2u16(&b, x), 2));
   nir_def *c_cast = nir_ult_imm(&b, casted, 1);

   /* ushr((x << 3) | 4, 2) == 1 (mod 2) */
   nir_def *shr_odd =
      nir_ushr_imm(&b, nir_ior_imm(&b, nir_ishl_imm(&b, x, 3), 4), 2);
   nir_def *c_shr = nir_ieq_imm(&b, shr_odd, 0);

   nir_def *res =
      nir_iand(&b, nir_iand(&b, c_mul, c_and),
               nir_iand(&b, nir_iand(&b, nir_inot(&b, c_or), nir_inot(&b, c_sel)),
                        nir_iand(&b, c_cast, nir_inot(&b, c_shr))));
   nir_store_agx(&b, nir_b2i32(&b, res), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   nir_opt_copy_prop(b.shader);
   CHECK(agx_nir_opt_aligned_cmp(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "aligned_cmp_rich_mod");

   CHECK(count_alu_op(b.shader, nir_op_ieq) == 0);
   CHECK(nir_src_as_int(nir_def_as_alu(c_mul)->src[1].src) == 3);
   CHECK(nir_src_as_uint(nir_def_as_alu(c_and)->src[1].src) == 4);
   CHECK(nir_src_as_uint(nir_def_as_alu(c_cast)->src[1].src) == 4);
   CHECK(!agx_nir_opt_aligned_cmp(b.shader));
   ralloc_free(b.shader);
}

static void
test_const_bound_int_implications(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_const_int");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *a = nir_channel(&b, gid, 1);
   nir_def *c = nir_channel(&b, gid, 2);

   nir_intrinsic_instr *st_ult8, *st_eq5, *st_ne5, *st_gt3, *st_ult2, *st_ilt8;
   nir_push_if(&b, nir_ult_imm(&b, x, 4));
   {
      st_ult8 = nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 8), a, c),
                              base, nir_imm_int(&b, 0),
                              .format = PIPE_FORMAT_R32_UINT);
      st_eq5 = nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 5), a, c),
                             base, nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ne5 = nir_store_agx(&b, nir_bcsel(&b, nir_ine_imm(&b, x, 5), a, c),
                             base, nir_imm_int(&b, 2),
                             .format = PIPE_FORMAT_R32_UINT);
      /* Discrete boundary: x < 4 => !(3 < x). */
      st_gt3 = nir_store_agx(&b,
                             nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, 3), x),
                                       a, c),
                             base, nir_imm_int(&b, 3),
                             .format = PIPE_FORMAT_R32_UINT);
      /* Unknown: x < 4 does not determine x < 2. */
      st_ult2 = nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 2), a, c),
                              base, nir_imm_int(&b, 4),
                              .format = PIPE_FORMAT_R32_UINT);
      /* Unsigned fact must not imply signed comparison. */
      st_ilt8 = nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 8), a, c),
                              base, nir_imm_int(&b, 5),
                              .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Unsigned endpoint clamping: x != 0 => x >= 1 and !(x < 1),
    * but NOT signed !(x < 1). */
   nir_intrinsic_instr *st_ne0_ult1, *st_ne0_uge1, *st_ne0_ilt1;
   nir_push_if(&b, nir_ine_imm(&b, x, 0));
   {
      st_ne0_ult1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ult_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 6), .format = PIPE_FORMAT_R32_UINT);
      st_ne0_uge1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_uge_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 7), .format = PIPE_FORMAT_R32_UINT);
      st_ne0_ilt1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 1), a, c), base,
                       nir_imm_int(&b, 8), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Signed range pinch: x >= 3 && x < 4 => x == 3. */
   nir_intrinsic_instr *st_pinch_eq3, *st_pinch_eq4;
   nir_push_if(&b, nir_ige_imm(&b, x, 3));
   {
      nir_push_if(&b, nir_ilt_imm(&b, x, 4));
      {
         st_pinch_eq3 =
            nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 3), a, c), base,
                          nir_imm_int(&b, 9), .format = PIPE_FORMAT_R32_UINT);
         st_pinch_eq4 =
            nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 4), a, c), base,
                          nir_imm_int(&b, 10), .format = PIPE_FORMAT_R32_UINT);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Intra-block cascaded equality select: bcsel(x == 0, bcsel(x == 1, a, c), a). */
   nir_def *inner_eq1 = nir_bcsel(&b, nir_ieq_imm(&b, x, 1), a, c);
   nir_def *outer_eq0 = nir_bcsel(&b, nir_ieq_imm(&b, x, 0), inner_eq1, a);
   nir_intrinsic_instr *st_cascade =
      nir_store_agx(&b, outer_eq0, base, nir_imm_int(&b, 11),
                    .format = PIPE_FORMAT_R32_UINT);

   /* Signed negative bound: x < -1 => x < 0 and !(x == 0). */
   nir_intrinsic_instr *st_neg_ilt0, *st_neg_eq0;
   nir_push_if(&b, nir_ilt_imm(&b, x, -1));
   {
      st_neg_ilt0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ilt_imm(&b, x, 0), a, c), base,
                       nir_imm_int(&b, 12), .format = PIPE_FORMAT_R32_UINT);
      st_neg_eq0 =
         nir_store_agx(&b, nir_bcsel(&b, nir_ieq_imm(&b, x, 0), a, c), base,
                       nir_imm_int(&b, 13), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 15);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "const_bound_int");

   /* Surviving bcsels: st_ult2, st_ilt8, st_ne0_ilt1, and outer_eq0 (4). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(st_ult8->src[0].ssa == a);
   CHECK(st_eq5->src[0].ssa == c);
   CHECK(st_ne5->src[0].ssa == a);
   CHECK(st_gt3->src[0].ssa == c);
   CHECK(nir_def_is_alu(st_ult2->src[0].ssa) &&
         nir_def_as_alu(st_ult2->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_ilt8->src[0].ssa) &&
         nir_def_as_alu(st_ilt8->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_ne0_ult1->src[0].ssa == c);
   CHECK(st_ne0_uge1->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_ne0_ilt1->src[0].ssa) &&
         nir_def_as_alu(st_ne0_ilt1->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_pinch_eq3->src[0].ssa == a);
   CHECK(st_pinch_eq4->src[0].ssa == c);
   CHECK(nir_def_is_alu(st_cascade->src[0].ssa) &&
         nir_def_as_alu(st_cascade->src[0].ssa)->op == nir_op_bcsel &&
         nir_def_as_alu(st_cascade->src[0].ssa)->src[1].src.ssa == c);
   CHECK(st_neg_ilt0->src[0].ssa == a);
   CHECK(st_neg_eq0->src[0].ssa == c);
   ralloc_free(b.shader);
}

static void
test_const_bound_float_implications_nan_safe(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_const_float");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *fx = nir_u2f32(&b, nir_channel(&b, gid, 0));
   nir_def *a = nir_channel(&b, gid, 1);
   nir_def *c = nir_channel(&b, gid, 2);

   nir_intrinsic_instr *st_lt1, *st_ge1, *st_ne1, *st_lt025, *st_nan_q;
   nir_intrinsic_instr *st_else_lt025, *st_else_ne025, *st_else_ge025;
   nir_push_if(&b, nir_flt_imm(&b, fx, 0.5f));
   {
      st_lt1 = nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 1.0f), a, c),
                             base, nir_imm_int(&b, 0),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ge1 = nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, 1.0f), a, c),
                             base, nir_imm_int(&b, 1),
                             .format = PIPE_FORMAT_R32_UINT);
      st_ne1 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fneu_imm(&b, fx, 1.0f), a, c),
                       base, nir_imm_int(&b, 2),
                       .format = PIPE_FORMAT_R32_UINT);
      /* Unknown: fx < 0.5 does not determine fx < 0.25. */
      st_lt025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 3),
                       .format = PIPE_FORMAT_R32_UINT);
      /* NaN constant query must be skipped cleanly. */
      st_nan_q =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, NAN), a, c), base,
                       nir_imm_int(&b, 4), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      /* !(fx < 0.5): fx may be NaN or >= 0.5.
       * fx < 0.25 is FALSE even for NaN; fx != 0.25 is TRUE even for NaN;
       * fx >= 0.25 MUST NOT fold (false for NaN, true for >= 0.5). */
      st_else_lt025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 5),
                       .format = PIPE_FORMAT_R32_UINT);
      st_else_ne025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fneu_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 6),
                       .format = PIPE_FORMAT_R32_UINT);
      st_else_ge025 =
         nir_store_agx(&b, nir_bcsel(&b, nir_fge_imm(&b, fx, 0.25f), a, c),
                       base, nir_imm_int(&b, 7),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Signed zero equality: fx < -0.0 implies fx < +0.0. */
   nir_intrinsic_instr *st_negzero;
   nir_push_if(&b, nir_flt_imm(&b, fx, -0.0f));
   {
      st_negzero =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 8), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Subnormal float constants under hardware FTZ flush to 0.0f:
    * fge(fx, subnorm) must NOT prove !feq(fx, 0.0f), and
    * feq(fx, 0.0f) must NOT prove flt(fx, subnorm). */
   nir_def *subnorm32 = nir_imm_int(&b, 0x00000001u);
   nir_intrinsic_instr *st_subnorm_fact, *st_subnorm_query, *st_subnorm16;
   nir_push_if(&b, nir_fge(&b, fx, subnorm32));
   {
      st_subnorm_fact =
         nir_store_agx(&b, nir_bcsel(&b, nir_feq_imm(&b, fx, 0.0f), a, c), base,
                       nir_imm_int(&b, 9), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_feq_imm(&b, fx, 0.0f));
   {
      st_subnorm_query =
         nir_store_agx(&b, nir_bcsel(&b, nir_flt(&b, fx, subnorm32), a, c),
                       base, nir_imm_int(&b, 10),
                       .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   nir_def *hx = nir_f2f16(&b, fx);
   nir_def *subnorm16 = nir_imm_intN_t(&b, 0x0001u, 16);
   nir_push_if(&b, nir_fge(&b, hx, subnorm16));
   {
      st_subnorm16 =
         nir_store_agx(&b, nir_bcsel(&b, nir_feq_imm(&b, hx, 0.0f), a, c), base,
                       nir_imm_int(&b, 11), .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 12);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "const_bound_float");

   /* Surviving bcsels: st_lt025, st_nan_q, st_else_ge025, and the 3 subnormal
    * FTZ guards (6). */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 6);
   CHECK(st_lt1->src[0].ssa == a);
   CHECK(st_ge1->src[0].ssa == c);
   CHECK(st_ne1->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_lt025->src[0].ssa) &&
         nir_def_as_alu(st_lt025->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_nan_q->src[0].ssa) &&
         nir_def_as_alu(st_nan_q->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_else_lt025->src[0].ssa == c);
   CHECK(st_else_ne025->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_else_ge025->src[0].ssa) &&
         nir_def_as_alu(st_else_ge025->src[0].ssa)->op == nir_op_bcsel);
   CHECK(st_negzero->src[0].ssa == a);
   CHECK(nir_def_is_alu(st_subnorm_fact->src[0].ssa) &&
         nir_def_as_alu(st_subnorm_fact->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_subnorm_query->src[0].ssa) &&
         nir_def_as_alu(st_subnorm_query->src[0].ssa)->op == nir_op_bcsel);
   CHECK(nir_def_is_alu(st_subnorm16->src[0].ssa) &&
         nir_def_as_alu(st_subnorm16->src[0].ssa)->op == nir_op_bcsel);
   ralloc_free(b.shader);
}

static void
test_bcsel_guard_no_bcsel_fast_out(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_no_bcsel");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_load_subgroup_invocation(&b);
   nir_store_agx(&b, nir_iadd_imm(&b, x, 1), base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   CHECK(!agx_nir_opt_bcsel_guard(b.shader));
   ralloc_free(b.shader);
}

static void
test_pool_growth_over_32_distinct_guards(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_pool_growth");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);

   const unsigned count = 48;
   nir_def *mids[48];
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *cond = nir_ine_imm(&b, x, (int)(i + 1));
      nir_def *inner = nir_bcsel(&b, cond, y, z);
      mids[i] = nir_iadd(&b, inner, x);
      nir_def *outer = nir_bcsel(&b, cond, mids[i], z);
      acc = nir_ixor(&b, acc, outer);
   }
   nir_store_agx(&b, acc, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == count * 2);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "pool_growth");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == count);
   for (unsigned i = 0; i < count; ++i)
      CHECK(nir_def_as_alu(mids[i])->src[0].src.ssa == y);
   ralloc_free(b.shader);
}

static void
test_alu_chain_guard_id_sharing(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_chain_share");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   /* Single-use ALU chain propagating guard ID across 16 steps without
    * allocating distinct pool slots. */
   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *step0 = nir_iadd(&b, inner, x);
   nir_def *cur = step0;
   for (unsigned i = 1; i < 16; ++i) {
      if ((i & 1u) == 0)
         cur = nir_iadd(&b, cur, x);
      else
         cur = nir_ixor(&b, cur, cur);
   }
   nir_def *outer = nir_bcsel(&b, cond, cur, z);
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   /* Chain with an intermediate escape: inner_esc must NOT fold because its
    * guard collapses to cf_guards in O(1). */
   nir_def *inner_esc = nir_bcsel(&b, cond, y, z);
   nir_def *step_esc = nir_iadd(&b, inner_esc, x);
   nir_store_agx(&b, step_esc, base, nir_imm_int(&b, 1),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *outer_esc = nir_bcsel(&b, cond, nir_iadd(&b, step_esc, y), z);
   nir_store_agx(&b, outer_esc, base, nir_imm_int(&b, 2),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "chain_share");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 3);
   CHECK(nir_def_as_alu(step0)->src[0].src.ssa == y);
   CHECK(nir_def_as_alu(step_esc)->src[0].src.ssa == inner_esc);
   ralloc_free(b.shader);
}

static void
test_large_block_span_heap_fallback(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bcsel_guard_heap_span");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);

   nir_def *c_lt4 = nir_ult_imm(&b, x, 4);
   nir_def *c_lt8 = nir_ult_imm(&b, x, 8);
   nir_def *early_inner = nir_bcsel(&b, c_lt8, y, z);
   nir_def *early_outer = nir_bcsel(&b, c_lt4, early_inner, z);

   /* Push SSA span well past stack_guard_id[2048] and stack_ssa_defs[1024]. */
   nir_def *acc = early_outer;
   for (unsigned i = 0; i < 2200; ++i)
      acc = nir_iadd_imm(&b, acc, 1);

   nir_def *late_cond = nir_ine_imm(&b, y, 0);
   nir_def *late_inner = nir_bcsel(&b, late_cond, acc, z);
   nir_def *late_sum = nir_iadd(&b, late_inner, x);
   nir_def *late_outer = nir_bcsel(&b, late_cond, late_sum, z);
   nir_store_agx(&b, late_outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "heap_span");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   CHECK(nir_def_as_alu(early_outer)->src[1].src.ssa == y);
   CHECK(nir_def_as_alu(late_sum)->src[0].src.ssa == acc);
   ralloc_free(b.shader);
}

static void
test_conflicting_and_non_conflicting_merge(void)
{
   /* Subcase 1 & 2: conflicting use merged with valid guarded use in both
    * orders must retain the valid guard and fold inner. */
   for (unsigned order = 0; order < 2; ++order) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_conflict_merge");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u_conflict, *u_valid;
      if (order == 0) {
         u_conflict = nir_bcsel(&b, never, inner, x);
         u_valid = nir_bcsel(&b, cond, inner, z);
      } else {
         u_valid = nir_bcsel(&b, cond, inner, z);
         u_conflict = nir_bcsel(&b, never, inner, x);
      }
      nir_store_agx(&b, nir_iadd(&b, u_conflict, u_valid), base,
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "conflict_merge");
      CHECK(nir_def_as_alu(u_conflict)->src[1].src.ssa == y);
      CHECK(nir_def_as_alu(u_valid)->src[1].src.ssa == y);
      ralloc_free(b.shader);
   }

   /* Subcase 3: conflicting use + unguarded ALU use -> collapses to cf_guards,
    * must NOT fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_conflict_unguarded");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never = nir_iand(&b, cond, nir_inot(&b, cond));

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u_conflict = nir_bcsel(&b, never, inner, x);
      nir_def *u_plain = nir_iadd(&b, inner, z);
      nir_store_agx(&b, nir_iadd(&b, u_conflict, u_plain), base,
                    nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);

      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "conflict_unguarded");
      CHECK(nir_def_as_alu(u_plain)->src[0].src.ssa == inner);
      ralloc_free(b.shader);
   }

   /* Subcase 4: two conflicting uses stay conflicting and must NOT fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_two_conflicts");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);
      nir_def *never1 = nir_iand(&b, cond, nir_inot(&b, cond));
      nir_def *never2 = nir_iand(&b, nir_inot(&b, cond), cond);

      nir_def *inner = nir_bcsel(&b, cond, y, z);
      nir_def *u1 = nir_bcsel(&b, never1, inner, x);
      nir_def *u2 = nir_bcsel(&b, never2, inner, z);
      nir_store_agx(&b, nir_iadd(&b, u1, u2), base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);

      CHECK(!agx_nir_opt_bcsel_guard(b.shader));
      nir_validate_shader(b.shader, "two_conflicts");
      CHECK(nir_def_as_alu(u1)->src[1].src.ssa == inner);
      CHECK(nir_def_as_alu(u2)->src[1].src.ssa == inner);
      ralloc_free(b.shader);
   }

   /* Subcase 5: conflicting enclosing cf_guards must not fold guarded bcsel,
    * while still folding identical-arm bcsel. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "bcsel_guard_cf_conflict");
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *y = nir_channel(&b, gid, 1);
      nir_def *z = nir_channel(&b, gid, 2);
      nir_def *cond = nir_ine_imm(&b, x, 0);

      nir_intrinsic_instr *st_guarded = NULL, *st_ident = NULL;
      nir_push_if(&b, cond);
      {
         nir_push_if(&b, cond);
         nir_push_else(&b, NULL);
         {
            nir_def *s_guarded = nir_bcsel(&b, cond, y, z);
            nir_def *s_ident = nir_bcsel(&b, cond, y, y);
            st_guarded = nir_store_agx(&b, s_guarded, base, nir_imm_int(&b, 0),
                                       .format = PIPE_FORMAT_R32_UINT);
            st_ident = nir_store_agx(&b, s_ident, base, nir_imm_int(&b, 1),
                                     .format = PIPE_FORMAT_R32_UINT);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);

      CHECK(agx_nir_opt_bcsel_guard(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "cf_conflict");
      CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);
      CHECK(nir_def_is_alu(st_guarded->src[0].ssa) &&
            nir_def_as_alu(st_guarded->src[0].ssa)->op == nir_op_bcsel);
      CHECK(st_ident->src[0].ssa == y);
      ralloc_free(b.shader);
   }
}

static void
test_lazy_ssa_defs_after_bcsel_removal(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_lazy_ssa_defs");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *c0 = nir_ine_imm(&b, y, 0);
   nir_def *b0 = nir_ine_imm(&b, z, 0);

   /* Block 1 removes 1-bit bcsels before ssa_defs is lazily built. */
   nir_push_if(&b, c0);
   {
      nir_def *ident1 = nir_bcsel(&b, c0, b0, b0);
      nir_def *raw1 = nir_bcsel(&b, c0, ident1, nir_imm_bool(&b, false));
      nir_store_agx(&b, nir_b2i32(&b, raw1), base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   /* Block 2 triggers lazy ssa_defs via comparison implication, then removes
    * another 1-bit bcsel and runs a second comparison implication query. */
   nir_intrinsic_instr *st_cmp1 = NULL, *st_cmp2 = NULL;
   nir_push_if(&b, nir_ult_imm(&b, x, 4));
   {
      nir_def *s1 = nir_bcsel(&b, nir_ult_imm(&b, x, 8), y, z);
      st_cmp1 = nir_store_agx(&b, s1, base, nir_imm_int(&b, 1),
                              .format = PIPE_FORMAT_R32_UINT);

      nir_def *ident2 = nir_bcsel(&b, c0, b0, b0);
      nir_store_agx(&b, nir_b2i32(&b, ident2), base, nir_imm_int(&b, 2),
                    .format = PIPE_FORMAT_R32_UINT);

      nir_def *s2 = nir_bcsel(&b, nir_uge_imm(&b, x, 8), y, z);
      st_cmp2 = nir_store_agx(&b, s2, base, nir_imm_int(&b, 3),
                              .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 5);
   CHECK(agx_nir_opt_bcsel_guard(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "lazy_ssa_defs");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);
   CHECK(st_cmp1->src[0].ssa == y);
   CHECK(st_cmp2->src[0].ssa == z);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_nested_intra_block_chain();
   test_boolean_implication(nir_op_iand, true, false);
   test_boolean_implication(nir_op_ior, false, false);
   test_boolean_implication(nir_op_bcsel, true, false);
   test_boolean_implication(nir_op_bcsel, true, true);
   test_boolean_implication(nir_op_bcsel, false, false);
   test_boolean_implication(nir_op_bcsel, false, true);
   test_enclosing_if_guard();
   test_escape();
   test_mixed_uses();
   test_else_loop_subgroup();
   test_swizzled_arm(true, false);
   test_swizzled_arm(false, false);
   test_swizzled_arm(true, true);
   test_swizzled_arm(false, true);
   test_swizzled_store();
   test_conflicting_facts();
   test_identical_arms_bcsel_guard();
   test_trivial_bcsel_clears_non_uniform();
   test_divergent_handle_keeps_non_uniform();
   test_aligned_cmp_even_odd_lut_tree();
   test_aligned_cmp_stride4_and_overflow_guards();
   test_compound_boolean_queries();
   test_comparison_implication_int_and_float_nan_safety();
   test_cross_block_zero_pressure_bypass();
   test_aligned_cmp_16_and_64bit_and_swizzle();
   test_aligned_cmp_rich_known_mod();
   test_const_bound_int_implications();
   test_const_bound_float_implications_nan_safe();
   test_bcsel_guard_no_bcsel_fast_out();
   test_pool_growth_over_32_distinct_guards();
   test_alu_chain_guard_id_sharing();
   test_large_block_span_heap_fallback();
   test_conflicting_and_non_conflicting_merge();
   test_lazy_ssa_defs_after_bcsel_removal();
   if (failures) {
      fprintf(stderr, "test-opt-bcsel-guard: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
