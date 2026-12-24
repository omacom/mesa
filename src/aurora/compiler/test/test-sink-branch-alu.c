/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%d: %s\n", __LINE__, #x);                            \
         abort();                                                              \
      }                                                                        \
   } while (0)

static nir_def *
chain(nir_builder *b, nir_def *x, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      x = nir_fadd_imm(b, x, i + 1);
   return x;
}

static void
run(nir_builder *b, bool expected)
{
   nir_validate_shader(b->shader, "before sinking");
   CHECK(agx_nir_opt_sink_branch_alu(b->shader, false) == expected);
   nir_validate_shader(b->shader, "after sinking");
}

static void
branches(unsigned length, unsigned trees, unsigned expected)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "split");
   nir_def *roots[4], *left[4], *right[4];
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   for (unsigned i = 0; i < trees; i++) {
      roots[i] = chain(&b, x, length);
      nir_def_as_alu(roots[i])->fp_math_ctrl = nir_fp_preserve_inf;
   }

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_if *inner = nir_push_if(&b, nir_imm_true(&b));
   for (unsigned i = 0; i < trees; i++)
      left[i] = nir_fneg(&b, roots[i]);
   nir_pop_if(&b, inner);
   nir_push_else(&b, outer);
   nir_loop *loop = nir_push_loop(&b);
   for (unsigned i = 0; i < trees; i++)
      right[i] = nir_fneg(&b, roots[i]);
   nir_push_if(&b, nir_imm_true(&b));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   nir_pop_if(&b, outer);

   run(&b, expected != 0);
   unsigned moved = 0;
   for (unsigned i = 0; i < trees; i++) {
      nir_def *a = nir_def_as_alu(left[i])->src[0].src.ssa;
      nir_def *d = nir_def_as_alu(right[i])->src[0].src.ssa;
      if (a == d) {
         CHECK(nir_def_block(a) == nir_start_block(b.impl));
         continue;
      }

      moved++;
      CHECK(nir_def_block(a) == nir_if_first_then_block(inner));
      CHECK(nir_def_block(d) == nir_loop_predecessor_block(loop));
      CHECK(nir_def_as_alu(a)->fp_math_ctrl == nir_fp_preserve_inf);
      CHECK(nir_def_as_alu(d)->fp_math_ctrl == nir_fp_preserve_inf);
      for (unsigned j = length; j > 0; j--) {
         CHECK(nir_def_block(a) != nir_def_block(d));
         CHECK(nir_src_as_float(nir_def_as_alu(a)->src[1].src) == j);
         CHECK(nir_src_as_float(nir_def_as_alu(d)->src[1].src) == j);
         a = nir_def_as_alu(a)->src[0].src.ssa;
         d = nir_def_as_alu(d)->src[0].src.ssa;
      }
      CHECK(a == x && d == x);
   }
   CHECK(moved == expected);
   ralloc_free(b.shader);
}

static void
shared_outputs(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "shared");
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 3);
   nir_def *s = nir_frsq(&b, x);
   nir_def *a = nir_fmul_imm(&b, s, 2.0);
   nir_def *d = nir_fmul_imm(&b, s, 3.0);
   nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_fneg(&b, x);
   nir_pop_if(&b, NULL);
   nir_def *use = nir_fadd(&b, a, d);
   nir_fabs(&b, x); /* Already live after the intervening control flow. */
   run(&b, true);
   CHECK(nir_def_block(s) == nir_def_block(use));
   CHECK(nir_def_block(a) == nir_def_block(use));
   CHECK(nir_def_block(d) == nir_def_block(use));
   CHECK(nir_def_block(x) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* Phi uses belong to predecessor edges, never to the join block. */
static void
phi_edge(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "phi");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = chain(&b, x, 3);
   nir_if *nif = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_pop_if(&b, nif);
   nir_if_phi(&b, y, x);
   run(&b, true);
   CHECK(nir_def_block(y) == nir_if_first_then_block(nif));
   ralloc_free(b.shader);
}

static const nir_shader_compiler_options options;

enum reject {
   DERIVATIVE,
   DERIVATIVE_USE,
   SUBGROUP_USE,
   EXACT,
   LOOP,
   SERIAL,
   PRESSURE,
   ESCAPE
};

static void
reject(enum reject why)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "reject");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   if (why == DERIVATIVE)
      x = nir_ddx(&b, x);
   nir_def *y = chain(&b, x, 8);
   if (why == EXACT)
      nir_def_as_alu(y)->fp_math_ctrl = nir_fp_exact;
   if (why == PRESSURE)
      y = nir_fadd(&b, y, chain(&b, x, 8));
   if (why == ESCAPE)
      nir_fabs(&b, y);

   if (why == LOOP) {
      nir_loop *loop = nir_push_loop(&b);
      nir_fneg(&b, y);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
   } else {
      nir_push_if(&b, nir_load_front_face(&b, 1));
      if (why == DERIVATIVE_USE)
         nir_ddx(&b, y);
      else if (why == SUBGROUP_USE)
         nir_read_first_invocation(&b, y);
      else
         nir_fneg(&b, y);
      nir_pop_if(&b, NULL);
      if (why == SERIAL)
         nir_fneg(&b, y);
   }

   run(&b, false);
   CHECK(nir_def_block(y) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* A dominating ALU leaf with an external use can stay in place as an input
 * when it does not exceed the sunk root's register width (0 net live growth).
 */
static void
shared_leaf(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "shared_leaf");
   nir_def *coord = nir_load_pixel_coord(&b);
   nir_def *px = nir_u2f32(&b, nir_channel(&b, coord, 0));
   nir_def *live_x = nir_fadd_imm(&b, px, 0.5);
   nir_def *root = chain(&b, nir_fadd(&b, px, live_x), 12);

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_def *left = nir_fneg(&b, root);
   nir_push_else(&b, outer);
   nir_def *right = nir_fabs(&b, root);
   nir_pop_if(&b, outer);
   nir_fadd(&b, live_x, nir_if_phi(&b, left, right));

   run(&b, true);
   CHECK(nir_def_block(px) == nir_start_block(b.impl));
   CHECK(nir_def_block(nir_def_as_alu(left)->src[0].src.ssa) ==
         nir_if_first_then_block(outer));
   CHECK(nir_def_block(nir_def_as_alu(right)->src[0].src.ssa) ==
         nir_if_first_else_block(outer));
   ralloc_free(b.shader);
}

static nir_def *
emit_implicit_tex(nir_builder *b, nir_texop op, nir_def *coord, nir_def *bias)
{
   unsigned num_srcs = bias ? 2 : 1;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (bias)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

enum deriv_branch_kind {
   DERIV_DDX_NESTED,
   DERIV_DDY_SIBLING,
   DERIV_TEX_NESTED,
   DERIV_TXB_SIBLING,
};

static void
reject_derivative_branches(enum deriv_branch_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &options, "reject_deriv");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = chain(&b, x, 10);
   nir_def *uv = nir_vec2(&b, y, x);

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   if (kind == DERIV_DDX_NESTED || kind == DERIV_TEX_NESTED) {
      nir_if *inner = nir_push_if(&b, nir_imm_true(&b));
      if (kind == DERIV_DDX_NESTED)
         nir_ddx(&b, y);
      else
         emit_implicit_tex(&b, nir_texop_tex, uv, NULL);
      nir_pop_if(&b, inner);
      nir_push_else(&b, outer);
      nir_fneg(&b, y);
   } else if (kind == DERIV_DDY_SIBLING) {
      nir_ddy(&b, y);
      nir_push_else(&b, outer);
      nir_fneg(&b, y);
   } else {
      emit_implicit_tex(&b, nir_texop_txb, uv, nir_imm_float(&b, 1.0f));
      nir_push_else(&b, outer);
      nir_fneg(&b, y);
   }
   nir_pop_if(&b, outer);

   run(&b, false);
   CHECK(nir_def_block(y) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* Even when a fragment shader has an explicit derivative inside control flow
 * (causing agx_has_derivative_in_control_flow() to suppress generic
 * nir_move_alu), agx_preprocess_nir() must still run
 * agx_nir_opt_sink_branch_alu() to sink unrelated branch ALU trees while
 * keeping derivative operands in the dominating block.
 */
static void
preprocess_fragment_with_derivative_in_cf(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "preprocess_deriv_cf");
   nir_def *p0 = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *p1 = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *fc = nir_channel(&b, nir_load_frag_coord(&b), 0);

   /* Non-derivative expensive chain (uses frcp so algebraic opts keep
    * >= MIN_CLONE_OPS instructions) consumed by mutually exclusive arms. */
   nir_def *sinkable = p0;
   for (unsigned i = 0; i < 12; i++)
      sinkable = nir_frcp(&b, nir_fadd_imm(&b, sinkable, (float)(i + 1)));

   /* Derivative operand must stay in the dominating start block. */
   nir_def *deriv_in = nir_frcp(&b, nir_fadd_imm(&b, fc, 3.0f));

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_def *d = nir_ddx(&b, deriv_in);
   /* Keep the if non-flattenable for nir_opt_peephole_select. */
   nir_def *left = nir_fadd(&b, sinkable, d);
   for (unsigned i = 0; i < 8; i++)
      left = nir_fsin(&b, nir_fadd_imm(&b, left, (float)(i + 1)));
   nir_push_else(&b, outer);
   nir_def *right = nir_fmul(&b, sinkable, p1);
   for (unsigned i = 0; i < 8; i++)
      right = nir_fcos(&b, nir_fadd_imm(&b, right, (float)(i + 1)));
   nir_pop_if(&b, outer);
   nir_def *res = nir_if_phi(&b, left, right);
   nir_store_output(&b, res, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);

   agx_preprocess_nir(b.shader);
   nir_validate_shader(b.shader, "after agx_preprocess_nir");
   nir_metadata_require(b.impl, nir_metadata_dominance);

   /* Find the surviving if and verify the ddx operand stays in the start block
    * while the unrelated frcp chain was sunk into the arms (no frcp of p0
    * remains in start block, and both arms contain frcp ops). */
   nir_block *start = nir_start_block(b.impl);
   unsigned start_frcps = 0, then_frcps = 0, else_frcps = 0;
   nir_foreach_instr(instr, start) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_frcp)
         start_frcps++;
   }

   nir_if *found_if = NULL;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
      if (node->type == nir_cf_node_if) {
         found_if = nir_cf_node_as_if(node);
         break;
      }
   }
   CHECK(found_if != NULL);

   bool checked_ddx = false;
   nir_foreach_block_in_cf_node(blk, &found_if->cf_node) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_ddx) {
            nir_def *src = nir_instr_as_intrinsic(instr)->src[0].ssa;
            CHECK(nir_def_block(src) == start);
            checked_ddx = true;
         } else if (instr->type == nir_instr_type_alu &&
                    nir_instr_as_alu(instr)->op == nir_op_frcp) {
            if (nir_block_dominates(nir_if_first_then_block(found_if), blk))
               then_frcps++;
            else if (nir_block_dominates(nir_if_first_else_block(found_if), blk))
               else_frcps++;
         }
      }
   }
   CHECK(checked_ddx);
   /* Only the 1 derivative operand frcp stays in the start block; the 12-op
    * unrelated chain was sunk into both arms. */
   CHECK(start_frcps == 1);
   CHECK(then_frcps == 12);
   CHECK(else_frcps == 12);
   ralloc_free(b.shader);
}

/* Do not populate an empty else arm when the then arm is non-empty:
 * turning an empty else into a populated branch defeats agx_opt_empty_else
 * and forces extra control-flow and drain boundaries. Covers both a
 * two-destination cone (then + empty else) and a single-destination empty-else
 * phi edge.
 */
static void
reject_empty_else_arm(bool single_dest)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "reject_empty_else");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = chain(&b, x, 10);

   nir_def *cond = nir_ieq_imm(
      &b, nir_channel(&b, nir_load_local_invocation_id(&b), 0), 0);
   nir_if *nif = nir_push_if(&b, cond);
   nir_def *then_v = single_dest ? nir_fneg(&b, x) : nir_fneg(&b, y);
   nir_pop_if(&b, nif);
   nir_def *res = nir_if_phi(&b, then_v, y);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   run(&b, false);
   CHECK(nir_def_block(y) == nir_start_block(b.impl));
   CHECK(exec_list_is_empty(&nir_if_first_else_block(nif)->instr_list));
   ralloc_free(b.shader);
}

/* Multi-block uses inside a single branch arm sink once to their common
 * dominator with zero code duplication (even below MIN_CLONE_OPS). */
static void
single_arm_nested_uses(void)
{
   for (unsigned mode = 0; mode < 2; mode++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                     "single_arm_lca");
      nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *c1 = nir_load_front_face(&b, 1);
      nir_def *y = chain(&b, x, 4);

      nir_if *outer = nir_push_if(&b, c1);
      if (mode == 0) {
         /* Use in outer->then_entry and in a nested inner->then. */
         nir_fneg(&b, y);
         nir_if *inner = nir_push_if(&b, nir_imm_true(&b));
         nir_fabs(&b, y);
         nir_pop_if(&b, inner);
      } else {
         /* Uses in both arms of a nested if inside outer->then. */
         nir_if *inner = nir_push_if(&b, nir_imm_true(&b));
         nir_fneg(&b, y);
         nir_push_else(&b, inner);
         nir_fabs(&b, y);
         nir_pop_if(&b, inner);
      }
      nir_pop_if(&b, outer);

      run(&b, true);
      CHECK(nir_def_block(y) == nir_if_first_then_block(outer));
      ralloc_free(b.shader);
   }
}

/* Multi-block uses across two mutually exclusive arms split into each arm's
 * dominator LCA cleanly. */
static void
two_arm_nested_uses(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "two_arm_lca");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *c1 = nir_load_front_face(&b, 1);
   nir_def *root = chain(&b, x, 10);

   nir_if *outer = nir_push_if(&b, c1);
   nir_def *l1 = nir_fneg(&b, root);
   nir_if *in_l = nir_push_if(&b, nir_imm_true(&b));
   nir_def *l2 = nir_fabs(&b, root);
   nir_pop_if(&b, in_l);

   nir_push_else(&b, outer);
   nir_def *r1 = nir_fneg(&b, root);
   nir_if *in_r = nir_push_if(&b, nir_imm_true(&b));
   nir_def *r2 = nir_fabs(&b, root);
   nir_pop_if(&b, in_r);
   nir_pop_if(&b, outer);

   run(&b, true);
   nir_def *la = nir_def_as_alu(l1)->src[0].src.ssa;
   nir_def *lb = nir_def_as_alu(l2)->src[0].src.ssa;
   nir_def *ra = nir_def_as_alu(r1)->src[0].src.ssa;
   nir_def *rb = nir_def_as_alu(r2)->src[0].src.ssa;
   CHECK(la == lb && ra == rb && la != ra);
   CHECK(nir_def_block(la) == nir_if_first_then_block(outer));
   CHECK(nir_def_block(ra) == nir_if_first_else_block(outer));
   ralloc_free(b.shader);
}

/* A dominating non-ALU load (e.g. load_global) stays in place as an extra input
 * when its width does not exceed the sunk root, while a wider vec4 load is
 * rejected to avoid increasing live register pressure across the branch. */
static void
dominating_load_extra_input(void)
{
   for (unsigned wide = 0; wide < 2; wide++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "load_extra");
      nir_def *addr = nir_imm_int64(&b, 0x1000);
      nir_def *loaded = nir_load_global(&b, wide ? 4 : 1, 32, addr);
      nir_def *cond_val = wide ? nir_channel(&b, loaded, 3) : loaded;
      nir_def *chain_in = wide ? nir_channel(&b, loaded, 0) : loaded;
      nir_def *cond = nir_fgt_imm(&b, cond_val, 0.0f);
      nir_def *y = chain(&b, chain_in, 6);

      nir_if *nif = nir_push_if(&b, cond);
      nir_store_global(&b, y, nir_imm_int64(&b, 0x2000));
      nir_pop_if(&b, nif);

      run(&b, !wide);
      CHECK(nir_def_block(loaded) == nir_start_block(b.impl));
      if (!wide)
         CHECK(nir_def_block(y) == nir_if_first_then_block(nif));
      else
         CHECK(nir_def_block(y) == nir_start_block(b.impl));
      ralloc_free(b.shader);
   }
}

/* Uses spanning both arms AND the post-if merge block are not mutually
 * exclusive and must be rejected. */
static void
reject_non_exclusive_multi_use(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "reject_3way");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = chain(&b, x, 10);

   nir_if *outer = nir_push_if(&b, nir_load_front_face(&b, 1));
   nir_fneg(&b, y);
   nir_push_else(&b, outer);
   nir_fabs(&b, y);
   nir_pop_if(&b, outer);
   nir_fadd_imm(&b, y, 1.0f);

   run(&b, false);
   CHECK(nir_def_block(y) == nir_start_block(b.impl));
   ralloc_free(b.shader);
}

/* The unprofiled pass can trade a phi for the equally wide tree root.
 * Keep only the short lighting trees before the conditional.
 */
static void
light_phi(bool protect, bool multiply, unsigned length)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "light phi");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_if *select = nir_push_if(&b, nir_fgt_imm(&b, x, 0.0f));
   nir_def *left = nir_fneg(&b, x);
   nir_push_else(&b, select);
   nir_def *right = nir_fabs(&b, x);
   nir_pop_if(&b, select);

   nir_def *phi = nir_if_phi(&b, left, right);
   nir_def *v = chain(&b, phi, length - 1);
   v = multiply ? nir_fmul_imm(&b, v, 2.0) : nir_fadd_imm(&b, v, 2.0);
   nir_if *use = nir_push_if(&b, nir_flt_imm(&b, x, 1.0f));
   nir_store_global(&b, v, nir_imm_int64(&b, 0x2000));
   nir_pop_if(&b, use);

   bool keep = protect && length == (multiply ? 2 : 3);
   nir_validate_shader(b.shader, "before light phi");
   CHECK(agx_nir_opt_sink_branch_alu(b.shader, protect) == !keep);
   CHECK(nir_def_block(v) ==
         (keep ? nir_def_block(phi) : nir_if_first_then_block(use)));
   nir_validate_shader(b.shader, "after light phi");
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   branches(71, 1, 1);
   branches(7, 1, 0);
   branches(129, 1, 0);
   branches(128, 3, 2);
   shared_outputs();
   phi_edge();
   single_arm_nested_uses();
   two_arm_nested_uses();
   dominating_load_extra_input();
   for (unsigned i = 2; i <= 4; i++) {
      light_phi(false, false, i);
      light_phi(true, false, i);
      light_phi(false, true, i);
      light_phi(true, true, i);
   }
   reject_non_exclusive_multi_use();
   reject_empty_else_arm(false);
   reject_empty_else_arm(true);
   shared_leaf();
   for (enum reject why = DERIVATIVE; why <= ESCAPE; why++)
      reject(why);
   for (enum deriv_branch_kind k = DERIV_DDX_NESTED; k <= DERIV_TXB_SIBLING; k++)
      reject_derivative_branches(k);
   preprocess_fragment_with_derivative_in_cf();
   glsl_type_singleton_decref();
   return 0;
}
