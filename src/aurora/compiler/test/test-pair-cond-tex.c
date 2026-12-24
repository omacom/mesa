/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for agx_nir_opt_pair_cond_tex().
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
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

static nir_def *
emit_txf2d(nir_builder *b, nir_def *coord3, nir_def *tex_off, nir_texop op)
{
   bool has_lod = (op == nir_texop_txf);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, has_lod ? 3 : 2);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   unsigned s = 0;
   if (has_lod)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord3);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_off);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_tex_in_shader(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
      }
   }
   return n;
}

static bool
has_back_to_back_tex(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         bool prev_tex = false;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               if (prev_tex)
                  return true;
               prev_tex = true;
            } else {
               prev_tex = false;
            }
         }
      }
   }
   return false;
}

static unsigned
count_bcsel_in_block(nir_block *block)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_bcsel)
         n++;
   }
   return n;
}

/* Build the bilateral denoiser pattern:
 *   if (or_cond) {
 *      if (c1) { t1 = txf(coord1, h1); acc[0..K-1] = ffma(t1.c, w1, acc); }
 *      if (c2) { t2 = txf(coord2, h2); acc[0..K-1] = ffma(t2.c, w2, acc); }
 *   }
 */
static void
test_bilateral_pattern(unsigned num_ch, bool use_bcsel_or, bool diff_handle,
                       nir_texop tex_op, bool side_effect, bool expect_opt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "pair_cond_tex");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *h1 = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *h2 = diff_handle ? nir_load_preamble(&b, 1, 32, .base = 6) : h1;
   nir_def *px = nir_load_pixel_coord(&b);
   nir_def *x = nir_u2u32(&b, nir_channel(&b, px, 0));
   nir_def *y = nir_u2u32(&b, nir_channel(&b, px, 1));
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *acc_in[4];
   for (unsigned k = 0; k < num_ch; ++k)
      acc_in[k] = nir_imm_float(&b, (float)k);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_phi_instr *acc_phi[4];
   for (unsigned k = 0; k < num_ch; ++k) {
      acc_phi[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi[k]->instr, &acc_phi[k]->def, 1, 32);
      nir_phi_instr_add_src(acc_phi[k], pre, acc_in[k]);
      nir_builder_instr_insert(&b, &acc_phi[k]->instr);
   }

   nir_def *x1 = nir_iadd(&b, x, &i_phi->def);
   nir_def *x2 = nir_isub(&b, x, &i_phi->def);
   nir_def *coord1 = nir_vec3(&b, x1, y, zero);
   nir_def *coord2 = nir_vec3(&b, x2, y, zero);
   nir_def *w1 = nir_u2f32(&b, x1);
   nir_def *w2 = nir_u2f32(&b, x2);
   nir_def *c1 = nir_flt(&b, nir_imm_float(&b, 0.0f), w1);
   nir_def *c2 = nir_flt(&b, nir_imm_float(&b, 0.0f), w2);
   nir_def *guard = use_bcsel_or ? nir_bcsel(&b, c1, nir_imm_true(&b), c2)
                                 : nir_ior(&b, c1, c2);

   nir_if *outer = nir_push_if(&b, guard);
   nir_if *if1 = nir_push_if(&b, c1);
   nir_def *t1 = emit_txf2d(&b, coord1, h1, tex_op);
   nir_def *a1[4];
   for (unsigned k = 0; k < num_ch; ++k)
      a1[k] = nir_ffma(&b, nir_channel(&b, t1, k), w1, &acc_phi[k]->def);
   if (side_effect)
      nir_store_agx(&b, a1[0], base, zero, .format = PIPE_FORMAT_R32_FLOAT);
   nir_block *b6 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if1);
   nir_block *b7 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if1);

   nir_phi_instr *mid[4];
   for (unsigned k = 0; k < num_ch; ++k) {
      mid[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&mid[k]->instr, &mid[k]->def, 1, 32);
      nir_phi_instr_add_src(mid[k], b6, a1[k]);
      nir_phi_instr_add_src(mid[k], b7, &acc_phi[k]->def);
      nir_builder_instr_insert(&b, &mid[k]->instr);
   }

   nir_if *if2 = nir_push_if(&b, c2);
   nir_def *t2 = emit_txf2d(&b, coord2, h2, tex_op);
   nir_def *a2[4];
   for (unsigned k = 0; k < num_ch; ++k)
      a2[k] = nir_ffma(&b, nir_channel(&b, t2, k), w2, &mid[k]->def);
   if (side_effect)
      nir_store_agx(&b, a2[0], base, zero, .format = PIPE_FORMAT_R32_FLOAT);
   nir_block *b9 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if2);
   nir_block *b10 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if2);

   /* Deliberately reverse b11 phi order (as seen in live shaders). */
   nir_phi_instr *out11[4];
   for (unsigned k = num_ch; k-- > 0;) {
      out11[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&out11[k]->instr, &out11[k]->def, 1, 32);
      nir_phi_instr_add_src(out11[k], b9, a2[k]);
      nir_phi_instr_add_src(out11[k], b10, &mid[k]->def);
      nir_builder_instr_insert(&b, &out11[k]->instr);
   }
   nir_block *b11 = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, outer);
   nir_block *b12 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_phi_instr *out13[4];
   for (unsigned k = 0; k < num_ch; ++k) {
      out13[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&out13[k]->instr, &out13[k]->def, 1, 32);
      nir_phi_instr_add_src(out13[k], b11, &out11[k]->def);
      nir_phi_instr_add_src(out13[k], b12, &acc_phi[k]->def);
      nir_builder_instr_insert(&b, &out13[k]->instr);
   }

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_ige_imm(&b, i_next, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   for (unsigned k = 0; k < num_ch; ++k) {
      nir_instr_remove(&acc_phi[k]->instr);
      nir_phi_instr_add_src(acc_phi[k], latch, &out13[k]->def);
      nir_instr_insert(nir_before_block(header), &acc_phi[k]->instr);
   }
   nir_pop_loop(&b, loop);

   nir_def *res = (num_ch == 1)
                     ? &out13[0]->def
                     : nir_vec4(&b, &out13[0]->def, &out13[1]->def,
                                &out13[2]->def, &out13[3]->def);
   nir_store_agx(&b, res, base, zero,
                 .format = (num_ch == 1) ? PIPE_FORMAT_R32_FLOAT
                                         : PIPE_FORMAT_R32G32B32A32_FLOAT);

   nir_validate_shader(b.shader, "before pair_cond_tex");
   bool progress = agx_nir_opt_pair_cond_tex(b.shader);
   nir_validate_shader(b.shader, "after pair_cond_tex");

   CHECK(progress == expect_opt);
   if (expect_opt) {
      CHECK(count_tex_in_shader(b.shader) == 3);
      CHECK(has_back_to_back_tex(b.shader));

      /* Verify the XOR else-arm emitted only 2 bcsels: one for coord.x
       * (skipping identical .y and .z) and one memoized weight bcsel. */
      nir_cf_node *inner_if_node =
         nir_cf_node_next(exec_node_data(nir_cf_node,
                                         exec_list_get_head(&outer->then_list),
                                         node));
      CHECK(inner_if_node && inner_if_node->type == nir_cf_node_if);
      nir_if *new_if = nir_cf_node_as_if(inner_if_node);
      nir_block *new_else = nir_if_first_else_block(new_if);
      CHECK(count_bcsel_in_block(new_else) == 2);

      /* Re-running must be idempotent. */
      CHECK(!agx_nir_opt_pair_cond_tex(b.shader));
   } else {
      CHECK(count_tex_in_shader(b.shader) == 2);
      CHECK(!has_back_to_back_tex(b.shader));
   }

   ralloc_free(b.shader);
}

static void
test_swizzled_vec4_init_accum(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "pair_cond_tex_swizzled_vec4");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *tex_h = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
   nir_def *px = nir_channel(&b, p, 0);
   nir_def *py = nir_channel(&b, p, 1);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *c0 = nir_vec3(&b, px, py, zero);
   nir_def *init_vec = emit_txf2d(&b, c0, tex_h, nir_texop_txf);
   nir_def *init_mov[4];
   for (unsigned k = 0; k < 4; ++k)
      init_mov[k] = nir_channel(&b, init_vec, k);

   nir_def *w1 = nir_u2f32(&b, px);
   nir_def *w2 = nir_u2f32(&b, py);
   nir_def *c1 = nir_flt(&b, nir_imm_float(&b, 0.0f), w1);
   nir_def *c2 = nir_flt(&b, nir_imm_float(&b, 0.0f), w2);
   nir_def *either = nir_bcsel(&b, c1, nir_imm_true(&b), c2);

   nir_def *coord1 = nir_vec3(&b, nir_iadd_imm(&b, px, 1), py, zero);
   nir_def *coord2 = nir_vec3(&b, nir_iadd_imm(&b, px, -1), py, zero);

   nir_if *outer = nir_push_if(&b, either);

   nir_if *if1 = nir_push_if(&b, c1);
   nir_def *t1 = emit_txf2d(&b, coord1, tex_h, nir_texop_txf);
   nir_def *a1[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_alu_instr *fma = nir_alu_instr_create(b.shader, nir_op_ffma);
      fma->src[0].src = nir_src_for_ssa(t1);
      fma->src[0].swizzle[0] = k;
      fma->src[1].src = nir_src_for_ssa(w1);
      fma->src[2].src = nir_src_for_ssa(init_vec);
      fma->src[2].swizzle[0] = k;
      nir_def_init(&fma->instr, &fma->def, 1, 32);
      nir_builder_instr_insert(&b, &fma->instr);
      a1[k] = &fma->def;
   }
   nir_block *b4 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if1);
   nir_block *b5 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if1);

   nir_phi_instr *mid[4];
   for (unsigned k = 0; k < 4; ++k) {
      mid[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&mid[k]->instr, &mid[k]->def, 1, 32);
      nir_phi_instr_add_src(mid[k], b4, a1[k]);
      nir_phi_instr_add_src(mid[k], b5, init_mov[k]);
      nir_builder_instr_insert(&b, &mid[k]->instr);
   }

   nir_if *if2 = nir_push_if(&b, c2);
   nir_def *t2 = emit_txf2d(&b, coord2, tex_h, nir_texop_txf);
   nir_def *a2[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_alu_instr *fma = nir_alu_instr_create(b.shader, nir_op_ffma);
      fma->src[0].src = nir_src_for_ssa(t2);
      fma->src[0].swizzle[0] = k;
      fma->src[1].src = nir_src_for_ssa(w2);
      fma->src[2].src = nir_src_for_ssa(&mid[k]->def);
      nir_def_init(&fma->instr, &fma->def, 1, 32);
      nir_builder_instr_insert(&b, &fma->instr);
      a2[k] = &fma->def;
   }
   nir_block *b7 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if2);
   nir_block *b8 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if2);

   nir_phi_instr *out9[4];
   for (unsigned k = 0; k < 4; ++k) {
      out9[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&out9[k]->instr, &out9[k]->def, 1, 32);
      nir_phi_instr_add_src(out9[k], b7, a2[k]);
      nir_phi_instr_add_src(out9[k], b8, &mid[k]->def);
      nir_builder_instr_insert(&b, &out9[k]->instr);
   }
   nir_block *b9 = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, outer);
   nir_block *b10 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_phi_instr *out11[4];
   for (unsigned k = 0; k < 4; ++k) {
      out11[k] = nir_phi_instr_create(b.shader);
      nir_def_init(&out11[k]->instr, &out11[k]->def, 1, 32);
      nir_phi_instr_add_src(out11[k], b9, &out9[k]->def);
      nir_phi_instr_add_src(out11[k], b10, init_mov[k]);
      nir_builder_instr_insert(&b, &out11[k]->instr);
   }

   nir_def *res =
      nir_vec4(&b, &out11[0]->def, &out11[1]->def, &out11[2]->def, &out11[3]->def);
   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32G32B32A32_FLOAT);

   nir_validate_shader(b.shader, "before swizzled vec4 pair_cond_tex");
   CHECK(agx_nir_opt_pair_cond_tex(b.shader));
   nir_validate_shader(b.shader, "after swizzled vec4 pair_cond_tex");
   CHECK(count_tex_in_shader(b.shader) == 4);
   CHECK(has_back_to_back_tex(b.shader));
   CHECK(!agx_nir_opt_pair_cond_tex(b.shader));

   ralloc_free(b.shader);
}

/* Symmetric 2-tap filter with sunk differing load_const offsets (+1,0)/(-1,0),
 * swapped commutative ffma(t1, w1, acc) vs ffma(w2, t2, acc), and reordered
 * texture sources between arm 1 and arm 2. */
static void
test_symmetric_const_offsets_commutative_and_reordered_tex(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "pair_cond_tex_sym_const_comm");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *px = nir_channel(&b, gid, 0);
   nir_def *py = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *tex_h = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *init = nir_imm_float(&b, 0.0f);

   nir_def *w1 = nir_u2f32(&b, px);
   nir_def *w2 = nir_u2f32(&b, py);
   nir_def *c1 = nir_flt(&b, nir_imm_float(&b, 0.0f), w1);
   nir_def *c2 = nir_flt(&b, nir_imm_float(&b, 0.0f), w2);
   nir_def *either = nir_ior(&b, c1, c2);
   nir_def *xy = nir_vec2(&b, px, py);

   nir_if *outer = nir_push_if(&b, either);

   nir_if *if1 = nir_push_if(&b, c1);
   nir_def *off1 = nir_imm_ivec2(&b, 1, 0);
   nir_def *c1_xy = nir_iadd(&b, xy, off1);
   nir_def *coord1 = nir_vec3(&b, nir_channel(&b, c1_xy, 0),
                              nir_channel(&b, c1_xy, 1), zero);
   nir_tex_instr *t1 = nir_tex_instr_create(b.shader, 2);
   t1->op = nir_texop_txf;
   t1->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t1->is_array = true;
   t1->coord_components = 3;
   t1->dest_type = nir_type_float32;
   t1->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord1);
   t1->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   nir_def_init(&t1->instr, &t1->def, 4, 32);
   nir_builder_instr_insert(&b, &t1->instr);
   nir_def *a1 = nir_ffma(&b, nir_channel(&b, &t1->def, 0), w1, init);
   nir_block *b4 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if1);
   nir_block *b5 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if1);

   nir_phi_instr *mid = nir_phi_instr_create(b.shader);
   nir_def_init(&mid->instr, &mid->def, 1, 32);
   nir_phi_instr_add_src(mid, b4, a1);
   nir_phi_instr_add_src(mid, b5, init);
   nir_builder_instr_insert(&b, &mid->instr);

   nir_if *if2 = nir_push_if(&b, c2);
   nir_def *off2 = nir_imm_ivec2(&b, -1, 0);
   nir_def *c2_xy = nir_iadd(&b, xy, off2);
   nir_def *coord2 = nir_vec3(&b, nir_channel(&b, c2_xy, 0),
                              nir_channel(&b, c2_xy, 1), zero);
   /* Reversed tex src order: texture_handle first, coord second. */
   nir_tex_instr *t2 = nir_tex_instr_create(b.shader, 2);
   t2->op = nir_texop_txf;
   t2->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t2->is_array = true;
   t2->coord_components = 3;
   t2->dest_type = nir_type_float32;
   t2->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   t2->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord2);
   nir_def_init(&t2->instr, &t2->def, 4, 32);
   nir_builder_instr_insert(&b, &t2->instr);
   /* Swapped commutative ffma inputs: (w2, t2) vs (t1, w1). */
   nir_def *a2 = nir_ffma(&b, w2, nir_channel(&b, &t2->def, 0), &mid->def);
   nir_block *b7 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if2);
   nir_block *b8 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if2);

   nir_phi_instr *out9 = nir_phi_instr_create(b.shader);
   nir_def_init(&out9->instr, &out9->def, 1, 32);
   nir_phi_instr_add_src(out9, b7, a2);
   nir_phi_instr_add_src(out9, b8, &mid->def);
   nir_builder_instr_insert(&b, &out9->instr);
   nir_block *b9 = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, outer);
   nir_block *b10 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_phi_instr *out11 = nir_phi_instr_create(b.shader);
   nir_def_init(&out11->instr, &out11->def, 1, 32);
   nir_phi_instr_add_src(out11, b9, &out9->def);
   nir_phi_instr_add_src(out11, b10, init);
   nir_builder_instr_insert(&b, &out11->instr);

   nir_store_agx(&b, &out11->def, base, zero, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before sym_const_comm");
   CHECK(agx_nir_opt_pair_cond_tex(b.shader));
   nir_validate_shader(b.shader, "after sym_const_comm");
   CHECK(count_tex_in_shader(b.shader) == 3);
   CHECK(has_back_to_back_tex(b.shader));
   CHECK(!agx_nir_opt_pair_cond_tex(b.shader));

   ralloc_free(b.shader);
}

/* De Morgan outer guard `if (!c1 && !c2) {} else { if (!c1) {} else { ... }
 * if (!c2) {} else { ... } }` pairs cleanly across else-arm bodies. */
static void
test_demorgan_outer_and_else_arm_bodies(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "pair_cond_tex_demorgan");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *px = nir_channel(&b, gid, 0);
   nir_def *py = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *tex_h = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *init = nir_imm_float(&b, 0.0f);

   nir_def *w1 = nir_u2f32(&b, px);
   nir_def *w2 = nir_u2f32(&b, py);
   nir_def *c1 = nir_flt(&b, nir_imm_float(&b, 0.0f), w1);
   nir_def *c2 = nir_flt(&b, nir_imm_float(&b, 0.0f), w2);
   nir_def *nc1 = nir_inot(&b, c1);
   nir_def *nc2 = nir_inot(&b, c2);
   nir_def *neither = nir_iand(&b, nc1, nc2);

   nir_def *coord1 = nir_vec3(&b, nir_iadd_imm(&b, px, 1), py, zero);
   nir_def *coord2 = nir_vec3(&b, nir_iadd_imm(&b, px, -1), py, zero);

   nir_if *outer = nir_push_if(&b, neither);
   nir_block *outer_then = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, outer);

   nir_if *if1 = nir_push_if(&b, nc1);
   nir_block *if1_then = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if1);
   nir_def *t1 = emit_txf2d(&b, coord1, tex_h, nir_texop_txf);
   nir_def *a1 = nir_ffma(&b, nir_channel(&b, t1, 0), w1, init);
   nir_block *if1_else = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if1);

   nir_phi_instr *mid = nir_phi_instr_create(b.shader);
   nir_def_init(&mid->instr, &mid->def, 1, 32);
   nir_phi_instr_add_src(mid, if1_then, init);
   nir_phi_instr_add_src(mid, if1_else, a1);
   nir_builder_instr_insert(&b, &mid->instr);

   nir_if *if2 = nir_push_if(&b, nc2);
   nir_block *if2_then = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if2);
   nir_def *t2 = emit_txf2d(&b, coord2, tex_h, nir_texop_txf);
   nir_def *a2 = nir_ffma(&b, nir_channel(&b, t2, 0), w2, &mid->def);
   nir_block *if2_else = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if2);

   nir_phi_instr *out9 = nir_phi_instr_create(b.shader);
   nir_def_init(&out9->instr, &out9->def, 1, 32);
   nir_phi_instr_add_src(out9, if2_then, &mid->def);
   nir_phi_instr_add_src(out9, if2_else, a2);
   nir_builder_instr_insert(&b, &out9->instr);
   nir_block *outer_else_end = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_phi_instr *out11 = nir_phi_instr_create(b.shader);
   nir_def_init(&out11->instr, &out11->def, 1, 32);
   nir_phi_instr_add_src(out11, outer_then, init);
   nir_phi_instr_add_src(out11, outer_else_end, &out9->def);
   nir_builder_instr_insert(&b, &out11->instr);

   nir_store_agx(&b, &out11->def, base, zero, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before demorgan pair_cond_tex");
   CHECK(agx_nir_opt_pair_cond_tex(b.shader));
   nir_validate_shader(b.shader, "after demorgan pair_cond_tex");
   CHECK(count_tex_in_shader(b.shader) == 3);
   CHECK(has_back_to_back_tex(b.shader));
   CHECK(!agx_nir_opt_pair_cond_tex(b.shader));

   ralloc_free(b.shader);
}

/* Negative: differing sunk constants feeding a constant-only ALU source slot
 * (`extr_agx` src[3]) must not be merged via bcsel. */
static void
test_rejects_differing_const_only_alu_slot(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "pair_cond_tex_const_only_slot");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *px = nir_channel(&b, gid, 0);
   nir_def *py = nir_channel(&b, gid, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *init = nir_imm_int(&b, 0);

   nir_def *c1 = nir_ine_imm(&b, px, 0);
   nir_def *c2 = nir_ine_imm(&b, py, 0);
   nir_def *either = nir_ior(&b, c1, c2);
   nir_def *coord1 = nir_vec3(&b, px, py, zero);
   nir_def *coord2 = nir_vec3(&b, py, px, zero);

   nir_if *outer = nir_push_if(&b, either);

   nir_if *if1 = nir_push_if(&b, c1);
   nir_def *t1 = emit_txf2d(&b, coord1, tex_off, nir_texop_txf);
   nir_def *e1 = nir_extr_agx(&b, nir_channel(&b, t1, 0), nir_channel(&b, t1, 1),
                              zero, nir_imm_int(&b, 8));
   nir_def *a1 = nir_iadd(&b, init, e1);
   nir_block *b4 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if1);
   nir_block *b5 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if1);

   nir_phi_instr *mid = nir_phi_instr_create(b.shader);
   nir_def_init(&mid->instr, &mid->def, 1, 32);
   nir_phi_instr_add_src(mid, b4, a1);
   nir_phi_instr_add_src(mid, b5, init);
   nir_builder_instr_insert(&b, &mid->instr);

   nir_if *if2 = nir_push_if(&b, c2);
   nir_def *t2 = emit_txf2d(&b, coord2, tex_off, nir_texop_txf);
   nir_def *e2 = nir_extr_agx(&b, nir_channel(&b, t2, 0), nir_channel(&b, t2, 1),
                              zero, nir_imm_int(&b, 16));
   nir_def *a2 = nir_iadd(&b, &mid->def, e2);
   nir_block *b7 = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, if2);
   nir_block *b8 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, if2);

   nir_phi_instr *out9 = nir_phi_instr_create(b.shader);
   nir_def_init(&out9->instr, &out9->def, 1, 32);
   nir_phi_instr_add_src(out9, b7, a2);
   nir_phi_instr_add_src(out9, b8, &mid->def);
   nir_builder_instr_insert(&b, &out9->instr);
   nir_block *b9 = nir_cursor_current_block(b.cursor);

   nir_push_else(&b, outer);
   nir_block *b10 = nir_cursor_current_block(b.cursor);
   nir_pop_if(&b, outer);

   nir_phi_instr *out11 = nir_phi_instr_create(b.shader);
   nir_def_init(&out11->instr, &out11->def, 1, 32);
   nir_phi_instr_add_src(out11, b9, &out9->def);
   nir_phi_instr_add_src(out11, b10, init);
   nir_builder_instr_insert(&b, &out11->instr);

   nir_store_agx(&b, &out11->def, base, zero, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before const_only_slot");
   CHECK(!agx_nir_opt_pair_cond_tex(b.shader));
   nir_validate_shader(b.shader, "after const_only_slot");
   ralloc_free(b.shader);
}

static void
test_noop_nested_if_without_tex_skips_dominance(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "pair_cond_tex_noop_no_tex");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *tex_off = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *in0 = nir_load_agx(&b, 1, 32, base, zero, .format = PIPE_FORMAT_R32_UINT);
   nir_def *in1 = nir_load_agx(&b, 1, 32, base, nir_imm_int(&b, 4),
                               .format = PIPE_FORMAT_R32_UINT);
   /* Top-level texture outside nested ifs must not trigger dominance either. */
   nir_def *top_tex =
      emit_txf2d(&b, nir_vec3(&b, in0, in1, zero), tex_off, nir_texop_txf);
   nir_def *c1 = nir_ine_imm(&b, in0, 0);
   nir_def *c2 = nir_ine_imm(&b, in1, 0);

   nir_if *outer = nir_push_if(&b, nir_ior(&b, c1, c2));
   nir_if *if1 = nir_push_if(&b, c1);
   nir_def *v1 = nir_iadd_imm(&b, nir_channel(&b, top_tex, 0), 1);
   nir_pop_if(&b, if1);
   nir_def *p1 = nir_if_phi(&b, v1, in0);
   nir_if *if2 = nir_push_if(&b, c2);
   nir_def *v2 = nir_iadd_imm(&b, p1, 2);
   nir_pop_if(&b, if2);
   nir_def *p2 = nir_if_phi(&b, v2, p1);
   nir_pop_if(&b, outer);
   nir_def *res = nir_if_phi(&b, p2, in0);

   nir_store_agx(&b, res, base, zero, .format = PIPE_FORMAT_R32_UINT);

   nir_metadata_invalidate(b.shader);
   CHECK(!agx_nir_opt_pair_cond_tex(b.shader));
   CHECK((b.impl->valid_metadata & nir_metadata_dominance) == 0);
   nir_validate_shader(b.shader, "after noop nested if without tex");
   ralloc_free(b.shader);
}

int
main(void)
{
   /* 4-channel bilateral with bcsel(c1, true, c2) outer guard (s23/s26). */
   test_bilateral_pattern(4, true, false, nir_texop_txf, false, true);
   /* 1-channel bilateral with ior(c1, c2) outer guard (s31). */
   test_bilateral_pattern(1, false, false, nir_texop_txf, false, true);
   /* 4-channel non-loop bilateral with swizzled vec4 init vs scalar mov phi. */
   test_swizzled_vec4_init_accum();
   /* Symmetric sunk constants + swapped commutative ffma + reordered tex srcs. */
   test_symmetric_const_offsets_commutative_and_reordered_tex();
   /* De Morgan outer guard + inverted else-arm inner ifs. */
   test_demorgan_outer_and_else_arm_bodies();
   /* Negative: differing sunk constants in constant-only ALU source slot. */
   test_rejects_differing_const_only_alu_slot();
   /* Negative: different texture handles. */
   test_bilateral_pattern(4, true, true, nir_texop_txf, false, false);
   /* Negative: implicit derivative texture op. */
   test_bilateral_pattern(4, true, false, nir_texop_tex, false, false);
   /* Negative: side-effecting store in conditional arms. */
   test_bilateral_pattern(1, false, false, nir_texop_txf, true, false);
   /* No-op: nested if with no tex inside skips dominance analysis. */
   test_noop_nested_if_without_tex_skips_dominance();

   if (failures) {
      fprintf(stderr, "test-pair-cond-tex: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
