/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for agx_nir_reassociate_loop_invariant_fma().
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

static unsigned
count_op_in_block(nir_block *block, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

static void
test_pattern_a_fadd_ffma(unsigned fp_ctrl, unsigned exec_mode, bool multi_use,
                         bool expect_opt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "reassoc_fma_pat_a");
   b.shader->info.float_controls_execution_mode = exec_mode;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *invA = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *invB = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *invC = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_def *xf = nir_i2f32(&b, &i_phi->def);
   nir_def *fma = nir_ffma(&b, invB, xf, invC);
   nir_def_as_alu(fma)->fp_math_ctrl = fp_ctrl;
   nir_def *sum = nir_fadd(&b, invA, fma);
   nir_def_as_alu(sum)->fp_math_ctrl = fp_ctrl;

   nir_def *out = multi_use ? nir_fadd(&b, sum, fma) : sum;
   nir_store_agx(&b, out, base, &i_phi->def, .format = PIPE_FORMAT_R32_FLOAT);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_ige_imm(&b, i_next, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before pat A");
   bool progress = agx_nir_reassociate_loop_invariant_fma(b.shader);
   nir_validate_shader(b.shader, "after pat A");

   CHECK(progress == expect_opt);
   if (expect_opt) {
      CHECK(count_op_in_block(pre, nir_op_fadd) == 1);
      CHECK(count_op_in_block(header, nir_op_fadd) == 0);
      CHECK(count_op_in_block(header, nir_op_ffma) == 1);
      CHECK(!agx_nir_reassociate_loop_invariant_fma(b.shader));
   } else {
      CHECK(count_op_in_block(pre, nir_op_fadd) == 0);
   }

   ralloc_free(b.shader);
}

static void
test_pattern_b_ffma_fadd(bool use_fmul_chain)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "reassoc_fma_pat_b");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *invA = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *invB = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_def *xf = nir_i2f32(&b, &i_phi->def);
   nir_def *add = nir_fadd(&b, xf, invA);
   nir_def *res;
   if (use_fmul_chain) {
      /* Pre-FMA form: (xf + invA) * invB + (-1.0) -> single pass composes
       * Pattern B2 + Pattern A into preheader fadd(fmul(invA, invB), -1.0)
       * + single loop ffma(xf, invB, inv_bias). */
      nir_def *mul = nir_fmul(&b, add, invB);
      res = nir_fadd(&b, mul, nir_imm_float(&b, -1.0f));
   } else {
      res = nir_ffma(&b, add, invB, nir_imm_float(&b, -1.0f));
   }
   nir_store_agx(&b, res, base, &i_phi->def, .format = PIPE_FORMAT_R32_FLOAT);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_ige_imm(&b, i_next, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before pat B");
   CHECK(agx_nir_reassociate_loop_invariant_fma(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after pat B");

   CHECK(count_op_in_block(header, nir_op_fadd) == 0);
   CHECK(count_op_in_block(header, nir_op_fmul) == 0);
   CHECK(count_op_in_block(header, nir_op_ffma) == 1);
   if (use_fmul_chain) {
      CHECK(count_op_in_block(pre, nir_op_fmul) == 1);
      CHECK(count_op_in_block(pre, nir_op_fadd) == 1);
   } else {
      CHECK(count_op_in_block(pre, nir_op_ffma) == 1);
   }
   CHECK(!agx_nir_reassociate_loop_invariant_fma(b.shader));

   ralloc_free(b.shader);
}

static void
test_negative_fuseable_fmul_inside_fadd(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "reassoc_fma_neg_fmul");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *invA = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *invB = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_def *xf = nir_i2f32(&b, &i_phi->def);
   nir_def *inner_mul = nir_fmul_imm(&b, xf, 1.5f);
   nir_def *add = nir_fadd(&b, inner_mul, invA);
   nir_def *outer_mul = nir_fmul(&b, add, invB);
   nir_store_agx(&b, outer_mul, base, &i_phi->def,
                 .format = PIPE_FORMAT_R32_FLOAT);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_ige_imm(&b, i_next, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before neg fmul");
   CHECK(!agx_nir_reassociate_loop_invariant_fma(b.shader));
   nir_validate_shader(b.shader, "after neg fmul");
   ralloc_free(b.shader);
}

static void
test_pattern_c_chained_and_multi_use(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "reassoc_loop_fma_pattern_c");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *inv_scale = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *inv_bias = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *inv_k0 = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *inv_k1 = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *inv_k2 = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *gx_f = nir_u2f32(&b, gx);
   nir_def *inv_ou = nir_fadd_imm(&b, gx_f, 0.25f);
   nir_def *inv_o0 = nir_fadd_imm(&b, gx_f, 0.5f);
   nir_def *inv_o1 = nir_fadd_imm(&b, gx_f, 1.0f);
   nir_def *inv_o2 = nir_fadd_imm(&b, gx_f, 2.0f);
   nir_def *jitter = nir_fmul_imm(&b, gx_f, 0.25f);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_builder_instr_insert(&b, &i_phi->instr);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_builder_instr_insert(&b, &acc_phi->instr);

   nir_def *fi = nir_i2f32(&b, &i_phi->def);

   /* Chained: ffma(jitter, 0.5, fi) -> ffma(inv_k0, t, inv_ou) -> fmul(u, inv_k1) */
   nir_def *t = nir_ffma(&b, jitter, nir_imm_float(&b, 0.5f), fi);
   nir_def *u = nir_ffma(&b, inv_k0, t, inv_ou);
   nir_def *u_px = nir_fmul(&b, u, inv_k1);

   /* 3-user convergent-scale affine chain: ffma(fi, inv_scale, inv_bias) -> 3 ffmas */
   nir_def *aff = nir_ffma(&b, fi, inv_scale, inv_bias);
   nir_def *p0 = nir_ffma(&b, aff, inv_k0, inv_o0);
   nir_def *p1 = nir_ffma(&b, aff, inv_k1, inv_o1);
   nir_def *p2 = nir_ffma(&b, aff, inv_k2, inv_o2);

   nir_def *acc_next =
      nir_fadd(&b, &acc_phi->def, nir_fadd(&b, u_px, nir_fadd(&b, p0, nir_fadd(&b, p1, p2))));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_ige_imm(&b, i_next, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_instr_remove(&i_phi->instr);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_remove(&acc_phi->instr);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_agx(&b, acc_next, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_FLOAT);

   nir_validate_shader(b.shader, "before pattern C");
   CHECK(agx_nir_reassociate_loop_invariant_fma(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after pattern C");

   /* Both chained ops (t, u) and multi-use aff collapse in the loop header,
    * leaving only the 4 final ffmas (u_px, p0, p1, p2) and 0 fmuls in header. */
   CHECK(count_op_in_block(header, nir_op_ffma) == 4);
   CHECK(count_op_in_block(header, nir_op_fmul) == 0);

   ralloc_free(b.shader);
}

int
main(void)
{
   /* Pattern A: fadd(invA, ffma(invB, X, invC)) -> ffma(invB, X, invA + invC). */
   test_pattern_a_fadd_ffma(0, 0, false, true);
   /* Negative: exact / preserve_nan / RTZ / DenormPreserve / multi-use. */
   test_pattern_a_fadd_ffma(nir_fp_exact, 0, false, false);
   test_pattern_a_fadd_ffma(nir_fp_preserve_nan, 0, false, false);
   test_pattern_a_fadd_ffma(0, FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32, false,
                            false);
   test_pattern_a_fadd_ffma(0, FLOAT_CONTROLS_DENORM_PRESERVE_FP32, false,
                            false);
   test_pattern_a_fadd_ffma(0, 0, true, false);

   /* Pattern B: ffma(fadd(X, invA), invB, -1.0) and pre-FMA fmul+fadd form. */
   test_pattern_b_ffma_fadd(false);
   test_pattern_b_ffma_fadd(true);
   /* Pattern C: chained ffma(inv, inv, X) -> ffma -> fmul and 3-user affine. */
   test_pattern_c_chained_and_multi_use();
   /* Negative: do not steal fadd from a fuseable fmul. */
   test_negative_fuseable_fmul_inside_fadd();

   if (failures) {
      fprintf(stderr, "test-reassoc-loop-fma: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
