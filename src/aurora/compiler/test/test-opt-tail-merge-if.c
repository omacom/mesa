/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_tail_merge_if:
 *  - simple block tail merge with boundary phi insertion and after-if phi collapse
 *  - nested nir_if and nir_loop (with break and loop phis) tail merge
 *  - differing external defs and multi-pair boundary inputs (u_t paired with two u_e)
 *  - load_const placement asymmetry across arms
 *  - negative: mismatched fp_math_ctrl
 *  - negative: mismatched memory access flags
 *  - negative: divergent break / jump exiting arm
 *  - negative: subgroup op under divergent if (vs allowed under uniform if)
 *  - negative: execution barrier in suffix
 *  - negative: unmatched trailing side-effecting store blocks sinking
 *  - negative: tiny tail below threshold
 */

#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static unsigned
count_loops(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_loop(loop, impl)
         n++;
   }
   return n;
}

static unsigned
count_phis(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block)
            n++;
      }
   }
   return n;
}

static unsigned
count_intrinsic(const nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
emit_alu_chain(nir_builder *b, nir_def *v, unsigned steps,
               unsigned fp_math_ctrl)
{
   for (unsigned i = 0; i < steps; i++) {
      unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = fp_math_ctrl;
      v = nir_ffma(b, v, nir_imm_float(b, 1.001f + 0.001f * i),
                   nir_imm_float(b, 0.5f));
      b->fp_math_ctrl = saved;
   }
   return v;
}

static void
test_simple_block_tail_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_simple");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *p = nir_fmul_imm(&b, x, 2.0f);
      t_res = emit_alu_chain(&b, p, 28, nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *p = nir_fadd_imm(&b, x, 3.0f);
      p = nir_fsub(&b, p, nir_imm_float(&b, 0.5f));
      e_res = emit_alu_chain(&b, p, 28, nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *merged = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, merged, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before simple");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after simple");

   /* Suffix merged: 56 -> 28 ffmas, old after-if phi collapsed, 1 boundary phi inserted. */
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
   CHECK(count_phis(b.shader) == 1);

   ralloc_free(b.shader);
}

static void
test_nested_if_and_loop_tail_merge(unsigned work, unsigned uniforms,
                                   bool guarded, bool third_loop,
                                   bool expect_merge)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_nested_cf");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *ucond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *ext_a = nir_fadd_imm(&b, x, 1.0f);
   nir_def *ext_b = nir_fadd_imm(&b, x, 2.0f);
   nir_def *t_out, *e_out;

   nir_push_if(&b, ucond);
   {
      /* Short prefix in then arm. */
      nir_def *p = nir_fmul_imm(&b, x, 2.0f);
      /* Tail starts mid-block here: */
      nir_def *acc_init = nir_fadd(&b, p, ext_a);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc_t");
      nir_variable *i_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i_t");
      nir_store_var(&b, acc_var, acc_init, 1);
      nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

      if (guarded)
         nir_push_if(&b, ucond2);
      nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, limit));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, acc_var);
         av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
         nir_store_var(&b, acc_var, av, 1);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      if (guarded)
         nir_pop_if(&b, NULL);

      nir_def *after_loop = nir_load_var(&b, acc_var);
      nir_def *nt, *ne;
      nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
      /* A chain of ALU and preamble loads independent of the loop feeds
       * the common multiply. Count the uniform uses in the ALU budget.
       */
      nir_def *factor = ext_a;
      for (unsigned i = 0; i < work; ++i) {
         nir_def *src = i < uniforms
                           ? nir_load_preamble(&b, 1, 32, .base = 10 + 2 * i)
                           : ext_a;
         factor = nir_fadd(&b, factor, src);
      }
      nt = nir_fmul(&b, after_loop, factor);
      nir_push_else(&b, NULL);
      ne = nir_fadd(&b, after_loop, ext_a);
      nir_pop_if(&b, NULL);
      t_out = nir_if_phi(&b, nt, ne);
   }
   nir_push_else(&b, NULL);
   {
      /* Different prefix with its own nested if in else arm (like CompositeFS). */
      nir_def *p1, *p2;
      nir_push_if(&b, ucond2);
      p1 = nir_fadd_imm(&b, x, 5.0f);
      nir_push_else(&b, NULL);
      p2 = nir_fadd_imm(&b, x, 7.0f);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, p1, p2);

      /* Identical tail starts mid-block after the else prefix phi! */
      nir_def *acc_init = nir_fadd(&b, p, ext_b);

      nir_variable *acc_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc_e");
      nir_variable *i_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i_e");
      nir_store_var(&b, acc_var, acc_init, 1);
      nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

      if (guarded)
         nir_push_if(&b, ucond2);
      nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, limit));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, acc_var);
         av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
         nir_store_var(&b, acc_var, av, 1);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      if (guarded)
         nir_pop_if(&b, NULL);

      nir_def *after_loop = nir_load_var(&b, acc_var);
      nir_def *nt, *ne;
      nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
      nt = nir_fmul(&b, after_loop, ext_b);
      nir_push_else(&b, NULL);
      ne = nir_fadd(&b, after_loop, ext_b);
      nir_pop_if(&b, NULL);
      e_out = nir_if_phi(&b, nt, ne);
   }
   nir_pop_if(&b, NULL);

   nir_def *out = nir_if_phi(&b, t_out, e_out);
   nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

   if (third_loop) {
      nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }

   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before nested cf");
   CHECK(count_loops(b.shader) == 2u + third_loop);

   if (work) {
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      /* A late pass must account for metadata in the preamble too. */
      nir_shader_get_preamble(b.shader);
      bool merged = false;
      NIR_PASS(merged, b.shader, agx_nir_opt_tail_merge_loop_pair);
      CHECK(merged == expect_merge);
   } else {
      CHECK(agx_nir_opt_tail_merge_if(b.shader));
   }
   nir_validate_shader(b.shader, "after nested cf");
   CHECK(count_loops(b.shader) == 2u + third_loop - expect_merge);
   CHECK(count_alu_op(b.shader, nir_op_ffma) == (expect_merge ? 12 : 24));

   ralloc_free(b.shader);
}

static void
test_const_asymmetry_and_multi_pair_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_const_asym");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *y = nir_fadd_imm(&b, x, 11.0f);
   nir_def *z = nir_fadd_imm(&b, x, 13.0f);
   nir_def *outer_k = nir_imm_float(&b, 42.0f);
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      /* Use x twice in then arm, while else uses y and z (same u_t paired with two u_e).
       * Also use local load_const(42.0) in then vs outer_k in else. */
      nir_def *local_k = nir_imm_float(&b, 42.0f);
      nir_def *v = nir_ffma(&b, x, local_k, x);
      t_res = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = nir_ffma(&b, y, outer_k, z);
      e_res = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before const asym");
   CHECK(agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after const asym");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 27);
   /* Two distinct boundary phis: (x, y) and (x, z); equal const 42.0 needs no phi. */
   CHECK(count_phis(b.shader) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_fp_math_ctrl(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_fp_mismatch");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   t_res = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                          nir_fp_preserve_nan);
   nir_push_else(&b, NULL);
   e_res = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28, nir_fp_fast_math);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before fp mismatch");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after fp mismatch");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_memory_access(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_mem_access_mismatch");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                  nir_fp_fast_math);
      nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4,
                       .access = ACCESS_COHERENT);
      t_res = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                  nir_fp_fast_math);
      nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4,
                       .access = 0);
      e_res = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, nir_iadd_imm(&b, base, 4), .write_mask = 0x1,
                    .align_mul = 4);

   nir_validate_shader(b.shader, "before mem access mismatch");
   /* Mismatched trailing store blocks sinking the 28 ALU ops before it! */
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after mem access mismatch");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_divergent_break(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_div_break");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));

   nir_push_loop(&b);
   {
      nir_push_if(&b, ucond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4);
         nir_jump(&b, nir_jump_break);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_store_global(&b, v, base, .write_mask = 0x1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      nir_jump(&b, nir_jump_break);
   }
   nir_pop_loop(&b, NULL);

   nir_validate_shader(b.shader, "before div break");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after div break");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_subgroup_divergent_vs_uniform_if(void)
{
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL,
         uniform ? "tail_merge_sub_uniform" : "tail_merge_sub_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
         nir_def *bal = nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         t_res = emit_alu_chain(&b, bal, 28, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p = nir_fadd_imm(&b, x, 3.0f);
         nir_def *bal = nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         e_res = emit_alu_chain(&b, bal, 28, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before subgroup test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after subgroup test");

      if (uniform) {
         /* Uniform if: subgroup op preserves exact active mask, full tail merges. */
         CHECK(merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
      } else {
         /* Divergent if: ballot cannot merge, only pure ALU after ballot may merge,
          * so ballot itself MUST remain duplicated (2 ballots). */
         unsigned ballots = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_ballot)
                  ballots++;
            }
         }
         CHECK(ballots == 2);
      }

      ralloc_free(b.shader);
   }
}

static void
test_reject_execution_barrier(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_barrier");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   {
      nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                  nir_fp_fast_math);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      t_res = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                  nir_fp_fast_math);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      e_res = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before barrier");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after barrier");
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_reject_small_tail(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "tail_merge_small");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
   nir_def *t_res, *e_res;

   nir_push_if(&b, ucond);
   t_res = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 4, nir_fp_fast_math);
   nir_push_else(&b, NULL);
   e_res = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 4, nir_fp_fast_math);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_res, e_res);
   nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before small");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after small");

   ralloc_free(b.shader);
}

static void
test_split_block_phis_and_nested_speculatable_hoist(void)
{
   for (int speculatable = 0; speculatable <= 1; speculatable++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL,
         speculatable ? "tail_merge_hoist_spec" : "tail_merge_no_hoist_nonspec");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *ucond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
      nir_def *x = nir_u2f32(&b, nir_load_local_invocation_index(&b));
      nir_def *pre_val = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 64), .align_mul = 4,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *t_res, *e_res;

      nir_push_if(&b, ucond);
      {
         /* Prefix ends with a nested if producing phis in split_t_block. */
         nir_def *a1, *a2;
         nir_push_if(&b, ucond2);
         a1 = nir_fadd_imm(&b, x, 1.0f);
         nir_push_else(&b, NULL);
         a2 = nir_fadd_imm(&b, x, 2.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, a1, a2);

         /* Nested if whose then-block has 1 extra load at the start. */
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *extra = nir_load_global_constant(
               &b, 1, 32, nir_iadd_imm(&b, base, 128), .align_mul = 4,
               .access = ACCESS_CAN_REORDER |
                         (speculatable ? ACCESS_CAN_SPECULATE : 0));
            nt = emit_alu_chain(&b, nir_fadd(&b, p, extra), 26, nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         t_res = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *b1, *b2;
         nir_push_if(&b, ucond2);
         b1 = nir_fmul_imm(&b, x, 3.0f);
         nir_push_else(&b, NULL);
         b2 = nir_fmul_imm(&b, x, 4.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, b1, b2);

         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         nt = emit_alu_chain(&b, nir_fadd(&b, p, pre_val), 26, nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         e_res = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before hoist test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after hoist test");

      if (speculatable) {
         CHECK(merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 26);
      } else {
         CHECK(!merged);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 52);
      }

      ralloc_free(b.shader);
   }
}

static unsigned
count_all_instrs(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            n++;
      }
   }
   return n;
}

static int
run_spv_check(const char *stage_str, const char *path)
{
   mesa_shader_stage stage =
      strcmp(stage_str, "cs") == 0 ? MESA_SHADER_COMPUTE : MESA_SHADER_FRAGMENT;
   FILE *f = fopen(path, "rb");
   if (!f) {
      perror(path);
      return EXIT_FAILURE;
   }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *words = malloc((size_t)sz);
   if (fread(words, 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f);
      free(words);
      return EXIT_FAILURE;
   }
   fclose(f);

   struct spirv_capabilities caps = {0};
   memset(&caps, 1, sizeof(caps));
   struct spirv_to_nir_options spirv_opts = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_64bit_bounded_global,
      .ssbo_addr_format = nir_address_format_64bit_bounded_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .skip_os_break_in_debug_build = true,
   };

   nir_shader *nir =
      spirv_to_nir(words, (size_t)sz / 4, NULL, stage, "main", &spirv_opts,
                   &agx_nir_options);
   free(words);
   if (!nir) {
      fprintf(stderr, "spirv_to_nir failed for %s\n", path);
      return EXIT_FAILURE;
   }

   nir_inline_functions(nir);
   nir_remove_non_entrypoints(nir);
   nir_lower_returns(nir);
   nir_lower_vars_to_ssa(nir);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_deref &&
                   nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                                     nir_var_mem_ubo)) {
                  nir_intrinsic_set_access(
                     intr, nir_intrinsic_access(intr) | ACCESS_CAN_REORDER |
                              ACCESS_NON_WRITEABLE | ACCESS_CAN_SPECULATE);
               }
            }
         }
      }
   }
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
   nir_opt_cse(nir);
   nir_validate_shader(nir, "spv before tail_merge");

   unsigned before = count_all_instrs(nir);
   bool progress = agx_nir_opt_tail_merge_if(nir);
   nir_validate_shader(nir, "spv after tail_merge");
   nir_opt_dead_cf(nir);
   nir_opt_copy_prop(nir);
   nir_opt_dce(nir);
   unsigned after = count_all_instrs(nir);
   printf("%s: progress=%d instrs %u -> %u (delta %d)\n", path, progress, before,
          after, (int)after - (int)before);

   ralloc_free(nir);
   return EXIT_SUCCESS;
}

static bool
shader_has_opaque_phi_src(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(ps, phi) {
               nir_instr *src_instr = nir_def_instr(ps->src.ssa);
               if (src_instr->type == nir_instr_type_deref)
                  return true;
               if (src_instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_op op =
                     nir_instr_as_intrinsic(src_instr)->intrinsic;
                  if (op == nir_intrinsic_bindless_image_agx ||
                      op == nir_intrinsic_bindless_sampler_agx)
                     return true;
               }
            }
         }
      }
   }
   return false;
}

static unsigned
count_tex_instrs(const nir_shader *s)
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

static void
emit_tex_alu_tail(nir_builder *b, nir_def *tex_handle, nir_def *smp_handle,
                  nir_def *coord, nir_def **out)
{
   nir_tex_instr *tex =
      nir_tex_instr_create(b->shader, smp_handle ? 4 : 3);
   tex->op = smp_handle ? nir_texop_txl : nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, smp_handle ? nir_imm_float(b, 0.0f) : nir_imm_int(b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_handle);
   if (smp_handle)
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);

   nir_def *v = nir_channel(b, &tex->def, 0);
   for (unsigned i = 0; i < 10; i++)
      v = nir_ffma(b, v, nir_imm_float(b, 1.0f + (float)i * 0.1f),
                   nir_imm_float(b, 0.25f));
   *out = v;
}

/* Regression test for lower_preamble handling of opaque handle tokens:
 * tail-merging an if/else whose arms create bindless_image_agx with the same
 * desc_set must phi the integer payload and recreate bindless_image_agx in
 * after_if (never phi the opaque handle token itself), so agx_nir_opt_preamble_ex
 * lowers it cleanly without hitting new_ == NULL. */
static void
test_bindless_image_same_desc_set_and_preamble(void)
{
   for (unsigned uniform_if = 0; uniform_if < 2; uniform_if++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_img_same");
      b.shader->info.num_textures = 2;

      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond_val = uniform_if
                             ? nir_load_preamble(&b, 1, 32, .base = 4)
                             : lid;
      nir_def *cond = nir_ine_imm(&b, cond_val, 0);
      nir_def *coord = nir_vec2(&b, lid, nir_imm_int(&b, 0));

      nir_def *then_out = NULL, *else_out = NULL;
      nir_push_if(&b, cond);
      {
         /* 64-bit payload forces def_size_agx3 to use nir_preamble_class_general,
          * exercising lower_store_preamble -> lower_preamble (the exact crash path). */
         nir_def *lo = nir_load_constant_agx(
            &b, 1, 32, table, nir_imm_int(&b, 0),
            .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
         nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, coord, &then_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *lo = nir_load_constant_agx(
            &b, 1, 32, table, nir_imm_int(&b, 1),
            .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
         nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, coord, &else_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, then_out, else_out);
      nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before bindless same desc_set");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after bindless same desc_set");
      CHECK(!shader_has_opaque_phi_src(b.shader));
      CHECK(count_tex_instrs(b.shader) == 1);

      /* Verify tex->texture_handle is still a bindless_image_agx intrinsic. */
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int hi = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            CHECK(hi >= 0);
            nir_intrinsic_instr *h = nir_src_as_intrinsic(tex->src[hi].src);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx &&
                  nir_intrinsic_desc_set(h) == 0);
         }
      }

      unsigned sizes[] = {8, 1000, 1000};
      agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after preamble bindless same desc_set");

      ralloc_free(b.shader);
   }
}

/* Mismatched desc_set across arms cannot share a reconstructed
 * bindless_image_agx; the tex must stay in each arm (never phi the handle). */
static void
test_bindless_image_diff_desc_set_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_img_diff");
   b.shader->info.num_textures = 2;

   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *coord = nir_vec2(&b, lid, nir_imm_int(&b, 0));

   nir_def *then_out = NULL, *else_out = NULL;
   nir_push_if(&b, cond);
   {
      nir_def *lo = nir_load_constant_agx(
         &b, 1, 32, table, nir_imm_int(&b, 0),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
      nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 0);
      emit_tex_alu_tail(&b, h, NULL, coord, &then_out);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *lo = nir_load_constant_agx(
         &b, 1, 32, table, nir_imm_int(&b, 1),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *payload = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
      nir_def *h = nir_bindless_image_agx(&b, payload, .desc_set = 4);
      emit_tex_alu_tail(&b, h, NULL, coord, &else_out);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, then_out, else_out);
   nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "before bindless diff desc_set");

   agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after bindless diff desc_set");
   CHECK(!shader_has_opaque_phi_src(b.shader));
   CHECK(count_tex_instrs(b.shader) == 2);

   unsigned sizes[] = {8, 1000, 1000};
   agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after preamble bindless diff desc_set");

   ralloc_free(b.shader);
}

/* bindless_sampler_agx: same desc_set reconstructs token in after_if;
 * different desc_set refuses to phi the opaque sampler handle. */
static void
test_bindless_sampler_same_and_diff_desc_set(void)
{
   for (unsigned same_set = 0; same_set < 2; same_set++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_bindless_sampler");
      b.shader->info.num_textures = 2;

      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *coord = nir_vec2(&b, nir_u2f32(&b, lid), nir_imm_float(&b, 0.5f));
      nir_def *shared_img =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_def *then_out = NULL, *else_out = NULL;
      nir_push_if(&b, cond);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, coord, &then_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 32), nir_imm_intN_t(&b, 2, 16),
            .desc_set = same_set ? 0 : 4);
         emit_tex_alu_tail(&b, shared_img, s, coord, &else_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, then_out, else_out);
      nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before bindless sampler");

      agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after bindless sampler");
      CHECK(!shader_has_opaque_phi_src(b.shader));
      CHECK(count_tex_instrs(b.shader) == (same_set ? 1u : 2u));

      unsigned sizes[] = {8, 1000, 1000};
      agx_nir_opt_preamble_ex(b.shader, sizes, true, true, false, NULL);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after preamble bindless sampler");

      ralloc_free(b.shader);
   }
}

/* nir_deref_instr is never legal as a phi input; verify tail-merge refuses
 * to create a boundary phi of derefs across arms. */
static void
test_deref_boundary_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_deref_reject");

   nir_variable *var_a = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_uint_type(), "shared_a");
   nir_variable *var_b = nir_variable_create(
      b.shader, nir_var_mem_shared, glsl_uint_type(), "shared_b");
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_local_invocation_index(&b), 0);

   nir_def *then_out = NULL, *else_out = NULL;
   nir_push_if(&b, cond);
   {
      nir_deref_instr *da = nir_build_deref_var(&b, var_a);
      nir_def *v = nir_load_deref(&b, da);
      for (unsigned i = 0; i < 26; i++)
         v = nir_iadd_imm(&b, v, 3 + i);
      then_out = v;
   }
   nir_push_else(&b, NULL);
   {
      nir_deref_instr *db = nir_build_deref_var(&b, var_b);
      nir_def *v = nir_load_deref(&b, db);
      for (unsigned i = 0; i < 26; i++)
         v = nir_iadd_imm(&b, v, 3 + i);
      else_out = v;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, then_out, else_out);
   nir_store_global(&b, res, table, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "before deref reject");

   /* The ALU tail after load_deref may merge (phi on the loaded uint),
    * while the derefs themselves must NEVER become phi sources. */
   agx_nir_opt_tail_merge_if(b.shader);
   nir_validate_shader(b.shader, "after deref reject");
   CHECK(!shader_has_opaque_phi_src(b.shader));

   ralloc_free(b.shader);
}

/* Multi-merge in a single function:
 *  (A) Consecutive merges where merge #1 (divergent if) replaces an after-if
 *      phi with a formerly-uniform then-side boolean whose input is now a
 *      divergent boundary phi, followed by sibling if #2 using that boolean as
 *      its condition around a subgroup ballot, followed by sibling if #3.
 *      Divergence must be refreshed immediately after merge #1 so if #2 is
 *      still recognized as divergent and ballot is never sunk across it.
 *  (B) Nested merges where inner merges create/split blocks inside an outer
 *      if's arms, and the outer if then inspects a trailing nested if whose
 *      block has a speculatable load depending on a nested-if phi. Dominance
 *      must be refreshed immediately after each inner merge so the load is
 *      never illegally hoisted above the phi it reads. */
static void
test_multi_merge_dominance_and_divergence_refresh(void)
{
   /* Part A: consecutive merges + stale-uniform divergence trap. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_multi_div");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u_a = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *u_b = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 6));
      nir_def *ucond3 =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond1 = nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);

      /* If #1 (divergent): each arm computes a boolean purely from a uniform
       * input, so before merge #1 t_cond2->divergent is false. */
      nir_def *t_cond2, *e_cond2;
      nir_push_if(&b, div_cond1);
      {
         nir_def *v = emit_alu_chain(&b, u_a, 26, nir_fp_fast_math);
         t_cond2 = nir_flt_imm(&b, v, 5.0f);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, u_b, 26, nir_fp_fast_math);
         e_cond2 = nir_flt_imm(&b, v, 5.0f);
      }
      nir_pop_if(&b, NULL);
      nir_def *cond2 = nir_if_phi(&b, t_cond2, e_cond2);

      /* If #2: condition is cond2 (which merge #1 replaces with t_cond2!).
       * Because t_cond2 now reads the divergent boundary phi of if #1, if #2
       * is STILL divergent and must NOT merge ballot. */
      nir_def *t2, *e2;
      nir_push_if(&b, cond2);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
         nir_def *bal =
            nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         t2 = emit_alu_chain(&b, bal, 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p = nir_fadd_imm(&b, x, 3.0f);
         nir_def *bal =
            nir_u2f32(&b, nir_ballot(&b, 1, 32, nir_flt_imm(&b, p, 1.0f)));
         e2 = emit_alu_chain(&b, bal, 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);
      nir_def *res2 = nir_if_phi(&b, t2, e2);

      /* If #3 (uniform): third consecutive tail merge in the same function. */
      nir_def *t3, *e3;
      nir_push_if(&b, ucond3);
      t3 = emit_alu_chain(&b, nir_fmul_imm(&b, res2, 1.5f), 26,
                          nir_fp_fast_math);
      nir_push_else(&b, NULL);
      e3 = emit_alu_chain(&b, nir_fadd_imm(&b, res2, 2.5f), 26,
                          nir_fp_fast_math);
      nir_pop_if(&b, NULL);
      nir_def *res3 = nir_if_phi(&b, t3, e3);

      nir_store_global(&b, res3, base, .write_mask = 0x1, .align_mul = 4);

      /* Pre-populate divergence metadata (matching real pipeline state). */
      nir_metadata_require(b.impl, nir_metadata_divergence);
      nir_validate_shader(b.shader, "before multi-merge part A");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 156);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 2);

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after multi-merge part A");

      /* All 3 ALU tails merged (156 -> 78), while ballot stayed duplicated. */
      CHECK(count_intrinsic(b.shader, nir_intrinsic_ballot) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 78);

      ralloc_free(b.shader);
   }

   /* Part B: nested multi-merge + stale-dominance non-hoist above phi. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_multi_dom");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *u_outer =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *u_inner =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 6), 0);
      nir_def *u_c =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *pre_val = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 64), .align_mul = 4,
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);

      nir_def *outer_t, *outer_e;
      nir_push_if(&b, u_outer);
      {
         /* Inner merge #1 inside outer then_list (creates/splits blocks). */
         nir_def *ia, *ib;
         nir_push_if(&b, u_inner);
         ia = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 26,
                             nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ib = emit_alu_chain(&b, nir_fadd_imm(&b, x, 1.0f), 26,
                             nir_fp_fast_math);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, ia, ib);

         /* Trailing nested if whose merge block has a phi_c and an extra
          * speculatable load chain reading phi_c. It must NEVER be hoisted
          * above phi_c into split_t_block! */
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *c1, *c2;
            nir_push_if(&b, u_c);
            c1 = nir_imm_int(&b, 16);
            nir_push_else(&b, NULL);
            c2 = nir_imm_int(&b, 32);
            nir_pop_if(&b, NULL);
            nir_def *phi_c = nir_if_phi(&b, c1, c2);

            nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, phi_c));
            nir_def *extra = nir_load_global_constant(
               &b, 1, 32, addr, .align_mul = 4,
               .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
            nt = emit_alu_chain(&b, nir_fadd(&b, p, extra), 26,
                                nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         outer_t = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         /* Inner merge #2 inside outer else_list (different prefix). */
         nir_def *ia, *ib;
         nir_push_if(&b, u_inner);
         ia = emit_alu_chain(&b, nir_fmul_imm(&b, x, 3.0f), 26,
                             nir_fp_fast_math);
         nir_push_else(&b, NULL);
         ib = emit_alu_chain(&b, nir_fadd_imm(&b, x, 4.0f), 26,
                             nir_fp_fast_math);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, ia, ib);

         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, p, 10.0f));
         {
            nir_def *c1, *c2;
            nir_push_if(&b, u_c);
            c1 = nir_imm_int(&b, 16);
            nir_push_else(&b, NULL);
            c2 = nir_imm_int(&b, 32);
            nir_pop_if(&b, NULL);
            nir_def *phi_c = nir_if_phi(&b, c1, c2);
            (void)phi_c;

            nt = emit_alu_chain(&b, nir_fadd(&b, p, pre_val), 26,
                                nir_fp_fast_math);
         }
         nir_push_else(&b, NULL);
         ne = nir_fadd_imm(&b, p, 0.25f);
         nir_pop_if(&b, NULL);
         outer_e = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, outer_t, outer_e);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_metadata_require(b.impl,
                           nir_metadata_dominance | nir_metadata_divergence);
      nir_validate_shader(b.shader, "before multi-merge part B");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 156);

      /* Inner merges #1 and #2 succeed (104 -> 52 ffmas); outer merge must NOT
       * hoist extra load above phi_c (stays 52 + 52 = 104 ffmas) and must pass
       * nir_validate_shader with valid dominance throughout. */
      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after multi-merge part B");
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 104);

      /* Explicit dominance check: every def must dominate all its uses. */
      nir_metadata_require(b.impl,
                           nir_metadata_block_index | nir_metadata_dominance);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;
            nir_foreach_use_including_if(use, def) {
               if (nir_src_is_if(use)) {
                  nir_block *if_pred = nir_cf_node_as_block(
                     nir_cf_node_prev(&nir_src_use_if(use)->cf_node));
                  CHECK(nir_block_dominates(block, if_pred));
               } else {
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->type != nir_instr_type_phi)
                     CHECK(nir_block_dominates(block, user->block));
               }
            }
         }
      }

      ralloc_free(b.shader);
   }
}

/* quad_ballot_agx carries only CAN_ELIMINATE (no QUADGROUP semantic flag), so
 * it must be explicitly rejected across divergent ifs while remaining legal
 * across subgroup-uniform ifs. */
static void
test_reject_quad_ballot_agx_divergent_if(void)
{
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         uniform ? "tail_merge_qbal_uniform" : "tail_merge_qbal_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *fc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_flt_imm(&b, fc, 10.0f);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, fc, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_def *qb = nir_quad_ballot_agx(&b, 16, nir_flt_imm(&b, v, 1.0f));
         t_res = nir_u2f32(&b, nir_u2u32(&b, qb));
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, fc, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_def *qb = nir_quad_ballot_agx(&b, 16, nir_flt_imm(&b, v, 1.0f));
         e_res = nir_u2f32(&b, nir_u2u32(&b, qb));
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before quad_ballot_agx test");
      bool merged = agx_nir_opt_tail_merge_if(b.shader);
      nir_validate_shader(b.shader, "after quad_ballot_agx test");

      if (uniform) {
         CHECK(merged);
         CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_ballot_agx) == 1);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 28);
      } else {
         CHECK(!merged);
         CHECK(count_intrinsic(b.shader, nir_intrinsic_quad_ballot_agx) == 2);
         CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);
      }

      ralloc_free(b.shader);
   }
}

/* demote_samples (across divergent if) and rt_scs_barrier_agx (across both
 * divergent and uniform ifs) must never be tail-merged. */
static void
test_reject_demote_samples_and_rt_scs_barrier_agx(void)
{
   /* Subtest 1: demote_samples across a divergent if. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "tail_merge_demote_samples");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *fc = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *div_cond = nir_flt_imm(&b, fc, 10.0f);
      nir_def *t_res, *e_res;

      nir_push_if(&b, div_cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, fc, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_demote_samples(&b, nir_f2u32(&b, v));
         t_res = v;
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, fc, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_demote_samples(&b, nir_f2u32(&b, v));
         e_res = v;
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before demote_samples test");
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after demote_samples test");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_demote_samples) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

      ralloc_free(b.shader);
   }

   /* Subtest 2: rt_scs_barrier_agx across both divergent and uniform ifs. */
   for (int uniform = 0; uniform <= 1; uniform++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         uniform ? "tail_merge_rt_scs_uniform" : "tail_merge_rt_scs_divergent");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *cond =
         uniform ? nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0)
                 : nir_ine_imm(&b, lid, 0);
      nir_def *x = nir_u2f32(&b, lid);
      nir_def *t_res, *e_res;

      nir_push_if(&b, cond);
      {
         nir_def *v = emit_alu_chain(&b, nir_fmul_imm(&b, x, 2.0f), 28,
                                     nir_fp_fast_math);
         nir_rt_scs_barrier_agx(&b);
         t_res = v;
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = emit_alu_chain(&b, nir_fadd_imm(&b, x, 3.0f), 28,
                                     nir_fp_fast_math);
         nir_rt_scs_barrier_agx(&b);
         e_res = v;
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before rt_scs_barrier_agx test");
      CHECK(!agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after rt_scs_barrier_agx test");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_rt_scs_barrier_agx) == 2);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

      ralloc_free(b.shader);
   }
}

/* Sinking across a divergent if must propagate *_non_uniform on nir_tex_instr
 * and ACCESS_NON_UNIFORM on resource intrinsics whenever a descriptor/handle
 * source becomes divergent across the arms, so nir_divergence_analysis sees
 * the merged load/sample result as divergent even with uniform coordinates. */
static void
test_divergent_if_propagates_non_uniform_flags(void)
{
   /* Subtest 1: tex with uniform coord & per-arm different texture handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_tex_non_unif");
      b.shader->info.num_textures = 2;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);
      nir_def *ucoord = nir_vec2(&b, nir_load_preamble(&b, 1, 32, .base = 4),
                                 nir_imm_int(&b, 0));

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, ucoord, &t_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
         emit_tex_alu_tail(&b, h, NULL, ucoord, &e_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div tex non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div tex non_uniform");
      CHECK(count_tex_instrs(b.shader) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_tex = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            CHECK(tex->texture_non_uniform);
            CHECK(!tex->sampler_non_uniform);
            CHECK(tex->def.divergent);
            found_tex++;
         }
      }
      CHECK(found_tex == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 2: tex with uniform coord & shared texture, per-arm different sampler handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_smp_non_unif");
      b.shader->info.num_textures = 2;

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);
      nir_def *ucoord = nir_vec2(
         &b, nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4)),
         nir_imm_float(&b, 0.5f));
      nir_def *shared_img =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, ucoord, &t_out);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s = nir_bindless_sampler_agx(
            &b, nir_imm_int(&b, 32), nir_imm_intN_t(&b, 2, 16), .desc_set = 0);
         emit_tex_alu_tail(&b, shared_img, s, ucoord, &e_out);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div sampler non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div sampler non_uniform");
      CHECK(count_tex_instrs(b.shader) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_tex = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            CHECK(!tex->texture_non_uniform);
            CHECK(tex->sampler_non_uniform);
            CHECK(tex->def.divergent);
            found_tex++;
         }
      }
      CHECK(found_tex == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 3: load_ubo with uniform offset & per-arm different buffer index. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_ubo_non_unif");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uoff = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), uoff,
                                   .align_mul = 4, .range_base = 0, .range = 64);
         t_out = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 1), uoff,
                                   .align_mul = 4, .range_base = 0, .range = 64);
         e_out = emit_alu_chain(&b, v, 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div ubo non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div ubo non_uniform");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_ubo) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_ubo = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo)
               continue;
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM);
            CHECK(intr->def.divergent);
            found_ubo++;
         }
      }
      CHECK(found_ubo == 1);
      ralloc_free(b.shader);
   }

   /* Subtest 4: bindless_image_load with uniform coord & per-arm different
    * reconstructed bindless_image_agx handle. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_div_img_non_unif");

      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *ucoord = nir_vec4(&b, nir_load_preamble(&b, 1, 32, .base = 4),
                                 nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0));
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *div_cond = nir_ine_imm(&b, lid, 0);

      nir_def *t_out = NULL, *e_out = NULL;
      nir_push_if(&b, div_cond);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
         nir_def *v = nir_bindless_image_load(
            &b, 4, 32, h, ucoord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         t_out = emit_alu_chain(&b, nir_channel(&b, v, 0), 26, nir_fp_fast_math);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *h = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
         nir_def *v = nir_bindless_image_load(
            &b, 4, 32, h, ucoord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
            .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
         e_out = emit_alu_chain(&b, nir_channel(&b, v, 0), 26, nir_fp_fast_math);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "before div bindless_image_load non_uniform");

      CHECK(agx_nir_opt_tail_merge_if(b.shader));
      nir_validate_shader(b.shader, "after div bindless_image_load non_uniform");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_bindless_image_load) == 1);

      nir_divergence_analysis(b.shader);
      unsigned found_img = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_UNIFORM);
            CHECK(intr->def.divergent);
            found_img++;
         }
      }
      CHECK(found_img == 1);
      ralloc_free(b.shader);
   }
}

/* as_uniform asserts uniformity of its source inside the active arm; sinking
 * it across a divergent if can feed it a divergent boundary phi, so it must be
 * disallowed under a divergent if. */
static void
test_reject_as_uniform_divergent_if(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tail_merge_reject_as_uniform");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *u_a = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 4));
   nir_def *u_b = nir_u2f32(&b, nir_load_preamble(&b, 1, 32, .base = 6));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *div_cond = nir_ine_imm(&b, lid, 0);

   nir_def *t_out = NULL, *e_out = NULL;
   nir_push_if(&b, div_cond);
   {
      nir_def *v = emit_alu_chain(&b, u_a, 28, nir_fp_fast_math);
      t_out = nir_as_uniform(&b, v);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *v = emit_alu_chain(&b, u_b, 28, nir_fp_fast_math);
      e_out = nir_as_uniform(&b, v);
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_out, e_out);
   nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

   nir_validate_shader(b.shader, "before as_uniform test");
   CHECK(!agx_nir_opt_tail_merge_if(b.shader));
   nir_validate_shader(b.shader, "after as_uniform test");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_as_uniform) == 2);
   CHECK(count_alu_op(b.shader, nir_op_ffma) == 56);

   ralloc_free(b.shader);
}

static void
test_hoist_if_common_alu_and_pressure_guard(void)
{
   /* Positive: common 6-op chain including frcp preceded by an unmatched op in
    * the then arm, dying 2 inputs (4h) and exporting 1 output (2h). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "hoist_if_common_alu_pos");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
      nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
      nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 4.0f), x);

      nir_def *a = nir_fadd(&b, x, nir_imm_float(&b, 1.0f));
      nir_def *bb = nir_fadd(&b, y, nir_imm_float(&b, 2.0f));

      nir_def *t_res, *e_res;
      nir_push_if(&b, cond);
      {
         nir_def *extra = nir_fmul(&b, x, nir_imm_float(&b, 3.0f));
         nir_def *k = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_def *s1 = nir_ffma(&b, a, bb, k);
         nir_def *s2 = nir_fabs(&b, s1);
         nir_def *s3 = nir_fadd(&b, s2, nir_imm_float(&b, 1.0f));
         nir_def *s4 = nir_frcp(&b, s3);
         nir_def *s5 = nir_fmul(&b, s4, k);
         t_res = nir_fadd(&b, s5, extra);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *k = nir_load_preamble(&b, 1, 32, .base = 8);
         nir_def *s1 = nir_ffma(&b, a, bb, k);
         nir_def *s2 = nir_fabs(&b, s1);
         nir_def *s3 = nir_fadd(&b, s2, nir_imm_float(&b, 1.0f));
         nir_def *s4 = nir_frcp(&b, s3);
         nir_def *s5 = nir_fmul(&b, s4, k);
         e_res = nir_fmul(&b, s5, nir_imm_float(&b, 0.5f));
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

      nir_validate_shader(b.shader, "before hoist_if_common_alu pos");
      CHECK(agx_nir_opt_hoist_if_common_alu(b.shader));
      nir_validate_shader(b.shader, "after hoist_if_common_alu pos");
      CHECK(count_alu_op(b.shader, nir_op_frcp) == 1);
      CHECK(count_alu_op(b.shader, nir_op_ffma) == 1);
      CHECK(!agx_nir_opt_hoist_if_common_alu(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative: small 4-op chain whose inputs remain live in both arms
    * (freed_input_halves == 0 < exported_halves == 2) must not hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "hoist_if_common_alu_neg");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
      nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
      nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 4.0f), x);

      nir_def *t_res, *e_res;
      nir_push_if(&b, cond);
      {
         nir_def *s1 = nir_fadd(&b, x, y);
         nir_def *s2 = nir_fmul(&b, s1, s1);
         nir_def *s3 = nir_fadd(&b, s2, x);
         nir_def *s4 = nir_fmul(&b, s3, y);
         t_res = nir_fadd(&b, s4, x);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *s1 = nir_fadd(&b, x, y);
         nir_def *s2 = nir_fmul(&b, s1, s1);
         nir_def *s3 = nir_fadd(&b, s2, x);
         nir_def *s4 = nir_fmul(&b, s3, y);
         e_res = nir_fadd(&b, s4, y);
      }
      nir_pop_if(&b, NULL);

      nir_def *res = nir_if_phi(&b, t_res, e_res);
      nir_store_global(&b, res, base, .align_mul = 4, .write_mask = 1);

      nir_validate_shader(b.shader, "before hoist_if_common_alu neg");
      CHECK(!agx_nir_opt_hoist_if_common_alu(b.shader));
      nir_validate_shader(b.shader, "after hoist_if_common_alu neg");
      ralloc_free(b.shader);
   }
}

static void
test_sink_phi_bcsel_nested_swapped(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "sink_phi_bcsel_nested");

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *p = nir_u2u32(&b, nir_load_pixel_coord(&b));
   nir_def *x = nir_u2f32(&b, nir_channel(&b, p, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, p, 1));
   nir_def *center = nir_fadd(&b, x, y);
   nir_def *in0 = nir_fadd(&b, x, nir_imm_float(&b, 1.0f));
   nir_def *in1 = nir_fadd(&b, y, nir_imm_float(&b, 2.0f));
   nir_def *in2 = nir_fmul(&b, x, nir_imm_float(&b, 3.0f));
   nir_def *outer_c = nir_flt(&b, nir_imm_float(&b, 0.0f), x);
   nir_def *inner_c = nir_flt(&b, nir_imm_float(&b, 0.0f), y);

   nir_def *o0, *o1, *o2;
   nir_push_if(&b, outer_c);
   {
      nir_def *t0, *t1, *t2, *e0, *e1, *e2;
      nir_push_if(&b, inner_c);
      {
         nir_def *c1 = nir_flt(&b, x, y);
         t0 = nir_bcsel(&b, c1, center, in0);
         t1 = nir_bcsel(&b, c1, center, in1);
         t2 = nir_bcsel(&b, c1, center, in2);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *c2 = nir_fge(&b, x, nir_imm_float(&b, 1.0f));
         /* Swapped (in_k, center) matching TAA checkerboard arms. */
         e0 = nir_bcsel(&b, c2, in0, center);
         e1 = nir_bcsel(&b, c2, in1, center);
         e2 = nir_bcsel(&b, c2, in2, center);
      }
      nir_pop_if(&b, NULL);
      o0 = nir_if_phi(&b, t0, e0);
      o1 = nir_if_phi(&b, t1, e1);
      o2 = nir_if_phi(&b, t2, e2);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_def *m0 = nir_if_phi(&b, o0, in0);
   nir_def *m1 = nir_if_phi(&b, o1, in1);
   nir_def *m2 = nir_if_phi(&b, o2, in2);
   nir_def *sum = nir_fadd(&b, m0, nir_fadd(&b, m1, m2));
   nir_store_global(&b, sum, base, .align_mul = 4, .write_mask = 1);

   nir_validate_shader(b.shader, "before sink_phi_bcsel");
   CHECK(agx_nir_opt_sink_phi_bcsel(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after sink_phi_bcsel");

   /* 6 arm bcsels + 6 32-bit phis collapse to 3 merge bcsels + 2 1-bit phis. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 3);
   unsigned wide_phis = 0, bool_phis = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_phi(phi, blk) {
         if (phi->def.bit_size == 1)
            bool_phis++;
         else
            wide_phis++;
      }
   }
   CHECK(wide_phis == 0);
   CHECK(bool_phis == 2);

   ralloc_free(b.shader);
}

static void
test_agx3b_post_preamble_fragment_loop_pair_merge(void)
{
   /* Verify that AGX3B runs agx_nir_opt_tail_merge_loop_pair after preamble
    * formation on fragment shaders identically to AGX3C: the uniform-driven
    * post-loop ALU prefix in the then-arm exceeds the pre-preamble tail-merge
    * ALU cap until preamble formation lifts the uniform work, so merging the
    * dual-branch lighting loops depends on the post-preamble pass. */
   const enum agx_isa_encoding encs[2] = {
      AGX_ISA_ENCODING_AGX3B,
      AGX_ISA_ENCODING_AGX3C,
   };
   const enum agx_chip chips[2] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned e = 0; e < 2; ++e) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_post_preamble_loop_pair");
      b.shader->info.internal = false;

      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *ucond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *ucond2 =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
      nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 12);

      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *x = nir_channel(&b, fc, 0);
      nir_def *y = nir_channel(&b, fc, 1);
      nir_def *u_bias = nir_load_global_constant(&b, 1, 32, root, .align_mul = 4);
      nir_def *ext_a = nir_fadd(&b, x, u_bias);
      nir_def *ext_b = nir_fadd(&b, y, u_bias);
      nir_def *t_out, *e_out;

      nir_push_if(&b, ucond);
      {
         nir_def *p = nir_fmul_imm(&b, x, 2.0f);
         nir_def *acc_init = nir_fadd(&b, p, ext_a);
         nir_variable *acc_var =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc_t");
         nir_variable *i_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i_t");
         nir_store_var(&b, acc_var, acc_init, 1);
         nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

         nir_push_loop(&b);
         {
            nir_def *iv = nir_load_var(&b, i_var);
            nir_push_if(&b, nir_uge(&b, iv, limit));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *av = nir_load_var(&b, acc_var);
            av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
            nir_store_var(&b, acc_var, av, 1);
            nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
         }
         nir_pop_loop(&b, NULL);

         nir_def *after_loop = nir_load_var(&b, acc_var);
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
         /* 8 ALU ops + 4 preamble loads = 12 prefix instrs: exceeds
          * pre-preamble TAIL_MERGE_MAX_HOIST_PREFIX (8) and merges only via
          * post-preamble agx_nir_opt_tail_merge_loop_pair (budget 8 + 4).
          * A memory load keeps the inner if intact across peephole_select. */
         nir_def *factor = ext_a;
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *p_k = nir_load_preamble(&b, 1, 32, .base = 14 + 2 * k);
            factor = nir_fmax(&b, factor, p_k);
            factor = nir_fmin(&b, factor, y);
         }
         nir_def *t_ld = nir_load_global(&b, 1, 32, base, .align_mul = 4);
         nt = nir_fmul(&b, nir_fadd(&b, after_loop, t_ld), factor);
         nir_push_else(&b, NULL);
         ne = nir_fadd(&b, after_loop, ext_a);
         nir_pop_if(&b, NULL);
         t_out = nir_if_phi(&b, nt, ne);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *p1, *p2;
         nir_push_if(&b, ucond2);
         p1 = nir_fadd_imm(&b, x, 5.0f);
         nir_push_else(&b, NULL);
         p2 = nir_fadd_imm(&b, x, 7.0f);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, p1, p2);

         nir_def *acc_init = nir_fadd(&b, p, ext_b);
         nir_variable *acc_var =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc_e");
         nir_variable *i_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "i_e");
         nir_store_var(&b, acc_var, acc_init, 1);
         nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

         nir_push_loop(&b);
         {
            nir_def *iv = nir_load_var(&b, i_var);
            nir_push_if(&b, nir_uge(&b, iv, limit));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            nir_def *av = nir_load_var(&b, acc_var);
            av = emit_alu_chain(&b, av, 12, nir_fp_fast_math);
            nir_store_var(&b, acc_var, av, 1);
            nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 1), 1);
         }
         nir_pop_loop(&b, NULL);

         nir_def *after_loop = nir_load_var(&b, acc_var);
         nir_def *nt, *ne;
         nir_push_if(&b, nir_flt_imm(&b, after_loop, 10.0f));
         nir_def *e_ld = nir_load_global(&b, 1, 32, base, .align_mul = 4);
         nt = nir_fmul(&b, nir_fadd(&b, after_loop, e_ld), ext_b);
         nir_push_else(&b, NULL);
         ne = nir_fadd(&b, after_loop, ext_b);
         nir_pop_if(&b, NULL);
         e_out = nir_if_phi(&b, nt, ne);
      }
      nir_pop_if(&b, NULL);

      nir_def *out = nir_if_phi(&b, t_out, e_out);
      nir_store_global(&b, out, base, .write_mask = 0x1, .align_mul = 4);

      if (encs[e] == AGX_ISA_ENCODING_AGX3B)
         agx_preprocess_nir_g17p(b.shader);
      else
         agx_preprocess_nir_m5_chip(b.shader, chips[e]);

      nir_shader *nopre_clone = nir_shader_clone(NULL, b.shader);

      struct agx_shader_key key = {0};
      key.dev.encoding = encs[e];
      key.dev.chip = chips[e];
      key.reserved_preamble = 24;
      key.has_scratch = true;

      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL);
      CHECK(part.info.has_preamble);
      CHECK(part.info.stats.loops == 1);

      /* Without a preamble, post-preamble agx_nir_opt_tail_merge_loop_pair is
       * skipped and the two loops remain separate. */
      struct agx_shader_key nopre_key = key;
      nopre_key.no_preamble = true;
      struct agx_shader_part nopre_part = {0};
      bool nopre_ok = agx_compile_shader_nir(nopre_clone, &nopre_key, &nopre_part);
      CHECK(nopre_ok);
      CHECK(nopre_part.binary != NULL);
      CHECK(nopre_part.info.stats.loops == 2);

      free(nopre_part.binary);
      ralloc_free(nopre_clone);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();

   if (argc == 4 && strcmp(argv[1], "--spv") == 0) {
      int rc = run_spv_check(argv[2], argv[3]);
      glsl_type_singleton_decref();
      return rc;
   }

   test_simple_block_tail_merge();
   test_nested_if_and_loop_tail_merge(0, 0, false, false, true);
   test_nested_if_and_loop_tail_merge(7, 3, true, false, true);
   test_nested_if_and_loop_tail_merge(8, 4, false, false, true);
   test_nested_if_and_loop_tail_merge(9, 3, false, false, false);
   test_nested_if_and_loop_tail_merge(8, 5, false, false, false);
   test_nested_if_and_loop_tail_merge(8, 4, false, true, false);
   test_const_asymmetry_and_multi_pair_boundary();
   test_reject_mismatched_fp_math_ctrl();
   test_reject_mismatched_memory_access();
   test_reject_divergent_break();
   test_subgroup_divergent_vs_uniform_if();
   test_reject_execution_barrier();
   test_reject_small_tail();
   test_split_block_phis_and_nested_speculatable_hoist();
   test_bindless_image_same_desc_set_and_preamble();
   test_bindless_image_diff_desc_set_rejected();
   test_bindless_sampler_same_and_diff_desc_set();
   test_deref_boundary_rejected();
   test_multi_merge_dominance_and_divergence_refresh();
   test_reject_quad_ballot_agx_divergent_if();
   test_reject_demote_samples_and_rt_scs_barrier_agx();
   test_divergent_if_propagates_non_uniform_flags();
   test_reject_as_uniform_divergent_if();
   test_hoist_if_common_alu_and_pressure_guard();
   test_sink_phi_bcsel_nested_swapped();
   test_agx3b_post_preamble_fragment_loop_pair_merge();

   glsl_type_singleton_decref();

   if (failures) {
      fprintf(stderr, "agx_nir_opt_tail_merge_if: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   printf("agx_nir_opt_tail_merge_if: all tests passed\n");
   return EXIT_SUCCESS;
}
