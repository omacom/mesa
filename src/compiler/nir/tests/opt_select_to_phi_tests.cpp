/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"

class nir_opt_select_to_phi_test : public nir_test {
protected:
   nir_opt_select_to_phi_test()
      : nir_test::nir_test("nir_opt_select_to_phi_test")
   {
      in = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0));
   }

   /* loop { h = phi; if (in == 1) { r = r1; break; }  x = h + 1;
    *        if (in == 2) { r = 1; v = x; break; }  h = x; }
    * w = bcsel(r == 1, v, h)
    * Returns w's select after nir_lower_vars_to_ssa and copy propagation. */
   nir_alu_instr *build(nir_def *r1);

   unsigned count(nir_op op);

   nir_def *in, *x;
};

nir_alu_instr *
nir_opt_select_to_phi_test::build(nir_def *r1)
{
   nir_variable *h = nir_local_variable_create(b->impl, glsl_int_type(), "h");
   nir_variable *r = nir_local_variable_create(b->impl, glsl_int_type(), "r");
   nir_variable *v = nir_local_variable_create(b->impl, glsl_int_type(), "v");
   nir_store_var(b, h, nir_imm_int(b, 0), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *hv = nir_load_var(b, h);
      nir_push_if(b, nir_ieq_imm(b, in, 1));
      {
         nir_store_var(b, r, r1, 1);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);

      x = nir_iadd_imm(b, hv, 1);
      nir_push_if(b, nir_ieq_imm(b, in, 2));
      {
         nir_store_var(b, r, nir_imm_int(b, 1), 1);
         nir_store_var(b, v, x, 1);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);
      nir_store_var(b, h, x, 1);
   }
   nir_pop_loop(b, loop);

   nir_def *w = nir_bcsel(b, nir_ieq_imm(b, nir_load_var(b, r), 1),
                          nir_load_var(b, v), nir_load_var(b, h));
   nir_store_global(b, w, nir_imm_int64(b, 0));

   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b->shader, nir_opt_copy_prop);
   NIR_PASS(_, b->shader, nir_opt_remove_phis);
   NIR_PASS(_, b->shader, nir_opt_dce);
   nir_validate_shader(b->shader, NULL);
   return nir_def_as_alu(w);
}

unsigned
nir_opt_select_to_phi_test::count(nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block)
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
   }
   return n;
}

TEST_F(nir_opt_select_to_phi_test, exit_reason_select_becomes_phi)
{
   nir_alu_instr *sel = build(nir_imm_int(b, 0));
   nir_def *header_value = sel->src[2].src.ssa;
   ASSERT_EQ(nir_def_instr(header_value)->type, nir_instr_type_phi);

   bool progress = false;
   NIR_PASS(progress, b->shader, nir_opt_select_to_phi);
   ASSERT_TRUE(progress);
   nir_validate_shader(b->shader, NULL);

   EXPECT_EQ(count(nir_op_bcsel), 0);

   /* The store now reads a phi taking h from the first exit and x from the
    * second. */
   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
            store = nir_instr_as_intrinsic(instr);
      }
   }
   ASSERT_NE(store, nullptr);
   nir_instr *def = nir_def_instr(store->src[0].ssa);
   ASSERT_EQ(def->type, nir_instr_type_phi);
   nir_phi_instr *phi = nir_instr_as_phi(def);
   unsigned h_edges = 0, x_edges = 0;
   nir_foreach_phi_src(src, phi) {
      h_edges += src->src.ssa == header_value;
      x_edges += src->src.ssa == x;
   }
   EXPECT_EQ(h_edges, 1);
   EXPECT_EQ(x_edges, 1);
}

TEST_F(nir_opt_select_to_phi_test, unknown_reason_on_one_edge_is_kept)
{
   build(in);

   bool progress = false;
   NIR_PASS(progress, b->shader, nir_opt_select_to_phi);
   EXPECT_FALSE(progress);
   EXPECT_EQ(count(nir_op_bcsel), 1);
}

TEST_F(nir_opt_select_to_phi_test, select_after_if_is_kept)
{
   /* r = in == 1 ? 1 : 0 as a phi of constants at an if merge: a phi there
    * would only trade the select for copies, so it stays. */
   nir_variable *r = nir_local_variable_create(b->impl, glsl_int_type(), "r");
   nir_def *a = nir_iadd_imm(b, in, 2), *c = nir_iadd_imm(b, in, 3);
   nir_push_if(b, nir_ieq_imm(b, in, 1));
   nir_store_var(b, r, nir_imm_int(b, 1), 1);
   nir_push_else(b, NULL);
   nir_store_var(b, r, nir_imm_int(b, 0), 1);
   nir_pop_if(b, NULL);
   nir_def *w = nir_bcsel(b, nir_ieq_imm(b, nir_load_var(b, r), 1), a, c);
   nir_store_global(b, w, nir_imm_int64(b, 0));
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);
   nir_validate_shader(b->shader, NULL);

   bool progress = false;
   NIR_PASS(progress, b->shader, nir_opt_select_to_phi);
   EXPECT_FALSE(progress);
   EXPECT_EQ(count(nir_op_bcsel), 1);
}
