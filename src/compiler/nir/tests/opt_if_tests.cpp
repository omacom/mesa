/*
 * Copyright © 2020 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include "nir_test.h"

class nir_opt_if_test : public nir_test {
protected:
   nir_opt_if_test();

   nir_builder bld;

   nir_def *in_def;
   nir_variable *out_var;
};

nir_opt_if_test::nir_opt_if_test()
   : nir_test::nir_test("nir_opt_if_test")
{
   nir_variable *var = nir_variable_create(b->shader, nir_var_shader_in, glsl_int_type(), "in");
   in_def = nir_load_var(b, var);

   out_var = nir_variable_create(b->shader, nir_var_shader_out, glsl_int_type(), "out");
}

TEST_F(nir_opt_if_test, opt_if_simplification)
{
   /* Tests that opt_if_simplification correctly optimizes a simple case:
    *
    * vec1 1 ssa_2 = ieq ssa_0, ssa_1
    * if ssa_2 {
    *    block block_2:
    * } else {
    *    block block_3:
    *    do_work()
    * }
    */

   nir_def *one = nir_imm_int(b, 1);

   nir_def *cmp_result = nir_ieq(b, in_def, one);
   nir_if *nif = nir_push_if(b, cmp_result);

   nir_push_else(b, NULL);

   // do_work
   nir_store_var(b, out_var, one, 1);

   nir_pop_if(b, NULL);

   ASSERT_TRUE(nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false));

   nir_validate_shader(b->shader, NULL);

   ASSERT_TRUE(!exec_list_is_empty((&nir_if_first_then_block(nif)->instr_list)));
   ASSERT_TRUE(exec_list_is_empty((&nir_if_first_else_block(nif)->instr_list)));
}

TEST_F(nir_opt_if_test, opt_if_simplification_single_source_phi_after_if)
{
   /* Tests that opt_if_simplification correctly handles single-source
    * phis after the if.
    *
    * vec1 1 ssa_2 = ieq ssa_0, ssa_1
    * if ssa_2 {
    *    block block_2:
    * } else {
    *    block block_3:
    *    do_work()
    *    return
    * }
    * block block_4:
    * vec1 32 ssa_3 = phi block_2: ssa_0
    */

   nir_def *one = nir_imm_int(b, 1);

   nir_def *cmp_result = nir_ieq(b, in_def, one);
   nir_if *nif = nir_push_if(b, cmp_result);

   nir_push_else(b, NULL);

   // do_work
   nir_store_var(b, out_var, one, 1);

   nir_jump_instr *jump = nir_jump_instr_create(b->shader, nir_jump_return);
   nir_builder_instr_insert(b, &jump->instr);

   nir_pop_if(b, NULL);

   nir_block *then_block = nir_if_last_then_block(nif);

   nir_phi_instr *const phi = nir_phi_instr_create(b->shader);

   nir_phi_instr_add_src(phi, then_block, one);

   nir_def_init(&phi->instr, &phi->def,
                one->num_components, one->bit_size);

   nir_builder_instr_insert(b, &phi->instr);

   ASSERT_TRUE(nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false |
                                     nir_opt_if_avoid_fusing_successors));

   nir_validate_shader(b->shader, NULL);

   ASSERT_TRUE(nir_block_ends_in_jump(nir_if_last_then_block(nif)));
   ASSERT_TRUE(exec_list_is_empty((&nir_if_first_else_block(nif)->instr_list)));
}

TEST_F(nir_opt_if_test, opt_if_alu_of_phi_progress)
{
   nir_def *two = nir_imm_int(b, 2);
   nir_def *x = nir_imm_int(b, 0);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def_init(&phi->instr, &phi->def,
                   x->num_components, x->bit_size);

      nir_phi_instr_add_src(phi, nir_def_block(x), x);

      nir_def *y = nir_iadd(b, &phi->def, two);
      nir_store_var(b, out_var,
                    nir_imul(b, &phi->def, two), 1);

      nir_phi_instr_add_src(phi, nir_cursor_current_block(b->cursor), y);
   }
   nir_pop_loop(b, loop);

   b->cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(b, &phi->instr);

   nir_validate_shader(b->shader, "input");

   bool progress;

   int progress_count = 0;
   for (int i = 0; i < 10; i++) {
      progress = nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false);
      if (progress)
         progress_count++;
      else
         break;
      nir_opt_constant_folding(b->shader);
   }

   EXPECT_LE(progress_count, 2);
   ASSERT_FALSE(progress);
}

static const struct nir_opt_if_merge_test_config {
   template <class ParamType>
   std::string
   operator()(const ::testing::TestParamInfo<ParamType> &info) const
   {
      return info.param.name;
   }

   const char *name;

   /* Test parameter: Location of a return statement within the control flow */
   enum return_location {
      NO_RETURN,
      RETURN_IN_1ST_THEN,
      RETURN_IN_1ST_ELSE,
      RETURN_IN_2ND_THEN,
      RETURN_IN_2ND_ELSE,
   } return_location;
} nir_opt_if_merge_test_configs [] = {
   { "no_return",          nir_opt_if_merge_test_config::NO_RETURN, },
   { "return_in_1st_then", nir_opt_if_merge_test_config::RETURN_IN_1ST_THEN, },
   { "return_in_1st_else", nir_opt_if_merge_test_config::RETURN_IN_1ST_ELSE, },
   { "return_in_2nd_then", nir_opt_if_merge_test_config::RETURN_IN_2ND_THEN, },
   { "return_in_2nd_else", nir_opt_if_merge_test_config::RETURN_IN_2ND_ELSE, },
};

class nir_opt_if_merge_test
   : public nir_opt_if_test
   , public ::testing::WithParamInterface<struct nir_opt_if_merge_test_config>
{
protected:
   virtual void SetUp();

   enum nir_opt_if_merge_test_config::return_location return_location;
};

void
nir_opt_if_merge_test::SetUp()
{
   struct nir_opt_if_merge_test_config config = GetParam();
   return_location = config.return_location;
}

INSTANTIATE_TEST_SUITE_P(
   nir_opt_if, nir_opt_if_merge_test,
   ::testing::ValuesIn(nir_opt_if_merge_test_configs),
   nir_opt_if_merge_test_config()
);

TEST_P(nir_opt_if_merge_test, opt_if_merge)
{
   /* Tests that opt_if_merge correctly merges if statements with the same
    * condition, parameterized on the location of a return statement added
    * within the control-flow.
    *
    * block b0:   // preds:
    * 32     %0 = deref_var &in (shader_in int)
    * 32     %1 = @load_deref (%0) (access=none)
    * 32     %2 = load_const (0x00000001)
    * 32     %3 = load_const (0x00000002)
    * 32     %4 = load_const (0x00000006)
    * 1      %5 = ige %1, %2 (0x1)
    *             // succs: b1 b2
    * if %5 {
    *     block b1:   // preds: b0
    *     32     %6 = iadd %1, %2 (0x1)
    *     32     %7 = deref_var &out (shader_out int)
    *                 @store_deref (%7, %6) (wrmask=x, access=none)
    *                 // succs: b3
    * } else {
    *     block b2:   // preds: b0
    *     32     %8 = iadd %1, %3 (0x2)
    *     32     %9 = deref_var &out (shader_out int)
    *                 @store_deref (%9, %8) (wrmask=x, access=none)
    *                 // succs: b3
    * }
    * block b3:  // preds: b1 b2, succs: b4 b5
    * if %5 {
    *     block b4:   // preds: b3
    *     32    %10 = imul %1, %3 (0x2)
    *                 // succs: b6
    * } else {
    *     block b5:   // preds: b3
    *     32    %11 = imul %1, %4 (0x6)
    *                 // succs: b6
    * }
    * block b6:   // preds: b4 b5
    * 32    %12 = phi b4: %10, b5: %11
    * 32    %13 = deref_var &out (shader_out int)
    *             @store_deref (%13, %12) (wrmask=x, access=none)
    *             // succs: b7
    * block b7:
    */

   int instr_in_1st_then = 3, instr_in_1st_else = 3;
   int instr_in_2nd_then = 1, instr_in_2nd_else = 1;

   nir_def *one = nir_imm_int(b, 1);
   nir_def *two = nir_imm_int(b, 2);
   nir_def *six = nir_imm_int(b, 6);

   nir_def *cmp_result = nir_ige(b, in_def, one);

   nir_if *nif = nir_push_if(b, cmp_result);

   nir_store_var(b, out_var, nir_iadd(b, in_def, one), 1);
   if (return_location == nir_opt_if_merge_test_config::RETURN_IN_1ST_THEN) {
      nir_jump(b, nir_jump_return);
      instr_in_1st_then++;
   }

   nir_push_else(b, NULL);

   nir_store_var(b, out_var, nir_iadd(b, in_def, two), 1);
   if (return_location == nir_opt_if_merge_test_config::RETURN_IN_1ST_ELSE) {
      nir_jump(b, nir_jump_return);
      instr_in_1st_else++;
   }

   nir_pop_if(b, NULL);

   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def,
                one->num_components, one->bit_size);

   nir_if *next_if = nir_push_if(b, cmp_result);

   nir_def *y1 = nir_imul(b, in_def, two);
   if (return_location == nir_opt_if_merge_test_config::RETURN_IN_2ND_THEN) {
      nir_jump(b, nir_jump_return);
      instr_in_2nd_then++;
   } else {
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b->cursor), y1);
   }

   nir_push_else(b, NULL);

   nir_def *y2 = nir_imul(b, in_def, six);
   if (return_location == nir_opt_if_merge_test_config::RETURN_IN_2ND_ELSE) {
      nir_jump(b, nir_jump_return);
      instr_in_2nd_else++;
   } else {
      nir_phi_instr_add_src(phi, nir_cursor_current_block(b->cursor), y2);
   }

   nir_pop_if(b, NULL);

   nir_builder_instr_insert(b, &phi->instr);

   // do_work
   nir_store_var(b, out_var, &phi->def, 1);

   if (return_location == nir_opt_if_merge_test_config::RETURN_IN_2ND_THEN ||
       return_location == nir_opt_if_merge_test_config::RETURN_IN_2ND_ELSE) {
      ASSERT_FALSE(nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false |
                                         nir_opt_if_avoid_fusing_successors));
   } else if (return_location == nir_opt_if_merge_test_config::NO_RETURN) {
      ASSERT_TRUE(nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false |
                                        nir_opt_if_avoid_fusing_successors));
      instr_in_1st_then += instr_in_2nd_then;
      instr_in_1st_else += instr_in_2nd_else;
      instr_in_2nd_then = 0;
      instr_in_2nd_else = 0;
   } else {
      ASSERT_TRUE(nir_opt_if(b->shader, nir_opt_if_optimize_phi_true_false |
                                        nir_opt_if_avoid_fusing_successors));
   }

   nir_validate_shader(b->shader, NULL);

   ASSERT_EQ(exec_list_length((&nir_if_first_then_block(nif)->instr_list)), instr_in_1st_then);
   ASSERT_EQ(exec_list_length((&nir_if_first_else_block(nif)->instr_list)), instr_in_1st_else);
   ASSERT_EQ(exec_list_length((&nir_if_first_then_block(next_if)->instr_list)), instr_in_2nd_then);
   ASSERT_EQ(exec_list_length((&nir_if_first_else_block(next_if)->instr_list)), instr_in_2nd_else);
}

TEST_F(nir_opt_if_test, opt_if_merge_run)
{
   /* nir_opt_if_merge folds a run of same-condition ifs, separated by nothing
    * but phis, into the first one in a single call:
    *
    * if (c) { a = in + 1 } else {}  p = phi(a, 0)
    * if (c) { b = p + 2 } else {}   q = phi(b, 0)
    * if (c) { d = q + 3 } else {}   r = phi(d, 0)
    */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *cond = nir_ine(b, in_def, zero);
   nir_def *value = in_def;
   nir_if *first = NULL;

   for (int i = 1; i <= 3; ++i) {
      nir_if *nif = nir_push_if(b, cond);
      first = first ? first : nif;
      nir_def *sum = nir_iadd_imm(b, value, i);
      nir_pop_if(b, NULL);
      value = nir_if_phi(b, sum, zero);
   }

   nir_store_var(b, out_var, value, 1);

   ASSERT_TRUE(nir_opt_if_merge(b->shader));
   nir_validate_shader(b->shader, NULL);

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b->impl->body)
      ifs += node->type == nir_cf_node_if;
   ASSERT_EQ(ifs, 1u);

   /* The three additions now chain inside the merged then-branch. */
   unsigned adds = 0;
   nir_foreach_instr(instr, nir_if_first_then_block(first)) {
      adds += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == nir_op_iadd;
   }
   ASSERT_EQ(adds, 3u);

   ASSERT_FALSE(nir_opt_if_merge(b->shader));
}

TEST_F(nir_opt_if_test, opt_if_merge_redundant_bcsel_of_phi)
{
   /* Redundant bcsel(cond, phi(then: x, else: 0), 0) and its logical inverse
    * bcsel(!cond, 0, phi(then: x, else: 0)) simplify to phi, allowing
    * consecutive same-condition ifs to merge.
    */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *cond = nir_ine(b, in_def, zero);
   nir_def *ncond = nir_inot(b, cond);

   nir_if *first = nir_push_if(b, cond);
   nir_def *a = nir_iadd_imm(b, in_def, 1);
   nir_pop_if(b, NULL);
   nir_def *p1 = nir_if_phi(b, a, zero);
   nir_def *s1 = nir_bcsel(b, cond, p1, zero);

   nir_push_if(b, cond);
   nir_def *bval = nir_iadd_imm(b, s1, 2);
   nir_pop_if(b, NULL);
   nir_def *p2 = nir_if_phi(b, bval, zero);
   nir_def *s2 = nir_bcsel(b, ncond, zero, p2);

   nir_push_if(b, cond);
   nir_def *cval = nir_iadd_imm(b, s2, 3);
   nir_pop_if(b, NULL);
   nir_def *p3 = nir_if_phi(b, cval, zero);

   /* Non-matching fallback value must NOT be simplified away. */
   nir_def *one = nir_imm_int(b, 1);
   nir_def *keep = nir_bcsel(b, cond, p3, one);
   nir_store_var(b, out_var, keep, 1);

   ASSERT_TRUE(nir_opt_if_merge(b->shader));
   nir_validate_shader(b->shader, NULL);

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b->impl->body)
      ifs += node->type == nir_cf_node_if;
   ASSERT_EQ(ifs, 1u);

   unsigned bcsels = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         bcsels += instr->type == nir_instr_type_alu &&
                   nir_instr_as_alu(instr)->op == nir_op_bcsel;
      }
   }
   ASSERT_EQ(bcsels, 1u);

   unsigned adds = 0;
   nir_foreach_instr(instr, nir_if_first_then_block(first)) {
      adds += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == nir_op_iadd;
   }
   ASSERT_EQ(adds, 3u);

   ASSERT_FALSE(nir_opt_if_merge(b->shader));
}

TEST_F(nir_opt_if_test, opt_if_fuse_successor_recursive)
{
   /* Tests that opt_if_fuse_successor recursively fuses the successor
    * and removes phis from unreachable blocks when at least one half
    * always ends in some kind of unconditional jump.
    *
    * block b0: // preds:
    * 32    %0 = deref_var &in (shader_in int)
    * 32    %1 = @load_deref (%0) (access=none)
    * 32    %2 = load_const (0x00000000)
    * 1     %3 = ine %1, %2 (0x0)
    * if %3 {
    *     block b1: // preds: b0
    *     32     %4 = @read_first_invocation (%1)
    * } else {
    *     block b2: // preds: b0
    *     32    %5 = load_const (0x00000001)
    *     1     %6 = ine %1, %5 (0x1)
    *     if %6 {
    *         block b3: // preds: b2
    *         return
    *     } else {
    *         block b4: // preds: b2
    *         halt
    *     }
    *     block b5: // preds:
    *     32     %7 = undefined
    * }
    * block b6: // preds: b1, b5
    * 32    %8 = phi b1: %4 b5: %7
    * 32    %9 = deref_var &out (shader_out int)
    *            @store_deref (%9, %8) (wrmask=x, access=none)
    * block b7:
    *
    */

   nir_def *dummy_1, *dummy_2;

   nir_push_if(b, nir_ine_imm(b, in_def, 0));
   {
      dummy_1 = nir_read_first_invocation(b, in_def);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, nir_ine_imm(b, in_def, 1));
      {
         nir_jump(b, nir_jump_return);
      }
      nir_push_else(b, NULL);
      {
         nir_jump(b, nir_jump_halt);
      }
      nir_pop_if(b, NULL);

      dummy_2 = nir_undef(b, 1, 32);
   }
   nir_pop_if(b, NULL);

   nir_def *dummy_phi = nir_if_phi(b, dummy_1, dummy_2);

   nir_store_var(b, out_var, dummy_phi, 1);

   ASSERT_TRUE(nir_opt_if(b->shader, (nir_opt_if_options) 0));

   nir_validate_shader(b->shader, NULL);

   check_nir_string(NIR_REFERENCE_SHADER(R"(
      shader: MESA_SHADER_COMPUTE
      name: nir_opt_if_test
      workgroup_size: 1, 1, 1
      max_subgroup_size: 128
      min_subgroup_size: 1
      decl_var shader_in INTERP_MODE_SMOOTH none int in (0.x, 0, 0)
      decl_var shader_out INTERP_MODE_SMOOTH none int out (0.x, 0, 0)
      decl_function main () (entrypoint)

      impl main {
          block b0:   // preds:
          32     %0 = undefined
          32     %1 = deref_var &in (shader_in int)
          32     %2 = @load_deref (%1) (access=none)
          32     %3 = load_const (0x00000000)
          1      %4 = ine %2, %3 (0x0)
          1      %5 = inot %4
                      // succs: b1 b5
          if %5 {
              block b1:   // preds: b0
              32     %6 = load_const (0x00000001)
              1      %7 = ine %3 (0x0), %6 (0x1)
                          // succs: b2 b3
              if %7 {
                  block b2:// preds: b1
                  return
                  // succs: b7
              } else {
                  block b3:  // preds: b1, succs: b4
              }
              block b4:// preds: b3
              halt
              // succs: b7
          } else {
              block b5:  // preds: b0, succs: b6
          }
          block b6:   // preds: b5
          32     %8 = @read_first_invocation (%2)
          32     %9 = deref_var &out (shader_out int)
                      @store_deref (%9, %8) (wrmask=x, access=none)
                      // succs: b7
          block b7:
      }
   )"));
}

TEST_F(nir_opt_if_test, opt_if_fuse_successor_break)
{
   /* We need to make sure phi sources are updated when a break block is moved.
    * Earlier versions had lowered phi sources to registers to avoid verifying
    * that these cases are handled correctly.
    *
    * block b0: // preds:
    * 32    %0 = deref_var &in (shader_in int)
    * 32    %1 = @load_deref (%0) (access=none)
    * loop {
    *     block b1: // preds: b0
    *     32    %2 = load_const (0x00000000)
    *     1     %3 = ine %1, %2 (0x0)
    *     if %3 {
    *         block b2: // preds: b1
    *         32    %4 = load_const (0x00000001)
    *         break
    *     } else {
    *         block b3: // preds: b1
    *         32    %5 = load_const (0x00000002)
    *         break
    *     }
    *     block b4: // preds:
    * }
    * block b5:   // preds: b2, b3
    * 32    %6 = phi b2: %4 b3: %5
    * 32    %7 = deref_var &out (shader_out int)
    *            @store_deref (%7, %6) (wrmask=x, access=none)
    * block b6:
    */

   nir_def *dummy_1, *dummy_2;

   nir_push_loop(b);
   {
      nir_push_if(b, nir_ine_imm(b, in_def, 0));
      {
         dummy_1 = nir_imm_int(b, 1);
         nir_jump(b, nir_jump_break);
      }
      nir_push_else(b, NULL);
      {
         dummy_2 = nir_imm_int(b, 2);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   nir_phi_instr *phi_instr = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_instr->instr, &phi_instr->def, 1, 32);
   nir_phi_instr_add_src(phi_instr, nir_def_block(dummy_1), dummy_1);
   nir_phi_instr_add_src(phi_instr, nir_def_block(dummy_2), dummy_2);
   nir_builder_instr_insert(b, &phi_instr->instr);
   nir_store_var(b, out_var, &phi_instr->def, 1);

   ASSERT_TRUE(nir_opt_if(b->shader, (nir_opt_if_options) 0));

   nir_validate_shader(b->shader, NULL);

   check_nir_string(NIR_REFERENCE_SHADER(R"(
      shader: MESA_SHADER_COMPUTE
      name: nir_opt_if_test
      workgroup_size: 1, 1, 1
      max_subgroup_size: 128
      min_subgroup_size: 1
      decl_var shader_in INTERP_MODE_SMOOTH none int in (0.x, 0, 0)
      decl_var shader_out INTERP_MODE_SMOOTH none int out (0.x, 0, 0)
      decl_function main () (entrypoint)

      impl main {
          block b0:  // preds:
          32    %0 = deref_var &in (shader_in int)
          32    %1 = @load_deref (%0) (access=none)
                     // succs: b1
          loop {
              block b1:  // preds: b0
              32    %2 = load_const (0x00000000)
              1     %3 = ine %1, %2 (0x0)
                         // succs: b2 b3
              if %3 {
                  block b2:  // preds: b1
                  32    %4 = load_const (0x00000001)
                             break
                             // succs: b5
              } else {
                  block b3:  // preds: b1, succs: b4
              }
              block b4:  // preds: b3
              32    %5 = load_const (0x00000002)
                         break
                         // succs: b5
          }
          block b5:  // preds: b2 b4
          32    %6 = phi b2: %4 (0x1), b4: %5 (0x2)
          32    %7 = deref_var &out (shader_out int)
                     @store_deref (%7, %6) (wrmask=x, access=none)
                     // succs: b6
          block b6:
      }
   )"));
}

TEST_F(nir_opt_if_test, opt_if_many_sibling_ifs_shared_condition)
{
   /* Exercise the dominated-subtree fast path in opt_if_evaluate_condition_use
    * (> 64 uses of a shared predicate across many sibling small if-blocks):
    * verify direct condition replacement, 1-step ALU propagation through an
    * outer ior/bcsel, and leaving phi-source replacement all work identically
    * to the full use-list walk.
    */
   nir_variable *in2_var =
      nir_variable_create(b->shader, nir_var_shader_in, glsl_int_type(), "in2");
   nir_def *in2 = nir_load_var(b, in2_var);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *cond = nir_ine(b, in_def, zero);
   nir_def *not_cond = nir_inot(b, cond);
   nir_def *other = nir_ine(b, in2, zero);
   nir_def *outer_or = nir_ior(b, cond, other);
   nir_def *outer_sel = nir_bcsel(b, not_cond, in2, in_def);

   const unsigned num_ifs = 96;
   for (unsigned i = 0; i < num_ifs; i++) {
      nir_push_if(b, not_cond);
      if (i == 0) {
         /* Inside if (!cond): cond == false, !cond == true,
          * outer_or = ior(false, other), outer_sel = bcsel(true, in2, in_def). */
         nir_def *u0 = nir_b2i32(b, cond);
         nir_def *u1 = nir_b2i32(b, outer_or);
         nir_store_var(b, out_var,
                       nir_iadd(b, u0, nir_iadd(b, u1, outer_sel)), 1);
      } else {
         nir_store_var(b, out_var, nir_imm_int(b, (int)i), 1);
      }
      nir_push_else(b, NULL);
      if (i == 1) {
         /* Inside else of if (!cond): cond == true, !cond == false. */
         nir_def *u0 = nir_b2i32(b, not_cond);
         nir_store_var(b, out_var, u0, 1);
      }
      nir_pop_if(b, NULL);
   }

   ASSERT_TRUE(nir_opt_if(b->shader, (nir_opt_if_options) 0));
   nir_validate_shader(b->shader, NULL);

   /* After constant folding + copy prop, outer_or's propagated copy inside
    * branch 0 simplifies to other (cond -> false), outer_sel's propagated copy
    * simplifies to in2 (not_cond -> true), and direct uses of cond / not_cond
    * inside branches 0 and 1 become constants.
    */
   nir_opt_constant_folding(b->shader);
   nir_opt_algebraic(b->shader);
   nir_opt_dce(b->shader);
   nir_validate_shader(b->shader, NULL);

   /* Neither outer_or nor outer_sel should remain referenced after their
    * propagated copies fold away.
    */
   bool found_outer_or = false;
   bool found_outer_sel = false;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr == &nir_def_as_alu(outer_or)->instr)
            found_outer_or = true;
         if (instr == &nir_def_as_alu(outer_sel)->instr)
            found_outer_sel = true;
      }
   }
   EXPECT_FALSE(found_outer_or);
   EXPECT_FALSE(found_outer_sel);
}

TEST_F(nir_opt_if_test, opt_if_many_sibling_ifs_rewrite_comp)
{
   /* Exercise the small-branch fast path in rewrite_comp_uses_within_if
    * when the tested SSA def has > 64 uses across sibling ifs.
    */
   nir_def *target = nir_imm_int(b, 42);
   nir_def *cmp = nir_ieq(b, in_def, target);

   const unsigned num_ifs = 96;
   for (unsigned i = 0; i < num_ifs; i++) {
      nir_push_if(b, cmp);
      nir_store_var(b, out_var, nir_iadd_imm(b, in_def, (int)i), 1);
      nir_pop_if(b, NULL);
   }

   ASSERT_TRUE(nir_opt_if(b->shader, (nir_opt_if_options) 0));
   nir_validate_shader(b->shader, NULL);

   /* Every in_def use inside the then-branches should have been rewritten to
    * target (42), leaving only the single use in `cmp`.
    */
   unsigned remaining_uses = 0;
   nir_foreach_use_including_if(_, in_def)
      remaining_uses++;
   EXPECT_EQ(remaining_uses, 1u);
}
