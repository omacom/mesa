/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"

class nir_opt_remove_phis_test : public nir_test {
protected:
   nir_opt_remove_phis_test()
      : nir_test::nir_test("nir_opt_remove_phis_test", MESA_SHADER_COMPUTE)
   {
   }

   unsigned count_phis(nir_block *block)
   {
      unsigned count = 0;
      nir_foreach_phi(phi, block)
         count++;
      return count;
   }
};

TEST_F(nir_opt_remove_phis_test, merge_undef_loop_header_phi)
{
   /* Loop header has phi_u(pre: undef, back: next) before
    * phi_d(pre: 0, back: next). phi_u should merge into phi_d regardless of
    * order. */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_block *preheader = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, preheader, undef);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, preheader, zero);

   nir_def *sum = nir_iadd(b, &phi_u->def, &phi_d->def);
   nir_def *next = nir_iadd_imm(b, &phi_d->def, 1);
   nir_store_global(b, sum, addr);

   nir_if *brk = nir_push_if(b, nir_ige_imm(b, next, 4));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, brk);

   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(phi_u, latch, next);
   nir_phi_instr_add_src(phi_d, latch, next);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(header), &phi_d->instr);
   nir_instr_insert(nir_before_block(header), &phi_u->instr);

   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 2u);
   ASSERT_TRUE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 1u);

   /* Confirm the remaining phi is phi_d (preheader source is 0, not undef). */
   nir_foreach_phi(phi, header) {
      nir_foreach_phi_src(src, phi) {
         if (src->pred == preheader) {
            EXPECT_EQ(src->src.ssa, zero);
         }
      }
   }
}

TEST_F(nir_opt_remove_phis_test, merge_undef_loop_header_phi_defined_first)
{
   /* Defined phi_d appears before undef-bearing phi_u. */
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_block *preheader = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, preheader, zero);

   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, preheader, undef);

   nir_def *next = nir_iadd_imm(b, &phi_d->def, 1);
   nir_store_global(b, nir_iadd(b, &phi_u->def, &phi_d->def), addr);

   nir_if *brk = nir_push_if(b, nir_ige_imm(b, next, 4));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, brk);

   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(phi_d, latch, next);
   nir_phi_instr_add_src(phi_u, latch, next);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(header), &phi_u->instr);
   nir_instr_insert(nir_before_block(header), &phi_d->instr);

   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 2u);
   ASSERT_TRUE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 1u);
}

TEST_F(nir_opt_remove_phis_test, skip_convergent_to_divergent_refinement)
{
   /* With valid divergence metadata, do not merge a convergent phi(undef, u)
    * into a divergent phi(tid, u). */
   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_block *preheader = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, preheader, undef);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, preheader, tid);

   nir_store_global(b, nir_iadd(b, &phi_u->def, &phi_d->def), addr);

   nir_if *brk = nir_push_if(b, nir_ieq_imm(b, &phi_u->def, 7));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, brk);

   nir_def *ub = nir_load_ubo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 0));
   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(phi_u, latch, ub);
   nir_phi_instr_add_src(phi_d, latch, ub);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(header), &phi_d->instr);
   nir_instr_insert(nir_before_block(header), &phi_u->instr);

   nir_validate_shader(b->shader, NULL);
   nir_divergence_analysis(b->shader);
   ASSERT_FALSE(phi_u->def.divergent);
   ASSERT_TRUE(phi_d->def.divergent);
   ASSERT_FALSE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 2u);
}

TEST_F(nir_opt_remove_phis_test, merge_divergent_undef_into_divergent_defined)
{
   /* With valid divergence metadata, merging a divergent phi(undef, x) into a
    * divergent phi(tid, x) is valid. */
   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_block *preheader = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, preheader, undef);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, preheader, tid);

   nir_def *x = nir_iadd(b, &phi_d->def, tid);
   nir_store_global(b, nir_iadd(b, &phi_u->def, &phi_d->def), addr);

   nir_if *brk = nir_push_if(b, nir_ige_imm(b, x, 16));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, brk);

   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(phi_u, latch, x);
   nir_phi_instr_add_src(phi_d, latch, x);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(header), &phi_d->instr);
   nir_instr_insert(nir_before_block(header), &phi_u->instr);

   nir_validate_shader(b->shader, NULL);
   nir_divergence_analysis(b->shader);
   ASSERT_TRUE(phi_u->def.divergent);
   ASSERT_TRUE(phi_d->def.divergent);
   ASSERT_TRUE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 1u);
}

TEST_F(nir_opt_remove_phis_test, skip_direct_cycle)
{
   /* phi_d directly references phi_u on backedge: must not merge phi_u into
    * phi_d. */
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_block *preheader = nir_cursor_current_block(b->cursor);
   nir_loop *loop = nir_push_loop(b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, preheader, undef);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, preheader, nir_imm_int(b, 0));

   nir_def *x = nir_load_global(b, 1, 32, addr);
   nir_store_global(b, nir_iadd(b, &phi_u->def, &phi_d->def), addr);

   nir_if *brk = nir_push_if(b, nir_ieq_imm(b, x, 0));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, brk);

   nir_block *latch = nir_cursor_current_block(b->cursor);
   nir_phi_instr_add_src(phi_u, latch, x);
   nir_phi_instr_add_src(phi_d, latch, &phi_u->def);
   nir_pop_loop(b, loop);

   nir_instr_insert(nir_before_block(header), &phi_d->instr);
   nir_instr_insert(nir_before_block(header), &phi_u->instr);

   nir_validate_shader(b->shader, NULL);
   ASSERT_FALSE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(header), 2u);
}

TEST_F(nir_opt_remove_phis_test, skip_if_merge_1def_without_divergence)
{
   /* Without valid divergence metadata, do not refine a 1-defined-src if-merge
    * phi so nir_divergence_ignore_undef_if_phi_srcs cannot lose uniformity. */
   nir_def *cond = nir_ieq_imm(b, nir_channel(b, nir_load_local_invocation_id(b), 0), 0);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *undef = nir_undef(b, 1, 32);
   nir_def *addr = nir_undef(b, 1, 64);

   nir_if *nif = nir_push_if(b, cond);
   nir_def *uval = nir_load_ubo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 0));
   nir_block *then_blk = nir_cursor_current_block(b->cursor);
   nir_push_else(b, nif);
   nir_block *else_blk = nir_cursor_current_block(b->cursor);
   nir_pop_if(b, nif);

   nir_block *merge = nir_cursor_current_block(b->cursor);
   nir_phi_instr *phi_u = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_u->instr, &phi_u->def, 1, 32);
   nir_phi_instr_add_src(phi_u, then_blk, uval);
   nir_phi_instr_add_src(phi_u, else_blk, undef);

   nir_phi_instr *phi_d = nir_phi_instr_create(b->shader);
   nir_def_init(&phi_d->instr, &phi_d->def, 1, 32);
   nir_phi_instr_add_src(phi_d, then_blk, uval);
   nir_phi_instr_add_src(phi_d, else_blk, zero);

   nir_instr_insert(nir_before_block(merge), &phi_d->instr);
   nir_instr_insert(nir_before_block(merge), &phi_u->instr);

   b->cursor = nir_after_block(merge);
   nir_store_global(b, nir_iadd(b, &phi_u->def, &phi_d->def), addr);

   nir_validate_shader(b->shader, NULL);
   ASSERT_FALSE(nir_opt_remove_phis(b->shader));
   nir_validate_shader(b->shader, NULL);
   ASSERT_EQ(count_phis(merge), 2u);
}
