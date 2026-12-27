/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
#include "agx_compiler.h"
}

static inline nir_builder
make_compute_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static inline nir_def *
make_buffer_addr(nir_builder *b, nir_def *base_u64, nir_def *byte_offset)
{
   return nir_iadd(b, base_u64, nir_u2u64(b, byte_offset));
}

static inline nir_def *
make_desc_base(nir_builder *b, int preamble_base)
{
   nir_def *set = nir_load_preamble(b, 1, 64, .base = preamble_base);
   nir_def *desc = nir_load_global_constant(
      b, 4, 32, set,
      .access = (gl_access_qualifier)ACCESS_CAN_SPECULATE,
      .align_mul = 16);
   return nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                 nir_channel(b, desc, 1));
}

static inline unsigned
count_intrinsics(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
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

static inline unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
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

static inline unsigned
count_ifs(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
            if (block == nir_if_first_then_block(nif))
               n++;
         }
      }
   }
   return n;
}

TEST(MonotonicBitInsert, MonotonicBitInsertBranchFold)
{
   /* Inside a 0..31 unit-stepped loop, `(acc | (1u << (i & 31))) != acc` is
    * always true in the loop body when `acc` starts at 0 and only ever sets
    * bit `i`, but must not fold when `acc` starts nonzero OR when tested in
    * the loop header before the `i >= 32` exit break (where i == 32 wraps
    * `1u << (32 & 31)` back to bit 0). */
   const char *names[3] = {
      "bit-init-zero",
      "bit-init-nonzero",
      "bit-header-before-break",
   };
   for (int mode = 0; mode < 3; ++mode) {
      nir_builder b = make_compute_shader(names[mode]);
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);

      nir_def *iv_init = nir_imm_int(&b, 0);
      nir_def *acc_init = nir_imm_int(&b, mode == 1 ? 1 : 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      nir_def *hdr_cond = NULL;
      nir_def *hdr_with_bit = NULL;
      if (mode == 2) {
         nir_def *hbit = nir_ishl(&b, nir_imm_int(&b, 1),
                                  nir_iand_imm(&b, &iv_phi->def, 31));
         hdr_with_bit = nir_ior(&b, &acc_phi->def, hbit);
         hdr_cond = nir_ine(&b, hdr_with_bit, &acc_phi->def);
      }

      nir_push_if(&b, nir_ige_imm(&b, &iv_phi->def, 32));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *with_bit = hdr_with_bit;
      nir_def *cond = hdr_cond;
      if (mode != 2) {
         nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1),
                                 nir_iand_imm(&b, &iv_phi->def, 31));
         with_bit = nir_ior(&b, &acc_phi->def, bit);
         cond = nir_ine(&b, with_bit, &acc_phi->def);
      }

      nir_if *nif = nir_push_if(&b, cond);
      nir_def *sample = nir_load_global(&b, 1, 32,
                                        make_buffer_addr(&b, base,
                                                         nir_ishl_imm(&b, &iv_phi->def, 2)),
                                        .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, nir_ine_imm(&b, sample, 0), with_bit, &acc_phi->def);
      nir_pop_if(&b, nif);

      nir_def *acc_next = nir_if_phi(&b, sel, &acc_phi->def);
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *res = &acc_phi->def;
      if (mode == 2)
         res = nir_bcsel(&b, hdr_cond, res, nir_imm_int(&b, 0));
      nir_store_global(&b, res, out, .align_mul = 4);
      nir_validate_shader(b.shader, "bit-insert setup");

      ASSERT_EQ(count_ifs(b.shader), 2u);
      bool changed = agx_nir_opt_monotonic_bit_insert(b.shader);
      nir_validate_shader(b.shader, "bit-insert lowered");
      if (mode == 0) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_ifs(b.shader), 1u);
      } else {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_ifs(b.shader), 2u);
      }
      ralloc_free(b.shader);
   }
}

TEST(MonotonicBitInsert, RunsBeforeRuntimeUnroll)
{
   /* Verify the pass folds the tautological guard before runtime-loop
    * unrolling converts the 32-trip loop from unit-stepped to multi-stepped. */
   nir_builder b = make_compute_shader("bit-before-unroll");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);

   nir_def *iv_init = nir_imm_int(&b, 0);
   nir_def *acc_init = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, iv_init);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, acc_init);

   b.cursor = nir_after_block(header);

   nir_push_if(&b, nir_ige_imm(&b, &iv_phi->def, 32));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1),
                           nir_iand_imm(&b, &iv_phi->def, 31));
   nir_def *cand = nir_ior(&b, &acc_phi->def, bit);
   nir_def *guard = nir_ine(&b, cand, &acc_phi->def);

   nir_if *nif = nir_push_if(&b, guard);
   nir_def *addr = make_buffer_addr(&b, base, nir_ishl_imm(&b, &iv_phi->def, 2));
   nir_def *v = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *set = nir_bcsel(&b, nir_ilt_imm(&b, v, 0), cand, &acc_phi->def);
   nir_pop_if(&b, nif);

   nir_def *merge = nir_if_phi(&b, set, &acc_phi->def);

   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_phi_instr_add_src(acc_phi, latch, merge);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
   nir_validate_shader(b.shader, "bit-before-unroll setup");

   /* Running monotonic bit-insert before runtime unroll eliminates the inner
    * guard so unrolling produces a branch-free loop body. */
   EXPECT_TRUE(agx_nir_opt_monotonic_bit_insert(b.shader));
   EXPECT_EQ(count_ifs(b.shader), 1u);
   EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
   nir_validate_shader(b.shader, "bit-before-unroll unrolled");
   /* No inner body guards remain (only loop exit tests and guarded tail steps). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ine), 0u);
   ralloc_free(b.shader);
}

TEST(MonotonicBitInsert, Bitmask64BitAndDirectValueFold)
{
   /* 64-bit bitmask in a [0, 64) loop folds both `(acc64 & (1ULL << i)) ==
    * (1ULL << i)` guards and direct `(uint(acc64 >> i) & 1u)` values, even
    * when updated via `ixor`. A 32-bit accumulator in the same [0, 64) loop or
    * a 64-bit accumulator using `(i & 31)` must stay untouched. */
   for (int mode = 0; mode < 3; ++mode) {
      const unsigned acc_bits = (mode == 1) ? 32 : 64;
      const unsigned sh_mask = (mode == 2) ? 31 : (acc_bits - 1);
      nir_builder b = make_compute_shader("bit64-mode");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);

      nir_def *iv_init = nir_imm_int(&b, 0);
      nir_def *acc_init = nir_imm_intN_t(&b, 0, acc_bits);
      nir_def *dup_init = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, acc_bits);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      nir_phi_instr *dup_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&dup_phi->instr, &dup_phi->def, 1, 32);
      nir_phi_instr_add_src(dup_phi, pre, dup_init);

      b.cursor = nir_after_block(header);
      nir_push_if(&b, nir_uge_imm(&b, &iv_phi->def, 64));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sh = nir_iand_imm(&b, &iv_phi->def, sh_mask);
      nir_def *bit = nir_ishl(&b, nir_imm_intN_t(&b, 1, acc_bits), sh);
      nir_def *masked = nir_iand(&b, &acc_phi->def, bit);
      nir_def *is_set = nir_ieq(&b, masked, bit);

      nir_def *shifted = nir_ushr(&b, &acc_phi->def, sh);
      nir_def *shifted32 = (acc_bits == 64) ? nir_u2u32(&b, shifted) : shifted;
      nir_def *dup_bit = nir_iand_imm(&b, shifted32, 1);
      nir_def *dup_next = nir_iadd(&b, &dup_phi->def, dup_bit);

      nir_if *nif = nir_push_if(&b, is_set);
      nir_def *t_val = &acc_phi->def;
      nir_push_else(&b, nif);
      nir_def *v = nir_load_global(&b, 1, 32,
                                   make_buffer_addr(&b, base,
                                                    nir_ishl_imm(&b, &iv_phi->def, 2)),
                                   .align_mul = 4);
      nir_def *toggled = nir_ixor(&b, &acc_phi->def, bit);
      nir_def *f_val = nir_bcsel(&b, nir_ine_imm(&b, v, 0), toggled, &acc_phi->def);
      nir_pop_if(&b, nif);

      nir_def *acc_next = nir_if_phi(&b, t_val, f_val);
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_phi_instr_add_src(dup_phi, latch, dup_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_instr_insert(nir_before_block(header), &dup_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *acc32 =
         (acc_bits == 64) ? nir_u2u32(&b, &acc_phi->def) : &acc_phi->def;
      nir_def *res = nir_iadd(&b, acc32, &dup_phi->def);
      nir_store_global(&b, res, out, .align_mul = 4);
      nir_validate_shader(b.shader, "bit64 setup");

      ASSERT_EQ(count_ifs(b.shader), 2u);
      bool changed = agx_nir_opt_monotonic_bit_insert(b.shader);
      nir_validate_shader(b.shader, "bit64 lowered");
      if (mode == 0) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_ifs(b.shader), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_ushr), 0u);
      } else {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_ifs(b.shader), 2u);
      }
      ralloc_free(b.shader);
   }
}

TEST(MonotonicBitInsert, InclusiveBoundCountdownAndBottomTested)
{
   /* 0: inclusive bound `for (i = 0; i <= 31; ++i)` using ubitfield_extract
    * 1: signed countdown `for (int i = 31; i >= 0; --i)`
    * 2: unsigned countdown `for (uint i = 31; i >= 0u; --i)` (infinite, must NOT fold)
    * 3: bottom-tested `do { ... } while (++i < 32)` with test in header
    * 4: bottom-tested unsigned countdown from 0 (wraps to UINT_MAX, must NOT fold) */
   for (int mode = 0; mode < 5; ++mode) {
      nir_builder b = make_compute_shader("loop-shape-mode");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);

      const uint32_t start = (mode == 1 || mode == 2) ? 31u : 0u;
      nir_def *iv_init = nir_imm_int(&b, start);
      nir_def *acc_init = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      b.cursor = nir_after_block(header);

      if (mode == 0) {
         /* break when 31 < iv (continue while iv <= 31) */
         nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 31), &iv_phi->def));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      } else if (mode == 1) {
         /* break when iv < 0 (signed) */
         nir_push_if(&b, nir_ilt_imm(&b, &iv_phi->def, 0));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      } else if (mode == 2) {
         /* break when iv < 0u (unsigned, always false -> infinite) */
         nir_push_if(&b, nir_ult(&b, &iv_phi->def, nir_imm_int(&b, 0)));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }

      nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), &iv_phi->def);
      nir_def *guard;
      if (mode == 0) {
         nir_def *ext = nir_ubitfield_extract(&b, &acc_phi->def, &iv_phi->def,
                                              nir_imm_int(&b, 1));
         guard = nir_ieq_imm(&b, ext, 0);
      } else {
         guard = nir_ieq_imm(&b, nir_iand(&b, &acc_phi->def, bit), 0);
      }

      nir_if *nif = nir_push_if(&b, guard);
      nir_def *v = nir_load_global(&b, 1, 32,
                                   make_buffer_addr(&b, base,
                                                    nir_ishl_imm(&b, &iv_phi->def, 2)),
                                   .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, nir_ine_imm(&b, v, 0),
                               nir_ior(&b, &acc_phi->def, bit), &acc_phi->def);
      nir_pop_if(&b, nif);

      nir_def *acc_next = nir_if_phi(&b, sel, &acc_phi->def);
      nir_def *iv_next =
         (mode == 1 || mode == 2 || mode == 4)
            ? nir_isub(&b, &iv_phi->def, nir_imm_int(&b, 1))
            : nir_iadd_imm(&b, &iv_phi->def, 1);

      if (mode == 3) {
         nir_push_if(&b, nir_ige_imm(&b, iv_next, 32));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      } else if (mode == 4) {
         /* break when 0u >= iv_next (continue while iv_next > 0u) */
         nir_push_if(&b, nir_uge(&b, nir_imm_int(&b, 0), iv_next));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
      nir_validate_shader(b.shader, "loop-shape setup");

      ASSERT_EQ(count_ifs(b.shader), 2u);
      bool changed = agx_nir_opt_monotonic_bit_insert(b.shader);
      nir_validate_shader(b.shader, "loop-shape lowered");
      if (mode == 0 || mode == 1 || mode == 3) {
         EXPECT_TRUE(changed) << "mode=" << mode;
         EXPECT_EQ(count_ifs(b.shader), 1u) << "mode=" << mode;
      } else {
         EXPECT_FALSE(changed) << "mode=" << mode;
         EXPECT_EQ(count_ifs(b.shader), 2u) << "mode=" << mode;
      }
      ralloc_free(b.shader);
   }
}

TEST(MonotonicBitInsert, NonZeroStartDisjointInitDynamicBoundAnd16Bit)
{
   /* 0: start=1, bound=32, acc_init=1u (disjoint from [1, 31]), iadd update -> folds
    * 1: start=1, bound=32, acc_init=2u (bit 1 overlaps [1, 31]) -> must NOT fold
    * 2: dynamic bound = umin(n, 32u) -> folds via range analysis
    * 3: dynamic bound = umin(n, 33u) -> must NOT fold for 32-bit acc
    * 4: 16-bit IV + 16-bit acc + `iv != 16` exit -> folds */
   for (int mode = 0; mode < 5; ++mode) {
      const unsigned bits = (mode == 4) ? 16 : 32;
      nir_builder b = make_compute_shader("disjoint-dyn-16");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 12);

      nir_def *iv_init = nir_imm_intN_t(&b, (mode <= 1) ? 1 : 0, bits);
      nir_def *acc_init =
         nir_imm_intN_t(&b, mode == 0 ? 1u : (mode == 1 ? 2u : 0u), bits);
      nir_def *dyn_bound = NULL;
      if (mode == 2)
         dyn_bound = nir_umin(&b, n, nir_imm_int(&b, 32));
      else if (mode == 3)
         dyn_bound = nir_umin(&b, n, nir_imm_int(&b, 33));

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, bits);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, bits);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      b.cursor = nir_after_block(header);
      if (mode == 4) {
         nir_push_if(&b, nir_ieq(&b, &iv_phi->def, nir_imm_intN_t(&b, 16, 16)));
      } else if (mode == 2 || mode == 3) {
         nir_push_if(&b, nir_uge(&b, &iv_phi->def, dyn_bound));
      } else {
         nir_push_if(&b, nir_uge_imm(&b, &iv_phi->def, 32));
      }
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *iv32 = (bits == 16) ? nir_u2u32(&b, &iv_phi->def) : &iv_phi->def;
      nir_def *bit = nir_ishl(&b, nir_imm_intN_t(&b, 1, bits), iv32);
      nir_def *added = (mode == 0) ? nir_iadd(&b, &acc_phi->def, bit)
                                   : nir_ior(&b, &acc_phi->def, bit);
      nir_def *guard = nir_ine(&b, added, &acc_phi->def);

      nir_if *nif = nir_push_if(&b, guard);
      nir_def *v = nir_load_global(&b, 1, 32,
                                   make_buffer_addr(&b, base,
                                                    nir_ishl_imm(&b, iv32, 2)),
                                   .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, nir_ine_imm(&b, v, 0), added, &acc_phi->def);
      nir_pop_if(&b, nif);

      nir_def *acc_next = nir_if_phi(&b, sel, &acc_phi->def);
      nir_def *iv_next = nir_iadd(&b, &iv_phi->def, nir_imm_intN_t(&b, 1, bits));

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_def *res = (bits == 16) ? nir_u2u32(&b, &acc_phi->def) : &acc_phi->def;
      nir_store_global(&b, res, out, .align_mul = 4);
      nir_validate_shader(b.shader, "disjoint-dyn-16 setup");

      ASSERT_EQ(count_ifs(b.shader), 2u);
      bool changed = agx_nir_opt_monotonic_bit_insert(b.shader);
      nir_validate_shader(b.shader, "disjoint-dyn-16 lowered");
      if (mode == 0 || mode == 2 || mode == 4) {
         EXPECT_TRUE(changed) << "mode=" << mode;
         EXPECT_EQ(count_ifs(b.shader), 1u) << "mode=" << mode;
      } else {
         EXPECT_FALSE(changed) << "mode=" << mode;
         EXPECT_EQ(count_ifs(b.shader), 2u) << "mode=" << mode;
      }
      ralloc_free(b.shader);
   }
}

static inline unsigned
count_ifs_in_impl(nir_function_impl *impl)
{
   unsigned n = 0;
   nir_foreach_block(block, impl) {
      if (block->cf_node.parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
         if (block == nir_if_first_then_block(nif))
            n++;
      }
   }
   return n;
}

TEST(MonotonicBitInsert, MultiFunctionRangeTableIsolation)
{
   /* Two functions in the same shader with colliding SSA def->index on their
    * dynamic loop bounds: fn1's bound is umin(n, 32) (folds), while fn2's
    * bound at the identical SSA index is unbounded (must NOT inherit fn1's
    * cached upper bound from range_ht). */
   nir_builder b = make_compute_shader("multi-fn-range-ht");

   auto build_loop_impl = [&](nir_builder *bld, bool bounded) -> nir_def * {
      nir_def *base = make_desc_base(bld, 4);
      nir_def *out = make_desc_base(bld, 8);
      nir_def *n = nir_load_preamble(bld, 1, 32, .base = 12);
      nir_def *bound =
         bounded ? nir_umin(bld, n, nir_imm_int(bld, 32))
                 : nir_iadd_imm(bld, n, 1);

      nir_def *iv_init = nir_imm_int(bld, 0);
      nir_def *acc_init = nir_imm_int(bld, 0);

      nir_loop *loop = nir_push_loop(bld);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(bld->shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(bld->shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      bld->cursor = nir_after_block(header);
      nir_push_if(bld, nir_uge(bld, &iv_phi->def, bound));
      nir_jump(bld, nir_jump_break);
      nir_pop_if(bld, NULL);

      nir_def *bit = nir_ishl(bld, nir_imm_int(bld, 1), &iv_phi->def);
      nir_def *guard = nir_ieq_imm(bld, nir_iand(bld, &acc_phi->def, bit), 0);

      nir_if *nif = nir_push_if(bld, guard);
      nir_def *v = nir_load_global(bld, 1, 32,
                                   make_buffer_addr(bld, base,
                                                    nir_ishl_imm(bld, &iv_phi->def, 2)),
                                   .align_mul = 4);
      nir_def *sel = nir_bcsel(bld, nir_ine_imm(bld, v, 0),
                               nir_ior(bld, &acc_phi->def, bit), &acc_phi->def);
      nir_pop_if(bld, nif);

      nir_def *acc_next = nir_if_phi(bld, sel, &acc_phi->def);
      nir_def *iv_next = nir_iadd_imm(bld, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(bld, loop);

      nir_store_global(bld, &acc_phi->def, out, .align_mul = 4);
      return bound;
   };

   nir_def *bound1 = build_loop_impl(&b, true);

   nir_function *fn2 = nir_function_create(b.shader, "unbounded_helper");
   nir_function_impl *impl2 = nir_function_impl_create(fn2);
   nir_builder b2 = nir_builder_at(nir_before_impl(impl2));
   nir_def *bound2 = build_loop_impl(&b2, false);

   ASSERT_EQ(bound1->index, bound2->index);
   nir_validate_shader(b.shader, "multi-fn setup");
   ASSERT_EQ(count_ifs_in_impl(b.impl), 2u);
   ASSERT_EQ(count_ifs_in_impl(impl2), 2u);

   EXPECT_TRUE(agx_nir_opt_monotonic_bit_insert(b.shader));
   nir_validate_shader(b.shader, "multi-fn lowered");
   EXPECT_EQ(count_ifs_in_impl(b.impl), 1u);
   EXPECT_EQ(count_ifs_in_impl(impl2), 2u);

   ralloc_free(b.shader);
}

TEST(MonotonicBitInsert, NoOpAndNonBitmaskLoopSkipDominance)
{
   /* 1. Loop-free shader skips dominance. */
   {
      nir_builder b = make_compute_shader("mono-noop-loop-free");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_store_global(&b, nir_iadd_imm(&b, x, 1), base, .align_mul = 4);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_opt_monotonic_bit_insert(b.shader));
      EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);
      nir_validate_shader(b.shader, "mono noop loop-free");
      ralloc_free(b.shader);
   }

   /* 2. Counted loop without a monotonic (1 << iv) bitmask accumulator skips
    *    dominance analysis. */
   {
      nir_builder b = make_compute_shader("mono-noop-sum-loop");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_block *pre = nir_cursor_current_block(b.cursor);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);

      nir_phi_instr *sum_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&sum_phi->instr, &sum_phi->def, 1, 32);
      nir_phi_instr_add_src(sum_phi, pre, zero);

      nir_push_if(&b, nir_uge_imm(&b, &iv_phi->def, 32));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *v = nir_load_global(
         &b, 1, 32, make_buffer_addr(&b, base, nir_ishl_imm(&b, &iv_phi->def, 2)),
         .align_mul = 4);
      nir_def *sum_next = nir_iadd(&b, &sum_phi->def, v);
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(sum_phi, latch, sum_next);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &sum_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &sum_phi->def, out, .align_mul = 4);

      nir_metadata_invalidate(b.shader);
      EXPECT_FALSE(agx_nir_opt_monotonic_bit_insert(b.shader));
      EXPECT_EQ(b.impl->valid_metadata & nir_metadata_dominance, 0u);
      nir_validate_shader(b.shader, "mono noop sum-loop");
      ralloc_free(b.shader);
   }
}
