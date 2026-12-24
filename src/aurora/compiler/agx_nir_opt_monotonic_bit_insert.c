/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Fold tautological bit-membership guards and bit-test values inside
 * unit-stepped loops where an integer bitmask accumulator (16-, 32-, or
 * 64-bit) only ever modifies bit `iv` on each iteration and starts with all
 * loop-visited bit positions clear:
 *
 *   (acc & (1 << iv))            -> 0
 *   ((acc >> iv) & 1)            -> 0
 *   {u,i}bitfield_extract(acc, iv, 1) -> 0
 *   (acc | (1 << iv)) != acc     -> true   (== -> false)
 *   (acc & (1 << iv)) == 0       -> true   (!= -> false)
 *   (acc & (1 << iv)) == (1 << iv) -> false (!= -> true)
 *
 * Supports top-tested and rotated bottom-tested loops, count-up (+1) and
 * countdown (-1) induction variables (16- or 32-bit), non-zero start indices
 * and disjoint non-zero initial accumulator masks, inclusive (`<=`) /
 * strict (`<`, `>`) / inequality (`!=`) loop exits in either operand order,
 * and dynamic loop bounds proven within the accumulator bit width via range
 * analysis.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"

static bool
def_outside_loop(nir_def *def, nir_loop *loop)
{
   for (nir_cf_node *node = nir_def_block(def)->cf_node.parent; node;
        node = node->parent) {
      if (node == &loop->cf_node)
         return false;
   }
   return true;
}

static bool
block_is_lone_break(nir_block *block)
{
   nir_instr *last = nir_block_last_instr(block);
   return last && last == nir_block_first_instr(block) &&
          last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}

static bool
branch_is_lone_break(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   return node->type == nir_cf_node_block &&
          block_is_lone_break(nir_cf_node_as_block(node));
}

static bool
branch_is_empty(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   return node->type == nir_cf_node_block &&
          exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
}

enum iv_continue_rel {
   IV_REL_LT, /* tested < bound */
   IV_REL_LE, /* tested <= bound */
   IV_REL_GT, /* tested > bound */
   IV_REL_GE, /* tested >= bound */
   IV_REL_NE, /* tested != bound */
};

struct unit_iv_loop {
   nir_loop *loop;
   nir_block *preheader;
   nir_block *header;
   nir_block *latch;
   nir_phi_instr *iv;
   unsigned min_iv;
   unsigned max_iv;
   bool bottom_tested;
};

static bool
match_iv_step(nir_scalar s, nir_def *iv_def, int *step_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || s.def->bit_size != iv_def->bit_size)
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_isub)
      return false;

   const uint64_t iv_mask = BITFIELD64_MASK(iv_def->bit_size);
   nir_scalar a0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar a1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));

   if (op == nir_op_iadd) {
      if (a0.def == iv_def && a0.comp == 0 && nir_scalar_is_const(a1)) {
         uint64_t c = nir_scalar_as_uint(a1) & iv_mask;
         if (c == 1) {
            *step_out = 1;
            return true;
         }
         if (c == iv_mask) {
            *step_out = -1;
            return true;
         }
      }
      if (a1.def == iv_def && a1.comp == 0 && nir_scalar_is_const(a0)) {
         uint64_t c = nir_scalar_as_uint(a0) & iv_mask;
         if (c == 1) {
            *step_out = 1;
            return true;
         }
         if (c == iv_mask) {
            *step_out = -1;
            return true;
         }
      }
   } else if (a0.def == iv_def && a0.comp == 0 && nir_scalar_is_const(a1)) {
      uint64_t c = nir_scalar_as_uint(a1) & iv_mask;
      if (c == 1) {
         *step_out = -1;
         return true;
      }
      if (c == iv_mask) {
         *step_out = 1;
         return true;
      }
   }

   return false;
}

static nir_phi_instr *
extract_iv_phi(nir_scalar tested, nir_block *header, bool bottom, int *step_out)
{
   tested = nir_scalar_chase_movs(tested);
   if (tested.comp != 0 ||
       (tested.def->bit_size != 16 && tested.def->bit_size != 32))
      return NULL;

   if (!bottom) {
      if (nir_def_instr(tested.def)->type != nir_instr_type_phi)
         return NULL;
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(tested.def));
      if (phi->instr.block != header || phi->def.num_components != 1)
         return NULL;
      return phi;
   }

   if (!nir_scalar_is_alu(tested))
      return NULL;
   const nir_op op = nir_scalar_alu_op(tested);
   if (op != nir_op_iadd && op != nir_op_isub)
      return NULL;

   for (unsigned i = 0; i < 2; ++i) {
      if (op == nir_op_isub && i == 1)
         break;
      nir_scalar cand = nir_scalar_chase_movs(nir_scalar_chase_alu_src(tested, i));
      if (cand.comp != 0 || nir_def_instr(cand.def)->type != nir_instr_type_phi)
         continue;
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(cand.def));
      if (phi->instr.block != header || phi->def.num_components != 1)
         continue;
      int step = 0;
      if (match_iv_step(tested, &phi->def, &step)) {
         *step_out = step;
         return phi;
      }
   }

   return NULL;
}

static bool
classify_continue_rel(nir_op op, bool cont_when_true, bool iv_on_lhs,
                      enum iv_continue_rel *rel_out, bool *is_unsigned_out)
{
   switch (op) {
   case nir_op_ilt:
   case nir_op_ult:
      *is_unsigned_out = (op == nir_op_ult);
      if (cont_when_true)
         *rel_out = iv_on_lhs ? IV_REL_LT : IV_REL_GT;
      else
         *rel_out = iv_on_lhs ? IV_REL_GE : IV_REL_LE;
      return true;

   case nir_op_ige:
   case nir_op_uge:
      *is_unsigned_out = (op == nir_op_uge);
      if (cont_when_true)
         *rel_out = iv_on_lhs ? IV_REL_GE : IV_REL_LE;
      else
         *rel_out = iv_on_lhs ? IV_REL_LT : IV_REL_GT;
      return true;

   case nir_op_ine:
      if (!cont_when_true)
         return false;
      *is_unsigned_out = false;
      *rel_out = IV_REL_NE;
      return true;

   case nir_op_ieq:
      if (cont_when_true)
         return false;
      *is_unsigned_out = false;
      *rel_out = IV_REL_NE;
      return true;

   default:
      return false;
   }
}

static uint32_t
get_upper_bound(nir_shader *shader, struct hash_table **range_ht, nir_scalar s)
{
   if (!*range_ht)
      *range_ht = _mesa_pointer_hash_table_create(NULL);
   return nir_unsigned_upper_bound(shader, *range_ht, s);
}

/* Compute an exact inclusive bound [min_iv, max_iv] subset of [0, 63] on all
 * body iterations of a unit-stepped (+1 or -1) loop. Every body iteration
 * visits a strictly distinct bit index in [min_iv, max_iv]. */
static bool
compute_iv_range(nir_shader *shader, struct hash_table **range_ht,
                 uint64_t start, int step, bool bottom,
                 enum iv_continue_rel rel, bool is_unsigned, nir_scalar bound,
                 unsigned *min_iv_out, unsigned *max_iv_out)
{
   if (start >= 64)
      return false;

   if (step == 1) {
      switch (rel) {
      case IV_REL_LT: {
         uint64_t ub;
         if (nir_scalar_is_const(bound)) {
            if (is_unsigned) {
               ub = nir_scalar_as_uint(bound);
            } else {
               int64_t sb = nir_scalar_as_int(bound);
               if (sb <= 0) {
                  if (!bottom)
                     return false;
                  *min_iv_out = (unsigned)start;
                  *max_iv_out = (unsigned)start;
                  return true;
               }
               ub = (uint64_t)sb;
            }
         } else {
            ub = get_upper_bound(shader, range_ht, bound);
         }
         if (ub > 64)
            return false;
         if (!bottom) {
            if (ub <= start)
               return false;
            *min_iv_out = (unsigned)start;
            *max_iv_out = (unsigned)(ub - 1);
         } else {
            *min_iv_out = (unsigned)start;
            *max_iv_out = (unsigned)(ub > start + 1 ? ub - 1 : start);
         }
         return true;
      }

      case IV_REL_LE: {
         uint64_t ub;
         if (nir_scalar_is_const(bound)) {
            if (is_unsigned) {
               ub = nir_scalar_as_uint(bound);
            } else {
               int64_t sb = nir_scalar_as_int(bound);
               if (sb < 0) {
                  if (!bottom)
                     return false;
                  *min_iv_out = (unsigned)start;
                  *max_iv_out = (unsigned)start;
                  return true;
               }
               ub = (uint64_t)sb;
            }
         } else {
            ub = get_upper_bound(shader, range_ht, bound);
         }
         if (ub >= 64)
            return false;
         if (!bottom) {
            if (ub < start)
               return false;
            *min_iv_out = (unsigned)start;
            *max_iv_out = (unsigned)ub;
         } else {
            *min_iv_out = (unsigned)start;
            *max_iv_out = (unsigned)MAX2(start, ub);
         }
         return true;
      }

      case IV_REL_NE: {
         if (nir_scalar_is_const(bound)) {
            uint64_t bval = nir_scalar_as_uint(bound);
            if (bval <= start || bval > 64)
               return false;
            *min_iv_out = (unsigned)start;
            *max_iv_out = (unsigned)(bval - 1);
            return true;
         }
         /* For top-tested `for (i = 0; i != bound; ++i)`, an unsigned upper
          * bound <= 64 guarantees either 0 trips (bound == 0) or exact trips
          * 0..bound-1 without wraparound. */
         if (!bottom && start == 0) {
            uint64_t ub = get_upper_bound(shader, range_ht, bound);
            if (ub == 0 || ub > 64)
               return false;
            *min_iv_out = 0;
            *max_iv_out = (unsigned)(ub - 1);
            return true;
         }
         return false;
      }

      default:
         return false;
      }
   }

   /* Countdown loop (step == -1). */
   if (step != -1 || !nir_scalar_is_const(bound))
      return false;

   /* Bottom-tested unsigned countdown from 0 wraps `0 - 1` to UINT_MAX. */
   if (bottom && is_unsigned && start == 0)
      return false;

   switch (rel) {
   case IV_REL_GE: {
      if (is_unsigned) {
         uint64_t lo = nir_scalar_as_uint(bound);
         if (lo == 0)
            return false; /* unsigned >= 0 never terminates */
         if (!bottom) {
            if (lo > start)
               return false;
            *min_iv_out = (unsigned)lo;
            *max_iv_out = (unsigned)start;
         } else {
            *min_iv_out = (unsigned)MIN2(start, lo);
            *max_iv_out = (unsigned)start;
         }
      } else {
         int64_t lo = nir_scalar_as_int(bound);
         if (lo < 0)
            return false;
         if (!bottom) {
            if (lo > (int64_t)start)
               return false;
            *min_iv_out = (unsigned)lo;
            *max_iv_out = (unsigned)start;
         } else {
            *min_iv_out = (unsigned)MIN2((int64_t)start, lo);
            *max_iv_out = (unsigned)start;
         }
      }
      return true;
   }

   case IV_REL_GT: {
      if (is_unsigned) {
         uint64_t lo = nir_scalar_as_uint(bound);
         if (!bottom) {
            if (lo >= start)
               return false;
            *min_iv_out = (unsigned)(lo + 1);
            *max_iv_out = (unsigned)start;
         } else {
            *min_iv_out = (unsigned)(lo >= start - 1 ? start : lo + 1);
            *max_iv_out = (unsigned)start;
         }
      } else {
         int64_t lo = nir_scalar_as_int(bound);
         if (lo < -1)
            return false;
         if (!bottom) {
            if (lo >= (int64_t)start)
               return false;
            *min_iv_out = (unsigned)(lo + 1);
            *max_iv_out = (unsigned)start;
         } else {
            *min_iv_out = (unsigned)(lo >= (int64_t)start - 1 ? start : lo + 1);
            *max_iv_out = (unsigned)start;
         }
      }
      return true;
   }

   case IV_REL_NE: {
      int64_t end = nir_scalar_as_int(bound);
      if (end < -1 || end >= (int64_t)start)
         return false;
      *min_iv_out = (unsigned)(end + 1);
      *max_iv_out = (unsigned)start;
      return true;
   }

   default:
      return false;
   }
}

static bool
acc_only_modifies_iv_bit(nir_def *def, nir_phi_instr *acc, nir_def *iv_def,
                         nir_loop *loop, unsigned depth,
                         nir_def **verified, unsigned *nverified);

static bool
header_has_monotonic_acc_candidate(nir_block *header, nir_block *preheader,
                                   nir_block *latch, nir_loop *loop,
                                   nir_phi_instr *iv)
{
   nir_foreach_phi(phi, header) {
      const unsigned acc_bits = phi->def.bit_size;
      if (phi == iv || phi->def.num_components != 1 ||
          (acc_bits != 16 && acc_bits != 32 && acc_bits != 64))
         continue;

      nir_phi_src *init_s = nir_phi_get_src_from_block(phi, preheader);
      nir_phi_src *back_s = nir_phi_get_src_from_block(phi, latch);
      if (!init_s || !back_s)
         continue;

      nir_scalar is = nir_scalar_resolved(init_s->src.ssa, 0);
      if (!nir_scalar_is_const(is))
         continue;

      nir_def *verified[32];
      unsigned nverified = 0;
      if (acc_only_modifies_iv_bit(back_s->src.ssa, phi, &iv->def, loop, 16,
                                   verified, &nverified))
         return true;
   }
   return false;
}

/* Match a single-back-edge loop with a top or rotated bottom exit and a 16- or
 * 32-bit unit-stepped (+1 or -1) header phi `iv` whose body iterations visit
 * strictly distinct bit indices within [min_iv, max_iv] subset of [0, 63]. */
static bool
match_unit_iv_loop(nir_shader *shader, nir_function_impl *impl,
                   struct hash_table **range_ht, nir_loop *loop,
                   struct unit_iv_loop *out)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_ends_in_jump(preheader) ||
       nir_block_ends_in_jump(header) ||
       nir_block_ends_in_jump(latch) ||
       nir_block_num_preds(header) != 2)
      return false;

   nir_cf_node *top_node = nir_cf_node_next(&header->cf_node);
   nir_cf_node *bot_node = nir_cf_node_prev(&latch->cf_node);

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool bottom = (pass == 1);
      nir_cf_node *node = bottom ? bot_node : top_node;
      if (!node || node->type != nir_cf_node_if)
         continue;
      if (bottom && !exec_list_is_empty(&latch->instr_list))
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      const bool break_in_then =
         branch_is_lone_break(&nif->then_list) && branch_is_empty(&nif->else_list);
      const bool break_in_else =
         branch_is_lone_break(&nif->else_list) && branch_is_empty(&nif->then_list);
      if (!break_in_then && !break_in_else)
         continue;

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      bool break_when_true = break_in_then;
      while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
         cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
         break_when_true = !break_when_true;
      }
      if (!nir_scalar_is_alu(cond))
         continue;

      const nir_op op = nir_scalar_alu_op(cond);
      if (op != nir_op_ilt && op != nir_op_ige &&
          op != nir_op_ult && op != nir_op_uge &&
          op != nir_op_ieq && op != nir_op_ine)
         continue;

      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (lhs.def->bit_size != rhs.def->bit_size ||
          (lhs.def->bit_size != 16 && lhs.def->bit_size != 32))
         continue;

      for (unsigned side = 0; side < 2; ++side) {
         const bool iv_on_lhs = (side == 0);
         nir_scalar tested = iv_on_lhs ? lhs : rhs;
         nir_scalar bound = iv_on_lhs ? rhs : lhs;

         int tested_step = 0;
         nir_phi_instr *iv = extract_iv_phi(tested, header, bottom, &tested_step);
         if (!iv)
            continue;

         if (!nir_scalar_is_const(bound) && !def_outside_loop(bound.def, loop))
            continue;

         nir_phi_src *init_src = nir_phi_get_src_from_block(iv, preheader);
         nir_phi_src *back_src = nir_phi_get_src_from_block(iv, latch);
         if (!init_src || !back_src)
            continue;

         nir_scalar init_s = nir_scalar_resolved(init_src->src.ssa, 0);
         if (!nir_scalar_is_const(init_s))
            continue;

         int step = 0;
         nir_scalar back_s = nir_scalar_resolved(back_src->src.ssa, 0);
         if (!match_iv_step(back_s, &iv->def, &step))
            continue;
         if (bottom && step != tested_step)
            continue;

         enum iv_continue_rel rel;
         bool is_unsigned = false;
         if (!classify_continue_rel(op, !break_when_true, iv_on_lhs, &rel,
                                    &is_unsigned))
            continue;

         if (!header_has_monotonic_acc_candidate(header, preheader, latch,
                                                 loop, iv))
            continue;

         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance);
         if (nir_block_is_unreachable(preheader) ||
             nir_block_is_unreachable(header) ||
             nir_block_is_unreachable(latch))
            return false;

         const uint64_t start = nir_scalar_as_uint(init_s);
         unsigned min_iv = 0, max_iv = 0;
         if (!compute_iv_range(shader, range_ht, start, step, bottom, rel,
                               is_unsigned, bound, &min_iv, &max_iv))
            continue;

         *out = (struct unit_iv_loop){
            .loop = loop,
            .preheader = preheader,
            .header = header,
            .latch = latch,
            .iv = iv,
            .min_iv = min_iv,
            .max_iv = max_iv,
            .bottom_tested = bottom,
         };
         return true;
      }
   }

   return false;
}

static uint64_t
iv_range_bitmask(unsigned min_iv, unsigned max_iv)
{
   assert(min_iv <= max_iv && max_iv < 64);
   const unsigned count = max_iv - min_iv + 1;
   if (count == 64)
      return UINT64_MAX;
   return ((UINT64_C(1) << count) - 1) << min_iv;
}

static bool
is_iv_shift_amount(nir_scalar s, nir_def *iv_def, unsigned acc_bits)
{
   const uint64_t need_mask = acc_bits - 1;
   for (unsigned depth = 0; depth < 4; ++depth) {
      s = nir_scalar_chase_movs(s);
      if (s.def == iv_def && s.comp == 0)
         return true;
      if (!nir_scalar_is_alu(s))
         return false;

      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iand) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         if (nir_scalar_is_const(b) &&
             (nir_scalar_as_uint(b) & need_mask) == need_mask) {
            s = a;
            continue;
         }
         if (nir_scalar_is_const(a) &&
             (nir_scalar_as_uint(a) & need_mask) == need_mask) {
            s = b;
            continue;
         }
         return false;
      }

      if ((op == nir_op_u2u32 || op == nir_op_i2i32) &&
          iv_def->bit_size < 32) {
         s = nir_scalar_chase_alu_src(s, 0);
         continue;
      }

      return false;
   }

   return false;
}

static bool
is_iv_bitmask(nir_scalar s, nir_def *iv_def, unsigned acc_bits)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != acc_bits || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_ishl)
      return false;
   nir_scalar base = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar sh = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   return nir_scalar_is_const(base) && nir_scalar_as_uint(base) == 1 &&
          is_iv_shift_amount(sh, iv_def, acc_bits);
}

static bool
block_is_loop_header(nir_block *block)
{
   return block->cf_node.parent &&
          block->cf_node.parent->type == nir_cf_node_loop &&
          block == nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent));
}

/* Prove that `def` equals `acc` on every bit position other than `iv`. */
static bool
acc_only_modifies_iv_bit(nir_def *def, nir_phi_instr *acc, nir_def *iv_def,
                         nir_loop *loop, unsigned depth,
                         nir_def **verified, unsigned *nverified)
{
   if (def == &acc->def)
      return true;
   if (!depth || def->num_components != 1 ||
       def->bit_size != acc->def.bit_size || def_outside_loop(def, loop))
      return false;

   for (unsigned i = 0; i < *nverified; ++i) {
      if (verified[i] == def)
         return true;
   }

   bool ok = false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      /* Reject any loop-header phi (outer or nested) so recursion stays DAG-only. */
      if (block_is_loop_header(phi->instr.block))
         return false;
      ok = true;
      nir_foreach_phi_src(ps, phi) {
         if (!acc_only_modifies_iv_bit(ps->src.ssa, acc, iv_def, loop,
                                       depth - 1, verified, nverified)) {
            ok = false;
            break;
         }
      }
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned acc_bits = acc->def.bit_size;
      switch (alu->op) {
      case nir_op_mov:
         ok = acc_only_modifies_iv_bit(alu->src[0].src.ssa, acc, iv_def, loop,
                                       depth - 1, verified, nverified);
         break;
      case nir_op_bcsel:
         ok = acc_only_modifies_iv_bit(alu->src[1].src.ssa, acc, iv_def, loop,
                                       depth - 1, verified, nverified) &&
              acc_only_modifies_iv_bit(alu->src[2].src.ssa, acc, iv_def, loop,
                                       depth - 1, verified, nverified);
         break;
      case nir_op_ior:
      case nir_op_ixor: {
         nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[0]);
         if (is_iv_bitmask(s1, iv_def, acc_bits) &&
             acc_only_modifies_iv_bit(s0.def, acc, iv_def, loop, depth - 1,
                                      verified, nverified))
            ok = true;
         else if (is_iv_bitmask(s0, iv_def, acc_bits) &&
                  acc_only_modifies_iv_bit(s1.def, acc, iv_def, loop, depth - 1,
                                           verified, nverified))
            ok = true;
         break;
      }
      case nir_op_iadd: {
         /* Adding `(1 << iv)` directly to `acc` cannot carry because bit `iv`
          * is inductively proven 0 in `acc` at iteration entry. Do not recurse
          * on `s0`/`s1` because adding `(1 << iv)` twice in one iteration
          * would carry into bit `iv + 1`. */
         nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[0]);
         ok = (s0.def == &acc->def && s0.comp == 0 &&
               is_iv_bitmask(s1, iv_def, acc_bits)) ||
              (s1.def == &acc->def && s1.comp == 0 &&
               is_iv_bitmask(s0, iv_def, acc_bits));
         break;
      }
      default:
         break;
      }
   }

   if (ok && *nverified < 32)
      verified[(*nverified)++] = def;
   return ok;
}

/* Match `ior`/`ixor`/`iadd` of `acc` with `1 << iv` (either operand order). */
static bool
is_acc_set_iv_bit(nir_scalar s, nir_def *acc_def, nir_def *iv_def)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != acc_def->bit_size || !nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_ior && op != nir_op_ixor && op != nir_op_iadd)
      return false;
   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   return (a.def == acc_def && a.comp == 0 &&
           is_iv_bitmask(b, iv_def, acc_def->bit_size)) ||
          (b.def == acc_def && b.comp == 0 &&
           is_iv_bitmask(a, iv_def, acc_def->bit_size));
}

static bool
is_acc_shr_iv(nir_scalar s, nir_def *acc_def, nir_def *iv_def)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;

   /* Unsigned narrowing preserves bit 0 (e.g. `uint(acc64 >> iv) & 1u`). */
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_u2u32 || op == nir_op_u2u16 || op == nir_op_u2u8) {
      s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!nir_scalar_is_alu(s))
         return false;
      op = nir_scalar_alu_op(s);
   }

   if (op != nir_op_ushr && op != nir_op_ishr)
      return false;

   nir_scalar v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar amt = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   return v.def == acc_def && v.comp == 0 &&
          is_iv_shift_amount(amt, iv_def, acc_def->bit_size);
}

/* Match `iand(acc, 1 << iv)`, `iand(acc >> iv, 1)`, or
 * `{u,i}bitfield_extract(acc, iv, 1)`. */
static bool
is_acc_test_iv_bit(nir_scalar s, nir_def *acc_def, nir_def *iv_def)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ubitfield_extract || op == nir_op_ibitfield_extract) {
      nir_scalar v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar off = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar bits = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      return v.def == acc_def && v.comp == 0 &&
             nir_scalar_is_const(bits) && nir_scalar_as_uint(bits) == 1 &&
             is_iv_shift_amount(off, iv_def, acc_def->bit_size);
   }

   if (op != nir_op_iand)
      return false;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));

   if (s.def->bit_size == acc_def->bit_size &&
       ((a.def == acc_def && a.comp == 0 &&
         is_iv_bitmask(b, iv_def, acc_def->bit_size)) ||
        (b.def == acc_def && b.comp == 0 &&
         is_iv_bitmask(a, iv_def, acc_def->bit_size))))
      return true;

   if ((nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1 &&
        is_acc_shr_iv(a, acc_def, iv_def)) ||
       (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1 &&
        is_acc_shr_iv(b, acc_def, iv_def)))
      return true;

   return false;
}

static bool
process_loop(nir_shader *shader, nir_function_impl *impl, nir_loop *loop,
             struct hash_table **range_ht)
{
   struct unit_iv_loop ul;
   if (!match_unit_iv_loop(shader, impl, range_ht, loop, &ul))
      return false;

   const uint64_t loop_mask = iv_range_bitmask(ul.min_iv, ul.max_iv);

   /* Collect qualifying monotonic bitmask accumulator phis whose bit
    * width covers `ul.max_iv` and whose initial value has all bits in
    * [ul.min_iv, ul.max_iv] cleared. */
   nir_phi_instr *accs[16];
   unsigned naccs = 0;
   nir_foreach_phi(phi, ul.header) {
      const unsigned acc_bits = phi->def.bit_size;
      if (phi == ul.iv || phi->def.num_components != 1 ||
          (acc_bits != 16 && acc_bits != 32 && acc_bits != 64) ||
          ul.max_iv >= acc_bits || naccs >= ARRAY_SIZE(accs))
         continue;

      nir_phi_src *init_s = nir_phi_get_src_from_block(phi, ul.preheader);
      nir_phi_src *back_s = nir_phi_get_src_from_block(phi, ul.latch);
      if (!init_s || !back_s)
         continue;

      nir_scalar is = nir_scalar_resolved(init_s->src.ssa, 0);
      if (!nir_scalar_is_const(is))
         continue;

      const uint64_t init_mask =
         nir_scalar_as_uint(is) & BITFIELD64_MASK(acc_bits);
      if ((init_mask & loop_mask) != 0)
         continue;

      nir_def *verified[32];
      unsigned nverified = 0;
      if (acc_only_modifies_iv_bit(back_s->src.ssa, phi, &ul.iv->def, ul.loop,
                                   16, verified, &nverified))
         accs[naccs++] = phi;
   }
   if (!naccs)
      return false;

   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_in_cf_node(block, &ul.loop->cf_node) {
      /* For top-tested loops, skip the header before the top exit break:
       * on the exiting iteration `iv` can lie outside [min_iv, max_iv]
       * and wrap mod `acc_bits` back to an already-set bit. Bottom-tested
       * loops test `iv_next` at the latch, so every header execution has
       * `iv` strictly in [min_iv, max_iv]. */
      if (!ul.bottom_tested && block == ul.header)
         continue;

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1)
            continue;

         bool replaced = false;
         for (unsigned i = 0; i < naccs; ++i) {
            if (is_acc_test_iv_bit(nir_get_scalar(&alu->def, 0), &accs[i]->def,
                                   &ul.iv->def)) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&alu->def,
                               nir_imm_intN_t(&b, 0, alu->def.bit_size));
               progress = true;
               replaced = true;
               break;
            }
         }
         if (replaced)
            continue;

         if ((alu->op != nir_op_ine && alu->op != nir_op_ieq) ||
             alu->def.bit_size != 1)
            continue;

         nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[0]);
         for (unsigned i = 0; i < naccs; ++i) {
            nir_def *ad = &accs[i]->def;
            bool folded = false;
            bool val = false;

            /* (acc |/^/+ (1 << iv)) != acc -> true; == -> false */
            if ((is_acc_set_iv_bit(s0, ad, &ul.iv->def) &&
                 s1.def == ad && s1.comp == 0) ||
                (is_acc_set_iv_bit(s1, ad, &ul.iv->def) &&
                 s0.def == ad && s0.comp == 0)) {
               folded = true;
               val = (alu->op == nir_op_ine);
            } else if (is_acc_test_iv_bit(s0, ad, &ul.iv->def) &&
                       nir_scalar_is_const(s1)) {
               const bool is_zero = nir_scalar_as_uint(s1) == 0;
               folded = true;
               val = (alu->op == nir_op_ieq) ? is_zero : !is_zero;
            } else if (is_acc_test_iv_bit(s1, ad, &ul.iv->def) &&
                       nir_scalar_is_const(s0)) {
               const bool is_zero = nir_scalar_as_uint(s0) == 0;
               folded = true;
               val = (alu->op == nir_op_ieq) ? is_zero : !is_zero;
            } else if (((is_acc_test_iv_bit(s0, ad, &ul.iv->def) ||
                         (nir_scalar_is_const(s0) &&
                          nir_scalar_as_uint(s0) == 0)) &&
                        is_iv_bitmask(s1, &ul.iv->def, ad->bit_size)) ||
                       ((is_acc_test_iv_bit(s1, ad, &ul.iv->def) ||
                         (nir_scalar_is_const(s1) &&
                          nir_scalar_as_uint(s1) == 0)) &&
                        is_iv_bitmask(s0, &ul.iv->def, ad->bit_size))) {
               /* (acc & (1 << iv)) == (1 << iv) -> false; != -> true */
               folded = true;
               val = (alu->op == nir_op_ine);
            }

            if (folded) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&alu->def, nir_imm_bool(&b, val));
               progress = true;
               break;
            }
         }
      }
   }

   return progress;
}

static bool
process_cf_list(nir_shader *shader, nir_function_impl *impl,
                struct exec_list *list, struct hash_table **range_ht)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(shader, impl, &nif->then_list, range_ht);
         progress |= process_cf_list(shader, impl, &nif->else_list, range_ht);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= process_cf_list(shader, impl, &loop->body, range_ht);
         progress |= process_loop(shader, impl, loop, range_ht);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

bool
agx_nir_opt_monotonic_bit_insert(nir_shader *shader)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      struct hash_table *range_ht = NULL;
      bool progress = process_cf_list(shader, impl, &impl->body, &range_ht);

      if (range_ht)
         _mesa_hash_table_destroy(range_ht, NULL);
      if (progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any = true;
      } else {
         nir_no_progress(impl);
      }
   }

   if (any) {
      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_dead_cf);
      NIR_PASS(_, shader, nir_opt_copy_prop);
      NIR_PASS(_, shader, nir_opt_dce);
   }
   return any;
}
