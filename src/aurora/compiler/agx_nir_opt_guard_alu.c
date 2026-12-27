/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

/* Walk backwards from one select input. Only move a producer once all
 * consumers are in the arm. Shared expressions stay in the original block,
 * as do all loads, subgroup operations and other non-ALU instructions.
 */
static bool
private_to_arm(nir_def *def, nir_instr **arm, unsigned count)
{
   if (nir_def_is_unused(def))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      unsigned i = 0;
      while (i < count && arm[i] != nir_src_use_instr(use))
         ++i;
      if (i == count)
         return false;
   }
   return true;
}

static bool
op_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fsin_agx:
   case nir_op_fsinc_agx3:
   case nir_op_fpow:
      return true;
   default:
      return false;
   }
}

static bool
block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

struct guard_arm_info {
   nir_instr *instrs[48];
   unsigned count;
   unsigned single_cost;   /* ffma/fmul/fadd count for 1-arm heuristic */
   unsigned two_arm_cost;  /* non-trivial ALU count for 2-arm heuristic */
   bool has_rcp;           /* frcp/frsq for 1-arm heuristic */
   bool has_sfu;           /* any SFU for 2-arm heuristic */
};

static void
account_arm_alu(struct guard_arm_info *info, const nir_alu_instr *alu,
                bool include_in_single)
{
   if (include_in_single) {
      info->has_rcp |= alu->op == nir_op_frcp || alu->op == nir_op_frsq;
      info->single_cost += alu->op == nir_op_ffma || alu->op == nir_op_fmul ||
                           alu->op == nir_op_fadd;
   }
   info->has_sfu |= op_is_sfu(alu->op);
   if (alu->op != nir_op_mov && alu->op != nir_op_fneg)
      info->two_arm_cost++;
}

static bool
collect_arm(nir_alu_instr *sel, unsigned side, struct guard_arm_info *info)
{
   memset(info, 0, sizeof(*info));

   nir_def *value = sel->src[side].src.ssa;
   nir_instr *root = nir_def_instr(value);
   if (value->num_components != 1 || value->bit_size != 32 ||
       !value->divergent || root->block != sel->instr.block ||
       root->type != nir_instr_type_alu || !list_is_singular(&value->uses))
      return false;

   info->instrs[info->count++] = root;
   account_arm_alu(info, nir_instr_as_alu(root), false);

   unsigned budget = 96;
   for (nir_instr *i = nir_instr_prev(root);
        i && budget && info->count < ARRAY_SIZE(info->instrs);
        i = nir_instr_prev(i), --budget) {
      if (i->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          !private_to_arm(&alu->def, info->instrs, info->count))
         continue;

      info->instrs[info->count++] = i;
      account_arm_alu(info, alu, true);
   }

   return true;
}

static bool
guard_arm(nir_builder *b, nir_alu_instr *sel, unsigned side)
{
   struct guard_arm_info arm;
   if (!collect_arm(sel, side, &arm))
      return false;

   /* Only pay for control flow around a substantial dependent FP chain. */
   if (!arm.has_rcp || arm.single_cost < 16)
      return false;

   b->cursor = nir_before_instr(&sel->instr);
   nir_if *nif = nir_push_if(b, sel->src[0].src.ssa);
   nir_block *dest = side == 1 ? nir_if_first_then_block(nif)
                               : nir_if_first_else_block(nif);
   while (arm.count)
      nir_instr_move(nir_after_block(dest), arm.instrs[--arm.count]);
   nir_pop_if(b, nif);

   nir_def *result = nir_if_phi(b, sel->src[1].src.ssa, sel->src[2].src.ssa);
   nir_def_rewrite_uses(&sel->def, result);
   nir_instr_remove(&sel->instr);
   return true;
}

/* Guard a uniform-condition bcsel where BOTH arms own private ALU chains
 * (e.g., light falloff selecting between inverse-square with frcp and linear
 * with fsqrt). Because the condition is uniform, all lanes take the same arm
 * via jmp_exec_none with zero divergence, skipping the untaken arm's SFU and
 * ALU work on every iteration. */
static bool
guard_two_arms(nir_builder *b, nir_alu_instr *sel)
{
   if (sel->src[1].src.ssa == sel->src[2].src.ssa)
      return false;

   struct guard_arm_info arm_t, arm_f;
   if (!collect_arm(sel, 1, &arm_t) || !collect_arm(sel, 2, &arm_f))
      return false;

   if (arm_t.count < 2 || arm_f.count < 2)
      return false;

   bool both_sfu = arm_t.has_sfu && arm_f.has_sfu;
   /* When only one arm contains an SFU, require the non-SFU arm to also be
    * substantial enough (>= 5 ALU ops) to justify a non-empty else block;
    * otherwise let single-arm guard_arm() guard the expensive arm while
    * leaving the cheap arm empty for agx_opt_empty_else(). */
   bool one_sfu_loop =
      block_in_loop(sel->instr.block) && (arm_t.has_sfu || arm_f.has_sfu) &&
      arm_t.two_arm_cost >= 5 && arm_f.two_arm_cost >= 5 &&
      (arm_t.two_arm_cost + arm_f.two_arm_cost >= 12);
   if (!both_sfu && !one_sfu_loop)
      return false;

   b->cursor = nir_before_instr(&sel->instr);
   nir_if *nif = nir_push_if(b, sel->src[0].src.ssa);
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);

   while (arm_t.count)
      nir_instr_move(nir_after_block(then_blk), arm_t.instrs[--arm_t.count]);
   while (arm_f.count)
      nir_instr_move(nir_after_block(else_blk), arm_f.instrs[--arm_f.count]);

   nir_pop_if(b, nif);

   nir_def *result = nir_if_phi(b, sel->src[1].src.ssa, sel->src[2].src.ssa);
   nir_def_rewrite_uses(&sel->def, result);
   nir_instr_remove(&sel->instr);
   return true;
}

static bool
scalar_is_proven_nonneg_fp(nir_scalar s, unsigned depth)
{
   if (depth == 0 || !s.def ||
       (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      return isfinite(v) && v >= 0.0;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fsat:
      return true;
   case nir_op_fmul: {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      return nir_scalar_equal(a, b) ||
             (scalar_is_proven_nonneg_fp(a, depth - 1) &&
              scalar_is_proven_nonneg_fp(b, depth - 1));
   }
   case nir_op_fadd: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_proven_nonneg_fp(a, depth - 1) &&
             scalar_is_proven_nonneg_fp(b, depth - 1);
   }
   case nir_op_ffma: {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      bool prod_nonneg = nir_scalar_equal(a, b) ||
                         (scalar_is_proven_nonneg_fp(a, depth - 1) &&
                          scalar_is_proven_nonneg_fp(b, depth - 1));
      return prod_nonneg && scalar_is_proven_nonneg_fp(c, depth - 1);
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_proven_nonneg_fp(a, depth - 1) ||
             scalar_is_proven_nonneg_fp(b, depth - 1);
   }
   case nir_op_bcsel: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_proven_nonneg_fp(a, depth - 1) &&
             scalar_is_proven_nonneg_fp(b, depth - 1);
   }
   default:
      return false;
   }
}

static bool
cond_proves_fp_guard(nir_scalar cond, nir_scalar s, bool want_true,
                     bool allow_nonzero_only, unsigned depth)
{
   if (depth == 0 || !cond.def)
      return false;

   cond = nir_scalar_chase_movs(cond);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_alu_instr *calu = nir_def_as_alu(cond.def);
   switch (calu->op) {
   case nir_op_inot:
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s,
                                  !want_true, allow_nonzero_only, depth - 1);
   case nir_op_iand:
      if (!want_true)
         return false;
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s, true,
                                  allow_nonzero_only, depth - 1) ||
             cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 1), s, true,
                                  allow_nonzero_only, depth - 1);
   case nir_op_ior:
      if (want_true)
         return false;
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s, false,
                                  allow_nonzero_only, depth - 1) ||
             cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 1), s, false,
                                  allow_nonzero_only, depth - 1);
   case nir_op_flt: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (want_true) {
         /* C < s with C >= 0 implies s > 0 (and non-NaN). */
         if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs)) {
            double cv = nir_scalar_as_float(lhs);
            return isfinite(cv) && cv >= 0.0;
         }
      } else if (allow_nonzero_only) {
         /* !(s < C) with C > 0 implies s >= C > 0 or NaN (safe directly on x,
          * but must not propagate through fmaxNum(a, 0.0)). */
         if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs)) {
            double cv = nir_scalar_as_float(rhs);
            return isfinite(cv) && cv > 0.0;
         }
      }
      return false;
   }
   case nir_op_fge: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (want_true) {
         /* s >= C with C > 0 implies s > 0 (and non-NaN). */
         if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs)) {
            double cv = nir_scalar_as_float(rhs);
            return isfinite(cv) && cv > 0.0;
         }
      } else if (allow_nonzero_only) {
         /* !(C >= s) with C >= 0 implies s > C >= 0 or NaN (safe directly on x,
          * but must not propagate through fmaxNum(a, 0.0)). */
         if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs)) {
            double cv = nir_scalar_as_float(lhs);
            return isfinite(cv) && cv >= 0.0;
         }
      }
      return false;
   }
   case nir_op_feq:
   case nir_op_fneu: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      nir_scalar c = {0};
      if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs))
         c = rhs;
      else if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs))
         c = lhs;
      else
         return false;

      double cv = nir_scalar_as_float(c);
      if (!isfinite(cv))
         return false;

      const bool is_eq = (calu->op == nir_op_feq) ? want_true : !want_true;
      if (is_eq)
         return cv > 0.0 || (allow_nonzero_only && cv != 0.0);
      return allow_nonzero_only && cv == 0.0;
   }
   default:
      return false;
   }
}

static bool
enclosing_if_proves_guard(nir_scalar s, const nir_block *use_block,
                          bool allow_nonzero_only)
{
   const nir_cf_node *child = &use_block->cf_node;
   for (const nir_cf_node *p = child->parent; p; child = p, p = p->parent) {
      if (p->type != nir_cf_node_if)
         continue;
      const nir_if *nif = nir_cf_node_as_if(p);
      bool in_then = false;
      bool in_else = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }
      if (!in_then) {
         foreach_list_typed(nir_cf_node, n, node, &nif->else_list) {
            if (n == child) {
               in_else = true;
               break;
            }
         }
      }
      if (!in_then && !in_else)
         continue;

      nir_scalar cond = nir_get_scalar(nif->condition.ssa, 0);
      if (cond_proves_fp_guard(cond, s, in_then, allow_nonzero_only, 4))
         return true;
   }
   return false;
}

/* Whether an fp16/fp32 scalar `s` is statically proven strictly positive
 * (> 0.0, non-NaN) at `use_block`. */
static bool
scalar_is_proven_positive_at(nir_scalar s, const nir_block *use_block,
                             unsigned depth)
{
   if (depth == 0 || !s.def ||
       (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      return isfinite(v) && v > 0.0;
   }

   if (nir_scalar_is_alu(s)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      switch (alu->op) {
      case nir_op_fmax:
      case nir_op_fmax_agx: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (scalar_is_proven_positive_at(a, use_block, depth - 1) ||
             scalar_is_proven_positive_at(b, use_block, depth - 1))
            return true;
         break;
      }
      case nir_op_fadd: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if ((scalar_is_proven_positive_at(a, use_block, depth - 1) &&
              scalar_is_proven_nonneg_fp(b, depth - 1)) ||
             (scalar_is_proven_positive_at(b, use_block, depth - 1) &&
              scalar_is_proven_nonneg_fp(a, depth - 1)))
            return true;
         break;
      }
      case nir_op_ffma: {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         nir_scalar c = nir_scalar_chase_alu_src(s, 2);
         bool prod_nonneg = nir_scalar_equal(a, b) ||
                            (scalar_is_proven_nonneg_fp(a, depth - 1) &&
                             scalar_is_proven_nonneg_fp(b, depth - 1));
         if (prod_nonneg &&
             scalar_is_proven_positive_at(c, use_block, depth - 1))
            return true;
         break;
      }
      case nir_op_bcsel: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 1);
         nir_scalar b = nir_scalar_chase_alu_src(s, 2);
         if (scalar_is_proven_positive_at(a, use_block, depth - 1) &&
             scalar_is_proven_positive_at(b, use_block, depth - 1))
            return true;
         break;
      }
      default:
         break;
      }
   }

   return enclosing_if_proves_guard(s, use_block, false);
}

/* Whether an fp16/fp32 scalar `s` is statically proven non-zero at `use_block`,
 * so `x * frsq(x)` cannot hit `0.0 * Inf = NaN` (for x < 0 or NaN, both
 * fsqrt(x) and x * frsq(x) evaluate to NaN). */
static bool
scalar_is_proven_nonzero_at(nir_scalar s, const nir_block *use_block)
{
   if (scalar_is_proven_positive_at(s, use_block, 8))
      return true;
   s = nir_scalar_chase_movs(s);
   if (!s.def || (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   return enclosing_if_proves_guard(s, use_block, true);
}

static bool
instr_is_terminate(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_terminate || op == nir_intrinsic_terminate_if ||
          op == nir_intrinsic_demote || op == nir_intrinsic_demote_if;
}

struct rsq_entry {
   nir_alu_instr *alu;
   nir_scalar src;
   bool seen;
};

/* Eliminate redundant fsqrt(x) when frsq(x) already computes 1/sqrt(x) on the
 * same fast-math 32-bit float operand (either dominating fsqrt(x), or in the
 * same basic block with no intervening terminate/demote):
 *
 *   fsqrt(x)  ->  x * frsq(x)                      (when x > 0 is proven)
 *   fsqrt(x)  ->  (x == 0.0) ? 0.0 : x * frsq(x)   (safe for x == 0.0 / NaN / <0)
 *
 * Strictly requires nir_fp_fast_math on both fsqrt and frsq so exact /
 * preserve_inf / preserve_nan / preserve_signed_zero IEEE-754 tests are never
 * altered.
 */
static bool
dedup_sqrt_rsq_impl(nir_function_impl *impl)
{
   if (impl->function->is_preamble)
      return false;

   bool has_rsq = false;
   bool has_fsqrt = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 ||
             (alu->def.bit_size != 16 && alu->def.bit_size != 32) ||
             alu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         if (alu->op == nir_op_frsq)
            has_rsq = true;
         else if (alu->op == nir_op_fsqrt)
            has_fsqrt = true;
         if (has_rsq && has_fsqrt)
            break;
      }
      if (has_rsq && has_fsqrt)
         break;
   }

   if (!has_rsq || !has_fsqrt)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_block_index);

   struct util_dynarray rsqs = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_frsq || alu->def.num_components != 1 ||
             (alu->def.bit_size != 16 && alu->def.bit_size != 32) ||
             alu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         struct rsq_entry e = {
            .alu = alu,
            .src = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0])),
            .seen = false,
         };
         util_dynarray_append(&rsqs, e);
      }
   }

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_frsq) {
            util_dynarray_foreach(&rsqs, struct rsq_entry, e) {
               if (e->alu == alu) {
                  e->seen = true;
                  break;
               }
            }
            continue;
         }

         nir_alu_instr *sq = alu;
         if (sq->op != nir_op_fsqrt || sq->def.num_components != 1 ||
             (sq->def.bit_size != 16 && sq->def.bit_size != 32) ||
             sq->fp_math_ctrl != nir_fp_fast_math)
            continue;

         nir_scalar x = nir_scalar_chase_movs(
            nir_get_scalar(sq->src[0].src.ssa, sq->src[0].swizzle[0]));

         struct rsq_entry *match = NULL;
         bool needs_move = false;
         util_dynarray_foreach(&rsqs, struct rsq_entry, e) {
            if (e->alu->def.bit_size != sq->def.bit_size ||
                !nir_scalar_equal(e->src, x))
               continue;
            if (e->alu->instr.block == block) {
               if (e->seen) {
                  match = e;
                  needs_move = false;
                  break;
               }
               /* Same block, frsq appears after fsqrt: safe to move frsq
                * before fsqrt if no terminate/demote intervenes. */
               bool blocked = false;
               for (nir_instr *cur = nir_instr_next(instr);
                    cur && cur != &e->alu->instr; cur = nir_instr_next(cur)) {
                  if (instr_is_terminate(cur)) {
                     blocked = true;
                     break;
                  }
               }
               if (!blocked && !match) {
                  match = e;
                  needs_move = true;
               }
            } else if (nir_block_dominates(e->alu->instr.block, block)) {
               match = e;
               needs_move = false;
               break;
            }
         }

         if (!match)
            continue;

         if (needs_move) {
            /* Point moved frsq at fsqrt's already-available source so any
             * intermediate mov between fsqrt and frsq cannot break dominance. */
            if (match->alu->src[0].src.ssa != sq->src[0].src.ssa ||
                match->alu->src[0].swizzle[0] != sq->src[0].swizzle[0]) {
               nir_src_rewrite(&match->alu->src[0].src, sq->src[0].src.ssa);
               match->alu->src[0].swizzle[0] = sq->src[0].swizzle[0];
            }
            nir_instr_move(nir_before_instr(&sq->instr), &match->alu->instr);
            match->seen = true;
         }

         uint32_t saved_fp = b.fp_math_ctrl;
         b.fp_math_ctrl = nir_fp_fast_math;
         b.cursor = nir_before_instr(&sq->instr);

         nir_def *x_def = nir_mov_scalar(
            &b, nir_get_scalar(sq->src[0].src.ssa, sq->src[0].swizzle[0]));
         nir_def *prod = nir_fmul(&b, x_def, &match->alu->def);
         nir_def *rep;
         if (scalar_is_proven_nonzero_at(x, block)) {
            rep = prod;
         } else {
            nir_def *zero = nir_imm_floatN_t(&b, 0.0, sq->def.bit_size);
            nir_def *is_zero = nir_feq(&b, x_def, zero);
            rep = nir_bcsel(&b, is_zero, zero, prod);
         }
         b.fp_math_ctrl = saved_fp;

         nir_def_rewrite_uses(&sq->def, rep);
         nir_instr_remove(&sq->instr);
         progress = true;
      }
   }

   util_dynarray_fini(&rsqs);
   return progress;
}

bool
agx_nir_opt_dedup_sqrt_rsq(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (dedup_sqrt_rsq_impl(impl)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}

static bool
arm_root_syntactic_cand(const nir_alu_instr *sel, unsigned side)
{
   nir_def *value = sel->src[side].src.ssa;
   nir_instr *root = nir_def_instr(value);
   return value->num_components == 1 && value->bit_size == 32 &&
          root->block == sel->instr.block &&
          root->type == nir_instr_type_alu && list_is_singular(&value->uses);
}

static bool
bcsel_is_guard_cand(const nir_alu_instr *sel)
{
   return sel->op == nir_op_bcsel && sel->def.num_components == 1 &&
          sel->def.bit_size == 32 &&
          sel->src[0].src.ssa->num_components == 1 &&
          sel->src[1].src.ssa->num_components == 1 &&
          sel->src[2].src.ssa->num_components == 1 &&
          (arm_root_syntactic_cand(sel, 1) || arm_root_syntactic_cand(sel, 2));
}

static bool
impl_has_guard_bcsel_cand(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             bcsel_is_guard_cand(nir_instr_as_alu(instr)))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_guard_alu(nir_shader *shader)
{
   nir_shader_preserve_all_metadata(shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool guarded = false;

   /* Guarding a bcsel calls nir_push_if() which splits the current block into
    * a new post-if merge block that nir_foreach_block_safe() skips (it caches
    * next before splitting). Iterate to a fixpoint so subsequent uniform
    * bcsels in the same original block (e.g. VolFogMain/TileLight light
    * falloff right after the tube-light distance bcsel) are also visited. */
   for (unsigned iter = 0; iter < 64; ++iter) {
      if (!impl_has_guard_bcsel_cand(impl))
         break;

      nir_divergence_analysis(shader);
      bool iter_guarded = false;

      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *sel = nir_instr_as_alu(instr);
            if (!bcsel_is_guard_cand(sel) ||
                nir_src_is_divergent(&sel->src[0].src))
               continue;

            if (guard_two_arms(&b, sel) || guard_arm(&b, sel, 1) ||
                guard_arm(&b, sel, 2)) {
               iter_guarded = true;
               break;
            }
         }
      }

      if (!iter_guarded)
         break;

      guarded = true;
      nir_progress(true, impl, nir_metadata_none);
   }

   bool deduped = dedup_sqrt_rsq_impl(impl);
   if (deduped)
      nir_progress(true, impl, nir_metadata_control_flow);
   if (!guarded && !deduped)
      nir_no_progress(impl);
   return guarded || deduped;
}
