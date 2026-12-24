/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Simplify top-2 minimum (argmin2) and top-2 maximum (argmax2) loop
 * recurrences across 16/32/64-bit signed/unsigned integers and fast-math
 * 16/32-bit floats:
 *
 * When a loop maintains two ordered running extrema `(b1, b2)` with
 * `init(b1) <= init(b2)` (min) or `init(b1) >= init(b2)` (max) and updates
 * them each iteration via:
 *
 *    if (d < b1)      { b2 = b1; b1 = d; best_idx = j; }
 *    else if (d < b2) { b2 = d; }
 *
 * (or the dual `d > b1` / `d > b2` for top-2 max), peephole-select and
 * algebraic folding expand this to ~11 scalar ops per step including a
 * redundant `min(b1, b2)` and a tautological `!(d >= b1 && d < b2)` mask.
 *
 * Because `b1 <= b2` (min) or `b1 >= b2` (max) is a loop invariant, this
 * collapses cleanly to:
 *
 *    top-2 min: lt1 = d < b1;  b1' = min(d, b1); b2' = min(max(d, b1), b2);
 *    top-2 max: gt1 = b1 < d;  b1' = max(d, b1); b2' = max(min(d, b1), b2);
 *
 * Integer modes are bit-exact for all inputs. Float modes require both `b1`
 * and `b2` updates to already use `fmin`/`fmax` (whose NIR `valid_fp_math_ctrl`
 * retains `nir_fp_preserve_signed_zero` and `nir_fp_no_transform`) with every
 * matched float ALU omitting `preserve_nan`, `preserve_signed_zero`, and
 * `no_transform`, while propagating `nir_fp_preserve_inf` onto emitted ops.
 */

struct top2_ops {
   nir_op lt_op;
   nir_op ge_op;
   nir_op pri_op;
   nir_op sec_op;
   bool is_max;
   bool is_float;
   bool is_signed;
};

static const struct top2_ops top2_modes[] = {
   {nir_op_ilt, nir_op_ige, nir_op_imin, nir_op_imax, false, false, true},
   {nir_op_ult, nir_op_uge, nir_op_umin, nir_op_umax, false, false, false},
   {nir_op_ilt, nir_op_ige, nir_op_imax, nir_op_imin, true, false, true},
   {nir_op_ult, nir_op_uge, nir_op_umax, nir_op_umin, true, false, false},
   {nir_op_flt, nir_op_fge, nir_op_fmin, nir_op_fmax, false, true, true},
   {nir_op_flt, nir_op_fge, nir_op_fmax, nir_op_fmin, true, true, true},
};

static bool
alu_fp_relaxed(const nir_alu_instr *alu)
{
   return (alu->fp_math_ctrl &
           (nir_fp_preserve_nan | nir_fp_preserve_signed_zero |
            nir_fp_no_transform)) == 0;
}

static nir_def *
strip_mov(nir_def *def)
{
   while (def && def->num_components == 1 &&
          nir_def_instr(def)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
      if (alu->op == nir_op_mov && alu->src[0].src.ssa->num_components == 1) {
         def = alu->src[0].src.ssa;
         continue;
      }
      break;
   }
   return def;
}

static nir_alu_instr *
as_scalar_alu(nir_def *def)
{
   if (!def || def->num_components != 1 ||
       nir_def_instr(def)->type != nir_instr_type_alu)
      return NULL;
   return nir_instr_as_alu(nir_def_instr(def));
}

static nir_def *
alu_scalar_src(nir_alu_instr *alu, unsigned i)
{
   nir_def *src = alu->src[i].src.ssa;
   if (src->num_components != 1)
      return NULL;
   return strip_mov(src);
}

static bool
match_bool_and(nir_def *def, nir_def **a_out, nir_def **b_out)
{
   def = strip_mov(def);
   nir_alu_instr *alu = as_scalar_alu(def);
   if (!alu)
      return false;
   if (alu->op == nir_op_iand) {
      *a_out = alu_scalar_src(alu, 0);
      *b_out = alu_scalar_src(alu, 1);
      return *a_out && *b_out;
   }
   if (alu->op == nir_op_bcsel && alu->src[2].src.ssa->num_components == 1 &&
       nir_src_is_const(alu->src[2].src) && !nir_src_as_bool(alu->src[2].src)) {
      *a_out = alu_scalar_src(alu, 0);
      *b_out = alu_scalar_src(alu, 1);
      return *a_out && *b_out;
   }
   return false;
}

/* Matches strict improvement: d < rhs (min) or rhs < d (max). */
static bool
match_better(nir_def *def, const struct top2_ops *ops, nir_def *d, nir_def *rhs,
             unsigned *fp_ctrl)
{
   def = strip_mov(def);
   nir_alu_instr *alu = as_scalar_alu(def);
   if (!alu || alu->op != ops->lt_op)
      return false;
   if (ops->is_float && !alu_fp_relaxed(alu))
      return false;
   nir_def *s0 = alu_scalar_src(alu, 0);
   nir_def *s1 = alu_scalar_src(alu, 1);
   if (!(ops->is_max ? (s0 == rhs && s1 == d) : (s0 == d && s1 == rhs)))
      return false;
   if (ops->is_float && fp_ctrl)
      *fp_ctrl |= alu->fp_math_ctrl;
   return true;
}

/* Matches non-improvement: d >= rhs (min) or rhs >= d (max), or !better. */
static bool
match_not_better(nir_def *def, const struct top2_ops *ops, nir_def *d,
                 nir_def *rhs, unsigned *fp_ctrl)
{
   def = strip_mov(def);
   nir_alu_instr *alu = as_scalar_alu(def);
   if (!alu)
      return false;
   if (alu->op == ops->ge_op) {
      if (ops->is_float && !alu_fp_relaxed(alu))
         return false;
      nir_def *s0 = alu_scalar_src(alu, 0);
      nir_def *s1 = alu_scalar_src(alu, 1);
      if (!(ops->is_max ? (s0 == rhs && s1 == d) : (s0 == d && s1 == rhs)))
         return false;
      if (ops->is_float && fp_ctrl)
         *fp_ctrl |= alu->fp_math_ctrl;
      return true;
   }
   if (alu->op == nir_op_inot)
      return match_better(alu_scalar_src(alu, 0), ops, d, rhs, fp_ctrl);
   return false;
}

static bool
match_pair_op(nir_def *def, nir_op op, bool is_float, nir_def *a, nir_def *b,
              unsigned *fp_ctrl)
{
   def = strip_mov(def);
   nir_alu_instr *alu = as_scalar_alu(def);
   if (!alu || alu->op != op)
      return false;
   if (is_float && !alu_fp_relaxed(alu))
      return false;
   nir_def *s0 = alu_scalar_src(alu, 0);
   nir_def *s1 = alu_scalar_src(alu, 1);
   if (!((s0 == a && s1 == b) || (s0 == b && s1 == a)))
      return false;
   if (is_float && fp_ctrl)
      *fp_ctrl |= alu->fp_math_ctrl;
   return true;
}

static bool
match_better_b1_or_pri(nir_def *def, const struct top2_ops *ops, nir_def *d,
                       nir_def *b1, nir_def *b2, unsigned *fp_ctrl)
{
   def = strip_mov(def);
   nir_alu_instr *alu = as_scalar_alu(def);
   if (!alu || alu->op != ops->lt_op)
      return false;
   if (ops->is_float && !alu_fp_relaxed(alu))
      return false;
   nir_def *cand_d = alu_scalar_src(alu, ops->is_max ? 1 : 0);
   nir_def *cand_rhs = alu_scalar_src(alu, ops->is_max ? 0 : 1);
   if (cand_d != d || !cand_rhs)
      return false;
   unsigned sub_ctrl = 0;
   if (cand_rhs != b1 &&
       !match_pair_op(cand_rhs, ops->pri_op, ops->is_float, b1, b2, &sub_ctrl))
      return false;
   if (ops->is_float && fp_ctrl)
      *fp_ctrl |= alu->fp_math_ctrl | sub_ctrl;
   return true;
}

static bool
match_mid_range(nir_def *def, const struct top2_ops *ops, nir_def *d,
                nir_def *b1, nir_def *b2, unsigned *fp_ctrl)
{
   nir_def *a = NULL, *b = NULL;
   if (!match_bool_and(def, &a, &b))
      return false;
   unsigned c0 = 0, c1 = 0;
   if (match_better(a, ops, d, b2, &c0) &&
       match_not_better(b, ops, d, b1, &c1)) {
      if (fp_ctrl)
         *fp_ctrl |= c0 | c1;
      return true;
   }
   c0 = 0;
   c1 = 0;
   if (match_better(b, ops, d, b2, &c0) &&
       match_not_better(a, ops, d, b1, &c1)) {
      if (fp_ctrl)
         *fp_ctrl |= c0 | c1;
      return true;
   }
   return false;
}

static bool
match_is_new_b1(nir_def *def, const struct top2_ops *ops, nir_def *d,
                nir_def *b1, nir_def *b2, nir_def **lt_m_out, unsigned *fp_ctrl)
{
   def = strip_mov(def);
   if (!def || def->num_components != 1)
      return false;
   unsigned c0 = 0;
   if (match_better_b1_or_pri(def, ops, d, b1, b2, &c0)) {
      *lt_m_out = def;
      if (fp_ctrl)
         *fp_ctrl |= c0;
      return true;
   }
   nir_def *a = NULL, *b = NULL;
   if (!match_bool_and(def, &a, &b))
      return false;
   for (unsigned s = 0; s < 2; s++) {
      nir_def *x = s ? b : a;
      nir_def *y = s ? a : b;
      nir_alu_instr *y_alu = as_scalar_alu(y);
      unsigned cx = 0, cy = 0;
      if (match_better_b1_or_pri(x, ops, d, b1, b2, &cx) && y_alu &&
          y_alu->op == nir_op_inot &&
          match_mid_range(alu_scalar_src(y_alu, 0), ops, d, b1, b2, &cy)) {
         *lt_m_out = x;
         if (fp_ctrl)
            *fp_ctrl |= cx | cy;
         return true;
      }
   }
   return false;
}

static bool
inits_ordered(nir_def *init1, nir_def *init2, const struct top2_ops *ops)
{
   init1 = strip_mov(init1);
   init2 = strip_mov(init2);
   const bool c1 = nir_src_is_const(nir_src_for_ssa(init1));
   const bool c2 = nir_src_is_const(nir_src_for_ssa(init2));

   if (ops->is_float) {
      if (init1 == init2)
         return !c1 || !isnan(nir_src_as_float(nir_src_for_ssa(init1)));
      if (c1 && c2) {
         double v1 = nir_src_as_float(nir_src_for_ssa(init1));
         double v2 = nir_src_as_float(nir_src_for_ssa(init2));
         if (isnan(v1) || isnan(v2))
            return false;
         return ops->is_max ? (v1 >= v2) : (v1 <= v2);
      }
      return false;
   }

   if (init1 == init2)
      return true;
   if (c1 && c2) {
      if (ops->is_signed) {
         int64_t v1 = nir_src_as_int(nir_src_for_ssa(init1));
         int64_t v2 = nir_src_as_int(nir_src_for_ssa(init2));
         return ops->is_max ? (v1 >= v2) : (v1 <= v2);
      }
      uint64_t v1 = nir_src_as_uint(nir_src_for_ssa(init1));
      uint64_t v2 = nir_src_as_uint(nir_src_for_ssa(init2));
      return ops->is_max ? (v1 >= v2) : (v1 <= v2);
   }
   return false;
}

static bool
supported_top2_bit_size(unsigned bit_size)
{
   return bit_size == 16 || bit_size == 32 || bit_size == 64;
}

struct phi_rec {
   nir_phi_instr *phi;
   nir_def *init;
   nir_def *next;
};

static bool
try_opt_top2_in_loop(nir_function_impl *impl, nir_loop *loop)
{
   nir_block *hdr = nir_loop_first_block(loop);
   nir_cf_node *prev_cf = nir_cf_node_prev(&loop->cf_node);
   if (!prev_cf || prev_cf->type != nir_cf_node_block)
      return false;
   nir_block *pre = nir_cf_node_as_block(prev_cf);
   nir_block *last = nir_loop_last_block(loop);

   struct phi_rec phis[32];
   unsigned n_phis = 0;

   nir_foreach_phi(phi, hdr) {
      if (!supported_top2_bit_size(phi->def.bit_size) ||
          phi->def.num_components != 1)
         continue;
      nir_def *init = NULL, *next = NULL;
      unsigned cnt = 0;
      bool ok = true;
      nir_foreach_phi_src(ps, phi) {
         cnt++;
         if (ps->pred == pre) {
            init = ps->src.ssa;
         } else if (ps->pred->index >= hdr->index &&
                    ps->pred->index <= last->index) {
            if (next) {
               ok = false;
               break;
            }
            next = ps->src.ssa;
         } else {
            ok = false;
            break;
         }
      }
      if (ok && cnt == 2 && init && next && n_phis < ARRAY_SIZE(phis)) {
         phis[n_phis++] = (struct phi_rec){phi, strip_mov(init), strip_mov(next)};
      }
   }

   if (n_phis < 2)
      return false;

   bool progress = false;

   for (unsigned i = 0; i < n_phis; i++) {
      nir_def *b1 = &phis[i].phi->def;
      const unsigned bit_size = b1->bit_size;
      nir_def *b1_next = phis[i].next;
      if (!b1_next || nir_def_instr(b1_next)->type != nir_instr_type_alu)
         continue;

      /* Candidate b1_next: `bcsel(c1, d, b1)`, `bcsel(inot(c1), b1, d)`, or
       * `imin/umin/imax/umax/fmin/fmax(d, b1)`. */
      nir_alu_instr *b1_alu = as_scalar_alu(b1_next);
      if (!b1_alu)
         continue;
      nir_def *d = NULL;
      nir_def *c1 = NULL;
      bool b1_is_pri = false;
      nir_op b1_pri_op = nir_num_opcodes;

      if (b1_alu->op == nir_op_bcsel && alu_scalar_src(b1_alu, 2) == b1) {
         c1 = alu_scalar_src(b1_alu, 0);
         d = alu_scalar_src(b1_alu, 1);
         if (!c1)
            continue;
      } else if (b1_alu->op == nir_op_bcsel && alu_scalar_src(b1_alu, 1) == b1) {
         nir_alu_instr *cond_alu = as_scalar_alu(alu_scalar_src(b1_alu, 0));
         if (!cond_alu || cond_alu->op != nir_op_inot)
            continue;
         c1 = alu_scalar_src(cond_alu, 0);
         d = alu_scalar_src(b1_alu, 2);
         if (!c1)
            continue;
      } else if (b1_alu->op == nir_op_imin || b1_alu->op == nir_op_umin ||
                 b1_alu->op == nir_op_imax || b1_alu->op == nir_op_umax ||
                 b1_alu->op == nir_op_fmin || b1_alu->op == nir_op_fmax) {
         b1_is_pri = true;
         b1_pri_op = b1_alu->op;
         nir_def *s0 = alu_scalar_src(b1_alu, 0);
         nir_def *s1 = alu_scalar_src(b1_alu, 1);
         if (s0 == b1)
            d = s1;
         else if (s1 == b1)
            d = s0;
         else
            continue;
      } else {
         continue;
      }

      if (!d || d == b1 || d->bit_size != bit_size || d->num_components != 1)
         continue;

      for (unsigned j = 0; j < n_phis; j++) {
         if (i == j)
            continue;
         nir_def *b2 = &phis[j].phi->def;
         if (b2->bit_size != bit_size)
            continue;
         nir_def *b2_next = phis[j].next;
         nir_alu_instr *b2_alu = as_scalar_alu(b2_next);
         if (!b2_alu || b2_alu->op != nir_op_bcsel)
            continue;

         for (unsigned m = 0; m < ARRAY_SIZE(top2_modes); m++) {
            const struct top2_ops *ops = &top2_modes[m];
            if (ops->is_float && (bit_size == 64 || !b1_is_pri))
               continue;
            if (b1_is_pri &&
                (b1_pri_op != ops->pri_op ||
                 (ops->is_float && !alu_fp_relaxed(b1_alu))))
               continue;
            if (!inits_ordered(phis[i].init, phis[j].init, ops))
               continue;

            unsigned fp_ctrl =
               (ops->is_float && b1_is_pri) ? b1_alu->fp_math_ctrl : 0;

            nir_def *lt_m = NULL;
            if (c1 && !match_is_new_b1(c1, ops, d, b1, b2, &lt_m, &fp_ctrl))
               continue;

            /* Match b2_next:
             * Form A: `bcsel(mid, d, bcsel(lt_m, b1, b2))`
             * Form B: `bcsel(is_new_b1, b1, bcsel(better_b2, d, b2))`
             * Form C: `bcsel(is_new_b1, b1, pri_op(d, b2))`
             * Form D: `bcsel(better_b2, sec_op(d, b1), b2)`
             *
             * Float modes require Form C or Form D so `b2` also carries an
             * `fmin`/`fmax` whose `fp_math_ctrl` preserves signed-zero and
             * exactness flags (since `flt`/`fge` strip those bits in NIR). */
            bool matched_b2 = false;
            nir_def *b2_c = alu_scalar_src(b2_alu, 0);
            nir_def *b2_t = alu_scalar_src(b2_alu, 1);
            nir_def *b2_e = alu_scalar_src(b2_alu, 2);
            nir_def *lt_m2 = NULL;

            if (!b2_c || !b2_t || !b2_e)
               continue;

            if (!ops->is_float && b2_t == d &&
                match_mid_range(b2_c, ops, d, b1, b2, NULL)) {
               nir_alu_instr *ea = as_scalar_alu(b2_e);
               nir_def *ea_c = ea ? alu_scalar_src(ea, 0) : NULL;
               if (ea && ea->op == nir_op_bcsel &&
                   alu_scalar_src(ea, 1) == b1 &&
                   alu_scalar_src(ea, 2) == b2 &&
                   match_better_b1_or_pri(ea_c, ops, d, b1, b2, NULL)) {
                  lt_m2 = ea_c;
                  matched_b2 = true;
               }
            } else if (b2_t == b1 &&
                       match_is_new_b1(b2_c, ops, d, b1, b2, &lt_m2,
                                       &fp_ctrl)) {
               if (match_pair_op(b2_e, ops->pri_op, ops->is_float, d, b2,
                                 &fp_ctrl)) {
                  matched_b2 = true;
               } else if (!ops->is_float) {
                  nir_alu_instr *ea = as_scalar_alu(b2_e);
                  if (ea && ea->op == nir_op_bcsel &&
                      alu_scalar_src(ea, 1) == d &&
                      alu_scalar_src(ea, 2) == b2 &&
                      match_better(alu_scalar_src(ea, 0), ops, d, b2, NULL)) {
                     matched_b2 = true;
                  }
               }
            } else if (b2_e == b2 &&
                       match_better(b2_c, ops, d, b2, &fp_ctrl) &&
                       match_pair_op(b2_t, ops->sec_op, ops->is_float, d, b1,
                                     &fp_ctrl)) {
               matched_b2 = true;
            }

            if (!matched_b2)
               continue;

            /* Ensure `d` dominates both b1_next and b2_next (and c1/lt_m).
             * Since the rewritten ops also read the header phis `b1` and `b2`,
             * insert after `hdr`'s phis when `d` is defined outside the loop. */
            nir_instr *d_instr = nir_def_instr(d);
            if (!nir_block_dominates(d_instr->block,
                                     nir_def_instr(b1_next)->block) ||
                !nir_block_dominates(d_instr->block,
                                     nir_def_instr(b2_next)->block))
               continue;

            const bool d_in_loop = nir_block_dominates(hdr, d_instr->block);
            if (!d_in_loop && !nir_block_dominates(d_instr->block, hdr))
               continue;

            nir_builder b = nir_builder_create(impl);
            b.fp_math_ctrl =
               ops->is_float ? (fp_ctrl & nir_fp_preserve_inf) : nir_fp_fast_math;
            if (!d_in_loop) {
               b.cursor = nir_after_phis(hdr);
            } else {
               b.cursor = d_instr->type == nir_instr_type_phi
                             ? nir_after_phis(d_instr->block)
                             : nir_after_instr(d_instr);
            }

            nir_def *lt1 = ops->is_max ? nir_build_alu2(&b, ops->lt_op, b1, d)
                                       : nir_build_alu2(&b, ops->lt_op, d, b1);
            nir_def *new_b1 = nir_build_alu2(&b, ops->pri_op, d, b1);
            nir_def *new_b2 = nir_build_alu2(
               &b, ops->pri_op, nir_build_alu2(&b, ops->sec_op, d, b1), b2);

            if (c1 && c1 != lt1)
               nir_def_rewrite_uses(c1, lt1);
            if (lt_m && lt_m != c1 && lt_m != lt1)
               nir_def_rewrite_uses(lt_m, lt1);
            if (lt_m2 && lt_m2 != c1 && lt_m2 != lt_m && lt_m2 != lt1)
               nir_def_rewrite_uses(lt_m2, lt1);

            nir_def_rewrite_uses(b1_next, new_b1);
            nir_def_rewrite_uses(b2_next, new_b2);
            phis[i].next = new_b1;
            phis[j].next = new_b2;
            progress = true;
            goto next_i;
         }
      }
   next_i:;
   }

   return progress;
}

static bool
visit_cf_list(nir_function_impl *impl, struct exec_list *list,
              bool *meta_ready)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= visit_cf_list(impl, &nif->then_list, meta_ready);
         progress |= visit_cf_list(impl, &nif->else_list, meta_ready);
      } else if (node->type == nir_cf_node_loop) {
         if (!*meta_ready) {
            nir_metadata_require(impl, nir_metadata_block_index |
                                          nir_metadata_dominance);
            *meta_ready = true;
         }
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= visit_cf_list(impl, &loop->body, meta_ready);
         progress |= try_opt_top2_in_loop(impl, loop);
      }
   }
   return progress;
}

bool
agx_nir_opt_top2_min(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool meta_ready = false;
      bool impl_progress = visit_cf_list(impl, &impl->body, &meta_ready);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return progress;
}
