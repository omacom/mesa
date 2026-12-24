/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

/*
 * Loop-invariant additive splitting and integer multiply-accumulate (MAC)
 * reduction factoring for inner loops:
 *
 * 1. Additive invariant splitting:
 *    Flattens single-use in-loop 32-bit `iadd` / `imadshl_agx(..., 0)` trees
 *    into loop-invariant and loop-variant summands, hoisting the combined
 *    invariant sum to the loop preheader so loop-invariant address terms like
 *    `(y * stride + border + x) + v * stride + u` collapse to a single
 *    in-loop `iadd(row_base, u)`.
 *
 * 2. Loop-invariant MAC & shift reduction factoring (16- and 32-bit):
 *    In a single-body top-tested loop, rewrites
 *
 *      acc = acc0;
 *      for (...) { acc +/-= inv * val; }   (or `acc +/-= val << k`)
 *
 *    into
 *
 *      sum = 0;                            (or reuses a companion sum +/-= val)
 *      for (...) { sum += val; }
 *      acc = acc0 +/- inv * delta_sum;     (or `acc0 +/- (delta_sum << k)`)
 *
 *    In modular two's-complement integer arithmetic (mod 2^B), multiplication
 *    and constant/invariant left shifts distribute over addition and
 *    subtraction exactly regardless of signedness or wraparound.
 *
 * 3. Linear-IV MAC strength reduction (when a companion `sum +/-= val` exists):
 *    For a loop-invariant-stepped induction variable `iv` (`iv_next = iv +/- step`)
 *    in the same single-body top-tested loop (16- or 32-bit), rewrites
 *
 *      m = m0;
 *      for (iv = iv0; cond(iv); iv += step) { m +/-= iv * val; sum +/-= val; }
 *
 *    using the exact modular Abel prefix-sum identity:
 *      w_0 = 0, s_0 = sum_0;
 *      w_{i+1} = w_i + s_i, s_{i+1} = s_i + sigma * val_i;  (sigma in {+1, -1})
 *      sum_{i=0}^{N-1} (iv0 + i * step) * val_i
 *        == (iv_exit - step) * delta_N - step * w_delta_N   (mod 2^B)
 *
 *    where delta_N = sigma * (s_N - sum_0), and w_delta_N = sigma * w_N when
 *    sum_0 == 0 (valid for any loop-invariant `step`), or
 *    w_delta_N = sigma * (w_N - N * sum_0) when step == +/-1 (where N is exact
 *    mod 2^B from iv_exit - iv_0). Multiple linear-IV MACs over the same
 *    companion `sum_phi` share a single prefix accumulator `w_phi`.
 *
 *    This eliminates the per-iteration multiply on `m` and replaces it with
 *    `w += s` scheduled at the top of the loop body with zero dependency on
 *    `val` (hiding memory load latency). Exact for all N >= 0, including N = 0
 *    (where delta_0 = w_delta_0 = 0).
 */

#define MAX_ADD_TERMS 16u

static bool
def_dominates_block(nir_def *def, nir_block *blk)
{
   return nir_block_dominates(nir_def_block(def), blk);
}

static bool
expr_is_pure_loop_inv(nir_def *def, nir_block *pre, struct hash_table *memo)
{
   if (def_dominates_block(def, pre))
      return true;

   struct hash_entry *he = _mesa_hash_table_search(memo, def);
   if (he)
      return he->data != NULL;

   nir_instr *instr = nir_def_instr(def);
   bool ok = false;

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      ok = true;
      break;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      ok = intr->intrinsic == nir_intrinsic_load_preamble;
      break;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1)
         break;
      switch (alu->op) {
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_imul:
      case nir_op_ineg:
      case nir_op_ishl:
      case nir_op_ushr:
      case nir_op_ishr:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_imadshl_agx:
      case nir_op_imsubshl_agx:
      case nir_op_mov:
      case nir_op_u2u32:
      case nir_op_i2i32:
         ok = true;
         break;
      default:
         ok = false;
         break;
      }
      if (ok) {
         unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < nsrc; i++) {
            if (!expr_is_pure_loop_inv(alu->src[i].src.ssa, pre, memo)) {
               ok = false;
               break;
            }
         }
      }
      break;
   }

   default:
      ok = false;
      break;
   }

   _mesa_hash_table_insert(memo, def, ok ? (void *)1 : NULL);
   return ok;
}

static nir_def *
materialize_inv_in_pre(nir_builder *b_pre, nir_def *def, nir_block *pre,
                       struct hash_table *remap)
{
   if (def_dominates_block(def, pre))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(remap, def);
   if (he)
      return he->data;

   nir_instr *instr = nir_def_instr(def);
   nir_def *out = NULL;

   if (instr->type == nir_instr_type_load_const) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_undef) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      nir_def *srcs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < nsrc; i++) {
         nir_def *base =
            materialize_inv_in_pre(b_pre, alu->src[i].src.ssa, pre, remap);
         unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
         if (comps == 1) {
            srcs[i] = nir_channel(b_pre, base, alu->src[i].swizzle[0]);
         } else {
            srcs[i] = base;
         }
      }
      out = nir_build_alu_src_arr(b_pre, alu->op, srcs);
   } else {
      UNREACHABLE("unexpected invariant instr");
   }

   _mesa_hash_table_insert(remap, def, out);
   return out;
}

static bool
is_scalar_iadd32_or_imad0(const nir_instr *instr, nir_alu_instr **out_alu)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   if (alu->op == nir_op_iadd) {
      *out_alu = alu;
      return true;
   }
   if (alu->op == nir_op_imadshl_agx &&
       nir_src_is_const(alu->src[3].src) &&
       nir_src_comp_as_uint(alu->src[3].src, alu->src[3].swizzle[0]) == 0) {
      *out_alu = alu;
      return true;
   }
   return false;
}

struct add_term {
   bool is_prod;
   nir_def *a;
   uint8_t swiz_a;
   nir_def *b;
   uint8_t swiz_b;
   bool is_inv;
   bool is_compound_in_loop;
};

static bool
collect_add_terms(nir_def *def, uint8_t swiz, nir_block *blk, nir_block *pre,
                  struct util_dynarray *terms, bool is_root)
{
   if (util_dynarray_num_elements(terms, struct add_term) >= MAX_ADD_TERMS)
      return false;

   nir_instr *instr = nir_def_instr(def);
   nir_alu_instr *alu = NULL;

   if (swiz == 0 && !def_dominates_block(def, pre) &&
       instr->block == blk &&
       (is_root || list_is_singular(&def->uses)) &&
       is_scalar_iadd32_or_imad0(instr, &alu)) {
      if (alu->op == nir_op_iadd) {
         /* nir_opt_reassociate() builds root = iadd(last, ((t0 + t1) + ...)),
          * placing the final operand in src[0] and the left-leaning interior
          * chain in src[1]. Visit the interior chain before the leaf so variant
          * terms keep their canonical order and a subsequent
          * nir_opt_reassociate_loop() (as in the preoptimized PSO fast path) is
          * a fixed point. */
         nir_alu_instr *s0_alu = NULL, *s1_alu = NULL;
         const bool s0_inner =
            alu->src[0].swizzle[0] == 0 &&
            !def_dominates_block(alu->src[0].src.ssa, pre) &&
            nir_def_instr(alu->src[0].src.ssa)->block == blk &&
            list_is_singular(&alu->src[0].src.ssa->uses) &&
            is_scalar_iadd32_or_imad0(nir_def_instr(alu->src[0].src.ssa),
                                      &s0_alu);
         const bool s1_inner =
            alu->src[1].swizzle[0] == 0 &&
            !def_dominates_block(alu->src[1].src.ssa, pre) &&
            nir_def_instr(alu->src[1].src.ssa)->block == blk &&
            list_is_singular(&alu->src[1].src.ssa->uses) &&
            is_scalar_iadd32_or_imad0(nir_def_instr(alu->src[1].src.ssa),
                                      &s1_alu);
         const unsigned first = (!s0_inner && s1_inner) ? 1 : 0;
         const unsigned second = 1 - first;
         return collect_add_terms(alu->src[first].src.ssa,
                                  alu->src[first].swizzle[0],
                                  blk, pre, terms, false) &&
                collect_add_terms(alu->src[second].src.ssa,
                                  alu->src[second].swizzle[0],
                                  blk, pre, terms, false);
      } else {
         /* imadshl_agx(a, b, c, 0) == (a * b) + c */
         if (util_dynarray_num_elements(terms, struct add_term) + 1 >= MAX_ADD_TERMS)
            return false;
         struct add_term prod = {
            .is_prod = true,
            .a = alu->src[0].src.ssa,
            .swiz_a = alu->src[0].swizzle[0],
            .b = alu->src[1].src.ssa,
            .swiz_b = alu->src[1].swizzle[0],
            .is_compound_in_loop = true,
         };
         util_dynarray_append(terms, prod);
         return collect_add_terms(alu->src[2].src.ssa, alu->src[2].swizzle[0],
                                  blk, pre, terms, false);
      }
   }

   struct add_term t = {
      .is_prod = false,
      .a = def,
      .swiz_a = swiz,
      .is_compound_in_loop =
         !def_dominates_block(def, pre) && instr->type == nir_instr_type_alu,
   };
   util_dynarray_append(terms, t);
   return true;
}

static bool
hoist_loop_invariant_iadd_terms(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre))
      return false;
   void *mem_ctx = NULL;
   struct hash_table *inv_memo = NULL;
   struct hash_table *remap = NULL;
   struct add_term terms_stack[MAX_ADD_TERMS];
   struct util_dynarray terms;
   util_dynarray_init_from_stack(&terms, terms_stack, sizeof(terms_stack));
   bool progress = false;

   nir_builder b_pre = nir_builder_at(nir_before_cf_node(&loop->cf_node));

   nir_foreach_block_in_cf_node(blk, &loop->cf_node) {
      /* Only rewrite in reachable blocks that directly belong to this loop
       * (inner loops were already processed bottom-up). */
      if (blk->cf_node.parent != &loop->cf_node ||
          nir_block_is_unreachable(blk))
         continue;

      nir_foreach_instr_safe(instr, blk) {
         nir_alu_instr *root = NULL;
         if (!is_scalar_iadd32_or_imad0(instr, &root))
            continue;

         /* Skip non-root nodes whose sole use is another additive op in `blk`. */
         if (list_is_singular(&root->def.uses)) {
            nir_src *only = list_first_entry(&root->def.uses, nir_src, use_link);
            if (!nir_src_is_if(only)) {
               nir_instr *u = nir_src_use_instr(only);
               nir_alu_instr *ualu = NULL;
               if (u->block == blk && is_scalar_iadd32_or_imad0(u, &ualu)) {
                  if (ualu->op == nir_op_iadd ||
                      only == &ualu->src[2].src)
                     continue;
               }
            }
         }

         util_dynarray_clear(&terms);
         if (!collect_add_terms(&root->def, 0, blk, pre, &terms, true))
            continue;

         unsigned n = util_dynarray_num_elements(&terms, struct add_term);
         if (n < 3)
            continue;

         if (!mem_ctx) {
            mem_ctx = ralloc_context(NULL);
            inv_memo = _mesa_pointer_hash_table_create(mem_ctx);
         }

         unsigned inv_count = 0, var_count = 0;
         bool has_compound_inv = false;
         struct add_term *arr = terms.data;
         for (unsigned i = 0; i < n; i++) {
            if (arr[i].is_prod) {
               arr[i].is_inv =
                  expr_is_pure_loop_inv(arr[i].a, pre, inv_memo) &&
                  expr_is_pure_loop_inv(arr[i].b, pre, inv_memo);
            } else {
               arr[i].is_inv =
                  expr_is_pure_loop_inv(arr[i].a, pre, inv_memo);
            }
            if (arr[i].is_inv) {
               inv_count++;
               if (arr[i].is_compound_in_loop)
                  has_compound_inv = true;
            } else {
               var_count++;
            }
         }

         /* Profitable when we collapse >=2 loop-invariant summands into one
          * preheader value (or hoist an in-loop invariant product) while at
          * least one variant summand remains in the loop. */
         if (var_count == 0 || (inv_count < 2 && !has_compound_inv))
            continue;

         /* Materialize invariant sum in loop preheader. */
         if (!remap)
            remap = _mesa_pointer_hash_table_create(mem_ctx);
         nir_def *inv_sum = NULL;
         for (unsigned i = 0; i < n; i++) {
            if (!arr[i].is_inv)
               continue;
            nir_def *val;
            if (arr[i].is_prod) {
               nir_def *ma =
                  materialize_inv_in_pre(&b_pre, arr[i].a, pre, remap);
               nir_def *mb =
                  materialize_inv_in_pre(&b_pre, arr[i].b, pre, remap);
               val = nir_imul(&b_pre, nir_channel(&b_pre, ma, arr[i].swiz_a),
                              nir_channel(&b_pre, mb, arr[i].swiz_b));
            } else {
               nir_def *ma =
                  materialize_inv_in_pre(&b_pre, arr[i].a, pre, remap);
               val = nir_channel(&b_pre, ma, arr[i].swiz_a);
            }
            inv_sum = inv_sum ? nir_iadd(&b_pre, inv_sum, val) : val;
         }

         /* Rebuild variant terms + inv_sum at the root instruction, matching
          * nir_opt_reassociate()'s canonical shape iadd(last_var, ((inv + v0) + ...))
          * so re-running nir_opt_reassociate_loop() stays bit-identical. */
         nir_builder b = nir_builder_at(nir_before_instr(&root->instr));
         nir_def *cur = inv_sum;
         unsigned remaining_vars = var_count;
         for (unsigned i = 0; i < n; i++) {
            if (arr[i].is_inv)
               continue;
            nir_def *val;
            if (arr[i].is_prod) {
               val = nir_imul(&b, nir_channel(&b, arr[i].a, arr[i].swiz_a),
                              nir_channel(&b, arr[i].b, arr[i].swiz_b));
            } else {
               val = nir_channel(&b, arr[i].a, arr[i].swiz_a);
            }
            remaining_vars--;
            if (remaining_vars == 0)
               cur = nir_iadd(&b, val, cur);
            else
               cur = nir_iadd(&b, cur, val);
         }

         nir_def_replace(&root->def, cur);
         progress = true;
      }
   }

   util_dynarray_fini(&terms);
   if (mem_ctx)
      ralloc_free(mem_ctx);
   return progress;
}

static bool
block_in_loop(nir_block *blk, nir_loop *loop)
{
   for (nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
block_has_pred(nir_block *blk, nir_block *pred)
{
   util_dynarray_foreach(&blk->predecessors, nir_block *, p) {
      if (*p == pred)
         return true;
   }
   return false;
}

/* Dominance-free structural check for a canonical single-body top-tested loop:
 *   header -> if (exit) { break } else { empty } -> straight_line_body
 * with a single exit block. */
static bool
match_simple_top_tested_loop_structural(nir_loop *loop, nir_block **out_hdr,
                                        nir_block **out_body,
                                        nir_block **out_exit)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   struct exec_node *n0 = exec_list_get_head_raw(&loop->body);
   if (exec_node_is_tail_sentinel(n0))
      return false;
   struct exec_node *n1 = n0->next;
   if (exec_node_is_tail_sentinel(n1))
      return false;
   struct exec_node *n2 = n1->next;
   if (exec_node_is_tail_sentinel(n2) || !exec_node_is_tail_sentinel(n2->next))
      return false;

   nir_cf_node *c0 = exec_node_data(nir_cf_node, n0, node);
   nir_cf_node *c1 = exec_node_data(nir_cf_node, n1, node);
   nir_cf_node *c2 = exec_node_data(nir_cf_node, n2, node);

   if (c0->type != nir_cf_node_block || c1->type != nir_cf_node_if ||
       c2->type != nir_cf_node_block)
      return false;

   nir_block *hdr = nir_cf_node_as_block(c0);
   nir_if *brk_if = nir_cf_node_as_if(c1);
   nir_block *body = nir_cf_node_as_block(c2);

   if (nir_block_ends_in_jump(hdr) || nir_block_ends_in_jump(body))
      return false;

   /* Both arms of brk_if must be single blocks; one ends in break (with no
    * other instructions) and the other is completely empty. */
   nir_cf_node *t0 = exec_node_data(nir_cf_node, exec_list_get_head(&brk_if->then_list), node);
   nir_cf_node *t_last = exec_node_data(nir_cf_node, exec_list_get_tail(&brk_if->then_list), node);
   nir_cf_node *e0 = exec_node_data(nir_cf_node, exec_list_get_head(&brk_if->else_list), node);
   nir_cf_node *e_last = exec_node_data(nir_cf_node, exec_list_get_tail(&brk_if->else_list), node);
   if (t0 != t_last || e0 != e_last ||
       t0->type != nir_cf_node_block || e0->type != nir_cf_node_block)
      return false;

   nir_block *tb = nir_cf_node_as_block(t0);
   nir_block *eb = nir_cf_node_as_block(e0);

   nir_block *brk_blk = NULL;
   nir_block *cont_blk = NULL;
   if (nir_block_ends_in_break(tb) && exec_list_is_empty(&eb->instr_list)) {
      brk_blk = tb;
      cont_blk = eb;
   } else if (nir_block_ends_in_break(eb) && exec_list_is_empty(&tb->instr_list)) {
      brk_blk = eb;
      cont_blk = tb;
   } else {
      return false;
   }
   (void)cont_blk;

   /* Break block must contain only the break jump itself. */
   if (exec_list_get_head(&brk_blk->instr_list) !=
       exec_list_get_tail(&brk_blk->instr_list))
      return false;

   nir_block *exit_blk = nir_loop_successor_block(loop);
   if (util_dynarray_num_elements(&exit_blk->predecessors, nir_block *) != 1 ||
       !block_has_pred(exit_blk, brk_blk))
      return false;

   /* Header must have exactly 2 predecessors: non-jumping preheader and body. */
   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(pre) ||
       util_dynarray_num_elements(&hdr->predecessors, nir_block *) != 2 ||
       !block_has_pred(hdr, pre) || !block_has_pred(hdr, body))
      return false;

   *out_hdr = hdr;
   *out_body = body;
   *out_exit = exit_blk;
   return true;
}

/* Verify that `loop` is a canonical single-body top-tested loop:
 *   header -> if (exit) { break } else { empty } -> straight_line_body
 * with a single exit block dominated by header. */
static bool
match_simple_top_tested_loop(nir_loop *loop, nir_block **out_hdr,
                             nir_block **out_body, nir_block **out_exit)
{
   nir_block *hdr, *body, *exit_blk;
   if (!match_simple_top_tested_loop_structural(loop, &hdr, &body, &exit_blk))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_is_unreachable(pre) || nir_block_is_unreachable(hdr) ||
       nir_block_is_unreachable(body))
      return false;

   *out_hdr = hdr;
   *out_body = body;
   *out_exit = exit_blk;
   return true;
}

enum mac_kind {
   MAC_KIND_NONE = 0,
   MAC_KIND_MUL,
   MAC_KIND_SHL,
};

struct mac_update {
   enum mac_kind kind;
   bool is_sub;
   nir_scalar a; /* MAC_KIND_MUL: factor a; MAC_KIND_SHL: shifted value */
   nir_scalar b; /* MAC_KIND_MUL: factor b; MAC_KIND_SHL: shift amount */
};

static bool
scalar_is_def(nir_scalar s, const nir_def *def)
{
   return s.def == def && s.comp == 0;
}

static bool
scalar_is_const_val(nir_scalar s, uint64_t val, unsigned bit_size)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & BITFIELD64_MASK(bit_size)) == val;
}

/* Match `acc_next = acc_phi +/- a * b` or `acc_phi +/- (a << b)` in `body`:
 *   - `imadshl_agx(a, b, acc_phi, 0)`
 *   - `imadshl_agx(acc_phi, 1, val, k)` / `imsubshl_agx(acc_phi, 1, val, k)`
 *   - `iadd(acc_phi, imul(a, b))` / `isub(acc_phi, imul(a, b))`
 *   - `iadd(acc_phi, ineg(imul(a, b)))`
 *   - `iadd(acc_phi, ishl(val, k))` / `isub(acc_phi, ishl(val, k))`
 *   - `iadd(acc_phi, ineg(ishl(val, k)))`
 */
static bool
match_mac_update(nir_def *acc_next, nir_def *acc_phi, nir_block *body,
                 struct mac_update *out)
{
   nir_instr *instr = nir_def_instr(acc_next);
   if (instr->block != body || instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const unsigned bit_size = alu->def.bit_size;
   if (alu->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
      return false;

   if (alu->op == nir_op_imadshl_agx || alu->op == nir_op_imsubshl_agx) {
      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar s2 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));
      nir_scalar s3 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[3].src.ssa, alu->src[3].swizzle[0]));

      /* imadshl_agx(a, b, acc_phi, 0) == a * b + acc_phi.
       * Do not match imsubshl_agx(a, b, acc_phi, 0) == a * b - acc_phi. */
      if (alu->op == nir_op_imadshl_agx && scalar_is_def(s2, acc_phi) &&
          scalar_is_const_val(s3, 0, s3.def->bit_size) &&
          s0.def->bit_size == bit_size && s1.def->bit_size == bit_size) {
         *out = (struct mac_update){
            .kind = MAC_KIND_MUL,
            .is_sub = false,
            .a = s0,
            .b = s1,
         };
         return true;
      }

      /* imadshl_agx(acc_phi, 1, val, k) == acc_phi + (val << k)
       * imsubshl_agx(acc_phi, 1, val, k) == acc_phi - (val << k) */
      if (((scalar_is_def(s0, acc_phi) && scalar_is_const_val(s1, 1, bit_size)) ||
           (scalar_is_def(s1, acc_phi) && scalar_is_const_val(s0, 1, bit_size))) &&
          s2.def->bit_size == bit_size) {
         *out = (struct mac_update){
            .kind = MAC_KIND_SHL,
            .is_sub = (alu->op == nir_op_imsubshl_agx),
            .a = s2,
            .b = s3,
         };
         return true;
      }

      return false;
   }

   if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar other;
      bool is_sub;

      if (scalar_is_def(s0, acc_phi)) {
         other = s1;
         is_sub = (alu->op == nir_op_isub);
      } else if (alu->op == nir_op_iadd && scalar_is_def(s1, acc_phi)) {
         other = s0;
         is_sub = false;
      } else {
         return false;
      }

      if (nir_scalar_is_alu(other) && nir_scalar_alu_op(other) == nir_op_ineg) {
         other = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         is_sub = !is_sub;
      }

      if (!nir_scalar_is_alu(other))
         return false;

      nir_op oop = nir_scalar_alu_op(other);
      if (oop == nir_op_imul) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 1));
         if (a.def->bit_size != bit_size || b.def->bit_size != bit_size)
            return false;
         *out = (struct mac_update){
            .kind = MAC_KIND_MUL,
            .is_sub = is_sub,
            .a = a,
            .b = b,
         };
         return true;
      }

      if (oop == nir_op_ishl) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 1));
         if (a.def->bit_size != bit_size)
            return false;
         *out = (struct mac_update){
            .kind = MAC_KIND_SHL,
            .is_sub = is_sub,
            .a = a,
            .b = b,
         };
         return true;
      }
   }

   return false;
}

static bool
phi_only_used_by_update_and_outside(nir_phi_instr *phi, nir_instr *update,
                                    nir_loop *loop, nir_block *exit_blk)
{
   bool saw_update = false;
   nir_foreach_use_including_if(src, &phi->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u == update) {
         if (saw_update)
            return false;
         saw_update = true;
      } else if (block_in_loop(u->block, loop)) {
         return false;
      } else if (u->type == nir_instr_type_phi && u->block == exit_blk) {
         return false;
      }
   }
   return saw_update;
}

static bool
def_only_used_by_phi(nir_def *def, nir_phi_instr *phi)
{
   bool saw = false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src) != &phi->instr)
         return false;
      saw = true;
   }
   return saw;
}

/* Match a linear induction variable `iv_next = iv +/- step` where `step` is
 * loop-invariant (dominates `pre`) and not statically zero. */
static bool
match_linear_iv(nir_phi_instr *phi, nir_block *body, nir_block *pre,
                nir_scalar *out_step, bool *out_step_neg)
{
   const unsigned bit_size = phi->def.bit_size;
   if (phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
      return false;
   if (!nir_phi_get_src_from_block(phi, pre))
      return false;
   nir_phi_src *ls = nir_phi_get_src_from_block(phi, body);
   if (!ls)
      return false;
   nir_instr *ni = nir_def_instr(ls->src.ssa);
   if (ni->block != body || ni->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ni);
   if ((alu->op != nir_op_iadd && alu->op != nir_op_isub) ||
       alu->def.num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
   nir_scalar step;
   bool step_neg;

   if (scalar_is_def(s0, &phi->def)) {
      step = s1;
      step_neg = (alu->op == nir_op_isub);
   } else if (alu->op == nir_op_iadd && scalar_is_def(s1, &phi->def)) {
      step = s0;
      step_neg = false;
   } else {
      return false;
   }

   if (step.def->bit_size != bit_size ||
       (!nir_scalar_is_const(step) && !def_dominates_block(step.def, pre)))
      return false;

   if (nir_scalar_is_const(step) &&
       (nir_scalar_as_uint(step) & BITFIELD64_MASK(bit_size)) == 0)
      return false;

   *out_step = step;
   *out_step_neg = step_neg;
   return true;
}

static bool
is_trivial_const_factor(nir_scalar s, unsigned bit_size)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   uint64_t v = nir_scalar_as_uint(s) & BITFIELD64_MASK(bit_size);
   return v == 0 || v == 1;
}

struct sum_rec {
   nir_scalar val;
   nir_phi_instr *sum_phi;
   nir_def *sum_init;    /* preheader value, or NULL when statically 0 */
   bool is_sub;          /* true if loop does `sum -= val` */
   nir_phi_instr *w_phi; /* optional shared prefix accumulator `w += sum_phi` */
};

static nir_phi_instr *
create_zero_init_phi(nir_shader *shader, nir_block *pre, nir_block *hdr,
                     unsigned bit_size)
{
   nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
   nir_def *zero = nir_imm_intN_t(&b_pre, 0, bit_size);

   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, bit_size);
   nir_phi_instr_add_src(phi, pre, zero);
   nir_instr_insert(nir_before_block(hdr), &phi->instr);
   return phi;
}

static void
add_phi_latch_src(nir_phi_instr *phi, nir_block *body, nir_def *val)
{
   nir_phi_src *ps = nir_phi_instr_add_src(phi, body, val);
   list_addtail(&ps->src.use_link, &val->uses);
}

static void
invalidate_sum_phi(struct util_dynarray *sums, const nir_phi_instr *phi)
{
   util_dynarray_foreach(sums, struct sum_rec, rec) {
      if (rec->sum_phi == phi) {
         rec->sum_phi = NULL;
         rec->w_phi = NULL;
      }
   }
}

/* Pick the best companion `sum +/-= val` record matching `val` and `bit_size`.
 * When `allow_nonzero_init` is false, only zero-initialized sums qualify.
 * Prefers records that already have `w_phi` (when `prefer_w_phi`), then
 * zero-initialized additive sums to minimize exit reconstruction ALU. */
static struct sum_rec *
find_best_sum_rec(struct util_dynarray *sums, nir_scalar val,
                  unsigned bit_size, const nir_phi_instr *exclude_phi,
                  bool allow_nonzero_init, bool prefer_w_phi)
{
   struct sum_rec *best = NULL;
   int best_score = -1;

   util_dynarray_foreach(sums, struct sum_rec, rec) {
      if (!rec->sum_phi || rec->sum_phi == exclude_phi ||
          rec->sum_phi->def.bit_size != bit_size ||
          !nir_scalar_equal(rec->val, val))
         continue;
      if (!allow_nonzero_init && rec->sum_init != NULL)
         continue;

      int score = 0;
      if (prefer_w_phi && rec->w_phi != NULL)
         score += 8;
      if (rec->sum_init == NULL)
         score += 4;
      if (!rec->is_sub)
         score += 2;
      if (score > best_score) {
         best_score = score;
         best = rec;
      }
   }

   return best;
}

static nir_def *
emit_sum_delta(nir_builder *b_exit, const struct sum_rec *rec)
{
   nir_def *sum_exit = &rec->sum_phi->def;
   if (!rec->is_sub) {
      return rec->sum_init ? nir_isub(b_exit, sum_exit, rec->sum_init)
                           : sum_exit;
   } else {
      return rec->sum_init ? nir_isub(b_exit, rec->sum_init, sum_exit)
                           : nir_ineg(b_exit, sum_exit);
   }
}

static bool
factor_loop_mac_reductions(nir_shader *shader, nir_loop *loop)
{
   nir_block *hdr = NULL, *body = NULL, *exit_blk = NULL;
   if (!match_simple_top_tested_loop(loop, &hdr, &body, &exit_blk))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   bool progress = false;

   struct util_dynarray sums;
   util_dynarray_init(&sums, NULL);

   /* Record pre-existing 16/32-bit `sum += val` and `sum -= val` reductions
    * (with zero or non-zero preheader initializers). */
   nir_foreach_phi(phi, hdr) {
      const unsigned bit_size = phi->def.bit_size;
      if (phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
         continue;
      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
      if (!ps_pre || !ps_body)
         continue;
      nir_instr *ni = nir_def_instr(ps_body->src.ssa);
      if (ni->block != body || ni->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(ni);
      if ((alu->op != nir_op_iadd && alu->op != nir_op_isub) ||
          alu->def.num_components != 1)
         continue;

      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar val;
      bool is_sub;

      if (scalar_is_def(s0, &phi->def)) {
         val = s1;
         is_sub = (alu->op == nir_op_isub);
      } else if (alu->op == nir_op_iadd && scalar_is_def(s1, &phi->def)) {
         val = s0;
         is_sub = false;
      } else {
         continue;
      }

      if (val.def->bit_size != bit_size)
         continue;

      nir_def *sum_init = ps_pre->src.ssa;
      bool init_is_zero =
         nir_src_is_const(ps_pre->src) &&
         (nir_src_as_uint(ps_pre->src) & BITFIELD64_MASK(bit_size)) == 0;

      struct sum_rec rec = {
         .val = val,
         .sum_phi = phi,
         .sum_init = init_is_zero ? NULL : sum_init,
         .is_sub = is_sub,
         .w_phi = NULL,
      };
      util_dynarray_append(&sums, rec);
   }

   /* Step 1: Factor loop-invariant MAC (`acc +/-= inv * val`) and invariant
    * shift (`acc +/-= val << k`) reductions. */
   nir_foreach_phi_safe(acc_phi, hdr) {
      const unsigned bit_size = acc_phi->def.bit_size;
      if (acc_phi->def.num_components != 1 ||
          (bit_size != 16 && bit_size != 32))
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(acc_phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(acc_phi, body);
      if (!ps_pre || !ps_body)
         continue;

      nir_def *acc_init = ps_pre->src.ssa;
      nir_def *acc_next = ps_body->src.ssa;

      struct mac_update upd;
      if (!match_mac_update(acc_next, &acc_phi->def, body, &upd))
         continue;
      if (!def_only_used_by_phi(acc_next, acc_phi) ||
          !phi_only_used_by_update_and_outside(acc_phi, nir_def_instr(acc_next),
                                               loop, exit_blk))
         continue;

      nir_scalar inv = {0}, val = {0};
      bool is_shift = (upd.kind == MAC_KIND_SHL);

      if (!is_shift) {
         bool a_inv =
            nir_scalar_is_const(upd.a) || def_dominates_block(upd.a.def, pre);
         bool b_inv =
            nir_scalar_is_const(upd.b) || def_dominates_block(upd.b.def, pre);
         if (a_inv == b_inv)
            continue;

         inv = a_inv ? upd.a : upd.b;
         val = a_inv ? upd.b : upd.a;
         if (is_trivial_const_factor(inv, bit_size))
            continue;
      } else {
         if (nir_scalar_is_const(upd.a) ||
             def_dominates_block(upd.a.def, pre) ||
             (!nir_scalar_is_const(upd.b) &&
              !def_dominates_block(upd.b.def, pre)))
            continue;
         val = upd.a;
         inv = upd.b;
         if (nir_scalar_is_const(inv)) {
            unsigned k = nir_scalar_as_uint(inv) & (bit_size - 1);
            if (k == 0)
               continue;
         }
      }

      /* Reuse an existing sum_phi for `val` if available, else create one. */
      struct sum_rec *rec =
         find_best_sum_rec(&sums, val, bit_size, acc_phi, true, false);

      /* Small constant shifts (1..4) already fuse into single-instruction
       * imadshl_agx/imsubshl_agx, so only factor them when reusing an
       * existing companion `sum_phi` (eliminating a phi and in-loop op). */
      if (is_shift && !rec && nir_scalar_is_const(inv)) {
         unsigned k = nir_scalar_as_uint(inv) & (bit_size - 1);
         if (k <= 4)
            continue;
      }

      if (!rec) {
         nir_phi_instr *sum_phi =
            create_zero_init_phi(shader, pre, hdr, bit_size);
         nir_builder b_upd =
            nir_builder_at(nir_before_instr(nir_def_instr(acc_next)));
         nir_def *val_def = nir_channel(&b_upd, val.def, val.comp);
         nir_def *sum_next = nir_iadd(&b_upd, &sum_phi->def, val_def);
         add_phi_latch_src(sum_phi, body, sum_next);
         struct sum_rec new_rec = {
            .val = val,
            .sum_phi = sum_phi,
            .sum_init = NULL,
            .is_sub = false,
            .w_phi = NULL,
         };
         util_dynarray_append(&sums, new_rec);
         rec = util_dynarray_top_ptr(&sums, struct sum_rec);
      }

      nir_builder b_exit = nir_builder_at(nir_before_block_after_phis(exit_blk));
      nir_def *delta = emit_sum_delta(&b_exit, rec);
      nir_def *term;
      if (is_shift) {
         nir_def *sh_def =
            nir_scalar_is_const(inv)
               ? nir_imm_int(&b_exit, (uint32_t)nir_scalar_as_uint(inv))
               : nir_channel(&b_exit, inv.def, inv.comp);
         if (sh_def->bit_size != 32)
            sh_def = nir_u2u32(&b_exit, sh_def);
         term = nir_ishl(&b_exit, delta, sh_def);
      } else {
         nir_def *inv_def =
            nir_scalar_is_const(inv)
               ? nir_imm_intN_t(&b_exit, nir_scalar_as_uint(inv),
                                inv.def->bit_size)
               : nir_channel(&b_exit, inv.def, inv.comp);
         term = nir_imul(&b_exit, inv_def, delta);
      }
      nir_def *acc_out = upd.is_sub ? nir_isub(&b_exit, acc_init, term)
                                    : nir_iadd(&b_exit, acc_init, term);

      nir_foreach_use_including_if_safe(u, &acc_phi->def) {
         if (!nir_src_is_if(u) &&
             nir_src_use_instr(u) == nir_def_instr(acc_next))
            continue;
         nir_src_rewrite(u, acc_out);
      }

      invalidate_sum_phi(&sums, acc_phi);
      nir_instr_remove(nir_def_instr(acc_next));
      nir_instr_remove(&acc_phi->instr);
      progress = true;
   }

   /* Step 2: Strength-reduce linear-IV MAC reductions `m +/-= iv * val`
    * (with arbitrary loop-invariant step `iv +/-= step`) when a companion
    * `sum +/-= val` exists in `sums`. */
   if (util_dynarray_num_elements(&sums, struct sum_rec) > 0) {
      nir_foreach_phi_safe(m_phi, hdr) {
         const unsigned bit_size = m_phi->def.bit_size;
         if (m_phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;

         nir_phi_src *ps_pre = nir_phi_get_src_from_block(m_phi, pre);
         nir_phi_src *ps_body = nir_phi_get_src_from_block(m_phi, body);
         if (!ps_pre || !ps_body)
            continue;

         nir_def *m_init = ps_pre->src.ssa;
         nir_def *m_next = ps_body->src.ssa;

         struct mac_update upd;
         if (!match_mac_update(m_next, &m_phi->def, body, &upd) ||
             upd.kind != MAC_KIND_MUL)
            continue;
         if (!def_only_used_by_phi(m_next, m_phi) ||
             !phi_only_used_by_update_and_outside(m_phi, nir_def_instr(m_next),
                                                  loop, exit_blk))
            continue;

         const uint64_t mask = BITFIELD64_MASK(bit_size);
         nir_phi_instr *iv_phi = NULL;
         nir_scalar step = {0};
         bool step_neg = false;
         bool step_is_const = false;
         uint64_t eff_step_u = 0;
         bool step_is_pos_one = false;
         bool step_is_neg_one = false;
         struct sum_rec *rec = NULL;

         nir_scalar factors[2] = { upd.a, upd.b };
         for (unsigned side = 0; side < 2; ++side) {
            nir_scalar iv_cand = factors[side];
            nir_scalar val_cand = factors[1 - side];
            if (iv_cand.comp != 0 ||
                nir_def_instr(iv_cand.def)->type != nir_instr_type_phi ||
                nir_def_block(iv_cand.def) != hdr)
               continue;

            nir_phi_instr *cand_phi = nir_instr_as_phi(nir_def_instr(iv_cand.def));
            nir_scalar cand_step;
            bool cand_step_neg;
            if (!match_linear_iv(cand_phi, body, pre, &cand_step,
                                 &cand_step_neg))
               continue;

            bool cand_const = nir_scalar_is_const(cand_step);
            uint64_t cand_eff_u = 0;
            bool cand_pos_one = false;
            bool cand_neg_one = false;
            if (cand_const) {
               uint64_t su = nir_scalar_as_uint(cand_step) & mask;
               cand_eff_u = cand_step_neg ? ((-su) & mask) : su;
               cand_pos_one = (cand_eff_u == 1);
               cand_neg_one = (cand_eff_u == mask);
            }

            /* Non-zero sum_init requires knowing trip count N mod 2^B, which
             * is exact from (iv_exit - iv_init) when eff_step == +/-1. */
            const bool allow_nonzero = cand_pos_one || cand_neg_one;
            struct sum_rec *cand_rec = find_best_sum_rec(
               &sums, val_cand, bit_size, m_phi, allow_nonzero, true);
            if (!cand_rec)
               continue;

            iv_phi = cand_phi;
            step = cand_step;
            step_neg = cand_step_neg;
            step_is_const = cand_const;
            eff_step_u = cand_eff_u;
            step_is_pos_one = cand_pos_one;
            step_is_neg_one = cand_neg_one;
            rec = cand_rec;
            break;
         }

         if (!iv_phi || !rec)
            continue;

         /* Reuse or add prefix accumulator `w += sum_phi` at the TOP of body
          * (before the load of `val`), then reconstruct:
          *   M = (iv_exit - eff_step) * delta_N - eff_step * w_delta_N
          *   m_out = m_init +/- M. */
         nir_phi_instr *w_phi = rec->w_phi;
         if (!w_phi) {
            w_phi = create_zero_init_phi(shader, pre, hdr, bit_size);
            nir_builder b_top =
               nir_builder_at(nir_before_block_after_phis(body));
            nir_def *w_next = nir_iadd(&b_top, &w_phi->def, &rec->sum_phi->def);
            add_phi_latch_src(w_phi, body, w_next);
            rec->w_phi = w_phi;
         }

         nir_builder b_exit =
            nir_builder_at(nir_before_block_after_phis(exit_blk));
         nir_def *delta = emit_sum_delta(&b_exit, rec);

         nir_def *w_zero = &w_phi->def;
         if (rec->sum_init) {
            nir_def *iv_init = nir_phi_get_src_from_block(iv_phi, pre)->src.ssa;
            nir_def *trip = step_is_pos_one
                               ? nir_isub(&b_exit, &iv_phi->def, iv_init)
                               : nir_isub(&b_exit, iv_init, &iv_phi->def);
            w_zero =
               nir_isub(&b_exit, w_zero, nir_imul(&b_exit, trip, rec->sum_init));
         }
         nir_def *w_delta = rec->is_sub ? nir_ineg(&b_exit, w_zero) : w_zero;

         nir_def *last_iv;
         nir_def *step_def = NULL;
         if (step_is_const) {
            last_iv = nir_iadd(&b_exit, &iv_phi->def,
                               nir_imm_intN_t(&b_exit, (-eff_step_u) & mask,
                                              bit_size));
         } else {
            step_def = nir_channel(&b_exit, step.def, step.comp);
            last_iv = step_neg ? nir_iadd(&b_exit, &iv_phi->def, step_def)
                               : nir_isub(&b_exit, &iv_phi->def, step_def);
         }

         nir_def *prod = nir_imul(&b_exit, last_iv, delta);
         nir_def *m_sum;
         if (step_is_pos_one) {
            m_sum = nir_isub(&b_exit, prod, w_delta);
         } else if (step_is_neg_one) {
            m_sum = nir_iadd(&b_exit, prod, w_delta);
         } else if (step_is_const) {
            nir_def *scaled = nir_imul(
               &b_exit, w_delta, nir_imm_intN_t(&b_exit, eff_step_u, bit_size));
            m_sum = nir_isub(&b_exit, prod, scaled);
         } else {
            nir_def *scaled = nir_imul(&b_exit, step_def, w_delta);
            m_sum = step_neg ? nir_iadd(&b_exit, prod, scaled)
                             : nir_isub(&b_exit, prod, scaled);
         }

         nir_def *m_out = upd.is_sub ? nir_isub(&b_exit, m_init, m_sum)
                                     : nir_iadd(&b_exit, m_init, m_sum);

         nir_foreach_use_including_if_safe(u, &m_phi->def) {
            if (!nir_src_is_if(u) &&
                nir_src_use_instr(u) == nir_def_instr(m_next))
               continue;
            nir_src_rewrite(u, m_out);
         }

         invalidate_sum_phi(&sums, m_phi);
         nir_instr_remove(nir_def_instr(m_next));
         nir_instr_remove(&m_phi->instr);
         progress = true;
      }
   }

   util_dynarray_fini(&sums);
   return progress;
}

/*
 * After an Abel prefix-sum loop (`w += s; s += v`) is unrolled by N in {2, 4, 8},
 * the unrolled body contains a 2N-deep serial `iadd` recurrence:
 *   w_{k+1} = w_k + s_k, s_{k+1} = s_k + v_k   (k = 0 .. N - 1)
 *
 * Rewrite this exact modular (mod 2^B, B in {16, 32}) chain into a balanced tree:
 *   s_N = s_0 + sum_{k=0}^{N-1} v_k
 *   w_N = w_0 + N * s_0 + sum_{k=0}^{N-1} (N - 1 - k) * v_k
 *
 * This reduces the loop-carried critical path from 2N+1 serial adds to 1 add on
 * `s` and 2 adds on `w` (using single-instruction shifted adds on AGX/AGX3).
 */
static bool
is_scalar_iadd_in_block(nir_def *def, nir_block *blk, unsigned bit_size,
                        nir_scalar *s0, nir_scalar *s1)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != blk || instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_iadd || alu->def.num_components != 1 ||
       alu->def.bit_size != bit_size)
      return false;
   *s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   *s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   return true;
}

static bool
def_used_only_by(nir_def *def, nir_instr *u0, nir_instr *u1)
{
   nir_foreach_use_including_if(u, def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      if (ui != u0 && ui != u1)
         return false;
   }
   return true;
}

static bool
def_in_loop_used_only_by(nir_def *def, nir_loop *loop, nir_instr *allowed)
{
   nir_foreach_use_including_if(u, def) {
      nir_block *ub = nir_src_is_if(u)
                         ? nir_cf_node_as_block(
                              nir_cf_node_prev(&nir_src_use_if(u)->cf_node))
                         : nir_src_use_instr(u)->block;
      bool in_loop = false;
      for (nir_cf_node *n = ub->cf_node.parent; n; n = n->parent) {
         if (n == &loop->cf_node) {
            in_loop = true;
            break;
         }
      }
      if (!in_loop)
         continue;
      if (nir_src_is_if(u) || nir_src_use_instr(u) != allowed)
         return false;
   }
   return true;
}

static bool
reassoc_unrolled_abel_chain(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_num_preds(header) != 2 || nir_block_ends_in_jump(latch) ||
       nir_block_is_unreachable(header) || nir_block_is_unreachable(latch))
      return false;

   bool progress = false;
   nir_builder b = nir_builder_create(nir_cf_node_get_function(&loop->cf_node));

   nir_foreach_phi(w_phi, header) {
      const unsigned bit_size = w_phi->def.bit_size;
      if (w_phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
         continue;
      nir_phi_src *w_bs = nir_phi_get_src_from_block(w_phi, latch);
      if (!w_bs)
         continue;
      nir_def *w_back = w_bs->src.ssa;
      nir_block *blk = nir_def_block(w_back);
      if (blk != latch)
         continue;

      nir_scalar wa, wb;
      if (!is_scalar_iadd_in_block(w_back, blk, bit_size, &wa, &wb))
         continue;

      /* Find companion `s_phi` whose back-edge `s_back` shares `s_{N-1}` with
       * `w_back`. */
      nir_phi_instr *matched_s = NULL;
      nir_def *s_back = NULL;
      nir_scalar vals[8];
      unsigned steps = 0;

      nir_foreach_phi(s_phi, header) {
         if (s_phi == w_phi || s_phi->def.num_components != 1 ||
             s_phi->def.bit_size != bit_size)
            continue;
         nir_phi_src *s_bs = nir_phi_get_src_from_block(s_phi, latch);
         if (!s_bs)
            continue;
         nir_def *sb = s_bs->src.ssa;
         if (nir_def_block(sb) != blk)
            continue;

         nir_def *cur_w = w_back;
         nir_def *cur_s = sb;
         nir_scalar rev_vals[8];
         unsigned n = 0;
         bool ok = true;

         while (n < 8 && (cur_w != &w_phi->def || cur_s != &s_phi->def)) {
            nir_scalar w0, w1, s0, s1;
            if (!is_scalar_iadd_in_block(cur_w, blk, bit_size, &w0, &w1) ||
                !is_scalar_iadd_in_block(cur_s, blk, bit_size, &s0, &s1)) {
               ok = false;
               break;
            }
            /* Identify the shared `prev_s` operand between cur_w and cur_s. */
            nir_scalar prev_w, prev_s, v;
            if (nir_scalar_equal(w1, s0)) {
               prev_w = w0;
               prev_s = s0;
               v = s1;
            } else if (nir_scalar_equal(w1, s1)) {
               prev_w = w0;
               prev_s = s1;
               v = s0;
            } else if (nir_scalar_equal(w0, s0)) {
               prev_w = w1;
               prev_s = s0;
               v = s1;
            } else if (nir_scalar_equal(w0, s1)) {
               prev_w = w1;
               prev_s = s1;
               v = s0;
            } else {
               ok = false;
               break;
            }

            if (prev_w.def->num_components != 1 || prev_w.comp != 0 ||
                prev_s.def->num_components != 1 || prev_s.comp != 0) {
               ok = false;
               break;
            }

            /* Intermediate `prev_w` and `prev_s` must not escape unless they
             * are the header phis themselves. */
            if (prev_w.def != &w_phi->def &&
                !def_used_only_by(prev_w.def, nir_def_instr(cur_w), NULL)) {
               ok = false;
               break;
            }
            if (prev_s.def != &s_phi->def &&
                !def_used_only_by(prev_s.def, nir_def_instr(cur_w),
                                  nir_def_instr(cur_s))) {
               ok = false;
               break;
            }

            rev_vals[n++] = v;
            cur_w = prev_w.def;
            cur_s = prev_s.def;
         }

         if (ok && (n == 2 || n == 4 || n == 8) && cur_w == &w_phi->def &&
             cur_s == &s_phi->def &&
             def_in_loop_used_only_by(w_back, loop, &w_phi->instr) &&
             def_in_loop_used_only_by(sb, loop, &s_phi->instr)) {
            for (unsigned k = 0; k < n; ++k)
               vals[k] = rev_vals[n - 1 - k];
            matched_s = s_phi;
            s_back = sb;
            steps = n;
            break;
         }
      }

      if (!matched_s)
         continue;

      /* Place balanced tree at the end of `blk` (dominated by all vals[]). */
      b.cursor = nir_after_block_before_jump(blk);

      nir_def *v[8];
      for (unsigned k = 0; k < steps; ++k)
         v[k] = nir_channel(&b, vals[k].def, vals[k].comp);

      nir_def *s_chunk, *w_chunk;
      unsigned shift;
      if (steps == 2) {
         s_chunk = nir_iadd(&b, v[0], v[1]);
         w_chunk = v[0];
         shift = 1;
      } else {
         nir_def *a01 = nir_iadd(&b, v[0], v[1]);
         nir_def *a23 = nir_iadd(&b, v[2], v[3]);
         nir_def *sa = nir_iadd(&b, a01, a23);
         nir_def *w_a =
            nir_iadd(&b, nir_iadd(&b, v[0], v[2]), nir_ishl_imm(&b, a01, 1));

         if (steps == 4) {
            s_chunk = sa;
            w_chunk = w_a;
            shift = 2;
         } else {
            nir_def *b45 = nir_iadd(&b, v[4], v[5]);
            nir_def *b67 = nir_iadd(&b, v[6], v[7]);
            nir_def *sb = nir_iadd(&b, b45, b67);
            nir_def *w_b = nir_iadd(&b, nir_iadd(&b, v[4], v[6]),
                                    nir_ishl_imm(&b, b45, 1));
            s_chunk = nir_iadd(&b, sa, sb);
            w_chunk =
               nir_iadd(&b, nir_iadd(&b, w_a, w_b), nir_ishl_imm(&b, sa, 2));
            shift = 3;
         }
      }

      nir_def *w_new = nir_iadd(
         &b, nir_iadd(&b, &w_phi->def, nir_ishl_imm(&b, &matched_s->def, shift)),
         w_chunk);
      nir_def *s_new = nir_iadd(&b, &matched_s->def, s_chunk);

      nir_def_replace(w_back, w_new);
      nir_def_replace(s_back, s_new);
      progress = true;
   }

   return progress;
}

static bool
is_same_block_add_child(const nir_alu_src *src, const nir_block *blk)
{
   if (src->swizzle[0] != 0)
      return false;
   nir_def *def = src->src.ssa;
   nir_instr *instr = nir_def_instr(def);
   nir_alu_instr *child = NULL;
   return instr->block == blk && list_is_singular(&def->uses) &&
          is_scalar_iadd32_or_imad0(instr, &child);
}

static bool
loop_has_mac_or_add_candidate(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);

   /* 1. Candidate for hoist_loop_invariant_iadd_terms(): reaching >= 3 terms
    *    requires a direct-block scalar 32-bit iadd/imad0 with at least one
    *    single-use same-block iadd/imad0 child operand. */
   if (!nir_block_ends_in_jump(pre)) {
      foreach_list_typed(nir_cf_node, node, node, &loop->body) {
         if (node->type != nir_cf_node_block)
            continue;
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            nir_alu_instr *alu = NULL;
            if (!is_scalar_iadd32_or_imad0(instr, &alu))
               continue;
            if (alu->op == nir_op_iadd) {
               if (is_same_block_add_child(&alu->src[0], blk) ||
                   is_same_block_add_child(&alu->src[1], blk))
                  return true;
            } else if (is_same_block_add_child(&alu->src[2], blk)) {
               return true;
            }
         }
      }
   }

   /* 2. Candidate for factor_loop_mac_reductions(): simple top-tested loop
    *    with a scalar 16/32-bit header phi matching match_mac_update(). */
   nir_block *hdr = NULL, *body = NULL, *exit_blk = NULL;
   if (match_simple_top_tested_loop_structural(loop, &hdr, &body, &exit_blk)) {
      nir_foreach_phi(phi, hdr) {
         const unsigned bit_size = phi->def.bit_size;
         if (phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;
         nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
         nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
         if (!ps_pre || !ps_body)
            continue;
         struct mac_update upd;
         if (match_mac_update(ps_body->src.ssa, &phi->def, body, &upd))
            return true;
      }
   }

   /* 3. Candidate for reassoc_unrolled_abel_chain(): header with 2 preds,
    *    non-jumping latch, and a scalar 16/32-bit header phi whose latch iadd
    *    takes two same-bit-size scalar latch iadds (required for steps >= 2). */
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_num_preds(header) == 2 && !nir_block_ends_in_jump(latch)) {
      nir_foreach_phi(phi, header) {
         const unsigned bit_size = phi->def.bit_size;
         if (phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;
         nir_phi_src *bs = nir_phi_get_src_from_block(phi, latch);
         if (!bs)
            continue;
         nir_scalar wa, wb, tmp0, tmp1;
         if (is_scalar_iadd_in_block(bs->src.ssa, latch, bit_size, &wa, &wb) &&
             wa.comp == 0 && wb.comp == 0 &&
             is_scalar_iadd_in_block(wa.def, latch, bit_size, &tmp0, &tmp1) &&
             is_scalar_iadd_in_block(wb.def, latch, bit_size, &tmp0, &tmp1))
            return true;
      }
   }

   return false;
}

static bool
cf_list_has_loop_candidate(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop_has_mac_or_add_candidate(loop) ||
             cf_list_has_loop_candidate(&loop->body))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop_candidate(&nif->then_list) ||
             cf_list_has_loop_candidate(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
process_cf_list(nir_shader *shader, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(shader, &nif->then_list);
         progress |= process_cf_list(shader, &nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* Process inner loops first so hoisted invariant address terms
          * cascade cleanly out to enclosing loops. */
         progress |= process_cf_list(shader, &loop->body);
         progress |= hoist_loop_invariant_iadd_terms(loop);
         progress |= factor_loop_mac_reductions(shader, loop);
         progress |= reassoc_unrolled_abel_chain(loop);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

bool
agx_nir_opt_factor_loop_mac(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop_candidate(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      if (process_cf_list(shader, &impl->body)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
