/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Strength-reduce 8/16/32-bit signed integer division and modulo (idiv, imod,
 * irem) when the dividend, divisor, or both are provably nonnegative.
 *
 * Generic nir_lower_idiv lowers signed division by taking iabs of both
 * operands and applying sign fixups on the result. When an operand is known
 * to be nonnegative (via nir_unsigned_upper_bound <= SMAX, bounded global
 * invocation ID + base, nonnegative ALU expressions, bounded monotone loop
 * IVs, enclosing if guards, or preceding early-exit guards), we can drop its
 * iabs and simplify or eliminate the sign fixup:
 *
 * - nonneg_a && nonneg_b:
 *     idiv(a, b) -> udiv(a, b)
 *     imod(a, b) -> umod(a, b)
 *     irem(a, b) -> umod(a, b)
 * - nonneg_a && !nonneg_b:
 *     irem(a, b) -> umod(a, iabs(b))
 *     idiv(a, b) -> q = udiv(a, iabs(b)); bcsel(ilt(b, 0), ineg(q), q)
 *     imod(a, b) -> r = umod(a, iabs(b));
 *                   bcsel(ieq(r, 0), 0, iadd(r, bcsel(ilt(b, 0), b, 0)))
 * - !nonneg_a && nonneg_b (non-constant b, so nir_opt_idiv_const keeps consts):
 *     idiv(a, b) -> q = udiv(iabs(a), b); bcsel(ilt(a, 0), ineg(q), q)
 *     irem(a, b) -> r = umod(iabs(a), b); bcsel(ilt(a, 0), ineg(r), r)
 *     imod(a, b) -> r = umod(iabs(a), b);
 *                   bcsel(ilt(a, 0), bcsel(ieq(r, 0), 0, isub(b, r)), r)
 *
 * Every identity above is bit-exact over all 8/16/32-bit signed inputs with
 * b != 0, including INT_MIN (where two's-complement iabs(INT_MIN) == 2^(N-1)).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"

struct nonneg_ctx {
   nir_shader *shader;
   struct hash_table *range_ht;
   unsigned iv_depth;
};

static bool
supported_bit_size(unsigned bit_size)
{
   return bit_size == 8 || bit_size == 16 || bit_size == 32;
}

static int64_t
signed_max_for_bits(unsigned bit_size)
{
   return (1ll << (bit_size - 1)) - 1;
}

static uint64_t
sign_bit_for_bits(unsigned bit_size)
{
   return 1ull << (bit_size - 1);
}

static bool
scalar_equal(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   return a.def == b.def && a.comp == b.comp;
}

static bool
is_bounded_global_id_plus_base(const nir_shader *shader, nir_scalar s)
{
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_iadd)
      return false;

   const nir_shader_compiler_options *opt = shader->options;
   if (!opt)
      return false;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (!nir_scalar_is_intrinsic(a) || !nir_scalar_is_intrinsic(b))
      return false;

   nir_intrinsic_op opa = nir_scalar_intrinsic_op(a);
   nir_intrinsic_op opb = nir_scalar_intrinsic_op(b);
   if (opa == nir_intrinsic_load_base_global_invocation_id &&
       opb == nir_intrinsic_load_global_invocation_id) {
      nir_scalar tmp = a;
      a = b;
      b = tmp;
      opa = nir_scalar_intrinsic_op(a);
      opb = nir_scalar_intrinsic_op(b);
   }
   if (opa != nir_intrinsic_load_global_invocation_id ||
       opb != nir_intrinsic_load_base_global_invocation_id ||
       a.comp != b.comp || a.comp >= 3)
      return false;

   /* Vulkan guarantees baseGroup[c] + groupCount[c] <= maxComputeWorkGroupCount[c],
    * so the sum of local-relative global ID and base global ID stays within
    * max_workgroup_count[c] * max_wg_size[c] - 1. */
   const uint64_t max_groups = opt->max_workgroup_count[a.comp];
   if (!max_groups)
      return false;
   const uint64_t max_local =
      shader->info.workgroup_size_variable
         ? (opt->max_workgroup_invocations ? opt->max_workgroup_invocations
                                           : UINT16_MAX)
         : shader->info.workgroup_size[a.comp];
   return max_local > 0 && max_groups * max_local - 1 <= INT32_MAX;
}

static bool is_nonneg_at_block(struct nonneg_ctx *ctx, nir_scalar target,
                               nir_block *block);
static bool scalar_is_nonneg_expr(struct nonneg_ctx *ctx, nir_scalar s,
                                  unsigned depth);

typedef bool (*cond_predicate_fn)(struct nonneg_ctx *ctx, nir_scalar cond,
                                  nir_scalar target, bool truth,
                                  unsigned depth);

static bool
cf_list_unconditionally_jumps(struct exec_list *list, unsigned depth)
{
   if (exec_list_is_empty(list) || depth >= 8)
      return false;

   nir_cf_node *last =
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (last->type != nir_cf_node_block)
      return false;

   nir_block *blk = nir_cf_node_as_block(last);
   if (nir_block_ends_in_jump(blk))
      return true;

   if (!exec_list_is_empty(&blk->instr_list))
      return false;

   nir_cf_node *prev = nir_cf_node_prev(last);
   if (prev && prev->type == nir_cf_node_if) {
      nir_if *nif = nir_cf_node_as_if(prev);
      return cf_list_unconditionally_jumps(&nif->then_list, depth + 1) &&
             cf_list_unconditionally_jumps(&nif->else_list, depth + 1);
   }

   return false;
}

static bool
dominating_guard_implies(struct nonneg_ctx *ctx, nir_scalar target,
                         nir_block *block, cond_predicate_fn pred)
{
   for (nir_cf_node *node = &block->cf_node; node->parent; node = node->parent) {
      /* Preceding sibling early-exit ifs in the same CF list dominate node. */
      unsigned sibling_steps = 0;
      for (nir_cf_node *prev = nir_cf_node_prev(node);
           prev && sibling_steps < 32;
           prev = nir_cf_node_prev(prev), ++sibling_steps) {
         if (prev->type != nir_cf_node_if)
            continue;

         nir_if *prev_if = nir_cf_node_as_if(prev);
         bool then_exits = cf_list_unconditionally_jumps(&prev_if->then_list, 0);
         bool else_exits = cf_list_unconditionally_jumps(&prev_if->else_list, 0);
         if (then_exits == else_exits)
            continue;

         if (pred(ctx, nir_scalar_resolved(prev_if->condition.ssa, 0), target,
                  else_exits, 0))
            return true;
      }

      if (node->parent->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node->parent);
      bool in_then = false;
      bool in_else = false;
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list) {
         if (child == node) {
            in_then = true;
            break;
         }
      }
      if (!in_then) {
         foreach_list_typed(nir_cf_node, child, node, &nif->else_list) {
            if (child == node) {
               in_else = true;
               break;
            }
         }
      }
      if ((in_then || in_else) &&
          pred(ctx, nir_scalar_resolved(nif->condition.ssa, 0), target,
               in_then, 0))
         return true;
   }

   return false;
}

static bool
cond_implies_lt_smax(struct nonneg_ctx *ctx, nir_scalar cond, nir_scalar target,
                     bool truth, unsigned depth)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth >= 8 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_lt_smax(ctx, nir_scalar_chase_alu_src(cond, 0),
                                  target, !truth, depth + 1);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      return cond_implies_lt_smax(ctx, nir_scalar_chase_alu_src(cond, 0),
                                  target, truth, depth + 1) ||
             cond_implies_lt_smax(ctx, nir_scalar_chase_alu_src(cond, 1),
                                  target, truth, depth + 1);
   }

   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   const unsigned bit_size = target.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != bit_size || s1.def->bit_size != bit_size)
      return false;

   const int64_t smax = signed_max_for_bits(bit_size);

   switch (op) {
   case nir_op_ilt:
      if (truth) {
         if (scalar_equal(s0, target))
            return true;
      } else {
         if (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
             nir_scalar_as_int(s0) < smax)
            return true;
      }
      return false;

   case nir_op_ige:
      if (!truth) {
         if (scalar_equal(s0, target))
            return true;
      } else {
         if (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
             nir_scalar_as_int(s0) < smax)
            return true;
      }
      return false;

   case nir_op_ult:
      if (truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) &&
               nir_scalar_as_uint(s1) <= (uint64_t)smax) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
             nir_scalar_as_uint(s0) < (uint64_t)smax)
            return true;
      }
      return false;

   case nir_op_uge:
      if (!truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) &&
               nir_scalar_as_uint(s1) <= (uint64_t)smax) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
             nir_scalar_as_uint(s0) < (uint64_t)smax)
            return true;
      }
      return false;

   case nir_op_ieq:
      if (truth) {
         return (scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
                 nir_scalar_as_int(s1) < smax) ||
                (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
                 nir_scalar_as_int(s0) < smax);
      } else {
         return (scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
                 nir_scalar_as_int(s1) == smax) ||
                (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
                 nir_scalar_as_int(s0) == smax);
      }

   case nir_op_ine:
      if (!truth) {
         return (scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
                 nir_scalar_as_int(s1) < smax) ||
                (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
                 nir_scalar_as_int(s0) < smax);
      } else {
         return (scalar_equal(s0, target) && nir_scalar_is_const(s1) &&
                 nir_scalar_as_int(s1) == smax) ||
                (scalar_equal(s1, target) && nir_scalar_is_const(s0) &&
                 nir_scalar_as_int(s0) == smax);
      }

   default:
      return false;
   }
}

static bool
is_nonneg_loop_iv(struct nonneg_ctx *ctx, nir_scalar s)
{
   if (ctx->iv_depth >= 4 || !nir_def_is_phi(s.def) ||
       s.def->num_components != 1)
      return false;

   nir_phi_instr *phi = nir_def_as_phi(s.def);
   nir_block *header = phi->instr.block;
   if (header->cf_node.parent->type != nir_cf_node_loop)
      return false;

   nir_loop *loop = nir_cf_node_as_loop(header->cf_node.parent);
   if (header != nir_loop_first_block(loop) || nir_block_num_preds(header) != 2)
      return false;

   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_def *init = NULL;
   nir_def *next = NULL;
   nir_block *latch = NULL;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == preheader) {
         init = src->src.ssa;
      } else {
         next = src->src.ssa;
         latch = src->pred;
      }
   }

   if (!init || !next || !latch)
      return false;

   nir_scalar next_s = nir_scalar_resolved(next, 0);
   if (!nir_scalar_is_alu(next_s) || nir_scalar_alu_op(next_s) != nir_op_iadd)
      return false;

   nir_alu_instr *add = nir_scalar_as_alu(next_s);
   nir_scalar a0 = nir_scalar_chase_alu_src(next_s, 0);
   nir_scalar a1 = nir_scalar_chase_alu_src(next_s, 1);
   nir_scalar step;
   if (scalar_equal(a0, s))
      step = nir_scalar_chase_movs(a1);
   else if (scalar_equal(a1, s))
      step = nir_scalar_chase_movs(a0);
   else
      return false;

   ctx->iv_depth++;
   bool ok = false;
   nir_scalar init_s = nir_scalar_resolved(init, 0);
   if (is_nonneg_at_block(ctx, init_s, preheader)) {
      if (add->no_signed_wrap && is_nonneg_at_block(ctx, step, latch)) {
         ok = true;
      } else if (nir_scalar_is_const(step) && nir_scalar_as_int(step) == 1 &&
                 dominating_guard_implies(ctx, s, latch,
                                          cond_implies_lt_smax)) {
         /* Starting >= 0 and stepping by +1 only when phi < X <= SMAX keeps
          * phi within [0, SMAX] on every iteration without signed wrap. */
         ok = true;
      }
   }
   ctx->iv_depth--;
   return ok;
}

static bool
scalar_is_nonneg_expr(struct nonneg_ctx *ctx, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (!supported_bit_size(s.def->bit_size))
      return false;

   if (nir_unsigned_upper_bound(ctx->shader, ctx->range_ht, s) <=
       (uint64_t)signed_max_for_bits(s.def->bit_size))
      return true;

   if (is_bounded_global_id_plus_base(ctx->shader, s))
      return true;

   if (depth >= 6)
      return false;

   if (nir_def_is_phi(s.def))
      return is_nonneg_loop_iv(ctx, s);

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_imax:
   case nir_op_iand:
   case nir_op_umod:
      return scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 0),
                                   depth + 1) ||
             scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 1),
                                   depth + 1);
   case nir_op_imin:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_idiv:
      return scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 0),
                                   depth + 1) &&
             scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 1),
                                   depth + 1);
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_udiv:
   case nir_op_irem:
      return scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 0),
                                   depth + 1);
   case nir_op_imod:
      return scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 1),
                                   depth + 1);
   case nir_op_iadd:
   case nir_op_imul:
      return nir_scalar_as_alu(s)->no_signed_wrap &&
             scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 0),
                                   depth + 1) &&
             scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 1),
                                   depth + 1);
   case nir_op_i2i16:
   case nir_op_i2i32: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      return s0.def->bit_size < s.def->bit_size &&
             scalar_is_nonneg_expr(ctx, s0, depth + 1);
   }
   case nir_op_bcsel:
      return scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 1),
                                   depth + 1) &&
             scalar_is_nonneg_expr(ctx, nir_scalar_chase_alu_src(s, 2),
                                   depth + 1);
   default:
      return false;
   }
}

static bool
cond_implies_nonneg(struct nonneg_ctx *ctx, nir_scalar cond, nir_scalar target,
                    bool truth, unsigned depth)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth >= 8 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 0), target,
                                 !truth, depth + 1);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      return cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 0), target,
                                 truth, depth + 1) ||
             cond_implies_nonneg(ctx, nir_scalar_chase_alu_src(cond, 1), target,
                                 truth, depth + 1);
   }

   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   const unsigned bit_size = target.def->bit_size;
   if (!supported_bit_size(bit_size))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != bit_size || s1.def->bit_size != bit_size)
      return false;

   const uint64_t sign_bit = sign_bit_for_bits(bit_size);

   switch (op) {
   case nir_op_ige:
      if (truth) {
         if (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0))
            return true;
      } else {
         if (scalar_equal(s1, target) &&
             ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
              scalar_is_nonneg_expr(ctx, s0, 0)))
            return true;
      }
      return false;

   case nir_op_ilt:
      if (!truth) {
         if (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0))
            return true;
      } else {
         if (scalar_equal(s1, target) &&
             ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
              scalar_is_nonneg_expr(ctx, s0, 0)))
            return true;
      }
      return false;

   case nir_op_ult:
      if (truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= sign_bit) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0))
            return true;
      }
      return false;

   case nir_op_uge:
      if (!truth) {
         if (scalar_equal(s0, target) &&
             ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= sign_bit) ||
              scalar_is_nonneg_expr(ctx, s1, 0)))
            return true;
      } else {
         if (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0))
            return true;
      }
      return false;

   case nir_op_ieq:
      if (!truth)
         return false;
      return (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0)) ||
             (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0));

   case nir_op_ine:
      if (truth)
         return false;
      return (scalar_equal(s0, target) && scalar_is_nonneg_expr(ctx, s1, 0)) ||
             (scalar_equal(s1, target) && scalar_is_nonneg_expr(ctx, s0, 0));

   default:
      return false;
   }
}

static bool
is_nonneg_at_block(struct nonneg_ctx *ctx, nir_scalar target, nir_block *block)
{
   target = nir_scalar_chase_movs(target);
   if (scalar_is_nonneg_expr(ctx, target, 0))
      return true;

   return dominating_guard_implies(ctx, target, block, cond_implies_nonneg);
}

static bool
opt_nonneg_idiv_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct nonneg_ctx *ctx = data;
   const unsigned bit_size = alu->def.bit_size;

   if (!supported_bit_size(bit_size) || alu->def.num_components != 1)
      return false;

   const nir_op op = alu->op;
   if (op != nir_op_idiv && op != nir_op_imod && op != nir_op_irem)
      return false;

   if (!ctx->range_ht)
      ctx->range_ht = _mesa_pointer_hash_table_create(NULL);

   nir_scalar sa = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar sb = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_block *block = alu->instr.block;

   const bool nonneg_a = is_nonneg_at_block(ctx, sa, block);
   const bool nonneg_b = is_nonneg_at_block(ctx, sb, block);
   if (!nonneg_a && !nonneg_b)
      return false;

   /* For 8/16-bit, nir_lower_idiv's convert_instr_small() lowers signed
    * idiv/irem directly via float with no iabs or sign fixup; only both-nonneg
    * rewrites (which drop imod's epilogue and unlock unsigned constant/uniform
    * lowering) are profitable. */
   if (bit_size < 32 && !(nonneg_a && nonneg_b))
      return false;

   /* Keep constant-divisor signed division with unknown-sign dividend for
    * nir_opt_idiv_const, which emits tighter signed magic-multiply sequences. */
   if (!nonneg_a && nir_scalar_is_const(sb))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *d = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *res = NULL;

   if (nonneg_a && nonneg_b) {
      res = (op == nir_op_idiv) ? nir_udiv(b, a, d) : nir_umod(b, a, d);
   } else if (nonneg_a) {
      nir_def *abs_d = nir_iabs(b, d);
      if (op == nir_op_irem) {
         res = nir_umod(b, a, abs_d);
      } else {
         nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
         if (op == nir_op_idiv) {
            nir_def *q = nir_udiv(b, a, abs_d);
            res = nir_bcsel(b, nir_ilt(b, d, zero), nir_ineg(b, q), q);
         } else {
            nir_def *r = nir_umod(b, a, abs_d);
            nir_def *neg_adj = nir_bcsel(b, nir_ilt(b, d, zero), d, zero);
            res =
               nir_bcsel(b, nir_ieq(b, r, zero), zero, nir_iadd(b, r, neg_adj));
         }
      }
   } else {
      nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
      nir_def *abs_a = nir_iabs(b, a);
      nir_def *neg_a = nir_ilt(b, a, zero);
      if (op == nir_op_idiv) {
         nir_def *q = nir_udiv(b, abs_a, d);
         res = nir_bcsel(b, neg_a, nir_ineg(b, q), q);
      } else if (op == nir_op_irem) {
         nir_def *r = nir_umod(b, abs_a, d);
         res = nir_bcsel(b, neg_a, nir_ineg(b, r), r);
      } else {
         nir_def *r = nir_umod(b, abs_a, d);
         nir_def *neg_r =
            nir_bcsel(b, nir_ieq(b, r, zero), zero, nir_isub(b, d, r));
         res = nir_bcsel(b, neg_a, neg_r, r);
      }
   }

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_opt_nonneg_idiv(nir_shader *shader)
{
   struct nonneg_ctx ctx = {
      .shader = shader,
   };

   bool progress = nir_shader_alu_pass(shader, opt_nonneg_idiv_instr,
                                       nir_metadata_control_flow, &ctx);

   if (ctx.range_ht)
      _mesa_hash_table_destroy(ctx.range_ht, NULL);
   return progress;
}
