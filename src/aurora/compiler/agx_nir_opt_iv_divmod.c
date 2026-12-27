/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Strength-reduce `idiv`/`imod` of a 0-based unit-stepped loop induction
 * variable by a loop-invariant runtime divisor into a running (quotient,
 * remainder) phi recurrence, eliminating integer division from hot loops.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

static bool
def_dominates_preheader(nir_def *def, nir_loop *loop)
{
   nir_block *preheader = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(preheader) ||
       nir_block_is_unreachable(preheader))
      return false;
   return nir_block_dominates(nir_def_block(def), preheader);
}

/* Match `load_root_agx` + optional 64-bit constant offset. */
static bool
match_root_const_addr(nir_scalar addr, uint64_t *off_out)
{
   addr = nir_scalar_chase_movs(addr);
   if (addr.def->bit_size != 64 || addr.comp != 0)
      return false;

   uint64_t off = 0;
   if (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(addr, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(addr, 1));
      if (nir_scalar_is_const(s1)) {
         off = nir_scalar_as_uint(s1);
         addr = s0;
      } else if (nir_scalar_is_const(s0)) {
         off = nir_scalar_as_uint(s0);
         addr = s1;
      } else {
         return false;
      }
   }

   if (nir_def_instr(addr.def)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *root = nir_instr_as_intrinsic(nir_def_instr(addr.def));
   if (root->intrinsic != nir_intrinsic_load_root_agx)
      return false;

   if (off_out)
      *off_out = off;
   return true;
}

/* True if `s` is a constant-offset push-constant, root-table, or preamble load
 * (always loop-invariant and safe to hoist to a loop preheader). */
static bool
is_invariant_uniform_load(nir_scalar s, nir_intrinsic_op *op_out,
                          uint64_t *key_out)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 ||
       nir_def_instr(s.def)->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
   if (intr->intrinsic == nir_intrinsic_load_push_constant) {
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
         return false;
      nir_scalar off = nir_scalar_resolved(intr->src[0].ssa, 0);
      if (!nir_scalar_is_const(off))
         return false;
      if (op_out)
         *op_out = intr->intrinsic;
      if (key_out)
         *key_out = (uint64_t)nir_intrinsic_base(intr) +
                    nir_scalar_as_uint(off) + (uint64_t)s.comp * 4;
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_preamble) {
      if (op_out)
         *op_out = intr->intrinsic;
      if (key_out)
         *key_out = (uint64_t)nir_intrinsic_base(intr) + (uint64_t)s.comp * 2;
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_global_constant) {
      enum gl_access_qualifier acc = nir_intrinsic_access(intr);
      if (!(acc & ACCESS_CAN_SPECULATE) ||
          (acc & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
         return false;
      uint64_t off = 0;
      if (!match_root_const_addr(nir_scalar_resolved(intr->src[0].ssa, 0),
                                 &off))
         return false;
      if (op_out)
         *op_out = intr->intrinsic;
      if (key_out)
         *key_out = off + (uint64_t)s.comp * 4;
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_num_workgroups ||
       intr->intrinsic == nir_intrinsic_load_workgroup_size ||
       intr->intrinsic == nir_intrinsic_load_ray_launch_size) {
      if (op_out)
         *op_out = intr->intrinsic;
      if (key_out)
         *key_out = s.comp;
      return true;
   }
   return false;
}

static bool
scalar_loop_invariant(nir_scalar s, nir_loop *loop, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || def_dominates_preheader(s.def, loop) ||
       is_invariant_uniform_load(s, NULL, NULL))
      return true;
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_alu_instr *alu = nir_def_as_alu(s.def);
   const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < nsrcs; ++i) {
      if (nir_op_infos[alu->op].input_sizes[i] > 1)
         return false;
      if (!scalar_loop_invariant(nir_scalar_chase_alu_src(s, i), loop,
                                 depth - 1))
         return false;
   }
   return true;
}

static bool
divisor_is_hoistable(nir_scalar s, nir_loop *loop, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || def_dominates_preheader(s.def, loop) ||
       is_invariant_uniform_load(s, NULL, NULL))
      return true;
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_alu_instr *alu = nir_def_as_alu(s.def);
   switch (alu->op) {
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_ineg:
   case nir_op_iabs:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_bcsel:
   case nir_op_u2u32:
   case nir_op_i2i32:
   case nir_op_b2i32:
      break;
   default:
      return false;
   }

   const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
   if (nsrcs == 0 || nsrcs > 3)
      return false;
   for (unsigned i = 0; i < nsrcs; ++i) {
      if (nir_op_infos[alu->op].input_sizes[i] > 1)
         return false;
      if (!divisor_is_hoistable(nir_scalar_chase_alu_src(s, i), loop,
                                depth - 1))
         return false;
   }
   return true;
}

static bool
same_divisor(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (a.def == b.def && a.comp == b.comp)
      return true;
   nir_intrinsic_op op_a, op_b;
   uint64_t key_a, key_b;
   if (is_invariant_uniform_load(a, &op_a, &key_a) &&
       is_invariant_uniform_load(b, &op_b, &key_b))
      return op_a == op_b && key_a == key_b;
   return false;
}

static nir_def *
materialize_divisor_in_preheader(nir_builder *b_pre, nir_scalar div,
                                 nir_loop *loop)
{
   div = nir_scalar_chase_movs(div);
   if (nir_scalar_is_const(div))
      return nir_imm_intN_t(b_pre, nir_scalar_as_uint(div), div.def->bit_size);
   if (def_dominates_preheader(div.def, loop))
      return nir_channel(b_pre, div.def, div.comp);

   if (nir_scalar_is_alu(div)) {
      nir_alu_instr *alu = nir_def_as_alu(div.def);
      const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      nir_def *srcs[3] = {NULL, NULL, NULL};
      for (unsigned i = 0; i < nsrcs; ++i) {
         srcs[i] = materialize_divisor_in_preheader(
            b_pre, nir_scalar_chase_alu_src(div, i), loop);
      }
      if (nsrcs == 1)
         return nir_build_alu1(b_pre, alu->op, srcs[0]);
      if (nsrcs == 2)
         return nir_build_alu2(b_pre, alu->op, srcs[0], srcs[1]);
      return nir_build_alu3(b_pre, alu->op, srcs[0], srcs[1], srcs[2]);
   }

   nir_intrinsic_instr *orig = nir_instr_as_intrinsic(nir_def_instr(div.def));
   if (orig->intrinsic == nir_intrinsic_load_num_workgroups)
      return nir_channel(b_pre, nir_load_num_workgroups(b_pre), div.comp);
   if (orig->intrinsic == nir_intrinsic_load_workgroup_size)
      return nir_channel(b_pre, nir_load_workgroup_size(b_pre), div.comp);
   if (orig->intrinsic == nir_intrinsic_load_ray_launch_size)
      return nir_channel(b_pre, nir_load_ray_launch_size(b_pre), div.comp);
   if (orig->intrinsic == nir_intrinsic_load_push_constant) {
      nir_scalar off = nir_scalar_resolved(orig->src[0].ssa, 0);
      nir_def *ld = nir_load_push_constant(
         b_pre, orig->def.num_components, orig->def.bit_size,
         nir_imm_int(b_pre, nir_scalar_as_uint(off)),
         .base = nir_intrinsic_base(orig), .range = nir_intrinsic_range(orig));
      return nir_channel(b_pre, ld, div.comp);
   }
   if (orig->intrinsic == nir_intrinsic_load_global_constant) {
      uint64_t off = 0;
      bool ok =
         match_root_const_addr(nir_scalar_resolved(orig->src[0].ssa, 0), &off);
      assert(ok);
      (void)ok;
      nir_def *addr = nir_iadd_imm(b_pre, nir_load_root_agx(b_pre), off);
      nir_def *ld = nir_load_global_constant(
         b_pre, orig->def.num_components, orig->def.bit_size, addr,
         .access = nir_intrinsic_access(orig),
         .align_mul = nir_intrinsic_align_mul(orig),
         .align_offset = nir_intrinsic_align_offset(orig));
      return nir_channel(b_pre, ld, div.comp);
   }
   assert(orig->intrinsic == nir_intrinsic_load_preamble);
   nir_def *ld = nir_load_preamble(b_pre, orig->def.num_components,
                                   orig->def.bit_size,
                                   .base = nir_intrinsic_base(orig));
   return nir_channel(b_pre, ld, div.comp);
}

static bool
scalar_equal_pair(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   return a.def == b.def && a.comp == b.comp;
}

static struct hash_table *
get_range_ht(struct hash_table **range_ht)
{
   if (!*range_ht)
      *range_ht = _mesa_pointer_hash_table_create(NULL);
   return *range_ht;
}

static bool
cond_implies_nonneg(nir_shader *shader, struct hash_table **range_ht,
                    nir_scalar cond, nir_scalar target, bool truth,
                    unsigned depth)
{
   cond = nir_scalar_chase_movs(cond);
   if (depth == 0 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return cond_implies_nonneg(shader, range_ht,
                                 nir_scalar_chase_alu_src(cond, 0), target,
                                 !truth, depth - 1);
   }
   if ((truth && op == nir_op_iand) || (!truth && op == nir_op_ior)) {
      return cond_implies_nonneg(shader, range_ht,
                                 nir_scalar_chase_alu_src(cond, 0), target,
                                 truth, depth - 1) ||
             cond_implies_nonneg(shader, range_ht,
                                 nir_scalar_chase_alu_src(cond, 1), target,
                                 truth, depth - 1);
   }

   if (nir_op_infos[op].num_inputs != 2 ||
       nir_op_infos[op].input_sizes[0] > 1 ||
       nir_op_infos[op].input_sizes[1] > 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return false;

   switch (op) {
   case nir_op_ige:
      /* truth: s0 >= s1; !truth: s0 < s1 (s1 > s0) */
      if (truth && scalar_equal_pair(s0, target) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_int(s1) >= 0) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s1) <=
              INT32_MAX))
         return true;
      if (!truth && scalar_equal_pair(s1, target) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s0) <=
              INT32_MAX))
         return true;
      return false;

   case nir_op_ilt:
      /* truth: s0 < s1 (s1 > s0); !truth: s0 >= s1 */
      if (truth && scalar_equal_pair(s1, target) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= -1) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s0) <=
              INT32_MAX))
         return true;
      if (!truth && scalar_equal_pair(s0, target) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_int(s1) >= 0) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s1) <=
              INT32_MAX))
         return true;
      return false;

   case nir_op_ult:
      if (truth && scalar_equal_pair(s0, target) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= 0x80000000u) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s1) <=
              INT32_MAX))
         return true;
      return false;

   case nir_op_uge:
      if (!truth && scalar_equal_pair(s0, target) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) <= 0x80000000u) ||
           nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s1) <=
              INT32_MAX))
         return true;
      return false;

   case nir_op_ieq:
   case nir_op_ine: {
      const bool is_eq = (op == nir_op_ieq) ? truth : !truth;
      if (!is_eq)
         return false;
      return (scalar_equal_pair(s0, target) &&
              nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s1) <=
                 INT32_MAX) ||
             (scalar_equal_pair(s1, target) &&
              nir_unsigned_upper_bound(shader, get_range_ht(range_ht), s0) <=
                 INT32_MAX);
   }

   default:
      return false;
   }
}

/* True when a dominating `if` guard or range analysis proves 32-bit `target`
 * is nonnegative (0 <= target <= INT32_MAX) at `block`. */
static bool
divisor_is_known_nonneg(nir_shader *shader, struct hash_table **range_ht,
                        nir_scalar target, nir_block *block)
{
   target = nir_scalar_chase_movs(target);
   if (target.def->bit_size != 32)
      return false;
   if (nir_unsigned_upper_bound(shader, get_range_ht(range_ht), target) <=
       INT32_MAX)
      return true;

   for (nir_cf_node *node = &block->cf_node; node->parent; node = node->parent) {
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
      if (!in_then && !in_else)
         continue;
      if (cond_implies_nonneg(shader, range_ht,
                              nir_scalar_resolved(nif->condition.ssa, 0),
                              target, in_then, 6))
         return true;
   }
   return false;
}

static void
collect_loops_rec(struct exec_list *list, struct util_dynarray *loops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         collect_loops_rec(&nif->then_list, loops);
         collect_loops_rec(&nif->else_list, loops);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         collect_loops_rec(&loop->body, loops);
         util_dynarray_append(loops, loop);
         break;
      }
      default:
         break;
      }
   }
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

struct unit_iv_loop {
   nir_loop *loop;
   nir_block *preheader;
   nir_block *header;
   nir_block *latch;
   nir_phi_instr *iv;
   nir_scalar init;
   nir_scalar bound;
   bool init_is_zero;
   bool is_unsigned_cmp;
   bool bottom_tested;
};

/* Match a loop with a single back edge (header has exactly 2 predecessors:
 * preheader and latch), a single top exit `if (iv >= bound) break` (or
 * `if (!(iv < bound)) break`) or rotated bottom exit `if (iv_next >= bound)
 * break` (or `if (!(iv_next < bound)) break`) (signed or unsigned), and a
 * 32-bit header phi `iv` initialized to a non-wrapping start value (0 or a
 * preheader-dominating value) and incremented by +1 on the back edge. */
static bool
match_unit_loop(nir_shader *shader, struct hash_table **range_ht,
                nir_loop *loop, struct unit_iv_loop *out)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_ends_in_jump(preheader) ||
       nir_block_is_unreachable(preheader) ||
       nir_block_ends_in_jump(header) ||
       nir_block_is_unreachable(header) ||
       nir_block_ends_in_jump(latch) ||
       nir_block_is_unreachable(latch) ||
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
          op != nir_op_ult && op != nir_op_uge)
         continue;

      const bool is_unsigned_cmp = (op == nir_op_ult || op == nir_op_uge);
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (lhs.def->bit_size != 32 || rhs.def->bit_size != 32)
         continue;

      /* We need continue condition `tested < bound` (i.e. break on
       * `tested >= bound`).
       * - break_when_true && ige/uge: break on lhs >= rhs -> tested = lhs, bound = rhs
       * - !break_when_true && ilt/ult: continue on lhs < rhs -> tested = lhs, bound = rhs
       */
      const bool want_ge = break_when_true;
      const bool is_ge = (op == nir_op_ige || op == nir_op_uge);
      if (want_ge != is_ge)
         continue;

      nir_phi_instr *iv = NULL;
      if (!bottom) {
         if (lhs.comp != 0 || nir_def_instr(lhs.def)->type != nir_instr_type_phi)
            continue;
         iv = nir_instr_as_phi(nir_def_instr(lhs.def));
      } else {
         /* Bottom-tested loop compares `iv_next = iv + 1` against `bound`. */
         if (lhs.comp != 0 || !nir_scalar_is_alu(lhs) ||
             nir_scalar_alu_op(lhs) != nir_op_iadd)
            continue;
         nir_scalar a0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lhs, 0));
         nir_scalar a1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lhs, 1));
         if (a0.comp == 0 && nir_def_instr(a0.def)->type == nir_instr_type_phi &&
             nir_scalar_is_const(a1) && nir_scalar_as_uint(a1) == 1) {
            iv = nir_instr_as_phi(nir_def_instr(a0.def));
         } else if (a1.comp == 0 && nir_def_instr(a1.def)->type == nir_instr_type_phi &&
                    nir_scalar_is_const(a0) && nir_scalar_as_uint(a0) == 1) {
            iv = nir_instr_as_phi(nir_def_instr(a1.def));
         } else {
            continue;
         }
      }

      if (iv->instr.block != header || iv->def.num_components != 1 ||
          iv->def.bit_size != 32)
         continue;

      nir_phi_src *init_src = nir_phi_get_src_from_block(iv, preheader);
      nir_phi_src *back_src = nir_phi_get_src_from_block(iv, latch);
      if (!init_src || !back_src)
         continue;

      nir_scalar init_s = nir_scalar_resolved(init_src->src.ssa, 0);
      const bool init_is_zero =
         nir_scalar_is_const(init_s) && nir_scalar_as_uint(init_s) == 0;
      if (!init_is_zero) {
         if (!def_dominates_preheader(init_s.def, loop))
            continue;
         if (!is_unsigned_cmp) {
            if (!divisor_is_known_nonneg(shader, range_ht, init_s, preheader))
               continue;
            if (bottom &&
                nir_unsigned_upper_bound(shader, get_range_ht(range_ht),
                                         init_s) >= INT32_MAX)
               continue;
         } else if (bottom &&
                    nir_unsigned_upper_bound(shader, get_range_ht(range_ht),
                                             init_s) >= UINT32_MAX) {
            continue;
         }
      }

      /* Verify back_src == iv + 1 (and matches lhs for bottom-tested loops). */
      nir_scalar back_s = nir_scalar_resolved(back_src->src.ssa, 0);
      if (bottom && (back_s.def != lhs.def || back_s.comp != lhs.comp))
         continue;
      if (!nir_scalar_is_alu(back_s) || nir_scalar_alu_op(back_s) != nir_op_iadd)
         continue;
      nir_scalar a0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(back_s, 0));
      nir_scalar a1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(back_s, 1));
      const bool step_ok =
         (a0.def == &iv->def && a0.comp == 0 &&
          nir_scalar_is_const(a1) && nir_scalar_as_uint(a1) == 1) ||
         (a1.def == &iv->def && a1.comp == 0 &&
          nir_scalar_is_const(a0) && nir_scalar_as_uint(a0) == 1);
      if (!step_ok)
         continue;

      if (!scalar_loop_invariant(rhs, loop, 8))
         continue;

      *out = (struct unit_iv_loop){
         .loop = loop,
         .preheader = preheader,
         .header = header,
         .latch = latch,
         .iv = iv,
         .init = init_s,
         .bound = rhs,
         .init_is_zero = init_is_zero,
         .is_unsigned_cmp = is_unsigned_cmp,
         .bottom_tested = bottom,
      };
      return true;
   }

   return false;
}

/* --- Pass 2: Unit-stepped IV div/mod strength reduction --- */

struct divmod_group {
   nir_scalar divisor;
   bool is_unsigned;
   bool needs_q;
   nir_phi_instr *q_phi;
   nir_phi_instr *r_phi;
   nir_def *d_def;
   nir_def *d_neg; /* NULL when unsigned or divisor provably >= 0 */
   nir_def *zero;
};

static bool
loop_has_int32_divmod(nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;
         switch (alu->op) {
         case nir_op_udiv:
         case nir_op_umod:
         case nir_op_idiv:
         case nir_op_imod:
         case nir_op_irem:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

static bool
cf_list_has_loop_with_int32_divmod(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop_with_int32_divmod(&nif->then_list) ||
             cf_list_has_loop_with_int32_divmod(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         if (loop_has_int32_divmod(nir_cf_node_as_loop(node)))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_iv_divmod(nir_shader *shader)
{
   bool any = false;
   struct hash_table *range_ht = NULL;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop_with_int32_divmod(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      struct util_dynarray loops;
      util_dynarray_init(&loops, NULL);
      collect_loops_rec(&impl->body, &loops);

      if (util_dynarray_num_elements(&loops, nir_loop *) == 0) {
         util_dynarray_fini(&loops);
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);
      if (range_ht)
         _mesa_hash_table_clear(range_ht, NULL);
      bool progress = false;

      util_dynarray_foreach(&loops, nir_loop *, lp) {
         struct unit_iv_loop ul;
         if (!match_unit_loop(shader, &range_ht, *lp, &ul))
            continue;

         /* For signed idiv/imod/irem, we need 0 <= iv <= INT32_MAX at every
          * lowered site. A signed `<` exit (with init >= 0) proves it
          * unconditionally; an unsigned `<` exit proves it after the top exit
          * when bound <= INT32_MAX, while ul.header (which runs before the top
          * exit) and bottom-tested loops also require init <= INT32_MAX. */
         const bool init_nonneg_signed =
            ul.init_is_zero ||
            divisor_is_known_nonneg(shader, &range_ht, ul.init, ul.preheader);
         const bool iv_nonneg_signed =
            !ul.is_unsigned_cmp ||
            (nir_unsigned_upper_bound(shader, get_range_ht(&range_ht),
                                      ul.bound) <= INT32_MAX &&
             (!ul.bottom_tested || init_nonneg_signed));

         /* Collect matching div/mod instructions inside `ul.loop`. */
         struct util_dynarray targets;
         util_dynarray_init(&targets, NULL);
         nir_foreach_block_in_cf_node(block, &ul.loop->cf_node) {
            if (nir_block_is_unreachable(block))
               continue;
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.num_components != 1 || alu->def.bit_size != 32)
                  continue;
               const nir_op op = alu->op;
               const bool is_u = (op == nir_op_udiv || op == nir_op_umod);
               const bool is_s =
                  (op == nir_op_idiv || op == nir_op_imod || op == nir_op_irem);
               if (!is_u && !is_s)
                  continue;
               if (is_s &&
                   (!iv_nonneg_signed ||
                    (block == ul.header && !ul.bottom_tested &&
                     ul.is_unsigned_cmp && !init_nonneg_signed)))
                  continue;

               nir_scalar num = nir_scalar_resolved(alu->src[0].src.ssa,
                                                    alu->src[0].swizzle[0]);
               nir_scalar div = nir_scalar_resolved(alu->src[1].src.ssa,
                                                    alu->src[1].swizzle[0]);
               if (num.def != &ul.iv->def || num.comp != 0)
                  continue;
               /* Leave compile-time constant divisors to nir_opt_idiv_const. */
               if (nir_scalar_is_const(div) ||
                   !divisor_is_hoistable(div, ul.loop, 6))
                  continue;

               util_dynarray_append(&targets, alu);
            }
         }

         if (util_dynarray_num_elements(&targets, nir_alu_instr *) == 0) {
            util_dynarray_fini(&targets);
            continue;
         }

         struct divmod_group groups[8];
         unsigned ngroups = 0;

         /* Pre-create group metadata so we know whether each group needs q_phi
          * and share one group when signed & unsigned ops use the same
          * provably-nonnegative divisor. */
         util_dynarray_foreach(&targets, nir_alu_instr *, alup) {
            nir_alu_instr *alu = *alup;
            const nir_op op = alu->op;
            const bool is_u = (op == nir_op_udiv || op == nir_op_umod);
            const bool needs_q = (op == nir_op_udiv || op == nir_op_idiv);
            nir_scalar div = nir_scalar_resolved(alu->src[1].src.ssa,
                                                 alu->src[1].swizzle[0]);
            const bool eff_u =
               is_u || divisor_is_known_nonneg(shader, &range_ht, div, ul.header);

            struct divmod_group *grp = NULL;
            for (unsigned g = 0; g < ngroups; ++g) {
               if (groups[g].is_unsigned == eff_u &&
                   same_divisor(groups[g].divisor, div)) {
                  grp = &groups[g];
                  break;
               }
            }
            if (!grp) {
               if (ngroups >= ARRAY_SIZE(groups))
                  continue;
               grp = &groups[ngroups++];
               memset(grp, 0, sizeof(*grp));
               grp->divisor = div;
               grp->is_unsigned = eff_u;
            }
            grp->needs_q |= needs_q;
         }

         nir_builder b_pre =
            nir_builder_at(nir_after_block_before_jump(ul.preheader));
         nir_builder b_latch =
            nir_builder_at(nir_after_block_before_jump(ul.latch));
         nir_builder b_use = nir_builder_create(impl);

         for (unsigned g = 0; g < ngroups; ++g) {
            struct divmod_group *grp = &groups[g];
            grp->zero = nir_imm_int(&b_pre, 0);
            grp->d_def =
               materialize_divisor_in_preheader(&b_pre, grp->divisor, ul.loop);

            nir_def *abs_d = grp->d_def;
            nir_def *q_step = NULL;
            grp->d_neg = NULL;
            if (!grp->is_unsigned) {
               grp->d_neg = nir_ilt_imm(&b_pre, grp->d_def, 0);
               abs_d = nir_bcsel(&b_pre, grp->d_neg,
                                 nir_ineg(&b_pre, grp->d_def), grp->d_def);
               if (grp->needs_q) {
                  q_step = nir_bcsel(&b_pre, grp->d_neg,
                                     nir_imm_int(&b_pre, -1),
                                     nir_imm_int(&b_pre, 1));
               }
            }

            nir_def *q_init = grp->zero;
            nir_def *r_init = grp->zero;
            if (!ul.init_is_zero) {
               if (nir_scalar_is_const(ul.init) &&
                   nir_scalar_as_uint(ul.init) == 1) {
                  if (grp->needs_q) {
                     nir_def *q1_mag =
                        nir_b2i32(&b_pre, nir_ieq_imm(&b_pre, abs_d, 1));
                     q_init = grp->d_neg
                                 ? nir_bcsel(&b_pre, grp->d_neg,
                                             nir_ineg(&b_pre, q1_mag), q1_mag)
                                 : q1_mag;
                  }
                  r_init = nir_b2i32(&b_pre, nir_ine_imm(&b_pre, abs_d, 1));
               } else {
                  nir_def *init_def =
                     nir_channel(&b_pre, ul.init.def, ul.init.comp);
                  if (grp->needs_q) {
                     nir_def *q_mag = nir_udiv(&b_pre, init_def, abs_d);
                     q_init = grp->d_neg
                                 ? nir_bcsel(&b_pre, grp->d_neg,
                                             nir_ineg(&b_pre, q_mag), q_mag)
                                 : q_mag;
                  }
                  r_init = nir_umod(&b_pre, init_def, abs_d);
               }
            }

            nir_phi_instr *r_phi = nir_phi_instr_create(shader);
            nir_def_init(&r_phi->instr, &r_phi->def, 1, 32);
            nir_phi_instr_add_src(r_phi, ul.preheader, r_init);

            nir_def *r1 = nir_iadd_imm(&b_latch, &r_phi->def, 1);
            nir_def *wrap = nir_ieq(&b_latch, r1, abs_d);
            nir_def *r_next = nir_bcsel(&b_latch, wrap, grp->zero, r1);
            nir_phi_instr_add_src(r_phi, ul.latch, r_next);
            nir_instr_insert(nir_before_block(ul.header), &r_phi->instr);
            grp->r_phi = r_phi;

            if (grp->needs_q) {
               nir_phi_instr *q_phi = nir_phi_instr_create(shader);
               nir_def_init(&q_phi->instr, &q_phi->def, 1, 32);
               nir_phi_instr_add_src(q_phi, ul.preheader, q_init);

               nir_def *q_inc = q_step ? nir_iadd(&b_latch, &q_phi->def, q_step)
                                       : nir_iadd_imm(&b_latch, &q_phi->def, 1);
               nir_def *q_next =
                  nir_bcsel(&b_latch, wrap, q_inc, &q_phi->def);
               nir_phi_instr_add_src(q_phi, ul.latch, q_next);
               nir_instr_insert(nir_before_block(ul.header), &q_phi->instr);
               grp->q_phi = q_phi;
            }
         }

         util_dynarray_foreach(&targets, nir_alu_instr *, alup) {
            nir_alu_instr *alu = *alup;
            const nir_op op = alu->op;
            const bool is_u = (op == nir_op_udiv || op == nir_op_umod);
            nir_scalar div = nir_scalar_resolved(alu->src[1].src.ssa,
                                                 alu->src[1].swizzle[0]);
            const bool eff_u =
               is_u || divisor_is_known_nonneg(shader, &range_ht, div, ul.header);

            struct divmod_group *grp = NULL;
            for (unsigned g = 0; g < ngroups; ++g) {
               if (groups[g].is_unsigned == eff_u &&
                   same_divisor(groups[g].divisor, div)) {
                  grp = &groups[g];
                  break;
               }
            }
            if (!grp)
               continue;

            b_use.cursor = nir_before_instr(&alu->instr);
            nir_def *r = &grp->r_phi->def;
            nir_def *res = NULL;

            switch (op) {
            case nir_op_udiv:
            case nir_op_idiv:
               res = &grp->q_phi->def;
               break;
            case nir_op_umod:
            case nir_op_irem:
               res = r;
               break;
            case nir_op_imod:
               if (grp->d_neg) {
                  nir_def *neg_mod =
                     nir_bcsel(&b_use, nir_ieq_imm(&b_use, r, 0), grp->zero,
                               nir_iadd(&b_use, r, grp->d_def));
                  res = nir_bcsel(&b_use, grp->d_neg, neg_mod, r);
               } else {
                  res = r;
               }
               break;
            default:
               UNREACHABLE("unexpected op");
            }

            nir_def_replace(&alu->def, res);
            progress = true;
         }

         util_dynarray_fini(&targets);
      }

      util_dynarray_fini(&loops);
      if (progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any = true;
      } else {
         nir_no_progress(impl);
      }
   }

   if (range_ht)
      _mesa_hash_table_destroy(range_ht, NULL);

   if (any) {
      NIR_PASS(_, shader, nir_opt_copy_prop);
      NIR_PASS(_, shader, nir_opt_dce);
   }
   return any;
}
