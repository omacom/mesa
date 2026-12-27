/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_instr_set.h"
#include "util/hash_table.h"
#include "util/set.h"

#define SHARED_PAIR_WINDOW 64

/* The boundary is a workgroup-wide rendezvous and shared-memory fence.
 * Divergence is an additional refusal; correctness uses the barrier's
 * workgroup execution scope on a valid shader. */
bool
agx_nir_is_shared_phase_barrier(nir_instr *instr)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *barrier = nir_instr_as_intrinsic(instr);
   return barrier->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(barrier) == SCOPE_WORKGROUP &&
          (nir_intrinsic_memory_scope(barrier) == SCOPE_WORKGROUP ||
           nir_intrinsic_memory_scope(barrier) == SCOPE_DEVICE) &&
          nir_intrinsic_memory_modes(barrier) == nir_var_mem_shared &&
          nir_intrinsic_memory_semantics(barrier) == NIR_MEMORY_ACQ_REL;
}

static bool
plain_shared_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   const unsigned allowed = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER;
   return load->intrinsic == nir_intrinsic_load_shared &&
          (nir_intrinsic_access(load) & ~allowed) == 0;
}

static bool
instr_writes_shared_or_syncs(nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call ||
       instr->type == nir_instr_type_jump)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_barrier:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_copy_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return true;
   case nir_intrinsic_load_shared:
      return !plain_shared_load(instr);
   default:
      return false;
   }
}

static bool
shared_phase_load(const nir_intrinsic_instr *intrin, UNUSED const void *data)
{
   const unsigned allowed = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER;
   return intrin->intrinsic == nir_intrinsic_load_shared &&
          (nir_intrinsic_access(intrin) & ~allowed) == 0;
}

static bool
reuse_flat_shared_phase(nir_instr *begin, nir_instr *end)
{
   struct set loads = {0};
   bool progress = false;

   for (nir_instr *instr = nir_instr_next(begin); instr != end;) {
      nir_instr *next = nir_instr_next(instr);
      if (plain_shared_load(instr)) {
         if (!loads.table)
            nir_instr_set_init(&loads, NULL);
         if (nir_instr_set_add_or_rewrite(&loads, instr,
                                          shared_phase_load, NULL, NULL)) {
            nir_instr_remove(instr);
            progress = true;
         }
      }
      instr = next;
   }
   if (loads.table)
      nir_instr_set_fini(&loads);
   return progress;
}

static bool
flat_phase_has_two_loads(nir_instr *begin, nir_instr *end)
{
   unsigned count = 0;
   for (nir_instr *instr = nir_instr_next(begin); instr != end;
        instr = nir_instr_next(instr)) {
      if (plain_shared_load(instr) && ++count >= 2)
         return true;
   }
   return false;
}

static bool
impl_has_flat_shared_phase_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_instr *begin = NULL;
      nir_foreach_instr(instr, block) {
         if (agx_nir_is_shared_phase_barrier(instr)) {
            if (begin && flat_phase_has_two_loads(begin, instr))
               return true;
            begin = instr;
         } else if (begin && instr_writes_shared_or_syncs(instr)) {
            begin = NULL;
         }
      }
   }
   return false;
}

static bool
cse_flat_shared_phases(nir_block *block)
{
   if (block->divergent)
      return false;

   bool progress = false;
   nir_instr *begin = NULL;
   nir_foreach_instr(instr, block) {
      if (agx_nir_is_shared_phase_barrier(instr)) {
         if (begin && flat_phase_has_two_loads(begin, instr))
            progress |= reuse_flat_shared_phase(begin, instr);
         begin = instr;
      } else if (begin && instr_writes_shared_or_syncs(instr)) {
         begin = NULL;
      }
   }
   return progress;
}

/* Within one convergent block between two such barriers where no lane writes
 * shared memory or synchronizes, identical plain shared loads read the same
 * value: no invocation of the workgroup stores to shared memory between the
 * two rendezvous. Keep the first of each and use it for the others. */
bool
agx_nir_opt_shared_flat_phase_cse(nir_shader *nir)
{
   bool any = false;
   const nir_divergence_options div_opts =
      nir->options ? nir->options->divergence_analysis_options : 0;

   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble ||
          !impl_has_flat_shared_phase_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      if (!(impl->valid_metadata & nir_metadata_divergence))
         nir_divergence_analysis_impl(impl, div_opts);

      bool progress = false;
      nir_foreach_block(block, impl)
         progress |= cse_flat_shared_phases(block);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return any;
}

#define SHARED_MAX_TERMS 4

struct shared_term {
   nir_scalar s;
   uint8_t shift;
};

struct shared_address {
   struct shared_term terms[SHARED_MAX_TERMS];
   unsigned num_terms;
   unsigned bit_size;
   unsigned nr;
   uint64_t byte_offset;
};

static struct hash_table *
ensure_ranges(struct hash_table **ranges)
{
   if (!*ranges)
      *ranges = _mesa_pointer_hash_table_create(NULL);
   return *ranges;
}

static bool
cf_list_shared_read_only(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr_writes_shared_or_syncs(instr))
               return false;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_shared_read_only(&nif->then_list) ||
             !cf_list_shared_read_only(&nif->else_list))
            return false;
         break;
      }
      case nir_cf_node_loop:
      default:
         return false;
      }
   }
   return true;
}

static bool
is_local_invocation_index(nir_scalar s)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   return intr && intr->intrinsic == nir_intrinsic_load_local_invocation_index;
}

/* Return an upper bound on `load_local_invocation_index` proved by enclosing
 * `if` guards on `block` (both `then` and `else` arms, unsigned/signed
 * comparisons, and equality guards), or UINT32_MAX if none. */
static uint32_t
enclosing_local_index_bound(nir_shader *shader, struct hash_table **ranges,
                            nir_block *block)
{
   uint32_t best = UINT32_MAX;
   nir_cf_node *child = &block->cf_node;
   for (nir_cf_node *p = child->parent; p; child = p, p = p->parent) {
      if (p->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(p);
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

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      bool want_true = in_then;
      while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
         cond = nir_scalar_chase_alu_src(cond, 0);
         want_true = !want_true;
      }
      if (!nir_scalar_is_alu(cond))
         continue;

      nir_op op = nir_scalar_alu_op(cond);
      if (op != nir_op_ult && op != nir_op_uge && op != nir_op_ilt &&
          op != nir_op_ige && op != nir_op_ieq && op != nir_op_ine)
         continue;

      nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
      nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);

      bool strict_lt = false;
      bool inclusive_le = false;
      bool is_signed = false;
      nir_scalar lid = {0};
      nir_scalar c = {0};

      if (op == nir_op_ieq || op == nir_op_ine) {
         bool is_eq = (op == nir_op_ieq) == want_true;
         if (!is_eq)
            continue;
         if (is_local_invocation_index(lhs) && nir_scalar_is_const(rhs)) {
            lid = lhs;
            c = rhs;
            inclusive_le = true;
         } else if (is_local_invocation_index(rhs) && nir_scalar_is_const(lhs)) {
            lid = rhs;
            c = lhs;
            inclusive_le = true;
         } else {
            continue;
         }
      } else {
         /* Normalize negated compare in else-arm. */
         if (!want_true) {
            switch (op) {
            case nir_op_ult: op = nir_op_uge; break;
            case nir_op_uge: op = nir_op_ult; break;
            case nir_op_ilt: op = nir_op_ige; break;
            case nir_op_ige: op = nir_op_ilt; break;
            default: continue;
            }
         }

         is_signed = (op == nir_op_ilt || op == nir_op_ige);
         if ((op == nir_op_ult || op == nir_op_ilt) &&
             is_local_invocation_index(lhs) && nir_scalar_is_const(rhs)) {
            lid = lhs;
            c = rhs;
            strict_lt = true;
         } else if ((op == nir_op_uge || op == nir_op_ige) &&
                    nir_scalar_is_const(lhs) && is_local_invocation_index(rhs)) {
            lid = rhs;
            c = lhs;
            inclusive_le = true;
         } else {
            continue;
         }
      }

      if (is_signed) {
         if (nir_unsigned_upper_bound(shader, ensure_ranges(ranges), lid) >
             (uint64_t)INT32_MAX)
            continue;
         int64_t k = nir_scalar_as_int(c);
         if (strict_lt && k > 0 && (uint64_t)(k - 1) < best)
            best = (uint32_t)(k - 1);
         else if (inclusive_le && k >= 0 && (uint64_t)k < best)
            best = (uint32_t)k;
      } else {
         uint64_t k = nir_scalar_as_uint(c);
         if (strict_lt && k > 0 && k - 1 < best)
            best = (uint32_t)(k - 1);
         else if (inclusive_le && k < best)
            best = (uint32_t)k;
      }
   }
   return best;
}

static unsigned
scalar_trailing_zeros(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bits = s.def->bit_size;
   if (bits != 16 && bits != 32)
      return 0;

   if (nir_scalar_is_const(s)) {
      uint32_t v = (uint32_t)(nir_scalar_as_uint(s) & BITFIELD64_MASK(bits));
      return v ? (unsigned)(ffs((int)v) - 1) : bits;
   }
   if (!depth || !nir_scalar_is_alu(s))
      return 0;

   const unsigned shift_mask = bits - 1;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_u2u16:
      if (bits == 16)
         return MIN2(scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0),
                                           depth - 1),
                     16u);
      return 0;
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      return MIN2(scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1) +
                     ((unsigned)nir_scalar_as_uint(sh) & shift_mask),
                  bits);
   }
   case nir_op_imadshl_agx: {
      if (bits != 32)
         return 0;
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0 &&
          nir_scalar_is_const(sh)) {
         return MIN2(
            scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 2), depth - 1) +
               ((unsigned)nir_scalar_as_uint(sh) & 31u),
            32u);
      }
      return 0;
   }
   case nir_op_iadd:
   case nir_op_ior:
      return MIN2(scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1),
                  scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1));
   case nir_op_iand:
      return MAX2(scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1),
                  scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1));
   default:
      return 0;
   }
}

static uint64_t
elem_upper_bound(nir_shader *shader, struct hash_table **ranges,
                 uint32_t local_idx_ub, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);

   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(s.def);
   if (intr && intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
      uint64_t wg = nir_unsigned_upper_bound(shader, ensure_ranges(ranges), s);
      return MIN2(wg, (uint64_t)local_idx_ub);
   }

   const unsigned bits = s.def->bit_size;
   if (depth && nir_scalar_is_alu(s) && bits == 16 &&
       nir_scalar_alu_op(s) == nir_op_u2u16) {
      return MIN2((uint64_t)UINT16_MAX,
                  elem_upper_bound(shader, ranges, local_idx_ub,
                                   nir_scalar_chase_alu_src(s, 0), depth - 1));
   }

   if (depth && nir_scalar_is_alu(s) && (bits == 16 || bits == 32)) {
      const uint64_t full = BITFIELD64_MASK(bits);
      const unsigned shift_mask = bits - 1;
      switch (nir_scalar_alu_op(s)) {
      case nir_op_iand: {
         nir_scalar sa = nir_scalar_chase_alu_src(s, 0);
         nir_scalar sb = nir_scalar_chase_alu_src(s, 1);
         uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  sa, depth - 1));
         uint64_t b = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  sb, depth - 1));
         /* Upper bound on a & b is min(a, b) — tighten further if one is a
          * constant bitmask with bits above the other's upper bound. */
         if (nir_scalar_is_const(sb)) {
            uint64_t mask = nir_scalar_as_uint(sb) & full;
            uint64_t ub_bits = a ? ((UINT64_C(1) << util_last_bit64(a)) - 1) : 0;
            return mask & ub_bits;
         }
         if (nir_scalar_is_const(sa)) {
            uint64_t mask = nir_scalar_as_uint(sa) & full;
            uint64_t ub_bits = b ? ((UINT64_C(1) << util_last_bit64(b)) - 1) : 0;
            return mask & ub_bits;
         }
         return MIN2(a, b);
      }
      case nir_op_ior: {
         nir_scalar sa = nir_scalar_chase_alu_src(s, 0);
         nir_scalar sb = nir_scalar_chase_alu_src(s, 1);
         uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  sa, depth - 1));
         uint64_t b = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  sb, depth - 1));
         uint64_t ba = nir_scalar_is_const(sa)
                          ? a
                          : (a ? ((UINT64_C(1) << util_last_bit64(a)) - 1) : 0);
         uint64_t bb = nir_scalar_is_const(sb)
                          ? b
                          : (b ? ((UINT64_C(1) << util_last_bit64(b)) - 1) : 0);
         return (ba | bb) & full;
      }
      case nir_op_ushr: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)nir_scalar_as_uint(sh) & shift_mask;
            uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                     nir_scalar_chase_alu_src(s, 0),
                                                     depth - 1));
            return a >> k;
         }
         break;
      }
      case nir_op_ishl: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)nir_scalar_as_uint(sh) & shift_mask;
            uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                     nir_scalar_chase_alu_src(s, 0),
                                                     depth - 1));
            return a <= (full >> k) ? (a << k) : full;
         }
         break;
      }
      case nir_op_imadshl_agx: {
         if (bits != 32)
            break;
         nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)nir_scalar_as_uint(sh) & 31u;
            uint64_t a = elem_upper_bound(shader, ranges, local_idx_ub,
                                          nir_scalar_chase_alu_src(s, 0),
                                          depth - 1);
            uint64_t b = elem_upper_bound(shader, ranges, local_idx_ub,
                                          nir_scalar_chase_alu_src(s, 1),
                                          depth - 1);
            uint64_t c = elem_upper_bound(shader, ranges, local_idx_ub,
                                          nir_scalar_chase_alu_src(s, 2),
                                          depth - 1);
            if (a != 0 && b > UINT32_MAX / a)
               return UINT32_MAX;
            uint64_t prod = a * b;
            if (c > (UINT32_MAX >> k))
               return UINT32_MAX;
            uint64_t shifted = c << k;
            return prod <= UINT32_MAX - shifted ? prod + shifted : UINT32_MAX;
         }
         break;
      }
      case nir_op_ubitfield_extract:
      case nir_op_ubfe: {
         if (bits != 32)
            break;
         nir_scalar off = nir_scalar_chase_alu_src(s, 1);
         nir_scalar width = nir_scalar_chase_alu_src(s, 2);
         if (nir_scalar_is_const(width)) {
            unsigned w = (unsigned)nir_scalar_as_uint(width);
            uint64_t mask = w >= 32 ? UINT32_MAX : (UINT64_C(1) << w) - 1;
            if (nir_scalar_is_const(off)) {
               unsigned o = (unsigned)nir_scalar_as_uint(off) & 31u;
               uint64_t a = elem_upper_bound(shader, ranges, local_idx_ub,
                                             nir_scalar_chase_alu_src(s, 0),
                                             depth - 1);
               return MIN2(mask, a >> o);
            }
            return mask;
         }
         break;
      }
      case nir_op_iadd: {
         uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 0),
                                                  depth - 1));
         uint64_t b = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 1),
                                                  depth - 1));
         return a <= full - b ? a + b : full;
      }
      case nir_op_imul:
      case nir_op_amul: {
         uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 0),
                                                  depth - 1));
         uint64_t b = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 1),
                                                  depth - 1));
         if (a == 0 || b == 0)
            return 0;
         return b <= full / a ? a * b : full;
      }
      case nir_op_umin: {
         uint64_t a = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 0),
                                                  depth - 1));
         uint64_t b = MIN2(full, elem_upper_bound(shader, ranges, local_idx_ub,
                                                  nir_scalar_chase_alu_src(s, 1),
                                                  depth - 1));
         return MIN2(a, b);
      }
      default:
         break;
      }
   }

   return nir_unsigned_upper_bound(shader, ensure_ranges(ranges), s);
}

static bool
gather_linear_terms(nir_scalar s, unsigned shift, unsigned depth,
                    struct shared_term *terms, unsigned *num_terms,
                    uint64_t *add_out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v > (UINT16_MAX >> shift))
         return false;
      *add_out += v << shift;
      return true;
   }

   if (depth && nir_scalar_is_alu(s) &&
       (s.def->bit_size == 16 || s.def->bit_size == 32)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_u2u16 && s.def->bit_size == 16) {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (inner.def->bit_size == 32) {
            return gather_linear_terms(inner, shift, depth - 1, terms,
                                       num_terms, add_out);
         }
      }
      if (op == nir_op_iadd) {
         return gather_linear_terms(nir_scalar_chase_alu_src(s, 0), shift,
                                    depth - 1, terms, num_terms, add_out) &&
                gather_linear_terms(nir_scalar_chase_alu_src(s, 1), shift,
                                    depth - 1, terms, num_terms, add_out);
      }
      if (op == nir_op_ishl) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k =
               (unsigned)nir_scalar_as_uint(sh) & (s.def->bit_size - 1);
            if (k < 16u && shift + k < 16u) {
               return gather_linear_terms(nir_scalar_chase_alu_src(s, 0),
                                          shift + k, depth - 1, terms,
                                          num_terms, add_out);
            }
         }
      }
      if (op == nir_op_imadshl_agx && s.def->bit_size == 32) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)nir_scalar_as_uint(sh) & 31u;
            if (k < 16u && shift + k < 16u) {
               nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
               nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
               if ((nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
                   (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0)) {
                  return gather_linear_terms(c, shift + k, depth - 1, terms,
                                             num_terms, add_out);
               }
               if (nir_scalar_is_const(a) && nir_scalar_is_const(b)) {
                  uint64_t au = nir_scalar_as_uint(a);
                  uint64_t bu = nir_scalar_as_uint(b);
                  if (au <= UINT16_MAX && bu <= UINT16_MAX &&
                      au * bu <= (UINT16_MAX >> shift)) {
                     *add_out += (au * bu) << shift;
                     return gather_linear_terms(c, shift + k, depth - 1, terms,
                                                num_terms, add_out);
                  }
               } else if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1) {
                  return gather_linear_terms(a, shift, depth - 1, terms,
                                             num_terms, add_out) &&
                         gather_linear_terms(c, shift + k, depth - 1, terms,
                                             num_terms, add_out);
               } else if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1) {
                  return gather_linear_terms(b, shift, depth - 1, terms,
                                             num_terms, add_out) &&
                         gather_linear_terms(c, shift + k, depth - 1, terms,
                                             num_terms, add_out);
               }
            }
         }
      }
      if (op == nir_op_ior) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar k = nir_scalar_chase_alu_src(s, i);
            nir_scalar x = nir_scalar_chase_alu_src(s, 1 - i);
            if (!nir_scalar_is_const(k))
               continue;
            uint64_t kv = nir_scalar_as_uint(k);
            unsigned tz = scalar_trailing_zeros(x, 4);
            if (kv <= (UINT16_MAX >> shift) &&
                (kv == 0 || tz >= s.def->bit_size ||
                 (tz > 0 && kv < (UINT64_C(1) << tz)))) {
               *add_out += kv << shift;
               return gather_linear_terms(x, shift, depth - 1, terms, num_terms,
                                          add_out);
            }
         }
      }
   }

   if (*num_terms >= SHARED_MAX_TERMS)
      return false;
   terms[(*num_terms)++] = (struct shared_term){ .s = s, .shift = (uint8_t)shift };
   return true;
}

static bool
term_greater(struct shared_term a, struct shared_term b)
{
   if (a.s.def->index != b.s.def->index)
      return a.s.def->index > b.s.def->index;
   if (a.s.comp != b.s.comp)
      return a.s.comp > b.s.comp;
   return a.shift > b.shift;
}

static void
sort_terms(struct shared_term *terms, unsigned n)
{
   for (unsigned i = 1; i < n; ++i) {
      struct shared_term key = terms[i];
      unsigned j = i;
      while (j > 0 && term_greater(terms[j - 1], key)) {
         terms[j] = terms[j - 1];
         j--;
      }
      terms[j] = key;
   }
}

static bool
same_terms(const struct shared_address *a, const struct shared_address *b)
{
   if (a->num_terms != b->num_terms)
      return false;
   for (unsigned i = 0; i < a->num_terms; ++i) {
      if (!nir_scalar_equal(a->terms[i].s, b->terms[i].s) ||
          a->terms[i].shift != b->terms[i].shift)
         return false;
   }
   return true;
}

/* A lowered AGX3 shared address is BASE in bytes plus a 16-bit index in
 * scalar elements. Compare (dynamic index terms, constant byte offset) only
 * after proving that the original addition and narrowing do not wrap and the
 * full access stays within `shader->info.shared_size`.
 */
static bool
shared_address(nir_shader *shader, struct hash_table **ranges,
               uint32_t local_idx_ub, nir_instr *instr,
               struct shared_address *address)
{
   if (!plain_shared_load(instr))
      return false;

   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   const unsigned bit_size = load->def.bit_size;
   const unsigned nr = load->def.num_components;
   if ((bit_size != 16 && bit_size != 32) || nr < 1 || nr > 4)
      return false;

   const unsigned elem_bytes = bit_size / 8;
   const int base = nir_intrinsic_base(load);
   if (load->src[0].ssa->bit_size != 16 ||
       nir_intrinsic_align_mul(load) < elem_bytes ||
       nir_intrinsic_align_offset(load) % elem_bytes ||
       base < 0 || (unsigned)base % elem_bytes)
      return false;

   nir_scalar index = nir_scalar_resolved(load->src[0].ssa, 0);
   if (nir_scalar_is_alu(index) && nir_scalar_alu_op(index) == nir_op_u2u16)
      index = nir_scalar_chase_alu_src(index, 0);

   if (index.def->bit_size != 16 && index.def->bit_size != 32)
      return false;

   struct shared_term terms[SHARED_MAX_TERMS];
   unsigned num_terms = 0;
   uint64_t add = 0;
   if (!gather_linear_terms(index, 0, 6, terms, &num_terms, &add))
      return false;

   uint64_t upper = 0;
   for (unsigned i = 0; i < num_terms; ++i) {
      uint64_t ub =
         elem_upper_bound(shader, ranges, local_idx_ub, terms[i].s, 6);
      if (ub > (UINT16_MAX >> terms[i].shift))
         return false;
      uint64_t scaled = ub << terms[i].shift;
      if (upper > UINT16_MAX - scaled)
         return false;
      upper += scaled;
   }

   if (add > UINT16_MAX || upper > UINT16_MAX - add)
      return false;

   const uint64_t byte_offset = (uint64_t)base + (uint64_t)elem_bytes * add;
   if (byte_offset + (uint64_t)elem_bytes * upper +
          (uint64_t)nr * elem_bytes >
       shader->info.shared_size)
      return false;

   sort_terms(terms, num_terms);
   address->num_terms = num_terms;
   for (unsigned i = 0; i < num_terms; ++i)
      address->terms[i] = terms[i];
   address->bit_size = bit_size;
   address->nr = nr;
   address->byte_offset = byte_offset;
   return true;
}

static bool
def_available_before(nir_def *def, nir_instr *first, nir_instr *second)
{
   nir_instr *def_instr = nir_def_instr(def);
   if (def_instr->block != first->block)
      return true;
   for (nir_instr *p = first; p != second; p = nir_instr_next(p)) {
      if (p == def_instr)
         return false;
   }
   return true;
}

static bool
def_used_in_range(nir_def *def, nir_instr *start, nir_instr *last_inclusive)
{
   nir_block *block = last_inclusive->block;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->block != block)
         continue;
      for (nir_instr *p = start; p; p = nir_instr_next(p)) {
         if (p == user)
            return true;
         if (p == last_inclusive)
            break;
      }
   }
   return false;
}

static bool
pair_reads_range(nir_builder *b, struct hash_table **ranges,
                 uint32_t local_idx_ub, nir_instr *first_instr,
                 nir_instr *end)
{
   bool progress = false;
   for (nir_instr *cur = first_instr; cur != end;) {
      nir_instr *next = nir_instr_next(cur);
      struct shared_address first;
      if (shared_address(b->shader, ranges, local_idx_ub, cur, &first) &&
          first.nr < 4) {
         nir_instr *merged_at_cur = NULL;
         unsigned distance = 0;
         for (nir_instr *other = next;
              other != end && distance < SHARED_PAIR_WINDOW;
              other = nir_instr_next(other), ++distance) {
            if (instr_writes_shared_or_syncs(other))
               break;

            struct shared_address second;
            if (!shared_address(b->shader, ranges, local_idx_ub, other,
                                &second) ||
                first.bit_size != second.bit_size ||
                first.nr + second.nr > 4 || !same_terms(&first, &second))
               continue;

            const uint64_t elem_bytes = first.bit_size / 8;
            bool first_is_lo = false;
            if (first.byte_offset + (uint64_t)first.nr * elem_bytes ==
                second.byte_offset) {
               first_is_lo = true;
            } else if (second.byte_offset + (uint64_t)second.nr * elem_bytes ==
                       first.byte_offset) {
               first_is_lo = false;
            } else {
               continue;
            }

            nir_intrinsic_instr *lo =
               nir_instr_as_intrinsic(first_is_lo ? cur : other);
            nir_intrinsic_instr *hi =
               nir_instr_as_intrinsic(first_is_lo ? other : cur);
            const unsigned nr_lo = lo->def.num_components;
            const unsigned nr_hi = hi->def.num_components;

            nir_instr *place = cur;
            if (!first_is_lo) {
               if (!def_available_before(lo->src[0].ssa, cur, other)) {
                  if (def_used_in_range(&hi->def, next, other))
                     continue;
                  place = other;
               }
            }

            b->cursor = nir_before_instr(place);
            nir_def *merged = nir_load_shared(
               b, nr_lo + nr_hi, first.bit_size, lo->src[0].ssa,
               .base = nir_intrinsic_base(lo),
               .align_mul = nir_intrinsic_align_mul(lo),
               .align_offset = nir_intrinsic_align_offset(lo),
               .access = nir_intrinsic_access(lo) & nir_intrinsic_access(hi));
            nir_def *lo_val =
               nr_lo == 1 ? nir_channel(b, merged, 0)
                          : nir_channels(b, merged, BITFIELD_MASK(nr_lo));
            nir_def *hi_val =
               nr_hi == 1
                  ? nir_channel(b, merged, nr_lo)
                  : nir_channels(b, merged, BITFIELD_MASK(nr_hi) << nr_lo);
            nir_def_rewrite_uses(&lo->def, lo_val);
            nir_def_rewrite_uses(&hi->def, hi_val);

            if (place == cur) {
               if (next == other)
                  next = nir_instr_next(other);
               nir_instr_remove(other);
               nir_instr_remove(cur);
               if (nr_lo + nr_hi < 4)
                  merged_at_cur = nir_def_instr(merged);
            } else {
               if (next == other)
                  next = nir_def_instr(merged);
               nir_instr_remove(other);
               nir_instr_remove(cur);
            }

            progress = true;
            break;
         }
         if (merged_at_cur) {
            cur = merged_at_cur;
            continue;
         }
      }
      cur = next;
   }

   return progress;
}

static bool
pair_reads_in_cf_list(nir_builder *b, struct hash_table **ranges,
                      struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_instr *first = nir_block_first_instr(blk);
         if (first) {
            uint32_t ub = enclosing_local_index_bound(b->shader, ranges, blk);
            progress |= pair_reads_range(b, ranges, ub, first, NULL);
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= pair_reads_in_cf_list(b, ranges, &nif->then_list);
         progress |= pair_reads_in_cf_list(b, ranges, &nif->else_list);
      }
   }
   return progress;
}

static bool
impl_has_shared_vec2_candidate(nir_function_impl *impl)
{
   unsigned barriers = 0;
   unsigned loads = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (agx_nir_is_shared_phase_barrier(instr))
            barriers++;
         else if (plain_shared_load(instr))
            loads++;
         if (barriers >= 2 && loads >= 2)
            return true;
      }
   }
   return false;
}

/* Track convergent phases between two workgroup shared fences where no lane
 * writes shared memory: both straight-line intervals within a convergent block
 * and read-only `if` regions sandwiched between workgroup shared fences (such
 * as SPD mip-reduction blocks guarded by `local_invocation_index < 64`).
 * Merge adjacent 16- and 32-bit shared loads up to vec4 in either order.
 */
bool
agx_nir_opt_shared_vec2(nir_shader *shader)
{
   if (!shader->info.shared_element_index_agx || !shader->info.shared_size)
      return false;

   bool any = false;
   const nir_divergence_options div_opts =
      shader->options ? shader->options->divergence_analysis_options : 0;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble ||
          !impl_has_shared_vec2_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      if (!(impl->valid_metadata & nir_metadata_divergence))
         nir_divergence_analysis_impl(impl, div_opts);

      struct hash_table *ranges = NULL;
      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl) {
         if (block->divergent)
            continue;

         nir_instr *begin = NULL;
         nir_foreach_instr(instr, block) {
            if (agx_nir_is_shared_phase_barrier(instr)) {
               if (begin && nir_instr_next(begin) != instr) {
                  uint32_t ub =
                     enclosing_local_index_bound(shader, &ranges, block);
                  progress |= pair_reads_range(&b, &ranges, ub,
                                               nir_instr_next(begin), instr);
               }
               begin = instr;
            } else if (begin && instr_writes_shared_or_syncs(instr)) {
               begin = NULL;
            }
         }

         /* Check if `block` ended in an open read-only phase followed by an
          * `if` that has no shared writes/barriers and whose join block starts
          * with a workgroup shared barrier (with no shared writes before it). */
         if (!begin)
            continue;
         nir_cf_node *next_cf = nir_cf_node_next(&block->cf_node);
         if (!next_cf || next_cf->type != nir_cf_node_if)
            continue;
         nir_cf_node *after_if = nir_cf_node_next(next_cf);
         if (!after_if || after_if->type != nir_cf_node_block)
            continue;
         nir_block *join = nir_cf_node_as_block(after_if);
         if (join->divergent)
            continue;

         nir_instr *join_barrier = NULL;
         nir_foreach_instr(instr, join) {
            if (agx_nir_is_shared_phase_barrier(instr)) {
               join_barrier = instr;
               break;
            }
            if (instr_writes_shared_or_syncs(instr))
               break;
         }
         if (!join_barrier)
            continue;

         nir_if *nif = nir_cf_node_as_if(next_cf);
         if (!cf_list_shared_read_only(&nif->then_list) ||
             !cf_list_shared_read_only(&nif->else_list))
            continue;

         if (nir_instr_next(begin)) {
            uint32_t ub = enclosing_local_index_bound(shader, &ranges, block);
            progress |=
               pair_reads_range(&b, &ranges, ub, nir_instr_next(begin), NULL);
         }
         progress |= pair_reads_in_cf_list(&b, &ranges, &nif->then_list);
         progress |= pair_reads_in_cf_list(&b, &ranges, &nif->else_list);
         if (nir_block_first_instr(join) != join_barrier) {
            uint32_t ub = enclosing_local_index_bound(shader, &ranges, join);
            progress |= pair_reads_range(&b, &ranges, ub,
                                         nir_block_first_instr(join),
                                         join_barrier);
         }
      }
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return any;
}
