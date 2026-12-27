/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_math.h"
#include "util/u_dynarray.h"
#include "aurora/lib/agx_abi.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Share the end computation of robust buffer reads at constant distances.
 *
 * A robust read keeps its value only when its exclusive end lies within the
 * descriptor's byte size:
 *
 *    bounds_agx(data, end, size) = end <= size ? data : 0
 *
 * The reads of one structure in a loop (a light record, a constant buffer
 * row) differ only by a constant field offset, and each computes its own end
 * as a constant > 255, an iadd.nuw chain, or (when the caller guarantees
 * size < UINT32_MAX) a uadd_sat chain:
 *
 *    end = uadd_sat(uadd_sat(X, c), n)   or   iadd.nuw(iadd.nuw(X, c), n)
 *
 * Plain wrapping iadd expressions are left intact so wrap-around semantics
 * are never altered. For the reads of one block with the same X and size,
 * partition the sorted offsets into 255-byte windows, take each window's
 * smallest c, and compute
 *
 *    base = uadd_sat(X, c_min)   (or iadd.nuw(X, c_min) when non-saturating)
 *    R = usub_sat(size, base)
 *
 * once, after which each read in the window checks the immediate
 * c - c_min + n <= 255 against R:
 *
 *    X + c + n <= size  <=>  c - c_min + n <= size - (X + c_min)
 *
 * when size >= base, and both sides are false otherwise (R = 0 while the
 * immediate is at least n > 0). Because saturating ends are matched only when
 * size < UINT32_MAX and wrapping inner adds are never peeled, this rewrite is
 * exact for every defined input.
 */

/* bounds_agx takes its end as an 8-bit immediate. */
#define SHARE_BOUNDS_MAX_IMM 255

struct bound_read {
   nir_alu_instr *alu;
   uint32_t c, n;
   bool saturating;
};

struct bound_group {
   nir_scalar x, size;
   struct util_dynarray reads;
};

static bool
scalar_const(nir_scalar s, uint32_t *value)
{
   if (!nir_scalar_is_const(s))
      return false;
   *value = nir_scalar_as_uint(s);
   return true;
}

struct share_low_bits {
   unsigned bits;
   uint32_t value;
};

static uint32_t
low_bits_mask(unsigned bits)
{
   return bits >= 32 ? UINT32_MAX : (1u << bits) - 1u;
}

static unsigned
low_bits_tz(struct share_low_bits lb)
{
   uint32_t v = lb.value & low_bits_mask(lb.bits);
   return v ? (unsigned)(ffs(v) - 1) : lb.bits;
}

static struct share_low_bits known_low_bits(nir_scalar s, unsigned depth);

static struct share_low_bits
src_low_bits(nir_scalar s, unsigned i, unsigned depth)
{
   nir_scalar src = nir_scalar_chase_alu_src(s, i);
   return src.def->bit_size == 32 ? known_low_bits(src, depth - 1)
                                  : (struct share_low_bits){0};
}

/* Low bits of a 32-bit scalar proven from SSA: congruent to `value` mod
 * 2^bits (bits == 32 means known constant). Covers aligned bases, record
 * fields like `64 * i + 16`, masked offsets, and simple 2-source loop
 * induction phis `phi(init, iadd(phi, step))`. amul may use only the low
 * 24 bits of its sources, which still fixes the low 24 bits of the product. */
static struct share_low_bits
known_low_bits(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s))
      return (struct share_low_bits){32, (uint32_t)nir_scalar_as_uint(s)};
   if (!depth || s.def->bit_size != 32)
      return (struct share_low_bits){0};

   nir_instr *parent = nir_def_instr(s.def);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      if (exec_list_length(&phi->srcs) == 2 && s.def->num_components == 1) {
         nir_def *srcs[2];
         unsigned idx = 0;
         nir_foreach_phi_src(ps, phi)
            srcs[idx++] = ps->src.ssa;
         for (unsigned i = 0; i < 2; i++) {
            nir_scalar init = nir_scalar_resolved(srcs[i], 0);
            nir_scalar step_expr = nir_scalar_resolved(srcs[1 - i], 0);
            if (!nir_scalar_is_alu(step_expr) ||
                nir_scalar_alu_op(step_expr) != nir_op_iadd)
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(step_expr, 0);
            nir_scalar b = nir_scalar_chase_alu_src(step_expr, 1);
            nir_scalar step;
            if (a.def == s.def)
               step = b;
            else if (b.def == s.def)
               step = a;
            else
               continue;
            struct share_low_bits il = known_low_bits(init, depth - 1);
            struct share_low_bits sl = known_low_bits(step, depth - 1);
            unsigned bits = MIN2(il.bits, low_bits_tz(sl));
            return (struct share_low_bits){bits,
                                           il.value & low_bits_mask(bits)};
         }
      }
      return (struct share_low_bits){0};
   }

   if (!nir_scalar_is_alu(s))
      return (struct share_low_bits){0};

   /* Sources are chased only for the opcodes handled below, which all take
    * per-component sources; chasing a source of an op such as pack_32_2x16
    * or fdot would trip nir_scalar_chase_alu_src()'s assertion. */
   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return src_low_bits(s, 0, depth);
   case nir_op_bcsel: {
      struct share_low_bits x = src_low_bits(s, 1, depth);
      struct share_low_bits y = src_low_bits(s, 2, depth);
      unsigned bits = MIN2(x.bits, y.bits);
      uint32_t diff = (x.value ^ y.value) & low_bits_mask(bits);
      if (diff)
         bits = ffs(diff) - 1;
      return (struct share_low_bits){bits, x.value & low_bits_mask(bits)};
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_iand: {
      struct share_low_bits x = src_low_bits(s, 0, depth);
      struct share_low_bits y = src_low_bits(s, 1, depth);
      unsigned bits = MIN2(x.bits, y.bits);
      uint32_t v = op == nir_op_iadd ? x.value + y.value :
                   op == nir_op_isub ? x.value - y.value :
                   op == nir_op_ior  ? x.value | y.value :
                   op == nir_op_ixor ? x.value ^ y.value : x.value & y.value;
      if (op == nir_op_iand) {
         bits = MAX2(bits, MAX2(low_bits_tz(x), low_bits_tz(y)));
      }
      return (struct share_low_bits){bits, v & low_bits_mask(bits)};
   }
   case nir_op_imul:
   case nir_op_amul: {
      struct share_low_bits x = src_low_bits(s, 0, depth);
      struct share_low_bits y = src_low_bits(s, 1, depth);
      const unsigned cap = op == nir_op_amul ? 24 : 32;
      if (x.bits == 32 && x.value == 0)
         return (struct share_low_bits){32, 0};
      if (y.bits == 32 && y.value == 0)
         return (struct share_low_bits){32, 0};
      if (x.bits == 32) {
         unsigned bits = MIN2(y.bits + (unsigned)(ffs(x.value) - 1), cap);
         return (struct share_low_bits){bits,
                                        (x.value * y.value) & low_bits_mask(bits)};
      }
      if (y.bits == 32) {
         unsigned bits = MIN2(x.bits + (unsigned)(ffs(y.value) - 1), cap);
         return (struct share_low_bits){bits,
                                        (x.value * y.value) & low_bits_mask(bits)};
      }
      unsigned tz0 = MIN2(low_bits_tz(x), cap);
      unsigned tz1 = MIN2(low_bits_tz(y), cap);
      return (struct share_low_bits){MIN2(tz0 + tz1, 32), 0};
   }
   case nir_op_ishl: {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(shift))
         return (struct share_low_bits){0};
      unsigned sh = nir_scalar_as_uint(shift) & 31;
      struct share_low_bits x = src_low_bits(s, 0, depth);
      unsigned bits = MIN2(x.bits + sh, 32);
      return (struct share_low_bits){bits,
                                     (x.value << sh) & low_bits_mask(bits)};
   }
   case nir_op_ushr: {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(shift))
         return (struct share_low_bits){0};
      unsigned sh = nir_scalar_as_uint(shift) & 31;
      struct share_low_bits x = src_low_bits(s, 0, depth);
      if (x.bits <= sh)
         return (struct share_low_bits){0};
      unsigned bits = x.bits - sh;
      return (struct share_low_bits){bits,
                                     (x.value >> sh) & low_bits_mask(bits)};
   }
   default:
      return (struct share_low_bits){0};
   }
}

static bool
add_const_no_wrap(nir_shader *shader, struct hash_table *ranges,
                  nir_scalar x, uint32_t k)
{
   if (k == 0)
      return true;
   struct share_low_bits low = known_low_bits(x, 12);
   if (low.bits >= 32) {
      if ((uint64_t)low.value + k <= UINT32_MAX)
         return true;
   } else if ((uint64_t)low.value + k < (1ull << low.bits)) {
      return true;
   }
   if (ranges) {
      uint32_t ub = nir_unsigned_upper_bound(shader, ranges, x);
      if ((uint64_t)ub + k <= UINT32_MAX)
         return true;
   }
   return false;
}

/* Strip redundant masks iand(x, mask) whose cleared bits are already proven 0. */
static nir_scalar
strip_noop_iand(nir_scalar s)
{
   for (unsigned iter = 0; iter < 4; iter++) {
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand ||
          s.def->bit_size != 32)
         break;
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
         break;
      uint32_t mask = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      nir_scalar other = nir_scalar_is_const(a) ? b : a;
      uint32_t cleared = ~mask;
      if (!cleared) {
         s = other;
         continue;
      }
      struct share_low_bits low = known_low_bits(other, 12);
      if ((low.bits >= 32 || (cleared >> low.bits) == 0) &&
          (low.value & cleared) == 0) {
         s = other;
         continue;
      }
      break;
   }
   return s;
}

/* Whether a 32-bit iadd(x, k) or disjoint ior(x, k) cannot wrap. */
static bool
peel_const_add_step(nir_shader *shader, struct hash_table *ranges,
                    nir_scalar s, bool allow_sat,
                    nir_scalar *base_out, uint32_t *k_out, bool *is_sat_out)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_ior &&
       !(allow_sat && op == nir_op_uadd_sat))
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
      return false;

   uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
   nir_scalar other = nir_scalar_is_const(a) ? b : a;

   if (op == nir_op_uadd_sat) {
      *base_out = other;
      *k_out = k;
      *is_sat_out = true;
      return true;
   }
   if (op == nir_op_iadd) {
      if (nir_instr_as_alu(nir_def_instr(s.def))->no_unsigned_wrap ||
          add_const_no_wrap(shader, ranges, other, k)) {
         *base_out = other;
         *k_out = k;
         *is_sat_out = false;
         return true;
      }
      return false;
   }
   /* nir_op_ior: exact non-wrapping addition iff all set bits of k are
    * statically proven zero in `other`. */
   struct share_low_bits low = known_low_bits(other, 12);
   if ((low.bits >= 32 || (k >> low.bits) == 0) && (low.value & k) == 0) {
      *base_out = other;
      *k_out = k;
      *is_sat_out = false;
      return true;
   }
   return false;
}

/* Match end = const > 255, iadd.nuw(X, k), iadd.nuw(iadd.nuw(X, c), n), or
 * (when size_below_u32_max guarantees size < UINT32_MAX so a saturated
 * UINT32_MAX end is always out of bounds) the uadd_sat equivalents. Inner
 * iadd is peeled only when proven non-wrapping so wrapping additions
 * are never turned into saturating bases. */
static bool
match_end(nir_shader *shader, struct hash_table *ranges,
          nir_scalar end, bool strict_lt, bool size_below_u32_max,
          nir_scalar *x, uint32_t *c, uint32_t *n, bool *saturating)
{
   uint32_t k = 0;
   if (scalar_const(end, &k)) {
      if (k <= SHARE_BOUNDS_MAX_IMM)
         return false;
      *x = (nir_scalar){0};
      *c = strict_lt ? k : k - 1;
      *n = 1;
      *saturating = false;
      return true;
   }

   if (strict_lt) {
      /* bounds_lt_agx(data, off, limit): off < limit <=> 1 <= usub_sat(limit, off).
       * Because UINT32_MAX < limit is always false for every uint32_t limit,
       * uadd_sat(X, c) < limit <=> c + 1 <= usub_sat(limit, X) holds even when
       * limit == UINT32_MAX. Peel chains of top-level uadd_sat, non-wrapping
       * iadd, disjoint ior, and no-op iand masks. */
      nir_scalar cur = strip_noop_iand(end);
      uint32_t acc = 0;
      bool any_sat = false;
      bool peeled_nonsat = false;
      for (unsigned depth = 0; depth < 6; depth++) {
         nir_scalar next;
         uint32_t step_k = 0;
         bool step_sat = false;
         if (!peel_const_add_step(shader, ranges, cur, !peeled_nonsat,
                                  &next, &step_k, &step_sat))
            break;
         if (UINT32_MAX - acc < step_k)
            break;
         acc += step_k;
         any_sat |= step_sat;
         if (!step_sat)
            peeled_nonsat = true;
         cur = strip_noop_iand(next);
      }
      *x = cur;
      *c = acc;
      *n = 1;
      *saturating = any_sat;
      return !nir_scalar_is_const(*x);
   }

   nir_scalar cur = strip_noop_iand(end);
   nir_scalar inner;
   uint32_t outer_n = 0;
   bool outer_sat = false;
   if (!peel_const_add_step(shader, ranges, cur, size_below_u32_max,
                            &inner, &outer_n, &outer_sat))
      return false;
   if (outer_n == 0)
      return false;

   *n = outer_n;
   uint32_t acc = 0;
   bool any_sat = outer_sat;
   bool peeled_nonsat = !outer_sat;
   inner = strip_noop_iand(inner);
   for (unsigned depth = 0; depth < 4; depth++) {
      nir_scalar next;
      uint32_t step_k = 0;
      bool step_sat = false;
      if (!peel_const_add_step(shader, ranges, inner,
                               size_below_u32_max && !peeled_nonsat,
                               &next, &step_k, &step_sat))
         break;
      if (UINT32_MAX - acc < step_k)
         break;
      acc += step_k;
      any_sat |= step_sat;
      if (!step_sat)
         peeled_nonsat = true;
      inner = strip_noop_iand(next);
   }

   *x = inner;
   *c = acc;
   if (*n > SHARE_BOUNDS_MAX_IMM) {
      if (*c == 0) {
         *c = *n - 1;
         *n = 1;
      } else {
         return false;
      }
   }

   *saturating = any_sat;
   return !nir_scalar_is_const(*x);
}

static uint32_t
group_hash(const void *key)
{
   const struct bound_group *g = key;
   uint32_t h = _mesa_hash_pointer(g->x.def) ^ (g->x.comp * 31);
   return h ^ (_mesa_hash_pointer(g->size.def) * 7) ^ g->size.comp;
}

static bool
group_equal(const void *a, const void *b)
{
   const struct bound_group *x = a, *y = b;
   return nir_scalar_equal(x->x, y->x) && nir_scalar_equal(x->size, y->size);
}

static int
bound_read_cmp(const void *pa, const void *pb)
{
   const struct bound_read *a = pa, *b = pb;
   if (a->c != b->c)
      return a->c < b->c ? -1 : 1;
   if (a->n != b->n)
      return a->n < b->n ? -1 : 1;
   return (a->alu->instr.index > b->alu->instr.index) -
          (a->alu->instr.index < b->alu->instr.index);
}

static bool
share_group(nir_builder *b, struct bound_group *g, void *mem_ctx)
{
   unsigned count = util_dynarray_num_elements(&g->reads, struct bound_read);
   if (count < 2)
      return false;

   struct bound_read *reads = g->reads.data;
   qsort(reads, count, sizeof(*reads), bound_read_cmp);

   BITSET_WORD *done = BITSET_RZALLOC(mem_ctx, count);
   unsigned *win = ralloc_array(mem_ctx, unsigned, count);
   bool progress = false;

   for (unsigned i = 0; i < count; i++) {
      if (BITSET_TEST(done, i))
         continue;

      uint32_t c_min = reads[i].c;
      unsigned win_count = 0;
      unsigned alu_reads = 0;
      bool any_sat = false;
      for (unsigned j = i; j < count; j++) {
         if (BITSET_TEST(done, j))
            continue;
         if ((uint64_t)reads[j].c - c_min >= SHARE_BOUNDS_MAX_IMM)
            break;
         if ((uint64_t)reads[j].c - c_min + reads[j].n <= SHARE_BOUNDS_MAX_IMM) {
            win[win_count++] = j;
            alu_reads +=
               reads[j].alu->op == nir_op_bounds_agx || reads[j].c > 0;
            any_sat |= reads[j].saturating;
         }
      }

      if (win_count < 2 || alu_reads < 2)
         continue;

      unsigned earliest = win[0];
      for (unsigned k = 1; k < win_count; k++) {
         if (reads[win[k]].alu->instr.index < reads[earliest].alu->instr.index)
            earliest = win[k];
      }

      b->cursor = nir_before_instr(&reads[earliest].alu->instr);

      nir_def *base;
      if (g->x.def) {
         nir_def *x = nir_mov_scalar(b, g->x);
         if (!c_min) {
            base = x;
         } else if (any_sat) {
            base = nir_uadd_sat(b, x, nir_imm_int(b, c_min));
         } else {
            base = nir_iadd_imm(b, x, c_min);
            nir_instr_as_alu(nir_def_instr(base))->no_unsigned_wrap = true;
         }
      } else {
         base = nir_imm_int(b, c_min);
      }
      nir_def *rest = nir_usub_sat(b, nir_mov_scalar(b, g->size), base);

      for (unsigned k = 0; k < win_count; k++) {
         unsigned idx = win[k];
         uint64_t imm = (uint64_t)reads[idx].c - c_min + reads[idx].n;
         b->cursor = nir_before_instr(&reads[idx].alu->instr);
         reads[idx].alu->op = nir_op_bounds_agx;
         nir_src_rewrite(&reads[idx].alu->src[1].src, nir_imm_int(b, imm));
         reads[idx].alu->src[1].swizzle[0] = 0;
         nir_src_rewrite(&reads[idx].alu->src[2].src, rest);
         reads[idx].alu->src[2].swizzle[0] = 0;
         BITSET_SET(done, idx);
      }

      progress = true;
   }

   return progress;
}

static bool
share_block(nir_builder *b, nir_block *block, bool size_below_u32_max,
            struct hash_table *ranges, void *mem_ctx)
{
   struct set *groups = NULL;
   struct util_dynarray order;

   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const bool strict_lt = alu->op == nir_op_bounds_lt_agx;
      if ((alu->op != nir_op_bounds_agx && !strict_lt) ||
          alu->def.bit_size != 32 || alu->def.num_components != 1)
         continue;

      nir_scalar end = nir_scalar_resolved(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[0]);
      nir_scalar size = nir_scalar_resolved(alu->src[2].src.ssa,
                                            alu->src[2].swizzle[0]);
      if (size.def->bit_size != 32)
         continue;

      struct bound_read read = {.alu = alu};
      nir_scalar x;
      if (!match_end(b->shader, ranges, end, strict_lt, size_below_u32_max, &x,
                     &read.c, &read.n, &read.saturating))
         continue;

      if (!groups) {
         groups = _mesa_set_create(mem_ctx, group_hash, group_equal);
         util_dynarray_init(&order, mem_ctx);
      }

      struct bound_group key = {.x = x, .size = size};
      bool found = false;
      struct set_entry *e = _mesa_set_search_or_add(groups, &key, &found);
      struct bound_group *g;
      if (!found) {
         g = ralloc(mem_ctx, struct bound_group);
         *g = key;
         util_dynarray_init(&g->reads, mem_ctx);
         e->key = g;
         util_dynarray_append(&order, g);
      } else {
         g = (struct bound_group *)e->key;
      }
      util_dynarray_append(&g->reads, read);
   }

   if (!groups)
      return false;

   bool progress = false;
   util_dynarray_foreach(&order, struct bound_group *, g)
      progress |= share_group(b, *g, mem_ctx);

   return progress;
}

/* Fold the field displacement into every immediate check of a remaining
 * byte count. With no wrap in X + k and n > 0,
 *
 *    n <= usub_sat(size, X + k) iff n + k <= usub_sat(size, X).
 *
 * This exposes a common subtraction even when sibling fields were
 * lowered in different blocks. The offset of the load itself is unchanged.
 */
static bool
fold_field_offset(nir_builder *b, nir_alu_instr *sub, void *data)
{
   if (sub->op != nir_op_usub_sat || sub->def.bit_size != 32 ||
       sub->def.num_components != 1 || nir_def_is_unused(&sub->def))
      return false;

   nir_scalar offset = nir_scalar_resolved(sub->src[1].src.ssa,
                                           sub->src[1].swizzle[0]);
   nir_scalar base;
   uint32_t k;
   bool sat;
   if (!peel_const_add_step(b->shader, NULL, offset, false, &base, &k, &sat) ||
       !k || k >= SHARE_BOUNDS_MAX_IMM ||
       !add_const_no_wrap(b->shader, NULL, base, k))
      return false;

   nir_foreach_use(use, &sub->def) {
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *check = nir_instr_as_alu(instr);
      if (check->op != nir_op_bounds_agx || use != &check->src[2].src ||
          check->def.num_components != 1 || !nir_src_is_const(check->src[1].src))
         return false;

      uint32_t n = nir_alu_src_as_uint(check->src[1]);
      if (!n || n > SHARE_BOUNDS_MAX_IMM - k)
         return false;
   }

   nir_src_rewrite(&sub->src[1].src, base.def);
   sub->src[1].swizzle[0] = base.comp;
   nir_foreach_use(use, &sub->def) {
      nir_alu_instr *check = nir_instr_as_alu(nir_src_use_instr(use));
      uint32_t n = nir_alu_src_as_uint(check->src[1]);
      b->cursor = nir_before_instr(&check->instr);
      nir_src_rewrite(&check->src[1].src, nir_imm_int(b, n + k));
      check->src[1].swizzle[0] = 0;
   }
   return true;
}

bool
agx_nir_fold_field_offsets(nir_shader *s)
{
   return nir_shader_alu_pass(s, fold_field_offset, nir_metadata_control_flow, NULL);
}

static bool
impl_has_bounds_alu(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         const nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_bounds_agx || alu->op == nir_op_bounds_lt_agx) &&
             alu->def.bit_size == 32 && alu->def.num_components == 1)
            return true;
      }
   }
   return false;
}

bool
agx_nir_share_bounds(nir_shader *s, bool size_below_u32_max)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;

   if (!impl_has_bounds_alu(impl)) {
      nir_foreach_function_impl(other, s)
         nir_no_progress(other);
      return false;
   }

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *ranges = _mesa_pointer_hash_table_create(mem_ctx);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_index_instrs(impl);

   nir_foreach_block(block, impl)
      progress |= share_block(&b, block, size_below_u32_max, ranges, mem_ctx);

   ralloc_free(mem_ctx);
   nir_foreach_function_impl(other, s) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

#define DOM_UBO_MAX_FACTS 32u
#define DOM_UBO_PREAMBLE_SLOTS 512u

struct dom_ubo_fact {
   nir_def *desc;
   uint32_t max_lt_bound; /* proven: max_lt_bound < desc.z */
};

struct dom_ubo_ctx {
   nir_function_impl *main_impl;
   nir_def *pre_def[DOM_UBO_PREAMBLE_SLOTS];
   uint8_t pre_comp[DOM_UBO_PREAMBLE_SLOTS];
   bool pre_occupied[DOM_UBO_PREAMBLE_SLOTS];
   bool pre_ambiguous[DOM_UBO_PREAMBLE_SLOTS];
   uint16_t pre_span_start[DOM_UBO_PREAMBLE_SLOTS];
   uint16_t pre_span_end[DOM_UBO_PREAMBLE_SLOTS];
   struct dom_ubo_fact facts[DOM_UBO_MAX_FACTS];
   unsigned num_facts;
   bool soft_fault;
   bool progress;
};

static void
dom_ubo_mark_ambiguous(struct dom_ubo_ctx *ctx, unsigned lo, unsigned hi)
{
   unsigned cur_lo = lo;
   unsigned cur_hi = MIN2(hi, DOM_UBO_PREAMBLE_SLOTS);
   for (unsigned i = lo; i < cur_hi; i++) {
      if (ctx->pre_occupied[i]) {
         cur_lo = MIN2(cur_lo, (unsigned)ctx->pre_span_start[i]);
         cur_hi = MAX2(cur_hi, (unsigned)ctx->pre_span_end[i]);
      }
   }
   cur_hi = MIN2(cur_hi, DOM_UBO_PREAMBLE_SLOTS);
   for (unsigned i = cur_lo; i < cur_hi; i++) {
      ctx->pre_ambiguous[i] = true;
      ctx->pre_occupied[i] = true;
      ctx->pre_def[i] = NULL;
      ctx->pre_span_start[i] = cur_lo;
      ctx->pre_span_end[i] = cur_hi;
   }
}

static bool
dom_ubo_in_main(const struct dom_ubo_ctx *ctx, const nir_def *def)
{
   nir_instr *instr = def ? nir_def_instr((nir_def *)def) : NULL;
   return instr && instr->block &&
          nir_cf_node_get_function(&instr->block->cf_node) == ctx->main_impl;
}

static bool
dom_ubo_is_uniform_def(const struct dom_ubo_ctx *ctx, const nir_def *def)
{
   if (!def)
      return false;
   if (!dom_ubo_in_main(ctx, def))
      return true;
   return !def->divergent;
}

static nir_scalar
dom_ubo_chase_scalar(nir_scalar s, const struct dom_ubo_ctx *ctx)
{
   s = nir_scalar_chase_movs(s);
   if (dom_ubo_in_main(ctx, s.def) &&
       nir_def_instr(s.def)->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
      if (intr->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
         unsigned base = nir_intrinsic_base(intr);
         unsigned stride = MAX2(1u, DIV_ROUND_UP(s.def->bit_size, 16u));
         unsigned slot = base + s.comp * stride;
         if (slot + stride <= DOM_UBO_PREAMBLE_SLOTS && ctx->pre_def[slot] &&
             ctx->pre_def[slot]->bit_size == s.def->bit_size) {
            bool clean = true;
            for (unsigned h = slot; h < slot + stride; h++) {
               if (ctx->pre_ambiguous[h]) {
                  clean = false;
                  break;
               }
            }
            if (clean) {
               s = nir_scalar_chase_movs(
                  nir_get_scalar(ctx->pre_def[slot], ctx->pre_comp[slot]));
            }
         }
      }
   }
   return s;
}

static bool
dom_ubo_expr_equal(nir_scalar a, nir_scalar b, const struct dom_ubo_ctx *ctx,
                   unsigned depth)
{
   if (depth > 8)
      return false;

   a = dom_ubo_chase_scalar(a, ctx);
   b = dom_ubo_chase_scalar(b, ctx);

   if (a.def == b.def && a.comp == b.comp)
      return true;

   if (a.def->bit_size != b.def->bit_size)
      return false;

   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   if (nir_def_instr(a.def)->type != nir_def_instr(b.def)->type)
      return false;

   switch (nir_def_instr(a.def)->type) {
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *ia = nir_instr_as_intrinsic(nir_def_instr(a.def));
      nir_intrinsic_instr *ib = nir_instr_as_intrinsic(nir_def_instr(b.def));
      if (ia->intrinsic != ib->intrinsic || a.comp != b.comp ||
          ia->def.num_components != ib->def.num_components)
         return false;

      switch (ia->intrinsic) {
      case nir_intrinsic_load_preamble:
         return nir_intrinsic_base(ia) == nir_intrinsic_base(ib) &&
                nir_intrinsic_preamble_class(ia) ==
                   nir_intrinsic_preamble_class(ib);
      case nir_intrinsic_load_descriptor_set_agx:
         return nir_intrinsic_desc_set(ia) == nir_intrinsic_desc_set(ib);
      case nir_intrinsic_load_constant_agx:
         return nir_intrinsic_base(ia) == nir_intrinsic_base(ib) &&
                nir_intrinsic_format(ia) == nir_intrinsic_format(ib) &&
                nir_intrinsic_sign_extend(ia) ==
                   nir_intrinsic_sign_extend(ib) &&
                ia->src[0].ssa->num_components == 1 &&
                ib->src[0].ssa->num_components == 1 &&
                ia->src[1].ssa->num_components == 1 &&
                ib->src[1].ssa->num_components == 1 &&
                dom_ubo_expr_equal(nir_get_scalar(ia->src[0].ssa, 0),
                                   nir_get_scalar(ib->src[0].ssa, 0), ctx,
                                   depth + 1) &&
                dom_ubo_expr_equal(nir_get_scalar(ia->src[1].ssa, 0),
                                   nir_get_scalar(ib->src[1].ssa, 0), ctx,
                                   depth + 1);
      default:
         return false;
      }
   }
   case nir_instr_type_alu: {
      nir_alu_instr *aa = nir_instr_as_alu(nir_def_instr(a.def));
      nir_alu_instr *ab = nir_instr_as_alu(nir_def_instr(b.def));
      if (aa->op != ab->op)
         return false;

      bool commutative = false;
      switch (aa->op) {
      case nir_op_iadd:
      case nir_op_imul:
      case nir_op_umin:
      case nir_op_umax:
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
         commutative = true;
         break;
      case nir_op_isub:
      case nir_op_ishl:
      case nir_op_ushr:
      case nir_op_ishr:
      case nir_op_imadshl_agx:
      case nir_op_u2u32:
      case nir_op_u2u64:
      case nir_op_i2i32:
      case nir_op_pack_64_2x32_split:
      case nir_op_unpack_64_2x32_split_x:
      case nir_op_unpack_64_2x32_split_y:
      case nir_op_bcsel:
         break;
      default:
         return false;
      }

      unsigned n = nir_op_infos[aa->op].num_inputs;
      bool direct = true;
      for (unsigned i = 0; i < n; i++) {
         nir_scalar sa = nir_scalar_chase_alu_src(a, i);
         nir_scalar sb = nir_scalar_chase_alu_src(b, i);
         if (!dom_ubo_expr_equal(sa, sb, ctx, depth + 1)) {
            direct = false;
            break;
         }
      }
      if (direct)
         return true;
      if (commutative && n == 2) {
         return dom_ubo_expr_equal(nir_scalar_chase_alu_src(a, 0),
                                   nir_scalar_chase_alu_src(b, 1), ctx,
                                   depth + 1) &&
                dom_ubo_expr_equal(nir_scalar_chase_alu_src(a, 1),
                                   nir_scalar_chase_alu_src(b, 0), ctx,
                                   depth + 1);
      }
      return false;
   }
   default:
      return false;
   }
}

static nir_def *
dom_ubo_desc_bound_from_scalar(nir_scalar s, const struct dom_ubo_ctx *ctx)
{
   s = dom_ubo_chase_scalar(s, ctx);
   if (s.comp == 2 && s.def->num_components == 4 && s.def->bit_size == 32 &&
       dom_ubo_is_uniform_def(ctx, s.def))
      return s.def;
   return NULL;
}

static bool
dom_ubo_bound_from_cmp(nir_scalar cond, bool want_true,
                       const struct dom_ubo_ctx *ctx, unsigned depth,
                       nir_def **desc_out, uint32_t *record_out)
{
   if (depth > 4)
      return false;
   cond = dom_ubo_chase_scalar(cond, ctx);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return dom_ubo_bound_from_cmp(nir_scalar_chase_alu_src(cond, 0),
                                    !want_true, ctx, depth + 1, desc_out,
                                    record_out);
   }

   switch (op) {
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ine:
   case nir_op_ieq:
      break;
   default:
      return false;
   }

   nir_scalar s0 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 0), ctx);
   nir_scalar s1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 1), ctx);

   switch (op) {
   case nir_op_ult:
      if (want_true) {
         if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) <= UINT32_MAX) {
            nir_def *desc = dom_ubo_desc_bound_from_scalar(s1, ctx);
            if (desc) {
               *desc_out = desc;
               *record_out = (uint32_t)nir_scalar_as_uint(s0);
               return true;
            }
         }
      } else {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) >= 1 &&
             nir_scalar_as_uint(s1) <= UINT32_MAX) {
            nir_def *desc = dom_ubo_desc_bound_from_scalar(s0, ctx);
            if (desc) {
               *desc_out = desc;
               *record_out = (uint32_t)(nir_scalar_as_uint(s1) - 1);
               return true;
            }
         }
      }
      return false;
   case nir_op_uge:
      if (want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) >= 1 &&
             nir_scalar_as_uint(s1) <= UINT32_MAX) {
            nir_def *desc = dom_ubo_desc_bound_from_scalar(s0, ctx);
            if (desc) {
               *desc_out = desc;
               *record_out = (uint32_t)(nir_scalar_as_uint(s1) - 1);
               return true;
            }
         }
      } else {
         if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) <= UINT32_MAX) {
            nir_def *desc = dom_ubo_desc_bound_from_scalar(s1, ctx);
            if (desc) {
               *desc_out = desc;
               *record_out = (uint32_t)nir_scalar_as_uint(s0);
               return true;
            }
         }
      }
      return false;
   case nir_op_ine:
      if (want_true) {
         nir_def *desc = NULL;
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
            desc = dom_ubo_desc_bound_from_scalar(s0, ctx);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
            desc = dom_ubo_desc_bound_from_scalar(s1, ctx);
         if (desc) {
            *desc_out = desc;
            *record_out = 0;
            return true;
         }
      }
      return false;
   case nir_op_ieq:
      if (!want_true) {
         nir_def *desc = NULL;
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
            desc = dom_ubo_desc_bound_from_scalar(s0, ctx);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
            desc = dom_ubo_desc_bound_from_scalar(s1, ctx);
         if (desc) {
            *desc_out = desc;
            *record_out = 0;
            return true;
         }
      }
      return false;
   default:
      return false;
   }
}

/* Match a bounded aligned UBO load whose OOB path redirects its 64-bit base
 * pointer to AGX_ZERO_PAGE_ADDRESS (guaranteed all-bits-zero). */
static bool
dom_ubo_zero_page_load_fact(nir_intrinsic_instr *load,
                            const struct dom_ubo_ctx *ctx, nir_def **desc_out,
                            uint32_t *record_out)
{
   if (load->intrinsic != nir_intrinsic_load_constant_agx ||
       load->def.bit_size != 32 ||
       nir_intrinsic_format(load) != PIPE_FORMAT_R32_UINT ||
       !nir_src_is_const(load->src[1]))
      return false;

   unsigned base = nir_intrinsic_base(load);
   if (base & (AGX_NIR_MEMORY_PACKED_COUNT_MASK | AGX_NIR_MEMORY_UNPACK_W8_WORD))
      return false;

   int32_t byte_off = (int16_t)(base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   int64_t idx = nir_intrinsic_sign_extend(load)
                    ? nir_src_as_int(load->src[1])
                    : (int64_t)nir_src_as_uint(load->src[1]);
   if (idx < 0 || (uint64_t)idx >= AGX_ZERO_PAGE_SIZE)
      return false;
   uint64_t scaled = (base & AGX_NIR_MEMORY_INDEX_BYTES)
                        ? (uint64_t)idx
                        : ((uint64_t)idx * 4ull << (base & 3u));
   int64_t start = (int64_t)scaled + byte_off;
   if (start < 0 ||
       (uint64_t)start + (uint64_t)load->def.num_components * 4ull >
          AGX_ZERO_PAGE_SIZE)
      return false;

   nir_scalar ptr = dom_ubo_chase_scalar(nir_get_scalar(load->src[0].ssa, 0), ctx);
   if (!nir_scalar_is_alu(ptr) ||
       nir_scalar_alu_op(ptr) != nir_op_pack_64_2x32_split)
      return false;

   nir_scalar lo = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(ptr, 0), ctx);
   nir_scalar hi = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(ptr, 1), ctx);
   if (!nir_scalar_is_alu(lo) || nir_scalar_alu_op(lo) != nir_op_bcsel ||
       !nir_scalar_is_alu(hi) || nir_scalar_alu_op(hi) != nir_op_bcsel)
      return false;

   nir_scalar lc = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(lo, 0), ctx);
   nir_scalar hc = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(hi, 0), ctx);
   if (lc.def != hc.def || lc.comp != hc.comp)
      return false;

   const uint32_t zero_lo = (uint32_t)AGX_ZERO_PAGE_ADDRESS;
   const uint32_t zero_hi = (uint32_t)(AGX_ZERO_PAGE_ADDRESS >> 32);

   nir_scalar l1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(lo, 1), ctx);
   nir_scalar l2 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(lo, 2), ctx);
   nir_scalar h1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(hi, 1), ctx);
   nir_scalar h2 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(hi, 2), ctx);

   nir_scalar desc_x, desc_y;
   bool want_true;
   if (nir_scalar_is_const(l2) && nir_scalar_as_uint(l2) == zero_lo &&
       nir_scalar_is_const(h2) && nir_scalar_as_uint(h2) == zero_hi) {
      desc_x = l1;
      desc_y = h1;
      want_true = true;
   } else if (nir_scalar_is_const(l1) && nir_scalar_as_uint(l1) == zero_lo &&
              nir_scalar_is_const(h1) && nir_scalar_as_uint(h1) == zero_hi) {
      desc_x = l2;
      desc_y = h2;
      want_true = false;
   } else {
      return false;
   }

   if (desc_x.comp != 0 || desc_y.comp != 1 || desc_x.def != desc_y.def ||
       desc_x.def->num_components != 4 || desc_x.def->bit_size != 32 ||
       !dom_ubo_is_uniform_def(ctx, desc_x.def))
      return false;

   nir_def *cmp_desc = NULL;
   uint32_t rec = 0;
   if (!dom_ubo_bound_from_cmp(lc, want_true, ctx, 0, &cmp_desc, &rec))
      return false;
   if (cmp_desc != desc_x.def)
      return false;

   *desc_out = desc_x.def;
   *record_out = rec;
   return true;
}

static void
dom_ubo_push_fact(struct dom_ubo_ctx *ctx, nir_def *desc, uint32_t max_lt_bound)
{
   if (!desc || !dom_ubo_is_uniform_def(ctx, desc) ||
       ctx->num_facts >= DOM_UBO_MAX_FACTS)
      return;
   for (unsigned i = 0; i < ctx->num_facts; i++) {
      if (ctx->facts[i].desc == desc &&
          ctx->facts[i].max_lt_bound >= max_lt_bound)
         return;
   }
   ctx->facts[ctx->num_facts++] = (struct dom_ubo_fact){
      .desc = desc,
      .max_lt_bound = max_lt_bound,
   };
}

static bool
dom_ubo_record_proven(const struct dom_ubo_ctx *ctx, nir_def *desc,
                      uint32_t record)
{
   for (unsigned i = 0; i < ctx->num_facts; i++) {
      if (record > ctx->facts[i].max_lt_bound)
         continue;
      if (ctx->facts[i].desc == desc ||
          dom_ubo_expr_equal(nir_get_scalar(ctx->facts[i].desc, 2),
                             nir_get_scalar(desc, 2), ctx, 0))
         return true;
   }
   return false;
}

static void
dom_ubo_collect_cond_facts(nir_scalar cond, bool want_true,
                           struct dom_ubo_ctx *ctx, unsigned depth);

static void
dom_ubo_add_nonzero_facts(nir_scalar x, struct dom_ubo_ctx *ctx, unsigned depth)
{
   if (depth > 8 || ctx->num_facts >= DOM_UBO_MAX_FACTS)
      return;
   x = dom_ubo_chase_scalar(x, ctx);

   if (nir_def_instr(x.def)->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(x.def));
      nir_def *desc = NULL;
      uint32_t rec = 0;
      if (dom_ubo_zero_page_load_fact(intr, ctx, &desc, &rec))
         dom_ubo_push_fact(ctx, desc, rec);
      return;
   }

   if (!nir_scalar_is_alu(x))
      return;

   switch (nir_scalar_alu_op(x)) {
   case nir_op_iand:
   case nir_op_imul:
   case nir_op_amul:
      dom_ubo_add_nonzero_facts(nir_scalar_chase_alu_src(x, 0), ctx, depth + 1);
      dom_ubo_add_nonzero_facts(nir_scalar_chase_alu_src(x, 1), ctx, depth + 1);
      break;
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
   case nir_op_ineg:
   case nir_op_u2u32:
   case nir_op_u2u16:
   case nir_op_u2u8:
   case nir_op_i2i32:
   case nir_op_i2i16:
   case nir_op_i2i8:
   case nir_op_u2f32:
   case nir_op_i2f32:
      dom_ubo_add_nonzero_facts(nir_scalar_chase_alu_src(x, 0), ctx, depth + 1);
      break;
   case nir_op_b2i32:
   case nir_op_b2i16:
   case nir_op_b2i8:
   case nir_op_b2f32:
      dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(x, 0), true, ctx,
                                 depth + 1);
      break;
   case nir_op_bcsel: {
      nir_scalar s0 = nir_scalar_chase_alu_src(x, 0);
      nir_scalar s1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(x, 1), ctx);
      nir_scalar s2 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(x, 2), ctx);
      if (nir_scalar_is_const(s1) && nir_scalar_is_const(s2)) {
         uint64_t v1 = nir_scalar_as_uint(s1);
         uint64_t v2 = nir_scalar_as_uint(s2);
         if (v1 != 0 && v2 == 0)
            dom_ubo_collect_cond_facts(s0, true, ctx, depth + 1);
         else if (v1 == 0 && v2 != 0)
            dom_ubo_collect_cond_facts(s0, false, ctx, depth + 1);
      }
      break;
   }
   default:
      break;
   }
}

static void
dom_ubo_collect_cond_facts(nir_scalar cond, bool want_true,
                           struct dom_ubo_ctx *ctx, unsigned depth)
{
   if (depth > 8 || ctx->num_facts >= DOM_UBO_MAX_FACTS)
      return;
   cond = dom_ubo_chase_scalar(cond, ctx);
   if (!nir_scalar_is_alu(cond))
      return;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(cond, 0), !want_true,
                                 ctx, depth + 1);
      return;
   }

   if (op == nir_op_iand) {
      if (want_true) {
         dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(cond, 0), true,
                                    ctx, depth + 1);
         dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(cond, 1), true,
                                    ctx, depth + 1);
      }
      return;
   }

   if (op == nir_op_ior) {
      if (!want_true) {
         dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(cond, 0), false,
                                    ctx, depth + 1);
         dom_ubo_collect_cond_facts(nir_scalar_chase_alu_src(cond, 1), false,
                                    ctx, depth + 1);
      }
      return;
   }

   if (op == nir_op_bcsel) {
      nir_scalar s0 = nir_scalar_chase_alu_src(cond, 0);
      nir_scalar s1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 1), ctx);
      nir_scalar s2 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 2), ctx);
      if (want_true) {
         if (nir_scalar_is_const(s2) && !nir_scalar_as_uint(s2)) {
            dom_ubo_collect_cond_facts(s0, true, ctx, depth + 1);
            dom_ubo_collect_cond_facts(s1, true, ctx, depth + 1);
         } else if (nir_scalar_is_const(s1) && !nir_scalar_as_uint(s1)) {
            dom_ubo_collect_cond_facts(s0, false, ctx, depth + 1);
            dom_ubo_collect_cond_facts(s2, true, ctx, depth + 1);
         }
      } else {
         if (nir_scalar_is_const(s2) && nir_scalar_as_uint(s2)) {
            dom_ubo_collect_cond_facts(s0, true, ctx, depth + 1);
            dom_ubo_collect_cond_facts(s1, false, ctx, depth + 1);
         } else if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1)) {
            dom_ubo_collect_cond_facts(s0, false, ctx, depth + 1);
            dom_ubo_collect_cond_facts(s2, false, ctx, depth + 1);
         }
      }
      return;
   }

   nir_def *cmp_desc = NULL;
   uint32_t cmp_rec = 0;
   if (dom_ubo_bound_from_cmp(cond, want_true, ctx, 0, &cmp_desc, &cmp_rec))
      dom_ubo_push_fact(ctx, cmp_desc, cmp_rec);

   switch (op) {
   case nir_op_ine:
   case nir_op_ieq:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_flt:
   case nir_op_fneu:
   case nir_op_feq:
      break;
   default:
      return;
   }

   nir_scalar s0 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 0), ctx);
   nir_scalar s1 = dom_ubo_chase_scalar(nir_scalar_chase_alu_src(cond, 1), ctx);

   switch (op) {
   case nir_op_ine:
      if (want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   case nir_op_ieq:
      if (!want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      } else {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) != 0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) != 0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   case nir_op_ult:
      if (want_true) {
         if (nir_scalar_is_const(s0))
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      } else {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) >= 1)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
      }
      break;
   case nir_op_uge:
      if (want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) >= 1)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
      } else {
         if (nir_scalar_is_const(s0))
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   case nir_op_ilt:
      if (want_true) {
         if (nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= 0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
         if (nir_scalar_is_const(s1) && nir_scalar_as_int(s1) <= 0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
      } else {
         if (nir_scalar_is_const(s1) && nir_scalar_as_int(s1) >= 1)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         if (nir_scalar_is_const(s0) && nir_scalar_as_int(s0) <= -1)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   case nir_op_ige:
      if (want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_int(s1) >= 1)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         if (nir_scalar_is_const(s0) && nir_scalar_as_int(s0) <= -1)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      } else {
         if (nir_scalar_is_const(s0) && nir_scalar_as_int(s0) >= 0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
         if (nir_scalar_is_const(s1) && nir_scalar_as_int(s1) <= 0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
      }
      break;
   case nir_op_flt:
      if (want_true) {
         if (nir_scalar_is_const(s0) && nir_scalar_as_float(s0) >= 0.0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
         if (nir_scalar_is_const(s1) && nir_scalar_as_float(s1) <= 0.0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
      }
      break;
   case nir_op_fneu:
      if (want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_float(s1) == 0.0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_float(s0) == 0.0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   case nir_op_feq:
      if (!want_true) {
         if (nir_scalar_is_const(s1) && nir_scalar_as_float(s1) == 0.0)
            dom_ubo_add_nonzero_facts(s0, ctx, depth + 1);
         else if (nir_scalar_is_const(s0) && nir_scalar_as_float(s0) == 0.0)
            dom_ubo_add_nonzero_facts(s1, ctx, depth + 1);
      }
      break;
   default:
      break;
   }
}

static bool
dom_ubo_clear_speculate_on_users(nir_def *cmp_def)
{
   struct set *visited = _mesa_pointer_set_create(NULL);
   if (!visited)
      return false;

   struct util_dynarray stack = UTIL_DYNARRAY_INIT;
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;
   bool complete = true;

   if (!_mesa_set_add(visited, cmp_def)) {
      complete = false;
      goto out;
   }
   util_dynarray_append(&stack, cmp_def);

   while (util_dynarray_num_elements(&stack, nir_def *) > 0) {
      nir_def *cur = util_dynarray_pop(&stack, nir_def *);
      nir_foreach_use_including_if(u, cur) {
         /* If the comparison (or a derived value) feeds a nir_if condition on
          * a non-soft-fault target, folding it could remove a branch guard
          * around speculatable loads inside the branch; fail closed. */
         if (nir_src_is_if(u)) {
            complete = false;
            goto out;
         }

         nir_instr *instr = nir_src_use_instr(u);
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_access(intr))
               util_dynarray_append(&intrs, intr);
            continue;
         }

         nir_def *next = NULL;
         if (instr->type == nir_instr_type_alu)
            next = &nir_instr_as_alu(instr)->def;
         else if (instr->type == nir_instr_type_phi)
            next = &nir_instr_as_phi(instr)->def;
         else
            continue;

         bool found = false;
         if (!_mesa_set_search_or_add(visited, next, &found)) {
            complete = false;
            goto out;
         }
         if (!found)
            util_dynarray_append(&stack, next);
      }
   }

   util_dynarray_foreach(&intrs, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *intr = *p;
      nir_intrinsic_set_access(
         intr, nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
   }

out:
   util_dynarray_fini(&intrs);
   util_dynarray_fini(&stack);
   _mesa_set_destroy(visited, NULL);
   return complete;
}

static void
dom_ubo_walk_cf_list(struct exec_list *cf_list, struct dom_ubo_ctx *ctx)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         if (ctx->num_facts == 0)
            break;
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 1 || alu->def.num_components != 1)
               continue;

            nir_def *desc = NULL;
            uint32_t rec = 0;
            bool fold_val = false;
            if (dom_ubo_bound_from_cmp(nir_get_scalar(&alu->def, 0), true, ctx,
                                       0, &desc, &rec) &&
                dom_ubo_record_proven(ctx, desc, rec)) {
               fold_val = true;
            } else if (dom_ubo_bound_from_cmp(nir_get_scalar(&alu->def, 0),
                                              false, ctx, 0, &desc, &rec) &&
                       dom_ubo_record_proven(ctx, desc, rec)) {
               fold_val = false;
            } else {
               continue;
            }

            if (!ctx->soft_fault && !dom_ubo_clear_speculate_on_users(&alu->def))
               continue;
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def_replace(&alu->def, nir_imm_bool(&b, fold_val));
            ctx->progress = true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
         unsigned saved = ctx->num_facts;

         dom_ubo_collect_cond_facts(cond, true, ctx, 0);
         dom_ubo_walk_cf_list(&nif->then_list, ctx);
         ctx->num_facts = saved;

         dom_ubo_collect_cond_facts(cond, false, ctx, 0);
         dom_ubo_walk_cf_list(&nif->else_list, ctx);
         ctx->num_facts = saved;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         dom_ubo_walk_cf_list(&loop->body, ctx);
         break;
      }
      default:
         break;
      }
   }
}

/*
 * Post-preamble dominator-tree CBV bounds subsumption for compute and fragment
 * shaders. Because this runs strictly after agx_nir_opt_preamble_ex() and
 * late nir_opt_peephole_select(), preamble hoisting and branch selection are
 * untouched (zero preamble evictions, zero ACCESS_CAN_SPECULATE loss prior to
 * preamble formation, zero accidental if-flattening).
 *
 * Whenever a dominating branch proves `R < desc.z` for a uniform UBO
 * descriptor (directly or via a nonzero-value guard on an aligned zero-page-
 * guarded load in main or @preamble), fold dominated constant-record bounds
 * checks `C < desc.z` (with `C <= R`) in main to true so redundant
 * `ult + 2*bcsel + pack_64` sequences collapse to the shared base pointer.
 */
static bool
dom_ubo_cf_list_has_if(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if)
         return true;
      if (node->type == nir_cf_node_loop &&
          dom_ubo_cf_list_has_if(&nir_cf_node_as_loop(node)->body))
         return true;
   }
   return false;
}

bool
agx_nir_subsume_dom_ubo_bounds(nir_shader *s, bool soft_fault)
{
   if (s->info.stage != MESA_SHADER_COMPUTE &&
       s->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;

   if (!dom_ubo_cf_list_has_if(&impl->body)) {
      nir_foreach_function_impl(other, s)
         nir_no_progress(other);
      return false;
   }

   if (!(impl->valid_metadata & nir_metadata_divergence)) {
      nir_divergence_options opts =
         s->options ? s->options->divergence_analysis_options : 0;
      nir_divergence_analysis_impl(impl, opts);
   }

   struct dom_ubo_ctx ctx = {
      .main_impl = impl,
      .soft_fault = soft_fault,
   };

   if (impl->preamble && impl->preamble->impl) {
      nir_foreach_block(block, impl->preamble->impl) {
         bool top_level = block->cf_node.parent->type == nir_cf_node_function;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_preamble ||
                nir_intrinsic_preamble_class(intr) !=
                   nir_preamble_class_general)
               continue;

            unsigned base = nir_intrinsic_base(intr);
            if (base >= DOM_UBO_PREAMBLE_SLOTS)
               continue;
            nir_def *val = intr->src[0].ssa;
            unsigned stride = MAX2(1u, DIV_ROUND_UP(val->bit_size, 16u));
            unsigned halves = stride * val->num_components;
            unsigned end = MIN2(base + halves, DOM_UBO_PREAMBLE_SLOTS);
            bool supported =
               (val->bit_size == 32) ||
               ((val->bit_size == 1 || val->bit_size == 16 ||
                 val->bit_size == 64) &&
                val->num_components == 1);

            if (!top_level || !supported) {
               dom_ubo_mark_ambiguous(&ctx, base, end);
               continue;
            }

            bool overlap = false;
            for (unsigned i = base; i < end; i++) {
               if (ctx.pre_ambiguous[i] || ctx.pre_occupied[i])
                  overlap = true;
            }
            if (overlap) {
               dom_ubo_mark_ambiguous(&ctx, base, end);
               continue;
            }

            for (unsigned c = 0; c < val->num_components; c++) {
               unsigned slot = base + c * stride;
               if (slot + stride <= DOM_UBO_PREAMBLE_SLOTS) {
                  ctx.pre_def[slot] = val;
                  ctx.pre_comp[slot] = c;
                  for (unsigned h = slot; h < slot + stride; h++) {
                     ctx.pre_occupied[h] = true;
                     ctx.pre_span_start[h] = slot;
                     ctx.pre_span_end[h] = slot + stride;
                  }
               } else if (slot < DOM_UBO_PREAMBLE_SLOTS) {
                  dom_ubo_mark_ambiguous(&ctx, slot, DOM_UBO_PREAMBLE_SLOTS);
               }
            }
         }
      }
   }

   dom_ubo_walk_cf_list(&impl->body, &ctx);

   nir_foreach_function_impl(other, s) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(ctx.progress, impl,
                       ctx.progress ? nir_metadata_control_flow
                                    : nir_metadata_all);
}
