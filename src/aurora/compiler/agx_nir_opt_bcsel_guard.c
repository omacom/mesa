/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold redundant bcsel instructions whose condition is already known at all
 * uses, either from an enclosing nir_if branch or because every intra-block
 * use flows exclusively into the corresponding arm of an outer bcsel on the
 * same (or implying) condition.
 *
 * Predicated / if-converted shaders frequently emit chains of selects such as
 *   s1 = bcsel(c, old_a, new_a)
 *   s2 = bcsel(c, old_b, alu(..., s1))
 * where s1 is only ever observed when c is false. Eliminating s1 (or
 * bypassing a surviving bcsel arm when the proven arm is zero-pressure)
 * removes dead select chains, enables subsequent constant folding and DCE,
 * and lowers register pressure and scratch spilling without duplicating live
 * ranges of surviving selects.
 */

#include <math.h>
#include <string.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/* Bound the fact set and the work spent expanding boolean expression trees.
 * Stopping early only loses opportunities to fold.
 */
#define AGX_BCSEL_GUARD_MAX       64
#define AGX_BCSEL_GUARD_MAX_DEPTH 4

/* Each fact packs (cond->index << 1) | (uint32_t)val. */
struct agx_bcsel_guard_set {
   uint32_t facts[AGX_BCSEL_GUARD_MAX];
   uint8_t count;
   bool conflicting;
};

struct agx_bcsel_ssa_cache {
   nir_function_impl *impl;
   nir_def **defs;
   unsigned count;
   bool initialized;
   nir_def *stack_defs[1024];
};

static inline void
agx_bcsel_guard_copy(struct agx_bcsel_guard_set *dst,
                     const struct agx_bcsel_guard_set *src)
{
   dst->conflicting = src->conflicting;
   if (src->conflicting) {
      dst->count = 0;
      return;
   }
   dst->count = src->count;
   if (src->count)
      memcpy(dst->facts, src->facts, src->count * sizeof(uint32_t));
}

static nir_def *const *
agx_bcsel_ensure_ssa_defs(struct agx_bcsel_ssa_cache *cache)
{
   if (cache->initialized)
      return cache->defs;

   cache->initialized = true;
   if (!cache->count)
      return NULL;

   if (cache->count <= ARRAY_SIZE(cache->stack_defs)) {
      memset(cache->stack_defs, 0, cache->count * sizeof(*cache->stack_defs));
      cache->defs = cache->stack_defs;
   } else {
      cache->defs = calloc(cache->count, sizeof(*cache->defs));
      if (!cache->defs)
         return NULL;
   }

   nir_foreach_block(b2, cache->impl) {
      nir_foreach_instr(i2, b2) {
         if (i2->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *a2 = nir_instr_as_alu(i2);
         if (a2->def.bit_size == 1 && a2->def.num_components == 1 &&
             a2->def.index < cache->count)
            cache->defs[a2->def.index] = &a2->def;
      }
   }

   return cache->defs;
}

static uint32_t
agx_bcsel_pool_push(struct agx_bcsel_guard_set **pool, unsigned *pool_count,
                    unsigned *pool_cap,
                    struct agx_bcsel_guard_set *stack_pool,
                    const struct agx_bcsel_guard_set *g)
{
   if (*pool_count == *pool_cap) {
      unsigned new_cap = (*pool_cap) * 2;
      struct agx_bcsel_guard_set *new_pool;
      if (*pool == stack_pool) {
         new_pool = malloc(new_cap * sizeof(*new_pool));
         if (!new_pool)
            return 0;
         memcpy(new_pool, stack_pool, (*pool_count) * sizeof(*new_pool));
      } else {
         new_pool = realloc(*pool, new_cap * sizeof(*new_pool));
         if (!new_pool)
            return 0;
      }
      *pool = new_pool;
      *pool_cap = new_cap;
   }

   struct agx_bcsel_guard_set *dst = &(*pool)[(*pool_count)++];
   agx_bcsel_guard_copy(dst, g);
   return *pool_count;
}

static inline bool
agx_bcsel_guard_lookup_raw(const struct agx_bcsel_guard_set *set,
                           const nir_def *cond, bool *val)
{
   const uint32_t idx = cond->index;
   for (unsigned i = 0; i < set->count; ++i) {
      if ((set->facts[i] >> 1) == idx) {
         *val = (set->facts[i] & 1u) != 0;
         return true;
      }
   }
   return false;
}

enum agx_cmp_domain {
   AGX_CMP_NONE = 0,
   AGX_CMP_INT_EQ, /* ieq / ine: compatible with signed and unsigned */
   AGX_CMP_SINT,   /* ilt / ige */
   AGX_CMP_UINT,   /* ult / uge */
   AGX_CMP_FLOAT,  /* feq / fneu / flt / fge (IEEE-754 with UNORDERED bit) */
};

static inline uint8_t
agx_swap_cmp_mask(uint8_t m)
{
   return (m & 0xau) | ((m & 0x1u) << 2) | ((m & 0x4u) >> 2);
}

/* Classify a scalar comparison into its domain and 4-bit truth mask over
 * {bit 0: LT, bit 1: EQ, bit 2: GT, bit 3: UNORDERED (float only)}. */
static bool
agx_classify_cmp(const nir_alu_instr *alu, enum agx_cmp_domain *dom,
                 uint8_t *true_mask, uint8_t *all_mask,
                 nir_scalar *lhs, nir_scalar *rhs)
{
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_ieq:
      *dom = AGX_CMP_INT_EQ;
      *true_mask = 0x2;
      *all_mask = 0x7;
      break;
   case nir_op_ine:
      *dom = AGX_CMP_INT_EQ;
      *true_mask = 0x5;
      *all_mask = 0x7;
      break;
   case nir_op_ilt:
      *dom = AGX_CMP_SINT;
      *true_mask = 0x1;
      *all_mask = 0x7;
      break;
   case nir_op_ige:
      *dom = AGX_CMP_SINT;
      *true_mask = 0x6;
      *all_mask = 0x7;
      break;
   case nir_op_ult:
      *dom = AGX_CMP_UINT;
      *true_mask = 0x1;
      *all_mask = 0x7;
      break;
   case nir_op_uge:
      *dom = AGX_CMP_UINT;
      *true_mask = 0x6;
      *all_mask = 0x7;
      break;
   case nir_op_feq:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x2;
      *all_mask = 0xf;
      break;
   case nir_op_fneu:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0xd;
      *all_mask = 0xf;
      break;
   case nir_op_flt:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x1;
      *all_mask = 0xf;
      break;
   case nir_op_fge:
      *dom = AGX_CMP_FLOAT;
      *true_mask = 0x6;
      *all_mask = 0xf;
      break;
   default:
      return false;
   }

   *lhs = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                               alu->src[0].swizzle[0]));
   *rhs = nir_scalar_chase_movs(nir_get_scalar(alu->src[1].src.ssa,
                                               alu->src[1].swizzle[0]));
   return true;
}

static bool
agx_split_var_const(nir_scalar lhs, nir_scalar rhs, nir_scalar *var_out,
                    nir_scalar *const_out, bool *swapped_out)
{
   const bool lc = nir_scalar_is_const(lhs);
   const bool rc = nir_scalar_is_const(rhs);
   if (lc == rc)
      return false;

   if (rc) {
      *var_out = lhs;
      *const_out = rhs;
      *swapped_out = false;
   } else {
      *var_out = rhs;
      *const_out = lhs;
      *swapped_out = true;
   }
   return true;
}

/* Project a 3-bit relation mask for (x vs cf) onto (x vs cq) in unsigned
 * bits-wide integer arithmetic. */
static uint8_t
agx_project_uint_const_cmp(uint8_t fmask, uint64_t cf, uint64_t cq,
                           unsigned bits)
{
   const uint64_t max_u = BITFIELD64_MASK(bits);
   if (cf == 0)
      fmask &= ~0x1u;
   if (cf == max_u)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = 0;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u) {
         qmask |= 0x2u;
         if (cq < max_u)
            qmask |= 0x4u;
         if (cq - cf > 1u)
            qmask |= 0x1u;
      }
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u) {
         qmask |= 0x2u;
         if (cq > 0)
            qmask |= 0x1u;
         if (cf - cq > 1u)
            qmask |= 0x4u;
      }
   }
   return qmask;
}

/* Project a 3-bit relation mask for (x vs cf) onto (x vs cq) in signed
 * bits-wide integer arithmetic. */
static uint8_t
agx_project_sint_const_cmp(uint8_t fmask, int64_t cf, int64_t cq, unsigned bits)
{
   const int64_t max_s = (int64_t)((UINT64_C(1) << (bits - 1)) - 1u);
   const int64_t min_s = -max_s - 1;
   if (cf == min_s)
      fmask &= ~0x1u;
   if (cf == max_s)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = 0;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u) {
         qmask |= 0x2u;
         if (cq < max_s)
            qmask |= 0x4u;
         if ((uint64_t)cq - (uint64_t)cf > 1u)
            qmask |= 0x1u;
      }
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u) {
         qmask |= 0x2u;
         if (cq > min_s)
            qmask |= 0x1u;
         if ((uint64_t)cf - (uint64_t)cq > 1u)
            qmask |= 0x4u;
      }
   }
   return qmask;
}

static bool
agx_float_const_is_subnormal(nir_scalar c)
{
   const uint64_t raw = nir_scalar_as_uint(c);
   switch (c.def->bit_size) {
   case 16:
      return (raw & 0x7c00u) == 0 && (raw & 0x03ffu) != 0;
   case 32:
      return (raw & 0x7f800000u) == 0 && (raw & 0x007fffffu) != 0;
   case 64:
      return (raw & UINT64_C(0x7ff0000000000000)) == 0 &&
             (raw & UINT64_C(0x000fffffffffffff)) != 0;
   default:
      return true;
   }
}

/* Project a 4-bit IEEE-754 relation mask (preserving UNORDERED/NaN bit 0x8)
 * for (x vs cf) onto (x vs cq) for non-NaN constants cf and cq. */
static uint8_t
agx_project_float_const_cmp(uint8_t fmask, double cf, double cq)
{
   if (cf == -INFINITY)
      fmask &= ~0x1u;
   if (cf == INFINITY)
      fmask &= ~0x4u;
   if (cf == cq)
      return fmask;

   uint8_t qmask = fmask & 0x8u;
   if (cf < cq) {
      if (fmask & 0x3u)
         qmask |= 0x1u;
      if (fmask & 0x4u)
         qmask |= (cq == INFINITY ? 0x3u : 0x7u);
   } else {
      if (fmask & 0x6u)
         qmask |= 0x4u;
      if (fmask & 0x1u)
         qmask |= (cq == -INFINITY ? 0x6u : 0x7u);
   }
   return qmask;
}

static bool
agx_bcsel_guard_lookup_cmp(const struct agx_bcsel_guard_set *set,
                           struct agx_bcsel_ssa_cache *ssa_cache,
                           const nir_alu_instr *qalu, bool *val)
{
   if (set->count == 0)
      return false;

   enum agx_cmp_domain qdom;
   uint8_t qtrue, qall;
   nir_scalar qlhs, qrhs;
   if (!agx_classify_cmp(qalu, &qdom, &qtrue, &qall, &qlhs, &qrhs))
      return false;

   nir_def *const *ssa_defs = agx_bcsel_ensure_ssa_defs(ssa_cache);
   if (!ssa_defs)
      return false;
   const unsigned ssa_defs_count = ssa_cache->count;

   nir_scalar qvar = {0}, qconst = {0};
   bool q_swapped = false;
   const bool q_has_const =
      agx_split_var_const(qlhs, qrhs, &qvar, &qconst, &q_swapped);

   uint8_t possible = qall;
   bool any_ordered_fact = false;
   uint8_t possible_uint = 0x7, possible_sint = 0x7;
   bool any_uint = false, any_sint = false;

   for (unsigned i = 0; i < set->count; ++i) {
      const uint32_t fidx = set->facts[i] >> 1;
      if (fidx >= ssa_defs_count)
         continue;
      nir_def *fdef = ssa_defs[fidx];
      if (!fdef)
         continue;
      nir_instr *fi = nir_def_instr(fdef);
      if (fi->type != nir_instr_type_alu)
         continue;

      enum agx_cmp_domain fdom;
      uint8_t ftrue, fall;
      nir_scalar flhs, frhs;
      if (!agx_classify_cmp(nir_instr_as_alu(fi), &fdom, &ftrue, &fall,
                            &flhs, &frhs))
         continue;

      if (fdom != qdom &&
          !(fdom == AGX_CMP_INT_EQ &&
            (qdom == AGX_CMP_SINT || qdom == AGX_CMP_UINT)) &&
          !(qdom == AGX_CMP_INT_EQ &&
            (fdom == AGX_CMP_SINT || fdom == AGX_CMP_UINT)))
         continue;

      const bool fval = (set->facts[i] & 1u) != 0;
      uint8_t fmask = fval ? ftrue : (fall & ~ftrue);

      const bool direct =
         nir_scalar_equal(flhs, qlhs) && nir_scalar_equal(frhs, qrhs);
      const bool swapped =
         !direct &&
         nir_scalar_equal(flhs, qrhs) && nir_scalar_equal(frhs, qlhs);
      if (direct || swapped) {
         if (swapped)
            fmask = agx_swap_cmp_mask(fmask);

         if (qdom == AGX_CMP_INT_EQ) {
            /* Keep signed and unsigned facts separate so SLT/ULT bits never mix. */
            if (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) {
               possible_uint &= fmask;
               any_uint = true;
            }
            if (fdom == AGX_CMP_SINT || fdom == AGX_CMP_INT_EQ) {
               possible_sint &= fmask;
               any_sint = true;
            }
         } else {
            possible &= fmask;
            any_ordered_fact = true;
         }
         continue;
      }

      if (!q_has_const)
         continue;

      nir_scalar fvar = {0}, fconst = {0};
      bool f_swapped = false;
      if (!agx_split_var_const(flhs, frhs, &fvar, &fconst, &f_swapped) ||
          !nir_scalar_equal(fvar, qvar) ||
          fconst.def->bit_size != qconst.def->bit_size)
         continue;

      if (f_swapped)
         fmask = agx_swap_cmp_mask(fmask);

      if (qdom == AGX_CMP_FLOAT) {
         if (agx_float_const_is_subnormal(fconst) ||
             agx_float_const_is_subnormal(qconst))
            continue;
         const double cf = nir_scalar_as_float(fconst);
         const double cq = nir_scalar_as_float(qconst);
         if (isnan(cf) || isnan(cq))
            continue;
         uint8_t qmask = agx_project_float_const_cmp(fmask, cf, cq);
         if (q_swapped)
            qmask = agx_swap_cmp_mask(qmask);
         possible &= qmask;
         any_ordered_fact = true;
         continue;
      }

      const unsigned bits = qconst.def->bit_size;
      if (bits < 1 || bits > 64)
         continue;

      if (qdom == AGX_CMP_UINT) {
         uint8_t qmask = agx_project_uint_const_cmp(
            fmask, nir_scalar_as_uint(fconst), nir_scalar_as_uint(qconst),
            bits);
         if (q_swapped)
            qmask = agx_swap_cmp_mask(qmask);
         possible &= qmask;
         any_ordered_fact = true;
      } else if (qdom == AGX_CMP_SINT) {
         uint8_t qmask = agx_project_sint_const_cmp(
            fmask, nir_scalar_as_int(fconst), nir_scalar_as_int(qconst), bits);
         if (q_swapped)
            qmask = agx_swap_cmp_mask(qmask);
         possible &= qmask;
         any_ordered_fact = true;
      } else {
         if (fdom == AGX_CMP_UINT || fdom == AGX_CMP_INT_EQ) {
            uint8_t um = agx_project_uint_const_cmp(
               fmask, nir_scalar_as_uint(fconst), nir_scalar_as_uint(qconst),
               bits);
            if (q_swapped)
               um = agx_swap_cmp_mask(um);
            possible_uint &= um;
            any_uint = true;
         }
         if (fdom == AGX_CMP_SINT || fdom == AGX_CMP_INT_EQ) {
            uint8_t sm = agx_project_sint_const_cmp(
               fmask, nir_scalar_as_int(fconst), nir_scalar_as_int(qconst),
               bits);
            if (q_swapped)
               sm = agx_swap_cmp_mask(sm);
            possible_sint &= sm;
            any_sint = true;
         }
      }
   }

   if (qdom == AGX_CMP_INT_EQ) {
      if ((any_uint && possible_uint == 0) ||
          (any_sint && possible_sint == 0))
         return false;
      bool proven_true = false, proven_false = false;
      if (any_uint) {
         if ((possible_uint & qtrue) == possible_uint)
            proven_true = true;
         else if ((possible_uint & qtrue) == 0)
            proven_false = true;
      }
      if (any_sint) {
         if ((possible_sint & qtrue) == possible_sint)
            proven_true = true;
         else if ((possible_sint & qtrue) == 0)
            proven_false = true;
      }
      if (proven_true == proven_false)
         return false;
      *val = proven_true;
      return true;
   }

   if (!any_ordered_fact || possible == 0)
      return false;
   if ((possible & qtrue) == possible) {
      *val = true;
      return true;
   }
   if ((possible & qtrue) == 0) {
      *val = false;
      return true;
   }
   return false;
}

static bool
agx_bcsel_guard_lookup_depth(const struct agx_bcsel_guard_set *set,
                             struct agx_bcsel_ssa_cache *ssa_cache,
                             const nir_def *cond, bool *val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
      return false;

   if (agx_bcsel_guard_lookup_raw(set, cond, val))
      return true;

   nir_instr *ci = nir_def_instr((nir_def *)cond);
   if (ci->type == nir_instr_type_load_const) {
      *val = nir_instr_as_load_const(ci)->value[0].b;
      return true;
   }

   if (ci->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (ssa_cache &&
       agx_bcsel_guard_lookup_cmp(set, ssa_cache, alu, val))
      return true;

   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH)
      return false;

   switch (alu->op) {
   case nir_op_mov:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1)
         return agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, val,
                                             depth + 1);
      return false;
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, val,
                                       depth + 1)) {
         *val = !*val;
         return true;
      }
      return false;
   case nir_op_iand: {
      bool v0, v1;
      bool k0 = alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && !v0) {
         *val = false;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[1].src.ssa, &v1,
                                             depth + 1);
      if (k1 && !v1) {
         *val = false;
         return true;
      }
      if (k0 && k1) {
         *val = true;
         return true;
      }
      return false;
   }
   case nir_op_ior: {
      bool v0, v1;
      bool k0 = alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[0].src.ssa, &v0,
                                             depth + 1);
      if (k0 && v0) {
         *val = true;
         return true;
      }
      bool k1 = alu->src[1].src.ssa->bit_size == 1 &&
                alu->src[1].src.ssa->num_components == 1 &&
                agx_bcsel_guard_lookup_depth(set, ssa_cache,
                                             alu->src[1].src.ssa, &v1,
                                             depth + 1);
      if (k1 && v1) {
         *val = true;
         return true;
      }
      if (k0 && k1) {
         *val = false;
         return true;
      }
      return false;
   }
   case nir_op_ixor:
   case nir_op_ieq:
   case nir_op_ine: {
      bool v0, v1;
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          alu->src[1].src.ssa->bit_size == 1 &&
          alu->src[1].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, &v0,
                                       depth + 1) &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[1].src.ssa, &v1,
                                       depth + 1)) {
         *val = (alu->op == nir_op_ieq) ? (v0 == v1) : (v0 != v1);
         return true;
      }
      return false;
   }
   case nir_op_bcsel: {
      bool vc;
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1 &&
          agx_bcsel_guard_lookup_depth(set, ssa_cache, alu->src[0].src.ssa, &vc,
                                       depth + 1)) {
         const nir_def *arm = alu->src[vc ? 1 : 2].src.ssa;
         if (arm->bit_size == 1 && arm->num_components == 1)
            return agx_bcsel_guard_lookup_depth(set, ssa_cache, arm, val,
                                                depth + 1);
      }
      return false;
   }
   default:
      return false;
   }
}

static inline bool
agx_bcsel_guard_lookup(const struct agx_bcsel_guard_set *set,
                       struct agx_bcsel_ssa_cache *ssa_cache,
                       const nir_def *cond, bool *val)
{
   return agx_bcsel_guard_lookup_depth(set, ssa_cache, cond, val, 0);
}

static void
agx_bcsel_guard_add(struct agx_bcsel_guard_set *set, const nir_def *cond,
                    bool val, unsigned depth)
{
   if (set->conflicting || !cond || cond->bit_size != 1 ||
       cond->num_components != 1)
      return;

   bool known;
   if (agx_bcsel_guard_lookup_raw(set, cond, &known)) {
      /* A contradictory guard describes an unobservable use. Don't pick
       * an arm based on which fact we happened to visit first.
       */
      set->conflicting = known != val;
      return;
   }

   if (set->count == AGX_BCSEL_GUARD_MAX)
      return;

   set->facts[set->count++] = (cond->index << 1) | (uint32_t)val;

   nir_instr *def_instr = nir_def_instr((nir_def *)cond);
   if (depth >= AGX_BCSEL_GUARD_MAX_DEPTH ||
       def_instr->type != nir_instr_type_alu)
      return;

   const nir_alu_instr *alu = nir_instr_as_alu(def_instr);
   switch (alu->op) {
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1) {
         agx_bcsel_guard_add(set, alu->src[0].src.ssa, !val, depth + 1);
      }
      break;
   case nir_op_iand:
      if (val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, true, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
      }
      break;
   case nir_op_ior:
      if (!val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, false, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
      }
      break;
   case nir_op_bcsel: {
      if (alu->src[0].src.ssa->bit_size != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;
      const nir_def *c = alu->src[0].src.ssa;
      bool s1_const = nir_src_is_const(alu->src[1].src);
      bool s2_const = nir_src_is_const(alu->src[2].src);
      bool s1_sc = alu->src[1].src.ssa->bit_size == 1 &&
                   alu->src[1].src.ssa->num_components == 1;
      bool s2_sc = alu->src[2].src.ssa->bit_size == 1 &&
                   alu->src[2].src.ssa->num_components == 1;
      if (val) {
         if (s2_const &&
             !nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
         } else if (s1_const &&
                    !nir_src_comp_as_bool(alu->src[1].src,
                                          alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, true, depth + 1);
         }
      } else {
         if (s1_const &&
             nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, false, depth + 1);
         } else if (s2_const &&
                    nir_src_comp_as_bool(alu->src[2].src,
                                         alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
         }
      }
      break;
   }
   default:
      break;
   }
}

static inline void
agx_bcsel_guard_intersect(struct agx_bcsel_guard_set *dst,
                          const struct agx_bcsel_guard_set *src)
{
   /* An unobservable use can't constrain the other uses. If all uses
    * conflict, keep the marker so lookup cannot select either arm.
    */
   if (src->conflicting)
      return;
   if (dst->conflicting) {
      agx_bcsel_guard_copy(dst, src);
      return;
   }

   unsigned out = 0;
   for (unsigned i = 0; i < dst->count; ++i) {
      const uint32_t f = dst->facts[i];
      for (unsigned j = 0; j < src->count; ++j) {
         if (src->facts[j] == f) {
            dst->facts[out++] = f;
            break;
         }
      }
   }
   dst->count = out;
}

static inline bool
agx_has_scalar_guard(const nir_alu_instr *alu)
{
   return alu->op == nir_op_bcsel && alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1;
}

static bool
agx_bcsel_arms_equal(const nir_alu_instr *alu)
{
   if (alu->op != nir_op_bcsel)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                          alu->src[1].swizzle[c]);
      nir_scalar s2 = nir_scalar_resolved(alu->src[2].src.ssa,
                                          alu->src[2].swizzle[c]);
      if (!nir_scalar_equal(s1, s2))
         return false;
   }
   return true;
}

static inline bool
agx_def_is_zero_pressure(const nir_def *d)
{
   const nir_instr *i = nir_def_instr((nir_def *)d);
   if (i->type == nir_instr_type_load_const || i->type == nir_instr_type_undef)
      return true;
   if (i->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_preamble)
      return true;
   return false;
}

static void
agx_collect_cf_guards(nir_block *block, struct agx_bcsel_guard_set *out)
{
   out->count = 0;
   out->conflicting = false;
   nir_cf_node *node = &block->cf_node;
   while (node->parent && node->parent->type != nir_cf_node_function) {
      if (node->parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node->parent);
         nir_cf_node *first = node;
         while (!nir_cf_node_is_first(first))
            first = nir_cf_node_prev(first);
         bool in_then = (&first->node == exec_list_get_head(&nif->then_list));
         agx_bcsel_guard_add(out, nif->condition.ssa, in_then, 0);
      }
      node = node->parent;
   }
}

static bool
impl_has_candidate_bcsel(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (agx_has_scalar_guard(alu) || agx_bcsel_arms_equal(alu))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_bcsel_guard(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      if (!impl_has_candidate_bcsel(impl)) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_index_ssa_defs(impl);
      if (impl->ssa_alloc >= (1u << 31)) {
         nir_no_progress(impl);
         continue;
      }

      uint32_t stack_guard_id[2048];
      uint32_t *guard_id = stack_guard_id;
      unsigned guard_id_cap = ARRAY_SIZE(stack_guard_id);

      struct agx_bcsel_guard_set stack_pool[32];
      struct agx_bcsel_guard_set *pool = stack_pool;
      unsigned pool_cap = ARRAY_SIZE(stack_pool);

      struct agx_bcsel_ssa_cache ssa_cache = {
         .impl = impl,
         .defs = NULL,
         .count = impl->ssa_alloc,
         .initialized = false,
      };

      nir_foreach_block(block, impl) {
         struct agx_bcsel_guard_set cf_guards;
         agx_collect_cf_guards(block, &cf_guards);

         /* SSA indices are consecutive within each block. Only ALU uses
          * in this block consult the table, so reuse it across blocks.
          */
         unsigned first = UINT_MAX, last = 0;
         bool candidate = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            first = MIN2(first, alu->def.index);
            last = alu->def.index;
            candidate |= agx_has_scalar_guard(alu) || agx_bcsel_arms_equal(alu);
            if (!candidate && cf_guards.count > 0) {
               unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
               for (unsigned s = 0; s < num_inputs; ++s) {
                  if (nir_def_is_alu(alu->src[s].src.ssa) &&
                      agx_has_scalar_guard(nir_def_as_alu(alu->src[s].src.ssa))) {
                     candidate = true;
                     break;
                  }
               }
            }
         }

         if (!candidate)
            continue;

         unsigned pool_count = 0;
         uint32_t conflicting_id = 0;
         bool pool_oom = false;

         if (!cf_guards.conflicting) {
            unsigned size = last - first + 1;
            if (size > guard_id_cap) {
               uint32_t *new_ids = malloc(size * sizeof(*new_ids));
               if (!new_ids)
                  break;
               if (guard_id != stack_guard_id)
                  free(guard_id);
               guard_id = new_ids;
               guard_id_cap = size;
            }

            /* Walk backwards so the guard ID for every local ALU use is
             * initialized before its sources. Sentinel ID 0 represents
             * cf_guards; k > 0 references immutable pool[k - 1].
             */
            nir_foreach_instr_reverse(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;

               nir_alu_instr *alu = nir_instr_as_alu(instr);
               struct agx_bcsel_guard_set g;
               uint32_t cur_id = 0;
               bool first_use = true;
               bool have_local = false;

               nir_foreach_use_including_if(use_src, &alu->def) {
                  if (nir_src_is_if(use_src)) {
                     cur_id = 0;
                     have_local = false;
                     first_use = false;
                     break;
                  }
                  nir_instr *use_instr = nir_src_use_instr(use_src);
                  if (use_instr->block != block ||
                      use_instr->type != nir_instr_type_alu) {
                     cur_id = 0;
                     have_local = false;
                     first_use = false;
                     break;
                  }

                  nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
                  uint32_t use_id = guard_id[use_alu->def.index - first];

                  bool adds_guard = false;
                  bool guard_val = false;
                  if (agx_has_scalar_guard(use_alu)) {
                     nir_alu_src *asrc = container_of(use_src, nir_alu_src, src);
                     unsigned src_idx = asrc - use_alu->src;
                     if (src_idx == 1 || src_idx == 2) {
                        adds_guard = true;
                        guard_val = (src_idx == 1);
                     }
                  }

                  if (!adds_guard) {
                     if (use_id == 0) {
                        /* Every non-conflicting guard set in this block is a
                         * superset of cf_guards, and intersecting conflicting
                         * with cf_guards yields cf_guards.
                         */
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     const struct agx_bcsel_guard_set *src = &pool[use_id - 1];
                     if (first_use) {
                        cur_id = use_id;
                        first_use = false;
                     } else if (src->conflicting) {
                        /* Intersecting with an unobservable use is a no-op. */
                     } else if (!have_local) {
                        assert(cur_id != 0);
                        if (cur_id == use_id) {
                           /* Identical pool entry: S ∩ S = S. */
                        } else if (pool[cur_id - 1].conflicting) {
                           cur_id = use_id;
                        } else {
                           agx_bcsel_guard_copy(&g, &pool[cur_id - 1]);
                           have_local = true;
                           agx_bcsel_guard_intersect(&g, src);
                           if (!g.conflicting && g.count == cf_guards.count) {
                              cur_id = 0;
                              have_local = false;
                              break;
                           }
                        }
                     } else if (g.conflicting) {
                        cur_id = use_id;
                        have_local = false;
                     } else {
                        agx_bcsel_guard_intersect(&g, src);
                        if (!g.conflicting && g.count == cf_guards.count) {
                           cur_id = 0;
                           have_local = false;
                           break;
                        }
                     }
                  } else {
                     const struct agx_bcsel_guard_set *base =
                        use_id ? &pool[use_id - 1] : &cf_guards;
                     if (base->conflicting) {
                        if (first_use) {
                           cur_id = use_id;
                           first_use = false;
                        }
                        continue;
                     }

                     struct agx_bcsel_guard_set eg;
                     agx_bcsel_guard_copy(&eg, base);
                     agx_bcsel_guard_add(&eg, use_alu->src[0].src.ssa,
                                         guard_val, 0);

                     if (eg.conflicting) {
                        if (first_use) {
                           g.count = 0;
                           g.conflicting = true;
                           have_local = true;
                           first_use = false;
                        }
                        continue;
                     }

                     if (eg.count == cf_guards.count) {
                        cur_id = 0;
                        have_local = false;
                        first_use = false;
                        break;
                     }

                     if (first_use) {
                        if (use_id != 0 && eg.count == base->count) {
                           cur_id = use_id;
                        } else {
                           agx_bcsel_guard_copy(&g, &eg);
                           have_local = true;
                        }
                        first_use = false;
                     } else if (!have_local) {
                        assert(cur_id != 0);
                        if (cur_id == use_id && eg.count == base->count) {
                           /* Identical guard set: S ∩ S = S. */
                        } else if (pool[cur_id - 1].conflicting) {
                           if (use_id != 0 && eg.count == base->count) {
                              cur_id = use_id;
                           } else {
                              agx_bcsel_guard_copy(&g, &eg);
                              have_local = true;
                           }
                        } else {
                           agx_bcsel_guard_copy(&g, &pool[cur_id - 1]);
                           have_local = true;
                           agx_bcsel_guard_intersect(&g, &eg);
                           if (!g.conflicting && g.count == cf_guards.count) {
                              cur_id = 0;
                              have_local = false;
                              break;
                           }
                        }
                     } else if (g.conflicting) {
                        if (use_id != 0 && eg.count == base->count) {
                           cur_id = use_id;
                           have_local = false;
                        } else {
                           agx_bcsel_guard_copy(&g, &eg);
                        }
                     } else {
                        agx_bcsel_guard_intersect(&g, &eg);
                        if (!g.conflicting && g.count == cf_guards.count) {
                           cur_id = 0;
                           have_local = false;
                           break;
                        }
                     }
                  }
               }

               uint32_t final_id;
               if (first_use) {
                  final_id = 0;
               } else if (!have_local) {
                  final_id = cur_id;
               } else if (g.conflicting) {
                  if (!conflicting_id) {
                     conflicting_id =
                        agx_bcsel_pool_push(&pool, &pool_count, &pool_cap,
                                            stack_pool, &g);
                     if (!conflicting_id) {
                        pool_oom = true;
                        break;
                     }
                  }
                  final_id = conflicting_id;
               } else if (g.count == cf_guards.count) {
                  final_id = 0;
               } else {
                  final_id = agx_bcsel_pool_push(&pool, &pool_count, &pool_cap,
                                                 stack_pool, &g);
                  if (!final_id) {
                     pool_oom = true;
                     break;
                  }
               }

               guard_id[alu->def.index - first] = final_id;
            }

            if (pool_oom)
               break;
         }

         /* A forward walk eliminates proven selects before their users. */
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const struct agx_bcsel_guard_set *g;
            if (cf_guards.conflicting) {
               g = &cf_guards;
            } else {
               uint32_t gid = guard_id[alu->def.index - first];
               g = gid ? &pool[gid - 1] : &cf_guards;
            }

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                  ssa_cache.defs[alu->def.index] = NULL;
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            if (agx_has_scalar_guard(alu)) {
               bool val;
               if (agx_bcsel_guard_lookup(g, &ssa_cache, alu->src[0].src.ssa,
                                          &val)) {
                  /* The proof covers every use. Compose the arm's swizzle
                   * into ALU consumers. Insert any move for other uses before
                   * the select so this walk skips the new definition, which
                   * has no entry in the guard table.
                   */
                  nir_builder b = nir_builder_at(nir_before_instr(instr));
                  nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                    alu->src[val ? 1 : 2]);
                  if (ssa_cache.defs && alu->def.index < ssa_cache.count)
                     ssa_cache.defs[alu->def.index] = NULL;
                  nir_instr_remove(instr);
                  impl_progress = true;
                  continue;
               }
            }

            if (g->conflicting)
               continue;

            unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
            bool alu_is_guard = agx_has_scalar_guard(alu);
            for (unsigned s = 0; s < num_inputs; ++s) {
               nir_alu_src *src = &alu->src[s];
               if (!nir_def_is_alu(src->src.ssa))
                  continue;
               nir_alu_instr *sel = nir_def_as_alu(src->src.ssa);
               if (!agx_has_scalar_guard(sel))
                  continue;

               struct agx_bcsel_guard_set eg;
               const struct agx_bcsel_guard_set *use_g = g;
               if (alu_is_guard && (s == 1 || s == 2)) {
                  agx_bcsel_guard_copy(&eg, g);
                  agx_bcsel_guard_add(&eg, alu->src[0].src.ssa, s == 1, 0);
                  use_g = &eg;
               }

               bool val;
               if (!agx_bcsel_guard_lookup(use_g, &ssa_cache,
                                           sel->src[0].src.ssa, &val))
                  continue;

               /* Other uses keep this select live. Bypass only arms
                * that cannot extend a live range.
                */
               nir_alu_src *arm = &sel->src[val ? 1 : 2];
               if (!agx_def_is_zero_pressure(arm->src.ssa))
                  continue;

               unsigned comps = nir_ssa_alu_instr_src_components(alu, s);
               nir_src_rewrite(&src->src, arm->src.ssa);
               for (unsigned c = 0; c < comps; ++c)
                  src->swizzle[c] = arm->swizzle[src->swizzle[c]];
               impl_progress = true;
            }
         }
      }

      if (ssa_cache.defs && ssa_cache.defs != ssa_cache.stack_defs)
         free(ssa_cache.defs);
      if (pool != stack_pool)
         free(pool);
      if (guard_id != stack_guard_id)
         free(guard_id);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
agx_tex_srcs_convergent(const nir_tex_instr *tex, unsigned group)
{
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      bool match = false;
      switch (tex->src[i].src_type) {
      case nir_tex_src_texture_deref:
      case nir_tex_src_texture_handle:
      case nir_tex_src_texture_offset:
      case nir_tex_src_texture_heap_offset:
      case nir_tex_src_texture_deref_intrinsic:
         match = (group == 0);
         break;
      case nir_tex_src_sampler_deref:
      case nir_tex_src_sampler_handle:
      case nir_tex_src_sampler_offset:
      case nir_tex_src_sampler_heap_offset:
      case nir_tex_src_sampler_deref_intrinsic:
         match = (group == 1);
         break;
      case nir_tex_src_texture_2_deref:
      case nir_tex_src_texture_2_handle:
      case nir_tex_src_texture_2_heap_offset:
         match = (group == 2);
         break;
      case nir_tex_src_sampler_2_deref:
      case nir_tex_src_sampler_2_handle:
      case nir_tex_src_sampler_2_heap_offset:
         match = (group == 3);
         break;
      default:
         break;
      }
      if (match && tex->src[i].src.ssa->divergent)
         return false;
   }
   return true;
}

/*
 * Fold trivial bcsel instructions — identical arms bcsel(c, x, x) -> x and
 * constant scalar conditions bcsel(const, a, b) — and clear stale
 * texture_non_uniform / sampler_non_uniform flags when every resource handle
 * source is proved convergent by divergence analysis.
 *
 * Tail-merging (agx_nir_opt_tail_merge_if) and late nir_opt_peephole_select
 * can leave bcsel(div_cond, uniform_handle, uniform_handle) feeding texture
 * descriptor loads; folding those selects before preamble formation and after
 * late peephole select restores convergence, lets uniform descriptor loads
 * hoist into the preamble, and drops unnecessary non-uniform texture flags.
 */
bool
agx_nir_opt_trivial_bcsel_and_non_uniform(nir_shader *nir)
{
   bool progress = false;
   const nir_divergence_options div_opts =
      nir->options ? nir->options->divergence_analysis_options : 0;

   nir_foreach_function_impl(impl, nir) {
      bool bcsel_progress = false;
      bool any_non_uniform_tex = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->texture_non_uniform || tex->sampler_non_uniform ||
                   tex->texture_2_non_uniform || tex->sampler_2_non_uniform)
                  any_non_uniform_tex = true;
               continue;
            }
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel)
               continue;

            if (agx_bcsel_arms_equal(alu)) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def, alu->src[1]);
               nir_instr_remove(instr);
               bcsel_progress = true;
               continue;
            }

            if (agx_has_scalar_guard(alu) &&
                nir_src_is_const(alu->src[0].src)) {
               bool cond_val =
                  nir_src_comp_as_bool(alu->src[0].src, alu->src[0].swizzle[0]);
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def_rewrite_uses_with_alu_src(&b, &alu->def,
                                                 alu->src[cond_val ? 1 : 2]);
               nir_instr_remove(instr);
               bcsel_progress = true;
               continue;
            }
         }
      }

      bool non_uniform_progress = false;
      if (any_non_uniform_tex) {
         if (bcsel_progress ||
             !(impl->valid_metadata & nir_metadata_divergence)) {
            nir_divergence_analysis_impl(impl, div_opts);
         }

         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->texture_non_uniform &&
                   agx_tex_srcs_convergent(tex, 0)) {
                  tex->texture_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->sampler_non_uniform &&
                   agx_tex_srcs_convergent(tex, 1)) {
                  tex->sampler_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->texture_2_non_uniform &&
                   agx_tex_srcs_convergent(tex, 2)) {
                  tex->texture_2_non_uniform = false;
                  non_uniform_progress = true;
               }
               if (tex->sampler_2_non_uniform &&
                   agx_tex_srcs_convergent(tex, 3)) {
                  tex->sampler_2_non_uniform = false;
                  non_uniform_progress = true;
               }
            }
         }
      }

      bool impl_progress = bcsel_progress || non_uniform_progress;
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static inline uint64_t
contiguous_low_mask(uint64_t known_bits)
{
   uint64_t inv = ~known_bits;
   if (!inv)
      return 0xffffu;
   unsigned k = MIN2((unsigned)__builtin_ctzll(inv), 16u);
   return k ? ((UINT64_C(1) << k) - 1u) : 0;
}

static bool
known_mod_combine_mul(uint64_t m0, uint64_t r0, uint64_t m1, uint64_t r1,
                      uint64_t *mask_out, uint64_t *rem_out)
{
   unsigned k0 = m0 ? (unsigned)__builtin_ctzll(~m0) : 0;
   unsigned k1 = m1 ? (unsigned)__builtin_ctzll(~m1) : 0;
   unsigned tz0 = m0 ? (r0 ? (unsigned)__builtin_ctzll(r0) : k0) : 0;
   unsigned tz1 = m1 ? (r1 ? (unsigned)__builtin_ctzll(r1) : k1) : 0;
   unsigned k = MIN2(MIN2(k0 + tz1, k1 + tz0), 16u);
   if (!k)
      return false;

   uint64_t m = (UINT64_C(1) << k) - 1u;
   *mask_out = m;
   *rem_out = (r0 * r1) & m;
   return true;
}

/*
 * Infer a contiguous power-of-two low-bit mask `mask = (1u << k) - 1` (k >= 1)
 * and residue `rem = val & mask` proved constant for 16-, 32-, or 64-bit `s`.
 */
static bool
agx_def_known_mod(nir_scalar s, unsigned depth, uint64_t *mask_out,
                  uint64_t *rem_out)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || depth > 4)
      return false;

   const unsigned bits = s.def->bit_size;
   if (bits != 16 && bits != 32 && bits != 64)
      return false;

   if (nir_scalar_is_const(s)) {
      *mask_out = 0xffffu;
      *rem_out = nir_scalar_as_uint(s) & 0xffffu;
      return true;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
      return agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1,
                               mask_out, rem_out);
   case nir_op_ishl: {
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m0 = 0, r0 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      unsigned k0 = m0 ? (unsigned)__builtin_ctzll(~m0) : 0;
      unsigned k = MIN2(k0 + sh, 16u);
      if (!k)
         return false;
      uint64_t m = (UINT64_C(1) << k) - 1u;
      *mask_out = m;
      *rem_out = (sh < 16u ? (r0 << sh) : 0u) & m;
      return true;
   }
   case nir_op_ushr:
   case nir_op_ishr: {
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m0 = 0, r0 = 0;
      if (sh >= 16u ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0))
         return false;
      uint64_t m = m0 >> sh;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 >> sh) & m;
      return true;
   }
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      /* (src0 * src1) +/- (src2 << src3) */
      nir_scalar sh_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 3));
      if (!nir_scalar_is_const(sh_s))
         return false;
      unsigned sh = (unsigned)nir_scalar_as_uint(sh_s) & (bits - 1);
      uint64_t m2 = 0, r2 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 2), depth + 1, &m2, &r2);
      unsigned k2 = m2 ? (unsigned)__builtin_ctzll(~m2) : 0;
      unsigned k_shl = MIN2(k2 + sh, 16u);
      if (!k_shl)
         return false;
      uint64_t m_shl = (UINT64_C(1) << k_shl) - 1u;
      uint64_t r_shl = (sh < 16u ? (r2 << sh) : 0u) & m_shl;

      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0, m01 = 0, r01 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      if (!known_mod_combine_mul(m0, r0, m1, r1, &m01, &r01))
         return false;

      uint64_t m = m01 & m_shl;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out =
         (op == nir_op_imadshl_agx ? (r01 + r_shl) : (r01 - r_shl)) & m;
      return true;
   }
   case nir_op_iand: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      uint64_t m = contiguous_low_mask((m0 & m1) | (m0 & ~r0) | (m1 & ~r1));
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 & r1) & m;
      return true;
   }
   case nir_op_ior: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      uint64_t m = contiguous_low_mask((m0 & m1) | (m0 & r0) | (m1 & r1));
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 | r1) & m;
      return true;
   }
   case nir_op_ixor: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1))
         return false;
      uint64_t m = m0 & m1;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (r0 ^ r1) & m;
      return true;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0);
      agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1);
      return known_mod_combine_mul(m0, r0, m1, r1, mask_out, rem_out);
   }
   case nir_op_ineg: {
      uint64_t m0 = 0, r0 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0))
         return false;
      *mask_out = m0;
      *rem_out = (-r0) & m0;
      return true;
   }
   case nir_op_iadd:
   case nir_op_isub: {
      uint64_t m0 = 0, r0 = 0, m1 = 0, r1 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 0), depth + 1, &m0, &r0) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1))
         return false;
      uint64_t m = m0 & m1;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = (op == nir_op_iadd ? (r0 + r1) : (r0 - r1)) & m;
      return true;
   }
   case nir_op_bcsel: {
      uint64_t m1 = 0, r1 = 0, m2 = 0, r2 = 0;
      if (!agx_def_known_mod(nir_scalar_chase_alu_src(s, 1), depth + 1, &m1, &r1) ||
          !agx_def_known_mod(nir_scalar_chase_alu_src(s, 2), depth + 1, &m2, &r2))
         return false;
      uint64_t m = m1 & m2;
      uint64_t diff = (r1 ^ r2) & m;
      if (diff)
         m &= (UINT64_C(1) << __builtin_ctzll(diff)) - 1u;
      if (!m)
         return false;
      *mask_out = m;
      *rem_out = r1 & m;
      return true;
   }
   default:
      return false;
   }
}

/*
 * Canonicalize integer comparisons against misaligned constants when the other
 * operand has a proved power-of-two residue `(x & mask) == rem`.
 *
 * When a strided constant LUT (e.g. vec2[] indexed by 2*i and 2*i+1) is lowered
 * to a binary-search tree of `ilt(idx, C)` + `bcsel`, half (or 3/4 for vec4[])
 * of the comparison thresholds do not match the index's parity/alignment.
 * Rounding `C` to the next/previous aligned value makes redundant thresholds
 * CSE onto their neighbors so `agx_nir_opt_bcsel_guard` folds the dead leaves.
 */
bool
agx_nir_opt_aligned_cmp(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1 || alu->def.bit_size != 1)
               continue;

            bool is_signed = false;
            bool is_eq = false;
            switch (alu->op) {
            case nir_op_ilt:
            case nir_op_ige:
               is_signed = true;
               break;
            case nir_op_ult:
            case nir_op_uge:
               is_signed = false;
               break;
            case nir_op_ieq:
            case nir_op_ine:
               is_eq = true;
               break;
            default:
               continue;
            }

            const unsigned bits = alu->src[0].src.ssa->bit_size;
            if ((bits != 16 && bits != 32 && bits != 64) ||
                alu->src[1].src.ssa->bit_size != bits)
               continue;

            bool c0 = nir_src_is_const(alu->src[0].src);
            bool c1 = nir_src_is_const(alu->src[1].src);
            if (c0 == c1)
               continue;

            unsigned c_idx = c1 ? 1 : 0;
            unsigned x_idx = 1 - c_idx;
            nir_scalar x_sc = nir_get_scalar(alu->src[x_idx].src.ssa,
                                             alu->src[x_idx].swizzle[0]);

            uint64_t mask = 0, rem = 0;
            if (!agx_def_known_mod(x_sc, 0, &mask, &rem))
               continue;

            uint64_t c_u64 =
               nir_src_comp_as_uint(alu->src[c_idx].src,
                                    alu->src[c_idx].swizzle[0]);
            if ((c_u64 & mask) == rem)
               continue;

            if (is_eq) {
               nir_builder b = nir_builder_at(nir_before_instr(instr));
               nir_def *k = nir_imm_bool(&b, alu->op == nir_op_ine);
               nir_def_rewrite_uses(&alu->def, k);
               nir_instr_remove(instr);
               impl_progress = true;
               continue;
            }

            const uint64_t umax = BITFIELD64_MASK(bits);
            const int64_t smax = (int64_t)BITFIELD64_MASK(bits - 1);
            const int64_t smin =
               bits == 64 ? INT64_MIN : -(int64_t)(UINT64_C(1) << (bits - 1));
            const int64_t c_s64 =
               nir_src_comp_as_int(alu->src[c_idx].src,
                                   alu->src[c_idx].swizzle[0]);

            uint64_t new_c = 0;
            bool ok = false;
            if (c_idx == 1) {
               /* x < C  or  x >= C: round C up to smallest v >= C with (v & mask) == rem */
               uint64_t delta = (rem - c_u64) & mask;
               if (is_signed) {
                  if ((uint64_t)smax - (uint64_t)c_s64 >= delta) {
                     new_c = (uint64_t)c_s64 + delta;
                     ok = true;
                  }
               } else {
                  if (delta <= umax - c_u64) {
                     new_c = c_u64 + delta;
                     ok = true;
                  }
               }
            } else {
               /* C < x  or  C >= x: round C down to largest v <= C with (v & mask) == rem */
               uint64_t delta = (c_u64 - rem) & mask;
               if (is_signed) {
                  if ((uint64_t)c_s64 - (uint64_t)smin >= delta) {
                     new_c = (uint64_t)c_s64 - delta;
                     ok = true;
                  }
               } else {
                  if (c_u64 >= delta) {
                     new_c = c_u64 - delta;
                     ok = true;
                  }
               }
            }

            if (!ok)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *k = nir_imm_intN_t(&b, new_c, bits);
            nir_src_rewrite(&alu->src[c_idx].src, k);
            alu->src[c_idx].swizzle[0] = 0;
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
