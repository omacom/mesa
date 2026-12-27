/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Collapse surviving UBO bounds_agx checks within the same aligned granule into
 * a single zero-page pointer mux.
 *
 * Under VK_EXT_robustness2 with robustUniformBufferAccessSizeAlignment = 64
 * (and minUniformBufferOffsetAlignment = 64), UBO reads (marked with
 * ACCESS_UBO_GRANULE_64_AGX) may observe buffer bytes anywhere up to
 * round_up(desc.size, 64) and must read zero at or beyond that boundary.
 *
 * 1. Constant-offset UBO reads wholly inside [G, G + 64) below
 *    AGX_ZERO_PAGE_SIZE check bounds_agx / bounds_lt_agx against desc.size
 *    (optionally wrapped in nested constant usub_sat chains). Any surviving
 *    group of >= 2 checks sharing (base, bound, G) computes once at their LCA:
 *
 *       valid     = ult(G, bound)
 *       safe_base = bcsel(valid, base, AGX_ZERO_PAGE_ADDRESS)
 *
 * 2. Dynamic-offset UBO reads (after agx_nir_share_bounds) with unsigned 32-bit
 *    index `idx`, static byte offset `byte_off` with
 *    byte_off + size <= AGX_ZERO_PAGE_SIZE, and bound = usub_sat(orig, sub)
 *    where `sub` is a proven multiple of granule_B in {16, 32, 64} and every
 *    bounds_agx check on the load lies in the same aligned granule
 *    (G, G + granule_B]. Because granule_B divides 64, sub + G < orig implies
 *    sub + G + granule_B <= round_up(orig, 64), so every check in the granule
 *    is legally satisfied by ult(G, bound) (or ult(sub, orig) when G == 0).
 *    Any surviving group of >= 4 checks sharing (base, idx, bound, G, granule_B)
 *    computes once at their LCA:
 *
 *       valid     = (G == 0) ? ult(sub, orig_bound) : ult(G, usub_sat(...))
 *       safe_base = bcsel(valid, base, AGX_ZERO_PAGE_ADDRESS)
 *       safe_idx  = bcsel(valid, idx, 0)
 *
 *    and drops all post-load bounds_agx instructions. Because OOB loads read
 *    AGX_ZERO_PAGE_ADDRESS + byte_off with byte_off + size <= AGX_ZERO_PAGE_SIZE,
 *    they return exact zero without faulting.
 */

struct ubo_granule_check {
   nir_alu_instr *alu;
   uint8_t comp;
};

struct ubo_granule_load {
   nir_intrinsic_instr *load;
   struct util_dynarray checks; /* struct ubo_granule_check */
};

struct ubo_granule_group {
   nir_def *base;
   nir_def *idx; /* NULL for constant-offset groups */
   nir_scalar bound;
   nir_scalar orig_bound; /* for dynamic groups: usub_sat(orig_bound, sub) */
   nir_scalar sub;
   uint32_t granule;
   uint32_t granule_B;
   bool is_dyn;
   unsigned total_checks;
   struct util_dynarray loads; /* struct ubo_granule_load */
};

static bool
ubo_load_shape(const nir_intrinsic_instr *intr, unsigned *format_shift_out,
               int64_t *byte_off_out, unsigned *scale_out,
               uint32_t *size_B_out)
{
   if (intr->intrinsic != nir_intrinsic_load_constant_agx ||
       !(nir_intrinsic_access(intr) & ACCESS_UBO_GRANULE_64_AGX))
      return false;

   const unsigned field = nir_intrinsic_base(intr);
   if (field & (AGX_NIR_MEMORY_PACKED_COUNT_MASK | AGX_NIR_MEMORY_UNPACK_W8_WORD))
      return false;

   unsigned format_shift;
   const enum pipe_format format = nir_intrinsic_format(intr);
   if (format == PIPE_FORMAT_R32_UINT && intr->def.bit_size == 32)
      format_shift = 2;
   else if (format == PIPE_FORMAT_R16_UINT && intr->def.bit_size == 16)
      format_shift = 1;
   else if (format == PIPE_FORMAT_R8_UINT && intr->def.bit_size == 8)
      format_shift = 0;
   else
      return false;

   const bool byte_idx = (field & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned shift = field & 7u;
   if (byte_idx && shift != 0)
      return false;
   if (!byte_idx && shift > 3u)
      return false;

   *format_shift_out = format_shift;
   *byte_off_out = (int16_t)(field >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   *scale_out = byte_idx ? 0u : (format_shift + shift);
   *size_B_out = intr->def.num_components << format_shift;
   return true;
}

static bool
ubo_load_const_offset(const nir_intrinsic_instr *intr, uint32_t *offset_B_out,
                      uint32_t *size_B_out)
{
   unsigned format_shift = 0, scale = 0;
   int64_t byte_off = 0;
   uint32_t size_B = 0;
   if (!ubo_load_shape(intr, &format_shift, &byte_off, &scale, &size_B))
      return false;

   if (!nir_src_is_const(intr->src[1]))
      return false;

   const int64_t index = nir_intrinsic_sign_extend(intr)
                            ? nir_src_as_int(intr->src[1])
                            : (int64_t)nir_src_as_uint(intr->src[1]);

   if (index < -(1 << 20) || index > (1 << 20))
      return false;

   const int64_t total_B = (index * (INT64_C(1) << scale)) + byte_off;
   if (total_B < 0 || (uint64_t)total_B + size_B > AGX_ZERO_PAGE_SIZE)
      return false;

   *offset_B_out = (uint32_t)total_B;
   *size_B_out = size_B;
   return true;
}

static bool
ubo_load_dyn_offset(const nir_intrinsic_instr *intr, uint32_t *byte_off_out,
                    uint32_t *size_B_out)
{
   unsigned format_shift = 0, scale = 0;
   int64_t byte_off = 0;
   uint32_t size_B = 0;
   if (!ubo_load_shape(intr, &format_shift, &byte_off, &scale, &size_B))
      return false;

   if (nir_src_is_const(intr->src[1]) || nir_intrinsic_sign_extend(intr))
      return false;

   nir_def *idx = intr->src[1].ssa;
   if (idx->bit_size != 32 || idx->num_components != 1)
      return false;

   if (byte_off < 0 || (uint64_t)byte_off + size_B > AGX_ZERO_PAGE_SIZE)
      return false;

   *byte_off_out = (uint32_t)byte_off;
   *size_B_out = size_B;
   return true;
}

static unsigned
scalar_trailing_zeros(nir_scalar s, unsigned depth)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def->bit_size != 32)
      return 0;
   if (nir_scalar_is_const(s)) {
      const uint32_t v = nir_scalar_as_uint(s);
      return v == 0 ? 32u : (unsigned)__builtin_ctz(v);
   }
   if (depth == 0 || !nir_scalar_is_alu(s))
      return 0;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      const uint32_t k = nir_scalar_as_uint(sh) & 31u;
      return MIN2(32u, k + scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0),
                                                 depth - 1));
   }
   case nir_op_imul: {
      unsigned tz0 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1);
      unsigned tz1 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MIN2(32u, tz0 + tz1);
   }
   case nir_op_iand: {
      unsigned tz0 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1);
      unsigned tz1 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MAX2(tz0, tz1);
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_usub_sat: {
      unsigned tz0 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1);
      unsigned tz1 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MIN2(tz0, tz1);
   }
   case nir_op_imadshl_agx: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(sh))
         return 0;
      const uint32_t k = nir_scalar_as_uint(sh) & 31u;
      unsigned tz_ab = MIN2(
         32u,
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 0), depth - 1) +
            scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1));
      unsigned tz_cs = MIN2(
         32u, k + scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 2),
                                        depth - 1));
      return MIN2(tz_ab, tz_cs);
   }
   case nir_op_bcsel: {
      unsigned tz1 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), depth - 1);
      unsigned tz2 =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 2), depth - 1);
      return MIN2(tz1, tz2);
   }
   default:
      return 0;
   }
}

static bool
scalar_is_ubo_desc_size(const nir_shader *nir, nir_scalar s, bool in_preamble,
                        unsigned depth, unsigned *align_tz_out);

static bool
preamble_slot_is_ubo_desc_size(const nir_shader *nir, unsigned base,
                               unsigned depth, unsigned *align_tz_out)
{
   nir_function_impl *preamble = nir_shader_get_preamble((nir_shader *)nir);
   if (!preamble || depth == 0)
      return false;

   bool found = false;
   unsigned min_tz = 32u;
   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble)
            continue;
         const unsigned slot = nir_intrinsic_base(intr);
         nir_def *val = intr->src[0].ssa;
         const unsigned val_halves =
            DIV_ROUND_UP(val->bit_size, 16u) * val->num_components;
         /* Check overlap with [base, base + 2). */
         if (base + 2u <= slot || slot + val_halves <= base)
            continue;
         if (val->bit_size != 32 || ((base - slot) & 1u) != 0)
            return false;
         const unsigned comp = (base - slot) / 2u;
         unsigned tz = 0;
         if (!scalar_is_ubo_desc_size(nir, nir_get_scalar(val, comp), true,
                                      depth - 1, &tz))
            return false;
         min_tz = MIN2(min_tz, tz);
         found = true;
      }
   }
   if (!found)
      return false;
   *align_tz_out = min_tz;
   return true;
}

static bool
scalar_is_ubo_desc_size(const nir_shader *nir, nir_scalar s, bool in_preamble,
                        unsigned depth, unsigned *align_tz_out)
{
   s = nir_scalar_resolved(s.def, s.comp);
   if (s.def->bit_size != 32 || nir_scalar_is_const(s))
      return false;

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
          (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX) &&
          intr->def.num_components == 4 && s.comp == 2) {
         *align_tz_out = 6u;
         return true;
      }
      if (!in_preamble && intr->intrinsic == nir_intrinsic_load_preamble &&
          depth > 0 && s.def->num_components == 1) {
         return preamble_slot_is_ubo_desc_size(nir, nir_intrinsic_base(intr),
                                               depth, align_tz_out);
      }
      return false;
   }

   if (depth > 0 && nir_scalar_is_alu(s) &&
       nir_scalar_alu_op(s) == nir_op_usub_sat) {
      unsigned sub_tz =
         scalar_trailing_zeros(nir_scalar_chase_alu_src(s, 1), 6);
      if (sub_tz < 4u)
         return false;
      unsigned inner_tz = 0;
      if (!scalar_is_ubo_desc_size(nir, nir_scalar_chase_alu_src(s, 0),
                                   in_preamble, depth - 1, &inner_tz))
         return false;
      *align_tz_out = MIN2(inner_tz, sub_tz);
      return true;
   }

   return false;
}

static bool
ubo_dyn_bound_granule(const nir_shader *nir, bool in_preamble, nir_scalar bound,
                      uint32_t *granule_B_out, nir_scalar *orig_bound_out,
                      nir_scalar *sub_out)
{
   nir_scalar r = nir_scalar_resolved(bound.def, bound.comp);
   if (r.def->bit_size != 32 || !nir_scalar_is_alu(r) ||
       nir_scalar_alu_op(r) != nir_op_usub_sat)
      return false;

   nir_scalar orig = nir_scalar_chase_alu_src(r, 0);
   nir_scalar sub = nir_scalar_chase_alu_src(r, 1);

   unsigned sub_tz = scalar_trailing_zeros(sub, 6);
   if (sub_tz < 4u)
      return false;

   unsigned orig_tz = 0;
   if (!scalar_is_ubo_desc_size(nir, orig, in_preamble, 4, &orig_tz))
      return false;

   unsigned tz = MIN2(MIN2(orig_tz, sub_tz), 6u);
   if (tz < 4u)
      return false;

   *granule_B_out = 1u << tz;
   *orig_bound_out = orig;
   *sub_out = sub;
   return true;
}

static bool
def_strictly_dominates_instr(const nir_def *def, const nir_instr *instr)
{
   const nir_instr *def_instr = nir_def_instr(def);
   if (def_instr->block == instr->block)
      return def_instr->index < instr->index;
   return nir_block_dominates(def_instr->block, instr->block);
}

static bool
scalar_resolved_equal(nir_scalar a, nir_scalar b)
{
   return nir_scalar_equal(nir_scalar_resolved(a.def, a.comp),
                           nir_scalar_resolved(b.def, b.comp));
}

static bool
def_dominates_point(const nir_def *def, nir_block *lca,
                    const nir_instr *earliest_in_lca)
{
   if (earliest_in_lca)
      return def_strictly_dominates_instr(def, earliest_in_lca);
   return nir_block_dominates(nir_def_instr(def)->block, lca);
}

static bool
unwrap_const_granule_bound(const nir_shader *nir, bool in_preamble, nir_op op,
                           uint32_t check_off, nir_scalar raw_bound,
                           uint32_t granule, nir_scalar *canon_bound_out)
{
   nir_scalar orig = raw_bound;
   uint64_t const_sub = 0;
   bool unwrapped = false;
   for (unsigned depth = 0; depth < 4u; ++depth) {
      nir_scalar r = nir_scalar_resolved(orig.def, orig.comp);
      if (r.def->bit_size != 32 || !nir_scalar_is_alu(r) ||
          nir_scalar_alu_op(r) != nir_op_usub_sat)
         break;
      nir_scalar sub = nir_scalar_chase_alu_src(r, 1);
      if (!nir_scalar_is_const(sub))
         break;
      const uint64_t step = nir_scalar_as_uint(sub);
      if (const_sub > UINT64_MAX - step)
         return false;
      const_sub += step;
      nir_alu_instr *r_alu = nir_def_as_alu(r.def);
      orig = nir_get_scalar(r_alu->src[0].src.ssa,
                            r_alu->src[0].swizzle[r.comp]);
      unwrapped = true;
   }

   unsigned orig_tz = 0;
   if (scalar_is_ubo_desc_size(nir, orig, in_preamble, 4, &orig_tz) &&
       orig_tz >= 6u) {
      const uint64_t eff = (uint64_t)check_off + const_sub;
      if (op == nir_op_bounds_agx) {
         if (check_off == 0 || eff <= granule || eff > (uint64_t)granule + 64u)
            return false;
      } else if (op == nir_op_bounds_lt_agx) {
         if (eff < granule || eff >= (uint64_t)granule + 64u)
            return false;
      } else {
         return false;
      }
      *canon_bound_out = orig;
      return true;
   }

   /* Fallback for original exact granule + 1 bounds_agx check against any
    * 64B-aligned non-unwrapped bound (including synthetic bounds in tests). */
   if (!unwrapped && op == nir_op_bounds_agx && check_off == granule + 1u) {
      *canon_bound_out = raw_bound;
      return true;
   }

   return false;
}

static bool
record_bounds_use(const nir_shader *nir, bool in_preamble, nir_src *src,
                  uint8_t comp, bool is_dyn, uint32_t granule,
                  uint32_t granule_B, bool *have_bound, nir_scalar *bound,
                  struct util_dynarray *checks)
{
   if (nir_src_is_if(src))
      return false;

   nir_instr *use = nir_src_use_instr(src);
   if (use->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(use);
   const bool is_bounds_op =
      alu->op == nir_op_bounds_agx || (!is_dyn && alu->op == nir_op_bounds_lt_agx);
   if (!is_bounds_op || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 || src != &alu->src[0].src ||
       !nir_src_is_const(alu->src[1].src))
      return false;

   const uint32_t check_off = nir_alu_src_as_uint(alu->src[1]);
   nir_scalar bnd =
      nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   if (bnd.def->bit_size != 32 ||
       nir_scalar_is_const(nir_scalar_resolved(bnd.def, bnd.comp)))
      return false;

   if (!is_dyn) {
      if (!unwrap_const_granule_bound(nir, in_preamble, alu->op, check_off, bnd,
                                      granule, &bnd))
         return false;
   } else if (granule_B != 0) {
      if (check_off <= granule || check_off > granule + granule_B)
         return false;
   } else {
      if (check_off == 0)
         return false;
   }

   if (!*have_bound) {
      *bound = bnd;
      *have_bound = true;
   } else if (!nir_scalar_equal(*bound, bnd)) {
      if (!scalar_resolved_equal(*bound, bnd))
         return false;
      *bound = nir_scalar_resolved(bnd.def, bnd.comp);
   }

   struct ubo_granule_check chk = {.alu = alu, .comp = comp};
   util_dynarray_append(checks, chk);
   return true;
}

static bool
has_ubo_granule_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->def.bit_size != 32 || list_is_empty(&load->def.uses))
            continue;
         uint32_t offset_B = 0, size_B = 0;
         if (ubo_load_const_offset(load, &offset_B, &size_B)) {
            const uint32_t granule = offset_B & ~63u;
            if ((uint64_t)offset_B + size_B <= (uint64_t)granule + 64u)
               return true;
         } else if (ubo_load_dyn_offset(load, &offset_B, &size_B)) {
            return true;
         }
      }
   }
   return false;
}

static bool
opt_ubo_granule_zero_page_impl(nir_function_impl *impl)
{
   if (!has_ubo_granule_candidate(impl)) {
      nir_no_progress(impl);
      return false;
   }

   nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_dominance_lca |
                                 nir_metadata_instr_index);

   void *mem_ctx = ralloc_context(NULL);
   struct util_dynarray groups;
   util_dynarray_init(&groups, mem_ctx);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->def.bit_size != 32)
            continue;

         bool is_dyn = false;
         uint32_t offset_B = 0, size_B = 0;
         if (ubo_load_const_offset(load, &offset_B, &size_B)) {
            is_dyn = false;
         } else if (ubo_load_dyn_offset(load, &offset_B, &size_B)) {
            is_dyn = true;
         } else {
            continue;
         }

         if (list_is_empty(&load->def.uses))
            continue;

         uint32_t granule = 0, granule_B = 64u;
         if (!is_dyn) {
            granule = offset_B & ~63u;
            if ((uint64_t)offset_B + size_B > (uint64_t)granule + 64u)
               continue;
         } else {
            granule_B = 0; /* validated once bound is discovered */
         }

         bool ok = true;
         bool have_bound = false;
         nir_scalar bound = {0};
         struct util_dynarray checks;
         util_dynarray_init(&checks, mem_ctx);

         nir_foreach_use_including_if(src, &load->def) {
            if (nir_src_is_if(src)) {
               ok = false;
               break;
            }
            nir_instr *use = nir_src_use_instr(src);
            if (use->type != nir_instr_type_alu) {
               ok = false;
               break;
            }
            nir_alu_instr *alu = nir_instr_as_alu(use);
            if (alu->op == nir_op_mov && alu->def.bit_size == 32 &&
                alu->def.num_components == 1 && src == &alu->src[0].src) {
               if (list_is_empty(&alu->def.uses)) {
                  ok = false;
                  break;
               }
               const uint8_t comp = alu->src[0].swizzle[0];
               nir_foreach_use_including_if(msrc, &alu->def) {
                  if (!record_bounds_use(impl->function->shader,
                                         impl->function->is_preamble, msrc,
                                         comp, is_dyn, granule, granule_B,
                                         &have_bound, &bound, &checks)) {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
            } else if (!record_bounds_use(impl->function->shader,
                                          impl->function->is_preamble, src,
                                          alu->src[0].swizzle[0], is_dyn,
                                          granule, granule_B, &have_bound,
                                          &bound, &checks)) {
               ok = false;
               break;
            }
         }

         const unsigned nchecks =
            util_dynarray_num_elements(&checks, struct ubo_granule_check);
         nir_scalar orig_bound = {0}, sub = {0};
         if (!ok || !have_bound || nchecks == 0) {
            util_dynarray_fini(&checks);
            continue;
         }

         if (!is_dyn) {
            if (!def_strictly_dominates_instr(bound.def, &load->instr)) {
               util_dynarray_fini(&checks);
               continue;
            }
         } else {
            if (!ubo_dyn_bound_granule(impl->function->shader,
                                       impl->function->is_preamble, bound,
                                       &granule_B, &orig_bound, &sub) ||
                !def_strictly_dominates_instr(orig_bound.def, &load->instr) ||
                !def_strictly_dominates_instr(sub.def, &load->instr)) {
               util_dynarray_fini(&checks);
               continue;
            }
            const struct ubo_granule_check *first =
               util_dynarray_element(&checks, struct ubo_granule_check, 0);
            const uint32_t first_off = nir_alu_src_as_uint(first->alu->src[1]);
            granule = (first_off - 1u) & ~(granule_B - 1u);
            util_dynarray_foreach(&checks, struct ubo_granule_check, chk) {
               const uint32_t check_off = nir_alu_src_as_uint(chk->alu->src[1]);
               if (check_off <= granule ||
                   (uint64_t)check_off > (uint64_t)granule + granule_B) {
                  ok = false;
                  break;
               }
            }
            if (!ok) {
               util_dynarray_fini(&checks);
               continue;
            }
         }

         nir_def *base = load->src[0].ssa;
         if (base->bit_size != 64 || base->num_components != 1) {
            util_dynarray_fini(&checks);
            continue;
         }
         nir_def *idx = is_dyn ? load->src[1].ssa : NULL;

         struct ubo_granule_group *group = NULL;
         util_dynarray_foreach(&groups, struct ubo_granule_group *, gp) {
            if ((*gp)->is_dyn == is_dyn && (*gp)->base == base &&
                (*gp)->idx == idx && (*gp)->granule == granule &&
                (*gp)->granule_B == granule_B &&
                scalar_resolved_equal((*gp)->bound, bound)) {
               group = *gp;
               if (!nir_scalar_equal(group->bound, bound))
                  group->bound = nir_scalar_resolved(bound.def, bound.comp);
               break;
            }
         }
         if (!group) {
            group = rzalloc(mem_ctx, struct ubo_granule_group);
            group->base = base;
            group->idx = idx;
            group->bound = bound;
            group->orig_bound = orig_bound;
            group->sub = sub;
            group->granule = granule;
            group->granule_B = granule_B;
            group->is_dyn = is_dyn;
            util_dynarray_init(&group->loads, mem_ctx);
            util_dynarray_append(&groups, group);
         }

         struct ubo_granule_load entry = {
            .load = load,
            .checks = checks,
         };
         util_dynarray_append(&group->loads, entry);
         group->total_checks += nchecks;
      }
   }

   bool progress = false;
   util_dynarray_foreach(&groups, struct ubo_granule_group *, gp) {
      struct ubo_granule_group *g = *gp;
      if (g->total_checks < (g->is_dyn ? 4u : 2u))
         continue;

      nir_block *lca = NULL;
      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         lca = lca ? nir_dominance_lca(lca, entry->load->instr.block)
                   : entry->load->instr.block;
      }
      assert(lca != NULL);

      nir_instr *earliest_in_lca = NULL;
      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         nir_instr *li = &entry->load->instr;
         if (li->block == lca &&
             (!earliest_in_lca || li->index < earliest_in_lca->index))
            earliest_in_lca = li;
      }

      if (g->is_dyn) {
         if (!def_dominates_point(g->orig_bound.def, lca, earliest_in_lca) ||
             !def_dominates_point(g->sub.def, lca, earliest_in_lca))
            continue;
      } else {
         if (!def_dominates_point(g->bound.def, lca, earliest_in_lca)) {
            nir_scalar rb = nir_scalar_resolved(g->bound.def, g->bound.comp);
            if (!def_dominates_point(rb.def, lca, earliest_in_lca))
               continue;
            g->bound = rb;
         }
      }

      nir_builder b = nir_builder_at(earliest_in_lca
                                        ? nir_before_instr(earliest_in_lca)
                                        : nir_after_block_before_jump(lca));
      nir_def *valid;
      if (g->is_dyn && g->granule == 0) {
         valid = nir_ult(&b, nir_mov_scalar(&b, g->sub),
                         nir_mov_scalar(&b, g->orig_bound));
      } else if (g->is_dyn) {
         nir_def *rem = nir_usub_sat(&b, nir_mov_scalar(&b, g->orig_bound),
                                     nir_mov_scalar(&b, g->sub));
         valid = nir_ult(&b, nir_imm_int(&b, g->granule), rem);
      } else {
         nir_def *bound_def = nir_mov_scalar(&b, g->bound);
         valid = nir_ult(&b, nir_imm_int(&b, g->granule), bound_def);
      }
      nir_def *safe_base = nir_bcsel(&b, valid, g->base,
                                     nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *safe_idx =
         g->is_dyn ? nir_bcsel(&b, valid, g->idx, nir_imm_int(&b, 0)) : NULL;

      util_dynarray_foreach(&g->loads, struct ubo_granule_load, entry) {
         nir_src_rewrite(&entry->load->src[0], safe_base);
         if (safe_idx)
            nir_src_rewrite(&entry->load->src[1], safe_idx);
         util_dynarray_foreach(&entry->checks, struct ubo_granule_check, chk) {
            nir_builder rb = nir_builder_at(nir_before_instr(&chk->alu->instr));
            nir_def *word = nir_channel(&rb, &entry->load->def, chk->comp);
            nir_def_replace(&chk->alu->def, word);
         }
      }

      progress = true;
   }

   ralloc_free(mem_ctx);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_ubo_granule_zero_page(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      progress |= opt_ubo_granule_zero_page_impl(impl);
   }
   return progress;
}
