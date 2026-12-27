/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Coarse UBO/CBV bounds_agx elimination for shaders that overflow the preamble.
 *
 * When a shader reads more uniform buffer constants than fit in the hardware
 * uniform file (480 halfwords), the surviving constant-offset UBO reads stay
 * in `impl main` paired with per-word `bounds_agx(word, const_end, desc.z)`.
 * Large UE5 compute/fragment shaders can retain 50-300 such uniform checks in
 * `main`, costing both ALU (`icmpsel` + `usub_sat` remainders) and GPR
 * pressure from keeping descriptor sizes live across the shader body.
 *
 * For each dominating/speculatable uniform descriptor size `desc.z` with many
 * constant-end `bounds_agx` checks in `main`, compute one coarse predicate:
 *
 *    all_ok = (desc_0.z >= max_end_0) & (desc_1.z >= max_end_1) & ...
 *
 * either in `@preamble` (when 2 uniform halfwords are free and uniform DMA
 * did not pack above the exports) or once at shader entry, then branch:
 *
 *    if (all_ok) {
 *       // Fast path: every matched bounds_agx(word, const_end, desc.z)
 *       // reduces directly to `word`, dropping `desc.z` and per-window
 *       // `usub_sat` remainders.
 *    } else {
 *       // Exact robustBufferAccess2 slow path: every per-word bounds_agx
 *       // executes unchanged, preserving partial-OOB zeroing when
 *       // offset_a < desc.z < offset_b.
 *    }
 *
 * Trailing `export_agx` intrinsics stay in the post-if exit block (wired via
 * 2-source phis) so the backend's exit-block export invariant is preserved.
 */

#define COARSE_UBO_MAX_GROUPS              4u
#define COARSE_UBO_MIN_PER_GROUP           4u
#define COARSE_UBO_MIN_TOTAL               16u
#define COARSE_UBO_OVERFLOW_MIN_PREAMBLE   400u
#define COARSE_UBO_OVERFLOW_MIN_TOTAL      24u
#define COARSE_UBO_MAX_MAIN_INSTRS         2048u
#define COARSE_UBO_MAX_OVERFLOW_MAIN_INSTRS 6144u
#define COARSE_UBO_MIN_DENSITY_DIV         16u
#define COARSE_UBO_OVERFLOW_DENSITY_DIV    64u
#define COARSE_UBO_FRAGMENT_PREAMBLE_LIMIT 496u

enum coarse_size_kind {
   COARSE_SIZE_PREAMBLE,
   COARSE_SIZE_DESC_AGX,
   COARSE_SIZE_DESC_GLOBAL,
};

struct coarse_size_key {
   enum coarse_size_kind kind;
   uint32_t pre_base;
   uint32_t idx_or_off_lo;
   uint32_t idx_or_off_hi;
   uint32_t mem_base;
   uint16_t format;
   uint16_t align_mul;
   uint16_t align_offset;
   uint8_t sign_extend;
   uint8_t num_comps;
   uint8_t bit_size;
   uint8_t comp;
   uint32_t access;
};

struct coarse_group {
   struct coarse_size_key key;
   uint32_t max_end;
   struct util_dynarray checks; /* nir_alu_instr * */
};

static bool
match_size_key(nir_scalar sz, struct coarse_size_key *out)
{
   if (sz.def->bit_size != 32 || sz.def->divergent)
      return false;

   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(sz.def);
   if (!intr)
      return false;

   memset(out, 0, sizeof(*out));

   if (intr->intrinsic == nir_intrinsic_load_preamble) {
      if (nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
         return false;
      out->kind = COARSE_SIZE_PREAMBLE;
      out->pre_base = nir_intrinsic_base(intr);
      out->num_comps = intr->def.num_components;
      out->bit_size = intr->def.bit_size;
      out->comp = sz.comp;
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
      const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
      if (!(acc & ACCESS_BUFFER_DESCRIPTOR_AGX) ||
          !(acc & ACCESS_CAN_SPECULATE))
         return false;
      if (!nir_src_is_const(intr->src[1]))
         return false;
      nir_intrinsic_instr *tbl = nir_src_as_intrinsic(intr->src[0]);
      if (!tbl || tbl->intrinsic != nir_intrinsic_load_preamble ||
          nir_intrinsic_preamble_class(tbl) != nir_preamble_class_general ||
          tbl->def.num_components != 1 || tbl->def.bit_size != 64)
         return false;
      const uint32_t idx = nir_src_as_uint(intr->src[1]);
      out->kind = COARSE_SIZE_DESC_AGX;
      out->pre_base = nir_intrinsic_base(tbl);
      out->idx_or_off_lo = idx;
      out->mem_base = nir_intrinsic_base(intr);
      out->format = nir_intrinsic_format(intr);
      out->sign_extend = nir_intrinsic_sign_extend(intr);
      out->num_comps = intr->def.num_components;
      out->bit_size = intr->def.bit_size;
      out->comp = sz.comp;
      out->access = acc;
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_global_constant) {
      const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
      if (!(acc & ACCESS_BUFFER_DESCRIPTOR_AGX) ||
          !(acc & ACCESS_CAN_SPECULATE))
         return false;
      nir_def *addr = intr->src[0].ssa;
      uint64_t byte_off = 0;
      nir_alu_instr *add = nir_def_as_alu_or_null(addr);
      if (add && add->op == nir_op_iadd && add->def.bit_size == 64) {
         if (nir_src_is_const(add->src[1].src)) {
            byte_off = nir_alu_src_as_uint(add->src[1]);
            addr = add->src[0].src.ssa;
         } else if (nir_src_is_const(add->src[0].src)) {
            byte_off = nir_alu_src_as_uint(add->src[0]);
            addr = add->src[1].src.ssa;
         } else {
            return false;
         }
      }
      nir_intrinsic_instr *tbl = nir_def_as_intrinsic_or_null(addr);
      if (!tbl || tbl->intrinsic != nir_intrinsic_load_preamble ||
          nir_intrinsic_preamble_class(tbl) != nir_preamble_class_general ||
          tbl->def.num_components != 1 || tbl->def.bit_size != 64)
         return false;
      out->kind = COARSE_SIZE_DESC_GLOBAL;
      out->pre_base = nir_intrinsic_base(tbl);
      out->idx_or_off_lo = (uint32_t)byte_off;
      out->idx_or_off_hi = (uint32_t)(byte_off >> 32);
      out->align_mul = nir_intrinsic_align_mul(intr);
      out->align_offset = nir_intrinsic_align_offset(intr);
      out->num_comps = intr->def.num_components;
      out->bit_size = intr->def.bit_size;
      out->comp = sz.comp;
      out->access = acc;
      return true;
   }

   return false;
}

static bool
coarse_key_equal(const struct coarse_size_key *a,
                 const struct coarse_size_key *b)
{
   return memcmp(a, b, sizeof(*a)) == 0;
}

static int
coarse_group_cmp(const void *pa, const void *pb)
{
   const struct coarse_group *a = *(const struct coarse_group *const *)pa;
   const struct coarse_group *b = *(const struct coarse_group *const *)pb;
   const unsigned na = util_dynarray_num_elements(&a->checks, nir_alu_instr *);
   const unsigned nb = util_dynarray_num_elements(&b->checks, nir_alu_instr *);
   if (na != nb)
      return na > nb ? -1 : 1;
   if (a->key.pre_base != b->key.pre_base)
      return a->key.pre_base < b->key.pre_base ? -1 : 1;
   if (a->key.idx_or_off_lo != b->key.idx_or_off_lo)
      return a->key.idx_or_off_lo < b->key.idx_or_off_lo ? -1 : 1;
   return (a->key.comp > b->key.comp) - (a->key.comp < b->key.comp);
}

static bool
instr_has_side_effects_for_export_reorder(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return false;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic != nir_intrinsic_export_agx &&
             !nir_intrinsic_can_reorder(intr);
   }
   default:
      return true;
   }
}

static bool
can_emit_in_preamble(nir_shader *nir, nir_function_impl *pre,
                     uint16_t *preamble_size, uint16_t max_preamble_uniforms,
                     struct coarse_group *const *selected,
                     unsigned num_selected, unsigned *flag_base_out)
{
   if (!pre || !preamble_size)
      return false;

   nir_block *pre_last = nir_impl_last_block(pre);
   if (!pre_last || nir_block_ends_in_jump(pre_last))
      return false;

   const unsigned flag_base = ALIGN_POT(*preamble_size, 2);
   /* On AGX3B/AGX3C, fragment shaders can use general uniforms up to 500
    * halves (reserving the final 12 halves for spill heap + blend constants);
    * cap the 2-half coarse-bounds flag at 496 halves, and also respect any
    * tighter driver-supplied max_preamble_uniforms cap. */
   unsigned pre_limit =
      nir->info.stage == MESA_SHADER_FRAGMENT
         ? COARSE_UBO_FRAGMENT_PREAMBLE_LIMIT
         : 480u;
   if (max_preamble_uniforms)
      pre_limit = MIN2(pre_limit, max_preamble_uniforms);
   if (flag_base + 2 > pre_limit)
      return false;

   /* Ensure none of the load_preamble slots we read are written by @preamble
    * itself (only read root uniforms inside @preamble). */
   BITSET_DECLARE(written, AGX_NUM_UNIFORMS);
   BITSET_ZERO(written);
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned halves =
            nir_src_num_components(intr->src[0]) *
            DIV_ROUND_UP(nir_src_bit_size(intr->src[0]), 16);
         if (base >= AGX_NUM_UNIFORMS || halves > AGX_NUM_UNIFORMS - base)
            return false;
         BITSET_SET_RANGE(written, base, base + halves - 1);
      }
   }

   for (unsigned i = 0; i < num_selected; ++i) {
      const struct coarse_size_key *k = &selected[i]->key;
      const unsigned base = k->pre_base;
      const unsigned halves =
         k->kind == COARSE_SIZE_PREAMBLE
            ? k->num_comps * DIV_ROUND_UP(k->bit_size, 16)
            : 4u;
      if (base >= AGX_NUM_UNIFORMS || halves > AGX_NUM_UNIFORMS - base)
         return false;
      for (unsigned h = base; h < base + halves; ++h) {
         if (BITSET_TEST(written, h))
            return false;
      }
   }

   *flag_base_out = flag_base;
   return true;
}

static nir_def *
emit_coarse_condition(nir_builder *b, struct coarse_group *const *selected,
                      unsigned num_selected)
{
   uint32_t tbl_bases[COARSE_UBO_MAX_GROUPS];
   nir_def *tbl_defs[COARSE_UBO_MAX_GROUPS];
   unsigned num_tbls = 0;

   nir_def *all_ok = NULL;
   for (unsigned i = 0; i < num_selected; ++i) {
      const struct coarse_size_key *k = &selected[i]->key;
      nir_def *sz = NULL;

      if (k->kind == COARSE_SIZE_PREAMBLE) {
         nir_def *v = nir_load_preamble(
            b, k->num_comps, k->bit_size, .base = k->pre_base,
            .preamble_class = nir_preamble_class_general);
         sz = nir_channel(b, v, k->comp);
      } else {
         nir_def *tbl = NULL;
         for (unsigned t = 0; t < num_tbls; ++t) {
            if (tbl_bases[t] == k->pre_base) {
               tbl = tbl_defs[t];
               break;
            }
         }
         if (!tbl) {
            tbl = nir_load_preamble(
               b, 1, 64, .base = k->pre_base,
               .preamble_class = nir_preamble_class_general);
            tbl_bases[num_tbls] = k->pre_base;
            tbl_defs[num_tbls] = tbl;
            num_tbls++;
         }

         if (k->kind == COARSE_SIZE_DESC_AGX) {
            nir_def *desc = nir_load_constant_agx(
               b, k->num_comps, k->bit_size, tbl,
               nir_imm_int(b, k->idx_or_off_lo),
               .access = (enum gl_access_qualifier)k->access,
               .base = k->mem_base, .format = (enum pipe_format)k->format,
               .sign_extend = k->sign_extend);
            sz = nir_channel(b, desc, k->comp);
         } else {
            const uint64_t byte_off =
               ((uint64_t)k->idx_or_off_hi << 32) | k->idx_or_off_lo;
            nir_def *addr =
               byte_off ? nir_iadd_imm(b, tbl, byte_off) : tbl;
            nir_def *desc = nir_load_global_constant(
               b, k->num_comps, k->bit_size, addr,
               .align_mul = k->align_mul, .align_offset = k->align_offset,
               .access = (enum gl_access_qualifier)k->access);
            sz = nir_channel(b, desc, k->comp);
         }
      }

      nir_def *ok = nir_uge_imm(b, sz, selected[i]->max_end);
      all_ok = all_ok ? nir_iand(b, all_ok, ok) : ok;
   }

   return all_ok;
}

bool
agx_nir_opt_coarse_ubo_bounds_ex(nir_shader *nir, uint16_t *preamble_size,
                                 bool allow_preamble_flag,
                                 uint16_t max_preamble_uniforms,
                                 unsigned *main_instrs_out)
{
   if (main_instrs_out)
      *main_instrs_out = 0;

   if (nir->info.internal)
      return false;

   /* G17P g17p_user_output_protocol forbids duplicating static st_vary stores
    * across a cloned vertex-shader if/else.
    */
   if (nir->info.stage != MESA_SHADER_COMPUTE &&
       nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   const bool preamble_overflow =
      preamble_size && *preamble_size >= COARSE_UBO_OVERFLOW_MIN_PREAMBLE;
   const unsigned max_main_instrs = preamble_overflow
                                       ? COARSE_UBO_MAX_OVERFLOW_MAIN_INSTRS
                                       : COARSE_UBO_MAX_MAIN_INSTRS;

   unsigned pre_instr_count = 0;
   unsigned pre_bounds_count = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (++pre_instr_count > max_main_instrs) {
            nir_foreach_function_impl(other, nir)
               nir_no_progress(other);
            return false;
         }
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bounds_agx && alu->def.bit_size == 32 &&
                alu->def.num_components == 1 &&
                nir_src_is_const(alu->src[1].src) &&
                nir_alu_src_as_uint(alu->src[1]) != 0)
               pre_bounds_count++;
         }
      }
   }
   if (pre_bounds_count < COARSE_UBO_MIN_TOTAL) {
      nir_foreach_function_impl(other, nir)
         nir_no_progress(other);
      return false;
   }

   nir_divergence_analysis(nir);

   void *mem_ctx = NULL;
   struct util_dynarray groups = UTIL_DYNARRAY_INIT;

   nir_block *last_block = nir_impl_last_block(impl);
   unsigned instr_count = 0;
   bool seen_export_in_last = false;
   bool unsafe = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (++instr_count > max_main_instrs) {
            unsafe = true;
            break;
         }

         if (instr->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt) {
               unsafe = true;
               break;
            }
            continue;
         }

         if (block == last_block && seen_export_in_last &&
             instr_has_side_effects_for_export_reorder(instr)) {
            unsafe = true;
            break;
         }

         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_zs_agx:
               unsafe = true;
               break;
            case nir_intrinsic_export_agx:
               if (block != last_block)
                  unsafe = true;
               else
                  seen_export_in_last = true;
               break;
            default:
               break;
            }
            if (unsafe)
               break;
            continue;
         }

         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_bounds_agx || alu->def.bit_size != 32 ||
             alu->def.num_components != 1 || !nir_src_is_const(alu->src[1].src))
            continue;

         const uint32_t imm = nir_alu_src_as_uint(alu->src[1]);
         if (imm == 0)
            continue;

         nir_scalar sz = nir_scalar_resolved(alu->src[2].src.ssa,
                                             alu->src[2].swizzle[0]);
         uint64_t end64 = imm;
         /* Also match merged constant-offset checks `imm <= usub_sat(size, c)`
          * emitted by hk_nir_g16_merge_bounded_loads() or agx_nir_share_bounds():
          * for imm > 0, `imm <= usub_sat(size, c)` <=> `(uint64_t)c + imm <= size`. */
         if (nir_scalar_is_alu(sz) &&
             nir_scalar_alu_op(sz) == nir_op_usub_sat &&
             sz.def->bit_size == 32 && !sz.def->divergent) {
            nir_scalar rhs = nir_scalar_chase_alu_src(sz, 1);
            if (nir_scalar_is_const(rhs)) {
               end64 = (uint64_t)nir_scalar_as_uint(rhs) + imm;
               if (end64 > UINT32_MAX)
                  continue;
               sz = nir_scalar_chase_alu_src(sz, 0);
            }
         }
         const uint32_t end = (uint32_t)end64;

         struct coarse_size_key key;
         if (!match_size_key(sz, &key))
            continue;

         struct coarse_group *g = NULL;
         util_dynarray_foreach(&groups, struct coarse_group *, gp) {
            if (coarse_key_equal(&(*gp)->key, &key)) {
               g = *gp;
               break;
            }
         }
         if (!g) {
            if (!mem_ctx)
               mem_ctx = ralloc_context(NULL);
            g = rzalloc(mem_ctx, struct coarse_group);
            g->key = key;
            util_dynarray_init(&g->checks, mem_ctx);
            util_dynarray_append(&groups, g);
         }
         g->max_end = MAX2(g->max_end, end);
         util_dynarray_append(&g->checks, alu);
      }
      if (unsafe)
         break;
   }

   const unsigned num_groups =
      util_dynarray_num_elements(&groups, struct coarse_group *);
   if (unsafe || num_groups == 0) {
      util_dynarray_fini(&groups);
      ralloc_free(mem_ctx);
      nir_foreach_function_impl(other, nir)
         nir_no_progress(other);
      return false;
   }

   struct coarse_group **sorted = groups.data;
   qsort(sorted, num_groups, sizeof(*sorted), coarse_group_cmp);

   struct coarse_group *selected[COARSE_UBO_MAX_GROUPS];
   unsigned num_selected = 0;
   unsigned total_checks = 0;
   for (unsigned i = 0; i < num_groups && num_selected < COARSE_UBO_MAX_GROUPS;
        ++i) {
      const unsigned n =
         util_dynarray_num_elements(&sorted[i]->checks, nir_alu_instr *);
      if (n < COARSE_UBO_MIN_PER_GROUP)
         break;
      selected[num_selected++] = sorted[i];
      total_checks += n;
   }

   const bool over_base_cap = instr_count > COARSE_UBO_MAX_MAIN_INSTRS;
   const unsigned min_total_checks =
      over_base_cap ? COARSE_UBO_OVERFLOW_MIN_TOTAL : COARSE_UBO_MIN_TOTAL;
   const unsigned density_div =
      over_base_cap ? COARSE_UBO_OVERFLOW_DENSITY_DIV
                    : COARSE_UBO_MIN_DENSITY_DIV;

   if (total_checks < min_total_checks ||
       total_checks * density_div < instr_count) {
      util_dynarray_fini(&groups);
      ralloc_free(mem_ctx);
      nir_foreach_function_impl(other, nir)
         nir_no_progress(other);
      return false;
   }

   /* Keep trailing export_agx intrinsics in the post-if exit block. */
   nir_instr *first_export = NULL;
   if (seen_export_in_last) {
      struct util_dynarray exports;
      util_dynarray_init(&exports, mem_ctx);
      nir_foreach_instr_safe(instr, last_block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_export_agx) {
            util_dynarray_append(&exports, instr);
            nir_instr_remove(instr);
         }
      }
      nir_builder eb = nir_builder_at(nir_after_block_before_jump(last_block));
      util_dynarray_foreach(&exports, nir_instr *, ep) {
         nir_builder_instr_insert(&eb, *ep);
         if (!first_export)
            first_export = *ep;
      }
   }

   /* Extract the main body (everything before any trailing export_agx). */
   nir_cf_list body_cf;
   if (first_export) {
      nir_cf_extract(&body_cf, nir_before_impl(impl),
                     nir_before_instr(first_export));
   } else {
      nir_cf_extract(&body_cf, nir_before_impl(impl), nir_after_impl(impl));
   }

   /* Compute `all_ok` either in @preamble (when free uniform slots exist) or
    * once at shader entry. */
   nir_function_impl *pre = impl->preamble ? impl->preamble->impl : NULL;
   unsigned flag_base = 0;
   bool modified_pre = false;

   nir_builder b = nir_builder_at(
      first_export ? nir_before_instr(first_export) : nir_before_impl(impl));
   nir_def *cond = NULL;

   if (allow_preamble_flag &&
       can_emit_in_preamble(nir, pre, preamble_size, max_preamble_uniforms,
                            selected, num_selected, &flag_base)) {
      nir_builder pb = nir_builder_at(nir_after_block(nir_impl_last_block(pre)));
      nir_def *pre_ok = emit_coarse_condition(&pb, selected, num_selected);
      nir_store_preamble(&pb, nir_b2i32(&pb, pre_ok), .base = flag_base,
                         .preamble_class = nir_preamble_class_general);
      *preamble_size = flag_base + 2;
      modified_pre = true;

      nir_def *flag_word = nir_load_preamble(
         &b, 1, 32, .base = flag_base,
         .preamble_class = nir_preamble_class_general);
      cond = nir_ine_imm(&b, flag_word, 0);
   } else {
      cond = emit_coarse_condition(&b, selected, num_selected);
   }

   nir_if *nif = nir_push_if(&b, cond);
   nir_pop_if(&b, nif);

   struct hash_table *remap = _mesa_pointer_hash_table_create(mem_ctx);
   nir_cf_list_clone_and_reinsert(
      &body_cf, &nif->cf_node, nir_before_block(nir_if_first_then_block(nif)),
      remap);
   nir_cf_reinsert(&body_cf, nir_before_block(nir_if_first_else_block(nif)));

   /* Wire trailing export_agx sources from fast/slow paths through phis in the
    * exit block before replacing fast-path bounds_agx defs so nir_def_replace()
    * rewrites any phi input that directly references a selected bounds_agx. */
   if (first_export) {
      nir_block *after_block =
         nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      struct {
         nir_def *orig;
         nir_def *joined;
      } phi_small[16];
      unsigned phi_small_count = 0;
      struct hash_table *phi_map = NULL;

      nir_foreach_instr(instr, after_block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_export_agx)
            continue;
         nir_def *orig_val = intr->src[0].ssa;
         struct hash_entry *re = _mesa_hash_table_search(remap, orig_val);
         if (!re)
            continue;
         nir_def *fast_val = re->data;

         nir_def *joined = NULL;
         if (phi_map) {
            struct hash_entry *pe = _mesa_hash_table_search(phi_map, orig_val);
            if (pe)
               joined = pe->data;
         } else {
            for (unsigned i = 0; i < phi_small_count; ++i) {
               if (phi_small[i].orig == orig_val) {
                  joined = phi_small[i].joined;
                  break;
               }
            }
         }
         if (!joined) {
            nir_phi_instr *phi = nir_phi_instr_create(nir);
            nir_def_init(&phi->instr, &phi->def, orig_val->num_components,
                         orig_val->bit_size);
            nir_phi_instr_add_src(phi, then_last, fast_val);
            nir_phi_instr_add_src(phi, else_last, orig_val);
            nir_instr_insert(nir_before_block(after_block), &phi->instr);
            joined = &phi->def;
            if (phi_map) {
               _mesa_hash_table_insert(phi_map, orig_val, joined);
            } else if (phi_small_count < ARRAY_SIZE(phi_small)) {
               phi_small[phi_small_count].orig = orig_val;
               phi_small[phi_small_count].joined = joined;
               phi_small_count++;
            } else {
               phi_map = _mesa_pointer_hash_table_create(mem_ctx);
               for (unsigned i = 0; i < phi_small_count; ++i)
                  _mesa_hash_table_insert(phi_map, phi_small[i].orig,
                                          phi_small[i].joined);
               _mesa_hash_table_insert(phi_map, orig_val, joined);
            }
         }
         nir_src_rewrite(&intr->src[0], joined);
      }
   }

   /* In the fast path, every matched bounds_agx(data, const_end, desc.z)
    * reduces unconditionally to `data`. */
   for (unsigned i = 0; i < num_selected; ++i) {
      util_dynarray_foreach(&selected[i]->checks, nir_alu_instr *, ap) {
         struct hash_entry *e = _mesa_hash_table_search(remap, &(*ap)->def);
         assert(e && e->data);
         nir_def *fast_def = e->data;
         nir_alu_instr *fast_alu = nir_def_as_alu(fast_def);
         b.cursor = nir_before_instr(&fast_alu->instr);
         nir_def *raw = nir_ssa_for_alu_src(&b, fast_alu, 0);
         nir_def_replace(&fast_alu->def, raw);
         e->data = raw;
      }
   }

   util_dynarray_fini(&groups);
   ralloc_free(mem_ctx);

   nir_foreach_function_impl(other, nir) {
      if (other == impl) {
         nir_progress(true, other, nir_metadata_none);
      } else if (modified_pre && other == pre) {
         nir_progress(true, other, nir_metadata_control_flow);
      } else {
         nir_no_progress(other);
      }
   }
   if (main_instrs_out)
      *main_instrs_out = instr_count;

   return true;
}

bool
agx_nir_opt_coarse_ubo_bounds(nir_shader *nir, uint16_t *preamble_size,
                              bool allow_preamble_flag)
{
   return agx_nir_opt_coarse_ubo_bounds_ex(nir, preamble_size,
                                           allow_preamble_flag, 0, NULL);
}
