/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "agx_shader_profile.h"
#include "agx_texture_loop.h"
#include "nir.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"

/*
 * Select the address/index/coordinate, not the loaded data.
 *
 * A shader that picks one of several equally addressable records -- poly's
 * geometry rasterization shader chooses which emitted vertex it shades, and
 * every one of its varyings sits at the same offset within each candidate --
 * lowers to a select over a pair of loads or explicit-LOD texture fetches:
 *
 *    a = load_agx(base, index_a)
 *    b = load_agx(base, index_b)
 *    r = bcsel(c, b, a)
 *
 * Both loads are issued, both results are staged, and one of each pair is
 * thrown away. Selecting the address/index/coordinate instead issues one load
 * and stages one result:
 *
 *    r = load_agx(base, bcsel(c, index_b, index_a))
 *
 * The saving is both memory/texture bandwidth and register pressure: a sixteen
 * varying transform feedback capture stages thirty-two vec4 loads at once,
 * which does not fit the AGX3B register file and spills. Selecting the index
 * halves the staged data and the live index count. A chain of selects -- one
 * per candidate vertex -- collapses to a single load, because rewriting the
 * innermost select leaves the one above it with a load on both sides.
 *
 * Also handles:
 *  - load_agx / load_constant_agx differing in base pointer (same index), or
 *    both base and index for multi-channel loads when both inputs die;
 *  - reorderable load_shared differing in offset and/or alignment-preserving
 *    constant base (e.g. shared ping-pong buffers);
 *  - same-block explicit-LOD/gradient derivative-free texture fetches (txf,
 *    txf_ms, txl, txd, non-implicit tg4) differing in coord/lod/ddx/ddy/
 *    min_lod/comparator/ms_index regardless of src[] order, with identical
 *    resource handles and no intervening barrier/store;
 *  - scalarized multi-channel sibling bcsels (including inot-inverted
 *    conditions) rewritten together to one merged load/tex fetch so two loads
 *    or texture fetches never duplicate into three or more;
 *  - avoiding load duplication when BOTH input loads have surviving other uses.
 */

#define MAX_SELECT_SIBLINGS 16u

static nir_scalar
normalize_cond(nir_scalar cond, bool *inverted)
{
   bool inv = false;
   cond = nir_scalar_chase_movs(cond);
   while (cond.def->bit_size == 1 && nir_scalar_is_alu(cond) &&
          nir_scalar_alu_op(cond) == nir_op_inot) {
      cond = nir_scalar_chase_alu_src(cond, 0);
      inv = !inv;
   }
   *inverted = inv;
   return cond;
}

static nir_intrinsic_instr *
reorderable_load(nir_scalar s)
{
   nir_instr *parent = nir_def_instr(s.def);

   if (parent->type != nir_instr_type_intrinsic)
      return NULL;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);

   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return intr;

   if ((intr->intrinsic == nir_intrinsic_load_agx ||
        intr->intrinsic == nir_intrinsic_load_shared) &&
       (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) &&
       !(nir_intrinsic_access(intr) &
         (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return intr;

   return NULL;
}

static bool
bcsel_matches_pair(const nir_alu_instr *ualu, nir_scalar norm_cond,
                   const nir_def *t_def, const nir_def *f_def,
                   unsigned *swizzle_out)
{
   if (ualu->op != nir_op_bcsel)
      return false;

   for (unsigned c = 0; c < ualu->def.num_components; ++c) {
      bool lane_inv = false;
      nir_scalar lc = normalize_cond(
         nir_get_scalar(ualu->src[0].src.ssa, ualu->src[0].swizzle[c]),
         &lane_inv);
      if (!nir_scalar_equal(lc, norm_cond))
         return false;

      nir_scalar s1 =
         nir_scalar_resolved(ualu->src[1].src.ssa, ualu->src[1].swizzle[c]);
      nir_scalar s2 =
         nir_scalar_resolved(ualu->src[2].src.ssa, ualu->src[2].swizzle[c]);
      nir_scalar eff_t = lane_inv ? s2 : s1;
      nir_scalar eff_f = lane_inv ? s1 : s2;

      if (eff_t.def != t_def || eff_f.def != f_def || eff_t.comp != eff_f.comp)
         return false;

      if (swizzle_out)
         swizzle_out[c] = eff_t.comp;
   }

   return true;
}

static bool
def_used_only_by_matching_bcsel(nir_def *def, nir_scalar norm_cond,
                                const nir_def *t_def, const nir_def *f_def,
                                unsigned depth)
{
   if (depth > 2)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ualu = nir_instr_as_alu(user);
      if (list_is_empty(&ualu->def.uses))
         continue;
      if (nir_op_is_vec_or_mov(ualu->op)) {
         if (!def_used_only_by_matching_bcsel(&ualu->def, norm_cond, t_def,
                                              f_def, depth + 1))
            return false;
         continue;
      }
      if (ualu->op != nir_op_bcsel)
         return false;
      nir_alu_src *asrc = container_of(use, nir_alu_src, src);
      unsigned src_idx = asrc - ualu->src;
      if (src_idx != 1u && src_idx != 2u)
         return false;
      if (!bcsel_matches_pair(ualu, norm_cond, t_def, f_def, NULL))
         return false;
   }

   return true;
}

static bool
instr_precedes_in_block(nir_instr *a, const nir_instr *b)
{
   for (nir_instr *i = nir_instr_next(a); i; i = nir_instr_next(i)) {
      if (i == b)
         return true;
   }
   return false;
}

static bool
collect_matching_bcsels(nir_def *def, nir_scalar norm_cond,
                        const nir_def *t_def, const nir_def *f_def,
                        nir_alu_instr **out, unsigned *count, unsigned depth)
{
   if (depth > 2)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *ualu = nir_instr_as_alu(user);
      if (list_is_empty(&ualu->def.uses))
         continue;
      if (nir_op_is_vec_or_mov(ualu->op)) {
         if (!collect_matching_bcsels(&ualu->def, norm_cond, t_def, f_def, out,
                                      count, depth + 1))
            return false;
         continue;
      }
      if (!bcsel_matches_pair(ualu, norm_cond, t_def, f_def, NULL))
         continue;

      bool dup = false;
      for (unsigned i = 0; i < *count; ++i) {
         if (out[i] == ualu) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;
      if (*count >= MAX_SELECT_SIBLINGS)
         return false;
      out[(*count)++] = ualu;
   }

   return true;
}

static void
rewrite_dominated_siblings(nir_builder *b, nir_alu_instr *alu, nir_def *merged,
                           nir_scalar norm_cond, const nir_def *t_def,
                           const nir_def *f_def, nir_alu_instr **sibs,
                           unsigned num_sibs, const bool *sib_dom)
{
   for (unsigned i = 0; i < num_sibs; ++i) {
      nir_alu_instr *sib = sibs[i];
      if (sib == alu || !sib_dom[i])
         continue;
      unsigned sib_swizzle[NIR_MAX_VEC_COMPONENTS];
      if (!bcsel_matches_pair(sib, norm_cond, t_def, f_def, sib_swizzle))
         continue;
      b->cursor = nir_before_instr(&sib->instr);
      /* Leave sib linked in its block so nir_foreach_instr_safe's saved next
       * pointer stays valid; opt_select_load skips dead bcsels and DCE removes
       * them. */
      nir_def_rewrite_uses(
         &sib->def, nir_swizzle(b, merged, sib_swizzle, sib->def.num_components));
   }
}

static bool
shared_base_delta_units(const nir_shader *shader, const nir_intrinsic_instr *a,
                        const nir_intrinsic_instr *b, uint64_t *delta_a_out,
                        uint64_t *delta_b_out)
{
   int base_a = nir_intrinsic_base(a);
   int base_b = nir_intrinsic_base(b);
   if (base_a == base_b) {
      *delta_a_out = 0;
      *delta_b_out = 0;
      return true;
   }
   if (base_a < 0 || base_b < 0)
      return false;

   const uint64_t delta_bytes =
      (uint64_t)(base_a > base_b ? (int64_t)base_a - (int64_t)base_b
                                 : (int64_t)base_b - (int64_t)base_a);
   const unsigned align_mul = nir_intrinsic_align_mul(a);
   if (align_mul != 0 && (delta_bytes % align_mul) != 0)
      return false;

   /* After agx_nir_lower_shared_element_index(), load_shared->src[0] is an
    * element index (bytes >> log2(bit_size / 8)) while base remains in bytes. */
   unsigned elem_bytes = 1;
   if (shader->info.shared_element_index_agx) {
      if (a->def.bit_size < 8 || (a->def.bit_size % 8) != 0)
         return false;
      elem_bytes = a->def.bit_size / 8;
      if ((delta_bytes % elem_bytes) != 0)
         return false;
   }

   const uint64_t delta_units = delta_bytes / elem_bytes;
   const unsigned off_bits = a->src[0].ssa->bit_size;
   if (off_bits < 32 && delta_units > BITFIELD64_MASK(off_bits))
      return false;

   *delta_a_out = base_a > base_b ? delta_units : 0;
   *delta_b_out = base_b > base_a ? delta_units : 0;
   return true;
}

static bool
same_load_shape(const nir_shader *shader, const nir_intrinsic_instr *a,
                const nir_intrinsic_instr *b)
{
   if (a->intrinsic != b->intrinsic ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size ||
       a->src[0].ssa->bit_size != b->src[0].ssa->bit_size ||
       nir_intrinsic_access(a) != nir_intrinsic_access(b))
      return false;

   if (a->intrinsic == nir_intrinsic_load_shared) {
      if (nir_intrinsic_align_mul(a) != nir_intrinsic_align_mul(b) ||
          nir_intrinsic_align_offset(a) != nir_intrinsic_align_offset(b))
         return false;

      uint64_t dummy_a, dummy_b;
      return shared_base_delta_units(shader, a, b, &dummy_a, &dummy_b);
   }

   return nir_intrinsic_base(a) == nir_intrinsic_base(b) &&
          a->src[1].ssa->bit_size == b->src[1].ssa->bit_size &&
          nir_intrinsic_format(a) == nir_intrinsic_format(b) &&
          nir_intrinsic_sign_extend(a) == nir_intrinsic_sign_extend(b);
}

static bool
tex_src_selectable(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_lod:
   case nir_tex_src_ddx:
   case nir_tex_src_ddy:
   case nir_tex_src_min_lod:
   case nir_tex_src_comparator:
   case nir_tex_src_ms_index:
      return true;
   default:
      return false;
   }
}

static bool
same_selectable_tex(const nir_tex_instr *a, const nir_tex_instr *b)
{
   if (a->op != b->op || nir_tex_instr_has_implicit_derivative(a))
      return false;

   switch (a->op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }

   if (a->sampler_dim != b->sampler_dim || a->dest_type != b->dest_type ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size || a->num_srcs != b->num_srcs ||
       a->coord_components != b->coord_components ||
       a->is_array != b->is_array || a->is_shadow != b->is_shadow ||
       a->is_new_style_shadow != b->is_new_style_shadow ||
       a->is_sparse != b->is_sparse || a->component != b->component ||
       a->array_is_lowered_cube != b->array_is_lowered_cube ||
       a->is_gather_implicit_lod != b->is_gather_implicit_lod ||
       a->skip_helpers != b->skip_helpers ||
       memcmp(a->tg4_offsets, b->tg4_offsets, sizeof(a->tg4_offsets)) != 0 ||
       a->texture_non_uniform != b->texture_non_uniform ||
       a->sampler_non_uniform != b->sampler_non_uniform ||
       a->texture_2_non_uniform != b->texture_2_non_uniform ||
       a->sampler_2_non_uniform != b->sampler_2_non_uniform ||
       a->embedded_sampler != b->embedded_sampler ||
       a->embedded_sampler_2 != b->embedded_sampler_2 ||
       a->can_speculate != b->can_speculate ||
       a->input_attachment_index != b->input_attachment_index ||
       a->input_attachment_depth != b->input_attachment_depth ||
       a->input_attachment_stencil != b->input_attachment_stencil ||
       a->texture_index != b->texture_index ||
       a->texture_array_size != b->texture_array_size ||
       a->sampler_index != b->sampler_index ||
       a->backend_flags != b->backend_flags)
      return false;

   unsigned diff_count = 0;
   for (unsigned i = 0; i < a->num_srcs; ++i) {
      int j = nir_tex_instr_src_index(b, a->src[i].src_type);
      if (j < 0)
         return false;
      if (a->src[i].src.ssa == b->src[j].src.ssa)
         continue;
      if (!tex_src_selectable(a->src[i].src_type))
         return false;
      if (a->src[i].src.ssa->num_components !=
             b->src[j].src.ssa->num_components ||
          a->src[i].src.ssa->bit_size != b->src[j].src.ssa->bit_size)
         return false;
      if (++diff_count > 4)
         return false;
   }

   return diff_count >= 1;
}

static bool
block_range_has_sync_or_store(nir_instr *start, nir_instr *end)
{
   for (nir_instr *i = nir_instr_next(start); i && i != end;
        i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_call || i->type == nir_instr_type_cmat_call)
         return true;
      if (i->type == nir_instr_type_intrinsic &&
          !(nir_intrinsic_infos[nir_instr_as_intrinsic(i)->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE))
         return true;
   }
   return false;
}

static bool
try_opt_select_tex(nir_builder *b, nir_alu_instr *alu, nir_scalar norm_cond,
                   nir_scalar t, nir_scalar f, const unsigned *swizzle,
                   unsigned components)
{
   nir_instr *it = nir_def_instr(t.def);
   nir_instr *if_ = nir_def_instr(f.def);
   if (it->type != nir_instr_type_tex || if_->type != nir_instr_type_tex ||
       it == if_)
      return false;

   if (it->block != alu->instr.block || if_->block != alu->instr.block)
      return false;

   nir_tex_instr *tex_t = nir_instr_as_tex(it);
   nir_tex_instr *tex_f = nir_instr_as_tex(if_);
   if (!same_selectable_tex(tex_t, tex_f))
      return false;

   /* Strictly require both texture fetches to die so we turn 2 fetches into 1,
    * and never move across a store, atomic, barrier, or discard/demote. */
   if (!def_used_only_by_matching_bcsel(&tex_t->def, norm_cond, &tex_t->def,
                                        &tex_f->def, 0) ||
       !def_used_only_by_matching_bcsel(&tex_f->def, norm_cond, &tex_t->def,
                                        &tex_f->def, 0))
      return false;

   if (block_range_has_sync_or_store(&tex_t->instr, &alu->instr) ||
       block_range_has_sync_or_store(&tex_f->instr, &alu->instr))
      return false;

   /* Collect all matching sibling bcsels and ensure the single cloned fetch
    * inserted at alu dominates every one of them (any use outside alu's block
    * is strictly dominated by alu's block because tex_t is defined here). */
   nir_alu_instr *sibs[MAX_SELECT_SIBLINGS];
   bool sib_dom[MAX_SELECT_SIBLINGS];
   unsigned num_sibs = 0;
   if (!collect_matching_bcsels(&tex_t->def, norm_cond, &tex_t->def,
                                &tex_f->def, sibs, &num_sibs, 0))
      return false;

   for (unsigned i = 0; i < num_sibs; ++i) {
      if (sibs[i] == alu) {
         sib_dom[i] = true;
      } else if (sibs[i]->instr.block == alu->instr.block) {
         if (!instr_precedes_in_block(&alu->instr, &sibs[i]->instr))
            return false;
         sib_dom[i] = true;
      } else {
         sib_dom[i] = true;
      }
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *c = nir_channel(b, norm_cond.def, norm_cond.comp);
   nir_tex_instr *cloned =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex_t->instr));

   for (unsigned i = 0; i < cloned->num_srcs; ++i) {
      int j = nir_tex_instr_src_index(tex_f, tex_t->src[i].src_type);
      assert(j >= 0);
      if (tex_t->src[i].src.ssa != tex_f->src[j].src.ssa) {
         nir_def *sel_src =
            nir_bcsel(b, c, tex_t->src[i].src.ssa, tex_f->src[j].src.ssa);
         cloned->src[i].src = nir_src_for_ssa(sel_src);
      }
   }

   nir_builder_instr_insert(b, &cloned->instr);
   rewrite_dominated_siblings(b, alu, &cloned->def, norm_cond, &tex_t->def,
                              &tex_f->def, sibs, num_sibs, sib_dom);
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_swizzle(b, &cloned->def, swizzle, components));
   return true;
}

static bool
opt_select_load(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || list_is_empty(&alu->def.uses))
      return false;

   const unsigned components = alu->def.num_components;
   bool inv = false;
   nir_scalar norm_cond = normalize_cond(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]), &inv);
   nir_scalar s1 =
      nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   nir_scalar s2 =
      nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   nir_scalar t = inv ? s2 : s1;
   nir_scalar f = inv ? s1 : s2;
   if (t.comp != f.comp)
      return false;

   unsigned swizzle[NIR_MAX_VEC_COMPONENTS];
   if (!bcsel_matches_pair(alu, norm_cond, t.def, f.def, swizzle))
      return false;

   if (try_opt_select_tex(b, alu, norm_cond, t, f, swizzle, components))
      return true;

   nir_intrinsic_instr *load_t = reorderable_load(t);
   nir_intrinsic_instr *load_f = reorderable_load(f);

   if (!load_t || !load_f || load_t == load_f ||
       !same_load_shape(b->shader, load_t, load_f))
      return false;

   const bool t_dies = def_used_only_by_matching_bcsel(
      &load_t->def, norm_cond, &load_t->def, &load_f->def, 0);
   const bool f_dies = def_used_only_by_matching_bcsel(
      &load_f->def, norm_cond, &load_t->def, &load_f->def, 0);
   /* Never emit a 3rd load when both original loads have surviving uses. */
   if (!t_dies && !f_dies)
      return false;

   /* Collect matching sibling bcsels before replacing alu so scalarized vec
    * selects share a single emitted load and address select. */
   nir_alu_instr *sibs[MAX_SELECT_SIBLINGS];
   bool sib_dom[MAX_SELECT_SIBLINGS];
   unsigned num_sibs = 0;
   if (!collect_matching_bcsels(&load_t->def, norm_cond, &load_t->def,
                                &load_f->def, sibs, &num_sibs, 0))
      return false;

   const bool def_in_alu_block = load_t->instr.block == alu->instr.block &&
                                 load_f->instr.block == alu->instr.block;
   for (unsigned i = 0; i < num_sibs; ++i) {
      if (sibs[i] == alu)
         sib_dom[i] = true;
      else if (sibs[i]->instr.block == alu->instr.block)
         sib_dom[i] = instr_precedes_in_block(&alu->instr, &sibs[i]->instr);
      else
         sib_dom[i] = def_in_alu_block;
   }

   if (load_t->intrinsic == nir_intrinsic_load_shared) {
      int base_t = nir_intrinsic_base(load_t);
      int base_f = nir_intrinsic_base(load_f);
      const bool diff_base = base_t != base_f;
      const bool diff_off = load_t->src[0].ssa != load_f->src[0].ssa;
      if (!diff_base && !diff_off)
         return false;
      if (diff_base && (!t_dies || !f_dies))
         return false;

      uint64_t delta_t = 0, delta_f = 0;
      if (!shared_base_delta_units(b->shader, load_t, load_f, &delta_t,
                                   &delta_f))
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      nir_def *c = nir_channel(b, norm_cond.def, norm_cond.comp);
      int common_base = MIN2(base_t, base_f);
      nir_def *off;

      if (!diff_base) {
         off = nir_bcsel(b, c, load_t->src[0].ssa, load_f->src[0].ssa);
      } else if (!diff_off) {
         unsigned off_bits = load_t->src[0].ssa->bit_size;
         nir_def *delta =
            nir_bcsel(b, c, nir_imm_intN_t(b, delta_t, off_bits),
                      nir_imm_intN_t(b, delta_f, off_bits));
         off = nir_iadd(b, load_t->src[0].ssa, delta);
      } else {
         nir_def *off_t =
            delta_t == 0 ? load_t->src[0].ssa
                         : nir_iadd_imm(b, load_t->src[0].ssa, delta_t);
         nir_def *off_f =
            delta_f == 0 ? load_f->src[0].ssa
                         : nir_iadd_imm(b, load_f->src[0].ssa, delta_f);
         off = nir_bcsel(b, c, off_t, off_f);
      }

      nir_def *load = nir_load_shared(
         b, load_t->def.num_components, load_t->def.bit_size, off,
         .base = common_base,
         .access = nir_intrinsic_access(load_t),
         .align_mul = nir_intrinsic_align_mul(load_t),
         .align_offset = nir_intrinsic_align_offset(load_t));
      rewrite_dominated_siblings(b, alu, load, norm_cond, &load_t->def,
                                 &load_f->def, sibs, num_sibs, sib_dom);
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_swizzle(b, load, swizzle, components));
      return true;
   }

   const bool diff_base = load_t->src[0].ssa != load_f->src[0].ssa;
   const bool diff_idx = load_t->src[1].ssa != load_f->src[1].ssa;
   if (!diff_base && !diff_idx)
      return false;
   if (diff_base && diff_idx &&
       (!t_dies || !f_dies || load_t->def.num_components < 2))
      return false;

   /* Keep the reflection kernels' constant reads in the preamble. Selecting
    * a base per lane instead makes the reads divergent and keeps the
    * addresses live across the unrolled samples.
    */
   if (diff_base && load_t->intrinsic == nir_intrinsic_load_constant_agx &&
       b->shader->options && b->shader->options->max_unroll_iterations_nested &&
       agx_profile_ray(b->shader))
      return false;

   /* In texture loops, keep uniform reads eligible for the preamble.
    * Selecting the base per lane can otherwise leave both address math
    * and a divergent memory operation live alongside the samples. */
   if (diff_base && load_t->intrinsic == nir_intrinsic_load_constant_agx &&
       *(const bool *)data) {
      nir_metadata_require(b->impl, nir_metadata_divergence);
      if (norm_cond.def->divergent && !load_t->def.divergent &&
          !load_f->def.divergent)
         return false;
   }

   /* Both loads dominate the select, so a base/index selected here does too. */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *c = nir_channel(b, norm_cond.def, norm_cond.comp);

   nir_def *base = diff_base
                      ? nir_bcsel(b, c, load_t->src[0].ssa, load_f->src[0].ssa)
                      : load_t->src[0].ssa;
   nir_def *index = diff_idx
                       ? nir_bcsel(b, c, load_t->src[1].ssa, load_f->src[1].ssa)
                       : load_t->src[1].ssa;

   nir_def *load =
      load_t->intrinsic == nir_intrinsic_load_constant_agx
         ? nir_load_constant_agx(b, load_t->def.num_components,
                                 load_t->def.bit_size, base, index,
                                 .access = nir_intrinsic_access(load_t),
                                 .base = nir_intrinsic_base(load_t),
                                 .format = nir_intrinsic_format(load_t),
                                 .sign_extend = nir_intrinsic_sign_extend(load_t))
         : nir_load_agx(b, load_t->def.num_components, load_t->def.bit_size,
                        base, index,
                        .access = nir_intrinsic_access(load_t),
                        .base = nir_intrinsic_base(load_t),
                        .format = nir_intrinsic_format(load_t),
                        .sign_extend = nir_intrinsic_sign_extend(load_t));

   rewrite_dominated_siblings(b, alu, load, norm_cond, &load_t->def,
                              &load_f->def, sibs, num_sibs, sib_dom);
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_swizzle(b, load, swizzle, components));
   return true;
}

bool
agx_nir_opt_select_load(nir_shader *shader)
{
   bool protect_uniform = shader->options && agx_compute_has_texture_loop(shader);
   return nir_shader_alu_pass(shader, opt_select_load,
                              nir_metadata_control_flow, &protect_uniform);
}
