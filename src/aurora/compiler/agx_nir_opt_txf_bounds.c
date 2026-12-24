/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/*
 * G17P (Gen9) lacks hardware robustImageAccess2 bounds checks on integer
 * texelFetch (txf), so agx_nir_lower_texture() emits per-tap size compares,
 * coordinate clamping, and result selects for every 2D/3D txf.
 *
 * Multi-tap stencils (2x2, 3x3, 4x4, cross filters, bilateral blurs) fetch
 * from the same texture/LOD/layer at constant integer offsets from a shared
 * spatial base (bx + dx_i, by + dy_i [, bz + dz_i]). This pass clusters such
 * fetches within a single basic block and versions each cluster behind ONE
 * wrap-safe interior bounding-box check:
 *
 *    u_min_c = (uint32_t)(base_c + min_delta_c)
 *    span_c  = (uint32_t)(max_delta_c - min_delta_c)
 *    ok_c    = u_min_c < usub_sat(size_c, span_c)
 *
 * Wraparound proof (for all 32-bit base_c and span_c <= 32):
 *    u_min_c < usub_sat(W, span_c)
 *    => W > span_c (and W >= 1, proving non-null descriptor) and
 *       u_min_c + span_c < W <= 0xFFFFFFFF (no 32-bit overflow).
 *    For every tap delta_i in [min_delta_c, max_delta_c], let
 *       d_i = (uint32_t)(delta_i - min_delta_c) in [0, span_c].
 *    Then (uint32_t)(base_c + delta_i) == u_min_c + d_i <= u_min_c + span_c < W.
 *
 * In the fast arm (interior == true), every tap in the cluster is proven
 * in-bounds on a non-null view and marked AGX_TEXTURE_FLAG_NO_CLAMP so
 * lower_regular_texture() emits raw txf instructions with zero bounds ALU.
 * In the slow arm (interior == false), taps stay unmodified so
 * lower_regular_texture() emits exact per-tap G17P robustness semantics.
 */

#define AGX_TXF_BBOX_MIN_TAPS         3u
#define AGX_TXF_BBOX_MAX_TAPS         16u
#define AGX_TXF_BBOX_MAX_LIVE_SCALARS 36u
#define AGX_TXF_BBOX_MAX_SPAN         32u
#define AGX_TXF_BBOX_MAX_HOIST        64u
#define AGX_TXF_BBOX_MAX_SCAN_GAP     64u
#define AGX_TXF_BBOX_MAX_CLUSTERS     16u
#define AGX_TXF_BBOX_DECOMPOSE_DEPTH  8u
#define AGX_TXF_BBOX_MAX_BASE_TERMS   4u

struct txf_axis_base {
   nir_scalar terms[AGX_TXF_BBOX_MAX_BASE_TERMS];
   uint8_t shift[AGX_TXF_BBOX_MAX_BASE_TERMS];
   bool neg[AGX_TXF_BBOX_MAX_BASE_TERMS];
   unsigned num_terms;
};

struct txf_key {
   enum glsl_sampler_dim sampler_dim;
   unsigned spatial_dims;
   bool is_array;
   bool has_nonzero_lod;
   unsigned texture_index;
   nir_src handle_src;
   nir_scalar lod;
   nir_scalar layer;
   struct txf_axis_base base[3];
};

static bool
txf_has_nonzero_lod(const nir_tex_instr *tex)
{
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (idx < 0)
      return false;

   nir_scalar s = nir_scalar_resolved(tex->src[idx].src.ssa, 0);
   return !(nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0);
}

static bool
txf_scalar_equal(nir_scalar a, nir_scalar b)
{
   if (a.def == NULL || b.def == NULL)
      return a.def == b.def;

   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (nir_scalar_equal(a, b))
      return true;

   if (nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
       a.def->bit_size == b.def->bit_size) {
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);
   }

   /* nir_legalize_16bit_sampler_srcs() emits a fresh i2i16/u2u16 before each
    * txf without running CSE in between. Match identical narrowing casts. */
   if (nir_scalar_is_alu(a) && nir_scalar_is_alu(b) &&
       nir_scalar_alu_op(a) == nir_scalar_alu_op(b) &&
       (nir_scalar_alu_op(a) == nir_op_i2i16 ||
        nir_scalar_alu_op(a) == nir_op_u2u16)) {
      return txf_scalar_equal(nir_scalar_chase_alu_src(a, 0),
                              nir_scalar_chase_alu_src(b, 0));
   }

   return false;
}

static bool
txf_value_equal(nir_src a, nir_src b)
{
   if (a.ssa == b.ssa)
      return true;

   if (a.ssa->bit_size != b.ssa->bit_size ||
       a.ssa->num_components != b.ssa->num_components ||
       !nir_src_is_const(a) || !nir_src_is_const(b))
      return false;

   const nir_const_value *av = nir_src_as_const_value(a);
   const nir_const_value *bv = nir_src_as_const_value(b);
   for (unsigned i = 0; i < a.ssa->num_components; ++i) {
      if (nir_const_value_as_uint(av[i], a.ssa->bit_size) !=
          nir_const_value_as_uint(bv[i], b.ssa->bit_size))
         return false;
   }
   return true;
}

static bool
txf_source_equal(nir_src a, nir_src b)
{
   if (txf_value_equal(a, b))
      return true;

   nir_intrinsic_instr *ai = nir_src_as_intrinsic(a);
   nir_intrinsic_instr *bi = nir_src_as_intrinsic(b);
   if (!ai || !bi || ai->intrinsic != nir_intrinsic_bindless_image_agx ||
       bi->intrinsic != nir_intrinsic_bindless_image_agx ||
       a.ssa->bit_size != b.ssa->bit_size ||
       a.ssa->num_components != b.ssa->num_components ||
       nir_intrinsic_desc_set(ai) != nir_intrinsic_desc_set(bi))
      return false;

   return txf_value_equal(ai->src[0], bi->src[0]);
}

/* Peel constant additive offsets and provably disjoint-bit ior offsets from a
 * 32-bit scalar such that value == (uint32_t)(*base_out + *delta_out) in
 * 32-bit modular arithmetic. A constant yields base_out->def == NULL.
 */
static void
peel_const_offset(nir_scalar s, nir_scalar *base_out, int64_t *delta_out)
{
   s = nir_scalar_chase_movs(s);
   int64_t delta = 0;

   for (unsigned step = 0; step < AGX_TXF_BBOX_DECOMPOSE_DEPTH; ++step) {
      if (nir_scalar_is_const(s)) {
         delta += (int64_t)(int32_t)nir_scalar_as_int(s);
         *base_out = (nir_scalar){NULL, 0};
         *delta_out = delta;
         return;
      }

      if (!nir_scalar_is_alu(s))
         break;

      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         if (nir_scalar_is_const(s1)) {
            delta += (int64_t)(int32_t)nir_scalar_as_int(s1);
            s = s0;
            continue;
         }
         if (nir_scalar_is_const(s0)) {
            delta += (int64_t)(int32_t)nir_scalar_as_int(s0);
            s = s1;
            continue;
         }
         break;
      } else if (op == nir_op_isub) {
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         if (nir_scalar_is_const(s1)) {
            delta -= (int64_t)(int32_t)nir_scalar_as_int(s1);
            s = s0;
            continue;
         }
         break;
      } else if (op == nir_op_ior) {
         /* nir_opt_algebraic turns (iadd (ishl x, s), k) into (ior ...) when
          * k < (1 << s). Recognize provably disjoint-bit ior as iadd.
          */
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         nir_scalar cs, other;
         if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
            cs = s1;
            other = s0;
         } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
            cs = s0;
            other = s1;
         } else {
            break;
         }

         uint32_t k = (uint32_t)nir_scalar_as_uint(cs);
         if (k > (uint32_t)INT32_MAX || !nir_scalar_is_alu(other))
            break;

         bool disjoint = false;
         nir_op oop = nir_scalar_alu_op(other);
         if (oop == nir_op_ishl) {
            nir_scalar sh =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 1));
            if (nir_scalar_is_const(sh)) {
               uint32_t shift = (uint32_t)nir_scalar_as_uint(sh) & 31u;
               disjoint = shift > 0 && (k & (~0u << shift)) == 0;
            }
         } else if (oop == nir_op_iand) {
            for (unsigned i = 0; i < 2; ++i) {
               nir_scalar m =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, i));
               if (nir_scalar_is_const(m) &&
                   (((uint32_t)nir_scalar_as_uint(m)) & k) == 0) {
                  disjoint = true;
                  break;
               }
            }
         }

         if (disjoint) {
            delta += (int64_t)k;
            s = other;
            continue;
         }
         break;
      } else {
         break;
      }
   }

   *base_out = s;
   *delta_out = delta;
}

static void
txf_axis_base_add_term(struct txf_axis_base *base, nir_scalar val,
                       uint8_t shift, bool neg)
{
   for (unsigned i = 0; i < base->num_terms; ++i) {
      if (base->shift[i] == shift && base->neg[i] != neg &&
          txf_scalar_equal(base->terms[i], val)) {
         /* Opposite-sign identical terms cancel in 32-bit modular arithmetic. */
         base->num_terms--;
         base->terms[i] = base->terms[base->num_terms];
         base->shift[i] = base->shift[base->num_terms];
         base->neg[i] = base->neg[base->num_terms];
         return;
      }
   }

   assert(base->num_terms < AGX_TXF_BBOX_MAX_BASE_TERMS);
   unsigned idx = base->num_terms++;
   base->terms[idx] = val;
   base->shift[idx] = shift;
   base->neg[idx] = neg;
}

struct txf_work_item {
   nir_scalar val;
   uint8_t shift;
   bool neg;
};

/* Decompose a 32-bit coordinate scalar into a canonicalized multi-term linear
 * base (sum of +/-(term_i << shift_i)) and constant offset such that
 * value == (uint32_t)(base + delta) in 32-bit modular arithmetic.
 * A constant coordinate yields base_out->num_terms == 0.
 */
static void
decompose_coord_scalar(nir_scalar s, struct txf_axis_base *base_out,
                       int64_t *delta_out)
{
   memset(base_out, 0, sizeof(*base_out));

   struct txf_work_item queue[1 + 2 * AGX_TXF_BBOX_DECOMPOSE_DEPTH];
   unsigned head = 0, tail = 0;
   unsigned splits = 0;
   int64_t delta = 0;

   queue[tail++] = (struct txf_work_item){
      .val = s,
      .shift = 0,
      .neg = false,
   };

   while (head < tail) {
      struct txf_work_item item = queue[head++];
      nir_scalar cur;
      int64_t local_delta = 0;
      peel_const_offset(item.val, &cur, &local_delta);

      if (local_delta != 0) {
         int64_t scaled =
            (int64_t)(int32_t)((uint32_t)local_delta << item.shift);
         if (item.neg)
            delta -= scaled;
         else
            delta += scaled;
      }

      if (cur.def == NULL)
         continue;

      unsigned pending = tail - head;
      bool can_unary = splits < AGX_TXF_BBOX_DECOMPOSE_DEPTH;
      bool can_binary =
         can_unary &&
         (base_out->num_terms + pending + 2 <= AGX_TXF_BBOX_MAX_BASE_TERMS);

      if (nir_scalar_is_alu(cur)) {
         nir_op op = nir_scalar_alu_op(cur);
         if (op == nir_op_iadd && can_binary) {
            queue[tail++] = (struct txf_work_item){
               .val = nir_scalar_chase_alu_src(cur, 0),
               .shift = item.shift,
               .neg = item.neg,
            };
            queue[tail++] = (struct txf_work_item){
               .val = nir_scalar_chase_alu_src(cur, 1),
               .shift = item.shift,
               .neg = item.neg,
            };
            splits++;
            continue;
         } else if (op == nir_op_isub && can_binary) {
            queue[tail++] = (struct txf_work_item){
               .val = nir_scalar_chase_alu_src(cur, 0),
               .shift = item.shift,
               .neg = item.neg,
            };
            queue[tail++] = (struct txf_work_item){
               .val = nir_scalar_chase_alu_src(cur, 1),
               .shift = item.shift,
               .neg = !item.neg,
            };
            splits++;
            continue;
         } else if (op == nir_op_ineg && can_unary) {
            queue[tail++] = (struct txf_work_item){
               .val = nir_scalar_chase_alu_src(cur, 0),
               .shift = item.shift,
               .neg = !item.neg,
            };
            splits++;
            continue;
         } else if (op == nir_op_ishl && can_unary) {
            nir_scalar sh =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(cur, 1));
            if (nir_scalar_is_const(sh)) {
               unsigned sh_amt = (uint32_t)nir_scalar_as_uint(sh) & 31u;
               if (item.shift + sh_amt >= 32u) {
                  /* Shifting left by >= 32 total bits yields constant 0. */
                  continue;
               }
               queue[tail++] = (struct txf_work_item){
                  .val = nir_scalar_chase_alu_src(cur, 0),
                  .shift = (uint8_t)(item.shift + sh_amt),
                  .neg = item.neg,
               };
               splits++;
               continue;
            }
         }
      }

      txf_axis_base_add_term(base_out, cur, item.shift, item.neg);
   }

   *delta_out = (int64_t)(int32_t)(uint32_t)delta;
}

static bool
txf_axis_base_equal(const struct txf_axis_base *a,
                    const struct txf_axis_base *b)
{
   if (a->num_terms != b->num_terms)
      return false;

   uint8_t used = 0;
   for (unsigned i = 0; i < a->num_terms; ++i) {
      bool found = false;
      for (unsigned j = 0; j < b->num_terms; ++j) {
         if (used & (1u << j))
            continue;
         if (a->shift[i] == b->shift[j] && a->neg[i] == b->neg[j] &&
             txf_scalar_equal(a->terms[i], b->terms[j])) {
            used |= (1u << j);
            found = true;
            break;
         }
      }
      if (!found)
         return false;
   }

   return true;
}

static bool
txf_is_basic_candidate(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_txf &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_3D) &&
          !tex->is_sparse && !tex->is_shadow &&
          !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP);
}

static bool
txf_parse(const nir_tex_instr *tex, struct txf_key *key, int64_t deltas[3])
{
   if (!txf_is_basic_candidate(tex))
      return false;

   int coord_idx = -1;
   int handle_idx = -1;
   int lod_idx = -1;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         coord_idx = i;
         break;
      case nir_tex_src_texture_handle:
         handle_idx = i;
         break;
      case nir_tex_src_lod:
         lod_idx = i;
         break;
      default:
         /* Skip min_lod, offset, already-lowered backend1, etc. */
         return false;
      }
   }

   if (coord_idx < 0 || handle_idx < 0)
      return false;

   const unsigned spatial_dims =
      (tex->sampler_dim == GLSL_SAMPLER_DIM_3D) ? 3u : 2u;
   if (tex->coord_components != spatial_dims + (tex->is_array ? 1u : 0u))
      return false;

   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (coord->bit_size != 32 || coord->num_components < tex->coord_components)
      return false;

   const bool nonzero_lod = txf_has_nonzero_lod(tex);

   memset(key, 0, sizeof(*key));
   key->sampler_dim = tex->sampler_dim;
   key->spatial_dims = spatial_dims;
   key->is_array = tex->is_array;
   key->has_nonzero_lod = nonzero_lod;
   key->texture_index = tex->texture_index;
   key->handle_src = tex->src[handle_idx].src;
   if (nonzero_lod)
      key->lod = nir_scalar_resolved(tex->src[lod_idx].src.ssa, 0);
   if (tex->is_array)
      key->layer = nir_scalar_resolved(coord, spatial_dims);

   for (unsigned c = 0; c < spatial_dims; ++c) {
      decompose_coord_scalar(nir_get_scalar(coord, c), &key->base[c],
                             &deltas[c]);
   }

   /* Skip fetches where every coordinate component is provably zero and
    * lod == 0: lower_regular_texture() already handles them with zero checks,
    * and skipping here guarantees a non-empty interior predicate.
    */
   if (!nonzero_lod && (!tex->is_array || nir_scalar_is_zero(key->layer))) {
      bool all_zero = true;
      for (unsigned c = 0; c < spatial_dims; ++c) {
         if (key->base[c].num_terms != 0 || deltas[c] != 0) {
            all_zero = false;
            break;
         }
      }
      if (all_zero)
         return false;
   }

   return true;
}

static bool
txf_keys_match(const struct txf_key *a, const struct txf_key *b)
{
   if (a->sampler_dim != b->sampler_dim || a->is_array != b->is_array ||
       a->has_nonzero_lod != b->has_nonzero_lod ||
       a->texture_index != b->texture_index)
      return false;

   if (!txf_source_equal(a->handle_src, b->handle_src))
      return false;

   if (a->has_nonzero_lod && !txf_scalar_equal(a->lod, b->lod))
      return false;

   if (a->is_array && !txf_scalar_equal(a->layer, b->layer))
      return false;

   for (unsigned c = 0; c < a->spatial_dims; ++c) {
      if (!txf_axis_base_equal(&a->base[c], &b->base[c]))
         return false;
   }

   return true;
}

static unsigned
txf_live_scalars(const nir_tex_instr *tex)
{
   unsigned mask = nir_def_components_read(&tex->def);
   unsigned comps = mask ? util_bitcount(mask) : tex->def.num_components;
   unsigned words = DIV_ROUND_UP(comps * tex->def.bit_size, 32u);
   return MAX2(words, 1u);
}

static bool
instr_stops_scan(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
      return false;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      /* Shared-memory and stage-output stores live in address spaces disjoint
       * from sampled textures and commonly sit between tiled txf preloads
       * (e.g. loading a 2x2/4x4 texel tile into LDS before a barrier). */
      if (intr->intrinsic == nir_intrinsic_store_shared ||
          intr->intrinsic == nir_intrinsic_store_output)
         return false;
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
   default:
      return true;
   }
}

static bool
instr_is_hoistable(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_bindless_image_agx;
   default:
      return false;
   }
}

struct hoist_collect_state {
   const struct set *seen_since_first;
   const struct set *to_hoist;
   nir_instr *pending[AGX_TXF_BBOX_MAX_HOIST];
   unsigned pending_count;
   unsigned budget_left;
   bool failed;
};

static bool
collect_src_dep(nir_src *src, void *data)
{
   struct hoist_collect_state *st = data;
   if (st->failed)
      return false;

   nir_instr *def_i = nir_def_instr(src->ssa);
   if (!_mesa_set_search(st->seen_since_first, def_i))
      return true;

   if (_mesa_set_search(st->to_hoist, def_i))
      return true;

   for (unsigned i = 0; i < st->pending_count; ++i) {
      if (st->pending[i] == def_i)
         return true;
   }

   if (!instr_is_hoistable(def_i) || st->pending_count >= st->budget_left) {
      st->failed = true;
      return false;
   }

   st->pending[st->pending_count++] = def_i;
   return true;
}

static bool
collect_hoist_deps(nir_tex_instr *cand, const struct set *seen_since_first,
                   struct set *to_hoist)
{
   struct hoist_collect_state st = {
      .seen_since_first = seen_since_first,
      .to_hoist = to_hoist,
      .pending_count = 0,
      .budget_left = AGX_TXF_BBOX_MAX_HOIST > to_hoist->entries
                        ? (AGX_TXF_BBOX_MAX_HOIST - to_hoist->entries)
                        : 0,
      .failed = false,
   };

   nir_foreach_src(&cand->instr, collect_src_dep, &st);
   for (unsigned i = 0; i < st.pending_count && !st.failed; ++i)
      nir_foreach_src(st.pending[i], collect_src_dep, &st);

   if (st.failed)
      return false;

   for (unsigned i = 0; i < st.pending_count; ++i)
      _mesa_set_add(to_hoist, st.pending[i]);

   return true;
}

static nir_def *
build_txf_size_query(nir_builder *b, nir_tex_instr *tex)
{
   int src_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod_u32 =
      src_lod >= 0 ? nir_u2u32(b, tex->src[src_lod].src.ssa) : NULL;

   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
                                           tex->coord_components,
                                           nir_type_int32, false, true);
   if (lod_u32) {
      nir_tex_instr *txs = nir_def_as_tex(size);
      int dst_lod = nir_tex_instr_src_index(txs, nir_tex_src_lod);
      assert(dst_lod >= 0);
      nir_src_rewrite(&txs->src[dst_lod].src, lod_u32);
   }
   return size;
}

static bool
try_version_cluster(nir_shader *shader, nir_tex_instr *first,
                    struct set *removed)
{
   struct txf_key key;
   int64_t first_delta[3] = {0, 0, 0};
   int64_t min_delta[3] = {0, 0, 0};
   int64_t max_delta[3] = {0, 0, 0};

   if (!txf_parse(first, &key, first_delta))
      return false;

   for (unsigned c = 0; c < key.spatial_dims; ++c) {
      min_delta[c] = first_delta[c];
      max_delta[c] = first_delta[c];
   }

   nir_tex_instr *cluster[AGX_TXF_BBOX_MAX_TAPS];
   unsigned count = 0;
   cluster[count++] = first;
   unsigned live_scalars = txf_live_scalars(first);
   nir_instr *last = &first->instr;

   struct set *seen_since_first = NULL;
   struct set *to_hoist = NULL;

   unsigned gap = 0;
   for (nir_instr *instr = nir_instr_next(&first->instr); instr;
        instr = nir_instr_next(instr)) {
      if (instr_stops_scan(instr))
         break;

      bool added = false;
      if (instr->type == nir_instr_type_tex &&
          count < AGX_TXF_BBOX_MAX_TAPS) {
         nir_tex_instr *cand = nir_instr_as_tex(instr);
         struct txf_key ckey;
         int64_t cdeltas[3] = {0, 0, 0};
         if (!_mesa_set_search(removed, cand) &&
             txf_parse(cand, &ckey, cdeltas) && txf_keys_match(&key, &ckey)) {
            int64_t next_min[3], next_max[3];
            bool span_ok = true;
            for (unsigned c = 0; c < key.spatial_dims; ++c) {
               next_min[c] = MIN2(min_delta[c], cdeltas[c]);
               next_max[c] = MAX2(max_delta[c], cdeltas[c]);
               if (next_max[c] - next_min[c] > (int64_t)AGX_TXF_BBOX_MAX_SPAN) {
                  span_ok = false;
                  break;
               }
            }

            unsigned cand_scalars = txf_live_scalars(cand);
            if (span_ok &&
                (live_scalars + cand_scalars <= AGX_TXF_BBOX_MAX_LIVE_SCALARS ||
                 count < AGX_TXF_BBOX_MIN_TAPS)) {
               if (!seen_since_first) {
                  seen_since_first = _mesa_pointer_set_create(NULL);
                  to_hoist = _mesa_pointer_set_create(NULL);
                  for (nir_instr *s = &first->instr; s != instr;
                       s = nir_instr_next(s))
                     _mesa_set_add(seen_since_first, s);
               }

               if (collect_hoist_deps(cand, seen_since_first, to_hoist)) {
                  for (unsigned c = 0; c < key.spatial_dims; ++c) {
                     min_delta[c] = next_min[c];
                     max_delta[c] = next_max[c];
                  }
                  cluster[count++] = cand;
                  live_scalars += cand_scalars;
                  last = instr;
                  gap = 0;
                  added = true;
               }
            }
         }
      }

      if (seen_since_first)
         _mesa_set_add(seen_since_first, instr);

      if (!added) {
         if (++gap > AGX_TXF_BBOX_MAX_SCAN_GAP)
            break;
      }

      if (count == AGX_TXF_BBOX_MAX_TAPS ||
          (count >= AGX_TXF_BBOX_MIN_TAPS &&
           live_scalars >= AGX_TXF_BBOX_MAX_LIVE_SCALARS))
         break;
   }

   if (count < AGX_TXF_BBOX_MIN_TAPS) {
      if (seen_since_first) {
         _mesa_set_destroy(seen_since_first, NULL);
         _mesa_set_destroy(to_hoist, NULL);
      }
      return false;
   }

   assert(seen_since_first && to_hoist);

   /* Hoist pure coordinate/handle dependencies of cluster[1..count-1] before
    * `first`, preserving original program order.
    */
   if (to_hoist->entries > 0) {
      for (nir_instr *instr = nir_instr_next(&first->instr); instr;) {
         nir_instr *next = nir_instr_next(instr);
         bool done = (instr == last);
         if (_mesa_set_search(to_hoist, instr))
            nir_instr_move(nir_before_instr(&first->instr), instr);
         if (done)
            break;
         instr = next;
      }
   }

   _mesa_set_destroy(seen_since_first, NULL);
   _mesa_set_destroy(to_hoist, NULL);

   /* Build the single interior bounding-box guard before `first`. */
   nir_builder b = nir_builder_at(nir_before_instr(&first->instr));
   int first_coord_idx = nir_tex_instr_src_index(first, nir_tex_src_coord);
   assert(first_coord_idx >= 0);
   nir_def *first_coord = first->src[first_coord_idx].src.ssa;

   bool check_axis[3] = {false, false, false};
   bool need_size = false;
   for (unsigned c = 0; c < key.spatial_dims; ++c) {
      const bool const_zero =
         key.base[c].num_terms == 0 && min_delta[c] == 0 && max_delta[c] == 0;
      if (!const_zero) {
         check_axis[c] = true;
         need_size = true;
      }
   }

   const bool check_layer = key.is_array && !nir_scalar_is_zero(key.layer);
   if (check_layer)
      need_size = true;

   nir_def *size = need_size ? build_txf_size_query(&b, first) : NULL;
   nir_def *in_interior = NULL;

   for (unsigned c = 0; c < key.spatial_dims; ++c) {
      if (!check_axis[c])
         continue;

      const uint32_t span = (uint32_t)(max_delta[c] - min_delta[c]);
      nir_def *u_min;
      if (key.base[c].num_terms == 0) {
         u_min = nir_imm_int(&b, (int32_t)(uint32_t)min_delta[c]);
      } else if (min_delta[c] == first_delta[c]) {
         u_min = nir_channel(&b, first_coord, c);
      } else if (key.base[c].num_terms == 1 && !key.base[c].neg[0] &&
                 key.base[c].shift[0] == 0) {
         nir_def *bv =
            nir_channel(&b, key.base[c].terms[0].def, key.base[c].terms[0].comp);
         u_min = (min_delta[c] == 0)
                    ? bv
                    : nir_iadd_imm(&b, bv, (int32_t)(uint32_t)min_delta[c]);
      } else {
         /* first_coord[c] == base + first_delta[c] (mod 2^32), so adding
          * (min_delta[c] - first_delta[c]) yields base + min_delta[c] with at
          * most one iadd and without recomputing multi-term/shifted bases. */
         nir_def *fc = nir_channel(&b, first_coord, c);
         u_min = nir_iadd_imm(
            &b, fc, (int32_t)(uint32_t)(min_delta[c] - first_delta[c]));
      }

      nir_def *dim = nir_channel(&b, size, c);
      nir_def *lim = (span == 0) ? dim : nir_usub_sat(&b, dim, nir_imm_int(&b, span));
      nir_def *ok = nir_ult(&b, u_min, lim);
      in_interior = in_interior ? nir_iand(&b, in_interior, ok) : ok;
   }

   if (check_layer) {
      nir_def *layer_val = nir_channel(&b, key.layer.def, key.layer.comp);
      nir_def *ok =
         nir_ult(&b, layer_val, nir_channel(&b, size, key.spatial_dims));
      in_interior = in_interior ? nir_iand(&b, in_interior, ok) : ok;
   }

   if (key.has_nonzero_lod) {
      nir_def *lod_val =
         nir_u2u32(&b, nir_channel(&b, key.lod.def, key.lod.comp));
      nir_def *levels = nir_build_texture_query(
         &b, first, nir_texop_query_levels, 1, nir_type_int32, false, false);
      nir_def *ok = nir_ult(&b, lod_val, levels);
      in_interior = in_interior ? nir_iand(&b, in_interior, ok) : ok;
   }

   assert(in_interior != NULL);

   nir_def *fast_vals[AGX_TXF_BBOX_MAX_TAPS];
   nir_def *slow_vals[AGX_TXF_BBOX_MAX_TAPS];

   nir_if *nif = nir_push_if(&b, in_interior);
   for (unsigned i = 0; i < count; ++i) {
      nir_tex_instr *fast =
         nir_instr_as_tex(nir_instr_clone(shader, &cluster[i]->instr));
      fast->backend_flags |= AGX_TEXTURE_FLAG_NO_CLAMP;
      nir_builder_instr_insert(&b, &fast->instr);
      fast_vals[i] = &fast->def;
   }

   nir_push_else(&b, nif);
   for (unsigned i = 0; i < count; ++i) {
      nir_tex_instr *slow =
         nir_instr_as_tex(nir_instr_clone(shader, &cluster[i]->instr));
      nir_builder_instr_insert(&b, &slow->instr);
      slow_vals[i] = &slow->def;
   }
   nir_pop_if(&b, nif);

   for (unsigned i = 0; i < count; ++i) {
      nir_def *phi = nir_if_phi(&b, fast_vals[i], slow_vals[i]);
      nir_def_rewrite_uses(&cluster[i]->def, phi);
      nir_instr_remove(&cluster[i]->instr);
      _mesa_set_add(removed, cluster[i]);
   }

   return true;
}

bool
agx_nir_opt_txf_bounds(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray candidates;
      util_dynarray_init(&candidates, NULL);

      nir_foreach_block(block, impl) {
         nir_tex_instr *seg_head[AGX_TXF_BBOX_MIN_TAPS - 1];
         unsigned seg_count = 0;

         nir_foreach_instr(instr, block) {
            if (instr_stops_scan(instr)) {
               seg_count = 0;
               continue;
            }
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (!txf_is_basic_candidate(tex))
               continue;

            struct txf_key dummy_key;
            int64_t dummy_deltas[3];
            if (!txf_parse(tex, &dummy_key, dummy_deltas))
               continue;

            if (seg_count < AGX_TXF_BBOX_MIN_TAPS - 1) {
               seg_head[seg_count++] = tex;
            } else {
               if (seg_count == AGX_TXF_BBOX_MIN_TAPS - 1) {
                  for (unsigned i = 0; i < AGX_TXF_BBOX_MIN_TAPS - 1; ++i)
                     util_dynarray_append(&candidates, seg_head[i]);
               }
               util_dynarray_append(&candidates, tex);
               seg_count++;
            }
         }
      }

      unsigned total = util_dynarray_num_elements(&candidates, nir_tex_instr *);
      bool func_progress = false;

      if (total >= AGX_TXF_BBOX_MIN_TAPS) {
         struct set *removed = _mesa_pointer_set_create(NULL);
         unsigned clusters = 0;

         for (unsigned i = 0;
              i < total && clusters < AGX_TXF_BBOX_MAX_CLUSTERS; ++i) {
            nir_tex_instr *tex =
               *util_dynarray_element(&candidates, nir_tex_instr *, i);
            if (_mesa_set_search(removed, tex))
               continue;

            if (try_version_cluster(shader, tex, removed)) {
               func_progress = true;
               clusters++;
            }
         }

         _mesa_set_destroy(removed, NULL);
      }

      util_dynarray_fini(&candidates);
      progress |= nir_progress(func_progress, impl, nir_metadata_none);
   }

   return progress;
}
