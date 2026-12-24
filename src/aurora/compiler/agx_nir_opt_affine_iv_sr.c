/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_shader_profile.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/*
 * Strength-reduce floating-point additive loop induction variables whose
 * in-loop taps apply a uniform/loop-invariant affine transform:
 *
 *   iv = phi(init, iv + step)   (or ffma(dz, K, iv))
 *   tap_k = a * (iv + c_k + pre_add) + post_add   (or bias - (iv + c_k))
 *
 * Transforms the IV into u = a * (iv + pre_add) + post_add with step
 * du = a * dz (or z_b = bias - z with step -dz):
 *
 *  - Full IV replacement (zero extra loop phis) whenever either:
 *      (a) pure Z-bias negation (bias - z), where a == -1 is exact, or
 *      (b) no bounds test and no post-loop exit uses remain, or
 *      (c) the scale a is statically proven finite and strictly positive
 *          (e.g. a positive constant or select/product of positive constants),
 *          transforming |iv - c| < r into u_lo < u && u < u_hi (eliminating
 *          fadd + fabs) and recovering iv (and dz if dead in-loop) at exits.
 *  - Uniform-guarded full IV replacement for small inner loops (<= 160 instrs)
 *    when full replacement fails only because uniform scale/offset operands
 *    are not statically proven finite-positive: emit one preamble-hoistable
 *    uniform guard `scale in [1e-18, 1e18]` around the full-replaced loop with
 *    the untouched original loop as cold fallback (0 extra phis/steps, keeping
 *    register pressure neutral or lower while staying bit-exact on bad scales).
 *  - Pressure-gated derived IV fallback (keeping iv untouched) when full
 *    replacement / uniform versioning does not apply, strictly gated against
 *    crossing an occupancy cliff or pushing into register spilling.
 *  - Countdown integer loop counter rewrite (`i = 0; i += K; i < N` ->
 *    `rem = N; rem -= K; rem > K`) for power-of-two K <= 128, eliminating the
 *    loop-invariant bound register/uniform from inside the loop.
 *
 * Strictly requires nir_fp_fast_math (no exact, no_contract, no_reassoc,
 * preserve_signed_zero, preserve_inf, preserve_nan) on every transformed
 * FP arithmetic instruction.
 */

#define MAX_AFFINE_SCALES       4
#define MAX_DERIVED_IVS_PER_LOOP 4
#define MAX_VERSION_LOOP_INSTRS 160
#define INV_GEN_STACK_SSA       2048

/* Reusable function-level generation-stamped cache for loop-invariant
 * hoistability queries. Each epoch reserves two consecutive generations:
 *   cur_gen     -> cached false (also used as cycle-breaking pre-mark)
 *   cur_gen + 1 -> cached true
 * Advancing epochs bumps cur_gen += 2 in O(1), with rollover reset. */
struct inv_gen_cache {
   uint32_t stack_gen[INV_GEN_STACK_SSA];
   uint32_t *gen;
   uint32_t cap;
   uint32_t cur_gen;
};

struct iv_sr_scratch {
   struct inv_gen_cache inv_cache;
   struct util_dynarray phis;
   struct util_dynarray cands;
};

static bool
inv_gen_init(struct inv_gen_cache *c, uint32_t ssa_alloc)
{
   uint32_t cap = MAX2(ssa_alloc, 64u);
   c->cur_gen = 1u;
   if (cap <= INV_GEN_STACK_SSA) {
      c->gen = c->stack_gen;
      c->cap = cap;
      memset(c->gen, 0, cap * sizeof(*c->gen));
      return true;
   }
   c->gen = calloc(cap, sizeof(*c->gen));
   if (!c->gen) {
      c->cap = 0;
      return false;
   }
   c->cap = cap;
   return true;
}

static void
inv_gen_fini(struct inv_gen_cache *c)
{
   if (c->gen && c->gen != c->stack_gen)
      free(c->gen);
   c->gen = NULL;
   c->cap = 0;
}

static void
inv_gen_next_epoch(struct inv_gen_cache *c)
{
   if (c->cur_gen >= UINT32_MAX - 2u) {
      if (c->cap > 0)
         memset(c->gen, 0, c->cap * sizeof(*c->gen));
      c->cur_gen = 1u;
   } else {
      c->cur_gen += 2u;
   }
}

static bool
inv_gen_ensure(struct inv_gen_cache *c, uint32_t idx)
{
   if (idx < c->cap)
      return true;
   /* Guard against uninserted defs whose index is UINT_MAX. */
   if (idx >= (1u << 24))
      return false;
   uint32_t new_cap = MAX2(c->cap, 64u);
   while (new_cap <= idx) {
      if (new_cap > (1u << 23)) {
         new_cap = idx + 1u;
         break;
      }
      new_cap *= 2u;
   }
   if (c->gen == c->stack_gen && new_cap <= INV_GEN_STACK_SSA) {
      memset(c->gen + c->cap, 0, (new_cap - c->cap) * sizeof(*c->gen));
      c->cap = new_cap;
      return true;
   }
   uint32_t *new_gen;
   if (c->gen == c->stack_gen || !c->gen) {
      new_gen = calloc(new_cap, sizeof(*new_gen));
      if (!new_gen)
         return false;
      if (c->cap > 0 && c->gen)
         memcpy(new_gen, c->gen, c->cap * sizeof(*new_gen));
   } else {
      new_gen = realloc(c->gen, new_cap * sizeof(*new_gen));
      if (!new_gen)
         return false;
      memset(new_gen + c->cap, 0, (new_cap - c->cap) * sizeof(*new_gen));
   }
   c->gen = new_gen;
   c->cap = new_cap;
   return true;
}

static bool
cf_node_inside(const nir_cf_node *node, const nir_cf_node *ancestor)
{
   for (const nir_cf_node *n = node; n; n = n->parent) {
      if (n == ancestor)
         return true;
   }
   return false;
}

static bool
block_inside_loop(const nir_block *block, const nir_loop *loop)
{
   return cf_node_inside(block->cf_node.parent, &loop->cf_node);
}

static bool
block_has_phi(const nir_block *block)
{
   nir_foreach_phi(phi, (nir_block *)block) {
      (void)phi;
      return true;
   }
   return false;
}

static bool
scalar_float_equal(nir_scalar a, nir_scalar b)
{
   if (!a.def && !b.def)
      return true;
   if (!a.def || !b.def)
      return false;
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (nir_scalar_equal(a, b))
      return true;
   return nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
          a.def->bit_size == 32 && b.def->bit_size == 32 &&
          fui(nir_scalar_as_float(a)) == fui(nir_scalar_as_float(b));
}

static bool
header_has_terminate(nir_block *header)
{
   nir_foreach_instr(instr, header) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_terminate ||
             op == nir_intrinsic_terminate_if ||
             op == nir_intrinsic_demote ||
             op == nir_intrinsic_demote_if)
            return true;
      }
   }
   return false;
}

/* Check whether `def` is loop-invariant and safe to materialize in `pre`.
 * Instructions in the loop header execute unconditionally on entry from `pre`
 * (since `pre` is the sole non-backedge predecessor of `header` and `header`
 * has no terminate/demote), so pure ALU and readonly reorderable uniform/UBO
 * loads in `header` can be cloned into `pre` without speculation. */
static bool
def_is_loop_inv_hoistable(nir_def *def, nir_loop *loop, nir_block *pre,
                          nir_block *header, struct inv_gen_cache *cache,
                          unsigned depth)
{
   const uint32_t idx = def->index;
   const uint32_t g_false = cache->cur_gen;
   const uint32_t g_true = g_false + 1u;
   const bool cacheable = inv_gen_ensure(cache, idx);
   if (cacheable) {
      uint32_t st = cache->gen[idx];
      if (st == g_false)
         return false;
      if (st == g_true)
         return true;
   }

   if (depth == 0)
      return false;

   nir_instr *instr = nir_def_instr(def);
   if (!block_inside_loop(instr->block, loop)) {
      bool ok = nir_block_dominates(instr->block, pre);
      if (cacheable)
         cache->gen[idx] = ok ? g_true : g_false;
      return ok;
   }

   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef) {
      if (cacheable)
         cache->gen[idx] = g_true;
      return true;
   }

   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic ==
          nir_intrinsic_load_preamble) {
      if (cacheable)
         cache->gen[idx] = g_true;
      return true;
   }

   /* Break cycles conservatively before recursing. */
   if (cacheable)
      cache->gen[idx] = g_false;

   bool ok = false;
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      /* Pure, trap-free ALU in any block inside `loop` (including latch blocks
       * after early-break exits, such as `fmul(dz, 4.0)`) is safe to clone
       * into `pre` without speculation hazards. */
      switch (alu->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         ok = false;
         break;
      default:
         ok = true;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
            if (!def_is_loop_inv_hoistable(alu->src[i].src.ssa, loop, pre,
                                           header, cache, depth - 1)) {
               ok = false;
               break;
            }
         }
         break;
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
         ok = true;
         break;
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
         /* Memory loads require either unconditional execution in `header` or
          * explicit ACCESS_CAN_SPECULATE. */
         ok = (instr->block == header ||
               (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)) &&
              nir_intrinsic_can_reorder(intr) &&
              !(nir_intrinsic_access(intr) &
                (ACCESS_COHERENT | ACCESS_VOLATILE));
         break;
      default:
         ok = false;
         break;
      }
      if (ok) {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!def_is_loop_inv_hoistable(intr->src[i].ssa, loop, pre, header,
                                           cache, depth - 1)) {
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

   if (cacheable && idx < cache->cap)
      cache->gen[idx] = ok ? g_true : g_false;
   return ok;
}

static bool
scalar_is_loop_inv_f32(nir_scalar s, nir_loop *loop, nir_block *pre,
                       nir_block *header, struct inv_gen_cache *cache)
{
   return s.def && s.def->bit_size == 32 &&
          def_is_loop_inv_hoistable(s.def, loop, pre, header, cache, 16);
}

static bool
scalar_is_uniform_f32(nir_scalar s, nir_block *pre)
{
   s = nir_scalar_chase_movs(s);
   /* A uniform loop counter may reach the guard with different values
    * when lanes left an earlier loop on different iterations.
    */
   return s.def && s.def->bit_size == 32 &&
          !nir_def_is_divergent_at_use_block(s.def, pre);
}

static bool
scalar_is_finite_const_f32(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s) || s.def->bit_size != 32)
      return false;
   float v = nir_scalar_as_float(s);
   return isfinite(v) && fabsf(v) <= 1e18f;
}

static nir_def *
materialize_in_preheader(nir_builder *b, nir_def *def, nir_loop *loop,
                         struct hash_table *clone_map)
{
   nir_instr *orig = nir_def_instr(def);
   if (!block_inside_loop(orig->block, loop))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(clone_map, def);
   if (he)
      return he->data;

   if (orig->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(orig);
      unsigned ns = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < ns; ++i)
         materialize_in_preheader(b, alu->src[i].src.ssa, loop, clone_map);
   } else if (orig->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(orig);
      unsigned ns = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < ns; ++i)
         materialize_in_preheader(b, intr->src[i].ssa, loop, clone_map);
   }

   nir_instr *cloned = nir_instr_clone_deep(b->shader, orig, clone_map);
   nir_instr_insert(b->cursor, cloned);
   b->cursor = nir_after_instr(cloned);
   nir_def *cdef = nir_instr_def(cloned);
   _mesa_hash_table_insert(clone_map, def, cdef);
   return cdef;
}

static nir_def *
materialize_scalar_in_preheader(nir_builder *b, nir_scalar s, nir_loop *loop,
                                struct hash_table *clone_map)
{
   s = nir_scalar_chase_movs(s);
   nir_def *d = materialize_in_preheader(b, s.def, loop, clone_map);
   return nir_channel(b, d, s.comp);
}

/* Positive FP32 multiplication is monotone. Bound each intermediate in
 * evaluation order, including products composed from separate tap factors.
 */
struct scale_range {
   float lo, hi;
};

static bool
scale_product(struct scale_range a, struct scale_range b, struct scale_range *out)
{
   *out = (struct scale_range){a.lo * b.lo, a.hi * b.hi};
   return out->lo >= 1e-18f && out->hi <= 1e18f;
}

static bool
positive_scale_range(nir_scalar s, unsigned depth, struct scale_range *out)
{
   if (!depth || !s.def || s.def->bit_size != 32)
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float v = nir_scalar_as_float(s);
      *out = (struct scale_range){v, v};
      return v >= 1e-18f && v <= 1e18f;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_def_as_alu(s.def)->op;
   if (op != nir_op_bcsel && op != nir_op_fmul)
      return false;

   unsigned first = op == nir_op_bcsel ? 1 : 0;
   struct scale_range a, b;
   if (!positive_scale_range(nir_scalar_chase_alu_src(s, first), depth - 1, &a) ||
       !positive_scale_range(nir_scalar_chase_alu_src(s, first + 1), depth - 1, &b))
      return false;
   if (op == nir_op_fmul)
      return scale_product(a, b, out);

   *out = (struct scale_range){MIN2(a.lo, b.lo), MAX2(a.hi, b.hi)};
   return true;
}

static bool
scalar_is_nonpositive_or_nonfinite_const(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s) || s.def->bit_size != 32)
      return false;
   float v = nir_scalar_as_float(s);
   return !isfinite(v) || v <= 0.0f;
}

/* Lightweight reverse-walk DCE confined to pure instructions inside `loop`,
 * keeping cloned/transformed loops free of dead phis and dead tap chains. */
static void
loop_local_dce(nir_loop *loop)
{
   bool progress;
   do {
      progress = false;
      nir_foreach_block_in_cf_node_reverse(block, &loop->cf_node) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_alu &&
                instr->type != nir_instr_type_phi &&
                instr->type != nir_instr_type_load_const &&
                instr->type != nir_instr_type_undef)
               continue;
            nir_def *def = nir_instr_def(instr);
            if (!def || !nir_def_is_unused(def))
               continue;
            nir_instr_remove(instr);
            progress = true;
         }
      }
   } while (progress);
}

/* Estimate peak live divergent 16-bit register halves inside `loop`, matching
 * the AGX occupancy tiers so `do_derived` can never cross an occupancy cliff. */
struct pressure_walk_ctx {
   BITSET_WORD *live;
   const uint8_t *halves;
   unsigned ssa_alloc;
   unsigned live_halves;
};

static bool
pressure_gen_src(nir_src *src, void *data)
{
   struct pressure_walk_ctx *ctx = data;
   unsigned idx = src->ssa->index;
   if (idx < ctx->ssa_alloc && !BITSET_TEST(ctx->live, idx)) {
      BITSET_SET(ctx->live, idx);
      ctx->live_halves += ctx->halves[idx];
   }
   return true;
}

static unsigned
estimate_loop_peak_halves(nir_function_impl *impl, nir_loop *loop)
{
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_live_defs |
                                 nir_metadata_divergence);

   const unsigned ssa_alloc = impl->ssa_alloc;
   if (ssa_alloc == 0)
      return 0;

   void *mem_ctx = ralloc_context(NULL);
   uint8_t *halves = rzalloc_array(mem_ctx, uint8_t, ssa_alloc);
   BITSET_WORD *live = BITSET_RZALLOC(mem_ctx, ssa_alloc);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            continue;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_preamble)
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= ssa_alloc)
            continue;
         /* Uniform values hoist to @preamble except loop-varying phis. */
         bool counts =
            def->divergent ||
            (instr->type == nir_instr_type_phi && block_inside_loop(block, loop));
         if (!counts)
            continue;
         unsigned h = def->num_components * DIV_ROUND_UP(def->bit_size, 16);
         halves[def->index] = (uint8_t)MIN2(h, 255u);
      }
   }

   unsigned peak = 0;
   struct pressure_walk_ctx ctx = {
      .live = live,
      .halves = halves,
      .ssa_alloc = ssa_alloc,
   };

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      memset(live, 0, BITSET_WORDS(ssa_alloc) * sizeof(BITSET_WORD));
      ctx.live_halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, idx) {
         if (idx < ssa_alloc && !BITSET_TEST(live, idx)) {
            BITSET_SET(live, idx);
            ctx.live_halves += halves[idx];
         }
      }

      nir_if *following_if = nir_block_get_following_if(block);
      if (following_if)
         pressure_gen_src(&following_if->condition, &ctx);

      peak = MAX2(peak, ctx.live_halves);

      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         nir_foreach_src(instr, pressure_gen_src, &ctx);
         peak = MAX2(peak, ctx.live_halves);
         nir_def *def = nir_instr_def(instr);
         if (def && def->index < ssa_alloc && BITSET_TEST(live, def->index)) {
            BITSET_CLEAR(live, def->index);
            ctx.live_halves -= halves[def->index];
         }
      }
   }

   ralloc_free(mem_ctx);
   return peak;
}

static bool
derived_iv_fits_occupancy(unsigned loop_peak, unsigned derived_added_halves)
{
   /* Each derived IV keeps original iv/dz live and adds u_phi + du + u_next
    * (+6 halves peak). Never cross an occupancy cliff or enter spilling. */
   const unsigned reserve = 8;
   const unsigned align = 8;
   const unsigned added = derived_added_halves + 6;
   const unsigned base_demand = ALIGN_POT(loop_peak + reserve, align);
   const unsigned post_demand = ALIGN_POT(loop_peak + added + reserve, align);
   if (base_demand > 248 || post_demand > 248)
      return false;

   const unsigned occ_max =
      ROUND_DOWN_TO(agx_occupancy_for_register_count(base_demand).max_registers,
                    align);
   return post_demand <= occ_max;
}

/* Follow a false comparison through the common combined exit predicates.
 * Only a break from this loop on every path to the latch prevents a wrapped
 * remainder from becoming live on a later iteration.
 */
static bool
countdown_exits(nir_def *def, bool value, nir_loop *loop, nir_block *latch,
                unsigned depth)
{
   if (!depth)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         nir_if *nif = nir_src_use_if(use);
         if (nif->cf_node.parent != &loop->cf_node)
            continue;
         nir_block *exit = value ? nir_if_first_then_block(nif)
                                 : nir_if_first_else_block(nif);
         nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
         if (nir_block_dominates(before, latch) && nir_block_ends_in_break(exit))
            return true;
         continue;
      }

      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components == 1 &&
          (alu->op == nir_op_inot || alu->op == (value ? nir_op_ior : nir_op_iand)) &&
          countdown_exits(&alu->def, value ^ (alu->op == nir_op_inot), loop,
                          latch, depth - 1))
         return true;
   }
   return false;
}

/* Convert simple ascending power-of-two step loop counters:
 *   i = phi(pre: 0u, latch: i_next)
 *   i_next = i + K              (K = 2^p <= 128)
 *   cond = ult(i_next, N)       (N loop-invariant, non-inline)
 * into a countdown counter:
 *   rem = phi(pre: N, latch: rem_next)
 *   rem_next = rem - K
 *   cond = ult(K, rem)          (i.e. rem > K, comparing against inline #K!)
 *
 * Eliminates the uniform/invariant bound N from inside the loop (avoiding a
 * mov1 or uniform read per iteration) and breaks the serial iadd -> ult dep.
 * Exact for every uint32 N that terminates in the original loop (N <= 2^32-K). */
static bool
try_countdown_loop_counter(nir_builder *b, nir_phi_instr *phi, nir_loop *loop,
                           nir_block *pre, nir_block *header,
                           struct inv_gen_cache *inv_cache)
{
   if (phi->def.num_components != 1 || phi->def.bit_size != 32 ||
       !list_is_singular(&phi->def.uses))
      return false;

   nir_def *init_def = NULL;
   nir_def *latch_def = NULL;
   nir_block *latch_pred = NULL;
   unsigned n_srcs = 0;

   nir_foreach_phi_src(psrc, phi) {
      n_srcs++;
      if (psrc->pred == pre) {
         init_def = psrc->src.ssa;
      } else if (block_inside_loop(psrc->pred, loop)) {
         latch_def = psrc->src.ssa;
         latch_pred = psrc->pred;
      }
   }
   if (n_srcs != 2 || !init_def || !latch_def || !latch_pred)
      return false;

   nir_scalar init_s = nir_scalar_chase_movs(nir_get_scalar(init_def, 0));
   if (!nir_scalar_is_const(init_s) || nir_scalar_as_uint(init_s) != 0u)
      return false;

   nir_src *phi_use = list_first_entry(&phi->def.uses, nir_src, use_link);
   if (nir_src_is_if(phi_use))
      return false;
   nir_instr *inc_instr = nir_src_use_instr(phi_use);
   if (inc_instr != nir_def_instr(latch_def) ||
       inc_instr->type != nir_instr_type_alu ||
       !block_inside_loop(inc_instr->block, loop))
      return false;

   nir_alu_instr *inc_alu = nir_instr_as_alu(inc_instr);
   if (inc_alu->op != nir_op_iadd || inc_alu->def.num_components != 1 ||
       inc_alu->def.bit_size != 32)
      return false;

   nir_scalar a0 = nir_get_scalar(inc_alu->src[0].src.ssa, inc_alu->src[0].swizzle[0]);
   nir_scalar a1 = nir_get_scalar(inc_alu->src[1].src.ssa, inc_alu->src[1].swizzle[0]);
   nir_scalar step_s = {NULL, 0};
   if (a0.def == &phi->def && a0.comp == 0)
      step_s = nir_scalar_chase_movs(a1);
   else if (a1.def == &phi->def && a1.comp == 0)
      step_s = nir_scalar_chase_movs(a0);
   else
      return false;

   if (!nir_scalar_is_const(step_s))
      return false;
   uint32_t step = (uint32_t)nir_scalar_as_uint(step_s);
   if (!util_is_power_of_two_nonzero(step) || step > 128u)
      return false;

   /* `i_next` must have only two uses: `phi` backedge and one `ult(i_next, N)`. */
   nir_alu_instr *cmp_alu = NULL;
   unsigned other_uses = 0;
   nir_foreach_use_including_if(u, &inc_alu->def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      if (ui == &phi->instr)
         continue;
      other_uses++;
      if (other_uses > 1 || ui->type != nir_instr_type_alu ||
          !block_inside_loop(ui->block, loop))
         return false;
      cmp_alu = nir_instr_as_alu(ui);
   }
   if (other_uses != 1 || !cmp_alu || cmp_alu->op != nir_op_ult ||
       cmp_alu->def.num_components != 1)
      return false;

   if (cmp_alu->src[0].src.ssa != &inc_alu->def ||
       cmp_alu->src[0].swizzle[0] != 0)
      return false;

   nir_scalar bound_s = nir_scalar_chase_movs(
      nir_get_scalar(cmp_alu->src[1].src.ssa, cmp_alu->src[1].swizzle[0]));
   if (!bound_s.def || bound_s.def->bit_size != 32 ||
       !def_is_loop_inv_hoistable(bound_s.def, loop, pre, header, inv_cache, 16))
      return false;
   /* Already inline immediate on AGX3: countdown wouldn't eliminate a uniform/reg. */
   if (nir_scalar_is_const(bound_s) && nir_scalar_as_uint(bound_s) <= 255u)
      return false;

   if (!countdown_exits(&cmp_alu->def, false, loop, latch_pred, 8))
      return false;

   /* Above the last reachable multiple of K the ascending test never
    * fails, even when a different exit eventually terminates the loop.
    */
   bool may_wrap = false;
   if (step > 1 && !inc_alu->no_unsigned_wrap) {
      struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
      uint32_t upper = nir_unsigned_upper_bound(b->shader, ranges, bound_s);
      _mesa_hash_table_destroy(ranges, NULL);
      may_wrap = upper > UINT32_MAX - (step - 1);
   }

   struct hash_table *clone_map = _mesa_pointer_hash_table_create(NULL);
   b->cursor = nir_after_block_before_jump(pre);
   nir_def *bound_pre =
      materialize_scalar_in_preheader(b, bound_s, loop, clone_map);
   _mesa_hash_table_destroy(clone_map, NULL);

   if (may_wrap) {
      /* Compare against the first reachable stopping value, rounding a
       * zero bound up to K (one iteration). Overflow rounds to zero, so
       * map that case to 1. Subtracting K preserves the nonzero residue
       * modulo K forever, exactly like the original always-true test.
       * All extra work is loop invariant.
       */
      nir_def *one = nir_imm_int(b, 1);
      nir_def *n = nir_umax(b, bound_pre, one);
      nir_def *rounded = nir_iand_imm(b, nir_iadd_imm(b, n, step - 1), -step);
      bound_pre = nir_umax(b, rounded, one);
   }

   nir_phi_instr *rem_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&rem_phi->instr, &rem_phi->def, 1, 32);

   b->cursor = nir_before_instr(&inc_alu->instr);
   nir_def *rem_next = nir_isub(b, &rem_phi->def, nir_imm_int(b, step));

   nir_phi_instr_add_src(rem_phi, pre, bound_pre);
   nir_phi_instr_add_src(rem_phi, latch_pred, rem_next);
   nir_instr_insert(nir_before_block(header), &rem_phi->instr);

   b->cursor = nir_before_instr(&cmp_alu->instr);
   nir_def *new_cmp = may_wrap ? nir_ine_imm(b, &rem_phi->def, step)
                               : nir_ult(b, nir_imm_int(b, step), &rem_phi->def);
   nir_def_rewrite_uses(&cmp_alu->def, new_cmp);

   nir_instr_remove(&cmp_alu->instr);
   nir_instr_remove(&phi->instr);
   nir_instr_remove(&inc_alu->instr);
   nir_progress(true, header->impl, nir_metadata_control_flow);
   return true;
}

enum tap_offset_kind {
   TAP_OFFSET_ZERO = 0,    /* iv */
   TAP_OFFSET_ONE,         /* iv + dz */
   TAP_OFFSET_SCALED,      /* iv + c * dz */
   TAP_OFFSET_GENERAL,     /* iv + off */
};

struct affine_sig {
   nir_scalar pre_add;
   nir_scalar scales[MAX_AFFINE_SCALES];
   unsigned n_scales;
   nir_scalar post_add;
   bool negated; /* true for bias - t_k (exact scale -1) */
};

struct iv_tap {
   enum tap_offset_kind offset_kind;
   nir_scalar offset_val; /* c for SCALED, off for GENERAL */
   nir_def *tap_def;      /* final affine result def to replace */
   unsigned ops;          /* number of affine ops eliminated on this tap */
   struct affine_sig sig;
};

struct iv_bounds_test {
   bool on_latch;       /* true if on iv_next, false if on iv */
   nir_alu_instr *fadd; /* fadd(val, neg_c) */
   nir_alu_instr *fabs; /* fabs(fadd) */
   nir_alu_instr *flt;  /* flt(fabs, radius) */
   nir_scalar neg_c;
   nir_scalar radius;
};

struct iv_candidate {
   nir_phi_instr *phi;
   nir_def *init_def;
   nir_block *latch_pred;
   nir_alu_instr *latch_alu;
   nir_scalar dz;
   nir_scalar latch_mult;
   bool latch_has_mult;

   struct iv_tap taps[16];
   unsigned n_taps;
   struct iv_bounds_test bounds[4];
   unsigned n_bounds;

   struct affine_sig common_sig;
   bool is_z_bias;
   bool scale_proven_pos;
   bool scale_uniform_guardable;
   bool has_unhandled_in_loop_use;
   bool has_post_loop_use;
   bool has_unhandled_latch_use;
   unsigned total_tap_ops;
};

static bool
sig_scales_equal(const struct affine_sig *a, const struct affine_sig *b)
{
   if (a->n_scales != b->n_scales)
      return false;
   bool used[MAX_AFFINE_SCALES] = {false};
   for (unsigned i = 0; i < a->n_scales; ++i) {
      bool found = false;
      for (unsigned j = 0; j < b->n_scales; ++j) {
         if (!used[j] && scalar_float_equal(a->scales[i], b->scales[j])) {
            used[j] = true;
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
sig_equal(const struct affine_sig *a, const struct affine_sig *b)
{
   return a->negated == b->negated &&
          scalar_float_equal(a->pre_add, b->pre_add) &&
          scalar_float_equal(a->post_add, b->post_add) &&
          sig_scales_equal(a, b);
}

/* Match flt(fabs(fadd(val, neg_c)), radius) where fadd/fabs are fast-math and
 * flt is not exact/preserve_signed_zero. */
static bool
match_bounds_test(nir_alu_instr *add, nir_def *val, nir_loop *loop,
                  nir_block *pre, nir_block *header,
                  struct inv_gen_cache *cache, struct iv_bounds_test *out)
{
   if (add->op != nir_op_fadd || add->fp_math_ctrl != nir_fp_fast_math ||
       add->def.num_components != 1 || add->def.bit_size != 32 ||
       !list_is_singular(&add->def.uses))
      return false;

   nir_scalar s0 = nir_get_scalar(add->src[0].src.ssa, add->src[0].swizzle[0]);
   nir_scalar s1 = nir_get_scalar(add->src[1].src.ssa, add->src[1].swizzle[0]);
   nir_scalar neg_c = {NULL, 0};
   if (s0.def == val && s0.comp == 0)
      neg_c = nir_scalar_chase_movs(s1);
   else if (s1.def == val && s1.comp == 0)
      neg_c = nir_scalar_chase_movs(s0);
   else
      return false;

   if (!scalar_is_loop_inv_f32(neg_c, loop, pre, header, cache))
      return false;

   nir_src *abs_use = list_first_entry(&add->def.uses, nir_src, use_link);
   if (nir_src_is_if(abs_use) ||
       nir_src_use_instr(abs_use)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *abs_alu = nir_instr_as_alu(nir_src_use_instr(abs_use));
   if (abs_alu->op != nir_op_fabs || abs_alu->fp_math_ctrl != nir_fp_fast_math ||
       abs_alu->def.num_components != 1 || abs_alu->def.bit_size != 32 ||
       !list_is_singular(&abs_alu->def.uses))
      return false;

   nir_src *lt_use = list_first_entry(&abs_alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(lt_use) ||
       nir_src_use_instr(lt_use)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *lt_alu = nir_instr_as_alu(nir_src_use_instr(lt_use));
   if (lt_alu->op != nir_op_flt || lt_alu->def.num_components != 1 ||
       (lt_alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_signed_zero)))
      return false;

   /* Must be flt(fabs_val, radius) (not flt(radius, fabs_val)). */
   if (lt_alu->src[0].src.ssa != &abs_alu->def || lt_alu->src[0].swizzle[0] != 0)
      return false;

   nir_scalar radius = nir_scalar_chase_movs(
      nir_get_scalar(lt_alu->src[1].src.ssa, lt_alu->src[1].swizzle[0]));
   if (!scalar_is_loop_inv_f32(radius, loop, pre, header, cache))
      return false;
   if (nir_scalar_is_const(radius)) {
      float rv = nir_scalar_as_float(radius);
      if (!isfinite(rv) || rv <= 0.0f)
         return false;
   }

   out->fadd = add;
   out->fabs = abs_alu;
   out->flt = lt_alu;
   out->neg_c = neg_c;
   out->radius = radius;
   return true;
}

/* Walk outward from `start_alu` (which consumes `base_def`) through single-use
 * fast-math scalar f32 affine ALU instructions inside `loop`. */
static bool
walk_affine_chain(nir_alu_instr *start_alu, nir_def *base_def, nir_loop *loop,
                  nir_block *pre, nir_block *header,
                  struct inv_gen_cache *cache, struct iv_tap *tap)
{
   struct affine_sig sig = {0};
   nir_def *cur = base_def;
   nir_alu_instr *alu = start_alu;
   nir_def *last_def = NULL;
   unsigned ops = 0;

   while (alu) {
      if (!block_inside_loop(alu->instr.block, loop) ||
          alu->fp_math_ctrl != nir_fp_fast_math ||
          alu->def.num_components != 1 || alu->def.bit_size != 32)
         break;

      bool matched = false;
      if (alu->op == nir_op_fneg) {
         if (alu->src[0].src.ssa == cur && alu->src[0].swizzle[0] == 0 &&
             sig.n_scales == 0 && !sig.pre_add.def && !sig.post_add.def &&
             !sig.negated) {
            sig.negated = true;
            matched = true;
         }
      } else if (alu->op == nir_op_fadd) {
         nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         nir_scalar inv = {NULL, 0};
         if (s0.def == cur && s0.comp == 0)
            inv = nir_scalar_chase_movs(s1);
         else if (s1.def == cur && s1.comp == 0)
            inv = nir_scalar_chase_movs(s0);

         if (inv.def && scalar_is_loop_inv_f32(inv, loop, pre, header, cache)) {
            if (sig.n_scales == 0 && !sig.negated && !sig.pre_add.def) {
               sig.pre_add = inv;
               matched = true;
            } else if (!sig.post_add.def) {
               sig.post_add = inv;
               matched = true;
            }
         }
      } else if (alu->op == nir_op_fmul) {
         nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         nir_scalar inv = {NULL, 0};
         if (s0.def == cur && s0.comp == 0)
            inv = nir_scalar_chase_movs(s1);
         else if (s1.def == cur && s1.comp == 0)
            inv = nir_scalar_chase_movs(s0);

         if (inv.def && scalar_is_loop_inv_f32(inv, loop, pre, header, cache) &&
             !sig.post_add.def && !sig.negated &&
             sig.n_scales < MAX_AFFINE_SCALES) {
            sig.scales[sig.n_scales++] = inv;
            matched = true;
         }
      } else if (alu->op == nir_op_ffma) {
         nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         nir_scalar s2 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));
         nir_scalar inv_a = {NULL, 0};
         if (s0.def == cur && s0.comp == 0)
            inv_a = nir_scalar_chase_movs(s1);
         else if (s1.def == cur && s1.comp == 0)
            inv_a = nir_scalar_chase_movs(s0);

         if (inv_a.def &&
             scalar_is_loop_inv_f32(inv_a, loop, pre, header, cache) &&
             scalar_is_loop_inv_f32(s2, loop, pre, header, cache) &&
             !sig.post_add.def && !sig.negated &&
             sig.n_scales < MAX_AFFINE_SCALES) {
            sig.scales[sig.n_scales++] = inv_a;
            sig.post_add = s2;
            matched = true;
         }
      }

      if (!matched)
         break;

      ops++;
      cur = &alu->def;
      last_def = cur;

      /* Continue walking only if `cur` has a single ALU use inside `loop`. */
      if (!list_is_singular(&cur->uses))
         break;
      nir_src *u = list_first_entry(&cur->uses, nir_src, use_link);
      if (nir_src_is_if(u) || nir_src_use_instr(u)->type != nir_instr_type_alu)
         break;
      alu = nir_instr_as_alu(nir_src_use_instr(u));
   }

   /* Require either a Z-bias (negated + post_add) or at least one scale. */
   bool is_z_bias = sig.negated && sig.n_scales == 0 && sig.post_add.def != NULL;
   bool is_scaled = !sig.negated && sig.n_scales > 0;
   if (!last_def || (!is_z_bias && !is_scaled))
      return false;

   tap->tap_def = last_def;
   tap->ops = ops;
   tap->sig = sig;
   return true;
}

static bool
match_iv_latch(nir_phi_instr *phi, nir_loop *loop, nir_block *pre,
               nir_block *header, struct inv_gen_cache *cache,
               nir_def **init_out, nir_block **latch_pred_out,
               nir_alu_instr **latch_alu_out, nir_scalar *dz_out,
               bool *has_mult_out, nir_scalar *mult_out)
{
   if (phi->def.num_components != 1 || phi->def.bit_size != 32)
      return false;

   nir_def *init_def = NULL;
   nir_def *latch_def = NULL;
   nir_block *latch_pred = NULL;
   unsigned n_srcs = 0;

   nir_foreach_phi_src(psrc, phi) {
      n_srcs++;
      if (psrc->pred == pre) {
         init_def = psrc->src.ssa;
      } else if (block_inside_loop(psrc->pred, loop)) {
         latch_def = psrc->src.ssa;
         latch_pred = psrc->pred;
      }
   }

   if (n_srcs != 2 || !init_def || !latch_def || !latch_pred)
      return false;

   nir_instr *li = nir_def_instr(latch_def);
   if (li->type != nir_instr_type_alu || !block_inside_loop(li->block, loop))
      return false;
   nir_alu_instr *lalu = nir_instr_as_alu(li);
   if (lalu->fp_math_ctrl != nir_fp_fast_math ||
       lalu->def.num_components != 1 || lalu->def.bit_size != 32)
      return false;

   nir_scalar dz = {NULL, 0};
   nir_scalar mult = {NULL, 0};
   bool has_mult = false;

   if (lalu->op == nir_op_fadd) {
      nir_scalar s0 = nir_get_scalar(lalu->src[0].src.ssa, lalu->src[0].swizzle[0]);
      nir_scalar s1 = nir_get_scalar(lalu->src[1].src.ssa, lalu->src[1].swizzle[0]);
      if (s0.def == &phi->def && s0.comp == 0)
         dz = nir_scalar_chase_movs(s1);
      else if (s1.def == &phi->def && s1.comp == 0)
         dz = nir_scalar_chase_movs(s0);
      else
         return false;
      if (!scalar_is_loop_inv_f32(dz, loop, pre, header, cache))
         return false;

      /* Before late FMA fusion, a multi-tap latch update `iv + 4.0 * dz` is
       * still unfused `fadd(iv, fmul(dz, 4.0))`. Decompose the loop-invariant
       * `fmul(dz, const)` so taps `iv + dz`, `iv + 2*dz`, `iv + 3*dz` match
       * one base step `dz` and share a single derived step `du`. */
      if (nir_scalar_is_alu(dz)) {
         nir_alu_instr *step_alu = nir_def_as_alu(dz.def);
         if (step_alu->op == nir_op_fmul &&
             step_alu->fp_math_ctrl == nir_fp_fast_math) {
            nir_scalar m0 =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(dz, 0));
            nir_scalar m1 =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(dz, 1));
            if (nir_scalar_is_const(m1) && !nir_scalar_is_const(m0) &&
                scalar_is_loop_inv_f32(m0, loop, pre, header, cache)) {
               float mv = nir_scalar_as_float(m1);
               if (isfinite(mv) && mv != 0.0f) {
                  dz = m0;
                  mult = m1;
                  has_mult = true;
               }
            } else if (nir_scalar_is_const(m0) && !nir_scalar_is_const(m1) &&
                       scalar_is_loop_inv_f32(m1, loop, pre, header, cache)) {
               float mv = nir_scalar_as_float(m0);
               if (isfinite(mv) && mv != 0.0f) {
                  dz = m1;
                  mult = m0;
                  has_mult = true;
               }
            }
         }
      }
   } else if (lalu->op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(lalu->src[0].src.ssa, lalu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(lalu->src[1].src.ssa, lalu->src[1].swizzle[0]));
      nir_scalar s2 = nir_get_scalar(lalu->src[2].src.ssa, lalu->src[2].swizzle[0]);
      if (s2.def != &phi->def || s2.comp != 0)
         return false;
      if (!scalar_is_loop_inv_f32(s0, loop, pre, header, cache) ||
          !scalar_is_loop_inv_f32(s1, loop, pre, header, cache))
         return false;
      /* Prefer the non-constant operand as `dz` and constant as `mult`. */
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         dz = s0;
         mult = s1;
      } else {
         dz = s1;
         mult = s0;
      }
      has_mult = true;
   } else {
      return false;
   }

   *init_out = init_def;
   *latch_pred_out = latch_pred;
   *latch_alu_out = lalu;
   *dz_out = dz;
   *has_mult_out = has_mult;
   *mult_out = mult;
   return true;
}

/* Inverting a rounded affine transform can lose bits. Only relaxed
 * floating-point arithmetic can consume a reconstructed exit value.
 */
static bool
can_use_recovered_iv(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->fp_math_ctrl == nir_fp_fast_math &&
          (alu->op == nir_op_fadd || alu->op == nir_op_fmul ||
           alu->op == nir_op_ffma);
}

static bool
can_use_recovered_exit(nir_instr *instr)
{
   /* Versioning inserts a join phi in front of the original consumers. */
   if (instr->type != nir_instr_type_phi)
      return can_use_recovered_iv(instr);
   nir_foreach_use_including_if(use, &nir_instr_as_phi(instr)->def) {
      if (nir_src_is_if(use) || !can_use_recovered_iv(nir_src_use_instr(use)))
         return false;
   }
   return true;
}

static bool
analyze_iv_candidate(nir_phi_instr *phi, nir_loop *loop, nir_block *pre,
                     nir_block *header, struct inv_gen_cache *inv_cache,
                     struct iv_candidate *c)
{
   memset(c, 0, sizeof(*c));
   c->phi = phi;

   if (!match_iv_latch(phi, loop, pre, header, inv_cache, &c->init_def,
                       &c->latch_pred, &c->latch_alu, &c->dz,
                       &c->latch_has_mult, &c->latch_mult))
      return false;

   /* Classify every use of `iv` (`&phi->def`). */
   nir_foreach_use_including_if(u, &phi->def) {
      if (nir_src_is_if(u)) {
         c->has_unhandled_in_loop_use = true;
         continue;
      }
      nir_instr *ui = nir_src_use_instr(u);
      if (ui == &c->latch_alu->instr)
         continue;

      if (!block_inside_loop(ui->block, loop)) {
         if (!can_use_recovered_exit(ui))
            c->has_unhandled_in_loop_use = true;
         c->has_post_loop_use = true;
         continue;
      }

      if (ui->type != nir_instr_type_alu) {
         c->has_unhandled_in_loop_use = true;
         continue;
      }

      nir_alu_instr *ualu = nir_instr_as_alu(ui);

      /* Check bounds test on iv itself. */
      if (c->n_bounds < ARRAY_SIZE(c->bounds) &&
          match_bounds_test(ualu, &phi->def, loop, pre, header, inv_cache,
                            &c->bounds[c->n_bounds])) {
         c->bounds[c->n_bounds].on_latch = false;
         c->n_bounds++;
         continue;
      }

      if (c->n_taps >= ARRAY_SIZE(c->taps)) {
         c->has_unhandled_in_loop_use = true;
         continue;
      }

      /* Check tap offset t_k = fadd(iv, dz) or ffma(dz, c_k, iv). */
      bool matched_tap = false;
      if (ualu->fp_math_ctrl == nir_fp_fast_math &&
          ualu->def.num_components == 1 && ualu->def.bit_size == 32 &&
          list_is_singular(&ualu->def.uses)) {
         nir_src *next_u = list_first_entry(&ualu->def.uses, nir_src, use_link);
         if (!nir_src_is_if(next_u) &&
             nir_src_use_instr(next_u)->type == nir_instr_type_alu) {
            nir_alu_instr *next_alu = nir_instr_as_alu(nir_src_use_instr(next_u));

            if (ualu->op == nir_op_fadd) {
               nir_scalar a0 = nir_get_scalar(ualu->src[0].src.ssa, ualu->src[0].swizzle[0]);
               nir_scalar a1 = nir_get_scalar(ualu->src[1].src.ssa, ualu->src[1].swizzle[0]);
               nir_scalar off = {NULL, 0};
               if (a0.def == &phi->def && a0.comp == 0)
                  off = nir_scalar_chase_movs(a1);
               else if (a1.def == &phi->def && a1.comp == 0)
                  off = nir_scalar_chase_movs(a0);

               if (off.def && scalar_float_equal(off, c->dz)) {
                  struct iv_tap cand = {.offset_kind = TAP_OFFSET_ONE};
                  if (walk_affine_chain(next_alu, &ualu->def, loop, pre, header,
                                        inv_cache, &cand)) {
                     c->taps[c->n_taps++] = cand;
                     matched_tap = true;
                  }
               } else if (off.def && nir_scalar_is_alu(off)) {
                  /* Match unfused `fadd(iv, fmul(dz, c_k))` before late FMA
                   * fusion (e.g. `x + 2.0 * dx`, `x + 3.0 * dx`). */
                  nir_alu_instr *off_alu = nir_def_as_alu(off.def);
                  if (off_alu->op == nir_op_fmul &&
                      off_alu->fp_math_ctrl == nir_fp_fast_math) {
                     nir_scalar m0 = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(off, 0));
                     nir_scalar m1 = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(off, 1));
                     nir_scalar coeff = {NULL, 0};
                     if (scalar_float_equal(m0, c->dz) &&
                         scalar_is_loop_inv_f32(m1, loop, pre, header, inv_cache))
                        coeff = m1;
                     else if (scalar_float_equal(m1, c->dz) &&
                              scalar_is_loop_inv_f32(m0, loop, pre, header, inv_cache))
                        coeff = m0;
                     if (coeff.def) {
                        struct iv_tap cand = {
                           .offset_kind = TAP_OFFSET_SCALED,
                           .offset_val = coeff,
                        };
                        if (walk_affine_chain(next_alu, &ualu->def, loop, pre,
                                              header, inv_cache, &cand)) {
                           c->taps[c->n_taps++] = cand;
                           matched_tap = true;
                        }
                     }
                  }
               }
            } else if (ualu->op == nir_op_ffma) {
               nir_scalar a0 = nir_scalar_chase_movs(
                  nir_get_scalar(ualu->src[0].src.ssa, ualu->src[0].swizzle[0]));
               nir_scalar a1 = nir_scalar_chase_movs(
                  nir_get_scalar(ualu->src[1].src.ssa, ualu->src[1].swizzle[0]));
               nir_scalar a2 = nir_get_scalar(ualu->src[2].src.ssa, ualu->src[2].swizzle[0]);
               nir_scalar coeff = {NULL, 0};
               if (a2.def == &phi->def && a2.comp == 0) {
                  if (scalar_float_equal(a0, c->dz) &&
                      scalar_is_loop_inv_f32(a1, loop, pre, header, inv_cache))
                     coeff = a1;
                  else if (scalar_float_equal(a1, c->dz) &&
                           scalar_is_loop_inv_f32(a0, loop, pre, header, inv_cache))
                     coeff = a0;
               }
               if (coeff.def) {
                  struct iv_tap cand = {
                     .offset_kind = TAP_OFFSET_SCALED,
                     .offset_val = coeff,
                  };
                  if (walk_affine_chain(next_alu, &ualu->def, loop, pre, header,
                                        inv_cache, &cand)) {
                     c->taps[c->n_taps++] = cand;
                     matched_tap = true;
                  }
               }
            }
         }
      }

      if (!matched_tap) {
         struct iv_tap cand = {.offset_kind = TAP_OFFSET_ZERO};
         if (walk_affine_chain(ualu, &phi->def, loop, pre, header, inv_cache,
                               &cand)) {
            c->taps[c->n_taps++] = cand;
            matched_tap = true;
         }
      }

      if (!matched_tap)
         c->has_unhandled_in_loop_use = true;
   }

   if (c->n_taps == 0)
      return false;

   /* If taps share the same (negated, scales, post_add) but have distinct
    * pre_adds (e.g. a * (iv + c_k) + b), convert each tap's pre_add into a
    * TAP_OFFSET_GENERAL offset so all taps share one common signature with
    * pre_add = NULL. */
   c->common_sig = c->taps[0].sig;
   bool all_match_exact = true;
   for (unsigned i = 1; i < c->n_taps; ++i) {
      if (!sig_equal(&c->taps[i].sig, &c->common_sig)) {
         all_match_exact = false;
         break;
      }
   }

   if (!all_match_exact) {
      bool match_ignoring_pre_add = true;
      for (unsigned i = 0; i < c->n_taps; ++i) {
         if (c->taps[i].offset_kind != TAP_OFFSET_ZERO ||
             c->taps[i].sig.negated != c->common_sig.negated ||
             !scalar_float_equal(c->taps[i].sig.post_add, c->common_sig.post_add) ||
             !sig_scales_equal(&c->taps[i].sig, &c->common_sig)) {
            match_ignoring_pre_add = false;
            break;
         }
      }
      if (!match_ignoring_pre_add)
         return false;

      c->common_sig.pre_add = (nir_scalar){NULL, 0};
      for (unsigned i = 0; i < c->n_taps; ++i) {
         if (c->taps[i].sig.pre_add.def) {
            c->taps[i].offset_kind = TAP_OFFSET_GENERAL;
            c->taps[i].offset_val = c->taps[i].sig.pre_add;
            c->taps[i].sig.pre_add = (nir_scalar){NULL, 0};
            /* Moving the add to u + (a * c_k) keeps 1 fadd per nonzero tap. */
            if (c->taps[i].ops > 1)
               c->taps[i].ops--;
         }
      }
   }

   /* Classify every use of `iv_next` (`&c->latch_alu->def`). */
   nir_foreach_use_including_if(u, &c->latch_alu->def) {
      if (nir_src_is_if(u)) {
         c->has_unhandled_latch_use = true;
         continue;
      }
      nir_instr *ui = nir_src_use_instr(u);
      if (ui == &phi->instr)
         continue;
      if (block_inside_loop(ui->block, loop) && ui->type == nir_instr_type_alu &&
          c->n_bounds < ARRAY_SIZE(c->bounds) &&
          match_bounds_test(nir_instr_as_alu(ui), &c->latch_alu->def, loop, pre,
                            header, inv_cache, &c->bounds[c->n_bounds])) {
         c->bounds[c->n_bounds].on_latch = true;
         c->n_bounds++;
         continue;
      }
      c->has_unhandled_latch_use = true;
   }

   c->is_z_bias = c->common_sig.negated && c->common_sig.n_scales == 0 &&
                  c->common_sig.post_add.def != NULL;

   /* A previous loop may have replaced an exit used by this scale.
    * Even a formerly uniform consumer can now depend on a per-lane
    * reconstruction. Refresh only when another candidate needs it.
    */
   nir_metadata_require(header->impl, nir_metadata_divergence);

   /* Validate scale factors: never transform zero, negative, or non-finite
    * constant scales. */
   c->scale_proven_pos = !c->is_z_bias && c->common_sig.n_scales > 0;
   bool all_scales_uniform = !c->is_z_bias && c->common_sig.n_scales > 0;
   if (!c->is_z_bias) {
      struct scale_range product = {1, 1};
      for (unsigned i = 0; i < c->common_sig.n_scales; ++i) {
         if (scalar_is_nonpositive_or_nonfinite_const(c->common_sig.scales[i]))
            return false;
         struct scale_range factor;
         if (c->scale_proven_pos &&
             (!positive_scale_range(c->common_sig.scales[i], 8, &factor) ||
              !scale_product(product, factor, &product)))
            c->scale_proven_pos = false;
         if (!scalar_is_uniform_f32(c->common_sig.scales[i], pre))
            all_scales_uniform = false;
      }
   }

   for (unsigned i = 0; i < c->n_taps; ++i)
      c->total_tap_ops += c->taps[i].ops;

   /* Uniform-guarded full replacement is eligible whenever full replacement is
    * blocked solely by unproven runtime-uniform scales (and any non-constant
    * pre_add/post_add is also uniform so it can be finite-guarded in @preamble). */
   bool adds_guardable =
      (!c->common_sig.pre_add.def ||
       scalar_is_finite_const_f32(c->common_sig.pre_add) ||
       scalar_is_uniform_f32(c->common_sig.pre_add, pre)) &&
      (!c->common_sig.post_add.def ||
       scalar_is_finite_const_f32(c->common_sig.post_add) ||
       scalar_is_uniform_f32(c->common_sig.post_add, pre));
   c->scale_uniform_guardable =
      !c->is_z_bias && !c->scale_proven_pos && all_scales_uniform &&
      adds_guardable && !c->has_unhandled_in_loop_use &&
      !c->has_unhandled_latch_use && (c->n_bounds > 0 || c->has_post_loop_use) &&
      (c->total_tap_ops >= 2 || (c->total_tap_ops >= 1 && !c->has_post_loop_use));

   return true;
}

static bool
candidate_can_full_replace_uncond(const struct iv_candidate *c)
{
   if (c->has_unhandled_in_loop_use || c->has_unhandled_latch_use)
      return false;
   if (!(c->is_z_bias || c->scale_proven_pos ||
         (c->n_bounds == 0 && !c->has_post_loop_use)))
      return false;
   return c->is_z_bias || c->total_tap_ops >= 2 ||
          (c->total_tap_ops >= 1 && !c->has_post_loop_use);
}

/* Check whether a divergent step `dz` (used to form `du = dz * scale`) can be
 * recovered at `succ` after `loop` exits so `dz` dies completely before `loop`. */
static bool
can_recover_step_after_loop(nir_def *dz_def, nir_loop *loop, nir_block *pre,
                            nir_block *succ, nir_if *version_if,
                            nir_block *after_if, bool is_z_bias)
{
   if (!dz_def || !dz_def->divergent || dz_def->num_components != 1 ||
       dz_def->bit_size != 32)
      return false;
   nir_block *def_blk = nir_def_instr(dz_def)->block;
   if (block_inside_loop(def_blk, loop))
      return false;
   if (version_if && cf_node_inside(&def_blk->cf_node, &version_if->cf_node))
      return false;

   nir_block *before_blk =
      version_if ? nir_cf_node_as_block(nir_cf_node_prev(&version_if->cf_node))
                 : pre;
   nir_block *exit_dom = version_if ? after_if : succ;
   if (!before_blk || !exit_dom)
      return false;

   bool has_post_use = false;
   nir_foreach_use_including_if(u, dz_def) {
      nir_block *ub = nir_src_is_if(u)
                         ? nir_cf_node_as_block(
                              nir_cf_node_prev(&nir_src_use_if(u)->cf_node))
                         : nir_src_use_instr(u)->block;

      if (block_inside_loop(ub, loop))
         return false;

      if (version_if && cf_node_inside(&ub->cf_node, &version_if->cf_node))
         continue;

      /* A phi uses the step on its incoming edge. */
      bool phi = !nir_src_is_if(u) &&
                 nir_src_use_instr(u)->type == nir_instr_type_phi;
      if (phi)
         ub = container_of(u, nir_phi_src, src)->pred;

      if (!nir_block_dominates(exit_dom, ub)) {
         if (nir_block_dominates(ub, before_blk) && (!phi || ub != before_blk))
            continue;
         return false;
      }

      /* Undoing a sign flip is exact. Undoing a scale can lose bits even
       * when it is positive and finite. If any use needs the original step,
       * keep it live and avoid reconstructing it for the remaining uses.
       */
      if (!is_z_bias &&
          (nir_src_is_if(u) || !can_use_recovered_exit(nir_src_use_instr(u))))
         return false;

      has_post_use = true;
   }

   return has_post_use;
}

static void
apply_iv_transform(nir_builder *b, const struct iv_candidate *c, nir_loop *loop,
                   nir_block *pre, nir_block *header, nir_block *succ,
                   bool do_full_replace, nir_if *version_if,
                   nir_block *after_if)
{
   struct hash_table *clone_map = _mesa_pointer_hash_table_create(NULL);
   uint32_t saved_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_fast_math;
   b->cursor = nir_after_block_before_jump(pre);

   nir_def *scale_def = NULL;
   if (!c->is_z_bias) {
      scale_def = materialize_scalar_in_preheader(b, c->common_sig.scales[0],
                                                  loop, clone_map);
      for (unsigned i = 1; i < c->common_sig.n_scales; ++i) {
         nir_def *si = materialize_scalar_in_preheader(
            b, c->common_sig.scales[i], loop, clone_map);
         scale_def = nir_fmul(b, scale_def, si);
      }
   }

   nir_def *pre_add_def = c->common_sig.pre_add.def
                             ? materialize_scalar_in_preheader(
                                  b, c->common_sig.pre_add, loop, clone_map)
                             : NULL;
   nir_def *post_add_def = c->common_sig.post_add.def
                              ? materialize_scalar_in_preheader(
                                   b, c->common_sig.post_add, loop, clone_map)
                              : NULL;
   nir_def *dz_def = materialize_scalar_in_preheader(b, c->dz, loop, clone_map);
   nir_def *latch_mult_def = c->latch_has_mult
                                ? materialize_scalar_in_preheader(
                                     b, c->latch_mult, loop, clone_map)
                                : NULL;

   /* u_init = bias - init  (for Z-bias)
    *        = scale * (init + pre_add) + post_add  (for general affine) */
   nir_def *u_init;
   nir_def *du_def;
   if (c->is_z_bias) {
      u_init = nir_fadd(b, post_add_def, nir_fneg(b, c->init_def));
      du_def = nir_fneg(b, dz_def);
   } else {
      nir_def *base_init =
         pre_add_def ? nir_fadd(b, c->init_def, pre_add_def) : c->init_def;
      u_init = post_add_def ? nir_ffma(b, base_init, scale_def, post_add_def)
                            : nir_fmul(b, base_init, scale_def);
      du_def = nir_fmul(b, dz_def, scale_def);
   }

   /* Precompute scaled offsets for any TAP_OFFSET_GENERAL / TAP_OFFSET_SCALED
    * taps in the preheader so they don't add loop-invariant work inside the
    * loop. */
   nir_def *tap_extra_defs[16] = {NULL};
   for (unsigned i = 0; i < c->n_taps; ++i) {
      if (c->taps[i].offset_kind == TAP_OFFSET_SCALED) {
         tap_extra_defs[i] = materialize_scalar_in_preheader(
            b, c->taps[i].offset_val, loop, clone_map);
      } else if (c->taps[i].offset_kind == TAP_OFFSET_GENERAL) {
         nir_def *off = materialize_scalar_in_preheader(
            b, c->taps[i].offset_val, loop, clone_map);
         tap_extra_defs[i] =
            c->is_z_bias ? nir_fneg(b, off) : nir_fmul(b, off, scale_def);
      }
   }

   /* Create new loop phi u = phi(pre: u_init, latch_pred: u_next).
    * Add both phi sources BEFORE nir_instr_insert so NIR registers their
    * use_links on u_init and u_next. */
   nir_phi_instr *u_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&u_phi->instr, &u_phi->def, 1, 32);

   /* Emit latch update u_next right before the original latch ALU. */
   b->cursor = nir_before_instr(&c->latch_alu->instr);
   nir_def *u_next = c->latch_has_mult
                        ? nir_ffma(b, du_def, latch_mult_def, &u_phi->def)
                        : nir_fadd(b, &u_phi->def, du_def);
   nir_phi_instr_add_src(u_phi, pre, u_init);
   nir_phi_instr_add_src(u_phi, c->latch_pred, u_next);
   nir_instr_insert(nir_before_block(header), &u_phi->instr);

   /* Rewrite every tap to use u and du directly. */
   for (unsigned i = 0; i < c->n_taps; ++i) {
      b->cursor = nir_before_instr(nir_def_instr(c->taps[i].tap_def));
      nir_def *rep = NULL;
      switch (c->taps[i].offset_kind) {
      case TAP_OFFSET_ZERO:
         rep = &u_phi->def;
         break;
      case TAP_OFFSET_ONE:
         rep = nir_fadd(b, &u_phi->def, du_def);
         break;
      case TAP_OFFSET_SCALED:
         rep = nir_ffma(b, du_def, tap_extra_defs[i], &u_phi->def);
         break;
      case TAP_OFFSET_GENERAL:
         rep = nir_fadd(b, &u_phi->def, tap_extra_defs[i]);
         break;
      }
      nir_def_rewrite_uses(c->taps[i].tap_def, rep);
   }

   /* For Z-bias negation (du = -dz), fold remaining in-loop `fneg(dz)` and
    * `fneg(fmul(dz, c))` (left by shared-bias factoring before late FMA fusion)
    * onto `du` so `dz` can die before the loop and `u_phi + c * du` fuses to
    * `ffma(du, c, u_phi)`. */
   if (c->is_z_bias && c->dz.def && c->dz.def->num_components == 1) {
      nir_foreach_use_safe(u, c->dz.def) {
         nir_instr *ui = nir_src_use_instr(u);
         if (!block_inside_loop(ui->block, loop) ||
             ui->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         if (ualu->fp_math_ctrl != nir_fp_fast_math ||
             ualu->def.num_components != 1 || ualu->def.bit_size != 32)
            continue;
         if (ualu->op == nir_op_fneg && ualu->src[0].swizzle[0] == c->dz.comp) {
            nir_def_rewrite_uses(&ualu->def, du_def);
         } else if (ualu->op == nir_op_fmul && list_is_singular(&ualu->def.uses)) {
            nir_src *nu = list_first_entry(&ualu->def.uses, nir_src, use_link);
            if (!nir_src_is_if(nu) &&
                nir_src_use_instr(nu)->type == nir_instr_type_alu) {
               nir_alu_instr *nalu = nir_instr_as_alu(nir_src_use_instr(nu));
               if (nalu->op == nir_op_fneg &&
                   nalu->fp_math_ctrl == nir_fp_fast_math &&
                   nalu->def.num_components == 1 && nalu->def.bit_size == 32) {
                  nir_scalar m0 = nir_get_scalar(ualu->src[0].src.ssa,
                                                 ualu->src[0].swizzle[0]);
                  nir_scalar m1 = nir_get_scalar(ualu->src[1].src.ssa,
                                                 ualu->src[1].swizzle[0]);
                  nir_scalar other = {NULL, 0};
                  if (nir_scalar_equal(m0, c->dz))
                     other = m1;
                  else if (nir_scalar_equal(m1, c->dz))
                     other = m0;
                  if (other.def) {
                     b->cursor = nir_before_instr(&nalu->instr);
                     nir_def *scaled =
                        nir_fmul(b, du_def, nir_mov_scalar(b, other));
                     nir_def_rewrite_uses(&nalu->def, scaled);
                  }
               }
            }
         }
      }
   }

   if (do_full_replace) {
      /* Transform bounds tests: |val + neg_c| < r  ==>  u_lo < u_val && u_val < u_hi.
       * Eliminates fadd + fabs inside the loop (AGX3C fcmpsel has no .abs)
       * while staying NaN/Inf-exact and folding |iv - 0.5| < 0.5 to 0 < u < scale. */
      for (unsigned i = 0; i < c->n_bounds; ++i) {
         b->cursor = nir_after_block_before_jump(pre);
         nir_def *u_lo;
         nir_def *u_hi;
         if (c->is_z_bias) {
            nir_def *neg_c_def = materialize_scalar_in_preheader(
               b, c->bounds[i].neg_c, loop, clone_map);
            nir_def *r_def = materialize_scalar_in_preheader(
               b, c->bounds[i].radius, loop, clone_map);
            /* -neg_c - r < z < -neg_c + r  <==>  bias + neg_c - r < bias - z < bias + neg_c + r */
            u_lo = nir_fadd(b, post_add_def,
                            nir_fadd(b, neg_c_def, nir_fneg(b, r_def)));
            u_hi = nir_fadd(b, post_add_def, nir_fadd(b, neg_c_def, r_def));
         } else if (nir_scalar_is_const(c->bounds[i].neg_c) &&
                    nir_scalar_is_const(c->bounds[i].radius)) {
            float neg_cv = nir_scalar_as_float(c->bounds[i].neg_c);
            float rv = nir_scalar_as_float(c->bounds[i].radius);
            float lo_c = -neg_cv - rv;
            float hi_c = -neg_cv + rv;
            if (!pre_add_def && lo_c == 0.0f) {
               u_lo = post_add_def ? post_add_def : nir_imm_float(b, 0.0f);
            } else {
               nir_def *base_lo =
                  pre_add_def
                     ? nir_fadd(b, nir_imm_float(b, lo_c), pre_add_def)
                     : nir_imm_float(b, lo_c);
               u_lo = post_add_def
                         ? nir_ffma(b, base_lo, scale_def, post_add_def)
                         : nir_fmul(b, base_lo, scale_def);
            }
            if (!pre_add_def && hi_c == 1.0f) {
               u_hi = post_add_def ? nir_fadd(b, scale_def, post_add_def)
                                   : scale_def;
            } else {
               nir_def *base_hi =
                  pre_add_def
                     ? nir_fadd(b, nir_imm_float(b, hi_c), pre_add_def)
                     : nir_imm_float(b, hi_c);
               u_hi = post_add_def
                         ? nir_ffma(b, base_hi, scale_def, post_add_def)
                         : nir_fmul(b, base_hi, scale_def);
            }
         } else {
            nir_def *neg_c_def = materialize_scalar_in_preheader(
               b, c->bounds[i].neg_c, loop, clone_map);
            nir_def *r_def = materialize_scalar_in_preheader(
               b, c->bounds[i].radius, loop, clone_map);
            nir_def *iv_lo =
               nir_fadd(b, nir_fneg(b, neg_c_def), nir_fneg(b, r_def));
            nir_def *iv_hi = nir_fadd(b, nir_fneg(b, neg_c_def), r_def);
            nir_def *base_lo =
               pre_add_def ? nir_fadd(b, iv_lo, pre_add_def) : iv_lo;
            nir_def *base_hi =
               pre_add_def ? nir_fadd(b, iv_hi, pre_add_def) : iv_hi;
            u_lo = post_add_def ? nir_ffma(b, base_lo, scale_def, post_add_def)
                                : nir_fmul(b, base_lo, scale_def);
            u_hi = post_add_def ? nir_ffma(b, base_hi, scale_def, post_add_def)
                                : nir_fmul(b, base_hi, scale_def);
         }

         b->cursor = nir_before_instr(&c->bounds[i].flt->instr);
         nir_def *u_val = c->bounds[i].on_latch ? u_next : &u_phi->def;

         b->fp_math_ctrl = c->bounds[i].flt->fp_math_ctrl;
         nir_def *gt_lo = nir_flt(b, u_lo, u_val);
         nir_def *lt_hi = nir_flt(b, u_val, u_hi);
         b->fp_math_ctrl = nir_fp_fast_math;

         /* If the sole use of the old bounds compare is an in-block boolean
          * conjunction (`iand(cmp, other)` or `bcsel(cmp, other, false)` /
          * `bcsel(other, cmp, false)`), linearize `gt_lo & lt_hi & other` into
          * `iand(lt_hi, iand(gt_lo, other))` so backend selection chains all
          * `fcmpsel`s onto one accumulator without an extra `icmpsel` or temp. */
         bool linearized = false;
         if (list_is_singular(&c->bounds[i].flt->def.uses)) {
            nir_src *su =
               list_first_entry(&c->bounds[i].flt->def.uses, nir_src, use_link);
            if (!nir_src_is_if(su) &&
                nir_src_use_instr(su)->type == nir_instr_type_alu &&
                nir_src_use_instr(su)->block == c->bounds[i].flt->instr.block) {
               nir_alu_instr *ualu = nir_instr_as_alu(nir_src_use_instr(su));
               if (ualu->def.num_components == 1 && ualu->def.bit_size == 1 &&
                   (ualu->op == nir_op_iand ||
                    (ualu->op == nir_op_bcsel &&
                     nir_src_is_const(ualu->src[2].src) &&
                     !nir_src_comp_as_bool(ualu->src[2].src,
                                           ualu->src[2].swizzle[0])))) {
                  /* The comparison has a single use and cannot be the
                   * constant false arm. Keep the other source's swizzle.
                   */
                  unsigned idx = su == &ualu->src[0].src ? 1 : 0;
                  nir_alu_src *src = &ualu->src[idx];
                  b->cursor = nir_before_instr(&ualu->instr);
                  nir_def *other = nir_channel(b, src->src.ssa, src->swizzle[0]);
                  nir_def *chained =
                     nir_iand(b, lt_hi, nir_iand(b, gt_lo, other));
                  nir_def_rewrite_uses(&ualu->def, chained);
                  nir_instr_remove(&ualu->instr);
                  linearized = true;
               }
            }
         }
         if (!linearized) {
            nir_def *cmp = nir_iand(b, gt_lo, lt_hi);
            nir_def_rewrite_uses(&c->bounds[i].flt->def, cmp);
         }
      }

      nir_def *inv_scale_def = NULL;
      if (!c->is_z_bias && c->has_post_loop_use) {
         b->cursor = nir_after_block_before_jump(pre);
         inv_scale_def = nir_frcp(b, scale_def);
      }

      /* Recover original `iv` for any post-loop exit uses. */
      if (c->has_post_loop_use) {
         nir_def *succ_rec = NULL;
         nir_foreach_use_including_if_safe(u, &c->phi->def) {
            if (nir_src_is_if(u))
               continue;
            nir_instr *ui = nir_src_use_instr(u);
            if (block_inside_loop(ui->block, loop))
               continue;

            if (ui->type == nir_instr_type_phi &&
                !nir_block_dominates(succ,
                                     container_of(u, nir_phi_src, src)->pred)) {
               nir_phi_src *psrc = container_of(u, nir_phi_src, src);
               b->cursor = nir_after_block_before_jump(psrc->pred);
               nir_def *rec;
               if (c->is_z_bias) {
                  rec = nir_fadd(b, post_add_def, nir_fneg(b, &u_phi->def));
               } else {
                  nir_def *tmp =
                     post_add_def
                        ? nir_fadd(b, &u_phi->def, nir_fneg(b, post_add_def))
                        : &u_phi->def;
                  nir_def *sc = nir_fmul(b, tmp, inv_scale_def);
                  rec = pre_add_def
                           ? nir_fadd(b, sc, nir_fneg(b, pre_add_def))
                           : sc;
               }
               nir_src_rewrite(u, rec);
            } else {
               if (!succ_rec) {
                  b->cursor = nir_after_phis(succ);
                  if (c->is_z_bias) {
                     succ_rec =
                        nir_fadd(b, post_add_def, nir_fneg(b, &u_phi->def));
                  } else {
                     nir_def *tmp =
                        post_add_def
                           ? nir_fadd(b, &u_phi->def, nir_fneg(b, post_add_def))
                           : &u_phi->def;
                     nir_def *sc = nir_fmul(b, tmp, inv_scale_def);
                     succ_rec = pre_add_def
                                   ? nir_fadd(b, sc, nir_fneg(b, pre_add_def))
                                   : sc;
                  }
               }
               nir_src_rewrite(u, succ_rec);
            }
         }
      }

      /* Clean dead tap chains and dead bounds tests inside `loop` first so
       * only the dead original IV cycle (phi <-> latch_alu) remains, then
       * break the cycle and sweep any newly dead latch step (e.g. dz * 4.0)
       * so we can detect when `dz` has zero remaining uses inside `loop`. */
      loop_local_dce(loop);
      bool phi_only_latch = true;
      nir_foreach_use_including_if(u, &c->phi->def) {
         if (nir_src_is_if(u) || nir_src_use_instr(u) != &c->latch_alu->instr) {
            phi_only_latch = false;
            break;
         }
      }
      bool latch_only_phi = true;
      nir_foreach_use_including_if(u, &c->latch_alu->def) {
         if (nir_src_is_if(u) || nir_src_use_instr(u) != &c->phi->instr) {
            latch_only_phi = false;
            break;
         }
      }
      if (phi_only_latch && latch_only_phi) {
         nir_instr_remove(&c->phi->instr);
         nir_instr_remove(&c->latch_alu->instr);
      }
      loop_local_dce(loop);

      /* Recover original divergent step `dz = du * inv_scale` at `succ` when
       * `dz` is no longer needed inside `loop`, killing `dz` across the loop. */
      if ((c->is_z_bias || c->scale_proven_pos ||
           (version_if && c->scale_uniform_guardable)) &&
          can_recover_step_after_loop(c->dz.def, loop, pre, succ, version_if,
                                      after_if, c->is_z_bias)) {
         if (!c->is_z_bias && !inv_scale_def) {
            b->cursor = nir_after_block_before_jump(pre);
            inv_scale_def = nir_frcp(b, scale_def);
         }
         b->cursor = nir_after_phis(succ);
         nir_def *dz_rec = c->is_z_bias ? nir_fneg(b, du_def)
                                        : nir_fmul(b, du_def, inv_scale_def);
         if (version_if) {
            nir_block *then_end = nir_if_last_then_block(version_if);
            nir_block *else_end = nir_if_last_else_block(version_if);
            nir_phi_instr *dz_phi = nir_phi_instr_create(b->shader);
            nir_def_init(&dz_phi->instr, &dz_phi->def, 1, 32);
            nir_phi_instr_add_src(dz_phi, then_end, dz_rec);
            nir_phi_instr_add_src(dz_phi, else_end, c->dz.def);
            nir_instr_insert(nir_before_block(after_if), &dz_phi->instr);

            nir_foreach_use_including_if_safe(u, c->dz.def) {
               if (nir_src_is_if(u)) {
                  nir_block *ub = nir_cf_node_as_block(
                     nir_cf_node_prev(&nir_src_use_if(u)->cf_node));
                  if (!cf_node_inside(&ub->cf_node, &version_if->cf_node) &&
                      nir_block_dominates(after_if, ub))
                     nir_src_rewrite(u, &dz_phi->def);
                  continue;
               }
               nir_instr *ui = nir_src_use_instr(u);
               if (ui == &dz_phi->instr ||
                   cf_node_inside(&ui->block->cf_node, &version_if->cf_node))
                  continue;
               if (ui->type == nir_instr_type_phi) {
                  nir_phi_src *psrc = container_of(u, nir_phi_src, src);
                  if (nir_block_dominates(after_if, psrc->pred))
                     nir_src_rewrite(u, &dz_phi->def);
               } else if (nir_block_dominates(after_if, ui->block)) {
                  nir_src_rewrite(u, &dz_phi->def);
               }
            }
         } else {
            nir_foreach_use_including_if_safe(u, c->dz.def) {
               if (nir_src_is_if(u)) {
                  nir_block *ub = nir_cf_node_as_block(
                     nir_cf_node_prev(&nir_src_use_if(u)->cf_node));
                  if (nir_block_dominates(succ, ub))
                     nir_src_rewrite(u, dz_rec);
                  continue;
               }
               nir_instr *ui = nir_src_use_instr(u);
               if (ui == nir_def_instr(dz_rec))
                  continue;
               if (ui->type == nir_instr_type_phi) {
                  nir_phi_src *psrc = container_of(u, nir_phi_src, src);
                  if (nir_block_dominates(succ, psrc->pred))
                     nir_src_rewrite(u, dz_rec);
               } else if (nir_block_dominates(succ, ui->block)) {
                  nir_src_rewrite(u, dz_rec);
               }
            }
         }
      }
   }

   b->fp_math_ctrl = saved_fp;
   _mesa_hash_table_destroy(clone_map, NULL);
   nir_progress(true, header->impl, nir_metadata_control_flow);
}

static bool
loop_eligible_for_uniform_versioning(nir_loop *loop, nir_block *succ)
{
   /* Avoid cloning huge loops, nested loops, barriers, or early exits/terminates. */
   if (!exec_list_is_empty(&loop->continue_list))
      return false;

   unsigned instr_count = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      /* Reject nested loops. */
      for (nir_cf_node *p = block->cf_node.parent; p != &loop->cf_node;
           p = p->parent) {
         if (p->type == nir_cf_node_loop)
            return false;
      }
      nir_foreach_instr(instr, block) {
         instr_count++;
         if (instr_count > MAX_VERSION_LOOP_INSTRS)
            return false;
         if (instr->type == nir_instr_type_jump) {
            nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (jt == nir_jump_return || jt == nir_jump_halt)
               return false;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_barrier ||
                op == nir_intrinsic_terminate ||
                op == nir_intrinsic_terminate_if ||
                op == nir_intrinsic_demote ||
                op == nir_intrinsic_demote_if)
               return false;
         }
      }
   }

   /* Every predecessor of `succ` must be inside `loop`. */
   util_dynarray_foreach(&succ->predecessors, nir_block *, pred_ptr) {
      if (!block_inside_loop(*pred_ptr, loop))
         return false;
   }

   return true;
}

static nir_if *
version_loop_for_uniform_ivs(nir_builder *b, nir_function_impl *impl,
                             nir_loop *loop, nir_block *pre, nir_block *succ,
                             const struct iv_candidate *cands, unsigned n_cands,
                             struct inv_gen_cache *inv_cache,
                             struct util_dynarray *fast_phis)
{
   /* 1. Emit one combined preamble-hoistable uniform guard before `loop`. */
   struct hash_table *clone_map = _mesa_pointer_hash_table_create(NULL);
   uint32_t saved_fp = b->fp_math_ctrl;
   b->cursor = nir_after_block_before_jump(pre);

   nir_def *all_scales_ok = NULL;
   for (unsigned ci = 0; ci < n_cands; ++ci) {
      if (!cands[ci].scale_uniform_guardable)
         continue;
      const struct affine_sig *sig = &cands[ci].common_sig;

      b->fp_math_ctrl = nir_fp_fast_math;
      nir_def *scale_def =
         materialize_scalar_in_preheader(b, sig->scales[0], loop, clone_map);
      for (unsigned i = 1; i < sig->n_scales; ++i) {
         nir_def *si =
            materialize_scalar_in_preheader(b, sig->scales[i], loop, clone_map);
         scale_def = nir_fmul(b, scale_def, si);
      }

      /* Strictly preserve Inf/NaN so 0, negative, Inf, NaN, and subnormal/huge
       * scales all take the untouched fallback loop. */
      b->fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *ok = nir_iand(b, nir_fge_imm(b, scale_def, 1e-18f),
                             nir_fle_imm(b, scale_def, 1e18f));

      if (sig->pre_add.def && !scalar_is_finite_const_f32(sig->pre_add)) {
         nir_def *pa =
            materialize_scalar_in_preheader(b, sig->pre_add, loop, clone_map);
         ok = nir_iand(b, ok, nir_fle_imm(b, nir_fabs(b, pa), 1e18f));
      }
      if (sig->post_add.def && !scalar_is_finite_const_f32(sig->post_add)) {
         nir_def *pa =
            materialize_scalar_in_preheader(b, sig->post_add, loop, clone_map);
         ok = nir_iand(b, ok, nir_fle_imm(b, nir_fabs(b, pa), 1e18f));
      }

      all_scales_ok = all_scales_ok ? nir_iand(b, all_scales_ok, ok) : ok;
   }
   b->fp_math_ctrl = saved_fp;
   _mesa_hash_table_destroy(clone_map, NULL);

   if (!all_scales_ok)
      return NULL;

   /* 2. Collect all defs inside `loop` (and exit phis in `succ`) that escape
    *    past the loop + `succ`'s exit phis. */
   const bool succ_has_phis = block_has_phi(succ);
   struct util_dynarray escaping = UTIL_DYNARRAY_INIT;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         bool escapes = false;
         nir_foreach_use_including_if(u, def) {
            if (nir_src_is_if(u)) {
               if (!cf_node_inside(&nir_src_use_if(u)->cf_node, &loop->cf_node)) {
                  escapes = true;
                  break;
               }
            } else {
               nir_instr *ui = nir_src_use_instr(u);
               if (block_inside_loop(ui->block, loop))
                  continue;
               if (succ_has_phis && ui->block == succ &&
                   ui->type == nir_instr_type_phi)
                  continue;
               escapes = true;
               break;
            }
         }
         if (escapes)
            util_dynarray_append(&escaping, def);
      }
   }

   if (succ_has_phis) {
      nir_foreach_phi(phi, succ) {
         if (!nir_def_is_unused(&phi->def))
            util_dynarray_append(&escaping, &phi->def);
      }
   }

   /* 3. Insert the uniform guard `if (all_scales_ok)` right before `loop`,
    *    extract `[loop, succ_phis]`, clone into `then`, move original to `else`. */
   nir_if *nif = nir_push_if(b, all_scales_ok);
   nif->control = nir_selection_control_dont_flatten;
   nir_pop_if(b, nif);

   nir_cf_list loop_cf;
   nir_cursor extract_end =
      succ_has_phis ? nir_after_phis(succ) : nir_after_cf_node(&loop->cf_node);
   nir_cf_extract(&loop_cf, nir_before_cf_node(&loop->cf_node), extract_end);

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&loop_cf, &nif->cf_node,
                                  nir_after_cf_list(&nif->then_list), remap);
   nir_cf_reinsert(&loop_cf, nir_after_cf_list(&nif->else_list));

   nir_progress(true, impl, nir_metadata_none);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);

   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_block *then_end = nir_if_last_then_block(nif);
   nir_block *else_end = nir_if_last_else_block(nif);

   /* 4. Merge all escaping defs with phis in `after_if`. */
   util_dynarray_foreach(&escaping, nir_def *, orig_ptr) {
      nir_def *orig_def = *orig_ptr;
      struct hash_entry *he = _mesa_hash_table_search(remap, orig_def);
      assert(he != NULL);
      nir_def *fast_def = he->data;

      nir_phi_instr *phi = nir_phi_instr_create(b->shader);
      nir_def_init(&phi->instr, &phi->def, orig_def->num_components,
                   orig_def->bit_size);
      nir_phi_instr_add_src(phi, then_end, fast_def);
      nir_phi_instr_add_src(phi, else_end, orig_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);

      nir_foreach_use_including_if_safe(u, orig_def) {
         if (nir_src_is_if(u)) {
            if (cf_node_inside(&nir_src_use_if(u)->cf_node, &nif->cf_node))
               continue;
         } else {
            nir_instr *ui = nir_src_use_instr(u);
            if (ui == &phi->instr ||
                cf_node_inside(&ui->block->cf_node, &nif->cf_node))
               continue;
         }
         nir_src_rewrite(u, &phi->def);
      }
   }

   util_dynarray_fini(&escaping);
   _mesa_hash_table_destroy(remap, NULL);

   /* 5. Recompute divergence & dominance, then full-replace the guarded IVs
    *    inside `fast_loop` (leaving `else`'s original loop untouched!). */
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance |
                                 nir_metadata_divergence);

   nir_loop *fast_loop = NULL;
   foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
      if (n->type == nir_cf_node_loop) {
         fast_loop = nir_cf_node_as_loop(n);
         break;
      }
   }
   assert(fast_loop != NULL);

   nir_block *fast_pre = nir_loop_predecessor_block(fast_loop);
   nir_block *fast_header = nir_loop_first_block(fast_loop);
   nir_block *fast_succ = nir_loop_successor_block(fast_loop);

   inv_gen_next_epoch(inv_cache);
   util_dynarray_clear(fast_phis);
   nir_foreach_phi(phi, fast_header) {
      if (phi->def.num_components == 1 && phi->def.bit_size == 32)
         util_dynarray_append(fast_phis, phi);
   }

   util_dynarray_foreach(fast_phis, nir_phi_instr *, pp) {
      struct iv_candidate fc;
      if (!analyze_iv_candidate(*pp, fast_loop, fast_pre, fast_header,
                                inv_cache, &fc))
         continue;
      if (fc.scale_uniform_guardable || candidate_can_full_replace_uncond(&fc)) {
         apply_iv_transform(b, &fc, fast_loop, fast_pre, fast_header, fast_succ,
                            true, nif, after_if);
      }
   }

   loop_local_dce(fast_loop);

   return nif;
}

static bool
process_cf_list(nir_builder *b, nir_function_impl *impl, struct exec_list *list,
                bool *cf_modified, struct iv_sr_scratch *scratch)
{
   bool progress = false;
   struct exec_node *cur = exec_list_get_head_raw(list);
   while (!exec_node_is_tail_sentinel(cur)) {
      nir_cf_node *node = exec_node_data(nir_cf_node, cur, node);
      struct exec_node *next = cur->next;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(b, impl, &nif->then_list, cf_modified, scratch);
         progress |= process_cf_list(b, impl, &nif->else_list, cf_modified, scratch);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= process_cf_list(b, impl, &loop->body, cf_modified, scratch);
         progress |= process_cf_list(b, impl, &loop->continue_list, cf_modified, scratch);

         if (!nir_loop_has_back_edge(loop)) {
            cur = next;
            continue;
         }
         nir_block *pre = nir_loop_predecessor_block(loop);
         if (!pre || nir_block_ends_in_jump(pre) ||
             nir_block_is_unreachable(pre)) {
            cur = next;
            continue;
         }
         nir_block *header = nir_loop_first_block(loop);
         nir_block *succ = nir_loop_successor_block(loop);
         if (!header || !succ || nir_block_is_unreachable(header) ||
             nir_block_is_unreachable(succ) || header_has_terminate(header)) {
            cur = next;
            continue;
         }

         /* Collect scalar 32-bit header phis; both countdown and affine IV SR
          * operate strictly on scalar 32-bit phis. */
         util_dynarray_clear(&scratch->phis);
         nir_foreach_phi(phi, header) {
            if (phi->def.num_components == 1 && phi->def.bit_size == 32)
               util_dynarray_append(&scratch->phis, phi);
         }
         if (util_dynarray_num_elements(&scratch->phis, nir_phi_instr *) == 0) {
            cur = next;
            continue;
         }

         inv_gen_next_epoch(&scratch->inv_cache);

         /* Step 1: Countdown loop counter optimization. */
         bool countdown_changed = false;
         util_dynarray_foreach(&scratch->phis, nir_phi_instr *, pp) {
            if (try_countdown_loop_counter(b, *pp, loop, pre, header,
                                           &scratch->inv_cache)) {
               progress = true;
               countdown_changed = true;
            }
         }

         /* Step 2: Analyze all FP IV candidates in this loop. */
         if (countdown_changed) {
            util_dynarray_clear(&scratch->phis);
            nir_foreach_phi(phi, header) {
               if (phi->def.num_components == 1 && phi->def.bit_size == 32)
                  util_dynarray_append(&scratch->phis, phi);
            }
         }

         util_dynarray_clear(&scratch->cands);
         util_dynarray_foreach(&scratch->phis, nir_phi_instr *, pp) {
            struct iv_candidate cand;
            if (analyze_iv_candidate(*pp, loop, pre, header,
                                     &scratch->inv_cache, &cand))
               util_dynarray_append(&scratch->cands, cand);
         }

         /* Step 3: Apply unconditional full-replace IVs (Z-bias, statically
          * proven positive scales, or no bounds/exit uses) first, shrinking
          * both the loop and any cold fallback before versioning. */
         bool did_uncond_full = false;
         util_dynarray_foreach(&scratch->cands, struct iv_candidate, c) {
            if (candidate_can_full_replace_uncond(c)) {
               apply_iv_transform(b, c, loop, pre, header, succ, true, NULL,
                                  NULL);
               progress = true;
               did_uncond_full = true;
            }
         }
         if (did_uncond_full) {
            loop_local_dce(loop);
            /* Re-analyze remaining phis cleanly after unconditional transforms. */
            util_dynarray_clear(&scratch->phis);
            nir_foreach_phi(phi, header) {
               if (phi->def.num_components == 1 && phi->def.bit_size == 32)
                  util_dynarray_append(&scratch->phis, phi);
            }
            util_dynarray_clear(&scratch->cands);
            inv_gen_next_epoch(&scratch->inv_cache);
            util_dynarray_foreach(&scratch->phis, nir_phi_instr *, pp) {
               struct iv_candidate cand;
               if (analyze_iv_candidate(*pp, loop, pre, header,
                                        &scratch->inv_cache, &cand))
                  util_dynarray_append(&scratch->cands, cand);
            }
         }

         /* Step 4: Uniform-guarded full IV replacement for remaining uniform
          * runtime-scaled IVs in small inner loops. */
         unsigned n_guardable = 0;
         util_dynarray_foreach(&scratch->cands, struct iv_candidate, c) {
            if (c->scale_uniform_guardable)
               n_guardable++;
         }

         nir_if *versioned_if = NULL;
         if (n_guardable > 0 && loop_eligible_for_uniform_versioning(loop, succ)) {
            versioned_if = version_loop_for_uniform_ivs(
               b, impl, loop, pre, succ, util_dynarray_begin(&scratch->cands),
               util_dynarray_num_elements(&scratch->cands, struct iv_candidate),
               &scratch->inv_cache, &scratch->phis);
            if (versioned_if) {
               progress = true;
               *cf_modified = true;
               nir_progress(true, impl, nir_metadata_none);
               nir_metadata_require(impl, nir_metadata_block_index |
                                             nir_metadata_dominance);
               next = versioned_if->cf_node.node.next;
            }
         }

         /* Step 5: Pressure-gated derived IV fallback when versioning did not
          * apply (e.g. divergent runtime scale or large/barrier loop). */
         if (!versioned_if &&
             util_dynarray_num_elements(&scratch->cands, struct iv_candidate) > 0) {
            unsigned derived_count = 0;
            unsigned derived_added_halves = 0;
            bool computed_peak = false;
            unsigned loop_peak = 0;

            util_dynarray_foreach(&scratch->cands, struct iv_candidate, c) {
               if (candidate_can_full_replace_uncond(c))
                  continue;
               if (derived_count >= MAX_DERIVED_IVS_PER_LOOP)
                  break;
               if (c->n_taps < 2 || c->total_tap_ops < 3)
                  continue;

               if (!computed_peak) {
                  loop_peak = estimate_loop_peak_halves(impl, loop);
                  computed_peak = true;
               }
               if (!derived_iv_fits_occupancy(loop_peak, derived_added_halves))
                  continue;

               apply_iv_transform(b, c, loop, pre, header, succ, false, NULL,
                                  NULL);
               derived_count++;
               derived_added_halves += 6;
               progress = true;
            }
         }
      }

      cur = next;
   }
   return progress;
}

struct dead_exit_entry {
   nir_def *def;
   nir_def *flag;
   nir_block *scope_dom;
};

static bool
src_const_under_dead_flag(nir_src s, nir_def *flag, bool dead_val,
                          bool *const_out)
{
   if (s.ssa == flag) {
      *const_out = dead_val;
      return true;
   }
   nir_instr *def_i = nir_def_instr(s.ssa);
   if (def_i->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(def_i);
      if (alu->op == nir_op_inot && alu->src[0].src.ssa == flag) {
         *const_out = !dead_val;
         return true;
      }
   }
   return false;
}

static nir_phi_instr *
find_flag_phi_for_edge(nir_block *merge_block, nir_block *pred, nir_def *flag)
{
   nir_foreach_phi(phi, merge_block) {
      if (phi->def.bit_size != 1 || phi->def.num_components != 1)
         continue;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == pred && psrc->src.ssa == flag)
            return phi;
      }
   }
   return NULL;
}

/* Prove that every outside-loop consumer of `iv_def` is discarded whenever the
 * loop exits via an edge where `flag_phi == dead_val` (e.g. a miss break whose
 * post-loop result is masked away by `bcsel(miss, fallback, hit_result)`). */
static bool
def_dead_on_exit_flag(nir_loop *loop, nir_block *succ, nir_def *iv_def,
                      nir_phi_instr *flag_phi, bool dead_val)
{
   enum { MAX_TAINT_DEFS = 32 };
   struct dead_exit_entry work[MAX_TAINT_DEFS];
   unsigned count = 0;

   work[count++] = (struct dead_exit_entry){
      .def = iv_def,
      .flag = &flag_phi->def,
      .scope_dom = succ,
   };

   for (unsigned wi = 0; wi < count; ++wi) {
      nir_def *cur = work[wi].def;
      nir_def *cur_flag = work[wi].flag;
      nir_block *scope_dom = work[wi].scope_dom;
      const bool is_root = (cur == iv_def);

      nir_foreach_use_including_if(u, cur) {
         if (nir_src_is_if(u)) {
            nir_if *nif = nir_src_use_if(u);
            if (is_root && cf_node_inside(&nif->cf_node, &loop->cf_node))
               continue;
            return false;
         }

         nir_instr *ui = nir_src_use_instr(u);
         if (is_root && block_inside_loop(ui->block, loop))
            continue;

         if (ui->type == nir_instr_type_phi) {
            nir_phi_instr *p = nir_instr_as_phi(ui);
            nir_phi_src *psrc = container_of(u, nir_phi_src, src);
            nir_def *next_flag = NULL;
            nir_block *next_dom = NULL;

            if (p->instr.block == succ) {
               if (!is_root)
                  return false;
               bool edge_is_dead = false;
               nir_foreach_phi_src(fsrc, flag_phi) {
                  if (fsrc->pred == psrc->pred) {
                     edge_is_dead = (nir_src_as_bool(fsrc->src) == dead_val);
                     break;
                  }
               }
               if (!edge_is_dead)
                  continue;
               next_flag = &flag_phi->def;
               next_dom = succ;
            } else {
               if (!nir_block_dominates(scope_dom, psrc->pred))
                  return false;
               nir_phi_instr *mflag =
                  find_flag_phi_for_edge(p->instr.block, psrc->pred, cur_flag);
               if (!mflag)
                  return false;
               next_flag = &mflag->def;
               next_dom = p->instr.block;
            }

            bool seen = false;
            for (unsigned j = 0; j < count; ++j) {
               if (work[j].def == &p->def) {
                  if (work[j].flag != next_flag)
                     return false;
                  seen = true;
                  break;
               }
            }
            if (!seen) {
               if (count >= MAX_TAINT_DEFS)
                  return false;
               work[count++] = (struct dead_exit_entry){
                  .def = &p->def,
                  .flag = next_flag,
                  .scope_dom = next_dom,
               };
            }
         } else if (ui->type == nir_instr_type_alu) {
            if (!nir_block_dominates(scope_dom, ui->block))
               return false;
            nir_alu_instr *alu = nir_instr_as_alu(ui);
            if (alu->op == nir_op_bcsel) {
               int src_idx = -1;
               for (unsigned s = 0; s < 3; ++s) {
                  if (&alu->src[s].src == u) {
                     src_idx = (int)s;
                     break;
                  }
               }
               if (src_idx <= 0)
                  return false;
               bool cond_val = false;
               if (src_const_under_dead_flag(alu->src[0].src, cur_flag,
                                             dead_val, &cond_val)) {
                  if ((src_idx == 1 && !cond_val) ||
                      (src_idx == 2 && cond_val))
                     continue;
               }
            }

            bool seen = false;
            for (unsigned j = 0; j < count; ++j) {
               if (work[j].def == &alu->def) {
                  if (work[j].flag != cur_flag)
                     return false;
                  seen = true;
                  break;
               }
            }
            if (!seen) {
               if (count >= MAX_TAINT_DEFS)
                  return false;
               work[count++] = (struct dead_exit_entry){
                  .def = &alu->def,
                  .flag = cur_flag,
                  .scope_dom = scope_dom,
               };
            }
         } else {
            return false;
         }
      }
   }

   return true;
}

/* When a multi-exit loop has a constant boolean exit flag (e.g. hit break vs
 * miss break) and a header IV's post-loop uses are provably dead on the later
 * exit edge, route the IV's post-loop uses through an exit phi that takes the
 * IV's next-iteration value on the dead exit edge. Because the dead exit sits
 * after the IV update, this ends the old IV's live range at its update so RA
 * updates the IV in-place and eliminates latch phi copies with zero copies on
 * either exit edge. */
static bool
prune_dead_on_exit_header_ivs_loop(nir_builder *b, nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *succ = nir_loop_successor_block(loop);
   if (!pre || !header || !succ || nir_block_is_unreachable(header) ||
       nir_block_is_unreachable(succ))
      return false;

   unsigned n_preds =
      util_dynarray_num_elements(&succ->predecessors, nir_block *);
   if (n_preds < 2)
      return false;
   util_dynarray_foreach(&succ->predecessors, nir_block *, pred_ptr) {
      if (!block_inside_loop(*pred_ptr, loop))
         return false;
   }

   /* Collect constant boolean exit flag phis in `succ`. */
   struct util_dynarray flag_phis = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, succ) {
      if (phi->def.bit_size != 1 || phi->def.num_components != 1)
         continue;
      if (exec_list_length(&phi->srcs) != n_preds)
         continue;
      bool all_const = true, has_true = false, has_false = false;
      nir_foreach_phi_src(fsrc, phi) {
         if (!nir_src_is_const(fsrc->src)) {
            all_const = false;
            break;
         }
         if (nir_src_as_bool(fsrc->src))
            has_true = true;
         else
            has_false = true;
      }
      if (all_const && has_true && has_false)
         util_dynarray_append(&flag_phis, phi);
   }
   if (util_dynarray_num_elements(&flag_phis, nir_phi_instr *) == 0) {
      util_dynarray_fini(&flag_phis);
      return false;
   }

   bool progress = false;
   nir_foreach_phi(hdr_phi, header) {
      if (hdr_phi->def.num_components != 1)
         continue;
      if (exec_list_length(&hdr_phi->srcs) != 2)
         continue;

      nir_def *next_val = NULL;
      bool has_pre = false;
      nir_foreach_phi_src(psrc, hdr_phi) {
         if (psrc->pred == pre)
            has_pre = true;
         else if (block_inside_loop(psrc->pred, loop))
            next_val = psrc->src.ssa;
      }
      if (!has_pre || !next_val || next_val == &hdr_phi->def)
         continue;
      if (next_val->num_components != hdr_phi->def.num_components ||
          next_val->bit_size != hdr_phi->def.bit_size)
         continue;
      nir_block *next_block = nir_def_instr(next_val)->block;
      if (!block_inside_loop(next_block, loop))
         continue;

      /* Verify all outside-loop uses are dominated by `succ` and at least one
       * outside-loop use exists (other than a phi in `succ` that already avoids
       * all dead edges). */
      bool has_outside_use = false;
      bool dom_ok = true;
      nir_foreach_use_including_if(u, &hdr_phi->def) {
         if (nir_src_is_if(u)) {
            if (cf_node_inside(&nir_src_use_if(u)->cf_node, &loop->cf_node))
               continue;
            dom_ok = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(u);
         if (block_inside_loop(ui->block, loop))
            continue;
         has_outside_use = true;
         if (ui->type == nir_instr_type_phi) {
            nir_phi_src *psrc = container_of(u, nir_phi_src, src);
            if (ui->block != succ && !nir_block_dominates(succ, psrc->pred)) {
               dom_ok = false;
               break;
            }
         } else if (!nir_block_dominates(succ, ui->block)) {
            dom_ok = false;
            break;
         }
      }
      if (!has_outside_use || !dom_ok)
         continue;

      bool rewritten = false;
      util_dynarray_foreach(&flag_phis, nir_phi_instr *, fp) {
         nir_phi_instr *flag_phi = *fp;
         for (unsigned dv = 0; dv < 2 && !rewritten; ++dv) {
            const bool dead_val = (dv == 0);

            /* Check that `next_val` dominates every dead-exit predecessor of
             * `succ` (and is not already only read on live edges in `succ`). */
            bool next_doms_dead = true;
            nir_foreach_phi_src(fsrc, flag_phi) {
               if (nir_src_as_bool(fsrc->src) == dead_val &&
                   !nir_block_dominates(next_block, fsrc->pred)) {
                  next_doms_dead = false;
                  break;
               }
            }
            if (!next_doms_dead)
               continue;

            /* Skip if all outside uses are already phis in `succ` on live edges
             * only. */
            bool live_on_dead_edge = false;
            nir_foreach_use(u, &hdr_phi->def) {
               nir_instr *ui = nir_src_use_instr(u);
               if (block_inside_loop(ui->block, loop))
                  continue;
               if (ui->type == nir_instr_type_phi && ui->block == succ) {
                  nir_phi_src *psrc = container_of(u, nir_phi_src, src);
                  nir_foreach_phi_src(fsrc, flag_phi) {
                     if (fsrc->pred == psrc->pred &&
                         nir_src_as_bool(fsrc->src) == dead_val) {
                        live_on_dead_edge = true;
                        break;
                     }
                  }
               } else {
                  live_on_dead_edge = true;
               }
               if (live_on_dead_edge)
                  break;
            }
            if (!live_on_dead_edge)
               continue;

            if (!def_dead_on_exit_flag(loop, succ, &hdr_phi->def, flag_phi,
                                       dead_val))
               continue;

            /* Create exit phi taking `next_val` on dead exit edges and
             * `hdr_phi` on live exit edges, and rewrite outside-loop uses. */
            nir_phi_instr *exit_phi = NULL;
            nir_foreach_use_safe(u, &hdr_phi->def) {
               nir_instr *ui = nir_src_use_instr(u);
               if (block_inside_loop(ui->block, loop))
                  continue;
               if (exit_phi && ui == &exit_phi->instr)
                  continue;
               if (ui->type == nir_instr_type_phi && ui->block == succ) {
                  nir_phi_src *psrc = container_of(u, nir_phi_src, src);
                  nir_foreach_phi_src(fsrc, flag_phi) {
                     if (fsrc->pred == psrc->pred &&
                         nir_src_as_bool(fsrc->src) == dead_val) {
                        nir_src_rewrite(u, next_val);
                        break;
                     }
                  }
                  continue;
               }
               if (!exit_phi) {
                  exit_phi = nir_phi_instr_create(b->shader);
                  nir_def_init(&exit_phi->instr, &exit_phi->def,
                               hdr_phi->def.num_components,
                               hdr_phi->def.bit_size);
                  nir_foreach_phi_src(fsrc, flag_phi) {
                     const bool is_dead =
                        (nir_src_as_bool(fsrc->src) == dead_val);
                     nir_phi_instr_add_src(exit_phi, fsrc->pred,
                                           is_dead ? next_val : &hdr_phi->def);
                  }
                  nir_instr_insert(nir_before_block(succ), &exit_phi->instr);
               }
               nir_src_rewrite(u, &exit_phi->def);
            }
            progress = true;
            rewritten = true;
         }
         if (rewritten)
            break;
      }
   }

   util_dynarray_fini(&flag_phis);
   return progress;
}

static bool
prune_dead_on_exit_cf_list(nir_builder *b, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= prune_dead_on_exit_cf_list(b, &nif->then_list);
         progress |= prune_dead_on_exit_cf_list(b, &nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= prune_dead_on_exit_cf_list(b, &loop->body);
         progress |= prune_dead_on_exit_cf_list(b, &loop->continue_list);
         progress |= prune_dead_on_exit_header_ivs_loop(b, loop);
      }
   }
   return progress;
}

/* Strict abs(x - 0.5f) < 0.5f under binary32 round to nearest even.
 * The subtraction rounds to -0.5f through 2^-26 inclusive. The upper
 * endpoint is exactly 1. Positive float bit patterns are ordered. */
static bool
unit_bounds(nir_builder *b, nir_block *mid)
{
   if (b->shader->info.float_controls_execution_mode &
       FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32)
      return false;

   bool progress = false;
   nir_foreach_instr_safe(I, mid) {
      if (I->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *cmp = nir_instr_as_alu(I);
      if (cmp->op != nir_op_flt || cmp->def.num_components != 1 ||
          cmp->src[0].src.ssa->bit_size != 32)
         continue;
      nir_scalar v = nir_get_scalar(&cmp->def, 0);
      nir_scalar r = nir_scalar_chase_alu_src(v, 1);
      v = nir_scalar_chase_alu_src(v, 0);
      if (!nir_scalar_is_const(r) || nir_scalar_as_uint(r) != 0x3f000000 ||
          !nir_scalar_is_alu(v) || nir_scalar_alu_op(v) != nir_op_fabs)
         continue;
      v = nir_scalar_chase_alu_src(v, 0);
      if (!nir_scalar_is_alu(v) || nir_scalar_alu_op(v) != nir_op_fadd)
         continue;
      nir_scalar x = nir_scalar_chase_alu_src(v, 0);
      nir_scalar y = nir_scalar_chase_alu_src(v, 1);
      if (nir_scalar_is_const(x)) {
         nir_scalar tmp = x;
         x = y;
         y = tmp;
      }
      if (x.def->bit_size != 32 || !nir_scalar_is_const(y) ||
          nir_scalar_as_uint(y) != 0xbf000000)
         continue;
      b->cursor = nir_before_instr(I);
      nir_def *coord = nir_channel(b, x.def, x.comp);
      nir_def *inside =
         nir_ult_imm(b, nir_iadd_imm(b, coord, -0x32800001), 0x0cffffff);
      nir_def_rewrite_uses(&cmp->def, inside);
      nir_instr_remove(I);
      progress = true;
   }
   return progress;
}

static bool
reuse_sample_exit(nir_builder *b, nir_loop *loop)
{
   nir_block *head = nir_loop_first_block(loop);
   nir_if *hit = nir_block_get_following_if(head);
   if (!hit || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *mid = nir_cf_node_as_block(nir_cf_node_next(&hit->cf_node));
   nir_if *limit = nir_block_get_following_if(mid);
   if (!limit ||
       nir_cf_node_next(&limit->cf_node) != &nir_loop_last_block(loop)->cf_node)
      return false;

   nir_block *a = nir_if_first_then_block(hit);
   nir_block *z = nir_if_first_then_block(limit);
   if (a != nir_if_last_then_block(hit) || z != nir_if_last_then_block(limit) ||
       !nir_cf_list_is_empty_block(&hit->else_list) ||
       !nir_cf_list_is_empty_block(&limit->else_list) ||
       !nir_block_ends_in_break(a) || !nir_block_ends_in_break(z))
      return false;

   nir_foreach_instr(instr, a)
      if (instr->type != nir_instr_type_jump &&
          instr->type != nir_instr_type_load_const)
         return false;
   nir_foreach_instr(instr, z)
      if (instr->type != nir_instr_type_jump &&
          instr->type != nir_instr_type_load_const)
         return false;

   unsigned samples = 0;
   nir_foreach_instr(instr, head)
      samples += instr->type == nir_instr_type_tex;
   if (samples != 4)
      return false;

   /* A hit is the only way to take the first exit. On the other
    * exit, the same iteration has necessarily tested false. */
   nir_block *after = nir_loop_successor_block(loop);
   if (nir_block_num_preds(after) != 2)
      return false;
   bool changed = unit_bounds(b, mid);
   nir_foreach_phi_safe(phi, after) {
      if (phi->def.bit_size != 1 || phi->def.num_components != 1)
         continue;
      nir_src x = nir_phi_get_src_from_block(phi, a)->src;
      nir_src y = nir_phi_get_src_from_block(phi, z)->src;
      if (!nir_src_is_const(x) || !nir_src_is_const(y) ||
          nir_src_as_bool(x) == nir_src_as_bool(y))
         continue;
      b->cursor = nir_before_cf_node(&hit->cf_node);
      nir_def *taken = hit->condition.ssa;
      nir_def *value = nir_src_as_bool(x) ? taken : nir_inot(b, taken);
      nir_def_rewrite_uses(&phi->def, value);
      nir_instr_remove(&phi->instr);
      changed = true;
   }
   return changed;
}

struct iv_sr_scan {
   bool has_iv_sr_loop;
   bool has_prune_loop;
};

static void
cf_list_scan_iv_sr_candidates(struct exec_list *list, struct iv_sr_scan *scan)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         cf_list_scan_iv_sr_candidates(&nif->then_list, scan);
         cf_list_scan_iv_sr_candidates(&nif->else_list, scan);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         cf_list_scan_iv_sr_candidates(&loop->body, scan);
         cf_list_scan_iv_sr_candidates(&loop->continue_list, scan);

         if (!nir_loop_has_back_edge(loop))
            continue;

         nir_block *header = nir_loop_first_block(loop);
         if (!header)
            continue;

         bool has_scalar_phi = false;
         bool has_scalar32_phi = false;
         nir_foreach_phi(phi, header) {
            if (phi->def.num_components == 1) {
               has_scalar_phi = true;
               if (phi->def.bit_size == 32) {
                  has_scalar32_phi = true;
                  break;
               }
            }
         }

         if (has_scalar32_phi)
            scan->has_iv_sr_loop = true;

         if (has_scalar_phi && !scan->has_prune_loop) {
            nir_block *succ = nir_loop_successor_block(loop);
            if (succ &&
                util_dynarray_num_elements(&succ->predecessors, nir_block *) >= 2) {
               nir_foreach_phi(phi, succ) {
                  if (phi->def.bit_size == 1 && phi->def.num_components == 1) {
                     scan->has_prune_loop = true;
                     break;
                  }
               }
            }
         }
      }
   }
}

bool
agx_nir_opt_affine_iv_sr(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      struct iv_sr_scan scan = {0};
      cf_list_scan_iv_sr_candidates(&impl->body, &scan);
      /* A sampled ray loop can use the exit condition even without a
       * scalar induction variable or a boolean exit phi. */
      const bool ray = shader->options &&
                       shader->options->max_unroll_iterations_nested &&
                       agx_profile_ray(shader);
      if (!scan.has_iv_sr_loop && !scan.has_prune_loop && !ray) {
         nir_no_progress(impl);
         continue;
      }

      /* Require only block_index + dominance up front; nir_metadata_divergence
       * is demanded lazily inside analyze_iv_candidate() only when a loop
       * actually matches an affine FP32 IV candidate with taps. */
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      bool cf_modified = false;
      bool impl_progress = false;

      if (scan.has_iv_sr_loop) {
         struct iv_sr_scratch scratch;
         scratch.phis = UTIL_DYNARRAY_INIT;
         scratch.cands = UTIL_DYNARRAY_INIT;
         if (inv_gen_init(&scratch.inv_cache, impl->ssa_alloc)) {
            impl_progress =
               process_cf_list(&b, impl, &impl->body, &cf_modified, &scratch);
            inv_gen_fini(&scratch.inv_cache);
         }
         util_dynarray_fini(&scratch.cands);
         util_dynarray_fini(&scratch.phis);
      }

      if (cf_modified) {
         nir_progress(true, impl, nir_metadata_none);
         nir_metadata_require(impl, nir_metadata_block_index |
                                       nir_metadata_dominance);
      }
      if (ray) {
         nir_foreach_loop(loop, impl) impl_progress |=
            reuse_sample_exit(&b, loop);
      }
      if ((scan.has_prune_loop || cf_modified) &&
          prune_dead_on_exit_cf_list(&b, &impl->body))
         impl_progress = true;

      if (impl_progress) {
         nir_progress(true, impl,
                      cf_modified ? nir_metadata_none
                                  : nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}
