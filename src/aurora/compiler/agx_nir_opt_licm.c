/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/hash_table.h"
#include "util/set.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_worklist.h"

/*
 * Loop-invariant code motion that keeps register demand in check.
 *
 * nir_opt_licm hoists every invariant instruction of a loop, and each hoisted
 * result that the loop still reads stays live across the whole loop. Shaders
 * that address hundreds of memory locations from one loop-invariant base, as
 * DXVK compute shaders do for their shared-memory taps, then carry hundreds of
 * hoisted addresses through a loop that already fills the register file, and
 * fill them from spill slots on every iteration, which costs more than the
 * additions hoisting saved. Simulate nir_opt_licm's instruction motion and
 * re-run liveness so each loop and the function as a whole only hoist if
 * estimated register demand stays within budget and within the same occupancy
 * tier.
 *
 * The estimate counts the 16-bit halves of SSA values live at each point,
 * leaving out constants and preamble values, which immediates and uniforms
 * hold rather than registers.
 */

struct sim_block {
   nir_block *block;
   struct util_dynarray instrs;
   BITSET_WORD *dense_live_out;
   struct u_sparse_bitset sparse_live_out;
};

struct licm_estimate {
   enum agx_isa_encoding encoding;
   uint8_t *halves;
   BITSET_DECLARE(non_load_uniform_pair, AGX_NUM_UNIFORMS / 4);
   unsigned reserve;
   unsigned align;
   void *mem_ctx;

   BITSET_WORD *live;
   unsigned ssa_alloc;
   unsigned live_halves;
   bool live_clean;
   struct util_dynarray *touched;
};

static bool
pack_preamble_pair_base(nir_def *def, unsigned *lo_base_out,
                        enum agx_isa_encoding encoding)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_pack_64_2x32_split)
      return false;

   nir_instr *lo = nir_def_instr(alu->src[0].src.ssa);
   nir_instr *hi = nir_def_instr(alu->src[1].src.ssa);
   if (lo->type != nir_instr_type_intrinsic ||
       hi->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *li = nir_instr_as_intrinsic(lo);
   nir_intrinsic_instr *hi_i = nir_instr_as_intrinsic(hi);
   if (li->intrinsic != nir_intrinsic_load_preamble ||
       hi_i->intrinsic != nir_intrinsic_load_preamble ||
       li->def.bit_size != 32 || hi_i->def.bit_size != 32)
      return false;

   unsigned lo_base = nir_intrinsic_base(li) + 2 * alu->src[0].swizzle[0];
   unsigned hi_base = nir_intrinsic_base(hi_i) + 2 * alu->src[1].swizzle[0];
   if ((lo_base & 3) != 0 || hi_base != lo_base + 2 ||
       lo_base >= AGX_NUM_UNIFORMS ||
       !agx_instr_accepts_uniform(encoding, AGX_OPCODE_DEVICE_LOAD,
                                  0, lo_base, AGX_SIZE_64))
      return false;

   *lo_base_out = lo_base;
   return true;
}

static bool
pack_uses_are_load_bases(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *ui = nir_instr_as_intrinsic(nir_src_use_instr(use));
      if ((ui->intrinsic != nir_intrinsic_load_agx &&
           ui->intrinsic != nir_intrinsic_load_constant_agx) ||
          use != &ui->src[0])
         return false;
   }

   return true;
}

static bool
def_is_zero_half_uniform(const struct licm_estimate *est, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return true;

   /* Packing two 4-half-aligned adjacent 32-bit preamble words into a 64-bit
    * device-load base stays in uniform registers on AGX3C rather than occupying
    * GPRs, provided no pack of that same uniform pair in the function has a
    * non-load use that post-LICM CSE could merge into it. */
   unsigned lo_base;
   if (pack_preamble_pair_base(def, &lo_base, est->encoding) &&
       !BITSET_TEST(est->non_load_uniform_pair, lo_base / 4))
      return true;

   return false;
}

static unsigned
def_halves(const struct licm_estimate *est, nir_def *def)
{
   if (def_is_zero_half_uniform(est, def))
      return 0;

   /* Match RA (agx_calc_register_demand), which rounds live vector widths up
    * to powers of two for live-range splitting. */
   unsigned halves = def->num_components * DIV_ROUND_UP(def->bit_size, 16);
   return halves ? util_next_power_of_two(halves) : 0;
}

static bool
record_halves(nir_def *def, void *data)
{
   struct licm_estimate *est = data;
   unsigned halves = def_halves(est, def);
   est->halves[def->index] = MIN2(halves, UINT8_MAX);
   if (halves > 8)
      est->align = 16;
   return true;
}

static void
scan_shader_ra_props(struct licm_estimate *est, nir_function_impl *impl,
                     unsigned *file_limit)
{
   /* Any function with a loop sets any_cf in RA, reserving at least 1 half. */
   est->reserve = 1;
   est->align = 8;
   const bool check_ms_array =
      impl->function->shader->info.stage == MESA_SHADER_FRAGMENT &&
      !impl->function->is_preamble;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         unsigned lo_base;
         if (def && pack_preamble_pair_base(def, &lo_base, est->encoding) &&
             !pack_uses_are_load_bases(def))
            BITSET_SET(est->non_load_uniform_pair, lo_base / 4);

         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_read_invocation:
            case nir_intrinsic_quad_broadcast:
               est->reserve = MAX2(est->reserve, 4);
               break;
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_image_sparse_load:
               est->align = 16;
               FALLTHROUGH;
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_image_load:
               if (check_ms_array &&
                   nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS &&
                   nir_intrinsic_image_array(intr))
                  *file_limit = MIN2(*file_limit, 184u);
               break;
            default:
               break;
            }
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (est->encoding == AGX_ISA_ENCODING_AGX3C &&
                tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                tex->op != nir_texop_txs && tex->op != nir_texop_query_levels &&
                tex->op != nir_texop_texture_samples)
               est->reserve = MAX2(est->reserve, AGX3C_CEM_LOW_SCRATCH_END);

            if (check_ms_array && tex->sampler_dim == GLSL_SAMPLER_DIM_MS &&
                tex->is_array && tex->op != nir_texop_txs &&
                tex->op != nir_texop_query_levels &&
                tex->op != nir_texop_texture_samples)
               *file_limit = MIN2(*file_limit, 184u);

            if (tex->is_sparse)
               est->align = 16;

            if (tex->op == nir_texop_txd) {
               int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
               bool has_min =
                  nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0;
               if (ddx_idx >= 0 &&
                   2 * nir_tex_instr_src_size(tex, ddx_idx) +
                         (has_min ? 1 : 0) >
                      4)
                  est->align = 16;
            }
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         nir_foreach_def(instr, record_halves, est);
   }
}

static inline void
set_live(struct licm_estimate *est, unsigned index)
{
   if (!BITSET_TEST(est->live, index)) {
      BITSET_SET(est->live, index);
      est->live_halves += est->halves[index];
      if (est->touched)
         util_dynarray_append(est->touched, index);
   }
}

static bool
gen_src(nir_src *src, void *data)
{
   set_live(data, src->ssa->index);
   return true;
}

/* AGX3C RT-completion SCS loads keep a physical destination in agx_dce.c even
 * when unread, and RA keeps such unread destinations allocated from their
 * write through block exit. */
static bool
instr_is_scs_rt_completion(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_scs_register_agx:
      return (nir_intrinsic_flags(intr) & 8) != 0;
   case nir_intrinsic_load_scs_base_agx:
      return !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH) &&
             (nir_intrinsic_flags(intr) & 8) != 0;
   default:
      return false;
   }
}

/* Unread enter_query_agx writes a physical destination in RA that is freed
 * immediately after the instruction (agx_register_allocate.c). */
static bool
instr_is_enter_query(const nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_enter_query_agx;
}

static unsigned
block_peak_instrs(struct licm_estimate *est, nir_block *block,
                  struct u_sparse_bitset *sparse_live_out,
                  const BITSET_WORD *dense_live_out, nir_instr *const *instrs,
                  unsigned nr_instrs)
{
   const unsigned words = BITSET_WORDS(est->ssa_alloc);
   struct util_dynarray touched = UTIL_DYNARRAY_INIT;
   est->live_halves = 0;

   if (dense_live_out) {
      est->live_clean = false;
      est->touched = NULL;
      memcpy(est->live, dense_live_out, words * sizeof(BITSET_WORD));
      unsigned idx;
      BITSET_FOREACH_SET(idx, est->live, est->ssa_alloc)
         est->live_halves += est->halves[idx];
   } else {
      if (!est->live_clean) {
         memset(est->live, 0, words * sizeof(BITSET_WORD));
         est->live_clean = true;
      }
      est->touched = &touched;
      U_SPARSE_BITSET_FOREACH_SET(sparse_live_out, i) {
         BITSET_SET(est->live, i);
         est->live_halves += est->halves[i];
         util_dynarray_append(&touched, i);
      }
   }

   /* Unread RT-completion SCS loads stay live from their write to block exit;
    * seeding them at exit keeps them live through the reverse walk until
    * kill_def clears them at their defining instruction. */
   for (unsigned i = 0; i < nr_instrs; ++i) {
      nir_def *def = nir_instr_def(instrs[i]);
      if (def && nir_def_is_unused(def) && instr_is_scs_rt_completion(instrs[i]))
         set_live(est, def->index);
   }

   nir_if *following_if = nir_block_get_following_if(block);
   if (following_if)
      gen_src(&following_if->condition, est);

   unsigned peak = est->live_halves;

   for (unsigned i = nr_instrs; i-- > 0;) {
      nir_instr *instr = instrs[i];
      /* Results are written while the sources are still read. Also account for
       * unread enter_query_agx, whose destination is freed right after write. */
      unsigned dead_write = 0;
      nir_def *def = nir_instr_def(instr);
      if (def && !BITSET_TEST(est->live, def->index) &&
          instr_is_enter_query(instr))
         dead_write = est->halves[def->index];
      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_inputs; ++s)
            set_live(est, alu->src[s].src.ssa->index);
         break;
      }
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const unsigned num_srcs =
            nir_intrinsic_infos[intr->intrinsic].num_srcs;
         for (unsigned s = 0; s < num_srcs; ++s)
            set_live(est, intr->src[s].ssa->index);
         break;
      }
      case nir_instr_type_tex: {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         for (unsigned s = 0; s < tex->num_srcs; ++s)
            set_live(est, tex->src[s].src.ssa->index);
         break;
      }
      default:
         nir_foreach_src(instr, gen_src, est);
         break;
      }
      peak = MAX2(peak, est->live_halves + dead_write);
      if (def && BITSET_TEST(est->live, def->index)) {
         BITSET_CLEAR(est->live, def->index);
         est->live_halves -= est->halves[def->index];
      }
   }

   if (est->touched) {
      util_dynarray_foreach(&touched, unsigned, idx)
         BITSET_CLEAR(est->live, *idx);
      util_dynarray_fini(&touched);
      est->touched = NULL;
   }

   return peak;
}

enum licm_spec_mode {
   LICM_SPEC_NONE = 0,
   LICM_SPEC_ALL,
   LICM_SPEC_SFU_CHAIN,
   LICM_SPEC_CONST_LOAD_CHAIN,
   LICM_SPEC_AGX2_INTEGER,
};

struct licm_sim {
   struct sim_block *blocks;
   unsigned *def_block;
   nir_loop *loop;
   enum licm_spec_mode spec_mode;
   bool hoisted_non_const;
   bool hoisted_sfu;
   bool hoisted_const_load;
};

static bool
sim_defined_before_loop(nir_src *src, void *data)
{
   struct licm_sim *sim = data;
   nir_block *pre = nir_loop_predecessor_block(sim->loop);
   nir_block *def_blk = sim->blocks[sim->def_block[src->ssa->index]].block;
   return def_blk->index <= pre->index && nir_block_dominates(def_blk, pre);
}

/* Pure, non-faulting instructions safe to hoist out of unconditional direct
 * loop-body blocks that do not dominate the loop exit (such as the body of a
 * top-tested loop after `if (exit) break`). Never hoists regular memory loads,
 * textures, derefs, integer divisions, or subgroup/lane-dependent ops. */
static bool
agx_licm_can_speculate(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         return false;
      default:
         return true;
      }
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      if (!info->has_dest || !nir_intrinsic_can_reorder(intr))
         return false;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
         return true;
      default:
         if (info->flags & (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP))
            return false;
         return nir_intrinsic_has_access(intr) &&
                (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE);
      }
   }

   default:
      return false;
   }
}

static bool
block_is_direct_loop_body(const nir_block *block, const nir_loop *loop)
{
   return block->cf_node.parent == &loop->cf_node;
}

/* These instructions are safe to execute even when the loop exits before
 * its first iteration. Keep conditional arithmetic in its original branch.
 */
static bool
agx2_integer_invariant(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_id:
         return true;
      default:
         return false;
      }
   }
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_mov:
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
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
   case nir_op_bitfield_insert:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_imadshl_agx:
   case nir_op_extr_agx:
      return true;
   default:
      return false;
   }
}

static bool
loop_preheader_is_reachable(nir_loop *loop)
{
   nir_block *pre = nir_loop_predecessor_block(loop);
   return pre && !nir_block_ends_in_jump(pre) && !nir_block_is_unreachable(pre);
}

static bool
src_dominates_block(nir_src *src, void *data)
{
   nir_block *target = data;
   return nir_block_dominates(nir_def_block(src->ssa), target);
}

static bool
instr_safe_for_licm_hoist(nir_instr *instr, nir_loop *loop)
{
   if (!loop_preheader_is_reachable(loop) ||
       nir_block_is_unreachable(instr->block))
      return false;
   nir_block *pre = nir_loop_predecessor_block(loop);
   return nir_foreach_src(instr, src_dominates_block, pre);
}

static bool
agx2_integer_licm_filter(nir_instr *instr, nir_loop *loop, bool dominates_exit)
{
   if (!instr_safe_for_licm_hoist(instr, loop))
      return false;
   return block_is_direct_loop_body(instr->block, loop) &&
          agx2_integer_invariant(instr);
}

static nir_block *
instr_current_block(nir_instr *instr, const struct licm_sim *sim)
{
   if (!sim)
      return instr->block;
   nir_def *def = nir_instr_def(instr);
   return def ? sim->blocks[sim->def_block[def->index]].block : instr->block;
}

static bool
loop_has_terminate(nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_terminate ||
              nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_terminate_if))
            return true;
      }
   }
   return false;
}

static bool
alu_is_expensive_sfu(nir_op op)
{
   switch (op) {
   case nir_op_fsinc_agx3:
   case nir_op_fsin_agx:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fpow:
      return true;
   default:
      return false;
   }
}

/* Scalar FP / range-reduction / select ops that participate in finishing a
 * lowered transcendental (such as sin/cos range reduction and small-angle
 * clamp). Excluding integer address math prevents unrelated offset chains from
 * being pulled into the SFU subgraph. */
static bool
alu_is_sfu_consumer_op(nir_op op)
{
   if (alu_is_expensive_sfu(op))
      return true;
   switch (op) {
   case nir_op_fmul:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_bcsel:
   case nir_op_ixor:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_inot:
   case nir_op_ieq:
   case nir_op_ine:
      return true;
   default:
      return false;
   }
}

static bool
instr_fed_by_sfu(nir_instr *instr, nir_loop *loop, nir_block *pre,
                 const struct licm_sim *sim, unsigned depth)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu_is_expensive_sfu(alu->op))
      return true;
   if (depth == 0 || !alu_is_sfu_consumer_op(alu->op))
      return false;

   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
      nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
      nir_block *sb = instr_current_block(si, sim);
      if ((block_is_direct_loop_body(sb, loop) || sb == pre) &&
          instr_fed_by_sfu(si, loop, pre, sim, depth - 1))
         return true;
   }
   return false;
}

static bool
def_feeds_sfu_chain(nir_def *def, nir_loop *loop, nir_block *pre,
                    const struct licm_sim *sim, unsigned depth)
{
   if (depth == 0)
      return false;

   nir_foreach_use(u, def) {
      nir_instr *ui = nir_src_use_instr(u);
      nir_block *ub = instr_current_block(ui, sim);
      if (!block_is_direct_loop_body(ub, loop) || ui->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *ualu = nir_instr_as_alu(ui);
      if (alu_is_expensive_sfu(ualu->op))
         return true;
      if (alu_is_sfu_consumer_op(ualu->op) &&
          instr_fed_by_sfu(ui, loop, pre, sim, 6))
         return true;
      if (agx_licm_can_speculate(ui) &&
          def_feeds_sfu_chain(&ualu->def, loop, pre, sim, depth - 1))
         return true;
   }
   return false;
}

/* True if `instr` belongs to a loop-invariant transcendental (SFU) subgraph in
 * a direct body block of `loop` (either an SFU op, its backward operand slice,
 * or its scalar FP / range-reduction consumers and their sibling predicates). */
static bool
instr_in_direct_sfu_chain(nir_instr *instr, nir_loop *loop,
                          const struct licm_sim *sim)
{
   nir_block *blk = instr_current_block(instr, sim);
   if (!block_is_direct_loop_body(blk, loop) ||
       !agx_licm_can_speculate(instr) || loop_has_terminate(loop))
      return false;

   if (instr->type == nir_instr_type_alu &&
       alu_is_expensive_sfu(nir_instr_as_alu(instr)->op))
      return true;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (instr_fed_by_sfu(instr, loop, pre, sim, 6))
      return true;

   nir_def *def = nir_instr_def(instr);
   return def && def_feeds_sfu_chain(def, loop, pre, sim, 16);
}

static bool
loop_has_direct_body_sfu(nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (block->cf_node.parent->type != nir_cf_node_loop)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             alu_is_expensive_sfu(nir_instr_as_alu(instr)->op))
            return true;
      }
   }
   return false;
}

static bool
agx_licm_filter_all(nir_instr *instr, nir_loop *loop, bool dominates_exit)
{
   if (!instr_safe_for_licm_hoist(instr, loop))
      return false;
   if (dominates_exit)
      return true;
   return block_is_direct_loop_body(instr->block, loop) &&
          agx_licm_can_speculate(instr) && !loop_has_terminate(loop);
}

static bool
instr_is_speculatable_const_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_global_constant ||
       !nir_intrinsic_can_reorder(intr))
      return false;
   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   return (access & ACCESS_CAN_SPECULATE) &&
          !(access & (ACCESS_BUFFER_DESCRIPTOR_AGX | ACCESS_BUFFER_BINDING_AGX));
}

static bool
def_feeds_const_load_chain(nir_def *def, nir_loop *loop,
                           const struct licm_sim *sim, unsigned depth)
{
   if (depth == 0)
      return false;

   nir_foreach_use(u, def) {
      nir_instr *ui = nir_src_use_instr(u);
      nir_block *ub = instr_current_block(ui, sim);
      if (!block_is_direct_loop_body(ub, loop))
         continue;
      if (instr_is_speculatable_const_load(ui))
         return true;
      nir_def *udef = nir_instr_def(ui);
      if (udef && agx_licm_can_speculate(ui) &&
          def_feeds_const_load_chain(udef, loop, sim, depth - 1))
         return true;
   }
   return false;
}

static bool
instr_in_direct_const_load_chain(nir_instr *instr, nir_loop *loop,
                                 const struct licm_sim *sim)
{
   nir_block *blk = instr_current_block(instr, sim);
   if (!block_is_direct_loop_body(blk, loop) ||
       !agx_licm_can_speculate(instr) || loop_has_terminate(loop))
      return false;

   if (instr_is_speculatable_const_load(instr))
      return true;

   nir_def *def = nir_instr_def(instr);
   return def && def_feeds_const_load_chain(def, loop, sim, 16);
}

static bool
loop_has_direct_body_const_load(nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (block->cf_node.parent->type != nir_cf_node_loop)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr_is_speculatable_const_load(instr))
            return true;
      }
   }
   return false;
}

static bool
cf_list_has_direct_body_const_load(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         if (loop_has_direct_body_const_load(nir_cf_node_as_loop(node)))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_direct_body_const_load(&nif->then_list) ||
             cf_list_has_direct_body_const_load(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
shader_has_direct_body_const_load(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      if (cf_list_has_direct_body_const_load(&impl->body))
         return true;
   }
   return false;
}

static bool
agx_licm_filter_const_load(nir_instr *instr, nir_loop *loop,
                           bool dominates_exit)
{
   if (!instr_safe_for_licm_hoist(instr, loop))
      return false;
   if (dominates_exit)
      return true;
   return instr_in_direct_const_load_chain(instr, loop, NULL);
}

static bool
agx_licm_filter_sfu(nir_instr *instr, nir_loop *loop, bool dominates_exit)
{
   if (!instr_safe_for_licm_hoist(instr, loop))
      return false;
   if (dominates_exit)
      return true;
   return instr_in_direct_sfu_chain(instr, loop, NULL);
}

/* Mirror nir_opt_licm's invariance predicate for the selected spec_mode */
static bool
sim_instr_invariant(nir_instr *instr, struct licm_sim *sim, bool dom_exit,
                    bool direct_body)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_intrinsic:
      if (!nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr)))
         return false;
      FALLTHROUGH;

   case nir_instr_type_alu:
   case nir_instr_type_tex:
   case nir_instr_type_deref:
      if (!nir_foreach_src(instr, sim_defined_before_loop, sim))
         return false;
      if (sim->spec_mode == LICM_SPEC_AGX2_INTEGER)
         return direct_body && agx2_integer_invariant(instr);
      if (dom_exit)
         return true;
      if (sim->spec_mode == LICM_SPEC_ALL)
         return direct_body && agx_licm_can_speculate(instr);
      if (sim->spec_mode == LICM_SPEC_SFU_CHAIN)
         return direct_body && instr_in_direct_sfu_chain(instr, sim->loop, sim);
      if (sim->spec_mode == LICM_SPEC_CONST_LOAD_CHAIN)
         return direct_body &&
                instr_in_direct_const_load_chain(instr, sim->loop, sim);
      return false;

   default:
      return false;
   }
}

static bool
loop_hoists(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || !loop_preheader_is_reachable(loop))
      return false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_ends_in_return_or_halt(block))
         return false;

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_terminate ||
              nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_terminate_if))
            return false;
      }
   }

   return true;
}

static bool
sim_visit_block(nir_block *block, struct licm_sim *sim, bool dom_exit,
                bool direct_body)
{
   struct sim_block *src = &sim->blocks[block->index];
   struct sim_block *dst =
      &sim->blocks[nir_loop_predecessor_block(sim->loop)->index];
   unsigned nr = util_dynarray_num_elements(&src->instrs, nir_instr *);
   nir_instr **data = util_dynarray_begin(&src->instrs);
   unsigned kept = 0;
   bool progress = false;

   for (unsigned i = 0; i < nr; ++i) {
      nir_instr *instr = data[i];
      if (sim_instr_invariant(instr, sim, dom_exit, direct_body)) {
         util_dynarray_append(&dst->instrs, instr);
         nir_def *def = nir_instr_def(instr);
         if (def)
            sim->def_block[def->index] = dst->block->index;
         if (instr->type != nir_instr_type_load_const &&
             instr->type != nir_instr_type_undef) {
            sim->hoisted_non_const = true;
            if (instr->type == nir_instr_type_alu &&
                alu_is_expensive_sfu(nir_instr_as_alu(instr)->op))
               sim->hoisted_sfu = true;
            if (instr_is_speculatable_const_load(instr))
               sim->hoisted_const_load = true;
         }
         progress = true;
      } else {
         data[kept++] = instr;
      }
   }

   src->instrs.size = kept * sizeof(nir_instr *);
   return progress;
}

/* Mirror nir_opt_licm's bottom-up CF traversal verbatim */
static bool
sim_visit_cf_list(struct exec_list *list, struct licm_sim *sim)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_cf_node *next = nir_cf_node_next(node);
         bool optimize_loop = false;

         if (next && next->type == nir_cf_node_loop) {
            nir_loop *inner_loop = nir_cf_node_as_loop(next);
            optimize_loop = loop_hoists(inner_loop);
            if (optimize_loop) {
               nir_loop *outer_loop = sim->loop;
               sim->loop = inner_loop;
               progress |= sim_visit_cf_list(&inner_loop->body, sim);
               progress |= sim_visit_cf_list(&inner_loop->continue_list, sim);
               sim->loop = outer_loop;
            }
         }

         nir_block *block = nir_cf_node_as_block(node);
         if (sim->loop && !nir_block_is_unreachable(block)) {
            const bool dom_exit =
               nir_block_dominates(block, nir_loop_successor_block(sim->loop));
            if (dom_exit || sim->spec_mode != LICM_SPEC_NONE) {
               const bool direct_body =
                  block_is_direct_loop_body(block, sim->loop);
               progress |=
                  sim_visit_block(block, sim, dom_exit, direct_body);
            }
         }

         if (next && next->type == nir_cf_node_loop && !optimize_loop) {
            nir_loop *loop = nir_cf_node_as_loop(next);
            progress |= sim_visit_cf_list(&loop->body, sim);
            progress |= sim_visit_cf_list(&loop->continue_list, sim);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= sim_visit_cf_list(&nif->then_list, sim);
         progress |= sim_visit_cf_list(&nif->else_list, sim);
         break;
      }
      case nir_cf_node_loop:
         break;
      case nir_cf_node_function:
         UNREACHABLE("Unsupported cf_node type");
      }
   }

   return progress;
}

static bool
sim_sparse_kill_def(nir_def *def, void *live)
{
   u_sparse_bitset_clear(live, def->index);
   return true;
}

static bool
sim_sparse_gen_src(nir_src *src, void *live)
{
   u_sparse_bitset_set(live, src->ssa->index);
   return true;
}

static void
compute_sim_liveness_sparse(nir_function_impl *impl, struct sim_block *blocks,
                            void *mem_ctx)
{
   nir_block_worklist worklist;
   nir_block_worklist_init(&worklist, impl->num_blocks, NULL);

   nir_foreach_block(block, impl) {
      u_sparse_bitset_init(&blocks[block->index].sparse_live_out,
                           impl->ssa_alloc, mem_ctx);
      nir_block_worklist_push_head(&worklist, block);
   }

   while (!nir_block_worklist_is_empty(&worklist)) {
      nir_block *block = nir_block_worklist_pop_head(&worklist);
      struct sim_block *sb = &blocks[block->index];
      struct u_sparse_bitset live;
      u_sparse_bitset_dup_with_ctx(&live, &sb->sparse_live_out, mem_ctx);

      nir_if *following_if = nir_block_get_following_if(block);
      if (following_if)
         sim_sparse_gen_src(&following_if->condition, &live);

      unsigned nr = util_dynarray_num_elements(&sb->instrs, nir_instr *);
      nir_instr *const *instrs = util_dynarray_begin(&sb->instrs);
      for (unsigned i = nr; i-- > 0;) {
         nir_foreach_def(instrs[i], sim_sparse_kill_def, &live);
         nir_foreach_src(instrs[i], sim_sparse_gen_src, &live);
      }

      nir_foreach_phi(phi, block)
         u_sparse_bitset_clear(&live, phi->def.index);

      nir_foreach_pred(pred, block) {
         struct u_sparse_bitset *out = &blocks[pred->index].sparse_live_out;
         bool changed = u_sparse_bitset_merge(out, &live);

         nir_foreach_phi(phi, block) {
            nir_foreach_phi_src(src, phi) {
               if (src->pred == pred) {
                  const unsigned idx = src->src.ssa->index;
                  if (!u_sparse_bitset_test(out, idx)) {
                     u_sparse_bitset_set(out, idx);
                     changed = true;
                  }
                  break;
               }
            }
         }

         if (changed)
            nir_block_worklist_push_tail(&worklist, pred);
      }

      u_sparse_bitset_free(&live);
   }

   nir_block_worklist_fini(&worklist);
}

struct sim_gen_kill_ctx {
   BITSET_WORD *gen;
   BITSET_WORD *kill;
};

static bool
sim_kill_def(nir_def *def, void *data)
{
   struct sim_gen_kill_ctx *gk = data;
   BITSET_CLEAR(gk->gen, def->index);
   BITSET_SET(gk->kill, def->index);
   return true;
}

static bool
sim_gen_src(nir_src *src, void *data)
{
   struct sim_gen_kill_ctx *gk = data;
   BITSET_SET(gk->gen, src->ssa->index);
   BITSET_CLEAR(gk->kill, src->ssa->index);
   return true;
}

static void
compute_sim_liveness(nir_function_impl *impl, struct sim_block *blocks,
                     void *mem_ctx)
{
   const unsigned words = BITSET_WORDS(impl->ssa_alloc);
   const uint64_t total = (uint64_t)impl->num_blocks * words;

   /* Match agx_liveness.c's cap on the total words in each bitset table. */
   if (total > 262144) {
      compute_sim_liveness_sparse(impl, blocks, mem_ctx);
      return;
   }

   BITSET_WORD *slab =
      rzalloc_array(mem_ctx, BITSET_WORD, 4 * total + words);
   bool *has_phi = rzalloc_array(mem_ctx, bool, impl->num_blocks);
   if (!slab || !has_phi) {
      ralloc_free(slab);
      ralloc_free(has_phi);
      compute_sim_liveness_sparse(impl, blocks, mem_ctx);
      return;
   }

   BITSET_WORD *gen = slab;
   BITSET_WORD *kill = gen + total;
   BITSET_WORD *live_in = kill + total;
   BITSET_WORD *live_out = live_in + total;
   BITSET_WORD *tmp = live_out + total;

   nir_block_worklist worklist;
   nir_block_worklist_init(&worklist, impl->num_blocks, NULL);

   nir_foreach_block(block, impl) {
      const unsigned b = block->index;
      struct sim_block *sb = &blocks[b];
      sb->dense_live_out = live_out + (size_t)b * words;

      struct sim_gen_kill_ctx gk = {
         .gen = gen + (size_t)b * words,
         .kill = kill + (size_t)b * words,
      };
      nir_if *following_if = nir_block_get_following_if(block);
      if (following_if)
         sim_gen_src(&following_if->condition, &gk);

      unsigned nr = util_dynarray_num_elements(&sb->instrs, nir_instr *);
      nir_instr *const *instrs = util_dynarray_begin(&sb->instrs);
      for (unsigned i = nr; i-- > 0;) {
         nir_foreach_def(instrs[i], sim_kill_def, &gk);
         nir_foreach_src(instrs[i], sim_gen_src, &gk);
      }

      nir_foreach_phi(phi, block) {
         has_phi[b] = true;
         break;
      }

      nir_block_worklist_push_head(&worklist, block);
   }

   while (!nir_block_worklist_is_empty(&worklist)) {
      nir_block *block = nir_block_worklist_pop_head(&worklist);
      const unsigned b = block->index;
      const BITSET_WORD *gb = gen + (size_t)b * words;
      const BITSET_WORD *kb = kill + (size_t)b * words;
      BITSET_WORD *in_b = live_in + (size_t)b * words;
      const BITSET_WORD *out_b = blocks[b].dense_live_out;

      for (unsigned w = 0; w < words; ++w)
         in_b[w] = (out_b[w] & ~kb[w]) | gb[w];

      const BITSET_WORD *prop = in_b;
      if (has_phi[b]) {
         memcpy(tmp, in_b, words * sizeof(BITSET_WORD));
         nir_foreach_phi(phi, block)
            BITSET_CLEAR(tmp, phi->def.index);
         prop = tmp;
      }

      nir_foreach_pred(pred, block) {
         BITSET_WORD *out_p = blocks[pred->index].dense_live_out;
         bool changed = false;

         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD old = out_p[w];
            BITSET_WORD nw = old | prop[w];
            if (nw != old) {
               out_p[w] = nw;
               changed = true;
            }
         }

         if (has_phi[b]) {
            nir_foreach_phi(phi, block) {
               nir_foreach_phi_src(src, phi) {
                  if (src->pred == pred) {
                     const unsigned idx = src->src.ssa->index;
                     if (!BITSET_TEST(out_p, idx)) {
                        BITSET_SET(out_p, idx);
                        changed = true;
                     }
                     break;
                  }
               }
            }
         }

         if (changed)
            nir_block_worklist_push_tail(&worklist, pred);
      }
   }

   nir_block_worklist_fini(&worklist);
   ralloc_free(has_phi);
}

static bool
demand_fits(const struct licm_estimate *est, unsigned base_peak,
            unsigned post_peak, unsigned file_limit)
{
   if (post_peak <= base_peak)
      return true;

   unsigned limit = ROUND_DOWN_TO(MIN2(file_limit, 256u), est->align);
   unsigned base_demand = ALIGN_POT(base_peak + est->reserve, est->align);
   unsigned post_demand = ALIGN_POT(post_peak + est->reserve, est->align);
   if (base_demand > limit || post_demand > limit)
      return false;

   unsigned occ_max =
      ROUND_DOWN_TO(agx_occupancy_for_register_count(base_demand).max_registers,
                    est->align);
   return post_demand <= occ_max;
}

static bool
loops_fit(const struct licm_estimate *est, const unsigned *base_peaks,
          const unsigned *post_peaks, struct exec_list *list, unsigned budget)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!loops_fit(est, base_peaks, post_peaks, &nif->then_list, budget) ||
             !loops_fit(est, base_peaks, post_peaks, &nif->else_list, budget))
            return false;
         break;
      }

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned loop_base = 0, loop_post = 0;
         nir_foreach_block_in_cf_node(block, &loop->cf_node) {
            loop_base = MAX2(loop_base, base_peaks[block->index]);
            loop_post = MAX2(loop_post, post_peaks[block->index]);
         }

         if (!demand_fits(est, loop_base, loop_post, budget))
            return false;

         if (!loops_fit(est, base_peaks, post_peaks, &loop->body, budget) ||
             !loops_fit(est, base_peaks, post_peaks, &loop->continue_list,
                        budget))
            return false;
         break;
      }

      default:
         break;
      }
   }

   return true;
}

static bool
cf_list_has_loop(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop(&nif->then_list) ||
             cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
def_outside_loop(nir_def *def, const nir_loop *loop)
{
   for (const nir_cf_node *node = nir_def_block(def)->cf_node.parent; node;
        node = node->parent) {
      if (node == &loop->cf_node)
         return false;
   }
   return true;
}

#define AGX_MAX_REASSOC_EQ_HOISTS_PER_LOOP 4

static bool
reassociate_eq_in_block(nir_builder *b, nir_block *block,
                        nir_loop *loop, unsigned *hoisted_in_loop)
{
   if (nir_block_is_unreachable(block))
      return false;

   bool progress = false;
   nir_block *pre = nir_loop_predecessor_block(loop);
   const bool top_level = block->cf_node.parent == &loop->cf_node;

   nir_foreach_instr_safe(instr, block) {
      if (*hoisted_in_loop >= AGX_MAX_REASSOC_EQ_HOISTS_PER_LOOP)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if ((alu->op != nir_op_ieq && alu->op != nir_op_ine) ||
          alu->def.num_components != 1)
         continue;

      const unsigned bit_size = alu->src[0].src.ssa->bit_size;
      if (bit_size != 16 && bit_size != 32)
         continue;

      for (unsigned s = 0; s < 2; ++s) {
         nir_def *lhs = alu->src[s].src.ssa;
         nir_def *inv = alu->src[1 - s].src.ssa;
         if (lhs->num_components != 1 || alu->src[s].swizzle[0] != 0 ||
             inv->num_components != 1 || alu->src[1 - s].swizzle[0] != 0 ||
             nir_def_is_const(inv) || !def_outside_loop(inv, loop) ||
             def_outside_loop(lhs, loop) || !list_is_singular(&lhs->uses))
            continue;

         nir_instr *lhs_instr = nir_def_instr(lhs);
         if (lhs_instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *add = nir_instr_as_alu(lhs_instr);
         if (add->op != nir_op_iadd || add->def.num_components != 1 ||
             add->def.bit_size != bit_size)
            continue;

         int const_idx = -1;
         if (nir_src_is_const(add->src[0].src) &&
             !nir_src_is_const(add->src[1].src))
            const_idx = 0;
         else if (nir_src_is_const(add->src[1].src) &&
                  !nir_src_is_const(add->src[0].src))
            const_idx = 1;
         if (const_idx < 0)
            continue;

         const uint64_t c = nir_src_comp_as_uint(add->src[const_idx].src,
                                                 add->src[const_idx].swizzle[0]);
         if (c == 0)
            continue;

         const uint64_t neg_c =
            (uint64_t)(-(int64_t)c) & BITFIELD64_MASK(bit_size);
         /* Top-tested loops place their body after `if (exit) break`, so the
          * body block does not dominate the loop successor and nir_opt_licm
          * will not visit it. Integer addition cannot trap and `inv` is
          * defined outside the loop, so materialize `inv - C` directly in the
          * preheader for unconditional loop-body blocks (bounded per loop to
          * keep live-through register demand small). */
         if (top_level && loop_preheader_is_reachable(loop) &&
             nir_block_dominates(nir_def_block(inv), pre)) {
            b->cursor = nir_after_block_before_jump(pre);
            (*hoisted_in_loop)++;
         } else {
            b->cursor = nir_before_instr(&alu->instr);
         }
         nir_def *adj = nir_iadd_imm(b, inv, neg_c);

         nir_src_rewrite(&alu->src[s].src, add->src[1 - const_idx].src.ssa);
         alu->src[s].swizzle[0] = add->src[1 - const_idx].swizzle[0];
         nir_src_rewrite(&alu->src[1 - s].src, adj);
         alu->src[1 - s].swizzle[0] = 0;
         nir_instr_remove(&add->instr);
         progress = true;
         break;
      }
   }

   return progress;
}

static bool
reassociate_eq_in_cf_list(nir_builder *b, struct exec_list *list,
                          nir_loop *loop, unsigned *hoisted_in_loop)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (loop)
            progress |= reassociate_eq_in_block(b, nir_cf_node_as_block(node),
                                                loop, hoisted_in_loop);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= reassociate_eq_in_cf_list(b, &nif->then_list, loop,
                                               hoisted_in_loop);
         progress |= reassociate_eq_in_cf_list(b, &nif->else_list, loop,
                                               hoisted_in_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *inner = nir_cf_node_as_loop(node);
         if (!loop_preheader_is_reachable(inner))
            break;
         unsigned inner_hoists = 0;
         progress |=
            reassociate_eq_in_cf_list(b, &inner->body, inner, &inner_hoists);
         progress |= reassociate_eq_in_cf_list(b, &inner->continue_list, inner,
                                               &inner_hoists);
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

/*
 * Reassociate loop-variant constant-offset equality comparisons against a
 * loop-invariant value so the constant adjustment becomes loop-invariant:
 *
 *    (x + C) == inv  <==>  x == (inv - C)
 *    (x + C) != inv  <==>  x != (inv - C)
 *
 * Modular two's-complement equality holds for all bit patterns with no
 * overflow preconditions. For unconditional loop-body blocks the pure integer
 * adjustment `inv - C` is placed directly in the loop preheader (bounded per
 * loop), since top-tested loop bodies sit after `if (exit) break` and do not
 * dominate the loop successor visited by nir_opt_licm.
 */
bool
agx_nir_reassociate_loop_invariant_eq(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      unsigned top_hoists = 0;
      if (reassociate_eq_in_cf_list(&b, &impl->body, NULL, &top_hoists)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

#define AGX_MAX_REASSOC_FMA_HOISTS_PER_LOOP 16

static bool
fma_reassoc_allowed_for_shader(const nir_shader *shader, unsigned bit_size)
{
   if (bit_size != 16 && bit_size != 32)
      return false;

   unsigned mode = shader->info.float_controls_execution_mode;
   if (nir_is_rounding_mode_rtz(mode, bit_size) ||
       nir_is_denorm_preserve(mode, bit_size) ||
       nir_is_denorm_flush_to_zero(mode, bit_size))
      return false;

   return true;
}

static bool
alu_allows_fma_reassoc(const nir_alu_instr *alu)
{
   return alu->def.num_components == 1 &&
          (alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan)) == 0;
}

static bool
src_invariant_for_preheader(const nir_alu_src *src, const nir_loop *loop,
                            nir_block *pre)
{
   if (nir_src_is_const(src->src))
      return true;
   return def_outside_loop(src->src.ssa, loop) &&
          nir_block_dominates(nir_def_block(src->src.ssa), pre);
}

static nir_def *
materialize_scalar_in_preheader(nir_builder *b, const nir_alu_src *src,
                                unsigned bit_size)
{
   if (nir_src_is_const(src->src)) {
      uint64_t raw = nir_src_comp_as_uint(src->src, src->swizzle[0]);
      return nir_imm_intN_t(b, raw, bit_size);
   }
   if (src->src.ssa->num_components == 1 && src->swizzle[0] == 0)
      return src->src.ssa;
   return nir_channel(b, src->src.ssa, src->swizzle[0]);
}

static bool
match_loop_affine_inner(nir_alu_instr *inner, const nir_loop *loop,
                        nir_block *pre, const nir_alu_src **var_out,
                        const nir_alu_src **scale_out,
                        const nir_alu_src **bias_a_out,
                        const nir_alu_src **bias_b_out)
{
   if (!alu_allows_fma_reassoc(inner))
      return false;

   if (inner->op == nir_op_fadd) {
      bool inv0 = src_invariant_for_preheader(&inner->src[0], loop, pre);
      bool inv1 = src_invariant_for_preheader(&inner->src[1], loop, pre);
      if (inv0 == inv1)
         return false;

      unsigned inv_idx = inv0 ? 0 : 1;
      unsigned var_idx = 1 - inv_idx;

      /* Do not steal fadd from a single-use fuseable fmul: breaking
       * fadd(fmul(a, b), invA) -> ffma leaves fmul unfused and saves
       * zero instructions inside the loop while adding preheader ops. */
      nir_def *var_def = inner->src[var_idx].src.ssa;
      if (nir_def_is_alu(var_def) &&
          nir_def_as_alu(var_def)->op == nir_op_fmul &&
          list_is_singular(&var_def->uses) &&
          alu_allows_fma_reassoc(nir_def_as_alu(var_def)))
         return false;

      *var_out = &inner->src[var_idx];
      *scale_out = NULL;
      *bias_a_out = &inner->src[inv_idx];
      *bias_b_out = NULL;
      return true;
   }

   if (inner->op == nir_op_ffma) {
      bool inv0 = src_invariant_for_preheader(&inner->src[0], loop, pre);
      bool inv1 = src_invariant_for_preheader(&inner->src[1], loop, pre);
      bool inv2 = src_invariant_for_preheader(&inner->src[2], loop, pre);

      /* Fully loop-invariant ffma belongs to regular LICM. */
      if (inv0 && inv1 && inv2)
         return false;

      /* ffma(invA, invB, X) acts as X + (invA * invB). */
      if (inv0 && inv1 && !inv2) {
         *var_out = &inner->src[2];
         *scale_out = NULL;
         *bias_a_out = &inner->src[0];
         *bias_b_out = &inner->src[1];
         return true;
      }

      /* ffma(X, invA, invB) is an affine function of X. Skip loop-carried phi
       * accumulators and chained loop-body ffma recurrences
       * acc = ffma(acc, k_i, b_i) so multi-step recurrences are not collapsed
       * into deep factor products that risk fp32 overflow or underflow. */
      if (inv2 && inv0 != inv1) {
         unsigned inv_idx = inv0 ? 0 : 1;
         unsigned var_idx = 1 - inv_idx;
         nir_def *var_def = inner->src[var_idx].src.ssa;
         nir_instr *var_instr = nir_def_instr(var_def);
         if (var_instr->type == nir_instr_type_phi ||
             (var_instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(var_instr)->op == nir_op_ffma &&
              !def_outside_loop(var_def, loop)))
            return false;
         *var_out = &inner->src[var_idx];
         *scale_out = &inner->src[inv_idx];
         *bias_a_out = &inner->src[2];
         *bias_b_out = NULL;
         return true;
      }
   }

   return false;
}

/* True when `def` is a compile-time constant or preamble/uniform value (so
 * combining it in a loop preheader does not allocate a live-through GPR).
 * Deliberately excludes convergent memory loads (e.g. load_global with a
 * uniform address), which still occupy GPRs until/unless promoted. */
static bool
def_is_uniform_or_const(const nir_def *def, unsigned depth)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      return op == nir_intrinsic_load_preamble ||
             op == nir_intrinsic_load_uniform ||
             op == nir_intrinsic_load_push_constant;
   }
   if (instr->type == nir_instr_type_alu && depth < 3) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; ++i) {
         if (!def_is_uniform_or_const(alu->src[i].src.ssa, depth + 1))
            return false;
      }
      return true;
   }
   return false;
}

static bool
try_reassoc_affine_inner(nir_builder *b, nir_alu_instr *inner, nir_loop *loop,
                         nir_block *pre, unsigned *hoisted_in_loop)
{
   const unsigned bit_size = inner->def.bit_size;
   if (!fma_reassoc_allowed_for_shader(b->shader, bit_size))
      return false;

   const nir_alu_src *var_src = NULL;
   const nir_alu_src *scale_src = NULL;
   const nir_alu_src *bias_a = NULL;
   const nir_alu_src *bias_b = NULL;
   if (!match_loop_affine_inner(inner, loop, pre, &var_src, &scale_src,
                                &bias_a, &bias_b))
      return false;

   nir_alu_instr *users[4];
   unsigned user_slot[4];
   unsigned n_users = 0;
   const unsigned max_users = scale_src ? 3 : 4;

   nir_foreach_use_including_if(use, &inner->def) {
      if (nir_src_is_if(use) || n_users >= max_users)
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type != nir_instr_type_alu ||
          def_outside_loop(&nir_instr_as_alu(ui)->def, loop))
         return false;

      nir_alu_instr *ua = nir_instr_as_alu(ui);
      if ((ua->op != nir_op_ffma && ua->op != nir_op_fmul) ||
          ua->def.bit_size != bit_size || !alu_allows_fma_reassoc(ua))
         return false;
      if (ua->op == nir_op_ffma &&
          !src_invariant_for_preheader(&ua->src[2], loop, pre))
         return false;

      /* Require inner to appear in exactly one multiply operand with swizzle 0
       * and the other multiply operand to be loop-invariant. */
      int slot = -1;
      for (unsigned s = 0; s < 2; ++s) {
         if (&ua->src[s].src == use) {
            if (slot >= 0 || ua->src[s].swizzle[0] != 0)
               return false;
            slot = (int)s;
         }
      }
      if (slot < 0)
         return false;
      const nir_alu_src *invB_src = &ua->src[1 - slot];
      if (!src_invariant_for_preheader(invB_src, loop, pre))
         return false;

      /* Do not rewrite if the same user appears twice (inner * inner). */
      for (unsigned k = 0; k < n_users; ++k) {
         if (users[k] == ua)
            return false;
      }
      users[n_users] = ua;
      user_slot[n_users] = (unsigned)slot;
      n_users++;
   }

   if (n_users == 0 ||
       *hoisted_in_loop + n_users > AGX_MAX_REASSOC_FMA_HOISTS_PER_LOOP)
      return false;

   /* Keep live-through pressure bounded and avoid collapsing recurrences:
    * 1. For scaled affine chains ffma(X, invA, invB) -> ffma/fmul, require
    *    every scale factor to be constant/uniform/preamble so uniform
    *    registers absorb the products.
    * 2. Require that hoisting the new preheader bias(es) does not increase
    *    live-through GPR values across the loop (added_gpr <= freed_gpr). */
   if (scale_src) {
      if (!def_is_uniform_or_const(scale_src->src.ssa, 0))
         return false;
      for (unsigned k = 0; k < n_users; ++k) {
         if (!def_is_uniform_or_const(
                users[k]->src[1 - user_slot[k]].src.ssa, 0))
            return false;
      }
   }

   {
      bool bias_a_uni = def_is_uniform_or_const(bias_a->src.ssa, 0);
      bool bias_b_uni =
         !bias_b || def_is_uniform_or_const(bias_b->src.ssa, 0);
      bool inner_bias_uni = bias_a_uni && bias_b_uni;
      unsigned freed_gpr = 0;
      if (!bias_a_uni && list_is_singular(&bias_a->src.ssa->uses))
         freed_gpr++;
      if (bias_b && !bias_b_uni && bias_b->src.ssa != bias_a->src.ssa &&
          list_is_singular(&bias_b->src.ssa->uses))
         freed_gpr++;

      unsigned added_gpr = 0;
      for (unsigned k = 0; k < n_users; ++k) {
         nir_alu_instr *ua = users[k];
         bool invB_uni =
            def_is_uniform_or_const(ua->src[1 - user_slot[k]].src.ssa, 0);
         bool invC_uni =
            ua->op != nir_op_ffma ||
            def_is_uniform_or_const(ua->src[2].src.ssa, 0);
         if (ua->op == nir_op_ffma && !invC_uni &&
             list_is_singular(&ua->src[2].src.ssa->uses))
            freed_gpr++;
         if (!(inner_bias_uni && invB_uni && invC_uni))
            added_gpr++;
      }
      if (added_gpr > freed_gpr)
         return false;
   }

   b->cursor = nir_after_block_before_jump(pre);
   nir_def *inv_bias_inner =
      materialize_scalar_in_preheader(b, bias_a, bit_size);
   if (bias_b) {
      nir_def *vb = materialize_scalar_in_preheader(b, bias_b, bit_size);
      inv_bias_inner = nir_fmul(b, inv_bias_inner, vb);
   }
   nir_def *inv_scale_inner =
      scale_src ? materialize_scalar_in_preheader(b, scale_src, bit_size)
                : NULL;

   for (unsigned k = 0; k < n_users; ++k) {
      nir_alu_instr *ua = users[k];
      const nir_alu_src *invB_src = &ua->src[1 - user_slot[k]];

      b->cursor = nir_after_block_before_jump(pre);
      nir_def *invB = materialize_scalar_in_preheader(b, invB_src, bit_size);
      nir_def *new_scale =
         inv_scale_inner ? nir_fmul(b, inv_scale_inner, invB) : invB;
      nir_def *new_bias;
      if (ua->op == nir_op_ffma) {
         nir_def *invC = materialize_scalar_in_preheader(b, &ua->src[2], bit_size);
         new_bias = nir_ffma(b, inv_bias_inner, invB, invC);
      } else {
         new_bias = nir_fmul(b, inv_bias_inner, invB);
      }
      (*hoisted_in_loop)++;

      b->cursor = nir_before_instr(&ua->instr);
      nir_alu_instr *new_fma = nir_alu_instr_create(b->shader, nir_op_ffma);
      new_fma->src[0].src = nir_src_for_ssa(var_src->src.ssa);
      new_fma->src[0].swizzle[0] = var_src->swizzle[0];
      new_fma->src[1].src = nir_src_for_ssa(new_scale);
      new_fma->src[1].swizzle[0] = 0;
      new_fma->src[2].src = nir_src_for_ssa(new_bias);
      new_fma->src[2].swizzle[0] = 0;
      nir_def_init(&new_fma->instr, &new_fma->def, 1, bit_size);
      nir_builder_instr_insert(b, &new_fma->instr);

      nir_def_rewrite_uses(&ua->def, &new_fma->def);
      nir_instr_remove(&ua->instr);
   }

   nir_instr_remove(&inner->instr);
   return true;
}

static bool
reassociate_fma_in_block(nir_builder *b, nir_block *block, nir_loop *loop,
                         unsigned *hoisted_in_loop)
{
   if (nir_block_is_unreachable(block))
      return false;

   bool progress = false;
   nir_block *pre = nir_loop_predecessor_block(loop);

   nir_foreach_instr_safe(instr, block) {
      if (*hoisted_in_loop >= AGX_MAX_REASSOC_FMA_HOISTS_PER_LOOP)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned bit_size = alu->def.bit_size;
      if (!alu_allows_fma_reassoc(alu) ||
          !fma_reassoc_allowed_for_shader(b->shader, bit_size))
         continue;

      /* Pattern A: fadd(invA, ffma(a, b, invC)) -> ffma(a, b, invA + invC) */
      if (alu->op == nir_op_fadd) {
         for (unsigned s = 0; s < 2; ++s) {
            nir_alu_src *inner_src = &alu->src[s];
            nir_alu_src *invA_src = &alu->src[1 - s];
            if (!src_invariant_for_preheader(invA_src, loop, pre))
               continue;

            nir_def *inner_def = inner_src->src.ssa;
            if (inner_def->num_components != 1 || inner_src->swizzle[0] != 0 ||
                def_outside_loop(inner_def, loop) ||
                !list_is_singular(&inner_def->uses))
               continue;

            nir_instr *inner_instr = nir_def_instr(inner_def);
            if (inner_instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *inner = nir_instr_as_alu(inner_instr);
            if (inner->op != nir_op_ffma || inner->def.bit_size != bit_size ||
                !alu_allows_fma_reassoc(inner))
               continue;

            nir_alu_src *invC_src = &inner->src[2];
            if (!src_invariant_for_preheader(invC_src, loop, pre))
               continue;

            /* Leave fully loop-invariant ffma for regular LICM. */
            if (src_invariant_for_preheader(&inner->src[0], loop, pre) &&
                src_invariant_for_preheader(&inner->src[1], loop, pre))
               continue;

            /* Do not create a new live-through GPR sum unless at least one
             * non-uniform input is single-use and freed by hoisting. */
            bool invA_uni = def_is_uniform_or_const(invA_src->src.ssa, 0);
            bool invC_uni = def_is_uniform_or_const(invC_src->src.ssa, 0);
            if (!(invA_uni && invC_uni)) {
               bool frees_gpr =
                  (!invA_uni && list_is_singular(&invA_src->src.ssa->uses)) ||
                  (!invC_uni && list_is_singular(&invC_src->src.ssa->uses));
               if (!frees_gpr)
                  continue;
            }

            b->cursor = nir_after_block_before_jump(pre);
            nir_def *va = materialize_scalar_in_preheader(b, invA_src, bit_size);
            nir_def *vc = materialize_scalar_in_preheader(b, invC_src, bit_size);
            nir_def *inv_sum = nir_fadd(b, va, vc);
            (*hoisted_in_loop)++;

            b->cursor = nir_before_instr(&alu->instr);
            nir_alu_instr *new_fma = nir_alu_instr_create(b->shader, nir_op_ffma);
            new_fma->src[0].src = nir_src_for_ssa(inner->src[0].src.ssa);
            new_fma->src[0].swizzle[0] = inner->src[0].swizzle[0];
            new_fma->src[1].src = nir_src_for_ssa(inner->src[1].src.ssa);
            new_fma->src[1].swizzle[0] = inner->src[1].swizzle[0];
            new_fma->src[2].src = nir_src_for_ssa(inv_sum);
            new_fma->src[2].swizzle[0] = 0;
            nir_def_init(&new_fma->instr, &new_fma->def, 1, bit_size);
            nir_builder_instr_insert(b, &new_fma->instr);

            nir_def_rewrite_uses(&alu->def, &new_fma->def);
            nir_instr_remove(&alu->instr);
            nir_instr_remove(&inner->instr);
            progress = true;
            break;
         }
         if (progress)
            return true;
      }

      /* Pattern B / B2 / C:
       *   inner = fadd(X, invA) | ffma(inv1, inv2, X) | ffma(X, invA, invB)
       *   all users are ffma(inner, invB, invC) or fmul(inner, invB)
       *   -> rewrite every user directly in terms of X and hoist scale/bias. */
      if (alu->op == nir_op_fadd || alu->op == nir_op_ffma) {
         if (try_reassoc_affine_inner(b, alu, loop, pre, hoisted_in_loop)) {
            progress = true;
            /* Removing users inside this block may invalidate the loop cursor;
             * restart the scan for this block cleanly. */
            return true;
         }
      }
   }

   return progress;
}

static bool
reassociate_fma_in_cf_list(nir_builder *b, struct exec_list *list,
                           nir_loop *loop, unsigned *hoisted_in_loop)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (loop) {
            nir_block *blk = nir_cf_node_as_block(node);
            while (reassociate_fma_in_block(b, blk, loop, hoisted_in_loop))
               progress = true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= reassociate_fma_in_cf_list(b, &nif->then_list, loop,
                                                hoisted_in_loop);
         progress |= reassociate_fma_in_cf_list(b, &nif->else_list, loop,
                                                hoisted_in_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *inner = nir_cf_node_as_loop(node);
         bool has_nested = cf_list_has_loop(&inner->body) ||
                           cf_list_has_loop(&inner->continue_list);
         if (has_nested) {
            /* Do not hoist new live-through values across nested inner loops;
             * still optimize the innermost loops inside. */
            unsigned nested_hoists = 0;
            progress |= reassociate_fma_in_cf_list(b, &inner->body, NULL,
                                                   &nested_hoists);
            progress |= reassociate_fma_in_cf_list(b, &inner->continue_list,
                                                   NULL, &nested_hoists);
            break;
         }
         if (!loop_preheader_is_reachable(inner))
            break;
         unsigned inner_hoists = 0;
         progress |=
            reassociate_fma_in_cf_list(b, &inner->body, inner, &inner_hoists);
         progress |= reassociate_fma_in_cf_list(b, &inner->continue_list, inner,
                                                &inner_hoists);
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

/*
 * Reassociate non-exact loop-body float add/FMA combinations so their
 * loop-invariant terms combine in the loop preheader:
 *
 *    invA + ffma(a, b, invC)      -> ffma(a, b, invA + invC)
 *    ffma(X + invA, invB, invC)   -> ffma(X, invB, ffma(invA, invB, invC))
 *    (X + invA) * invB            -> ffma(X, invB, invA * invB)
 *
 * Each match eliminates one per-iteration fadd and lets CSE/preamble formation
 * merge and hoist the preheader invariant term.
 */
bool
agx_nir_reassociate_loop_invariant_fma(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      unsigned top_hoists = 0;
      if (reassociate_fma_in_cf_list(&b, &impl->body, NULL, &top_hoists)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

static bool
loop_has_unreachable_block_in_no_exit_loop(nir_loop *loop)
{
   if (!nir_block_is_unreachable(nir_loop_successor_block(loop)))
      return false;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_is_unreachable(block))
         return true;
   }
   return false;
}

static bool
cf_list_has_unsafe_preheader_loop(struct exec_list *list, bool check_unreach_no_exit)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_back_edge(loop)) {
            if (!loop_preheader_is_reachable(loop))
               return true;
            if (check_unreach_no_exit &&
                loop_has_unreachable_block_in_no_exit_loop(loop))
               return true;
         }
         if (cf_list_has_unsafe_preheader_loop(&loop->body,
                                               check_unreach_no_exit) ||
             cf_list_has_unsafe_preheader_loop(&loop->continue_list,
                                               check_unreach_no_exit))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_unsafe_preheader_loop(&nif->then_list,
                                               check_unreach_no_exit) ||
             cf_list_has_unsafe_preheader_loop(&nif->else_list,
                                               check_unreach_no_exit))
            return true;
      }
   }
   return false;
}

static bool
simulate_shader_licm(nir_shader *shader, enum agx_isa_encoding encoding,
                     unsigned budget, bool cap_rt_compute,
                     enum licm_spec_mode spec_mode, bool *any_hoist_out)
{
   bool any_hoist = false;
   bool any_useful = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop(&impl->body))
         continue;

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_live_defs);
      if (cf_list_has_unsafe_preheader_loop(&impl->body,
                                            spec_mode == LICM_SPEC_NONE)) {
         *any_hoist_out = false;
         return false;
      }

      void *mem_ctx = ralloc_context(NULL);
      BITSET_DECLARE(stack_live, 4096);
      BITSET_WORD *est_live =
         impl->ssa_alloc <= 4096 ? stack_live
                                 : BITSET_RZALLOC(mem_ctx, impl->ssa_alloc);
      const enum agx_isa_encoding eff_encoding =
         spec_mode == LICM_SPEC_AGX2_INTEGER ? AGX_ISA_ENCODING_AGX2 : encoding;
      struct licm_estimate est = {
         .encoding = eff_encoding,
         .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
         .mem_ctx = mem_ctx,
         .live = est_live,
         .ssa_alloc = impl->ssa_alloc,
      };

      const unsigned max_file =
         eff_encoding == AGX_ISA_ENCODING_AGX3B ? AGX3B_NUM_REGS : 256u;
      unsigned impl_limit = MIN2(budget, max_file);
      if (cap_rt_compute && !impl->function->is_preamble)
         impl_limit = MIN2(impl_limit, AGX_M5_RT_REGISTER_BUDGET);
      scan_shader_ra_props(&est, impl, &impl_limit);

      /* Speculative direct-body hoisting leaves explicit backend RA headroom
       * below the 64-half max-occupancy cliff: <=48 NIR halves for general
       * pure ALU hoisting and <=56 NIR halves for targeted SFU-chain hoisting. */
      const unsigned effective_limit =
         spec_mode == LICM_SPEC_ALL
            ? MIN2(impl_limit, 48u)
            : (spec_mode == LICM_SPEC_SFU_CHAIN ? MIN2(impl_limit, 56u)
                                                : impl_limit);

      struct sim_block *blocks =
         rzalloc_array(mem_ctx, struct sim_block, impl->num_blocks);
      unsigned *def_block = rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc);
      unsigned *base_peaks = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
      unsigned *post_peaks = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);

      unsigned func_base_pre = 0;
      nir_foreach_block(block, impl) {
         struct sim_block *sb = &blocks[block->index];
         sb->block = block;
         util_dynarray_init(&sb->instrs, mem_ctx);

         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def)
               def_block[def->index] = block->index;
            if (instr->type != nir_instr_type_phi)
               util_dynarray_append(&sb->instrs, instr);
         }

         base_peaks[block->index] = block_peak_instrs(
            &est, block, &block->live_out, NULL, util_dynarray_begin(&sb->instrs),
            util_dynarray_num_elements(&sb->instrs, nir_instr *));
         func_base_pre = MAX2(func_base_pre, base_peaks[block->index]);
      }

      if (spec_mode != LICM_SPEC_NONE &&
          ALIGN_POT(func_base_pre + est.reserve, est.align) >
             ROUND_DOWN_TO(MIN2(effective_limit, max_file), est.align)) {
         ralloc_free(mem_ctx);
         *any_hoist_out = false;
         return false;
      }

      struct licm_sim sim = {
         .blocks = blocks,
         .def_block = def_block,
         .spec_mode = spec_mode,
      };
      bool hoisted = sim_visit_cf_list(&impl->body, &sim);
      bool fits = true;

      if (hoisted) {
         any_hoist = true;
         if (spec_mode == LICM_SPEC_ALL || spec_mode == LICM_SPEC_AGX2_INTEGER)
            any_useful |= sim.hoisted_non_const;
         else if (spec_mode == LICM_SPEC_SFU_CHAIN)
            any_useful |= sim.hoisted_sfu;
         else if (spec_mode == LICM_SPEC_CONST_LOAD_CHAIN)
            any_useful |= sim.hoisted_const_load;
         else
            any_useful = true;
         compute_sim_liveness(impl, blocks, mem_ctx);

         unsigned func_base = 0, func_post = 0;
         nir_foreach_block(block, impl) {
            struct sim_block *sb = &blocks[block->index];
            post_peaks[block->index] = block_peak_instrs(
               &est, block, &sb->sparse_live_out, sb->dense_live_out,
               util_dynarray_begin(&sb->instrs),
               util_dynarray_num_elements(&sb->instrs, nir_instr *));
            func_base = MAX2(func_base, base_peaks[block->index]);
            func_post = MAX2(func_post, post_peaks[block->index]);
         }

         /* Speculative modes must keep even unchanged functions strictly
          * inside effective_limit so high-pressure loops never incur
          * non-NULL-filter load_const hoisting. */
         if (spec_mode != LICM_SPEC_NONE &&
             ALIGN_POT(func_post + est.reserve, est.align) >
                ROUND_DOWN_TO(MIN2(effective_limit, max_file), est.align)) {
            fits = false;
         } else {
            fits = demand_fits(&est, func_base, func_post, effective_limit) &&
                   loops_fit(&est, base_peaks, post_peaks, &impl->body,
                             effective_limit);
         }
      }

      /* The dense slab and sparse live-out nodes are owned by mem_ctx. */
      ralloc_free(mem_ctx);

      if (!fits) {
         *any_hoist_out = false;
         return false;
      }
   }

   /* Non-NULL nir_opt_licm filters bypass the filter for load_const. Do not
    * enter a speculative mode when only constants would be hoisted (e.g. a
    * loop-varying SFU op in a direct loop body), or loop constants get pulled
    * into outer-block registers for zero ALU savings. */
   if (spec_mode != LICM_SPEC_NONE && !any_useful) {
      *any_hoist_out = false;
      return false;
   }

   *any_hoist_out = any_hoist;
   return true;
}

static bool
cf_list_has_direct_body_sfu(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         if (loop_has_direct_body_sfu(nir_cf_node_as_loop(node)))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_direct_body_sfu(&nif->then_list) ||
             cf_list_has_direct_body_sfu(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
shader_has_direct_body_sfu(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      if (cf_list_has_direct_body_sfu(&impl->body))
         return true;
   }
   return false;
}

struct pn_ext_comp {
   nir_def *def;
   uint8_t comp;
   uint8_t halves;
};

static bool
pn_block_inside_loop(const nir_block *block, const nir_loop *loop)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
pn_alu_uses_comp(const nir_alu_instr *alu, const nir_def *def, unsigned comp)
{
   const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   for (unsigned s = 0; s < num_inputs; ++s) {
      if (alu->src[s].src.ssa != def)
         continue;
      const unsigned comps = nir_ssa_alu_instr_src_components(alu, s);
      for (unsigned c = 0; c < comps; ++c) {
         if (alu->src[s].swizzle[c] == comp)
            return true;
      }
   }
   return false;
}

static unsigned
pn_uf_find(unsigned *parent, unsigned x)
{
   while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
   }
   return x;
}

static bool
pn_is_clonable_leaf(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_preamble;
   }
   return false;
}

static bool
hoist_pressure_neutral_loop(nir_function_impl *impl,
                            const struct licm_estimate *est, nir_loop *loop,
                            void *mem_ctx)
{
   if (!loop_hoists(loop) || loop_has_terminate(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *succ = nir_loop_successor_block(loop);

   /* Collect pure ALU candidates in direct loop body or exit-dominating blocks. */
   struct util_dynarray cands;
   util_dynarray_init(&cands, mem_ctx);
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_is_unreachable(block))
         continue;
      const bool dom_exit = nir_block_dominates(block, succ);
      const bool direct_body = block_is_direct_loop_body(block, loop);
      if (!dom_exit && !direct_body)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu && agx_licm_can_speculate(instr))
            util_dynarray_append(&cands, instr);
      }
   }

   const unsigned nr_cands = util_dynarray_num_elements(&cands, nir_instr *);
   if (nr_cands == 0)
      return false;

   nir_instr **carr = cands.data;
   int *cand_idx = ralloc_array(mem_ctx, int, impl->ssa_alloc);
   for (unsigned i = 0; i < impl->ssa_alloc; ++i)
      cand_idx[i] = -1;
   for (unsigned i = 0; i < nr_cands; ++i)
      cand_idx[nir_instr_def(carr[i])->index] = (int)i;

   bool *is_inv = rzalloc_array(mem_ctx, bool, nr_cands);
   bool changed;
   do {
      changed = false;
      for (unsigned i = 0; i < nr_cands; ++i) {
         if (is_inv[i])
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(carr[i]);
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         bool ok = true;
         for (unsigned s = 0; s < num_inputs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            nir_instr *si = nir_def_instr(sd);
            if (pn_is_clonable_leaf(si))
               continue;
            if (!pn_block_inside_loop(si->block, loop)) {
               if (!nir_block_dominates(si->block, pre)) {
                  ok = false;
                  break;
               }
               continue;
            }
            int idx = cand_idx[sd->index];
            if (idx < 0 || !is_inv[idx]) {
               ok = false;
               break;
            }
         }
         if (ok) {
            is_inv[i] = true;
            changed = true;
         }
      }
   } while (changed);

   /* Build connected components of loop-invariant pure ALU instructions via
    * internal def-use edges so multi-instruction chains (e.g. descriptor-size
    * calculations) are evaluated atomically. */
   unsigned *uf = ralloc_array(mem_ctx, unsigned, nr_cands);
   for (unsigned i = 0; i < nr_cands; ++i)
      uf[i] = i;

   unsigned nr_inv = 0;
   for (unsigned i = 0; i < nr_cands; ++i) {
      if (!is_inv[i])
         continue;
      nr_inv++;
      nir_alu_instr *alu = nir_instr_as_alu(carr[i]);
      const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < num_inputs; ++s) {
         int src_i = cand_idx[alu->src[s].src.ssa->index];
         if (src_i >= 0 && is_inv[src_i]) {
            unsigned ra = pn_uf_find(uf, i);
            unsigned rb = pn_uf_find(uf, (unsigned)src_i);
            if (ra != rb)
               uf[rb] = ra;
         }
      }
   }
   if (nr_inv == 0)
      return false;

   bool hoisted_any = false;
   bool *visited_root = rzalloc_array(mem_ctx, bool, nr_cands);
   bool *in_comp = rzalloc_array(mem_ctx, bool, nr_cands);
   struct util_dynarray comp_instrs, ext_comps;
   util_dynarray_init(&comp_instrs, mem_ctx);
   util_dynarray_init(&ext_comps, mem_ctx);

   for (unsigned i = 0; i < nr_cands; ++i) {
      if (!is_inv[i])
         continue;
      unsigned root = pn_uf_find(uf, i);
      if (visited_root[root])
         continue;
      visited_root[root] = true;

      util_dynarray_clear(&comp_instrs);
      util_dynarray_clear(&ext_comps);
      for (unsigned j = 0; j < nr_cands; ++j) {
         in_comp[j] = is_inv[j] && pn_uf_find(uf, j) == root;
         if (in_comp[j])
            util_dynarray_append(&comp_instrs, carr[j]);
      }

      /* Compute live-through halves added by outputs escaping the component
       * and freed by non-uniform external inputs whose last live use is inside
       * this component (tracked at component granularity for split vectors). */
      unsigned added_halves = 0;
      bool has_escaping = false;
      bool has_non_mov = false;
      util_dynarray_foreach(&comp_instrs, nir_instr *, ip) {
         nir_alu_instr *alu = nir_instr_as_alu(*ip);
         if (alu->op != nir_op_mov)
            has_non_mov = true;
         nir_def *def = nir_instr_def(*ip);
         bool escapes = false;
         nir_foreach_use_including_if(u, def) {
            if (nir_src_is_if(u)) {
               escapes = true;
               break;
            }
            nir_instr *ui = nir_src_use_instr(u);
            nir_def *udef = nir_instr_def(ui);
            int uidx = udef ? cand_idx[udef->index] : -1;
            if (uidx < 0 || !in_comp[uidx]) {
               escapes = true;
               break;
            }
         }
         if (escapes) {
            has_escaping = true;
            added_halves += def->index < est->ssa_alloc
                               ? est->halves[def->index]
                               : def_halves(est, def);
         }

         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_inputs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            nir_instr *si = nir_def_instr(sd);
            if (pn_block_inside_loop(si->block, loop))
               continue;
            /* icmpsel/bcsel cannot encode non-u8 32-bit constants inline;
             * leaving them in the loop either holds a 2-half GPR across the
             * loop or emits a per-iteration mov_imm. Track them so hoisting
             * the invariant bcsel accounts for the freed GPRs. */
            bool bcsel_mat_const = false;
            if (alu->op == nir_op_bcsel && s > 0 &&
                si->type == nir_instr_type_load_const && sd->bit_size == 32) {
               nir_load_const_instr *lc = nir_instr_as_load_const(si);
               uint8_t comp0 = alu->src[s].swizzle[0];
               if (lc->value[comp0].u32 > 0xffu)
                  bcsel_mat_const = true;
            }
            if (!bcsel_mat_const && def_is_zero_half_uniform(est, sd))
               continue;
            const unsigned sc = nir_ssa_alu_instr_src_components(alu, s);
            const unsigned elem_h = DIV_ROUND_UP(sd->bit_size, 16);
            for (unsigned c = 0; c < sc; ++c) {
               uint8_t comp = alu->src[s].swizzle[c];
               bool dup = false;
               util_dynarray_foreach(&ext_comps, struct pn_ext_comp, ec) {
                  if (ec->def == sd && ec->comp == comp) {
                     dup = true;
                     break;
                  }
               }
               if (!dup) {
                  struct pn_ext_comp ec = {
                     .def = sd,
                     .comp = comp,
                     .halves = (uint8_t)MIN2(elem_h, UINT8_MAX),
                  };
                  util_dynarray_append(&ext_comps, ec);
               }
            }
         }
      }

      unsigned freed_halves = 0;
      util_dynarray_foreach(&ext_comps, struct pn_ext_comp, ec) {
         bool still_live = false;
         nir_foreach_use_including_if(u, ec->def) {
            if (nir_src_is_if(u)) {
               nir_block *if_blk =
                  nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(u)->cf_node));
               if (if_blk != pre && !nir_block_dominates(if_blk, pre)) {
                  still_live = true;
                  break;
               }
               continue;
            }
            nir_instr *ui = nir_src_use_instr(u);
            nir_def *udef = nir_instr_def(ui);
            int uidx = udef ? cand_idx[udef->index] : -1;
            if (uidx >= 0 && in_comp[uidx])
               continue;
            /* Uses strictly before the loop (dominating pre, excluding pre
             * itself only when outside loop—actually anything in pre executes
             * before loop entry too!) do not keep ec live across the loop. */
            if (!pn_block_inside_loop(ui->block, loop) &&
                nir_block_dominates(ui->block, pre))
               continue;
            if (ui->type == nir_instr_type_alu &&
                !pn_alu_uses_comp(nir_instr_as_alu(ui), ec->def, ec->comp))
               continue;
            if (nir_def_instr(ec->def)->type == nir_instr_type_load_const) {
               if (!pn_block_inside_loop(ui->block, loop))
                  continue;
               if (ui->type == nir_instr_type_alu &&
                   nir_instr_as_alu(ui)->op != nir_op_bcsel)
                  continue;
            }
            still_live = true;
            break;
         }
         if (!still_live)
            freed_halves += ec->halves;
      }

      if (!has_non_mov || !has_escaping || added_halves > freed_halves)
         continue;

      /* Pressure-neutral (net_live_halves <= 0): hoist component to preheader.
       * Clone any loop-local load_const/undef/load_preamble inputs into
       * preheader so constants/uniforms used by non-hoisted loop instructions
       * stay local. */
      nir_builder b = nir_builder_at(nir_after_block_before_jump(pre));
      util_dynarray_foreach(&comp_instrs, nir_instr *, ip) {
         nir_alu_instr *alu = nir_instr_as_alu(*ip);
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < num_inputs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            nir_instr *si = nir_def_instr(sd);
            if (!pn_block_inside_loop(si->block, loop))
               continue;
            if (si->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(si);
               nir_def *clone =
                  nir_build_imm(&b, lc->def.num_components, lc->def.bit_size,
                                lc->value);
               nir_src_rewrite(&alu->src[s].src, clone);
            } else if (si->type == nir_instr_type_undef) {
               nir_def *clone =
                  nir_undef(&b, sd->num_components, sd->bit_size);
               nir_src_rewrite(&alu->src[s].src, clone);
            } else if (si->type == nir_instr_type_intrinsic &&
                       nir_instr_as_intrinsic(si)->intrinsic ==
                          nir_intrinsic_load_preamble) {
               nir_intrinsic_instr *lp = nir_instr_as_intrinsic(si);
               nir_def *clone = nir_load_preamble(
                  &b, lp->def.num_components, lp->def.bit_size,
                  .base = nir_intrinsic_base(lp),
                  .preamble_class = nir_intrinsic_preamble_class(lp));
               nir_src_rewrite(&alu->src[s].src, clone);
            }
         }
         nir_instr_move(nir_after_block_before_jump(pre), *ip);
      }
      hoisted_any = true;
   }

   return hoisted_any;
}

static bool
hoist_pressure_neutral_cf_list(nir_function_impl *impl,
                               const struct licm_estimate *est,
                               struct exec_list *list, void *mem_ctx)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_pressure_neutral_cf_list(impl, est, &nif->then_list,
                                                    mem_ctx);
         progress |= hoist_pressure_neutral_cf_list(impl, est, &nif->else_list,
                                                    mem_ctx);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_pressure_neutral_cf_list(impl, est, &loop->body,
                                                    mem_ctx);
         progress |= hoist_pressure_neutral_cf_list(
            impl, est, &loop->continue_list, mem_ctx);
         /* The candidate index spans the entire function's SSA space.
          * Keep only one loop's tables live at a time.
          */
         void *loop_ctx = ralloc_context(mem_ctx);
         progress |= hoist_pressure_neutral_loop(impl, est, loop, loop_ctx);
         ralloc_free(loop_ctx);
      }
   }
   return progress;
}

static bool
agx_nir_opt_licm_pressure_neutral(nir_shader *shader,
                                  enum agx_isa_encoding encoding)
{
   bool any = false;
   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      if (cf_list_has_unsafe_preheader_loop(&impl->body, true)) {
         nir_no_progress(impl);
         continue;
      }

      void *mem_ctx = ralloc_context(NULL);
      struct licm_estimate est = {
         .encoding = encoding,
         .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
         .mem_ctx = mem_ctx,
         .ssa_alloc = impl->ssa_alloc,
      };
      unsigned dummy_limit = 256u;
      scan_shader_ra_props(&est, impl, &dummy_limit);

      bool progress =
         hoist_pressure_neutral_cf_list(impl, &est, &impl->body, mem_ctx);
      ralloc_free(mem_ctx);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return any;
}

static const nir_loop *
block_nearest_enclosing_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

static bool
cutset_alu_is_pure_trap_free(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   return agx_licm_can_speculate((nir_instr *)instr);
}

static bool
cutset_instr_is_spec_const_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if ((intr->intrinsic != nir_intrinsic_load_constant_agx &&
        intr->intrinsic != nir_intrinsic_load_global_constant) ||
       !nir_intrinsic_can_reorder((nir_intrinsic_instr *)intr))
      return false;
   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   return (access & ACCESS_CAN_SPECULATE) &&
          (access & ACCESS_NON_WRITEABLE) &&
          !(access & (ACCESS_COHERENT | ACCESS_VOLATILE |
                      ACCESS_BUFFER_DESCRIPTOR_AGX |
                      ACCESS_BUFFER_BINDING_AGX));
}

static unsigned
cutset_instr_num_srcs(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu)
      return nir_op_infos[nir_instr_as_alu(instr)->op].num_inputs;
   if (instr->type == nir_instr_type_intrinsic)
      return nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic].num_srcs;
   return 0;
}

static nir_src *
cutset_instr_src(nir_instr *instr, unsigned s)
{
   if (instr->type == nir_instr_type_alu)
      return &nir_instr_as_alu(instr)->src[s].src;
   return &nir_instr_as_intrinsic(instr)->src[s];
}

struct cutset_metrics {
   unsigned non_mov_ops;
   unsigned sfu_ops;
   unsigned const_loads;
   unsigned escaping_scalars;
   unsigned added_halves;
   unsigned freed_halves;
   int net_halves;
   unsigned benefit;
   bool has_cond;
   bool has_load;
   bool has_escaping;
};

static void
cutset_evaluate(const struct licm_estimate *est, nir_loop *loop, nir_block *pre,
                nir_instr *const *carr, const int *cand_idx,
                const bool *cand_is_cond, const bool *in_set, unsigned nr_cands,
                struct cutset_metrics *out, void *mem_ctx)
{
   memset(out, 0, sizeof(*out));
   struct util_dynarray ext_comps;
   util_dynarray_init(&ext_comps, mem_ctx);

   for (unsigned j = 0; j < nr_cands; ++j) {
      if (!in_set[j])
         continue;
      nir_instr *instr = carr[j];
      if (cand_is_cond[j])
         out->has_cond = true;

      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_mov)
            out->non_mov_ops++;
         if (alu_is_expensive_sfu(alu->op))
            out->sfu_ops++;
      } else if (cutset_instr_is_spec_const_load(instr)) {
         out->non_mov_ops++;
         out->const_loads++;
         out->has_load = true;
      }

      nir_def *def = nir_instr_def(instr);
      bool escapes = false;
      nir_foreach_use_including_if(u, def) {
         if (nir_src_is_if(u)) {
            escapes = true;
            break;
         }
         nir_instr *ui = nir_src_use_instr(u);
         nir_def *udef = nir_instr_def(ui);
         int uidx = (udef && udef->index < est->ssa_alloc)
                       ? cand_idx[udef->index]
                       : -1;
         if (uidx < 0 || !in_set[uidx]) {
            escapes = true;
            break;
         }
      }
      if (escapes) {
         out->has_escaping = true;
         unsigned h = def->index < est->ssa_alloc ? est->halves[def->index]
                                                  : def_halves(est, def);
         if (h > 0) {
            out->escaping_scalars++;
            out->added_halves += h;
         }
      }

      const unsigned nsrcs = cutset_instr_num_srcs(instr);
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = cutset_instr_src(instr, s)->ssa;
         nir_instr *si = nir_def_instr(sd);
         if (pn_block_inside_loop(si->block, loop) ||
             def_is_zero_half_uniform(est, sd))
            continue;

         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const unsigned sc = nir_ssa_alu_instr_src_components(alu, s);
            const unsigned elem_h = DIV_ROUND_UP(sd->bit_size, 16);
            for (unsigned c = 0; c < sc; ++c) {
               uint8_t comp = alu->src[s].swizzle[c];
               bool dup = false;
               util_dynarray_foreach(&ext_comps, struct pn_ext_comp, ec) {
                  if (ec->def == sd && ec->comp == comp) {
                     dup = true;
                     break;
                  }
               }
               if (!dup) {
                  struct pn_ext_comp ec = {
                     .def = sd,
                     .comp = comp,
                     .halves = (uint8_t)MIN2(elem_h, UINT8_MAX),
                  };
                  util_dynarray_append(&ext_comps, ec);
               }
            }
         } else {
            const unsigned elem_h = DIV_ROUND_UP(sd->bit_size, 16);
            for (unsigned c = 0; c < sd->num_components; ++c) {
               bool dup = false;
               util_dynarray_foreach(&ext_comps, struct pn_ext_comp, ec) {
                  if (ec->def == sd && ec->comp == c) {
                     dup = true;
                     break;
                  }
               }
               if (!dup) {
                  struct pn_ext_comp ec = {
                     .def = sd,
                     .comp = (uint8_t)c,
                     .halves = (uint8_t)MIN2(elem_h, UINT8_MAX),
                  };
                  util_dynarray_append(&ext_comps, ec);
               }
            }
         }
      }
   }

   util_dynarray_foreach(&ext_comps, struct pn_ext_comp, ec) {
      bool still_live = false;
      nir_foreach_use_including_if(u, ec->def) {
         if (nir_src_is_if(u)) {
            nir_block *if_blk = nir_cf_node_as_block(
               nir_cf_node_prev(&nir_src_use_if(u)->cf_node));
            if (if_blk != pre && !nir_block_dominates(if_blk, pre)) {
               still_live = true;
               break;
            }
            continue;
         }
         nir_instr *ui = nir_src_use_instr(u);
         nir_def *udef = nir_instr_def(ui);
         int uidx = (udef && udef->index < est->ssa_alloc)
                       ? cand_idx[udef->index]
                       : -1;
         if (uidx >= 0 && in_set[uidx])
            continue;
         if (!pn_block_inside_loop(ui->block, loop) &&
             nir_block_dominates(ui->block, pre))
            continue;
         if (ui->type == nir_instr_type_alu &&
             !pn_alu_uses_comp(nir_instr_as_alu(ui), ec->def, ec->comp))
            continue;
         still_live = true;
         break;
      }
      if (!still_live)
         out->freed_halves += ec->halves;
   }

   util_dynarray_fini(&ext_comps);
   out->net_halves = (int)out->added_halves - (int)out->freed_halves;
   out->benefit =
      out->non_mov_ops + 5 * out->sfu_ops + 6 * out->const_loads;
}

static bool
cutset_def_escapes(nir_def *def, const int *cand_idx, unsigned ssa_alloc,
                   const bool *in_set, int ignore_idx)
{
   nir_foreach_use_including_if(u, def) {
      if (nir_src_is_if(u))
         return true;
      nir_instr *ui = nir_src_use_instr(u);
      nir_def *udef = nir_instr_def(ui);
      int uidx = (udef && udef->index < ssa_alloc) ? cand_idx[udef->index] : -1;
      if (uidx == ignore_idx)
         continue;
      if (uidx < 0 || !in_set[uidx])
         return true;
   }
   return false;
}

/* Prune cheap non-SFU, non-load escaping sinks whose internal inputs are
 * already escaping (or zero-half uniforms). Removing such a sink strictly
 * narrows the live-out cut-set without exposing any new live-through value. */
static bool
cutset_prune_redundant_leaves(const struct licm_estimate *est,
                              nir_instr *const *carr, const int *cand_idx,
                              bool *in_set, unsigned nr_cands)
{
   bool pruned_any = false;
   bool changed;
   do {
      changed = false;
      for (unsigned j = nr_cands; j-- > 0;) {
         if (!in_set[j])
            continue;
         nir_instr *instr = carr[j];
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu_is_expensive_sfu(alu->op))
            continue;

         nir_def *def = &alu->def;
         unsigned dh = def->index < est->ssa_alloc ? est->halves[def->index]
                                                   : def_halves(est, def);
         if (dh == 0)
            continue;

         /* Must be a sink inside in_set (no in_set consumers). */
         bool has_internal_use = false;
         nir_foreach_use_including_if(u, def) {
            if (nir_src_is_if(u))
               continue;
            nir_def *udef = nir_instr_def(nir_src_use_instr(u));
            int uidx = (udef && udef->index < est->ssa_alloc)
                          ? cand_idx[udef->index]
                          : -1;
            if (uidx >= 0 && in_set[uidx]) {
               has_internal_use = true;
               break;
            }
         }
         if (has_internal_use)
            continue;

         /* Check how many new escaping halves would be exposed by removing j. */
         unsigned newly_exposed_halves = 0;
         const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < nsrcs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            int sidx = sd->index < est->ssa_alloc ? cand_idx[sd->index] : -1;
            if (sidx < 0 || !in_set[sidx])
               continue;
            unsigned sh = sd->index < est->ssa_alloc ? est->halves[sd->index]
                                                     : def_halves(est, sd);
            if (sh == 0)
               continue;
            if (!cutset_def_escapes(sd, cand_idx, est->ssa_alloc, in_set,
                                    (int)j)) {
               newly_exposed_halves += sh;
               break;
            }
         }
         if (newly_exposed_halves == 0) {
            in_set[j] = false;
            changed = true;
            pruned_any = true;
         }
      }
   } while (changed);
   return pruned_any;
}

/* Extract the backward closure of the first `max_sfus` SFU instructions in
 * `comp_set` (plus, unless `bare`, their direct scalar finish ops whose inputs
 * stay inside the slice, like vector-normalize muls/bcsels), then prune
 * redundant leaves. */
static bool
cutset_build_sfu_prefix(const struct licm_estimate *est, nir_instr *const *carr,
                        const int *cand_idx, const bool *comp_set,
                        unsigned nr_cands, unsigned max_sfus, bool bare,
                        bool *out_set)
{
   memset(out_set, 0, nr_cands * sizeof(bool));
   unsigned sfu_seen = 0;
   unsigned last_sfu = 0;
   for (unsigned j = 0; j < nr_cands; ++j) {
      if (!comp_set[j] || carr[j]->type != nir_instr_type_alu)
         continue;
      if (alu_is_expensive_sfu(nir_instr_as_alu(carr[j])->op)) {
         out_set[j] = true;
         last_sfu = j;
         if (++sfu_seen >= max_sfus)
            break;
      }
   }
   if (sfu_seen == 0)
      return false;

   /* Close backward dependencies inside `comp_set` first so direct consumers
    * of the SFU (like vector-normalize `fmul(v_i, rsq)` whose other operand is
    * already in the SFU's backward slice) see all their operands in `out_set`. */
   for (unsigned j = nr_cands; j-- > 0;) {
      if (!out_set[j])
         continue;
      const unsigned nsrcs = cutset_instr_num_srcs(carr[j]);
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = cutset_instr_src(carr[j], s)->ssa;
         int sidx = sd->index < est->ssa_alloc ? cand_idx[sd->index] : -1;
         if (sidx >= 0 && comp_set[sidx])
            out_set[sidx] = true;
      }
   }

   /* Include direct consumers after `last_sfu` (e.g. normalize multiplies /
    * guarded bcsels) up to the next SFU, if all their in-component operands are
    * already in `out_set`. */
   for (unsigned j = last_sfu + 1; !bare && j < nr_cands; ++j) {
      if (!comp_set[j] || carr[j]->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(carr[j]);
      if (alu_is_expensive_sfu(alu->op))
         break;
      /* Stop before starting a second unrelated chain if this op consumes no
       * `out_set` value. */
      bool uses_out = false;
      bool all_in = true;
      const unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = alu->src[s].src.ssa;
         int sidx = sd->index < est->ssa_alloc ? cand_idx[sd->index] : -1;
         if (sidx >= 0 && comp_set[sidx]) {
            if (out_set[sidx])
               uses_out = true;
            else
               all_in = false;
         }
      }
      if (uses_out && all_in)
         out_set[j] = true;
   }

   cutset_prune_redundant_leaves(est, carr, cand_idx, out_set, nr_cands);
   return true;
}

static bool
cutset_is_eligible(const struct cutset_metrics *m)
{
   if (!m->has_escaping || m->non_mov_ops == 0)
      return false;

   if (m->has_cond) {
      if (m->has_load) {
         /* Bounds-checked speculatable load_constant_agx chains inside
          * conditional blocks (e.g. VolFogMain Loop4 CBV load): require a
          * tiny live-out footprint so pressure barely moves. */
         return m->const_loads >= 1 && m->escaping_scalars <= 2 &&
                m->net_halves <= 4;
      }
      /* Conditional-block pure ALU cut-sets:
       * - With 0 SFUs, require strictly pressure-neutral (net_halves <= 0)
       *   so speculative non-SFU ALU never pushes tight loops into spills
       *   (e.g. TileLight2L Loop0).
       * - With >=1 SFU (e.g. HeavyMarch tan(cone_angle)), require >=12 ops or
       *   >=2 SFUs and a tight live-out budget (<=6 scalars / <=12 net halves). */
      if (m->sfu_ops == 0)
         return m->non_mov_ops >= 12 && m->net_halves <= 0;
      if (m->non_mov_ops < 12 && m->sfu_ops < 2)
         return false;
      return m->escaping_scalars <= 6 && m->net_halves <= 12;
   }

   /* A direct-body / exit-dominating SFU cut-set that adds no live-through
    * halves (e.g. the lone rsqrt of a normalize whose inputs and outputs stay
    * live in the loop anyway) removes a transcendental from every iteration
    * at no register cost, however few other ops it carries. */
   if (m->sfu_ops >= 1 && m->const_loads == 0 && m->net_halves <= 0)
      return true;

   /* Direct-body / exit-dominating cut-sets:
    * - Pure 0-SFU, 0-load ALU must stay pressure-neutral (net_halves <= 0)
    *   once whole-loop LICM_SPEC_ALL has declined, so cheap multi-output
    *   address math (e.g. 8-scalar im2col index chains) cannot widen live
    *   ranges across tight loops and drop occupancy.
    * - High-ROI SFU chains (>=2 SFUs, or >=1 SFU with >=4 ops) and
    *   speculatable const loads allow a tight net live-out budget
    *   (<=12 net halves / <=12 escaping scalars). */
   if (m->sfu_ops == 0 && m->const_loads == 0)
      return m->non_mov_ops >= 12 && m->net_halves <= 0;
   if (m->sfu_ops < 2 && m->const_loads == 0 &&
       !(m->sfu_ops >= 1 && m->non_mov_ops >= 4))
      return false;
   return m->escaping_scalars <= 12 && m->net_halves <= 12;
}

/* Simulate hoisting `hoist_instrs` into `pre` and verify that the whole
 * function's register demand stays within `occ_max` (never dropping an
 * occupancy tier or exceeding `limit`), and that already-heavy loops
 * (`initial_occ_max >= 144`) keep RA headroom so backend live-range splitting
 * cannot tip them into spilling. */
static bool
cutset_fits_occupancy(nir_function_impl *impl, enum agx_isa_encoding encoding,
                      unsigned budget, bool cap_rt_compute, nir_loop *loop,
                      nir_block *pre, nir_instr *const *hoist_instrs,
                      unsigned nr_hoist, unsigned initial_occ_max)
{
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_live_defs);

   void *mem_ctx = ralloc_context(NULL);
   BITSET_DECLARE(stack_live, 4096);
   BITSET_WORD *est_live =
      impl->ssa_alloc <= 4096 ? stack_live
                              : BITSET_RZALLOC(mem_ctx, impl->ssa_alloc);
   struct licm_estimate est = {
      .encoding = encoding,
      .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
      .mem_ctx = mem_ctx,
      .live = est_live,
      .ssa_alloc = impl->ssa_alloc,
   };

   const unsigned max_file =
      encoding == AGX_ISA_ENCODING_AGX3B ? AGX3B_NUM_REGS : 256u;
   unsigned impl_limit = MIN2(budget, max_file);
   if (cap_rt_compute && !impl->function->is_preamble)
      impl_limit = MIN2(impl_limit, AGX_M5_RT_REGISTER_BUDGET);
   scan_shader_ra_props(&est, impl, &impl_limit);

   const unsigned limit = ROUND_DOWN_TO(MIN2(impl_limit, max_file), est.align);
   const unsigned occ_max = MIN2(initial_occ_max, limit);

   struct hash_table *move_set = _mesa_pointer_hash_table_create(mem_ctx);
   for (unsigned i = 0; i < nr_hoist; ++i)
      _mesa_hash_table_insert(move_set, hoist_instrs[i], (void *)1);

   struct sim_block *blocks =
      rzalloc_array(mem_ctx, struct sim_block, impl->num_blocks);

   unsigned func_base = 0;
   unsigned loop_base = 0;
   nir_foreach_block(block, impl) {
      struct sim_block *sb = &blocks[block->index];
      sb->block = block;
      util_dynarray_init(&sb->instrs, mem_ctx);

      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            util_dynarray_append(&sb->instrs, instr);
      }
      unsigned pk = block_peak_instrs(
         &est, block, &block->live_out, NULL, util_dynarray_begin(&sb->instrs),
         util_dynarray_num_elements(&sb->instrs, nir_instr *));
      func_base = MAX2(func_base, pk);
      if (pn_block_inside_loop(block, loop))
         loop_base = MAX2(loop_base, pk);
   }

   /* Rebuild simulated block instruction lists with `move_set` moved to `pre`
    * (loop-local zero-half leaves are cloned on commit and contribute 0 halves,
    * so omitting them from move_set keeps exact liveness). */
   nir_foreach_block(block, impl) {
      struct sim_block *sb = &blocks[block->index];
      unsigned nr = util_dynarray_num_elements(&sb->instrs, nir_instr *);
      nir_instr **data = util_dynarray_begin(&sb->instrs);
      unsigned kept = 0;
      for (unsigned i = 0; i < nr; ++i) {
         if (!_mesa_hash_table_search(move_set, data[i]))
            data[kept++] = data[i];
      }
      sb->instrs.size = kept * sizeof(nir_instr *);
   }

   struct sim_block *pre_sb = &blocks[pre->index];
   for (unsigned i = 0; i < nr_hoist; ++i)
      util_dynarray_append(&pre_sb->instrs, hoist_instrs[i]);

   compute_sim_liveness(impl, blocks, mem_ctx);

   unsigned func_post = 0;
   unsigned loop_post = 0;
   nir_foreach_block(block, impl) {
      struct sim_block *sb = &blocks[block->index];
      unsigned pk = block_peak_instrs(
         &est, block, &sb->sparse_live_out, sb->dense_live_out,
         util_dynarray_begin(&sb->instrs),
         util_dynarray_num_elements(&sb->instrs, nir_instr *));
      func_post = MAX2(func_post, pk);
      if (pn_block_inside_loop(block, loop))
         loop_post = MAX2(loop_post, pk);
   }

   bool fits = true;
   if (func_post > func_base) {
      unsigned post_demand = ALIGN_POT(func_post + est.reserve, est.align);
      if (post_demand > occ_max)
         fits = false;
   }
   if (fits && loop_post > loop_base) {
      unsigned loop_demand = ALIGN_POT(loop_post + est.reserve, est.align);
      if (loop_demand > occ_max)
         fits = false;
   }

   ralloc_free(mem_ctx);
   return fits;
}

static void
cutset_commit_hoist(nir_loop *loop, nir_block *pre,
                    nir_instr *const *hoist_instrs, unsigned nr_hoist)
{
   nir_builder b = nir_builder_at(nir_after_block_before_jump(pre));
   for (unsigned i = 0; i < nr_hoist; ++i) {
      nir_instr *instr = hoist_instrs[i];
      const unsigned nsrcs = cutset_instr_num_srcs(instr);
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_src *src = cutset_instr_src(instr, s);
         nir_def *sd = src->ssa;
         nir_instr *si = nir_def_instr(sd);
         if (!pn_block_inside_loop(si->block, loop))
            continue;
         if (si->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(si);
            nir_def *clone =
               nir_build_imm(&b, lc->def.num_components, lc->def.bit_size,
                             lc->value);
            nir_src_rewrite(src, clone);
         } else if (si->type == nir_instr_type_undef) {
            nir_def *clone = nir_undef(&b, sd->num_components, sd->bit_size);
            nir_src_rewrite(src, clone);
         } else if (si->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(si)->intrinsic ==
                       nir_intrinsic_load_preamble) {
            nir_intrinsic_instr *lp = nir_instr_as_intrinsic(si);
            nir_def *clone = nir_load_preamble(
               &b, lp->def.num_components, lp->def.bit_size,
               .base = nir_intrinsic_base(lp),
               .preamble_class = nir_intrinsic_preamble_class(lp));
            nir_src_rewrite(src, clone);
         }
      }
      nir_instr_move(nir_after_block_before_jump(pre), instr);
   }
}

struct cutset_proposal {
   bool *in_set;
   struct cutset_metrics metrics;
   unsigned score;
   bool *fallback_set;
   struct cutset_metrics fallback_metrics;
   bool has_fallback;
};

static bool
hoist_high_roi_cutsets_loop(nir_function_impl *impl,
                            enum agx_isa_encoding encoding, unsigned budget,
                            bool cap_rt_compute, nir_loop *loop,
                            unsigned initial_occ_max,
                            unsigned *loop_added_halves)
{
   if (!loop_hoists(loop) || loop_has_terminate(loop))
      return false;

   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance);

   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *succ = nir_loop_successor_block(loop);

   void *mem_ctx = ralloc_context(NULL);
   struct licm_estimate est = {
      .encoding = encoding,
      .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
      .mem_ctx = mem_ctx,
      .ssa_alloc = impl->ssa_alloc,
   };
   unsigned dummy_limit = 256u;
   scan_shader_ra_props(&est, impl, &dummy_limit);

   struct util_dynarray cands, cands_is_cond;
   util_dynarray_init(&cands, mem_ctx);
   util_dynarray_init(&cands_is_cond, mem_ctx);

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (nir_block_is_unreachable(block) ||
          block_nearest_enclosing_loop(block) != loop)
         continue;
      const bool dom_exit = nir_block_dominates(block, succ);
      const bool direct_body = block_is_direct_loop_body(block, loop);
      const bool is_cond = !dom_exit && !direct_body;

      nir_foreach_instr(instr, block) {
         bool is_spec_const = cutset_instr_is_spec_const_load(instr);
         /* In conditional blocks, only allow load_constant_agx (which Borealis
          * robustness lowering bounds-clamps to the zero page before setting
          * ACCESS_CAN_SPECULATE); keep raw load_global_constant direct-only. */
         bool load_ok = is_spec_const &&
                        (!is_cond ||
                         nir_instr_as_intrinsic(instr)->intrinsic ==
                            nir_intrinsic_load_constant_agx);
         bool ok = cutset_alu_is_pure_trap_free(instr) || load_ok;
         if (ok) {
            util_dynarray_append(&cands, instr);
            util_dynarray_append(&cands_is_cond, is_cond);
         }
      }
   }

   const unsigned nr_cands = util_dynarray_num_elements(&cands, nir_instr *);
   if (nr_cands == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   nir_instr **carr = cands.data;
   bool *cand_is_cond = cands_is_cond.data;
   int *cand_idx = ralloc_array(mem_ctx, int, impl->ssa_alloc);
   for (unsigned i = 0; i < impl->ssa_alloc; ++i)
      cand_idx[i] = -1;
   for (unsigned i = 0; i < nr_cands; ++i)
      cand_idx[nir_instr_def(carr[i])->index] = (int)i;

   bool *is_inv = rzalloc_array(mem_ctx, bool, nr_cands);
   bool changed;
   do {
      changed = false;
      for (unsigned i = 0; i < nr_cands; ++i) {
         if (is_inv[i])
            continue;
         nir_instr *instr = carr[i];
         const unsigned nsrcs = cutset_instr_num_srcs(instr);
         bool ok = true;
         for (unsigned s = 0; s < nsrcs; ++s) {
            nir_def *sd = cutset_instr_src(instr, s)->ssa;
            nir_instr *si = nir_def_instr(sd);
            if (pn_is_clonable_leaf(si))
               continue;
            if (!pn_block_inside_loop(si->block, loop)) {
               if (!nir_block_dominates(si->block, pre)) {
                  ok = false;
                  break;
               }
               continue;
            }
            int idx = sd->index < impl->ssa_alloc ? cand_idx[sd->index] : -1;
            if (idx < 0 || !is_inv[idx]) {
               ok = false;
               break;
            }
         }
         if (ok) {
            is_inv[i] = true;
            changed = true;
         }
      }
   } while (changed);

   unsigned *uf = ralloc_array(mem_ctx, unsigned, nr_cands);
   for (unsigned i = 0; i < nr_cands; ++i)
      uf[i] = i;

   unsigned nr_inv = 0;
   for (unsigned i = 0; i < nr_cands; ++i) {
      if (!is_inv[i])
         continue;
      nr_inv++;
      const unsigned nsrcs = cutset_instr_num_srcs(carr[i]);
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = cutset_instr_src(carr[i], s)->ssa;
         int src_i = sd->index < impl->ssa_alloc ? cand_idx[sd->index] : -1;
         if (src_i >= 0 && is_inv[src_i]) {
            unsigned ra = pn_uf_find(uf, i);
            unsigned rb = pn_uf_find(uf, (unsigned)src_i);
            if (ra != rb)
               uf[rb] = ra;
         }
      }
   }

   if (nr_inv == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   struct util_dynarray proposals;
   util_dynarray_init(&proposals, mem_ctx);
   bool *visited_root = rzalloc_array(mem_ctx, bool, nr_cands);

   for (unsigned i = 0; i < nr_cands; ++i) {
      if (!is_inv[i])
         continue;
      unsigned root = pn_uf_find(uf, i);
      if (visited_root[root])
         continue;
      visited_root[root] = true;

      bool *comp_set = rzalloc_array(mem_ctx, bool, nr_cands);
      for (unsigned j = 0; j < nr_cands; ++j)
         comp_set[j] = is_inv[j] && pn_uf_find(uf, j) == root;

      bool *pruned = ralloc_array(mem_ctx, bool, nr_cands);
      memcpy(pruned, comp_set, nr_cands * sizeof(bool));
      cutset_prune_redundant_leaves(&est, carr, cand_idx, pruned, nr_cands);

      struct cutset_metrics pm;
      cutset_evaluate(&est, loop, pre, carr, cand_idx, cand_is_cond, pruned,
                      nr_cands, &pm, mem_ctx);

      struct cutset_proposal prop = {0};
      if (cutset_is_eligible(&pm)) {
         prop.in_set = pruned;
         prop.metrics = pm;
         /* Also prepare a tighter SFU-prefix fallback if this component has
          * net_halves > 0 and >= 2 SFUs, in case the full pruned set does not
          * fit occ_max. */
         if (pm.net_halves > 0 && pm.sfu_ops >= 2) {
            for (unsigned k = 2; k >= 1; --k) {
               bool *sub = rzalloc_array(mem_ctx, bool, nr_cands);
               if (cutset_build_sfu_prefix(&est, carr, cand_idx, comp_set,
                                           nr_cands, k, false, sub)) {
                  struct cutset_metrics sm;
                  cutset_evaluate(&est, loop, pre, carr, cand_idx, cand_is_cond,
                                  sub, nr_cands, &sm, mem_ctx);
                  if (cutset_is_eligible(&sm) && sm.net_halves < pm.net_halves) {
                     prop.fallback_set = sub;
                     prop.fallback_metrics = sm;
                     prop.has_fallback = true;
                     break;
                  }
               }
            }
         }
      } else {
         /* Component was too wide (e.g. HeavyMarch b3 GGX basis): try tighter
          * SFU-prefix cut-sets (2 SFUs, then 1 SFU). If the 2-SFU prefix has
          * net_halves > 0, also keep the 1-SFU prefix as a tighter fallback
          * (e.g. HeavyMarch b3 normalize prefix has net_halves == 0). */
         for (unsigned k = 2; k >= 1; --k) {
            bool *sub = rzalloc_array(mem_ctx, bool, nr_cands);
            if (cutset_build_sfu_prefix(&est, carr, cand_idx, comp_set,
                                        nr_cands, k, false, sub)) {
               struct cutset_metrics sm;
               cutset_evaluate(&est, loop, pre, carr, cand_idx, cand_is_cond,
                               sub, nr_cands, &sm, mem_ctx);
               if (cutset_is_eligible(&sm)) {
                  if (!prop.in_set) {
                     prop.in_set = sub;
                     prop.metrics = sm;
                     if (sm.net_halves <= 0)
                        break;
                  } else if (sm.net_halves < prop.metrics.net_halves) {
                     prop.fallback_set = sub;
                     prop.fallback_metrics = sm;
                     prop.has_fallback = true;
                     break;
                  }
               }
            }
         }
      }

      /* If neither the component nor its SFU prefixes are pressure-neutral,
       * fall back to the bare backward closure of its first SFU(s), without
       * their finish ops. That closure often replaces one live-through input
       * with one live-through result (net_halves <= 0) when the finish ops'
       * other operands are live in the loop anyway, e.g. the rsqrt of an
       * outer-loop normalize whose dot product was already hoisted. */
      if (!prop.in_set ||
          (prop.metrics.net_halves > 0 &&
           (!prop.has_fallback || prop.fallback_metrics.net_halves > 0))) {
         for (unsigned k = 1; k <= 2; ++k) {
            bool *sub = rzalloc_array(mem_ctx, bool, nr_cands);
            if (!cutset_build_sfu_prefix(&est, carr, cand_idx, comp_set,
                                         nr_cands, k, true, sub))
               break;
            struct cutset_metrics sm;
            cutset_evaluate(&est, loop, pre, carr, cand_idx, cand_is_cond, sub,
                            nr_cands, &sm, mem_ctx);
            if (sm.net_halves > 0 || !cutset_is_eligible(&sm))
               continue;
            if (!prop.in_set) {
               prop.in_set = sub;
               prop.metrics = sm;
            } else {
               prop.fallback_set = sub;
               prop.fallback_metrics = sm;
               prop.has_fallback = true;
            }
            break;
         }
      }

      if (!prop.in_set)
         continue;

      unsigned denom = prop.metrics.net_halves <= 0
                          ? 1u
                          : (unsigned)(prop.metrics.net_halves + 1);
      prop.score = (prop.metrics.benefit * 16u) / denom;
      if (prop.metrics.net_halves <= 0)
         prop.score += 10000u;
      util_dynarray_append(&proposals, prop);
   }

   unsigned nr_props =
      util_dynarray_num_elements(&proposals, struct cutset_proposal);
   if (nr_props == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   /* Sort proposals by ROI score descending (small list, simple selection). */
   struct cutset_proposal *parr = proposals.data;
   for (unsigned a = 0; a < nr_props; ++a) {
      unsigned best = a;
      for (unsigned b = a + 1; b < nr_props; ++b) {
         if (parr[b].score > parr[best].score)
            best = b;
      }
      if (best != a) {
         struct cutset_proposal tmp = parr[a];
         parr[a] = parr[best];
         parr[best] = tmp;
      }
   }

   bool hoisted_any = false;
   unsigned hoisted_count = 0;
   /* On heavy shaders (occ_max >= 144, e.g. HeavyMarch/VolFog/TileLight),
    * cap total net live-through growth added per loop at 4 halves across all
    * rounds so multiple cut-sets cannot accumulate into occupancy drops or
    * backend RA spills, while still admitting pressure-neutral (net_halves <= 0)
    * and high-ROI tiny-footprint cut-sets. */
   const unsigned max_loop_added = initial_occ_max >= 144 ? 4u : 12u;
   struct util_dynarray to_hoist;
   util_dynarray_init(&to_hoist, mem_ctx);

   for (unsigned p = 0; p < nr_props && hoisted_count < 6; ++p) {
      const bool *chosen = parr[p].in_set;
      const struct cutset_metrics *cm = &parr[p].metrics;
      for (unsigned attempt = 0; attempt < 2; ++attempt) {
         if (attempt == 1) {
            if (!parr[p].has_fallback)
               break;
            chosen = parr[p].fallback_set;
            cm = &parr[p].fallback_metrics;
         }

         unsigned add_h = cm->net_halves > 0 ? (unsigned)cm->net_halves : 0u;
         if (add_h > 0 && *loop_added_halves + add_h > max_loop_added)
            continue;

         util_dynarray_clear(&to_hoist);
         for (unsigned j = 0; j < nr_cands; ++j) {
            if (chosen[j])
               util_dynarray_append(&to_hoist, carr[j]);
         }
         unsigned nr_hoist =
            util_dynarray_num_elements(&to_hoist, nir_instr *);
         if (nr_hoist == 0)
            continue;

         if (cutset_fits_occupancy(impl, encoding, budget, cap_rt_compute, loop,
                                   pre, util_dynarray_begin(&to_hoist),
                                   nr_hoist, initial_occ_max)) {
            cutset_commit_hoist(loop, pre, util_dynarray_begin(&to_hoist),
                                nr_hoist);
            nir_progress(true, impl, nir_metadata_control_flow);
            hoisted_any = true;
            hoisted_count++;
            *loop_added_halves += add_h;
            break;
         }
      }
   }

   ralloc_free(mem_ctx);
   return hoisted_any;
}

static bool
hoist_high_roi_cutsets_cf_list(nir_function_impl *impl,
                               enum agx_isa_encoding encoding, unsigned budget,
                               bool cap_rt_compute, struct exec_list *list,
                               unsigned initial_occ_max)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_high_roi_cutsets_cf_list(
            impl, encoding, budget, cap_rt_compute, &nif->then_list,
            initial_occ_max);
         progress |= hoist_high_roi_cutsets_cf_list(
            impl, encoding, budget, cap_rt_compute, &nif->else_list,
            initial_occ_max);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_high_roi_cutsets_cf_list(
            impl, encoding, budget, cap_rt_compute, &loop->body,
            initial_occ_max);
         progress |= hoist_high_roi_cutsets_cf_list(
            impl, encoding, budget, cap_rt_compute, &loop->continue_list,
            initial_occ_max);
         /* Run up to 2 rounds per loop so hoisting a 2-SFU prefix of a wider
          * invariant subgraph (e.g. HeavyMarch b3 GGX basis) exposes a second
          * high-ROI SFU cut-set if occupancy headroom still permits. */
         unsigned loop_added_halves = 0;
         for (unsigned round = 0; round < 2; ++round) {
            if (!hoist_high_roi_cutsets_loop(impl, encoding, budget,
                                             cap_rt_compute, loop,
                                             initial_occ_max,
                                             &loop_added_halves))
               break;
            progress = true;
         }
      }
   }
   return progress;
}

static bool
agx_nir_opt_licm_high_roi_cutsets(nir_shader *shader,
                                  enum agx_isa_encoding encoding,
                                  unsigned budget, bool cap_rt_compute)
{
   bool any = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_live_defs);
      if (cf_list_has_unsafe_preheader_loop(&impl->body, true)) {
         nir_no_progress(impl);
         continue;
      }

      /* Compute the function's initial occupancy ceiling once so greedy
       * hoisting never crosses an occupancy cliff or exceeds `budget`. */
      void *mem_ctx = ralloc_context(NULL);
      BITSET_DECLARE(stack_live, 4096);
      BITSET_WORD *est_live =
         impl->ssa_alloc <= 4096 ? stack_live
                                 : BITSET_RZALLOC(mem_ctx, impl->ssa_alloc);
      struct licm_estimate est = {
         .encoding = encoding,
         .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
         .mem_ctx = mem_ctx,
         .live = est_live,
         .ssa_alloc = impl->ssa_alloc,
      };
      const unsigned max_file =
         encoding == AGX_ISA_ENCODING_AGX3B ? AGX3B_NUM_REGS : 256u;
      unsigned impl_limit = MIN2(budget, max_file);
      if (cap_rt_compute && !impl->function->is_preamble)
         impl_limit = MIN2(impl_limit, AGX_M5_RT_REGISTER_BUDGET);
      scan_shader_ra_props(&est, impl, &impl_limit);

      unsigned func_base = 0;
      struct util_dynarray tmp;
      util_dynarray_init(&tmp, mem_ctx);
      nir_foreach_block(block, impl) {
         util_dynarray_clear(&tmp);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_phi)
               util_dynarray_append(&tmp, instr);
         }
         unsigned pk = block_peak_instrs(
            &est, block, &block->live_out, NULL, util_dynarray_begin(&tmp),
            util_dynarray_num_elements(&tmp, nir_instr *));
         func_base = MAX2(func_base, pk);
      }

      const unsigned limit =
         ROUND_DOWN_TO(MIN2(impl_limit, max_file), est.align);
      const unsigned base_demand = ALIGN_POT(func_base + est.reserve, est.align);
      const unsigned occ_max =
         base_demand <= limit
            ? MIN2(limit,
                   ROUND_DOWN_TO(
                      agx_occupancy_for_register_count(base_demand).max_registers,
                      est.align))
            : 0u;
      ralloc_free(mem_ctx);

      if (occ_max == 0) {
         nir_no_progress(impl);
         continue;
      }

      bool progress = hoist_high_roi_cutsets_cf_list(
         impl, encoding, budget, cap_rt_compute, &impl->body, occ_max);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return any;
}

/*
 * Run nir_opt_licm if no loop or shader peak's estimated register demand would
 * exceed budget halves or cross an occupancy step with the invariants hoisted.
 * Low-pressure loops (<=48 NIR halves post-LICM) allow general speculative
 * hoisting of pure non-trapping ALU from direct loop bodies; medium-pressure
 * loops containing direct-body transcendentals (<=56 NIR halves post-LICM)
 * hoist only the invariant SFU chain so unrelated address math stays unhoisted
 * and full 1024-thread occupancy is preserved. All higher-pressure shaders
 * use exit-dominating blocks only (NULL filter), followed by pressure-neutral
 * per-chain hoisting (net_live_halves <= 0) and high-ROI cut-set / conditional-
 * block hoisting strictly bounded by the shader's occupancy ceiling.
 */
bool
agx_nir_opt_licm_for_encoding(nir_shader *shader, enum agx_isa_encoding encoding,
                              unsigned budget, bool cap_rt_compute)
{
   bool any_hoist = false;
   bool progress = false;
   if (simulate_shader_licm(shader, encoding, budget, cap_rt_compute,
                            LICM_SPEC_ALL, &any_hoist)) {
      if (any_hoist)
         progress |= nir_opt_licm(shader, agx_licm_filter_all);
      progress |= agx_nir_opt_licm_high_roi_cutsets(shader, encoding, budget,
                                                    cap_rt_compute);
      return progress;
   }

   if (shader_has_direct_body_sfu(shader) &&
       simulate_shader_licm(shader, encoding, budget, cap_rt_compute,
                            LICM_SPEC_SFU_CHAIN, &any_hoist)) {
      if (any_hoist)
         progress |= nir_opt_licm(shader, agx_licm_filter_sfu);
      progress |= agx_nir_opt_licm_pressure_neutral(shader, encoding);
      progress |= agx_nir_opt_licm_high_roi_cutsets(shader, encoding, budget,
                                                    cap_rt_compute);
      return progress;
   }

   if (simulate_shader_licm(shader, encoding, budget, cap_rt_compute,
                            LICM_SPEC_NONE, &any_hoist) &&
       any_hoist) {
      progress |= nir_opt_licm(shader, NULL);
   }

   progress |= agx_nir_opt_licm_pressure_neutral(shader, encoding);
   progress |= agx_nir_opt_licm_high_roi_cutsets(shader, encoding, budget,
                                                 cap_rt_compute);
   return progress;
}

bool
agx_nir_opt_licm(nir_shader *shader, unsigned budget, bool cap_rt_compute)
{
   return agx_nir_opt_licm_for_encoding(shader, AGX_ISA_ENCODING_AGX3C, budget,
                                        cap_rt_compute);
}

bool
agx_nir_opt_licm_direct_sfu(nir_shader *shader, unsigned budget)
{
   if (!shader_has_direct_body_sfu(shader))
      return false;

   bool any_hoist = false;
   if (!simulate_shader_licm(shader, AGX_ISA_ENCODING_AGX3C, budget, false,
                             LICM_SPEC_SFU_CHAIN, &any_hoist) ||
       !any_hoist)
      return false;

   return nir_opt_licm(shader, agx_licm_filter_sfu);
}

bool
agx_nir_opt_licm_direct_const_loads(nir_shader *shader, unsigned budget)
{
   if (!shader_has_direct_body_const_load(shader))
      return false;

   bool any_hoist = false;
   if (!simulate_shader_licm(shader, AGX_ISA_ENCODING_AGX3C, budget, false,
                             LICM_SPEC_CONST_LOAD_CHAIN, &any_hoist) ||
       !any_hoist)
      return false;

   return nir_opt_licm(shader, agx_licm_filter_const_load);
}

bool
agx_nir_opt_licm_agx2_integer(nir_shader *shader, unsigned budget)
{
   bool any_hoist = false;
   if (!simulate_shader_licm(shader, AGX_ISA_ENCODING_AGX2, budget, false,
                             LICM_SPEC_AGX2_INTEGER, &any_hoist) || !any_hoist)
      return false;

   return nir_opt_licm(shader, agx2_integer_licm_filter);
}

static bool
sink_instr_is_pure(const nir_instr *instr, bool aggressive)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         return false;
      default:
         return true;
      }
   }
   case nir_instr_type_intrinsic: {
      /* Strict pure allowlist: rejects derivatives (ddx/ddy), discard/demote,
       * tilebuffer/fbfetch/interlock, interpolated loads, and all memory or
       * subgroup ops so sinking is safe on both compute and fragment stages. */
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_kernel_input:
         return true;
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_frag_coord_xy:
      case nir_intrinsic_load_sample_id:
      case nir_intrinsic_load_sample_pos:
      case nir_intrinsic_load_front_face:
      case nir_intrinsic_load_layer_id:
      case nir_intrinsic_load_view_index:
         return aggressive;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
sink_tex_is_safe_readonly(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txl)
      return false;
   if (nir_tex_instr_has_implicit_derivative(tex) || tex->is_sparse)
      return false;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;
   if (tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->texture_2_non_uniform || tex->sampler_2_non_uniform)
      return false;
   return true;
}

static bool
instr_blocks_tex_sink(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (!(nir_intrinsic_infos[intr->intrinsic].flags &
         NIR_INTRINSIC_CAN_ELIMINATE))
      return true;
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return true;
   return false;
}

static bool
is_zero_reg_remat_leaf(const nir_instr *instr, bool aggressive)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_kernel_input:
      return true;
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_xy:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_view_index:
      return aggressive;
   default:
      return false;
   }
}

static bool
is_cheap_live_remat_alu(const nir_alu_instr *alu)
{
   if (alu->def.num_components > 4)
      return false;
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_bcsel:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ineg:
   case nir_op_iabs:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_f2f16:
   case nir_op_f2f32:
   case nir_op_u2f32:
   case nir_op_i2f32:
   case nir_op_u2f16:
   case nir_op_i2f16:
   case nir_op_f2u32:
   case nir_op_f2i32:
   case nir_op_u2u32:
   case nir_op_i2i32:
   case nir_op_u2u16:
   case nir_op_i2i16:
   case nir_op_u2u64:
   case nir_op_i2i64:
   case nir_op_pack_64_2x32_split:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_b2i32:
   case nir_op_b2i16:
   case nir_op_b2b1:
   case nir_op_b2b32:
      return true;
   default:
      return false;
   }
}

struct sink_remat_ctx {
   struct hash_table *visited;
   unsigned count;
   unsigned max_ops;
   bool ok;
   bool aggressive;
   unsigned pre_limit_block_idx;
   nir_block *before_end;
};

static bool check_sink_remat_def(nir_def *def, struct sink_remat_ctx *ctx);

static bool
check_sink_remat_src(nir_src *src, void *data)
{
   struct sink_remat_ctx *ctx = data;
   if (!check_sink_remat_def(src->ssa, ctx)) {
      ctx->ok = false;
      return false;
   }
   return true;
}

static bool
check_sink_remat_def(nir_def *def, struct sink_remat_ctx *ctx)
{
   if (!ctx->ok)
      return false;
   if (_mesa_hash_table_search(ctx->visited, def))
      return true;
   nir_instr *instr = nir_def_instr(def);
   const bool pre_ok = ctx->aggressive
                          ? nir_block_dominates(instr->block, ctx->before_end)
                          : (instr->block->index <= ctx->pre_limit_block_idx);
   if (!pre_ok || nir_block_is_unreachable(instr->block)) {
      ctx->ok = false;
      return false;
   }
   if (is_zero_reg_remat_leaf(instr, ctx->aggressive)) {
      _mesa_hash_table_insert(ctx->visited, def, (void *)1);
      if (instr->type != nir_instr_type_load_const &&
          instr->type != nir_instr_type_undef) {
         if (++ctx->count > ctx->max_ops) {
            ctx->ok = false;
            return false;
         }
         nir_foreach_src(instr, check_sink_remat_src, ctx);
         return ctx->ok;
      }
      return true;
   }
   if (instr->type != nir_instr_type_alu ||
       !sink_instr_is_pure(instr, ctx->aggressive)) {
      ctx->ok = false;
      return false;
   }
   if (++ctx->count > ctx->max_ops) {
      ctx->ok = false;
      return false;
   }
   _mesa_hash_table_insert(ctx->visited, def, (void *)1);
   nir_foreach_src(instr, check_sink_remat_src, ctx);
   return ctx->ok;
}

static nir_def *
clone_sink_remat_def(nir_shader *shader, nir_def *def,
                     struct hash_table *clone_map)
{
   struct hash_entry *e = _mesa_hash_table_search(clone_map, def);
   if (e)
      return e->data;

   nir_instr *orig = nir_def_instr(def);
   if (orig->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(orig);
      unsigned ns = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < ns; i++)
         clone_sink_remat_def(shader, alu->src[i].src.ssa, clone_map);
   } else if (orig->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(orig);
      unsigned ns = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < ns; i++)
         clone_sink_remat_def(shader, intr->src[i].ssa, clone_map);
   }

   nir_instr *cloned = nir_instr_clone_deep(shader, orig, clone_map);
   nir_cursor *cur = _mesa_hash_table_search(clone_map, NULL)->data;
   nir_instr_insert(*cur, cloned);
   *cur = nir_after_instr(cloned);
   nir_def *cdef = nir_instr_def(cloned);
   _mesa_hash_table_insert(clone_map, def, cdef);
   return cdef;
}

static unsigned
cf_node_peak_from_blocks(nir_cf_node *node, const unsigned *block_peaks)
{
   unsigned peak = 0;
   nir_foreach_block_in_cf_node(block, node)
      peak = MAX2(peak, block_peaks[block->index]);
   return peak;
}

static bool
cf_list_has_high_peak_loop(struct exec_list *list, const unsigned *block_peaks,
                           unsigned min_peak)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_node_peak_from_blocks(&loop->cf_node, block_peaks) >= min_peak ||
             cf_list_has_high_peak_loop(&loop->body, block_peaks, min_peak))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_high_peak_loop(&nif->then_list, block_peaks, min_peak) ||
             cf_list_has_high_peak_loop(&nif->else_list, block_peaks, min_peak))
            return true;
      }
   }
   return false;
}

static nir_block *
src_use_block_for_dom(nir_src *use)
{
   if (nir_src_is_if(use))
      return nir_src_get_block(use);

   nir_instr *user = nir_src_use_instr(use);
   if (user->type == nir_instr_type_phi) {
      nir_phi_src *psrc = exec_node_data(nir_phi_src, use, src);
      return psrc->pred;
   }
   return user->block;
}

static unsigned
sink_uf_find(unsigned *parent, unsigned x)
{
   while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
   }
   return x;
}

static void
sink_uf_union(unsigned *parent, unsigned a, unsigned b)
{
   a = sink_uf_find(parent, a);
   b = sink_uf_find(parent, b);
   if (a != b)
      parent[b] = a;
}

static bool
def_has_use_across_node(const nir_def *src, const BITSET_WORD *sinkable,
                        unsigned ssa_alloc, nir_block *before_end,
                        nir_block *after, bool aggressive)
{
   const unsigned pre_limit = before_end->index;
   const unsigned after_idx = after->index;
   nir_foreach_use_including_if(use, src) {
      nir_block *ub = nir_src_get_block(use);
      if (nir_block_is_unreachable(ub))
         continue;
      if (!nir_src_is_if(use) && sinkable) {
         nir_def *pdef = nir_instr_def(nir_src_use_instr(use));
         if (pdef && pdef->index < ssa_alloc &&
             BITSET_TEST(sinkable, pdef->index))
            continue;
      }
      if (!aggressive) {
         if (ub->index > pre_limit)
            return true;
         continue;
      }
      if (ub->index > pre_limit && ub->index < after_idx)
         return true;
      if (nir_block_dominates(after, ub))
         return true;
      if (ub->index >= after_idx && src->index < ssa_alloc &&
          u_sparse_bitset_test(&after->live_in, src->index))
         return true;
   }
   return false;
}

struct pass_c_remat_ctx {
   struct hash_table *visited;
   struct util_dynarray *live_leaves;
   nir_def *root_def;
   nir_block *before_end;
   nir_block *after;
   unsigned ssa_alloc;
   unsigned count;
   unsigned max_ops;
   bool ok;
};

static bool check_pass_c_def(nir_def *def, struct pass_c_remat_ctx *ctx);

static bool
check_pass_c_src(nir_src *src, void *data)
{
   struct pass_c_remat_ctx *ctx = data;
   if (!check_pass_c_def(src->ssa, ctx)) {
      ctx->ok = false;
      return false;
   }
   return true;
}

static bool
check_pass_c_def(nir_def *def, struct pass_c_remat_ctx *ctx)
{
   if (!ctx->ok)
      return false;
   if (_mesa_hash_table_search(ctx->visited, def))
      return true;
   nir_instr *instr = nir_def_instr(def);
   if (!nir_block_dominates(instr->block, ctx->before_end) ||
       nir_block_is_unreachable(instr->block)) {
      ctx->ok = false;
      return false;
   }
   if (is_zero_reg_remat_leaf(instr, true)) {
      _mesa_hash_table_insert(ctx->visited, def, (void *)1);
      if (instr->type != nir_instr_type_load_const &&
          instr->type != nir_instr_type_undef) {
         if (++ctx->count > ctx->max_ops) {
            ctx->ok = false;
            return false;
         }
         nir_foreach_src(instr, check_pass_c_src, ctx);
         return ctx->ok;
      }
      return true;
   }
   if (def != ctx->root_def &&
       def_has_use_across_node(def, NULL, ctx->ssa_alloc, ctx->before_end,
                               ctx->after, true)) {
      _mesa_hash_table_insert(ctx->visited, def, (void *)1);
      util_dynarray_append(ctx->live_leaves, def);
      return true;
   }
   if (instr->type != nir_instr_type_alu ||
       !is_cheap_live_remat_alu(nir_instr_as_alu(instr))) {
      ctx->ok = false;
      return false;
   }
   if (++ctx->count > ctx->max_ops) {
      ctx->ok = false;
      return false;
   }
   _mesa_hash_table_insert(ctx->visited, def, (void *)1);
   nir_foreach_src(instr, check_pass_c_src, ctx);
   return ctx->ok;
}

struct sink_src_scan_ctx {
   const struct licm_estimate *est;
   const BITSET_WORD *sinkable;
   const unsigned *cand_idx;
   unsigned *first_reader;
   unsigned *uf_parent;
   unsigned *comp_added;
   unsigned cur_idx;
   nir_block *before_end;
   nir_block *after;
   bool aggressive;
   bool phase_add;
};

static bool
sink_scan_src_cb(nir_src *src, void *state)
{
   struct sink_src_scan_ctx *ctx = state;
   nir_def *def = src->ssa;
   if (!def || def->index >= ctx->est->ssa_alloc)
      return true;
   if (BITSET_TEST(ctx->sinkable, def->index)) {
      if (!ctx->phase_add)
         sink_uf_union(ctx->uf_parent, ctx->cur_idx, ctx->cand_idx[def->index]);
      return true;
   }
   nir_instr *dinstr = nir_def_instr(def);
   if (dinstr->type == nir_instr_type_load_const ||
       dinstr->type == nir_instr_type_undef ||
       ctx->est->halves[def->index] == 0)
      return true;
   if (def_has_use_across_node(def, ctx->sinkable, ctx->est->ssa_alloc,
                               ctx->before_end, ctx->after, ctx->aggressive))
      return true;

   if (!ctx->phase_add) {
      if (ctx->first_reader[def->index] == UINT32_MAX)
         ctx->first_reader[def->index] = ctx->cur_idx;
      else
         sink_uf_union(ctx->uf_parent, ctx->cur_idx,
                       ctx->first_reader[def->index]);
   } else if (ctx->first_reader[def->index] == ctx->cur_idx) {
      unsigned root = sink_uf_find(ctx->uf_parent, ctx->cur_idx);
      ctx->comp_added[root] += ctx->est->halves[def->index];
      ctx->first_reader[def->index] = UINT32_MAX;
   }
   return true;
}

static bool
sink_past_single_cf_node(nir_shader *shader, nir_function_impl *impl,
                         nir_cf_node *node, unsigned node_peak,
                         const struct licm_estimate *est,
                         const unsigned *side_effect_prefix, bool aggressive,
                         void *mem_ctx)
{
   nir_cf_node *next = nir_cf_node_next(node);
   if (!next || next->type != nir_cf_node_block)
      return false;
   nir_block *after = nir_cf_node_as_block(next);
   if (nir_block_is_unreachable(after))
      return false;
   nir_cf_node *prev = nir_cf_node_prev(node);
   if (!prev || prev->type != nir_cf_node_block)
      return false;
   nir_block *before_end = nir_cf_node_as_block(prev);
   if (nir_block_ends_in_jump(before_end) ||
       nir_block_is_unreachable(before_end))
      return false;

   const unsigned pre_limit = before_end->index;
   bool impl_progress = false;

   /* Pass A: sink pure epilogue-only defs (and in aggressive mode, safe
    * read-only explicit-LOD txf/txl loads across imm_dom pre-region blocks),
    * skipping connected components whose external pre-loop inputs would cost
    * more live half-registers across the region than the sunk outputs free. */
   BITSET_WORD *sinkable = BITSET_RZALLOC(mem_ctx, est->ssa_alloc);
   unsigned *cand_idx = ralloc_array(mem_ctx, unsigned, est->ssa_alloc);
   struct util_dynarray cand_instrs = UTIL_DYNARRAY_INIT;

   nir_block *b = before_end;
   while (b) {
      if (nir_block_is_unreachable(b))
         break;
      const bool tex_ok_in_block =
         aggressive &&
         side_effect_prefix[after->index] == side_effect_prefix[b->index + 1];
      bool seen_se_after = false;

      nir_foreach_instr_reverse(instr, b) {
         if (aggressive && instr_blocks_tex_sink(instr)) {
            seen_se_after = true;
            continue;
         }
         nir_def *def = nir_instr_def(instr);
         if (!def || def->index >= est->ssa_alloc ||
             instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            continue;
         const bool ok_pure = sink_instr_is_pure(instr, aggressive);
         const bool ok_tex = !ok_pure && tex_ok_in_block && !seen_se_after &&
                             sink_tex_is_safe_readonly(instr);
         if (!ok_pure && !ok_tex)
            continue;
         if (list_is_empty(&def->uses))
            continue;
         bool all_after = true;
         nir_foreach_use_including_if(use, def) {
            nir_block *ub = src_use_block_for_dom(use);
            if (nir_block_is_unreachable(ub)) {
               all_after = false;
               break;
            }
            if (nir_block_dominates(after, ub))
               continue;
            if (!nir_src_is_if(use)) {
               nir_def *pdef = nir_instr_def(nir_src_use_instr(use));
               if (pdef && pdef->index < est->ssa_alloc &&
                   BITSET_TEST(sinkable, pdef->index))
                  continue;
            }
            all_after = false;
            break;
         }
         if (!all_after)
            continue;

         unsigned idx = util_dynarray_num_elements(&cand_instrs, nir_instr *);
         BITSET_SET(sinkable, def->index);
         cand_idx[def->index] = idx;
         util_dynarray_append(&cand_instrs, instr);
      }
      if (aggressive) {
         b = b->imm_dom;
      } else {
         nir_cf_node *pnode = nir_cf_node_prev(&b->cf_node);
         b = (pnode && pnode->type == nir_cf_node_block)
                ? nir_cf_node_as_block(pnode)
                : NULL;
      }
   }

   unsigned ncand = util_dynarray_num_elements(&cand_instrs, nir_instr *);
   if (ncand > 0) {
      nir_instr **cands = util_dynarray_begin(&cand_instrs);
      unsigned *uf_parent = ralloc_array(mem_ctx, unsigned, ncand);
      unsigned *comp_saved = rzalloc_array(mem_ctx, unsigned, ncand);
      unsigned *comp_added = rzalloc_array(mem_ctx, unsigned, ncand);
      unsigned *first_reader = ralloc_array(mem_ctx, unsigned, est->ssa_alloc);
      for (unsigned i = 0; i < ncand; i++)
         uf_parent[i] = i;
      memset(first_reader, 0xff, est->ssa_alloc * sizeof(unsigned));

      struct sink_src_scan_ctx sctx = {
         .est = est,
         .sinkable = sinkable,
         .cand_idx = cand_idx,
         .first_reader = first_reader,
         .uf_parent = uf_parent,
         .comp_added = comp_added,
         .before_end = before_end,
         .after = after,
         .aggressive = aggressive,
         .phase_add = false,
      };
      for (unsigned i = 0; i < ncand; i++) {
         sctx.cur_idx = i;
         nir_foreach_src(cands[i], sink_scan_src_cb, &sctx);
      }
      sctx.phase_add = true;
      for (unsigned i = 0; i < ncand; i++) {
         sctx.cur_idx = i;
         nir_foreach_src(cands[i], sink_scan_src_cb, &sctx);

         nir_def *def = nir_instr_def(cands[i]);
         bool live_after = false;
         nir_foreach_use_including_if(use, def) {
            nir_block *ub = src_use_block_for_dom(use);
            if (!nir_block_is_unreachable(ub) &&
                nir_block_dominates(after, ub)) {
               live_after = true;
               break;
            }
         }
         if (live_after)
            comp_saved[sink_uf_find(uf_parent, i)] += est->halves[def->index];
      }

      for (unsigned i = 0; i < ncand; i++) {
         unsigned root = sink_uf_find(uf_parent, i);
         if (comp_added[root] <= comp_saved[root]) {
            nir_instr_remove(cands[i]);
            nir_instr_insert(nir_after_phis(after), cands[i]);
            impl_progress = true;
         }
      }
   }
   util_dynarray_fini(&cand_instrs);

   /* Pass B: rematerialize pure zero-reg-leaf trees live into after. */
   struct hash_table *clone_map = _mesa_pointer_hash_table_create(mem_ctx);
   nir_cursor cur = nir_after_phis(after);
   _mesa_hash_table_insert(clone_map, NULL, &cur);

   if (aggressive) {
      for (nir_block *blk = before_end; blk; blk = blk->imm_dom) {
         if (nir_block_is_unreachable(blk))
            break;
         nir_foreach_instr(instr, blk) {
            nir_def *def = nir_instr_def(instr);
            if (!def || def->index >= est->ssa_alloc ||
                est->halves[def->index] == 0)
               continue;
            bool has_after_use = false;
            nir_foreach_use_including_if(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (!nir_block_is_unreachable(ub) &&
                   nir_block_dominates(after, ub)) {
                  has_after_use = true;
                  break;
               }
            }
            if (!has_after_use)
               continue;

            struct hash_table *vis = _mesa_pointer_hash_table_create(mem_ctx);
            struct sink_remat_ctx rctx = {
               .visited = vis,
               .count = 0,
               .max_ops = 64,
               .ok = true,
               .aggressive = true,
               .pre_limit_block_idx = pre_limit,
               .before_end = before_end,
            };
            bool ok = check_sink_remat_def(def, &rctx);
            _mesa_hash_table_destroy(vis, NULL);
            if (!ok)
               continue;

            nir_def *rep = clone_sink_remat_def(shader, def, clone_map);
            nir_foreach_use_including_if_safe(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (!nir_block_is_unreachable(ub) &&
                   nir_block_dominates(after, ub))
                  nir_src_rewrite(use, rep);
            }
            impl_progress = true;
         }
      }
   } else {
      nir_foreach_block(blk, impl) {
         if (blk->index > pre_limit)
            break;
         if (nir_block_is_unreachable(blk) ||
             !nir_block_dominates(blk, before_end))
            continue;
         nir_foreach_instr(instr, blk) {
            nir_def *def = nir_instr_def(instr);
            if (!def || def->index >= est->ssa_alloc ||
                est->halves[def->index] == 0)
               continue;
            bool has_after_use = false;
            nir_foreach_use_including_if(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (!nir_block_is_unreachable(ub) &&
                   nir_block_dominates(after, ub)) {
                  has_after_use = true;
                  break;
               }
            }
            if (!has_after_use)
               continue;

            struct hash_table *vis = _mesa_pointer_hash_table_create(mem_ctx);
            struct sink_remat_ctx rctx = {
               .visited = vis,
               .count = 0,
               .max_ops = 64,
               .ok = true,
               .aggressive = false,
               .pre_limit_block_idx = pre_limit,
               .before_end = before_end,
            };
            bool ok = check_sink_remat_def(def, &rctx);
            _mesa_hash_table_destroy(vis, NULL);
            if (!ok)
               continue;

            nir_def *rep = clone_sink_remat_def(shader, def, clone_map);
            nir_foreach_use_including_if_safe(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (!nir_block_is_unreachable(ub) &&
                   nir_block_dominates(after, ub))
                  nir_src_rewrite(use, rep);
            }
            impl_progress = true;
         }
      }
   }
   _mesa_hash_table_destroy(clone_map, NULL);

   /* Pass C (aggressive mode only): on high-pressure loops (>= 96 halves on
    * AGX3B, >= 120 halves on AGX3C), rematerialize 1-3 op cheap non-SFU ALU
    * values whose inputs are already live across the region so the derived
    * value dies before entering the loop. */
   const unsigned pass_c_min_peak =
      est->encoding == AGX_ISA_ENCODING_AGX3B ? 96u : 120u;
   if (aggressive && node_peak >= pass_c_min_peak) {
      struct hash_table *pass_c_map = _mesa_pointer_hash_table_create(mem_ctx);
      struct set *pinned_live = _mesa_pointer_set_create(mem_ctx);
      nir_cursor c_cur = nir_after_phis(after);
      _mesa_hash_table_insert(pass_c_map, NULL, &c_cur);
      const unsigned after_idx = after->index;

      for (nir_block *blk = before_end; blk; blk = blk->imm_dom) {
         if (nir_block_is_unreachable(blk))
            break;
         nir_foreach_instr_reverse(instr, blk) {
            if (instr->type != nir_instr_type_alu ||
                !is_cheap_live_remat_alu(nir_instr_as_alu(instr)))
               continue;
            nir_def *def = &nir_instr_as_alu(instr)->def;
            if (def->index >= est->ssa_alloc || est->halves[def->index] == 0)
               continue;
            if (_mesa_set_search(pinned_live, def))
               continue;

            bool has_after_use = false;
            bool has_other_across_use = false;
            nir_foreach_use_including_if(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (nir_block_is_unreachable(ub)) {
                  has_other_across_use = true;
                  break;
               }
               if (nir_block_dominates(after, ub)) {
                  has_after_use = true;
                  continue;
               }
               if (ub->index > pre_limit && ub->index < after_idx) {
                  has_other_across_use = true;
                  break;
               }
               if (ub->index >= after_idx &&
                   u_sparse_bitset_test(&after->live_in, def->index)) {
                  has_other_across_use = true;
                  break;
               }
            }
            if (!has_after_use || has_other_across_use)
               continue;

            struct hash_table *vis = _mesa_pointer_hash_table_create(mem_ctx);
            struct util_dynarray live_leaves = UTIL_DYNARRAY_INIT;
            struct pass_c_remat_ctx cctx = {
               .visited = vis,
               .live_leaves = &live_leaves,
               .root_def = def,
               .before_end = before_end,
               .after = after,
               .ssa_alloc = est->ssa_alloc,
               .count = 0,
               .max_ops = 3,
               .ok = true,
            };
            bool ok = check_pass_c_def(def, &cctx) && cctx.count >= 1;
            _mesa_hash_table_destroy(vis, NULL);
            if (!ok) {
               util_dynarray_fini(&live_leaves);
               continue;
            }

            util_dynarray_foreach(&live_leaves, nir_def *, lp) {
               _mesa_set_add(pinned_live, *lp);
               if (!_mesa_hash_table_search(pass_c_map, *lp))
                  _mesa_hash_table_insert(pass_c_map, *lp, *lp);
            }
            util_dynarray_fini(&live_leaves);

            nir_def *rep = clone_sink_remat_def(shader, def, pass_c_map);
            nir_foreach_use_including_if_safe(use, def) {
               nir_block *ub = src_use_block_for_dom(use);
               if (!nir_block_is_unreachable(ub) &&
                   nir_block_dominates(after, ub))
                  nir_src_rewrite(use, rep);
            }
            impl_progress = true;
         }
      }
      _mesa_set_destroy(pinned_live, NULL);
      _mesa_hash_table_destroy(pass_c_map, NULL);
   }

   return impl_progress;
}

static bool
sink_past_loops_in_cf_list(nir_shader *shader, nir_function_impl *impl,
                           struct exec_list *cf_list,
                           const struct licm_estimate *est,
                           const unsigned *block_peaks,
                           const unsigned *side_effect_prefix,
                           bool aggressive, void *mem_ctx)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= sink_past_loops_in_cf_list(
            shader, impl, &nif->then_list, est, block_peaks,
            side_effect_prefix, aggressive, mem_ctx);
         progress |= sink_past_loops_in_cf_list(
            shader, impl, &nif->else_list, est, block_peaks,
            side_effect_prefix, aggressive, mem_ctx);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* Keep bottom-up recursion into nested loops, but drop aggressive
          * imm_dom sinking inside loop->body so we never sink instructions
          * from outside the enclosing loop into its body. */
         progress |= sink_past_loops_in_cf_list(
            shader, impl, &loop->body, est, block_peaks,
            side_effect_prefix, false, mem_ctx);
      }

      unsigned node_peak = 0;
      bool high_loop = false;
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         node_peak = cf_node_peak_from_blocks(&loop->cf_node, block_peaks);
         high_loop = node_peak >= 96 ||
                     cf_list_has_high_peak_loop(&loop->body, block_peaks, 96);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         high_loop =
            cf_list_has_high_peak_loop(&nif->then_list, block_peaks, 96) ||
            cf_list_has_high_peak_loop(&nif->else_list, block_peaks, 96);
         node_peak = cf_node_peak_from_blocks(&nif->cf_node, block_peaks);
         if (aggressive && node_peak >= 192)
            high_loop = true;
      }

      if (high_loop) {
         /* sinkable, cand_idx and first_reader are per-node scratch indexed
          * by function-wide SSA numbers. No later node reads them.
          */
         void *node_ctx = ralloc_context(mem_ctx);
         progress |= sink_past_single_cf_node(
            shader, impl, node, node_peak, est, side_effect_prefix, aggressive,
            node_ctx);
         ralloc_free(node_ctx);
      }
   }

   return progress;
}

/*
 * Sink pure epilogue-only definitions past high-pressure loops (and
 * rematerialize pure system-value/uniform-rooted epilogue values after the
 * loop) so dead-inside-loop epilogue state does not occupy live-through
 * registers across the loop body.
 *
 * When `aggressive` is true (used only on spilling fragment retry compiles),
 * also recurse into nir_if branches at loop depth 0, walk imm_dom chains past
 * preceding ifs, include fragment system values, sink safe read-only explicit-
 * LOD txf/txl loads across side-effect-free regions, and run Pass C cheap
 * live-input rematerialization on >= 120-half loops.
 */
bool
agx_nir_opt_sink_past_loops_ex(nir_shader *shader,
                               enum agx_isa_encoding encoding,
                               bool aggressive)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_live_defs);

      void *mem_ctx = ralloc_context(NULL);
      BITSET_DECLARE(stack_live, 4096);
      BITSET_WORD *est_live =
         impl->ssa_alloc <= 4096 ? stack_live
                                 : BITSET_RZALLOC(mem_ctx, impl->ssa_alloc);
      struct licm_estimate est = {
         .encoding = encoding,
         .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
         .mem_ctx = mem_ctx,
         .live = est_live,
         .ssa_alloc = impl->ssa_alloc,
      };
      unsigned file_limit =
         encoding == AGX_ISA_ENCODING_AGX3B ? AGX3B_NUM_REGS : 256u;
      scan_shader_ra_props(&est, impl, &file_limit);

      unsigned *block_peaks = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
      unsigned *side_effect_prefix =
         aggressive ? rzalloc_array(mem_ctx, unsigned, impl->num_blocks + 1)
                    : NULL;
      struct util_dynarray tmp_instrs = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         util_dynarray_clear(&tmp_instrs);
         bool has_se = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_phi)
               util_dynarray_append(&tmp_instrs, instr);
            if (aggressive && !has_se && instr_blocks_tex_sink(instr))
               has_se = true;
         }
         block_peaks[block->index] = block_peak_instrs(
            &est, block, &block->live_out, NULL,
            util_dynarray_begin(&tmp_instrs),
            util_dynarray_num_elements(&tmp_instrs, nir_instr *));
         if (aggressive) {
            side_effect_prefix[block->index + 1] =
               side_effect_prefix[block->index] + (has_se ? 1u : 0u);
         }
      }
      util_dynarray_fini(&tmp_instrs);

      bool impl_progress = sink_past_loops_in_cf_list(
         shader, impl, &impl->body, &est, block_peaks, side_effect_prefix,
         aggressive, mem_ctx);

      ralloc_free(mem_ctx);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

bool
agx_nir_opt_sink_past_loops_for_encoding(nir_shader *shader,
                                         enum agx_isa_encoding encoding)
{
   return agx_nir_opt_sink_past_loops_ex(shader, encoding, false);
}

bool
agx_nir_opt_sink_past_loops(nir_shader *shader)
{
   return agx_nir_opt_sink_past_loops_for_encoding(shader,
                                                   AGX_ISA_ENCODING_AGX3B);
}

/*
 * Pure ALU and uniform read-only constant loads eligible for sinking to the
 * dominance LCA of their uses across high-pressure regions without increasing
 * loop depth (skipping expensive SFU/division and divergent memory ops).
 */
static bool
sink_lca_eligible(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_fsin:
      case nir_op_fcos:
      case nir_op_fpow:
         return false;
      default:
         return true;
      }
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_kernel_input:
         return true;
      case nir_intrinsic_load_constant_agx:
         /* Uniform constant-memory loads are read-only; descriptor loads carry
          * ACCESS_CAN_SPECULATE | ACCESS_BUFFER_DESCRIPTOR_AGX without
          * ACCESS_CAN_REORDER while buffer value loads carry ACCESS_CAN_REORDER. */
         return !intr->def.divergent &&
                (nir_intrinsic_access(intr) &
                 (ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE)) != 0 &&
                (nir_intrinsic_access(intr) &
                 (ACCESS_VOLATILE | ACCESS_COHERENT)) == 0;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
loop_is_same_or_enclosing(nir_loop *src_loop, nir_loop *target_loop)
{
   if (target_loop == NULL)
      return true;
   for (nir_cf_node *n = src_loop ? &src_loop->cf_node : NULL; n; n = n->parent) {
      if (n->type == nir_cf_node_loop && nir_cf_node_as_loop(n) == target_loop)
         return true;
   }
   return false;
}

static bool
sink_lca_instr_ok(const nir_instr *instr, nir_block *blk, nir_block *lca,
                  nir_loop *const *block_loop, const unsigned *block_last_se,
                  const unsigned *side_effect_prefix)
{
   if (sink_lca_eligible(instr))
      return loop_is_same_or_enclosing(block_loop[blk->index],
                                       block_loop[lca->index]);
   if (!sink_tex_is_safe_readonly(instr))
      return false;
   /* Keep explicit-LOD read-only txf/txl sinking strictly in the exact same
    * innermost loop so divergent loop exits or sibling loops cannot reorder
    * reads across loop-body side effects or multiply dynamic execution count,
    * and require zero blocking side effects after `instr` in `blk` or in any
    * intervening block strictly between `blk` and `lca`. */
   if (block_loop[lca->index] != block_loop[blk->index])
      return false;
   if (block_last_se[blk->index] != UINT32_MAX &&
       instr->index <= block_last_se[blk->index])
      return false;
   if (side_effect_prefix[lca->index] != side_effect_prefix[blk->index + 1])
      return false;
   return true;
}

static bool
compute_block_loops(struct exec_list *cf_list, nir_loop *cur_loop,
                    nir_loop **block_loop)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *b = nir_cf_node_as_block(node);
         block_loop[b->index] = cur_loop;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!compute_block_loops(&nif->then_list, cur_loop, block_loop) ||
             !compute_block_loops(&nif->else_list, cur_loop, block_loop))
            return false;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop))
            return false;
         if (!compute_block_loops(&loop->body, loop, block_loop) ||
             !compute_block_loops(&loop->continue_list, loop, block_loop))
            return false;
      }
   }
   return true;
}

#define SINK_LCA_MAX_CONE 24

struct sink_lca_cone {
   nir_instr *instrs[SINK_LCA_MAX_CONE];
   unsigned count;
   nir_def *ext_leaves[SINK_LCA_MAX_CONE * 4];
   unsigned ext_count;
   nir_block *src_block;
   nir_block *target_lca;
   nir_loop *const *block_loop;
   const unsigned *block_last_se;
   const unsigned *side_effect_prefix;
   const BITSET_WORD *blk_live_out;
   const struct licm_estimate *est;
   bool ok;
};

static bool
lca_cone_contains(const struct sink_lca_cone *c, const nir_instr *instr)
{
   for (unsigned i = 0; i < c->count; ++i) {
      if (c->instrs[i] == instr)
         return true;
   }
   return false;
}

static void
lca_cone_add_ext(struct sink_lca_cone *c, nir_def *def)
{
   for (unsigned i = 0; i < c->ext_count; ++i) {
      if (c->ext_leaves[i] == def)
         return;
   }
   if (c->ext_count < ARRAY_SIZE(c->ext_leaves))
      c->ext_leaves[c->ext_count++] = def;
   else
      c->ok = false;
}

static bool
lca_all_uses_in_cone_or_dom(const nir_def *def, const struct sink_lca_cone *c)
{
   nir_foreach_use_including_if(use, def) {
      if (!nir_src_is_if(use) && lca_cone_contains(c, nir_src_use_instr(use)))
         continue;
      nir_block *ub = src_use_block_for_dom(use);
      if (nir_block_is_unreachable(ub) ||
          !nir_block_dominates(c->target_lca, ub))
         return false;
   }
   return true;
}

static bool
collect_lca_cone_src(nir_src *src, void *data)
{
   struct sink_lca_cone *c = data;
   if (!c->ok)
      return false;

   nir_def *def = src->ssa;
   nir_instr *prod = nir_def_instr(def);
   if (prod->type == nir_instr_type_load_const ||
       prod->type == nir_instr_type_undef ||
       is_zero_reg_remat_leaf(prod, false))
      return true;

   if (lca_cone_contains(c, prod))
      return true;

   if (def->index < c->est->ssa_alloc &&
       BITSET_TEST(c->blk_live_out, def->index)) {
      lca_cone_add_ext(c, def);
      return c->ok;
   }

   if (prod->block == c->src_block &&
       sink_lca_instr_ok(prod, c->src_block, c->target_lca, c->block_loop,
                         c->block_last_se, c->side_effect_prefix) &&
       lca_all_uses_in_cone_or_dom(def, c)) {
      if (c->count >= SINK_LCA_MAX_CONE) {
         c->ok = false;
         return false;
      }
      c->instrs[c->count++] = prod;
      nir_foreach_src(prod, collect_lca_cone_src, c);
      return c->ok;
   }

   lca_cone_add_ext(c, def);
   return c->ok;
}

/*
 * Sink pure ALU, uniform read-only constant-load, and side-effect-safe
 * explicit-LOD txf/txl cones from early blocks to the dominance LCA of their
 * uses whenever the target LCA is in the same or an enclosing loop for
 * ALU/constants (or the exact same innermost loop for textures, never entering
 * a sibling or deeper loop) and at least one intervening block has high
 * register pressure (>= 96 halves).
 */
static bool
sink_conv_if_const_loads(nir_shader *shader, nir_block *blk,
                         const struct licm_estimate *est,
                         const unsigned *block_peaks,
                         const BITSET_WORD *blk_live_out, void *mem_ctx)
{
   if (block_peaks[blk->index] < 128)
      return false;

   nir_cf_node *next = nir_cf_node_next(&blk->cf_node);
   if (!next || next->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(next);
   if (nif->condition.ssa->divergent)
      return false;

   nir_block *then_first = nir_if_first_then_block(nif);
   nir_block *else_first = nir_if_first_else_block(nif);
   if (!then_first || !else_first ||
       nir_block_is_unreachable(then_first) ||
       nir_block_is_unreachable(else_first))
      return false;

   struct util_dynarray cands = UTIL_DYNARRAY_INIT;
   unsigned cand_halves = 0;

   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_constant_agx ||
          !sink_lca_eligible(instr))
         continue;

      nir_def *def = &intr->def;
      if (def->index >= est->ssa_alloc || est->halves[def->index] < 4 ||
          !BITSET_TEST(blk_live_out, def->index))
         continue;

      bool has_then = false, has_else = false, ok = true;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use) && nir_src_use_if(use) == nif) {
            ok = false;
            break;
         }
         nir_block *ub = src_use_block_for_dom(use);
         if (nir_block_is_unreachable(ub)) {
            ok = false;
            break;
         }
         if (nir_block_dominates(then_first, ub)) {
            has_then = true;
         } else if (nir_block_dominates(else_first, ub)) {
            has_else = true;
         } else {
            ok = false;
            break;
         }
      }
      if (!ok || !has_then || !has_else)
         continue;

      util_dynarray_append(&cands, instr);
      cand_halves += est->halves[def->index];
   }

   if (util_dynarray_num_elements(&cands, nir_instr *) < 4 ||
       cand_halves < 24) {
      util_dynarray_fini(&cands);
      return false;
   }

   /* Count extra halves kept live across the branch for load operands not
    * already live-out of `blk`. */
   BITSET_WORD *added_srcs = BITSET_RZALLOC(mem_ctx, est->ssa_alloc);
   unsigned added_halves = 0;
   util_dynarray_foreach(&cands, nir_instr *, ip) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(*ip);
      for (unsigned s = 0; s < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++s) {
         nir_def *sd = intr->src[s].ssa;
         nir_instr *prod = nir_def_instr(sd);
         if (prod->type == nir_instr_type_load_const ||
             prod->type == nir_instr_type_undef ||
             is_zero_reg_remat_leaf(prod, false))
            continue;
         if (sd->index < est->ssa_alloc &&
             !BITSET_TEST(blk_live_out, sd->index) &&
             !BITSET_TEST(added_srcs, sd->index)) {
            BITSET_SET(added_srcs, sd->index);
            added_halves += est->halves[sd->index];
         }
      }
   }

   if (added_halves + 12 > cand_halves) {
      util_dynarray_fini(&cands);
      return false;
   }

   nir_cursor then_cur = nir_after_phis(then_first);
   nir_cursor else_cur = nir_after_phis(else_first);

   util_dynarray_foreach(&cands, nir_instr *, ip) {
      nir_instr *orig = *ip;
      nir_def *def = nir_instr_def(orig);
      nir_instr *tclone = nir_instr_clone(shader, orig);
      nir_instr *eclone = nir_instr_clone(shader, orig);
      nir_instr_insert(then_cur, tclone);
      nir_instr_insert(else_cur, eclone);
      then_cur = nir_after_instr(tclone);
      else_cur = nir_after_instr(eclone);

      nir_def *tdef = nir_instr_def(tclone);
      nir_def *edef = nir_instr_def(eclone);
      nir_foreach_use_including_if_safe(use, def) {
         nir_block *ub = src_use_block_for_dom(use);
         if (nir_block_dominates(then_first, ub))
            nir_src_rewrite(use, tdef);
         else
            nir_src_rewrite(use, edef);
      }
      nir_instr_remove(orig);
   }

   util_dynarray_fini(&cands);
   return true;
}

bool
agx_nir_opt_sink_to_lca_for_encoding(nir_shader *shader,
                                     enum agx_isa_encoding encoding)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_instrs(impl);
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_live_defs |
                                    nir_metadata_divergence);

      if (impl->num_blocks < 3) {
         nir_no_progress(impl);
         continue;
      }

      void *mem_ctx = ralloc_context(NULL);
      BITSET_DECLARE(stack_live, 4096);
      BITSET_WORD *est_live =
         impl->ssa_alloc <= 4096 ? stack_live
                                 : BITSET_RZALLOC(mem_ctx, impl->ssa_alloc);
      struct licm_estimate est = {
         .encoding = encoding,
         .halves = rzalloc_array(mem_ctx, uint8_t, impl->ssa_alloc),
         .mem_ctx = mem_ctx,
         .live = est_live,
         .ssa_alloc = impl->ssa_alloc,
      };
      unsigned file_limit =
         encoding == AGX_ISA_ENCODING_AGX3B ? AGX3B_NUM_REGS : 256u;
      scan_shader_ra_props(&est, impl, &file_limit);

      nir_loop **block_loop =
         rzalloc_array(mem_ctx, nir_loop *, impl->num_blocks);
      if (!compute_block_loops(&impl->body, NULL, block_loop)) {
         ralloc_free(mem_ctx);
         nir_no_progress(impl);
         continue;
      }

      unsigned *block_peaks = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
      unsigned *block_last_se = ralloc_array(mem_ctx, unsigned, impl->num_blocks);
      unsigned *side_effect_prefix =
         rzalloc_array(mem_ctx, unsigned, impl->num_blocks + 1);
      nir_block **blocks = rzalloc_array(mem_ctx, nir_block *, impl->num_blocks);
      struct util_dynarray tmp_instrs = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         blocks[block->index] = block;
         block_last_se[block->index] = UINT32_MAX;
         bool has_se = false;
         util_dynarray_clear(&tmp_instrs);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_phi)
               util_dynarray_append(&tmp_instrs, instr);
            if (instr_blocks_tex_sink(instr)) {
               has_se = true;
               block_last_se[block->index] = instr->index;
            }
         }
         block_peaks[block->index] = block_peak_instrs(
            &est, block, &block->live_out, NULL,
            util_dynarray_begin(&tmp_instrs),
            util_dynarray_num_elements(&tmp_instrs, nir_instr *));
         side_effect_prefix[block->index + 1] =
            side_effect_prefix[block->index] + (has_se ? 1u : 0u);
      }
      util_dynarray_fini(&tmp_instrs);

      BITSET_WORD *blk_live_out = BITSET_RZALLOC(mem_ctx, est.ssa_alloc);
      bool impl_progress = false;

      for (unsigned bi = impl->num_blocks; bi-- > 0;) {
         nir_block *blk = blocks[bi];
         if (!blk || nir_block_is_unreachable(blk))
            continue;

         memset(blk_live_out, 0, BITSET_BYTES(est.ssa_alloc));
         U_SPARSE_BITSET_FOREACH_SET(&blk->live_out, lv) {
            if (lv < est.ssa_alloc)
               BITSET_SET(blk_live_out, lv);
         }
         /* Also include defs read by successor phis on edge from `blk`. */
         for (unsigned si = 0; si < 2; ++si) {
            nir_block *succ = blk->successors[si];
            if (!succ)
               continue;
            nir_foreach_phi(phi, succ) {
               nir_foreach_phi_src(psrc, phi) {
                  if (psrc->pred == blk && psrc->src.ssa->index < est.ssa_alloc)
                     BITSET_SET(blk_live_out, psrc->src.ssa->index);
               }
            }
         }

         bool blk_changed;
         do {
            blk_changed = false;
            nir_foreach_instr_reverse_safe(instr, blk) {
               nir_def *def = nir_instr_def(instr);
               if (!def || def->index >= est.ssa_alloc ||
                   est.halves[def->index] == 0 ||
                   !BITSET_TEST(blk_live_out, def->index) ||
                   instr->type == nir_instr_type_load_const ||
                   instr->type == nir_instr_type_undef ||
                   is_zero_reg_remat_leaf(instr, false))
                  continue;

               const bool ok_pure = sink_lca_eligible(instr);
               const bool ok_tex =
                  !ok_pure && sink_tex_is_safe_readonly(instr) &&
                  (block_last_se[blk->index] == UINT32_MAX ||
                   instr->index > block_last_se[blk->index]);
               if (!ok_pure && !ok_tex)
                  continue;

               nir_block *lca = NULL;
               bool dom_ok = true;
               nir_foreach_use_including_if(use, def) {
                  nir_block *ub = src_use_block_for_dom(use);
                  if (nir_block_is_unreachable(ub) ||
                      !nir_block_dominates(blk, ub)) {
                     dom_ok = false;
                     break;
                  }
                  lca = lca ? nir_dominance_lca(lca, ub) : ub;
               }
               if (!dom_ok || !lca || lca == blk ||
                   lca->index <= blk->index ||
                   !nir_block_dominates(blk, lca) ||
                   !loop_is_same_or_enclosing(block_loop[blk->index],
                                              block_loop[lca->index]))
                  continue;

               if (!sink_lca_instr_ok(instr, blk, lca, block_loop,
                                      block_last_se, side_effect_prefix))
                  continue;

               /* Only sink across a region that has a high-pressure block
                * (including the defining block itself when early defs can sink
                * out of a >= 96-half peak block to a dominated LCA). */
               bool spans_hot = block_peaks[blk->index] >= 96;
               for (unsigned k = blk->index + 1; !spans_hot && k < lca->index;
                    ++k) {
                  if (block_peaks[k] >= 96) {
                     spans_hot = true;
                     break;
                  }
               }
               if (!spans_hot)
                  continue;

               struct sink_lca_cone cone = {
                  .count = 1,
                  .ext_count = 0,
                  .src_block = blk,
                  .target_lca = lca,
                  .block_loop = block_loop,
                  .block_last_se = block_last_se,
                  .side_effect_prefix = side_effect_prefix,
                  .blk_live_out = blk_live_out,
                  .est = &est,
                  .ok = true,
               };
               cone.instrs[0] = instr;
               nir_foreach_src(instr, collect_lca_cone_src, &cone);
               if (!cone.ok)
                  continue;

               unsigned saved_halves = 0;
               for (unsigned i = 0; i < cone.count; ++i) {
                  nir_def *cd = nir_instr_def(cone.instrs[i]);
                  if (cd && cd->index < est.ssa_alloc &&
                      BITSET_TEST(blk_live_out, cd->index))
                     saved_halves += est.halves[cd->index];
               }
               unsigned added_halves = 0;
               bool has_sinkable_leaf_in_blk = false;
               for (unsigned i = 0; i < cone.ext_count; ++i) {
                  nir_def *leaf = cone.ext_leaves[i];
                  if (leaf->index < est.ssa_alloc &&
                      !BITSET_TEST(blk_live_out, leaf->index)) {
                     added_halves += est.halves[leaf->index];
                     nir_instr *li = nir_def_instr(leaf);
                     if (li->block == blk &&
                         sink_lca_instr_ok(li, blk, lca, block_loop,
                                           block_last_se, side_effect_prefix))
                        has_sinkable_leaf_in_blk = true;
                  }
               }

               if (saved_halves == 0 || added_halves > saved_halves)
                  continue;
               if (added_halves == saved_halves && !has_sinkable_leaf_in_blk)
                  continue;

               /* Sort cone in original instruction order within `blk`. */
               for (unsigned i = 1; i < cone.count; ++i) {
                  nir_instr *key = cone.instrs[i];
                  unsigned j = i;
                  while (j > 0 && cone.instrs[j - 1]->index > key->index) {
                     cone.instrs[j] = cone.instrs[j - 1];
                     j--;
                  }
                  cone.instrs[j] = key;
               }

               nir_cursor cur = nir_after_phis(lca);
               for (unsigned i = 0; i < cone.count; ++i) {
                  nir_instr *ci = cone.instrs[i];
                  nir_instr_remove(ci);
                  nir_instr_insert(cur, ci);
                  cur = nir_after_instr(ci);
                  nir_def *cd = nir_instr_def(ci);
                  if (cd && cd->index < est.ssa_alloc)
                     BITSET_CLEAR(blk_live_out, cd->index);
               }
               for (unsigned i = 0; i < cone.ext_count; ++i) {
                  nir_def *leaf = cone.ext_leaves[i];
                  if (leaf->index < est.ssa_alloc)
                     BITSET_SET(blk_live_out, leaf->index);
               }

               impl_progress = true;
               blk_changed = true;
               break;
            }
         } while (blk_changed);

         if (sink_conv_if_const_loads(shader, blk, &est, block_peaks,
                                      blk_live_out, mem_ctx))
            impl_progress = true;
      }

      ralloc_free(mem_ctx);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

bool
agx_nir_opt_sink_to_lca(nir_shader *shader)
{
   return agx_nir_opt_sink_to_lca_for_encoding(shader, AGX_ISA_ENCODING_AGX3B);
}

/* A loop with several samples of the same texture can still have its
 * coordinate scale load in the header if global LICM would
 * hoist too many unrelated values. Restrict this to constant memory addressed
 * directly by literals or preamble words. Neither input costs a live GPR.
 */
static bool
sample_uniform(nir_def *def)
{
   nir_instr *i = nir_def_instr(def);
   return i->type == nir_instr_type_load_const ||
          (i->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_preamble);
}

static void
move_sample_setup(nir_block *header, nir_block *pre, nir_instr *instr)
{
   if (instr->block != header)
      return;

   for (unsigned j = 0; j < 2; ++j) {
      nir_src *src = instr->type == nir_instr_type_alu
                        ? &nir_instr_as_alu(instr)->src[j].src
                        : &nir_instr_as_intrinsic(instr)->src[j];
      nir_instr *producer = nir_def_instr(src->ssa);
      if (producer->block == header) {
         assert(sample_uniform(src->ssa));
         nir_instr_move(nir_after_block(pre), producer);
      }
   }
   nir_instr_move(nir_after_block(pre), instr);
}

static bool
hoist_sample_setup(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_def *handle = NULL;
   nir_def *scale = NULL;
   unsigned samples = 0;

   /* Nothing can exit between entry and these loads. A header may be
    * inside a branch or an outer loop, so never promote to the preamble.
    */
   nir_foreach_instr(i, header) {
      if (i->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(i);
         int idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
         if (tex->op != nir_texop_txl || idx < 0)
            return false;
         nir_def *offset = tex->src[idx].src.ssa;
         if (handle && handle != offset)
            return false;
         handle = offset;
         samples++;
      } else if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_load_preamble)
            continue;
         if (intr->intrinsic != nir_intrinsic_load_constant_agx ||
             !nir_intrinsic_can_reorder(intr) ||
             (nir_intrinsic_access(intr) & ACCESS_COHERENT) ||
             !sample_uniform(intr->src[0].ssa) ||
             !sample_uniform(intr->src[1].ssa))
            return false;
         if (intr->def.num_components > 1) {
            if (scale || intr->def.num_components > 4 || intr->def.bit_size != 32 ||
                !(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE))
               return false;
            scale = &intr->def;
         }
      }
   }

   if (samples < 4 || !scale)
      return false;

   /* Hoist a single record with up to two scalar products. */
   unsigned moved = 0;
   nir_foreach_instr_safe(i, header) {
      if (i->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->op != nir_op_fmul || alu->def.num_components != 1)
         continue;
      nir_def *a = alu->src[0].src.ssa, *b = alu->src[1].src.ssa;
      if ((a == scale && sample_uniform(b)) ||
          (b == scale && sample_uniform(a))) {
         move_sample_setup(header, pre, nir_def_instr(scale));
         move_sample_setup(header, pre, i);
         if (++moved == 2)
            break;
      }
   }

   /* The header scan already proved that every load here is a reorderable
    * constant load with invariant operands. Pull out the descriptor index
    * read, but leave the zero-extension next to the samples. Carrying the
    * whole 64-bit handle across the back edge can force spills.
    */
   if (moved && nir_def_instr(handle)->type == nir_instr_type_alu) {
      nir_alu_instr *pack = nir_instr_as_alu(nir_def_instr(handle));
      if (pack->op == nir_op_pack_64_2x32_split &&
          pack->src[1].src.ssa->num_components == 1 &&
          nir_src_is_const(pack->src[1].src) &&
          nir_src_as_uint(pack->src[1].src) == 0) {
         nir_intrinsic_instr *lo = nir_src_as_intrinsic(pack->src[0].src);
         if (lo && lo->intrinsic == nir_intrinsic_load_constant_agx &&
             lo->instr.block == header && lo->def.num_components == 1 &&
             lo->def.bit_size == 32 && list_is_singular(&lo->def.uses) &&
             !(nir_intrinsic_access(lo) & ACCESS_VOLATILE))
            move_sample_setup(header, pre, &lo->instr);
      }
   }
   return moved > 0;
}

bool
agx_nir_opt_sample_setup(nir_shader *shader)
{
   nir_shader_preserve_all_metadata(shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_dominance);
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_loop *loop = nir_get_loop_from_first_loop_block(block);
      if (loop && loop_preheader_is_reachable(loop) && nir_loop_has_back_edge(loop))
         progress |= hoist_sample_setup(loop);
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
