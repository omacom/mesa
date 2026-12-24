/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "agx3_copy_core.h"
#include "agx_compiler.h"
#include "agx_builder.h"

/*
 * Loop-invariant motion of late-materialized operands.
 *
 * Backend lowerings after NIR's loop-invariant code motion create operands
 * per use: immediates the consuming instruction cannot encode become mov_imm
 * (agx_lower_agx3_immediates) and uniforms it cannot read in place become a
 * mov from the uniform (agx_lower_uniform_sources), both right before the
 * consumer. Inside a loop they then run every iteration.
 *
 * Register allocation calls this when the program fits its register budget
 * without spilling. It hoists the operands to the loop's preheader and merges
 * equal ones. A hoisted value is live through the whole loop, so a loop keeps
 * its hoisting only if register demand, measured as allocation measures it,
 * stays within max_demand, the demand allocation measured before: it then
 * assigns registers within the same occupancy step and has nothing to spill
 * or rematerialize back into the loop. Demand counts registers, not where
 * they are, so the loop must also leave room in the file_regs registers
 * allocation assigns from for its widest value: in a full file, a value live
 * through the loop sits where a vector needs to go, and allocation copies it
 * out of the way and back in every iteration.
 */

struct licm_loop {
   unsigned header, latch;
};

/* Where an instruction was: after `prev` in `block`, or first if NULL. */
struct licm_move {
   agx_instr *I;
   agx_block *block;
   agx_instr *prev;
   bool hoisted;
};

struct licm_rewrite {
   agx_instr *I;
   unsigned s;
   agx_index old;
};

struct licm_cand {
   agx_instr *I;
   agx_block *block;
};

struct licm_group {
   unsigned first;
   unsigned count;
   unsigned live_halves;
   struct licm_cand *items;
   unsigned nr_items;
   unsigned cap_items;
};

/* Whether I reads its sources as ordinary ALU operands. Vector construction
 * and phis want a value in a particular register, as do memory, texture and
 * export operands: defined right before such a use, allocation places the
 * value there directly, while a value live through the loop would need a copy
 * there every iteration. */
static bool
plain_use(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_EXPORT:
      return false;
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_BREAK_IF_ICMP:
      return true;
   default:
      return agx_opcodes_info[I->op].schedule_class == AGX_SCHEDULE_CLASS_NONE;
   }
}

/* M5 unpacked 2D/3D scalar LOD/bias samples require their half-float source to
 * be discarded at the sample (agx3_pack_binary.c). Hoisting a loop-local copy
 * into the preheader makes it live across the back-edge and strips discard. */
static bool
m5_unpacked_scalar_lod(const agx_context *ctx, const agx_instr *I)
{
   return ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          !agx_is_g18g(&ctx->key->dev) &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && !I->memory_is_packed &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_3D) &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          I->src[1].size == AGX_SIZE_16;
}

static bool
hoistable(const agx_context *ctx, const agx_instr *I, const BITSET_WORD *pinned,
          const struct licm_loop *loop, const unsigned *def_block_idx)
{
   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || BITSET_TEST(pinned, I->dest[0].value))
      return false;

   if (I->op == AGX_OPCODE_MOV_IMM)
      return true;

   /* A uniform is constant through the program unless the program writes
    * uniforms itself. */
   if (I->op == AGX_OPCODE_MOV && I->nr_srcs == 1 &&
       I->src[0].type == AGX_INDEX_UNIFORM && !I->src[0].memory &&
       !ctx->uniforms_written)
      return true;

   /* PACK_SAMPLER_LOD_AGX3 is pure and side-effect-free, and its packed 32-bit
    * destination has no discard constraint on consumers. Hoist it once its
    * single SSA source is defined before the loop. */
   if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 && I->nr_srcs == 1 &&
       I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
       !I->src[0].abs && !I->src[0].neg && !I->saturate &&
       I->src[0].value < ctx->alloc &&
       def_block_idx[I->src[0].value] < loop->header)
      return true;

   return false;
}

/* Compare two hoistable instructions for merging. PACK_SAMPLER_LOD_AGX3 reads
 * an SSA source whose liveness/cache hints (kill/cache/discard) can differ
 * across branches of a loop; ignore those hints when grouping. */
static bool
licm_instrs_equal(const agx_instr *a, const agx_instr *b)
{
   if (a->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
       b->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3) {
      return a->nr_dests == 1 && b->nr_dests == 1 && a->nr_srcs == 1 &&
             b->nr_srcs == 1 && a->dest[0].type == b->dest[0].type &&
             a->dest[0].size == b->dest[0].size &&
             a->dest[0].channels_m1 == b->dest[0].channels_m1 &&
             agx_is_equiv(a->src[0], b->src[0]) &&
             a->src[0].size == b->src[0].size &&
             a->src[0].channels_m1 == b->src[0].channels_m1 &&
             a->src[0].memory == b->src[0].memory &&
             a->src[0].abs == b->src[0].abs && a->src[0].neg == b->src[0].neg &&
             a->saturate == b->saturate;
   }

   return agx_instrs_equal_for_cse(a, b);
}

static int
cmp_loop_size(const void *a, const void *b)
{
   const struct licm_loop *x = a, *y = b;
   const unsigned sx = x->latch - x->header, sy = y->latch - y->header;
   return sx < sy ? -1 : sx > sy ? 1 : (int)x->header - (int)y->header;
}

enum ssa_bank_flags {
   SSA_BANK_LOW_GPR = 1 << 0,
   SSA_BANK_TEX_GPR = 1 << 1,
   SSA_BANK_HIGH_GPR = 1 << 2,
};

static void
cap_ssa_limit(uint16_t *limits, uint8_t *flags, unsigned alloc, agx_index idx,
              unsigned lim, uint8_t flag, bool *any)
{
   if (idx.type == AGX_INDEX_NORMAL && !idx.memory && idx.value < alloc) {
      if (flags && flag)
         flags[idx.value] |= flag;
      if (lim < limits[idx.value]) {
         limits[idx.value] = (uint16_t)lim;
         *any = true;
      }
   }
}

static void
cap_ssa_with_split(uint16_t *limits, uint8_t *flags,
                   const unsigned *split_source, unsigned alloc, agx_index idx,
                   unsigned lim, uint8_t flag, bool *any)
{
   cap_ssa_limit(limits, flags, alloc, idx, lim, flag, any);
   if (split_source && idx.type == AGX_INDEX_NORMAL && !idx.memory &&
       idx.value < alloc && split_source[idx.value]) {
      unsigned sv = split_source[idx.value] - 1;
      if (flags && flag)
         flags[sv] |= flag;
      if (lim < limits[sv]) {
         limits[sv] = (uint16_t)lim;
         *any = true;
      }
   }
}

static bool
phi_reads_uniform(const agx_instr *I)
{
   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_UNIFORM)
         return true;
   }
   return false;
}

/* Compute per-SSA upper GPR bank limits and high_gpr floor flags mirroring
 * dest_limit(), dest_minimum(), and the low/texture/log2 constraints in
 * agx_register_allocate.c. Returns true if any SSA value has a bank limit. */
static bool
compute_ssa_bank_limits(const agx_context *ctx, uint16_t *limits,
                        uint8_t *flags, const uint8_t *widths, unsigned alloc,
                        bool *out_mrt_high_gpr)
{
   if (out_mrt_high_gpr)
      *out_mrt_high_gpr = false;
   for (unsigned i = 0; i < alloc; ++i) {
      limits[i] = UINT16_MAX;
      flags[i] = 0;
   }

   if (!ctx->key || !agx_isa_is_agx3(ctx->key->dev.encoding) || !alloc)
      return false;

   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   const bool is_agx3b = enc == AGX_ISA_ENCODING_AGX3B;
   const bool is_agx3c = enc == AGX_ISA_ENCODING_AGX3C;
   const bool is_g18g = agx_is_g18g(&ctx->key->dev);
   const unsigned tex_limit = is_g18g ? 64u : 128u;
   const unsigned tile_limit =
      is_agx3b ? agx3_tile_store_bank((agx_context *)ctx) : UINT16_MAX;

   unsigned stack_split[1024];
   unsigned *split_source =
      alloc <= 1024 ? stack_split : calloc(alloc, sizeof(*split_source));
   if (alloc <= 1024)
      memset(split_source, 0, alloc * sizeof(*split_source));

   bool any = false;
   agx_foreach_instr_global(ctx, I) {
      if (split_source && I->op == AGX_OPCODE_SPLIT &&
          I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
          I->src[0].value < alloc) {
         agx_foreach_ssa_dest(I, d) {
            if (!I->dest[d].memory && I->dest[d].value < alloc)
               split_source[I->dest[d].value] = I->src[0].value + 1;
         }
      }

      if ((is_agx3b &&
           (I->op == AGX_OPCODE_SINC_AGX3 ||
            I->op == AGX_OPCODE_BITTEST_SELECT_AGX3 ||
            (I->op == AGX_OPCODE_TRUNC && I->nr_dests == 1 &&
             I->dest[0].size == AGX_SIZE_32) ||
            I->op == AGX_OPCODE_DFDX || I->op == AGX_OPCODE_DFDY)) ||
          (is_agx3c && I->op == AGX_OPCODE_SINC_AGX3)) {
         agx_foreach_ssa_src(I, s)
            cap_ssa_with_split(limits, flags, split_source, alloc, I->src[s],
                               tex_limit, SSA_BANK_TEX_GPR, &any);
         agx_foreach_ssa_dest(I, d)
            cap_ssa_limit(limits, flags, alloc, I->dest[d], tex_limit,
                          SSA_BANK_TEX_GPR, &any);
      }

      if (is_agx3b && I->op == AGX_OPCODE_ST_TILE &&
          I->src[0].type == AGX_INDEX_NORMAL)
         cap_ssa_with_split(limits, flags, split_source, alloc, I->src[0],
                            tile_limit, SSA_BANK_LOW_GPR, &any);

      if ((is_agx3b || is_agx3c) && agx_is_texture_publication(I)) {
         bool wide_scalar = is_agx3c && ctx->stage == MESA_SHADER_FRAGMENT &&
                            I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
                            I->nr_srcs == 3 && !agx_is_null(I->src[2]);
         for (unsigned s = 0; s < I->nr_srcs && wide_scalar; ++s)
            wide_scalar &= !agx_is_null(I->src[s]) &&
                           I->src[s].size == AGX_SIZE_32;
         if (!wide_scalar) {
            agx_foreach_ssa_src(I, s)
               cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         if ((is_agx3b || is_g18g) && I->nr_dests >= 1)
            cap_ssa_limit(limits, flags, alloc, I->dest[0], 128u, 0, &any);
         if (is_g18g && I->nr_srcs >= 1)
            cap_ssa_limit(limits, flags, alloc, I->src[0], 64u,
                          SSA_BANK_TEX_GPR, &any);
         if (is_agx3b || is_agx3c) {
            if (I->nr_srcs >= 1 && (!I->agx3_split_coords || is_agx3b))
               cap_ssa_limit(limits, flags, alloc, I->src[0], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->agx3_cube_scalar_coords) {
               for (unsigned s = 6; s < 8 && s < I->nr_srcs; ++s)
                  cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                                SSA_BANK_TEX_GPR, &any);
            }
            if (I->agx3_split_coords && is_agx3b && I->nr_srcs > 6)
               cap_ssa_limit(limits, flags, alloc, I->src[6], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->agx3_split_coords && I->nr_srcs > 7)
               cap_ssa_limit(limits, flags, alloc, I->src[7], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->nr_srcs > 1 &&
                (is_agx3c ||
                 (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                  (I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
                   I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN ||
                   I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN ||
                   I->dim == AGX_DIM_CUBE ||
                   I->dim == AGX_DIM_CUBE_ARRAY))))
               cap_ssa_limit(limits, flags, alloc, I->src[1], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->shadow &&
                I->nr_srcs > 5)
               cap_ssa_limit(limits, flags, alloc, I->src[5], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                I->dim == AGX_DIM_CUBE_ARRAY && I->nr_srcs == 7)
               cap_ssa_limit(limits, flags, alloc, I->src[6], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if (is_agx3c && I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
          I->nr_srcs >= 1)
         cap_ssa_limit(limits, flags, alloc, I->src[0], tex_limit,
                       SSA_BANK_TEX_GPR, &any);

      if ((is_agx3b || is_agx3c) && I->op == AGX_OPCODE_IMAGE_WRITE) {
         for (unsigned s = 0; s < I->nr_srcs; ++s) {
            if (s == 0 || s == 1 || s == 4)
               cap_ssa_limit(limits, flags, alloc, I->src[s], tex_limit,
                             SSA_BANK_TEX_GPR, &any);
         }
      }

      if (is_g18g && I->op == AGX_OPCODE_MOV &&
          I->nr_dests >= 1 && I->nr_srcs >= 1 &&
          I->src[0].type == AGX_INDEX_UNIFORM)
         cap_ssa_limit(limits, flags, alloc, I->dest[0],
                       AGX3_COPY_REG16_DEST_HALVES, 0, &any);

      if (I->op == AGX_OPCODE_PHI && I->nr_dests >= 1 && phi_reads_uniform(I) &&
          is_g18g)
         cap_ssa_limit(limits, flags, alloc, I->dest[0],
                       AGX3_COPY_REG16_DEST_HALVES, 0, &any);

      if (is_agx3b && I->op == AGX_OPCODE_LOG2) {
         if (I->nr_dests >= 1)
            cap_ssa_limit(limits, flags, alloc, I->dest[0], 192u, 0, &any);
         if (I->nr_srcs >= 1)
            cap_ssa_limit(limits, flags, alloc, I->src[0], 192u, 0, &any);
      }

      if (is_agx3b &&
          agx3b_uniform_unary_float_instruction(ctx, I, false, NULL))
         cap_ssa_limit(limits, flags, alloc, I->dest[0], 192u, 0, &any);

      if (is_agx3b && I->op == AGX_OPCODE_CONVERT && I->nr_dests == 1 &&
          I->nr_srcs == 2 && I->src[0].type == AGX_INDEX_IMMEDIATE &&
          I->src[1].size == AGX_SIZE_16 &&
          (I->src[0].value == AGX_CONVERT_U8_TO_F ||
           I->src[0].value == AGX_CONVERT_S8_TO_F ||
           (I->dest[0].size == AGX_SIZE_16 &&
            (I->src[0].value == AGX_CONVERT_U16_TO_F ||
             I->src[0].value == AGX_CONVERT_S16_TO_F)))) {
         cap_ssa_limit(limits, flags, alloc, I->dest[0], 192u, 0, &any);
         cap_ssa_with_split(limits, flags, split_source, alloc, I->src[1], 192u,
                            0, &any);
      }
   }

   /* Propagate bank limits and low/texture flags across phi webs (matching
    * union-find in RA). */
   if (any) {
      bool changed = true;
      while (changed) {
         changed = false;
         agx_foreach_block(ctx, block) {
            agx_foreach_phi_in_block(block, I) {
               if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
                   I->dest[0].memory || I->dest[0].value >= alloc)
                  continue;
               unsigned dv = I->dest[0].value;
               uint16_t lim = limits[dv];
               uint8_t fl = flags[dv];
               agx_foreach_ssa_src(I, s) {
                  if (!I->src[s].memory && I->src[s].value < alloc) {
                     lim = MIN2(lim, limits[I->src[s].value]);
                     fl |= flags[I->src[s].value];
                  }
               }
               if (lim == UINT16_MAX && !fl)
                  continue;
               if (lim < limits[dv] || fl != flags[dv]) {
                  limits[dv] = lim;
                  flags[dv] = fl;
                  changed = true;
               }
               agx_foreach_ssa_src(I, s) {
                  if (!I->src[s].memory && I->src[s].value < alloc) {
                     unsigned sv = I->src[s].value;
                     if (lim < limits[sv] || fl != flags[sv]) {
                        limits[sv] = lim;
                        flags[sv] = fl;
                        changed = true;
                     }
                  }
               }
            }
         }
      }

      /* Ordered AGX3 MRT shaders with >= 16 tile-store halves place non-tile
       * texture_gpr values above half 16 (agx_register_allocate.c high_gpr). */
      if (ctx->agx3_mrt_tile_ops_ordered) {
         unsigned tile_halfs = 0;
         for (unsigned v = 0; v < alloc; ++v) {
            if (flags[v] & SSA_BANK_LOW_GPR)
               tile_halfs += widths[v];
         }
         if (tile_halfs >= 16u) {
            if (out_mrt_high_gpr)
               *out_mrt_high_gpr = true;
            for (unsigned v = 0; v < alloc; ++v) {
               if ((flags[v] & SSA_BANK_TEX_GPR) &&
                   !(flags[v] & SSA_BANK_LOW_GPR))
                  flags[v] |= SSA_BANK_HIGH_GPR;
            }
         }
      }
   }

   if (split_source != stack_split)
      free(split_source);
   return any;
}

static unsigned
bank_demand_in_block(const agx_block *block, const uint16_t *ssa_limit,
                     const uint8_t *ssa_flags, const uint8_t *widths,
                     unsigned alloc, unsigned floor, unsigned filter_cap,
                     uint8_t required_flag, unsigned *out_width)
{
   unsigned demand = floor;
   unsigned block_max = 0;
   unsigned max_w = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
      if (i < alloc && ssa_limit[i] <= filter_cap &&
          (!required_flag || (ssa_flags[i] & required_flag)) && widths[i]) {
         demand += widths[i];
         max_w = MAX2(max_w, widths[i]);
      }
   }
   block_max = MAX2(block_max, demand);

   unsigned late_kill = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         continue;

      demand -= late_kill;
      late_kill = 0;

      agx_foreach_src(I, s) {
         if (!I->src[s].kill || I->src[s].type != AGX_INDEX_NORMAL ||
             I->src[s].memory || I->src[s].value >= alloc)
            continue;
         unsigned v = I->src[s].value;
         if (ssa_limit[v] > filter_cap ||
             (required_flag && !(ssa_flags[v] & required_flag)))
            continue;

         bool skip = false;
         for (unsigned prev = 0; prev < s; ++prev) {
            if (agx_is_equiv(I->src[prev], I->src[s])) {
               skip = true;
               break;
            }
         }
         if (!skip)
            late_kill += widths[v];
      }

      agx_foreach_ssa_dest(I, d) {
         if (I->dest[d].memory || I->dest[d].value >= alloc)
            continue;
         unsigned v = I->dest[d].value;
         if (ssa_limit[v] > filter_cap ||
             (required_flag && !(ssa_flags[v] & required_flag)) || !widths[v])
            continue;

         unsigned real_w = widths[v];
         unsigned pot_w = util_next_power_of_two(real_w);
         demand += pot_w;
         late_kill += pot_w - real_w;
         max_w = MAX2(max_w, pot_w);
      }

      block_max = MAX2(block_max, demand);
   }

   *out_width = max_w;
   return block_max;
}

static bool
check_bank_range(agx_block *const *blocks, unsigned nr_blocks,
                 const unsigned *vals, unsigned nr_vals,
                 const struct licm_loop *loop, const agx_block *pre,
                 const uint16_t *ssa_limit, const uint8_t *ssa_flags,
                 const uint8_t *widths, unsigned alloc, unsigned floor,
                 unsigned cap, unsigned filter_cap, uint8_t required_flag)
{
   if (loop) {
      for (unsigned b = loop->header; b <= loop->latch && b < nr_blocks; ++b) {
         if (!blocks[b])
            continue;
         unsigned bw = 0;
         unsigned bd = bank_demand_in_block(blocks[b], ssa_limit, ssa_flags,
                                            widths, alloc, floor, filter_cap,
                                            required_flag, &bw);
         if (bd + bw > cap)
            return false;
      }
      if (pre) {
         unsigned pw = 0;
         unsigned pd = bank_demand_in_block(pre, ssa_limit, ssa_flags, widths,
                                            alloc, floor, filter_cap,
                                            required_flag, &pw);
         if (pd + pw > cap)
            return false;
      }
      return true;
   }

   for (unsigned b = 0; b < nr_blocks; ++b) {
      if (!blocks[b])
         continue;
      bool touches_cap = false;
      for (unsigned vi = 0; vi < nr_vals; ++vi) {
         unsigned v = vals[vi];
         if (v < alloc && ssa_limit[v] <= filter_cap &&
             (!required_flag || (ssa_flags[v] & required_flag)) &&
             (u_sparse_bitset_test(&blocks[b]->live_in, v) ||
              u_sparse_bitset_test(&blocks[b]->live_out, v))) {
            touches_cap = true;
            break;
         }
      }
      if (!touches_cap)
         continue;
      unsigned bw = 0;
      unsigned bd = bank_demand_in_block(blocks[b], ssa_limit, ssa_flags,
                                         widths, alloc, floor, filter_cap,
                                         required_flag, &bw);
      if (bd + bw > cap)
         return false;
   }
   return true;
}

struct licm_use {
   agx_instr *I;
   agx_block *block;
   uint16_t s;
   uint32_t next;
};

struct licm_bank_save {
   unsigned v;
   uint16_t limit;
   uint8_t flags;
};

struct licm_kill_save {
   agx_instr *I;
   uint16_t s;
   bool kill;
};

struct licm_analysis {
   agx_context *ctx;
   agx_block *const *blocks;
   unsigned nr_blocks;
   unsigned alloc;
   unsigned reserved;
   unsigned file_regs;

   /* Per-SSA widths (0 for RA_MEM, power-of-two halves for RA_GPR) and AGX3
    * bank limits/flags, computed once per pass and updated incrementally when
    * values are merged into a representative. */
   uint8_t *widths;
   uint16_t *ssa_limit;
   uint8_t *ssa_flags;
   bool has_bank_limits;
   bool mrt_high_gpr_active;
   unsigned all_caps[8];
   unsigned nr_all_caps;

   /* Built lazily only if ENTER_QUERY_M5 is encountered. */
   BITSET_WORD *enter_query_read;
   bool enter_query_read_built;

   /* Cached per-block register demand matching
    * agx_calc_register_demand_per_block(ctx, false, ...). */
   unsigned *block_demand;
   bool liveness_valid;

   /* Compact singly-linked use lists for candidate SSA values. */
   uint32_t *use_head;
   uint32_t *use_tail;
   struct util_dynarray uses; /* struct licm_use */

   /* Reusable scratch tables for local incremental liveness updates. */
   int32_t *affected_id;               /* [alloc], -1 when inactive */
   int32_t *block_slot;                /* [nr_blocks], -1 when inactive */
   uint32_t *bfs_stamp;                /* [nr_blocks], for dom-CSE BFS */
   unsigned *bfs_queue;                /* [nr_blocks], for dom-CSE BFS */
   uint32_t cur_bfs_stamp;
   struct util_dynarray affected_vals; /* unsigned */
   struct util_dynarray dirty_blocks;  /* unsigned */
   struct util_dynarray bank_saves;    /* struct licm_bank_save */
   struct util_dynarray kill_saves;    /* struct licm_kill_save */
};

struct licm_local_live {
   unsigned nr_dirty;
   unsigned nA;
   unsigned words;
   BITSET_WORD stack_buf[512];
   BITSET_WORD *buf;
   BITSET_WORD *old_in;
   BITSET_WORD *old_out;
   BITSET_WORD *new_in;
   BITSET_WORD *new_out;
   bool active;
};

static bool
licm_analysis_init(struct licm_analysis *an, agx_context *ctx,
                   agx_block *const *blocks, unsigned nr_blocks,
                   unsigned file_regs, const BITSET_WORD *cand_ssa)
{
   memset(an, 0, sizeof(*an));
   an->ctx = ctx;
   an->blocks = blocks;
   an->nr_blocks = nr_blocks;
   an->alloc = ctx->alloc;
   an->reserved = agx_reserved_registers(ctx);
   an->file_regs = file_regs;

   util_dynarray_init(&an->uses, NULL);
   util_dynarray_init(&an->affected_vals, NULL);
   util_dynarray_init(&an->dirty_blocks, NULL);
   util_dynarray_init(&an->bank_saves, NULL);
   util_dynarray_init(&an->kill_saves, NULL);

   const unsigned alloc_sz = MAX2(an->alloc, 1u);
   const unsigned blk_sz = MAX2(nr_blocks, 1u);

   an->widths = calloc(alloc_sz, sizeof(*an->widths));
   an->block_demand = calloc(blk_sz, sizeof(*an->block_demand));
   an->use_head = malloc(alloc_sz * sizeof(*an->use_head));
   an->use_tail = malloc(alloc_sz * sizeof(*an->use_tail));
   an->affected_id = malloc(alloc_sz * sizeof(*an->affected_id));
   an->block_slot = malloc(blk_sz * sizeof(*an->block_slot));
   an->bfs_stamp = calloc(blk_sz, sizeof(*an->bfs_stamp));
   an->bfs_queue = malloc(blk_sz * sizeof(*an->bfs_queue));
   if (!an->widths || !an->block_demand || !an->use_head || !an->use_tail ||
       !an->affected_id || !an->block_slot || !an->bfs_stamp || !an->bfs_queue)
      return false;

   for (unsigned i = 0; i < alloc_sz; ++i) {
      an->use_head[i] = UINT32_MAX;
      an->use_tail[i] = UINT32_MAX;
      an->affected_id[i] = -1;
   }
   for (unsigned i = 0; i < blk_sz; ++i)
      an->block_slot[i] = -1;

   /* Single pass over the shader: collect GPR widths and candidate use lists. */
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            if (!I->dest[d].memory && I->dest[d].value < an->alloc) {
               an->widths[I->dest[d].value] =
                  util_next_power_of_two(agx_index_size_16(I->dest[d]));
            }
         }
         if (cand_ssa) {
            agx_foreach_ssa_src(I, s) {
               unsigned v = I->src[s].value;
               if (v >= an->alloc || !BITSET_TEST(cand_ssa, v))
                  continue;
               uint32_t idx =
                  util_dynarray_num_elements(&an->uses, struct licm_use);
               struct licm_use u = {
                  .I = I,
                  .block = block,
                  .s = (uint16_t)s,
                  .next = UINT32_MAX,
               };
               util_dynarray_append(&an->uses, u);
               if (an->use_head[v] == UINT32_MAX) {
                  an->use_head[v] = idx;
                  an->use_tail[v] = idx;
               } else {
                  struct licm_use *uses = (struct licm_use *)an->uses.data;
                  uses[an->use_tail[v]].next = idx;
                  an->use_tail[v] = idx;
               }
            }
         }
      }
   }

   bool need_banks =
      ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding) && an->alloc > 0 &&
      !(ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
        !agx_is_g18g(&ctx->key->dev) && !ctx->agx3_mrt_tile_ops_ordered &&
        file_regs <= 128u);

   if (need_banks) {
      an->ssa_limit = malloc(alloc_sz * sizeof(*an->ssa_limit));
      an->ssa_flags = malloc(alloc_sz * sizeof(*an->ssa_flags));
      if (!an->ssa_limit || !an->ssa_flags)
         return false;
      an->has_bank_limits = compute_ssa_bank_limits(
         ctx, an->ssa_limit, an->ssa_flags, an->widths, an->alloc,
         &an->mrt_high_gpr_active);
      if (an->has_bank_limits) {
         for (unsigned v = 0; v < an->alloc; ++v) {
            unsigned lim = an->ssa_limit[v];
            if (lim >= file_regs)
               continue;
            bool seen = false;
            for (unsigned i = 0; i < an->nr_all_caps; ++i) {
               if (an->all_caps[i] == lim) {
                  seen = true;
                  break;
               }
            }
            if (!seen && an->nr_all_caps < ARRAY_SIZE(an->all_caps))
               an->all_caps[an->nr_all_caps++] = lim;
         }
      }
   }

   return true;
}

static void
licm_analysis_fini(struct licm_analysis *an)
{
   free(an->enter_query_read);
   free(an->bfs_queue);
   free(an->bfs_stamp);
   free(an->block_slot);
   free(an->affected_id);
   free(an->use_tail);
   free(an->use_head);
   free(an->block_demand);
   free(an->ssa_flags);
   free(an->ssa_limit);
   free(an->widths);
   util_dynarray_fini(&an->kill_saves);
   util_dynarray_fini(&an->bank_saves);
   util_dynarray_fini(&an->dirty_blocks);
   util_dynarray_fini(&an->affected_vals);
   util_dynarray_fini(&an->uses);
}

/* Single-block register demand matching agx_calc_register_demand_per_block(ctx,
 * false, ...). */
static unsigned
block_demand_one(struct licm_analysis *an, const agx_block *block)
{
   const agx_context *ctx = an->ctx;
   const uint8_t *widths = an->widths;
   const unsigned alloc = an->alloc;

   unsigned demand = an->reserved;
   unsigned block_max = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, i) {
      if (i < alloc)
         demand += widths[i];
   }
   block_max = MAX2(demand, block_max);

   unsigned late_kill_count = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         continue;

      if (I->op == AGX_OPCODE_PRELOAD) {
         unsigned size = agx_size_align_16(I->src[0].size);
         block_max = MAX2(block_max, I->src[0].value + size);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         unsigned size = agx_size_align_16(I->src[0].size);
         block_max = MAX2(block_max, I->imm + size);
      }

      demand -= late_kill_count;
      late_kill_count = 0;
      const bool split = agx_trial_coalesces_split(ctx, I);

      agx_foreach_src(I, s) {
         if (!I->src[s].kill)
            continue;
         assert(I->src[s].type == AGX_INDEX_NORMAL);
         if (I->src[s].memory || I->src[s].value >= alloc)
            continue;

         bool skip = false;
         for (unsigned backwards = 0; backwards < s; ++backwards) {
            if (agx_is_equiv(I->src[backwards], I->src[s])) {
               skip = true;
               break;
            }
         }
         if (!skip) {
            if (split)
               demand -= widths[I->src[s].value];
            else
               late_kill_count += widths[I->src[s].value];
         }
      }

      agx_foreach_ssa_dest(I, d) {
         if (I->dest[d].memory || I->dest[d].value >= alloc)
            continue;

         unsigned real_width = widths[I->dest[d].value];
         unsigned pot_width = util_next_power_of_two(real_width);
         demand += pot_width;
         late_kill_count += (pot_width - real_width);

         if (I->op == AGX_OPCODE_ENTER_QUERY_M5) {
            if (!an->enter_query_read_built) {
               an->enter_query_read = BITSET_CALLOC(MAX2(alloc, 1u));
               if (an->enter_query_read) {
                  agx_foreach_instr_global(ctx, J) {
                     agx_foreach_ssa_src(J, js) {
                        if (J->src[js].value < alloc)
                           BITSET_SET(an->enter_query_read, J->src[js].value);
                     }
                  }
               }
               an->enter_query_read_built = true;
            }
            if (an->enter_query_read &&
                !BITSET_TEST(an->enter_query_read, I->dest[d].value))
               late_kill_count += real_width;
         }
      }

      block_max = MAX2(demand, block_max);
   }

   return block_max;
}

static void
licm_analysis_refresh_full(struct licm_analysis *an)
{
   agx_compute_liveness(an->ctx);
   for (unsigned b = 0; b < an->nr_blocks; ++b) {
      if (an->blocks[b])
         an->block_demand[b] = block_demand_one(an, an->blocks[b]);
      else
         an->block_demand[b] = 0;
   }
   an->liveness_valid = true;
}

static void
licm_bank_apply_merges(struct licm_analysis *an, const agx_index *replace,
                       const struct util_dynarray *merged)
{
   util_dynarray_clear(&an->bank_saves);
   if (!an->has_bank_limits)
      return;

   util_dynarray_foreach(merged, const unsigned, vp) {
      const unsigned m = *vp;
      if (m >= an->alloc)
         continue;
      const agx_index rep = replace[m];
      if (rep.type != AGX_INDEX_NORMAL || rep.value >= an->alloc)
         continue;
      const unsigned r = rep.value;

      uint16_t new_lim = MIN2(an->ssa_limit[r], an->ssa_limit[m]);
      uint8_t new_fl = an->ssa_flags[r] | an->ssa_flags[m];
      if (new_fl & SSA_BANK_LOW_GPR)
         new_fl &= ~SSA_BANK_HIGH_GPR;
      else if (an->mrt_high_gpr_active && (new_fl & SSA_BANK_TEX_GPR))
         new_fl |= SSA_BANK_HIGH_GPR;

      if (new_lim != an->ssa_limit[r] || new_fl != an->ssa_flags[r]) {
         struct licm_bank_save sv = {r, an->ssa_limit[r], an->ssa_flags[r]};
         util_dynarray_append(&an->bank_saves, sv);
         an->ssa_limit[r] = new_lim;
         an->ssa_flags[r] = new_fl;
      }
   }
}

static void
licm_bank_rollback(struct licm_analysis *an)
{
   util_dynarray_foreach_reverse(&an->bank_saves, const struct licm_bank_save,
                                 sv) {
      an->ssa_limit[sv->v] = sv->limit;
      an->ssa_flags[sv->v] = sv->flags;
   }
   util_dynarray_clear(&an->bank_saves);
}

static void
licm_analysis_commit_uses(struct licm_analysis *an, const agx_index *replace,
                          const struct util_dynarray *merged,
                          const struct util_dynarray *moves, agx_block *pre)
{
   struct licm_use *uses = (struct licm_use *)an->uses.data;

   /* Update use blocks for permanently hoisted instructions and tombstones for
    * permanently removed instructions that read candidate SSA values. */
   if (moves) {
      util_dynarray_foreach(moves, const struct licm_move, m) {
         agx_foreach_ssa_src(m->I, s) {
            unsigned v = m->I->src[s].value;
            if (v >= an->alloc)
               continue;
            for (uint32_t ui = an->use_head[v]; ui != UINT32_MAX;
                 ui = uses[ui].next) {
               if (uses[ui].I == m->I && uses[ui].s == s) {
                  if (m->hoisted && pre)
                     uses[ui].block = pre;
                  else if (!m->hoisted) {
                     uses[ui].I = NULL;
                     uses[ui].block = NULL;
                  }
               }
            }
         }
      }
   }

   /* Splice each merged value's use list onto its representative in O(1). */
   util_dynarray_foreach(merged, const unsigned, vp) {
      const unsigned m = *vp;
      if (m >= an->alloc || an->use_head[m] == UINT32_MAX)
         continue;
      const agx_index rep = replace[m];
      if (rep.type != AGX_INDEX_NORMAL || rep.value >= an->alloc)
         continue;
      const unsigned r = rep.value;
      if (r == m)
         continue;
      if (an->use_head[r] == UINT32_MAX) {
         an->use_head[r] = an->use_head[m];
         an->use_tail[r] = an->use_tail[m];
      } else {
         uses[an->use_tail[r]].next = an->use_head[m];
         an->use_tail[r] = an->use_tail[m];
      }
      an->use_head[m] = UINT32_MAX;
      an->use_tail[m] = UINT32_MAX;
   }
}

static inline void
licm_add_affected(struct licm_analysis *an, unsigned v)
{
   if (v >= an->alloc || an->affected_id[v] >= 0)
      return;
   unsigned id = util_dynarray_num_elements(&an->affected_vals, unsigned);
   an->affected_id[v] = (int32_t)id;
   util_dynarray_append(&an->affected_vals, v);
}

static inline void
licm_add_dirty_block(struct licm_analysis *an, unsigned bidx)
{
   if (bidx >= an->nr_blocks || !an->blocks[bidx] || an->block_slot[bidx] >= 0)
      return;
   unsigned slot = util_dynarray_num_elements(&an->dirty_blocks, unsigned);
   an->block_slot[bidx] = (int32_t)slot;
   util_dynarray_append(&an->dirty_blocks, bidx);
}

static void
licm_reset_trial_marks(struct licm_analysis *an)
{
   util_dynarray_foreach(&an->affected_vals, const unsigned, vp)
      an->affected_id[*vp] = -1;
   util_dynarray_clear(&an->affected_vals);

   util_dynarray_foreach(&an->dirty_blocks, const unsigned, bp)
      an->block_slot[*bp] = -1;
   util_dynarray_clear(&an->dirty_blocks);
}

static void
licm_local_live_fini(struct licm_local_live *ll)
{
   if (ll->buf && ll->buf != ll->stack_buf)
      free(ll->buf);
   ll->buf = NULL;
   ll->active = false;
}

/* Recompute liveness restricted to `an->affected_vals` over `an->dirty_blocks`
 * only. Verifies that no external incoming edge into `dirty_blocks` changes its
 * propagated liveness; if an edge case (unreachable code, escaping merged use,
 * or irreducible entry) would leak outside `dirty_blocks`, returns false
 * without mutating any block liveness so the caller can fall back to full
 * agx_compute_liveness(). */
static bool
licm_local_live_apply(struct licm_analysis *an,
                      const struct util_dynarray *merged,
                      struct licm_local_live *ll)
{
   memset(ll, 0, sizeof(*ll));
   util_dynarray_clear(&an->kill_saves);

   const unsigned nr_dirty =
      util_dynarray_num_elements(&an->dirty_blocks, unsigned);
   const unsigned nA = util_dynarray_num_elements(&an->affected_vals, unsigned);
   if (!nr_dirty || !nA)
      return true;

   /* If any merged value has an active use outside `dirty_blocks`, liveness
    * outside `dirty_blocks` changes; fall back to full liveness. */
   const struct licm_use *uses = (const struct licm_use *)an->uses.data;
   util_dynarray_foreach(merged, const unsigned, vp) {
      const unsigned m = *vp;
      if (m >= an->alloc)
         continue;
      for (uint32_t ui = an->use_head[m]; ui != UINT32_MAX; ui = uses[ui].next) {
         if (!uses[ui].I || !uses[ui].block)
            continue;
         unsigned ub = uses[ui].block->index;
         if (ub >= an->nr_blocks || an->block_slot[ub] < 0)
            return false;
      }
   }

   const unsigned *dirty = (const unsigned *)an->dirty_blocks.data;
   const unsigned *A = (const unsigned *)an->affected_vals.data;
   const unsigned words = BITSET_WORDS(nA);
   const size_t grid_words = (size_t)nr_dirty * words;

   /* Persistent rollback/result arrays: old_in, old_out, new_in, new_out. */
   const size_t persist_words = 4 * grid_words;
   ll->nr_dirty = nr_dirty;
   ll->nA = nA;
   ll->words = words;
   if (persist_words <= ARRAY_SIZE(ll->stack_buf)) {
      ll->buf = ll->stack_buf;
      memset(ll->buf, 0, persist_words * sizeof(BITSET_WORD));
   } else {
      ll->buf = calloc(persist_words, sizeof(BITSET_WORD));
      if (!ll->buf)
         return false;
   }
   ll->old_in = ll->buf;
   ll->old_out = ll->old_in + grid_words;
   ll->new_in = ll->old_out + grid_words;
   ll->new_out = ll->new_in + grid_words;

   /* Transient solver arrays: gen, kill, tmp, old_prop, new_prop. */
   const size_t work_words = 2 * grid_words + 3 * words;
   BITSET_WORD stack_work[512];
   BITSET_WORD *work = work_words <= ARRAY_SIZE(stack_work)
                          ? stack_work
                          : calloc(work_words, sizeof(BITSET_WORD));
   bool stack_has_phi[64];
   bool *has_phi = nr_dirty <= ARRAY_SIZE(stack_has_phi)
                      ? stack_has_phi
                      : calloc(nr_dirty, sizeof(bool));
   unsigned stack_wl[64];
   unsigned *wl = nr_dirty <= ARRAY_SIZE(stack_wl)
                     ? stack_wl
                     : malloc(nr_dirty * sizeof(unsigned));
   BITSET_DECLARE(stack_wl_present, 64);
   BITSET_WORD *wl_present = nr_dirty <= 64 ? stack_wl_present
                                            : BITSET_CALLOC(nr_dirty);
   if (!work || !has_phi || !wl || !wl_present) {
      if (work && work != stack_work)
         free(work);
      if (has_phi && has_phi != stack_has_phi)
         free(has_phi);
      if (wl && wl != stack_wl)
         free(wl);
      if (wl_present && wl_present != stack_wl_present)
         free(wl_present);
      licm_local_live_fini(ll);
      return false;
   }
   if (work == stack_work)
      memset(stack_work, 0, work_words * sizeof(BITSET_WORD));
   if (has_phi == stack_has_phi)
      memset(stack_has_phi, 0, nr_dirty * sizeof(bool));
   if (wl_present == stack_wl_present)
      memset(stack_wl_present, 0, BITSET_BYTES(nr_dirty));

   BITSET_WORD *gen = work;
   BITSET_WORD *kill = gen + grid_words;
   BITSET_WORD *tmp = kill + grid_words;
   BITSET_WORD *old_prop = tmp + words;
   BITSET_WORD *new_prop = old_prop + words;

   unsigned wl_head = 0, wl_count = 0;

   /* 1. Snapshot old_in/old_out, compute local gen/kill, and initialize new_out
    * from external successors outside `dirty_blocks`. */
   for (unsigned slot = 0; slot < nr_dirty; ++slot) {
      agx_block *B = an->blocks[dirty[slot]];
      BITSET_WORD *oin = ll->old_in + (size_t)slot * words;
      BITSET_WORD *oout = ll->old_out + (size_t)slot * words;
      BITSET_WORD *nout = ll->new_out + (size_t)slot * words;
      BITSET_WORD *gb = gen + (size_t)slot * words;
      BITSET_WORD *kb = kill + (size_t)slot * words;

      for (unsigned ai = 0; ai < nA; ++ai) {
         if (u_sparse_bitset_test(&B->live_in, A[ai]))
            BITSET_SET(oin, ai);
         if (u_sparse_bitset_test(&B->live_out, A[ai]))
            BITSET_SET(oout, ai);
      }

      agx_foreach_successor(B, S) {
         if (S->index < an->nr_blocks && an->block_slot[S->index] >= 0)
            continue;
         bool s_has_phi = false;
         agx_foreach_phi_in_block(S, phi) {
            s_has_phi = true;
            break;
         }
         if (!s_has_phi) {
            for (unsigned ai = 0; ai < nA; ++ai) {
               if (u_sparse_bitset_test(&S->live_in, A[ai]))
                  BITSET_SET(nout, ai);
            }
         } else {
            memset(tmp, 0, words * sizeof(BITSET_WORD));
            for (unsigned ai = 0; ai < nA; ++ai) {
               if (u_sparse_bitset_test(&S->live_in, A[ai]))
                  BITSET_SET(tmp, ai);
            }
            agx_foreach_phi_in_block(S, phi) {
               if (phi->dest[0].type == AGX_INDEX_NORMAL &&
                   phi->dest[0].value < an->alloc) {
                  int32_t ai = an->affected_id[phi->dest[0].value];
                  if (ai >= 0)
                     BITSET_CLEAR(tmp, (unsigned)ai);
               }
            }
            unsigned pred_idx = agx_predecessor_index(S, B);
            agx_foreach_phi_in_block(S, phi) {
               agx_index op = phi->src[pred_idx];
               if (op.type == AGX_INDEX_NORMAL && op.value < an->alloc) {
                  int32_t ai = an->affected_id[op.value];
                  if (ai >= 0)
                     BITSET_SET(tmp, (unsigned)ai);
               }
            }
            for (unsigned w = 0; w < words; ++w)
               nout[w] |= tmp[w];
         }
      }

      agx_foreach_instr_in_block_rev(B, I) {
         if (I->op == AGX_OPCODE_PHI) {
            has_phi[slot] = true;
            continue;
         }
         agx_foreach_ssa_dest(I, d) {
            unsigned v = I->dest[d].value;
            if (v < an->alloc) {
               int32_t ai = an->affected_id[v];
               if (ai >= 0) {
                  BITSET_CLEAR(gb, (unsigned)ai);
                  BITSET_SET(kb, (unsigned)ai);
               }
            }
         }
         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            if (v < an->alloc) {
               int32_t ai = an->affected_id[v];
               if (ai >= 0) {
                  BITSET_SET(gb, (unsigned)ai);
                  BITSET_CLEAR(kb, (unsigned)ai);
               }
            }
         }
      }

      /* Push in reverse order so later blocks solve first. */
      wl_head = (wl_head + nr_dirty - 1) % nr_dirty;
      wl[wl_head] = slot;
      wl_count++;
      BITSET_SET(wl_present, slot);
   }

   /* 2. Backward dataflow fixed-point over `dirty_blocks` for `A`. */
   while (wl_count > 0) {
      unsigned slot = wl[wl_head];
      wl_head = (wl_head + 1) % nr_dirty;
      wl_count--;
      BITSET_CLEAR(wl_present, slot);

      agx_block *B = an->blocks[dirty[slot]];
      const BITSET_WORD *gb = gen + (size_t)slot * words;
      const BITSET_WORD *kb = kill + (size_t)slot * words;
      BITSET_WORD *in_b = ll->new_in + (size_t)slot * words;
      const BITSET_WORD *out_b = ll->new_out + (size_t)slot * words;

      for (unsigned w = 0; w < words; ++w)
         in_b[w] = (out_b[w] & ~kb[w]) | gb[w];

      if (has_phi[slot]) {
         memcpy(tmp, in_b, words * sizeof(BITSET_WORD));
         agx_foreach_phi_in_block(B, phi) {
            if (phi->dest[0].type == AGX_INDEX_NORMAL &&
                phi->dest[0].value < an->alloc) {
               int32_t ai = an->affected_id[phi->dest[0].value];
               if (ai >= 0)
                  BITSET_CLEAR(tmp, (unsigned)ai);
            }
         }
      }

      const BITSET_WORD *prop = has_phi[slot] ? tmp : in_b;
      agx_foreach_predecessor(B, pred) {
         unsigned pidx = (*pred)->index;
         if (pidx >= an->nr_blocks || an->block_slot[pidx] < 0)
            continue;
         unsigned pslot = (unsigned)an->block_slot[pidx];
         BITSET_WORD *out_p = ll->new_out + (size_t)pslot * words;
         bool changed = false;

         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD old = out_p[w];
            BITSET_WORD nw = old | prop[w];
            if (nw != old) {
               out_p[w] = nw;
               changed = true;
            }
         }

         if (has_phi[slot]) {
            unsigned pred_idx = agx_predecessor_index(B, *pred);
            agx_foreach_phi_in_block(B, phi) {
               agx_index op = phi->src[pred_idx];
               if (op.type == AGX_INDEX_NORMAL && op.value < an->alloc) {
                  int32_t ai = an->affected_id[op.value];
                  if (ai >= 0 && !BITSET_TEST(out_p, (unsigned)ai)) {
                     BITSET_SET(out_p, (unsigned)ai);
                     changed = true;
                  }
               }
            }
         }

         if (changed && !BITSET_TEST(wl_present, pslot)) {
            wl[(wl_head + wl_count) % nr_dirty] = pslot;
            wl_count++;
            BITSET_SET(wl_present, pslot);
         }
      }
   }

   /* 3. Verify that every external incoming edge P -> B propagates the exact
    * same liveness bits as before; otherwise bail before mutating anything. */
   bool boundary_ok = true;
   for (unsigned slot = 0; slot < nr_dirty && boundary_ok; ++slot) {
      agx_block *B = an->blocks[dirty[slot]];
      bool has_ext_pred = false;
      agx_foreach_predecessor(B, pred) {
         if ((*pred)->index >= an->nr_blocks ||
             an->block_slot[(*pred)->index] < 0) {
            has_ext_pred = true;
            break;
         }
      }
      if (!has_ext_pred)
         continue;

      const BITSET_WORD *oin = ll->old_in + (size_t)slot * words;
      const BITSET_WORD *nin = ll->new_in + (size_t)slot * words;
      if (!has_phi[slot]) {
         if (memcmp(oin, nin, words * sizeof(BITSET_WORD)) != 0)
            boundary_ok = false;
         continue;
      }

      memcpy(old_prop, oin, words * sizeof(BITSET_WORD));
      memcpy(new_prop, nin, words * sizeof(BITSET_WORD));
      agx_foreach_phi_in_block(B, phi) {
         if (phi->dest[0].type == AGX_INDEX_NORMAL &&
             phi->dest[0].value < an->alloc) {
            int32_t ai = an->affected_id[phi->dest[0].value];
            if (ai >= 0) {
               BITSET_CLEAR(old_prop, (unsigned)ai);
               BITSET_CLEAR(new_prop, (unsigned)ai);
            }
         }
      }
      agx_foreach_predecessor(B, pred) {
         if ((*pred)->index < an->nr_blocks &&
             an->block_slot[(*pred)->index] >= 0)
            continue;
         unsigned pred_idx = agx_predecessor_index(B, *pred);
         BITSET_WORD diff = 0;
         for (unsigned w = 0; w < words; ++w)
            diff |= old_prop[w] ^ new_prop[w];
         if (!diff)
            continue;
         /* A differing bit is masked only if a phi source on this edge forces
          * it live regardless of live_in. */
         for (unsigned ai = 0; ai < nA; ++ai) {
            if (BITSET_TEST(old_prop, ai) == BITSET_TEST(new_prop, ai))
               continue;
            bool forced_by_phi = false;
            agx_foreach_phi_in_block(B, phi) {
               agx_index op = phi->src[pred_idx];
               if (op.type == AGX_INDEX_NORMAL && op.value == A[ai]) {
                  forced_by_phi = true;
                  break;
               }
            }
            if (!forced_by_phi) {
               boundary_ok = false;
               break;
            }
         }
         if (!boundary_ok)
            break;
      }
   }

   if (boundary_ok) {
      /* 4. Apply delta to live_in, live_out, and affected src.kill bits. */
      for (unsigned slot = 0; slot < nr_dirty; ++slot) {
         agx_block *B = an->blocks[dirty[slot]];
         const BITSET_WORD *oin = ll->old_in + (size_t)slot * words;
         const BITSET_WORD *oout = ll->old_out + (size_t)slot * words;
         const BITSET_WORD *nin = ll->new_in + (size_t)slot * words;
         const BITSET_WORD *nout = ll->new_out + (size_t)slot * words;

         for (unsigned ai = 0; ai < nA; ++ai) {
            bool o_in = BITSET_TEST(oin, ai);
            bool n_in = BITSET_TEST(nin, ai);
            if (o_in != n_in) {
               if (n_in)
                  u_sparse_bitset_set(&B->live_in, A[ai]);
               else
                  u_sparse_bitset_clear(&B->live_in, A[ai]);
            }
            bool o_out = BITSET_TEST(oout, ai);
            bool n_out = BITSET_TEST(nout, ai);
            if (o_out != n_out) {
               if (n_out)
                  u_sparse_bitset_set(&B->live_out, A[ai]);
               else
                  u_sparse_bitset_clear(&B->live_out, A[ai]);
            }
         }

         memcpy(tmp, nout, words * sizeof(BITSET_WORD));
         agx_foreach_instr_in_block_rev(B, I) {
            if (I->op == AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(I, d) {
               unsigned v = I->dest[d].value;
               if (v < an->alloc) {
                  int32_t ai = an->affected_id[v];
                  if (ai >= 0)
                     BITSET_CLEAR(tmp, (unsigned)ai);
               }
            }
            agx_foreach_ssa_src(I, s) {
               unsigned v = I->src[s].value;
               if (v < an->alloc) {
                  int32_t ai = an->affected_id[v];
                  if (ai >= 0) {
                     bool new_kill = !BITSET_TEST(tmp, (unsigned)ai);
                     if (I->src[s].kill != new_kill) {
                        struct licm_kill_save ks = {
                           .I = I,
                           .s = (uint16_t)s,
                           .kill = I->src[s].kill,
                        };
                        util_dynarray_append(&an->kill_saves, ks);
                        I->src[s].kill = new_kill;
                     }
                     BITSET_SET(tmp, (unsigned)ai);
                  }
               }
            }
         }
      }
      ll->active = true;
   }

   if (work != stack_work)
      free(work);
   if (has_phi != stack_has_phi)
      free(has_phi);
   if (wl != stack_wl)
      free(wl);
   if (wl_present != stack_wl_present)
      free(wl_present);

   if (!boundary_ok)
      licm_local_live_fini(ll);
   return boundary_ok;
}

static void
licm_local_live_rollback(struct licm_analysis *an, struct licm_local_live *ll)
{
   if (!ll->active)
      return;

   const unsigned *dirty = (const unsigned *)an->dirty_blocks.data;
   const unsigned *A = (const unsigned *)an->affected_vals.data;
   const unsigned words = ll->words;

   for (unsigned slot = 0; slot < ll->nr_dirty; ++slot) {
      agx_block *B = an->blocks[dirty[slot]];
      const BITSET_WORD *oin = ll->old_in + (size_t)slot * words;
      const BITSET_WORD *oout = ll->old_out + (size_t)slot * words;
      const BITSET_WORD *nin = ll->new_in + (size_t)slot * words;
      const BITSET_WORD *nout = ll->new_out + (size_t)slot * words;

      for (unsigned ai = 0; ai < ll->nA; ++ai) {
         bool o_in = BITSET_TEST(oin, ai);
         bool n_in = BITSET_TEST(nin, ai);
         if (o_in != n_in) {
            if (o_in)
               u_sparse_bitset_set(&B->live_in, A[ai]);
            else
               u_sparse_bitset_clear(&B->live_in, A[ai]);
         }
         bool o_out = BITSET_TEST(oout, ai);
         bool n_out = BITSET_TEST(nout, ai);
         if (o_out != n_out) {
            if (o_out)
               u_sparse_bitset_set(&B->live_out, A[ai]);
            else
               u_sparse_bitset_clear(&B->live_out, A[ai]);
         }
      }
   }

   util_dynarray_foreach_reverse(&an->kill_saves, const struct licm_kill_save,
                                 ks) {
      ks->I->src[ks->s].kill = ks->kill;
   }
   util_dynarray_clear(&an->kill_saves);
   ll->active = false;
}

/* Verify that extending the live ranges of `vals[0..nr_vals-1]` does not
 * overflow any AGX3 constrained register bank (including RA's 16-half high_gpr
 * floor in ordered MRT shaders), using cached widths and bank limits. */
static bool
ssa_bank_fits_cached(const struct licm_analysis *an, const unsigned *vals,
                     unsigned nr_vals, const struct licm_loop *loop,
                     const agx_block *pre)
{
   if (!an->has_bank_limits || !nr_vals)
      return true;

   const unsigned alloc = an->alloc;
   const unsigned file_regs = an->file_regs;
   const uint16_t *ssa_limit = an->ssa_limit;
   const uint8_t *ssa_flags = an->ssa_flags;
   const uint8_t *widths = an->widths;

   unsigned min_val_lim = UINT_MAX;
   bool any_high_gpr = false;
   for (unsigned vi = 0; vi < nr_vals; ++vi) {
      unsigned v = vals[vi];
      if (v < alloc) {
         min_val_lim = MIN2(min_val_lim, (unsigned)ssa_limit[v]);
         if (ssa_flags[v] & SSA_BANK_HIGH_GPR)
            any_high_gpr = true;
      }
   }
   if (min_val_lim >= file_regs && !any_high_gpr)
      return true;

   bool fits = true;
   for (unsigned ci = 0; ci < an->nr_all_caps && fits; ++ci) {
      unsigned cap = an->all_caps[ci];
      if (cap < min_val_lim)
         continue;
      fits = check_bank_range(an->blocks, an->nr_blocks, vals, nr_vals, loop,
                              pre, ssa_limit, ssa_flags, widths, alloc,
                              an->reserved, cap, cap, 0);
   }

   if (fits && any_high_gpr) {
      const unsigned hi_floor = MAX2(an->reserved, 16u);
      for (unsigned ci = 0; ci < an->nr_all_caps && fits; ++ci) {
         unsigned cap = an->all_caps[ci];
         if (cap < min_val_lim)
            continue;
         fits = check_bank_range(an->blocks, an->nr_blocks, vals, nr_vals, loop,
                                 pre, ssa_limit, ssa_flags, widths, alloc,
                                 hi_floor, cap, cap, SSA_BANK_HIGH_GPR);
      }
      if (fits) {
         fits = check_bank_range(an->blocks, an->nr_blocks, vals, nr_vals, loop,
                                 pre, ssa_limit, ssa_flags, widths, alloc,
                                 hi_floor, file_regs, UINT16_MAX,
                                 SSA_BANK_HIGH_GPR);
      }
   }

   return fits;
}

static bool
licm_bank_fits(const struct licm_analysis *an, const struct licm_loop *loop,
               const agx_block *pre, const struct util_dynarray *moves)
{
   if (!an->has_bank_limits)
      return true;

   unsigned stack_vals[64];
   unsigned nr_moves = util_dynarray_num_elements(moves, struct licm_move);
   unsigned *vals =
      nr_moves <= 64 ? stack_vals : malloc(nr_moves * sizeof(*vals));
   if (!vals)
      return false;

   unsigned nr_vals = 0;
   util_dynarray_foreach(moves, const struct licm_move, m) {
      if (m->hoisted)
         vals[nr_vals++] = m->I->dest[0].value;
   }

   bool fits = ssa_bank_fits_cached(an, vals, nr_vals, loop, pre);
   if (vals != stack_vals)
      free(vals);
   return fits;
}

/* Evaluate a trial hoist in `loop` / `pre`. Uses incremental local liveness
 * and demand whenever the change stays inside `{pre} U loop`; falls back to
 * whole-program liveness only for escaping merged values or non-local edges.
 * On return, if `fits` is true, `an->block_demand` and liveness are committed
 * for the accepted program; if `fits` is false, `*out_used_local` tells the
 * caller whether local rollback restores liveness without a full recompute. */
static bool
licm_hoist_fits(struct licm_analysis *an, const struct licm_loop *loop,
                const agx_block *pre, const struct util_dynarray *moves,
                const agx_index *replace, const struct util_dynarray *merged,
                unsigned width, unsigned max_demand, unsigned file_regs,
                unsigned outside_max_demand, unsigned pre_orig_demand,
                struct licm_local_live *ll, bool *out_used_local)
{
   licm_reset_trial_marks(an);
   licm_bank_apply_merges(an, replace, merged);

   /* Dirty region is {pre} U [loop->header .. loop->latch]. */
   licm_add_dirty_block(an, pre->index);
   for (unsigned b = loop->header; b <= loop->latch && b < an->nr_blocks; ++b)
      licm_add_dirty_block(an, b);

   /* Affected SSAs: every hoisted/merged dest plus any hoisted SSA source. */
   util_dynarray_foreach(moves, const struct licm_move, m) {
      if (m->I->nr_dests >= 1 && m->I->dest[0].type == AGX_INDEX_NORMAL)
         licm_add_affected(an, m->I->dest[0].value);
      agx_foreach_ssa_src(m->I, s)
         licm_add_affected(an, m->I->src[s].value);
   }

   bool local_ok =
      an->liveness_valid && licm_local_live_apply(an, merged, ll);
   *out_used_local = local_ok;

   if (local_ok) {
      const unsigned nr_dirty =
         util_dynarray_num_elements(&an->dirty_blocks, unsigned);
      const unsigned *dirty = (const unsigned *)an->dirty_blocks.data;
      unsigned stack_demands[64];
      unsigned *trial_demands =
         nr_dirty <= ARRAY_SIZE(stack_demands)
            ? stack_demands
            : malloc(nr_dirty * sizeof(*trial_demands));
      if (!trial_demands)
         return false;

      unsigned pre_demand = 0;
      unsigned loop_demand = 0;
      for (unsigned slot = 0; slot < nr_dirty; ++slot) {
         unsigned b = dirty[slot];
         unsigned d = block_demand_one(an, an->blocks[b]);
         trial_demands[slot] = d;
         if (b == pre->index)
            pre_demand = d;
         else
            loop_demand = MAX2(loop_demand, d);
      }

      const unsigned total_demand =
         MAX2(outside_max_demand, MAX2(loop_demand, pre_demand));
      bool fits = true;
      if (!an->ctx->has_spill_pcopy_reserved) {
         if (total_demand > max_demand || total_demand + width > file_regs)
            fits = false;
      } else {
         if (total_demand > max_demand || loop_demand + width > file_regs)
            fits = false;
         else if (pre_demand > pre_orig_demand &&
                  pre_demand + width > file_regs)
            fits = false;
      }

      if (fits)
         fits = licm_bank_fits(an, loop, pre, moves);

      if (fits) {
         for (unsigned slot = 0; slot < nr_dirty; ++slot)
            an->block_demand[dirty[slot]] = trial_demands[slot];
      }

      if (trial_demands != stack_demands)
         free(trial_demands);
      return fits;
   }

   /* Fallback for escaping merged values or irreducible CFG edges. */
   agx_compute_liveness(an->ctx);
   an->liveness_valid = false;
   unsigned *tmp_demand = calloc(MAX2(an->nr_blocks, 1u), sizeof(*tmp_demand));
   if (!tmp_demand)
      return false;

   const unsigned demand = agx_calc_register_demand_per_block(
      an->ctx, false, tmp_demand, an->nr_blocks);
   bool fits = true;
   if (!an->ctx->has_spill_pcopy_reserved) {
      if (demand > max_demand || demand + width > file_regs)
         fits = false;
   } else {
      if (demand > max_demand) {
         fits = false;
      } else {
         unsigned loop_demand = 0;
         for (unsigned b = loop->header;
              b <= loop->latch && b < an->nr_blocks; ++b) {
            if (an->blocks[b])
               loop_demand = MAX2(loop_demand, tmp_demand[b]);
         }
         if (loop_demand + width > file_regs)
            fits = false;
         else if (pre->index < an->nr_blocks &&
                  tmp_demand[pre->index] > pre_orig_demand &&
                  tmp_demand[pre->index] + width > file_regs)
            fits = false;
      }
   }

   if (fits)
      fits = licm_bank_fits(an, loop, pre, moves);

   if (fits) {
      memcpy(an->block_demand, tmp_demand,
             an->nr_blocks * sizeof(*an->block_demand));
      an->liveness_valid = true;
   }
   free(tmp_demand);
   return fits;
}

static int
cmp_group_priority(const void *a, const void *b)
{
   const struct licm_group *x = a, *y = b;
   if (x->count != y->count)
      return x->count > y->count ? -1 : 1;
   if (x->live_halves != y->live_halves)
      return x->live_halves < y->live_halves ? -1 : 1;
   return x->first < y->first ? -1 : x->first > y->first ? 1 : 0;
}

static void
hoist_group(agx_cursor *cursor, const struct licm_group *g, agx_index *replace,
            struct util_dynarray *moves, struct util_dynarray *merged)
{
   agx_instr *rep = g->items[0].I;

   for (unsigned i = 0; i < g->nr_items; ++i) {
      agx_instr *I = g->items[i].I;
      agx_block *blk = g->items[i].block;
      struct licm_move m = {
         .I = I,
         .block = blk,
         .prev = I->link.prev == &blk->instructions
                    ? NULL
                    : list_entry(I->link.prev, agx_instr, link),
         .hoisted = (i == 0),
      };
      util_dynarray_append(moves, m);
      agx_remove_instruction(I);

      if (i == 0) {
         agx_builder_insert(cursor, I);
      } else {
         replace[I->dest[0].value] = rep->dest[0];
         util_dynarray_append(merged, I->dest[0].value);
      }
   }
}

static void
apply_rewrites_fast(const struct licm_analysis *an, const agx_index *replace,
                    const struct util_dynarray *merged,
                    struct util_dynarray *rewrites)
{
   if (!util_dynarray_num_elements(merged, unsigned))
      return;

   const struct licm_use *uses = (const struct licm_use *)an->uses.data;
   util_dynarray_foreach(merged, const unsigned, vp) {
      const unsigned v = *vp;
      if (v >= an->alloc)
         continue;
      const agx_index r = replace[v];
      if (r.type != AGX_INDEX_NORMAL)
         continue;

      for (uint32_t ui = an->use_head[v]; ui != UINT32_MAX; ui = uses[ui].next) {
         agx_instr *I = uses[ui].I;
         if (!I)
            continue;
         const unsigned s = uses[ui].s;
         if (I->src[s].type != AGX_INDEX_NORMAL || I->src[s].value != v)
            continue;

         struct licm_rewrite rw = {I, s, I->src[s]};
         util_dynarray_append(rewrites, rw);
         agx_replace_src(I, s, r);
      }
   }
}

static void
clear_replace(agx_index *replace, struct util_dynarray *merged)
{
   util_dynarray_foreach(merged, unsigned, v)
      replace[*v] = agx_null();
   util_dynarray_clear(merged);
}

static void
free_groups(struct util_dynarray *groups)
{
   util_dynarray_foreach(groups, struct licm_group, g)
      free(g->items);
   util_dynarray_clear(groups);
}

static void
revert(struct util_dynarray *moves, struct util_dynarray *rewrites)
{
   util_dynarray_foreach(rewrites, struct licm_rewrite, r)
      r->I->src[r->s] = r->old;

   /* Each recorded predecessor is one the pass never moved, since any moved
    * before it was already gone: restoring in reverse removal order puts
    * instructions that were adjacent back in their order. */
   util_dynarray_foreach_reverse(moves, struct licm_move, m) {
      /* Hoisted instructions sit in the preheader; merged ones were only
       * removed. */
      if (m->I->link.next)
         list_del(&m->I->link);
      list_add(&m->I->link,
               m->prev ? &m->prev->link : &m->block->instructions);
   }
}

static unsigned
licm_outside_max_demand(const struct licm_analysis *an,
                        const struct licm_loop *loop, const agx_block *pre)
{
   unsigned max_d = 0;
   for (unsigned b = 0; b < an->nr_blocks; ++b) {
      if (!an->blocks[b])
         continue;
      if (b == pre->index || (b >= loop->header && b <= loop->latch))
         continue;
      max_d = MAX2(max_d, an->block_demand[b]);
   }
   return max_d;
}

bool
agx_opt_licm(agx_context *ctx, unsigned max_demand, unsigned file_regs)
{
   /* Passes that delete blocks leave gaps in the indices. */
   unsigned nr_blocks = 0;
   bool has_loop = false;
   agx_foreach_block(ctx, block) {
      nr_blocks = MAX2(nr_blocks, block->index + 1);
      if (!has_loop) {
         agx_foreach_successor(block, succ) {
            if (succ->loop_header && succ->index <= block->index) {
               has_loop = true;
               break;
            }
         }
      }
   }
   if (!has_loop)
      return false;

   agx_block *stack_blocks[128];
   struct licm_loop stack_loops[128];
   const unsigned blk_sz = MAX2(nr_blocks, 1u);
   agx_block **blocks = blk_sz <= ARRAY_SIZE(stack_blocks)
                           ? stack_blocks
                           : calloc(blk_sz, sizeof(*blocks));
   struct licm_loop *loops = blk_sz <= ARRAY_SIZE(stack_loops)
                                ? stack_loops
                                : calloc(blk_sz, sizeof(*loops));
   unsigned nr_loops = 0;
   bool progress = false;
   if (!blocks || !loops)
      goto out_loops;
   if (blocks == stack_blocks)
      memset(stack_blocks, 0, blk_sz * sizeof(*blocks));
   if (loops == stack_loops)
      memset(stack_loops, 0, blk_sz * sizeof(*loops));

   agx_foreach_block(ctx, block)
      blocks[block->index] = block;

   /* In structured control flow a loop spans the source-order interval from
    * its header to its last back edge. */
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (!succ->loop_header || succ->index > block->index)
            continue;

         unsigned i;
         for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
            ;
         if (i == nr_loops)
            loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
         loops[i].latch = MAX2(loops[i].latch, block->index);
      }
   }

   if (!nr_loops)
      goto out_loops;

   /* Fast-out if no loop has a single dedicated preheader. */
   bool has_valid_loop = false;
   for (unsigned l = 0; l < nr_loops; ++l) {
      agx_block *header = blocks[loops[l].header];
      if (!header)
         continue;
      agx_block *pre = NULL;
      unsigned outside = 0;
      agx_foreach_predecessor(header, p) {
         if ((*p)->index < loops[l].header) {
            pre = *p;
            outside++;
         }
      }
      if (outside == 1 && agx_num_successors(pre) == 1) {
         has_valid_loop = true;
         break;
      }
   }
   if (!has_valid_loop)
      goto out_loops;

   /* Innermost first: an operand hoisted out of an inner loop lands in the
    * outer loop's body and is considered again there. */
   qsort(loops, nr_loops, sizeof(*loops), cmp_loop_size);

   const unsigned alloc_sz = MAX2(ctx->alloc, 1u);
   agx_index stack_replace[1024];
   unsigned stack_def_block_idx[1024];
   BITSET_DECLARE(stack_pinned, 1024);
   BITSET_DECLARE(stack_cand_ssa, 1024);
   agx_index *replace = alloc_sz <= ARRAY_SIZE(stack_replace)
                           ? stack_replace
                           : calloc(alloc_sz, sizeof(*replace));
   unsigned *def_block_idx = alloc_sz <= ARRAY_SIZE(stack_def_block_idx)
                                ? stack_def_block_idx
                                : malloc(alloc_sz * sizeof(*def_block_idx));
   BITSET_WORD *pinned = alloc_sz <= 1024 ? stack_pinned : BITSET_CALLOC(alloc_sz);
   BITSET_WORD *cand_ssa =
      alloc_sz <= 1024 ? stack_cand_ssa : BITSET_CALLOC(alloc_sz);
   if (!replace || !def_block_idx || !pinned || !cand_ssa)
      goto out_alloc;
   if (replace == stack_replace)
      memset(stack_replace, 0, alloc_sz * sizeof(*replace));
   if (pinned == stack_pinned)
      memset(stack_pinned, 0, BITSET_BYTES(alloc_sz));
   if (cand_ssa == stack_cand_ssa)
      memset(stack_cand_ssa, 0, BITSET_BYTES(alloc_sz));

   for (unsigned i = 0; i < alloc_sz; ++i)
      def_block_idx[i] = UINT32_MAX;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               def_block_idx[I->dest[d].value] = block->index;
         }
         if (!plain_use(I)) {
            agx_foreach_ssa_src(I, s)
               BITSET_SET(pinned, I->src[s].value);
         } else if (m5_unpacked_scalar_lod(ctx, I)) {
            BITSET_SET(pinned, I->src[1].value);
         }
      }
   }

   bool has_loop_cand = false;
   agx_foreach_block(ctx, block) {
      bool in_loop = false;
      for (unsigned l = 0; l < nr_loops; ++l) {
         if (block->index >= loops[l].header && block->index <= loops[l].latch) {
            in_loop = true;
            break;
         }
      }
      agx_foreach_instr_in_block(block, I) {
         if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
             I->dest[0].memory || I->dest[0].value >= ctx->alloc ||
             BITSET_TEST(pinned, I->dest[0].value))
            continue;
         if (I->op == AGX_OPCODE_MOV_IMM ||
             (I->op == AGX_OPCODE_MOV && I->nr_srcs == 1 &&
              I->src[0].type == AGX_INDEX_UNIFORM && !I->src[0].memory &&
              !ctx->uniforms_written) ||
             (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 && I->nr_srcs == 1 &&
              I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
              !I->src[0].abs && !I->src[0].neg && !I->saturate)) {
            BITSET_SET(cand_ssa, I->dest[0].value);
            if (in_loop)
               has_loop_cand = true;
         }
      }
   }

   if (!has_loop_cand)
      goto out_alloc;

   struct licm_analysis an;
   if (!licm_analysis_init(&an, ctx, blocks, nr_blocks, file_regs, cand_ssa)) {
      licm_analysis_fini(&an);
      goto out_alloc;
   }

   struct util_dynarray groups, moves, rewrites, merged;
   util_dynarray_init(&groups, NULL);
   util_dynarray_init(&moves, NULL);
   util_dynarray_init(&rewrites, NULL);
   util_dynarray_init(&merged, NULL);
   unsigned shader_greedy_trials = 0;

   for (unsigned l = 0; l < nr_loops; ++l) {
      const struct licm_loop loop = loops[l];
      agx_block *header = blocks[loop.header];
      if (!header)
         continue;

      /* The one predecessor outside the loop, entering only the loop. */
      agx_block *pre = NULL;
      unsigned outside = 0;
      agx_foreach_predecessor(header, p) {
         if ((*p)->index < loop.header) {
            pre = *p;
            outside++;
         }
      }
      if (outside != 1 || agx_num_successors(pre) != 1)
         continue;

      unsigned pre_orig_demand = 0;
      unsigned outside_max_demand = 0;

      /* Run up to two passes per loop: pass 0 hoists MOV_IMM, MOV u*, and any
       * PACK_SAMPLER_LOD_AGX3 whose source is already outside the loop; pass 1
       * runs only when pass 0 hoisted something and an unhoisted
       * PACK_SAMPLER_LOD_AGX3 remained, catching packs whose uniform/immediate
       * source moved to the preheader in pass 0. */
      for (unsigned pass = 0; pass < 2; ++pass) {
         free_groups(&groups);
         util_dynarray_clear(&moves);
         util_dynarray_clear(&rewrites);
         util_dynarray_clear(&merged);
         unsigned width = 0;
         unsigned order = 0;
         bool saw_unhoisted_pack = false;

         for (unsigned b = loop.header; b <= loop.latch; ++b) {
            if (!blocks[b])
               continue;

            /* Avoid hoisting outer-loop immediates/uniforms across an enclosed
             * inner loop that does not execute `blocks[b]`: doing so keeps the
             * constant live across every inner-loop iteration while saving at
             * most one execution per outer iteration. */
            bool outside_inner_loop = false;
            for (unsigned k = 0; k < l; ++k) {
               if (loop.header < loops[k].header && loops[k].latch <= loop.latch &&
                   (b < loops[k].header || b > loops[k].latch)) {
                  outside_inner_loop = true;
                  break;
               }
            }

            agx_foreach_instr_in_block(blocks[b], I) {
               agx_foreach_ssa_dest(I, d) {
                  width = MAX2(width, util_next_power_of_two(
                                         agx_index_size_16(I->dest[d])));
               }

               if (outside_inner_loop)
                  continue;

               if (!hoistable(ctx, I, pinned, &loop, def_block_idx)) {
                  if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 &&
                      I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
                      !I->dest[0].memory &&
                      !BITSET_TEST(pinned, I->dest[0].value) &&
                      I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_NORMAL &&
                      !I->src[0].memory && !I->src[0].abs && !I->src[0].neg &&
                      !I->saturate)
                     saw_unhoisted_pack = true;
                  continue;
               }

               int same_idx = -1;
               unsigned nr_groups =
                  util_dynarray_num_elements(&groups, struct licm_group);
               for (unsigned gi = 0; gi < nr_groups; ++gi) {
                  struct licm_group *g =
                     util_dynarray_element(&groups, struct licm_group, gi);
                  if (licm_instrs_equal(g->items[0].I, I)) {
                     same_idx = (int)gi;
                     break;
                  }
               }

               if (same_idx < 0) {
                  /* A group always has an item, also when allocation fails. */
                  const unsigned cap = 4;
                  struct licm_group g = {
                     .first = order,
                     .count = 0,
                     .live_halves = agx_index_size_16(I->dest[0]),
                     .items = malloc(cap * sizeof(*g.items)),
                     .cap_items = cap,
                  };
                  if (!g.items)
                     continue;
                  order++;
                  same_idx = (int)nr_groups;
                  util_dynarray_append(&groups, g);
               }

               struct licm_group *g =
                  util_dynarray_element(&groups, struct licm_group, same_idx);
               if (g->nr_items == g->cap_items) {
                  unsigned next_cap = g->cap_items * 2;
                  struct licm_cand *next =
                     realloc(g->items, next_cap * sizeof(*next));
                  if (!next)
                     continue;
                  g->items = next;
                  g->cap_items = next_cap;
               }
               g->items[g->nr_items++] = (struct licm_cand){
                  .I = I,
                  .block = blocks[b],
               };
               g->count++;
            }
         }

         unsigned nr_groups =
            util_dynarray_num_elements(&groups, struct licm_group);
         if (!nr_groups)
            break;

         if (!an.liveness_valid)
            licm_analysis_refresh_full(&an);
         if (pass == 0)
            pre_orig_demand = an.block_demand[pre->index];
         outside_max_demand = licm_outside_max_demand(&an, &loop, pre);

         /* Fast path: batch-hoist every invariant group in the loop together. */
         bool pass_progress = false;
         agx_cursor cursor = agx_after_block_logical(pre);
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            struct licm_group *g =
               util_dynarray_element(&groups, struct licm_group, gi);
            hoist_group(&cursor, g, replace, &moves, &merged);
         }
         apply_rewrites_fast(&an, replace, &merged, &rewrites);

         struct licm_local_live ll = {0};
         bool used_local = false;
         if (licm_hoist_fits(&an, &loop, pre, &moves, replace, &merged, width,
                             max_demand, file_regs, outside_max_demand,
                             pre_orig_demand, &ll, &used_local)) {
            util_dynarray_clear(&an.bank_saves);
            util_dynarray_clear(&an.kill_saves);
            licm_local_live_fini(&ll);
            licm_analysis_commit_uses(&an, replace, &merged, &moves, pre);
            progress = true;
            pass_progress = true;
            for (unsigned gi = 0; gi < nr_groups; ++gi) {
               struct licm_group *g =
                  util_dynarray_element(&groups, struct licm_group, gi);
               def_block_idx[g->items[0].I->dest[0].value] = pre->index;
            }
            clear_replace(replace, &merged);
         } else {
            licm_bank_rollback(&an);
            if (used_local)
               licm_local_live_rollback(&an, &ll);
            licm_local_live_fini(&ll);
            revert(&moves, &rewrites);
            if (!used_local)
               an.liveness_valid = false;
            clear_replace(replace, &merged);

            /* Greedy fallback: when batch hoisting exceeds budget, try hoisting
             * the highest-frequency repeated (count >= 2) groups one by one
             * within the same budget. */
            if (shader_greedy_trials < 64) {
               qsort(groups.data, nr_groups, sizeof(struct licm_group),
                     cmp_group_priority);

               unsigned loop_trials = 0;
               for (unsigned gi = 0;
                    gi < nr_groups && loop_trials < 16 &&
                    shader_greedy_trials < 64;
                    ++gi) {
                  struct licm_group *g =
                     util_dynarray_element(&groups, struct licm_group, gi);
                  if (g->count < 2)
                     break;

                  if (!an.liveness_valid) {
                     licm_analysis_refresh_full(&an);
                     outside_max_demand =
                        licm_outside_max_demand(&an, &loop, pre);
                  }

                  loop_trials++;
                  shader_greedy_trials++;
                  util_dynarray_clear(&moves);
                  util_dynarray_clear(&rewrites);
                  util_dynarray_clear(&merged);

                  cursor = agx_after_block_logical(pre);
                  hoist_group(&cursor, g, replace, &moves, &merged);
                  apply_rewrites_fast(&an, replace, &merged, &rewrites);

                  struct licm_local_live gll = {0};
                  bool g_used_local = false;
                  if (licm_hoist_fits(&an, &loop, pre, &moves, replace, &merged,
                                      width, max_demand, file_regs,
                                      outside_max_demand, pre_orig_demand, &gll,
                                      &g_used_local)) {
                     util_dynarray_clear(&an.bank_saves);
                     util_dynarray_clear(&an.kill_saves);
                     licm_local_live_fini(&gll);
                     licm_analysis_commit_uses(&an, replace, &merged, &moves,
                                               pre);
                     if (!g_used_local)
                        outside_max_demand =
                           licm_outside_max_demand(&an, &loop, pre);
                     progress = true;
                     pass_progress = true;
                     def_block_idx[g->items[0].I->dest[0].value] = pre->index;
                  } else {
                     licm_bank_rollback(&an);
                     if (g_used_local)
                        licm_local_live_rollback(&an, &gll);
                     licm_local_live_fini(&gll);
                     revert(&moves, &rewrites);
                     if (!g_used_local)
                        an.liveness_valid = false;
                  }
                  clear_replace(replace, &merged);
               }
            }
         }

         if (!pass_progress || !saw_unhoisted_pack)
            break;
      }
   }

   /* Leave liveness describing the final program. */
   if (!an.liveness_valid)
      agx_compute_liveness(ctx);

   licm_reset_trial_marks(&an);
   licm_analysis_fini(&an);
   free_groups(&groups);
   util_dynarray_fini(&groups);
   util_dynarray_fini(&merged);
   util_dynarray_fini(&rewrites);
   util_dynarray_fini(&moves);

out_alloc:
   if (cand_ssa != stack_cand_ssa)
      free(cand_ssa);
   if (pinned != stack_pinned)
      free(pinned);
   if (def_block_idx != stack_def_block_idx)
      free(def_block_idx);
   if (replace != stack_replace)
      free(replace);
out_loops:
   if (loops != stack_loops)
      free(loops);
   if (blocks != stack_blocks)
      free(blocks);
   return progress;
}

static bool
is_dom_uniform_mov(const agx_instr *I, const BITSET_WORD *pinned)
{
   return I->op == AGX_OPCODE_MOV && I->nr_dests == 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
          I->nr_srcs == 1 && I->src[0].type == AGX_INDEX_UNIFORM &&
          !I->src[0].memory && !I->src[0].abs && !I->src[0].neg &&
          !BITSET_TEST(pinned, I->dest[0].value);
}

static uint32_t
dom_uniform_key(const agx_instr *I)
{
   return ((uint32_t)I->dest[0].size << 24) |
          ((uint32_t)I->src[0].size << 16) |
          (uint32_t)I->src[0].value;
}

static unsigned
dom_intersect(const unsigned *idom, const unsigned *rpo_pos, unsigned a,
              unsigned b)
{
   while (a != b) {
      while (rpo_pos[a] > rpo_pos[b])
         a = idom[a];
      while (rpo_pos[b] > rpo_pos[a])
         b = idom[b];
   }
   return a;
}

struct dom_cse_item {
   agx_instr *I;
   agx_block *block;
};

struct dom_cse_group {
   agx_instr *dom;
   agx_block *dom_block;
   unsigned live_halves;
   unsigned order;
   struct dom_cse_item *items;
   unsigned nr_items;
   unsigned cap_items;
};

static int
cmp_dom_cse_group(const void *a, const void *b)
{
   const struct dom_cse_group *x = a, *y = b;
   if (x->nr_items != y->nr_items)
      return x->nr_items > y->nr_items ? -1 : 1;
   if (x->live_halves != y->live_halves)
      return x->live_halves < y->live_halves ? -1 : 1;
   return x->order < y->order ? -1 : x->order > y->order ? 1 : 0;
}

struct dom_active_entry {
   uint32_t key;
   agx_instr *dom;
   agx_block *block;
   int group_idx;
};

struct dom_walk_frame {
   unsigned bidx;
   unsigned next_child;
   unsigned saved_active;
};

static bool
dom_crosses_loop(unsigned def_idx, unsigned use_idx,
                 const struct licm_loop *loops, unsigned nr_loops)
{
   for (unsigned l = 0; l < nr_loops; ++l) {
      if (def_idx < loops[l].header && use_idx > loops[l].latch)
         return true;
   }
   return false;
}

static void
dom_cse_collect(unsigned entry_idx, unsigned nr_blocks,
                agx_block *const *blocks, const unsigned *dom_first,
                const unsigned *dom_next, const struct licm_loop *loops,
                unsigned nr_loops, const BITSET_WORD *pinned,
                struct util_dynarray *active, struct util_dynarray *groups)
{
   struct dom_walk_frame stack_frames[128];
   struct dom_walk_frame *stack = nr_blocks <= ARRAY_SIZE(stack_frames)
                                     ? stack_frames
                                     : malloc(nr_blocks * sizeof(*stack));
   if (!stack)
      return;

   unsigned sp = 0;
   stack[sp++] = (struct dom_walk_frame){
      .bidx = entry_idx,
      .next_child = UINT32_MAX,
      .saved_active = UINT32_MAX,
   };

   while (sp > 0) {
      struct dom_walk_frame *f = &stack[sp - 1];
      if (f->saved_active == UINT32_MAX) {
         agx_block *B = blocks[f->bidx];
         f->saved_active =
            util_dynarray_num_elements(active, struct dom_active_entry);
         f->next_child = dom_first[f->bidx];

         agx_foreach_instr_in_block(B, I) {
            if (!is_dom_uniform_mov(I, pinned))
               continue;

            const uint32_t key = dom_uniform_key(I);
            int found = -1;
            for (int idx = (int)util_dynarray_num_elements(
                               active, struct dom_active_entry) -
                           1;
                 idx >= 0; --idx) {
               struct dom_active_entry *e =
                  util_dynarray_element(active, struct dom_active_entry, idx);
               if (e->key == key) {
                  found = idx;
                  break;
               }
            }

            if (found >= 0) {
               struct dom_active_entry *e =
                  util_dynarray_element(active, struct dom_active_entry, found);
               if (e->block == B)
                  continue;

               /* Don't stretch a uniform copy across an intervening loop that
                * does not contain B: it saves nothing inside the loop while
                * keeping an extra register live across every iteration and
                * potentially forcing extra register moves or control-flow
                * drains. Let I start a fresh active entry for B's subtree. */
               if (!dom_crosses_loop(e->block->index, B->index, loops,
                                     nr_loops)) {
                  if (e->group_idx < 0) {
                     struct dom_cse_group g = {
                        .dom = e->dom,
                        .dom_block = e->block,
                        .live_halves = agx_index_size_16(e->dom->dest[0]),
                        .order = util_dynarray_num_elements(
                           groups, struct dom_cse_group),
                     };
                     e->group_idx = (int)g.order;
                     util_dynarray_append(groups, g);
                  }
                  struct dom_cse_group *g = util_dynarray_element(
                     groups, struct dom_cse_group, e->group_idx);
                  if (g->nr_items == g->cap_items) {
                     unsigned next_cap = g->cap_items ? g->cap_items * 2 : 4;
                     struct dom_cse_item *next =
                        realloc(g->items, next_cap * sizeof(*next));
                     if (next) {
                        g->items = next;
                        g->cap_items = next_cap;
                     }
                  }
                  if (g->nr_items < g->cap_items) {
                     g->items[g->nr_items++] = (struct dom_cse_item){
                        .I = I,
                        .block = B,
                     };
                  }
                  continue;
               }
            }

            struct dom_active_entry entry = {
               .key = key,
               .dom = I,
               .block = B,
               .group_idx = -1,
            };
            util_dynarray_append(active, entry);
         }
      }

      if (f->next_child != UINT32_MAX) {
         unsigned child = f->next_child;
         f->next_child = dom_next[child];
         stack[sp++] = (struct dom_walk_frame){
            .bidx = child,
            .next_child = UINT32_MAX,
            .saved_active = UINT32_MAX,
         };
      } else {
         active->size = f->saved_active * sizeof(struct dom_active_entry);
         sp--;
      }
   }

   if (stack != stack_frames)
      free(stack);
}

static void
apply_dom_cse_group(const struct dom_cse_group *g, agx_index *replace,
                    struct util_dynarray *moves, struct util_dynarray *merged)
{
   for (unsigned i = 0; i < g->nr_items; ++i) {
      agx_instr *I = g->items[i].I;
      agx_block *blk = g->items[i].block;
      struct licm_move m = {
         .I = I,
         .block = blk,
         .prev = I->link.prev == &blk->instructions
                    ? NULL
                    : list_entry(I->link.prev, agx_instr, link),
         .hoisted = (i == 0),
      };
      util_dynarray_append(moves, m);
      agx_remove_instruction(I);
      replace[I->dest[0].value] = g->dom->dest[0];
      util_dynarray_append(merged, I->dest[0].value);
   }
}

static bool
dom_cse_bank_fits(const struct licm_analysis *an,
                  const struct dom_cse_group *groups, unsigned first_group,
                  unsigned count_groups)
{
   if (!an->has_bank_limits)
      return true;

   unsigned stack_vals[64];
   unsigned *vals =
      count_groups <= 64 ? stack_vals : malloc(count_groups * sizeof(*vals));
   if (!vals)
      return false;

   for (unsigned gi = 0; gi < count_groups; ++gi)
      vals[gi] = groups[first_group + gi].dom->dest[0].value;

   bool fits = ssa_bank_fits_cached(an, vals, count_groups, NULL, NULL);
   if (vals != stack_vals)
      free(vals);
   return fits;
}

static void
dom_cse_collect_dirty(struct licm_analysis *an,
                      const struct dom_cse_group *groups, unsigned first_group,
                      unsigned count_groups)
{
   const struct licm_use *uses = (const struct licm_use *)an->uses.data;

   for (unsigned gi = 0; gi < count_groups; ++gi) {
      const struct dom_cse_group *g = &groups[first_group + gi];
      agx_block *dom_blk = g->dom_block;
      licm_add_dirty_block(an, dom_blk->index);
      licm_add_affected(an, g->dom->dest[0].value);

      an->cur_bfs_stamp++;
      if (an->cur_bfs_stamp == 0) {
         memset(an->bfs_stamp, 0, an->nr_blocks * sizeof(*an->bfs_stamp));
         an->cur_bfs_stamp = 1;
      }
      const uint32_t stamp = an->cur_bfs_stamp;
      unsigned q_head = 0, q_tail = 0;

      for (unsigned i = 0; i < g->nr_items; ++i) {
         agx_block *iblk = g->items[i].block;
         licm_add_dirty_block(an, iblk->index);
         const unsigned m = g->items[i].I->dest[0].value;
         licm_add_affected(an, m);

         if (m >= an->alloc)
            continue;
         for (uint32_t ui = an->use_head[m]; ui != UINT32_MAX;
              ui = uses[ui].next) {
            if (!uses[ui].I || !uses[ui].block)
               continue;
            unsigned ub = uses[ui].block->index;
            if (ub < an->nr_blocks && an->bfs_stamp[ub] != stamp) {
               an->bfs_stamp[ub] = stamp;
               licm_add_dirty_block(an, ub);
               an->bfs_queue[q_tail++] = ub;
            }
         }
      }

      /* Walk predecessors backwards from every use of merged items, stopping
       * at g->dom_block (which defines g->dom->dest[0] and kills it). */
      while (q_head < q_tail) {
         unsigned u = an->bfs_queue[q_head++];
         if (u == dom_blk->index)
            continue;
         agx_block *B = an->blocks[u];
         if (!B)
            continue;
         agx_foreach_predecessor(B, pred) {
            unsigned p = (*pred)->index;
            if (p < an->nr_blocks && an->bfs_stamp[p] != stamp) {
               an->bfs_stamp[p] = stamp;
               licm_add_dirty_block(an, p);
               an->bfs_queue[q_tail++] = p;
            }
         }
      }
   }
}

static bool
dom_cse_fits(struct licm_analysis *an, const unsigned *block_width,
             unsigned max_width, const unsigned *orig_demand,
             const struct dom_cse_group *groups, unsigned first_group,
             unsigned count_groups, const agx_index *replace,
             const struct util_dynarray *merged, unsigned max_demand,
             unsigned file_regs, struct licm_local_live *ll,
             bool *out_used_local)
{
   licm_reset_trial_marks(an);
   licm_bank_apply_merges(an, replace, merged);
   dom_cse_collect_dirty(an, groups, first_group, count_groups);

   bool local_ok =
      an->liveness_valid && licm_local_live_apply(an, merged, ll);
   *out_used_local = local_ok;

   if (local_ok) {
      const unsigned nr_dirty =
         util_dynarray_num_elements(&an->dirty_blocks, unsigned);
      const unsigned *dirty = (const unsigned *)an->dirty_blocks.data;
      unsigned stack_demands[64];
      unsigned *trial_demands =
         nr_dirty <= ARRAY_SIZE(stack_demands)
            ? stack_demands
            : malloc(nr_dirty * sizeof(*trial_demands));
      if (!trial_demands)
         return false;

      unsigned outside_max = 0;
      for (unsigned b = 0; b < an->nr_blocks; ++b) {
         if (an->blocks[b] && an->block_slot[b] < 0)
            outside_max = MAX2(outside_max, an->block_demand[b]);
      }

      unsigned dirty_max = 0;
      bool fits = true;
      for (unsigned slot = 0; slot < nr_dirty; ++slot) {
         unsigned b = dirty[slot];
         unsigned d = block_demand_one(an, an->blocks[b]);
         trial_demands[slot] = d;
         dirty_max = MAX2(dirty_max, d);
         if (an->ctx->has_spill_pcopy_reserved && d > orig_demand[b] &&
             d + block_width[b] > file_regs) {
            fits = false;
            break;
         }
      }

      const unsigned total_demand = MAX2(outside_max, dirty_max);
      if (fits) {
         if (!an->ctx->has_spill_pcopy_reserved) {
            if (total_demand > max_demand ||
                total_demand + max_width > file_regs)
               fits = false;
         } else if (total_demand > max_demand) {
            fits = false;
         }
      }

      if (fits)
         fits = dom_cse_bank_fits(an, groups, first_group, count_groups);

      if (fits) {
         for (unsigned slot = 0; slot < nr_dirty; ++slot)
            an->block_demand[dirty[slot]] = trial_demands[slot];
      }

      if (trial_demands != stack_demands)
         free(trial_demands);
      return fits;
   }

   /* Fallback for non-local edges. */
   agx_compute_liveness(an->ctx);
   an->liveness_valid = false;
   unsigned *tmp_demand = calloc(MAX2(an->nr_blocks, 1u), sizeof(*tmp_demand));
   if (!tmp_demand)
      return false;

   const unsigned demand = agx_calc_register_demand_per_block(
      an->ctx, false, tmp_demand, an->nr_blocks);
   bool fits = true;
   if (!an->ctx->has_spill_pcopy_reserved) {
      if (demand > max_demand || demand + max_width > file_regs)
         fits = false;
   } else {
      if (demand > max_demand) {
         fits = false;
      } else {
         for (unsigned b = 0; b < an->nr_blocks; ++b) {
            if (!an->blocks[b])
               continue;
            if (tmp_demand[b] > orig_demand[b] &&
                tmp_demand[b] + block_width[b] > file_regs) {
               fits = false;
               break;
            }
         }
      }
   }

   if (fits)
      fits = dom_cse_bank_fits(an, groups, first_group, count_groups);

   if (fits) {
      memcpy(an->block_demand, tmp_demand,
             an->nr_blocks * sizeof(*an->block_demand));
      an->liveness_valid = true;
   }
   free(tmp_demand);
   return fits;
}

/*
 * Post-scheduling, RA-budgeted cross-block CSE for read-only uniform copies
 * (mov u*). Runs in agx_ra() right after agx_opt_licm() using the exact same
 * plain_use() pinning and agx_calc_register_demand() cap so register demand
 * stays within max_demand and every block whose demand grows leaves
 * register-file room for its widest value.
 */
bool
agx_opt_cse_uniform_dom(agx_context *ctx, unsigned max_demand,
                        unsigned file_regs)
{
   if (ctx->uniforms_written || !ctx->alloc)
      return false;

   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   if (nr_blocks <= 1)
      return false;

   /* Bail if any instruction writes a uniform destination, and skip quickly if
    * no uniform copy key appears in at least two distinct blocks. */
   struct {
      uint32_t key;
      const agx_block *block;
   } seen_keys[64];
   unsigned nr_seen_keys = 0;
   bool has_cross_block_dup = false;
   bool has_loop = false;
   unsigned max_width = 0;
   agx_foreach_block(ctx, block) {
      if (!has_loop) {
         agx_foreach_successor(block, succ) {
            if (succ->loop_header && succ->index <= block->index) {
               has_loop = true;
               break;
            }
         }
      }
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_dest(I, d) {
            if (I->dest[d].type == AGX_INDEX_UNIFORM)
               return false;
            if (I->dest[d].type == AGX_INDEX_NORMAL) {
               max_width = MAX2(max_width, util_next_power_of_two(
                                              agx_index_size_16(I->dest[d])));
            }
         }
         if (!has_cross_block_dup && I->op == AGX_OPCODE_MOV &&
             I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
             !I->dest[0].memory && I->nr_srcs == 1 &&
             I->src[0].type == AGX_INDEX_UNIFORM && !I->src[0].memory &&
             !I->src[0].abs && !I->src[0].neg) {
            const uint32_t key = dom_uniform_key(I);
            bool found = false;
            for (unsigned k = 0; k < nr_seen_keys; ++k) {
               if (seen_keys[k].key == key) {
                  if (seen_keys[k].block != block)
                     has_cross_block_dup = true;
                  found = true;
                  break;
               }
            }
            if (!found) {
               if (nr_seen_keys < ARRAY_SIZE(seen_keys)) {
                  seen_keys[nr_seen_keys].key = key;
                  seen_keys[nr_seen_keys].block = block;
                  nr_seen_keys++;
               } else {
                  has_cross_block_dup = true;
               }
            }
         }
      }
   }
   if (!has_cross_block_dup ||
       (!ctx->has_spill_pcopy_reserved && file_regs < max_width))
      return false;

   const unsigned alloc_sz = MAX2(ctx->alloc, 1u);
   agx_block *stack_blocks[128];
   struct licm_loop stack_loops[128];
   BITSET_DECLARE(stack_pinned, 1024);
   unsigned stack_rpo_order[128];
   unsigned stack_rpo_pos[128];
   unsigned stack_idom[128];
   unsigned stack_dom_first[128];
   unsigned stack_dom_next[128];
   unsigned stack_dfs_stack[128];
   uint8_t stack_dfs_state[128];

   agx_block **blocks = nr_blocks <= ARRAY_SIZE(stack_blocks)
                           ? stack_blocks
                           : calloc(nr_blocks, sizeof(*blocks));
   struct licm_loop *loops =
      !has_loop ? NULL
                : (nr_blocks <= ARRAY_SIZE(stack_loops)
                      ? stack_loops
                      : calloc(nr_blocks, sizeof(*loops)));
   BITSET_WORD *pinned = alloc_sz <= 1024 ? stack_pinned : BITSET_CALLOC(alloc_sz);
   unsigned *rpo_order = nr_blocks <= ARRAY_SIZE(stack_rpo_order)
                            ? stack_rpo_order
                            : malloc(nr_blocks * sizeof(*rpo_order));
   unsigned *rpo_pos = nr_blocks <= ARRAY_SIZE(stack_rpo_pos)
                          ? stack_rpo_pos
                          : malloc(nr_blocks * sizeof(*rpo_pos));
   unsigned *idom = nr_blocks <= ARRAY_SIZE(stack_idom)
                       ? stack_idom
                       : malloc(nr_blocks * sizeof(*idom));
   unsigned *dom_first = nr_blocks <= ARRAY_SIZE(stack_dom_first)
                            ? stack_dom_first
                            : malloc(nr_blocks * sizeof(*dom_first));
   unsigned *dom_next = nr_blocks <= ARRAY_SIZE(stack_dom_next)
                           ? stack_dom_next
                           : malloc(nr_blocks * sizeof(*dom_next));
   unsigned *dfs_stack = nr_blocks <= ARRAY_SIZE(stack_dfs_stack)
                            ? stack_dfs_stack
                            : malloc(nr_blocks * sizeof(*dfs_stack));
   uint8_t *dfs_state = nr_blocks <= ARRAY_SIZE(stack_dfs_state)
                           ? stack_dfs_state
                           : calloc(nr_blocks, sizeof(*dfs_state));

   bool progress = false;
   if (!blocks || (has_loop && !loops) ||
       !pinned || !rpo_order || !rpo_pos || !idom || !dom_first || !dom_next ||
       !dfs_stack || !dfs_state)
      goto out_alloc;

   if (blocks == stack_blocks)
      memset(stack_blocks, 0, nr_blocks * sizeof(*blocks));
   if (loops == stack_loops)
      memset(stack_loops, 0, nr_blocks * sizeof(*loops));
   if (pinned == stack_pinned)
      memset(stack_pinned, 0, BITSET_BYTES(alloc_sz));
   if (dfs_state == stack_dfs_state)
      memset(stack_dfs_state, 0, nr_blocks * sizeof(*dfs_state));

   unsigned nr_loops = 0;
   agx_foreach_block(ctx, block) {
      blocks[block->index] = block;
      if (has_loop) {
         agx_foreach_successor(block, succ) {
            if (!succ->loop_header || succ->index > block->index)
               continue;

            unsigned i;
            for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
               ;
            if (i == nr_loops)
               loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
            loops[i].latch = MAX2(loops[i].latch, block->index);
         }
      }
   }

   agx_foreach_instr_global(ctx, I) {
      if (!plain_use(I)) {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(pinned, I->src[s].value);
      } else if (m5_unpacked_scalar_lod(ctx, I)) {
         BITSET_SET(pinned, I->src[1].value);
      }
   }

   for (unsigned i = 0; i < nr_blocks; ++i) {
      rpo_pos[i] = UINT32_MAX;
      idom[i] = UINT32_MAX;
      dom_first[i] = UINT32_MAX;
      dom_next[i] = UINT32_MAX;
   }

   /* Iterative DFS for reverse postorder from entry block. */
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   unsigned entry_idx = entry->index;
   unsigned sp = 0, post_nr = 0;
   dfs_stack[sp++] = entry_idx;
   dfs_state[entry_idx] = 1;
   while (sp > 0) {
      unsigned u = dfs_stack[sp - 1];
      if (dfs_state[u] == 1) {
         dfs_state[u] = 2;
         agx_block *B = blocks[u];
         for (int si = 1; si >= 0; --si) {
            if (B->successors[si]) {
               unsigned v = B->successors[si]->index;
               if (!dfs_state[v]) {
                  dfs_state[v] = 1;
                  dfs_stack[sp++] = v;
               }
            }
         }
      } else {
         sp--;
         rpo_order[post_nr++] = u;
      }
   }
   for (unsigned i = 0; i < post_nr / 2; ++i) {
      unsigned tmp = rpo_order[i];
      rpo_order[i] = rpo_order[post_nr - 1 - i];
      rpo_order[post_nr - 1 - i] = tmp;
   }
   for (unsigned i = 0; i < post_nr; ++i)
      rpo_pos[rpo_order[i]] = i;

   if (post_nr <= 1)
      goto out_alloc;

   /* Cooper-Harvey-Kennedy immediate dominators. */
   idom[entry_idx] = entry_idx;
   bool changed = true;
   while (changed) {
      changed = false;
      for (unsigned i = 1; i < post_nr; ++i) {
         unsigned b = rpo_order[i];
         unsigned new_idom = UINT32_MAX;
         agx_foreach_predecessor(blocks[b], p) {
            unsigned pidx = (*p)->index;
            if (idom[pidx] == UINT32_MAX)
               continue;
            if (new_idom == UINT32_MAX)
               new_idom = pidx;
            else
               new_idom = dom_intersect(idom, rpo_pos, pidx, new_idom);
         }
         if (new_idom != UINT32_MAX && idom[b] != new_idom) {
            idom[b] = new_idom;
            changed = true;
         }
      }
   }

   /* Build dominator tree child lists (reverse RPO order preserves RPO order). */
   for (int i = (int)post_nr - 1; i >= 1; --i) {
      unsigned b = rpo_order[i];
      unsigned parent = idom[b];
      if (parent != UINT32_MAX && parent != b) {
         dom_next[b] = dom_first[parent];
         dom_first[parent] = b;
      }
   }

   struct util_dynarray active, groups, moves, rewrites, merged;
   util_dynarray_init(&active, NULL);
   util_dynarray_init(&groups, NULL);
   util_dynarray_init(&moves, NULL);
   util_dynarray_init(&rewrites, NULL);
   util_dynarray_init(&merged, NULL);

   dom_cse_collect(entry_idx, nr_blocks, blocks, dom_first, dom_next, loops,
                   nr_loops, pinned, &active, &groups);

   unsigned nr_groups =
      util_dynarray_num_elements(&groups, struct dom_cse_group);
   if (nr_groups > 0 &&
       (ctx->has_spill_pcopy_reserved || file_regs >= max_width)) {
      unsigned stack_block_width[128];
      unsigned stack_orig_demand[128];
      agx_index stack_replace[1024];
      BITSET_DECLARE(stack_cand_ssa, 1024);

      unsigned *block_width = nr_blocks <= ARRAY_SIZE(stack_block_width)
                                 ? stack_block_width
                                 : calloc(nr_blocks, sizeof(*block_width));
      unsigned *orig_demand = nr_blocks <= ARRAY_SIZE(stack_orig_demand)
                                 ? stack_orig_demand
                                 : calloc(nr_blocks, sizeof(*orig_demand));
      agx_index *replace = alloc_sz <= ARRAY_SIZE(stack_replace)
                              ? stack_replace
                              : calloc(alloc_sz, sizeof(*replace));
      BITSET_WORD *cand_ssa =
         alloc_sz <= 1024 ? stack_cand_ssa : BITSET_CALLOC(alloc_sz);

      bool alloc_ok = block_width && orig_demand && replace && cand_ssa;
      if (alloc_ok) {
         if (block_width == stack_block_width)
            memset(stack_block_width, 0, nr_blocks * sizeof(*block_width));
         if (orig_demand == stack_orig_demand)
            memset(stack_orig_demand, 0, nr_blocks * sizeof(*orig_demand));
         if (replace == stack_replace)
            memset(stack_replace, 0, alloc_sz * sizeof(*replace));
         if (cand_ssa == stack_cand_ssa)
            memset(stack_cand_ssa, 0, BITSET_BYTES(alloc_sz));

         agx_foreach_block(ctx, block) {
            agx_foreach_instr_in_block(block, I) {
               agx_foreach_ssa_dest(I, d) {
                  block_width[block->index] =
                     MAX2(block_width[block->index],
                          util_next_power_of_two(agx_index_size_16(I->dest[d])));
               }
            }
         }
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            struct dom_cse_group *g =
               util_dynarray_element(&groups, struct dom_cse_group, gi);
            if (g->dom->dest[0].value < ctx->alloc)
               BITSET_SET(cand_ssa, g->dom->dest[0].value);
            for (unsigned i = 0; i < g->nr_items; ++i) {
               unsigned mv = g->items[i].I->dest[0].value;
               if (mv < ctx->alloc)
                  BITSET_SET(cand_ssa, mv);
            }
         }
      }

      struct licm_analysis an;
      bool an_ok =
         alloc_ok && licm_analysis_init(&an, ctx, blocks, nr_blocks, file_regs,
                                        cand_ssa);
      if (an_ok) {
         licm_analysis_refresh_full(&an);
         memcpy(orig_demand, an.block_demand,
                nr_blocks * sizeof(*orig_demand));

         /* Fast path: try merging all dominator groups together. */
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            struct dom_cse_group *g =
               util_dynarray_element(&groups, struct dom_cse_group, gi);
            apply_dom_cse_group(g, replace, &moves, &merged);
         }
         apply_rewrites_fast(&an, replace, &merged, &rewrites);

         struct licm_local_live ll = {0};
         bool used_local = false;
         if (dom_cse_fits(&an, block_width, max_width, orig_demand,
                          (const struct dom_cse_group *)groups.data, 0,
                          nr_groups, replace, &merged, max_demand, file_regs,
                          &ll, &used_local)) {
            util_dynarray_clear(&an.bank_saves);
            util_dynarray_clear(&an.kill_saves);
            licm_local_live_fini(&ll);
            licm_analysis_commit_uses(&an, replace, &merged, NULL, NULL);
            progress = true;
            util_dynarray_foreach(&merged, unsigned, v)
               replace[*v] = agx_null();
         } else {
            licm_bank_rollback(&an);
            if (used_local)
               licm_local_live_rollback(&an, &ll);
            licm_local_live_fini(&ll);
            revert(&moves, &rewrites);
            if (!used_local)
               an.liveness_valid = false;
            util_dynarray_foreach(&merged, unsigned, v)
               replace[*v] = agx_null();

            /* Bounded greedy fallback by descending saved copies, ascending width. */
            qsort(groups.data, nr_groups, sizeof(struct dom_cse_group),
                  cmp_dom_cse_group);

            const unsigned max_trials = MIN2(nr_groups, 16u);
            for (unsigned gi = 0; gi < max_trials; ++gi) {
               if (!an.liveness_valid)
                  licm_analysis_refresh_full(&an);

               struct dom_cse_group *g =
                  util_dynarray_element(&groups, struct dom_cse_group, gi);
               util_dynarray_clear(&moves);
               util_dynarray_clear(&rewrites);
               util_dynarray_clear(&merged);

               apply_dom_cse_group(g, replace, &moves, &merged);
               apply_rewrites_fast(&an, replace, &merged, &rewrites);

               struct licm_local_live gll = {0};
               bool g_used_local = false;
               if (dom_cse_fits(&an, block_width, max_width, orig_demand,
                                (const struct dom_cse_group *)groups.data, gi,
                                1, replace, &merged, max_demand, file_regs,
                                &gll, &g_used_local)) {
                  util_dynarray_clear(&an.bank_saves);
                  util_dynarray_clear(&an.kill_saves);
                  licm_local_live_fini(&gll);
                  licm_analysis_commit_uses(&an, replace, &merged, NULL, NULL);
                  progress = true;
               } else {
                  licm_bank_rollback(&an);
                  if (g_used_local)
                     licm_local_live_rollback(&an, &gll);
                  licm_local_live_fini(&gll);
                  revert(&moves, &rewrites);
                  if (!g_used_local)
                     an.liveness_valid = false;
               }
               util_dynarray_foreach(&merged, unsigned, v)
                  replace[*v] = agx_null();
            }
         }

         /* Leave liveness describing the final program. */
         if (!an.liveness_valid)
            agx_compute_liveness(ctx);

         licm_reset_trial_marks(&an);
         licm_analysis_fini(&an);
      } else {
         if (alloc_ok)
            licm_analysis_fini(&an);
         agx_compute_liveness(ctx);
      }
      if (cand_ssa != stack_cand_ssa)
         free(cand_ssa);
      if (replace != stack_replace)
         free(replace);
      if (orig_demand != stack_orig_demand)
         free(orig_demand);
      if (block_width != stack_block_width)
         free(block_width);
   }

   util_dynarray_foreach(&groups, struct dom_cse_group, g)
      free(g->items);
   util_dynarray_fini(&merged);
   util_dynarray_fini(&rewrites);
   util_dynarray_fini(&moves);
   util_dynarray_fini(&groups);
   util_dynarray_fini(&active);

out_alloc:
   if (dfs_state != stack_dfs_state)
      free(dfs_state);
   if (dfs_stack != stack_dfs_stack)
      free(dfs_stack);
   if (dom_next != stack_dom_next)
      free(dom_next);
   if (dom_first != stack_dom_first)
      free(dom_first);
   if (idom != stack_idom)
      free(idom);
   if (rpo_pos != stack_rpo_pos)
      free(rpo_pos);
   if (rpo_order != stack_rpo_order)
      free(rpo_order);
   if (pinned != stack_pinned)
      free(pinned);
   if (loops != stack_loops)
      free(loops);
   if (blocks != stack_blocks)
      free(blocks);
   return progress;
}

/*
 * Sink single-block-used MOV_IMM instructions closer to their sole consumer
 * block whenever doing so reduces cross-block live range without increasing
 * inner-loop execution frequency:
 *   1. use_depth <= def_depth (never executes more often), OR
 *   2. the immediate is currently live-in across a strictly deeper inner loop
 *      (depth > use_depth), such as outer-loop or cold-branch immediates
 *      defined in block0 and kept live across a hot inner loop.
 */
static bool
is_thread_constant_compute_sr(enum agx_sr sr)
{
   switch (sr) {
   case AGX_SR_THREAD_POSITION_IN_GRID_X:
   case AGX_SR_THREAD_POSITION_IN_GRID_Y:
   case AGX_SR_THREAD_POSITION_IN_GRID_Z:
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_X:
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_Y:
   case AGX_SR_THREADGROUP_POSITION_IN_GRID_Z:
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_X:
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_Y:
   case AGX_SR_THREAD_POSITION_IN_THREADGROUP_Z:
   case AGX_SR_THREAD_INDEX_IN_THREADGROUP:
   case AGX_SR_THREAD_INDEX_IN_SUBGROUP:
   case AGX_SR_SUBGROUP_INDEX_IN_THREADGROUP:
   case AGX_SR_THREADS_PER_THREADGROUP_X:
   case AGX_SR_THREADS_PER_THREADGROUP_Y:
   case AGX_SR_THREADS_PER_THREADGROUP_Z:
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_X:
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_Y:
   case AGX_SR_DISPATCH_THREADS_PER_THREADGROUP_Z:
      return true;
   default:
      return false;
   }
}

static bool
is_remat_const_operand(agx_index src, bool uniforms_written)
{
   return src.type == AGX_INDEX_IMMEDIATE ||
          (!uniforms_written && src.type == AGX_INDEX_UNIFORM);
}

static agx_instr *
remat_sr_def_for_instr(const agx_instr *I, agx_instr *const *sr_defs,
                       unsigned orig_alloc, bool uniforms_written,
                       int *sr_src_idx_out)
{
   if (sr_src_idx_out)
      *sr_src_idx_out = -1;
   if (!I || I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory ||
       (I->dest[0].size != AGX_SIZE_16 && I->dest[0].size != AGX_SIZE_32))
      return NULL;

   if (I->op == AGX_OPCODE_GET_SR && is_thread_constant_compute_sr(I->sr))
      return (agx_instr *)I;

   if (I->op == AGX_OPCODE_MOV && I->nr_srcs == 1 && !I->saturate &&
       I->src[0].type == AGX_INDEX_NORMAL && I->src[0].value < orig_alloc &&
       sr_defs[I->src[0].value] &&
       I->src[0].size == sr_defs[I->src[0].value]->dest[0].size) {
      if (sr_src_idx_out)
         *sr_src_idx_out = 0;
      return sr_defs[I->src[0].value];
   }

   if (I->op == AGX_OPCODE_IADD && I->nr_srcs == 2 && !I->saturate) {
      for (unsigned s = 0; s < 2; ++s) {
         if (I->src[s].type == AGX_INDEX_NORMAL &&
             I->src[s].value < orig_alloc && sr_defs[I->src[s].value] &&
             I->src[s].size == sr_defs[I->src[s].value]->dest[0].size &&
             is_remat_const_operand(I->src[1 - s], uniforms_written)) {
            if (sr_src_idx_out)
               *sr_src_idx_out = (int)s;
            return sr_defs[I->src[s].value];
         }
      }
   }

   return NULL;
}

static agx_index
emit_remat_clone(agx_context *ctx, agx_builder *b, const agx_instr *def,
                 const agx_instr *sr_def, int sr_src_idx)
{
   agx_index tmp = agx_temp(ctx, def->dest[0].size);
   if (def->op == AGX_OPCODE_MOV_IMM) {
      agx_mov_imm_to(b, tmp, def->imm);
      return tmp;
   }
   if (def->op == AGX_OPCODE_GET_SR) {
      agx_get_sr_to(b, tmp, def->sr);
      return tmp;
   }

   assert(sr_def && sr_src_idx >= 0);
   agx_index sr_tmp = agx_temp(ctx, sr_def->dest[0].size);
   agx_get_sr_to(b, sr_tmp, sr_def->sr);

   if (def->op == AGX_OPCODE_MOV) {
      agx_mov_to(b, tmp, agx_replace_index(def->src[0], sr_tmp));
      return tmp;
   }

   assert(def->op == AGX_OPCODE_IADD);
   agx_index s0 = sr_src_idx == 0 ? agx_replace_index(def->src[0], sr_tmp)
                                  : def->src[0];
   agx_index s1 = sr_src_idx == 1 ? agx_replace_index(def->src[1], sr_tmp)
                                  : def->src[1];
   agx_iadd_to(b, tmp, s0, s1, def->shift);
   return tmp;
}

static bool
instr_changes_exec_mask(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_STOP:
      return true;
   default:
      return false;
   }
}

static bool
instr_is_remat_if_branch(const agx_instr *I)
{
   return I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP;
}


static bool
dag_is_pure_remat_op(const agx_instr *I, bool uniforms_written)
{
   if (!I || I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || agx_channels(I->dest[0]) != 1)
      return false;

   if (I->op == AGX_OPCODE_MOV_IMM)
      return true;
   if (I->op == AGX_OPCODE_GET_SR)
      return is_thread_constant_compute_sr(I->sr);

   switch (I->op) {
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_FCMP:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_CONVERT:
      break;
   default:
      return false;
   }

   if (I->saturate || I->agx3_tex_coord_stage ||
       I->agx3_tex_coord_component || I->agx3_tex_coord_start)
      return false;

   agx_foreach_src(I, s) {
      enum agx_index_type t = I->src[s].type;
      if (t == AGX_INDEX_NORMAL || t == AGX_INDEX_IMMEDIATE ||
          t == AGX_INDEX_NULL)
         continue;
      if (t == AGX_INDEX_UNIFORM && !uniforms_written)
         continue;
      return false;
   }
   return true;
}

static bool
dag_collect_slice(unsigned v, unsigned orig_alloc, unsigned loop_header,
                  agx_instr *const *def_instr, agx_block *const *def_block,
                  const unsigned *loop_depth, bool uniforms_written,
                  uint8_t *visit, unsigned *order, unsigned *order_cnt,
                  unsigned max_nodes)
{
   if (v >= orig_alloc)
      return false;
   if (visit[v] == 2)
      return true;
   if (visit[v] == 1)
      return false;

   agx_instr *I = def_instr[v];
   agx_block *B = def_block[v];
   if (!I || !B || B->index >= loop_header || loop_depth[B->index] != 0)
      return false;
   if (!dag_is_pure_remat_op(I, uniforms_written))
      return false;

   visit[v] = 1;
   agx_foreach_ssa_src(I, s) {
      if (!dag_collect_slice(I->src[s].value, orig_alloc, loop_header,
                             def_instr, def_block, loop_depth, uniforms_written,
                             visit, order, order_cnt, max_nodes))
         return false;
   }
   visit[v] = 2;
   if (*order_cnt >= max_nodes)
      return false;
   order[(*order_cnt)++] = v;
   return true;
}

/*
 * Sink pure thread-constant coordinate / index DAGs (rooted in GET_SR,
 * MOV_IMM, and read-only uniforms) that are live across a high-pressure
 * M5 compute loop, unused inside the loop body, and only consumed in
 * post-loop blocks dominated by a single post-loop exit/merge block.
 */
static bool
agx_opt_sink_loop_dead_dags(agx_context *ctx, agx_block **blocks,
                            unsigned nr_blocks, const struct licm_loop *loops,
                            unsigned nr_loops, const unsigned *loop_depth,
                            bool uniforms_written)
{
   if (ctx->is_preamble || ctx->stage != MESA_SHADER_COMPUTE || !ctx->key ||
       ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->key->dev.emit_agx3d || !nr_loops ||
       uniforms_written || !ctx->alloc)
      return false;

   const unsigned orig_alloc = ctx->alloc;
   agx_instr **all_def = calloc(orig_alloc, sizeof(*all_def));
   agx_block **all_def_blk = calloc(orig_alloc, sizeof(*all_def_blk));
   uint8_t *sz16 = calloc(orig_alloc, sizeof(*sz16));
   if (!all_def || !all_def_blk || !sz16) {
      free(all_def); free(all_def_blk); free(sz16);
      return false;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            unsigned v = I->dest[d].value;
            if (v < orig_alloc) {
               all_def[v] = I;
               all_def_blk[v] = block;
               sz16[v] = agx_index_size_16(I->dest[d]);
            }
         }
      }
   }

   agx_compute_liveness(ctx);

   bool progress = false;
   bool *in_loop_used = calloc(orig_alloc, sizeof(*in_loop_used));
   uint8_t *visit = calloc(orig_alloc, sizeof(*visit));
   bool *reach_from_loop = calloc(nr_blocks, sizeof(*reach_from_loop));
   bool *reach_no_E = calloc(nr_blocks, sizeof(*reach_no_E));
   unsigned *bfs = malloc(nr_blocks * sizeof(*bfs));
   agx_index *clone_map = malloc(orig_alloc * sizeof(*clone_map));

   if (!in_loop_used || !visit || !reach_from_loop || !reach_no_E ||
       !bfs || !clone_map)
      goto out;

   for (unsigned l = 0; l < nr_loops; ++l) {
      const unsigned hdr = loops[l].header;
      const unsigned latch = loops[l].latch;
      agx_block *H = blocks[hdr];
      if (!H || loop_depth[hdr] != 1)
         continue;

      memset(in_loop_used, 0, orig_alloc * sizeof(*in_loop_used));
      for (unsigned b = hdr; b <= latch && b < nr_blocks; ++b) {
         if (!blocks[b]) continue;
         agx_foreach_instr_in_block(blocks[b], I) {
            agx_foreach_ssa_src(I, s) {
               if (I->src[s].value < orig_alloc)
                  in_loop_used[I->src[s].value] = true;
            }
         }
      }

      unsigned used_live_halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&H->live_in, v) {
         if (v < orig_alloc && in_loop_used[v])
            used_live_halves += sz16[v] ? sz16[v] : 2;
      }
      if (used_live_halves < 64)
         continue;

      memset(reach_from_loop, 0, nr_blocks * sizeof(*reach_from_loop));
      unsigned qh = 0, qt = 0;
      for (unsigned b = hdr; b <= latch && b < nr_blocks; ++b) {
         if (!blocks[b]) continue;
         agx_foreach_successor(blocks[b], succ) {
            if (succ->index > latch && succ->index < nr_blocks &&
                !reach_from_loop[succ->index]) {
               reach_from_loop[succ->index] = true;
               bfs[qt++] = succ->index;
            }
         }
      }
      while (qh < qt) {
         unsigned bi = bfs[qh++];
         agx_foreach_successor(blocks[bi], succ) {
            if (succ->index < nr_blocks && !reach_from_loop[succ->index]) {
               reach_from_loop[succ->index] = true;
               bfs[qt++] = succ->index;
            }
         }
      }

      unsigned E_idx = nr_blocks;
      for (unsigned b = latch + 1; b < nr_blocks; ++b) {
         if (!reach_from_loop[b] || !blocks[b] || loop_depth[b] != 0)
            continue;
         bool has_cand_use = false;
         agx_foreach_instr_in_block(blocks[b], I) {
            if (I->op == AGX_OPCODE_PHI) continue;
            agx_foreach_ssa_src(I, s) {
               unsigned sv = I->src[s].value;
               if (sv < orig_alloc && !in_loop_used[sv] &&
                   u_sparse_bitset_test(&H->live_in, sv)) {
                  has_cand_use = true;
                  break;
               }
            }
            if (has_cand_use) break;
         }
         if (has_cand_use) {
            E_idx = b;
            break;
         }
      }
      if (E_idx >= nr_blocks)
         continue;

      memset(reach_no_E, 0, nr_blocks * sizeof(*reach_no_E));
      qh = qt = 0;
      if (blocks[0] && E_idx != 0) {
         reach_no_E[0] = true;
         bfs[qt++] = 0;
      }
      while (qh < qt) {
         unsigned bi = bfs[qh++];
         agx_foreach_successor(blocks[bi], succ) {
            if (succ->index < nr_blocks && succ->index != E_idx &&
                !reach_no_E[succ->index]) {
               reach_no_E[succ->index] = true;
               bfs[qt++] = succ->index;
            }
         }
      }

      unsigned cands[32];
      unsigned nr_cands = 0;
      unsigned total_order[64];
      unsigned total_order_cnt = 0;
      memset(visit, 0, orig_alloc * sizeof(*visit));

      U_SPARSE_BITSET_FOREACH_SET(&H->live_in, v) {
         if (v >= orig_alloc || in_loop_used[v] || nr_cands >= 32)
            continue;

         bool ok = true;
         bool has_dom_use = false;
         for (unsigned b = latch + 1; b < nr_blocks && ok; ++b) {
            if (!blocks[b]) continue;
            agx_foreach_instr_in_block(blocks[b], I) {
               agx_foreach_ssa_src(I, s) {
                  if (I->src[s].value != v) continue;
                  if (b == E_idx && I->op == AGX_OPCODE_PHI) {
                     ok = false;
                     break;
                  }
                  if (reach_no_E[b]) {
                     ok = false;
                     break;
                  }
                  has_dom_use = true;
               }
               if (!ok) break;
            }
         }
         if (!ok || !has_dom_use)
            continue;

         uint8_t *tmp_visit = malloc(orig_alloc);
         if (!tmp_visit)
            continue;
         memcpy(tmp_visit, visit, orig_alloc);
         unsigned tmp_cnt = total_order_cnt;
         if (dag_collect_slice(v, orig_alloc, hdr, all_def, all_def_blk,
                               loop_depth, uniforms_written, tmp_visit,
                               total_order, &tmp_cnt, 64)) {
            memcpy(visit, tmp_visit, orig_alloc);
            total_order_cnt = tmp_cnt;
            cands[nr_cands++] = v;
         }
         free(tmp_visit);
      }

      unsigned freed_halves = 0;
      for (unsigned ci = 0; ci < nr_cands; ++ci)
         freed_halves += sz16[cands[ci]] ? sz16[cands[ci]] : 2;
      if (!nr_cands || freed_halves < 4)
         continue;

      agx_block *E = blocks[E_idx];
      agx_instr *insert_before = NULL;
      agx_foreach_instr_in_block(E, I) {
         if (I->op == AGX_OPCODE_PHI || I->op == AGX_OPCODE_POP_EXEC ||
             I->op == AGX_OPCODE_ELSE_ICMP || I->op == AGX_OPCODE_ELSE_FCMP ||
             I->op == AGX_OPCODE_JMP_EXEC_NONE ||
             I->op == AGX_OPCODE_JMP_EXEC_ANY)
            continue;
         if (instr_after_logical_end(I))
            break;
         insert_before = I;
         break;
      }
      agx_builder b = agx_init_builder(
         ctx, insert_before ? agx_before_instr(insert_before)
                            : agx_after_block_logical(E));

      for (unsigned i = 0; i < orig_alloc; ++i)
         clone_map[i] = agx_null();

      for (unsigned k = 0; k < total_order_cnt; ++k) {
         unsigned ov = total_order[k];
         const agx_instr *orig = all_def[ov];
         agx_index dst = agx_temp(ctx, orig->dest[0].size);
         agx_instr *C = agx_alloc_instr(&b, orig->op, 1, orig->nr_srcs);
         agx_index *cdest = C->dest;
         agx_index *csrc = C->src;
         memcpy(C, orig, sizeof(*C));
         C->dest = cdest;
         C->src = csrc;
         C->nr_dests = 1;
         memcpy(csrc, orig->src, sizeof(*csrc) * orig->nr_srcs);
         cdest[0] = dst;
         agx_foreach_ssa_src(C, s) {
            unsigned sv = C->src[s].value;
            if (sv < orig_alloc && !agx_is_null(clone_map[sv])) {
               C->src[s].value = clone_map[sv].value;
               C->src[s].kill = false;
            }
         }
         agx_builder_insert(&b.cursor, C);
         clone_map[ov] = dst;
      }

      for (unsigned bi = E_idx; bi < nr_blocks; ++bi) {
         if (!blocks[bi] || reach_no_E[bi])
            continue;
         agx_foreach_instr_in_block(blocks[bi], I) {
            if (bi == E_idx && I->op == AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_src(I, s) {
               unsigned sv = I->src[s].value;
               if (sv >= orig_alloc) continue;
               for (unsigned ci = 0; ci < nr_cands; ++ci) {
                  if (cands[ci] == sv) {
                     I->src[s].value = clone_map[sv].value;
                     I->src[s].kill = false;
                     break;
                  }
               }
            }
         }
      }

      progress = true;
   }

out:
   free(clone_map);
   free(bfs);
   free(reach_no_E);
   free(reach_from_loop);
   free(visit);
   free(in_loop_used);
   free(sz16);
   free(all_def_blk);
   free(all_def);
   return progress;
}

bool
agx_opt_sink_immediates(agx_context *ctx)
{
   if (!ctx->alloc)
      return false;

   const bool allow_sr_remat =
      !ctx->is_preamble && ctx->stage == MESA_SHADER_COMPUTE && ctx->key;
   unsigned nr_blocks = 0;
   bool has_loop = false;
   bool has_mov_imm = false;
   bool has_sr_def = false;
   bool uniforms_written = false;
   agx_foreach_block(ctx, block) {
      nr_blocks = MAX2(nr_blocks, block->index + 1);
      if (!has_loop) {
         agx_foreach_successor(block, succ) {
            if (succ->loop_header && succ->index <= block->index) {
               has_loop = true;
               break;
            }
         }
      }
      agx_foreach_instr_in_block(block, I) {
         if (allow_sr_remat && !uniforms_written) {
            if (I->op == AGX_OPCODE_UNIFORM_STORE) {
               uniforms_written = true;
            } else {
               agx_foreach_dest(I, d) {
                  if (I->dest[d].type == AGX_INDEX_UNIFORM) {
                     uniforms_written = true;
                     break;
                  }
               }
            }
         }
         if (!has_mov_imm && I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32)) {
            has_mov_imm = true;
         } else if (allow_sr_remat && !has_sr_def &&
                    I->op == AGX_OPCODE_GET_SR && I->nr_dests == 1 &&
                    I->dest[0].type == AGX_INDEX_NORMAL &&
                    !I->dest[0].memory &&
                    (I->dest[0].size == AGX_SIZE_16 ||
                     I->dest[0].size == AGX_SIZE_32) &&
                    is_thread_constant_compute_sr(I->sr)) {
            has_sr_def = true;
         }
      }
   }
   if (nr_blocks <= 1 || (!has_mov_imm && !has_sr_def))
      return false;

   agx_block *stack_blocks[128];
   struct licm_loop stack_loops[128];
   unsigned stack_loop_depth[128];
   agx_block **blocks = NULL;
   struct licm_loop *loops = NULL;
   unsigned *loop_depth = NULL;
   unsigned nr_loops = 0;

   if (has_loop) {
      blocks = nr_blocks <= ARRAY_SIZE(stack_blocks)
                  ? stack_blocks
                  : calloc(nr_blocks, sizeof(*blocks));
      loops = nr_blocks <= ARRAY_SIZE(stack_loops)
                 ? stack_loops
                 : calloc(nr_blocks, sizeof(*loops));
      loop_depth = nr_blocks <= ARRAY_SIZE(stack_loop_depth)
                      ? stack_loop_depth
                      : calloc(nr_blocks, sizeof(*loop_depth));
      if (!blocks || !loops || !loop_depth) {
         if (loop_depth != stack_loop_depth)
            free(loop_depth);
         if (loops != stack_loops)
            free(loops);
         if (blocks != stack_blocks)
            free(blocks);
         return false;
      }
      if (blocks == stack_blocks)
         memset(stack_blocks, 0, nr_blocks * sizeof(*blocks));
      if (loops == stack_loops)
         memset(stack_loops, 0, nr_blocks * sizeof(*loops));
      if (loop_depth == stack_loop_depth)
         memset(stack_loop_depth, 0, nr_blocks * sizeof(*loop_depth));

      agx_foreach_block(ctx, block)
         blocks[block->index] = block;

      agx_foreach_block(ctx, block) {
         agx_foreach_successor(block, succ) {
            if (!succ->loop_header || succ->index > block->index)
               continue;

            unsigned i;
            for (i = 0; i < nr_loops && loops[i].header != succ->index; ++i)
               ;
            if (i == nr_loops)
               loops[nr_loops++] = (struct licm_loop){succ->index, block->index};
            loops[i].latch = MAX2(loops[i].latch, block->index);
         }
      }

      for (unsigned l = 0; l < nr_loops; ++l) {
         for (unsigned b = loops[l].header; b <= loops[l].latch; ++b) {
            if (blocks[b])
               loop_depth[b]++;
         }
      }
   }

   const unsigned orig_alloc = ctx->alloc;
   agx_instr *stack_def_instr[1024];
   agx_instr *stack_sr_defs[1024];
   agx_instr *stack_remat_sr_def[1024];
   int8_t stack_remat_sr_idx[1024];
   agx_block *stack_def_block[1024];
   agx_block *stack_use_block[1024];
   agx_instr *stack_first_use[1024];
   uint8_t stack_ssa_size16[1024];

   agx_instr **def_instr = orig_alloc <= ARRAY_SIZE(stack_def_instr)
                              ? stack_def_instr
                              : calloc(orig_alloc, sizeof(*def_instr));
   agx_instr **sr_defs =
      !has_sr_def ? NULL
                  : (orig_alloc <= ARRAY_SIZE(stack_sr_defs)
                        ? stack_sr_defs
                        : calloc(orig_alloc, sizeof(*sr_defs)));
   agx_instr **remat_sr_def =
      !has_sr_def ? NULL
                  : (orig_alloc <= ARRAY_SIZE(stack_remat_sr_def)
                        ? stack_remat_sr_def
                        : calloc(orig_alloc, sizeof(*remat_sr_def)));
   int8_t *remat_sr_idx =
      !has_sr_def ? NULL
                  : (orig_alloc <= ARRAY_SIZE(stack_remat_sr_idx)
                        ? stack_remat_sr_idx
                        : calloc(orig_alloc, sizeof(*remat_sr_idx)));
   agx_block **def_block = orig_alloc <= ARRAY_SIZE(stack_def_block)
                              ? stack_def_block
                              : calloc(orig_alloc, sizeof(*def_block));
   agx_block **use_block = orig_alloc <= ARRAY_SIZE(stack_use_block)
                              ? stack_use_block
                              : calloc(orig_alloc, sizeof(*use_block));
   agx_instr **first_use = orig_alloc <= ARRAY_SIZE(stack_first_use)
                              ? stack_first_use
                              : calloc(orig_alloc, sizeof(*first_use));
   uint8_t *ssa_size16 = orig_alloc <= ARRAY_SIZE(stack_ssa_size16)
                            ? stack_ssa_size16
                            : calloc(orig_alloc, sizeof(*ssa_size16));
   bool progress = false;
   if (!def_instr || !def_block || !use_block || !first_use || !ssa_size16 ||
       (has_sr_def && (!sr_defs || !remat_sr_def || !remat_sr_idx)))
      goto out_sink;

   if (def_instr == stack_def_instr)
      memset(stack_def_instr, 0, orig_alloc * sizeof(*def_instr));
   if (sr_defs == stack_sr_defs)
      memset(stack_sr_defs, 0, orig_alloc * sizeof(*sr_defs));
   if (remat_sr_def == stack_remat_sr_def)
      memset(stack_remat_sr_def, 0, orig_alloc * sizeof(*remat_sr_def));
   if (remat_sr_idx == stack_remat_sr_idx)
      memset(stack_remat_sr_idx, 0, orig_alloc * sizeof(*remat_sr_idx));
   if (def_block == stack_def_block)
      memset(stack_def_block, 0, orig_alloc * sizeof(*def_block));
   if (use_block == stack_use_block)
      memset(stack_use_block, 0, orig_alloc * sizeof(*use_block));
   if (first_use == stack_first_use)
      memset(stack_first_use, 0, orig_alloc * sizeof(*first_use));
   if (ssa_size16 == stack_ssa_size16)
      memset(stack_ssa_size16, 0, orig_alloc * sizeof(*ssa_size16));

   agx_block *const MULTI_USE = (agx_block *)(uintptr_t)1;

   agx_foreach_block(ctx, block) {
      bool past_cf = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            past_cf = true;

         agx_foreach_ssa_dest(I, d) {
            unsigned v = I->dest[d].value;
            if (v < orig_alloc)
               ssa_size16[v] = agx_index_size_16(I->dest[d]);
         }

         if (has_sr_def && I->op == AGX_OPCODE_GET_SR && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32) &&
             is_thread_constant_compute_sr(I->sr)) {
            unsigned v = I->dest[0].value;
            if (v < orig_alloc)
               sr_defs[v] = I;
         }

         if (I->op == AGX_OPCODE_MOV_IMM && I->nr_dests == 1 &&
             I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
             (I->dest[0].size == AGX_SIZE_16 ||
              I->dest[0].size == AGX_SIZE_32)) {
            unsigned v = I->dest[0].value;
            if (v < orig_alloc) {
               def_instr[v] = I;
               def_block[v] = block;
            }
         } else if (has_sr_def) {
            int sr_idx = -1;
            agx_instr *sr_def = remat_sr_def_for_instr(
               I, sr_defs, orig_alloc, uniforms_written, &sr_idx);
            if (sr_def) {
               unsigned v = I->dest[0].value;
               if (v < orig_alloc) {
                  def_instr[v] = I;
                  def_block[v] = block;
                  remat_sr_def[v] = sr_def;
                  remat_sr_idx[v] = (int8_t)sr_idx;
               }
            }
         }

         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            if (v >= orig_alloc)
               continue;
            if (I->op == AGX_OPCODE_PHI || past_cf) {
               use_block[v] = MULTI_USE;
            } else if (!use_block[v]) {
               use_block[v] = block;
               first_use[v] = I;
            } else if (use_block[v] != block) {
               use_block[v] = MULTI_USE;
            }
         }
      }
   }

   bool have_liveness = false;
   bool has_multi_imm = false;

   for (unsigned v = 0; v < orig_alloc; ++v) {
      if (!def_instr[v] || !use_block[v])
         continue;
      if (use_block[v] == MULTI_USE) {
         has_multi_imm = true;
         continue;
      }
      if (def_instr[v]->op != AGX_OPCODE_MOV_IMM) {
         /* Single-block cross-block SR defs crossing loops can hold GPRs
          * live through loop bodies; handle them via the pressure-gated
          * remat path below (skip loop-free shaders where moving a single
          * use can perturb straight-line scheduling). */
         if (nr_loops > 0 && use_block[v] != def_block[v]) {
            use_block[v] = MULTI_USE;
            has_multi_imm = true;
         }
         continue;
      }
      if (use_block[v] == def_block[v])
         continue;

      const unsigned def_d = loop_depth ? loop_depth[def_block[v]->index] : 0;
      const unsigned use_d = loop_depth ? loop_depth[use_block[v]->index] : 0;
      bool should_sink = (use_d <= def_d);

      if (!should_sink && nr_loops) {
         if (!have_liveness) {
            agx_compute_liveness(ctx);
            have_liveness = true;
         }
         for (unsigned l = 0; l < nr_loops; ++l) {
            agx_block *hdr = blocks[loops[l].header];
            if (hdr && loop_depth[hdr->index] > use_d &&
                u_sparse_bitset_test(&hdr->live_in, v)) {
               should_sink = true;
               break;
            }
         }
      }

      if (!should_sink)
         continue;

      agx_instr *I = def_instr[v];
      agx_remove_instruction(I);
      agx_cursor cursor = agx_before_instr(first_use[v]);
      agx_builder_insert(&cursor, I);
      progress = true;
   }

   /* When cross-block register pressure is high, unpromoted mov_imm values
    * (and on AGX3, thread-constant compute sysvals like gid/wid = get_sr+u)
    * defined in an outer block (often block0) and consumed across mutually
    * exclusive branches or after loops otherwise stay live across hundreds of
    * blocks, consuming dozens of GPRs and cutting wave occupancy.
    * Rematerialize such non-loop values into each consuming block (and into
    * predecessor blocks for PHI sources) so they only live locally and only
    * execute on taken branches. */
   if (has_multi_imm && !ctx->is_preamble) {
      const unsigned pressure_floor =
         ctx->occupancy_remat_cap
            ? MIN2(64u, ctx->occupancy_remat_cap / 2)
            : 64u;
      uint64_t max_possible_live_in = 0;
      for (unsigned v = 0; v < orig_alloc; ++v) {
         if (use_block[v]) {
            max_possible_live_in += ssa_size16[v] ? ssa_size16[v] : 2;
            if (max_possible_live_in >= pressure_floor)
               break;
         }
      }

      if (max_possible_live_in >= pressure_floor) {
         if (!have_liveness || progress) {
            agx_compute_liveness(ctx);
            have_liveness = true;
         }

         unsigned stack_block_live_in[128];
         unsigned *block_live_in =
            nr_blocks <= ARRAY_SIZE(stack_block_live_in)
               ? stack_block_live_in
               : calloc(nr_blocks, sizeof(*block_live_in));
         if (block_live_in == stack_block_live_in)
            memset(stack_block_live_in, 0, nr_blocks * sizeof(*block_live_in));

         if (block_live_in) {
            unsigned max_live_in = 0;
            agx_foreach_block(ctx, block) {
               unsigned halves = 0;
               U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
                  halves += (v < orig_alloc && ssa_size16[v]) ? ssa_size16[v] : 2;
               }
               block_live_in[block->index] = halves;
               max_live_in = MAX2(max_live_in, halves);
            }

            if (max_live_in >= pressure_floor) {
               bool *multi_elig = calloc(orig_alloc, sizeof(*multi_elig));
               unsigned *multi_use_blocks =
                  calloc(orig_alloc, sizeof(*multi_use_blocks));
               bool *used_in_def_block =
                  calloc(orig_alloc, sizeof(*used_in_def_block));
               agx_instr **def_block_first_use =
                  calloc(orig_alloc, sizeof(*def_block_first_use));
               agx_block **last_seen_blk =
                  calloc(orig_alloc, sizeof(*last_seen_blk));
               if (multi_elig && multi_use_blocks && used_in_def_block &&
                   def_block_first_use && last_seen_blk) {
                  for (unsigned v = 0; v < orig_alloc; ++v) {
                     if (def_instr[v] && use_block[v] == MULTI_USE)
                        multi_elig[v] = true;
                  }

                  /* Check every use: disallow past-CF or deeper-loop uses.
                   * PHI operands are evaluated in their respective predecessor. */
                  agx_foreach_block(ctx, block) {
                     bool past_cf = false;
                     bool changed_exec = false;
                     const unsigned blk_d =
                        loop_depth ? loop_depth[block->index] : 0;
                     agx_foreach_instr_in_block(block, I) {
                        const bool is_if_br =
                           !changed_exec && instr_is_remat_if_branch(I);
                        if (instr_changes_exec_mask(I) ||
                            instr_is_remat_if_branch(I))
                           changed_exec = true;
                        if (instr_after_logical_end(I))
                           past_cf = true;
                        if (I->op == AGX_OPCODE_PHI)
                           continue;
                        agx_foreach_ssa_src(I, s) {
                           unsigned v = I->src[s].value;
                           if (v >= orig_alloc || !multi_elig[v])
                              continue;
                           const bool allowed_cf =
                              !past_cf ||
                              (is_if_br && def_instr[v]->op != AGX_OPCODE_MOV_IMM);
                           const unsigned def_d =
                              loop_depth ? loop_depth[def_block[v]->index] : 0;
                           if (!allowed_cf || blk_d > def_d) {
                              multi_elig[v] = false;
                              continue;
                           }
                           if (block == def_block[v]) {
                              used_in_def_block[v] = true;
                              if (!def_block_first_use[v] && !past_cf)
                                 def_block_first_use[v] = I;
                           } else if (last_seen_blk[v] != block) {
                              last_seen_blk[v] = block;
                              multi_use_blocks[v]++;
                           }
                        }
                     }

                     unsigned pred_idx = 0;
                     agx_foreach_predecessor(block, pred_ptr) {
                        agx_block *pred = *pred_ptr;
                        const unsigned pred_d =
                           loop_depth ? loop_depth[pred->index] : 0;
                        agx_foreach_phi_in_block(block, phi) {
                           agx_index op = phi->src[pred_idx];
                           if (op.type != AGX_INDEX_NORMAL)
                              continue;
                           unsigned v = op.value;
                           if (v >= orig_alloc || !multi_elig[v])
                              continue;
                           const unsigned def_d =
                              loop_depth ? loop_depth[def_block[v]->index] : 0;
                           if (pred_d > def_d) {
                              multi_elig[v] = false;
                              continue;
                           }
                           if (pred == def_block[v]) {
                              used_in_def_block[v] = true;
                           } else if (last_seen_blk[v] != pred) {
                              last_seen_blk[v] = pred;
                              multi_use_blocks[v]++;
                           }
                        }
                        pred_idx++;
                     }
                  }

                  /* Only rematerialize constants/sysvals that actually cross at
                   * least one high-pressure block live-in boundary. For non-imm
                   * sysvals defined at loop depth 0, block indices follow RPO
                   * program order (same assumption as loop header..latch ranges
                   * above), so keeping depth-0 uses before first_high_blk[v] on
                   * the original def avoids redundant early clones without
                   * extending liveness into any high-pressure block. */
                  bool *crosses_pressure =
                     calloc(orig_alloc, sizeof(*crosses_pressure));
                  unsigned *first_high_blk =
                     malloc(orig_alloc * sizeof(*first_high_blk));
                  if (crosses_pressure && first_high_blk) {
                     for (unsigned v = 0; v < orig_alloc; ++v)
                        first_high_blk[v] = UINT_MAX;

                     agx_foreach_block(ctx, block) {
                        if (block_live_in[block->index] < pressure_floor)
                           continue;
                        U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
                           if (v < orig_alloc && multi_elig[v]) {
                              crosses_pressure[v] = true;
                              if (block->index < first_high_blk[v])
                                 first_high_blk[v] = block->index;
                           }
                        }
                     }

                     bool any_remat = false;
                     for (unsigned v = 0; v < orig_alloc; ++v) {
                        if (!multi_elig[v])
                           continue;
                        const unsigned max_blocks =
                           def_instr[v]->op == AGX_OPCODE_MOV_IMM ? 128u : 8u;
                        if (!crosses_pressure[v] || multi_use_blocks[v] == 0 ||
                            multi_use_blocks[v] > max_blocks) {
                           multi_elig[v] = false;
                        } else {
                           any_remat = true;
                        }
                     }

                     if (any_remat) {
                        agx_index *cur_clone =
                           calloc(orig_alloc, sizeof(*cur_clone));
                        bool *kept_orig =
                           calloc(orig_alloc, sizeof(*kept_orig));
                        uint32_t *touched_clones =
                           malloc(orig_alloc * sizeof(*touched_clones));
                        if (cur_clone && kept_orig && touched_clones) {
                           agx_foreach_block(ctx, block) {
                              unsigned touched_cnt = 0;
                              agx_foreach_instr_in_block(block, I) {
                                 if (I->op == AGX_OPCODE_PHI)
                                    continue;
                                 agx_foreach_ssa_src(I, s) {
                                    unsigned v = I->src[s].value;
                                    if (v >= orig_alloc || !multi_elig[v] ||
                                        block == def_block[v])
                                       continue;
                                    const unsigned def_d =
                                       loop_depth
                                          ? loop_depth[def_block[v]->index]
                                          : 0;
                                    if (def_instr[v]->op != AGX_OPCODE_MOV_IMM &&
                                        def_d == 0 &&
                                        block->index < first_high_blk[v]) {
                                       kept_orig[v] = true;
                                       continue;
                                    }
                                    if (agx_is_null(cur_clone[v])) {
                                       agx_cursor c = instr_after_logical_end(I)
                                          ? agx_after_block_logical(block)
                                          : agx_before_instr(I);
                                       agx_builder b = agx_init_builder(ctx, c);
                                       cur_clone[v] = emit_remat_clone(
                                          ctx, &b, def_instr[v],
                                          remat_sr_def ? remat_sr_def[v] : NULL,
                                          remat_sr_idx ? remat_sr_idx[v] : 0);
                                       touched_clones[touched_cnt++] = v;
                                    }
                                    I->src[s] = agx_replace_index(I->src[s],
                                                                  cur_clone[v]);
                                 }
                              }

                              agx_foreach_successor(block, succ) {
                                 unsigned pred_idx = 0;
                                 agx_foreach_predecessor(succ, pred_ptr) {
                                    if (*pred_ptr == block) {
                                       agx_foreach_phi_in_block(succ, phi) {
                                          agx_index op = phi->src[pred_idx];
                                          if (op.type != AGX_INDEX_NORMAL)
                                             continue;
                                          unsigned v = op.value;
                                          if (v >= orig_alloc ||
                                              !multi_elig[v] ||
                                              block == def_block[v])
                                             continue;
                                          const unsigned def_d =
                                             loop_depth
                                                ? loop_depth[def_block[v]->index]
                                                : 0;
                                          if (def_instr[v]->op !=
                                                 AGX_OPCODE_MOV_IMM &&
                                              def_d == 0 &&
                                              block->index <
                                                 first_high_blk[v]) {
                                             kept_orig[v] = true;
                                             continue;
                                          }
                                          if (agx_is_null(cur_clone[v])) {
                                             agx_builder b = agx_init_builder(
                                                ctx,
                                                agx_after_block_logical(block));
                                             cur_clone[v] = emit_remat_clone(
                                                ctx, &b, def_instr[v],
                                                remat_sr_def ? remat_sr_def[v]
                                                             : NULL,
                                                remat_sr_idx ? remat_sr_idx[v]
                                                             : 0);
                                             touched_clones[touched_cnt++] = v;
                                          }
                                          phi->src[pred_idx] =
                                             agx_replace_index(op,
                                                               cur_clone[v]);
                                       }
                                    }
                                    pred_idx++;
                                 }
                              }

                              if (touched_cnt) {
                                 progress = true;
                                 for (unsigned ti = 0; ti < touched_cnt; ++ti)
                                    cur_clone[touched_clones[ti]] = agx_null();
                              }
                           }

                           for (unsigned v = 0; v < orig_alloc; ++v) {
                              if (!multi_elig[v])
                                 continue;
                              agx_instr *I = def_instr[v];
                              if (I->op == AGX_OPCODE_MOV_IMM) {
                                 agx_remove_instruction(I);
                                 if (used_in_def_block[v]) {
                                    agx_cursor cursor =
                                       def_block_first_use[v]
                                          ? agx_before_instr(
                                               def_block_first_use[v])
                                          : agx_after_block_logical(
                                               def_block[v]);
                                    agx_builder_insert(&cursor, I);
                                 }
                                 progress = true;
                              } else if (!used_in_def_block[v] &&
                                         !kept_orig[v]) {
                                 agx_remove_instruction(I);
                                 progress = true;
                              }
                           }
                        }
                        free(touched_clones);
                        free(kept_orig);
                        free(cur_clone);
                     }
                  }
                  free(first_high_blk);
                  free(crosses_pressure);
               }
               free(last_seen_blk);
               free(def_block_first_use);
               free(used_in_def_block);
               free(multi_use_blocks);
               free(multi_elig);
            }
         }

         if (block_live_in != stack_block_live_in)
            free(block_live_in);
      }
   }

   progress |= agx_opt_sink_loop_dead_dags(ctx, blocks, nr_blocks, loops,
                                           nr_loops, loop_depth,
                                           uniforms_written);

out_sink:
   if (ssa_size16 != stack_ssa_size16)
      free(ssa_size16);
   if (first_use != stack_first_use)
      free(first_use);
   if (use_block != stack_use_block)
      free(use_block);
   if (def_block != stack_def_block)
      free(def_block);
   if (remat_sr_idx != stack_remat_sr_idx)
      free(remat_sr_idx);
   if (remat_sr_def != stack_remat_sr_def)
      free(remat_sr_def);
   if (sr_defs != stack_sr_defs)
      free(sr_defs);
   if (def_instr != stack_def_instr)
      free(def_instr);
   if (loop_depth != stack_loop_depth)
      free(loop_depth);
   if (loops != stack_loops)
      free(loops);
   if (blocks != stack_blocks)
      free(blocks);
   return progress;
}
