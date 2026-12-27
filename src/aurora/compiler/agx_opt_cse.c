/*
 * Copyright 2022 Alyssa Rosenzweig
 * Copyright 2021 Collabora, Ltd.
 * Copyright 2014 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "util/compiler.h"
#include "agx3_matrix_core.h"
#include "agx_builder.h"

/*
 * This pass handles CSE'ing repeated expressions created in the process of
 * translating from NIR. Also, currently this is intra-block only, to make it
 * work over multiple block we'd need to bring forward dominance calculation.
 */

static inline uint64_t
hash_mix64(uint64_t h, uint64_t x)
{
   h ^= x * 0x9e3779b97f4a7c15ull;
   return (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ull;
}

static inline uint32_t
hash_finalize(uint64_t h)
{
   h ^= h >> 31;
   h *= 0x94d049bb133111ebull;
   return (uint32_t)(h ^ (h >> 32));
}

static inline uint64_t
cse_index_bits(agx_index idx)
{
   STATIC_ASSERT(sizeof(agx_index) == 8);
   idx.kill = false;
   uint64_t w;
   memcpy(&w, &idx, sizeof(w));
   return w;
}

static inline bool
cse_op_uses_icond(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
      return true;
   default:
      return false;
   }
}

static inline bool
cse_op_uses_fcond(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_FCMP:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
      return true;
   default:
      return false;
   }
}

static inline uint32_t
cse_transpose_bitop(uint32_t t)
{
   return (t & ~0x6u) | ((t & 0x2u) << 1) | ((t & 0x4u) >> 1);
}

static inline bool
cse_icond_valid(enum agx_icond c)
{
   switch (c) {
   case AGX_ICOND_UEQ:
   case AGX_ICOND_ULT:
   case AGX_ICOND_UGT:
   case AGX_ICOND_SEQ:
   case AGX_ICOND_SLT:
   case AGX_ICOND_SGT:
      return true;
   default:
      return false;
   }
}

static inline enum agx_icond
cse_flip_icond(enum agx_icond c)
{
   switch (c) {
   case AGX_ICOND_ULT:
      return AGX_ICOND_UGT;
   case AGX_ICOND_UGT:
      return AGX_ICOND_ULT;
   case AGX_ICOND_SLT:
      return AGX_ICOND_SGT;
   case AGX_ICOND_SGT:
      return AGX_ICOND_SLT;
   default:
      return c;
   }
}

static inline bool
cse_fcond_swappable(const agx_instr *I)
{
   switch (I->fcond) {
   case AGX_FCOND_EQ:
   case AGX_FCOND_LT:
   case AGX_FCOND_GT:
   case AGX_FCOND_LE:
   case AGX_FCOND_GE:
      return true;
   case AGX_FCOND_LTN:
   case AGX_FCOND_GTN:
      /* Tied FCMPSEL with LTN/GTN encodes minNum/maxNum whose NaN propagation
       * depends on operand order; keep FCMPSEL LTN/GTN unswapped. 2-source
       * FCMP / FCMP_BALLOT / FCMP_QUAD_BALLOT evaluate symmetric unordered
       * comparisons. */
      return I->op != AGX_OPCODE_FCMPSEL;
   default:
      return false;
   }
}

static inline enum agx_fcond
cse_flip_fcond(enum agx_fcond c)
{
   switch (c) {
   case AGX_FCOND_LT:
      return AGX_FCOND_GT;
   case AGX_FCOND_GT:
      return AGX_FCOND_LT;
   case AGX_FCOND_LE:
      return AGX_FCOND_GE;
   case AGX_FCOND_GE:
      return AGX_FCOND_LE;
   case AGX_FCOND_LTN:
      return AGX_FCOND_GTN;
   case AGX_FCOND_GTN:
      return AGX_FCOND_LTN;
   default:
      return c;
   }
}

struct cse_canon {
   bool swap_01;
   bool swap_23;
   bool clear_invert_cond;
   enum agx_icond icond;
   enum agx_fcond fcond;
   uint32_t truth_table;
};

static inline struct cse_canon
cse_canonicalize(const agx_instr *I)
{
   struct cse_canon c = {
      .swap_01 = false,
      .swap_23 = false,
      .clear_invert_cond = false,
      .icond = I->icond,
      .fcond = I->fcond,
      .truth_table = I->truth_table,
   };

   if (I->nr_srcs >= 2 &&
       cse_index_bits(I->src[0]) > cse_index_bits(I->src[1])) {
      switch (I->op) {
      case AGX_OPCODE_FADD:
      case AGX_OPCODE_FMUL:
      case AGX_OPCODE_FFMA:
      case AGX_OPCODE_HADD:
      case AGX_OPCODE_HMUL:
      case AGX_OPCODE_HFMA:
      case AGX_OPCODE_FADD_BF16_AGX3:
      case AGX_OPCODE_FMUL_BF16_AGX3:
      case AGX_OPCODE_FFMA_BF16_AGX3:
         c.swap_01 = true;
         break;
      case AGX_OPCODE_IADD:
         if (I->shift == 0 && !I->src[0].neg && !I->src[1].neg)
            c.swap_01 = true;
         break;
      case AGX_OPCODE_IMAD:
         /* IMAD computes src[0] * src[1] + (src[2] << shift); shift and neg
          * only apply to src[2], so src[0] and src[1] are always commutative. */
         if (!I->src[0].neg && !I->src[1].neg)
            c.swap_01 = true;
         break;
      case AGX_OPCODE_BITOP:
         c.swap_01 = true;
         c.truth_table = cse_transpose_bitop(I->truth_table);
         break;
      case AGX_OPCODE_ICMP:
      case AGX_OPCODE_ICMPSEL:
      case AGX_OPCODE_ICMP_BALLOT:
      case AGX_OPCODE_ICMP_QUAD_BALLOT:
         if (cse_icond_valid(I->icond)) {
            c.swap_01 = true;
            c.icond = cse_flip_icond(I->icond);
         }
         break;
      case AGX_OPCODE_FCMP:
      case AGX_OPCODE_FCMPSEL:
      case AGX_OPCODE_FCMP_BALLOT:
      case AGX_OPCODE_FCMP_QUAD_BALLOT:
         if (cse_fcond_swappable(I)) {
            c.swap_01 = true;
            c.fcond = cse_flip_fcond(I->fcond);
         }
         break;
      default:
         break;
      }
   }

   /* For select ops, !(cond) ? s2 : s3 is identical to (cond) ? s3 : s2. */
   if (I->invert_cond && I->nr_srcs >= 4 &&
       ((I->op == AGX_OPCODE_ICMPSEL && cse_icond_valid(I->icond)) ||
        (I->op == AGX_OPCODE_FCMPSEL && cse_fcond_swappable(I)))) {
      c.clear_invert_cond = true;
      c.swap_23 = true;
   }

   return c;
}

/* Hash an instruction using inline 64-bit multiply-mix. */
static uint32_t
hash_instr(const void *data)
{
   agx_instr *I = (agx_instr *)data;
   const struct cse_canon c = cse_canonicalize(I);
   uint64_t h = ((uint64_t)I->nr_dests << 8) | I->nr_srcs;

   /* Explicitly skip destinations, except for size, channels, and type */
   agx_foreach_dest(I, d) {
      h = hash_mix64(h, ((uint64_t)I->dest[d].type) |
                        (((uint64_t)I->dest[d].size) << 16) |
                        (((uint64_t)I->dest[d].channels_m1) << 24));
   }

   /* Hash the source array in canonical operand order. */
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      unsigned idx = s;
      if (c.swap_01 && s < 2)
         idx = 1 - s;
      else if (c.swap_23 && (s == 2 || s == 3))
         idx = 5 - s;
      h = hash_mix64(h, cse_index_bits(I->src[idx]));
   }

   /* Hash everything else in the instruction starting from the opcode.
    * Temporarily apply canonicalized condition/truth-table fields and exclude
    * proof-only metadata (shift_amount_zero_or_16) in place instead of hashing
    * a stack copy, whose struct padding bytes are not guaranteed to be copied. */
   const bool saved_shift_tag = I->shift_amount_zero_or_16;
   const bool saved_invert_cond = I->invert_cond;
   enum agx_icond saved_icond = AGX_ICOND_UEQ;
   enum agx_fcond saved_fcond = AGX_FCOND_EQ;
   uint32_t saved_truth_table = 0;

   I->shift_amount_zero_or_16 = false;
   if (c.swap_01) {
      if (I->op == AGX_OPCODE_BITOP) {
         saved_truth_table = I->truth_table;
         I->truth_table = c.truth_table;
      } else if (cse_op_uses_icond(I->op)) {
         saved_icond = I->icond;
         I->icond = c.icond;
      } else if (cse_op_uses_fcond(I->op)) {
         saved_fcond = I->fcond;
         I->fcond = c.fcond;
      }
   }
   if (c.clear_invert_cond)
      I->invert_cond = false;

   const uint8_t *p = (const uint8_t *)&I->op;
   const size_t tail_bytes = sizeof(agx_instr) - offsetof(agx_instr, op);
   size_t off = 0;
   for (; off + 8 <= tail_bytes; off += 8) {
      uint64_t w;
      memcpy(&w, p + off, 8);
      h = hash_mix64(h, w);
   }
   if (off < tail_bytes) {
      uint64_t w = 0;
      memcpy(&w, p + off, tail_bytes - off);
      h = hash_mix64(h, w);
   }

   I->shift_amount_zero_or_16 = saved_shift_tag;
   if (c.swap_01) {
      if (I->op == AGX_OPCODE_BITOP)
         I->truth_table = saved_truth_table;
      else if (cse_op_uses_icond(I->op))
         I->icond = saved_icond;
      else if (cse_op_uses_fcond(I->op))
         I->fcond = saved_fcond;
   }
   I->invert_cond = saved_invert_cond;

   return hash_finalize(h);
}

static bool
instrs_equal(const void *_i1, const void *_i2)
{
   const agx_instr *i1 = _i1, *i2 = _i2;

   if (i1->op != i2->op)
      return false;
   if (i1->nr_srcs != i2->nr_srcs)
      return false;
   if (i1->nr_dests != i2->nr_dests)
      return false;

   /* Explicitly skip everything but size, channels, and type */
   agx_foreach_dest(i1, d) {
      if (i1->dest[d].type != i2->dest[d].type)
         return false;
      if (i1->dest[d].size != i2->dest[d].size)
         return false;
      if (i1->dest[d].channels_m1 != i2->dest[d].channels_m1)
         return false;
   }

   const struct cse_canon c1 = cse_canonicalize(i1);
   const struct cse_canon c2 = cse_canonicalize(i2);

   for (unsigned s = 0; s < i1->nr_srcs; ++s) {
      unsigned s1 = s;
      unsigned s2 = s;
      if (c1.swap_01 && s < 2)
         s1 = 1 - s;
      else if (c1.swap_23 && (s == 2 || s == 3))
         s1 = 5 - s;
      if (c2.swap_01 && s < 2)
         s2 = 1 - s;
      else if (c2.swap_23 && (s == 2 || s == 3))
         s2 = 5 - s;
      if (cse_index_bits(i1->src[s1]) != cse_index_bits(i2->src[s2]))
         return false;
   }

   if (cse_op_uses_icond(i1->op)) {
      if (c1.icond != c2.icond)
         return false;
   } else if (cse_op_uses_fcond(i1->op)) {
      if (c1.fcond != c2.fcond)
         return false;
   } else if (i1->icond != i2->icond) {
      return false;
   }

   if (i1->op == AGX_OPCODE_BITOP) {
      if (c1.truth_table != c2.truth_table)
         return false;
   } else if (i1->imm != i2->imm) {
      return false;
   }

   const bool inv1 = c1.clear_invert_cond ? false : i1->invert_cond;
   const bool inv2 = c2.clear_invert_cond ? false : i2->invert_cond;
   if (inv1 != inv2)
      return false;
   if (i1->nest != i2->nest)
      return false;
   if (i1->uniform_cond != i2->uniform_cond)
      return false;
   if (i1->loop_exit != i2->loop_exit)
      return false;
   if (i1->dim != i2->dim)
      return false;
   if (i1->agx3_tex_coord_stage != i2->agx3_tex_coord_stage)
      return false;
   if (i1->agx3_tex_coord_component != i2->agx3_tex_coord_component)
      return false;
   if (i1->agx3_tex_coord_start != i2->agx3_tex_coord_start)
      return false;
   if (i1->agx3_tex_coords_staged != i2->agx3_tex_coords_staged)
      return false;
   if (i1->agx3_cube_scalar_coords != i2->agx3_cube_scalar_coords)
      return false;
   if (i1->agx3_split_coords != i2->agx3_split_coords)
      return false;
   if (i1->offset != i2->offset)
      return false;
   /* Two samples that differ only in their coordinate offset are different
    * samples. This field is not in the union `imm` covers, so it needs its
    * own line here. */
   if (i1->offset_xyz != i2->offset_xyz)
      return false;
   if (i1->colour_target != i2->colour_target)
      return false;
   if (i1->sample_groups != i2->sample_groups)
      return false;
   if (i1->shadow != i2->shadow)
      return false;
   if (i1->query_lod != i2->query_lod)
      return false;
   if (i1->sparse != i2->sparse)
      return false;
   if (i1->gather != i2->gather)
      return false;
   if (i1->explicit_coords != i2->explicit_coords)
      return false;
   if (i1->interpolation != i2->interpolation)
      return false;
   if (i1->perspective != i2->perspective)
      return false;
   if (i1->coherent != i2->coherent)
      return false;
   if (i1->memory_can_reorder != i2->memory_can_reorder)
      return false;
   if (i1->memory_can_speculate != i2->memory_can_speculate)
      return false;
   if (i1->shift != i2->shift)
      return false;
   if (i1->scoreboard != i2->scoreboard)
      return false;
   if (i1->last != i2->last)
      return false;
   if (i1->memory_is_packed != i2->memory_is_packed)
      return false;
   if (i1->memory_index_is_bytes != i2->memory_index_is_bytes)
      return false;
   if (i1->scs_zero_extend != i2->scs_zero_extend)
      return false;
   if (i1->scs_c_load_marker != i2->scs_c_load_marker)
      return false;
   if (i1->scs_c_status_load != i2->scs_c_status_load)
      return false;
   if (i1->scs_rt_wait != i2->scs_rt_wait)
      return false;
   if (i1->scs_rt_completion != i2->scs_rt_completion)
      return false;
   if (i1->scs_address_selector != i2->scs_address_selector)
      return false;
   if (i1->no_signed_zero != i2->no_signed_zero)
      return false;
   if (i1->no_contraction != i2->no_contraction)
      return false;
   /* Narrowing toward zero and to nearest even are different values. */
   if (i1->round_toward_zero != i2->round_toward_zero)
      return false;
   if (i1->fcmpsel_minifloat_select != i2->fcmpsel_minifloat_select)
      return false;
   if (i1->memory_byte_offset != i2->memory_byte_offset)
      return false;
   if (i1->saturate != i2->saturate)
      return false;
   if (i1->mask != i2->mask)
      return false;
   if (i1->format != i2->format)
      return false;

   return true;
}

/* M5 unpacked 2D/3D scalar LOD/bias samples require their half-float source to
 * be discarded at the sample (agx3_pack_binary.c). Extending the live range of
 * that source past the sample strips the discard bit. */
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

/* The source of I that must die at I, or -1. Besides the LOD above, an
 * accumulating matmad16_agx3 writes its result over its accumulator, which
 * agx_lower_agx3_matrix_sources() copies for each one: merging two of those
 * copies leaves the first matmad16 nothing it may overwrite, and RA refuses
 * the shader. */
static int
src_must_die(const agx_context *ctx, const agx_instr *I)
{
   if (m5_unpacked_scalar_lod(ctx, I))
      return 1;
   if (I->op == AGX_OPCODE_MATMAD16_AGX3 &&
       !(I->matrix_type & AGX3_MATRIX_ZERO_ACCUM) &&
       I->src[2].type == AGX_INDEX_NORMAL)
      return 2;
   return -1;
}

/* Determines what instructions the above routines have to handle */
static bool
instr_can_cse(const agx_context *ctx, const agx_instr *I)
{
   if (!agx_opcodes_info[I->op].can_eliminate ||
       !agx_opcodes_info[I->op].can_reorder)
      return false;

   if (I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start || I->agx3_tex_coords_staged)
      return false;

   agx_foreach_dest(I, d) {
      if (I->dest[d].type != AGX_INDEX_NORMAL || I->dest[d].memory)
         return false;
   }

   agx_foreach_src(I, s) {
      if (I->src[s].type == AGX_INDEX_REGISTER)
         return false;
      if (ctx->uniforms_written && I->src[s].type == AGX_INDEX_UNIFORM)
         return false;
   }

   return true;
}

enum cse_mode {
   /* Merge every repeated expression of a block */
   CSE_ALL,

   /* Merge only while the earlier result is still live: no range grows */
   CSE_OVERLAP,

   /* Also extend the earlier result's range where the register pressure
    * stays within the shader's existing peak */
   CSE_BOUNDED,
};

/*
 * Register pressure at every instruction of a block, in the halves RA's
 * demand charges (vectors round up to a power of two): what is live into the
 * instruction together with what it defines. Positions count from 1 like the
 * CSE walk. Returns the block's peak.
 */
static unsigned
cse_block_pressure(agx_context *ctx, agx_block *block, unsigned position,
                   const uint8_t *sizes, BITSET_WORD *live, unsigned *pressure)
{
   unsigned peak = 0, count = agx_reserved_registers(ctx);

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      count += sizes[v];
   }

   agx_foreach_instr_in_block_rev(block, I) {
      unsigned here = count;

      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         if (BITSET_TEST(live, v)) {
            BITSET_CLEAR(live, v);
            count -= sizes[v];
         } else {
            here += sizes[v];
         }
      }

      if (I->op != AGX_OPCODE_PHI) {
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (!BITSET_TEST(live, v)) {
               BITSET_SET(live, v);
               count += sizes[v];
               here += sizes[v];
            }
         }
      }

      pressure[position--] = here;
      peak = MAX2(peak, here);
   }

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_CLEAR(live, v);
   agx_foreach_instr_in_block(block, I) {
      if (I->op != AGX_OPCODE_PHI) {
         agx_foreach_ssa_src(I, s)
            BITSET_CLEAR(live, I->src[s].value);
      }
   }

   return peak;
}

static bool
block_has_two_cse_candidates(const agx_context *ctx, agx_block *block)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_can_cse(ctx, I) && ++n >= 2)
         return true;
   }
   return false;
}

static bool
agx_opt_cse_impl(agx_context *ctx, enum cse_mode mode, unsigned max_demand,
                 bool clear_kills, bool *liveness_computed)
{
   if (liveness_computed)
      *liveness_computed = false;
   if (!ctx->alloc)
      return false;

   bool any_candidate_block = false;
   agx_foreach_block(ctx, block) {
      if (block_has_two_cse_candidates(ctx, block)) {
         any_candidate_block = true;
         break;
      }
   }
   if (!any_candidate_block)
      return false;

   const bool require_overlap = mode != CSE_ALL;
   bool changed = false;
   struct set *instr_set = _mesa_set_create(NULL, hash_instr, instrs_equal);
   agx_index stack_replacement[1024];
   agx_index *replacement = ctx->alloc <= ARRAY_SIZE(stack_replacement)
                               ? stack_replacement
                               : calloc(ctx->alloc, sizeof(*replacement));
   if (replacement == stack_replacement)
      memset(stack_replacement, 0, ctx->alloc * sizeof(*replacement));
   struct util_dynarray touched_repl = UTIL_DYNARRAY_INIT;
   unsigned stack_last[1024];
   unsigned *last = NULL;
   struct util_dynarray touched_last = UTIL_DYNARRAY_INIT;
   BITSET_WORD *pinned = NULL;
   if (require_overlap) {
      if (ctx->alloc <= ARRAY_SIZE(stack_last)) {
         memset(stack_last, 0, ctx->alloc * sizeof(*last));
         last = stack_last;
      } else {
         last = calloc(ctx->alloc, sizeof(*last));
      }
      agx_compute_liveness(ctx);
      if (liveness_computed)
         *liveness_computed = true;
      agx_foreach_instr_global(ctx, I) {
         if (clear_kills) {
            agx_foreach_ssa_src(I, s)
               I->src[s].kill = false;
         }
         const int s = src_must_die(ctx, I);
         if (s >= 0) {
            if (!pinned)
               pinned = BITSET_CALLOC(ctx->alloc);
            BITSET_SET(pinned, I->src[s].value);
         }
      }
   }

   uint8_t stack_sizes[1024];
   uint8_t *sizes = NULL;
   unsigned *all_pressure = NULL;
   unsigned stack_block_offsets[128];
   unsigned *block_offsets = NULL;
   BITSET_DECLARE(stack_live, 4096);
   BITSET_WORD *live = NULL;
   unsigned peak = 0;
   if (mode == CSE_BOUNDED) {
      if (ctx->alloc <= ARRAY_SIZE(stack_sizes)) {
         memset(stack_sizes, 0, ctx->alloc * sizeof(*sizes));
         sizes = stack_sizes;
      } else {
         sizes = calloc(ctx->alloc, sizeof(*sizes));
      }
      if (ctx->alloc <= 4096) {
         memset(stack_live, 0, BITSET_BYTES(ctx->alloc));
         live = stack_live;
      } else {
         live = BITSET_CALLOC(ctx->alloc);
      }
      block_offsets = (ctx->num_blocks + 1) <= ARRAY_SIZE(stack_block_offsets)
                         ? stack_block_offsets
                         : malloc((ctx->num_blocks + 1) * sizeof(*block_offsets));
      unsigned total = 0;
      unsigned b = 0;
      agx_foreach_block(ctx, block) {
         unsigned n = 0;
         agx_foreach_instr_in_block(block, I) {
            n++;
            agx_foreach_ssa_dest(I, d) {
               if (!I->dest[d].memory) {
                  sizes[I->dest[d].value] =
                     util_next_power_of_two(agx_index_size_16(I->dest[d]));
               }
            }
         }
         block_offsets[b++] = total;
         total += n + 1;
      }
      block_offsets[b] = total;

      all_pressure = malloc(MAX2(total, 1u) * sizeof(*all_pressure));
      b = 0;
      agx_foreach_block(ctx, block) {
         const unsigned off = block_offsets[b];
         const unsigned len = block_offsets[b + 1] - off - 1;
         all_pressure[off] = 0;
         peak = MAX2(peak, cse_block_pressure(ctx, block, len, sizes, live,
                                              all_pressure + off));
         b++;
      }
      if (max_demand)
         peak = MIN2(peak, max_demand);
   }

   unsigned block_idx = 0;
   agx_foreach_block(ctx, block) {
      unsigned *pressure =
         mode == CSE_BOUNDED ? all_pressure + block_offsets[block_idx] : NULL;
      block_idx++;

      if (!block_has_two_cse_candidates(ctx, block))
         continue;

      util_dynarray_foreach(&touched_repl, unsigned, v)
         replacement[*v] = agx_null();
      util_dynarray_clear(&touched_repl);
      if (instr_set->entries > 0)
         _mesa_set_clear(instr_set, NULL);

      bool has_live_out = false;
      if (require_overlap) {
         util_dynarray_foreach(&touched_last, unsigned, v)
            last[*v] = 0;
         util_dynarray_clear(&touched_last);
         unsigned position = 0;
         agx_foreach_instr_in_block(block, I) {
            ++position;
            if (I->op != AGX_OPCODE_PHI) {
               agx_foreach_ssa_src(I, s) {
                  const unsigned v = I->src[s].value;
                  if (last[v] == 0)
                     util_dynarray_append(&touched_last, v);
                  last[v] = position;
               }
            }
         }
         U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
            has_live_out = true;
            if (last[v] == 0)
               util_dynarray_append(&touched_last, v);
            last[v] = position;
         }
      }

      unsigned position = 0;
      agx_foreach_instr_in_block(block, instr) {
         ++position;
         agx_foreach_ssa_src(instr, s) {
            agx_index repl = replacement[instr->src[s].value];
            if (!agx_is_null(repl)) {
               agx_replace_src(instr, s, repl);
               changed = true;
            }
         }
         if (!instr_can_cse(ctx, instr))
            continue;

         bool found;
         struct set_entry *entry =
            _mesa_set_search_or_add(instr_set, instr, &found);
         if (found) {
            agx_instr *match = (agx_instr *)entry->key;
            if (require_overlap) {
               bool safe = true;
               unsigned min_ext_from = position;
               agx_foreach_ssa_dest(instr, d) {
                  const unsigned a = match->dest[d].value;
                  const unsigned b = instr->dest[d].value;
                  if (pinned &&
                      (BITSET_TEST(pinned, a) || BITSET_TEST(pinned, b)))
                     safe = false;
                  if (has_live_out)
                     safe &= !u_sparse_bitset_test(&block->live_out, b);

                  /* Without overlap, the earlier result becomes live from its
                   * last use up to here as well. If last[a] was an early-kill
                   * coalesced split, stripping its kill also exposes full
                   * non-coalesced demand pressure[last[a]] at that instruction. */
                  if (last[b] >= position && last[a] < position) {
                     safe &= mode == CSE_BOUNDED;
                     if (safe && last[a] >= 1 && pressure[last[a]] > peak)
                        safe = false;
                     min_ext_from = MIN2(min_ext_from, last[a]);
                  }
               }
               if (safe && mode == CSE_BOUNDED && min_ext_from < position) {
                  for (unsigned p = min_ext_from + 1; safe && p < position;
                       ++p) {
                     unsigned add = 0;
                     agx_foreach_ssa_dest(instr, d) {
                        const unsigned a = match->dest[d].value;
                        const unsigned b = instr->dest[d].value;
                        if (last[b] >= position && last[a] < p)
                           add += sizes[a];
                     }
                     safe = pressure[p] + add <= peak;
                  }
               }
               if (!safe) {
                  instr->shift_amount_zero_or_16 |=
                     match->shift_amount_zero_or_16;
                  entry->key = instr;
                  continue;
               }
               agx_foreach_ssa_dest(instr, d) {
                  const unsigned a = match->dest[d].value;
                  const unsigned b = instr->dest[d].value;
                  if (mode == CSE_BOUNDED && last[b] >= position) {
                     for (unsigned p = last[a] + 1; p < position; ++p)
                        pressure[p] += sizes[a];
                  }
                  if (last[b] > last[a]) {
                     if (last[a] == 0)
                        util_dynarray_append(&touched_last, a);
                     last[a] = last[b];
                  }
               }
            }
            match->shift_amount_zero_or_16 |= instr->shift_amount_zero_or_16;
            changed = true;
            agx_foreach_dest(instr, d) {
               const unsigned dest = instr->dest[d].value;
               if (agx_is_null(replacement[dest]))
                  util_dynarray_append(&touched_repl, dest);
               replacement[dest] = match->dest[d];
            }
         }
      }
   }

   util_dynarray_fini(&touched_last);
   util_dynarray_fini(&touched_repl);
   free(pinned);
   if (last && last != stack_last)
      free(last);
   if (sizes && sizes != stack_sizes)
      free(sizes);
   free(all_pressure);
   if (block_offsets && block_offsets != stack_block_offsets)
      free(block_offsets);
   if (live && live != stack_live)
      free(live);
   if (replacement != stack_replacement)
      free(replacement);
   _mesa_set_destroy(instr_set, NULL);
   return changed;
}

void
agx_opt_cse(agx_context *ctx)
{
   agx_opt_cse_impl(ctx, CSE_ALL, 0, false, NULL);
}

/* Like agx_opt_cse_pressure, but a merge may also extend the earlier result's
 * live range as long as no instruction it spans then exceeds the register
 * pressure the shader already peaks at. */
void
agx_opt_cse_bounded(agx_context *ctx)
{
   agx_opt_cse_impl(ctx, CSE_BOUNDED, 0, true, NULL);
}

/* Bounded intra-block CSE capped to an explicit register-demand ceiling (used
 * post-spill so CSE cannot exceed the current occupancy step or RA budget).
 * Cleans up dead instructions and restores liveness before returning. */
bool
agx_opt_cse_bounded_cap(agx_context *ctx, unsigned max_demand)
{
   bool liveness_computed = false;
   bool changed =
      agx_opt_cse_impl(ctx, CSE_BOUNDED, max_demand, false, &liveness_computed);
   if (changed) {
      agx_dce(ctx, true);
      agx_compute_liveness(ctx);
   } else if (!liveness_computed) {
      agx_compute_liveness(ctx);
   }
   return changed;
}

void
agx_opt_cse_pressure(agx_context *ctx)
{
   agx_opt_cse_impl(ctx, CSE_OVERLAP, 0, true, NULL);
}

/*
 * Exposed for testing. instrs_equal() enumerates the instruction's immediates
 * one at a time, so a field added to agx_instr without a matching line here
 * lets two otherwise-identical instructions collapse into one --
 * test-agx3-pack-binary.cpp guards I->offset_xyz against exactly that.
 */
bool
agx_instrs_equal_for_cse(const agx_instr *i1, const agx_instr *i2)
{
   return instrs_equal(i1, i2);
}

static inline agx_index
normalize_phi_src(agx_index src)
{
   src.kill = false;
   src.cache = false;
   src.discard = false;
   src.has_reg = false;
   return src;
}

static uint32_t
hash_phi(const void *data)
{
   const agx_instr *I = (const agx_instr *)data;
   uint64_t h = ((uint64_t)I->nr_srcs << 16) |
                ((uint64_t)I->dest[0].type << 8) |
                ((uint64_t)I->dest[0].size << 4) |
                ((uint64_t)I->dest[0].channels_m1 << 1) |
                (uint64_t)I->dest[0].memory;

   STATIC_ASSERT(sizeof(agx_index) == 8);
   for (unsigned s = 0; s < I->nr_srcs; ++s) {
      agx_index src = normalize_phi_src(I->src[s]);
      uint64_t w;
      memcpy(&w, &src, sizeof(w));
      h = hash_mix64(h, w);
   }

   return hash_finalize(h);
}

static bool
phis_equal(const void *_a, const void *_b)
{
   const agx_instr *a = _a, *b = _b;
   if (a->nr_srcs != b->nr_srcs)
      return false;
   if (a->dest[0].type != b->dest[0].type ||
       a->dest[0].size != b->dest[0].size ||
       a->dest[0].channels_m1 != b->dest[0].channels_m1 ||
       a->dest[0].memory != b->dest[0].memory)
      return false;

   for (unsigned s = 0; s < a->nr_srcs; ++s) {
      agx_index sa = normalize_phi_src(a->src[s]);
      agx_index sb = normalize_phi_src(b->src[s]);
      if (memcmp(&sa, &sb, sizeof(sa)) != 0)
         return false;
   }

   return true;
}

static agx_index
resolve_phi_repl(const agx_index *replacement, agx_index idx)
{
   while (idx.type == AGX_INDEX_NORMAL && !agx_is_null(replacement[idx.value])) {
      idx = agx_replace_index(idx, replacement[idx.value]);
   }
   return idx;
}

/*
 * Deduplicate identical same-block phis and fold trivial SSA phis to a
 * fixpoint. agx_opt_cse skips phis because they cannot reorder, leaving
 * identical phis after constant or copy folding. Redundant phis can
 * increase register pressure, stack frame size and spill traffic.
 */
bool
agx_opt_dedup_phis(agx_context *ctx)
{
   if (!ctx->alloc || list_is_singular(&ctx->blocks))
      return false;

   bool has_phi = false;
   agx_foreach_block(ctx, block) {
      agx_foreach_phi_in_block(block, phi) {
         has_phi = true;
         break;
      }
      if (has_phi)
         break;
   }
   if (!has_phi)
      return false;

   struct set *phi_set = _mesa_set_create(NULL, hash_phi, phis_equal);
   agx_index stack_replacement[1024];
   agx_index *replacement = ctx->alloc <= ARRAY_SIZE(stack_replacement)
                               ? stack_replacement
                               : calloc(ctx->alloc, sizeof(*replacement));
   if (replacement == stack_replacement)
      memset(stack_replacement, 0, ctx->alloc * sizeof(*replacement));
   if (!phi_set || !replacement) {
      _mesa_set_destroy(phi_set, NULL);
      if (replacement != stack_replacement)
         free(replacement);
      return false;
   }

   bool changed = false;

   for (;;) {
      bool progress = false;

      agx_foreach_block(ctx, block) {
         agx_instr *first = agx_first_instr(block);
         if (!first || first->op != AGX_OPCODE_PHI)
            continue;

         if (phi_set->entries > 0)
            _mesa_set_clear(phi_set, NULL);

         agx_foreach_phi_in_block_safe(block, phi) {
            if (phi->nr_dests != 1 || phi->dest[0].type != AGX_INDEX_NORMAL)
               continue;

            agx_foreach_ssa_src(phi, s) {
               if (!agx_is_null(replacement[phi->src[s].value])) {
                  agx_replace_src(phi, s,
                                  resolve_phi_repl(replacement, phi->src[s]));
                  changed = true;
               }
            }

            /* Fold trivial SSA phis whose non-self sources are all one SSA def. */
            agx_index same = agx_null();
            bool trivial = true;
            agx_foreach_src(phi, s) {
               agx_index src = phi->src[s];
               if (src.type != AGX_INDEX_NORMAL ||
                   src.memory != phi->dest[0].memory ||
                   src.size != phi->dest[0].size ||
                   src.channels_m1 != phi->dest[0].channels_m1 ||
                   src.abs || src.neg) {
                  trivial = false;
                  break;
               }
               if (agx_is_equiv(src, phi->dest[0]) || agx_is_equiv(src, same))
                  continue;
               if (!agx_is_null(same)) {
                  trivial = false;
                  break;
               }
               same = src;
            }
            if (trivial && !agx_is_null(same)) {
               replacement[phi->dest[0].value] = same;
               agx_remove_instruction(phi);
               progress = true;
               changed = true;
               continue;
            }

            bool found;
            struct set_entry *entry =
               _mesa_set_search_or_add(phi_set, phi, &found);
            if (found) {
               agx_instr *match = (agx_instr *)entry->key;
               replacement[phi->dest[0].value] = match->dest[0];
               agx_remove_instruction(phi);
               progress = true;
               changed = true;
            }
         }
      }

      if (!progress)
         break;
   }

   if (changed) {
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_src(I, s) {
            if (!agx_is_null(replacement[I->src[s].value])) {
               agx_replace_src(I, s, resolve_phi_repl(replacement, I->src[s]));
            }
         }
      }
   }

   if (replacement != stack_replacement)
      free(replacement);
   _mesa_set_destroy(phi_set, NULL);
   return changed;
}
