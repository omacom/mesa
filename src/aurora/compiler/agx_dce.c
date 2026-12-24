/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"
#include "aurora/lib/agx_chip.h"

static bool
agx_vector_load_allows_sparse_mask(enum agx_opcode op)
{
   return op == AGX_OPCODE_TEXTURE_SAMPLE ||
          op == AGX_OPCODE_TEXTURE_LOAD ||
          op == AGX_OPCODE_IMAGE_LOAD;
}

static bool
agx_vector_load_can_narrow(const agx_context *ctx, const agx_instr *I,
                           unsigned alloc)
{
   if (I->agx3_tex_coord_stage || I->agx3_tex_coord_start)
      return false;

   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].value >= alloc)
      return false;

   if (I->mask == 0 || (I->mask & ~15u))
      return false;

   unsigned n_ch = util_bitcount(I->mask);
   if (n_ch < 2 || agx_channels(I->dest[0]) != n_ch)
      return false;

   if (!agx_vector_load_allows_sparse_mask(I->op) &&
       I->mask != BITFIELD_MASK(n_ch))
      return false;

   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
      if (I->coherent || I->memory_is_packed)
         return false;
      if (I->format != AGX_FORMAT_I8 && I->format != AGX_FORMAT_I16 &&
          I->format != AGX_FORMAT_F16 && I->format != AGX_FORMAT_I32)
         return false;
      return I->dest[0].size == AGX_SIZE_16 || I->dest[0].size == AGX_SIZE_32;

   case AGX_OPCODE_LOCAL_LOAD:
      if (I->memory_is_packed)
         return false;
      if (I->format != AGX_FORMAT_I8 && I->format != AGX_FORMAT_I16 &&
          I->format != AGX_FORMAT_F16 && I->format != AGX_FORMAT_I32)
         return false;
      return I->dest[0].size == AGX_SIZE_16 || I->dest[0].size == AGX_SIZE_32;

   case AGX_OPCODE_TEXTURE_SAMPLE:
      if (!ctx->key)
         return false;
      if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B &&
          !(ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
            !agx_is_g18g(&ctx->key->dev)))
         return false;
      if (I->sparse || I->query_lod || I->shadow ||
          I->gather != AGX_GATHER_NONE)
         return false;
      return I->dest[0].size == AGX_SIZE_32;

   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      /* AGX3B supports all 1..15 result masks on texture/image loads; AGX3C
       * fetch encoding restricts non-15 masks and indexed fetches. */
      if (!ctx->key || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B)
         return false;
      if (I->sparse || I->query_lod || I->shadow ||
          I->gather != AGX_GATHER_NONE)
         return false;
      return I->dest[0].size == AGX_SIZE_32;

   default:
      return false;
   }
}

/*
 * When partial DCE has nulled dead destinations of SPLIT instructions fed by
 * a narrowable vector load:
 * - For contiguous-mask loads (device_load, local_load), trim dead trailing
 *   channels (e.g. xyzw -> xyz/xy/x).
 * - For texture/image loads (AGX3 texture_sample, AGX3B texture_load/image_load),
 *   compact any dead leading, internal, or trailing channels into the exact
 *   4-bit hardware channel mask (e.g. xyzw -> .w / .gb / .rb / .ba), because
 *   the sampler packs masked components contiguously into dest[0].
 *
 * Shrinking both the load destination and its SPLITs avoids allocating GPRs
 * (including scarce low-128 texture GPRs on AGX3B) for unread components.
 */
static void
agx_narrow_dead_vector_loads(agx_context *ctx)
{
   if (ctx->alloc == 0)
      return;

   agx_instr *stack_loads[1024];
   uint8_t stack_live_bits[1024];
   bool stack_ineligible[1024];
   agx_instr **loads = NULL;
   uint8_t *live_bits = NULL;
   bool *ineligible = NULL;
   unsigned n_cands = 0;

   agx_foreach_instr_global(ctx, I) {
      if (!agx_vector_load_can_narrow(ctx, I, ctx->alloc))
         continue;

      if (!loads) {
         if (ctx->alloc <= ARRAY_SIZE(stack_loads)) {
            memset(stack_loads, 0, ctx->alloc * sizeof(*loads));
            memset(stack_live_bits, 0, ctx->alloc * sizeof(*live_bits));
            memset(stack_ineligible, 0, ctx->alloc * sizeof(*ineligible));
            loads = stack_loads;
            live_bits = stack_live_bits;
            ineligible = stack_ineligible;
         } else {
            loads = calloc(ctx->alloc, sizeof(*loads));
            live_bits = calloc(ctx->alloc, sizeof(*live_bits));
            ineligible = calloc(ctx->alloc, sizeof(*ineligible));
            if (!loads || !live_bits || !ineligible) {
               free(loads);
               free(live_bits);
               free(ineligible);
               return;
            }
         }
      }

      loads[I->dest[0].value] = I;
      n_cands++;
   }

   if (n_cands == 0)
      return;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s) {
         unsigned v = I->src[s].value;
         if (v >= ctx->alloc || !loads[v] || ineligible[v])
            continue;

         agx_instr *ld = loads[v];
         unsigned n_ch = agx_channels(ld->dest[0]);

         if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs != 1 || s != 0 ||
             I->nr_dests != n_ch || I->src[0].size != ld->dest[0].size ||
             agx_channels(I->src[0]) != n_ch) {
            ineligible[v] = true;
            continue;
         }

         uint8_t mask = 0;
         bool ok = true;
         agx_foreach_dest(I, d) {
            if (I->dest[d].type == AGX_INDEX_NULL)
               continue;
            if (I->dest[d].type != AGX_INDEX_NORMAL ||
                I->dest[d].size != ld->dest[0].size ||
                agx_channels(I->dest[d]) != 1) {
               ok = false;
               break;
            }
            mask |= BITFIELD_BIT(d);
         }

         if (!ok) {
            ineligible[v] = true;
            continue;
         }

         live_bits[v] |= mask;
      }
   }

   bool any_narrowed = false;
   for (unsigned v = 0; v < ctx->alloc; ++v) {
      agx_instr *ld = loads[v];
      if (!ld || ineligible[v])
         continue;

      unsigned n_ch = agx_channels(ld->dest[0]);
      uint8_t bits = live_bits[v];
      if (!bits) {
         ineligible[v] = true;
         continue;
      }

      uint8_t keep;
      unsigned new_n;
      unsigned new_mask = 0;
      if (agx_vector_load_allows_sparse_mask(ld->op)) {
         keep = bits;
         new_n = util_bitcount(keep);
         unsigned packed = 0;
         for (unsigned ch = 0; ch < 4; ++ch) {
            if (!(ld->mask & BITFIELD_BIT(ch)))
               continue;
            if (keep & BITFIELD_BIT(packed))
               new_mask |= BITFIELD_BIT(ch);
            packed++;
         }
      } else {
         new_n = util_last_bit(bits);
         keep = BITFIELD_MASK(new_n);
         new_mask = keep;
      }

      if (new_n >= 1 && new_n < n_ch) {
         ld->mask = new_mask;
         ld->dest[0].channels_m1 = new_n - 1;
         live_bits[v] = keep;
         any_narrowed = true;
      } else {
         ineligible[v] = true;
      }
   }

   if (any_narrowed) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs != 1 ||
             I->src[0].type != AGX_INDEX_NORMAL)
            continue;

         unsigned v = I->src[0].value;
         if (v >= ctx->alloc || !loads[v] || ineligible[v])
            continue;

         uint8_t keep = live_bits[v];
         unsigned out_d = 0;
         for (unsigned d = 0; d < I->nr_dests; ++d) {
            if (keep & BITFIELD_BIT(d))
               I->dest[out_d++] = I->dest[d];
         }
         assert(out_d == (unsigned)util_bitcount(keep));
         I->nr_dests = out_d;
         I->src[0].channels_m1 = out_d - 1;
      }
   }

   if (loads != stack_loads) {
      free(loads);
      free(live_bits);
      free(ineligible);
   }
}

/**
 * SSA-based scalar dead code elimination.
 * This pass assumes that no loop header phis are dead.
 */
void
agx_dce(agx_context *ctx, bool partial)
{
   enum { STACK_BITS = 4096 };
   BITSET_DECLARE(stack_seen, STACK_BITS);
   const bool on_stack = ctx->alloc <= STACK_BITS;
   BITSET_WORD *seen;
   if (on_stack) {
      memset(stack_seen, 0, BITSET_BYTES(ctx->alloc));
      seen = stack_seen;
   } else {
      seen = BITSET_CALLOC(ctx->alloc);
   }

   agx_foreach_block(ctx, block) {
      if (block->loop_header) {
         agx_foreach_phi_in_block(block, I) {
            agx_foreach_ssa_src(I, s) {
               BITSET_SET(seen, I->src[s].value);
            }
         }
      }
   }

   bool has_null_split = false;

   agx_foreach_block_rev(ctx, block) {
      agx_foreach_instr_in_block_safe_rev(block, I) {
         if (block->loop_header && I->op == AGX_OPCODE_PHI)
            break;

         /* RT-completion loads wait for a traversal producer even when their
          * byte result is unread. Ordinary dead SCS metadata loads remain
          * removable. Keep a real destination, as the native load writes it. */
         const bool rt_completion =
            (I->op == AGX_OPCODE_SCS_LOAD_REGISTER_INDEXED_AGX3 ||
             I->op == AGX_OPCODE_SCS_LOAD_REGISTER_BASE_AGX3) &&
            I->scs_rt_completion;
         bool needed = false;

         agx_foreach_ssa_dest(I, d) {
            /* Eliminate destinations that are never read, as RA needs to
             * handle them specially. Visible only for instructions that write
             * multiple destinations (splits) or that write a destination but
             * cannot be DCE'd (atomics).
             */
            if (BITSET_TEST(seen, I->dest[d].value)) {
               needed = true;
            } else if (partial && I->op != AGX_OPCODE_ENTER_QUERY_M5 &&
                       !rt_completion) {
               /* The M5 query entry always writes its result register, so
                * it must keep a real destination even when it is unread.
                */
               I->dest[d] = agx_null();
            }
         }

         if (!needed && agx_opcodes_info[I->op].can_eliminate &&
             !I->agx3_tex_coord_stage && !rt_completion) {
            agx_remove_instruction(I);
         } else {
            if (partial && I->op == AGX_OPCODE_SPLIT && I->nr_dests > 1 &&
                !has_null_split) {
               agx_foreach_dest(I, d) {
                  if (I->dest[d].type == AGX_INDEX_NULL) {
                     has_null_split = true;
                     break;
                  }
               }
            }

            agx_foreach_ssa_src(I, s) {
               BITSET_SET(seen, I->src[s].value);
            }
         }
      }
   }

   if (!on_stack)
      free(seen);

   if (partial && has_null_split)
      agx_narrow_dead_vector_loads(ctx);
}
