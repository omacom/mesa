/*
 * Copyright 2024 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/bitset.h"
#include "util/half_float.h"
#include "util/u_debug.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_opcodes.h"

static bool
has_compactable_f32_imm(agx_context *ctx)
{
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].size == AGX_SIZE_32) {
         uint16_t compact = _mesa_float_to_half(uif(I->imm));
         if (I->imm == fui(_mesa_half_to_float(compact)))
            return true;
      }
   }
   return false;
}

/*
 * AGX can convert 16-bit sources to 32-bit for free, so it's beneficial to
 * compact 32-bit constants down to 16-bit when doing so is lossless. This
 * reduces register pressure (GPR or uniform, depending on whether the constant
 * is promoted).
 */
void
agx_opt_compact_constants(agx_context *ctx)
{
   if (ctx->alloc == 0 || !has_compactable_f32_imm(ctx))
      return;

   /* TODO: Handle ints too */
   enum { STACK_BITS = 4096 };
   BITSET_DECLARE(stack_float, STACK_BITS);
   BITSET_DECLARE(stack_other, STACK_BITS);
   BITSET_DECLARE(stack_wide, STACK_BITS);
   BITSET_DECLARE(stack_replaced, STACK_BITS);
   const bool on_stack = ctx->alloc <= STACK_BITS;
   BITSET_WORD *src_float, *src_other, *src_wide, *replaced;
   if (on_stack) {
      const size_t bytes = BITSET_BYTES(ctx->alloc);
      memset(stack_float, 0, bytes);
      memset(stack_other, 0, bytes);
      memset(stack_wide, 0, bytes);
      memset(stack_replaced, 0, bytes);
      src_float = stack_float;
      src_other = stack_other;
      src_wide = stack_wide;
      replaced = stack_replaced;
   } else {
      src_float = BITSET_CALLOC(ctx->alloc);
      src_other = BITSET_CALLOC(ctx->alloc);
      src_wide = BITSET_CALLOC(ctx->alloc);
      replaced = BITSET_CALLOC(ctx->alloc);
   }

   /* An AGX3 f32 add takes at most one half register, so a constant added to
    * a half in an f32 add must stay 32-bit. */
   const bool agx3 = ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding);

   /* Analyze the types that we read constants as */
   agx_foreach_instr_global(ctx, I) {
      const bool wide_float_op =
         agx3 && (I->op == AGX_OPCODE_FLTNORM_AGX3 ||
                  I->op == AGX_OPCODE_PACK_RGB10A2_AGX3 ||
                  (I->op == AGX_OPCODE_SRSQRT && I->nr_srcs == 1 &&
                   (I->src[0].abs || I->src[0].neg)));

      agx_foreach_ssa_src(I, s) {
         const bool half_pair =
            agx3 && I->op == AGX_OPCODE_FADD && I->nr_srcs == 2 &&
            I->dest[0].size == AGX_SIZE_32 && s < 2 &&
            I->src[1 - s].type == AGX_INDEX_NORMAL &&
            I->src[1 - s].size == AGX_SIZE_16;

         if (agx_is_float_src(I, s) && !half_pair) {
            BITSET_SET(src_float, I->src[s].value);
            if (wide_float_op)
               BITSET_SET(src_wide, I->src[s].value);
         } else
            BITSET_SET(src_other, I->src[s].value);
      }
   }

   bool any_replaced = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->dest[0].size == AGX_SIZE_32) {
         unsigned v = I->dest[0].value;

         if (BITSET_TEST(src_float, v) && !BITSET_TEST(src_other, v) &&
             !BITSET_TEST(src_wide, v)) {
            /* Try to compact to f16 */
            uint16_t compact = _mesa_float_to_half(uif(I->imm));

            if (I->imm == fui(_mesa_half_to_float(compact))) {
               I->dest[0].size = AGX_SIZE_16;
               I->imm = compact;
               BITSET_SET(replaced, v);
               any_replaced = true;
            }
         }
      }
   }

   if (any_replaced) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_MOV_IMM)
            continue;
         agx_foreach_ssa_src(I, s) {
            if (BITSET_TEST(replaced, I->src[s].value))
               I->src[s].size = AGX_SIZE_16;
         }
      }
   }

   if (!on_stack) {
      free(replaced);
      free(src_wide);
      free(src_float);
      free(src_other);
   }
}
