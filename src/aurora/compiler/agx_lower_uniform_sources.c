/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */
#include "agx_builder.h"
#include "util/half_float.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "util/u_debug.h"
#include "agx3_uniform_integer_instr.h"
#include "util/u_debug.h"
#include "agx3_uniform_alu.h"
#include "agx3_isel_core.h"
#include "agx3_alu_core.h"

/* The opcode alone cannot distinguish a shift from a bitfield operation.
 * Use the same check for prospective constants, SSA and physical operands.
 * Keep constant programs on their separate uniform-destination path. */
bool
agx3b_uniform_shift_instruction(const agx_context *ctx, const agx_instr *I,
                               bool post_ra, struct agx3b_uniform_shift *out)
{
   const bool asr = I->op == AGX_OPCODE_ASR;
   if ((!asr && I->op != AGX_OPCODE_BFI && I->op != AGX_OPCODE_BFEIL) ||
       ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       I->nr_dests != 1 || I->nr_srcs != (asr ? 2 : 3) ||
       I->saturate || I->imm != 0)
      return false;

   /* bfi_mask aliases imm. A pure logical shift also needs a zero base. */
   if (!asr && (I->src[0].type != AGX_INDEX_IMMEDIATE || I->src[0].value))
      return false;

   const unsigned first = asr ? 0 : 1;
   const agx_index dest = I->dest[0];
   const agx_index value = I->src[first], count = I->src[first + 1];
   const enum agx_index_type reg = post_ra ? AGX_INDEX_REGISTER : AGX_INDEX_NORMAL;
   if (dest.type != reg || dest.memory || dest.abs || dest.neg || dest.discard ||
       agx_channels(dest) != 1 ||
       (dest.size != AGX_SIZE_16 && dest.size != AGX_SIZE_32) ||
       value.size != dest.size || value.type == AGX_INDEX_IMMEDIATE ||
       (count.size != AGX_SIZE_16 && count.size != AGX_SIZE_32) ||
       (value.type != AGX_INDEX_UNIFORM && count.type != AGX_INDEX_UNIFORM))
      return false;

   agx_foreach_src(I, s) {
      const agx_index x = I->src[s];
      if (x.memory || x.abs || x.neg || agx_channels(x) != 1 ||
          (x.cache && x.discard) || (post_ra && x.kill))
         return false;
      if (x.type != reg &&
          ((x.type != AGX_INDEX_UNIFORM && x.type != AGX_INDEX_IMMEDIATE) ||
           x.cache || x.discard || x.kill))
         return false;
   }

   const struct agx3b_uniform_shift d = {
      .mnemonic = asr ? AGX3_MN_sra :
                  I->op == AGX_OPCODE_BFI ? AGX3_MN_sll : AGX3_MN_srl,
      .half = dest.size == AGX_SIZE_16,
      .count_half = count.type != AGX_INDEX_IMMEDIATE && count.size == AGX_SIZE_16,
      .dest_cache = dest.cache,
      .dest = post_ra ? dest.value : 0,
      .value = post_ra || value.type != reg ? value.value : 0,
      .count = post_ra || count.type != reg ? count.value : 0,
      .value_kind = value.type == reg ? AGX3B_SHIFT_REG : AGX3B_SHIFT_UNIFORM,
      .count_kind = count.type == reg ? AGX3B_SHIFT_REG :
                    count.type == AGX_INDEX_IMMEDIATE ? AGX3B_SHIFT_IMM :
                                                       AGX3B_SHIFT_UNIFORM,
      .value_hint = value.cache ? AGX3_ALU_HINT_CACHE :
                    value.discard ? AGX3_ALU_HINT_DISCARD : AGX3_ALU_HINT_NONE,
      .count_hint = count.cache ? AGX3_ALU_HINT_CACHE :
                    count.discard ? AGX3_ALU_HINT_DISCARD : AGX3_ALU_HINT_NONE,
   };
   if (!agx3b_uniform_shift_valid(&d))
      return false;
   if (out)
      *out = d;
   return true;
}

bool
agx3b_is_unary_float_op(enum agx_opcode op)
{
   switch (op) {
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SINC_AGX3:
      return true;
   default:
      return false;
   }
}

bool
agx3b_uniform_unary_float_instruction(const agx_context *ctx,
                                      const agx_instr *I, bool post_ra,
                                      enum agx3b_unary_float_op *out_op)
{
   if (!ctx->key || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->is_preamble || I->nr_dests != 1 || I->nr_srcs != 1 || I->saturate)
      return false;

   enum agx3b_unary_float_op uop;
   switch (I->op) {
   case AGX_OPCODE_ROUNDEVEN:
      uop = AGX3B_UNARY_ROUNDEVEN;
      break;
   case AGX_OPCODE_TRUNC:
      uop = AGX3B_UNARY_TRUNC;
      break;
   case AGX_OPCODE_CEIL:
      uop = AGX3B_UNARY_CEIL;
      break;
   case AGX_OPCODE_FLOOR:
      uop = AGX3B_UNARY_FLOOR;
      break;
   case AGX_OPCODE_RCP:
      uop = AGX3B_UNARY_RCP;
      break;
   case AGX_OPCODE_RSQRT:
      uop = AGX3B_UNARY_RSQRT;
      break;
   case AGX_OPCODE_SRSQRT:
      uop = AGX3B_UNARY_SQRT_STEP;
      break;
   case AGX_OPCODE_LOG2:
      uop = AGX3B_UNARY_LOG2;
      break;
   case AGX_OPCODE_EXP2:
      uop = AGX3B_UNARY_EXP2;
      break;
   case AGX_OPCODE_SINC_AGX3:
      uop = AGX3B_UNARY_SINC;
      break;
   default:
      return false;
   }

   const agx_index dest = I->dest[0], src = I->src[0];
   if ((dest.type != AGX_INDEX_REGISTER &&
        (post_ra || dest.type != AGX_INDEX_NORMAL)) ||
       dest.memory || dest.abs || dest.neg || dest.discard ||
       agx_channels(dest) != 1 ||
       (dest.size != AGX_SIZE_16 && dest.size != AGX_SIZE_32))
      return false;

   if (post_ra &&
       (dest.value >= 192 || (dest.size == AGX_SIZE_32 && (dest.value & 1))))
      return false;

   if (src.type != AGX_INDEX_UNIFORM || src.memory || src.cache ||
       src.discard || src.kill || agx_channels(src) != 1 || src.value >= 512 ||
       (src.size != AGX_SIZE_16 &&
        !(src.size == AGX_SIZE_32 && !(src.value & 1))))
      return false;

   const bool dest_half = dest.size == AGX_SIZE_16;
   const bool src_half = src.size == AGX_SIZE_16;
   switch (uop) {
   case AGX3B_UNARY_ROUNDEVEN:
   case AGX3B_UNARY_TRUNC:
   case AGX3B_UNARY_CEIL:
   case AGX3B_UNARY_FLOOR:
   case AGX3B_UNARY_RSQRT:
      if (dest_half != src_half || (src_half && (src.abs || src.neg)))
         return false;
      break;
   case AGX3B_UNARY_EXP2:
      if (dest_half != src_half || (src_half && src.abs))
         return false;
      break;
   case AGX3B_UNARY_SQRT_STEP:
      if (dest_half || (src_half && (src.abs || src.neg)))
         return false;
      break;
   case AGX3B_UNARY_SINC:
      if (dest_half || src_half)
         return false;
      break;
   case AGX3B_UNARY_RCP:
   case AGX3B_UNARY_LOG2:
      break;
   }

   if (out_op)
      *out_op = uop;
   return true;
}

/*
 * Not all instructions can take uniforms. Memory instructions can take
 * uniforms for their base source. Most forms use the lower half of the
 * uniform file; M5 device loads also accept aligned bases in the upper half.
 *
 * This pass lowers invalid uniforms.
 */
bool
agx_instr_accepts_uniform(enum agx_isa_encoding encoding, enum agx_opcode op,
                          unsigned src_index, unsigned value,
                          enum agx_size size)
{
   /* Some instructions only seem able to access uniforms in the low half */
   bool high = value >= 256;

   /* ALU cannot access 64-bit uniforms */
   bool is_64 = size == AGX_SIZE_64;
   /* AGX3B device loads, device stores, and global atomics (and AGX3C device
    * loads) address four-half-aligned uniform bases across the full 0..508
    * range (agx3b_tables.txt: lddev/stdev f32=0..508, atomicdev f46=0..508).
    * A pointer packed at a two-half boundary must be copied to a GPR pair. */
   const bool agx3_high_mem_base =
      size == AGX_SIZE_64 && value <= 508 &&
      ((encoding == AGX_ISA_ENCODING_AGX3B &&
        (op == AGX_OPCODE_DEVICE_LOAD || op == AGX_OPCODE_DEVICE_STORE ||
         op == AGX_OPCODE_ATOMIC)) ||
       (encoding == AGX_ISA_ENCODING_AGX3C &&
        op == AGX_OPCODE_DEVICE_LOAD));
   bool memory_base = (!high || agx3_high_mem_base) &&
      (encoding == AGX_ISA_ENCODING_AGX2 || !(value & 3));

   switch (op) {
   case AGX_OPCODE_FCMPSEL:
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return src_index < 4 && value < 512 &&
                (size == AGX_SIZE_16 || (size == AGX_SIZE_32 && !(value & 1)));
      return encoding == AGX_ISA_ENCODING_AGX2 && !is_64;
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return size == AGX_SIZE_16 && value < 512 &&
                src_index < (op == AGX_OPCODE_HFMA ? 3 : 2);
      return encoding == AGX_ISA_ENCODING_AGX2 && !is_64;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
      /* Apple G17P/G16G arithmetic reads aligned f32 uniforms directly.
       * The instruction-level check below retains copies for mixed widths. */
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return (size == AGX_SIZE_16 ||
                 (size == AGX_SIZE_32 && !(value & 1))) &&
                value < 512 && src_index < (op == AGX_OPCODE_FFMA ? 3 : 2);
      return encoding == AGX_ISA_ENCODING_AGX2 && !is_64;
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
      /* AGX3B unary float ops (f32rint/f32rcp/f32rsqrt/f32sqrtstep/f32log2/
       * f32exp2) read directly from the 9-bit uniform file (f25=3, f19=0..511;
       * aligned even u0..u510 for f32). Instruction-level width/modifier rules
       * are enforced by agx3b_uniform_unary_float_instruction(). */
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return src_index == 0 && value < 512 &&
                (size == AGX_SIZE_16 || (size == AGX_SIZE_32 && !(value & 1)));
      return encoding == AGX_ISA_ENCODING_AGX2 && !is_64;
   case AGX_OPCODE_SINC_AGX3:
      return encoding == AGX_ISA_ENCODING_AGX3B && src_index == 0 &&
             size == AGX_SIZE_32 && !(value & 1) && value < 512;
   case AGX_OPCODE_FLTNORM_AGX3:
      /* G17P colour packing has native uniform operands in both lanes.
       * Preserve aligned float32 sources instead of allocating temporary
       * GPRs and copying the constant buffer before every pack. */
      return encoding == AGX_ISA_ENCODING_AGX3B && src_index < 2 &&
             size == AGX_SIZE_32 && value < 512 && !(value & 1);
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_TEXTURE_LOAD:
      /* AGX3B and AGX3C texel fetches read texture handles directly from
       * aligned low-file 64-bit uniforms (SMP kind 3), without per-lane copies. */
      if ((encoding == AGX_ISA_ENCODING_AGX3B ||
           encoding == AGX_ISA_ENCODING_AGX3C) &&
          op == AGX_OPCODE_TEXTURE_LOAD && src_index == 3)
         return !high && !(value & 3) && value <= 252 && size == AGX_SIZE_64;
      /* G17P publishes a dynamic integer LOD through PACK_SMPIR from a GPR;
       * there is no witnessed uniform-file source for that operand.  Keep
       * the heap in uniforms, but materialize the LOD into a register. */
      assert(!(src_index == 2 && high) && "texture heap always low");
      return !high &&
             (src_index == 2 ||
              (encoding == AGX_ISA_ENCODING_AGX2 && src_index == 1));
   case AGX_OPCODE_TEXTURE_SAMPLE:
      /* The texture (3) and sampler (4)
       * index operands read the uniform file directly, as Apple's G17P
       * argument-buffer fragments do (kind 3, u12/u16). Keep Apple's
       * four-half alignment and the encoder's low-file range. */
      if (encoding == AGX_ISA_ENCODING_AGX3B &&
          (src_index == 3 || src_index == 4))
         return !high && !(value & 3) && value <= 252 &&
                (size == AGX_SIZE_64 || size == AGX_SIZE_32);
      /* G17P's LOD operand is an immediate level or a packed GPR value, not a
       * uniform-file operand. Source 2 is still the bindless texture heap. */
      assert(!(src_index == 2 && high) && "texture heap always low");
      return !high && (src_index == 2 ||
                       (encoding == AGX_ISA_ENCODING_AGX2 && src_index == 1));

   case AGX_OPCODE_TEX_STATE_STORE:
   case AGX_OPCODE_SAMPLER_STATE_STORE:
      assert(!high && "texture heap always low");
      return !high && src_index == 0;

   case AGX_OPCODE_INTERSECT_RAY_GEN1:
      return encoding == AGX_ISA_ENCODING_AGX3B && src_index < 2 &&
             !high && !(value & 1) && value <= 508 && size == AGX_SIZE_64;
   case AGX_OPCODE_INTERSECT_RAY_M5:
      return encoding == AGX_ISA_ENCODING_AGX3C && src_index == 1 &&
             size == AGX_SIZE_64 && !(value & 1) && value < 512;
   case AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3:
   case AGX_OPCODE_SCS_STORE_UNIFORM_INDEXED_AGX3:
      return (encoding == AGX_ISA_ENCODING_AGX3C ||
              (encoding == AGX_ISA_ENCODING_AGX3B && !high)) &&
             src_index == (op == AGX_OPCODE_SCS_LOAD_UNIFORM_INDEXED_AGX3 ? 0 : 1) &&
             size == AGX_SIZE_64 && !(value & 1) && value < 512;
   case AGX_OPCODE_DEVICE_LOAD:
      return src_index == 0 && memory_base;
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_ATOMIC:
      return src_index == 1 && memory_base;
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
      /* AGX3 threadgroup accesses with a promoted-constant uniform base
       * silently miss on G16G once the shader carries many of them
       * (tools/shared-atomic-probe.c mode 4: a 145-word shared struct copy
       * left every result untouched; AGX_MESA_DEBUG=nopromote passes). The
       * only witnessed uniform base is u4 in one small kernel, so keep
       * threadgroup bases in GPRs on AGX3B and let this pass copy them.
       * AGX3C still uses the fixed u8 base and has no grounded half-uniform
       * copy; retain that existing encoding's local-memory contract. */
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return false;
      return src_index == (op == AGX_OPCODE_LOCAL_LOAD ? 0 : 1);
   case AGX_OPCODE_IMAGE_WRITE:
      return src_index == 3;
   case AGX_OPCODE_BLOCK_IMAGE_STORE:
      /* AGX3B compute block stores read their PBE heap from a uniform, as
       * image writes do. */
      if (encoding == AGX_ISA_ENCODING_AGX3B)
         return src_index == 0 && is_64 && memory_base;
      return false;
   case AGX_OPCODE_ST_VARY:
      /* G17P's vertex output store reads a 16-bit index from the uniform
       * file (agx3_vary_uvsw_uniform_index) and can stage an aligned 32-bit
       * uniform value directly via agx3_stage_copy_uniform(). */
      if (encoding != AGX_ISA_ENCODING_AGX3B)
         return false;
      if (src_index == 0)
         return size == AGX_SIZE_16;
      return src_index == 1 && size == AGX_SIZE_32 && !(value & 1) &&
             value < 512;
   case AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3:
      /* AGX3B scalar texture publications can stage aligned 32-bit uniforms
       * directly via agx3_stage_copy_uniform(). */
      return encoding == AGX_ISA_ENCODING_AGX3B && size == AGX_SIZE_32 &&
             !(value & 1) && value < 512;
   case AGX_OPCODE_ZS_EMIT:
   case AGX_OPCODE_ZS_EMIT_AGX3:
   case AGX_OPCODE_ST_TILE:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_UNIFORM_STORE:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_ITER:
   case AGX_OPCODE_ITERPROJ:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
      return false;
   case AGX_OPCODE_EXPORT:
      /* Register allocation copies an export's uniform source into its
       * output register. AGX3 grounds that copy only for whole words; a
       * half uniform (a 16-bit constant such as a stencil reference) has no
       * witnessed uniform-to-half copy, so it is split from its aligned word
       * below, ahead of the export run. */
      return !(encoding == AGX_ISA_ENCODING_AGX3B && size == AGX_SIZE_16);
   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_WHILE_FCMP:
   case AGX_OPCODE_BREAK_IF_FCMP:
      if (encoding == AGX_ISA_ENCODING_AGX2)
         return !is_64;
      return encoding == AGX_ISA_ENCODING_AGX3B &&
             src_index == 1 && size == AGX_SIZE_32 && !(value & 1) &&
             value < 512;
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BREAK_IF_ICMP:
      /* AGX2 control-flow compares read 32-bit uniforms in either operand,
       * as they always have upstream. */
      if (encoding == AGX_ISA_ENCODING_AGX2)
         return !is_64;

      /* Apple's G17P loop
       * test compares a GPR with an aligned 32-bit uniform in one icmp
       * (the uniform's half index in f18, operand class f24 = 3), so
       * keep the uniform as the second operand instead of copying it into
       * a GPR on every iteration. */
      return agx_isa_is_agx3(encoding) &&
             src_index == 1 && size == AGX_SIZE_32 && !(value & 1) &&
             value < (encoding == AGX_ISA_ENCODING_AGX3B ? 512 : 256);
   case AGX_OPCODE_PHI:
      /* We would fail validation otherwise */
      return true;
   default:
      /* Keep copies for operands not yet supported by the AGX3 packer.
       * This is a compiler limitation, not an ISA-wide uniform restriction. */
      if (encoding != AGX_ISA_ENCODING_AGX2)
         return false;

      return !is_64;
   }
}

/*
 * SMP texture/sampler descriptor operands kept in the uniform file
 * (AGX_G17P_TEX_UNIFORM_OPERANDS, or the vertex-only qualification) are
 * restricted to the operand-kind pairs Apple's G17P compiler emits:
 * uniform/uniform and, outside cube sampling, a uniform texture with an
 * immediate sampler (native corpus: f103/f132 = 3/3 and 3/1 only, never a
 * register beside a uniform). Cube pairs are grounded only as same-kind pairs
 * (agx3_tex_core.c). Returns true when `texture`/`sampler`, as they would be
 * encoded, contain a retained uniform in any other pairing.
 */
static bool
agx_tex_uniform_stays(const agx_context *ctx, agx_index src, unsigned s)
{
   return src.type == AGX_INDEX_UNIFORM &&
          agx_instr_accepts_uniform(ctx->key->dev.encoding,
                                    AGX_OPCODE_TEXTURE_SAMPLE, s, src.value,
                                    src.size);
}

bool
agx3_tex_uniform_pair_unwitnessed(const agx_context *ctx, const agx_instr *I,
                                  agx_index texture, agx_index sampler)
{
   if (!ctx->key || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       I->op != AGX_OPCODE_TEXTURE_SAMPLE)
      return false;
   const agx_index src[2] = {texture, sampler};
   enum agx_index_type kind[2];
   bool any_uniform = false;
   for (unsigned j = 0; j < 2; ++j) {
      const bool stays = agx_tex_uniform_stays(ctx, src[j], 3 + j);
      kind[j] = stays ? AGX_INDEX_UNIFORM :
                src[j].type == AGX_INDEX_IMMEDIATE ? AGX_INDEX_IMMEDIATE :
                                                     AGX_INDEX_NORMAL;
      any_uniform |= stays;
   }
   const bool cube = I->dim == AGX_DIM_CUBE || I->dim == AGX_DIM_CUBE_ARRAY;
   const bool witnessed =
      kind[0] == kind[1] ||
      (!cube && kind[0] == AGX_INDEX_UNIFORM &&
       kind[1] == AGX_INDEX_IMMEDIATE);
   return any_uniform && !witnessed;
}

/*
 * Cancel double negation on float products and keep negation on a register
 * multiplicand when paired with an f32 uniform: -u * x == u * -x exactly.
 */
static agx_instr *
agx3_move_uniform_negation(agx_instr *I)
{
   if (I->op == AGX_OPCODE_FMUL || I->op == AGX_OPCODE_FFMA) {
      if (I->src[0].neg && I->src[1].neg) {
         I->src[0].neg = false;
         I->src[1].neg = false;
      }
      for (unsigned s = 0; s < 2; ++s) {
         agx_index *u = &I->src[s], *x = &I->src[1 - s];
         if (u->type == AGX_INDEX_UNIFORM && u->neg && !u->abs &&
             u->size == AGX_SIZE_32 && x->type == AGX_INDEX_NORMAL &&
             x->size == AGX_SIZE_32) {
            u->neg = false;
            x->neg = !x->neg;
         }
      }
      return I;
   }

   return I;
}

static bool
agx3c_fma_non_imm_src_ok(agx_index x, bool allow_uniform)
{
   return (x.type == AGX_INDEX_NORMAL ||
           (allow_uniform && x.type == AGX_INDEX_UNIFORM)) &&
          !x.memory && agx_channels(x) == 1 &&
          (x.size == AGX_SIZE_32 || x.size == AGX_SIZE_16);
}

static bool
agx3c_fma_plain_imm_ok(agx_index x)
{
   return x.type == AGX_INDEX_IMMEDIATE && !x.abs && !x.neg && !x.memory &&
          x.value <= UINT8_MAX;
}

/* Keep minifloat immediates inline on modified M5 FMA forms that the packer
 * encodes natively (agx3_falu_fma_addend_imm_width_mod,
 * agx3_falu_fma_mul_imm_mod, and agx3_falu_fma_two_imm with multiplier sign
 * folding), and materialize only immediates that have no native modified form.
 */
static void
agx3c_lower_modified_fma_immediates(agx_context *ctx, agx_instr *I,
                                      bool indexed_tps)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       I->op != AGX_OPCODE_FFMA || I->nr_dests != 1 || I->nr_srcs != 3)
      return;

   bool modified = I->saturate;
   agx_foreach_src(I, s)
      modified |= I->src[s].abs || I->src[s].neg;
   if (!modified)
      return;

   /* Keep register assignment stable for indexed TPS. Removing the literal
    * temporaries can keep the address add from retiring the previous TPS
    * generation, leaving LDTPS to require a separate scoreboard carrier. The
    * original saturated register form already used the inline addend. */
   if (indexed_tps && I->saturate && I->dest[0].size == AGX_SIZE_32 &&
       agx3c_fma_plain_imm_ok(I->src[2])) {
      bool plain = true;
      for (unsigned i = 0; i < 2; ++i) {
         const agx_index src = I->src[i];
         plain &= agx3c_fma_non_imm_src_ok(src, false) &&
                  src.size == AGX_SIZE_32 && !src.abs && !src.neg;
      }
      if (plain)
         return;
   }

   const bool dest_ok = !indexed_tps && I->dest[0].type == AGX_INDEX_NORMAL &&
                        !I->dest[0].memory && agx_channels(I->dest[0]) == 1 &&
                        (I->dest[0].size == AGX_SIZE_32 ||
                         I->dest[0].size == AGX_SIZE_16);

   /* Allow uniform operands to coexist with an inline immediate only when no
    * native M5 uniform FMA form could ever accept this instruction (saturate
    * or abs), so we never inhibit uniform FMA promotion (`R*U+U`, `R.neg*U+U`,
    * `R*U-R`, `R*U.neg+imm`) and cause an extra uniform-to-GPR copy. */
   const bool any_abs = I->src[0].abs || I->src[1].abs || I->src[2].abs;
   const bool allow_uniform = I->saturate || any_abs;

   /* 1. Modified register multipliers with a plain minifloat addend
    *    (e.g. `ffma a.neg, b, #1.0` or `ffma.sat a.neg, b, #0.5`):
    *    agx3_falu_fma_addend_imm_width_mod / _narrow_m5 encode all multiplier
    *    abs/neg/width modifiers and saturation directly. */
   if (dest_ok && agx3c_fma_plain_imm_ok(I->src[2]) &&
       agx3c_fma_non_imm_src_ok(I->src[0], allow_uniform) &&
       agx3c_fma_non_imm_src_ok(I->src[1], allow_uniform))
      return;

   /* 2. Exactly one plain minifloat multiplier with non-immediate partner and
    *    addend: agx3_falu_fma_mul_imm_mod / _narrow_m5 encode partner abs/neg
    *    (folding partner neg into the minifloat), addend abs/neg, narrow
    *    widths, and saturation directly. */
   const bool imm0 = I->src[0].type == AGX_INDEX_IMMEDIATE;
   const bool imm1 = I->src[1].type == AGX_INDEX_IMMEDIATE;
   if (dest_ok && imm0 != imm1 && I->src[2].type != AGX_INDEX_IMMEDIATE) {
      const unsigned imm_idx = imm0 ? 0 : 1;
      const unsigned reg_idx = imm_idx ^ 1;
      if (agx3c_fma_plain_imm_ok(I->src[imm_idx]) &&
          agx3c_fma_non_imm_src_ok(I->src[reg_idx], allow_uniform) &&
          agx3c_fma_non_imm_src_ok(I->src[2], allow_uniform))
         return;
   }

   /* 3. Two plain minifloat immediates (one multiplier and the addend):
    *    fold a negated register multiplicand into the minifloat multiplier
    *    ((-a) * k == a * (-k) bitwise), leaving an unmodified two-immediate
    *    FMA when no other modifier remains, or materializing only the
    *    multiplier so the addend stays inline via case 1. */
   if (dest_ok && imm0 != imm1 && agx3c_fma_plain_imm_ok(I->src[2])) {
      const unsigned imm_idx = imm0 ? 0 : 1;
      const unsigned reg_idx = imm_idx ^ 1;
      if (agx3c_fma_plain_imm_ok(I->src[imm_idx]) &&
          agx3c_fma_non_imm_src_ok(I->src[reg_idx], true)) {
         if (I->src[reg_idx].neg) {
            I->src[imm_idx].value ^= 0x80;
            I->src[reg_idx].neg = false;
         }
         if (!I->saturate &&
             (!I->src[reg_idx].abs || !ctx->key->dev.emit_agx3d) &&
             I->dest[0].size == AGX_SIZE_32 &&
             I->src[reg_idx].size == AGX_SIZE_32)
            return;
         if (I->dest[0].size == AGX_SIZE_16 &&
             I->src[reg_idx].size == AGX_SIZE_32)
            return;

         /* Materialize only the multiplier; the addend stays inline. */
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         uint32_t bits = fui(agx_minifloat_decode(I->src[imm_idx].value));
         I->src[imm_idx] = agx_mov_imm(&b, 32, bits);
         return;
      }
   }

   agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
   agx_foreach_src(I, s) {
      const agx_index literal = I->src[s];
      if (literal.type != AGX_INDEX_IMMEDIATE)
         continue;

      uint32_t bits = fui(agx_minifloat_decode(literal.value));
      if (literal.abs)
         bits &= 0x7fffffffu;
      if (literal.neg)
         bits ^= 0x80000000u;
      I->src[s] = agx_mov_imm(&b, 32, bits);
   }
}

/* The direct M5 scalar LOD publisher consumes its half-float source.
 * Final physical divergence disables discard hints, and post-optimizer SSA
 * reuse may differ from the original NIR use count. Pack only those operands
 * that cannot use the consuming publisher, after optimization and before RA. */

static bool
agx3c_exact_lod_immediate(float value, bool explicit_lod, uint8_t *immediate)
{
   if (!isfinite(value) || !agx_minifloat_exact(value) ||
       value * 64.0f < -2048.0f || value * 64.0f > 2047.0f ||
       (explicit_lod && value < 0.0f))
      return false;

   const uint8_t imm = agx_minifloat_encode(value);
   const float decoded = agx_minifloat_decode(imm);
   const int encoded = (int)(decoded * 64.0f);
   /* Reject signed zero or fractions lost by the hardware immediate. */
   if (fui(decoded) != fui(value) ||
       fui((float)encoded / 64.0f) != fui(value))
      return false;

   *immediate = imm;
   return true;
}

/* Recover an exactly representable immediate before live-parameter
 * legalization gives a constant a register lifetime. */
static void
agx3c_fold_constant_lods(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->stage != MESA_SHADER_FRAGMENT || !ctx->alloc)
      return;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->nr_srcs == 6 &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_3D) &&
          !I->shadow && !I->offset && !I->sparse && !I->query_lod &&
          I->gather == AGX_GATHER_NONE &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
          I->src[1].type == AGX_INDEX_NORMAL) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return;

   agx_instr *stack_defs[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   if (!defs)
      return;
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
   }

   agx_foreach_instr_global(ctx, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->nr_srcs != 6 ||
          (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_3D) ||
          I->shadow || I->offset || I->sparse || I->query_lod ||
          I->gather != AGX_GATHER_NONE ||
          (I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
           I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS))
         continue;

      agx_index lod = I->src[1];
      if (lod.type != AGX_INDEX_NORMAL || lod.abs || lod.neg || lod.memory ||
          agx_channels(lod) != 1)
         continue;
      agx_instr *def = defs[lod.value];
      if (I->memory_is_packed) {
         if (!def || def->op != AGX_OPCODE_PACK_SAMPLER_LOD_AGX3 ||
             def->nr_srcs != 1 || lod.size != AGX_SIZE_32)
            continue;
         lod = def->src[0];
         if (lod.type != AGX_INDEX_NORMAL || lod.abs || lod.neg || lod.memory ||
             agx_channels(lod) != 1)
            continue;
         def = defs[lod.value];
      }
      if (!def || def->op != AGX_OPCODE_MOV_IMM ||
          lod.size != AGX_SIZE_16 || def->nr_dests != 1 ||
          def->dest[0].size != AGX_SIZE_16 || def->imm > UINT16_MAX)
         continue;

      uint8_t immediate;
      if (!agx3c_exact_lod_immediate(_mesa_half_to_float(def->imm),
                                      I->lod_mode == AGX_LOD_MODE_LOD_MIN,
                                      &immediate))
         continue;

      I->src[1] = agx_immediate(immediate);
      I->memory_is_packed = false;
   }
   if (defs != stack_defs)
      free(defs);
}

void
agx3_lower_m5_live_scalar_lods(agx_context *ctx)
{
   /* G18G samples through j873's G17G-family sampler
    * (agx3_emit_texture_sample_g17g), which takes a per-lane level or bias
    * only as the 16-bit scalar itself, not as a packed word.
    */
   if (!ctx->key || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       agx_is_g18g(&ctx->key->dev))
      return;

   bool needed = false;
   agx_foreach_instr_global(ctx, I) {
      needed |= I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                (I->nr_srcs == 6 || I->agx3_split_coords) &&
                !I->memory_is_packed &&
                (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_3D) &&
                (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
                 I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS) &&
                I->src[1].type == AGX_INDEX_NORMAL &&
                I->src[1].size == AGX_SIZE_16;
   }
   if (!needed)
      return;

   /* A single static use inside a uniform loop whose LOD is defined outside
    * the loop is still live across the back-edge, so agx_opt_register_cache()
    * cannot mark it discard. Compute SSA liveness so only a killed single-use
    * scalar in uniform control flow retains the direct unpacked path. */
   agx_compute_liveness(ctx);

   const unsigned alloc = ctx->alloc;
   unsigned stack_uses[1024];
   unsigned *uses = alloc <= ARRAY_SIZE(stack_uses)
                       ? stack_uses
                       : calloc(alloc, sizeof(*uses));
   if (!uses)
      return;
   if (uses == stack_uses)
      memset(stack_uses, 0, alloc * sizeof(*uses));
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         uses[I->src[s].value]++;
   }

   agx_index *packed = NULL;
   agx_block **owner = NULL;
   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE ||
          (I->nr_srcs != 6 && !I->agx3_split_coords) ||
          I->memory_is_packed ||
          (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_3D) ||
          (I->lod_mode != AGX_LOD_MODE_LOD_MIN &&
           I->lod_mode != AGX_LOD_MODE_AUTO_LOD_BIAS))
         continue;

      const agx_index lod = I->src[1];
      if (lod.type != AGX_INDEX_NORMAL || lod.size != AGX_SIZE_16 ||
          agx_channels(lod) != 1 ||
          (!v_block->cf_divergent && !ctx->any_quad_divergent_shuffle &&
           uses[lod.value] == 1 && lod.kill))
         continue;

      if (!owner) {
         packed = calloc(alloc, sizeof(*packed));
         owner = calloc(alloc, sizeof(*owner));
      }

      /* Share identical pure producers within this block. Sibling blocks
       * cannot share a producer inserted at a use without dominance proof. */
      if (owner[lod.value] != v_block) {
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         packed[lod.value] = agx_temp(ctx, AGX_SIZE_32);
         agx_pack_sampler_lod_agx3_to(&b, packed[lod.value], lod);
         owner[lod.value] = v_block;
      }
      I->src[1] = packed[lod.value];
      I->memory_is_packed = true;
   }
   free(owner);
   free(packed);
   if (uses != stack_uses)
      free(uses);
}

/* Validate the narrow native M5 FALU forms before retaining uniform
 * operands. The encoder owns the exact source/modifier domain; dummy GPRs
 * suffice here because allocation has not assigned their indices yet. */
static bool
agx3c_native_float_uniform(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->nr_dests != 1 ||
       I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1 ||
       (I->op != AGX_OPCODE_FADD && I->op != AGX_OPCODE_FMUL &&
        I->op != AGX_OPCODE_FFMA))
      return false;
   const bool fma = I->op == AGX_OPCODE_FFMA;
   if (I->nr_srcs != (fma ? 3 : 2))
      return false;
   struct agx3_uniform_float_src src[3] = {0};
   agx_foreach_src(I, s) {
      const agx_index v = I->src[s];
      const bool uniform = v.type == AGX_INDEX_UNIFORM;
      if (v.memory || agx_channels(v) != 1 ||
          (v.type == AGX_INDEX_IMMEDIATE ? v.value > 255
           : v.type != AGX_INDEX_NORMAL && !uniform) ||
          (v.type != AGX_INDEX_IMMEDIATE && v.size != AGX_SIZE_32 &&
           !(uniform && v.size == AGX_SIZE_16)))
         return false;
      src[s] = (struct agx3_uniform_float_src){
         .kind = uniform ? AGX3_FLOAT_UNIFORM
                 : v.type == AGX_INDEX_IMMEDIATE ? AGX3_FLOAT_IMMEDIATE
                                                 : AGX3_FLOAT_REGISTER,
         .value = v.type == AGX_INDEX_NORMAL ? 0 : v.value,
         .abs = v.abs, .neg = v.neg,
         .half = uniform && v.size == AGX_SIZE_16,
      };
   }
   uint8_t out[16], length;
   return agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
      fma ? AGX3_UNIFORM_FMA
          : I->op == AGX_OPCODE_FMUL ? AGX3_UNIFORM_FMUL : AGX3_UNIFORM_FADD,
      0, src, I->saturate, false, 0, out, &length);
}

/*
 * Every native M5 float form with a uniform operand also has a GPR operand,
 * so an operation on uniforms and immediates alone has to copy a uniform. One
 * copy suffices whenever the rest is then a native form: u0 - u1 is R + -U
 * after copying u0, whereas copying u1 would leave U - R, which has none.
 * Mark the uniforms that can stay when one is copied.
 */
static bool
agx3c_float_uniforms_to_keep(const agx_context *ctx, const agx_instr *I,
                          bool keep[3])
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->nr_srcs > 3 ||
       (I->op != AGX_OPCODE_FADD && I->op != AGX_OPCODE_FMUL &&
        I->op != AGX_OPCODE_FFMA))
      return false;

   unsigned uniforms = 0;
   agx_foreach_src(I, s)
      uniforms += I->src[s].type == AGX_INDEX_UNIFORM;
   if (uniforms < 2)
      return false;

   agx_foreach_src(I, s) {
      if (I->src[s].type != AGX_INDEX_UNIFORM)
         continue;

      /* The copy is a register of the uniform's size. The encoder query
       * looks at a register's size and modifiers, not at its index. */
      agx_instr candidate = *I;
      agx_index sources[3];
      memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
      candidate.src = sources;
      sources[s] =
         agx_replace_index(sources[s], agx_get_index(0, I->src[s].size));

      if (agx3c_native_float_uniform(ctx, &candidate)) {
         agx_foreach_src(I, t)
            keep[t] = t != s && I->src[t].type == AGX_INDEX_UNIFORM;
         return true;
      }
   }

   return false;
}

bool
agx3c_float_native_uniform(const agx_context *ctx, const agx_instr *I)
{
   return agx3c_native_float_uniform(ctx, I);
}

bool
agx3c_float_accepts_uniform(const agx_context *ctx, const agx_instr *I,
                              unsigned s, unsigned uniform,
                              enum agx_size size)
{
   if (s >= I->nr_srcs || I->nr_srcs > 3 || uniform >= 512)
      return false;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   candidate.src = sources;
   sources[s] = agx_replace_index(sources[s], agx_uniform(uniform, size));
   return agx3c_native_float_uniform(ctx, &candidate);
}

static bool
agx3b_native_float_uniform(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->is_preamble || I->nr_dests != 1)
      return false;

   const bool half = I->op == AGX_OPCODE_HADD || I->op == AGX_OPCODE_HMUL ||
                     I->op == AGX_OPCODE_HFMA;
   const bool full = I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
                     I->op == AGX_OPCODE_FFMA;
   if (!half && !full)
      return false;

   const bool fma = I->op == AGX_OPCODE_FFMA || I->op == AGX_OPCODE_HFMA;
   const unsigned count = fma ? 3 : 2;
   const enum agx_size size = half ? AGX_SIZE_16 : AGX_SIZE_32;
   if (I->nr_srcs != count || I->dest[0].size != size ||
       agx_channels(I->dest[0]) != 1)
      return false;

   struct agx3_uniform_float_src src[3] = {0};
   for (unsigned s = 0; s < count; ++s) {
      const agx_index v = I->src[s];
      const bool uniform = v.type == AGX_INDEX_UNIFORM;
      const bool allow_half_reg =
         !half && fma && !I->saturate && v.type == AGX_INDEX_NORMAL &&
         v.size == AGX_SIZE_16 && !v.abs && !v.neg;
      if (v.memory || v.kill || agx_channels(v) != 1 ||
          (v.type == AGX_INDEX_IMMEDIATE ? v.value > 255
                                         : (v.type != AGX_INDEX_NORMAL && !uniform)) ||
          (v.type != AGX_INDEX_IMMEDIATE && v.size != size &&
           !(!half && uniform && v.size == AGX_SIZE_16) && !allow_half_reg))
         return false;
      src[s] = (struct agx3_uniform_float_src){
         .kind = uniform ? AGX3_FLOAT_UNIFORM
                 : v.type == AGX_INDEX_IMMEDIATE ? AGX3_FLOAT_IMMEDIATE
                                                 : AGX3_FLOAT_REGISTER,
         .value = v.type == AGX_INDEX_NORMAL ? 0 : v.value,
         .abs = v.abs,
         .neg = v.neg,
         .half = v.size == AGX_SIZE_16 && (uniform || allow_half_reg),
      };
   }

   const enum agx3_uniform_float_op op =
      fma ? AGX3_UNIFORM_FMA
      : (I->op == AGX_OPCODE_FMUL || I->op == AGX_OPCODE_HMUL)
         ? AGX3_UNIFORM_FMUL
         : AGX3_UNIFORM_FADD;
   uint8_t out[16], length;
   return half
             ? agx3_uniform_half_encode(AGX_ISA_ENCODING_AGX3B, op, 0, src,
                                        I->saturate, false, 0, out, &length)
             : agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B, op, 0, src,
                                         I->saturate, false, 0, out, &length);
}

bool
agx3_float_native_uniform(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C)
      return agx3c_native_float_uniform(ctx, I);
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B)
      return agx3b_native_float_uniform(ctx, I);
   return false;
}

bool
agx3b_float_accepts_uniform(const agx_context *ctx, const agx_instr *I,
                            unsigned s, unsigned uniform, enum agx_size size)
{
   if (s >= I->nr_srcs || I->nr_srcs > 3 || uniform >= 512)
      return false;
   if (!agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, I->op, s, uniform,
                                  size))
      return false;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   candidate.src = sources;
   sources[s] = agx_replace_index(sources[s], agx_uniform(uniform, size));
   return agx3b_native_float_uniform(ctx, &candidate);
}

/*
 * M5 adds a uniform to a register with the uniform optionally negated, not
 * the register: u - r has no native form and would copy u into a GPR. When
 * every use of u - r is a float operation reading it as a plain register
 * operand, compute r - u instead (a native R + -U) and negate it at each use,
 * only when NIR permits a zero result of either sign. Equal finite operands
 * otherwise change from +0 to -0. Minecraft's fog mixes the fragment colour
 * toward the fog colour as (fog - c) * t + c, three times per fragment.
 */
struct agx3c_uni_diff_uses {
   uint8_t *cand;
   uint32_t *off;
   uint32_t *cnt;
   agx_instr **instrs;
   unsigned nr_values;
};

static void
agx3c_uni_diff_uses_init(agx_context *ctx, struct agx3c_uni_diff_uses *u)
{
   memset(u, 0, sizeof(*u));
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C || ctx->is_preamble ||
       !ctx->alloc)
      return;

   const unsigned nr = ctx->alloc;
   uint8_t *cand = calloc(nr, sizeof(*cand));
   if (!cand)
      return;

   bool any_cand = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_FADD && I->nr_dests == 1 && I->nr_srcs == 2 &&
          !I->saturate && I->dest[0].type == AGX_INDEX_NORMAL &&
          I->dest[0].size == AGX_SIZE_32 && I->dest[0].value < nr &&
          (I->src[0].type == AGX_INDEX_UNIFORM ||
           I->src[1].type == AGX_INDEX_UNIFORM)) {
         cand[I->dest[0].value] = 1;
         any_cand = true;
      }
   }

   if (!any_cand) {
      free(cand);
      return;
   }

   uint32_t *cnt = calloc(nr, sizeof(*cnt));
   uint32_t *off = calloc(nr + 1, sizeof(*off));
   if (!cnt || !off) {
      free(cand);
      free(cnt);
      free(off);
      return;
   }

   /* Count unique consumer instructions per candidate SSA value. */
   agx_foreach_instr_global(ctx, J) {
      agx_foreach_ssa_src(J, s) {
         const uint32_t v = J->src[s].value;
         if (v >= nr || !cand[v])
            continue;
         bool dup = false;
         agx_foreach_ssa_src(J, s2) {
            if (s2 >= s)
               break;
            if (J->src[s2].value == v) {
               dup = true;
               break;
            }
         }
         if (!dup)
            cnt[v]++;
      }
   }

   uint32_t total = 0;
   for (unsigned v = 0; v < nr; ++v) {
      off[v] = total;
      total += cnt[v];
      cnt[v] = 0;
   }
   off[nr] = total;

   agx_instr **instrs = total ? malloc(total * sizeof(*instrs)) : NULL;
   if (total && !instrs) {
      free(cand);
      free(cnt);
      free(off);
      return;
   }

   agx_foreach_instr_global(ctx, J) {
      agx_foreach_ssa_src(J, s) {
         const uint32_t v = J->src[s].value;
         if (v >= nr || !cand[v])
            continue;
         if (cnt[v] && instrs[off[v] + cnt[v] - 1] == J)
            continue;
         instrs[off[v] + cnt[v]++] = J;
      }
   }

   u->cand = cand;
   u->off = off;
   u->cnt = cnt;
   u->instrs = instrs;
   u->nr_values = nr;
}

static void
agx3c_uni_diff_uses_replace(struct agx3c_uni_diff_uses *u, agx_instr *old_I,
                            agx_instr *new_I)
{
   if (!u->instrs || old_I == new_I)
      return;
   agx_foreach_ssa_src(new_I, s) {
      const uint32_t v = new_I->src[s].value;
      if (v >= u->nr_values)
         continue;
      const uint32_t start = u->off[v];
      const uint32_t end = start + u->cnt[v];
      for (uint32_t k = start; k < end; ++k) {
         if (u->instrs[k] == old_I)
            u->instrs[k] = new_I;
      }
   }
}

static void
agx3c_uni_diff_uses_fini(struct agx3c_uni_diff_uses *u)
{
   free(u->cand);
   free(u->off);
   free(u->cnt);
   free(u->instrs);
   memset(u, 0, sizeof(*u));
}

static bool
agx3c_negate_uniform_difference(agx_context *ctx, agx_instr *I,
                                const struct agx3c_uni_diff_uses *uses)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C || ctx->is_preamble ||
       I->op != AGX_OPCODE_FADD || I->nr_dests != 1 || I->nr_srcs != 2 ||
       I->saturate ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].size != AGX_SIZE_32)
      return false;
   unsigned u = I->src[0].type == AGX_INDEX_UNIFORM ? 0 : 1;
   const agx_index uni = I->src[u], reg = I->src[!u];
   if (uni.type != AGX_INDEX_UNIFORM || uni.neg || uni.abs ||
       reg.type != AGX_INDEX_NORMAL || !reg.neg || reg.abs)
      return false;

   const unsigned value = I->dest[0].value;
   bool all_abs = true;
   bool any_abs = false;
   /* A value that became eligible after collection has no cached uses. */
   const bool cached = uses && value < uses->nr_values && uses->cand[value];
   if (cached) {
      const uint32_t start = uses->off[value];
      const uint32_t end = start + uses->cnt[value];
      for (uint32_t k = start; k < end; ++k) {
         agx_instr *J = uses->instrs[k];
         agx_foreach_ssa_src(J, s) {
            if (J->src[s].value != value)
               continue;
            if (J->src[s].abs) {
               /* Integer instructions also use .abs for unsigned operands. */
               if (!agx_is_float_src(J, s))
                  return false;
               any_abs = true;
               continue;
            }
            all_abs = false;
            if (J->op != AGX_OPCODE_FADD && J->op != AGX_OPCODE_FMUL &&
                J->op != AGX_OPCODE_FFMA)
               return false;
         }
      }
   } else {
      agx_foreach_instr_global(ctx, J) {
         agx_foreach_ssa_src(J, s) {
            if (J->src[s].value != value)
               continue;
            if (J->src[s].abs) {
               /* Integer instructions also use .abs for unsigned operands. */
               if (!agx_is_float_src(J, s))
                  return false;
               any_abs = true;
               continue;
            }
            all_abs = false;
            if (J->op != AGX_OPCODE_FADD && J->op != AGX_OPCODE_FMUL &&
                J->op != AGX_OPCODE_FFMA)
               return false;
         }
      }
   }
   if (!all_abs && (any_abs || !I->no_signed_zero))
      return false;

   agx_index r = reg, n = uni;
   r.neg = false;
   n.neg = true;
   I->src[0] = r;
   I->src[1] = n;
   if (cached) {
      const uint32_t start = uses->off[value];
      const uint32_t end = start + uses->cnt[value];
      for (uint32_t k = start; k < end; ++k) {
         agx_instr *J = uses->instrs[k];
         agx_foreach_ssa_src(J, s) {
            if (J->src[s].value == value && !J->src[s].abs)
               J->src[s].neg = !J->src[s].neg;
         }
      }
   } else {
      agx_foreach_instr_global(ctx, J) {
         agx_foreach_ssa_src(J, s) {
            if (J->src[s].value == value && !J->src[s].abs)
               J->src[s].neg = !J->src[s].neg;
         }
      }
   }
   return true;
}

/* M5 (AGX3C) native uniform FMA/FMUL negation canonicalization:
 * - (-a) * (-b) == a * b (exact in IEEE 754) cancels both negations.
 * - (-r) * u + addend has no M5 uniform form when addend is a register or
 *   immediate, whereas r * (-u) + addend is native (bit-exact in IEEE 754).
 * - r * (-u) and (-r) * u on unsaturated FMUL have no M5 uniform FMUL form,
 *   whereas ffma(r, -u, #-0.0) is bit-exact in RTE and encodes in one native
 *   8-byte uniform FMA without copying u to a GPR. */
static agx_instr *
agx3c_canonicalize_float_uniform_neg(agx_context *ctx, agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C || ctx->is_preamble ||
       I->nr_dests != 1 || I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != 1 ||
       (I->op != AGX_OPCODE_FMUL && I->op != AGX_OPCODE_FFMA))
      return I;

   /* (-a) * (-b) == a * b */
   if (I->src[0].neg && I->src[1].neg) {
      I->src[0].neg = false;
      I->src[1].neg = false;
      if (agx3c_native_float_uniform(ctx, I))
         return I;
   }

   for (unsigned s = 0; s < 2; ++s) {
      const agx_index u = I->src[s], r = I->src[1 - s];
      if (u.type != AGX_INDEX_UNIFORM || u.size != AGX_SIZE_32 || u.abs ||
          u.memory || (u.value & 1) || u.value >= 512 ||
          r.type != AGX_INDEX_NORMAL || r.size != AGX_SIZE_32 || r.abs ||
          r.memory || agx_channels(r) != 1)
         continue;

      if (I->op == AGX_OPCODE_FFMA && r.neg && !u.neg) {
         agx_instr candidate = *I;
         agx_index sources[3];
         memcpy(sources, I->src, sizeof(sources));
         sources[s].neg = true;
         sources[1 - s].neg = false;
         candidate.src = sources;
         if (agx3c_native_float_uniform(ctx, &candidate)) {
            I->src[s].neg = true;
            I->src[1 - s].neg = false;
            return I;
         }
      } else if (I->op == AGX_OPCODE_FMUL && !I->saturate && (r.neg ^ u.neg)) {
         agx_index nr = r, nu = u;
         nr.neg = false;
         nu.neg = true;
         agx_instr candidate = *I;
         agx_index sources[3] = {nr, nu, agx_negzero()};
         candidate.op = AGX_OPCODE_FFMA;
         candidate.nr_srcs = 3;
         candidate.src = sources;
         if (agx3c_native_float_uniform(ctx, &candidate)) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_instr *fma = agx_ffma_to(&b, I->dest[0], nr, nu, agx_negzero());
            fma->no_signed_zero = I->no_signed_zero;
            agx_remove_instruction(I);
            return fma;
         }
      }
   }
   return I;
}

/* Native M5 code uses uniform compare/select operands: aligned 32-bit
 * right comparands for 32-bit or 16-bit results (with 32-bit comparands and
 * register/imm8 selects of the result width), and aligned 32-bit uniform
 * select arms for 32-bit results. Query the encoder before retaining any. */
static bool
agx3c_native_isel_uniform(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->op != AGX_OPCODE_ICMPSEL || I->saturate ||
       I->invert_cond || I->nr_dests != 1 || I->nr_srcs != 4 ||
       (I->dest[0].size != AGX_SIZE_32 && I->dest[0].size != AGX_SIZE_16) ||
       agx_channels(I->dest[0]) != 1 || I->src[0].type != AGX_INDEX_NORMAL)
      return false;
   const bool dest_16 = I->dest[0].size == AGX_SIZE_16;
   bool uniform = false;
   for (unsigned i = 0; i < 4; ++i) {
      const agx_index x = I->src[i];
      uniform |= x.type == AGX_INDEX_UNIFORM;
      if (x.memory || x.abs || x.neg || agx_channels(x) != 1 ||
          (x.type != AGX_INDEX_NORMAL && x.type != AGX_INDEX_UNIFORM &&
           x.type != AGX_INDEX_IMMEDIATE))
         return false;
      if (x.type != AGX_INDEX_IMMEDIATE) {
         enum agx_size want = (i < 2) ? AGX_SIZE_32 : I->dest[0].size;
         if (x.size != want)
            return false;
      }
      if (dest_16 && i >= 2 && x.type == AGX_INDEX_UNIFORM)
         return false;
   }
   if (!uniform)
      return false;
   struct agx3_isel_desc d = {
      .dest = dest_16 ? 1 : 0, .dest_16 = dest_16, .cmp0 = 0,
      .cmp1 = I->src[1].type == AGX_INDEX_NORMAL ? 0 : I->src[1].value,
      .cmp1_immediate = I->src[1].type == AGX_INDEX_IMMEDIATE,
      .cmp1_uniform = I->src[1].type == AGX_INDEX_UNIFORM,
      .cond = (I->icond == AGX_ICOND_UEQ || I->icond == AGX_ICOND_SEQ)
                 ? AGX3_ISEL_ICOND_EQ
                 : (enum agx3_isel_icond)I->icond,
      .explicit_hints = true,
      .wait_mask = dest_16 ? 0xff : 0,
   };
   enum agx3_isel_operand *kind[2] = {&d.true_kind, &d.false_kind};
   uint16_t *value[2] = {&d.sel_true, &d.sel_false};
   for (unsigned i = 0; i < 2; ++i) {
      const agx_index x = I->src[2 + i];
      *kind[i] = x.type == AGX_INDEX_UNIFORM ? AGX3_ISEL_UNIFORM :
                 x.type == AGX_INDEX_IMMEDIATE ? AGX3_ISEL_IMMEDIATE :
                                                AGX3_ISEL_REGISTER;
      *value[i] = x.type == AGX_INDEX_NORMAL ? (dest_16 ? 1 : 0) : x.value;
   }
   uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length;
   return agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length);
}

bool
agx3c_isel_native_uniform(const agx_context *ctx, const agx_instr *I)
{
   return agx3c_native_isel_uniform(ctx, I);
}

static bool
agx3_reverse_fcond(enum agx_fcond cond, enum agx_fcond *out)
{
   switch (cond) {
   case AGX_FCOND_EQ:
      *out = AGX_FCOND_EQ;
      return true;
   case AGX_FCOND_LT:
      *out = AGX_FCOND_GT;
      return true;
   case AGX_FCOND_GT:
      *out = AGX_FCOND_LT;
      return true;
   case AGX_FCOND_LTN:
      *out = AGX_FCOND_GTN;
      return true;
   case AGX_FCOND_GTN:
      *out = AGX_FCOND_LTN;
      return true;
   case AGX_FCOND_GE:
      *out = AGX_FCOND_LE;
      return true;
   case AGX_FCOND_LE:
      *out = AGX_FCOND_GE;
      return true;
   default:
      return false;
   }
}

static bool
agx3_reverse_icond(enum agx_icond in, enum agx_icond *rev)
{
   switch (in) {
   case AGX_ICOND_UEQ:
   case AGX_ICOND_SEQ:
      *rev = in;
      return true;
   case AGX_ICOND_ULT: *rev = AGX_ICOND_UGT; return true;
   case AGX_ICOND_UGT: *rev = AGX_ICOND_ULT; return true;
   case AGX_ICOND_SLT: *rev = AGX_ICOND_SGT; return true;
   case AGX_ICOND_SGT: *rev = AGX_ICOND_SLT; return true;
   default:
      return false;
   }
}

/* Whether an M5 integer select encodes with the uniform operands in `keep`
 * read in place and the others copied to plain GPRs of the same width. */
static bool
agx3c_native_isel_uniforms(const agx_context *ctx, const agx_instr *I,
                        const bool keep[4])
{
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned i = 0; i < 4; ++i) {
      if (sources[i].type == AGX_INDEX_UNIFORM && !keep[i]) {
         agx_index copy = agx_get_index(ctx->alloc + sources[i].value,
                                        sources[i].size);
         sources[i] = agx_replace_index(sources[i], copy);
      }
   }
   return agx3c_native_isel_uniform(ctx, &candidate);
}

static unsigned
agx3c_isel_best_keep(const agx_context *ctx, const agx_instr *I, bool keep[4])
{
   memset(keep, 0, 4 * sizeof(*keep));
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->op != AGX_OPCODE_ICMPSEL || I->nr_srcs != 4)
      return 0;

   unsigned avail = 0;
   for (unsigned i = 0; i < 4; ++i) {
      if (I->src[i].type == AGX_INDEX_UNIFORM)
         avail |= 1u << i;
   }
   if (!avail)
      return 0;

   unsigned best_mask = 0;
   unsigned best_cnt = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      bool cand[4] = {
         (sub & 1u) != 0,
         (sub & 2u) != 0,
         (sub & 4u) != 0,
         (sub & 8u) != 0,
      };
      if (agx3c_native_isel_uniforms(ctx, I, cand)) {
         best_mask = sub;
         best_cnt = cnt;
      }
   }
   for (unsigned i = 0; i < 4; ++i)
      keep[i] = (best_mask & (1u << i)) != 0;
   return best_cnt;
}

/* On AGX3C, native uniform ISEL takes a uniform right comparand (cmp1_uniform)
 * beside a 32-bit register left comparand and requires !invert_cond.
 * Eliminate invert_cond by swapping select arms, and canonicalize `u op x` to
 * `x op' u` whenever doing so keeps strictly more uniform operands in place. */
static void
agx3c_canonicalize_isel_uniform_cmp(const agx_context *ctx, agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->op != AGX_OPCODE_ICMPSEL || I->nr_srcs != 4 ||
       I->saturate)
      return;

   bool any_uniform = false;
   for (unsigned i = 0; i < 4; ++i)
      any_uniform |= I->src[i].type == AGX_INDEX_UNIFORM;
   if (!any_uniform)
      return;

   if (I->invert_cond) {
      agx_instr candidate = *I;
      agx_index sources[4] = {I->src[0], I->src[1], I->src[3], I->src[2]};
      candidate.src = sources;
      candidate.invert_cond = false;
      bool keep[4];
      unsigned kept = agx3c_isel_best_keep(ctx, &candidate, keep);
      if (!kept && candidate.src[0].type == AGX_INDEX_UNIFORM &&
          candidate.src[1].type != AGX_INDEX_IMMEDIATE) {
         enum agx_icond rev;
         if (agx3_reverse_icond(candidate.icond, &rev)) {
            agx_index sw[4] = {sources[1], sources[0], sources[2], sources[3]};
            agx_instr swapped = candidate;
            swapped.src = sw;
            swapped.icond = rev;
            kept = agx3c_isel_best_keep(ctx, &swapped, keep);
         }
      }
      if (kept) {
         I->src[2] = sources[2];
         I->src[3] = sources[3];
         I->invert_cond = false;
      } else {
         return;
      }
   }

   if (I->src[0].type != AGX_INDEX_UNIFORM ||
       I->src[1].type == AGX_INDEX_IMMEDIATE)
      return;

   enum agx_icond rev;
   if (!agx3_reverse_icond(I->icond, &rev))
      return;

   bool keep_cur[4], keep_sw[4];
   unsigned cur_cnt = agx3c_isel_best_keep(ctx, I, keep_cur);

   agx_instr candidate = *I;
   agx_index sources[4] = {I->src[1], I->src[0], I->src[2], I->src[3]};
   candidate.src = sources;
   candidate.icond = rev;
   unsigned sw_cnt = agx3c_isel_best_keep(ctx, &candidate, keep_sw);
   if (sw_cnt <= cur_cnt)
      return;

   I->src[0] = sources[0];
   I->src[1] = sources[1];
   I->icond = rev;
}

/* fadd.sat of an aligned low-half f32 uniform and -0.0: an f32 clamp of a
 * uniform, which needs either a copy of the uniform or a register -0.0.
 */
static bool
agx3b_uniform_negzero_clamp(const agx_instr *I)
{
   return I->op == AGX_OPCODE_FADD && I->saturate && I->nr_dests == 1 &&
          I->nr_srcs == 2 && I->dest[0].size == AGX_SIZE_32 &&
          I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[0].size == AGX_SIZE_32 && I->src[0].value < 256 &&
          !(I->src[0].value & 1) && !I->src[0].abs && !I->src[0].neg &&
          agx_is_equiv(I->src[1], agx_negzero()) && !I->src[1].abs &&
          !I->src[1].neg;
}

/*
 * The ICMP/ICMPSEL operands that read the uniform file in place. G17P reads an
 * aligned 32-bit uniform directly as one comparand beside a 32-bit register
 * (f36/f42 = 3, f51/f57 = 3) with a 32-bit or 16-bit result and register or
 * 8-bit immediate select arms, or as either 32-bit select (f66/f72 = 3,
 * f83/f89 = 3) with a 32-bit result (agx3_isel_core.c); M5's forms are queried
 * from its encoder. Prefer the selects when both kinds are present on a 32-bit
 * result, since uniform comparands and uniform selects cannot combine in one
 * instruction. Unkept uniform operands are materialized into plain GPRs of the
 * same width by the lowering loop, so they satisfy register operand slots.
 */
static void
agx3_isel_uniforms_kept(const agx_context *ctx, const agx_instr *I,
                        bool keep[4])
{
   memset(keep, 0, 4 * sizeof(*keep));
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) {
      agx3c_isel_best_keep(ctx, I, keep);
      return;
   }

   const bool is_icmp = I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2;
   const bool is_icmpsel = I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4;
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->is_preamble || (!is_icmp && !is_icmpsel) ||
       I->nr_dests != 1 || I->saturate ||
       (I->dest[0].size != AGX_SIZE_32 && I->dest[0].size != AGX_SIZE_16) ||
       agx_channels(I->dest[0]) != 1)
      return;

   const bool dest32 = I->dest[0].size == AGX_SIZE_32;
   const bool imm0_ok =
      I->src[0].type == AGX_INDEX_IMMEDIATE && I->src[0].value <= UINT8_MAX &&
      !I->src[0].abs && !I->src[0].neg && !I->src[0].memory;
   const bool imm1_ok =
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value <= UINT8_MAX &&
      !I->src[1].abs && !I->src[1].neg && !I->src[1].memory;
   if ((imm0_ok && imm1_ok) ||
       (!imm0_ok && I->src[0].size != AGX_SIZE_32) ||
       (!imm1_ok && I->src[1].size != AGX_SIZE_32))
      return;

   bool cmp_u_ok[2] = {false}, sel_u_ok[4] = {false};
   bool reg32[2] = {false}, will_be_reg32[2] = {false}, sel_ok[4] = {false};
   for (unsigned j = 0; j < 2; ++j) {
      const agx_index x = I->src[j];
      cmp_u_ok[j] = x.type == AGX_INDEX_UNIFORM &&
                    x.size == AGX_SIZE_32 && !(x.value & 1) &&
                    x.value + 2 <= 512 && !x.abs && !x.neg && !x.memory;
      reg32[j] = x.type == AGX_INDEX_NORMAL && x.size == AGX_SIZE_32 &&
                 !x.abs && !x.neg && !x.memory && agx_channels(x) == 1;
      will_be_reg32[j] =
         reg32[j] || (x.type == AGX_INDEX_UNIFORM && x.size == AGX_SIZE_32 &&
                      !x.abs && !x.neg && !x.memory && agx_channels(x) == 1);
   }
   for (unsigned j = 2; j < I->nr_srcs; ++j) {
      const agx_index x = I->src[j];
      sel_u_ok[j] = x.type == AGX_INDEX_UNIFORM &&
                    x.size == I->dest[0].size &&
                    (dest32 ? !(x.value & 1) && x.value + 2 <= 512
                            : x.value < 512) &&
                    !x.abs && !x.neg && !x.memory;
      sel_ok[j] = ((x.type == AGX_INDEX_NORMAL || x.type == AGX_INDEX_UNIFORM) &&
                   x.size == I->dest[0].size && !x.abs && !x.neg && !x.memory &&
                   agx_channels(x) == 1) ||
                  (x.type == AGX_INDEX_IMMEDIATE && x.value <= UINT8_MAX &&
                   !x.abs && !x.neg && !x.memory);
   }
   if (is_icmp) {
      sel_ok[2] = sel_ok[3] = true;
   }
   const bool cmp_valid =
      (will_be_reg32[0] && will_be_reg32[1]) ||
      (will_be_reg32[0] && imm1_ok) ||
      (imm0_ok && will_be_reg32[1]);
   if (!cmp_valid || !sel_ok[2] || !sel_ok[3])
      return;

   /* Keep at most one uniform comparand (beside a 32-bit register or 8-bit
    * immediate) and independently keep any valid uniform select arms. */
   if (cmp_u_ok[0] && (reg32[1] || imm1_ok))
      keep[0] = true;
   else if (cmp_u_ok[1] && (reg32[0] || imm0_ok || will_be_reg32[0]))
      keep[1] = true;
   else if (cmp_u_ok[0] && will_be_reg32[1])
      keep[0] = true;

   if (is_icmpsel) {
      keep[2] = sel_u_ok[2];
      keep[3] = sel_u_ok[3];
   }
}

/* Whether the general M5 float select encodes with the uniform operands in
 * `keep` read in place and the others copied to registers. The copies of one
 * uniform are one SSA value, as the lowering below makes them. */
static bool
agx3c_native_fsel_uniforms(const agx_context *ctx, const agx_instr *I,
                        const bool keep[4])
{
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned i = 0; i < 4; ++i) {
      if (sources[i].type == AGX_INDEX_UNIFORM && !keep[i]) {
         agx_index copy = agx_get_index(ctx->alloc + sources[i].value,
                                        sources[i].size);
         sources[i] = agx_replace_index(sources[i], copy);
      }
   }
   struct agx3_fsel32_gpu1_desc d;
   uint8_t bytes[AGX3_ALU_MAX_LENGTH], length;
   return agx3_m5_fcmpsel_gpu1_desc(ctx, &candidate, true, &d) &&
          agx3_alu_fcmp_select32_gpu1(&d, bytes, &length);
}

bool
agx3c_fcmpsel_native_uniform(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4)
      return false;
   struct agx3_fsel32_gpu1_desc d;
   uint8_t bytes[AGX3_ALU_MAX_LENGTH], length;
   return agx3_m5_fcmpsel_gpu1_desc(ctx, I, true, &d) &&
          agx3_alu_fcmp_select32_gpu1(&d, bytes, &length);
}

/* The uniform operands an M5 float select reads in place: choose the largest
 * subset of uniform operands that encodes natively when the remaining uniforms
 * are copied to registers. A tied min/max keeps each compared/selected pair
 * together so operands remain tied. */
static void
agx3c_fsel_uniforms_kept(const agx_context *ctx, const agx_instr *I,
                      bool keep[4])
{
   memset(keep, 0, 4 * sizeof(*keep));
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble || I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4)
      return;

   unsigned avail = 0;
   for (unsigned i = 0; i < 4; ++i) {
      if (I->src[i].type == AGX_INDEX_UNIFORM)
         avail |= 1u << i;
   }
   if (!avail)
      return;

   const bool tied = !I->invert_cond &&
                     (I->fcond == AGX_FCOND_LTN || I->fcond == AGX_FCOND_GTN) &&
                     agx_is_equiv(I->src[0], I->src[2]) &&
                     agx_is_equiv(I->src[1], I->src[3]);
   if (tied) {
      bool all[4] = {
         (avail & 1u) != 0, (avail & 2u) != 0,
         (avail & 4u) != 0, (avail & 8u) != 0,
      };
      if (agx3c_native_fsel_uniforms(ctx, I, all)) {
         memcpy(keep, all, sizeof(all));
         return;
      }
      if ((avail & 0xa) == 0xa && !agx_is_equiv(I->src[0], I->src[1])) {
         bool rhs[4] = {false, true, false, true};
         if (agx3c_native_fsel_uniforms(ctx, I, rhs))
            memcpy(keep, rhs, sizeof(rhs));
      }
      return;
   }

   /* Prefer larger uniform subsets; break ties by keeping more select arms
    * (src[2..3], which are often per-channel values sharing one condition
    * uniform in src[0..1] that CSE merges across channels), and then lower
    * source index so src[0] is preferred over src[1]. */
   unsigned best_mask = 0;
   unsigned best_cnt = 0;
   unsigned best_sel = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      unsigned sel = util_bitcount(sub & 0xcu);
      if (cnt < best_cnt)
         continue;
      if (cnt == best_cnt &&
          (sel < best_sel || (sel == best_sel && sub > best_mask)))
         continue;
      bool cand[4] = {
         (sub & 1u) != 0, (sub & 2u) != 0,
         (sub & 4u) != 0, (sub & 8u) != 0,
      };
      if (agx3c_native_fsel_uniforms(ctx, I, cand)) {
         best_mask = sub;
         best_cnt = cnt;
         best_sel = sel;
      }
   }
   for (unsigned i = 0; i < 4; ++i)
      keep[i] = (best_mask & (1u << i)) != 0;
}

/* A select alternative that equals its value zero-extended to 32 bits. */
static bool
agx3_zext_select(agx_index x, const agx_index *widened,
                 agx_instr *const *defs, unsigned nr_widened,
                 bool allow_mov_imm, agx_index *wide, bool *folded_imm)
{
   if (x.abs || x.neg || x.memory)
      return false;
   if (x.type == AGX_INDEX_IMMEDIATE && x.value <= UINT8_MAX) {
      *wide = x;
      return true;
   }
   if (x.type == AGX_INDEX_NORMAL && x.value < nr_widened) {
      if (widened[x.value].type == AGX_INDEX_NORMAL) {
         *wide = widened[x.value];
         return true;
      }
      if (allow_mov_imm && defs && defs[x.value] &&
          defs[x.value]->op == AGX_OPCODE_MOV_IMM &&
          defs[x.value]->nr_dests == 1 &&
          defs[x.value]->dest[0].size == x.size &&
          agx_channels(defs[x.value]->dest[0]) == 1 &&
          defs[x.value]->imm <= UINT8_MAX) {
         *wide = agx_immediate(defs[x.value]->imm);
         if (folded_imm)
            *folded_imm = true;
         return true;
      }
   }
   return false;
}

/* Check whether an already-visited 16-bit ICMP or small-immediate ICMPSEL
 * producer can be widened in place to a 32-bit ICMPSEL on M5 (zero-extended
 * select arms) so a downstream 16-bit FCMPSEL can widen without a copy. */
static bool
agx3c_can_widen_icmp_producer(const agx_context *ctx, const agx_instr *def,
                              agx_index out_src[4], enum agx_icond *out_cond)
{
   if (!def || def->nr_dests != 1 || def->saturate ||
       def->dest[0].type != AGX_INDEX_NORMAL || def->dest[0].memory ||
       def->dest[0].size != AGX_SIZE_16 || agx_channels(def->dest[0]) != 1)
      return false;

   const bool is_icmp = def->op == AGX_OPCODE_ICMP && def->nr_srcs == 2;
   const bool is_icmpsel = def->op == AGX_OPCODE_ICMPSEL && def->nr_srcs == 4;
   if (!is_icmp && !is_icmpsel)
      return false;

   agx_index src[4] = {
      def->src[0],
      def->src[1],
      is_icmp ? agx_immediate(1) : def->src[2],
      is_icmp ? agx_immediate(0) : def->src[3],
   };
   if (def->invert_cond) {
      const agx_index t = src[2];
      src[2] = src[3];
      src[3] = t;
   }

   /* Both select arms must be small zero-extended immediates so widening to
    * 32 bits preserves the low half with no extra work. */
   for (unsigned i = 2; i < 4; ++i) {
      if (src[i].type != AGX_INDEX_IMMEDIATE || src[i].value > UINT8_MAX ||
          src[i].abs || src[i].neg || src[i].memory)
         return false;
   }

   for (unsigned i = 0; i < 2; ++i) {
      const agx_index x = src[i];
      if (x.memory || x.abs || x.neg || agx_channels(x) != 1)
         return false;
      if (x.type == AGX_INDEX_IMMEDIATE) {
         if (x.value > UINT8_MAX)
            return false;
      } else if ((x.type == AGX_INDEX_NORMAL || x.type == AGX_INDEX_UNIFORM) &&
                 x.size == AGX_SIZE_32) {
         continue;
      } else {
         return false;
      }
   }

   enum agx_icond cond = def->icond;
   if (src[0].type == AGX_INDEX_IMMEDIATE ||
       (src[0].type == AGX_INDEX_UNIFORM && src[1].type == AGX_INDEX_NORMAL)) {
      if (!agx3_reverse_icond(cond, &cond))
         return false;
      const agx_index t = src[0];
      src[0] = src[1];
      src[1] = t;
   }
   if (src[0].type != AGX_INDEX_NORMAL)
      return false;

   if (src[1].type == AGX_INDEX_UNIFORM) {
      agx_index dest = def->dest[0];
      dest.size = AGX_SIZE_32;
      agx_instr cand = *def;
      cand.op = AGX_OPCODE_ICMPSEL;
      cand.nr_srcs = 4;
      cand.invert_cond = false;
      cand.icond = cond;
      cand.dest = &dest;
      cand.src = src;
      if (!agx3c_native_isel_uniform(ctx, &cand))
         return false;
   } else {
      struct agx3_isel_desc d = {
         .dest = 0,
         .dest_16 = false,
         .cmp0 = 0,
         .cmp1 = src[1].type == AGX_INDEX_IMMEDIATE ? src[1].value : 0,
         .cmp1_immediate = src[1].type == AGX_INDEX_IMMEDIATE,
         .cond = (cond == AGX_ICOND_UEQ || cond == AGX_ICOND_SEQ)
                    ? AGX3_ISEL_ICOND_EQ
                    : (enum agx3_isel_icond)cond,
         .true_kind = AGX3_ISEL_IMMEDIATE,
         .false_kind = AGX3_ISEL_IMMEDIATE,
         .sel_true = src[2].value,
         .sel_false = src[3].value,
         .explicit_hints = true,
      };
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length;
      if (!agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length))
         return false;
   }

   memcpy(out_src, src, sizeof(src));
   *out_cond = cond;
   return true;
}

/*
 * Widen a 16-bit M5 FCMPSEL to 32-bit `fseli32` (taking the low half via
 * split) when doing so reads a uniform comparand in place, folds a
 * materialized zero/u8 constant inline, or continues an already-widened
 * compare-select chain.
 */
static agx_instr *
agx3c_widen_fcmpsel(agx_context *ctx, agx_instr *I, agx_index *widened,
                    agx_instr **defs, const uint32_t *uses,
                    const bool *need_wide, unsigned nr_widened)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->key->dev.emit_agx3d || ctx->is_preamble || !defs ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 || I->nr_dests != 1 ||
       I->saturate || I->fcmpsel_minifloat_select ||
       agx_fcmpsel_is_tied_minmax(I) ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].memory ||
       I->dest[0].size != AGX_SIZE_16 || agx_channels(I->dest[0]) != 1)
      return I;

   agx_index src[4] = {
      I->src[0],
      I->src[1],
      I->invert_cond ? I->src[3] : I->src[2],
      I->invert_cond ? I->src[2] : I->src[3],
   };

   for (unsigned s = 0; s < 2; ++s) {
      const agx_index x = src[s];
      if (x.type == AGX_INDEX_NORMAL && !x.abs && !x.neg && !x.memory &&
          x.size == AGX_SIZE_32 && agx_channels(x) == 1 &&
          x.value < nr_widened && src[s ^ 1].type != AGX_INDEX_IMMEDIATE &&
          src[s ^ 1].type != AGX_INDEX_UNIFORM &&
          defs[x.value] && defs[x.value]->op == AGX_OPCODE_MOV_IMM &&
          defs[x.value]->nr_dests == 1 &&
          defs[x.value]->dest[0].size == AGX_SIZE_32 &&
          agx_channels(defs[x.value]->dest[0]) == 1 &&
          defs[x.value]->imm == 0) {
         src[s] = agx_immediate(0);
      }
   }

   const bool same_normal_arm =
      src[2].type == AGX_INDEX_NORMAL && src[3].type == AGX_INDEX_NORMAL &&
      src[2].value == src[3].value;
   const uint32_t max_arm_uses = same_normal_arm ? 2u : 1u;

   bool has_widened_arm = false;
   agx_instr *pending_def[2] = {NULL, NULL};
   agx_index pending_src[2][4];
   enum agx_icond pending_cond[2];

   for (unsigned j = 0; j < 2; ++j) {
      const agx_index orig = src[2 + j];
      bool folded = false;
      if (agx3_zext_select(orig, widened, defs, nr_widened, true, &src[2 + j],
                           &folded)) {
         if (!folded && orig.type == AGX_INDEX_NORMAL) {
            /* Keep the producer's split dead so RA never pays a dual 32+16
             * lifetime or an uncoalesced copy. */
            if (uses[orig.value] > max_arm_uses)
               return I;
            has_widened_arm = true;
         }
         continue;
      }

      if (orig.type == AGX_INDEX_NORMAL && !orig.abs && !orig.neg &&
          !orig.memory && orig.value < nr_widened &&
          uses[orig.value] == max_arm_uses && defs[orig.value] &&
          agx3c_can_widen_icmp_producer(ctx, defs[orig.value], pending_src[j],
                                        &pending_cond[j])) {
         pending_def[j] = defs[orig.value];
         /* Offset past uniform-copy probe indices (ctx->alloc + [0..511])
          * so placeholders never collide with uniforms in agx3c_native_fsel_uniforms. */
         src[2 + j] = agx_get_index(ctx->alloc + 512 + j, AGX_SIZE_32);
         continue;
      }

      return I;
   }

   agx_index dest = I->dest[0];
   dest.size = AGX_SIZE_32;
   agx_instr candidate = *I;
   candidate.invert_cond = false;
   candidate.dest = &dest;
   candidate.src = src;

   bool any_uniform = false;
   for (unsigned i = 0; i < 4; ++i)
      any_uniform |= src[i].type == AGX_INDEX_UNIFORM;

   bool kept_uniform = false;
   if (any_uniform) {
      bool keep[4];
      agx3c_fsel_uniforms_kept(ctx, &candidate, keep);
      for (unsigned i = 0; i < 4; ++i)
         kept_uniform |= keep[i];
      if (!agx3c_native_fsel_uniforms(ctx, &candidate, keep))
         return I;
   } else {
      struct agx3_fsel32_gpu1_desc d;
      uint8_t bytes[AGX3_ALU_MAX_LENGTH], length;
      if (!agx3_m5_fcmpsel_gpu1_desc(ctx, &candidate, true, &d) ||
          !agx3_alu_fcmp_select32_gpu1(&d, bytes, &length))
         return I;
   }

   /* Only widen when this select reads a uniform comparand in place, or when
    * continuing an already-widened single-use chain that feeds a downstream
    * uniform-bearing 16-bit FCMPSEL. Never widen solely for constant folds. */
   const bool chain_needed =
      I->dest[0].value < nr_widened && need_wide[I->dest[0].value] &&
      has_widened_arm;
   if (!kept_uniform && !chain_needed)
      return I;

   for (unsigned j = 0; j < 2; ++j) {
      agx_instr *def = pending_def[j];
      if (!def)
         continue;
      const unsigned dv = def->dest[0].value;
      if (widened[dv].type == AGX_INDEX_NORMAL) {
         src[2 + j] = widened[dv];
         continue;
      }
      agx_builder pb = agx_init_builder(ctx, agx_before_instr(def));
      const agx_index wide_p = agx_temp(ctx, AGX_SIZE_32);
      agx_icmpsel_to(&pb, wide_p, pending_src[j][0], pending_src[j][1],
                     pending_src[j][2], pending_src[j][3], pending_cond[j]);
      agx_instr *psplit = agx_split(&pb, 2, wide_p);
      psplit->dest[0] = def->dest[0];
      psplit->dest[1] = agx_temp(ctx, AGX_SIZE_16);
      widened[dv] = wide_p;
      defs[dv] = NULL;
      agx_remove_instruction(def);
      src[2 + j] = wide_p;
   }

   agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
   const agx_index wide = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *select = agx_fcmpsel_to(&b, wide, src[0], src[1], src[2],
                                      src[3], I->fcond);
   agx_instr *split = agx_split(&b, 2, wide);
   split->dest[0] = I->dest[0];
   split->dest[1] = agx_temp(ctx, AGX_SIZE_16);
   if (I->dest[0].value < nr_widened) {
      widened[I->dest[0].value] = wide;
      defs[I->dest[0].value] = NULL;
   }
   agx_remove_instruction(I);
   return select;
}

/*
 * Keep a native half-width select when AGX3C can read its 32-bit uniform
 * comparand directly. AGX3B handles narrow selects separately. Otherwise,
 * try a 32-bit select and take its low half to avoid a uniform copy.
 * Immediates and previously widened alternatives are zero-extended, so
 * the low half is exact and the split can coalesce during allocation.
 * The widened map lets later comparisons reuse those 32-bit values.
 */
static agx_instr *
agx3_widen_uniform_compare(agx_context *ctx, agx_instr *I, agx_index *widened,
                           agx_instr **defs, const uint32_t *uses,
                           const bool *need_wide, unsigned nr_widened)
{
   if (I->op == AGX_OPCODE_FCMPSEL)
      return agx3c_widen_fcmpsel(ctx, I, widened, defs, uses, need_wide,
                                 nr_widened);

   const bool icmp = I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2;
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
       (!icmp && !(I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4)) ||
       I->nr_dests != 1 || I->saturate ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].memory ||
       I->dest[0].size != AGX_SIZE_16 || agx_channels(I->dest[0]) != 1 ||
       (I->src[0].type != AGX_INDEX_UNIFORM &&
        I->src[1].type != AGX_INDEX_UNIFORM))
      return I;

   /* agx_lower_pseudo() selects 1 or 0 for a comparison; an inverted
    * condition exchanges the alternatives. */
   agx_index src[4] = {I->src[0], I->src[1],
                       icmp ? agx_immediate(1) : I->src[2],
                       icmp ? agx_immediate(0) : I->src[3]};
   if (I->invert_cond) {
      const agx_index t = src[2];
      src[2] = src[3];
      src[3] = t;
   }

   /* Try the original width first. Select arms keep their width, while
    * both compared values must still be full-width. Keep the original
    * source order available for the widening fallback. */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) {
      agx_index narrow_src[4];
      memcpy(narrow_src, src, sizeof(narrow_src));
      agx_instr narrow = *I;
      narrow.op = AGX_OPCODE_ICMPSEL;
      narrow.nr_srcs = 4;
      narrow.invert_cond = false;
      narrow.src = narrow_src;
      agx3c_canonicalize_isel_uniform_cmp(ctx, &narrow);
      if (agx3c_native_isel_uniform(ctx, &narrow)) {
         if (!icmp)
            return I;

         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         agx_instr *select = agx_icmpsel_to(
            &b, I->dest[0], narrow_src[0], narrow_src[1], narrow_src[2],
            narrow_src[3], narrow.icond);
         agx_remove_instruction(I);
         return select;
      }
   }

   for (unsigned i = 2; i < 4; ++i) {
      if (!agx3_zext_select(src[i], widened, defs, nr_widened, false, &src[i],
                            NULL))
         return I;
   }

   agx_index dest = I->dest[0];
   dest.size = AGX_SIZE_32;
   agx_instr candidate = *I;
   candidate.op = AGX_OPCODE_ICMPSEL;
   candidate.nr_srcs = 4;
   candidate.invert_cond = false;
   candidate.dest = &dest;
   candidate.src = src;
   agx3c_canonicalize_isel_uniform_cmp(ctx, &candidate);

   bool keep[4];
   agx3_isel_uniforms_kept(ctx, &candidate, keep);
   for (unsigned i = 0; i < 2; ++i) {
      if (src[i].type == AGX_INDEX_UNIFORM && !keep[i])
         return I;
   }

   agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
   const agx_index wide = agx_temp(ctx, AGX_SIZE_32);
   agx_instr *select = agx_icmpsel_to(&b, wide, src[0], src[1], src[2],
                                      src[3], candidate.icond);
   agx_instr *split = agx_split(&b, 2, wide);
   split->dest[0] = I->dest[0];
   split->dest[1] = agx_temp(ctx, AGX_SIZE_16);
   if (I->dest[0].value < nr_widened) {
      widened[I->dest[0].value] = wide;
      if (defs)
         defs[I->dest[0].value] = NULL;
   }
   agx_remove_instruction(I);
   return select;
}

void
agx_lower_uniform_sources(agx_context *ctx)
{
   /* Preserve the exact f32 add and saturation. Only change which operand
    * satisfies the existing mixed uniform/GPR encoding contract.
    *
    * The uniform source limits:
    * - (value & 1): uniform indices count 16-bit halves, and an f32 uniform
    *   operand must start on an even half. This is an encoding limit, the
    *   one agx_instr_accepts_uniform() applies to FADD on AGX3B and
    *   agx3_uniform_float_encode() applies to an AGX3_FLOAT_UNIFORM source.
    * - (value >= 256): not an encoding limit. agx3_uniform_float_encode()
    *   takes uniform sources up to half 511. The pass keeps the bound it was
    *   measured with, the low half of the uniform file (the `high` split in
    *   agx_instr_accepts_uniform()); a high-half uniform keeps the existing
    *   copy.
    *
    * The limit belongs to the AGX3B encoding, and the copy below that this
    * avoids is keyed on that encoding, so the pass is too. It has been run
    * on G16G hardware only.
    */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B && !ctx->is_preamble) {
      agx_foreach_block(ctx, block) {
         /* The shared -0.0 is one extra mov_imm per block, and each clamp
          * it serves drops its own uniform copy. For one clamp that is the
          * same instruction count in more bytes, so only share it between
          * two or more clamps in the block.
          */
         unsigned clamps = 0;
         agx_foreach_instr_in_block(block, I)
            clamps += agx3b_uniform_negzero_clamp(I);
         if (clamps < 2)
            continue;

         agx_index zero = agx_null();
         agx_foreach_instr_in_block_safe(block, I) {
            if (!agx3b_uniform_negzero_clamp(I))
               continue;
            if (agx_is_null(zero)) {
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               zero = agx_mov_imm(&b, 32, 0x80000000);
            }
            I->src[1] = zero;
         }
      }
   }

   const unsigned nr_widened = ctx->alloc;
   agx_index stack_widened[1024];
   agx_index *widened = NULL;
   if (agx_isa_is_agx3(ctx->key->dev.encoding) && nr_widened) {
      if (nr_widened <= ARRAY_SIZE(stack_widened)) {
         memset(stack_widened, 0, nr_widened * sizeof(*widened));
         widened = stack_widened;
      } else {
         widened = calloc(nr_widened, sizeof(*widened));
      }
   }
   const bool m5_widen_fsel =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
      !ctx->key->dev.emit_agx3d && !ctx->is_preamble && nr_widened > 0;
   agx_instr *stack_defs[1024];
   uint32_t stack_uses[1024];
   bool stack_need_wide[1024];
   agx_instr **defs = NULL;
   uint32_t *uses = NULL;
   bool *need_wide = NULL;
   if (m5_widen_fsel) {
      if (nr_widened <= ARRAY_SIZE(stack_defs)) {
         memset(stack_defs, 0, nr_widened * sizeof(*defs));
         memset(stack_uses, 0, nr_widened * sizeof(*uses));
         memset(stack_need_wide, 0, nr_widened * sizeof(*need_wide));
         defs = stack_defs;
         uses = stack_uses;
         need_wide = stack_need_wide;
      } else {
         defs = calloc(nr_widened, sizeof(*defs));
         uses = calloc(nr_widened, sizeof(*uses));
         need_wide = calloc(nr_widened, sizeof(*need_wide));
      }
   }
   if (m5_widen_fsel) {
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_src(I, s) {
            if (I->src[s].value < nr_widened)
               uses[I->src[s].value]++;
         }
      }
      agx_foreach_instr_global_rev(ctx, I) {
         if (I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 ||
             I->nr_dests != 1 || I->saturate || I->fcmpsel_minifloat_select ||
             agx_fcmpsel_is_tied_minmax(I) ||
             I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].memory ||
             I->dest[0].size != AGX_SIZE_16 || agx_channels(I->dest[0]) != 1)
            continue;
         const bool wants =
            I->src[0].type == AGX_INDEX_UNIFORM ||
            I->src[1].type == AGX_INDEX_UNIFORM ||
            (I->dest[0].value < nr_widened && need_wide[I->dest[0].value]);
         if (!wants)
            continue;
         for (unsigned s = 2; s < 4; ++s) {
            const agx_index arm = I->src[s];
            if (arm.type == AGX_INDEX_NORMAL && !arm.abs && !arm.neg &&
                !arm.memory && arm.size == AGX_SIZE_16 &&
                arm.value < nr_widened && uses[arm.value] == 1)
               need_wide[arm.value] = true;
         }
      }
   }

   bool indexed_tps = false;
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       ctx->scratch_size_B) {
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_STACK_LOAD &&
             I->src[0].type != AGX_INDEX_IMMEDIATE) {
            indexed_tps = true;
            break;
         }
      }
   }

   struct agx3c_uni_diff_uses uni_diff_uses;
   agx3c_uni_diff_uses_init(ctx, &uni_diff_uses);

   agx_foreach_instr_global_safe(ctx, I) {
      if (!ctx->is_preamble &&
          agx3b_cf_uniform_minifloat(ctx->key->dev.encoding, I))
         continue;

      agx3c_lower_modified_fma_immediates(ctx, I, indexed_tps);

      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B)
         I = agx3_move_uniform_negation(I);

      if (widened) {
         agx_instr *orig_I = I;
         I = agx3_widen_uniform_compare(ctx, I, widened, defs, uses, need_wide,
                                        nr_widened);
         if (I != orig_I)
            agx3c_uni_diff_uses_replace(&uni_diff_uses, orig_I, I);
      }

      agx_instr *at = I;
      struct agx3_uniform_integer_desc integer_desc;
      const bool native_integer =
         agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                           I, false, &integer_desc) ||
         agx3b_uniform_shift_instruction(ctx, I, false, NULL);
      if (!agx3c_native_float_uniform(ctx, I)) {
         agx_instr *orig_I = I;
         I = agx3c_canonicalize_float_uniform_neg(ctx, I);
         if (I != orig_I)
            agx3c_uni_diff_uses_replace(&uni_diff_uses, orig_I, I);
         at = I;
         if (!agx3c_native_float_uniform(ctx, I))
            agx3c_negate_uniform_difference(ctx, I, &uni_diff_uses);
      }
      const bool native_m5_float = agx3c_native_float_uniform(ctx, I);
      bool keep_m5_float_uniform[3] = {false};
      if (!native_m5_float)
         agx3c_float_uniforms_to_keep(ctx, I, keep_m5_float_uniform);
      bool copy_float_uniforms = false;
      unsigned first_uniform = UINT_MAX;
      const bool half_float = I->op == AGX_OPCODE_HADD ||
                              I->op == AGX_OPCODE_HMUL || I->op == AGX_OPCODE_HFMA;
      const bool full_float = I->op == AGX_OPCODE_FADD ||
                              I->op == AGX_OPCODE_FMUL || I->op == AGX_OPCODE_FFMA;
      bool native_minmax = I->op == AGX_OPCODE_FCMPSEL && I->nr_dests == 1 &&
                           I->nr_srcs == 4 && !I->saturate && !I->invert_cond &&
                           (I->fcond == AGX_FCOND_LTN || I->fcond == AGX_FCOND_GTN) &&
                           agx_is_equiv(I->src[0], I->src[2]) &&
                           agx_is_equiv(I->src[1], I->src[3]);
      if (native_minmax) {
         agx_foreach_src(I, s) {
            native_minmax &= I->src[s].type != AGX_INDEX_IMMEDIATE &&
                             I->src[s].size == I->dest[0].size &&
                             !I->src[s].abs && !I->src[s].neg;
         }
      }
      const bool both_minmax_uniform = native_minmax &&
         I->src[0].type == AGX_INDEX_UNIFORM && I->src[1].type == AGX_INDEX_UNIFORM;
      /* Native AGX3B uniform-comparand fsel witnesses only select registers
       * or immediate zero (never non-zero integer immediates such as the
       * #1/#0 produced when agx_lower_pseudo() lowers AGX_OPCODE_FCMP). */
      const bool fsel_shape =
         I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4 &&
         !(I->src[2].type == AGX_INDEX_IMMEDIATE && I->src[2].value != 0) &&
         !(I->src[3].type == AGX_INDEX_IMMEDIATE && I->src[3].value != 0);
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          (half_float || full_float)) {
         const enum agx_size size = half_float ? AGX_SIZE_16 : AGX_SIZE_32;
         copy_float_uniforms = I->nr_dests != 1 || I->dest[0].size != size;
         bool has_gpr = false;
         unsigned half_gprs = 0;
         bool any_mod = false;
         unsigned half_uniforms = 0;
         agx_foreach_src(I, s) {
            if (I->src[s].type != AGX_INDEX_IMMEDIATE)
               any_mod |= I->src[s].abs || I->src[s].neg;
         }
         agx_foreach_src(I, s) {
            const bool native_half_uniform =
               full_float && I->src[s].type == AGX_INDEX_UNIFORM &&
               I->src[s].size == AGX_SIZE_16 && !I->src[s].abs &&
               !I->src[s].neg;
            const bool native_half_gpr =
               full_float && I->op == AGX_OPCODE_FFMA && !I->saturate &&
               !any_mod &&
               (I->src[s].type == AGX_INDEX_NORMAL ||
                I->src[s].type == AGX_INDEX_REGISTER) &&
               !I->src[s].memory && agx_channels(I->src[s]) == 1 &&
               I->src[s].size == AGX_SIZE_16;
            half_uniforms += native_half_uniform;
            half_gprs += native_half_gpr;
            if (I->src[s].type != AGX_INDEX_IMMEDIATE)
               copy_float_uniforms |=
                  I->src[s].size != size && !native_half_uniform &&
                  !native_half_gpr;

            has_gpr |= I->src[s].type != AGX_INDEX_UNIFORM &&
                       I->src[s].type != AGX_INDEX_IMMEDIATE;
            if (first_uniform == UINT_MAX && I->src[s].type == AGX_INDEX_UNIFORM)
               first_uniform = s;
         }
         if (has_gpr)
            first_uniform = UINT_MAX;
         else if (half_uniforms)
            copy_float_uniforms = true;
         copy_float_uniforms |=
            half_uniforms > 1 || half_gprs > 1 ||
            (half_uniforms && (I->saturate || half_gprs));
      }

      bool keep_isel_uniform[4];
      unsigned m5_fsel_cond;
      bool m5_fsel_swap;
      const bool m5_fsel_uniform =
         ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
         !ctx->is_preamble &&
         agx3_m5_fcmpsel_uniform_cmp0(I, &m5_fsel_cond, &m5_fsel_swap);
      /* AGX3 native reg/uniform CF compare reads its aligned low 32-bit uniform
       * in src[1] beside a 32-bit register in src[0]. Canonicalize `u op r` to
       * `r op' u` so it stays in the uniform file without a copy. */
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
           (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
            !ctx->is_preamble)) &&
          (I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_WHILE_ICMP ||
           I->op == AGX_OPCODE_BREAK_IF_ICMP) &&
          I->nr_srcs == 2 &&
          I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[0].size == AGX_SIZE_32 && !(I->src[0].value & 1) &&
          I->src[0].value <
             (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ? 512 : 256) &&
          !I->src[0].abs && !I->src[0].neg &&
          !I->src[0].memory &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          I->src[1].size == AGX_SIZE_32 && !I->src[1].abs && !I->src[1].neg &&
          !I->src[1].memory && agx_channels(I->src[1]) == 1) {
         enum agx_icond rev;
         if (agx3_reverse_icond(I->icond, &rev)) {
            agx_index tmp = I->src[0];
            I->src[0] = I->src[1];
            I->src[1] = tmp;
            I->icond = rev;
         }
      }
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          !ctx->is_preamble &&
          (I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_WHILE_FCMP ||
           I->op == AGX_OPCODE_BREAK_IF_FCMP) &&
          I->nr_srcs == 2 &&
          I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[0].size == AGX_SIZE_32 && !(I->src[0].value & 1) &&
          I->src[0].value < 512 && !I->src[0].abs && !I->src[0].neg &&
          !I->src[0].memory &&
          I->src[1].type == AGX_INDEX_NORMAL &&
          I->src[1].size == AGX_SIZE_32 && !I->src[1].abs && !I->src[1].neg &&
          !I->src[1].memory && agx_channels(I->src[1]) == 1) {
         enum agx_fcond rev;
         if (agx3_reverse_fcond(I->fcond, &rev)) {
            agx_index tmp = I->src[0];
            I->src[0] = I->src[1];
            I->src[1] = tmp;
            I->fcond = rev;
         }
      }
      agx3c_canonicalize_isel_uniform_cmp(ctx, I);
      agx3_isel_uniforms_kept(ctx, I, keep_isel_uniform);
      bool keep_m5_fsel_uniform[4];
      agx3c_fsel_uniforms_kept(ctx, I, keep_m5_fsel_uniform);

      /* An unwitnessed descriptor pair (agx3_tex_uniform_pair_unwitnessed)
       * materializes its uniform operand, keeping the register form. */
      const bool copy_tex_uniform =
         I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
         agx3_tex_uniform_pair_unwitnessed(ctx, I, I->src[3], I->src[4]);

      /* Non-G18G AGX3C fragment and compute SMP can read either the texture
       * or the sampler handle independently from an aligned low-file 64-bit
       * uniform (u0..u252) alongside a GPR or uniform partner. G18G keeps
       * uniform handles paired. */
      bool keep_m5_tex_uniform[2] = {false, false};
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          (ctx->stage == MESA_SHADER_FRAGMENT ||
           ctx->stage == MESA_SHADER_COMPUTE) && !ctx->is_preamble &&
          I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->nr_srcs >= 5) {
         bool ok[2] = {false, false};
         for (unsigned j = 0; j < 2; ++j) {
            const agx_index x = I->src[3 + j];
            ok[j] = x.type == AGX_INDEX_UNIFORM && x.size == AGX_SIZE_64 &&
                    !(x.value & 3) && x.value <= 252 && !x.abs && !x.neg &&
                    !x.memory;
         }
         if (ctx->key->dev.emit_agx3d) {
            keep_m5_tex_uniform[0] = keep_m5_tex_uniform[1] = ok[0] && ok[1];
         } else {
            for (unsigned j = 0; j < 2; ++j) {
               const agx_index partner = I->src[4 - j];
               keep_m5_tex_uniform[j] =
                  ok[j] && partner.type != AGX_INDEX_IMMEDIATE;
            }
         }
      }

      /* Exports end the block and admit no instruction between them; place
       * their materialized sources before the first export of the run. */
      if (I->op == AGX_OPCODE_EXPORT) {
         while (at->link.prev != &v_block->instructions) {
            agx_instr *prev = list_entry(at->link.prev, agx_instr, link);
            if (prev->op != AGX_OPCODE_EXPORT)
               break;
            at = prev;
         }
      }

      agx_builder b = agx_init_builder(ctx, agx_before_instr(at));

      /* A tied compare-select (fmin/fmax lowered to fcmpsel(a, b, a, b)) is
       * grounded on AGX3 only while its compared and selected sources stay the
       * same register. Materialize a uniform once per instruction and reuse
       * the copy for every source that named the same uniform. */
      agx_index materialized_from[8] = {0};
      agx_index materialized_to[8] = {0};
      unsigned materialized = 0;

      agx_foreach_src(I, s) {
         /* A selected uniform may already have been copied for the
          * comparison. Reuse that value even when the selected operand
          * could read the uniform directly, preserving min/max operand ties. */
         if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
             I->op == AGX_OPCODE_FCMPSEL &&
             I->src[s].type == AGX_INDEX_UNIFORM) {
            agx_index idx = I->src[s];
            idx.abs = idx.neg = false;
            bool reused = false;
            for (unsigned m = 0; m < materialized; ++m) {
               if (agx_is_equiv(materialized_from[m], idx) &&
                   materialized_from[m].size == idx.size) {
                  agx_replace_src(I, s, materialized_to[m]);
                  reused = true;
                  break;
               }
            }
            if (reused)
               continue;
         }
         const bool copy_minmax = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            I->op == AGX_OPCODE_FCMPSEL &&
            (!native_minmax || (both_minmax_uniform && !(s & 1)));
         /* Native AGX3B f32/f16 uniform ALU encodes abs/neg on same-width
          * uniform operands directly; only mixed-width 16-bit uniforms in f32
          * ops retain materialization when modified. */
         const bool copy_float_modifier =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B && full_float &&
            I->src[s].size == AGX_SIZE_16 &&
            (I->src[s].abs || I->src[s].neg);
         /* The reg/uniform compare (AGX_G17P_UNIFORM_COMPARE) exists only
          * with a 32-bit register first operand. With an immediate, uniform
          * or 16-bit first operand keep copying the uniform, so the existing
          * register forms still encode the compare. AGX2 has no such
          * restriction. */
         const bool is_int_compare =
            I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_WHILE_ICMP ||
            I->op == AGX_OPCODE_BREAK_IF_ICMP;
         /* An aligned 32-bit
          * uniform against an 8-bit immediate is one native icmp (Apple's
          * G17P loop guard, e.g. u6 == 0). Keep the uniform
          * in place instead of copying it into a GPR first; the packer
          * emits agx3_cf_icmp_uniform_imm() for either operand order. */
         const bool uniform_imm_compare =
            (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
             (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
              !ctx->is_preamble)) &&
            is_int_compare && I->nr_srcs == 2 &&
            I->src[s].type == AGX_INDEX_UNIFORM &&
            I->src[s].size == AGX_SIZE_32 && !(I->src[s].value & 1) &&
            I->src[s].value <
               (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ? 512 : 256) &&
            !I->src[s].abs && !I->src[s].neg &&
            I->src[1 - s].type == AGX_INDEX_IMMEDIATE &&
            I->src[1 - s].value <= UINT8_MAX && !I->src[1 - s].abs &&
            !I->src[1 - s].neg;
         const bool is_float_compare =
            I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_WHILE_FCMP ||
            I->op == AGX_OPCODE_BREAK_IF_FCMP;
         const bool copy_compare_uniform =
            ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 &&
            ((is_int_compare && !uniform_imm_compare &&
              (I->src[0].type != AGX_INDEX_NORMAL ||
               I->src[0].size != AGX_SIZE_32 || I->src[0].abs ||
               I->src[0].neg ||
               (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
                ctx->is_preamble))) ||
             (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
              is_float_compare &&
              (ctx->is_preamble || I->src[0].type != AGX_INDEX_NORMAL ||
               I->src[0].size != AGX_SIZE_32 || I->src[0].abs ||
               I->src[0].neg || I->src[0].memory ||
               agx_channels(I->src[0]) != 1 || I->src[s].abs ||
               I->src[s].neg || I->src[s].memory)));
         const bool copy_tex = copy_tex_uniform && (s == 3 || s == 4);
         const bool copy_st_vary_uniform =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            ((I->op == AGX_OPCODE_ST_VARY && s == 1) ||
             I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3) &&
            (ctx->is_preamble || I->src[s].abs || I->src[s].neg ||
             I->src[s].memory || agx_channels(I->src[s]) != 1);
         const bool copy_unary_float_uniform =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            agx3b_is_unary_float_op(I->op) &&
            !agx3b_uniform_unary_float_instruction(ctx, I, false, NULL);
         /* A G17P select compares a uniform (a half, or an aligned word)
          * against an immediate zero directly, as Apple does for constant
          * buffer values and constant-program flags (agx3_alu_fcmp_select,
          * f42 = 3). */
         const bool select_uniform_flag =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            !ctx->is_preamble && fsel_shape &&
            I->nr_dests == 1 && !I->saturate &&
            I->fcond != AGX_FCOND_LTN && I->fcond != AGX_FCOND_GTN &&
            (I->dest[0].size == AGX_SIZE_16 ||
             I->dest[0].size == AGX_SIZE_32) &&
            agx_channels(I->dest[0]) == 1 && !native_minmax && s < 2 &&
            I->src[s].type == AGX_INDEX_UNIFORM && I->src[s].value < 512 &&
            (I->src[s].size == AGX_SIZE_16 ||
             (I->src[s].size == AGX_SIZE_32 && !(I->src[s].value & 1))) &&
            !I->src[s].abs && !I->src[s].neg &&
            I->src[1 - s].type == AGX_INDEX_IMMEDIATE &&
            I->src[1 - s].value == 0 && !I->src[1 - s].abs &&
            !I->src[1 - s].neg;
         /* A G17P select also compares a register (slot 0, no negate; an
          * absolute value is witnessed) against a uniform in slot 1 directly
          * (agx3_alu_fcmp_select, f59 = 3): Apple's r < u shape, 14,500
          * times in the Subnautica/Fallout NV native corpus. A uniform first
          * comparand beside a register is exchanged into that shape below. */
         const bool select_uniform_comparand =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            !ctx->is_preamble && fsel_shape &&
            I->nr_dests == 1 && !I->saturate &&
            (I->dest[0].size == AGX_SIZE_16 ||
             I->dest[0].size == AGX_SIZE_32) &&
            agx_channels(I->dest[0]) == 1 && !native_minmax && s < 2 &&
            I->src[s].type == AGX_INDEX_UNIFORM &&
            /* slot 1 (f53) holds half indices up to 511; a slot-0 uniform
             * is always exchanged into it below */
            I->src[s].value < 512 && !I->src[s].memory &&
            (I->src[s].size == AGX_SIZE_16 ||
             (I->src[s].size == AGX_SIZE_32 && !(I->src[s].value & 1))) &&
            !I->src[s].abs && !I->src[s].neg &&
            I->src[1 - s].type == AGX_INDEX_NORMAL &&
            agx_channels(I->src[1 - s]) == 1 && !I->src[1 - s].memory &&
            !I->src[1 - s].neg &&
            (I->src[1 - s].size == AGX_SIZE_32 ||
             (I->src[1 - s].size == AGX_SIZE_16 && !I->src[1 - s].abs)) &&
            (s == 1 || I->fcond == AGX_FCOND_EQ || I->fcond == AGX_FCOND_LT ||
             I->fcond == AGX_FCOND_GT || I->fcond == AGX_FCOND_LE ||
             I->fcond == AGX_FCOND_GE);
         if (select_uniform_comparand && s == 0) {
            /* Exchange the comparands and reverse the relation: exact for
             * every ordered condition, NaN compares false either way. */
            const agx_index u = I->src[0];
            I->src[0] = I->src[1];
            I->src[1] = u;
            switch (I->fcond) {
            case AGX_FCOND_LT: I->fcond = AGX_FCOND_GT; break;
            case AGX_FCOND_GT: I->fcond = AGX_FCOND_LT; break;
            case AGX_FCOND_LE: I->fcond = AGX_FCOND_GE; break;
            case AGX_FCOND_GE: I->fcond = AGX_FCOND_LE; break;
            default: break;
            }
         }
         /* A G17P select reads a uniform alternative of the result's width
          * directly (f70 / f87, kind 3; native corpus form 121 beside a
          * slot-1 uniform comparand, forms 127/136/139 beside registers). */
         const bool select_uniform_alternative =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
            !ctx->is_preamble && I->op == AGX_OPCODE_FCMPSEL &&
            I->nr_dests == 1 && I->nr_srcs == 4 && !I->saturate &&
            I->fcond != AGX_FCOND_LTN && I->fcond != AGX_FCOND_GTN &&
            (I->dest[0].size == AGX_SIZE_16 ||
             I->dest[0].size == AGX_SIZE_32) &&
            agx_channels(I->dest[0]) == 1 && !native_minmax && s >= 2 &&
            I->src[s].type == AGX_INDEX_UNIFORM && I->src[s].value < 512 &&
            !I->src[s].memory && !I->src[s].abs && !I->src[s].neg &&
            I->src[s].size == I->dest[0].size &&
            (I->src[s].size == AGX_SIZE_16 || !(I->src[s].value & 1)) &&
            !(I->src[0].type == AGX_INDEX_IMMEDIATE &&
              I->src[1].type == AGX_INDEX_IMMEDIATE);
         /* G18G: export coalescing can introduce copies during register
          * allocation. Materialize half uniforms while virtual registers are
          * available, rather than asking the late parallel-copy pass to
          * encode an unwitnessed uniform-to-half move. */
         const bool copy_g18g_half_export =
            agx_is_g18g(&ctx->key->dev) && I->op == AGX_OPCODE_EXPORT &&
            I->src[s].size == AGX_SIZE_16;
         /* Register allocation lowers collects to parallel copies (mov1).
          * Keep already-uniform aligned 32-bit sources directly in the collect
          * so RA emits one mov1 straight into the destination lane instead of
          * materializing a temporary GPR copy first. Kept out of
          * agx_instr_accepts_uniform() so constant promotion does not turn
          * cheap mov_imm sources of collects into uniform-file moves. */
         const bool keep_agx3_collect_uniform =
            agx_isa_is_agx3(ctx->key->dev.encoding) &&
            I->op == AGX_OPCODE_COLLECT &&
            I->src[s].type == AGX_INDEX_UNIFORM &&
            I->src[s].size == AGX_SIZE_32 && !(I->src[s].value & 1) &&
            I->src[s].value < 512 && !I->src[s].abs && !I->src[s].neg &&
            !I->src[s].memory;
         if (I->src[s].type == AGX_INDEX_UNIFORM && !select_uniform_flag &&
             !select_uniform_comparand && !select_uniform_alternative &&
             !keep_agx3_collect_uniform &&
             (s == first_uniform ||
              copy_minmax || copy_float_uniforms || copy_float_modifier ||
              copy_compare_uniform || copy_tex || copy_st_vary_uniform ||
              copy_unary_float_uniform || copy_g18g_half_export ||
              !(native_integer || native_m5_float || uniform_imm_compare ||
                (s < 3 && keep_m5_float_uniform[s]) ||
                (s < 4 && keep_isel_uniform[s]) ||
                (s < 4 && keep_m5_fsel_uniform[s]) ||
                ((s == 3 || s == 4) && keep_m5_tex_uniform[s - 3]) ||
                (m5_fsel_uniform && s == 0) ||
                agx_instr_accepts_uniform(ctx->key->dev.encoding, I->op, s,
                                         I->src[s].value, I->src[s].size)))) {
            agx_index idx = I->src[s];
            idx.abs = idx.neg = false;
            /* agx_lower_agx3_fma_sources() and
             * agx_materialize_agx3_alu_constants() already ran before uniform
             * lowering, so copying a 16-bit uniform into a 32-bit
             * FADD/FMUL/FFMA that cannot take a 16-bit GPR in that position
             * must widen it here instead of leaving an unencodable mixed-width
             * op. */
            bool widen_agx3b_half_uniform = false;
            if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                idx.size == AGX_SIZE_16 && I->nr_dests == 1 &&
                I->dest[0].size == AGX_SIZE_32) {
               if (I->op == AGX_OPCODE_FADD && I->nr_srcs == 2) {
                  widen_agx3b_half_uniform =
                     (I->src[1 - s].type == AGX_INDEX_IMMEDIATE &&
                      (I->saturate ||
                       !agx_is_equiv(I->src[1 - s], agx_negzero()))) ||
                     (!I->saturate && !I->src[s].abs && !I->src[s].neg &&
                      !I->src[1 - s].abs && !I->src[1 - s].neg &&
                      I->src[1 - s].type != AGX_INDEX_IMMEDIATE &&
                      I->src[1 - s].size == AGX_SIZE_16);
               } else if (I->op == AGX_OPCODE_FMUL && I->nr_srcs == 2) {
                  widen_agx3b_half_uniform =
                     I->src[1 - s].type == AGX_INDEX_IMMEDIATE ||
                     (!I->saturate &&
                      (I->src[s].abs || I->src[s].neg || I->src[1 - s].neg ||
                       I->src[1 - s].size == AGX_SIZE_16));
               } else if (I->op == AGX_OPCODE_FFMA && I->nr_srcs == 3) {
                  bool has_imm_or_mod = I->saturate || I->src[s].abs ||
                                        I->src[s].neg;
                  bool has_other_uniform = false;
                  agx_foreach_src(I, k) {
                     if (k == s)
                        continue;
                     has_imm_or_mod |= I->src[k].type == AGX_INDEX_IMMEDIATE ||
                                       I->src[k].abs || I->src[k].neg;
                     has_other_uniform |= I->src[k].type == AGX_INDEX_UNIFORM;
                  }
                  widen_agx3b_half_uniform =
                     has_imm_or_mod || has_other_uniform;
               }
            }
            bool reused = false;
            for (unsigned m = 0; m < materialized; ++m) {
               if (agx_is_equiv(materialized_from[m], idx) &&
                   materialized_from[m].size == idx.size) {
                  agx_index src_val = materialized_to[m];
                  if (widen_agx3b_half_uniform) {
                     agx_index wide = agx_temp(ctx, AGX_SIZE_32);
                     agx_fmov_to(&b, wide, src_val);
                     src_val = wide;
                  }
                  agx_replace_src(I, s, src_val);
                  reused = true;
                  break;
               }
            }
            if (reused)
               continue;
            if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
                 agx_is_g18g(&ctx->key->dev)) &&
                idx.size == AGX_SIZE_16) {
               /* Native uniform copies fetch an aligned word. Extract the
                * requested half through an SSA split, so RA can coalesce
                * it without reading the neighbouring half as the value.
                */
               agx_index word = agx_mov(&b, agx_uniform(idx.value & ~1u,
                                                      AGX_SIZE_32));
               agx_instr *split = agx_split(&b, 2, word);
               split->dest[0] = agx_temp(ctx, AGX_SIZE_16);
               split->dest[1] = agx_temp(ctx, AGX_SIZE_16);
               agx_index extracted = split->dest[idx.value & 1];
               if (materialized < ARRAY_SIZE(materialized_from)) {
                  materialized_from[materialized] = idx;
                  materialized_to[materialized++] = extracted;
               }
               if (widen_agx3b_half_uniform) {
                  agx_index wide = agx_temp(ctx, AGX_SIZE_32);
                  agx_fmov_to(&b, wide, extracted);
                  agx_replace_src(I, s, wide);
               } else {
                  agx_replace_src(I, s, extracted);
               }
            } else {
               agx_index copy = agx_mov(&b, idx);
               agx_replace_src(I, s, copy);
               if (materialized < ARRAY_SIZE(materialized_from)) {
                  materialized_from[materialized] = idx;
                  materialized_to[materialized++] = copy;
               }
            }
         }
      }
      if (defs && I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL &&
          I->dest[0].value < nr_widened)
         defs[I->dest[0].value] = I;
   }
   agx3c_uni_diff_uses_fini(&uni_diff_uses);
   if (need_wide != stack_need_wide)
      free(need_wide);
   if (uses != stack_uses)
      free(uses);
   if (defs != stack_defs)
      free(defs);
   if (widened != stack_widened)
      free(widened);

   agx3c_fold_constant_lods(ctx);

   /* Uniform materialization can also create a scalar LOD SSA source. */
   agx3_lower_m5_live_scalar_lods(ctx);
}
