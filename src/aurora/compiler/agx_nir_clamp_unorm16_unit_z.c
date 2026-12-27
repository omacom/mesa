/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/* IEEE-754 float32 bits for 2.0f / 65535.0f, 1.0f, and -1.0f. */
#define UNORM16_SNORM_SCALE_BITS 0x38000080u
#define FLOAT_ONE_BITS           0x3f800000u
#define FLOAT_NEG_ONE_BITS       0xbf800000u

static bool
scalar_is_const_bits(nir_scalar s, uint32_t bits)
{
   s = nir_scalar_chase_movs(s);
   return s.def && s.def->bit_size == 32 && nir_scalar_is_const(s) &&
          nir_scalar_as_uint(s) == bits;
}

static bool
scalar_is_u2f32(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   return s.def && nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_u2f32;
}

static bool
match_unorm16_scale_mul(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
   return (scalar_is_const_bits(s0, UNORM16_SNORM_SCALE_BITS) &&
           scalar_is_u2f32(s1)) ||
          (scalar_is_const_bits(s1, UNORM16_SNORM_SCALE_BITS) &&
           scalar_is_u2f32(s0));
}

/* Match v = u2f32(u) * (2.0f / 65535.0f) - 1.0f in fused or unfused form. */
static bool
is_unorm16_snorm_decode(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32 || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      if (!scalar_is_const_bits(s2, FLOAT_NEG_ONE_BITS))
         return false;
      return (scalar_is_const_bits(s0, UNORM16_SNORM_SCALE_BITS) &&
              scalar_is_u2f32(s1)) ||
             (scalar_is_const_bits(s1, UNORM16_SNORM_SCALE_BITS) &&
              scalar_is_u2f32(s0));
   }

   if (op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return (scalar_is_const_bits(s0, FLOAT_NEG_ONE_BITS) &&
              match_unorm16_scale_mul(s1)) ||
             (scalar_is_const_bits(s1, FLOAT_NEG_ONE_BITS) &&
              match_unorm16_scale_mul(s0));
   }

   if (op == nir_op_fsub) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_const_bits(s1, FLOAT_ONE_BITS) &&
             match_unorm16_scale_mul(s0);
   }

   return false;
}

static bool
match_neg_pair(nir_scalar a, nir_scalar b, nir_scalar *out_v)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (!a.def || !b.def)
      return false;

   if (nir_scalar_is_alu(a) && nir_scalar_alu_op(a) == nir_op_fneg &&
       nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(a, 0)),
                        b)) {
      *out_v = b;
      return true;
   }

   if (nir_scalar_is_alu(b) && nir_scalar_alu_op(b) == nir_op_fneg &&
       nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(b, 0)),
                        a)) {
      *out_v = a;
      return true;
   }

   return false;
}

static bool
match_square(nir_scalar s, nir_scalar *out_v)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (!nir_scalar_equal(s0, s1))
      return false;

   *out_v = s0;
   return true;
}

static bool
match_neg_square_term(nir_scalar s, nir_scalar *out_v)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_fneg)
      return match_square(nir_scalar_chase_alu_src(s, 0), out_v);

   if (op == nir_op_fmul)
      return match_neg_pair(nir_scalar_chase_alu_src(s, 0),
                            nir_scalar_chase_alu_src(s, 1), out_v);

   return false;
}

/* Match acc - v * v in ffma, fsub, or fadd+fneg form. */
static bool
match_sub_square(nir_scalar s, nir_scalar *out_acc, nir_scalar *out_v)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ffma) {
      if (!match_neg_pair(nir_scalar_chase_alu_src(s, 0),
                          nir_scalar_chase_alu_src(s, 1), out_v))
         return false;
      *out_acc = nir_scalar_chase_alu_src(s, 2);
      return true;
   }

   if (op == nir_op_fsub) {
      if (!match_square(nir_scalar_chase_alu_src(s, 1), out_v))
         return false;
      *out_acc = nir_scalar_chase_alu_src(s, 0);
      return true;
   }

   if (op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (match_neg_square_term(s0, out_v)) {
         *out_acc = s1;
         return true;
      }
      if (match_neg_square_term(s1, out_v)) {
         *out_acc = s0;
         return true;
      }
   }

   return false;
}

static bool
match_sum_of_squares(nir_scalar s, nir_scalar *out_v1, nir_scalar *out_v2)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (!nir_scalar_equal(s0, s1))
         return false;
      if (!match_square(nir_scalar_chase_alu_src(s, 2), out_v2))
         return false;
      *out_v1 = s0;
      return true;
   }

   if (op == nir_op_fadd) {
      return match_square(nir_scalar_chase_alu_src(s, 0), out_v1) &&
             match_square(nir_scalar_chase_alu_src(s, 1), out_v2);
   }

   return false;
}

/* Match 1.0f - x*x - y*y or 1.0f - (x*x + y*y) where x and y are decoded from
 * unsigned 16-bit integers via u * (2.0f / 65535.0f) - 1.0f.
 */
static bool
match_unit_z_radicand(nir_scalar rad)
{
   nir_scalar mid, base, v1, v2;
   if (match_sub_square(rad, &mid, &v2) &&
       match_sub_square(mid, &base, &v1) &&
       scalar_is_const_bits(base, FLOAT_ONE_BITS) &&
       is_unorm16_snorm_decode(v1) &&
       is_unorm16_snorm_decode(v2))
      return true;

   rad = nir_scalar_chase_movs(rad);
   if (!rad.def || !nir_scalar_is_alu(rad))
      return false;

   nir_scalar sum = {0};
   nir_op op = nir_scalar_alu_op(rad);
   if (op == nir_op_fsub) {
      if (!scalar_is_const_bits(nir_scalar_chase_alu_src(rad, 0),
                                FLOAT_ONE_BITS))
         return false;
      sum = nir_scalar_chase_alu_src(rad, 1);
   } else if (op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rad, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(rad, 1));
      if (scalar_is_const_bits(s0, FLOAT_ONE_BITS)) {
         if (nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_fneg) {
            sum = nir_scalar_chase_alu_src(s1, 0);
         } else if (match_sub_square(s1, &mid, &v2) &&
                    match_neg_square_term(mid, &v1)) {
            return is_unorm16_snorm_decode(v1) && is_unorm16_snorm_decode(v2);
         } else {
            return false;
         }
      } else if (scalar_is_const_bits(s1, FLOAT_ONE_BITS)) {
         if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_fneg) {
            sum = nir_scalar_chase_alu_src(s0, 0);
         } else if (match_sub_square(s0, &mid, &v2) &&
                    match_neg_square_term(mid, &v1)) {
            return is_unorm16_snorm_decode(v1) && is_unorm16_snorm_decode(v2);
         } else {
            return false;
         }
      } else {
         return false;
      }
   } else {
      return false;
   }

   return match_sum_of_squares(sum, &v1, &v2) &&
          is_unorm16_snorm_decode(v1) &&
          is_unorm16_snorm_decode(v2);
}

static bool
clamp_unorm16_unit_z_instr(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_fsqrt || alu->def.bit_size != 32)
      return false;

   const unsigned nc = alu->def.num_components;
   bool matched[NIR_MAX_VEC_COMPONENTS] = {false};
   bool any = false;

   for (unsigned c = 0; c < nc; c++) {
      nir_scalar rad =
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[c]);
      if (match_unit_z_radicand(rad)) {
         matched[c] = true;
         any = true;
      }
   }

   if (!any)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *clamped;

   if (nc == 1) {
      clamped = nir_fmax(b, src, zero);
   } else {
      nir_def *chans[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < nc; c++) {
         nir_def *ch = nir_channel(b, src, c);
         chans[c] = matched[c] ? nir_fmax(b, ch, zero) : ch;
      }
      clamped = nir_vec(b, chans, nc);
   }

   nir_src_rewrite(&alu->src[0].src, clamped);
   for (unsigned c = 0; c < nc; c++)
      alu->src[0].swizzle[c] = c;

   return true;
}

bool
agx_nir_clamp_unorm16_unit_z(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, clamp_unorm16_unit_z_instr,
                              nir_metadata_control_flow, NULL);
}
