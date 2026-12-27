/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Population counts written out with masks and shifts (16-bit, 32-bit, and
 * 64-bit SWAR idioms), as shaders without a bitCount() builtin do:
 *
 * 1. Masked tree form:
 *    x = (x & 0x55555555) + ((x >> 1) & 0x55555555);   ... and so on to
 *    x = (x & 0x0000ffff) + ((x >> 16) [& 0x0000ffff]);
 *
 * 2. Hacker's Delight unmasked tree form:
 *    x -= (x >> 1) & 0x55555555;
 *    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
 *    x = (x + (x >> 4)) & 0x0f0f0f0f;
 *    x = x + (x >> 8);
 *    x = x + (x >> 16);
 *    c = x & 0x3f;   (or 0x7f / 0xff)
 *
 * 3. Multiply form (16/32/64-bit):
 *    x -= (x >> 1) & 0x55..55;   (or pre-masked add form)
 *    x = (x & 0x33..33) + ((x >> 2) & 0x33..33);
 *    x = (x + (x >> 4)) & 0x0f..0f;   (or pre-masked add form)
 *    c = (x * 0x01..01) >> (bits - 8);
 *
 * Each level also recognizes algebraic-folded ((v & (m << sh)) >> sh) forms.
 * AGX counts 16-bit and 32-bit bits in one instruction (and 64-bit in two
 * 32-bit popcounts + one add).
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

static uint64_t
repeat_mask(uint64_t pattern64, unsigned bits)
{
   if (bits == 64)
      return pattern64;
   return pattern64 & ((1ull << bits) - 1ull);
}

static bool
is_op(nir_scalar s, nir_op op, unsigned bits)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op &&
          s.def->bit_size == bits;
}

static bool
is_imm(nir_scalar s, uint64_t v)
{
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == v;
}

static bool
same(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

/* s = v & m */
static bool
match_and(nir_scalar s, uint64_t m, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iand, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      if (is_imm(nir_scalar_chase_alu_src(s, i), m)) {
         *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         return true;
      }
   }
   return false;
}

/* s = v & const_mask */
static bool
match_and_const(nir_scalar s, unsigned bits, nir_scalar *v, uint64_t *mask_out)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iand, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(c)) {
         *mask_out = nir_scalar_as_uint(c);
         *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         return true;
      }
   }
   return false;
}

/* s = v >> sh */
static bool
match_shr(nir_scalar s, unsigned sh, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_ushr, bits) || !is_imm(nir_scalar_chase_alu_src(s, 1), sh))
      return false;
   *v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   return true;
}

/* s = (v >> sh) & m, or ((v & (m << sh)) >> sh), or unmasked (v >> (bits/2)) */
static bool
match_shifted_mask(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   nir_scalar tmp;
   if (match_and(s, m, bits, &tmp) && match_shr(tmp, sh, bits, v))
      return true;

   uint64_t hi_mask = repeat_mask(m << sh, bits);
   if ((hi_mask >> sh) == m && match_shr(s, sh, bits, &tmp) &&
       match_and(tmp, hi_mask, bits, v))
      return true;

   if (sh * 2 == bits && m == ((1ull << sh) - 1ull) &&
       match_shr(s, sh, bits, v))
      return true;

   return false;
}

/* s = v + (v >> sh) */
static bool
match_add_shr(nir_scalar s, unsigned sh, unsigned bits, nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iadd, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      nir_scalar b;
      if (match_shr(nir_scalar_chase_alu_src(s, 1 - i), sh, bits, &b) &&
          same(a, b)) {
         *v = a;
         return true;
      }
   }
   return false;
}

/* s = (v & m) + ((v >> sh) & m) (accepting (v & (m << sh)) >> sh and unmasked
 * half-width final shift). */
static bool
match_level_masked(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iadd, bits))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a, b;
      if (match_and(nir_scalar_chase_alu_src(s, i), m, bits, &a) &&
          match_shifted_mask(nir_scalar_chase_alu_src(s, 1 - i), m, sh, bits,
                             &b) &&
          same(a, b)) {
         *v = a;
         return true;
      }
   }
   return false;
}

/* s = (v & m) + ((v >> sh) & m) OR (v + (v >> sh)) & m (valid for sh >= 4). */
static bool
match_level_either(nir_scalar s, uint64_t m, unsigned sh, unsigned bits,
                   nir_scalar *v)
{
   if (match_level_masked(s, m, sh, bits, v))
      return true;

   nir_scalar tmp;
   return match_and(s, m, bits, &tmp) && match_add_shr(tmp, sh, bits, v);
}

/* Level 1: 2-bit pair counts via add or Hacker's Delight subtract form. */
static bool
match_level1(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t m1 = repeat_mask(UINT64_C(0x5555555555555555), bits);
   if (match_level_masked(s, m1, 1, bits, x))
      return true;

   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_isub, bits))
      return false;

   nir_scalar xx = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar t;
   if (!match_shifted_mask(nir_scalar_chase_alu_src(s, 1), m1, 1, bits, &t) ||
       !same(t, xx))
      return false;

   *x = xx;
   return true;
}

/* Levels 1..3 producing per-byte popcounts in [0, 8]. */
static bool
match_byte_sums(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t m2 = repeat_mask(UINT64_C(0x3333333333333333), bits);
   const uint64_t m3 = repeat_mask(UINT64_C(0x0f0f0f0f0f0f0f0f), bits);
   nir_scalar l2, l1;
   return match_level_either(s, m3, 4, bits, &l2) &&
          match_level_masked(l2, m2, 2, bits, &l1) &&
          match_level1(l1, bits, x);
}

static bool
match_multiply(nir_scalar s, unsigned bits, nir_scalar *x)
{
   const uint64_t mul = repeat_mask(UINT64_C(0x0101010101010101), bits);
   nir_scalar p;
   if (!match_shr(s, bits - 8, bits, &p) || !is_op(p, nir_op_imul, bits))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      if (is_imm(nir_scalar_chase_alu_src(p, i), mul)) {
         nir_scalar q = nir_scalar_chase_movs(nir_scalar_chase_alu_src(p, 1 - i));
         return match_byte_sums(q, bits, x);
      }
   }

   return false;
}

/* Pre-masked final iadd tree (16/32/64-bit). */
static bool
match_tree_add(nir_scalar s, unsigned bits, nir_scalar *x)
{
   if (bits == 16) {
      nir_scalar b3;
      return match_level_masked(s, UINT64_C(0x00ff), 8, 16, &b3) &&
             match_byte_sums(b3, 16, x);
   }

   const uint64_t m4 = repeat_mask(UINT64_C(0x00ff00ff00ff00ff), bits);
   if (bits == 32) {
      nir_scalar l4, b3;
      return match_level_masked(s, UINT64_C(0x0000ffff), 16, 32, &l4) &&
             match_level_either(l4, m4, 8, 32, &b3) &&
             match_byte_sums(b3, 32, x);
   }

   nir_scalar l5, l4, b3;
   return match_level_masked(s, UINT64_C(0x00000000ffffffff), 32, 64, &l5) &&
          match_level_either(l5, UINT64_C(0x0000ffff0000ffff), 16, 64, &l4) &&
          match_level_either(l4, m4, 8, 64, &b3) &&
          match_byte_sums(b3, 64, x);
}

/* Post-masked final iand tree (e.g. Hacker's Delight (v + (v >> 16)) & 0x3f). */
static bool
match_tree_and(nir_scalar s, unsigned bits, nir_scalar *x)
{
   nir_scalar inner;
   uint64_t mask;
   if (!match_and_const(s, bits, &inner, &mask))
      return false;

   if (bits == 16) {
      if ((mask & UINT64_C(0x1f)) != UINT64_C(0x1f) ||
          (mask & ~UINT64_C(0xff)) != 0)
         return false;
      nir_scalar b3;
      return match_add_shr(inner, 8, 16, &b3) && match_byte_sums(b3, 16, x);
   }

   const uint64_t m4 = repeat_mask(UINT64_C(0x00ff00ff00ff00ff), bits);
   if (bits == 32) {
      if ((mask & UINT64_C(0x3f)) != UINT64_C(0x3f))
         return false;
      nir_scalar l4, b3;
      if (!match_add_shr(inner, 16, 32, &l4))
         return false;
      /* Masked level 4 leaves bits [0..15] clean; unmasked level 4 leaves
       * garbage in byte 1, so mask must clear bits >= 8. */
      if ((mask & ~UINT64_C(0xffff)) == 0 &&
          match_level_either(l4, m4, 8, 32, &b3) && match_byte_sums(b3, 32, x))
         return true;
      return (mask & ~UINT64_C(0xff)) == 0 && match_add_shr(l4, 8, 32, &b3) &&
             match_byte_sums(b3, 32, x);
   }

   if ((mask & UINT64_C(0x7f)) != UINT64_C(0x7f))
      return false;
   nir_scalar l5, l4, b3;
   if (!match_add_shr(inner, 32, 64, &l5))
      return false;

   if ((mask & ~UINT64_C(0xffffffff)) == 0 &&
       match_level_either(l5, UINT64_C(0x0000ffff0000ffff), 16, 64, &l4) &&
       match_level_either(l4, m4, 8, 64, &b3) && match_byte_sums(b3, 64, x))
      return true;

   return (mask & ~UINT64_C(0xff)) == 0 && match_add_shr(l5, 16, 64, &l4) &&
          match_add_shr(l4, 8, 64, &b3) && match_byte_sums(b3, 64, x);
}

static bool
pass(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const unsigned bits = alu->def.bit_size;
   if ((bits != 16 && bits != 32 && bits != 64) ||
       alu->def.num_components != 1)
      return false;

   if (alu->op != nir_op_iadd && alu->op != nir_op_ushr &&
       alu->op != nir_op_iand)
      return false;

   nir_scalar s = nir_get_scalar(&alu->def, 0), x;
   bool matched = false;
   if (alu->op == nir_op_iadd)
      matched = match_tree_add(s, bits, &x);
   else if (alu->op == nir_op_iand)
      matched = match_tree_and(s, bits, &x);
   else
      matched = match_multiply(s, bits, &x);

   if (!matched)
      return false;

   b->cursor = nir_after_instr(&alu->instr);
   nir_def *src = nir_channel(b, x.def, x.comp);
   nir_def *count;
   if (bits == 32) {
      count = nir_bit_count(b, src);
   } else if (bits == 16) {
      count = nir_u2u16(b, nir_bit_count(b, src));
   } else {
      nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
      nir_def *hi = nir_unpack_64_2x32_split_y(b, src);
      count = nir_u2u64(b, nir_iadd(b, nir_bit_count(b, lo),
                                    nir_bit_count(b, hi)));
   }
   nir_def_rewrite_uses(&alu->def, count);
   return true;
}

bool
agx_nir_opt_popcount_idiom(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, pass, nir_metadata_control_flow, NULL);
}
