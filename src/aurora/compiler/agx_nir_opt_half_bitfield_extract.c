/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Optimize 32-bit bitfield extracts on AGX3 when every consumer accepts a
 * zero-extended 16-bit half natively (iadd, imul, imadshl_agx, u2u16/u2u8):
 *
 * 1. Shared shift for paired low/high-half extracts from the same 32-bit word:
 *       lo = (p >> k) & mask1           (1 <= k <= 15, 1 <= w1 <= 8)
 *       hi = (p >> (k + 16)) [& mask2]  (full remaining bits or 1 <= w2 <= 8)
 *    becomes:
 *       q  = p >> k                     (1 IC op instead of 2)
 *       lo = u2u32(unpack_x(q) & mask1) (1 SCIB op, 0 IC)
 *       hi = u2u32(unpack_y(q) [& mask2]) (0 or 1 SCIB op, 0 IC)
 *
 * 2. High-half small-mask extract:
 *       (p >> 16) & ((1 << w) - 1)      (1 <= w <= 8)
 *    becomes:
 *       u2u32(unpack_y(p) & ((1 << w) - 1)) (1 SCIB op, 0 IC instead of bfeil)
 *
 * Keeping the mask at 16 bits avoids agx_nir_fold_extract16_bfe turning it
 * back into an IC-pipe bfeil while preserving single-instruction bfeil when
 * the result feeds non-widening consumers.
 *
 * p is one 32-bit component, of a scalar or of a vector: once
 * nir_opt_load_store_vectorize has merged a run of word loads (a row of
 * packed RGBA8 texels read from shared memory, say), each word is a channel
 * of one vec4 load and every extract reads it through a swizzle.
 */

static bool
is_small_bitmask(uint64_t mask, unsigned *bits_out)
{
   if (mask == 0 || mask > 0xff)
      return false;
   if (!util_is_power_of_two_nonzero(mask + 1))
      return false;
   *bits_out = util_bitcount64(mask);
   return true;
}

static bool
all_uses_fold_u16_zext(const nir_def *def)
{
   if (list_is_empty(&def->uses))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->def.num_components != 1)
         return false;

      switch (alu->op) {
      case nir_op_u2u8:
      case nir_op_u2u16:
         break;

      case nir_op_iadd: {
         if (alu->def.bit_size != 32)
            return false;
         unsigned idx = (use == &alu->src[0].src) ? 0 : 1;
         nir_alu_src *other = &alu->src[1 - idx];
         /* Small immediate addends (<= 255) are folded into iadd imm forms
          * which agx_lower_agx3_widening_int widens; larger constants become
          * 32-bit registers and keep the native widening register add. */
         if (nir_src_is_const(other->src) && nir_alu_src_as_uint(*other) <= 255)
            return false;
         break;
      }

      case nir_op_imul:
         if (alu->def.bit_size != 32)
            return false;
         break;

      case nir_op_imadshl_agx:
         if (alu->def.bit_size != 32)
            return false;
         if (use != &alu->src[0].src && use != &alu->src[1].src)
            return false;
         if (!nir_src_is_const(alu->src[3].src) ||
             nir_alu_src_as_uint(alu->src[3]) != 0)
            return false;
         break;

      default:
         return false;
      }
   }

   return true;
}

static bool
is_word(nir_scalar s)
{
   return s.def->bit_size == 32;
}

static bool
match_lo_shifted_extract(nir_instr *instr, nir_scalar *src_out,
                         unsigned *shift_out, unsigned *bits_out)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   if (alu->op == nir_op_ubitfield_extract) {
      nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 2);
      if (!is_word(s0) || !nir_scalar_is_const(s1) ||
          !nir_scalar_is_const(s2))
         return false;
      unsigned k = nir_scalar_as_uint(s1);
      unsigned w = nir_scalar_as_uint(s2);
      if (k >= 1 && k <= 15 && w >= 1 && w <= 8) {
         *src_out = s0;
         *shift_out = k;
         *bits_out = w;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_extract_u8) {
      nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
      if (is_word(s0) && nir_scalar_is_const(s1) &&
          nir_scalar_as_uint(s1) == 1) {
         *src_out = s0;
         *shift_out = 8;
         *bits_out = 8;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_iand) {
      nir_scalar root = nir_get_scalar(&alu->def, 0);
      for (unsigned c = 0; c < 2; ++c) {
         nir_scalar mc = nir_scalar_chase_alu_src(root, c);
         unsigned w = 0;
         if (!nir_scalar_is_const(mc) ||
             !is_small_bitmask(nir_scalar_as_uint(mc), &w))
            continue;

         nir_scalar sh = nir_scalar_chase_alu_src(root, 1 - c);
         if (!nir_scalar_is_alu(sh) || nir_scalar_alu_op(sh) != nir_op_ushr ||
             !list_is_singular(&sh.def->uses))
            continue;

         nir_scalar p = nir_scalar_chase_alu_src(sh, 0);
         nir_scalar ks = nir_scalar_chase_alu_src(sh, 1);
         if (!is_word(p) || !nir_scalar_is_const(ks))
            continue;

         unsigned k = nir_scalar_as_uint(ks) & 31u;
         if (k >= 1 && k <= 15) {
            *src_out = p;
            *shift_out = k;
            *bits_out = w;
            return true;
         }
      }
   }

   return false;
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

static bool
match_hi_extract(nir_instr *instr, nir_scalar p, unsigned k,
                 unsigned *bits_out)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar root = nir_get_scalar(&alu->def, 0);
   const unsigned rem = 16u - k;

   if (alu->op == nir_op_ushr) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (same_scalar(s0, p) && nir_scalar_is_const(s1) &&
          (nir_scalar_as_uint(s1) & 31u) == k + 16u) {
         *bits_out = rem;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_ubitfield_extract) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(root, 2);
      if (!same_scalar(s0, p) || !nir_scalar_is_const(s1) ||
          !nir_scalar_is_const(s2))
         return false;
      if (nir_scalar_as_uint(s1) != k + 16u)
         return false;
      unsigned w = nir_scalar_as_uint(s2);
      if (w >= rem) {
         *bits_out = rem;
         return true;
      }
      if (w >= 1 && w <= 8) {
         *bits_out = w;
         return true;
      }
      return false;
   }

   if (k == 8 && alu->op == nir_op_extract_u8) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (same_scalar(s0, p) && nir_scalar_is_const(s1) &&
          nir_scalar_as_uint(s1) == 3) {
         *bits_out = 8;
         return true;
      }
      return false;
   }

   return false;
}

static bool
match_hi16_masked_extract(nir_instr *instr, nir_scalar *src_out,
                          unsigned *bits_out)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar root = nir_get_scalar(&alu->def, 0);

   if (alu->op == nir_op_ubitfield_extract) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(root, 2);
      if (is_word(s0) && nir_scalar_is_const(s1) && nir_scalar_is_const(s2) &&
          nir_scalar_as_uint(s1) == 16) {
         unsigned w = nir_scalar_as_uint(s2);
         if (w >= 1 && w <= 8) {
            *src_out = s0;
            *bits_out = w;
            return true;
         }
      }
      return false;
   }

   if (alu->op == nir_op_extract_u8) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (is_word(s0) && nir_scalar_is_const(s1) &&
          nir_scalar_as_uint(s1) == 2) {
         *src_out = s0;
         *bits_out = 8;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_iand) {
      for (unsigned c = 0; c < 2; ++c) {
         nir_scalar mc = nir_scalar_chase_alu_src(root, c);
         unsigned w = 0;
         if (!nir_scalar_is_const(mc) ||
             !is_small_bitmask(nir_scalar_as_uint(mc), &w))
            continue;

         nir_scalar hi = nir_scalar_chase_alu_src(root, 1 - c);
         if (!nir_scalar_is_alu(hi))
            continue;

         nir_op op = nir_scalar_alu_op(hi);
         if (op == nir_op_extract_u16) {
            nir_scalar p = nir_scalar_chase_alu_src(hi, 0);
            nir_scalar idx = nir_scalar_chase_alu_src(hi, 1);
            if (is_word(p) && nir_scalar_is_const(idx) &&
                nir_scalar_as_uint(idx) == 1) {
               *src_out = p;
               *bits_out = w;
               return true;
            }
         } else if (op == nir_op_u2u32) {
            nir_scalar unp = nir_scalar_chase_alu_src(hi, 0);
            if (nir_scalar_is_alu(unp) &&
                nir_scalar_alu_op(unp) == nir_op_unpack_32_2x16_split_y) {
               nir_scalar p = nir_scalar_chase_alu_src(unp, 0);
               if (is_word(p)) {
                  *src_out = p;
                  *bits_out = w;
                  return true;
               }
            }
         } else if (op == nir_op_ushr) {
            nir_scalar p = nir_scalar_chase_alu_src(hi, 0);
            nir_scalar ks = nir_scalar_chase_alu_src(hi, 1);
            if (is_word(p) && nir_scalar_is_const(ks) &&
                (nir_scalar_as_uint(ks) & 31u) == 16) {
               *src_out = p;
               *bits_out = w;
               return true;
            }
         }
      }
   }

   return false;
}

bool
agx_nir_opt_half_bitfield_extract(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool indexed = false;
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         /* Pass 1: share q = ushr(p, k) across paired low- and high-half
          * extracts at bit offsets k and k + 16 in the same block. */
         nir_foreach_instr_safe(instr, block) {
            nir_scalar p;
            unsigned k = 0, w1 = 0;
            if (!match_lo_shifted_extract(instr, &p, &k, &w1))
               continue;

            nir_alu_instr *lo_alu = nir_instr_as_alu(instr);
            if (!all_uses_fold_u16_zext(&lo_alu->def))
               continue;

            if (!indexed) {
               nir_index_instrs(impl);
               indexed = true;
            }

            nir_instr *earliest = instr;
            bool found_hi = false;
            nir_foreach_use(use, p.def) {
               if (nir_src_is_if(use))
                  continue;
               nir_instr *cand = nir_src_use_instr(use);
               if (cand == instr || cand->block != block)
                  continue;
               unsigned w2 = 0;
               if (!match_hi_extract(cand, p, k, &w2))
                  continue;
               if (!all_uses_fold_u16_zext(&nir_instr_as_alu(cand)->def))
                  continue;
               found_hi = true;
               if (cand->index < earliest->index)
                  earliest = cand;
            }

            if (!found_hi)
               continue;

            b.cursor = nir_before_instr(earliest);
            nir_def *q = nir_ushr_imm(&b, nir_channel(&b, p.def, p.comp), k);
            nir_def *q_lo = nir_unpack_32_2x16_split_x(&b, q);
            nir_def *q_hi = nir_unpack_32_2x16_split_y(&b, q);

            b.cursor = nir_before_instr(instr);
            nir_def *lo_rep =
               nir_u2u32(&b, nir_iand_imm(&b, q_lo, (1u << w1) - 1));
            nir_def_rewrite_uses(&lo_alu->def, lo_rep);

            const unsigned rem = 16u - k;
            nir_foreach_use_safe(use, p.def) {
               if (nir_src_is_if(use))
                  continue;
               nir_instr *cand = nir_src_use_instr(use);
               if (cand->block != block)
                  continue;
               unsigned w2 = 0;
               if (!match_hi_extract(cand, p, k, &w2))
                  continue;
               nir_alu_instr *hi_alu = nir_instr_as_alu(cand);
               if (!all_uses_fold_u16_zext(&hi_alu->def))
                  continue;

               b.cursor = nir_before_instr(cand);
               nir_def *h = q_hi;
               if (w2 < rem)
                  h = nir_iand_imm(&b, h, (1u << w2) - 1);
               nir_def_rewrite_uses(&hi_alu->def, nir_u2u32(&b, h));
            }

            impl_progress = true;
         }

         /* Pass 2: lower standalone high-half small-mask extracts
          * ((p >> 16) & mask, mask <= 0xff) to 16-bit SCIB AND + u2u32 when
          * all consumers fold zero-extended halves natively. */
         nir_foreach_instr_safe(instr, block) {
            nir_scalar p;
            unsigned w = 0;
            if (!match_hi16_masked_extract(instr, &p, &w))
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!all_uses_fold_u16_zext(&alu->def))
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *hi =
               nir_unpack_32_2x16_split_y(&b, nir_channel(&b, p.def, p.comp));
            nir_def *rep = nir_u2u32(&b, nir_iand_imm(&b, hi, (1u << w) - 1));
            nir_def_replace(&alu->def, rep);
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * Check whether a 32-bit scalar integer SSA def is provably within [lo, hi]
 * (signed 32-bit bounds) from simple local clamps or arithmetic right shifts.
 */
static bool
scalar_in_signed_range(nir_scalar s, int32_t lo, int32_t hi)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;

   if (nir_scalar_is_const(s)) {
      int32_t v = (int32_t)nir_scalar_as_int(s);
      return v >= lo && v <= hi;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ishr) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         unsigned k = nir_scalar_as_uint(sh) & 31u;
         if (k >= 1 && k <= 31) {
            int64_t rlo = -(INT64_C(1) << (31 - k));
            int64_t rhi = (INT64_C(1) << (31 - k)) - 1;
            return rlo >= lo && rhi <= hi;
         }
      }
      return false;
   }

   if (op == nir_op_ibitfield_extract) {
      nir_scalar w = nir_scalar_chase_alu_src(s, 2);
      if (nir_scalar_is_const(w)) {
         unsigned bits = nir_scalar_as_uint(w);
         if (bits >= 1 && bits <= 31) {
            int64_t rlo = -(INT64_C(1) << (bits - 1));
            int64_t rhi = (INT64_C(1) << (bits - 1)) - 1;
            return rlo >= lo && rhi <= hi;
         }
      }
      return false;
   }

   if (op == nir_op_i2i32) {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      unsigned bits = src.def->bit_size;
      if (bits == 8 || bits == 16) {
         int64_t rlo = -(INT64_C(1) << (bits - 1));
         int64_t rhi = (INT64_C(1) << (bits - 1)) - 1;
         return rlo >= lo && rhi <= hi;
      }
      return false;
   }

   /* Match imin(imax(x, c_lo), c_hi) and imax(imin(x, c_hi), c_lo). */
   if (op == nir_op_imin || op == nir_op_imax) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c, inner;
      if (nir_scalar_is_const(a)) {
         c = a;
         inner = b;
      } else if (nir_scalar_is_const(b)) {
         c = b;
         inner = a;
      } else {
         return false;
      }

      int32_t cv = (int32_t)nir_scalar_as_int(c);
      if (!nir_scalar_is_alu(inner))
         return false;

      nir_op inner_op = nir_scalar_alu_op(inner);
      if ((op == nir_op_imin && inner_op == nir_op_imax) ||
          (op == nir_op_imax && inner_op == nir_op_imin)) {
         nir_scalar ia = nir_scalar_chase_alu_src(inner, 0);
         nir_scalar ib = nir_scalar_chase_alu_src(inner, 1);
         nir_scalar ic;
         if (nir_scalar_is_const(ia))
            ic = ia;
         else if (nir_scalar_is_const(ib))
            ic = ib;
         else
            return false;

         int32_t icv = (int32_t)nir_scalar_as_int(ic);
         int32_t rlo = (op == nir_op_imax) ? cv : icv;
         int32_t rhi = (op == nir_op_imin) ? cv : icv;
         /* Clamp preserves range only when min/max bounds are ordered. */
         if (rlo <= rhi && rlo >= lo && rhi <= hi)
            return true;
      }
   }

   return false;
}

static bool
match_packed_16_of_2x8(nir_scalar h, nir_scalar *b0_out, nir_scalar *b1_out)
{
   h = nir_scalar_chase_movs(h);
   if (h.def->bit_size != 16 || !nir_scalar_is_alu(h) ||
       nir_scalar_alu_op(h) != nir_op_ior)
      return false;

   for (unsigned side = 0; side < 2; ++side) {
      nir_scalar lo = nir_scalar_chase_alu_src(h, side);
      nir_scalar hi = nir_scalar_chase_alu_src(h, 1 - side);

      if (!nir_scalar_is_alu(lo) || nir_scalar_alu_op(lo) != nir_op_u2u16)
         continue;
      nir_scalar lo8 = nir_scalar_chase_alu_src(lo, 0);
      if (lo8.def->bit_size != 8)
         continue;

      if (!nir_scalar_is_alu(hi) || nir_scalar_alu_op(hi) != nir_op_ishl)
         continue;
      nir_scalar sh_src = nir_scalar_chase_alu_src(hi, 0);
      nir_scalar sh_amt = nir_scalar_chase_alu_src(hi, 1);
      if (!nir_scalar_is_const(sh_amt) ||
          (nir_scalar_as_uint(sh_amt) & 15u) != 8)
         continue;
      if (!nir_scalar_is_alu(sh_src) ||
          nir_scalar_alu_op(sh_src) != nir_op_u2u16)
         continue;
      nir_scalar hi8 = nir_scalar_chase_alu_src(sh_src, 0);
      if (hi8.def->bit_size != 8)
         continue;

      *b0_out = lo8;
      *b1_out = hi8;
      return true;
   }

   return false;
}

static bool
match_packed_32_of_4x8(nir_scalar w, nir_scalar bytes_out[4])
{
   w = nir_scalar_chase_movs(w);
   if (w.def->bit_size != 32 || !nir_scalar_is_alu(w) ||
       nir_scalar_alu_op(w) != nir_op_pack_32_2x16_split)
      return false;

   nir_scalar lo16 = nir_scalar_chase_alu_src(w, 0);
   nir_scalar hi16 = nir_scalar_chase_alu_src(w, 1);
   return match_packed_16_of_2x8(lo16, &bytes_out[0], &bytes_out[1]) &&
          match_packed_16_of_2x8(hi16, &bytes_out[2], &bytes_out[3]);
}

static bool
match_signed_byte_extract(nir_alu_instr *alu, nir_scalar *word_out,
                          unsigned *byte_idx_out)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar root = nir_get_scalar(&alu->def, 0);
   if (alu->op == nir_op_ibitfield_extract) {
      nir_scalar w = nir_scalar_chase_alu_src(root, 0);
      nir_scalar off = nir_scalar_chase_alu_src(root, 1);
      nir_scalar width = nir_scalar_chase_alu_src(root, 2);
      if (w.def->bit_size == 32 && nir_scalar_is_const(off) &&
          nir_scalar_is_const(width) && nir_scalar_as_uint(width) == 8) {
         unsigned o = nir_scalar_as_uint(off);
         if (o == 0 || o == 8 || o == 16 || o == 24) {
            *word_out = w;
            *byte_idx_out = o / 8;
            return true;
         }
      }
      return false;
   }

   if (alu->op != nir_op_ishr)
      return false;

   nir_scalar sh_r = nir_scalar_chase_alu_src(root, 1);
   if (!nir_scalar_is_const(sh_r) || (nir_scalar_as_uint(sh_r) & 31u) != 24)
      return false;

   nir_scalar src = nir_scalar_chase_alu_src(root, 0);
   if (nir_scalar_is_alu(src) && nir_scalar_alu_op(src) == nir_op_ishl) {
      nir_scalar sh_l = nir_scalar_chase_alu_src(src, 1);
      if (nir_scalar_is_const(sh_l)) {
         unsigned l = nir_scalar_as_uint(sh_l) & 31u;
         if (l == 24 || l == 16 || l == 8) {
            *word_out = nir_scalar_chase_alu_src(src, 0);
            *byte_idx_out = (24 - l) / 8;
            return true;
         }
      }
   }

   *word_out = src;
   *byte_idx_out = 3;
   return true;
}

/*
 * Bypass pack-then-extract sequences where 4 8-bit values are packed into a
 * 32-bit word via pack_32_2x16_split(ior(u2u16(b0), ishl(u2u16(b1), 8)), ...)
 * and immediately extracted back as signed 8-bit lanes (as lowered from
 * quantized integer dot products / DP4A chains).
 *
 * When the packed byte came from u2u8(x) with x already proven in [-128, 127],
 * sign-extending byte k recovers x directly with zero instructions.
 */
bool
agx_nir_opt_bypass_packed_byte_extract(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            nir_scalar word;
            unsigned byte_idx = 0;
            if (!match_signed_byte_extract(alu, &word, &byte_idx))
               continue;

            nir_scalar bytes[4];
            if (!match_packed_32_of_4x8(word, bytes))
               continue;

            nir_scalar bk = nir_scalar_chase_movs(bytes[byte_idx]);
            if (nir_scalar_is_alu(bk) && nir_scalar_alu_op(bk) == nir_op_u2u8) {
               nir_scalar src32 = nir_scalar_chase_alu_src(bk, 0);
               if (scalar_in_signed_range(src32, -128, 127)) {
                  b.cursor = nir_before_instr(instr);
                  nir_def *rep = nir_mov_scalar(&b, src32);
                  nir_def_replace(&alu->def, rep);
                  impl_progress = true;
                  continue;
               }
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
ssa_is_narrowed_half(const nir_def *ssa, const BITSET_WORD *narrowed,
                     unsigned ssa_alloc)
{
   if (narrowed && ssa->index < ssa_alloc && BITSET_TEST(narrowed, ssa->index))
      return true;

   const nir_instr *def_instr = nir_def_instr(ssa);
   if (def_instr->type == nir_instr_type_alu) {
      const nir_alu_instr *def_alu = nir_instr_as_alu(def_instr);
      if ((def_alu->op == nir_op_i2i32 || def_alu->op == nir_op_u2u32) &&
          def_alu->src[0].src.ssa->bit_size == 16)
         return true;
   }

   return false;
}

/*
 * Check whether every use of a 32-bit scalar value in [-32768, 32767] natively
 * accepts a sign-extended 16-bit half operand on AGX3B without emitting an
 * explicit SIGNEXT legalization sequence (matching agx_lower_agx3_widening_int).
 */
static bool
use_folds_agx3b_s16_sext(const nir_def *def, const nir_src *use,
                         const BITSET_WORD *narrowed, unsigned ssa_alloc)
{
   if (nir_src_is_if(use))
      return false;

   nir_instr *user = nir_src_use_instr(use);
   if (user->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(user);
   if (alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_i2i16:
      return true;

   case nir_op_iadd:
   case nir_op_isub: {
      if (alu->def.bit_size != 32)
         return false;
      unsigned idx = (use == &alu->src[0].src) ? 0 : 1;
      nir_alu_src *other = &alu->src[1 - idx];
      /* Small immediates (<= 255) stay inline immediates in agx_optimizer,
       * which have no mixed-width encoding on AGX3B. */
      if (nir_src_is_const(other->src) &&
          nir_alu_src_as_uint(*other) <= 255)
         return false;
      return true;
   }

   case nir_op_imul: {
      if (alu->def.bit_size != 32)
         return false;
      /* Both 0..255 immediates (inline) and >255 constants (materialized into
       * 32-bit regs by agx_materialize_agx3_alu_constants) are natively
       * encoded with a 16-bit half multiplicand on AGX3B. */
      return true;
   }

   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      if (alu->def.bit_size != 32 || !nir_src_is_const(alu->src[3].src))
         return false;
      unsigned shift = nir_alu_src_as_uint(alu->src[3]);
      if (shift == 0) {
         if (use != &alu->src[0].src && use != &alu->src[1].src)
            return false;
         /* Addend must be #0 or a 32-bit register (not a 1..255 immediate,
          * and not narrowed to 16-bit). */
         if (nir_src_is_const(alu->src[2].src)) {
            uint32_t c = nir_alu_src_as_uint(alu->src[2]);
            if (c != 0 && c <= 255)
               return false;
         } else if (ssa_is_narrowed_half(alu->src[2].src.ssa, narrowed,
                                         ssa_alloc)) {
            return false;
         }
         return true;
      }

      /* Shifted iadd d32, acc32, s16, shift=1..4 (non-negated only), or
       * self-scaled forms `imadshl_agx(0, 1, x, k)` (= x * (1<<k)) and
       * `imadshl_agx(x, 1, x, k)` (= x * (1 + (1<<k))) which rewrite to a
       * single native 16-bit widening `imul(x, #imm)`. */
      if (alu->op == nir_op_imadshl_agx && shift >= 1 && shift <= 4) {
         nir_alu_src *a = &alu->src[0];
         nir_alu_src *m = &alu->src[1];
         nir_alu_src *acc = NULL;
         if (nir_src_is_const(m->src) && nir_alu_src_as_uint(*m) == 1)
            acc = a;
         else if (nir_src_is_const(a->src) && nir_alu_src_as_uint(*a) == 1)
            acc = m;
         if (!acc)
            return false;
         if (use == &alu->src[2].src &&
             nir_src_is_const(acc->src) && nir_alu_src_as_uint(*acc) == 0)
            return true;
         if (acc->src.ssa == def && alu->src[2].src.ssa == def)
            return true;
         if (use != &alu->src[2].src || nir_src_is_const(acc->src) ||
             acc->src.ssa == def)
            return false;
         if (ssa_is_narrowed_half(acc->src.ssa, narrowed, ssa_alloc))
            return false;
         return true;
      }

      return false;
   }

   default:
      return false;
   }
}

/*
 * When a 32-bit signed extract is rewritten to 16-bit (`u2u16(v)`), fold
 * extracts from the top of the low or high 16-bit half directly into a single
 * 16-bit arithmetic right shift (`asr.s16`):
 *   - ishr(ishl(w, 16), k) / ibfe(w, off, 16 - off) / extract_i8(w, 1)
 *       -> ishr(u2u16(w), k - 16)            (saves the 32-bit shl/bfi!)
 *   - ishr(w, k) / ibfe(w, k, 32 - k) / extract_i8(w, 3)   (16 <= k <= 31)
 *       -> ishr(unpack_32_2x16_split_y(w), k - 16) (16-bit dest, 0 extra ops)
 */
static bool
match_signed_half_asr_extract(nir_alu_instr *alu, nir_scalar *word_out,
                              bool *high_half_out, unsigned *shift_out,
                              bool *saves_instr_out)
{
   nir_scalar root = nir_get_scalar(&alu->def, 0);

   if (alu->op == nir_op_ishr) {
      nir_scalar s0 = nir_scalar_chase_alu_src(root, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(root, 1);
      if (!nir_scalar_is_const(s1))
         return false;
      unsigned k = nir_scalar_as_uint(s1) & 31u;
      if (k < 16 || k > 31)
         return false;

      if (nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_ishl) {
         nir_scalar w = nir_scalar_chase_alu_src(s0, 0);
         nir_scalar sl = nir_scalar_chase_alu_src(s0, 1);
         if (w.def->bit_size == 32 && nir_scalar_is_const(sl) &&
             (nir_scalar_as_uint(sl) & 31u) == 16u) {
            *word_out = w;
            *high_half_out = false;
            *shift_out = k - 16u;
            *saves_instr_out = true;
            return true;
         }
      }

      if (s0.def->bit_size == 32 && list_is_singular(&s0.def->uses)) {
         *word_out = s0;
         *high_half_out = true;
         *shift_out = k - 16u;
         *saves_instr_out = false;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_ibitfield_extract) {
      nir_scalar w = nir_scalar_chase_alu_src(root, 0);
      nir_scalar off_s = nir_scalar_chase_alu_src(root, 1);
      nir_scalar bits_s = nir_scalar_chase_alu_src(root, 2);
      if (w.def->bit_size != 32 || !nir_scalar_is_const(off_s) ||
          !nir_scalar_is_const(bits_s))
         return false;
      unsigned off = nir_scalar_as_uint(off_s);
      unsigned bits = nir_scalar_as_uint(bits_s);
      if (bits == 0 || bits > 16)
         return false;
      if (off + bits == 16) {
         *word_out = w;
         *high_half_out = false;
         *shift_out = off;
         *saves_instr_out = true;
         return true;
      }
      if (off >= 16 && off + bits == 32 && list_is_singular(&w.def->uses)) {
         *word_out = w;
         *high_half_out = true;
         *shift_out = off - 16u;
         *saves_instr_out = false;
         return true;
      }
      return false;
   }

   if (alu->op == nir_op_extract_i8) {
      nir_scalar w = nir_scalar_chase_alu_src(root, 0);
      nir_scalar idx_s = nir_scalar_chase_alu_src(root, 1);
      if (w.def->bit_size != 32 || !nir_scalar_is_const(idx_s))
         return false;
      unsigned idx = nir_scalar_as_uint(idx_s);
      if (idx == 1 || (idx == 3 && list_is_singular(&w.def->uses))) {
         *word_out = w;
         *high_half_out = (idx == 3);
         *shift_out = 8u;
         *saves_instr_out = (idx == 1);
         return true;
      }
      return false;
   }

   return false;
}

/*
 * On AGX3B, narrow long-lived 32-bit scalar values provably in [-32768, 32767]
 * (e.g. arithmetic byte extracts `ishr(x, 24)` or clamped INT8 activations)
 * to 16-bit signed halves via `i2i32(u2u16(v))` when consumers natively widen
 * 16-bit signed half operands in IMAD/IADD:
 * - If every use folds natively, rewrite all uses so the upper 16 bits die
 *   immediately after the producer.
 * - Otherwise, if every cross-block use folds natively (and there is at least
 *   one cross-block use), keep same-block non-folding uses on the 32-bit def
 *   and rewrite all cross-block uses to the narrowed half so only 16 bits
 *   remain live across block boundaries at zero instruction cost.
 */
bool
agx_nir_opt_narrow_signed_half(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      unsigned ssa_alloc = 0;
      BITSET_WORD *narrowed = NULL;
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         for (nir_instr *instr = nir_block_first_instr(block); instr;
              instr = nir_instr_next(instr)) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 32 || alu->def.num_components != 1)
               continue;

            /* Avoid re-wrapping an existing i2i32(u2u16(...)). */
            if (alu->op == nir_op_i2i32)
               continue;

            if (list_is_empty(&alu->def.uses))
               continue;

            nir_scalar sc = nir_get_scalar(&alu->def, 0);
            if (!scalar_in_signed_range(sc, -32768, 32767))
               continue;

            bool all_fold = true;
            bool all_cross_fold = true;
            unsigned use_count = 0;
            unsigned cross_count = 0;
            unsigned non_fold_total = 0;
            unsigned non_fold_cross = 0;
            nir_block *seen_cross_blks[4] = {NULL};
            unsigned distinct_cross_blks = 0;

            nir_foreach_use_including_if(use, &alu->def) {
               use_count++;
               nir_block *ub = nir_src_get_block(use);
               const bool is_cross = nir_src_is_if(use) || ub != block;
               const bool folds =
                  use_folds_agx3b_s16_sext(&alu->def, use, narrowed, ssa_alloc);
               if (!folds) {
                  all_fold = false;
                  non_fold_total++;
                  if (is_cross) {
                     all_cross_fold = false;
                     non_fold_cross++;
                  }
               }
               if (is_cross) {
                  cross_count++;
                  if (distinct_cross_blks < ARRAY_SIZE(seen_cross_blks)) {
                     bool found = false;
                     for (unsigned k = 0; k < distinct_cross_blks; ++k) {
                        if (seen_cross_blks[k] == ub) {
                           found = true;
                           break;
                        }
                     }
                     if (!found)
                        seen_cross_blks[distinct_cross_blks++] = ub;
                  }
               }
            }

            const unsigned fold_total = use_count - non_fold_total;
            const unsigned fold_cross = cross_count - non_fold_cross;
            /* On AGX3B, a non-folding use of i2i32(u2u16(v)) legalizes to a
             * single native widening `imad d32, s16, #1, #0`. When a value
             * spans multiple blocks and almost all uses fold natively, paying
             * 1-2 single-op sign-extensions still saves a live half-register
             * across every intervening block. */
            const bool mostly_fold_cross =
               distinct_cross_blks >= 2 && non_fold_cross <= 2 &&
               fold_cross >= 4 && fold_cross >= 4 * non_fold_cross;
            const bool mostly_fold_all =
               mostly_fold_cross && non_fold_total <= 2 &&
               fold_total >= 4 * non_fold_total;

            nir_scalar ext_word = {0};
            bool ext_high_half = false;
            unsigned ext_shift = 0;
            bool ext_saves_instr = false;
            const bool direct_half_asr = match_signed_half_asr_extract(
               alu, &ext_word, &ext_high_half, &ext_shift, &ext_saves_instr);

            const bool rewrite_all =
               (all_fold &&
                (use_count >= 2 || cross_count > 0 || ext_saves_instr)) ||
               mostly_fold_all;
            const bool rewrite_cross_only =
               !rewrite_all &&
               ((all_cross_fold && cross_count > 0) || mostly_fold_cross);
            if (!rewrite_all && !rewrite_cross_only)
               continue;

            if (rewrite_all) {
               if (!narrowed) {
                  nir_index_ssa_defs(impl);
                  ssa_alloc = impl->ssa_alloc;
                  narrowed =
                     rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(ssa_alloc));
               }
               if (alu->def.index < ssa_alloc)
                  BITSET_SET(narrowed, alu->def.index);
            }

            b.cursor = nir_after_instr(instr);
            nir_def *half;
            if (rewrite_all && direct_half_asr) {
               nir_def *word = nir_mov_scalar(&b, ext_word);
               nir_def *h = ext_high_half ? nir_unpack_32_2x16_split_y(&b, word)
                                          : nir_u2u16(&b, word);
               half = ext_shift ? nir_ishr_imm(&b, h, ext_shift) : h;
            } else {
               half = nir_u2u16(&b, &alu->def);
            }
            nir_def *ext = nir_i2i32(&b, half);

            /* First rewrite self-scaled shifted adds (`imadshl_agx(0|def, 1,
             * def, k)`) into native 16-bit-widening `imul(ext, mul)`. Restart
             * after each replacement because `def` appears twice when acc==def. */
            bool replaced_self_scale;
            do {
               replaced_self_scale = false;
               nir_foreach_use(use, &alu->def) {
                  if (nir_src_is_if(use))
                     continue;
                  nir_instr *user = nir_src_use_instr(use);
                  if (user == nir_def_instr(half))
                     continue;
                  if (!rewrite_all && user->block == block)
                     continue;
                  if (user->type != nir_instr_type_alu)
                     continue;

                  nir_alu_instr *ualu = nir_instr_as_alu(user);
                  if (ualu->op != nir_op_imadshl_agx ||
                      !nir_src_is_const(ualu->src[3].src))
                     continue;
                  unsigned shift = nir_alu_src_as_uint(ualu->src[3]);
                  if (shift < 1 || shift > 4 ||
                      ualu->src[2].src.ssa != &alu->def)
                     continue;
                  nir_alu_src *a = &ualu->src[0];
                  nir_alu_src *m = &ualu->src[1];
                  nir_alu_src *acc = NULL;
                  if (nir_src_is_const(m->src) &&
                      nir_alu_src_as_uint(*m) == 1)
                     acc = a;
                  else if (nir_src_is_const(a->src) &&
                           nir_alu_src_as_uint(*a) == 1)
                     acc = m;
                  if (!acc ||
                      !((nir_src_is_const(acc->src) &&
                         nir_alu_src_as_uint(*acc) == 0) ||
                        acc->src.ssa == &alu->def))
                     continue;

                  const uint32_t mul =
                     (acc->src.ssa == &alu->def ? 1u : 0u) + (1u << shift);
                  b.cursor = nir_before_instr(user);
                  nir_def *rep = nir_imul_imm(&b, ext, mul);
                  nir_def_replace(&ualu->def, rep);
                  replaced_self_scale = true;
                  break;
               }
            } while (replaced_self_scale);

            nir_foreach_use_safe(use, &alu->def) {
               if (nir_src_is_if(use))
                  continue;
               nir_instr *user = nir_src_use_instr(use);
               if (user == nir_def_instr(half))
                  continue;
               if (rewrite_all || user->block != block)
                  nir_src_rewrite(use, ext);
            }

            impl_progress = true;
            /* Advance past newly inserted half/ext instructions; removing a
             * downstream self-scaled imadshl_agx never removes ext. */
            instr = nir_def_instr(ext);
         }
      }

      ralloc_free(narrowed);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
