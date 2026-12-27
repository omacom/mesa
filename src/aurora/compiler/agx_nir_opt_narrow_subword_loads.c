/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"

/*
 * Narrow single-use packed 32-bit loads whose sole consumer extracts the
 * sub-word at the exact byte or halfword index that addressed the load.
 *
 * Shaders reading packed uint8/uint16 arrays through a uint32 SSBO (for
 * example `uint v = (buf[off >> 2] >> ((off & 3) * 8)) & 0xff`) lower to:
 *
 *    w = load_agx(base, ushr(off, 2), format=R32_UINT)
 *    v = ubitfield_extract(w, (off & 3) << 3, 8)
 *
 * On little-endian AGX, for every uint32_t `off`:
 *
 *    4ULL * (off >> 2) + (off & 3) == (uint64_t)off
 *    4ULL * (off >> 1) + 2ULL * (off & 1) == 2ULL * (uint64_t)off
 *
 * Because the narrowed load accesses a strict subset of the four bytes read by
 * the original 32-bit load at the exact same program point, it preserves
 * bounds safety and memory ordering while eliminating both the index shift and
 * the shift/mask/extract sequence.
 */

static nir_alu_instr *
single_scalar_alu_use(nir_def *def)
{
   if (!list_is_singular(&def->uses))
      return NULL;

   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return NULL;

   nir_instr *user = nir_src_use_instr(use);
   if (user->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(user);
   if (alu->def.num_components != 1)
      return NULL;

   return alu;
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   return a.def == b.def && a.comp == b.comp;
}

static bool
match_iand_const(nir_scalar s, nir_scalar *other_out, uint64_t *mask_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(s1)) {
      *other_out = s0;
      *mask_out = nir_scalar_as_uint(s1);
      return true;
   }
   if (nir_scalar_is_const(s0)) {
      *other_out = s1;
      *mask_out = nir_scalar_as_uint(s0);
      return true;
   }
   return false;
}

static bool
match_scale_const(nir_scalar s, unsigned shift, nir_scalar *val_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ishl) {
      nir_scalar cnt = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(cnt) && (nir_scalar_as_uint(cnt) & 31u) == shift) {
         *val_out = nir_scalar_chase_alu_src(s, 0);
         return true;
      }
      return false;
   }

   if (op == nir_op_imul || op == nir_op_amul) {
      const uint64_t factor = UINT64_C(1) << shift;
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == factor) {
         *val_out = s0;
         return true;
      }
      if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == factor) {
         *val_out = s1;
         return true;
      }
   }

   return false;
}

/* Match index expressions that select the 32-bit word containing element `off`:
 *   - base == 0:
 *       extract_bytes == 1: ushr(off, 2)
 *       extract_bytes == 2: ushr(off, 1)
 *   - base == AGX_NIR_MEMORY_INDEX_BYTES:
 *       extract_bytes == 1: iand(off, ~3) or ishl(ushr(off, 2), 2)
 *       extract_bytes == 2:
 *         - iand(byte_off, ~3) (halfword at byte_off & ~1; if byte_off = off << 1,
 *           and off <= INT32_MAX, simplifies to element-indexed off)
 *         - ishl(ushr(off, 1), 2) (halfword at 2 * off; if off <= INT32_MAX,
 *           simplifies to element-indexed off, else byte-indexed off << 1)
 */
static bool
match_ushr_const(nir_scalar s, unsigned expected_shift, nir_scalar *src_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ushr)
      return false;

   nir_scalar cnt = nir_scalar_chase_alu_src(s, 1);
   nir_scalar src = nir_scalar_chase_alu_src(s, 0);
   if (!nir_scalar_is_const(cnt) ||
       (nir_scalar_as_uint(cnt) & 31u) != expected_shift ||
       src.def->bit_size != 32)
      return false;

   *src_out = src;
   return true;
}

/* Match a bit-shift expression equal to:
 *   - elem_bytes == 1: (off & 3) * 8   (values 0, 8, 16, 24)
 *   - elem_bytes == 2: (off & 1) * 16  (values 0, 16)
 *
 * When `modulo32_ok` is true (e.g. the shift count of a 32-bit ushr/ishr),
 * bare `off << 3` / `off * 8` (or `off << 4` / `off * 16`) also matches
 * because 32-bit shifts mask the shift count by 31.
 */
static bool
match_subword_bit_shift(nir_scalar s, nir_scalar off, unsigned elem_bytes,
                        bool modulo32_ok)
{
   const unsigned scale_shift = elem_bytes == 1 ? 3u : 4u;
   const uint64_t lane_mask = elem_bytes == 1 ? 3u : 1u;
   const uint64_t shifted_mask = lane_mask << scale_shift; /* 24 or 16 */

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;

   /* Outer mask: ((off << 3) & 24) or ((off << 3) & 31). */
   nir_scalar inner;
   uint64_t outer_mask = 0;
   if (match_iand_const(s, &inner, &outer_mask)) {
      if (outer_mask == shifted_mask || outer_mask == 31u)
         return match_subword_bit_shift(inner, off, elem_bytes, true);
      return false;
   }

   /* Scaled value: (off & 3) << 3 or (off << 3) when mod-32 is guaranteed. */
   nir_scalar scaled_src;
   if (!match_scale_const(s, scale_shift, &scaled_src))
      return false;

   if (modulo32_ok && same_scalar(scaled_src, off))
      return true;

   nir_scalar masked_src;
   uint64_t inner_mask = 0;
   if (match_iand_const(scaled_src, &masked_src, &inner_mask) &&
       inner_mask == lane_mask && same_scalar(masked_src, off))
      return true;

   return false;
}

/* Match a bit-shift expression equal to (byte_off & 2) * 8 (values 0 or 16)
 * for a byte-addressed 16-bit halfword load:
 *   - (byte_off & 2) << 3 / * 8
 *   - (byte_off << 3) & 16  (or & 31 / bare byte_off << 3 if byte_off is even)
 *   - ((byte_off >> 1) & 1) << 4  (or bare (byte_off >> 1) << 4 if modulo32_ok)
 *   - (elem_off & 1) << 4  when byte_off == elem_off << 1
 */
static bool
match_byte_halfword_bit_shift(nir_scalar s, nir_scalar byte_off,
                              bool has_even_elem, nir_scalar elem_off,
                              bool modulo32_ok)
{
   if (has_even_elem &&
       match_subword_bit_shift(s, elem_off, 2u, modulo32_ok))
      return true;

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;

   /* Outer mask: ((byte_off << 3) & 16), or & 31 when byte_off is even, or
    * (((byte_off >> 1) << 4) & 16/31). */
   nir_scalar inner;
   uint64_t outer_mask = 0;
   if (match_iand_const(s, &inner, &outer_mask)) {
      if (outer_mask == 16u || outer_mask == 31u) {
         /* Try ((byte_off >> 1) << 4) & (16|31) first (valid for any byte_off). */
         nir_scalar scaled4;
         nir_scalar half_src;
         if (match_scale_const(inner, 4u, &scaled4)) {
            if (match_ushr_const(scaled4, 1u, &half_src) &&
                same_scalar(half_src, byte_off))
               return true;
            nir_scalar masked4;
            uint64_t mask4 = 0;
            if (match_iand_const(scaled4, &masked4, &mask4) && mask4 == 1u &&
                match_ushr_const(masked4, 1u, &half_src) &&
                same_scalar(half_src, byte_off))
               return true;
         }
         /* (byte_off << 3) & 16 is valid for any byte_off; & 31 requires even. */
         if (outer_mask == 16u || has_even_elem) {
            nir_scalar scaled3;
            if (match_scale_const(inner, 3u, &scaled3)) {
               if (same_scalar(scaled3, byte_off))
                  return true;
               nir_scalar masked3;
               uint64_t mask3 = 0;
               if (match_iand_const(scaled3, &masked3, &mask3) &&
                   mask3 == 2u && same_scalar(masked3, byte_off))
                  return true;
            }
         }
      }
      return false;
   }

   /* ((byte_off >> 1) & 1) << 4 or bare (byte_off >> 1) << 4 when modulo32_ok. */
   nir_scalar scaled4;
   if (match_scale_const(s, 4u, &scaled4)) {
      nir_scalar half_src;
      if (modulo32_ok && match_ushr_const(scaled4, 1u, &half_src) &&
          same_scalar(half_src, byte_off))
         return true;
      nir_scalar masked4;
      uint64_t mask4 = 0;
      if (match_iand_const(scaled4, &masked4, &mask4) && mask4 == 1u &&
          match_ushr_const(masked4, 1u, &half_src) &&
          same_scalar(half_src, byte_off))
         return true;
   }

   /* (byte_off & 2) << 3, or bare byte_off << 3 if even + modulo32_ok. */
   nir_scalar scaled3;
   if (match_scale_const(s, 3u, &scaled3)) {
      if (modulo32_ok && has_even_elem && same_scalar(scaled3, byte_off))
         return true;
      nir_scalar masked3;
      uint64_t mask3 = 0;
      if (match_iand_const(scaled3, &masked3, &mask3) && mask3 == 2u &&
          same_scalar(masked3, byte_off))
         return true;
   }

   return false;
}

struct subword_consumer {
   nir_alu_instr *consumer;
   nir_scalar shift;
   unsigned elem_bytes;
   unsigned result_bits;
   bool is_signed;
   bool modulo32_ok;
};

static bool
match_subword_consumer(nir_intrinsic_instr *load, struct subword_consumer *out)
{
   nir_alu_instr *use = single_scalar_alu_use(&load->def);
   if (!use)
      return false;

   if (use->op == nir_op_ubitfield_extract ||
       use->op == nir_op_ibitfield_extract) {
      nir_scalar src0 = nir_scalar_chase_alu_src(nir_get_scalar(&use->def, 0), 0);
      nir_scalar bit_off = nir_scalar_chase_alu_src(nir_get_scalar(&use->def, 0), 1);
      nir_scalar bits = nir_scalar_chase_alu_src(nir_get_scalar(&use->def, 0), 2);
      if (use->def.bit_size != 32 || src0.def != &load->def ||
          !nir_scalar_is_const(bits))
         return false;

      const uint64_t width = nir_scalar_as_uint(bits);
      if (width != 8u && width != 16u)
         return false;

      out->consumer = use;
      out->shift = bit_off;
      out->elem_bytes = (unsigned)(width / 8u);
      out->result_bits = 32;
      out->is_signed = (use->op == nir_op_ibitfield_extract);
      out->modulo32_ok = false;
      return true;
   }

   if (use->op == nir_op_ushr || use->op == nir_op_ishr) {
      nir_scalar src0 = nir_scalar_chase_alu_src(nir_get_scalar(&use->def, 0), 0);
      nir_scalar shift = nir_scalar_chase_alu_src(nir_get_scalar(&use->def, 0), 1);
      if (use->def.bit_size != 32 || src0.def != &load->def)
         return false;

      nir_alu_instr *mask_use = single_scalar_alu_use(&use->def);
      if (!mask_use)
         return false;

      if (mask_use->op == nir_op_iand && mask_use->def.bit_size == 32) {
         nir_scalar other;
         uint64_t mask = 0;
         if (!match_iand_const(nir_get_scalar(&mask_use->def, 0), &other, &mask) ||
             !same_scalar(other, nir_get_scalar(&use->def, 0)))
            return false;
         if (mask != 0xffu && mask != 0xffffu)
            return false;

         out->consumer = mask_use;
         out->shift = shift;
         out->elem_bytes = mask == 0xffu ? 1u : 2u;
         out->result_bits = 32;
         out->is_signed = false;
         out->modulo32_ok = true;
         return true;
      }

      if (mask_use->op == nir_op_u2u8 || mask_use->op == nir_op_i2i8) {
         out->consumer = mask_use;
         out->shift = shift;
         out->elem_bytes = 1u;
         out->result_bits = 8;
         out->is_signed = (mask_use->op == nir_op_i2i8);
         out->modulo32_ok = true;
         return true;
      }

      if (mask_use->op == nir_op_u2u16 || mask_use->op == nir_op_i2i16) {
         out->consumer = mask_use;
         out->shift = shift;
         out->elem_bytes = 2u;
         out->result_bits = 16;
         out->is_signed = (mask_use->op == nir_op_i2i16);
         out->modulo32_ok = true;
         return true;
      }
   }

   return false;
}

enum narrow_addr_kind {
   NARROW_ADDR_ELEM = 0,       /* base = 0, idx = off */
   NARROW_ADDR_BYTE_DIRECT,    /* base = INDEX_BYTES, idx = off */
   NARROW_ADDR_BYTE_ALIGN2,    /* base = INDEX_BYTES, idx = off & ~1 */
   NARROW_ADDR_BYTE_SHL1,      /* base = INDEX_BYTES, idx = off << 1 */
};

static struct hash_table *
get_range_ht(struct hash_table **range_ht_p)
{
   if (!*range_ht_p)
      *range_ht_p = _mesa_pointer_hash_table_create(NULL);
   return *range_ht_p;
}

static bool
opt_narrow_subword_load(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   struct hash_table **range_ht_p = data;

   if (load->intrinsic != nir_intrinsic_load_agx &&
       load->intrinsic != nir_intrinsic_load_constant_agx)
      return false;

   if (load->def.num_components != 1 || load->def.bit_size != 32 ||
       nir_intrinsic_format(load) != PIPE_FORMAT_R32_UINT ||
       nir_intrinsic_sign_extend(load))
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(load);
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE))
      return false;

   const unsigned base = nir_intrinsic_base(load);
   if (base != 0 && base != AGX_NIR_MEMORY_INDEX_BYTES)
      return false;

   struct subword_consumer cons;
   if (!match_subword_consumer(load, &cons))
      return false;

   nir_scalar idx = nir_scalar_chase_movs(nir_get_scalar(load->src[1].ssa, 0));
   if (idx.def->bit_size != 32 || !nir_scalar_is_alu(idx))
      return false;

   nir_scalar off = {0};
   enum narrow_addr_kind addr_kind = NARROW_ADDR_ELEM;
   bool matched = false;

   if (base == 0) {
      const unsigned idx_shift = cons.elem_bytes == 1 ? 2u : 1u;
      if (match_ushr_const(idx, idx_shift, &off) &&
          match_subword_bit_shift(cons.shift, off, cons.elem_bytes,
                                  cons.modulo32_ok)) {
         addr_kind = NARROW_ADDR_ELEM;
         matched = true;
      }
   } else if (cons.elem_bytes == 1) {
      nir_scalar byte_off;
      uint64_t mask = 0;
      nir_scalar inner;
      if (match_iand_const(idx, &byte_off, &mask) &&
          (mask & 0xffffffffu) == 0xfffffffcu && byte_off.def->bit_size == 32 &&
          match_subword_bit_shift(cons.shift, byte_off, 1u, cons.modulo32_ok)) {
         off = byte_off;
         addr_kind = NARROW_ADDR_ELEM;
         matched = true;
      } else if (match_scale_const(idx, 2u, &inner) &&
                 match_ushr_const(inner, 2u, &byte_off) &&
                 match_subword_bit_shift(cons.shift, byte_off, 1u,
                                         cons.modulo32_ok)) {
         off = byte_off;
         addr_kind = NARROW_ADDR_ELEM;
         matched = true;
      }
   } else {
      /* base == AGX_NIR_MEMORY_INDEX_BYTES && cons.elem_bytes == 2 */
      nir_scalar byte_off;
      uint64_t mask = 0;
      nir_scalar inner;
      if (match_iand_const(idx, &byte_off, &mask) &&
          (mask & 0xffffffffu) == 0xfffffffcu && byte_off.def->bit_size == 32) {
         nir_scalar elem_off = {0};
         const bool has_even_elem =
            match_scale_const(byte_off, 1u, &elem_off) &&
            elem_off.def->bit_size == 32;
         if (match_byte_halfword_bit_shift(cons.shift, byte_off, has_even_elem,
                                           elem_off, cons.modulo32_ok)) {
            if (has_even_elem &&
                nir_unsigned_upper_bound(b->shader, get_range_ht(range_ht_p),
                                         elem_off) <= INT32_MAX) {
               off = elem_off;
               addr_kind = NARROW_ADDR_ELEM;
            } else if (has_even_elem) {
               off = byte_off;
               addr_kind = NARROW_ADDR_BYTE_DIRECT;
            } else {
               off = byte_off;
               addr_kind = NARROW_ADDR_BYTE_ALIGN2;
            }
            matched = true;
         }
      } else if (match_scale_const(idx, 2u, &inner) &&
                 match_ushr_const(inner, 1u, &byte_off) &&
                 match_subword_bit_shift(cons.shift, byte_off, 2u,
                                         cons.modulo32_ok)) {
         off = byte_off;
         if (nir_unsigned_upper_bound(b->shader, get_range_ht(range_ht_p),
                                      byte_off) <= INT32_MAX)
            addr_kind = NARROW_ADDR_ELEM;
         else
            addr_kind = NARROW_ADDR_BYTE_SHL1;
         matched = true;
      }
   }

   if (!matched)
      return false;

   /* Emit the narrowed load at the exact program point of the original load. */
   b->cursor = nir_before_instr(&load->instr);
   nir_def *off_def = nir_mov_scalar(b, off);
   unsigned new_base = 0;
   switch (addr_kind) {
   case NARROW_ADDR_ELEM:
      new_base = 0;
      break;
   case NARROW_ADDR_BYTE_DIRECT:
      new_base = AGX_NIR_MEMORY_INDEX_BYTES;
      break;
   case NARROW_ADDR_BYTE_ALIGN2:
      new_base = AGX_NIR_MEMORY_INDEX_BYTES;
      off_def = nir_iand_imm(b, off_def, 0xfffffffeu);
      break;
   case NARROW_ADDR_BYTE_SHL1:
      new_base = AGX_NIR_MEMORY_INDEX_BYTES;
      off_def = nir_ishl_imm(b, off_def, 1);
      break;
   }

   const enum pipe_format fmt =
      cons.elem_bytes == 1 ? PIPE_FORMAT_R8_UINT : PIPE_FORMAT_R16_UINT;

   nir_def *narrow =
      load->intrinsic == nir_intrinsic_load_constant_agx
         ? nir_load_constant_agx(b, 1, 16, load->src[0].ssa, off_def,
                                 .access = access, .base = new_base,
                                 .format = fmt, .sign_extend = false)
         : nir_load_agx(b, 1, 16, load->src[0].ssa, off_def, .access = access,
                        .base = new_base, .format = fmt, .sign_extend = false);

   b->cursor = nir_before_instr(&cons.consumer->instr);
   nir_def *replacement = narrow;
   if (cons.result_bits == 32) {
      if (!cons.is_signed)
         replacement = nir_u2u32(b, narrow);
      else if (cons.elem_bytes == 1)
         replacement = nir_i2i32(b, nir_i2i8(b, narrow));
      else
         replacement = nir_i2i32(b, narrow);
   } else if (cons.result_bits == 8) {
      replacement = cons.is_signed ? nir_i2i8(b, narrow) : nir_u2u8(b, narrow);
   }

   nir_def_rewrite_uses(&cons.consumer->def, replacement);
   return true;
}

bool
agx_nir_opt_narrow_subword_loads(nir_shader *shader)
{
   struct hash_table *range_ht = NULL;
   bool progress = nir_shader_intrinsics_pass(
      shader, opt_narrow_subword_load, nir_metadata_control_flow, &range_ht);
   if (range_ht)
      _mesa_hash_table_destroy(range_ht, NULL);
   if (progress)
      nir_opt_dce(shader);
   return progress;
}
