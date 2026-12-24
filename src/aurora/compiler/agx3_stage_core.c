/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_stage_core.h"

#include <string.h>

#include "agx3_binder.h"
#include "agx3_native_stats.h"
#include "agx3_tex_core.h"

#define KV(f, v) {(uint16_t)(f), (uint64_t)(v)}

static bool
stage_alu(enum agx_isa_encoding enc, bool fma, uint16_t dest, uint8_t slot,
          const uint16_t src[3], enum agx3_stage_fma_source source0,
          const bool live[3], const bool discard[3], uint16_t wait_mask,
          uint8_t out[16], uint8_t *len)
{
   /* M5 (G17G) terrain vertex mains write their outputs the same
    * way: staged FMUL R*R, FMA U*R+R and FMA R*R+R with f9=5, the same
    * operand fields, f95=1/f96=55 (FMA) or f78=1/f79=62 (MUL), eight
    * completion slots and an eight-bit wait set. Native witnesses are
    * asserted in test-agx3-uniform-alu.cpp. The coordinate FMA with an
    * immediate stays an AGX3B form. */
   const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
   if ((!m5 && enc != AGX_ISA_ENCODING_AGX3B) || !src || !live || !discard ||
       !out || !len || dest >= 256 || (dest & 1) || slot < 1 ||
       slot > (m5 ? 8 : 6) || wait_mask > (m5 ? 0xff : 0x3f) ||
       (unsigned)source0 > AGX3_STAGE_FMA_IMMEDIATE ||
       (source0 != AGX3_STAGE_FMA_REGISTER && !fma) ||
       (m5 && source0 == AGX3_STAGE_FMA_IMMEDIATE))
      return false;
   for (unsigned s = 0; m5 && s < (fma ? 3 : 2); ++s) {
      const bool uniform = s == 0 && source0 == AGX3_STAGE_FMA_UNIFORM;
      if (!uniform && src[s] >= 252)
         return false;
   }
   for (unsigned s = 0; s < (fma ? 3 : 2); ++s) {
      const bool immediate = s == 0 && source0 == AGX3_STAGE_FMA_IMMEDIATE;
      if (src[s] >= 256 || (!immediate && (src[s] & 1)) ||
          (live[s] && discard[s]))
         return false;
   }
   if (source0 != AGX3_STAGE_FMA_REGISTER && (live[0] || discard[0]))
      return false;

   /* Exact native witnesses are recorded with their full field vectors in
    * vertex/native-terrain-fields.json. 0x360 is a staged FMUL, 0x350 a
    * uniform/register/register FMA, and 0x404 an all-register FMA. */
   const struct agx3_field_kv base[] = {
      KV(9, 5), KV(10, 2), KV(25, 2), KV(26, 2), KV(43, 2),
      KV(60, 2),
   };
   /* Seven base fields, two source hints, six FMA fields, two M5
    * selectors and eight wait bits: the all-register M5 form needs 25. */
   struct agx3_field_kv fields[25] = {
      KV(5, dest),
      KV(12, slot),
      KV(18, src[1]),
      KV(42, source0 == AGX3_STAGE_FMA_UNIFORM     ? 3
             : source0 == AGX3_STAGE_FMA_IMMEDIATE ? 1
                                                   : 2),
      KV(source0 == AGX3_STAGE_FMA_UNIFORM     ? 36
         : source0 == AGX3_STAGE_FMA_IMMEDIATE ? 34
                                               : 35,
         src[0]),
      KV(27, live[1]),
      KV(29, discard[1]),
   };
   unsigned n = 7;
   if (source0 == AGX3_STAGE_FMA_REGISTER) {
      fields[n++] = (struct agx3_field_kv)KV(44, live[0]);
      fields[n++] = (struct agx3_field_kv)KV(46, discard[0]);
   }
   if (fma) {
      fields[n++] = (struct agx3_field_kv)KV(52, src[2]);
      fields[n++] = (struct agx3_field_kv)KV(59, 2);
      fields[n++] = (struct agx3_field_kv)KV(61, live[2]);
      fields[n++] = (struct agx3_field_kv)KV(63, discard[2]);
      fields[n++] = (struct agx3_field_kv)KV(77, 2);
      fields[n++] = (struct agx3_field_kv)KV(91, 2);
   } else {
      fields[n++] = (struct agx3_field_kv)KV(74, 2);
   }
   if (m5) {
      fields[n++] = (struct agx3_field_kv)KV(fma ? 95 : 78, 1);
      fields[n++] = (struct agx3_field_kv)KV(fma ? 96 : 79, fma ? 55 : 62);
   }
   for (unsigned s = 0; s < (m5 ? 8 : 6); ++s)
      fields[n++] = (struct agx3_field_kv)KV((fma ? 97 : 80) + s,
                                           (wait_mask >> s) & 1);
   /* M5 endpoints are not ordered by length: keep the shortest. */
   uint8_t best[16], best_len = 0;
   for (unsigned ep = 0; ep <= (m5 ? (fma ? 7 : 5) : fma ? 5 : 3); ++ep) {
      uint8_t bytes[16], size;
      if (agx3_bind_compose(enc, fma ? AGX3_MN_f32fma : AGX3_MN_f32mul, ep,
                           base, 6, fields, n, bytes, &size)) {
         if (!m5) {
            memcpy(out, bytes, size);
            *len = size;
            return true;
         }
         if (!best_len || size < best_len) {
            memcpy(best, bytes, size);
            best_len = size;
         }
      }
   }
   if (!best_len)
      return false;
   memcpy(out, best, best_len);
   *len = best_len;
   return true;
}

bool
agx3_stage_vertex_alu(enum agx_isa_encoding enc, bool fma, uint16_t dest,
                      uint8_t slot, const uint16_t src[3], bool uniform0,
                      const bool live[3], const bool discard[3],
                      uint16_t wait_mask, uint8_t out[16], uint8_t *len)
{
   return stage_alu(enc, fma, dest, slot, src,
                    uniform0 ? AGX3_STAGE_FMA_UNIFORM : AGX3_STAGE_FMA_REGISTER,
                    live, discard, wait_mask, out, len);
}

bool
agx3_stage_fma(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
               const uint16_t src[3], enum agx3_stage_fma_source source0,
               const bool live[3], const bool discard[3], uint16_t wait_mask,
               uint8_t out[16], uint8_t *len)
{
   return stage_alu(enc, true, dest, slot, src, source0, live, discard,
                    wait_mask, out, len);
}

bool
agx3_stage_mul(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
               const uint16_t src[2], enum agx3_stage_fma_source source0,
               const bool live[2], const bool discard[2], uint16_t wait_mask,
               uint8_t out[16], uint8_t *len)
{
   if (source0 == AGX3_STAGE_FMA_REGISTER) {
      const uint16_t s3[3] = {src[0], src[1], 0};
      const bool l3[3] = {live[0], live[1], false};
      const bool d3[3] = {discard[0], discard[1], false};
      return stage_alu(enc, false, dest, slot, s3, AGX3_STAGE_FMA_REGISTER,
                       l3, d3, wait_mask, out, len);
   }
   if (enc != AGX_ISA_ENCODING_AGX3B || !src || !live || !discard ||
       !out || !len || dest >= 256 || (dest & 1) || slot < 1 || slot > 6 ||
       wait_mask > 0x3f || (unsigned)source0 > AGX3_STAGE_FMA_IMMEDIATE ||
       live[0] || discard[0] || (live[1] && discard[1]) ||
       src[1] >= 256 || (src[1] & 1))
      return false;

   if (source0 == AGX3_STAGE_FMA_IMMEDIATE) {
      if (src[0] > UINT8_MAX)
         return false;
      const struct agx3_field_kv base[] = {
         KV(9, 5), KV(10, 2), KV(25, 1), KV(26, 2), KV(42, 2), KV(43, 2),
         KV(60, 2), KV(74, 2),
      };
      struct agx3_field_kv fields[16] = {
         KV(5, dest), KV(12, slot), KV(17, src[0]), KV(35, src[1]),
         KV(44, live[1]), KV(46, discard[1]),
      };
      unsigned n = 6;
      for (unsigned s = 0; s < 6; ++s)
         if (wait_mask & (1u << s))
            fields[n++] = (struct agx3_field_kv)KV(80 + s, 1);
      for (unsigned ep = 0; ep <= 3; ++ep) {
         if (agx3_bind_compose(enc, AGX3_MN_f32mul, ep, base, 8, fields, n,
                               out, len))
            return true;
      }
      return false;
   }

   /* Uniform * register on AGX3B. */
   if (src[0] >= 256 || (src[0] & 1))
      return false;
   const struct agx3_field_kv base[] = {
      KV(9, 5), KV(10, 2), KV(25, 2), KV(26, 2), KV(42, 3), KV(43, 2),
      KV(60, 2), KV(74, 2),
   };
   struct agx3_field_kv fields[16] = {
      KV(5, dest), KV(12, slot), KV(36, src[0]), KV(18, src[1]),
      KV(27, live[1]), KV(29, discard[1]),
   };
   unsigned n = 6;
   for (unsigned s = 0; s < 6; ++s)
      if (wait_mask & (1u << s))
         fields[n++] = (struct agx3_field_kv)KV(80 + s, 1);
   for (unsigned ep = 0; ep <= 3; ++ep) {
      if (agx3_bind_compose(enc, AGX3_MN_f32mul, ep, base, 8, fields, n,
                            out, len))
         return true;
   }
   return false;
}

static bool
stage_mul_fma_full_agx3b(enum agx_isa_encoding enc, bool fma, uint16_t dest,
                         uint8_t slot, const struct agx3_stage_float_src *src,
                         bool saturate, uint16_t wait_mask, uint8_t out[16],
                         uint8_t *len)
{
   if (enc != AGX_ISA_ENCODING_AGX3B || !src || !out || !len || dest >= 256 ||
       (dest & 1) || slot < 1 || slot > 6 || (wait_mask & ~UINT16_C(0x3f)))
      return false;

   const unsigned count = fma ? 3 : 2;
   unsigned regs = 0, imms = 0;
   for (unsigned i = 0; i < count; ++i) {
      switch (src[i].kind) {
      case AGX3_STAGE_FMA_REGISTER:
         if (src[i].value >= 256 || (src[i].value & 1) ||
             (src[i].live && src[i].discard))
            return false;
         regs++;
         break;
      case AGX3_STAGE_FMA_UNIFORM:
         /* AGX3B encodes 9-bit aligned 32-bit uniforms (0..510) with native
          * .abs/.neg modifiers; liveness hints are never admitted on uniforms. */
         if (src[i].value >= 512 || (src[i].value & 1) || src[i].live ||
             src[i].discard)
            return false;
         break;
      case AGX3_STAGE_FMA_IMMEDIATE:
         if (src[i].value > UINT8_MAX || src[i].abs || src[i].neg ||
             src[i].live || src[i].discard)
            return false;
         imms++;
         break;
      default:
         return false;
      }
   }
   /* Require at least one GPR operand, at most one immediate, and at least
    * one GPR multiplicand (refusing U*U+R and multi-immediate forms while
    * admitting R*U+U, R*U+imm, R*imm+U, R*R+U, R*R+imm, R*U+R, R*imm+R). */
   if (regs == 0 || imms > (fma ? 2u : 1u) ||
       (src[0].kind != AGX3_STAGE_FMA_REGISTER &&
        src[1].kind != AGX3_STAGE_FMA_REGISTER))
      return false;

   const struct agx3_field_kv mul_base[] = {
      KV(9, 5), KV(10, 2), KV(26, 2), KV(43, 2), KV(60, 2), KV(74, 2),
   };
   const struct agx3_field_kv fma_base[] = {
      KV(9, 5), KV(10, 2), KV(26, 2), KV(43, 2), KV(60, 2), KV(77, 2),
      KV(91, 2),
   };
   const struct agx3_field_kv *base = fma ? fma_base : mul_base;
   const unsigned nbase = fma ? 7 : 6;
   const enum agx3_mnemonic mn = fma ? AGX3_MN_f32fma : AGX3_MN_f32mul;
   const unsigned wait_base = fma ? 97 : 80;
   /* Compact f32mul.ep1 (g375) and f32fma.ep3 (g280) carry 3-bit wait codes;
    * multiple wait bits must escalate to ep2/ep4's independent 6-bit fields. */
   const unsigned first_ep = fma ? ((wait_mask & (wait_mask - 1)) ? 4 : 3)
                                 : ((wait_mask & (wait_mask - 1)) ? 2 : 1);
   const unsigned last_ep = fma ? 5 : 3;

   uint8_t best[16], best_len = 0;
   for (unsigned swap = 0; swap < 2; ++swap) {
      const struct agx3_stage_float_src *sB = &src[swap];
      const struct agx3_stage_float_src *sA = &src[swap ^ 1];
      const uint16_t kind_B = sB->kind == AGX3_STAGE_FMA_IMMEDIATE ? 1
                              : sB->kind == AGX3_STAGE_FMA_UNIFORM ? 3
                                                                   : 2;
      const uint16_t kind_A = sA->kind == AGX3_STAGE_FMA_IMMEDIATE ? 1
                              : sA->kind == AGX3_STAGE_FMA_UNIFORM ? 3
                                                                   : 2;
      const uint16_t val_B = sB->kind == AGX3_STAGE_FMA_IMMEDIATE ? 34
                             : sB->kind == AGX3_STAGE_FMA_UNIFORM ? 36
                                                                  : 35;
      const uint16_t val_A = sA->kind == AGX3_STAGE_FMA_IMMEDIATE ? 17
                             : sA->kind == AGX3_STAGE_FMA_UNIFORM ? 19
                                                                  : 18;
      struct agx3_field_kv fields[34] = {
         KV(5, dest), KV(12, slot), KV(13, 0),
         KV(42, kind_B), KV(val_B, sB->value),
         KV(25, kind_A), KV(val_A, sA->value),
      };
      unsigned n = 7;
      if (saturate)
         fields[n++] = (struct agx3_field_kv)KV(14, 1);
      if (sB->kind == AGX3_STAGE_FMA_REGISTER) {
         fields[n++] = (struct agx3_field_kv)KV(44, sB->live);
         fields[n++] = (struct agx3_field_kv)KV(46, sB->discard);
      }
      if (sB->abs)
         fields[n++] = (struct agx3_field_kv)KV(47, 1);
      if (sB->neg)
         fields[n++] = (struct agx3_field_kv)KV(48, 1);
      if (sA->kind == AGX3_STAGE_FMA_REGISTER) {
         fields[n++] = (struct agx3_field_kv)KV(27, sA->live);
         fields[n++] = (struct agx3_field_kv)KV(29, sA->discard);
      }
      if (sA->abs)
         fields[n++] = (struct agx3_field_kv)KV(30, 1);
      if (sA->neg)
         fields[n++] = (struct agx3_field_kv)KV(31, 1);
      if (fma) {
         const struct agx3_stage_float_src *sC = &src[2];
         const uint16_t kind_C = sC->kind == AGX3_STAGE_FMA_IMMEDIATE ? 1
                                 : sC->kind == AGX3_STAGE_FMA_UNIFORM ? 3
                                                                      : 2;
         const uint16_t val_C = sC->kind == AGX3_STAGE_FMA_IMMEDIATE ? 51
                                : sC->kind == AGX3_STAGE_FMA_UNIFORM ? 53
                                                                     : 52;
         fields[n++] = (struct agx3_field_kv)KV(59, kind_C);
         fields[n++] = (struct agx3_field_kv)KV(val_C, sC->value);
         if (sC->kind == AGX3_STAGE_FMA_REGISTER) {
            fields[n++] = (struct agx3_field_kv)KV(61, sC->live);
            fields[n++] = (struct agx3_field_kv)KV(63, sC->discard);
         }
         if (sC->abs)
            fields[n++] = (struct agx3_field_kv)KV(64, 1);
         if (sC->neg)
            fields[n++] = (struct agx3_field_kv)KV(65, 1);
      }
      for (unsigned s = 0; s < 6; ++s) {
         if (wait_mask & (1u << s))
            fields[n++] = (struct agx3_field_kv)KV(wait_base + s, 1);
      }
      for (unsigned ep = first_ep; ep <= last_ep; ++ep) {
         uint8_t bytes[16], size = 0;
         if (agx3_bind_compose(enc, mn, ep, base, nbase, fields, n,
                               bytes, &size)) {
            if (!best_len || size < best_len) {
               memcpy(best, bytes, size);
               best_len = size;
            }
            break;
         }
      }
   }
   if (!best_len)
      return false;
   memcpy(out, best, best_len);
   *len = best_len;
   return true;
}

bool
agx3_stage_mul_full_sat(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                        const struct agx3_stage_float_src src[2], bool saturate,
                        uint16_t wait_mask, uint8_t out[16], uint8_t *len)
{
   return stage_mul_fma_full_agx3b(enc, false, dest, slot, src, saturate,
                                   wait_mask, out, len);
}

bool
agx3_stage_fma_full_sat(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                        const struct agx3_stage_float_src src[3], bool saturate,
                        uint16_t wait_mask, uint8_t out[16], uint8_t *len)
{
   return stage_mul_fma_full_agx3b(enc, true, dest, slot, src, saturate,
                                   wait_mask, out, len);
}

bool
agx3_stage_mul_full(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                    const struct agx3_stage_float_src src[2],
                    uint16_t wait_mask, uint8_t out[16], uint8_t *len)
{
   return agx3_stage_mul_full_sat(enc, dest, slot, src, false, wait_mask, out,
                                  len);
}

bool
agx3_stage_fma_full(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                    const struct agx3_stage_float_src src[3],
                    uint16_t wait_mask, uint8_t out[16], uint8_t *len)
{
   return agx3_stage_fma_full_sat(enc, dest, slot, src, false, wait_mask, out,
                                  len);
}

static bool
b_only(enum agx_isa_encoding enc)
{
   return enc == AGX_ISA_ENCODING_AGX3B;
}

/* The staging destination class: index in f5, kill in f13, slot in f12. */
static unsigned
append_stage_dest(struct agx3_field_kv *ov, unsigned n, uint16_t dest,
                  bool kill, uint8_t slot)
{
   ov[n++] = (struct agx3_field_kv)KV(9, 5);
   ov[n++] = (struct agx3_field_kv)KV(5, dest);
   ov[n++] = (struct agx3_field_kv)KV(13, kill ? 1 : 0);
   ov[n++] = (struct agx3_field_kv)KV(12, slot);
   return n;
}

/*
 * staging[dest] <- reg[src], 32-bit, taking scoreboard slot `slot`.
 *
 * This is exactly agx3_tex_stage_copy; it is re-exported here so the writeout
 * path does not have to include the texture header to reach a general encoder.
 */
bool
agx3_stage_copy(enum agx_isa_encoding enc, uint16_t dest, uint16_t src,
                uint8_t slot, uint16_t wait_mask,
                uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   /* Same encoder, same witnesses; only the name is neutral. */
   return agx3_tex_stage_copy(enc, dest, src, slot, wait_mask, out, len);
}

bool
agx3_stage_copy_source(enum agx_isa_encoding enc, uint16_t dest, uint16_t src,
                        bool src_kill, uint8_t slot, uint16_t wait_mask,
                        uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   return agx3_stage_copy_liveness(enc, dest, src, false, src_kill, slot,
                                   wait_mask, out, len);
}

bool
agx3_stage_copy_uniform(enum agx_isa_encoding enc, uint16_t dest,
                        uint16_t uniform_half, uint8_t slot, uint16_t wait_mask,
                        uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (!out || !len || enc != AGX_ISA_ENCODING_AGX3B || (dest & 1) ||
       dest >= 256 || (uniform_half & 1) || uniform_half >= 512 || slot < 1 ||
       slot > 6 || (wait_mask & ~UINT16_C(0x3f)))
      return false;

   const struct agx3_field_kv base[] = {
      KV(9, 5), KV(10, 2), KV(23, 3), KV(24, 2),
   };
   struct agx3_field_kv ov[11] = {
      KV(5, dest), KV(17, uniform_half), KV(12, slot), KV(13, 0),
   };
   unsigned n = 4;
   for (unsigned i = 0; i < 6; ++i) {
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(30 + i, 1);
   }

   for (int ep = 0; ep <= 1; ++ep) {
      if (agx3_bind_compose(enc, AGX3_MN_copy, ep, base, 4, ov, n, out, len)) {
         agx3_native_stats.staging_copies++;
         return true;
      }
   }
   return false;
}

bool
agx3_stage_clr(enum agx_isa_encoding enc, uint16_t dest, bool kill,
               uint8_t slot, uint16_t wait_mask,
               uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (!out || !len)
      return false;
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;

   if (enc != AGX_ISA_ENCODING_AGX3B || (dest & 1) || dest >= 8192 ||
       slot > 6 || (wait_mask & ~UINT16_C(0x3f)))
      return false;

   const struct agx3_field_kv base[] = {
      KV(9, 5), KV(10, 2),
   };
   struct agx3_field_kv ov[9] = {
      KV(5, dest), KV(12, slot), KV(13, kill ? 1 : 0),
   };
   unsigned n = 3;
   for (unsigned i = 0; i < 6; ++i) {
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(16 + i, 1);
   }

   for (int ep = 0; ep <= 1; ++ep) {
      if (agx3_bind_compose(enc, AGX3_MN_clr, ep, base, 2, ov, n, out, len))
         return true;
   }
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;
   return false;
}

bool
agx3_stage_ldimm(enum agx_isa_encoding enc, uint16_t dest, uint32_t value,
                 bool kill, uint8_t slot, uint16_t wait_mask,
                 uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (!out || !len)
      return false;
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;

   if (enc != AGX_ISA_ENCODING_AGX3B || (dest & 1) || dest >= 8192 ||
       slot > 6 || (wait_mask & ~UINT16_C(0x3f)))
      return false;

   const struct agx3_field_kv base[] = {
      KV(9, 5), KV(10, 2),
   };
   struct agx3_field_kv ov[10] = {
      KV(5, dest), KV(12, slot), KV(13, kill ? 1 : 0), KV(14, value),
   };
   unsigned n = 4;
   for (unsigned i = 0; i < 6; ++i) {
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(17 + i, 1);
   }

   if (agx3_bind_compose(enc, AGX3_MN_ldimm, 2, base, 2, ov, n, out, len))
      return true;

   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;
   return false;
}

bool
agx3_stage_copy_liveness(enum agx_isa_encoding enc, uint16_t dest, uint16_t src,
                          bool stage_kill, bool src_kill, uint8_t slot,
                          uint16_t wait_mask,
                          uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   const unsigned slots = agx_encoding_is_g17_class(enc) ? 8 : 6;
   if (!out || !len ||
       !agx_isa_is_agx3(enc) ||
       (stage_kill && enc != AGX_ISA_ENCODING_AGX3B) ||
       (dest & 1) || (src & 1) || dest >= 256 || src >= 256 ||
       slot < 1 || slot > slots || (wait_mask & ~((1u << slots) - 1)))
      return false;

   struct agx3_field_kv base[7] = {
      KV(9, 5), KV(10, 2), KV(23, 2), KV(24, 2), KV(27, src_kill),
   };
   unsigned nb = 5;
   if (enc == AGX_ISA_ENCODING_AGX3C) {
      base[nb++] = (struct agx3_field_kv)KV(28, 1);
      base[nb++] = (struct agx3_field_kv)KV(29, 35);
   }
   struct agx3_field_kv ov[12] = {
      KV(5, dest), KV(16, src), KV(12, slot), KV(13, stage_kill),
   };
   unsigned n = 4;
   for (unsigned i = 0; i < slots; ++i) {
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(30 + i, 1);
   }

   for (int ep = 0; ep <= 1; ++ep) {
      if (agx3_bind_compose(enc, AGX3_MN_copy, ep, base, nb, ov, n, out, len)) {
         agx3_native_stats.staging_copies++;
         return true;
      }
   }
   return false;
}

bool
agx3_stage_copy_kill(enum agx_isa_encoding enc, uint16_t dest, uint16_t src,
                     bool kill, uint8_t slot, uint16_t wait_mask,
                     uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (!kill)
      return agx3_stage_copy(enc, dest, src, slot, wait_mask, out, len);

   if (out == NULL || len == NULL)
      return false;
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;

   if (!b_only(enc) || (dest & 1) || (src & 1) || dest >= 256 || src >= 256)
      return false;
   if (slot < 1 || slot > 6 || (wait_mask & ~(uint16_t)0x3f))
      return false;

   /* f27 = 1 accompanies the 32-bit register source, exactly as in the
    * texture-coordinate copy this shares an encoding with. */
   const struct agx3_field_kv base[] = {KV(10, 2), KV(23, 2), KV(24, 2),
                                        KV(27, 1)};

   struct agx3_field_kv ov[14];
   unsigned n = append_stage_dest(ov, 0, dest, true, slot);
   ov[n++] = (struct agx3_field_kv)KV(16, src);
   for (unsigned i = 0; i < 6; ++i)
      if (wait_mask & (1u << i))
         ov[n++] = (struct agx3_field_kv)KV(30 + i, 1);

   /* The kill bit does not fit the compact form, so Apple escalates to ep1;
    * the composer's first-success order reproduces that. */
   if (agx3_bind_compose(enc, AGX3_MN_copy, 0, base, 4, ov, n, out, len) ||
       agx3_bind_compose(enc, AGX3_MN_copy, 1, base, 4, ov, n, out, len)) {
      agx3_native_stats.staging_copies++;
      return true;
   }

   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;
   return false;
}

static bool
clr_common(enum agx_isa_encoding enc, const struct agx3_field_kv *ov,
           unsigned n, uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   const struct agx3_field_kv base[] = {KV(10, 2)};
   const struct agx3_field_kv m5_base[] = {
      KV(10, 2), KV(14, 3), KV(15, 25),
   };
   const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
   /* Native G17G pressure loops clear high registers with ep1. G18G
    * carries the same destination and selectors in its own CLR form. */
   for (unsigned ep = 0; ep <= (m5 ? 1 : 0); ++ep) {
      if (agx3_bind_compose(enc, AGX3_MN_clr, ep, m5 ? m5_base : base,
                           m5 ? 3 : 1, ov, n, out, len))
         return true;
   }
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;
   return false;
}

bool
agx3_stage_clr_m5(uint16_t dest, uint8_t slot,
                   uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (!out || !len)
      return false;
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;
   if ((dest & 1) || dest >= 256 || !slot || slot > 8)
      return false;

   /* The AGX3C CLR staging destination (f9=5) selects f14=1 and signals
    * f12. The compact form takes slot 1 and a seven-bit destination. */
   const struct agx3_field_kv ov[] = {
      KV(9, 5), KV(5, dest), KV(12, slot), KV(14, 1),
   };
   return clr_common(AGX_ISA_ENCODING_AGX3C, ov, 4, out, len);
}

bool
agx3_clr(enum agx_isa_encoding enc, uint16_t dest, bool half, bool hint,
         uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len)
{
   if (out == NULL || len == NULL)
      return false;
   memset(out, 0, AGX3_STAGE_MAX_LENGTH);
   *len = 0;

   if ((!b_only(enc) && enc != AGX_ISA_ENCODING_AGX3C) ||
       dest >= 256 || (!half && (dest & 1)))
      return false;

   struct agx3_field_kv ov[5];
   unsigned n = 0;
   ov[n++] = (struct agx3_field_kv)KV(9, 2);
   ov[n++] = (struct agx3_field_kv)KV(2, dest);
   ov[n++] = (struct agx3_field_kv)KV(11, hint ? 1 : 0);
   ov[n++] = (struct agx3_field_kv)KV(10, half ? 1 : 2);
   return clr_common(enc, ov, n, out, len);
}
