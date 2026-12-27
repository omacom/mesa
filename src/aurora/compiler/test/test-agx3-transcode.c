/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * agx3_transcode against Apple: every G17G witness instruction whose G18G
 * counterpart Apple compiled from the same source must re-encode to exactly
 * Apple's G18G bytes (agx3d_transcode_vectors.c, from the committed witness
 * texts), and every branch of a re-encoded G17G program must land where
 * Apple's G18G branch lands. The Ioto rules are checked against an
 * instruction from Apple's own G18G Ioto programs, and Ioto-only
 * instructions must be refused in shader code.
 */
#include <stdio.h>
#include <string.h>

#include "util/macros.h"
#include "util/u_dynarray.h"
#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "agx3_matrix_core.h"
#include "agx3_transcode.h"
#include "agx3d_transcode_vectors.c"

/* Apple's two compilers allocate scoreboard slots on their own; for those
 * vectors compare the decoded G18G fields with the slot field left out. */
static bool
same_fields_except(const char *mnemonic, const uint8_t *a, unsigned alen,
                   const uint8_t *b, unsigned blen, unsigned ignore)
{
   uint64_t fa[AGX3_MAX_FIELDS], fb[AGX3_MAX_FIELDS];
   const enum agx3_mnemonic m = agx3_mnemonic_from_name(mnemonic);
   if (m == AGX3_MN_NONE || agx3_decode(&agx3d_table, a, alen, m, fa) < 0 ||
       agx3_decode(&agx3d_table, b, blen, m, fb) < 0)
      return false;
   fa[ignore] = fb[ignore] = 0;
   return !memcmp(fa, fb, sizeof(fa));
}

static bool
transcode(const uint8_t *in, unsigned len,
          const struct agx3_transcode_ioto *ioto, uint8_t *out,
          unsigned *out_len, const char **why)
{
   struct util_dynarray code;
   util_dynarray_init(&code, NULL);
   memcpy(util_dynarray_grow_bytes(&code, 1, len), in, len);
   unsigned at;
   const bool ok = ioto ? agx3_transcode_agx3d_ioto(&code, 0, ioto, why, &at)
                        : agx3_transcode_agx3d(&code, 0, why, &at);
   if (ok) {
      *out_len = code.size;
      memcpy(out, code.data, code.size);
   }
   util_dynarray_fini(&code);
   return ok;
}

static unsigned
check_ioto_find_ldimm_u32(void)
{
   unsigned failures = 0;

   /* Grounded agx3d instructions from agx3d_transcode_vectors:
    *   nop       (2 B): 08 00
    *   ldimm6    (6 B): 11 8b <imm32>
    *   ldimm10  (10 B): 51 80 <imm32> 10 00 00 00
    *   end       (2 B): 08 04
    */
   static const uint8_t nop2[2] = {0x08, 0x00};
   static const uint8_t end2[2] = {0x08, 0x04};
   static const uint8_t ldimm6_tmpl[6] = {0x11, 0x8b, 0xfe, 0xff, 0xff, 0xff};
   static const uint8_t ldimm10_tmpl[10] = {
      0x51, 0x80, 0x00, 0xff, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
   };

   /* Stream layout:
    *   [0..2)   nop
    *   [2..12)  ldimm10 with imm = 0x12340011 -> interior at +4 starts with
    *            bytes {0x11, 0x00, 0x34, 0x12, 0x10, 0x00}, which aliases a
    *            2-byte-aligned 6-byte ldimm carrying 0x00101234.
    *   [12..18) ldimm6 with imm = 0x00101234 (the real unique match)
    *   [18..28) ldimm10 with imm = 0xdeadbeef
    *   [28..30) end
    */
   uint8_t prog[30];
   const uint32_t decoy_imm = 0x12340011u;
   const uint32_t aliased_want = 0x00101234u;
   const uint32_t long_want = 0xdeadbeefu;

   memcpy(prog + 0, nop2, 2);
   memcpy(prog + 2, ldimm10_tmpl, 10);
   memcpy(prog + 4, &decoy_imm, 4);
   memcpy(prog + 12, ldimm6_tmpl, 6);
   memcpy(prog + 14, &aliased_want, 4);
   memcpy(prog + 18, ldimm10_tmpl, 10);
   memcpy(prog + 20, &long_want, 4);
   memcpy(prog + 28, end2, 2);

   /* 1. Real 6-byte ldimm found at offset 14; interior alias at offset 4..9
    *    inside the preceding 10-byte ldimm must be ignored. */
   uint16_t off = 0xffffu;
   if (agx3d_ioto_find_ldimm_u32(prog, sizeof(prog), aliased_want, &off) != 1 ||
       off != 14) {
      fprintf(stderr, "ioto_find_ldimm_u32: 6-byte match/alias failed (off=%u)\n",
              off);
      failures++;
   }

   /* 2. Real 10-byte ldimm found at offset 20, and patching that slot decodes
    *    back to the patched immediate. */
   off = 0xffffu;
   if (agx3d_ioto_find_ldimm_u32(prog, sizeof(prog), long_want, &off) != 1 ||
       off != 20) {
      fprintf(stderr, "ioto_find_ldimm_u32: 10-byte match failed (off=%u)\n",
              off);
      failures++;
   } else {
      uint8_t patched[sizeof(prog)];
      const uint32_t replacement = 0x2468ace0u;
      uint64_t fields[AGX3_MAX_FIELDS];
      memcpy(patched, prog, sizeof(prog));
      memcpy(patched + off, &replacement, 4);
      if (agx3_decode(&agx3d_table, patched + 18, 10, AGX3_MN_ldimm, fields) < 0 ||
          fields[14] != replacement) {
         fprintf(stderr, "ioto_find_ldimm_u32: patched 10-byte ldimm did not decode\n");
         failures++;
      }
   }

   /* 3. Interior alias alone (without a real matching ldimm) must return 0. */
   if (agx3d_ioto_find_ldimm_u32(prog, 12, aliased_want, &off) != 0) {
      fprintf(stderr, "ioto_find_ldimm_u32: interior alias produced false match\n");
      failures++;
   }

   /* 4. Duplicate matches return count == 2 and leave out_offset untouched. */
   uint8_t dup[14];
   memcpy(dup + 0, ldimm6_tmpl, 6);
   memcpy(dup + 2, &long_want, 4);
   memcpy(dup + 6, ldimm6_tmpl, 6);
   memcpy(dup + 8, &long_want, 4);
   memcpy(dup + 12, end2, 2);
   off = 0x5555u;
   if (agx3d_ioto_find_ldimm_u32(dup, sizeof(dup), long_want, &off) != 2 ||
       off != 0x5555u) {
      fprintf(stderr, "ioto_find_ldimm_u32: duplicate match handling failed\n");
      failures++;
   }

   /* 5. Truncated tail must be rejected with -1. */
   if (agx3d_ioto_find_ldimm_u32(prog, sizeof(prog) - 4, aliased_want, &off) != -1) {
      fprintf(stderr, "ioto_find_ldimm_u32: truncated tail was not rejected\n");
      failures++;
   }

   /* 6. Empty stream returns 0; NULL with non-zero length returns -1. */
   if (agx3d_ioto_find_ldimm_u32(prog, 0, aliased_want, &off) != 0 ||
       agx3d_ioto_find_ldimm_u32(NULL, 4, aliased_want, &off) != -1) {
      fprintf(stderr, "ioto_find_ldimm_u32: empty/NULL edge case failed\n");
      failures++;
   }

   return failures;
}

static unsigned
check_ioto_range_patch(void)
{
   unsigned failures = 0;
   static const uint8_t ldimm6_tmpl[6] = {0x11, 0x04, 0, 0, 0, 0};
   static const uint8_t end2[2] = {0x08, 0x04};
   const uint64_t base0 = UINT64_C(0x100010000);
   const uint64_t base1 = UINT64_C(0x100028000);

   /* 1. Zero ranges are eligible and produce an empty patch plan. */
   struct agx3d_ioto_range_patch plan = {0};
   if (!agx3d_ioto_ranges_patch_eligible(NULL, NULL, 0) ||
       !agx3d_ioto_build_range_patch(end2, sizeof(end2), NULL, NULL, 0, &plan) ||
       plan.range_count != 0 ||
       !agx3d_ioto_ranges_match_patch(&plan, NULL, 0)) {
      fprintf(stderr, "ioto_range_patch: zero-range handling failed\n");
      failures++;
   }

   /* 2. Distinct ranges patch independently; delta-shared range (base0 + 0x300)
    *    reuses base0's ldimm and enforces the exact delta on lookup. */
   uint8_t prog[14];
   const uint32_t lo0 = (uint32_t)base0;
   const uint32_t lo1 = (uint32_t)base1;
   memcpy(prog + 0, ldimm6_tmpl, 6);
   memcpy(prog + 2, &lo0, 4);
   memcpy(prog + 6, ldimm6_tmpl, 6);
   memcpy(prog + 8, &lo1, 4);
   memcpy(prog + 12, end2, 2);

   const uint64_t addrs[3] = {base0, base0 + 0x300u, base1};
   const uint16_t sizes[3] = {16, 8, 8};
   if (!agx3d_ioto_build_range_patch(prog, sizeof(prog), addrs, sizes, 3, &plan) ||
       !plan.has_lo[0] || plan.lo_off[0] != 2 ||
       plan.has_lo[1] || plan.base_range[1] != 0 || plan.base_delta[1] != 0x300u ||
       !plan.has_lo[2] || plan.lo_off[2] != 8) {
      fprintf(stderr, "ioto_range_patch: distinct + delta-shared build failed\n");
      failures++;
   } else {
      const uint64_t next_ok[3] = {
         UINT64_C(0x100040000), UINT64_C(0x100040300), UINT64_C(0x100090000)
      };
      const uint64_t next_bad_delta[3] = {
         UINT64_C(0x100040000), UINT64_C(0x100040340), UINT64_C(0x100090000)
      };
      if (!agx3d_ioto_ranges_match_patch(&plan, next_ok, 3) ||
          agx3d_ioto_ranges_match_patch(&plan, next_bad_delta, 3)) {
         fprintf(stderr, "ioto_range_patch: delta match check failed\n");
         failures++;
      }
      uint8_t patched[sizeof(prog)];
      memcpy(patched, prog, sizeof(prog));
      agx3d_ioto_apply_range_patch(patched, &plan, next_ok);
      uint64_t f0[AGX3_MAX_FIELDS], f1[AGX3_MAX_FIELDS];
      if (agx3_decode(&agx3d_table, patched + 0, 6, AGX3_MN_ldimm, f0) < 0 ||
          f0[14] != (uint32_t)next_ok[0] ||
          agx3_decode(&agx3d_table, patched + 6, 6, AGX3_MN_ldimm, f1) < 0 ||
          f1[14] != (uint32_t)next_ok[2]) {
         fprintf(stderr, "ioto_range_patch: apply patch decode failed\n");
         failures++;
      }
   }

   /* 3. Identical-address alias (delta == 0) shares range 0's ldimm and
    *    rejects later calls where the two addresses diverge. */
   const uint64_t same[2] = {base0, base0};
   const uint16_t same_sz[2] = {8, 8};
   if (!agx3d_ioto_build_range_patch(prog, sizeof(prog), same, same_sz, 2, &plan) ||
       !plan.has_lo[0] || plan.has_lo[1] || plan.base_range[1] != 0 ||
       plan.base_delta[1] != 0) {
      fprintf(stderr, "ioto_range_patch: identical-address alias build failed\n");
      failures++;
   } else {
      const uint64_t diverged[2] = {base0 + 0x1000, base0 + 0x2000};
      if (agx3d_ioto_ranges_match_patch(&plan, diverged, 2)) {
         fprintf(stderr, "ioto_range_patch: diverged alias was not rejected\n");
         failures++;
      }
   }

   /* 4. Ambiguous delta (two earlier materialized bases within INT16_MAX) is
    *    refused, and a stray ldimm matching a delta-shared range is refused. */
   const uint64_t close1 = base0 + 0x100u;
   const uint32_t close1_lo = (uint32_t)close1;
   uint8_t ambig_prog[14];
   memcpy(ambig_prog + 0, ldimm6_tmpl, 6);
   memcpy(ambig_prog + 2, &close1_lo, 4);
   memcpy(ambig_prog + 6, ldimm6_tmpl, 6);
   memcpy(ambig_prog + 8, &lo0, 4);
   memcpy(ambig_prog + 12, end2, 2);
   const uint64_t ambig_addrs[3] = {close1, base0, base0 + 0x200u};
   if (agx3d_ioto_build_range_patch(ambig_prog, sizeof(ambig_prog), ambig_addrs,
                                    sizes, 3, &plan)) {
      fprintf(stderr, "ioto_range_patch: ambiguous base delta was not rejected\n");
      failures++;
   }
   const uint64_t stray_addrs[2] = {base0, close1};
   const uint16_t stray_sz[2] = {8, 8};
   if (agx3d_ioto_build_range_patch(ambig_prog, sizeof(ambig_prog), stray_addrs,
                                    stray_sz, 2, &plan)) {
      fprintf(stderr, "ioto_range_patch: stray ldimm on delta range not rejected\n");
      failures++;
   }

   /* 5. Secondary chunk ldimm (multi-round rollover) is refused. */
   const uint32_t chunk1_lo = lo0 + 16u;
   uint8_t multi_prog[14];
   memcpy(multi_prog + 0, ldimm6_tmpl, 6);
   memcpy(multi_prog + 2, &lo0, 4);
   memcpy(multi_prog + 6, ldimm6_tmpl, 6);
   memcpy(multi_prog + 8, &chunk1_lo, 4);
   memcpy(multi_prog + 12, end2, 2);
   const uint64_t multi_addrs[1] = {base0};
   const uint16_t multi_sizes[1] = {16};
   if (agx3d_ioto_build_range_patch(multi_prog, sizeof(multi_prog), multi_addrs,
                                    multi_sizes, 1, &plan)) {
      fprintf(stderr, "ioto_range_patch: multi-round secondary ldimm not rejected\n");
      failures++;
   }

   /* 6. 32-bit low-address wrap, low<=0xffff, and zero/odd sizes are ineligible. */
   const uint64_t wrap_addr[1] = {UINT64_C(0x1fffffff8)};
   const uint16_t wrap_sz[1] = {8};
   const uint64_t low_addr[1] = {UINT64_C(0x100001000)};
   const uint16_t zero_sz[1] = {0};
   const uint16_t odd_sz[1] = {3};
   if (agx3d_ioto_ranges_patch_eligible(wrap_addr, wrap_sz, 1) ||
       agx3d_ioto_ranges_patch_eligible(low_addr, wrap_sz, 1) ||
       agx3d_ioto_ranges_patch_eligible(addrs, zero_sz, 1) ||
       agx3d_ioto_ranges_patch_eligible(addrs, odd_sz, 1)) {
      fprintf(stderr, "ioto_range_patch: eligibility checks failed\n");
      failures++;
   }

   /* 7. Multi-chunk range whose later 16-byte chunk crosses an earlier
    *    materialized base must be refused for both delta-shared and
    *    self-owned ranges. */
   {
      uint8_t cross_prog[20];
      const uint32_t c_lo0 = 0x00100000u;
      const uint32_t c_lo1 = 0x00200008u;
      const uint32_t c_lo2 = 0x001fff00u;
      memcpy(cross_prog + 0, ldimm6_tmpl, 6);
      memcpy(cross_prog + 2, &c_lo0, 4);
      memcpy(cross_prog + 6, ldimm6_tmpl, 6);
      memcpy(cross_prog + 8, &c_lo1, 4);
      memcpy(cross_prog + 12, ldimm6_tmpl, 6);
      memcpy(cross_prog + 14, &c_lo2, 4);
      memcpy(cross_prog + 18, end2, 2);
      const uint64_t cd_addrs[4] = {
         UINT64_C(0x4000100000), UINT64_C(0x4000200008),
         UINT64_C(0x40001fff00), UINT64_C(0x4000200000),
      };
      const uint16_t cd_sizes[4] = {8, 4, 4, 16};
      if (agx3d_ioto_build_range_patch(cross_prog, sizeof(cross_prog), cd_addrs,
                                       cd_sizes, 4, &plan)) {
         fprintf(stderr, "ioto_range_patch: cross-base delta range not rejected\n");
         failures++;
      }

      uint8_t self_prog[14];
      const uint32_t s_lo0 = 0x00200010u;
      const uint32_t s_lo1 = 0x00200000u;
      memcpy(self_prog + 0, ldimm6_tmpl, 6);
      memcpy(self_prog + 2, &s_lo0, 4);
      memcpy(self_prog + 6, ldimm6_tmpl, 6);
      memcpy(self_prog + 8, &s_lo1, 4);
      memcpy(self_prog + 12, end2, 2);
      const uint64_t cs_addrs[2] = {
         UINT64_C(0x4000200010), UINT64_C(0x4000200000),
      };
      const uint16_t cs_sizes[2] = {4, 16};
      if (agx3d_ioto_build_range_patch(self_prog, sizeof(self_prog), cs_addrs,
                                       cs_sizes, 2, &plan)) {
         fprintf(stderr, "ioto_range_patch: cross-base self range not rejected\n");
         failures++;
      }
   }

   return failures;
}

/* All eight smp scoreboard wait fields (f62..f69, slots 1..8) must survive
 * AGX3C -> AGX3D transcoding unchanged. In particular, slot 8 (f69) must not
 * fold into slot 1 (f62). */
static unsigned
check_smp_wait_slots(void)
{
   unsigned failures = 0;

   static const struct {
      const char *name;
      unsigned len;
      uint8_t bytes[24];
   } templates[] = {
      {"sample_array_level_zero", 22,
       {0x0f, 0x04, 0x12, 0x00, 0x05, 0x84, 0x60, 0x28, 0x89, 0x08, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00}},
      {"read_array_uniform", 10,
       {0x0f, 0x06, 0x1a, 0x00, 0x41, 0x80, 0x60, 0x28, 0x08, 0x00}},
   };
   static const uint8_t masks[] = {
      0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x81, 0xc0,
   };

   for (unsigned t = 0; t < ARRAY_SIZE(templates); ++t) {
      uint64_t base[AGX3_MAX_FIELDS];
      if (agx3_decode(&agx3c_table, templates[t].bytes, templates[t].len,
                      AGX3_MN_smp, base) < 0) {
         fprintf(stderr, "smp_wait_slots: failed to decode %s template\n",
                 templates[t].name);
         failures++;
         continue;
      }

      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         uint64_t fin[AGX3_MAX_FIELDS];
         memcpy(fin, base, sizeof(fin));
         for (unsigned bit = 0; bit < 8; ++bit)
            fin[62 + bit] = (masks[m] >> bit) & 1u;

         uint8_t g17g[32];
         const int32_t form =
            agx3_compose_apple_order(&agx3c_table, AGX3_MN_smp, fin, g17g);
         if (form < 0) {
            fprintf(stderr,
                    "smp_wait_slots: %s mask 0x%02x failed AGX3C compose\n",
                    templates[t].name, masks[m]);
            failures++;
            continue;
         }

         uint8_t out[64];
         unsigned out_len = 0;
         const char *why = NULL;
         if (!transcode(g17g, agx3c_table.forms[form].size, NULL, out, &out_len,
                        &why)) {
            fprintf(stderr,
                    "smp_wait_slots: %s mask 0x%02x transcode failed: %s\n",
                    templates[t].name, masks[m], why ? why : "?");
            failures++;
            continue;
         }

         uint64_t fout[AGX3_MAX_FIELDS];
         if (agx3_decode(&agx3d_table, out, out_len, AGX3_MN_smp, fout) < 0) {
            fprintf(stderr,
                    "smp_wait_slots: %s mask 0x%02x AGX3D decode failed\n",
                    templates[t].name, masks[m]);
            failures++;
            continue;
         }

         uint8_t got_mask = 0;
         for (unsigned bit = 0; bit < 8; ++bit)
            got_mask |= (uint8_t)((fout[62 + bit] != 0) << bit);

         if (got_mask != masks[m]) {
            fprintf(stderr,
                    "smp_wait_slots: %s mask 0x%02x decoded as 0x%02x\n",
                    templates[t].name, masks[m], got_mask);
            failures++;
         }
      }
   }

   return failures;
}

static unsigned
check_ioto_classify_ldimm(void)
{
   unsigned failures = 0;

   /* Encode three AGX3C ldimm instructions with immediates 0, 0x0010, and
    * 0x12345678, followed by TERMINATE, and transcode them to AGX3D with
    * offset relocation. Expect forms 0 (2B), 1 (4B, 16-bit verbatim), and
    * 2/3 (6B/10B, 32-bit verbatim). */
   const uint32_t vals[3] = {0u, 0x0010u, 0x12345678u};
   uint8_t agx3c[3 * 8 + 2];
   unsigned offs[3] = {0};
   size_t pos = 0;
   for (unsigned i = 0; i < 3; ++i) {
      uint64_t f[AGX3_MAX_FIELDS] = {0};
      f[2] = 2u * i;
      f[9] = 2;
      f[10] = 2;
      f[14] = vals[i];
      f[15] = 3;
      f[16] = 105;
      const int32_t form = agx3_compose_apple_order(&agx3c_table, AGX3_MN_ldimm,
                                                    f, agx3c + pos);
      if (form < 0) {
         fprintf(stderr, "classify_ldimm: AGX3C ldimm %u compose failed\n", i);
         return 1;
      }
      offs[i] = (unsigned)pos;
      pos += agx3c_table.forms[form].size;
   }

   struct util_dynarray code;
   util_dynarray_init(&code, NULL);
   memcpy(util_dynarray_grow_bytes(&code, 1, pos), agx3c, pos);
   const struct agx3_transcode_ioto ioto = {.api_program = true,
                                            .shader_gprs = 16};
   const char *why = NULL;
   unsigned at = 0;
   if (!agx3_transcode_agx3d_ioto_with_offsets(&code, 0, &ioto, offs, 3, &why,
                                               &at)) {
      fprintf(stderr, "classify_ldimm: transcode failed: %s at %u\n",
              why ? why : "?", at);
      util_dynarray_fini(&code);
      return 1;
   }

   const uint8_t want_bytes[3] = {0, 2, 4};
   uint16_t imm_off[3] = {0};
   uint8_t imm_bytes[3] = {0};
   for (unsigned i = 0; i < 3; ++i) {
      if (!agx3d_ioto_classify_ldimm(code.data, code.size, offs[i], vals[i],
                                     &imm_off[i], &imm_bytes[i]) ||
          imm_bytes[i] != want_bytes[i]) {
         fprintf(stderr,
                 "classify_ldimm: entry %u expected %u bytes, got %u\n", i,
                 want_bytes[i], imm_bytes[i]);
         failures++;
      }
      /* Wrong expected immediate must be rejected. */
      uint16_t bad_off = 0;
      uint8_t bad_bytes = 0;
      if (agx3d_ioto_classify_ldimm(code.data, code.size, offs[i],
                                    vals[i] ^ 1u, &bad_off, &bad_bytes)) {
         fprintf(stderr, "classify_ldimm: entry %u accepted wrong imm\n", i);
         failures++;
      }
   }

   /* Patch the 16-bit and 32-bit verbatim immediates in place and re-decode. */
   if (failures == 0) {
      const uint16_t new16_cases[3] = {0x0000u, 0x0042u, 0xffffu};
      for (unsigned c = 0; c < 3; ++c) {
         memcpy((uint8_t *)code.data + imm_off[1], &new16_cases[c], 2);
         uint64_t df[AGX3_MAX_FIELDS];
         const signed n = agx3d_instr_length((const uint8_t *)code.data + offs[1],
                                             code.size - offs[1], NULL);
         if (n != 4 ||
             agx3_decode(&agx3d_table, (const uint8_t *)code.data + offs[1],
                         (unsigned)n, AGX3_MN_ldimm, df) < 0 ||
             df[14] != (uint64_t)new16_cases[c]) {
            fprintf(stderr, "classify_ldimm: 16-bit patch 0x%x decode failed\n",
                    new16_cases[c]);
            failures++;
         }
      }
      const uint32_t new32_cases[3] = {0x00000000u, 0x0000abcd, 0xdeadbeefu};
      for (unsigned c = 0; c < 3; ++c) {
         memcpy((uint8_t *)code.data + imm_off[2], &new32_cases[c], 4);
         uint64_t df[AGX3_MAX_FIELDS];
         const signed n = agx3d_instr_length((const uint8_t *)code.data + offs[2],
                                             code.size - offs[2], NULL);
         if ((n != 6 && n != 10) ||
             agx3_decode(&agx3d_table, (const uint8_t *)code.data + offs[2],
                         (unsigned)n, AGX3_MN_ldimm, df) < 0 ||
             df[14] != (uint64_t)new32_cases[c]) {
            fprintf(stderr, "classify_ldimm: 32-bit patch 0x%x decode failed\n",
                    new32_cases[c]);
            failures++;
         }
      }
   }

   util_dynarray_fini(&code);
   return failures;
}

int
main(void)
{
   unsigned failures = 0;
   const unsigned count =
      sizeof(agx3d_transcode_vectors) / sizeof(agx3d_transcode_vectors[0]);

   for (unsigned i = 0; i < count; ++i) {
      const struct agx3d_transcode_vector *v = &agx3d_transcode_vectors[i];
      uint8_t out[64];
      unsigned len = 0;
      const char *why = NULL;
      const bool ok =
         transcode(v->g17g, v->g17g_len, NULL, out, &len, &why) &&
         (v->ignore_field == 0xff
             ? len == v->g18g_len && !memcmp(out, v->g18g, len)
             : same_fields_except(v->mnemonic, out, len, v->g18g, v->g18g_len,
                                  v->ignore_field));
      if (!ok) {
         fprintf(stderr, "MISMATCH %s (%s): %s\n", v->mnemonic, v->text,
                 why ? why : "different bytes");
         failures++;
      }
   }

   /* The M5 generator's Ioto helper call, against the G18G helper call in
    * every Ioto program of the J873 native captures (sessions 20260925). */
   static const uint8_t g17g_cndcall[] = {0x27, 0x04, 0x04, 0x00,
                                          0x30, 0x00, 0xa4, 0x12};
   static const uint8_t apple_g18g_cndcall[] = {0x10, 0x52, 0x0d, 0x00};
   const struct agx3_transcode_ioto ioto = {.api_program = true,
                                            .shader_gprs = 8};
   uint8_t out[64];
   unsigned len = 0;
   const char *why = NULL;
   if (!transcode(g17g_cndcall, sizeof(g17g_cndcall), &ioto, out, &len,
                  &why) ||
       len != sizeof(apple_g18g_cndcall) ||
       memcmp(out, apple_g18g_cndcall, len)) {
      fprintf(stderr, "MISMATCH Ioto cndcall: %s\n",
              why ? why : "different bytes");
      failures++;
   }

   /* Branches: re-encode Apple's whole G17G program, then every b/bn must be
    * Apple's ten-byte G18G form and land on the instruction Apple's G18G
    * counterpart branch lands on. */
   const unsigned programs = sizeof(agx3d_transcode_branch_programs) /
                             sizeof(agx3d_transcode_branch_programs[0]);
   unsigned branches = 0;
   for (unsigned p = 0; p < programs; ++p) {
      const struct agx3d_transcode_branch_program *prog =
         &agx3d_transcode_branch_programs[p];
      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, prog->g17g_len), prog->g17g,
             prog->g17g_len);
      unsigned at = 0;
      why = NULL;
      if (!agx3_transcode_agx3d(&code, 0, &why, &at)) {
         fprintf(stderr, "MISMATCH %s: refused at +0x%x: %s\n", prog->text, at,
                 why);
         failures++;
         util_dynarray_fini(&code);
         continue;
      }

      /* Instruction offsets of the re-encoded program, plus its end. */
      unsigned offsets[512], count = 0;
      const uint8_t *bytes = code.data;
      bool segmented = true;
      for (unsigned off = 0; off < code.size && segmented;) {
         const signed n = agx3d_instr_length(bytes + off, code.size - off, NULL);
         segmented = n > 0 && count + 1 < ARRAY_SIZE(offsets);
         if (segmented) {
            offsets[count++] = off;
            off += n;
         }
      }
      offsets[count] = code.size;

      for (unsigned c = 0; c < prog->count && segmented; ++c) {
         const unsigned b = prog->checks[c].branch, t = prog->checks[c].target;
         uint64_t fields[AGX3_MAX_FIELDS];
         const bool ok =
            b < count && t <= count && offsets[b + 1] - offsets[b] == 10 &&
            (agx3_decode(&agx3d_table, bytes + offsets[b], 10, AGX3_MN_b, fields) >= 0 ||
             agx3_decode(&agx3d_table, bytes + offsets[b], 10, AGX3_MN_bn, fields) >= 0) &&
            (int64_t)offsets[b] + ((int64_t)(fields[0] << 16) >> 16) ==
               (int64_t)offsets[t];
         if (!ok) {
            fprintf(stderr, "MISMATCH %s: branch %u does not land on %u\n",
                    prog->text, b, t);
            failures++;
         }
         branches++;
      }
      if (!segmented) {
         fprintf(stderr, "MISMATCH %s: output does not segment\n", prog->text);
         failures++;
      }
      util_dynarray_fini(&code);
   }

   /* Negative control: the same helper call is Ioto-only and must not be
    * re-encoded as shader code. */
   why = NULL;
   if (transcode(g17g_cndcall, sizeof(g17g_cndcall), NULL, out, &len, &why) ||
       !why || !strstr(why, "Ioto-only")) {
      fprintf(stderr, "shader-code cndcall was not refused as Ioto-only\n");
      failures++;
   }

   /* iGeMM16x16x16 is the one matrix op whose AGX3C field set maps 1:1 onto
    * the agx3d table (its form adds only f41/f50, which the encoder leaves
    * zero): an INT8 16x16x16 must re-encode through the generic path and
    * decode to the same field vector. */
   {
      const struct agx3_matrix_gemm16_desc d = {
         .dest = 16, .a = 32, .b = 64,
         .input_type = AGX3_MATRIX_INPUT_S8,
         .b_input_type = AGX3_MATRIX_INPUT_U8,
         .saturate = true,
      };
      uint8_t igemm[10], ilen;
      if (!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &d, igemm,
                                     &ilen)) {
         fprintf(stderr, "iGeMM16x16x16 did not encode as AGX3C\n");
         failures++;
      } else {
         why = NULL;
         uint8_t mout[64];
         unsigned mlen = 0;
         if (!transcode(igemm, ilen, NULL, mout, &mlen, &why)) {
            fprintf(stderr, "iGeMM16x16x16 refused: %s\n", why);
            failures++;
         } else {
            uint64_t fin[AGX3_MAX_FIELDS], fout[AGX3_MAX_FIELDS];
            if (mlen != 10 ||
                agx3_decode(&agx3c_table, igemm, ilen,
                            AGX3_MN_iGeMM16x16x16, fin) < 0 ||
                agx3_decode(&agx3d_table, mout, mlen,
                            AGX3_MN_iGeMM16x16x16, fout) < 0 ||
                memcmp(fin, fout, sizeof(fin))) {
               fprintf(stderr,
                       "iGeMM16x16x16 re-encode changed the field vector\n");
               failures++;
            }
         }
      }
   }

   /* The AGX3D fGeMM forms dropped the AGX3C input-type fields: they must be
    * refused, never re-encoded with the precision dropped. */
   {
      const struct agx3_matrix_gemm16_desc d = {
         .dest = 16, .a = 48, .b = 96,
         .input_type = AGX3_MATRIX_INPUT_F16,
      };
      uint8_t fgemm[10], flen;
      if (!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &d, fgemm,
                                     &flen)) {
         fprintf(stderr, "fGeMM16x16x16 did not encode as AGX3C\n");
         failures++;
      } else {
         why = NULL;
         uint8_t mout[64];
         unsigned mlen = 0;
         if (transcode(fgemm, flen, NULL, mout, &mlen, &why) || !why ||
             !strstr(why, "GEMM")) {
            fprintf(stderr, "fGeMM16x16x16 was not refused\n");
            failures++;
         }
      }
   }

   /* The matmads keep their field set on AGX3D (probe
    * m6-simdgroup-matrix-reference): a float and a half 8x8 with a wait mask
    * and the input-type fields set must re-encode through the generic path
    * and decode to the same field vector. */
   {
      const struct {
         struct agx3_matrix_mma8_desc d;
         enum agx3_mnemonic mn;
         const char *name;
      } cases[] = {
         {{.dest = 4, .a = 8, .b = 16, .c = 32, .wait_mask = 0x2,
           .input_type = AGX3_MATRIX_INPUT_BF16},
          AGX3_MN_f32matmad8x8, "f32matmad8x8"},
         {{.dest = 4, .a = 8, .b = 16, .c = 32, .wait_mask = 0x1,
           .input_type = AGX3_MATRIX_INPUT_F16, .f16_accumulate = true},
          AGX3_MN_f16matmad8x8, "f16matmad8x8"},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         uint8_t mma[14], mlen2;
         if (!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3C, &cases[i].d, mma,
                                      &mlen2)) {
            fprintf(stderr, "%s did not encode as AGX3C\n", cases[i].name);
            failures++;
            continue;
         }
         why = NULL;
         uint8_t mout[64];
         unsigned mlen = 0;
         if (!transcode(mma, mlen2, NULL, mout, &mlen, &why)) {
            fprintf(stderr, "%s refused: %s\n", cases[i].name, why);
            failures++;
            continue;
         }
         uint64_t fin[AGX3_MAX_FIELDS], fout[AGX3_MAX_FIELDS];
         if (mlen != 14 ||
             agx3_decode(&agx3c_table, mma, mlen2, cases[i].mn, fin) < 0 ||
             agx3_decode(&agx3d_table, mout, mlen, cases[i].mn, fout) < 0 ||
             memcmp(fin, fout, sizeof(fin))) {
            fprintf(stderr, "%s re-encode changed the field vector\n",
                    cases[i].name);
            failures++;
         }
      }
   }

   failures += check_ioto_find_ldimm_u32();
   failures += check_ioto_range_patch();
   failures += check_smp_wait_slots();
   failures += check_ioto_classify_ldimm();

   printf("agx3_transcode: %u Apple vectors, %u branches in %u programs, "
          "%u failures\n",
          count, branches, programs, failures);
   return failures ? 1 : 0;
}
