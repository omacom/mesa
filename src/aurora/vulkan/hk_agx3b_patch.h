/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "aurora/compiler/agx3_ioto_uniform_program.h"
#include "aurora/lib/agx_ioto_load_core.h"
#include "util/macros.h"
#include "util/u_math.h"

/*
 * A G17P loader program is composed for one set of uniform range addresses.
 * Each range is loaded through a base materialized by an LDIMM pair (a
 * relocation); a range within INT16_MAX bytes of a lower one may instead
 * reuse that range's base with an offset. The program stays valid for other
 * addresses as long as every range sharing a base moves with it and each
 * base's LDIMMs keep their size: then only the base immediates change.
 *
 * Ranges are grouped into clusters of addresses less than INT16_MAX apart
 * (with a margin for load chunking); any two ranges that may share a base are
 * in one cluster. A plan fits new addresses when every range moves by the
 * same amount as its cluster and no 2-byte LDIMM needs a value of 128 or
 * more. A program composed with independent ranges (each range its own base,
 * every LDIMM 8 bytes) fits any addresses.
 */

/* HK_AGX3_G17P_GRAPHICS_MAX_RANGES: a graphics stage with all its launch
 * copies (hk_g17p_graphics_uniform_ranges()). */
#define HK_G17P_PATCH_MAX_RANGES  19
#define HK_G17P_PATCH_MAX_RELOCS  32
#define HK_G17P_PATCH_CLUSTER_GAP ((uint64_t)INT16_MAX + 64)

/* Relocation encoding flags in hk_g17p_patch_reloc::short_mask.
 * When HK_G17P_RELOC_AGX3D is clear (AGX3B/C), bits 0 and 1 indicate 2-byte
 * short LDIMMs for the low and high halves (< 128).
 * When HK_G17P_RELOC_AGX3D is set (AGX3D/G18G), immediates are verbatim
 * little-endian bytes: offset holds the low immediate byte offset, dest[0]
 * holds the high immediate byte offset, and the LO/HI width flags constrain
 * each half (defaulting to full 32-bit verbatim when clear). */
#define HK_G17P_RELOC_AGX3D         (1u << 2)
#define HK_G17P_RELOC_AGX3D_LO_16   (1u << 3)
#define HK_G17P_RELOC_AGX3D_LO_ZERO (1u << 4)
#define HK_G17P_RELOC_AGX3D_HI_16   (1u << 5)
#define HK_G17P_RELOC_AGX3D_HI_ZERO (1u << 6)
#define HK_G17P_RELOC_AGX3D_CONSTRAINED \
   (HK_G17P_RELOC_AGX3D_LO_16 | HK_G17P_RELOC_AGX3D_LO_ZERO | \
    HK_G17P_RELOC_AGX3D_HI_16 | HK_G17P_RELOC_AGX3D_HI_ZERO)

struct hk_g17p_patch_reloc {
   /* AGX3B/C: agx_ioto_load_ldimm_long_dest() of the low and high halves.
    * AGX3D:   dest[0] is the byte offset of the high half's verbatim imm. */
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t range;
   uint8_t short_mask;
};

struct hk_g17p_patch_plan {
   uint64_t address[HK_G17P_PATCH_MAX_RANGES];
   uint8_t leader[HK_G17P_PATCH_MAX_RANGES];
   uint8_t range_count;
   uint8_t reloc_count;
   /* Whether any range shares a cluster with another, and the relocations
    * with a 2-byte LDIMM: what hk_g17p_patch_plan_fits() has to check. */
   bool shared;
   uint8_t short_count;
   uint8_t short_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_g17p_patch_reloc relocs[HK_G17P_PATCH_MAX_RELOCS];
};

static inline bool
hk_g17p_patch_plan_init(struct hk_g17p_patch_plan *plan,
                        const struct agx3_ioto_uniform_range *ranges,
                        unsigned range_count,
                        const struct agx_ioto_load_relocation *relocs,
                        unsigned reloc_count, size_t length, bool independent)
{
   if (range_count > HK_G17P_PATCH_MAX_RANGES ||
       reloc_count > HK_G17P_PATCH_MAX_RELOCS)
      return false;

   plan->range_count = range_count;
   plan->reloc_count = reloc_count;

   unsigned order[HK_G17P_PATCH_MAX_RANGES];
   for (unsigned i = 0; i < range_count; ++i) {
      plan->address[i] = ranges[i].address;
      unsigned j = i;
      while (j && ranges[order[j - 1]].address > ranges[i].address) {
         order[j] = order[j - 1];
         --j;
      }
      order[j] = i;
   }

   uint64_t end = 0;
   unsigned leader = 0;
   bool have_cluster = false;
   plan->shared = false;
   for (unsigned k = 0; k < range_count; ++k) {
      const unsigned i = order[k];
      if (independent && ranges[i].size_halfs == 0) {
         plan->leader[i] = i;
         continue;
      }
      const uint64_t start = ranges[i].address;
      /* Even an independent plan must keep overlapping ranges coupled under one
       * shared leader: relocation matching below resolves by address, so two
       * aliased ranges cannot move independently without losing range identity. */
      if (!have_cluster ||
          (independent ? start >= end
                       : start > end + HK_G17P_PATCH_CLUSTER_GAP)) {
         leader = i;
         end = 0;
         have_cluster = true;
      }
      plan->leader[i] = leader;
      plan->shared |= leader != i;
      end = MAX2(end, start + (uint64_t)ranges[i].size_halfs * 2);
   }

   plan->short_count = 0;
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct agx_ioto_load_relocation *rel = &relocs[r];
      unsigned i = 0;
      while (i < range_count &&
             (rel->address < ranges[i].address ||
              rel->address - ranges[i].address >=
                 (uint64_t)ranges[i].size_halfs * 2))
         ++i;
      if (i == range_count ||
          (rel->low_length != 2 && rel->low_length != 8) ||
          (rel->high_length != 2 && rel->high_length != 8) ||
          rel->offset + rel->low_length + rel->high_length > length)
         return false;

      plan->relocs[r] = (struct hk_g17p_patch_reloc){
         .dest = {agx_ioto_load_ldimm_long_dest(rel->dest_half),
                  agx_ioto_load_ldimm_long_dest(rel->dest_half + 2)},
         .delta = rel->address - ranges[i].address,
         .offset = rel->offset,
         .range = i,
         .short_mask = (rel->low_length == 2 ? 1 : 0) |
                       (rel->high_length == 2 ? 2 : 0),
      };
      if (plan->relocs[r].short_mask)
         plan->short_relocs[plan->short_count++] = r;
   }
   return true;
}

static inline bool
hk_g17p_patch_reloc_fits(uint8_t short_mask, uint64_t base)
{
   if (likely(!(short_mask & HK_G17P_RELOC_AGX3D))) {
      return !(((short_mask & 1) && (uint32_t)base >= 128) ||
               ((short_mask & 2) && (base >> 32) >= 128));
   }
   const uint32_t lo = (uint32_t)base;
   const uint32_t hi = (uint32_t)(base >> 32);
   if ((short_mask & HK_G17P_RELOC_AGX3D_LO_ZERO) && lo != 0)
      return false;
   if ((short_mask & HK_G17P_RELOC_AGX3D_LO_16) && lo > 0xffffu)
      return false;
   if ((short_mask & HK_G17P_RELOC_AGX3D_HI_ZERO) && hi != 0)
      return false;
   if ((short_mask & HK_G17P_RELOC_AGX3D_HI_16) && hi > 0xffffu)
      return false;
   return true;
}

static inline bool
hk_g17p_patch_compact_fits(bool shared, uint8_t range_count,
                           const uint64_t *addresses, const uint8_t *leaders,
                           uint8_t short_count, const uint8_t *short_relocs,
                           const struct hk_g17p_patch_reloc *relocs,
                           const struct agx3_ioto_uniform_range *ranges)
{
   if (likely(!shared && !short_count))
      return true;
   for (unsigned i = 0; shared && i < range_count; ++i) {
      const unsigned l = leaders[i];
      if (ranges[i].address - addresses[i] != ranges[l].address - addresses[l])
         return false;
   }

   for (unsigned k = 0; k < short_count; ++k) {
      const struct hk_g17p_patch_reloc *rel = &relocs[short_relocs[k]];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      if (!hk_g17p_patch_reloc_fits(rel->short_mask, base))
         return false;
   }
   return true;
}

static inline bool
hk_g17p_patch_plan_fits(const struct hk_g17p_patch_plan *plan,
                        const struct agx3_ioto_uniform_range *ranges)
{
   return hk_g17p_patch_compact_fits(plan->shared, plan->range_count,
                                     plan->address, plan->leader,
                                     plan->short_count, plan->short_relocs,
                                     plan->relocs, ranges);
}

static inline void
hk_g17p_patch_ldimm_long(uint8_t *restrict out, uint64_t dest,
                         uint32_t immediate)
{
   const uint64_t word =
      util_cpu_to_le64(dest | agx_ioto_load_ldimm_long_immediate(immediate));
   memcpy(out, &word, sizeof(word));
}

static inline void
hk_g17p_patch_ldimm(uint8_t *restrict out, bool is_short, uint64_t dest,
                    uint32_t immediate)
{
   if (is_short) {
      out[1] = (uint8_t)immediate;
   } else {
      hk_g17p_patch_ldimm_long(out, dest, immediate);
   }
}

static inline void
hk_g17p_patch_inline_u32(uint8_t *restrict dst, bool is_agx3d, uint16_t offset,
                         uint64_t dest, uint32_t immediate)
{
   if (unlikely(is_agx3d)) {
      const uint32_t le = util_cpu_to_le32(immediate);
      memcpy(dst + offset, &le, sizeof(le));
   } else {
      hk_g17p_patch_ldimm(dst + offset, false, dest, immediate);
   }
}

static inline void
hk_g17p_patch_reloc_apply(uint8_t *restrict bytes, uint16_t offset,
                          uint8_t short_mask, uint64_t dest0, uint64_t dest1,
                          uint64_t base)
{
   const uint32_t lo = (uint32_t)base;
   const uint32_t hi = (uint32_t)(base >> 32);

   if (unlikely(short_mask & HK_G17P_RELOC_AGX3D)) {
      if (!(short_mask & HK_G17P_RELOC_AGX3D_LO_ZERO)) {
         if (unlikely(short_mask & HK_G17P_RELOC_AGX3D_LO_16)) {
            const uint16_t lo16 = util_cpu_to_le16((uint16_t)lo);
            memcpy(bytes + offset, &lo16, sizeof(lo16));
         } else {
            const uint32_t lo32 = util_cpu_to_le32(lo);
            memcpy(bytes + offset, &lo32, sizeof(lo32));
         }
      }
      if (!(short_mask & HK_G17P_RELOC_AGX3D_HI_ZERO)) {
         const uint16_t hi_off = (uint16_t)dest0;
         if (likely(short_mask & HK_G17P_RELOC_AGX3D_HI_16)) {
            const uint16_t hi16 = util_cpu_to_le16((uint16_t)hi);
            memcpy(bytes + hi_off, &hi16, sizeof(hi16));
         } else {
            const uint32_t hi32 = util_cpu_to_le32(hi);
            memcpy(bytes + hi_off, &hi32, sizeof(hi32));
         }
      }
      return;
   }

   uint8_t *out = bytes + offset;
   if (likely(!(short_mask & 1))) {
      hk_g17p_patch_ldimm_long(out, dest0, lo);
      out += 8;
   } else {
      out[1] = (uint8_t)lo;
      out += 2;
   }

   if (likely(short_mask & 2)) {
      out[1] = (uint8_t)hi;
   } else {
      hk_g17p_patch_ldimm_long(out, dest1, hi);
   }
}

static inline void
hk_g17p_patch_relocs_apply(const struct hk_g17p_patch_reloc *restrict rels,
                           unsigned reloc_count,
                           const struct agx3_ioto_uniform_range *restrict ranges,
                           uint8_t *restrict bytes)
{
   for (unsigned r = 0; r < reloc_count; ++r) {
      const struct hk_g17p_patch_reloc *rel = &rels[r];
      const uint64_t base = ranges[rel->range].address + rel->delta;
      hk_g17p_patch_reloc_apply(bytes, rel->offset, rel->short_mask,
                                rel->dest[0], rel->dest[1], base);
   }
}

static inline void
hk_g17p_patch_plan_apply(const struct hk_g17p_patch_plan *restrict plan,
                         const struct agx3_ioto_uniform_range *restrict ranges,
                         uint8_t *restrict bytes)
{
   hk_g17p_patch_relocs_apply(plan->relocs, plan->reloc_count, ranges, bytes);
}

/* The LDIMMs plan patches, a low then a high half for each relocation: their
 * offsets in the program it was made from, and the immediates they take for
 * ranges (either may be NULL). Returns their count. */
static inline unsigned
hk_g17p_patch_plan_ldimms(const struct hk_g17p_patch_plan *plan,
                          const struct agx3_ioto_uniform_range *ranges,
                          unsigned *offsets, uint32_t *immediates)
{
   for (unsigned r = 0; r < plan->reloc_count; ++r) {
      const struct hk_g17p_patch_reloc *rel = &plan->relocs[r];
      if (offsets) {
         offsets[2 * r] = rel->offset;
         offsets[2 * r + 1] = rel->offset + ((rel->short_mask & 1) ? 2 : 8);
      }
      if (immediates) {
         const uint64_t base = ranges[rel->range].address + rel->delta;
         immediates[2 * r] = (uint32_t)base;
         immediates[2 * r + 1] = (uint32_t)(base >> 32);
      }
   }
   return 2 * plan->reloc_count;
}
