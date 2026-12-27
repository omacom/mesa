/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "util/u_dynarray.h"

/*
 * G18G (agx3d) code from the G17G (agx3c) packer: re-encode the agx3c
 * instructions in binary[start, binary->size) as agx3d, in place.
 *
 * Returns false and leaves the binary unchanged on anything not grounded;
 * *why then names the reason and *fail_offset the agx3c byte offset (from
 * start). See agx3_transcode.c for the evidence and the rules.
 */
bool agx3_transcode_agx3d(struct util_dynarray *binary, unsigned start,
                          const char **why, unsigned *fail_offset);

/* Relocate shader-part markers through the same instruction-boundary map
 * as branches. Offsets are relative to start and change only on success.
 * Cube gather operand layout requires the actual shader stage.
 * long_tile_reads: the program is a G18 single-sample mixed-format fragment
 * part (run 1139) whose whole-pixel lldcol reads take Apple's long form
 * (f79 = 2). */
bool agx3_transcode_agx3d_tile_reads(struct util_dynarray *binary,
                                     unsigned start, unsigned *offsets,
                                     unsigned count, bool fragment_stage,
                                     bool long_tile_reads, const char **why,
                                     unsigned *fail_offset);

/*
 * An Ioto (per-shader resource) program, as the M5 generators emit it, rather
 * than shader code: it may contain ldshdr, specTPR and the helper cndcall,
 * which shader code never does.
 */
struct agx3_transcode_ioto {
   /* An API program (vertex, fragment or compute) rather than one of the
    * driver's tile programs; G18G marks the former in ldshdr f21. */
   bool api_program;

   /* The launched shader's register count in 16-bit halves (the compiler's
    * nr_gprs); G18G allocates from it through specTPR f24. */
   unsigned shader_gprs;
};

bool agx3_transcode_agx3d_ioto(struct util_dynarray *binary, unsigned start,
                               const struct agx3_transcode_ioto *ioto,
                               const char **why, unsigned *fail_offset);

/* As agx3_transcode_agx3d_ioto(), relocating the instruction offsets in
 * offsets[0, count) (relative to start) as agx3_transcode_agx3d_with_offsets()
 * does; they change only on success. */
bool agx3_transcode_agx3d_ioto_with_offsets(struct util_dynarray *binary,
                                            unsigned start,
                                            const struct agx3_transcode_ioto *ioto,
                                            unsigned *offsets, unsigned count,
                                            const char **why,
                                            unsigned *fail_offset);

/* Scan an agx3d Ioto program along decoded instruction boundaries for 6- or
 * 10-byte ldimm instructions whose 32-bit immediate (stored verbatim at
 * instruction offset + 2) equals want.
 *
 * Returns the number of matching instructions (>= 0). When the return value
 * is 1 and out_offset is non-NULL, *out_offset receives the byte offset of
 * the 4-byte immediate. Returns -1 if the stream contains a malformed or
 * truncated instruction, an unpatchable matching ldimm, or a match whose
 * immediate offset does not fit in uint16_t. */
int agx3d_ioto_find_ldimm_u32(const uint8_t *code, size_t len, uint32_t want,
                              uint16_t *out_offset);

/* Classify a decoded agx3d ldimm instruction at byte offset instr_off and
 * verify its immediate equals expected_imm. On success, *imm_bytes_out is:
 *  - 0 for the 2-byte zero form (0x01, expected_imm == 0),
 *  - 2 for the 4-byte 16-bit verbatim form (0x41, expected_imm <= 0xffff),
 *  - 4 for the 6- or 10-byte 32-bit verbatim form (0x11 / 0x51),
 * and *imm_off_out receives the immediate byte offset (0 when imm_bytes == 0). */
bool agx3d_ioto_classify_ldimm(const uint8_t *code, size_t len,
                               unsigned instr_off, uint32_t expected_imm,
                               uint16_t *imm_off_out, uint8_t *imm_bytes_out);

#define AGX3D_IOTO_PATCH_MAX_RANGES 19u
#define AGX3D_IOTO_PATCH_MAX_SITES  64u

struct agx_ioto_load_relocation;

struct agx3d_ioto_patch_site {
   uint16_t lo_off;
   uint16_t delta_B;
   uint8_t range;
};

/* Low-32-bit patch plan for a cached agx3d Ioto program.
 *
 * When reloc_mode == 0 (agx3d_ioto_build_range_patch()), each uniform range
 * either has its own unique ldimm immediate at lo_off[r] (has_lo[r] == 1) or
 * reuses an earlier range's base register at a fixed delta <= INT16_MAX
 * (has_lo[r] == 0, base_range[r] < r, base_delta[r]).
 *
 * When reloc_mode == 1 (agx3d_ioto_build_reloc_patch()), the program was
 * generated with independent ranges (desc->patchable = true) and sites[0..site_count)
 * record every relocated low-32-bit ldimm immediate, including multi-round
 * rollovers at non-zero delta_B within a range. */
struct agx3d_ioto_range_patch {
   uint8_t range_count;
   uint8_t reloc_mode;
   uint8_t site_count;
   uint8_t has_lo[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint8_t base_range[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint16_t lo_off[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint16_t base_delta[AGX3D_IOTO_PATCH_MAX_RANGES];
   struct agx3d_ioto_patch_site sites[AGX3D_IOTO_PATCH_MAX_SITES];
};

bool agx3d_ioto_ranges_patch_eligible(const uint64_t *addrs,
                                      const uint16_t *size_halfs,
                                      size_t range_count);

bool agx3d_ioto_build_range_patch(const uint8_t *code, size_t len,
                                  const uint64_t *addrs,
                                  const uint16_t *size_halfs,
                                  size_t range_count,
                                  struct agx3d_ioto_range_patch *out);

bool agx3d_ioto_build_reloc_patch(const uint8_t *code, size_t len,
                                  const unsigned *agx3d_offsets,
                                  const struct agx_ioto_load_relocation *relocs,
                                  size_t reloc_count, const uint64_t *addrs,
                                  const uint16_t *size_halfs,
                                  size_t range_count,
                                  struct agx3d_ioto_range_patch *out);

static inline bool
agx3d_ioto_ranges_match_patch(const struct agx3d_ioto_range_patch *patch,
                              const uint64_t *addrs, size_t range_count)
{
   if (!patch || patch->range_count != range_count ||
       range_count > AGX3D_IOTO_PATCH_MAX_RANGES)
      return false;
   if (range_count && !addrs)
      return false;

   if (patch->reloc_mode)
      return patch->site_count <= AGX3D_IOTO_PATCH_MAX_SITES;

   for (size_t r = 0; r < range_count; ++r) {
      if (patch->has_lo[r])
         continue;
      const uint8_t base = patch->base_range[r];
      if (base >= r || !patch->has_lo[base])
         return false;
      if (addrs[r] < addrs[base] ||
          addrs[r] - addrs[base] != (uint64_t)patch->base_delta[r])
         return false;
   }
   return true;
}

static inline void
agx3d_ioto_apply_range_patch(uint8_t *dst,
                             const struct agx3d_ioto_range_patch *patch,
                             const uint64_t *addrs)
{
   if (patch->reloc_mode) {
      for (size_t k = 0; k < patch->site_count; ++k) {
         const struct agx3d_ioto_patch_site *s = &patch->sites[k];
         const uint32_t lo = (uint32_t)addrs[s->range] + s->delta_B;
         memcpy(dst + s->lo_off, &lo, sizeof(lo));
      }
      return;
   }
   for (size_t r = 0; r < patch->range_count; ++r) {
      if (!patch->has_lo[r])
         continue;
      const uint32_t lo = (uint32_t)addrs[r];
      memcpy(dst + patch->lo_off[r], &lo, sizeof(lo));
   }
}
