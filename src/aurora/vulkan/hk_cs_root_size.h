/* SPDX-License-Identifier: MIT */
#pragma once

#include "aurora/lib/agx_chip.h"

#include <stdbool.h>
#include <stddef.h>

#define HK_CS_ROOT_SIZE       65536u
/* Native G17P allocates its ordinary graphics control-stream root as one
 * 0x8000-byte object and concatenates draws in that root. When it fills, an
 * in-render VDM stream link continues into an upload chunk; a root-capacity
 * boundary is not a retained-render boundary.
 */
#define HK_G17P_VDM_ROOT_SIZE    32768u
#define HK_G17P_VDM_INITIAL_SIZE 12u
#define HK_G17P_VDM_UPLOAD_CHUNK_SIZE 0x1000u
#define HK_GFX_DRAW_RESERVATION  0x2000u
#define HK_CS_SPACE_PADDING      0x800u
/* Every chunk a control stream links on to when it outgrows its root. */
#define HK_CS_CHUNK_SIZE         65536u

/* M5 roots stay small, so the few streams a command buffer opens share its
 * first command BO and a stream that outgrows its root links on. */
#define HK_M5_CDM_ROOT_SIZE   16384u

/* AGX2 control streams link via agx_cs_jump() when a pass outgrows its root.
 * Keeping roots at 16 KiB lets up to four small render or compute passes share
 * one 64 KiB stream span (and eight share a 128 KiB BO) while leaving room for
 * HK_GFX_DRAW_RESERVATION + stream link + HK_CS_SPACE_PADDING. */
#define HK_AGX2_CS_ROOT_SIZE  16384u

/* The flush in front of a compute stream (hk_cs::host_write_flush). */
#define HK_HOST_WRITE_FLUSH_SIZE 4u

static inline size_t
hk_cs_root_size(enum agx_chip chip, bool compute)
{
   if (agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2)
      return HK_AGX2_CS_ROOT_SIZE;

   if (agx_chip_g17_m5(chip))
      return compute ? HK_M5_CDM_ROOT_SIZE : HK_G17P_VDM_ROOT_SIZE;

   if (agx_chip_native_agx3(chip))
      return compute ? HK_M5_CDM_ROOT_SIZE : HK_G17P_VDM_ROOT_SIZE;

   return HK_CS_ROOT_SIZE;
}

static inline bool
hk_cs_space_fits(size_t remaining, size_t requested, size_t link_length)
{
   return requested <= remaining && link_length <= remaining - requested &&
          HK_CS_SPACE_PADDING <= remaining - requested - link_length;
}

static inline bool
hk_graphics_cs_publishable(enum agx_chip chip, bool initialized,
                           bool active_context_selector_valid)
{
   return initialized &&
          (!agx_chip_native_agx3(chip) || active_context_selector_valid);
}
