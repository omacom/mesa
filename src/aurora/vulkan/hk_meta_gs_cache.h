/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <string.h>
#include "poly/nir/poly_nir.h"
#include "util/disk_cache.h"

enum hk_meta_gs_kind {
   HK_META_GS_NATIVE,
   HK_META_GS_LINE_STIPPLE,
   HK_META_GS_CONSERVATIVE,
};

/* Both caches use the same generator inputs. Pack only named fields: the
 * flexible XFB tail contains padding, and the internal key's byte array is
 * not necessarily aligned for a poly_passthrough_gs_key. The caller provides
 * one byte for the generator plus poly_passthrough_gs_key_size() bytes.
 */
static inline size_t
hk_meta_gs_pack_key(uint8_t *dst, enum hk_meta_gs_kind kind,
                    const struct poly_passthrough_gs_key *gs)
{
   uint8_t *p = dst;
   *p++ = kind;
#define APPEND(field)                                                          \
   do {                                                                        \
      memcpy(p, &(field), sizeof(field));                                      \
      p += sizeof(field);                                                      \
   } while (0)
   APPEND(gs->prim);
   APPEND(gs->outputs);
   APPEND(gs->output_types);
   APPEND(gs->output_components);
   APPEND(gs->clip_distance_array_size);
   APPEND(gs->cull_distance_array_size);
   APPEND(gs->vertex_indices);
   APPEND(gs->barycentrics);
   APPEND(gs->xfb_stride);

   const nir_xfb_info *xfb = &gs->xfb_info;
   APPEND(xfb->buffers_written);
   APPEND(xfb->streams_written);
   for (unsigned i = 0; i < NIR_MAX_XFB_BUFFERS; ++i) {
      APPEND(xfb->buffers[i].stride);
      APPEND(xfb->buffers[i].varying_count);
   }
   APPEND(xfb->buffer_to_stream);
   APPEND(xfb->output_count);
   for (unsigned i = 0; i < xfb->output_count; ++i) {
      const nir_xfb_output_info *out = &xfb->outputs[i];
      APPEND(out->buffer);
      APPEND(out->offset);
      APPEND(out->location);
      APPEND(out->data_is_16bit);
      APPEND(out->high_16bits);
      APPEND(out->mediump);
      APPEND(out->mediump_upconvert_type);
      APPEND(out->component_mask);
      APPEND(out->component_offset);
   }
#undef APPEND
   return p - dst;
}

/* Bind the whole record to its lookup key before the binary reader can
 * allocate or upload shader code.
 */
static inline void
hk_meta_gs_digest(const cache_key key, const void *data, size_t size,
                  blake3_hash hash)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, key, sizeof(cache_key));
   _mesa_blake3_update(&ctx, data, size);
   _mesa_blake3_final(&ctx, hash);
}

static inline size_t
hk_meta_gs_payload_size(const cache_key key, const uint8_t *data, size_t size)
{
   blake3_hash hash;
   if (size <= sizeof(hash) || data[0] != MESA_SHADER_GEOMETRY)
      return 0;

   size -= sizeof(hash);
   hk_meta_gs_digest(key, data, size, hash);
   return memcmp(data + size, hash, sizeof(hash)) ? 0 : size;
}
