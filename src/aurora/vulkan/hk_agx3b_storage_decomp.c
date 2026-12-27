/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_agx3b_storage_decomp.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_sync.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "vk_command_buffer.h"
#include "vk_drm_syncobj.h"
#include "vk_image.h"
#include "vk_queue.h"

static inline bool
range_covers(uint32_t a_start, uint32_t a_count,
             uint32_t b_start, uint32_t b_count)
{
   return a_start <= b_start &&
          (a_start + a_count) >= (b_start + b_count);
}

static inline bool
range_overlaps(uint32_t a_start, uint32_t a_count,
               uint32_t b_start, uint32_t b_count)
{
   return a_start < (b_start + b_count) && b_start < (a_start + a_count);
}

static inline bool
entry_covers(const struct hk_g17p_storage_dirty_entry *a,
             const struct hk_g17p_storage_dirty_entry *b)
{
   return a->image == b->image &&
          range_covers(a->base_mip, a->mip_count, b->base_mip, b->mip_count) &&
          range_covers(a->base_layer, a->layer_count,
                       b->base_layer, b->layer_count);
}

static inline bool
entry_overlaps(const struct hk_g17p_storage_dirty_entry *a,
               const struct hk_g17p_storage_dirty_entry *b)
{
   return a->image == b->image &&
          range_overlaps(a->base_mip, a->mip_count,
                         b->base_mip, b->mip_count) &&
          range_overlaps(a->base_layer, a->layer_count,
                         b->base_layer, b->layer_count);
}

static inline void
entry_refresh_producer(struct hk_g17p_storage_dirty_entry *dst,
                       const struct hk_g17p_storage_dirty_entry *src)
{
   if (src->producer_point > dst->producer_point ||
       src->producer_submit_id > dst->producer_submit_id) {
      dst->producer_point = src->producer_point;
      dst->producer_submit_id = src->producer_submit_id;
   }
}

static unsigned
dirty_entry_subtract_2d(const struct hk_g17p_storage_dirty_entry *e,
                        const struct hk_g17p_storage_dirty_entry *range,
                        struct hk_g17p_storage_dirty_entry pieces[4])
{
   /* Exact 2D rectangle difference e \ range into up to 4 disjoint rects. */
   const uint32_t em0 = e->base_mip, em1 = em0 + e->mip_count;
   const uint32_t el0 = e->base_layer, el1 = el0 + e->layer_count;
   const uint32_t rm0 = range->base_mip, rm1 = rm0 + range->mip_count;
   const uint32_t rl0 = range->base_layer, rl1 = rl0 + range->layer_count;
   const uint32_t im0 = MAX2(em0, rm0);
   const uint32_t im1 = MIN2(em1, rm1);

   unsigned n_pieces = 0;
   if (em0 < im0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)em0;
      pieces[n_pieces].mip_count = (uint16_t)(im0 - em0);
      n_pieces++;
   }
   if (im1 < em1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im1;
      pieces[n_pieces].mip_count = (uint16_t)(em1 - im1);
      n_pieces++;
   }
   if (el0 < rl0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)el0;
      pieces[n_pieces].layer_count = (uint16_t)(MIN2(el1, rl0) - el0);
      n_pieces++;
   }
   if (rl1 < el1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)MAX2(el0, rl1);
      pieces[n_pieces].layer_count = (uint16_t)(el1 - MAX2(el0, rl1));
      n_pieces++;
   }
   return n_pieces;
}

static void
dynarray_subtract_range(struct util_dynarray *arr,
                        const struct hk_g17p_storage_dirty_entry *range,
                        bool filter_producer_queue,
                        struct hk_queue *producer_queue, bool only_reset_only)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image ||
          (filter_producer_queue && e.producer_queue != producer_queue) ||
          (only_reset_only && !e.reset_only) || !entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      if (entry_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dynarray_add_single_entry(struct util_dynarray *arr,
                          const struct hk_g17p_storage_dirty_entry *entry)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);

   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue != entry->producer_queue)
         continue;

      if (items[i].image != entry->image)
         continue;

      if (entry_covers(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         if (!items[i].reset_only || entry->reset_only) {
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }

      if (items[i].reset_only != entry->reset_only)
         continue;

      /* Coalesce entries with identical mip span and adjacent/overlapping
       * layers, or identical layer span and adjacent/overlapping mips. */
      if (items[i].base_mip == entry->base_mip &&
          items[i].mip_count == entry->mip_count) {
         const uint32_t a0 = items[i].base_layer;
         const uint32_t a1 = a0 + items[i].layer_count;
         const uint32_t b0 = entry->base_layer;
         const uint32_t b1 = b0 + entry->layer_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_layer = (uint16_t)lo;
            items[i].layer_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
      if (items[i].base_layer == entry->base_layer &&
          items[i].layer_count == entry->layer_count) {
         const uint32_t a0 = items[i].base_mip;
         const uint32_t a1 = a0 + items[i].mip_count;
         const uint32_t b0 = entry->base_mip;
         const uint32_t b1 = b0 + entry->mip_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_mip = (uint16_t)lo;
            items[i].mip_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
   }

   util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *entry);
}

static void
dynarray_add_entry(struct util_dynarray *arr,
                   const struct hk_g17p_storage_dirty_entry *entry)
{
   /* Maintain the invariant that for any (image, producer_queue), a
    * reset_only=true entry never overlaps a reset_only=false (full decompress)
    * entry, so a broader metadata reset can never overwrite compressed tiles
    * before or after a narrower decompress. */
   if (!entry->reset_only) {
      dynarray_subtract_range(arr, entry, true, entry->producer_queue,
                              true /* only_reset_only */);
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   bool overlaps_full = false;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          items[i].image == entry->image && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (entry_covers(&items[i], entry)) {
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
         overlaps_full = true;
      }
   }

   if (!overlaps_full) {
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct util_dynarray rem = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry, *entry);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          items[i].image == entry->image && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         entry_refresh_producer(&items[i], entry);
         dynarray_subtract_range(&rem, &items[i], false, NULL, false);
      }
   }
   util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r)
      dynarray_add_single_entry(arr, r);
   util_dynarray_fini(&rem);
}

static void
dynarray_remove_range(struct util_dynarray *arr,
                      const struct hk_g17p_storage_dirty_entry *range,
                      bool remove_any_overlap)
{
   if (arr->size == 0)
      return;

   if (!remove_any_overlap) {
      dynarray_subtract_range(arr, range, false, NULL, false);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image || !entry_overlaps(&e, range))
         items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
}

static void
dynarray_add_va_range(struct util_dynarray *arr, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image)
{
   if (va_lo >= va_hi)
      return;

   struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].va_lo <= va_lo && items[i].va_hi >= va_hi &&
          (items[i].keep_image == NULL || items[i].keep_image == keep_image))
         return;
   }
   util_dynarray_append_typed(arr, struct hk_g17p_storage_va_range,
                        ((struct hk_g17p_storage_va_range){
                           .va_lo = va_lo,
                           .va_hi = va_hi,
                           .keep_image = keep_image,
                        }));
}

static uint32_t
dynarray_evict_alias_va(struct util_dynarray *arr, uint64_t va_lo,
                        uint64_t va_hi, const struct hk_image *keep_image)
{
   if (va_lo >= va_hi || arr->size == 0)
      return 0;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   uint32_t evicted = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry *e = &items[i];
      if (e->image != keep_image && e->va_lo < e->va_hi &&
          e->va_lo < va_hi && va_lo < e->va_hi) {
         evicted++;
         continue;
      }
      items[out++] = *e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   return evicted;
}

static bool
image_range_has_compressed_level(const struct hk_image *image,
                                 uint32_t base_mip, uint32_t mip_count)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   if (!layout->compressed)
      return false;
   for (uint32_t i = 0; i < mip_count; ++i) {
      if (ail_is_level_logically_compressed(layout, base_mip + i))
         return true;
   }
   return false;
}

static bool
hk_g17p_storage_image_may_alias_buffer(const struct hk_image *image)
{
   if (!image)
      return false;
   const struct hk_device_memory *mem = image->planes[0].mem;
   if (!mem)
      return false;
   return p_atomic_read(&mem->has_buffer_binding) != 0 ||
          mem->alias_import || mem->alias_fd ||
          mem->vk.export_handle_types != 0;
}

static bool
entry_has_buf_alias(const struct hk_g17p_storage_dirty_entry *entry)
{
   return hk_g17p_storage_image_may_alias_buffer(entry->image);
}

static uint32_t
mip_range_bitmask(uint32_t base_mip, uint32_t mip_count)
{
   uint32_t mask = 0;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (lvl < 32)
         mask |= BITFIELD_BIT(lvl);
   }
   return mask;
}

static void
image_clear_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count)
{
   if (!image)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask)
      __atomic_fetch_and(&image->g17p_storage_uncomp_mips, ~mask,
                         __ATOMIC_RELEASE);
}

static void
image_set_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count, uint32_t base_layer,
                      uint32_t layer_count)
{
   if (!image || base_layer != 0 || layer_count < image->vk.array_layers)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask)
      __atomic_fetch_or(&image->g17p_storage_uncomp_mips, mask,
                        __ATOMIC_RELEASE);
}

static bool
image_range_meta_uncomp(const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count)
{
   if (!image || !image->planes[0].layout.compressed)
      return false;
   const struct ail_layout *layout = &image->planes[0].layout;
   const uint32_t uncomp =
      __atomic_load_n(&image->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (!ail_is_level_logically_compressed(layout, lvl))
         continue;
      if (lvl >= 32 || !(uncomp & BITFIELD_BIT(lvl)))
         return false;
   }
   return true;
}

static bool
image_range_meta_uncomp_safe(const struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count)
{
   return image &&
          !__atomic_load_n(&image->g17p_storage_has_va_alias,
                           __ATOMIC_ACQUIRE) &&
          !hk_g17p_storage_image_may_alias_buffer(image) &&
          image_range_meta_uncomp(image, base_mip, mip_count);
}

static bool
cmd_dirty_overlaps(const struct hk_g17p_storage_cmd_state *st,
                   const struct hk_image *image, uint32_t base_mip,
                   uint32_t mip_count, uint32_t base_layer,
                   uint32_t layer_count)
{
   if (!st || !image)
      return false;
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (!e->reset_only && entry_overlaps(e, &query))
         return true;
   }
   return false;
}

static bool
dev_dormant_contains_image(const struct hk_g17p_storage_dev_state *st,
                           const struct hk_image *image)
{
   util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry, e) {
      if (e->image == image)
         return true;
   }
   return false;
}

static void
dev_sync_dirty_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dirty, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dirty_count, n);
}

static void
dev_sync_dormant_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dormant, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dormant_count, n);
}

static void
dev_sync_inflight_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->inflight, struct hk_g17p_storage_inflight);
   p_atomic_set(&st->inflight_count, n);
}

static bool
dev_dirty_contains_image(const struct hk_g17p_storage_dev_state *st,
                         const struct hk_image *image)
{
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (e->image == image)
         return true;
   }
   return false;
}

static uint32_t
dev_evict_alias_va(struct hk_g17p_storage_dev_state *dev_st, uint64_t va_lo,
                   uint64_t va_hi, const struct hk_image *keep_image)
{
   if (va_lo >= va_hi)
      return 0;

   uint32_t evicted = 0;

   if (dev_st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (e.image != keep_image && e.va_lo < e.va_hi &&
             e.va_lo < va_hi && va_lo < e.va_hi)
            continue;
         if (out != i) {
            items[i] = items[out];
            items[out] = e;
         }
         out++;
      }

      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      for (size_t i = out; i < count; ++i) {
         if (items[i].image) {
            __atomic_store_n(&items[i].image->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
            if (!dev_dirty_contains_image(dev_st, items[i].image))
               p_atomic_set(&items[i].image->g17p_storage_dev_dirty, 0);
         }
      }
      evicted += (uint32_t)(count - out);
   }

   if (dev_st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (e.image != keep_image && e.va_lo < e.va_hi &&
             e.va_lo < va_hi && va_lo < e.va_hi)
            continue;
         if (out != i) {
            items[i] = items[out];
            items[out] = e;
         }
         out++;
      }

      dev_st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      for (size_t i = out; i < count; ++i) {
         if (items[i].image) {
            __atomic_store_n(&items[i].image->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
            if (!dev_dormant_contains_image(dev_st, items[i].image))
               __atomic_store_n(&items[i].image->g17p_storage_ever_compressed,
                                0u, __ATOMIC_RELEASE);
         }
      }
      evicted += (uint32_t)(count - out);
   }

   return evicted;
}

void
hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason)
{
   if (!dev || !dev->g17p_storage_decomp.stats_enabled)
      return;

   const struct hk_g17p_storage_stats *s = &dev->g17p_storage_decomp.stats;
   mesa_logi(
      "hk: g17p_storage_rt_compress [%s]: admitted=%" PRIu64
      " storage_views=%" PRIu64 " demoted=%" PRIu64
      " zero_overhead_renders=%" PRIu64 " decompresses=%" PRIu64
      " resets=%" PRIu64 " skipped_srv=%" PRIu64 " submit_prepends=%" PRIu64
      " alias_evicts=%" PRIu64 " submits=%" PRIu64,
      reason ? reason : "stats",
      p_atomic_read_relaxed(&s->admitted),
      p_atomic_read_relaxed(&s->storage_views),
      p_atomic_read_relaxed(&s->demoted),
      p_atomic_read_relaxed(&s->zero_overhead_renders),
      p_atomic_read_relaxed(&s->decompresses),
      p_atomic_read_relaxed(&s->resets),
      p_atomic_read_relaxed(&s->skipped_srv),
      p_atomic_read_relaxed(&s->submit_prepends),
      p_atomic_read_relaxed(&s->alias_evicts),
      p_atomic_read_relaxed(&s->submits));
}

static void
dev_clear_sync_signals(struct hk_g17p_storage_dev_state *st)
{
   util_dynarray_foreach(&st->sync_signals, struct hk_g17p_storage_sync_signal,
                         sig) {
      util_dynarray_fini(&sig->clocks);
   }
   util_dynarray_clear(&st->sync_signals);
}

void
hk_g17p_storage_decomp_device_init(struct hk_device *dev, enum agx_chip chip)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   memset(st, 0, sizeof(*st));
   simple_mtx_init(&st->lock, mtx_plain);
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant = UTIL_DYNARRAY_INIT;
   st->inflight = UTIL_DYNARRAY_INIT;
   st->mem_binds = UTIL_DYNARRAY_INIT;
   st->sync_signals = UTIL_DYNARRAY_INIT;
   st->demote_threshold = 2;
   st->stats_enabled = (dev->dev.debug & AGX_DBG_PERF) != 0;
   st->enabled = agx_chip_native_agx3(chip);
   st->initialized = true;
}

void
hk_g17p_storage_decomp_device_finish(struct hk_device *dev)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized)
      return;

   hk_g17p_storage_stats_log(dev, "destroy");

   simple_mtx_lock(&st->lock);
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant);
   util_dynarray_fini(&st->inflight);
   util_dynarray_fini(&st->mem_binds);
   dev_clear_sync_signals(st);
   util_dynarray_fini(&st->sync_signals);
   p_atomic_set(&st->dirty_count, 0);
   p_atomic_set(&st->dormant_count, 0);
   p_atomic_set(&st->inflight_count, 0);
   simple_mtx_unlock(&st->lock);

   simple_mtx_destroy(&st->lock);
   st->initialized = false;
}

static void
wait_and_prune_inflight(struct hk_device *dev, struct hk_image *image,
                        struct hk_device_memory *mem)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;

   for (;;) {
      struct hk_queue *wait_queue = NULL;
      uint64_t wait_point = 0;
      bool pending_submit = false;

      simple_mtx_lock(&st->lock);
      const bool device_lost = vk_device_is_lost_no_report(&dev->vk);
      struct hk_g17p_storage_inflight *items = st->inflight.data;
      const size_t count =
         util_dynarray_num_elements(&st->inflight,
                                    struct hk_g17p_storage_inflight);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_inflight e = items[i];
         const bool done =
            e.point == 0 ||
            (e.point != UINT64_MAX && e.queue &&
             p_atomic_read(&e.queue->drm.signalled_value) >= e.point);
         if (done)
            continue;

         const bool matches =
            (image && e.image == image) || (mem && e.mem == mem);
         if (matches) {
            if (device_lost)
               continue;
            if (e.point == UINT64_MAX) {
               pending_submit = true;
               items[out++] = e;
               continue;
            }
            if (!e.queue || !e.queue->drm.syncobj)
               continue;
            if (!wait_queue) {
               wait_queue = e.queue;
               wait_point = e.point;
            }
         }
         items[out++] = e;
      }
      st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
      dev_sync_inflight_count(st);
      simple_mtx_unlock(&st->lock);

      if (device_lost)
         break;

      if (wait_queue && wait_queue->drm.syncobj && wait_point) {
         int ret;
         do {
            ret = drmSyncobjTimelineWait(
               dev->dev.fd, &wait_queue->drm.syncobj, &wait_point, 1,
               INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL);
         } while (ret == -EINTR);
         if (!ret) {
            hk_queue_note_signalled(wait_queue, wait_point);
            continue;
         }
         break;
      }

      if (pending_submit) {
         sched_yield();
         continue;
      }
      break;
   }
}

static bool make_dirty_entry(struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count, uint32_t base_layer,
                             uint32_t layer_count,
                             struct hk_g17p_storage_dirty_entry *out);

void
hk_g17p_storage_note_storage_view(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image || !image->g17p_storage_decomp)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (likely(__atomic_load_n(&image->g17p_storage_view_created,
                              __ATOMIC_ACQUIRE) == 2u))
      return;

   simple_mtx_lock(&st->lock);
   if (__atomic_load_n(&image->g17p_storage_view_created,
                       __ATOMIC_RELAXED) == 2u) {
      simple_mtx_unlock(&st->lock);
      return;
   }

   /* Dekker store (B1): publish storage_view_created != 0 BEFORE checking
    * ever_compressed / dormant entries (B2), paired with SEQ_CST store-load
    * in submit_prepare so neither ordering can miss dirtying this image. */
   __atomic_store_n(&image->g17p_storage_view_created, 1u, __ATOMIC_SEQ_CST);
   __atomic_add_fetch(&st->storage_view_gen, 1u, __ATOMIC_SEQ_CST);
   p_atomic_inc(&st->stats.storage_views);

   const bool ever_comp =
      __atomic_load_n(&image->g17p_storage_ever_compressed,
                      __ATOMIC_SEQ_CST) != 0;
   const bool demoted =
      __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) != 0;

   bool promoted = false;
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image == image) {
            const bool skip_reset =
               demoted && items[i].reset_only &&
               image_range_meta_uncomp_safe(image, items[i].base_mip,
                                            items[i].mip_count);
            if (!skip_reset) {
               dynarray_add_entry(&st->dirty, &items[i]);
               promoted = true;
            }
         } else {
            items[out++] = items[i];
         }
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   }

   if (ever_comp && !promoted && !demoted) {
      struct hk_g17p_storage_dirty_entry full;
      if (make_dirty_entry(image, 0, image->vk.mip_levels, 0,
                           image->vk.array_layers, &full)) {
         dynarray_add_entry(&st->dirty, &full);
         promoted = true;
      }
   }

   if (promoted) {
      p_atomic_set(&image->g17p_storage_dev_dirty, 1);
      dev_sync_dirty_count(st);
   }
   dev_sync_dormant_count(st);

   __atomic_store_n(&image->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&st->lock);
}

void
hk_g17p_storage_note_image_bind(struct hk_device *dev,
                                struct hk_device_memory *mem,
                                struct hk_image *image, uint64_t lo,
                                uint64_t hi)
{
   if (!dev || !mem || !image || lo >= hi)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   simple_mtx_lock(&st->lock);
   struct hk_g17p_storage_mem_bind *items = st->mem_binds.data;
   const size_t count =
      util_dynarray_num_elements(&st->mem_binds,
                                 struct hk_g17p_storage_mem_bind);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].mem != mem || items[i].image == image)
         continue;
      if (items[i].lo < hi && lo < items[i].hi) {
         __atomic_store_n(&image->g17p_storage_has_va_alias, 1u,
                          __ATOMIC_RELEASE);
         if (items[i].image) {
            __atomic_store_n(&items[i].image->g17p_storage_has_va_alias, 1u,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&items[i].image->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
         }
      }
   }
   util_dynarray_append_typed(&st->mem_binds, struct hk_g17p_storage_mem_bind,
                              ((struct hk_g17p_storage_mem_bind){
                                 .mem = mem,
                                 .image = image,
                                 .lo = lo,
                                 .hi = hi,
                              }));
   p_atomic_inc(&image->g17p_storage_mem_bind_count);
   simple_mtx_unlock(&st->lock);
}

/* Maximum average compressed render tile load/store sweeps per decompress
 * below which adaptive demotion triggers. A multi-pass render target (e.g.
 * >= 2 LOAD+STORE passes = 4 sweeps per decompress, such as HDR scene color
 * targets with 5 full-res LS:LS passes and 1 post-process decompress) saves
 * far more memory bandwidth staying compressed than the single decompress
 * costs; single-pass UAV-hot ping-pong targets (1-2 sweeps/decompress) still
 * demote at demote_threshold. */
#define HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP 4u

static void
note_decompress_count(struct hk_g17p_storage_dev_state *st,
                      struct hk_image *image)
{
   if (!st || !st->demote_threshold || !image || !image->g17p_storage_decomp)
      return;

   const uint32_t count = __atomic_add_fetch(
      &image->g17p_storage_decompress_count, 1u, __ATOMIC_RELAXED);
   const uint64_t sweeps = __atomic_load_n(
      &image->g17p_storage_render_sweeps, __ATOMIC_RELAXED);
   if (count >= st->demote_threshold &&
       sweeps < (uint64_t)count * HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP &&
       !__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_RELAXED)) {
      if (__atomic_exchange_n(&image->g17p_storage_demoted, 1u,
                              __ATOMIC_RELEASE) == 0u) {
         p_atomic_inc(&st->stats.demoted);
      }
   }
}

static void
note_decompress_with_state(struct hk_g17p_storage_dev_state *st,
                           struct hk_image *image, uint32_t base_mip,
                           uint32_t mip_count, uint32_t base_layer,
                           uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return;

   image_set_uncomp_mips(image, base_mip, mip_count, base_layer, layer_count);
   note_decompress_count(st, image);
}

void
hk_g17p_storage_note_decompress(struct hk_device *dev, struct hk_image *image,
                                uint32_t base_mip, uint32_t mip_count,
                                uint32_t base_layer, uint32_t layer_count)
{
   note_decompress_with_state(dev ? &dev->g17p_storage_decomp : NULL, image,
                              base_mip, mip_count, base_layer, layer_count);
}

bool
hk_g17p_storage_should_write_uncompressed(struct hk_cmd_buffer *cmd,
                                          struct hk_image *image,
                                          uint32_t base_mip, uint32_t mip_count,
                                          uint32_t base_layer,
                                          uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return false;
   if (!__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE))
      return false;
   /* Never switch to uncompressed mid-CB over this CB's own dirty compressed
    * writes. */
   if (cmd && cmd_dirty_overlaps(&cmd->g17p_storage, image, base_mip, mip_count,
                                 base_layer, layer_count))
      return false;

   const bool cmd_clean =
      cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                          mip_count, base_layer, layer_count);
   if (!cmd_clean && !image_range_meta_uncomp(image, base_mip, mip_count))
      return false;

   /* If this CB did not itself decompress/reset this range earlier, record an
    * uncompressed-write guard so submit-time prep flushes any prior compressed
    * write (e.g. from a pre-demotion or SIMULTANEOUS_USE CB submitted right
    * before this CB) before uncompressed tiles overwrite compressed metadata. */
   if (cmd && !cmd_clean) {
      struct hk_g17p_storage_dirty_entry entry;
      if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                           &entry))
         dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
   }
   return true;
}

void
hk_g17p_storage_dev_forget_image(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image)
      return;

   const bool has_mem_binds =
      p_atomic_read(&image->g17p_storage_mem_bind_count) != 0;
   if (!image->g17p_storage_decomp && !has_mem_binds)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (!has_mem_binds &&
       p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0 &&
       !p_atomic_read(&image->g17p_storage_dev_dirty) &&
       !__atomic_load_n(&image->g17p_storage_ever_compressed,
                        __ATOMIC_ACQUIRE))
      return;

   simple_mtx_lock(&st->lock);
   if (st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image != image)
            items[out++] = items[i];
      }
      st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dirty_count(st);
   }
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image != image)
            items[out++] = items[i];
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dormant_count(st);
   }
   if (p_atomic_read(&image->g17p_storage_mem_bind_count) != 0) {
      if (st->mem_binds.size != 0) {
         struct hk_g17p_storage_mem_bind *items = st->mem_binds.data;
         const size_t count =
            util_dynarray_num_elements(&st->mem_binds,
                                       struct hk_g17p_storage_mem_bind);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (items[i].image != image)
               items[out++] = items[i];
         }
         st->mem_binds.size = out * sizeof(struct hk_g17p_storage_mem_bind);
      }
      p_atomic_set(&image->g17p_storage_mem_bind_count, 0);
   }
   p_atomic_set(&image->g17p_storage_dev_dirty, 0);
   __atomic_store_n(&image->g17p_storage_ever_compressed, 0u, __ATOMIC_RELEASE);
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->image == image)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, image, NULL);
}

void
hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   simple_mtx_lock(&st->lock);
   if (st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            p_atomic_set(&img->g17p_storage_dev_dirty, 0);
            continue;
         }
         items[out++] = items[i];
      }
      st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dirty_count(st);
   }
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            __atomic_store_n(&img->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
            continue;
         }
         items[out++] = items[i];
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dormant_count(st);
   }
   if (st->mem_binds.size != 0) {
      struct hk_g17p_storage_mem_bind *items = st->mem_binds.data;
      const size_t count =
         util_dynarray_num_elements(&st->mem_binds,
                                    struct hk_g17p_storage_mem_bind);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].mem == mem) {
            if (items[i].image) {
               assert(p_atomic_read(
                         &items[i].image->g17p_storage_mem_bind_count) > 0);
               p_atomic_dec(&items[i].image->g17p_storage_mem_bind_count);
            }
            continue;
         }
         items[out++] = items[i];
      }
      st->mem_binds.size = out * sizeof(struct hk_g17p_storage_mem_bind);
   }
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->mem == mem)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, NULL, mem);
}

void
hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st)
{
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant_dirty = UTIL_DYNARRAY_INIT;
   st->dormant_intra_cb = UTIL_DYNARRAY_INIT;
   st->uncomp_writes = UTIL_DYNARRAY_INIT;
   st->decompresses = UTIL_DYNARRAY_INIT;
   st->clean = UTIL_DYNARRAY_INIT;
   st->clean_before_storage = UTIL_DYNARRAY_INIT;
   st->clean_after = UTIL_DYNARRAY_INIT;
   st->evict_vas_before_storage = UTIL_DYNARRAY_INIT;
   st->evict_vas_after = UTIL_DYNARRAY_INIT;
   st->barrier_ops = UTIL_DYNARRAY_INIT;
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
}

void
hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_clear(&st->dirty);
   util_dynarray_clear(&st->dormant_dirty);
   util_dynarray_clear(&st->dormant_intra_cb);
   util_dynarray_clear(&st->uncomp_writes);
   util_dynarray_clear(&st->decompresses);
   util_dynarray_clear(&st->clean);
   util_dynarray_clear(&st->clean_before_storage);
   util_dynarray_clear(&st->clean_after);
   util_dynarray_clear(&st->evict_vas_before_storage);
   util_dynarray_clear(&st->evict_vas_after);
   util_dynarray_clear(&st->barrier_ops);
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
}

void
hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant_dirty);
   util_dynarray_fini(&st->dormant_intra_cb);
   util_dynarray_fini(&st->uncomp_writes);
   util_dynarray_fini(&st->decompresses);
   util_dynarray_fini(&st->clean);
   util_dynarray_fini(&st->clean_before_storage);
   util_dynarray_fini(&st->clean_after);
   util_dynarray_fini(&st->evict_vas_before_storage);
   util_dynarray_fini(&st->evict_vas_after);
   util_dynarray_fini(&st->barrier_ops);
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
}

static bool
make_dirty_entry(struct hk_image *image, uint32_t base_mip, uint32_t mip_count,
                 uint32_t base_layer, uint32_t layer_count,
                 struct hk_g17p_storage_dirty_entry *out)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   if (base_mip >= image->vk.mip_levels || base_layer >= image->vk.array_layers)
      return false;

   if (mip_count == VK_REMAINING_MIP_LEVELS ||
       mip_count > image->vk.mip_levels - base_mip)
      mip_count = image->vk.mip_levels - base_mip;
   if (layer_count == VK_REMAINING_ARRAY_LAYERS ||
       layer_count > image->vk.array_layers - base_layer)
      layer_count = image->vk.array_layers - base_layer;

   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return false;

   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);
   if (va_lo >= va_hi) {
      va_lo = 0;
      va_hi = 0;
   }

   *out = (struct hk_g17p_storage_dirty_entry){
      .image = image,
      .producer_queue = NULL,
      .producer_point = 0,
      .producer_submit_id = 0,
      .va_lo = va_lo,
      .va_hi = va_hi,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
      .reset_only = false,
   };
   return true;
}

static void
cmd_promote_dormant_if_needed(struct hk_cmd_buffer *cmd)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (st->dormant_dirty.size == 0)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   uint32_t cur_gen = 0;
   if (dev) {
      cur_gen = __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                __ATOMIC_ACQUIRE);
      if (cur_gen == st->checked_view_gen)
         return;
   }

   struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dormant_dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].image &&
          __atomic_load_n(&items[i].image->g17p_storage_view_created,
                          __ATOMIC_ACQUIRE) != 0) {
         dynarray_add_entry(&st->dirty, &items[i]);
      } else {
         items[out++] = items[i];
      }
   }
   st->dormant_dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   if (dev)
      st->checked_view_gen = cur_gen;
}

bool
hk_g17p_storage_cmd_has_pending_dirty(struct hk_cmd_buffer *cmd)
{
   if (cmd->g17p_storage.dirty.size != 0)
      return true;
   if (unlikely(cmd->g17p_storage.dormant_dirty.size != 0)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (unlikely(__atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                   __ATOMIC_ACQUIRE) !=
                   cmd->g17p_storage.checked_view_gen)) {
         cmd_promote_dormant_if_needed(cmd);
         return cmd->g17p_storage.dirty.size != 0;
      }
   }
   return false;
}

void
hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;

   /* Read storage_view_gen BEFORE storage_view_created: note_storage_view()
    * writes storage_view_created=1 before incrementing storage_view_gen, so
    * observing view_created==0 guarantees checked_view_gen lags any concurrent
    * or future view creation. */
   const uint32_t gen =
      dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                            __ATOMIC_ACQUIRE)
          : 0;
   const bool has_view =
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE) != 0;

   dynarray_remove_range(&st->clean, &entry, true);
   dynarray_remove_range(&st->clean_after, &entry, true);
   if (has_view) {
      /* Exact subtraction preserves sibling mips/layers (e.g. an earlier
       * dormant UNDEFINED reset on mips 0..1 when mip 0 is rendered). Promote
       * any remaining dormant_dirty ranges for this now-active image. */
      dynarray_remove_range(&st->dormant_dirty, &entry, false);
      if (st->dormant_dirty.size != 0) {
         struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
         const size_t count = util_dynarray_num_elements(
            &st->dormant_dirty, struct hk_g17p_storage_dirty_entry);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (items[i].image == image)
               dynarray_add_entry(&st->dirty, &items[i]);
            else
               items[out++] = items[i];
         }
         st->dormant_dirty.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
      }
      if (st->dormant_dirty.size == 0) {
         st->dormant_untracked = false;
         st->dormant_open_cs = NULL;
      }
      dynarray_add_entry(&st->dirty, &entry);
   } else {
      if (st->dormant_dirty.size == 0)
         st->checked_view_gen = gen;
      entry.covered_by_intra_cb = false;
      dynarray_add_entry(&st->dormant_dirty, &entry);
      st->dormant_untracked = true;
      if (cmd->current_cs.cs)
         st->dormant_open_cs = cmd->current_cs.cs;
      if (dev)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.zero_overhead_renders);
   }
}

void
hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                  const struct hk_rendering_state *render,
                                  bool mid_pass_split)
{
   if (!cmd || !render)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   const bool suspending_pass =
      (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const uint32_t pass_layers =
      render->view_mask ? util_last_bit(render->view_mask) : render->layer_count;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      if (att->iview && att->iview->vk.image &&
          (mid_pass_split || att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           suspending_pass) &&
          !render->tilebuffer.spilled[i] && !att->g17p_uncompressed_eot) {
         struct hk_image *img =
            container_of(att->iview->vk.image, struct hk_image, vk);
         if (img->g17p_storage_decomp) {
            if (!mid_pass_split &&
                __atomic_load_n(&img->g17p_storage_view_created,
                                __ATOMIC_RELAXED) != 0 &&
                !__atomic_load_n(&img->g17p_storage_demoted,
                                 __ATOMIC_RELAXED)) {
               const uint64_t sweep_weight =
                  att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ? 2u : 1u;
               __atomic_add_fetch(&img->g17p_storage_render_sweeps,
                                  sweep_weight, __ATOMIC_RELAXED);
            }
            const uint32_t layers =
               MIN2(pass_layers, att->iview->vk.layer_count);
            hk_g17p_storage_cmd_mark_dirty(cmd, img,
                                           att->iview->vk.base_mip_level, 1,
                                           att->iview->vk.base_array_layer,
                                           layers);
         }
      }
      if (!mid_pass_split && att->resolve_mode != VK_RESOLVE_MODE_NONE &&
          att->resolve_iview && att->resolve_iview->vk.image &&
          !att->g17p_uncompressed_resolve_eot &&
          (render->g17p_direct_color_resolve ||
           (render->agx2_resolve_mask & BITFIELD_BIT(i)))) {
         struct hk_image *res_img =
            container_of(att->resolve_iview->vk.image, struct hk_image, vk);
         if (res_img->g17p_storage_decomp) {
            if (__atomic_load_n(&res_img->g17p_storage_view_created,
                                __ATOMIC_RELAXED) != 0 &&
                !__atomic_load_n(&res_img->g17p_storage_demoted,
                                 __ATOMIC_RELAXED)) {
               __atomic_add_fetch(&res_img->g17p_storage_render_sweeps, 1u,
                                  __ATOMIC_RELAXED);
            }
            const uint32_t layers =
               MIN2(pass_layers, att->resolve_iview->vk.layer_count);
            hk_g17p_storage_cmd_mark_dirty(
               cmd, res_img, att->resolve_iview->vk.base_mip_level, 1,
               att->resolve_iview->vk.base_array_layer, layers);
         }
      }
   }
}

void
hk_g17p_storage_cmd_mark_clean(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_remove_range(&st->dirty, &entry, false);
   dynarray_remove_range(&st->dormant_dirty, &entry, false);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_add_entry(&st->clean, &entry);
   dynarray_add_entry(&st->clean_after, &entry);
   if (!st->uses_storage_shader && st->uncomp_writes.size == 0)
      dynarray_add_entry(&st->clean_before_storage, &entry);
}

bool
hk_g17p_storage_cmd_is_clean(const struct hk_g17p_storage_cmd_state *st,
                             const struct hk_image *image,
                             uint32_t base_mip, uint32_t mip_count,
                             uint32_t base_layer, uint32_t layer_count)
{
   if (!st || !image || !mip_count || !layer_count)
      return false;

   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };

   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return false;
   }

   util_dynarray_foreach(&st->clean, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_covers(e, &query))
         return true;
   }

   return false;
}

void
hk_g17p_storage_cmd_evict_alias_va(struct hk_cmd_buffer *cmd,
                                   uint64_t va_lo, uint64_t va_hi,
                                   const struct hk_image *keep_image)
{
   if (!cmd || va_lo >= va_hi)
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   const uint32_t evicted =
      dynarray_evict_alias_va(&st->dirty, va_lo, va_hi, keep_image) +
      dynarray_evict_alias_va(&st->dormant_dirty, va_lo, va_hi, keep_image);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_evict_alias_va(&st->clean, va_lo, va_hi, keep_image);
   dynarray_evict_alias_va(&st->clean_after, va_lo, va_hi, keep_image);

   if (evicted && cmd->vk.base.device) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      p_atomic_add(&dev->g17p_storage_decomp.stats.alias_evicts, evicted);
   }

   dynarray_add_va_range(&st->evict_vas_after, va_lo, va_hi, keep_image);
   if (!st->uses_storage_shader && st->uncomp_writes.size == 0)
      dynarray_add_va_range(&st->evict_vas_before_storage, va_lo, va_hi,
                            keep_image);
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier(const struct hk_g17p_storage_cmd_state *st,
                                 const struct hk_image *image,
                                 const VkImageMemoryBarrier2 *bar,
                                 uint32_t queue_family_index,
                                 bool *acquire_out)
{
   if (acquire_out)
      *acquire_out = false;

   if (!image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return HK_G17P_STORAGE_BAR_NONE;

   const VkImageSubresourceRange *range = &bar->subresourceRange;
   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return HK_G17P_STORAGE_BAR_NONE;

   bool acquire = false;
   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex) {
      if (bar->dstQueueFamilyIndex != queue_family_index)
         return HK_G17P_STORAGE_BAR_NONE;
      acquire = true;
   }
   if (acquire_out)
      *acquire_out = acquire;

   /* ZERO_INITIALIZED_EXT requires valid tile_uncompressed metadata on Gen9
    * even before a STORAGE_BIT view exists (zeroed metadata does not decode
    * as zero on Gen9). */
   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
      return (bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
                ? HK_G17P_STORAGE_BAR_RESET
                : HK_G17P_STORAGE_BAR_NONE;
   }

   /* Prong 1: while no application STORAGE_BIT VkImageView has been created
    * for this image, shaders cannot legally access it as a storage image.
    * Stay zero-overhead compressed (no UNDEFINED metadata reset, no decompress). */
   if (!__atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE))
      return HK_G17P_STORAGE_BAR_NONE;

   const bool demoted =
      __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) != 0;

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      if (bar->newLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         return HK_G17P_STORAGE_BAR_NONE;
      /* Prong 2: a demoted non-aliased image whose metadata for this range is
       * already guaranteed tile_uncompressed (and not dirty) needs zero resets. */
      if (demoted &&
          !__atomic_load_n(&image->g17p_storage_has_va_alias,
                           __ATOMIC_ACQUIRE) &&
          !hk_g17p_storage_image_may_alias_buffer(image) &&
          !p_atomic_read(&image->g17p_storage_dev_dirty) &&
          !cmd_dirty_overlaps(st, image, base_mip, mip_count, base_layer,
                              layer_count) &&
          image_range_meta_uncomp(image, base_mip, mip_count))
         return HK_G17P_STORAGE_BAR_NONE;
      return HK_G17P_STORAGE_BAR_RESET;
   }

   /* Most non-GENERAL layouts cannot be bound as storage images (keeping
    * RTV->SRV, RTV->TRANSFER_SRC, TRANSFER_DST->RTV, etc. 100% compressed).
    * VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR can bind storage images; it
    * stays compressed across the transition and relies on lazy storage-shader
    * flushes and mid-pass render-end dirty tracking if accessed via storage. */
   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return HK_G17P_STORAGE_BAR_NONE;

   if (st && hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count,
                                          base_layer, layer_count))
      return HK_G17P_STORAGE_BAR_NONE;

   /* Prong 2: once demoted and all prior compressed writes have been drained,
    * future renders write uncompressed over tile_uncompressed metadata -> 0
    * decompresses on GENERAL transitions. */
   if (demoted && !p_atomic_read(&image->g17p_storage_dev_dirty) &&
       !cmd_dirty_overlaps(st, image, base_mip, mip_count, base_layer,
                           layer_count) &&
       image_range_meta_uncomp(image, base_mip, mip_count))
      return HK_G17P_STORAGE_BAR_NONE;

   const VkAccessFlags2 storage_access =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT;

   if (bar->dstAccessMask & storage_access)
      return HK_G17P_STORAGE_BAR_DECOMPRESS;

   /* Explicit transition into GENERAL from a non-GENERAL layout (e.g.
    * COLOR_ATTACHMENT_OPTIMAL -> GENERAL) unless dstAccessMask names only
    * non-storage accesses that work natively on compressed Gen9 surfaces.
    * Empty dstAccessMask (layout-only / QFOT) and legacy SHADER_READ_BIT
    * (which encompasses storage reads) remain conservative and decompress. */
   const VkAccessFlags2 non_storage_access =
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   if (bar->oldLayout != VK_IMAGE_LAYOUT_GENERAL &&
       (bar->dstAccessMask == 0 ||
        (bar->dstAccessMask & ~non_storage_access) != 0))
      return HK_G17P_STORAGE_BAR_DECOMPRESS;

   /* Under VK_KHR_unified_image_layouts (GENERAL -> GENERAL) with only
    * SHADER_SAMPLED_READ_BIT / SHADER_READ_BIT / COLOR_ATTACHMENT_* / etc.,
    * stay compressed with zero decompresses; any subsequent shader that
    * actually accesses a storage image flushes the dirty set lazily. */
   return HK_G17P_STORAGE_BAR_NONE;
}

void
hk_g17p_storage_cmd_note_skipped_undef(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       const VkImageSubresourceRange *range)
{
   if (!cmd || !image || !range || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return;
   if (!__atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE) ||
       !__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE))
      return;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
      return;

   struct hk_g17p_storage_dirty_entry entry;
   if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                        &entry))
      dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
}

static bool
memory_barrier_flushes_buf_alias(const VkMemoryBarrier2 *mb)
{
   const VkAccessFlags2 buf_alias_access =
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   return (mb->dstAccessMask & buf_alias_access) != 0;
}

bool
hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return false;

   bool has_buf_alias = false;
   util_dynarray_foreach(&cmd->g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_has_buf_alias(e)) {
         has_buf_alias = true;
         break;
      }
   }
   if (!has_buf_alias && cmd->g17p_storage.dormant_dirty.size != 0) {
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias) {
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
         const struct hk_image *img = cmd->state.deferred_clear[i].image;
         if (img && img->g17p_storage_decomp &&
             hk_g17p_storage_image_may_alias_buffer(img)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i]))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[i];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      util_dynarray_foreach(&cmd->g17p_storage.dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         const struct hk_image *img = cmd->state.deferred_clear[k].image;
         if (!img || !img->g17p_storage_decomp ||
             !hk_g17p_storage_image_may_alias_buffer(img))
            continue;
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(img, &va_lo, &va_hi);
         if (va_lo < va_hi && va_lo < b_hi && b_lo < va_hi)
            return true;
      }
   }

   return false;
}

void
hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, bar->image);
      if (!image)
         continue;

      /* Any image transitioning out of UNDEFINED or ZERO_INITIALIZED activates
       * this handle over its VA range (disjoint-lifetime memory reuse does not
       * require VK_IMAGE_CREATE_ALIAS_BIT); evict any OTHER overlapping
       * g17p_storage_decomp image so a later lazy decompress never writes
       * stale tiles into the newly activated image's memory. */
      const bool from_undef =
         bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_preinit =
         bar->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_zero =
         bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      if (from_undef || from_preinit || from_zero) {
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(image, &va_lo, &va_hi);
         if (va_lo < va_hi)
            hk_g17p_storage_cmd_evict_alias_va(cmd, va_lo, va_hi, image);
      }

      /* If an admitted image transitions out of UNDEFINED while dormant (no
       * STORAGE_BIT VkImageView yet), remember the skipped metadata reset so
       * a late STORAGE_BIT VkImageView initializes metadata to
       * tile_uncompressed before any direct storage shader write. */
      if (from_undef && image->g17p_storage_decomp &&
          image->planes[0].layout.compressed &&
          !__atomic_load_n(&image->g17p_storage_view_created,
                           __ATOMIC_ACQUIRE)) {
         const VkImageSubresourceRange *range = &bar->subresourceRange;
         struct hk_g17p_storage_dirty_entry entry;
         if (make_dirty_entry(
                image, range->baseMipLevel,
                vk_image_subresource_level_count(&image->vk, range),
                range->baseArrayLayer,
                vk_image_subresource_layer_count(&image->vk, range), &entry)) {
            entry.reset_only = true;
            entry.covered_by_intra_cb = false;
            const uint32_t gen =
               dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                     __ATOMIC_ACQUIRE)
                   : 0;
            if (cmd->g17p_storage.dormant_dirty.size == 0)
               cmd->g17p_storage.checked_view_gen = gen;
            dynarray_add_entry(&cmd->g17p_storage.dormant_dirty, &entry);
            cmd->g17p_storage.dormant_untracked = true;
            if (cmd->current_cs.cs)
               cmd->g17p_storage.dormant_open_cs = cmd->current_cs.cs;
         }
      }

      if (dev && image->g17p_storage_decomp) {
         const bool srv_layout =
            bar->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
            bar->newLayout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
         const bool unified_srv =
            bar->oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
            bar->newLayout == VK_IMAGE_LAYOUT_GENERAL &&
            (bar->dstAccessMask & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                   VK_ACCESS_2_SHADER_READ_BIT)) != 0 &&
            !(bar->dstAccessMask & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_SHADER_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_READ_BIT));
         if (srv_layout || unified_srv)
            p_atomic_inc(&dev->g17p_storage_decomp.stats.skipped_srv);
      }
   }
}

static bool
emit_layout_entry(struct hk_cmd_buffer *cmd, VkImageType image_type,
                  const struct ail_layout *layout, uint64_t base,
                  uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  bool reset_only, unsigned barrier, bool *emitted_out)
{
   if (emitted_out)
      *emitted_out = false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool any = false;

   for (uint32_t l = 0; l < mip_count; ++l) {
      const uint32_t level = base_mip + l;
      if (!ail_is_level_logically_compressed(layout, level))
         continue;
      if (!hk_agx3_decompress_layout_level(cmd, image_type, layout, base,
                                           level, base_layer, layer_count,
                                           reset_only, barrier) ||
          vk_command_buffer_has_error(&cmd->vk)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return false;
      }
      any = true;
   }

   if (any) {
      struct hk_cs *cs =
         (barrier & AGX_PREGFX) ? cmd->current_cs.pre_gfx
         : (barrier & AGX_POSTGFX) ? cmd->current_cs.post_gfx
                                   : cmd->current_cs.cs;
      if (cs && agx_chip_uses_attachment_hints(dev->dev.chip))
         hk_drm_attachment_set_add(&cs->compute_attachments, base,
                                   layout->size_B);
      if (reset_only)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.resets);
      else
         p_atomic_inc(&dev->g17p_storage_decomp.stats.decompresses);
   }

   if (emitted_out)
      *emitted_out = any;
   return true;
}

bool
hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                 struct hk_image *image,
                                 const VkImageSubresourceRange *range,
                                 bool reset_only, unsigned barrier)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   const uint64_t base = hk_image_base_address(image, 0);
   if (!base || !mip_count || !layer_count) {
      if (!base && mip_count && layer_count &&
          image_range_has_compressed_level(image, base_mip, mip_count) &&
          !vk_command_buffer_has_error(&cmd->vk))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return false;
   }

   bool emitted = false;
   if (!emit_layout_entry(cmd, image->vk.image_type, &image->planes[0].layout,
                          base, base_mip, mip_count, base_layer, layer_count,
                          reset_only, barrier, &emitted))
      return false;

   if (emitted && !reset_only) {
      struct hk_g17p_storage_dirty_entry dec;
      if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                           &dec)) {
         util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                    struct hk_g17p_storage_dirty_entry, dec);
      }
   }

   hk_g17p_storage_cmd_mark_clean(cmd, image, base_mip, mip_count,
                                  base_layer, layer_count);
   return emitted;
}

static bool
buf_alias_entry_matches_dep(const struct hk_g17p_storage_dirty_entry *e,
                            bool flush_all_buf_alias,
                            const VkDependencyInfo *info)
{
   if (!entry_has_buf_alias(e))
      return false;
   if (flush_all_buf_alias)
      return true;
   if (!info || e->va_lo >= e->va_hi)
      return false;
   for (uint32_t b = 0; b < info->bufferMemoryBarrierCount; ++b) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[b];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      if (e->va_lo < b_hi && b_lo < e->va_hi)
         return true;
   }
   return false;
}

void
hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *info)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_promote_dormant_if_needed(cmd);
   if (cmd->g17p_storage.dirty.size == 0 &&
       cmd->g17p_storage.dormant_dirty.size == 0)
      return;

   bool flush_all_buf_alias = false;
   for (uint32_t i = 0; info && i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i])) {
         flush_all_buf_alias = true;
         break;
      }
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   if (cmd->g17p_storage.dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = cmd->g17p_storage.dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
   }
   if (cmd->g17p_storage.dormant_dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items =
         cmd->g17p_storage.dormant_dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dormant_dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dormant_dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (cmd->g17p_storage.dormant_dirty.size == 0) {
         cmd->g17p_storage.dormant_untracked = false;
         cmd->g17p_storage.dormant_open_cs = NULL;
      }
   }

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, AGX_BARRIER_ALL,
                                       &entry_emitted)) {
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            hk_g17p_storage_cmd_mark_clean(cmd, e->image, e->base_mip,
                                           e->mip_count, e->base_layer,
                                           e->layer_count);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
}

static bool
cmd_has_g17p_storage_deferred_clear(const struct hk_cmd_buffer *cmd)
{
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_image *img = cmd->state.deferred_clear[i].image;
      if (img && img->g17p_storage_decomp)
         return true;
   }
   return false;
}

static void
cmd_record_dormant_intra_cb(struct hk_cmd_buffer *cmd, bool is_gfx)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (st->dormant_dirty.size == 0 || !st->dormant_untracked)
      return;

   struct hk_cs *after_cs = NULL;
   const bool list_valid = cmd->control_streams.next != NULL;

   if (!is_gfx) {
      /* If a dormant CDM write (e.g. fast clear or meta copy) is still open in
       * current_cs.cs, close it so this storage shader starts in a strictly
       * later control stream. Normal render-pass writes are VDM streams and do
       * not trigger this split. */
      if (cmd->current_cs.cs && cmd->current_cs.cs == st->dormant_open_cs) {
         hk_cmd_buffer_end_compute(cmd);
         st->dormant_open_cs = NULL;
      }
      if (cmd->current_cs.cs && list_valid) {
         if (cmd->current_cs.cs->node.prev != &cmd->control_streams)
            after_cs = list_entry(cmd->current_cs.cs->node.prev, struct hk_cs,
                                  node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   } else {
      struct hk_cs *target =
         cmd->current_cs.pre_gfx ? cmd->current_cs.pre_gfx : cmd->current_cs.gfx;
      if (target && list_valid) {
         if (target->node.prev != &cmd->control_streams)
            after_cs = list_entry(target->node.prev, struct hk_cs, node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   }

   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->covered_by_intra_cb)
         continue;

      bool dup = false;
      util_dynarray_foreach(&st->dormant_intra_cb,
                            struct hk_g17p_storage_intra_cb_entry, prev) {
         if (prev->after_cs == after_cs && entry_covers(&prev->entry, e) &&
             (!prev->entry.reset_only || e->reset_only)) {
            dup = true;
            break;
         }
      }
      if (!dup) {
         if (after_cs)
            after_cs->g17p_storage_no_merge = true;
         util_dynarray_append_typed(&st->dormant_intra_cb,
                                    struct hk_g17p_storage_intra_cb_entry,
                                    ((struct hk_g17p_storage_intra_cb_entry){
                                       .entry = *e,
                                       .after_cs = after_cs,
                                    }));
      }
      e->covered_by_intra_cb = true;
   }
   st->dormant_untracked = false;
}

void
hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd->g17p_storage.uses_storage_shader = true;
   cmd_promote_dormant_if_needed(cmd);

   if (cmd->g17p_storage.dirty.size == 0 &&
       !cmd_has_g17p_storage_deferred_clear(cmd)) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   if (cmd->state.deferred_clear_count) {
      hk_flush_deferred_clears(cmd);
      cmd_promote_dormant_if_needed(cmd);
   }

   if (cmd->g17p_storage.dirty.size == 0) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   struct util_dynarray to_flush = cmd->g17p_storage.dirty;
   cmd->g17p_storage.dirty = UTIL_DYNARRAY_INIT;

   hk_cmd_buffer_end_compute(cmd);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, AGX_BARRIER_ALL,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);

   if (emitted && cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
      cmd->pass_merge.valid = false;
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_why = "storage decompress";
      cmd->g17p_cs_fast.valid = false;
   }

   cmd_record_dormant_intra_cb(cmd, false);
}

void
hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd->g17p_storage.uses_storage_shader = true;
   cmd_promote_dormant_if_needed(cmd);

   if (cmd->g17p_storage.dirty.size == 0) {
      cmd_record_dormant_intra_cb(cmd, true);
      return;
   }

   struct util_dynarray to_flush = cmd->g17p_storage.dirty;
   cmd->g17p_storage.dirty = UTIL_DYNARRAY_INIT;

   cmd->state.g17p_storage_decomp_recording = true;
   if (cmd->current_cs.pre_gfx)
      hk_sync_pre_gfx_wait_all(cmd, cmd->current_cs.pre_gfx);

   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only,
                                       AGX_BARRIER_ALL | AGX_PREGFX,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
   cmd->state.g17p_storage_decomp_recording = false;

   if (emitted && cmd->current_cs.pre_gfx) {
      struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, pre_gfx, alias_scope)) {
         hk_ensure_cs_has_space(cmd, pre_gfx, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, pre_gfx, alias_scope);
      }
      /* Ensure later passes that read this image without an app barrier from
       * pre_gfx (e.g. concurrent read-only imageLoad vs sampled pass) wait
       * until in-place decompression completes. */
      hk_sync_after_stream(cmd, pre_gfx, HK_SYNC_ALL);
   }

   cmd_record_dormant_intra_cb(cmd, true);
}

static bool
entry_producer_retired(struct hk_device *dev,
                       const struct hk_g17p_storage_dirty_entry *e)
{
   if (!e->producer_queue || e->producer_point == 0)
      return true;
   if (e->producer_point == UINT64_MAX)
      return false;
   if (p_atomic_read(&e->producer_queue->drm.signalled_value) >=
       e->producer_point)
      return true;
   if (dev && dev->dev.fd > 0 && e->producer_queue->drm.syncobj) {
      uint64_t queried = 0;
      if (!drmSyncobjQuery2(dev->dev.fd, &e->producer_queue->drm.syncobj,
                            &queried, 1, 0) &&
          queried >= e->producer_point) {
         hk_queue_note_signalled(e->producer_queue, queried);
         return true;
      }
   }
   return false;
}

static void
queue_clock_merge(struct util_dynarray *clocks,
                  const struct hk_g17p_storage_queue_clock *src)
{
   if (!src->queue)
      return;
   util_dynarray_foreach(clocks, struct hk_g17p_storage_queue_clock, dst) {
      if (dst->queue == src->queue && dst->queue_id == src->queue_id) {
         if (src->point != 0 && src->point != UINT64_MAX &&
             src->point > dst->point)
            dst->point = src->point;
         if (src->submit_id > dst->submit_id)
            dst->submit_id = src->submit_id;
         return;
      }
   }
   struct hk_g17p_storage_queue_clock copy = *src;
   if (copy.point == UINT64_MAX)
      copy.point = 0;
   util_dynarray_append_typed(clocks, struct hk_g17p_storage_queue_clock, copy);
}

static void
dev_prune_sync_signals(struct hk_g17p_storage_dev_state *dev_st)
{
   if (!dev_st || dev_st->sync_signals.size == 0)
      return;

   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0) {
      dev_clear_sync_signals(dev_st);
      return;
   }

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t count = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
      const size_t ccount = util_dynarray_num_elements(
         &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
      size_t cout = 0;
      for (size_t k = 0; k < ccount; ++k) {
         const struct hk_g17p_storage_queue_clock c = clks[k];
         if (c.point != 0 && c.point != UINT64_MAX && c.queue &&
             p_atomic_read(&c.queue->drm.signalled_value) >= c.point)
            continue;
         clks[cout++] = c;
      }
      sigs[i].clocks.size = cout * sizeof(struct hk_g17p_storage_queue_clock);
      if (cout == 0) {
         util_dynarray_fini(&sigs[i].clocks);
         continue;
      }
      sigs[out++] = sigs[i];
   }
   dev_st->sync_signals.size =
      out * sizeof(struct hk_g17p_storage_sync_signal);
}

void
hk_g17p_storage_dev_observe_waits(struct hk_g17p_storage_dev_state *dev_st,
                                  struct hk_queue *queue,
                                  const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->wait_count ||
       dev_st->sync_signals.size == 0)
      return;

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t scount = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);

   for (uint32_t i = 0; i < submit->wait_count; ++i) {
      const struct vk_sync *wsync = submit->waits[i].sync;
      if (!wsync)
         continue;
      const bool is_timeline =
         wsync->type && (vk_sync_get_flags(wsync) & VK_SYNC_IS_TIMELINE);
      const uint64_t wval = is_timeline ? submit->waits[i].wait_value : 0;

      for (size_t s = 0; s < scount; ++s) {
         if (sigs[s].sync != wsync || sigs[s].is_timeline != is_timeline)
            continue;
         if (is_timeline) {
            if (sigs[s].signal_value == 0 || wval < sigs[s].signal_value)
               continue;
         } else {
            if (sigs[s].signal_value != 0)
               continue;
         }
         util_dynarray_foreach(&sigs[s].clocks,
                               struct hk_g17p_storage_queue_clock, clk) {
            if (clk->queue == queue &&
                clk->queue_id == queue->g17p_storage.queue_id)
               continue;
            queue_clock_merge(&queue->g17p_storage.observed, clk);
         }
      }
   }
}

void
hk_g17p_storage_dev_note_signals(struct hk_g17p_storage_dev_state *dev_st,
                                 struct hk_queue *queue, uint64_t submit_id,
                                 const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->signal_count)
      return;

   if (util_dynarray_num_elements(&dev_st->sync_signals,
                                  struct hk_g17p_storage_sync_signal) >= 32)
      dev_prune_sync_signals(dev_st);

   const struct hk_g17p_storage_queue_clock self_clk = {
      .queue = queue,
      .queue_id = queue->g17p_storage.queue_id,
      .point = UINT64_MAX,
      .submit_id = submit_id,
   };

   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      const bool is_timeline =
         sync->type && (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE);
      const uint64_t val = is_timeline ? submit->signals[i].signal_value : 0;

      struct hk_g17p_storage_sync_signal *dst = NULL;
      util_dynarray_foreach(&dev_st->sync_signals,
                            struct hk_g17p_storage_sync_signal, existing) {
         if (existing->sync == sync && existing->is_timeline == is_timeline &&
             (!is_timeline || existing->signal_value == val)) {
            dst = existing;
            dst->owner_queue = queue;
            dst->owner_submit_id = submit_id;
            util_dynarray_clear(&dst->clocks);
            break;
         }
      }
      if (!dst) {
         util_dynarray_append_typed(
            &dev_st->sync_signals, struct hk_g17p_storage_sync_signal,
            ((struct hk_g17p_storage_sync_signal){
               .sync = sync,
               .owner_queue = queue,
               .owner_submit_id = submit_id,
               .signal_value = val,
               .is_timeline = is_timeline,
               .clocks = UTIL_DYNARRAY_INIT,
            }));
         dst = util_dynarray_top_ptr(&dev_st->sync_signals,
                                     struct hk_g17p_storage_sync_signal);
      }

      util_dynarray_append_typed(&dst->clocks,
                                 struct hk_g17p_storage_queue_clock, self_clk);
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, obs) {
         if (obs->queue == queue &&
             obs->queue_id == queue->g17p_storage.queue_id)
            continue;
         util_dynarray_append_typed(&dst->clocks,
                                    struct hk_g17p_storage_queue_clock, *obs);
      }
   }
}

static bool
queue_observed_covers_producer(const struct hk_queue *queue,
                               const struct hk_g17p_storage_dirty_entry *e)
{
   if (!queue || !e->producer_queue)
      return false;
   if (e->producer_point == 0)
      return true;

   const uint64_t pq_id = e->producer_queue->g17p_storage.queue_id;
   util_dynarray_foreach(&queue->g17p_storage.observed,
                         struct hk_g17p_storage_queue_clock, obs) {
      if (obs->queue != e->producer_queue || obs->queue_id != pq_id)
         continue;
      if (e->producer_point != UINT64_MAX && obs->point >= e->producer_point)
         return true;
      if (e->producer_submit_id != 0 && obs->submit_id >= e->producer_submit_id)
         return true;
   }
   return false;
}

static void
dynarray_subtract_superseded(struct hk_device *dev, struct util_dynarray *arr,
                             const struct hk_queue *queue,
                             const struct hk_g17p_storage_dirty_entry *range,
                             bool include_same_queue)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (e.image != range->image || !entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      const bool same_queue = e.producer_queue == queue;
      const bool superseded =
         same_queue
            ? include_same_queue
            : (entry_producer_retired(dev, &e) ||
               queue_observed_covers_producer(queue, &e));
      if (!superseded) {
         items[out++] = e;
         continue;
      }
      if (entry_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dev_supersede_overlapping(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          const struct hk_queue *queue,
                          const struct hk_g17p_storage_dirty_entry *tagged,
                          bool target_is_dirty)
{
   dynarray_subtract_superseded(dev, &dev_st->dirty, queue, tagged,
                                !target_is_dirty);
   dynarray_subtract_superseded(dev, &dev_st->dormant, queue, tagged,
                                target_is_dirty);
   if (!target_is_dirty && tagged->image &&
       !dev_dirty_contains_image(dev_st, tagged->image))
      p_atomic_set(&tagged->image->g17p_storage_dev_dirty, 0);
}

static bool
entry_has_live_foreign_overlap_slice(
   struct hk_device *dev, const struct hk_g17p_storage_dirty_entry *items,
   size_t start, size_t end, const struct hk_queue *queue,
   const struct hk_g17p_storage_dirty_entry *e)
{
   for (size_t j = start; j < end; ++j) {
      const struct hk_g17p_storage_dirty_entry *other = &items[j];
      if (other->image != e->image || other->producer_queue == queue ||
          !entry_overlaps(other, e))
         continue;
      if (!entry_producer_retired(dev, other) &&
          !queue_observed_covers_producer(queue, other))
         return true;
   }
   return false;
}

static bool
entry_blocked_by_foreign(struct hk_device *dev,
                         const struct hk_g17p_storage_dirty_entry *cur_items,
                         size_t cur_out, size_t cur_idx, size_t cur_count,
                         const struct util_dynarray *other_arr,
                         const struct hk_queue *queue,
                         const struct hk_g17p_storage_dirty_entry *e)
{
   if (entry_has_live_foreign_overlap_slice(dev, cur_items, 0, cur_out, queue,
                                            e) ||
       entry_has_live_foreign_overlap_slice(dev, cur_items, cur_idx + 1,
                                            cur_count, queue, e))
      return true;
   if (other_arr && other_arr->size != 0) {
      const struct hk_g17p_storage_dirty_entry *other_items = other_arr->data;
      const size_t other_count = util_dynarray_num_elements(
         other_arr, struct hk_g17p_storage_dirty_entry);
      if (entry_has_live_foreign_overlap_slice(dev, other_items, 0, other_count,
                                               queue, e))
         return true;
   }
   return false;
}

static bool
prep_covers_entry(const struct util_dynarray *prep,
                  const struct hk_g17p_storage_dirty_entry *target)
{
   if (!prep || prep->size == 0)
      return false;
   util_dynarray_foreach(prep, struct hk_g17p_storage_dirty_entry, p) {
      if (entry_covers(p, target))
         return true;
   }
   return false;
}

static bool
entry_overlaps_any(const struct hk_g17p_storage_dirty_entry *e,
                   const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_overlaps(e, r))
         return true;
   }
   return false;
}

static bool
intra_cb_covers_entry(const struct hk_g17p_storage_dirty_entry *d,
                      const struct util_dynarray *prep_out,
                      size_t prep_intra_start,
                      const struct util_dynarray *intra_cb_out)
{
   if (prep_out) {
      const struct hk_g17p_storage_dirty_entry *items = prep_out->data;
      const size_t count = util_dynarray_num_elements(
         prep_out, struct hk_g17p_storage_dirty_entry);
      for (size_t i = prep_intra_start; i < count; ++i) {
         if (entry_covers(&items[i], d) &&
             (!items[i].reset_only || d->reset_only))
            return true;
      }
   }
   if (intra_cb_out) {
      util_dynarray_foreach(intra_cb_out,
                            struct hk_g17p_storage_intra_cb_entry, ic) {
         if (entry_covers(&ic->entry, d) &&
             (!ic->entry.reset_only || d->reset_only))
            return true;
      }
   }
   return false;
}

void
hk_g17p_storage_dev_apply_cmd_state_full(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   struct hk_queue *queue, uint64_t submit_id,
   const struct vk_queue_submit *submit,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out, struct util_dynarray *intra_cb_out)
{
   /* 0. Absorb this submit's semaphore waits into `queue`'s observed vector
    * clock so earlier cross-queue waits and transitive chains (Q0->Q1->Q2)
    * remain visible across subsequent submits on `queue`. */
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);

   /* 1. Apply VA evictions occurring before this CB's first storage shader or
    * uncompressed write so invalidated aliases are not decompressed by prep. */
   util_dynarray_foreach(&cmd_st->evict_vas_before_storage,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, vr->va_lo, vr->va_hi, vr->keep_image);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   /* 2. Apply explicit cleans/resets occurring before the first storage shader
    * or uncompressed write (e.g. ImageMemoryBarrier2 UNDEFINED or
    * COLOR_ATTACHMENT->GENERAL at the start of this CB). */
   util_dynarray_foreach(&cmd_st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, cl) {
      dynarray_remove_range(&dev_st->dirty, cl, false);
      dynarray_remove_range(&dev_st->dormant, cl, false);
      if (cl->image) {
         image_set_uncomp_mips(cl->image, cl->base_mip, cl->mip_count,
                               cl->base_layer, cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
   }

   /* 3. Flush eligible device-dirty entries before this CB executes:
    * - If this CB runs a storage shader, flush all eligible dirty entries.
    * - If this CB writes buffer memory, flush eligible buffer-aliased dirty
    *   AND dormant entries so a stale dormant render can never later be
    *   promoted and decompressed over live buffer writes.
    * - If this CB writes uncompressed to a demoted image (without having
    *   cleaned it earlier in the same CB), flush any overlapping dirty or
    *   dormant compressed entries, and emit a reset_only prep if metadata is
    *   not proven tile_uncompressed at submit time.
    *
    * Cross-queue safety:
    * - Same-queue entries are ordered in submission order on `queue`.
    * - Foreign-queue entries are head-prepped ONLY when either:
    *   (a) the producing queue already retired `producer_point`, OR
    *   (b) `queue`'s observed vector clock (from direct waits, earlier submits
    *       on `queue`, or transitive chains) covers `producer_point`.
    * Unrelated wait semaphores never authorize touching another queue's
    * in-flight compressed render. */
   const bool has_uncomp_writes = cmd_st->uncomp_writes.size != 0;
   if (dev_st->dirty.size != 0 &&
       (cmd_st->uses_storage_shader || cmd_st->writes_buffer_mem ||
        has_uncomp_writes)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool same_queue = e.producer_queue == queue;
         const bool can_prep_foreign =
            !same_queue && (entry_producer_retired(dev, &e) ||
                            queue_observed_covers_producer(queue, &e));
         const bool need_for_uncomp =
            has_uncomp_writes &&
            entry_overlaps_any(&e, &cmd_st->uncomp_writes);
         const bool want_flush =
            (same_queue || can_prep_foreign) &&
            (cmd_st->uses_storage_shader ||
             (cmd_st->writes_buffer_mem && entry_has_buf_alias(&e)) ||
             need_for_uncomp);
         const bool flush_entry =
            want_flush &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (flush_entry) {
            if (prep_out)
               dynarray_add_entry(prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (prep_out) {
         util_dynarray_foreach(prep_out, struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
   }

   if (dev_st->dormant.size != 0 &&
       (has_uncomp_writes || cmd_st->writes_buffer_mem)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool same_queue = e.producer_queue == queue;
         const bool can_prep_foreign =
            !same_queue && (entry_producer_retired(dev, &e) ||
                            queue_observed_covers_producer(queue, &e));
         const bool need_for_buf =
            cmd_st->writes_buffer_mem && entry_has_buf_alias(&e);
         const bool need_for_uncomp =
            has_uncomp_writes &&
            entry_overlaps_any(&e, &cmd_st->uncomp_writes);
         if ((same_queue || can_prep_foreign) &&
             (need_for_buf || need_for_uncomp) &&
             !entry_blocked_by_foreign(dev, items, out, i, count, &dev_st->dirty,
                                       queue, &e)) {
            if (prep_out)
               dynarray_add_entry(prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (prep_out) {
         util_dynarray_foreach(prep_out, struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && !dev_dormant_contains_image(dev_st, e->image))
               __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                __ATOMIC_RELEASE);
         }
      }
   }

   /* 3a. Submit-time verification for uncompressed writes / skipped UNDEFINED
    * resets on demoted images: if any mip is not proven tile_uncompressed at
    * submit time (e.g. invalidated by an alias bind or aborted prior CB) and
    * wasn't already covered by a full decompress in prep_out, emit a
    * reset_only prep before this CB executes. */
   if (has_uncomp_writes) {
      util_dynarray_foreach(&cmd_st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (!uw->image ||
             image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                          uw->mip_count) ||
             prep_covers_entry(prep_out, uw))
            continue;
         struct hk_g17p_storage_dirty_entry reset_e = *uw;
         reset_e.producer_queue = NULL;
         reset_e.producer_point = 0;
         reset_e.producer_submit_id = 0;
         reset_e.reset_only = true;
         reset_e.covered_by_intra_cb = false;
         if (prep_out)
            dynarray_add_entry(prep_out, &reset_e);
         image_set_uncomp_mips(uw->image, uw->base_mip, uw->mip_count,
                               uw->base_layer, uw->layer_count);
      }
   }

   /* 3b. Update-after-bind / VK_EXT_descriptor_buffer intra-CB dormant check:
    * if this CB rendered (or UNDEFINED-reset) an image while dormant and later
    * in the same CB executed a storage shader, and an application STORAGE_BIT
    * VkImageView was created between recording and vkQueueSubmit, emit an
    * intra-CB decompress strictly before the storage shader stream (or pre-CB
    * when after_cs == NULL). Zero overhead while storage_view_created == 0. */
   const size_t prep_intra_start =
      prep_out ? util_dynarray_num_elements(prep_out,
                                            struct hk_g17p_storage_dirty_entry)
               : 0;
   util_dynarray_foreach(&cmd_st->dormant_intra_cb,
                         struct hk_g17p_storage_intra_cb_entry, ic) {
      if (!ic->entry.image)
         continue;
      if (__atomic_load_n(&ic->entry.image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) == 0)
         continue;
      const bool demoted =
         __atomic_load_n(&ic->entry.image->g17p_storage_demoted,
                         __ATOMIC_ACQUIRE) != 0;
      if (demoted && ic->entry.reset_only &&
          image_range_meta_uncomp_safe(ic->entry.image, ic->entry.base_mip,
                                       ic->entry.mip_count))
         continue;
      if (ic->after_cs == NULL) {
         if (prep_out)
            dynarray_add_entry(prep_out, &ic->entry);
         image_set_uncomp_mips(ic->entry.image, ic->entry.base_mip,
                               ic->entry.mip_count, ic->entry.base_layer,
                               ic->entry.layer_count);
      } else if (intra_cb_out) {
         util_dynarray_append_typed(intra_cb_out,
                                    struct hk_g17p_storage_intra_cb_entry, *ic);
         image_set_uncomp_mips(ic->entry.image, ic->entry.base_mip,
                               ic->entry.mip_count, ic->entry.base_layer,
                               ic->entry.layer_count);
      }
   }

   /* 4. Apply post-storage VA evictions, cleans, and in-CB decompress counts
    * (deferred from record time so aborted/unsubmitted CBs never mutate image
    * uncomp_mips or demotion state). */
   util_dynarray_foreach(&cmd_st->evict_vas_after,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, vr->va_lo, vr->va_hi, vr->keep_image);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   util_dynarray_foreach(&cmd_st->clean_after,
                         struct hk_g17p_storage_dirty_entry, cl) {
      dynarray_remove_range(&dev_st->dirty, cl, false);
      dynarray_remove_range(&dev_st->dormant, cl, false);
      if (cl->image) {
         image_set_uncomp_mips(cl->image, cl->base_mip, cl->mip_count,
                               cl->base_layer, cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
   }

   util_dynarray_foreach(&cmd_st->decompresses,
                         struct hk_g17p_storage_dirty_entry, dec) {
      if (dec->image) {
         note_decompress_with_state(dev_st, dec->image, dec->base_mip,
                                    dec->mip_count, dec->base_layer,
                                    dec->layer_count);
      }
   }

   /* 5. Merge active entries left dirty at the end of this CB into device
    * state, tagged with the producing queue and submit token. Clear
    * uncomp_mips here as well so re-submitting a pre-demotion or
    * SIMULTANEOUS_USE CB accurately reflects compressed metadata. */
   const uint64_t pending_point = queue ? UINT64_MAX : 0;
   util_dynarray_foreach(&cmd_st->dirty, struct hk_g17p_storage_dirty_entry, d) {
      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;
      dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
      dynarray_add_entry(&dev_st->dirty, &tagged);
      if (d->image) {
         image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count);
         p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
      }
   }

   /* 6. Process dormant compressed writes recorded before a STORAGE_BIT view
    * existed using a SEQ_CST Dekker store-load pair with
    * hk_g17p_storage_note_storage_view():
    *   A1: store ever_compressed = 1 (SEQ_CST)
    *   A2: load storage_view_created (SEQ_CST)
    * If a STORAGE_BIT view now exists, promote directly into dev_st->dirty
    * (unless already decompressed in-place by Step 3b and not re-dirtied);
    * otherwise keep in dev_st->dormant with zero decompress/drain overhead. */
   util_dynarray_foreach(&cmd_st->dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, d) {
      if (!d->image)
         continue;
      if (d->covered_by_intra_cb &&
          __atomic_load_n(&d->image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) != 0 &&
          intra_cb_covers_entry(d, prep_out, prep_intra_start, intra_cb_out))
         continue;

      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;

      __atomic_store_n(&d->image->g17p_storage_ever_compressed, 1u,
                       __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&d->image->g17p_storage_view_created,
                          __ATOMIC_SEQ_CST) != 0) {
         const bool demoted =
            __atomic_load_n(&d->image->g17p_storage_demoted,
                            __ATOMIC_ACQUIRE) != 0;
         const bool skip_reset =
            demoted && tagged.reset_only &&
            image_range_meta_uncomp_safe(d->image, d->base_mip, d->mip_count);
         if (!skip_reset) {
            image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count);
            dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
            dynarray_add_entry(&dev_st->dirty, &tagged);
            p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
         }
      } else {
         image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count);
         dev_supersede_overlapping(dev, dev_st, queue, &tagged, false);
         dynarray_add_entry(&dev_st->dormant, &tagged);
      }
   }

   dev_sync_dirty_count(dev_st);
   dev_sync_dormant_count(dev_st);
}

void
hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_full(NULL, dev_st, queue, 0, NULL,
                                            cmd_st, prep_out, NULL);
}

static void
dev_drain_queue_dirty_dev(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          struct hk_queue *queue, bool buf_alias_only,
                          struct util_dynarray *post_prep_out)
{
   if (dev_st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool match =
            e.producer_queue == queue &&
            (!buf_alias_only || entry_has_buf_alias(&e)) &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (match) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (post_prep_out) {
         util_dynarray_foreach(post_prep_out, struct hk_g17p_storage_dirty_entry,
                               e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
      dev_sync_dirty_count(dev_st);
   }

   /* Always drain buffer-aliased dormant entries produced by `queue` so stale
    * dormant renders can never outlive the submit and later decompress over
    * live aliased buffer writes (non-buffer-aliased dormant entries stay
    * zero-overhead). */
   if (dev_st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      bool drained_dormant = false;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         if (e.producer_queue == queue && entry_has_buf_alias(&e) &&
             !entry_blocked_by_foreign(dev, items, out, i, count,
                                       &dev_st->dirty, queue, &e)) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
            drained_dormant = true;
         } else {
            items[out++] = e;
         }
      }
      if (drained_dormant) {
         dev_st->dormant.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
         if (post_prep_out) {
            util_dynarray_foreach(post_prep_out,
                                  struct hk_g17p_storage_dirty_entry, e) {
               if (e->image && !dev_dormant_contains_image(dev_st, e->image)) {
                  __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                   __ATOMIC_RELEASE);
               }
            }
         }
         dev_sync_dormant_count(dev_st);
      }
   }
}

void
hk_g17p_storage_dev_drain_queue_dirty_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   bool buf_alias_only, struct util_dynarray *post_prep_out)
{
   dev_drain_queue_dirty_dev(NULL, dev_st, queue, buf_alias_only, post_prep_out);
}

void
hk_g17p_storage_dev_drain_queue_dirty(struct hk_g17p_storage_dev_state *dev_st,
                                      struct hk_queue *queue,
                                      struct util_dynarray *post_prep_out)
{
   hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, queue, false,
                                            post_prep_out);
}

void
hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   const struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, NULL, cmd_st, prep_out);
}

void
hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                           bool kick)
{
   memset(&queue->g17p_storage, 0, sizeof(queue->g17p_storage));
   queue->g17p_storage.pool = VK_NULL_HANDLE;
   queue->g17p_storage.slots = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.observed = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.is_kick = kick;
   if (dev && dev->g17p_storage_decomp.initialized) {
      queue->g17p_storage.queue_id = __atomic_add_fetch(
         &dev->g17p_storage_decomp.next_queue_id, 1u, __ATOMIC_RELAXED);
      if (!kick) {
         queue->g17p_storage.counted = true;
         p_atomic_inc(&dev->g17p_storage_decomp.created_queue_count);
      }
   }
}

void
hk_g17p_storage_queue_mark_internal(struct hk_device *dev,
                                    struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized && queue &&
       queue->g17p_storage.counted) {
      queue->g17p_storage.counted = false;
      p_atomic_dec(&dev->g17p_storage_decomp.created_queue_count);
   }
}

void
hk_g17p_storage_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized) {
      struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
      if (queue->g17p_storage.counted) {
         queue->g17p_storage.counted = false;
         p_atomic_dec(&st->created_queue_count);
      }
      /* vk_queue_finish() already drained all work on this queue: detach
       * producer_queue pointers and drop clocks for this queue from
       * sync_signals so remaining queues see it as retired. */
      simple_mtx_lock(&st->lock);
      if (st->sync_signals.size != 0) {
         struct hk_g17p_storage_sync_signal *sigs = st->sync_signals.data;
         const size_t scount = util_dynarray_num_elements(
            &st->sync_signals, struct hk_g17p_storage_sync_signal);
         size_t sout = 0;
         for (size_t i = 0; i < scount; ++i) {
            if (sigs[i].owner_queue == queue)
               sigs[i].owner_queue = NULL;
            struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
            const size_t ccount = util_dynarray_num_elements(
               &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
            size_t cout = 0;
            for (size_t k = 0; k < ccount; ++k) {
               if (clks[k].queue != queue)
                  clks[cout++] = clks[k];
            }
            sigs[i].clocks.size =
               cout * sizeof(struct hk_g17p_storage_queue_clock);
            if (cout == 0) {
               util_dynarray_fini(&sigs[i].clocks);
               continue;
            }
            sigs[sout++] = sigs[i];
         }
         st->sync_signals.size =
            sout * sizeof(struct hk_g17p_storage_sync_signal);
      }
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry,
                            e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      simple_mtx_unlock(&st->lock);
   }
   if (queue->g17p_storage.pool != VK_NULL_HANDLE) {
      dev->vk.dispatch_table.DestroyCommandPool(
         hk_device_to_handle(dev), queue->g17p_storage.pool, NULL);
      queue->g17p_storage.pool = VK_NULL_HANDLE;
   }
   util_dynarray_fini(&queue->g17p_storage.slots);
   util_dynarray_fini(&queue->g17p_storage.observed);
}

struct hk_g17p_storage_prep_item {
   VkImageType image_type;
   struct ail_layout layout;
   uint64_t base_addr;
   struct agx_bo *bo;
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
   bool reset_only;
};

struct hk_g17p_storage_splice {
   uint32_t before_cb_idx;
   uint32_t first_item;
   uint32_t item_count;
};

struct hk_g17p_storage_intra_splice {
   uint32_t cb_idx;
   struct hk_cs *after_cs;
   uint32_t first_item;
   uint32_t item_count;
};

static VkResult
acquire_prep_slot(struct hk_device *dev, struct hk_queue *queue,
                  uint32_t *slot_idx_out, VkCommandBuffer *vk_cb_out)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkDevice vk_dev = hk_device_to_handle(dev);

   if (queue->g17p_storage.pool == VK_NULL_HANDLE) {
      const VkCommandPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                  VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = queue->vk.queue_family_index,
      };
      VkResult res = disp->CreateCommandPool(vk_dev, &pool_info, NULL,
                                             &queue->g17p_storage.pool);
      if (res != VK_SUCCESS)
         return res;
   }

   uint64_t done = p_atomic_read(&queue->drm.signalled_value);
   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);

   for (size_t pass = 0; pass < 2; ++pass) {
      for (size_t i = 0; i < n_slots; ++i) {
         if (slots[i].done_point <= done) {
            slots[i].done_point = UINT64_MAX;
            VkResult res = disp->ResetCommandBuffer(slots[i].vk_cb, 0);
            if (res != VK_SUCCESS) {
               slots[i].done_point = 0;
               return res;
            }
            *slot_idx_out = (uint32_t)i;
            *vk_cb_out = slots[i].vk_cb;
            return VK_SUCCESS;
         }
      }
      if (pass == 0 && queue->drm.syncobj) {
         uint64_t queried = 0;
         if (!drmSyncobjQuery2(dev->dev.fd, &queue->drm.syncobj, &queried, 1,
                               0) &&
             queried > done) {
            hk_queue_note_signalled(queue, queried);
            done = queried;
            continue;
         }
      }
      break;
   }

   const VkCommandBufferAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = queue->g17p_storage.pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer vk_cb = VK_NULL_HANDLE;
   VkResult res = disp->AllocateCommandBuffers(vk_dev, &alloc_info, &vk_cb);
   if (res != VK_SUCCESS)
      return res;

   const uint32_t idx = (uint32_t)util_dynarray_num_elements(
      &queue->g17p_storage.slots, struct hk_g17p_storage_prep_slot);
   util_dynarray_append_typed(&queue->g17p_storage.slots,
                        struct hk_g17p_storage_prep_slot,
                        ((struct hk_g17p_storage_prep_slot){
                           .vk_cb = vk_cb,
                           .done_point = UINT64_MAX,
                        }));
   *slot_idx_out = idx;
   *vk_cb_out = vk_cb;
   return VK_SUCCESS;
}

static VkResult
record_prep_cb(struct hk_device *dev, VkCommandBuffer vk_cb,
               const struct hk_g17p_storage_prep_item *items, uint32_t count)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VkResult res = disp->BeginCommandBuffer(vk_cb, &begin_info);
   if (res != VK_SUCCESS)
      return res;

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cb);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   /* Always execute full decompresses (!reset_only) before metadata-only
    * resets (reset_only) so a broader reset can never overwrite live
    * compressed metadata before a narrower decompress decodes it. */
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_prep_item *it = &items[i];
         if (it->reset_only != want_reset_only)
            continue;
         if (it->bo)
            hk_cmd_buffer_retain_bo(cmd, it->bo);
         if (!it->base_addr ||
             !emit_layout_entry(cmd, it->image_type, &it->layout, it->base_addr,
                                it->base_mip, it->mip_count, it->base_layer,
                                it->layer_count, it->reset_only,
                                AGX_BARRIER_ALL, NULL)) {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            VkResult end_res = disp->EndCommandBuffer(vk_cb);
            return end_res != VK_SUCCESS ? end_res : VK_ERROR_UNKNOWN;
         }
      }
   }

   if (cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
   }
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_ALL);

   return disp->EndCommandBuffer(vk_cb);
}

static bool
cmd_has_g17p_storage_state(const struct hk_g17p_storage_cmd_state *st,
                           bool has_dev_entries)
{
   if (st->dirty.size != 0 || st->dormant_dirty.size != 0 ||
       st->dormant_intra_cb.size != 0 || st->decompresses.size != 0 ||
       st->clean_before_storage.size != 0 || st->clean_after.size != 0 ||
       st->evict_vas_before_storage.size != 0 ||
       st->evict_vas_after.size != 0 || st->uses_storage_shader ||
       st->writes_buffer_mem)
      return true;
   if (st->uncomp_writes.size != 0) {
      if (has_dev_entries)
         return true;
      util_dynarray_foreach(&st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (uw->image &&
             !image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                           uw->mip_count))
            return true;
      }
   }
   return false;
}

bool
hk_g17p_storage_submit_has_external_signal(const struct vk_queue_submit *submit)
{
   if (!submit)
      return false;
   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      if (!sync->type || !vk_sync_type_is_drm_syncobj(sync->type))
         return true;
      const enum vk_sync_flags flags = vk_sync_get_flags(sync);
      if (flags & (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED))
         return true;
   }
   return false;
}

static uint32_t
append_prep_items(struct hk_device *dev,
                  struct hk_g17p_storage_dev_state *dev_st,
                  struct hk_queue *queue,
                  struct hk_g17p_storage_submit_ctx *ctx,
                  struct util_dynarray *all_items,
                  const struct util_dynarray *entries, bool restore_on_fail,
                  uint32_t *first_item_out)
{
   const uint32_t first_item = (uint32_t)util_dynarray_num_elements(
      all_items, struct hk_g17p_storage_prep_item);
   uint32_t added = 0;

   util_dynarray_foreach(entries, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->image)
         continue;
      const uint64_t base = hk_image_base_address(e->image, 0);
      if (!base)
         continue;
      struct hk_device_memory *mem = e->image->planes[0].mem;
      struct agx_bo *bo = mem ? mem->bo : NULL;
      if (bo)
         agx_bo_reference(bo);

      /* g17p_storage_uncomp_mips was already updated in chronological order by
       * dev_apply_cmd_state_full() (Steps 3/3a/3b) or
       * dev_drain_queue_dirty_dev() before any trailing compressed writes in
       * Steps 5/6 cleared it; do not clobber it here, and defer adaptive
       * demotion counting until submit succeeds in submit_retire(). */

      util_dynarray_append_typed(all_items, struct hk_g17p_storage_prep_item,
                                 ((struct hk_g17p_storage_prep_item){
                                    .image_type = e->image->vk.image_type,
                                    .layout = e->image->planes[0].layout,
                                    .base_addr = base,
                                    .bo = bo,
                                    .base_mip = e->base_mip,
                                    .mip_count = e->mip_count,
                                    .base_layer = e->base_layer,
                                    .layer_count = e->layer_count,
                                    .reset_only = e->reset_only,
                                 }));
      const struct hk_g17p_storage_inflight inf = {
         .id = ++dev_st->next_inflight_id,
         .image = e->image,
         .mem = mem,
         .queue = queue,
         .point = UINT64_MAX,
         .forgotten = false,
      };
      util_dynarray_append_typed(&dev_st->inflight,
                                 struct hk_g17p_storage_inflight, inf);
      util_dynarray_append_typed(&ctx->inflight_slots,
                                 struct hk_g17p_storage_inflight, inf);
      struct hk_g17p_storage_dirty_entry restore = *e;
      restore.skip_restore = !restore_on_fail;
      util_dynarray_append_typed(&ctx->prepped_dirty,
                                 struct hk_g17p_storage_dirty_entry, restore);
      added++;
   }

   if (first_item_out)
      *first_item_out = first_item;
   return added;
}

static void
append_prep_splice(struct hk_device *dev,
                   struct hk_g17p_storage_dev_state *dev_st,
                   struct hk_queue *queue,
                   struct hk_g17p_storage_submit_ctx *ctx,
                   struct util_dynarray *all_items,
                   struct util_dynarray *splices,
                   const struct util_dynarray *cb_prep, uint32_t before_cb_idx)
{
   if (cb_prep->size == 0)
      return;

   uint32_t first_item = 0;
   const uint32_t added = append_prep_items(
      dev, dev_st, queue, ctx, all_items, cb_prep, true, &first_item);
   if (added) {
      util_dynarray_append_typed(splices, struct hk_g17p_storage_splice,
                                 ((struct hk_g17p_storage_splice){
                                    .before_cb_idx = before_cb_idx,
                                    .first_item = first_item,
                                    .item_count = added,
                                 }));
   }
}

static VkResult
emit_prep_items(struct hk_device *dev, struct hk_queue *queue,
                struct hk_g17p_storage_dev_state *dev_st,
                struct hk_g17p_storage_submit_ctx *ctx,
                const struct hk_g17p_storage_prep_item *it_arr,
                uint32_t first_item, uint32_t item_count,
                struct vk_command_buffer **out_cbs, uint32_t *out_idx)
{
   uint32_t slot_idx = 0;
   VkCommandBuffer prep_vk_cb = VK_NULL_HANDLE;
   VkResult res = acquire_prep_slot(dev, queue, &slot_idx, &prep_vk_cb);
   if (res != VK_SUCCESS)
      return res;
   util_dynarray_append_typed(&ctx->used_slots, uint32_t, slot_idx);
   res = record_prep_cb(dev, prep_vk_cb, &it_arr[first_item], item_count);
   if (res != VK_SUCCESS)
      return res;
   VK_FROM_HANDLE(hk_cmd_buffer, prep_cmd, prep_vk_cb);
   out_cbs[(*out_idx)++] = &prep_cmd->vk;
   p_atomic_inc(&dev_st->stats.submit_prepends);
   return VK_SUCCESS;
}

static bool
build_intra_cb_slice(struct hk_cmd_buffer *slice, struct hk_cs *cs_buf,
                     const struct hk_cmd_buffer *source,
                     const struct hk_cs *first_cs, const struct hk_cs *last_cs,
                     bool is_first, bool is_last, unsigned *count_out)
{
   unsigned n_cs = 0;
   if (!hk_render_pack_build_slice(slice, cs_buf, source, first_cs, last_cs,
                                   is_last, !is_last, NULL, NULL, &n_cs))
      return false;

   for (unsigned j = 0; j < n_cs; ++j)
      cs_buf[j].zclear.start_from_value = false;

   slice->uses_heap = source->uses_heap;
   slice->sync.heap_pass = source->sync.heap_pass;
   if (is_first) {
      slice->sync.has_unordered_start_ts = source->sync.has_unordered_start_ts;
      slice->sync.has_gpu_query_reset = source->sync.has_gpu_query_reset;
      slice->sync.host_flush_kinds = source->sync.host_flush_kinds;
      slice->state.uses_events = source->state.uses_events;
      /* Borrow read-only view of source->oq_ends for submission tracking;
       * hk_g17p_storage_submit_retire clears it without freeing. */
      slice->oq_ends = source->oq_ends;
   }
   if (is_last) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            const struct hk_sync_dep *req = &source->sync.req[k][sq];
            if (req->cut && !slice->sync.req[k][sq].cut) {
               hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                       req->cut->sync.kind, UINT64_MAX);
            }
         }
      }
   }

   if (count_out)
      *count_out = n_cs;
   return true;
}

VkResult
hk_g17p_storage_submit_prepare(struct hk_device *dev, struct hk_queue *queue,
                               struct vk_queue_submit *submit,
                               struct hk_g17p_storage_submit_ctx *ctx,
                               struct vk_queue_submit **effective_out)
{
   ctx->active = false;
   ctx->stamp_submit_id = 0;
   ctx->has_saved_observed = false;
   ctx->effective = submit;
   *effective_out = submit;

   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
   if (!dev_st->initialized || !dev_st->enabled || !submit)
      return VK_SUCCESS;

   const bool has_dirty = p_atomic_read(&dev_st->dirty_count) != 0;
   const bool has_dormant = p_atomic_read(&dev_st->dormant_count) != 0;
   const bool has_dev_entries = has_dirty || has_dormant;
   const bool multi_queue_hint = p_atomic_read(&dev_st->created_queue_count) > 1;
   const bool track_sync =
      (submit->signal_count > 0 &&
       (has_dirty || (has_dormant && multi_queue_hint))) ||
      (submit->wait_count > 0 && has_dev_entries && multi_queue_hint);

   if (submit->command_buffer_count == 0 && !track_sync)
      return VK_SUCCESS;

   bool any_activity = has_dirty || track_sync;
   if (!any_activity) {
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd_has_g17p_storage_state(&cmd->g17p_storage, has_dev_entries)) {
            any_activity = true;
            break;
         }
      }
   }
   if (!any_activity)
      return VK_SUCCESS;

   memset(ctx, 0, sizeof(*ctx));
   ctx->effective = submit;

   const uint64_t sub_n = p_atomic_inc_return(&dev_st->stats.submits);
   if (unlikely(dev_st->stats_enabled && (sub_n & 255u) == 0))
      hk_g17p_storage_stats_log(dev, "submit");

   struct util_dynarray all_items = UTIL_DYNARRAY_INIT;
   struct util_dynarray splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra_splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_intra = UTIL_DYNARRAY_INIT;
   struct util_dynarray cut_entries = UTIL_DYNARRAY_INIT;
   ctx->used_slots = UTIL_DYNARRAY_INIT;
   ctx->inflight_slots = UTIL_DYNARRAY_INIT;
   ctx->prepped_dirty = UTIL_DYNARRAY_INIT;

   const bool has_external_signal =
      hk_g17p_storage_submit_has_external_signal(submit);

   simple_mtx_lock(&dev_st->lock);
   const uint64_t submit_id = ++dev_st->next_submit_id;
   const bool multi_queue = p_atomic_read(&dev_st->created_queue_count) > 1;
   if (submit->wait_count > 0 && dev_st->sync_signals.size != 0) {
      ctx->saved_observed = UTIL_DYNARRAY_INIT;
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, clk) {
         util_dynarray_append_typed(&ctx->saved_observed,
                                    struct hk_g17p_storage_queue_clock, *clk);
      }
      ctx->has_saved_observed = true;
   }
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);
   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      util_dynarray_clear(&cb_prep);
      util_dynarray_clear(&cb_intra);

      hk_g17p_storage_dev_apply_cmd_state_full(
         dev, dev_st, queue, submit_id, submit, &cmd->g17p_storage, &cb_prep,
         &cb_intra);

      if (unlikely(cb_intra.size != 0)) {
         struct hk_g17p_storage_intra_cb_entry *ic_arr = cb_intra.data;
         const size_t ic_count = util_dynarray_num_elements(
            &cb_intra, struct hk_g17p_storage_intra_cb_entry);
         const bool list_valid =
            cmd->control_streams.next != NULL &&
            !list_is_empty(&cmd->control_streams);

         if (list_valid) {
            list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
               util_dynarray_clear(&cut_entries);
               for (size_t k = 0; k < ic_count; ++k) {
                  if (ic_arr[k].after_cs == cs) {
                     util_dynarray_append_typed(
                        &cut_entries, struct hk_g17p_storage_dirty_entry,
                        ic_arr[k].entry);
                     ic_arr[k].after_cs = NULL; /* mark matched */
                  }
               }
               if (cut_entries.size != 0) {
                  uint32_t first_item = 0;
                  const uint32_t added = append_prep_items(
                     dev, dev_st, queue, ctx, &all_items, &cut_entries, false,
                     &first_item);
                  if (added) {
                     util_dynarray_append_typed(
                        &intra_splices, struct hk_g17p_storage_intra_splice,
                        ((struct hk_g17p_storage_intra_splice){
                           .cb_idx = i,
                           .after_cs = cs,
                           .first_item = first_item,
                           .item_count = added,
                        }));
                  }
               }
            }
         }
         /* Any entry whose after_cs was not in control_streams must NOT be
          * turned into a pre-CB prep (its write happens inside the CB).
          * Promote it into dev_st->dirty so subsequent CBs / drains see it. */
         bool promoted_unmatched = false;
         for (size_t k = 0; k < ic_count; ++k) {
            if (ic_arr[k].after_cs != NULL && ic_arr[k].entry.image) {
               struct hk_g17p_storage_dirty_entry tagged = ic_arr[k].entry;
               tagged.producer_queue = queue;
               tagged.producer_point = queue ? UINT64_MAX : 0;
               tagged.producer_submit_id = submit_id;
               tagged.covered_by_intra_cb = false;
               image_clear_uncomp_mips(tagged.image, tagged.base_mip,
                                       tagged.mip_count);
               dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
               dynarray_add_entry(&dev_st->dirty, &tagged);
               p_atomic_set(&tagged.image->g17p_storage_dev_dirty, 1);
               promoted_unmatched = true;
            }
         }
         if (promoted_unmatched) {
            dev_sync_dirty_count(dev_st);
            dev_sync_dormant_count(dev_st);
         }
      }

      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, i);
   }

   /* Trailing post-prep drain policy:
    * - External/exported syncobj signals or multi-queue signalling submits
    *   (created_queue_count > 1) drain all non-dormant dirty entries produced
    *   by this queue before signals fire. Dormant images and demoted images
    *   have no dev_st->dirty entries, so they incur zero drains.
    * - Single-queue internal timeline/binary semaphore signals skip trailing
    *   drains for non-buffer-aliased images, draining only buffer-aliased
    *   dirty entries. */
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      const bool drain_all_queue =
         has_external_signal || (multi_queue && submit->signal_count > 0);
      util_dynarray_clear(&cb_prep);
      dev_drain_queue_dirty_dev(
         dev, dev_st, queue, !drain_all_queue /* buf_alias_only */, &cb_prep);
      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, submit->command_buffer_count);
   }
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      ctx->stamp_submit_id = submit_id;
      hk_g17p_storage_dev_note_signals(dev_st, queue, submit_id, submit);
   } else if (ctx->prepped_dirty.size != 0) {
      ctx->stamp_submit_id = submit_id;
   }
   dev_sync_inflight_count(dev_st);
   simple_mtx_unlock(&dev_st->lock);
   util_dynarray_fini(&cb_prep);
   util_dynarray_fini(&cb_intra);
   util_dynarray_fini(&cut_entries);

   const uint32_t splice_count = (uint32_t)util_dynarray_num_elements(
      &splices, struct hk_g17p_storage_splice);
   const uint32_t intra_count = (uint32_t)util_dynarray_num_elements(
      &intra_splices, struct hk_g17p_storage_intra_splice);
   if (splice_count == 0 && intra_count == 0) {
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      util_dynarray_fini(&ctx->used_slots);
      util_dynarray_fini(&ctx->inflight_slots);
      util_dynarray_fini(&ctx->prepped_dirty);
      return VK_SUCCESS;
   }

   const struct hk_g17p_storage_splice *sp_arr = splices.data;
   const struct hk_g17p_storage_intra_splice *isp_arr = intra_splices.data;
   const struct hk_g17p_storage_prep_item *it_arr = all_items.data;

   uint32_t total_slices = 0;
   uint32_t total_slice_cs = 0;
   uint32_t total_cbs = submit->command_buffer_count + splice_count;
   if (unlikely(intra_count != 0)) {
      uint32_t isp_scan = 0;
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         uint32_t first_k = isp_scan;
         while (isp_scan < intra_count && isp_arr[isp_scan].cb_idx == i)
            isp_scan++;
         const uint32_t k = isp_scan - first_k;
         if (!k)
            continue;

         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            /* Cut at very end of CB: emit original CB + 1 prep CB, 0 slices. */
            total_cbs += 1;
         } else {
            const bool has_tail = isp_arr[isp_scan - 1].after_cs != last_cs;
            const uint32_t n_slices = k + (has_tail ? 1 : 0);
            uint32_t n_cs = 0;
            list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams,
                                node) {
               (void)cs;
               n_cs++;
            }
            total_slices += n_slices;
            total_slice_cs += n_cs;
            /* Replace 1 original CB with n_slices + k prep CBs. */
            total_cbs += (n_slices - 1) + k;
         }
      }
   }

   struct vk_command_buffer **out_cbs;
   bool alloc_ok = true;
   if (total_slices > 0) {
      ctx->slices = calloc(total_slices, sizeof(*ctx->slices));
      ctx->slice_cs = malloc(total_slice_cs * sizeof(*ctx->slice_cs));
      if (!ctx->slices || !ctx->slice_cs)
         alloc_ok = false;
   }
   if (total_cbs <= HK_G17P_STORAGE_SUBMIT_INLINE_CBS) {
      out_cbs = ctx->inline_cbs;
   } else {
      ctx->heap_cbs = malloc(total_cbs * sizeof(*out_cbs));
      if (!ctx->heap_cbs)
         alloc_ok = false;
      out_cbs = ctx->heap_cbs;
   }
   if (!alloc_ok) {
      util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
         agx_bo_unreference(&dev->dev, it->bo);
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx,
                                    VK_ERROR_OUT_OF_HOST_MEMORY, 0);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t sp_idx = 0;
   uint32_t isp_idx = 0;
   uint32_t slice_cs_off = 0;
   uint32_t out_idx = 0;
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      if (sp_idx < splice_count && sp_arr[sp_idx].before_cb_idx == i) {
         res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                               sp_arr[sp_idx].first_item,
                               sp_arr[sp_idx].item_count, out_cbs, &out_idx);
         if (res != VK_SUCCESS)
            break;
         sp_idx++;
      }

      if (unlikely(isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)) {
         uint32_t first_k = isp_idx;
         while (isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)
            isp_idx++;
         const uint32_t k = isp_idx - first_k;
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *first_cs =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);

         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            out_cbs[out_idx++] = submit->command_buffers[i];
            res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                  isp_arr[first_k].first_item,
                                  isp_arr[first_k].item_count, out_cbs,
                                  &out_idx);
            if (res != VK_SUCCESS)
               break;
         } else {
            const struct hk_cs *seg_first = first_cs;
            bool is_first = true;
            for (uint32_t m = first_k; m < isp_idx; ++m) {
               const struct hk_cs *cut_cs = isp_arr[m].after_cs;
               const bool is_last =
                  (m + 1 == isp_idx) && (cut_cs == last_cs);
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, cut_cs, is_first, is_last,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               is_first = false;
               out_cbs[out_idx++] = &sl->vk;

               res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                     isp_arr[m].first_item,
                                     isp_arr[m].item_count, out_cbs, &out_idx);
               if (res != VK_SUCCESS)
                  break;

               seg_first = (cut_cs->node.next != &cmd->control_streams)
                              ? list_entry(cut_cs->node.next,
                                           const struct hk_cs, node)
                              : NULL;
            }
            if (res != VK_SUCCESS)
               break;
            if (seg_first != NULL) {
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, last_cs, is_first, true,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               out_cbs[out_idx++] = &sl->vk;
            }
         }
      } else {
         out_cbs[out_idx++] = submit->command_buffers[i];
      }
   }
   if (res == VK_SUCCESS && sp_idx < splice_count &&
       sp_arr[sp_idx].before_cb_idx == submit->command_buffer_count) {
      res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                            sp_arr[sp_idx].first_item,
                            sp_arr[sp_idx].item_count, out_cbs, &out_idx);
   }

   util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it)
      agx_bo_unreference(&dev->dev, it->bo);
   util_dynarray_fini(&all_items);
   util_dynarray_fini(&splices);
   util_dynarray_fini(&intra_splices);

   if (res != VK_SUCCESS) {
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx, res, 0);
      return res;
   }

   ctx->effective_storage = *submit;
   ctx->effective_storage.command_buffers = out_cbs;
   ctx->effective_storage.command_buffer_count = out_idx;
   ctx->effective = &ctx->effective_storage;
   ctx->active = true;
   *effective_out = ctx->effective;
   return VK_SUCCESS;
}

static void
dev_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                        struct hk_queue *queue, uint64_t submit_id,
                        uint64_t assigned_point, bool failed)
{
   if (!submit_id || !dev_st)
      return;

   util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   util_dynarray_foreach(&dev_st->dormant,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   if (queue && dev_st->sync_signals.size != 0) {
      struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
      const size_t scount = util_dynarray_num_elements(
         &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
      size_t sout = 0;
      for (size_t i = 0; i < scount; ++i) {
         if (failed && sigs[i].owner_queue == queue &&
             sigs[i].owner_submit_id == submit_id) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
         const size_t ccount = util_dynarray_num_elements(
            &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
         size_t cout = 0;
         for (size_t k = 0; k < ccount; ++k) {
            if (clks[k].queue == queue && clks[k].submit_id == submit_id &&
                clks[k].point == UINT64_MAX) {
               if (failed || assigned_point == 0)
                  continue;
               clks[k].point = assigned_point;
            }
            clks[cout++] = clks[k];
         }
         sigs[i].clocks.size =
            cout * sizeof(struct hk_g17p_storage_queue_clock);
         if (cout == 0) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         sigs[sout++] = sigs[i];
      }
      dev_st->sync_signals.size =
         sout * sizeof(struct hk_g17p_storage_sync_signal);
   }
   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0)
      dev_clear_sync_signals(dev_st);
}

void
hk_g17p_storage_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                                    struct hk_queue *queue, uint64_t submit_id,
                                    uint64_t assigned_point)
{
   dev_stamp_submit_points(dev_st, queue, submit_id, assigned_point,
                           assigned_point == 0);
}

static void
restore_saved_observed(struct hk_queue *queue,
                       const struct hk_g17p_storage_submit_ctx *ctx)
{
   util_dynarray_clear(&queue->g17p_storage.observed);
   util_dynarray_foreach(&ctx->saved_observed,
                         struct hk_g17p_storage_queue_clock, clk) {
      util_dynarray_append_typed(&queue->g17p_storage.observed,
                                 struct hk_g17p_storage_queue_clock, *clk);
   }
}

void
hk_g17p_storage_submit_retire(struct hk_device *dev, struct hk_queue *queue,
                              struct hk_g17p_storage_submit_ctx *ctx,
                              VkResult submit_result, uint64_t final_timeline)
{
   const bool failed = submit_result != VK_SUCCESS;
   const uint64_t assigned_point = failed ? 0 : final_timeline;
   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;

   if (!ctx->active) {
      if (dev_st->initialized &&
          (ctx->stamp_submit_id != 0 || (failed && ctx->has_saved_observed))) {
         simple_mtx_lock(&dev_st->lock);
         if (ctx->stamp_submit_id != 0) {
            dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                    assigned_point, failed);
            ctx->stamp_submit_id = 0;
         }
         if (failed && ctx->has_saved_observed)
            restore_saved_observed(queue, ctx);
         simple_mtx_unlock(&dev_st->lock);
      }
      if (ctx->has_saved_observed) {
         util_dynarray_fini(&ctx->saved_observed);
         ctx->has_saved_observed = false;
      }
      return;
   }

   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);
   util_dynarray_foreach(&ctx->used_slots, uint32_t, idx) {
      if (*idx < n_slots)
         slots[*idx].done_point = assigned_point;
   }

   if (dev_st->initialized &&
       (ctx->inflight_slots.size != 0 || ctx->stamp_submit_id != 0 ||
        (failed && ctx->has_saved_observed))) {
      simple_mtx_lock(&dev_st->lock);
      if (ctx->inflight_slots.size != 0) {
         struct hk_g17p_storage_inflight *items = dev_st->inflight.data;
         const size_t count =
            util_dynarray_num_elements(&dev_st->inflight,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_inflight *ours = ctx->inflight_slots.data;
         const size_t n_ours =
            util_dynarray_num_elements(&ctx->inflight_slots,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_dirty_entry *prepped =
            ctx->prepped_dirty.data;
         const size_t n_prepped =
            util_dynarray_num_elements(&ctx->prepped_dirty,
                                       struct hk_g17p_storage_dirty_entry);
         bool restored_dirty = false;

         /* Assign final timeline points to the entries added by this submit.
          * On a successful submit, count real prep decompresses toward
          * adaptive demotion. On a failed submit, clear uncomp_mips for all
          * inflight slots (including cb_intra) and restore popped dirty
          * entries unless the image or its backing memory was already
          * forgotten while the submit was pending. */
         for (size_t k = 0; k < n_ours; ++k) {
            for (size_t i = 0; i < count; ++i) {
               if (items[i].id == ours[k].id && items[i].point == UINT64_MAX) {
                  items[i].point = assigned_point;
                  if (!items[i].forgotten && k < n_prepped &&
                      prepped[k].image) {
                     if (!failed) {
                        if (!prepped[k].reset_only)
                           note_decompress_count(dev_st, prepped[k].image);
                     } else {
                        image_clear_uncomp_mips(prepped[k].image,
                                                prepped[k].base_mip,
                                                prepped[k].mip_count);
                        if (!prepped[k].skip_restore) {
                           struct hk_g17p_storage_dirty_entry restored =
                              prepped[k];
                           restored.skip_restore = false;
                           if (restored.producer_point == UINT64_MAX &&
                               (restored.producer_submit_id ==
                                   ctx->stamp_submit_id ||
                                ctx->stamp_submit_id == 0)) {
                              restored.producer_point = 0;
                              restored.producer_submit_id = 0;
                           }
                           dynarray_add_entry(&dev_st->dirty, &restored);
                           p_atomic_set(
                              &restored.image->g17p_storage_dev_dirty, 1);
                           restored_dirty = true;
                        }
                     }
                  }
                  break;
               }
            }
         }
         if (restored_dirty)
            dev_sync_dirty_count(dev_st);

         /* Reap any completed or cancelled inflight entries. */
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            const struct hk_g17p_storage_inflight e = items[i];
            if (e.point == 0)
               continue;
            if (e.point != UINT64_MAX && e.queue &&
                p_atomic_read(&e.queue->drm.signalled_value) >= e.point)
               continue;
            items[out++] = e;
         }
         dev_st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
         dev_sync_inflight_count(dev_st);
      }
      if (ctx->stamp_submit_id != 0) {
         dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                 assigned_point, failed);
         ctx->stamp_submit_id = 0;
      }
      if (failed && ctx->has_saved_observed)
         restore_saved_observed(queue, ctx);
      simple_mtx_unlock(&dev_st->lock);
   }

   for (uint32_t i = 0; i < ctx->slice_count; ++i) {
      ctx->slices[i].oq_ends = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      util_dynarray_fini(&ctx->slices[i].sync_pass_records);
   }
   free(ctx->slices);
   ctx->slices = NULL;
   ctx->slice_count = 0;
   free(ctx->slice_cs);
   ctx->slice_cs = NULL;

   free(ctx->heap_cbs);
   ctx->heap_cbs = NULL;
   util_dynarray_fini(&ctx->used_slots);
   util_dynarray_fini(&ctx->inflight_slots);
   util_dynarray_fini(&ctx->prepped_dirty);
   if (ctx->has_saved_observed) {
      util_dynarray_fini(&ctx->saved_observed);
      ctx->has_saved_observed = false;
   }
   ctx->active = false;
}
