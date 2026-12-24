/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "agx_bo.h"
#include <inttypes.h>
#include <stdlib.h>
#include "util/cache_ops.h"
#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "agx_device.h"
#include "agx_device_aurora.h"
#include "decode.h"
#include "layout.h"

/* A time-only eviction policy can retain a complete multi-gigabyte resource
 * phase while its replacement is allocated.  Apart from defeating memory
 * budgets, that lets the kernel's cgroup OOM kill arrive before bo_alloc()
 * can fail and trigger agx_bo_cache_evict_all().  Keep enough for ordinary
 * command/resource reuse while making the cache a bounded optimization. */
#define AGX_BO_CACHE_MAX_SIZE          (256ull * 1024 * 1024)
#define AGX_BO_CACHE_MAX_SIZE_16G      (128ull * 1024 * 1024)
#define AGX_BO_CACHE_MAX_SIZE_8G       (64ull * 1024 * 1024)
#define AGX_BO_CACHE_TIGHT_THRESHOLD   (1024ull * 1024)

static size_t
agx_bo_cache_max_size(const struct agx_device *dev)
{
   /* When the backend cannot advise the kernel that cached BOs are purgeable
    * under memory pressure, scale the cache ceiling conservatively with system
    * RAM so 8-16 GiB machines do not pin 256 MiB of idle shmem pages. */
   if ((!dev->ops.bo_madvise ||
        p_atomic_read_relaxed(&dev->bo_cache.madvise) < 0) &&
       dev->total_ram_B > 0) {
      if (dev->total_ram_B <= 8ull * 1024 * 1024 * 1024)
         return AGX_BO_CACHE_MAX_SIZE_8G;
      if (dev->total_ram_B <= 16ull * 1024 * 1024 * 1024)
         return AGX_BO_CACHE_MAX_SIZE_16G;
   }
   return AGX_BO_CACHE_MAX_SIZE;
}

static size_t
agx_bo_cache_max_bo_size(size_t max_cache)
{
   /* Cap any single cached BO at half the cache ceiling so 4K compressed
    * RGBA8 render targets (64.5 MiB) and 4K uncompressed FP16 attachments
    * (128 MiB) stay cache-eligible when purgeable (max_cache = 256 MiB),
    * while leaving half the ceiling available for other allocations. */
   return max_cache / 2;
}

static bool
agx_bo_cache_eligible(const struct agx_device *dev, size_t size, uint32_t flags)
{
   const size_t max_cache = agx_bo_cache_max_size(dev);
   return !(flags & (AGX_BO_SHARED | AGX_BO_NO_CACHE | AGX_BO_HOST_PTR)) &&
          size <= agx_bo_cache_max_bo_size(max_cache);
}

/* Helper to calculate the bucket index of a BO */
static unsigned
agx_bucket_index(size_t size)
{
   /* Round down to POT to compute a bucket index */
   unsigned bucket_index = util_logbase2_64(size);

   /* Clamp to supported buckets. Huge allocations use the largest bucket */
   bucket_index = CLAMP(bucket_index, MIN_BO_CACHE_BUCKET, MAX_BO_CACHE_BUCKET);

   /* Reindex from 0 */
   return (bucket_index - MIN_BO_CACHE_BUCKET);
}

static unsigned
agx_flag_bucket_index(uint32_t flags)
{
   /* Shader, command and resource allocations of the same size often have
    * incompatible flags. Keep their searches apart instead of repeatedly
    * walking every unrelated BO while holding the cache lock. Hash all flag
    * bits; collisions remain safe because fetch checks exact equality.
    */
   static_assert(NR_BO_CACHE_FLAG_BUCKETS == 16, "flag hash width");
   return (flags * UINT32_C(0x9e3779b9)) >> 28;
}

static struct list_head *
agx_bucket_at(struct agx_device *dev, unsigned size_bucket,
              unsigned flag_bucket)
{
   return &dev->bo_cache.buckets[size_bucket * NR_BO_CACHE_FLAG_BUCKETS +
                                 flag_bucket];
}

static struct list_head *
agx_bucket(struct agx_device *dev, size_t size, uint32_t flags)
{
   return agx_bucket_at(dev, agx_bucket_index(size),
                        agx_flag_bucket_index(flags));
}

static void
agx_bo_cache_remove_locked(struct agx_device *dev, struct agx_bo *bo)
{
   simple_mtx_assert_locked(&dev->bo_cache.lock);
   if (dev->bo_cache.next_unadvised == bo->handle) {
      struct list_head *next = bo->lru_link.next;
      dev->bo_cache.next_unadvised = next == &dev->bo_cache.lru ? 0 :
         list_entry(next, struct agx_bo, lru_link)->handle;
   }
   list_del(&bo->bucket_link);
   list_del(&bo->lru_link);
   dev->bo_cache.size -= bo->size;
   if (dev->bo_cache.size_counter)
      p_atomic_add(&dev->bo_cache.size_counter->value, -(int64_t)bo->size);
}

/* Tries to fetch a BO of sufficient size with the appropriate flags from the
 * BO cache. If it succeeds, it returns that BO and removes the BO from the
 * cache. If it fails, it returns NULL signaling the caller to allocate a new
 * BO. */

/* Tell the kernel a cached BO is not needed. Only DRM backends with the
 * ioctl do anything; the first ENOTTY/EINVAL disables it for the device.
 * Called outside bo_cache.lock and bo_map_lock on detached cache entries. */
static void
agx_bo_cache_advise_dontneed(struct agx_device *dev, struct agx_bo *bo)
{
   /* Only VM-private objects accept advice; shareable ones are exportable. */
   if (p_atomic_read_relaxed(&dev->bo_cache.madvise) < 0 ||
       !dev->ops.bo_madvise ||
       (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)))
      return;

   bool retained;
   int ret = dev->ops.bo_madvise(dev, bo->handle, true, &retained);
   if (ret == -ENOTTY || ret == -EINVAL) {
      p_atomic_set(&dev->bo_cache.madvise, -1);
      return;
   }
   if (ret)
      return;
   if (p_atomic_read_relaxed(&dev->bo_cache.madvise) == 0)
      p_atomic_cmpxchg(&dev->bo_cache.madvise, 0, 1);
   bo->purgeable = true;
}

/* Advice costs the kernel work on both ends, roughly proportional to the
 * BO's pages (on A18 Pro a 4 MiB BO's DONTNEED + WILLNEED added 7.5 us to an
 * allocate/free round trip), so advise only BOs that have stayed in the
 * cache for a while; a BO reused at once is never advised. The LRU is in
 * insertion order, so stop at the first BO younger than the threshold.
 *
 * Detach a bounded batch of aged BOs under bo_cache.lock so GEM_MADVISE
 * ioctls run with both bo_cache.lock and bo_map_lock unlocked, then re-insert
 * them at their bucket tails and before next_unadvised on the LRU. */
#define AGX_BO_CACHE_ADVISE_NS    (250ll * 1000 * 1000)
#define AGX_BO_CACHE_ADVISE_BATCH 16

static void
agx_bo_cache_collect_aged_locked(struct agx_device *dev, int64_t now_ns,
                                 struct list_head *to_advise)
{
   simple_mtx_assert_locked(&dev->bo_cache.lock);

   if (p_atomic_read_relaxed(&dev->bo_cache.madvise) < 0 ||
       !dev->ops.bo_madvise)
      return;

   const uint32_t handle = dev->bo_cache.next_unadvised;
   if (!handle)
      return;

   struct agx_bo *entry = util_sparse_array_get(&dev->bo_map, handle);
   assert(entry->handle == handle);

   unsigned collected = 0;
   struct list_head *link = &entry->lru_link;
   while (link != &dev->bo_cache.lru && collected < AGX_BO_CACHE_ADVISE_BATCH) {
      struct list_head *next = link->next;
      entry = list_entry(link, struct agx_bo, lru_link);
      if (now_ns - entry->cached_ns < AGX_BO_CACHE_ADVISE_NS)
         break;

      if (entry->purgeable ||
          (entry->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE))) {
         if (dev->bo_cache.next_unadvised == entry->handle) {
            dev->bo_cache.next_unadvised = next == &dev->bo_cache.lru ? 0 :
               list_entry(next, struct agx_bo, lru_link)->handle;
         }
         link = next;
         continue;
      }

      /* Detach so no concurrent fetch/eviction can race with the unlocked
       * madvise ioctl; remove_locked advances next_unadvised past entry. */
      agx_bo_cache_remove_locked(dev, entry);
      list_addtail(&entry->bucket_link, to_advise);
      collected++;
      link = next;
   }
}

static void
agx_bo_cache_finish_advise(struct agx_device *dev, struct list_head *to_advise,
                           bool *wake_idle)
{
   list_for_each_entry(struct agx_bo, entry, to_advise, bucket_link) {
      agx_bo_cache_advise_dontneed(dev, entry);
      if (p_atomic_read_relaxed(&dev->bo_cache.madvise) < 0)
         break;
   }

   struct list_head overflow;
   list_inithead(&overflow);

   const int64_t now_sec = os_time_get_nano() / INT64_C(1000000000);
   const bool madvise_enabled =
      p_atomic_read_relaxed(&dev->bo_cache.madvise) >= 0;

   simple_mtx_lock(&dev->bo_cache.lock);

   const size_t max_cache = agx_bo_cache_max_size(dev);
   struct list_head *insert_before = &dev->bo_cache.lru;
   if (dev->bo_cache.next_unadvised) {
      struct agx_bo *cursor =
         util_sparse_array_get(&dev->bo_map, dev->bo_cache.next_unadvised);
      assert(cursor->handle == dev->bo_cache.next_unadvised);
      insert_before = &cursor->lru_link;
   }

   uint32_t retry_handle = 0;
   list_for_each_entry_safe(struct agx_bo, entry, to_advise, bucket_link) {
      list_del(&entry->bucket_link);

      /* Drop entries that went stale or exceed capacity (e.g. concurrent puts
       * filled the cache or -ENOTTY lowered max_cache) instead of evicting
       * newer warm BOs to make room for an aged entry. */
      if (now_sec - entry->last_used > 2 ||
          entry->size > agx_bo_cache_max_bo_size(max_cache) ||
          dev->bo_cache.size > max_cache - entry->size) {
         list_addtail(&entry->bucket_link, &overflow);
         continue;
      }

      struct list_head *bucket = agx_bucket(dev, entry->size, entry->flags);
      /* Re-insert at the bucket tail so warm non-purgeable BOs remain at the
       * LIFO head, and before next_unadvised on the LRU to preserve oldest-
       * first eviction order. */
      list_addtail(&entry->bucket_link, bucket);
      list_addtail(&entry->lru_link, insert_before);

      dev->bo_cache.size += entry->size;
      if (dev->bo_cache.size_counter)
         p_atomic_add(&dev->bo_cache.size_counter->value, entry->size);

      /* Keep transient advice failures eligible for retry on future puts. */
      if (!entry->purgeable && madvise_enabled && !retry_handle)
         retry_handle = entry->handle;
   }

   if (retry_handle)
      dev->bo_cache.next_unadvised = retry_handle;

   if (!list_is_empty(&dev->bo_cache.lru) && dev->bo_cache.idle_started &&
       !p_atomic_read(&dev->bo_cache.idle_pending))
      *wake_idle = true;

   simple_mtx_unlock(&dev->bo_cache.lock);

   if (!list_is_empty(&overflow)) {
      simple_mtx_lock(&dev->bo_map_lock);
      agx_bo_free_list(dev, &overflow);
      simple_mtx_unlock(&dev->bo_map_lock);
   }
}

/* Reclaim a cached BO; returns false if the kernel purged its contents, in
 * which case the caller must free the BO instead of handing it out. */
static bool
agx_bo_cache_advise_willneed(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo->purgeable)
      return true;

   bo->purgeable = false;
   bool retained = false;
   /* If the kernel did not confirm the object is needed again, it may still
    * be purgeable: never hand it out. */
   if (dev->ops.bo_madvise(dev, bo->handle, false, &retained))
      return false;
   return retained;
}

/* Whether a cached BO can serve this request. Keep <= 2x oversize reuse for
 * sub-MiB bucketed BOs, and tighten >= 1 MiB reuse to <= 1.25x so multi-MiB
 * allocations do not waste up to 100% of their size in internal fragmentation. */
static bool
agx_bo_cache_entry_fits(const struct agx_bo *entry, size_t size, size_t align,
                        uint32_t flags)
{
   if (entry->size < size || entry->flags != flags || align > entry->align)
      return false;

   const size_t max_size =
      size >= AGX_BO_CACHE_TIGHT_THRESHOLD ? size + (size >> 2) : 2 * size;
   return entry->size <= max_size;
}

static void
agx_bo_cache_free_list(struct agx_device *dev, struct list_head *evicted)
{
   agx_bo_free_list(dev, evicted);
}

struct agx_bo *
agx_bo_cache_fetch(struct agx_device *dev, size_t size, size_t align,
                   uint32_t flags, const bool dontwait)
{
   if (!agx_bo_cache_eligible(dev, size, flags))
      return NULL;

   struct list_head purged;
   list_inithead(&purged);

   const unsigned first_bucket = agx_bucket_index(size);
   const unsigned last_bucket =
      MIN2(first_bucket + 1, NR_BO_CACHE_SIZE_BUCKETS - 1);
   const unsigned flag_bucket = agx_flag_bucket_index(flags);

   struct agx_bo *bo = NULL;

   for (;;) {
      struct agx_bo *candidate = NULL;
      simple_mtx_lock(&dev->bo_cache.lock);

      /* Search the matching power-of-two bucket first (LIFO for exact/same-band
       * reuse), then the next bucket up where <= 2x oversized BOs can reside. */
      for (unsigned b = first_bucket; b <= last_bucket && !candidate; ++b) {
         struct list_head *bucket = agx_bucket_at(dev, b, flag_bucket);
         list_for_each_entry_safe(struct agx_bo, entry, bucket, bucket_link) {
            if (!agx_bo_cache_entry_fits(entry, size, align, flags))
               continue;

            agx_bo_cache_remove_locked(dev, entry);
            candidate = entry;
            break;
         }
      }
      simple_mtx_unlock(&dev->bo_cache.lock);

      if (!candidate)
         break;

      /* The kernel may have discarded a purgeable BO's contents under memory
       * pressure. Reclaim outside bo_cache.lock so MADVISE ioctls never stall
       * concurrent fetches or puts; free dead BOs below and keep looking. */
      if (!agx_bo_cache_advise_willneed(dev, candidate)) {
         list_addtail(&candidate->bucket_link, &purged);
         continue;
      }

      /* This one works, use it */
      bo = candidate;
      break;
   }

   if (!list_is_empty(&purged)) {
      /* Match the unreference lock order: bo_map_lock, then the cache. */
      simple_mtx_lock(&dev->bo_map_lock);
      agx_bo_cache_free_list(dev, &purged);
      simple_mtx_unlock(&dev->bo_map_lock);
   }

   return bo;
}

/* Whether agx_bo_create() would be served from the cache, without taking the
 * BO. Advisory: another thread can take it first. Mirrors the size and
 * alignment rounding of agx_bo_create(). */
bool
agx_bo_cache_has(struct agx_device *dev, size_t size, size_t align,
                 uint32_t flags)
{
   size = ALIGN_POT(size, AIL_PAGESIZE);
   align = MAX2(align, AIL_PAGESIZE);

   if (!agx_bo_cache_eligible(dev, size, flags))
      return false;

   const unsigned first_bucket = agx_bucket_index(size);
   const unsigned last_bucket =
      MIN2(first_bucket + 1, NR_BO_CACHE_SIZE_BUCKETS - 1);
   const unsigned flag_bucket = agx_flag_bucket_index(flags);

   simple_mtx_lock(&dev->bo_cache.lock);
   bool found = false;
   for (unsigned b = first_bucket; b <= last_bucket && !found; ++b) {
      struct list_head *bucket = agx_bucket_at(dev, b, flag_bucket);
      list_for_each_entry(struct agx_bo, entry, bucket, bucket_link) {
         if (agx_bo_cache_entry_fits(entry, size, align, flags)) {
            found = true;
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->bo_cache.lock);
   return found;
}

static void
agx_bo_cache_evict_stale_bos(struct agx_device *dev, int64_t now_sec,
                             struct list_head *evicted)
{
   simple_mtx_assert_locked(&dev->bo_cache.lock);

   list_for_each_entry_safe(struct agx_bo, entry, &dev->bo_cache.lru,
                            lru_link) {
      /* We want all entries that have been used more than 1 sec ago to be
       * dropped, others can be kept.  Note the <= 2 check and not <= 1. It's
       * here to account for the fact that we're only testing ->tv_sec, not
       * ->tv_nsec.  That means we might keep entries that are between 1 and 2
       * seconds old, but we don't really care, as long as unused BOs are
       * dropped at some point.
       */
      if (now_sec - entry->last_used <= 2)
         break;

      agx_bo_cache_remove_locked(dev, entry);
      list_addtail(&entry->bucket_link, evicted);
   }
}

static int
agx_bo_cache_idle_trim(void *data)
{
   struct agx_device *dev = data;
   u_thread_setname("agx-bo-cache");

   mtx_lock(&dev->bo_cache.idle_lock);
   while (!dev->bo_cache.idle_stop) {
      while (!p_atomic_read(&dev->bo_cache.idle_pending) &&
             !dev->bo_cache.idle_stop)
         u_cnd_monotonic_wait(&dev->bo_cache.idle_cond,
                              &dev->bo_cache.idle_lock);
      if (dev->bo_cache.idle_stop)
         break;

      struct timespec deadline;
      timespec_from_nsec(&deadline, os_time_get_nano() + INT64_C(1000000000));
      /* Insertion wakes an empty cache, but must not postpone eviction of
       * older entries or turn a busy cache into a polling loop. */
      while (!dev->bo_cache.idle_stop &&
             u_cnd_monotonic_timedwait(&dev->bo_cache.idle_cond,
                                       &dev->bo_cache.idle_lock,
                                       &deadline) == thrd_success) {}
      if (dev->bo_cache.idle_stop)
         break;

      p_atomic_set(&dev->bo_cache.idle_pending, false);
      mtx_unlock(&dev->bo_cache.idle_lock);

      struct list_head evicted;
      list_inithead(&evicted);

      /* Match unreference/import lock order. Freeing also updates bo_map and
       * VMA heaps; do not hold idle_lock while acquiring either BO lock, and
       * defer agx_bo_free() until bo_cache.lock is released. */
      simple_mtx_lock(&dev->bo_map_lock);
      simple_mtx_lock(&dev->bo_cache.lock);
      agx_bo_cache_evict_stale_bos(dev,
                                   os_time_get_nano() / INT64_C(1000000000),
                                   &evicted);
      bool pending = !list_is_empty(&dev->bo_cache.lru);
      simple_mtx_unlock(&dev->bo_cache.lock);
      agx_bo_cache_free_list(dev, &evicted);
      simple_mtx_unlock(&dev->bo_map_lock);

      mtx_lock(&dev->bo_cache.idle_lock);
      /* Preserve any insertion which occurred after we cleared pending. */
      if (pending)
         p_atomic_set(&dev->bo_cache.idle_pending, true);
   }
   mtx_unlock(&dev->bo_cache.idle_lock);
   return 0;
}

void
agx_bo_cache_start_idle_trim(struct agx_device *dev)
{
#ifdef HAVE_LIBDRM
   if (dev->ops.bo_free != agx_drm_bo_close && !dev->is_virtio)
      return;
   if (mtx_init(&dev->bo_cache.idle_lock, mtx_plain) != thrd_success)
      return;
   if (u_cnd_monotonic_init(&dev->bo_cache.idle_cond) != thrd_success) {
      mtx_destroy(&dev->bo_cache.idle_lock);
      return;
   }
   p_atomic_set(&dev->bo_cache.idle_pending, true);
   if (u_thread_create(&dev->bo_cache.idle_thread, agx_bo_cache_idle_trim,
                      dev) != thrd_success) {
      u_cnd_monotonic_destroy(&dev->bo_cache.idle_cond);
      mtx_destroy(&dev->bo_cache.idle_lock);
      return;
   }
   dev->bo_cache.idle_started = true;
#endif
}

void
agx_bo_cache_stop_idle_trim(struct agx_device *dev)
{
   if (!dev->bo_cache.idle_started)
      return;
   mtx_lock(&dev->bo_cache.idle_lock);
   dev->bo_cache.idle_stop = true;
   u_cnd_monotonic_signal(&dev->bo_cache.idle_cond);
   mtx_unlock(&dev->bo_cache.idle_lock);
   thrd_join(dev->bo_cache.idle_thread, NULL);
   dev->bo_cache.idle_started = false;
   u_cnd_monotonic_destroy(&dev->bo_cache.idle_cond);
   mtx_destroy(&dev->bo_cache.idle_lock);
}

static bool
agx_bo_cache_put_locked(struct agx_device *dev, struct agx_bo *bo,
                        struct list_head *evicted,
                        struct list_head *to_advise)
{
   simple_mtx_assert_locked(&dev->bo_cache.lock);

   struct list_head *bucket = agx_bucket(dev, bo->size, bo->flags);
   /* Insert at the head of the bucket for LIFO reuse: recently freed BOs are
    * warmer in L2/SLC and still non-purgeable, so popping them first avoids
    * GEM_MADVISE(WILLNEED) ioctls under bo_cache.lock. Keep lru_link FIFO so
    * aged advice and stale/capacity eviction still walk oldest-first. */
   list_add(&bo->bucket_link, bucket);

   /* An empty LRU initializes the cursor, including on its first insertion. */
   if (list_is_empty(&dev->bo_cache.lru) || !dev->bo_cache.next_unadvised)
      dev->bo_cache.next_unadvised = bo->handle;

   /* Add us to the LRU list and update timestamps with a single clock read. */
   list_addtail(&bo->lru_link, &dev->bo_cache.lru);
   const int64_t now_ns = os_time_get_nano();
   const int64_t now_sec = now_ns / INT64_C(1000000000);
   bo->last_used = now_sec;
   bo->cached_ns = now_ns;

   /* Update statistics */
   dev->bo_cache.size += bo->size;
   if (dev->bo_cache.size_counter)
      p_atomic_add(&dev->bo_cache.size_counter->value, bo->size);

   if (0) {
      printf("BO cache: %zu KiB (+%zu KiB from %s, hit/miss %" PRIu64
             "/%" PRIu64 ")\n",
             DIV_ROUND_UP(dev->bo_cache.size, 1024),
             DIV_ROUND_UP(bo->size, 1024), bo->label,
             p_atomic_read(&dev->bo_cache.hits),
             p_atomic_read(&dev->bo_cache.misses));
   }

   /* Update label for debug */
   bo->label = "Unused (BO cache)";

   /* Evict stale BOs before collecting aged advice candidates so we never
    * spend a DONTNEED ioctl on a BO that is about to be freed. */
   agx_bo_cache_evict_stale_bos(dev, now_sec, evicted);

   /* Detach a bounded batch of aged BOs so GEM_MADVISE(DONTNEED) runs outside
    * bo_cache.lock and bo_map_lock. */
   agx_bo_cache_collect_aged_locked(dev, now_ns, to_advise);

   /* Fast-path check under bo_cache.lock avoids taking idle_lock on steady-
    * state puts. Race-free with agx_bo_cache_idle_trim():
    *  - If idle_trim cleared idle_pending and ran its scan before we locked
    *    bo_cache.lock, its unlock synchronizes-with our lock, so we observe
    *    idle_pending == false (unless already re-armed) and wake it.
    *  - If idle_trim clears idle_pending before taking bo_cache.lock after us,
    *    our LRU insertion is visible to its scan, which sets pending = true. */
   return dev->bo_cache.idle_started &&
          !p_atomic_read(&dev->bo_cache.idle_pending);
}

static void
agx_bo_cache_wake_idle(struct agx_device *dev)
{
   mtx_lock(&dev->bo_cache.idle_lock);
   if (!p_atomic_read(&dev->bo_cache.idle_pending)) {
      p_atomic_set(&dev->bo_cache.idle_pending, true);
      u_cnd_monotonic_signal(&dev->bo_cache.idle_cond);
   }
   mtx_unlock(&dev->bo_cache.idle_lock);
}

/* Tries to add a BO to the cache and collects evicted/aged-advise lists so
 * callers can free under bo_map_lock and issue DONTNEED outside all locks. */
static bool
agx_bo_cache_put_collect(struct agx_device *dev, struct agx_bo *bo,
                         struct list_head *evicted,
                         struct list_head *to_advise, bool *wake_idle)
{
   if (!agx_bo_cache_eligible(dev, bo->size, bo->flags))
      return false;

   simple_mtx_lock(&dev->bo_cache.lock);

   /* Re-check capacity ceiling under bo_cache.lock in case a concurrent
    * bo_madvise(-ENOTTY) lowered agx_bo_cache_max_size(). */
   const size_t max_cache = agx_bo_cache_max_size(dev);
   if (bo->size > agx_bo_cache_max_bo_size(max_cache)) {
      simple_mtx_unlock(&dev->bo_cache.lock);
      return false;
   }

   /* Prefer the newly freed BO to older cache entries. Refusing it when
    * the cache is full makes a repeated large allocation miss forever.
    * Evict only zero-reference BOs, under the same locks as stale eviction,
    * and keep the total-byte limit bounded by agx_bo_cache_max_size(). */
   while (dev->bo_cache.size > max_cache - bo->size) {
      struct agx_bo *entry =
         list_first_entry(&dev->bo_cache.lru, struct agx_bo, lru_link);
      agx_bo_cache_remove_locked(dev, entry);
      list_addtail(&entry->bucket_link, evicted);
   }

   if (agx_bo_cache_put_locked(dev, bo, evicted, to_advise))
      *wake_idle = true;

   simple_mtx_unlock(&dev->bo_cache.lock);
   return true;
}

void
agx_bo_cache_evict_all(struct agx_device *dev)
{
   struct list_head evicted;
   list_inithead(&evicted);

   simple_mtx_lock(&dev->bo_cache.lock);
   list_for_each_entry_safe(struct agx_bo, entry, &dev->bo_cache.lru,
                            lru_link) {
      agx_bo_cache_remove_locked(dev, entry);
      list_addtail(&entry->bucket_link, &evicted);
   }
   simple_mtx_unlock(&dev->bo_cache.lock);

   agx_bo_cache_free_list(dev, &evicted);
}

void
agx_bo_reference(struct agx_bo *bo)
{
   if (bo) {
      ASSERTED int count = p_atomic_inc_return(&bo->refcnt);
      assert(count != 1);
   }
}

struct label_stat {
   const char *label;
   uint32_t count;
   size_t alloc_B;
   size_t mapped_B;
};

static void
account_bo(struct label_stat *stat, struct agx_bo *bo)
{
   stat->count++;
   stat->alloc_B += bo->size;

   if (bo->_map != NULL)
      stat->mapped_B += bo->size;
}

static void
print_size(FILE *fp, size_t size_B)
{
   if (size_B >= (1024 * 1024 * 1024)) {
      fprintf(fp, "%.1f GiB", (double)size_B / (double)(1024 * 1024 * 1024));
   } else if (size_B >= (1024 * 1024)) {
      fprintf(fp, "%.1f MiB", (double)size_B / (double)(1024 * 1024));
   } else if (size_B >= 1024) {
      fprintf(fp, "%zu KiB", DIV_ROUND_UP(size_B, 1024));
   } else {
      fprintf(fp, "%zu B", size_B);
   }
}

static void
print_stat(FILE *fp, struct label_stat *stat)
{
   const char *BOLD = "\033[1m";
   const char *RESET = "\033[0m";

   fprintf(fp, "%s%s%s: ", BOLD, stat->label, RESET);
   print_size(fp, stat->alloc_B);

   if (stat->mapped_B) {
      fprintf(fp, ", mapped ");
      print_size(fp, stat->mapped_B);
   }

   fprintf(fp, ", %u BOs\n", stat->count);
}

static int
compare_size(const void *a_, const void *b_)
{
   const struct label_stat *const *label_a = a_;
   const struct label_stat *const *label_b = b_;

   size_t a = (*label_a)->alloc_B;
   size_t b = (*label_b)->alloc_B;

   return (a > b) ? 1 : (a < b) ? -1 : 0;
}

static void
agx_bo_dump_all(struct agx_device *dev)
{
   struct label_stat accum = {.label = "Total"};
   struct hash_table *totals = _mesa_string_hash_table_create(NULL);
   bool verbose = dev->debug & AGX_DBG_BODUMPVERBOSE;

   if (verbose)
      fprintf(stderr, "---\n");

   for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
      struct agx_bo *bo = agx_lookup_bo(dev, handle);
      if (!bo->size)
         continue;

      if (verbose) {
         fprintf(stderr,
                 "%u: %s %zu KiB va=%#llx span=%#llx flags=%#x heap=%s\n",
                 handle, bo->label, bo->size / 1024,
                 (unsigned long long)(bo->va ? bo->va->addr : 0),
                 (unsigned long long)(bo->va ? bo->va->size_B : 0), bo->flags,
                 bo->va && (bo->va->flags & AGX_VA_USC) ? "usc" : "main");
      }

      account_bo(&accum, bo);

      assert(bo->label != NULL && "Everything must be labeled");

      struct hash_entry *ent = _mesa_hash_table_search(totals, bo->label);
      struct label_stat *ls;
      if (ent != NULL) {
         ls = ent->data;
      } else {
         ls = rzalloc(totals, struct label_stat);
         ls->label = bo->label;
         _mesa_hash_table_insert(totals, bo->label, ls);
      }

      account_bo(ls, bo);
   }

   if (verbose) {
      fprintf(stderr, "\n");
   }

   unsigned nr_labels = _mesa_hash_table_num_entries(totals);
   struct label_stat **stats =
      rzalloc_array(totals, struct label_stat *, nr_labels);
   unsigned i = 0;

   hash_table_foreach(totals, ent) {
      assert(i < nr_labels);
      stats[i++] = ent->data;
   }

   assert(i == nr_labels);

   /* Sort labels in ascending order of size */
   qsort(stats, nr_labels, sizeof(struct label_stat *), compare_size);

   for (i = 0; i < nr_labels; ++i) {
      print_stat(stderr, stats[i]);
   }

   print_stat(stderr, &accum);

   if (verbose)
      fprintf(stderr, "---\n\n");
   else
      fprintf(stderr, "\n");

   ralloc_free(totals);
}

static void
agx_bo_dump_all_periodic(struct agx_device *dev)
{
   if (likely(!(dev->debug & (AGX_DBG_BODUMP | AGX_DBG_BODUMPVERBOSE))))
      return;

   static time_t agx_last_dumped_time = 0;

   time_t now = time(NULL);
   if (now == agx_last_dumped_time)
      return;

   agx_bo_dump_all(dev);
   agx_last_dumped_time = now;
}

void
agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;

   int refcnt = p_atomic_dec_return(&bo->refcnt);
   assert(refcnt >= 0);

   /* Don't return to cache if there are still references */
   if (refcnt)
      return;

   struct list_head evicted, to_advise;
   list_inithead(&evicted);
   list_inithead(&to_advise);
   bool wake_idle = false;

   /* Only shareable/shared BOs can be concurrently resurrected by
    * agx_bo_import() or exported by agx_bo_make_shared(). Private BOs are
    * exclusively owned once their refcount hits zero, so skip bo_map_lock on
    * the common cache-put fast path and only take it when freeing BOs or
    * running debug hooks. */
   const bool shareable = (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) != 0;
   const bool bodump =
      unlikely(dev->debug & (AGX_DBG_BODUMP | AGX_DBG_BODUMPVERBOSE));
   const bool trace =
      unlikely((dev->debug & (AGX_DBG_TRACE | AGX_DBG_ASYNCTRACE)) &&
               !(bo->flags & AGX_BO_GPU_CACHED));

   if (shareable) {
      simple_mtx_lock(&dev->bo_map_lock);

      /* Someone might have imported this BO while we were waiting for the
       * lock, let's make sure it's still not referenced before freeing it.
       */
      if (p_atomic_read(&bo->refcnt) == 0) {
         assert(!p_atomic_read_relaxed(&bo->writer));

         if (bo->live_counted) {
            bo->live_counted = false;
            if (dev->live_bo_size_counter)
               p_atomic_add(&dev->live_bo_size_counter->value,
                            -(int64_t)bo->size);
         }

         if (trace)
            agxdecode_track_free(dev->agxdecode, bo);

         if (!agx_bo_cache_put_collect(dev, bo, &evicted, &to_advise,
                                       &wake_idle))
            agx_bo_free(dev, bo);
         else if (!list_is_empty(&evicted))
            agx_bo_cache_free_list(dev, &evicted);
      }

      if (bodump)
         agx_bo_dump_all_periodic(dev);

      simple_mtx_unlock(&dev->bo_map_lock);
   } else {
      assert(!p_atomic_read_relaxed(&bo->writer));

      if (bo->live_counted) {
         bo->live_counted = false;
         if (dev->live_bo_size_counter)
            p_atomic_add(&dev->live_bo_size_counter->value,
                         -(int64_t)bo->size);
      }

      if (trace) {
         simple_mtx_lock(&dev->bo_map_lock);
         agxdecode_track_free(dev->agxdecode, bo);
         simple_mtx_unlock(&dev->bo_map_lock);
      }

      const bool cached = agx_bo_cache_put_collect(dev, bo, &evicted,
                                                   &to_advise, &wake_idle);

      if (!cached || !list_is_empty(&evicted) || bodump) {
         simple_mtx_lock(&dev->bo_map_lock);
         if (!cached)
            agx_bo_free(dev, bo);
         if (!list_is_empty(&evicted))
            agx_bo_cache_free_list(dev, &evicted);
         if (bodump)
            agx_bo_dump_all_periodic(dev);
         simple_mtx_unlock(&dev->bo_map_lock);
      }
   }

   if (!list_is_empty(&to_advise))
      agx_bo_cache_finish_advise(dev, &to_advise, &wake_idle);

   if (wake_idle)
      agx_bo_cache_wake_idle(dev);
}

int
agx_bo_ensure_ro_shadow(struct agx_device *dev, struct agx_bo *bo)
{
   assert(bo != NULL && bo->va != NULL &&
          !(bo->va->flags & (AGX_VA_USC | AGX_VA_EXTRA)));

   if (likely(p_atomic_read(&bo->ro_shadow_bound)))
      return 0;

   /* Private BOs (freshly allocated or fetched from the cache) are exclusively
    * owned until the caller publishes them. Shared/shareable BOs may be
    * concurrently imported by multiple threads, so serialize their first
    * read-only shadow bind under bo_map_lock (matching agx_bo_import()). */
   const bool shared = bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE);
   if (shared)
      simple_mtx_lock(&dev->bo_map_lock);

   int ret = 0;
   if (!p_atomic_read(&bo->ro_shadow_bound)) {
      const uint32_t bind_flags =
         DRM_ASAHI_BIND_READ | agx_aurora_bind_cache_flags(dev, bo);
      ret = agx_bo_bind_with_guard(dev, bo, bo->va,
                                   agx_rw_addr_to_ro(dev, bo->va->addr),
                                   bo->size, 0, bind_flags, true);
      if (!ret)
         p_atomic_set(&bo->ro_shadow_bound, true);
   }

   if (shared)
      simple_mtx_unlock(&dev->bo_map_lock);

   return ret;
}

/* Hands out a freshly allocated or reused BO. */
static struct agx_bo *
agx_bo_publish(struct agx_device *dev, struct agx_bo *bo, const char *label,
               bool count_live)
{
   bo->label = label;
   p_atomic_set(&bo->refcnt, 1);

   if (count_live && dev->live_bo_size_counter) {
      bo->live_counted = true;
      p_atomic_add(&dev->live_bo_size_counter->value, bo->size);
   }

   if ((dev->debug & (AGX_DBG_TRACE | AGX_DBG_ASYNCTRACE)) &&
       !(bo->flags & AGX_BO_GPU_CACHED)) {
      agx_bo_map(bo);
      agxdecode_track_alloc(dev->agxdecode, bo);
   }

   agx_bo_dump_all_periodic(dev);
   return bo;
}

/* A BO whose only GPU address is `va`, which it takes over, also when it
 * fails. Never cached: the address is free again once the BO is. */
struct agx_bo *
agx_bo_create_at(struct agx_device *dev, size_t size, enum agx_bo_flags flags,
                 struct agx_va *va, const char *label)
{
   assert(size > 0 && va != NULL);
   if (size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
      agx_va_free(dev, va, false);
      return NULL;
   }
   const bool count_live = !(flags & AGX_BO_UNCOUNTED);
   flags = (flags & ~AGX_BO_UNCOUNTED) | AGX_BO_NO_CACHE;

   struct agx_bo *bo = dev->ops.bo_alloc(dev, ALIGN_POT(size, AIL_PAGESIZE),
                                         AIL_PAGESIZE, flags, va);
   return bo ? agx_bo_publish(dev, bo, label, count_live) : NULL;
}

struct agx_bo *
agx_bo_create_checked(struct agx_device *dev, size_t size, unsigned align,
                      enum agx_bo_flags flags, const char *label,
                      agx_bo_alloc_check_fn can_alloc, void *can_alloc_data)
{
   struct agx_bo *bo;
   bool reused = false;
   assert(size > 0);
   if (size > SIZE_MAX - (AIL_PAGESIZE - 1))
      return NULL;
   const bool count_live = !(flags & AGX_BO_UNCOUNTED);
   flags &= ~AGX_BO_UNCOUNTED;

   /* BOs are allocated in pages */
   size = ALIGN_POT(size, AIL_PAGESIZE);
   align = MAX2(align, AIL_PAGESIZE);

   /* GPU-cached BOs cannot be safely zeroed from the CPU while bound with
    * PTE_ATTR_CACHED. Allocate a fresh kernel-zeroed BO instead of reusing
    * one from the BO cache, and strip AGX_BO_ZERO_ON_REUSE so it can still
    * recycle for ordinary GPU-cached allocations when freed. */
   const bool skip_cache =
      (flags & (AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE)) ==
      (AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE);
   if (skip_cache)
      flags &= ~AGX_BO_ZERO_ON_REUSE;

   /* See if we have a BO already in the cache */
   bo = skip_cache ? NULL : agx_bo_cache_fetch(dev, size, align, flags, true);
   reused = bo != NULL;

   /* Update stats based on the first attempt to fetch */
   if (bo != NULL)
      p_atomic_inc(&dev->bo_cache.hits);
   else
      p_atomic_inc(&dev->bo_cache.misses);

   /* When the cache has no live BO to hand out, consult the caller's admission
    * policy before entering the kernel allocator. Running this after
    * agx_bo_cache_fetch() avoids a second cache-lock walk and ensures a purged
    * or concurrently claimed cache entry cannot bypass the check. */
   if (!bo && can_alloc && !can_alloc(size, can_alloc_data)) {
      /* Idle cached BOs still count as used memory. Before refusing the
       * allocation, free them and ask once more: the cache must never be
       * the reason an allocation fails. */
      simple_mtx_lock(&dev->bo_cache.lock);
      const bool cache_empty = dev->bo_cache.size == 0;
      simple_mtx_unlock(&dev->bo_cache.lock);

      if (cache_empty)
         return NULL;

      agx_bo_cache_evict_all(dev);
      if (!can_alloc(size, can_alloc_data))
         return NULL;
   }

   /* Otherwise, allocate a fresh BO. If allocation fails, we can try waiting
    * for something in the cache. But if there's no nothing suitable, we should
    * flush the cache to make space for the new allocation.
    */
   if (!bo)
      bo = dev->ops.bo_alloc(dev, size, align, flags, NULL);
   if (!bo && !skip_cache) {
      bo = agx_bo_cache_fetch(dev, size, align, flags, false);
      reused = bo != NULL;
   }
   if (!bo) {
      agx_bo_cache_evict_all(dev);
      bo = dev->ops.bo_alloc(dev, size, align, flags, NULL);
   }

   if (!bo) {
      /* Three unrelated failures reach here -- GEM_CREATE, the userspace VA
       * heap, and a kernel VM_BIND rejection -- and every caller turns all
       * three into one VK_ERROR_OUT_OF_DEVICE_MEMORY. Print what is left in
       * each heap so a hardware log says which one it was without having to
       * reproduce it again. */
      fprintf(stderr, "BO creation failed: size=%#zx align=%#x flags=%#x "
                      "label=%s", size, align, flags,
              label ? label : "(none)");

      /* A winsys with its own VA allocator does not use these heaps, and
       * printing their untouched sizes would name the wrong resource. */
      {
         simple_mtx_lock(&dev->usc_vma_lock);
         const uint64_t usc_free = dev->usc_heap.free_size;
         simple_mtx_unlock(&dev->usc_vma_lock);
         simple_mtx_lock(&dev->vma_lock);
         const uint64_t main_free = dev->main_heap.free_size +
            (dev->extra_heap_initialized ? dev->extra_heap.free_size : 0);
         simple_mtx_unlock(&dev->vma_lock);

         fprintf(stderr,
                 "; free USC window %#" PRIx64 " of %#" PRIx64
                 ", free user heap %#" PRIx64 " of %#" PRIx64,
                 usc_free, AGX_USC_WINDOW_SIZE, main_free,
                 dev->main_heap_size + dev->extra_heap_size);
      }

      fputc('\n', stderr);
      return NULL;
   }

   /* A cache fetch owns this unreferenced, unlinked BO exclusively. Clear it
    * before publishing the new reference; a failed map must neither expose
    * stale contents nor put an unmappable object back into the cache. */
   if (reused && (flags & AGX_BO_ZERO_ON_REUSE)) {
      assert(!(bo->flags & AGX_BO_GPU_CACHED));
      void *map = agx_bo_map(bo);
      if (!map) {
         simple_mtx_lock(&dev->bo_map_lock);
         agx_bo_free(dev, bo);
         simple_mtx_unlock(&dev->bo_map_lock);
         return NULL;
      }
      memset(map, 0, bo->size);
      if ((flags & AGX_BO_WRITEBACK) && util_has_cache_ops())
         util_flush_range(map, bo->size);
   }

   agx_bo_trace(dev,
                "C handle=%u va=%#" PRIx64 " size=%#zx flags=%#x reused=%d "
                "label=%s",
                bo->uapi_handle, bo->va ? bo->va->addr : 0, bo->size, flags,
                reused, label ? label : "-");
   return agx_bo_publish(dev, bo, label, count_live);
}

struct agx_bo *
agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
              enum agx_bo_flags flags, const char *label)
{
   return agx_bo_create_checked(dev, size, align, flags, label, NULL, NULL);
}
