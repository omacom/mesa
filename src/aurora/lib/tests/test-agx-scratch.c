/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * AGX2 spill scratch right-sizing, deferred retirement, idle trim, and
 * transparent re-materialization unit tests (no DRM device required).
 */

#undef NDEBUG

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_bo.h"
#include "agx_device.h"
#include "agx_scratch.h"
#include "util/os_time.h"

#define SEC_NS INT64_C(1000000000)

struct mock_state {
   uint32_t next_handle;
   unsigned alloc_calls;
   unsigned alloc_failures;
   unsigned free_calls;
   bool alloc_fail;
   bool map_fail;
};

static struct mock_state mock;

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   assert(va == NULL);
   if (mock.alloc_fail) {
      mock.alloc_failures++;
      return NULL;
   }
   mock.alloc_calls++;

   const uint32_t handle = ++mock.next_handle;

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = agx_va_alloc(dev, size, align, 0, 0);
   assert(bo->va != NULL);
   return bo;
}

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   (void)dev;
   (void)fixed_addr;
   if (mock.map_fail)
      return;
   bo->_map_size = length ? length : bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
   mock.free_calls++;
}

static void
init_mock_device(struct agx_device *dev, unsigned cores)
{
   memset(dev, 0, sizeof(*dev));
   memset(&mock, 0, sizeof(mock));

   dev->fd = -1;
   dev->chip = AGX_CHIP_G13G;
   dev->params.num_clusters_total = 1;
   dev->params.num_cores_per_cluster = cores;
   dev->params.core_masks[0] = (UINT64_C(1) << cores) - 1u;

   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_bind = mock_bo_bind;
   dev->ops.bo_mmap = mock_bo_mmap;
   dev->ops.bo_munmap = mock_bo_munmap;
   dev->ops.bo_free = mock_bo_free;

   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);

   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);

   dev->main_heap_base = UINT64_C(0x10000000);
   dev->main_heap_size = UINT64_C(1) << 34;
   dev->guard_size = AIL_PAGESIZE;
   util_vma_heap_init(&dev->main_heap, dev->main_heap_base, dev->main_heap_size);
}

static void
finish_mock_device(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
   simple_mtx_destroy(&dev->bo_map_lock);
}

static void
test_max_subgroups_and_no_cache(void)
{
   struct agx_device dev;
   init_mock_device(&dev, 4);

   assert(agx_scratch_max_subgroups(&dev) == 128u);

   struct agx_scratch s;
   agx_scratch_init(&dev, &s);
   assert(s.num_cores == 4);

   /* Explicit small subgroup count grows cleanly up to the hardware ceiling. */
   assert(agx_scratch_alloc(&s, 8, 2));
   assert(s.buf != NULL);
   assert((s.buf->flags & AGX_BO_NO_CACHE) != 0);
   assert(s.subgroups == 2);
   assert(s.size_dwords == 8);
   assert(mock.alloc_calls == 1 && mock.free_calls == 0);

   /* Growing without defer_free frees the replaced BO immediately (not cached). */
   assert(agx_scratch_alloc(&s, 32, 8));
   assert(s.subgroups == 8);
   assert(s.size_dwords == 32);
   assert(mock.alloc_calls == 2 && mock.free_calls == 1);
   assert(dev.bo_cache.size == 0);

   /* subgroups == 0 defaults to hardware residency ceiling (128). */
   assert(agx_scratch_alloc(&s, 32, 0));
   assert(s.subgroups == agx_scratch_max_subgroups(&dev));
   assert(mock.alloc_calls == 3 && mock.free_calls == 2);
   assert(dev.bo_cache.size == 0);

   /* Requesting <= current capacity hits the fast path (no new BO). */
   struct agx_bo *cur = s.buf;
   assert(agx_scratch_alloc(&s, 16, 4));
   assert(s.buf == cur);
   assert(mock.alloc_calls == 3 && mock.free_calls == 2);

   agx_scratch_fini(&s);
   assert(mock.free_calls == 3);
   assert(dev.bo_cache.size == 0);

   finish_mock_device(&dev);
}

static void
test_defer_free_and_reap(void)
{
   struct agx_device dev;
   init_mock_device(&dev, 2);

   struct agx_scratch s;
   agx_scratch_init(&dev, &s);
   s.defer_free = true;

   assert(agx_scratch_alloc(&s, 8, 4));
   struct agx_bo *bo1 = s.buf;
   const size_t sz1 = bo1->size;
   assert(mock.alloc_calls == 1 && mock.free_calls == 0);

   /* Growing with defer_free retains bo1 so in-flight GPU jobs cannot fault. */
   assert(agx_scratch_alloc(&s, 32, 4));
   struct agx_bo *bo2 = s.buf;
   const size_t sz2 = bo2->size;
   assert(bo2 != bo1);
   assert(p_atomic_read(&bo1->refcnt) == 1);
   assert(mock.free_calls == 0);

   assert(agx_scratch_alloc(&s, 64, 8));
   struct agx_bo *bo3 = s.buf;
   assert(bo3 != bo2);
   assert(p_atomic_read(&bo1->refcnt) == 1);
   assert(p_atomic_read(&bo2->refcnt) == 1);
   assert(mock.free_calls == 0);

   /* Reaping once idle frees bo1 and bo2 immediately while keeping bo3 live. */
   const size_t reaped = agx_scratch_reap_retired(&s);
   assert(reaped == sz1 + sz2);
   assert(mock.free_calls == 2);
   assert(s.buf == bo3);
   assert(dev.bo_cache.size == 0);

   /* Second reap is a no-op. */
   assert(agx_scratch_reap_retired(&s) == 0);
   assert(mock.free_calls == 2);

   /* Grow once more and verify agx_scratch_fini cleans up both retired and active. */
   assert(agx_scratch_alloc(&s, 128, 8));
   assert(mock.free_calls == 2);
   agx_scratch_fini(&s);
   assert(mock.free_calls == 4);
   assert(dev.bo_cache.size == 0);

   finish_mock_device(&dev);
}

static void
test_idle_trim_and_ensure(void)
{
   struct agx_device dev;
   init_mock_device(&dev, 2);

   struct agx_scratch s;
   agx_scratch_init(&dev, &s);
   s.defer_free = true;

   /* Never-allocated scratch: ensure returns false, trim is a no-op. */
   assert(!agx_scratch_ensure(&s, 10 * SEC_NS));
   assert(agx_scratch_trim(&s) == 0);
   assert(agx_scratch_trim_if_idle(&s, 10 * SEC_NS, 5 * SEC_NS) == 0);

   /* Allocate, then grow to create one retired BO and one active BO. */
   assert(agx_scratch_alloc(&s, 16, 4));
   const size_t retired_sz = s.buf->size;
   assert(agx_scratch_alloc(&s, 64, 8));
   const size_t active_sz = s.buf->size;
   const uint32_t peak_dwords = s.size_dwords;
   const int64_t t0 = s.last_used_ns;
   assert(mock.free_calls == 0);

   /* Before idle_ns elapses: retired BO is reaped, active BO is retained. */
   const size_t freed_early =
      agx_scratch_trim_if_idle(&s, t0 + 1 * SEC_NS, 5 * SEC_NS);
   assert(freed_early == retired_sz);
   assert(mock.free_calls == 1);
   assert(s.buf != NULL);

   /* Once idle_ns elapses: active BO is released back to the OS immediately. */
   const size_t freed_idle =
      agx_scratch_trim_if_idle(&s, t0 + 5 * SEC_NS, 5 * SEC_NS);
   assert(freed_idle == active_sz);
   assert(mock.free_calls == 2);
   assert(s.buf == NULL && s.header == NULL);
   assert(s.size_dwords == 0 && s.subgroups == 0);
   assert(s.saved_size_dwords == peak_dwords && s.saved_subgroups == 8);
   assert(dev.bo_cache.size == 0);

   /* OOM during re-materialization fails cleanly and preserves saved peak. */
   mock.alloc_fail = true;
   assert(!agx_scratch_ensure(&s, t0 + 6 * SEC_NS));
   assert(mock.alloc_failures >= 1);
   assert(s.buf == NULL);
   assert(s.saved_size_dwords == peak_dwords && s.saved_subgroups == 8);
   mock.alloc_fail = false;

   /* Successful ensure restores peak capacity and refreshes last_used_ns. */
   const int64_t t1 = t0 + 7 * SEC_NS;
   assert(agx_scratch_ensure(&s, t1));
   assert(s.buf != NULL && s.buf->va != NULL && s.header != NULL);
   assert(s.size_dwords == peak_dwords && s.subgroups == 8);
   assert(s.last_used_ns == t1);

   /* After another trim, a smaller alloc must still honor saved peak capacity
    * so previously-recorded command buffers remain covered. */
   assert(agx_scratch_trim(&s) == active_sz);
   assert(s.buf == NULL);
   assert(agx_scratch_alloc(&s, 8, 2));
   assert(s.buf != NULL);
   assert(s.size_dwords == peak_dwords && s.subgroups == 8);

   /* NULL safety guards. */
   assert(!agx_scratch_ensure(NULL, t1));
   assert(agx_scratch_reap_retired(NULL) == 0);
   assert(agx_scratch_trim(NULL) == 0);
   assert(agx_scratch_trim_if_idle(NULL, t1, 5 * SEC_NS) == 0);

   agx_scratch_fini(&s);
   assert(mock.free_calls == mock.alloc_calls);
   finish_mock_device(&dev);
}

int
main(void)
{
   test_max_subgroups_and_no_cache();
   test_defer_free_and_reap();
   test_idle_trim_and_ensure();
   return 0;
}
