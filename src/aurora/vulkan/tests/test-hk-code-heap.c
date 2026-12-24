/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Progressive hk_code_heap chunk sizing, low-RAM capping, oversized single-
 * shader fallback, concurrency, and AGX2 device scratch idle trim tests.
 */

#undef NDEBUG

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "hk_device.h"
#include "util/u_atomic.h"

#define KIB(n) ((uint64_t)(n) * 1024ull)
#define MIB(n) ((uint64_t)(n) * 1024ull * 1024ull)
#define GIB(n) ((uint64_t)(n) * 1024ull * 1024ull * 1024ull)
#define SEC_NS INT64_C(1000000000)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *backing;
   size_t requested_size;
   bool freed;
};

static struct fake_bo fake_bos[256];
static uint32_t fake_bo_count;
static uint32_t fake_bo_free_count;
static int fail_create_on_call;
static bool fail_map;
static int64_t fake_now_ns;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
int64_t __wrap_os_time_get_nano(void);

static void
fake_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   (void)dev;
   (void)bo;
   (void)fixed_addr;
   (void)length;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)label;
   const uint32_t idx = p_atomic_fetch_add(&fake_bo_count, 1);
   if (fail_create_on_call < 0 || (int)(idx + 1u) == fail_create_on_call)
      return NULL;

   assert(idx < ARRAY_SIZE(fake_bos));
   struct fake_bo *slot = &fake_bos[idx];
   memset(slot, 0, sizeof(*slot));

   const size_t va_align = align > 4096u ? align : 4096u;
   const uint64_t raw_va = UINT64_C(0x10000000) + ((uint64_t)idx + 1u) * MIB(16);
   slot->va.addr = (raw_va + va_align - 1u) & ~(uint64_t)(va_align - 1u);
   slot->va.size_B = size;
   slot->requested_size = size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = size;
   slot->bo.align = align;
   slot->bo.flags = flags;
   if (!fail_map) {
      slot->backing = calloc(1, size);
      assert(slot->backing != NULL);
      slot->bo._map = slot->backing;
      slot->bo._map_size = size;
   }
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   const int ref = p_atomic_dec_return(&bo->refcnt);
   assert(ref >= 0);
   if (ref == 0) {
      struct fake_bo *slot = container_of(bo, struct fake_bo, bo);
      assert(!slot->freed);
      slot->freed = true;
      free(slot->backing);
      slot->backing = NULL;
      bo->_map = NULL;
      p_atomic_inc(&fake_bo_free_count);
   }
}

int64_t
__wrap_os_time_get_nano(void)
{
   return p_atomic_read(&fake_now_ns);
}

static void
reset_fakes(void)
{
   for (uint32_t i = 0; i < fake_bo_count && i < ARRAY_SIZE(fake_bos); ++i) {
      free(fake_bos[i].backing);
      fake_bos[i].backing = NULL;
   }
   memset(fake_bos, 0, sizeof(fake_bos));
   fake_bo_count = 0;
   fake_bo_free_count = 0;
   fail_create_on_call = 0;
   fail_map = false;
   fake_now_ns = 10 * SEC_NS;
}

static void
test_max_chunk_size_tiers(void)
{
   assert(hk_code_heap_max_chunk_size(0) == KIB(256));
   assert(hk_code_heap_max_chunk_size(GIB(4)) == KIB(256));
   assert(hk_code_heap_max_chunk_size(GIB(8)) == KIB(256));

   assert(hk_code_heap_max_chunk_size(GIB(8) + 1) == KIB(512));
   assert(hk_code_heap_max_chunk_size(GIB(12)) == KIB(512));
   assert(hk_code_heap_max_chunk_size(GIB(16)) == KIB(512));

   assert(hk_code_heap_max_chunk_size(GIB(16) + 1) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(24)) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(36)) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(64)) == MIB(1));
}

static void
test_progressive_growth_high_ram(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(36));

   uint32_t off = 999;
   struct agx_bo *b0 = hk_code_alloc(&dev, 4096, &off);
   assert(b0 != NULL && off == 0);
   assert(b0->size == KIB(128));
   assert((b0->flags & (AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP)) ==
          (AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP));
   assert(p_atomic_read(&b0->refcnt) == 2);

   /* Small follow-up allocations pack into the same 128 KiB chunk, 256 B aligned. */
   struct agx_bo *b1 = hk_code_alloc(&dev, 100, &off);
   assert(b1 == b0 && off == 4096);
   struct agx_bo *b2 = hk_code_alloc(&dev, 64, &off);
   assert(b2 == b0 && off == 4352);
   assert(fake_bo_count == 1);

   /* Overflow 128 KiB -> 256 KiB. */
   struct agx_bo *c1 = hk_code_alloc(&dev, KIB(128), &off);
   assert(c1 != b0 && off == 0);
   assert(c1->size == KIB(256));
   assert(fake_bo_count == 2);

   /* Overflow 256 KiB -> 512 KiB. */
   struct agx_bo *c2 = hk_code_alloc(&dev, KIB(200), &off);
   assert(c2 != c1 && off == 0);
   assert(c2->size == KIB(512));
   assert(fake_bo_count == 3);

   /* Overflow 512 KiB -> 1 MiB. */
   struct agx_bo *c3 = hk_code_alloc(&dev, KIB(400), &off);
   assert(c3 != c2 && off == 0);
   assert(c3->size == MIB(1));
   assert(fake_bo_count == 4);

   /* Overflow 1 MiB -> stays capped at 1 MiB. */
   struct agx_bo *c4 = hk_code_alloc(&dev, KIB(900), &off);
   assert(c4 != c3 && off == 0);
   assert(c4->size == MIB(1));
   assert(fake_bo_count == 5);

   /* Drop all caller refs and tear down heap -> every BO reaches refcnt 0. */
   agx_bo_unreference(&dev.dev, b0);
   agx_bo_unreference(&dev.dev, b1);
   agx_bo_unreference(&dev.dev, b2);
   agx_bo_unreference(&dev.dev, c1);
   agx_bo_unreference(&dev.dev, c2);
   agx_bo_unreference(&dev.dev, c3);
   agx_bo_unreference(&dev.dev, c4);
   assert(fake_bo_free_count == 4); /* c4 still held by dev.code_heap.chunk */

   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == 5);
}

static void
test_low_ram_caps_and_oversized(void)
{
   /* <= 8 GiB: 128 KiB -> 256 KiB -> 256 KiB, with > 256 KiB dedicated fallback. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(8));

      uint32_t off = 1;
      struct agx_bo *a0 = hk_code_alloc(&dev, 4096, &off);
      assert(a0 != NULL && off == 0 && a0->size == KIB(128));

      /* Oversized shader (300 KiB > 256 KiB cap) gets dedicated BO and leaves
       * the active 128 KiB chunk untouched. */
      struct agx_bo *big = hk_code_alloc(&dev, KIB(300), &off);
      assert(big != NULL && big != a0 && off == 0 && big->size == KIB(300));
      assert(p_atomic_read(&big->refcnt) == 1);
      assert(dev.code_heap.chunk == a0);

      /* Next small shader still packs into the existing 128 KiB chunk. */
      struct agx_bo *a1 = hk_code_alloc(&dev, 1024, &off);
      assert(a1 == a0 && off == 4096);

      /* Refills cap at 256 KiB. */
      struct agx_bo *b0 = hk_code_alloc(&dev, KIB(128), &off);
      assert(b0 != a0 && off == 0 && b0->size == KIB(256));
      struct agx_bo *b1 = hk_code_alloc(&dev, KIB(200), &off);
      assert(b1 != b0 && off == 0 && b1->size == KIB(256));

      agx_bo_unreference(&dev.dev, a0);
      agx_bo_unreference(&dev.dev, big);
      agx_bo_unreference(&dev.dev, a1);
      agx_bo_unreference(&dev.dev, b0);
      agx_bo_unreference(&dev.dev, b1);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }

   /* <= 16 GiB: 128 KiB -> 256 KiB -> 512 KiB -> 512 KiB. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(16));

      uint32_t off = 0;
      struct agx_bo *c0 = hk_code_alloc(&dev, KIB(100), &off);
      assert(c0 && c0->size == KIB(128));
      struct agx_bo *c1 = hk_code_alloc(&dev, KIB(100), &off);
      assert(c1 && c1->size == KIB(256));
      struct agx_bo *c2 = hk_code_alloc(&dev, KIB(200), &off);
      assert(c2 && c2->size == KIB(512));
      struct agx_bo *c3 = hk_code_alloc(&dev, KIB(400), &off);
      assert(c3 && c3->size == KIB(512));

      agx_bo_unreference(&dev.dev, c0);
      agx_bo_unreference(&dev.dev, c1);
      agx_bo_unreference(&dev.dev, c2);
      agx_bo_unreference(&dev.dev, c3);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }

   /* Large first shader <= max_chunk steps directly to fitting power-of-two chunk. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(36));

      uint32_t off = 1;
      struct agx_bo *c0 = hk_code_alloc(&dev, KIB(300), &off);
      assert(c0 && off == 0 && c0->size == KIB(512));

      /* Remaining 212 KiB of the 512 KiB chunk serves subsequent uploads. */
      struct agx_bo *c1 = hk_code_alloc(&dev, 4096, &off);
      assert(c1 == c0 && off == KIB(300));

      /* Next refill jumps to 1 MiB. */
      struct agx_bo *c2 = hk_code_alloc(&dev, KIB(300), &off);
      assert(c2 != c0 && off == 0 && c2->size == MIB(1));

      agx_bo_unreference(&dev.dev, c0);
      agx_bo_unreference(&dev.dev, c1);
      agx_bo_unreference(&dev.dev, c2);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }
}

static void
test_alloc_and_map_failure(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   dev.dev.ops.bo_mmap = fake_bo_mmap;
   hk_code_heap_init(&dev.code_heap, GIB(16));

   uint32_t off = 0;
   struct agx_bo *c0 = hk_code_alloc(&dev, 4096, &off);
   assert(c0 != NULL && c0->size == KIB(128));

   /* Chunk refill BO creation failure preserves the existing chunk. */
   fail_create_on_call = 2;
   assert(hk_code_alloc(&dev, KIB(128), &off) == NULL);
   assert(dev.code_heap.chunk == c0);
   fail_create_on_call = 0;

   /* Map failure unrefs the failed BO and preserves the existing chunk. */
   fail_map = true;
   assert(hk_code_alloc(&dev, KIB(128), &off) == NULL);
   assert(dev.code_heap.chunk == c0);
   fail_map = false;

   agx_bo_unreference(&dev.dev, c0);
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == 2); /* c0 + the failed-map BO */
}

struct worker_args {
   struct hk_device *dev;
   unsigned id;
};

static void *
code_heap_worker(void *arg)
{
   struct worker_args *w = arg;
   struct agx_bo *held[32];
   unsigned count = 0;

   for (unsigned i = 0; i < 32; ++i) {
      const size_t sz = (i % 11 == 0) ? KIB(300) : (KIB(16) + (w->id * 37u));
      uint32_t off = UINT32_MAX;
      struct agx_bo *bo = hk_code_alloc(w->dev, sz, &off);
      assert(bo != NULL);
      assert((off & 255u) == 0);
      assert((size_t)off + sz <= bo->size);
      held[count++] = bo;
   }

   for (unsigned i = 0; i < count; ++i)
      agx_bo_unreference(&w->dev->dev, held[i]);

   return NULL;
}

static void
test_concurrent_code_allocs(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(8));

   pthread_t threads[8];
   struct worker_args args[8];
   for (unsigned i = 0; i < 8; ++i) {
      args[i] = (struct worker_args){.dev = &dev, .id = i};
      assert(pthread_create(&threads[i], NULL, code_heap_worker, &args[i]) == 0);
   }
   for (unsigned i = 0; i < 8; ++i)
      assert(pthread_join(threads[i], NULL) == 0);

   hk_code_heap_finish(&dev);
   assert(fake_bo_count > 0);
   assert(fake_bo_free_count == fake_bo_count);
}

static void
test_hk_device_scratch_idle_trim(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G13G;
   dev.dev.params.num_clusters_total = 1;
   dev.dev.params.num_cores_per_cluster = 1;
   dev.dev.params.core_masks[0] = 1;

   simple_mtx_init(&dev.scratch.lock, mtx_plain);
   agx_scratch_init(&dev.dev, &dev.scratch.vs);
   agx_scratch_init(&dev.dev, &dev.scratch.fs);
   agx_scratch_init(&dev.dev, &dev.scratch.cs);
   dev.scratch.vs.defer_free = true;
   dev.scratch.fs.defer_free = true;
   dev.scratch.cs.defer_free = true;

   fake_now_ns = 100 * SEC_NS;
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_VERTEX, 8));
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_FRAGMENT, 16));
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_COMPUTE, 8));
   assert(dev.scratch.vs.buf && dev.scratch.fs.buf && dev.scratch.cs.buf);

   /* Grow CS scratch so one retired BO exists. */
   const size_t cs_old_sz = dev.scratch.cs.buf->size;
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_COMPUTE, 32));
   assert(fake_bo_free_count == 0);

   /* Idle trim before threshold reaps only the retired BO. */
   const size_t early =
      hk_device_trim_scratch_idle(&dev, 102 * SEC_NS, 5 * SEC_NS);
   assert(early == cs_old_sz);
   assert(fake_bo_free_count == 1);
   assert(dev.scratch.vs.buf && dev.scratch.fs.buf && dev.scratch.cs.buf);

   /* Idle trim past threshold frees all three stage scratch BOs. */
   const size_t expected_all = dev.scratch.vs.buf->size +
                               dev.scratch.fs.buf->size +
                               dev.scratch.cs.buf->size;
   const size_t trimmed =
      hk_device_trim_scratch_idle(&dev, 106 * SEC_NS, 5 * SEC_NS);
   assert(trimmed == expected_all);
   assert(!dev.scratch.vs.buf && !dev.scratch.fs.buf && !dev.scratch.cs.buf);
   assert(fake_bo_free_count == 4);

   /* Re-acquiring VA on submit transparently restores the trimmed BO. */
   fake_now_ns = 110 * SEC_NS;
   uint64_t fs_va = 0;
   assert(hk_device_acquire_scratch_va(&dev, MESA_SHADER_FRAGMENT, &fs_va));
   assert(fs_va != 0 && dev.scratch.fs.buf != NULL);
   assert(fs_va == dev.scratch.fs.buf->va->addr);
   assert(!dev.scratch.vs.buf && !dev.scratch.cs.buf);

   /* AGX3 path skips AGX2 scratch trimming cleanly. */
   dev.dev.chip = AGX_CHIP_G17P;
   assert(hk_device_trim_scratch_idle(&dev, 200 * SEC_NS, 5 * SEC_NS) == 0);
   assert(dev.scratch.fs.buf != NULL);

   agx_scratch_fini(&dev.scratch.vs);
   agx_scratch_fini(&dev.scratch.fs);
   agx_scratch_fini(&dev.scratch.cs);
   simple_mtx_destroy(&dev.scratch.lock);
   assert(fake_bo_free_count == fake_bo_count);
}

int
main(void)
{
   test_max_chunk_size_tiers();
   test_progressive_growth_high_ram();
   test_low_ram_caps_and_oversized();
   test_alloc_and_map_failure();
   test_concurrent_code_allocs();
   test_hk_device_scratch_idle_trim();
   return 0;
}
