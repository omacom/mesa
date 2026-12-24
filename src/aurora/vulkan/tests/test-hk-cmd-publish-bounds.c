/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify cached command-buffer upload publication bounds:
 * - Retired and burned main/USC/VDM BOs flush only their written bytes
 *   (used_size), never their full allocated capacity, and recycle cleanly.
 * - Per-BO stream_linked isolation lets unlinked stream_only BOs keep exact
 *   hk_cmd_bo_clean_unlinked_streams() bounds even when another BO holds a
 *   linked stream, while cross-BO jump targets remain conservatively flushed.
 * - Root BOs skip bytes already flushed inline (uploads with dynamic_buffers
 *   holes) and flush only deferred contiguous dirty ranges.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define MAX_FLUSHES 64

struct flush_rec {
   const void *start;
   size_t size;
};

static struct flush_rec flushes[MAX_FLUSHES];
static unsigned flush_count;
static unsigned fence_count;

void __wrap_util_flush_range_no_fence(void *start, size_t size);
void
__wrap_util_flush_range_no_fence(void *start, size_t size)
{
   if (flush_count < MAX_FLUSHES) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
   }
   flush_count++;
}

void __wrap_util_post_flush_fence(void);
void
__wrap_util_post_flush_fence(void)
{
   fence_count++;
}

static void
reset_flushes(void)
{
   flush_count = 0;
   fence_count = 0;
   memset(flushes, 0, sizeof(flushes));
}

static bool
find_flush(const void *start, size_t size)
{
   for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
      if (flushes[i].start == start && flushes[i].size == size)
         return true;
   }
   return false;
}

static bool
any_flush_in(const void *base, size_t len)
{
   const uintptr_t lo = (uintptr_t)base;
   const uintptr_t hi = lo + len;
   for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
      const uintptr_t s = (uintptr_t)flushes[i].start;
      const uintptr_t e = s + flushes[i].size;
      if (s < hi && lo < e)
         return true;
   }
   return false;
}

/* Whether the recorded flushes together cover every byte of [base, base+len). */
static bool
flushes_cover(const void *base, size_t len)
{
   uintptr_t lo = (uintptr_t)base;
   const uintptr_t hi = lo + len;
   bool advanced = true;
   while (lo < hi && advanced) {
      advanced = false;
      for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
         const uintptr_t s = (uintptr_t)flushes[i].start;
         const uintptr_t e = s + flushes[i].size;
         if (s <= lo && lo < e) {
            lo = e;
            advanced = true;
         }
      }
   }
   return lo >= hi;
}

/* Mock agx_bo backend backed by host RAM (no DRM fd needed). */
struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   void *storage;
};

static uint64_t next_fake_va = 0x8000100000ULL;
static unsigned bo_create_count;
static size_t bo_create_bytes;
static unsigned bo_live_count;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   bo_create_count++;
   bo_create_bytes += size;
   bo_live_count++;
   struct fake_bo *fb = calloc(1, sizeof(*fb));
   assert(fb);
   fb->storage = calloc(1, size);
   assert(fb->storage);
   fb->va.addr = next_fake_va;
   fb->va.size_B = size;
   next_fake_va += ALIGN_POT(size, 0x100000ULL);
   fb->bo.dev = dev;
   fb->bo.size = size;
   fb->bo.flags = flags;
   fb->bo.va = &fb->va;
   fb->bo._map = fb->storage;
   fb->bo._map_size = size;
   fb->bo.refcnt = 1;
   return &fb->bo;
}

void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   if (--bo->refcnt == 0) {
      assert(bo_live_count > 0);
      bo_live_count--;
      struct fake_bo *fb = (struct fake_bo *)bo;
      free(fb->storage);
      free(fb);
   }
}

int __wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                       size_t size_B, uint64_t offset_B, uint32_t flags);
int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                   size_t size_B, uint64_t offset_B, uint32_t flags)
{
   (void)dev;
   (void)bo;
   (void)addr;
   (void)size_B;
   (void)offset_B;
   (void)flags;
   return 0;
}

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.vma_lock, mtx_plain);
   simple_mtx_init(&f->dev.vdm.lock, mtx_plain);
   util_vma_heap_init(&f->dev.dev.g17p_vdm_alias_heap, AGX_G17P_VDM_ALIAS_BASE,
                      0x1000000ULL);
   for (unsigned c = 0; c < HK_CMD_SLAB_COUNT; ++c) {
      list_inithead(&f->dev.vdm.slabs[c]);
      list_inithead(&f->dev.vdm.full[c]);
   }
   hk_cmd_pending_init(&f->dev);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
}

static void
fixture_fini(struct fixture *f)
{
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_MAIN, &f->cmd.uploader.main.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_USC, &f->cmd.uploader.usc.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_ROOT, &f->cmd.uploader.root.bos);
   list_for_each_entry_safe(struct hk_vdm_allocation, a, &f->cmd.vdm_allocations,
                            link) {
      list_del(&a->link);
      hk_cmd_pool_free_vdm_span(&f->pool, a);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   /* Drain pool caches before tearing down slabs. */
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_for_each_entry_safe(struct hk_cmd_bo, bo, &f->pool.free_bos[t], link) {
         list_del(&bo->link);
         agx_bo_unreference(&f->dev.dev, bo->bo);
         vk_free(&f->dev.vk.alloc, bo);
      }
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b) {
         list_for_each_entry_safe(struct hk_cmd_bo, bo,
                                  &f->pool.free_spans[t][b], link) {
            list_del(&bo->link);
            hk_device_free_span(&f->dev, bo->span);
            vk_free(&f->dev.vk.alloc, bo);
         }
      }
   }
   list_for_each_entry_safe(struct hk_vdm_allocation, a,
                            &f->pool.free_vdm_spans, link) {
      list_del(&a->link);
      hk_device_free_span(&f->dev, a);
   }
   hk_device_finish_vdm_slabs(&f->dev);
   util_vma_heap_finish(&f->dev.dev.g17p_vdm_alias_heap);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.vdm.lock);
   simple_mtx_destroy(&f->dev.dev.vma_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
}

/* 1. Retired BOs, burned BOs, and current BOs flush exact written bytes;
 *    recycling clears used_size / dirty / stream flags. */
static void
test_retired_and_burned_bo_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* First allocation > HK_CMD_SPAN_SIZE (16 KiB) takes a full 128 KiB BO. */
   struct agx_ptr p1 = hk_pool_alloc(&f.cmd, 20000, 16);
   assert(p1.cpu);
   struct hk_cmd_bo *bo1 = f.cmd.uploader.main.current_bo;
   assert(bo1 && bo1->size == HK_CMD_BO_SIZE);

   /* Large allocation (112 KiB): remaining in bo1 is ~108 KiB > (128 KiB - 112 KiB = 16 KiB),
    * so bo2 is burned for this single upload while bo1 stays current. */
   const uint32_t burned_size = 112 * 1024;
   struct agx_ptr p2 = hk_pool_alloc(&f.cmd, burned_size, 16);
   assert(p2.cpu);
   assert(f.cmd.uploader.main.current_bo == bo1);
   struct hk_cmd_bo *bo2 =
      list_last_entry(&f.cmd.uploader.main.bos, struct hk_cmd_bo, link);
   assert(bo2 != bo1 && bo2->map == p2.cpu && bo2->used_size == burned_size);

   /* Bump bo1 to 40 KiB, then allocate 96 KiB -> doesn't fit in bo1 (~88 KiB left),
    * and new bo3 has 32 KiB left < 88 KiB? Wait: 96 KiB > 88 KiB, so first bump
    * bo1 past 64 KiB (to 70 KiB) so bo1 has ~58 KiB left, then alloc 60 KiB:
    * bo3 has 68 KiB left > 58 KiB, retiring bo1 and making bo3 current. */
   assert(hk_pool_alloc(&f.cmd, 50000, 16).cpu);
   const uint32_t bo1_written = f.cmd.uploader.main.offset;
   assert(bo1_written == 70000);

   const uint32_t bo3_written = 62000;
   struct agx_ptr p3 = hk_pool_alloc(&f.cmd, bo3_written, 16);
   assert(p3.cpu);
   struct hk_cmd_bo *bo3 = f.cmd.uploader.main.current_bo;
   assert(bo3 != bo1 && bo3 != bo2);
   assert(bo1->used_size == bo1_written);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 3);
   assert(find_flush(bo1->map, bo1_written));
   assert(find_flush(bo2->map, burned_size));
   assert(find_flush(bo3->map, bo3_written));

   /* Recycle all three BOs and confirm used_size/flags reset to 0. */
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &f.cmd.uploader.main.bos);
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_cmd_bo *recycled = NULL;
      assert(hk_cmd_pool_alloc_bo(&f.pool, HK_CMD_BO_MAIN, &recycled) ==
             VK_SUCCESS);
      assert(recycled->used_size == 0);
      assert(recycled->dirty_start == 0 && recycled->dirty_end == 0);
      assert(!recycled->stream_only && !recycled->stream_linked);
      list_addtail(&recycled->link, &f.cmd.uploader.main.bos);
   }

   fixture_fini(&f);
   printf("PASS test_retired_and_burned_bo_bounds\n");
}

/* 2. Retired VDM spans flush exact written bytes even if g17p_vdm_last_allocation
 *    was shifted to an older span, and recycle cleanly. */
static void
test_retired_vdm_span_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   struct agx_ptr v1 = hk_pool_vdm_primary_alloc(&f.cmd, 512, 16);
   assert(v1.cpu);
   struct hk_vdm_allocation *alloc1 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc1 && alloc1->size == HK_G17P_VDM_UPLOAD_CHUNK_SIZE);

   /* Request 4000 B -> does not fit in remaining 3584 B of alloc1; retires alloc1
    * at used_size = 512 and opens alloc2 with offset = 4000. */
   struct agx_ptr v2 = hk_pool_vdm_primary_alloc(&f.cmd, 4000, 16);
   assert(v2.cpu);
   struct hk_vdm_allocation *alloc2 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc2 && alloc2 != alloc1);
   assert(alloc1->used_size == 512);

   /* Simulate hk_g17p_vdm_alias() shifting g17p_vdm_last_allocation back to alloc1. */
   f.cmd.g17p_vdm_last_allocation = alloc1;

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 2);
   assert(find_flush(v1.cpu, 512));
   assert(find_flush(v2.cpu, 4000));

   /* Recycle VDM spans and confirm used_size resets to 0. */
   list_del(&alloc1->link);
   hk_cmd_pool_free_vdm_span(&f.pool, alloc1);
   struct agx_ptr r_ptr = {0};
   struct hk_vdm_allocation *recycled = NULL;
   assert(hk_cmd_pool_alloc_vdm_span(&f.pool, HK_G17P_VDM_UPLOAD_CHUNK_SIZE,
                                     HK_G17P_VDM_UPLOAD_CHUNK_SIZE, &r_ptr,
                                     &recycled) == VK_SUCCESS);
   assert(recycled == alloc1);
   assert(recycled->used_size == 0);
   list_addtail(&recycled->link, &f.cmd.vdm_allocations);

   fixture_fini(&f);
   printf("PASS test_retired_vdm_span_bounds\n");
}

/* 3. Per-BO stream_linked isolation: one linked stream BO does not disable
 *    exact unlinked-stream cleaning on other stream_only BOs, and cross-BO
 *    CDM jump targets still get marked stream_linked so they are never skipped. */
static void
test_per_bo_stream_linked_isolation(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Stream BO A (64 KiB stream span): allocate a 16 KiB CDM stream root
    * and fill remaining slots so s2 lands in stream_only BO B. */
   const uint32_t root_sz = hk_cs_root_size(AGX_CHIP_G17P, true);
   assert(root_sz == HK_M5_CDM_ROOT_SIZE);
   assert(hk_cs_root_size(AGX_CHIP_G16G, true) == HK_M5_CDM_ROOT_SIZE);
   assert(hk_cs_space_fits(root_sz, HK_GFX_DRAW_RESERVATION, 16));
   struct agx_ptr s1_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s1_ptr.cpu);
   struct hk_cmd_bo *bo_a = f.cmd.uploader.streams.current_bo;
   assert(bo_a && bo_a->stream_only && !bo_a->stream_linked);
   struct hk_cs *cs1 = hk_cs_create_at(&f.cmd, true, s1_ptr);
   assert(cs1);
   list_addtail(&cs1->node, &f.cmd.control_streams);
   cs1->current = (uint8_t *)cs1->start + 128;
   while (f.cmd.uploader.streams.capacity - f.cmd.uploader.streams.offset >= root_sz) {
      struct agx_ptr filler = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
      assert(filler.cpu);
   }
   const uint32_t bo_a_used = f.cmd.uploader.streams.offset;

   /* Allocate a stream root in a second stream_only BO B. */
   struct agx_ptr s2_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s2_ptr.cpu);
   struct hk_cmd_bo *bo_b = f.cmd.uploader.streams.current_bo;
   assert(bo_b && bo_b != bo_a && bo_b->stream_only && !bo_b->stream_linked);
   struct hk_cs *cs2 = hk_cs_create_at(&f.cmd, true, s2_ptr);
   assert(cs2);
   list_addtail(&cs2->node, &f.cmd.control_streams);
   cs2->current = (uint8_t *)cs2->start + 256;

   /* Fill remaining slots of BO B naturally, then allocate a third stream_only
    * BO C to act as a cross-BO CDM jump target whose hk_cs is removed from
    * control_streams (simulating a linked hk_cs_merge_cdm_until). */
   while (f.cmd.uploader.streams.capacity - f.cmd.uploader.streams.offset >= root_sz) {
      struct agx_ptr filler = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
      assert(filler.cpu);
   }
   const uint32_t bo_b_used = f.cmd.uploader.streams.offset;
   struct agx_ptr s3_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s3_ptr.cpu);
   struct hk_cmd_bo *bo_c = f.cmd.uploader.streams.current_bo;
   assert(bo_c && bo_c != bo_b && bo_c->stream_only && !bo_c->stream_linked);
   assert(bo_b->used_size == bo_b_used);

   /* Emit a real CDM jump from cs1 (in BO A) to s3_ptr.gpu (in BO C). */
   void *jump_end = hk_cmd_buffer_emit_cs_jump(&f.cmd, cs1->current, s3_ptr.gpu,
                                               false);
   assert(jump_end != cs1->current);
   cs1->current = jump_end;
   cs1->stream_linked = true;
   assert(bo_a->stream_linked);
   assert(bo_c->stream_linked);
   assert(!bo_b->stream_linked);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   /* BO A (linked) flushes its used_size (bo_a_used);
    * BO B (unlinked!) flushes ONLY 256 bytes (exact written extent);
    * BO C (jump target, no hk_cs in control_streams) flushes its used_size (root_sz). */
   assert(flush_count == 3);
   assert(find_flush(bo_a->map, bo_a_used));
   assert(find_flush(cs2->start, 256));
   assert(find_flush(bo_c->map, root_sz));

   fixture_fini(&f);
   printf("PASS test_per_bo_stream_linked_isolation\n");
}

/* 4. Root BOs defer cleaning for both hole and contiguous uploads onto each
 *    BO's [dirty_start, dirty_end) slice and do not re-flush already-published
 *    root BOs. */
static void
test_root_bo_inline_vs_deferred_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   const size_t full_root = sizeof(struct hk_root_descriptor_table);
   struct hk_shader small_cs = {0};
   small_cs.root_descriptor_size = 128;

   /* Root BO #1: sparse hole upload (dynamic_buffer_end == 0) defers onto
    * root_bo1 without issuing inline flushes. */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = 0;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r1 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r1 != 0);
   struct hk_cmd_bo *root_bo1 = f.cmd.uploader.root.current_bo;
   assert(root_bo1);
   const uint32_t off0 = (uint32_t)(r1 - root_bo1->addr);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo1->dirty_start == off0 &&
          root_bo1->dirty_end == off0 + full_root);

   /* Publishing flushes [off0, off0 + full_root) once and clears dirty state. */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(flush_count == 1);
   assert(fence_count == 1);
   assert(find_flush((const uint8_t *)root_bo1->map + off0, full_root));
   assert(root_bo1->dirty_start == 0 && root_bo1->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   /* Force Root BO #2, then mix hole + small contiguous + hole uploads:
    * all three defer and coalesce into a single linear clean on Root BO #2,
    * while already-published Root BO #1 receives 0 flushes. */
   f.cmd.uploader.root.offset = f.cmd.uploader.root.capacity;
   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2a = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r2a != 0);
   struct hk_cmd_bo *root_bo2 = f.cmd.uploader.root.current_bo;
   assert(root_bo2 && root_bo2 != root_bo1);
   const uint32_t off2a = (uint32_t)(r2a - root_bo2->addr);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo2->dirty_start == off2a &&
          root_bo2->dirty_end == off2a + full_root);

   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2b = hk_cmd_buffer_upload_compute_root(&f.cmd, &small_cs);
   assert(r2b != 0);
   assert(flush_count == 0);
   const uint32_t off2b = (uint32_t)(r2b - root_bo2->addr);
   assert(off2b >= off2a + full_root);
   assert(root_bo2->dirty_start == off2a &&
          root_bo2->dirty_end == off2b + 128);

   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2c = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r2c != 0);
   assert(flush_count == 0);
   const uint32_t off2c = (uint32_t)(r2c - root_bo2->addr);
   assert(off2c >= off2b + 128);
   assert(root_bo2->dirty_start == off2a &&
          root_bo2->dirty_end == off2c + full_root);

   /* Publish: Root BO #1 gets 0 flushes; Root BO #2 flushes [off2a, off2c + full_root). */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(!any_flush_in(root_bo1->map, root_bo1->size));
   assert(find_flush((const uint8_t *)root_bo2->map + off2a,
                     (off2c + full_root) - off2a));
   assert(root_bo2->dirty_start == 0 && root_bo2->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_root_bo_inline_vs_deferred_bounds\n");
}

/* 5. Root BO hole deferral: sparse dynamic_buffers holes (both <= 256 B and
 *    > 256 B) all defer cleaning via hk_cmd_bo_mark_dirty(root_bo, rel_off,
 *    root_size) and coalesce into one linear flush at publish. */
static void
test_root_bo_small_hole_deferred_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   const size_t full_root = sizeof(struct hk_root_descriptor_table);
   const size_t dyn_elem = sizeof(f.cmd.state.cs.descriptors.root.dynamic_buffers[0]);
   assert(dyn_elem == 16);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 16 -> hole_B == 256 (deferred). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 16;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r_256 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_256 != 0);
   struct hk_cmd_bo *root_bo = f.cmd.uploader.root.current_bo;
   assert(root_bo);
   const uint32_t off_256 = (uint32_t)(r_256 - root_bo->addr);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_256 + full_root);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS -> hole_B == 0 (deferred, coalesces). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS;
   f.cmd.state.cs.descriptors.generation = 2;
   uint64_t r_0 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_0 != 0);
   assert(f.cmd.uploader.root.current_bo == root_bo);
   const uint32_t off_0 = (uint32_t)(r_0 - root_bo->addr);
   assert(flush_count == 0);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_0 + full_root);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 17 -> hole_B == 272 > 256
    * (also defers and coalesces into the same linear dirty span). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 17;
   f.cmd.state.cs.descriptors.generation = 3;
   uint64_t r_272 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_272 != 0);
   assert(f.cmd.uploader.root.current_bo == root_bo);
   const uint32_t off_272 = (uint32_t)(r_272 - root_bo->addr);
   assert(flush_count == 0);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_272 + full_root);

   /* Publish cleans the coalesced [off_256, off_272 + full_root) span once. */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(find_flush((const uint8_t *)root_bo->map + off_256,
                     off_272 + full_root - off_256));
   assert(root_bo->dirty_start == 0 && root_bo->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_root_bo_small_hole_deferred_bounds\n");
}

/* 6. Stack-buffer VDM_STREAM_LINK packing (hk_draw_indirect_count_vdm_truncate)
 *    + hk_cmd_buffer_mark_stream_linked_gpu(patch_addr) marks the patch site's
 *    stream_only BO as stream_linked so cache publication flushes its full
 *    used_size rather than taking the unlinked shortcut. */
static void
test_stack_vdm_jump_marks_patch_bo_linked(void)
{
   struct fixture f;
   fixture_init(&f);

   const uint32_t root_sz = hk_cs_root_size(AGX_CHIP_G17P, false);
   struct agx_ptr s1_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s1_ptr.cpu);
   struct hk_cmd_bo *bo_patch = f.cmd.uploader.streams.current_bo;
   assert(bo_patch && bo_patch->stream_only && !bo_patch->stream_linked);

   struct hk_cs *cs = hk_cs_create_at(&f.cmd, false, s1_ptr);
   assert(cs);
   list_addtail(&cs->node, &f.cmd.control_streams);
   cs->current = (uint8_t *)cs->start + 512;

   /* Allocate a second non-stream_only target in uploader.main so
    * hk_cmd_buffer_emit_cs_jump() on a stack buffer cannot mark bo_patch
    * through either current or raw_target. */
   struct agx_ptr target = hk_pool_alloc(&f.cmd, 256, 64);
   assert(target.cpu);

   uint32_t skip_words[2] = {0, 0};
   void *end = hk_cmd_buffer_emit_cs_jump(&f.cmd, skip_words, target.gpu, true);
   assert((uint8_t *)end == (uint8_t *)skip_words + sizeof(skip_words));
   assert(!bo_patch->stream_linked);

   /* Leave the CS unlinked in both cases. Otherwise publication marks its
    * start BO independently and masks a missing patch-site mark.
    */
   assert(!cs->stream_linked);
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(find_flush(cs->start, 512));
   assert(!find_flush(bo_patch->map, root_sz));

   hk_cmd_buffer_mark_stream_linked_gpu(&f.cmd, s1_ptr.gpu + 128);
   assert(bo_patch->stream_linked);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(find_flush(bo_patch->map, root_sz));
   assert(!find_flush(cs->start, 512));

   fixture_fini(&f);
   printf("PASS test_stack_vdm_jump_marks_patch_bo_linked\n");
}

static void
test_g18g_cached_cmd_memory_and_uploaders(void)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G18G;

   assert(hk_g17p_cached_cmd_memory(&f.dev.dev));

   /* Control-stream roots allocate from uploader.streams (stream_only BO). */
   struct agx_ptr s_ptr = hk_pool_cs_alloc(&f.cmd, 4096, 1024);
   assert(s_ptr.cpu != NULL && s_ptr.gpu != 0);
   struct hk_cmd_bo *s_bo = f.cmd.uploader.streams.current_bo;
   assert(s_bo && s_bo->stream_only && !s_bo->stream_linked);
   assert(f.cmd.uploader.main.current_bo == NULL);

   /* Root descriptor tables allocate from CPU-cached uploader.root and reuse
    * identical uploads without allocating a second root. */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r1 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r1 != 0);
   struct hk_cmd_bo *root_bo = f.cmd.uploader.root.current_bo;
   assert(root_bo != NULL && f.cmd.uploader.root.cpu_cached);
   assert(f.cmd.uploader.root.needs_clean);
   assert(flush_count == 0);

   uint64_t r2 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r2 == r1);

   /* Sparse dynamic_buffers holes (both small and > 256 B) all defer cache
    * cleaning onto root_bo so adjacent uploads clean linearly once at publish
    * instead of issuing per-draw inline flushes. */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 16;
   f.cmd.state.cs.descriptors.generation = 2;
   uint64_t r_256 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_256 != 0 && flush_count == 0);
   const uint32_t dirty_end_256 = root_bo->dirty_end;

   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 17;
   f.cmd.state.cs.descriptors.generation = 3;
   uint64_t r_272 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_272 != 0 && flush_count == 0);
   assert(root_bo->dirty_end > dirty_end_256);
   const uint32_t dirty_end_272 = root_bo->dirty_end;

   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = 0;
   f.cmd.state.cs.descriptors.generation = 4;
   uint64_t r_0 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_0 != 0 && flush_count == 0);
   assert(root_bo->dirty_end > dirty_end_272);

   /* Trimmed compute root with push constants skips copying the unused
    * union.draw gap and defers cache cleaning on root_bo so both written spans
    * ([0, cs_end_B) and [push_off_B, head_B)) are cleaned linearly at publish;
    * reuse compares only those two spans without reading the gap. */
   struct hk_shader push_cs = {0};
   const size_t push_off_B = hk_root_descriptor_offset(push);
   push_cs.root_descriptor_size = (uint32_t)(push_off_B + 16);
   reset_flushes();
   f.cmd.state.cs.descriptors.root.push[0] = 0x5a;
   f.cmd.state.cs.descriptors.generation = 5;
   uint64_t r_push1 = hk_cmd_buffer_upload_compute_root(&f.cmd, &push_cs);
   assert(r_push1 != 0 && flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   const uint32_t off_push1 = (uint32_t)(r_push1 - root_bo->addr);
   assert(root_bo->dirty_start <= off_push1);
   assert(root_bo->dirty_end == off_push1 + push_cs.root_descriptor_size);

   /* Reuse hits when cs + push match, even if unwritten gap differs. */
   reset_flushes();
   uint64_t r_push2 = hk_cmd_buffer_upload_compute_root(&f.cmd, &push_cs);
   assert(r_push2 == r_push1 && flush_count == 0);

   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(find_flush(root_bo->map, off_push1 + push_cs.root_descriptor_size));
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_g18g_cached_cmd_memory_and_uploaders\n");
}

/* 8. AGX2 (G13/G14) write-combined slab-span sub-allocation (#2647):
 *    Small recordings share 16 KiB spans from WC slabs (MAIN without
 *    AGX_BO_WRITEBACK, USC with AGX_BO_LOW_VA only) with zero cache flushes,
 *    while >16 KiB allocations still take full 128 KiB BOs and HK_CMD_BO_ROOT
 *    retains AGX_BO_WRITEBACK when slabs are uncached. */
static void
test_agx2_wc_cmd_spans_for_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = chip;
   f.dev.dev.chip = chip;
   assert(!hk_g17p_cached_cmd_memory(&f.dev.dev));

   const unsigned live_before = bo_live_count;
   bo_create_count = 0;
   bo_create_bytes = 0;

   struct hk_cmd_buffer cmds[16];
   memset(cmds, 0, sizeof(cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      cmds[i].vk.base.device = &f.dev.vk;
      cmds[i].vk.pool = &f.pool.vk;
      list_inithead(&cmds[i].uploader.main.bos);
      list_inithead(&cmds[i].uploader.usc.bos);
      list_inithead(&cmds[i].uploader.root.bos);
      list_inithead(&cmds[i].vdm_allocations);
      list_inithead(&cmds[i].control_streams);

      struct agx_ptr pm = hk_pool_alloc(&cmds[i], 512, 16);
      struct agx_ptr pu = hk_pool_usc_alloc(&cmds[i], 512, 16);
      assert(pm.cpu && pm.gpu);
      assert(pu.cpu && pu.gpu);

      struct hk_cmd_bo *mbo = cmds[i].uploader.main.current_bo;
      struct hk_cmd_bo *ubo = cmds[i].uploader.usc.current_bo;
      assert(mbo && mbo->span != NULL && mbo->size == HK_CMD_SPAN_SIZE);
      assert(ubo && ubo->span != NULL && ubo->size == HK_CMD_SPAN_SIZE);
      assert((mbo->bo->flags & (AGX_BO_WRITEBACK | AGX_BO_LOW_VA)) == 0);
      assert((ubo->bo->flags & AGX_BO_WRITEBACK) == 0);
      assert((ubo->bo->flags & AGX_BO_LOW_VA) != 0);
      assert(!cmds[i].uploader.main.cpu_cached);
      assert(!cmds[i].uploader.usc.cpu_cached);

      reset_flushes();
      assert(!hk_cmd_buffer_publish_cached_uploads(&cmds[i]));
      assert(flush_count == 0 && fence_count == 0);
   }

   /* 16 MAIN + 16 USC spans pack into 2 slabs per class (128 KiB + 256 KiB):
    * 4 BOs / 768 KiB total instead of 32 whole 128 KiB BOs (4 MiB). */
   assert(bo_create_count == 4);
   assert(bo_create_bytes == 2 * (HK_CMD_BO_SIZE + 2 * HK_CMD_BO_SIZE));

   /* First 8 spans share slab #1 with distinct 16 KiB-aligned GPU addresses. */
   struct agx_bo *first_main_slab = cmds[0].uploader.main.current_bo->bo;
   struct agx_bo *first_usc_slab = cmds[0].uploader.usc.current_bo->bo;
   for (unsigned i = 1; i < 8; ++i) {
      assert(cmds[i].uploader.main.current_bo->bo == first_main_slab);
      assert(cmds[i].uploader.usc.current_bo->bo == first_usc_slab);
      assert((cmds[i].uploader.main.current_bo->addr & (HK_CMD_SPAN_SIZE - 1)) == 0);
      assert(cmds[i].uploader.main.current_bo->addr !=
             cmds[i - 1].uploader.main.current_bo->addr);
   }

   /* Overflowing a 16 KiB span rolls over to a full 128 KiB WC BO. */
   struct agx_ptr overflow = hk_pool_alloc(&cmds[0], 20000, 16);
   assert(overflow.cpu && overflow.gpu);
   struct hk_cmd_bo *ov_bo = cmds[0].uploader.main.current_bo;
   assert(ov_bo && ov_bo->span == NULL && ov_bo->size == HK_CMD_BO_SIZE);
   assert((ov_bo->bo->flags & AGX_BO_WRITEBACK) == 0);

   /* Return all recordings to pool and verify zero-alloc span reuse. */
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[i].uploader.main.bos);
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[i].uploader.usc.bos);
   }
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_USC][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_bos[HK_CMD_BO_MAIN] == 1);

   /* First allocation > 16 KiB on an empty uploader takes a full 128 KiB BO. */
   struct agx_ptr big = hk_pool_alloc(&f.cmd, 20000, 16);
   assert(big.cpu && f.cmd.uploader.main.current_bo->span == NULL);
   assert(f.cmd.uploader.main.current_bo->size == HK_CMD_BO_SIZE);

   /* Recycled spans satisfy new small recordings with zero new BOs. */
   const unsigned creates_before_reuse = bo_create_count;
   memset(&cmds[0].uploader, 0, sizeof(cmds[0].uploader));
   list_inithead(&cmds[0].uploader.main.bos);
   list_inithead(&cmds[0].uploader.usc.bos);
   list_inithead(&cmds[0].uploader.root.bos);
   assert(hk_pool_alloc(&cmds[0], 256, 16).cpu);
   assert(hk_pool_usc_alloc(&cmds[0], 256, 16).cpu);
   assert(bo_create_count == creates_before_reuse);
   assert(cmds[0].uploader.main.current_bo->span != NULL);
   assert(cmds[0].uploader.usc.current_bo->span != NULL);
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[0].uploader.main.bos);
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[0].uploader.usc.bos);

   /* HK_CMD_BO_ROOT always requires AGX_BO_WRITEBACK and must not sub-allocate
    * from an uncached HK_CMD_SLAB_MAIN slab. */
   bool root_cached = false;
   struct agx_ptr pr = hk_pool_alloc_from_cached(
      &f.cmd, &f.cmd.uploader.root, 256, 16, HK_CMD_BO_ROOT, &root_cached);
   assert(pr.cpu && pr.gpu && root_cached);
   struct hk_cmd_bo *rbo = f.cmd.uploader.root.current_bo;
   assert(rbo && rbo->span == NULL && rbo->size == HK_CMD_BO_SIZE);
   assert((rbo->bo->flags & AGX_BO_WRITEBACK) != 0);

   fixture_fini(&f);
   assert(bo_live_count == live_before);
}

static void
test_agx2_wc_cmd_spans(void)
{
   test_agx2_wc_cmd_spans_for_chip(AGX_CHIP_G13G);
   test_agx2_wc_cmd_spans_for_chip(AGX_CHIP_G14G);
   printf("PASS test_agx2_wc_cmd_spans\n");
}

/* 9. AGX2 control-stream roots allocate from uploader.streams (64 KiB WC
 *    stream spans) at 16 KiB each, packing up to four streams per recording
 *    with zero 128 KiB whole BOs, and link cleanly when a pass outgrows its
 *    16 KiB root. */
static void
test_agx2_stream_spans_for_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = chip;
   f.dev.dev.chip = chip;

   assert(hk_cs_root_size(chip, false) == HK_AGX2_CS_ROOT_SIZE);
   assert(hk_cs_root_size(chip, true) == HK_AGX2_CS_ROOT_SIZE);
   assert(hk_cs_space_fits(HK_AGX2_CS_ROOT_SIZE, HK_GFX_DRAW_RESERVATION,
                           AGX_VDM_STREAM_LINK_LENGTH));
   assert(hk_cs_space_fits(HK_AGX2_CS_ROOT_SIZE, 0x2000,
                           AGX_CDM_STREAM_LINK_LENGTH));

   const unsigned live_before = bo_live_count;
   bo_create_count = 0;
   bo_create_bytes = 0;

   struct hk_cmd_buffer cmds[16];
   memset(cmds, 0, sizeof(cmds));
   struct hk_cs *first_vdm = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      cmds[i].vk.base.device = &f.dev.vk;
      cmds[i].vk.pool = &f.pool.vk;
      list_inithead(&cmds[i].uploader.main.bos);
      list_inithead(&cmds[i].uploader.usc.bos);
      list_inithead(&cmds[i].uploader.root.bos);
      list_inithead(&cmds[i].vdm_allocations);
      list_inithead(&cmds[i].control_streams);

      /* Typical small recording: MAIN + USC upload + up to 4 CS roots. */
      assert(hk_pool_alloc(&cmds[i], 512, 16).cpu);
      assert(hk_pool_usc_alloc(&cmds[i], 512, 16).cpu);

      struct hk_cmd_bo *mbo = cmds[i].uploader.main.current_bo;
      struct hk_cmd_bo *ubo = cmds[i].uploader.usc.current_bo;
      assert(mbo && mbo->span != NULL && mbo->size == HK_CMD_SPAN_SIZE);
      assert(ubo && ubo->span != NULL && ubo->size == HK_CMD_SPAN_SIZE);

      struct hk_cmd_bo *sbo = NULL;
      for (unsigned s = 0; s < 4; ++s) {
         struct hk_cs *cs = hk_cs_create(&cmds[i], (s & 1) != 0);
         assert(cs != NULL);
         assert(cs->root_size == HK_AGX2_CS_ROOT_SIZE);
         assert((cs->addr & 1023) == 0);
         list_addtail(&cs->node, &cmds[i].control_streams);
         if (i == 0 && s == 0)
            first_vdm = cs;

         if (s == 0) {
            sbo = cmds[i].uploader.streams.current_bo;
            assert(sbo && sbo != mbo && sbo->span != NULL);
            assert(sbo->size == HK_CMD_STREAM_SPAN_SIZE);
            assert(sbo->stream_only && !sbo->stream_linked);
            assert((sbo->bo->flags & AGX_BO_WRITEBACK) == 0);
         } else {
            /* All four 16 KiB roots share the single 64 KiB stream span. */
            assert(cmds[i].uploader.streams.current_bo == sbo);
         }
      }
      assert(cmds[i].uploader.streams.offset == HK_CMD_STREAM_SPAN_SIZE);
      /* MAIN span was never evicted or overflowed by CS roots. */
      assert(cmds[i].uploader.main.current_bo == mbo);
      assert(cmds[i].uploader.main.offset == 512);
   }

   /* Zero whole 128 KiB BOs were allocated for any of the 16 recordings:
    * every MAIN BO on every cmd is a slab span (1 SMALL + 1 STREAM = 2). */
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      unsigned n_small = 0, n_stream = 0;
      list_for_each_entry(struct hk_cmd_bo, bo, &cmds[i].uploader.main.bos,
                          link) {
         assert(bo->span != NULL);
         if (bo->size == HK_CMD_SPAN_SIZE)
            n_small++;
         else if (bo->size == HK_CMD_STREAM_SPAN_SIZE)
            n_stream++;
         else
            assert(!"unexpected BO size");
      }
      assert(n_small == 1 && n_stream == 1);
   }

   /* Outgrowing a 16 KiB AGX2 root links cleanly to a 64 KiB continuation. */
   assert(first_vdm && !first_vdm->stream_linked);
   first_vdm->current =
      (uint8_t *)first_vdm->end - HK_GFX_DRAW_RESERVATION - HK_CS_SPACE_PADDING;
   hk_ensure_cs_has_space(&cmds[0], first_vdm, HK_GFX_DRAW_RESERVATION);
   assert(!vk_command_buffer_has_error(&cmds[0].vk));
   assert(first_vdm->stream_linked);
   assert((size_t)((uint8_t *)first_vdm->end - (uint8_t *)first_vdm->current) ==
          65536u);

   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      list_for_each_entry_safe(struct hk_cs, cs, &cmds[i].control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[i].uploader.main.bos);
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[i].uploader.usc.bos);
   }
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_STREAM] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_USC][HK_CMD_SPAN_BUCKET_SMALL] == 16);

   fixture_fini(&f);
   assert(bo_live_count == live_before);
}

static void
test_agx2_stream_spans(void)
{
   test_agx2_stream_spans_for_chip(AGX_CHIP_G13G);
   test_agx2_stream_spans_for_chip(AGX_CHIP_G14G);
   printf("PASS test_agx2_stream_spans\n");
}

/* 10. Deferred cache clean for trimmed compute roots (skip_draw_gap):
 *     instead of issuing two synchronous inline flushes per compute dispatch,
 *     mark both written spans ([0, cs_end_B) and [push_off_B, head_B)) dirty
 *     on root_bo and set uploader.root.needs_clean so adjacent compute roots
 *     coalesce into one linear flush at publish. */
static void
test_skip_draw_gap_deferred_compute_root(void)
{
   struct fixture f;
   fixture_init(&f);

   const size_t cs_end_B =
      hk_root_descriptor_offset(cs) +
      sizeof(f.cmd.state.cs.descriptors.root.cs);
   const size_t push_off_B = hk_root_descriptor_offset(push);
   assert(cs_end_B < push_off_B);

   struct hk_shader push_cs = {0};
   const size_t head_B = push_off_B + 32;
   push_cs.root_descriptor_size = (uint32_t)head_B;

   /* First skip_draw_gap compute root: 0 inline flushes, needs_clean set,
    * dirty span covers [rel_off, rel_off + head_B) (both written spans). */
   reset_flushes();
   f.cmd.state.cs.descriptors.root.push[0] = 0x11;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r1 = hk_cmd_buffer_upload_compute_root(&f.cmd, &push_cs);
   assert(r1 != 0);
   struct hk_cmd_bo *root_bo = f.cmd.uploader.root.current_bo;
   assert(root_bo != NULL);
   const uint32_t off1 = (uint32_t)(r1 - root_bo->addr);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo->dirty_start == off1);
   assert(root_bo->dirty_end == off1 + head_B);
   assert(root_bo->dirty_start <= off1 && root_bo->dirty_end >= off1 + cs_end_B);
   assert(root_bo->dirty_start <= off1 + push_off_B &&
          root_bo->dirty_end >= off1 + head_B);

   /* Dirty the unwritten union.draw gap in the uploaded copy: reuse must still
    * match on the two written spans without flushing. */
   ((uint8_t *)root_bo->map)[off1 + cs_end_B] ^= 0xff;
   reset_flushes();
   uint64_t r1_reuse = hk_cmd_buffer_upload_compute_root(&f.cmd, &push_cs);
   assert(r1_reuse == r1 && flush_count == 0);

   /* Second distinct skip_draw_gap compute root coalesces onto the same dirty
    * span with 0 inline flushes. */
   reset_flushes();
   f.cmd.state.cs.descriptors.root.push[0] = 0x22;
   f.cmd.state.cs.descriptors.generation = 2;
   uint64_t r2 = hk_cmd_buffer_upload_compute_root(&f.cmd, &push_cs);
   assert(r2 != 0 && r2 != r1);
   assert(f.cmd.uploader.root.current_bo == root_bo);
   const uint32_t off2 = (uint32_t)(r2 - root_bo->addr);
   assert(off2 >= off1 + head_B);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo->dirty_start == off1);
   assert(root_bo->dirty_end == off2 + head_B);

   /* Publish cleans the coalesced range once with a single fence. */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(find_flush((const uint8_t *)root_bo->map + off1,
                     (off2 + head_B) - off1));
   assert(root_bo->dirty_start == 0 && root_bo->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_skip_draw_gap_deferred_compute_root\n");
}

/* 11. hk_ensure_cs_has_space() allocates continuation chunks from
 *     uploader.streams, cleans the finished chunk's exact written bytes on
 *     jump, keeps both stream BOs unlinked for exact publication of the final
 *     chunk + any patched chunk-0 agx3_vdm_barrier_ptr, and always fences via
 *     uploader.streams.needs_clean even when the final chunk has 0 written
 *     bytes. */
static void
test_chunk_only_linked_stream_flush_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Keep uploader.main untouched so we verify continuation chunks never
    * spill into or evict uploader.main. */
   struct hk_cs *cs = hk_cs_create(&f.cmd, false);
   assert(cs != NULL);
   list_addtail(&cs->node, &f.cmd.control_streams);
   struct hk_cmd_bo *bo0 = f.cmd.uploader.streams.current_bo;
   assert(bo0 && bo0->stream_only && !bo0->stream_linked);
   assert(f.cmd.uploader.main.current_bo == NULL);

   /* Simulate a render-start VDM barrier word in chunk 0 and fill chunk 0 to
    * the jump threshold. */
   cs->agx3_vdm_barrier_ptr = (uint32_t *)((uint8_t *)cs->start + 16);
   const size_t pre_jump =
      (size_t)((uint8_t *)cs->end - (uint8_t *)cs->start) -
      HK_GFX_DRAW_RESERVATION - HK_CS_SPACE_PADDING;
   cs->current = (uint8_t *)cs->start + pre_jump;

   reset_flushes();
   hk_ensure_cs_has_space(&f.cmd, cs, HK_GFX_DRAW_RESERVATION);
   assert(!vk_command_buffer_has_error(&f.cmd.vk));
   struct hk_cmd_bo *bo1 = f.cmd.uploader.streams.current_bo;
   assert(bo1 && bo1 != bo0 && bo1->stream_only && !bo1->stream_linked);
   assert(!bo0->stream_linked);
   assert(f.cmd.uploader.main.current_bo == NULL);
   assert(cs->stream_linked && cs->chunk_only_linked);
   assert(f.cmd.uploader.streams.needs_clean);
   /* Finished chunk 0 was cleaned on jump with exact [start, link_end) length,
    * without a synchronous fence. */
   assert(fence_count == 0);
   assert(flush_count == 1);
   assert(flushes[0].start == cs->start);
   assert(flushes[0].size > pre_jump && flushes[0].size < bo0->size);

   /* Write 192 bytes in chunk 1; publish cleans only the 4-byte chunk-0
    * agx3_vdm_barrier_ptr + 192 bytes of chunk 1 (not 64 KiB of either BO). */
   cs->current = (uint8_t *)cs->chunk.cpu + 192;
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 2);
   assert(find_flush(cs->agx3_vdm_barrier_ptr, sizeof(uint32_t)));
   assert(find_flush(cs->chunk.cpu, 192));
   assert(!find_flush(bo0->map, bo0->size));
   assert(!find_flush(bo1->map, bo1->size));
   assert(!f.cmd.uploader.streams.needs_clean);

   /* Even with 0 bytes written in a continuation chunk and no barrier pointer,
    * streams.needs_clean guarantees publish_cached_uploads() still fences the
    * jump-time clean. */
   cs->agx3_vdm_barrier_ptr = NULL;
   cs->current = cs->chunk.cpu;
   f.cmd.uploader.streams.needs_clean = true;
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 0);
   assert(!f.cmd.uploader.streams.needs_clean);

   fixture_fini(&f);
   printf("PASS test_chunk_only_linked_stream_flush_bounds\n");
}

/* 12. A G18 indirect launch seeds its stream with a 48-byte no-op launch and
 *     HK_CS_SPACE_PADDING zeroed read-ahead bytes, but advances the stream's
 *     current pointer over the launch alone. Exact-extent publication stops at
 *     current, so every byte the seed dirtied must still be clean, behind one
 *     fence, once hk_cmd_buffer_publish_cached_uploads() returns. */
static void
test_g18_indirect_stream_padding_cleaned(void)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_g17p_cached_cmd_memory(&f.dev.dev));

   uint32_t noop_tmpl[12];
   memset(noop_tmpl, 0x5a, sizeof(noop_tmpl));

   /* The stream as hk_g18_emit_indirect_launch() leaves it: a seeded root,
    * sealed after its one launch. */
   reset_flushes();
   struct agx_ptr root =
      hk_g18_indirect_stream_alloc(&f.cmd, noop_tmpl, sizeof(noop_tmpl));
   assert(f.cmd.uploader.streams.needs_clean);
   assert(root.cpu != NULL && root.gpu != 0);
   assert(memcmp(root.cpu, noop_tmpl, sizeof(noop_tmpl)) == 0);
   struct hk_cmd_bo *bo = f.cmd.uploader.streams.current_bo;
   assert(bo && bo->stream_only && !bo->stream_linked);
   struct hk_cs *cs = hk_cs_create_at(&f.cmd, true, root);
   assert(cs != NULL);
   list_addtail(&cs->node, &f.cmd.control_streams);
   cs->current = (uint8_t *)cs->current + sizeof(noop_tmpl);
   cs->stats.cmds = 1;
   cs->g18_dispatch_sealed = true;
   assert(fence_count == 0);

   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flushes_cover(root.cpu, sizeof(noop_tmpl) + HK_CS_SPACE_PADDING));
   /* The stream BO stays on the exact-extent path. */
   assert(!find_flush(bo->map, bo->size));
   assert(!f.cmd.uploader.streams.needs_clean);

   fixture_fini(&f);
   printf("PASS test_g18_indirect_stream_padding_cleaned\n");
}

static void
test_rt_launch_slot_read_ahead(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Leave one aligned slot and the required read-ahead in the first BO. */
   const uint32_t tail = HK_CMD_BO_SIZE - HK_CS_SPACE_PADDING - 64;
   assert(hk_pool_alloc(&f.cmd, tail, 64).cpu);
   struct hk_uploader *u = &f.cmd.uploader.main;
   struct hk_cmd_bo *first = u->current_bo;
   struct agx_ptr slot = hk_pool_alloc_rt_launch(&f.cmd);
   assert(slot.cpu && slot.gpu == first->addr + tail);
   assert(u->offset == tail + HK_RT_LAUNCH_SLOT_B);

   /* Ordinary uploads can reuse the tail. The next launch would fit in
    * the last cache line, but its command fetch would cross the mapping.
    */
   assert(hk_pool_alloc(&f.cmd, HK_CS_SPACE_PADDING - 64, 64).cpu);
   assert(u->offset == HK_CMD_BO_SIZE - 64);
   slot = hk_pool_alloc_rt_launch(&f.cmd);
   assert(slot.cpu && u->current_bo != first);
   assert(slot.gpu == u->base && !(slot.gpu & 63));
   assert(u->offset == HK_RT_LAUNCH_SLOT_B);
   assert(u->capacity - u->offset >= HK_CS_SPACE_PADDING);
   assert(first->used_size == HK_CMD_BO_SIZE - 64);

   fixture_fini(&f);
}

int
main(void)
{
   test_rt_launch_slot_read_ahead();
   test_retired_and_burned_bo_bounds();
   test_retired_vdm_span_bounds();
   test_per_bo_stream_linked_isolation();
   test_root_bo_inline_vs_deferred_bounds();
   test_root_bo_small_hole_deferred_bounds();
   test_stack_vdm_jump_marks_patch_bo_linked();
   test_g18g_cached_cmd_memory_and_uploaders();
   test_agx2_wc_cmd_spans();
   test_agx2_stream_spans();
   test_skip_draw_gap_deferred_compute_root();
   test_chunk_only_linked_stream_flush_bounds();
   test_g18_indirect_stream_padding_cleaned();
   return 0;
}
