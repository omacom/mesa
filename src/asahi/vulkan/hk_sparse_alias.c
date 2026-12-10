/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_sparse_alias.h"

#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HK_SPARSE_ALIAS_CHUNK_SHIFT 8u
#define HK_SPARSE_ALIAS_CHUNK_PAGES (1u << HK_SPARSE_ALIAS_CHUNK_SHIFT) /* 256 x 16 KiB = 4 MiB */
#define HK_SPARSE_ALIAS_CHUNK_MASK  (HK_SPARSE_ALIAS_CHUNK_PAGES - 1u)
#define HK_SPARSE_BO_TOMBSTONE      ((struct hk_sparse_bo_entry *)(uintptr_t)1)

struct hk_sparse_va_slot {
   uint32_t bo_key;
   uint32_t bo_page;
};

struct hk_sparse_va_chunk {
   uint16_t bound_count;
   struct hk_sparse_va_slot slots[HK_SPARSE_ALIAS_CHUNK_PAGES];
};

struct hk_sparse_bo_entry {
   uint32_t bo_key;
   uint32_t num_pages;
   uint64_t total_bound;
   uint64_t aliased_pages;
   uint32_t direct_bind_count;
   uint32_t fd_import_count;
   bool direct_alias_on;
   uint32_t *page_refs;
};

static inline uint32_t
hk_sparse_bo_key(const struct agx_bo *bo)
{
   if (!bo)
      return 0;
   return bo->handle ? bo->handle : bo->uapi_handle;
}

static inline uint32_t
hk_sparse_hash_u32(uint32_t x)
{
   x ^= x >> 16;
   x *= 0x7feb352du;
   x ^= x >> 15;
   x *= 0x846ca68bu;
   x ^= x >> 16;
   return x;
}

void
hk_sparse_alias_init(struct hk_sparse_alias *sa)
{
   memset(sa, 0, sizeof(*sa));
   simple_mtx_init(&sa->lock, mtx_plain);
   sa->initialized = true;
}

void
hk_sparse_alias_fini(struct hk_sparse_alias *sa)
{
   if (!sa || !sa->initialized)
      return;

   for (uint32_t i = 0; i < sa->bo_capacity; ++i) {
      struct hk_sparse_bo_entry *e = sa->bo_table[i];
      if (e && e != HK_SPARSE_BO_TOMBSTONE) {
         free(e->page_refs);
         free(e);
      }
   }
   free(sa->bo_table);
   sa->bo_table = NULL;
   sa->bo_capacity = 0;
   sa->bo_count = 0;
   sa->bo_used = 0;
   simple_mtx_destroy(&sa->lock);
   sa->initialized = false;
}

static bool
hk_sparse_bo_rehash_locked(struct hk_sparse_alias *sa, uint32_t new_cap)
{
   struct hk_sparse_bo_entry **new_tbl = calloc(new_cap, sizeof(*new_tbl));
   if (!new_tbl)
      return false;

   const uint32_t mask = new_cap - 1u;
   for (uint32_t i = 0; i < sa->bo_capacity; ++i) {
      struct hk_sparse_bo_entry *e = sa->bo_table[i];
      if (!e || e == HK_SPARSE_BO_TOMBSTONE)
         continue;
      uint32_t slot = hk_sparse_hash_u32(e->bo_key) & mask;
      while (new_tbl[slot])
         slot = (slot + 1u) & mask;
      new_tbl[slot] = e;
   }

   free(sa->bo_table);
   sa->bo_table = new_tbl;
   sa->bo_capacity = new_cap;
   sa->bo_used = sa->bo_count;
   return true;
}

static struct hk_sparse_bo_entry *
hk_sparse_bo_find_locked(struct hk_sparse_alias *sa, uint32_t bo_key)
{
   if (!sa->bo_capacity || !bo_key)
      return NULL;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(bo_key) & mask;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *e = sa->bo_table[slot];
      if (!e)
         return NULL;
      if (e != HK_SPARSE_BO_TOMBSTONE && e->bo_key == bo_key)
         return e;
      slot = (slot + 1u) & mask;
   }
   return NULL;
}

static struct hk_sparse_bo_entry *
hk_sparse_bo_get_or_create_locked(struct hk_sparse_alias *sa, uint32_t bo_key,
                                  uint64_t bo_size_B)
{
   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, bo_key);
   if (e)
      return e;

   if (sa->bo_capacity == 0 || (sa->bo_used + 1u) * 3u >= sa->bo_capacity * 2u) {
      uint32_t new_cap = sa->bo_capacity ? sa->bo_capacity : 32u;
      if (sa->bo_count * 2u >= new_cap)
         new_cap *= 2u;
      if (!hk_sparse_bo_rehash_locked(sa, new_cap))
         return NULL;
   }

   uint64_t pages64 = DIV_ROUND_UP(bo_size_B, AIL_PAGESIZE);
   if (pages64 > UINT32_MAX)
      return NULL;

   e = calloc(1, sizeof(*e));
   if (!e)
      return NULL;
   e->bo_key = bo_key;
   e->num_pages = (uint32_t)pages64;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(bo_key) & mask;
   int first_tomb = -1;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *cur = sa->bo_table[slot];
      if (!cur) {
         uint32_t dst = first_tomb >= 0 ? (uint32_t)first_tomb : slot;
         sa->bo_table[dst] = e;
         sa->bo_count++;
         if (first_tomb < 0)
            sa->bo_used++;
         return e;
      }
      if (cur == HK_SPARSE_BO_TOMBSTONE && first_tomb < 0)
         first_tomb = (int)slot;
      slot = (slot + 1u) & mask;
   }

   free(e);
   return NULL;
}

static void
hk_sparse_bo_maybe_remove_locked(struct hk_sparse_alias *sa,
                                 struct hk_sparse_bo_entry *e)
{
   if (!e || e->total_bound != 0)
      return;

   if (e->page_refs) {
      free(e->page_refs);
      e->page_refs = NULL;
   }

   if (e->direct_bind_count != 0 || e->fd_import_count != 0)
      return;

   const uint32_t mask = sa->bo_capacity - 1u;
   uint32_t slot = hk_sparse_hash_u32(e->bo_key) & mask;
   for (uint32_t probe = 0; probe < sa->bo_capacity; ++probe) {
      struct hk_sparse_bo_entry *cur = sa->bo_table[slot];
      if (!cur)
         break;
      if (cur == e) {
         sa->bo_table[slot] = HK_SPARSE_BO_TOMBSTONE;
         sa->bo_count--;
         free(e);
         return;
      }
      slot = (slot + 1u) & mask;
   }
}

static bool
hk_sparse_raise_sparse_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (sa->sparse_alias_raised)
      return false;

   sa->sparse_alias_raised = true;
   p_atomic_inc(&dev->va_alias_resources);
   bool first = hk_device_alias_add(dev, 1);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS sparse_began events=%" PRIu64 " overflow=%u live=%u\n",
              sa->alias_events, sa->sparse_overflow,
              p_atomic_read(&dev->alias_live));
   }
   return first;
}

static void
hk_sparse_drop_sparse_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->sparse_alias_raised || sa->alias_events > 0 || sa->sparse_overflow)
      return;

   sa->sparse_alias_raised = false;
   hk_device_va_alias_put(dev);
   if (dev->host_alias.trace) {
      fprintf(stderr, "M5_SPARSE_ALIAS sparse_ended live=%u\n",
              p_atomic_read(&dev->alias_live));
   }
}

static bool
hk_sparse_sync_fd_alias_locked(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   const bool need = sa->fd_overflow || sa->fd_dup_handles > 0 ||
                     (sa->fd_total_imports > 0 && sa->host_imports_active);
   if (need && !sa->fd_alias_raised) {
      sa->fd_alias_raised = true;
      p_atomic_inc(&dev->va_alias_resources);
      bool first = hk_device_alias_add(dev, 1);
      if (dev->host_alias.trace) {
         fprintf(stderr, "M5_SPARSE_ALIAS fd_began dup=%u host=%u total=%u live=%u\n",
                 sa->fd_dup_handles, sa->host_imports_active,
                 sa->fd_total_imports, p_atomic_read(&dev->alias_live));
      }
      return first;
   }
   if (!need && sa->fd_alias_raised) {
      sa->fd_alias_raised = false;
      hk_device_va_alias_put(dev);
      if (dev->host_alias.trace) {
         fprintf(stderr, "M5_SPARSE_ALIAS fd_ended live=%u\n",
                 p_atomic_read(&dev->alias_live));
      }
   }
   return false;
}

static void
hk_sparse_mark_direct_locked(struct hk_device *dev, struct hk_device_memory *mem,
                             struct hk_sparse_bo_entry *e)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (mem->sparse_direct_bind_counted)
      return;
   mem->sparse_direct_bind_counted = true;
   e->direct_bind_count++;
   if (e->total_bound > 0 && !e->direct_alias_on) {
      e->direct_alias_on = true;
      sa->alias_events++;
   }
}

static void
hk_sparse_unbind_slot_locked(struct hk_sparse_alias *sa,
                             struct hk_sparse_va_slot *slot,
                             const struct hk_sparse_bo_entry *keep_entry)
{
   if (!slot->bo_key)
      return;

   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, slot->bo_key);
   if (e && e->page_refs && slot->bo_page < e->num_pages) {
      if (e->page_refs[slot->bo_page] > 0) {
         if (e->page_refs[slot->bo_page] == 2u) {
            e->aliased_pages--;
            sa->alias_events--;
         }
         e->page_refs[slot->bo_page]--;
      }
      if (e->total_bound > 0) {
         e->total_bound--;
         if (e->total_bound == 0 && e->direct_alias_on) {
            e->direct_alias_on = false;
            sa->alias_events--;
         }
      }
      if (e != keep_entry)
         hk_sparse_bo_maybe_remove_locked(sa, e);
   }
   slot->bo_key = 0;
   slot->bo_page = 0;
}

void
hk_sparse_va_table_fini(struct hk_device *dev, struct hk_sparse_va_table *tbl)
{
   if (!tbl || !tbl->chunks)
      return;

   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized) {
      for (uint32_t c = 0; c < tbl->num_chunks; ++c)
         free(tbl->chunks[c]);
      free(tbl->chunks);
      tbl->chunks = NULL;
      tbl->num_chunks = 0;
      return;
   }

   simple_mtx_lock(&sa->lock);
   for (uint32_t c = 0; c < tbl->num_chunks; ++c) {
      struct hk_sparse_va_chunk *ch = tbl->chunks[c];
      if (!ch)
         continue;
      for (uint32_t i = 0; i < HK_SPARSE_ALIAS_CHUNK_PAGES; ++i)
         hk_sparse_unbind_slot_locked(sa, &ch->slots[i], NULL);
      free(ch);
   }
   free(tbl->chunks);
   tbl->chunks = NULL;
   tbl->num_chunks = 0;
   hk_sparse_drop_sparse_locked(dev);
   simple_mtx_unlock(&sa->lock);
}

void
hk_sparse_alias_bind_buffer(struct hk_device *dev, struct hk_buffer *buffer,
                            const VkSparseBufferMemoryBindInfo *bind,
                            bool *deferred_drop)
{
   *deferred_drop = false;
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !buffer->va || bind->bindCount == 0)
      return;

   bool first = false;
   simple_mtx_lock(&sa->lock);

   if (sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
      simple_mtx_unlock(&sa->lock);
      if (first)
         hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
      return;
   }

   const uint64_t buf_pages = DIV_ROUND_UP(buffer->va->size_B, AIL_PAGESIZE);
   const uint64_t req_chunks =
      DIV_ROUND_UP(buf_pages, HK_SPARSE_ALIAS_CHUNK_PAGES);
   struct hk_sparse_va_table *tbl = &buffer->sparse_va_table;

   if (!tbl->chunks) {
      if (req_chunks > UINT32_MAX ||
          !(tbl->chunks = calloc((size_t)req_chunks, sizeof(*tbl->chunks)))) {
         sa->sparse_overflow = true;
         first = hk_sparse_raise_sparse_locked(dev);
         simple_mtx_unlock(&sa->lock);
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
         return;
      }
      tbl->num_chunks = (uint32_t)req_chunks;
   }

   for (uint32_t i = 0; i < bind->bindCount && !sa->sparse_overflow; ++i) {
      const VkSparseMemoryBind *op = &bind->pBinds[i];
      if (op->size == 0)
         continue;

      const uint64_t va_first = op->resourceOffset / AIL_PAGESIZE;
      const uint64_t pages = DIV_ROUND_UP(op->size, AIL_PAGESIZE);
      if (va_first > buf_pages || pages > buf_pages - va_first) {
         sa->sparse_overflow = true;
         break;
      }

      struct hk_device_memory *mem =
         op->memory != VK_NULL_HANDLE
            ? hk_device_memory_from_handle(op->memory)
            : NULL;
      struct hk_sparse_bo_entry *new_e = NULL;
      uint64_t bo_first = 0;
      uint32_t new_key = 0;

      if (mem) {
         new_key = hk_sparse_bo_key(mem->bo);
         bo_first = op->memoryOffset / AIL_PAGESIZE;
         if (!new_key) {
            sa->sparse_overflow = true;
            break;
         }
         new_e = hk_sparse_bo_get_or_create_locked(sa, new_key, mem->bo->size);
         if (!new_e || bo_first > new_e->num_pages ||
             pages > new_e->num_pages - bo_first) {
            sa->sparse_overflow = true;
            break;
         }
         if (!new_e->page_refs) {
            new_e->page_refs =
               calloc(new_e->num_pages, sizeof(*new_e->page_refs));
            if (!new_e->page_refs) {
               sa->sparse_overflow = true;
               break;
            }
         }
         /* Catch direct non-sparse bindings that existed before any tracked
          * sparse buffer was created. */
         if (p_atomic_read(&mem->has_buffer_binding) ||
             p_atomic_read(&mem->has_image_binding)) {
            hk_sparse_mark_direct_locked(dev, mem, new_e);
         }
      }

      for (uint64_t p = 0; p < pages; ++p) {
         const uint64_t vp = va_first + p;
         const uint32_t ci = (uint32_t)(vp >> HK_SPARSE_ALIAS_CHUNK_SHIFT);
         const uint32_t si = (uint32_t)(vp & HK_SPARSE_ALIAS_CHUNK_MASK);
         struct hk_sparse_va_chunk *ch = tbl->chunks[ci];

         if (!mem) {
            if (!ch)
               continue;
            struct hk_sparse_va_slot *sl = &ch->slots[si];
            if (!sl->bo_key)
               continue;
            hk_sparse_unbind_slot_locked(sa, sl, NULL);
            if (--ch->bound_count == 0) {
               free(ch);
               tbl->chunks[ci] = NULL;
            }
            continue;
         }

         const uint32_t bp = (uint32_t)(bo_first + p);
         if (!ch) {
            ch = calloc(1, sizeof(*ch));
            if (!ch) {
               sa->sparse_overflow = true;
               break;
            }
            tbl->chunks[ci] = ch;
         }

         struct hk_sparse_va_slot *sl = &ch->slots[si];
         if (sl->bo_key == new_key && sl->bo_page == bp)
            continue;

         if (sl->bo_key) {
            hk_sparse_unbind_slot_locked(sa, sl, new_e);
            ch->bound_count--;
         }

         sl->bo_key = new_key;
         sl->bo_page = bp;
         ch->bound_count++;

         if (new_e->page_refs[bp] == 1u) {
            new_e->aliased_pages++;
            sa->alias_events++;
         }
         if (new_e->page_refs[bp] < UINT32_MAX)
            new_e->page_refs[bp]++;
         if (new_e->total_bound == 0 && new_e->direct_bind_count > 0 &&
             !new_e->direct_alias_on) {
            new_e->direct_alias_on = true;
            sa->alias_events++;
         }
         new_e->total_bound++;
      }
      if (new_e)
         hk_sparse_bo_maybe_remove_locked(sa, new_e);
   }

   if (sa->alias_events > 0 || sa->sparse_overflow) {
      first = hk_sparse_raise_sparse_locked(dev);
   } else if (sa->sparse_alias_raised) {
      /* Defer dropping alias_live until after the kernel VM_BIND succeeds. */
      *deferred_drop = true;
   }

   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

void
hk_sparse_alias_commit_drop(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized)
      return;
   simple_mtx_lock(&sa->lock);
   hk_sparse_drop_sparse_locked(dev);
   simple_mtx_unlock(&sa->lock);
}

void
hk_sparse_alias_mark_overflow(struct hk_device *dev)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized)
      return;
   simple_mtx_lock(&sa->lock);
   sa->sparse_overflow = true;
   bool first = hk_sparse_raise_sparse_locked(dev);
   simple_mtx_unlock(&sa->lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

void
hk_sparse_alias_note_direct_bind(struct hk_device *dev,
                                 struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);
   if (!key)
      return;

   bool first = false;
   simple_mtx_lock(&sa->lock);
   if (!mem->sparse_direct_bind_counted) {
      struct hk_sparse_bo_entry *e =
         hk_sparse_bo_get_or_create_locked(sa, key, mem->bo->size);
      if (!e) {
         sa->sparse_overflow = true;
         first = hk_sparse_raise_sparse_locked(dev);
      } else {
         hk_sparse_mark_direct_locked(dev, mem, e);
         if (sa->alias_events > 0)
            first = hk_sparse_raise_sparse_locked(dev);
      }
   }
   simple_mtx_unlock(&sa->lock);

   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_SPARSE);
}

void
hk_sparse_alias_memory_free(struct hk_device *dev, struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);
   if (!key)
      return;

   simple_mtx_lock(&sa->lock);
   struct hk_sparse_bo_entry *e = hk_sparse_bo_find_locked(sa, key);
   if (e && mem->sparse_direct_bind_counted) {
      mem->sparse_direct_bind_counted = false;
      if (e->direct_bind_count > 0)
         e->direct_bind_count--;
      if (e->direct_bind_count == 0 && e->direct_alias_on) {
         e->direct_alias_on = false;
         sa->alias_events--;
      }
      hk_sparse_bo_maybe_remove_locked(sa, e);
      hk_sparse_drop_sparse_locked(dev);
   }
   simple_mtx_unlock(&sa->lock);
}

void
hk_sparse_alias_fd_import_add(struct hk_device *dev,
                              struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   p_atomic_inc(&sa->active_objects);
   const uint32_t key = hk_sparse_bo_key(mem->bo);

   bool first = false;
   simple_mtx_lock(&sa->lock);
   sa->fd_total_imports++;
   if (!key) {
      sa->fd_overflow = true;
   } else {
      struct hk_sparse_bo_entry *e =
         hk_sparse_bo_get_or_create_locked(sa, key, mem->bo->size);
      if (!e) {
         sa->fd_overflow = true;
      } else {
         if (e->fd_import_count == 1u)
            sa->fd_dup_handles++;
         e->fd_import_count++;
      }
   }
   first = hk_sparse_sync_fd_alias_locked(dev);
   simple_mtx_unlock(&sa->lock);

   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
}

void
hk_sparse_alias_fd_import_remove(struct hk_device *dev,
                                 struct hk_device_memory *mem)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized || !mem || !mem->bo)
      return;

   const uint32_t key = hk_sparse_bo_key(mem->bo);

   simple_mtx_lock(&sa->lock);
   if (sa->fd_total_imports > 0)
      sa->fd_total_imports--;
   struct hk_sparse_bo_entry *e = key ? hk_sparse_bo_find_locked(sa, key) : NULL;
   if (e) {
      if (mem->sparse_direct_bind_counted) {
         mem->sparse_direct_bind_counted = false;
         if (e->direct_bind_count > 0)
            e->direct_bind_count--;
         if (e->direct_bind_count == 0 && e->direct_alias_on) {
            e->direct_alias_on = false;
            sa->alias_events--;
         }
      }
      if (e->fd_import_count > 0) {
         if (e->fd_import_count == 2u)
            sa->fd_dup_handles--;
         e->fd_import_count--;
      }
      hk_sparse_bo_maybe_remove_locked(sa, e);
   }
   hk_sparse_drop_sparse_locked(dev);
   (void)hk_sparse_sync_fd_alias_locked(dev);
   simple_mtx_unlock(&sa->lock);

   p_atomic_dec(&sa->active_objects);
}

bool
hk_sparse_alias_set_host_imports_active(struct hk_device *dev, bool active)
{
   struct hk_sparse_alias *sa = &dev->sparse_alias;
   if (!sa->initialized)
      return false;

   simple_mtx_lock(&sa->lock);
   sa->host_imports_active = active;
   bool first = hk_sparse_sync_fd_alias_locked(dev);
   simple_mtx_unlock(&sa->lock);
   return first;
}
