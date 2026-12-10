/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "util/simple_mtx.h"

struct hk_buffer;
struct hk_device;
struct hk_device_memory;
struct hk_sparse_bo_entry;
struct hk_sparse_va_chunk;

/* Lazy 2-level 4 MiB chunked VA-to-BO page binding table for a tracked
 * single-VA binding-only sparse buffer. Unbound regions allocate zero chunks. */
struct hk_sparse_va_table {
   struct hk_sparse_va_chunk **chunks;
   uint32_t num_chunks;
};

/* Device-wide exact tracker for single-VA binding-only sparse buffer page
 * bindings and opt-in disjoint fd/dma-buf imports (hk_disjoint_fd_imports).
 *
 * Lock order: host_alias.lock -> sparse_alias.lock. Neither lock is ever held
 * across hk_device_alias_began(). */
struct hk_sparse_alias {
   bool initialized;
   /* Atomic count of live tracked sparse buffers + tracked fd imports; gates
    * zero-overhead fast bypass on ordinary non-sparse bind/free paths. */
   uint32_t active_objects;

   simple_mtx_t lock;
   struct hk_sparse_bo_entry **bo_table;
   uint32_t bo_capacity;
   uint32_t bo_count;
   uint32_t bo_used;

   /* Sum of doubly-mapped BO pages (refs >= 2) plus BOs mixing sparse and
    * non-sparse direct bindings. */
   uint64_t alias_events;
   bool sparse_alias_raised;
   bool sparse_overflow;

   /* Disjoint fd-import tracking state. */
   uint32_t fd_total_imports;
   uint32_t fd_dup_handles;
   bool host_imports_active;
   bool fd_alias_raised;
   bool fd_overflow;
};

void hk_sparse_alias_init(struct hk_sparse_alias *sa);
void hk_sparse_alias_fini(struct hk_sparse_alias *sa);

void hk_sparse_va_table_fini(struct hk_device *dev,
                             struct hk_sparse_va_table *tbl);

void hk_sparse_alias_bind_buffer(struct hk_device *dev,
                                 struct hk_buffer *buffer,
                                 const VkSparseBufferMemoryBindInfo *bind,
                                 bool *deferred_drop);
void hk_sparse_alias_commit_drop(struct hk_device *dev);
void hk_sparse_alias_mark_overflow(struct hk_device *dev);

void hk_sparse_alias_note_direct_bind(struct hk_device *dev,
                                      struct hk_device_memory *mem);
void hk_sparse_alias_memory_free(struct hk_device *dev,
                                 struct hk_device_memory *mem);

void hk_sparse_alias_fd_import_add(struct hk_device *dev,
                                   struct hk_device_memory *mem);
void hk_sparse_alias_fd_import_remove(struct hk_device *dev,
                                      struct hk_device_memory *mem);

/* Called while holding dev->host_alias.lock; returns true iff
 * HK_ALIAS_CAUSE_FD transitioned dev->alias_live from 0 -> >0 and the caller
 * must invoke hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD) after releasing
 * dev->host_alias.lock. */
bool hk_sparse_alias_set_host_imports_active(struct hk_device *dev,
                                             bool active);
