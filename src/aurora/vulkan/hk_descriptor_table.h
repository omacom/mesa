/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "aurora/lib/agx_bo.h"
#include "util/simple_mtx.h"

struct hk_device;

/* A table whose full capacity exceeds one chunk reserves its GPU VA once and
 * adds backing one chunk at a time as entries are handed out, so the base
 * address never moves but the memory follows use rather than capacity.
 */
#define HK_DESCRIPTOR_TABLE_CHUNK_B    (256u * 1024u)
#define HK_DESCRIPTOR_TABLE_MAX_CHUNKS 128

/* Indexed by descriptor word for mask and position, and by stack position
 * for word_index. Only nonempty words are on the stack. Its inverse lets
 * capture/replay take an arbitrary freed slot without scanning the stack.
 */
struct hk_descriptor_free_word {
   uint64_t mask;
   uint32_t position;
   uint32_t word_index;
};

struct hk_descriptor_free_list {
   struct hk_descriptor_free_word *words;
   uint32_t word_count;
   uint32_t nonempty;
   uint32_t count; /**< Number of free descriptors */
};

struct hk_descriptor_table {
   simple_mtx_t mutex;
   bool mutex_initialized;
   /* Spread single-chunk 8 B descriptor allocations across 128 B cache lines
    * (stride 16) first, then fill the remaining subslots as a bijection over
    * [0, max_alloc) so up to max_alloc/16 live slots never share a line. */
   bool cacheline_spread;

   uint32_t desc_size;  /**< Size of a descriptor */
   uint32_t alloc;      /**< Number of descriptors backed by memory */
   uint32_t max_alloc;  /**< Maximum possible number of descriptors */
   uint32_t next_desc;  /**< Next unallocated descriptor */

   /** GPU address of entry 0, fixed for the lifetime of the table */
   uint64_t base_va;

   /* Single-chunk table: the whole capacity in one BO */
   struct agx_bo *bo;
   void *map;

   /* Chunked table: base_va..base_va + max_alloc * desc_size is reserved up
    * front. The unbacked tail maps the zero page, so it reads exactly like the
    * never-written slots of a fully allocated table.
    */
   struct agx_va *va;
   uint32_t chunk_shift; /**< log2(descriptors per chunk) */
   uint32_t chunk_count;
   struct agx_bo *chunks[HK_DESCRIPTOR_TABLE_MAX_CHUNKS];
   void *chunk_maps[HK_DESCRIPTOR_TABLE_MAX_CHUNKS];

   /* Capture/replay slots are never handed to ordinary allocations. */
   struct hk_descriptor_free_list available;
   struct hk_descriptor_free_list replay;
};

static inline void *
hk_descriptor_table_entry(const struct hk_descriptor_table *table,
                          uint32_t index)
{
   if (!table || index >= __atomic_load_n(&table->alloc, __ATOMIC_ACQUIRE))
      return NULL;

   if (table->va) {
      if (table->chunk_shift >= 32)
         return NULL;
      const uint32_t chunk = index >> table->chunk_shift;
      if (chunk >= __atomic_load_n(&table->chunk_count, __ATOMIC_ACQUIRE) ||
          !table->chunk_maps[chunk])
         return NULL;
      const uint32_t mask = (1u << table->chunk_shift) - 1;
      return (char *)table->chunk_maps[chunk] +
             (size_t)(index & mask) * table->desc_size;
   }

   if (!table->map)
      return NULL;

   return (char *)table->map + (size_t)index * table->desc_size;
}

VkResult hk_descriptor_table_init(struct hk_device *dev,
                                  struct hk_descriptor_table *table,
                                  uint32_t descriptor_size,
                                  uint32_t min_descriptor_count,
                                  uint32_t max_descriptor_count);

void hk_descriptor_table_finish(struct hk_device *dev,
                                struct hk_descriptor_table *table);

VkResult hk_descriptor_table_add(struct hk_device *dev,
                                 struct hk_descriptor_table *table,
                                 const void *desc_data, size_t desc_size,
                                 uint32_t *index_out);

VkResult hk_descriptor_table_add_at(struct hk_device *dev,
                                    struct hk_descriptor_table *table,
                                    const void *desc_data, size_t desc_size,
                                    uint32_t index);

VkResult hk_descriptor_table_reserve_range(struct hk_device *dev,
                                           struct hk_descriptor_table *table,
                                           uint32_t count,
                                           uint32_t *first_out);

VkResult hk_descriptor_table_add_replay(struct hk_device *dev,
                                        struct hk_descriptor_table *table,
                                        const void *desc_data, size_t desc_size,
                                        uint32_t *index_out);

void hk_descriptor_table_remove_replay(struct hk_device *dev,
                                      struct hk_descriptor_table *table,
                                      uint32_t index);

void hk_descriptor_table_remove(struct hk_device *dev,
                                struct hk_descriptor_table *table,
                                uint32_t index);
