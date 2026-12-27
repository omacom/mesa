/*
 * Copyright 2023 Asahi Lina
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "agx_device.h"
#include "util/u_dynarray.h"
#include <agx_pack.h>

// #define SCRATCH_DEBUG

struct agx_scratch {
   struct agx_device *dev;
   struct agx_bo *buf;
   uint32_t max_core_id;
   uint32_t num_cores;

   uint32_t subgroups;
   uint32_t size_dwords;

   /* Peak capacity retained across agx_scratch_trim() so a previously-recorded
    * command buffer submitted after an idle trim can transparently restore a
    * sufficiently sized backing BO via agx_scratch_ensure(). */
   uint32_t saved_subgroups;
   uint32_t saved_size_dwords;

   /* Monotonic timestamp (ns) of the last allocation or submission that used
    * this scratch buffer; used by agx_scratch_trim_if_idle(). */
   int64_t last_used_ns;

   /* When true, BOs replaced by agx_scratch_realloc() remain referenced in
    * retired_bos until agx_scratch_reap_retired() or agx_scratch_fini() runs
    * after all GPU work is idle (for callers that do not pin scratch BOs per
    * submission). */
   bool defer_free;
   struct util_dynarray retired_bos;

   struct agx_helper_header *header;

#ifdef SCRATCH_DEBUG
   bool core_present[1024];
   struct agx_helper_block *blocklist;
   void *data;
   size_t core_size;
#endif
};

void agx_scratch_init(struct agx_device *dev, struct agx_scratch *scratch);
void agx_scratch_fini(struct agx_scratch *scratch);
void agx_scratch_debug_pre(struct agx_scratch *scratch);
void agx_scratch_debug_post(struct agx_scratch *scratch);

uint32_t agx_scratch_get_bucket(uint32_t dwords);
uint32_t agx_scratch_max_subgroups(const struct agx_device *dev);
bool agx_scratch_alloc(struct agx_scratch *scratch, uint32_t dwords,
                       size_t subgroups);
bool agx_scratch_ensure(struct agx_scratch *scratch, int64_t now_ns);
size_t agx_scratch_reap_retired(struct agx_scratch *scratch);
size_t agx_scratch_trim(struct agx_scratch *scratch);
size_t agx_scratch_trim_if_idle(struct agx_scratch *scratch, int64_t now_ns,
                                int64_t idle_ns);
