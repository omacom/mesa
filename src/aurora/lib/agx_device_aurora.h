/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Mesa v2.0 UAPI backend for drivers/gpu/drm/aurora (aurora_drm.h).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "drm-uapi/aurora_drm.h"
#include "agx_device.h"

#define AGX_AURORA_V2_MAX_QUEUES 128

/* Matches DRM_ASAHI_BIND_CACHED (1 << 5) in kernel UAPI; only emitted on
 * drm/aurora v2 (dev->aurora_v2 != NULL) for AGX_BO_GPU_CACHED BOs. */
#define AGX_BIND_CACHED (1u << 5)

struct agx_aurora_v2_queue {
   bool active;
   bool ordinals_desynced;
   uint32_t queue_id;
   uint32_t ring_bytes;
   uint32_t prod_bytes;
   uint64_t submitted_renders;
   uint64_t submitted_computes;
   uint8_t *ring; /* ring_bytes of command packets */
   const struct drm_aurora_queue_progress *progress;
   simple_mtx_t lock;
};

struct agx_aurora_v2_state {
   struct drm_aurora_device_info info;
   const struct drm_aurora_vm_status_page *vm_status;
   size_t vm_status_size;
   uint32_t vm_status_vm_id;
   bool gpu_cached;
   bool private_cached;
   simple_mtx_t queues_lock;
   struct agx_aurora_v2_queue queues[AGX_AURORA_V2_MAX_QUEUES];
   /* Optional ioctl override for host unit tests (NULL uses drmIoctl). */
   int (*ioctl_fn)(int fd, unsigned long req, void *arg, void *user);
   void *ioctl_user;
};

/* GPU-private allocations (pure DEVICE_LOCAL Vulkan memory tagged with
 * AGX_BO_GPU_CACHED, and private USC shader code heaps) are mapped with
 * DRM_AURORA_VM_PROT_CACHED by default for full GPU L2 + SLC write-back
 * caching. Shared, shareable, and host-pointer BOs always stay uncached.
 * AURORA_GPU_CACHED=0 or AURORA_GPU_UNCACHED=1 disables default caching;
 * AURORA_GPU_CACHED=1 forces caching on all private BOs. */
static inline bool
agx_aurora_cache_mapping(const struct agx_aurora_v2_state *st,
                         enum agx_bo_flags flags)
{
   if (flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR))
      return false;

   const unsigned code = AGX_BO_SHADER_HEAP | AGX_BO_EXEC | AGX_BO_LOW_VA;
   return st->gpu_cached ||
          (st->private_cached &&
           ((flags & AGX_BO_GPU_CACHED) || (flags & code) == code));
}

static inline uint32_t
agx_aurora_bind_cache_flags(const struct agx_device *dev,
                            const struct agx_bo *bo)
{
   if (!dev->aurora_v2 || !bo)
      return 0;

   return agx_aurora_cache_mapping(dev->aurora_v2, bo->flags)
             ? AGX_BIND_CACHED
             : 0;
}

/* Aurora uses the fragment spans to order overlapping renders on M5.
 * Compute attachments remain a separate firmware facility. */
static inline bool
agx_uses_fragment_attachments(const struct agx_device *dev)
{
   return agx_chip_uses_attachment_hints(dev->chip) ||
          (dev->aurora_v2 &&
           (dev->aurora_v2->info.feat_compat & DRM_AURORA_FEAT_RENDER_ATTACHMENTS));
}

/* Only Aurora devices with multiple render pairs can skip a later render. */
static inline bool
agx_aurora_v2_narrows_render_prior(uint64_t feat_compat)
{
   const uint64_t required = DRM_AURORA_FEAT_EXACT_RENDER_PRIOR |
                             DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   return (feat_compat & required) == required;
}

static inline bool
agx_aurora_render_prior(const struct agx_device *dev)
{
   return dev->aurora_v2 &&
          agx_aurora_v2_narrows_render_prior(dev->aurora_v2->info.feat_compat);
}

extern const agx_device_ops_t agx_aurora_v2_ops;

bool agx_aurora_v2_open_device(struct agx_device *dev);
void agx_aurora_v2_close_device(struct agx_device *dev);
bool agx_aurora_v2_vm_failed(struct agx_device *dev, int32_t *error);
const int32_t *agx_aurora_v2_vm_status_word(struct agx_device *dev);
bool agx_aurora_v2_compute_ray_query(const struct agx_device *dev);
bool agx_aurora_v2_has_progress_timeline(const struct agx_device *dev);
bool agx_aurora_v2_queue_completed_timeline(struct agx_device *dev,
                                            uint32_t queue_id,
                                            uint64_t *done_out);
int agx_aurora_v2_bo_userptr(struct agx_device *dev, void *ptr, size_t size,
                             bool read_only, uint32_t *handle);
int agx_aurora_v2_bo_set_resident(struct agx_device *dev, uint32_t handle,
                                  bool keep);
