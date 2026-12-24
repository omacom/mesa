/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Mesa backend for drivers/gpu/drm/aurora (aurora_drm.h, UAPI 3).
 *
 * Translates agx_device_ops_t onto the aurora_drm.h UAPI:
 * - Zero-copy shared-memory submission rings + one 32-byte KICK per submission
 * - Zero-ioctl VM fault detection via RO vm_status_page mmap
 * - Atomic GEM_CREATE + BIND_ON_CREATE (1 ioctl per BO)
 * - Single-lock batched VM_BIND with native zero/scratch sparse tiles
 */

#include "agx_device_aurora.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <xf86drm.h>

#include "agx_bo.h"
#include "agx_va_runtime_hole.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm.h"
#include "util/macros.h"
#include "util/os_mman.h"

static inline int
agx_aurora_v2_ioctl(struct agx_device *dev, unsigned long req, void *arg)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || !st->ioctl_fn)
      return drmIoctl(dev->fd, req, arg);

   /* Retried like drmIoctl() does. */
   int ret;
   do {
      ret = st->ioctl_fn(dev->fd, req, arg, st->ioctl_user);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

static inline struct agx_aurora_v2_queue *
agx_aurora_v2_find_queue_locked(struct agx_aurora_v2_state *st,
                                uint32_t queue_id)
{
   for (unsigned i = 0; i < AGX_AURORA_V2_MAX_QUEUES; i++) {
      if (st->queues[i].active && st->queues[i].queue_id == queue_id)
         return &st->queues[i];
   }
   return NULL;
}

static void
agx_aurora_v2_ring_write(struct agx_aurora_v2_queue *q, const void *src,
                         uint32_t len)
{
   uint32_t mask = q->ring_bytes - 1;
   uint32_t pos = q->prod_bytes & mask;
   uint32_t first = MIN2(len, q->ring_bytes - pos);

   memcpy(q->ring + pos, src, first);
   if (len > first)
      memcpy(q->ring, (const uint8_t *)src + first, len - first);
   q->prod_bytes += len;
}

static bool
agx_aurora_v2_ring_has_space(const struct agx_aurora_v2_queue *q,
                             uint32_t needed)
{
   uint32_t cons = __atomic_load_n(&q->progress->ring_cons, __ATOMIC_ACQUIRE);
   uint32_t used = q->prod_bytes - cons;
   return used <= q->ring_bytes && needed <= q->ring_bytes - used;
}

bool
agx_aurora_v2_open_device(struct agx_device *dev)
{
   struct agx_aurora_v2_state *st = calloc(1, sizeof(*st));
   if (!st)
      return false;

   simple_mtx_init(&st->queues_lock, mtx_plain);
   for (unsigned i = 0; i < AGX_AURORA_V2_MAX_QUEUES; i++)
      simple_mtx_init(&st->queues[i].lock, mtx_plain);

   /* A cached mapping needs a downgrade and TLB invalidation on replacement.
    * Use the same memory attribute for initial and later bindings. */
   const char *u = getenv("AURORA_GPU_UNCACHED");
   const char *c = getenv("AURORA_GPU_CACHED");
   const bool uncached = u && !strcmp(u, "1");
   st->gpu_cached = !uncached && c && !strcmp(c, "1");
   st->private_cached = !uncached && !c;

   dev->aurora_v2 = st;
   return true;
}

void
agx_aurora_v2_close_device(struct agx_device *dev)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st)
      return;

   simple_mtx_lock(&st->queues_lock);
   for (unsigned i = 0; i < AGX_AURORA_V2_MAX_QUEUES; i++) {
      struct agx_aurora_v2_queue *q = &st->queues[i];
      if (!q->active)
         continue;
      if (q->progress)
         munmap((void *)q->progress, st->info.vm_page_size ?: 16384);
      if (q->ring)
         munmap(q->ring, q->ring_bytes);
      q->active = false;
   }
   simple_mtx_unlock(&st->queues_lock);

   if (st->vm_status) {
      munmap((void *)st->vm_status, st->vm_status_size);
      st->vm_status = NULL;
   }

   for (unsigned i = 0; i < AGX_AURORA_V2_MAX_QUEUES; i++)
      simple_mtx_destroy(&st->queues[i].lock);
   simple_mtx_destroy(&st->queues_lock);

   free(st);
   dev->aurora_v2 = NULL;
}

/* The word drm/aurora keeps equal to this device's VM error
 * (DRM_AURORA_FEAT_VM_STATUS_ERROR): what DRM_ASAHI_FEATURE_VM_STATUS_MIRROR
 * registers on stock, valid until the VM is destroyed. NULL without it. */
const int32_t *
agx_aurora_v2_vm_status_word(struct agx_device *dev)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || !st->vm_status || st->vm_status_vm_id != dev->vm_id ||
       !(st->info.feat_compat & DRM_AURORA_FEAT_VM_STATUS_ERROR))
      return NULL;

   return &st->vm_status->error;
}

bool
agx_aurora_v2_vm_failed(struct agx_device *dev, int32_t *error)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || !st->vm_status || st->vm_status_vm_id != dev->vm_id)
      return false;

   if (!error)
      return true;

   if (st->info.feat_compat & DRM_AURORA_FEAT_VM_STATUS_ERROR) {
      *error = __atomic_load_n(&st->vm_status->error, __ATOMIC_ACQUIRE);
   } else {
      uint32_t status = __atomic_load_n(&st->vm_status->status, __ATOMIC_ACQUIRE);
      *error = status == DRM_AURORA_VM_STATUS_OK     ? 0
               : status == DRM_AURORA_VM_STATUS_LOST ? -ENODEV
                                                     : -EIO;
   }
   return true;
}

bool
agx_aurora_v2_has_progress_timeline(const struct agx_device *dev)
{
   return dev->aurora_v2 &&
          (dev->aurora_v2->info.feat_compat &
           DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE);
}

bool
agx_aurora_v2_queue_completed_timeline(struct agx_device *dev,
                                       uint32_t queue_id, uint64_t *done_out)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || !(st->info.feat_compat & DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE))
      return false;

   simple_mtx_lock(&st->queues_lock);
   struct agx_aurora_v2_queue *q = agx_aurora_v2_find_queue_locked(st, queue_id);
   bool ok = false;
   if (q && q->progress) {
      *done_out =
         __atomic_load_n(&q->progress->completed_timeline, __ATOMIC_ACQUIRE);
      ok = true;
   }
   simple_mtx_unlock(&st->queues_lock);
   return ok;
}

static ssize_t
agx_aurora_v2_get_params(struct agx_device *dev, void *buf, size_t size)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || size < sizeof(struct drm_asahi_params_global))
      return -EINVAL;

   struct drm_aurora_device_info info = {
      .size = sizeof(info),
   };
   if (agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_GET_INFO, &info)) {
      fprintf(stderr, "DRM_IOCTL_AURORA_GET_INFO failed: %m\n");
      return -errno;
   }
   st->info = info;

   struct drm_asahi_params_global *p = buf;
   memset(p, 0, size);

   p->gpu_generation = info.gpu_generation;
   p->gpu_variant = info.gpu_variant;
   p->gpu_revision = info.gpu_revision;
   p->chip_id = info.chip_id;
   p->num_dies = info.num_dies;
   p->num_clusters_total = info.num_clusters_total;
   p->num_cores_per_cluster = info.num_cores_per_cluster;
   p->max_frequency_khz = 1500000;
   memcpy(p->core_masks, info.core_masks, sizeof(p->core_masks));

   p->vm_start = info.vm_start;
   p->vm_end = info.vm_end;
   p->vm_kernel_min_size = info.vm_kernel_min_size;
   p->max_commands_per_submission =
      (info.max_submit_ring_bytes >= 262144u) ? 256 : 64;
   p->max_attachments = DRM_AURORA_MAX_ATTACHMENTS;
   p->command_timestamp_frequency_hz = info.timestamp_freq_hz;
   p->usc_generation = (info.gpu_generation >= 15) ? 3 : 2;
   if (info.hal_generation >= 300)
      p->gpu_hal_generation = DRM_ASAHI_GPU_HAL_300;
   else if (info.hal_generation >= 200)
      p->gpu_hal_generation = DRM_ASAHI_GPU_HAL_200;
   else
      p->gpu_hal_generation = DRM_ASAHI_GPU_HAL_LEGACY;
   p->memory_limit = info.memory_limit;
   p->client_memory_limit = info.client_memory_limit;
   p->max_mesh_workgroups = info.max_mesh_workgroups;

   uint64_t f = DRM_ASAHI_FEATURE_VM_STATUS |
                DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                DRM_ASAHI_FEATURE_SCHEDULED_QUEUES |
                DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                DRM_ASAHI_FEATURE_FEW_PRIMITIVES |
                DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS |
                DRM_ASAHI_FEATURE_SPARSE_TILES |
                DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                DRM_ASAHI_FEATURE_GEM_RESIDENCY | /* everything stays resident */
                DRM_ASAHI_FEATURE_COMPUTE_TIMEOUT |
                DRM_ASAHI_FEATURE_USERPTR |
                DRM_ASAHI_FEATURE_USERPTR_NO_MEMLOCK |
                DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED |
                DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE;

   if (info.hal_generation < 200)
      f |= DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS;
   /* Partial renders ordered behind the fragment work a render's fragment
    * half waits for, as stock reports them: only where the firmware holds a
    * tiler-heap overflow partial render back while that fragment work is
    * outstanding, the HAL300 protocol (M5, and the A18 Pro on 27.2, which
    * keeps HAL200 silicon). Classic and HAL200 firmware (T6041 26B123 among
    * them) runs the partial render while the render tiles, without its
    * fragment waits. Without the bit, Borealis orders tile hazards in both
    * halves and keeps complete writes of one attachment in order
    * (hk_device::load_hazard_frag, unordered_partial_renders). */
   if (info.hal_generation >= 300 ||
       info.sched_tier >= DRM_AURORA_TIER_SKSM_HAL300)
      f |= DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
   /* As stock reports them: AS builds and mesh output where the kernel takes
    * AS_BUILD and keeps mesh renders apart (Classic, HAL200), whole-attachment
    * renders on HAL300 (and on HAL200 with two render pairs, below). */
   if (info.hal_generation < 300) {
      f |= DRM_ASAHI_FEATURE_BOUNDED_AS_BUILD |
           DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
      if (info.max_tile_buffer_bytes >= 49152)
         f |= DRM_ASAHI_FEATURE_TILE_BUFFER_48K;
   }
   if (info.feat_compat & DRM_AURORA_FEAT_SCRATCH_HELPERS)
      f |= DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH;
   if (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH)
      f |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   if (info.caps & DRM_AURORA_CAP_SOFT_FAULTS)
      f |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   if (info.hal_generation >= 300) {
      f |= DRM_ASAHI_FEATURE_COMPUTE_MATRIX |
           DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES |
           DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS;
   } else if (info.hal_generation >= 200 &&
              agx_aurora_v2_narrows_render_prior(info.feat_compat)) {
      /* A HAL200 kernel reports exact render prefixes and attachment lists
       * only while its queues may run renders on two render pairs. Ask for
       * whole-attachment renders and shader-write markers then, so that
       * prefixes past disjoint renders can be narrowed without skipping
       * memory-writing shaders (agx_aurora_v2_submit()): with a prefix of one,
       * every dependent render waits for the other pair as well. Both packet
       * flags stay HAL300's. */
      f |= DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES |
           DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS;
   }
   /* Where the kernel's kicks wait in firmware for other queues' compute once
    * its stream ends with the memory-scoped flush, which the kernel reports
    * from the board property stock reports it from
    * (Board::firmware_cross_waits). Elsewhere those waits stay on the host. */
   if (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION)
      f |= DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
   if (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS)
      f |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   /* Opt in per packet. Use the same explicit synchronization as on
    * existing multi-channel queues and never spread in both layers. */
   const uint64_t placement = DRM_AURORA_FEAT_COMPUTE_PLACEMENT |
                              DRM_AURORA_FEAT_EXACT_COMPUTE_PRIOR |
                              DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION;
   dev->compute_placement = (info.feat_compat & placement) == placement;
   if (dev->compute_placement ||
       (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_MULTI_CHANNEL))
      f |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   /* Per-dispatch storage: the kernel sizes the compute pool from the
    * program list carried in DRM_AURORA_SUB_RESOURCES. */
   if (info.feat_compat & DRM_AURORA_FEAT_COMPUTE_RESOURCES)
      f |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   /* Per-render storage: the kernel programs each render stage from the
    * program list carried in DRM_AURORA_SUB_RESOURCES. */
   if (info.feat_compat & DRM_AURORA_FEAT_RENDER_RESOURCES)
      f |= DRM_ASAHI_FEATURE_RENDER_RESOURCES;
   /* Its second version, with mesh and object stages
    * (DRM_AURORA_SUB_RENDER_PROGRAMS_V2), and the mesh rendering buffer of an
    * API task stage: Borealis exposes VK_EXT_mesh_shader with the first and
    * taskShader with the second, as on stock. */
   if (info.feat_compat & DRM_AURORA_FEAT_RENDER_RESOURCES_V2)
      f |= DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   if (info.feat_compat & DRM_AURORA_FEAT_TASK_MESH_STORAGE)
      f |= DRM_ASAHI_FEATURE_TASK_MESH_STORAGE;
   /* Compressed multisample depth and stencil, which stock reports on M5 as
    * two bits under one admission rule (g17/mod.rs M5_MSAA_COMPRESSION_FEATURES). */
   if (info.feat_compat & DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION)
      f |= DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION |
           DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION;
   /* The status page's error word is the word stock's mirror keeps
    * (agx_aurora_v2_vm_status_word()); no registration is needed. */
   if (info.feat_compat & DRM_AURORA_FEAT_VM_STATUS_ERROR)
      f |= DRM_ASAHI_FEATURE_VM_STATUS_MIRROR;
   /* Ray queries in render stages and the queue's render scratch reservation,
    * as stock reports them on the A18 Pro and Classic (RENDER_RAY_QUERY): it
    * turns on native GEN1 ray queries and ray-tracing pipelines there.
    * Compute ray queries (agx_compute_ray_query()) come with it, and alone
    * on M5. */
   if (info.feat_compat & DRM_AURORA_FEAT_RENDER_RAY_QUERY)
      f |= DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   if (info.feat_compat & DRM_AURORA_FEAT_ZLS_DEPTH_ONLY)
      f |= DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;
   /* HAL400 (G18G) writes ppp_multisamplectl (0x10019) directly without
    * restricting sample positions and forces depth store (bit 19) on partial
    * renders whenever depth_base != 0. Kernels reporting a 128 KiB tile buffer
    * (aurora-silicon/linux#7044) also admit 40/56/72 B 1x native mixed tiles
    * and 96 KiB (48 B/sample) layered 2x/4x MSAA tiles with scaled
    * isp_sample_ctrl. */
   if (info.hal_generation >= 400) {
      f |= DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS |
           DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE;
      if (info.max_tile_buffer_bytes >= 131072) {
         f |= DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES |
              DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B;
      }
   }
   if (info.feat_compat & DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES)
      f |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   if (info.feat_compat & DRM_AURORA_FEAT_G18_GRAPHICS_SCRATCH)
      f |= DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH;
   p->features = f;

   return sizeof(*p);
}

static struct agx_bo *
agx_aurora_v2_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                       enum agx_bo_flags flags, struct agx_va *va)
{
   assert(!(flags & AGX_BO_EXEC) || (flags & AGX_BO_LOW_VA));

   enum agx_va_flags va_flags = (flags & AGX_BO_LOW_VA) ? AGX_VA_USC : 0;
   if (!va)
      va = agx_va_alloc(dev, size, align, va_flags, 0);
   if (!va) {
      fprintf(stderr, "aurora v2: failed to allocate BO VMA\n");
      return NULL;
   }

   if (dev->vm_id &&
       agx_va_overlaps_runtime_graph_hole(dev->chip, va->addr, size)) {
      agx_va_free(dev, va, false);
      errno = EINVAL;
      return NULL;
   }

   const bool gpu_cached = agx_aurora_cache_mapping(dev->aurora_v2, flags);

   struct drm_aurora_gem_create gc = {
      .size = size,
      .vm_id = dev->vm_id,
      .bind_va = va->addr,
      .bind_prot = DRM_AURORA_VM_PROT_READ |
                   ((flags & AGX_BO_READONLY) ? 0 : DRM_AURORA_VM_PROT_WRITE) |
                   (gpu_cached
                       ? DRM_AURORA_VM_PROT_CACHED
                       : 0),
   };

   if (flags & AGX_BO_WRITEBACK)
      gc.flags |= DRM_AURORA_GEM_WRITEBACK;
   if (!(flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)))
      gc.flags |= DRM_AURORA_GEM_VM_PRIVATE;
   if (dev->vm_id)
      gc.flags |= DRM_AURORA_GEM_BIND_ON_CREATE;

   if (agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_GEM_CREATE, &gc)) {
      int32_t vm_err = 0;
      if ((gc.flags & DRM_AURORA_GEM_BIND_ON_CREATE) &&
          agx_aurora_v2_vm_failed(dev, &vm_err) && vm_err != 0) {
         gc.flags &= ~DRM_AURORA_GEM_BIND_ON_CREATE;
         gc.bind_va = 0;
         gc.bind_prot = 0;
         if (!agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_GEM_CREATE, &gc))
            goto create_ok;
      }
      fprintf(stderr, "DRM_IOCTL_AURORA_GEM_CREATE failed: %m\n");
      agx_va_free(dev, va, false);
      return NULL;
   }

create_ok:

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, gc.handle);
   agx_include_bo_handle(dev, gc.handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));

   bo->dev = dev;
   bo->size = gc.size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = gc.handle;
   bo->prime_fd = -1;
   bo->va = va;
   return bo;
}

static int
agx_aurora_v2_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                      uint32_t count)
{
   if (!count)
      return 0;

   struct drm_aurora_vm_bind_op stack_ops[16];
   struct drm_aurora_vm_bind_op *v2_ops =
      count <= ARRAY_SIZE(stack_ops)
         ? stack_ops
         : calloc(count, sizeof(*v2_ops));
   if (!v2_ops) {
      errno = ENOMEM;
      return -1;
   }

   for (uint32_t i = 0; i < count; i++) {
      struct drm_aurora_vm_bind_op *dst = &v2_ops[i];
      const struct drm_asahi_gem_bind_op *src = &ops[i];
      memset(dst, 0, sizeof(*dst));

      dst->va = src->addr;
      dst->size = src->range;
      dst->bo_offset = src->offset;
      dst->handle = src->handle;

      if (src->flags & DRM_ASAHI_BIND_UNBIND) {
         dst->op = DRM_AURORA_VM_BIND_OP_UNMAP;
         dst->handle = 0;
      } else if (src->flags & DRM_ASAHI_BIND_SPARSE_TILE) {
         dst->op = (src->flags & DRM_ASAHI_BIND_WRITE)
                      ? DRM_AURORA_VM_BIND_OP_MAP_SCRATCH
                      : DRM_AURORA_VM_BIND_OP_MAP_ZERO;
         dst->handle = 0;
         dst->bo_offset = 0;
      } else if (src->flags & DRM_ASAHI_BIND_SINGLE_PAGE) {
         dst->op = DRM_AURORA_VM_BIND_OP_MAP_SINGLE_PAGE;
      } else {
         dst->op = DRM_AURORA_VM_BIND_OP_MAP;
      }

      if (src->flags & DRM_ASAHI_BIND_READ)
         dst->prot |= DRM_AURORA_VM_PROT_READ;
      if (src->flags & DRM_ASAHI_BIND_WRITE)
         dst->prot |= DRM_AURORA_VM_PROT_WRITE;
      if (dst->op != DRM_AURORA_VM_BIND_OP_UNMAP &&
          (dev->aurora_v2->gpu_cached ||
           (dst->op == DRM_AURORA_VM_BIND_OP_MAP &&
            dev->aurora_v2->private_cached &&
            (src->flags & AGX_BIND_CACHED))))
         dst->prot |= DRM_AURORA_VM_PROT_CACHED;
   }

   int ret = 0;
   const uint32_t max_chunk = 1024;
   for (uint32_t off = 0; off < count; off += max_chunk) {
      uint32_t chunk = MIN2(count - off, max_chunk);
      struct drm_aurora_vm_bind bind = {
         .vm_id = dev->vm_id,
         .num_ops = chunk,
         .op_stride = sizeof(*v2_ops),
         .ops_ptr = (uintptr_t)(v2_ops + off),
      };
      ret = agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_VM_BIND, &bind);
      if (ret) {
         int saved_errno = errno;
         /* Best-effort rollback of prior mapped chunks when a multi-chunk bind
          * fails partway through. */
         if (off > 0) {
            for (uint32_t r = 0; r < off; r++) {
               if (v2_ops[r].op != DRM_AURORA_VM_BIND_OP_UNMAP) {
                  v2_ops[r].op = DRM_AURORA_VM_BIND_OP_UNMAP;
                  v2_ops[r].handle = 0;
                  v2_ops[r].bo_offset = 0;
                  v2_ops[r].prot = 0;
               }
            }
            for (uint32_t roff = 0; roff < off; roff += max_chunk) {
               uint32_t rchunk = MIN2(off - roff, max_chunk);
               struct drm_aurora_vm_bind undo = {
                  .vm_id = dev->vm_id,
                  .num_ops = rchunk,
                  .op_stride = sizeof(*v2_ops),
                  .ops_ptr = (uintptr_t)(v2_ops + roff),
               };
               (void)agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_VM_BIND, &undo);
            }
         }
         errno = saved_errno;
         break;
      }
   }
   if (v2_ops != stack_ops)
      free(v2_ops);
   return ret;
}

static void
agx_aurora_v2_bo_mmap(struct agx_device *dev, struct agx_bo *bo,
                      void *fixed_addr, size_t length)
{
   assert(bo->_map == NULL && "not double mapped");

   uint64_t offset;
   if (likely(bo->has_mmap_offset)) {
      offset = bo->mmap_offset;
   } else {
      struct drm_aurora_gem_mmap_offset args = {
         .handle = bo->uapi_handle,
      };
      if (drmIoctl(dev->fd, DRM_IOCTL_AURORA_GEM_MMAP_OFFSET, &args)) {
         fprintf(stderr, "DRM_IOCTL_AURORA_GEM_MMAP_OFFSET failed: %m\n");
         return;
      }
      offset = args.offset;
      bo->mmap_offset = offset;
      bo->has_mmap_offset = true;
   }

   int flags = MAP_SHARED | (fixed_addr ? MAP_FIXED : 0);
   bo->_map_size = length ?: bo->size;
   bo->_map = os_mmap(fixed_addr, bo->_map_size, PROT_READ | PROT_WRITE, flags,
                      dev->fd, offset);
   if (bo->_map == MAP_FAILED) {
      bo->_map = NULL;
      bo->_map_size = 0;
      fprintf(stderr, "aurora v2: mmap failed: size=0x%llx offset=0x%llx %m\n",
              (unsigned long long)bo->size, (unsigned long long)offset);
   }
}

int
agx_aurora_v2_bo_userptr(struct agx_device *dev, void *ptr, size_t size,
                         bool read_only, uint32_t *handle)
{
   struct drm_aurora_gem_userptr args = {
      .userptr = (uintptr_t)ptr,
      .size = size,
      .flags = DRM_AURORA_GEM_VM_PRIVATE |
               (read_only ? DRM_AURORA_GEM_USERPTR_RO : 0),
      .vm_id = dev->vm_id,
   };
   if (drmIoctl(dev->fd, DRM_IOCTL_AURORA_GEM_USERPTR, &args))
      return -errno;
   *handle = args.handle;
   return 0;
}

/* drm/aurora has no shrinker: every BO stays resident, so a request to keep
 * one resident always holds. */
int
agx_aurora_v2_bo_set_resident(struct agx_device *dev, uint32_t handle,
                              bool keep)
{
   (void)dev;
   (void)handle;
   (void)keep;
   return 0;
}

static int
agx_aurora_v2_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                         bool *retained)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st || !(st->info.feat_compat & DRM_AURORA_FEAT_GEM_MADVISE))
      return -ENOTTY;

   struct drm_aurora_gem_madvise args = {
      .handle = handle,
      .madv = dontneed ? DRM_AURORA_GEM_MADV_DONTNEED
                       : DRM_AURORA_GEM_MADV_WILLNEED,
   };

   if (agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_GEM_MADVISE, &args))
      return -errno;

   *retained = args.retained != 0;
   return 0;
}

static int
agx_aurora_v2_bo_bind_object(struct agx_device *dev,
                             struct drm_asahi_gem_bind_object *bind)
{
   /* The UAPI writes timestamps directly to GPU BO VAs; return synthetic ID */
   bind->object_handle = bind->handle;
   return 0;
}

static int
agx_aurora_v2_bo_unbind_object(struct agx_device *dev, uint32_t object_handle)
{
   (void)dev;
   (void)object_handle;
   return 0;
}

static int
agx_aurora_v2_simple_ioctl(struct agx_device *dev, unsigned cmd, void *req)
{
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st) {
      errno = ENODEV;
      return -1;
   }

   if (cmd == DRM_IOCTL_ASAHI_VM_CREATE) {
      struct drm_asahi_vm_create *in = req;
      struct drm_aurora_vm_create v2 = {
         .kernel_start = in->kernel_start,
         .kernel_end = in->kernel_end,
      };
      int ret = agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_VM_CREATE, &v2);
      if (ret)
         return ret;
      size_t pgsz = st->info.vm_page_size ?: 16384;
      void *map = mmap(NULL, pgsz, PROT_READ, MAP_SHARED, dev->fd,
                       (off_t)v2.status_mmap_offset);
      if (map == MAP_FAILED) {
         /* VM_STATUS is advertised even without the optional mirror. */
         int saved_errno = errno;
         struct drm_aurora_vm_destroy destroy = {.vm_id = v2.vm_id};
         agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_VM_DESTROY, &destroy);
         errno = saved_errno;
         return -1;
      }
      if (st->vm_status)
         munmap((void *)st->vm_status, st->vm_status_size);
      st->vm_status = map;
      st->vm_status_size = pgsz;
      st->vm_status_vm_id = v2.vm_id;
      in->vm_id = v2.vm_id;
      return 0;
   }

   if (cmd == DRM_IOCTL_ASAHI_VM_DESTROY) {
      struct drm_asahi_vm_destroy *in = req;
      struct drm_aurora_vm_destroy v2 = { .vm_id = in->vm_id };
      if (st->vm_status && st->vm_status_vm_id == in->vm_id) {
         munmap((void *)st->vm_status, st->vm_status_size);
         st->vm_status = NULL;
         st->vm_status_vm_id = 0;
      }
      return drmIoctl(dev->fd, DRM_IOCTL_AURORA_VM_DESTROY, &v2);
   }

   if (_IOC_TYPE(cmd) == DRM_IOCTL_BASE &&
       _IOC_NR(cmd) == _IOC_NR(DRM_IOCTL_ASAHI_QUEUE_CREATE)) {
      struct drm_asahi_queue_create *in = req;
      /* Aurora accepts no queue flags, including ASYNC_SUBMIT. */
      if (in->flags) {
         errno = EINVAL;
         return -1;
      }
      unsigned sz = _IOC_SIZE(cmd);
      uint32_t timeout_ms = 0;
      if (sz >= offsetof(struct drm_asahi_queue_create, compute_timeout_ms) +
                   sizeof(in->compute_timeout_ms))
         timeout_ms = in->compute_timeout_ms;
      uint32_t ring_bytes = st->info.default_submit_ring_bytes;
      if (st->info.max_submit_ring_bytes >= 262144u)
         ring_bytes = MAX2(ring_bytes, 262144u);
      struct drm_aurora_queue_create v2 = {
         .vm_id = in->vm_id,
         .priority = MIN2(in->priority, DRM_AURORA_PRIORITY_REALTIME),
         .compute_timeout_ms = timeout_ms,
         .usc_exec_base = in->usc_exec_base,
         .ring_bytes = ring_bytes,
      };
      if (sz >= offsetof(struct drm_asahi_queue_create, render_scs_layout) +
                   sizeof(in->render_scs_layout)) {
         /* Older kernels can ignore the tail. Never drop a reservation. */
         if ((in->render_scs_layout[0] || in->render_scs_layout[1]) &&
             !(st->info.feat_compat & DRM_AURORA_FEAT_RENDER_RAY_QUERY)) {
            errno = EOPNOTSUPP;
            return -1;
         }
         memcpy(v2.render_scs_layout, in->render_scs_layout,
                sizeof(v2.render_scs_layout));
      }
      int ret = agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_QUEUE_CREATE, &v2);
      if (ret)
         return ret;

      size_t pgsz = st->info.vm_page_size ?: 16384;
      uint8_t *ring_map = mmap(NULL, v2.ring_bytes, PROT_READ | PROT_WRITE,
                               MAP_SHARED, dev->fd, (off_t)v2.ring_mmap_offset);
      int saved_errno;
      void *prog_map = MAP_FAILED;
      if (ring_map != MAP_FAILED)
         prog_map = mmap(NULL, pgsz, PROT_READ, MAP_SHARED, dev->fd,
                         (off_t)v2.progress_mmap_offset);
      if (prog_map == MAP_FAILED) {
         saved_errno = errno;
         goto fail_queue;
      }

      simple_mtx_lock(&st->queues_lock);
      struct agx_aurora_v2_queue *slot = NULL;
      for (unsigned i = 0; i < AGX_AURORA_V2_MAX_QUEUES; i++) {
         if (!st->queues[i].active) {
            slot = &st->queues[i];
            break;
         }
      }
      if (!slot) {
         simple_mtx_unlock(&st->queues_lock);
         saved_errno = ENOSPC;
         goto fail_queue;
      }

      slot->active = true;
      slot->ordinals_desynced = false;
      slot->queue_id = v2.queue_id;
      slot->ring_bytes = v2.ring_bytes;
      slot->prod_bytes = 0;
      slot->submitted_renders = 0;
      slot->submitted_computes = 0;
      slot->ring = ring_map;
      slot->progress = prog_map;
      simple_mtx_unlock(&st->queues_lock);

      in->queue_id = v2.queue_id;
      return 0;

fail_queue:
      if (prog_map != MAP_FAILED)
         munmap(prog_map, pgsz);
      if (ring_map != MAP_FAILED)
         munmap(ring_map, v2.ring_bytes);
      struct drm_aurora_queue_destroy destroy = {.queue_id = v2.queue_id};
      agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_QUEUE_DESTROY, &destroy);
      errno = saved_errno;
      return -1;
   }

   if (cmd == DRM_IOCTL_ASAHI_QUEUE_DESTROY) {
      struct drm_asahi_queue_destroy *in = req;
      size_t pgsz = st->info.vm_page_size ?: 16384;

      simple_mtx_lock(&st->queues_lock);
      struct agx_aurora_v2_queue *q =
         agx_aurora_v2_find_queue_locked(st, in->queue_id);
      if (q) {
         simple_mtx_lock(&q->lock);
         if (q->progress)
            munmap((void *)q->progress, pgsz);
         if (q->ring)
            munmap(q->ring, q->ring_bytes);
         q->progress = NULL;
         q->ring = NULL;
         q->submitted_renders = 0;
         q->submitted_computes = 0;
         q->ordinals_desynced = false;
         q->active = false;
         simple_mtx_unlock(&q->lock);
      }
      simple_mtx_unlock(&st->queues_lock);

      struct drm_aurora_queue_destroy v2 = { .queue_id = in->queue_id };
      return drmIoctl(dev->fd, DRM_IOCTL_AURORA_QUEUE_DESTROY, &v2);
   }

   if (cmd == DRM_IOCTL_ASAHI_GET_TIME) {
      struct drm_asahi_get_time *in = req;
      struct drm_aurora_get_time v2 = { 0 };
      int ret = drmIoctl(dev->fd, DRM_IOCTL_AURORA_GET_TIME, &v2);
      if (!ret)
         in->gpu_timestamp = v2.gpu_timestamp;
      return ret;
   }

   if (cmd == DRM_IOCTL_ASAHI_GET_PARAMS) {
      struct drm_asahi_get_params *gp = req;
      if (gp->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS) {
         struct drm_asahi_vm_status *vs = (void *)(uintptr_t)gp->pointer;
         if (gp->pad || gp->size < sizeof(*vs)) {
            errno = EINVAL;
            return -1;
         }
         if (!vs) {
            errno = EFAULT;
            return -1;
         }
         if (vs->flags || vs->pad) {
            errno = EINVAL;
            return -1;
         }
         if (vs->vm_id != dev->vm_id ||
             !agx_aurora_v2_vm_failed(dev, &vs->error)) {
            errno = ENOENT;
            return -1;
         }
         return 0;
      }
      if (gp->param_group == DRM_ASAHI_PARAM_GROUP_QUEUE_LIMITS &&
          gp->size >= sizeof(struct drm_asahi_queue_limits)) {
         struct drm_asahi_queue_limits *ql = (void *)(uintptr_t)gp->pointer;
         ql->max_queues = st->info.max_queues;
         ql->max_in_flight_per_queue = st->info.max_in_flight;
         ql->flags = 0;
         ql->pad = 0;
         return 0;
      }
      if (gp->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS_MIRROR) {
         /* The status page's error word is mapped already
          * (agx_vm_status_word()); nothing registers another. */
         errno = EOPNOTSUPP;
         return -1;
      }
   }

   return drmIoctl(dev->fd, cmd, req);
}

static inline uint64_t
agx_aurora_v2_ts_va(struct agx_device *dev, const struct drm_asahi_timestamp *ts)
{
   if (!ts->handle)
      return 0;
   struct agx_bo *bo = agx_lookup_bo(dev, ts->handle);
   if (!bo || !bo->va || ts->offset + sizeof(uint64_t) > bo->size)
      return 0;
   return bo->va->addr + ts->offset;
}

static bool
agx_aurora_v2_helper_is_empty(const struct drm_asahi_helper_program *helper)
{
   return !helper->binary && !helper->cfg && !helper->data;
}

/* KICK reads the submit syncs directly. Attachment and legacy render
 * program arrays can also be copied verbatim, even across a ring wrap.
 * Compute entries need padding and V2 render entries have a longer source
 * stride, so those are still translated individually.
 */
#define CHECK_FIELD(type, field)                                               \
   static_assert(offsetof(struct drm_asahi_##type, field) ==                    \
                    offsetof(struct drm_aurora_##type, field) &&                \
                 sizeof(((struct drm_asahi_##type *)0)->field) ==              \
                    sizeof(((struct drm_aurora_##type *)0)->field),            \
                 #type "." #field)

static_assert(sizeof(struct drm_asahi_sync) == sizeof(struct drm_aurora_sync),
              "sync stride");
CHECK_FIELD(sync, sync_type);
CHECK_FIELD(sync, handle);
CHECK_FIELD(sync, timeline_value);
static_assert((int)DRM_ASAHI_SYNC_SYNCOBJ == (int)DRM_AURORA_SYNC_SYNCOBJ &&
              (int)DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ ==
                 (int)DRM_AURORA_SYNC_TIMELINE_SYNCOBJ &&
              (int)DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE ==
                 (int)DRM_AURORA_SYNC_TIMELINE_CUMULATIVE, "sync types");

static_assert(sizeof(struct drm_asahi_attachment) ==
                 sizeof(struct drm_aurora_attachment), "attachment stride");
CHECK_FIELD(attachment, pointer);
CHECK_FIELD(attachment, size);
CHECK_FIELD(attachment, pad);
CHECK_FIELD(attachment, flags);

static_assert(sizeof(struct drm_asahi_render_program) ==
                 sizeof(struct drm_aurora_render_program), "program stride");
CHECK_FIELD(render_program, stage);
CHECK_FIELD(render_program, primary_bytes);
CHECK_FIELD(render_program, secondary_bytes);
CHECK_FIELD(render_program, linked_bytes);
CHECK_FIELD(render_program, minimum_primary_bytes);
CHECK_FIELD(render_program, auxiliary_count);
CHECK_FIELD(render_program, threadgroup_bytes);
CHECK_FIELD(render_program, imageblock_bytes);
CHECK_FIELD(render_program, multisample_bytes);
CHECK_FIELD(render_program, flags);
static_assert(offsetof(struct drm_asahi_render_program_v2, scs_layout) ==
                 sizeof(struct drm_aurora_render_program_v2), "V2 program prefix");
CHECK_FIELD(render_program_v2, legacy);
CHECK_FIELD(render_program_v2, threads);
CHECK_FIELD(render_program_v2, usage_flags);
#undef CHECK_FIELD

struct agx_aurora_v2_attachments {
   struct drm_aurora_sub_hdr hdr;
   const uint8_t *data;
};

static void
agx_aurora_v2_write_attachments(struct agx_aurora_v2_queue *q,
                                const struct agx_aurora_v2_attachments *att)
{
   if (!att->hdr.count)
      return;

   agx_aurora_v2_ring_write(q, &att->hdr, sizeof(att->hdr));
   agx_aurora_v2_ring_write(q, att->data,
                            att->hdr.size_bytes - sizeof(att->hdr));
}

/* A command's ray-query state as DRM_AURORA_SUB_RAY_QUERY carries it: the
 * sub-block header and its struct drm_aurora_ray_query entries, one for a
 * compute command, two (vertex, fragment) for a render. */
struct agx_aurora_v2_ray_sub {
   struct drm_aurora_sub_hdr hdr;
   struct drm_aurora_ray_query rq[2];
};

/* The sub-block of `sub`'s first `count` entries when any is nonzero: its
 * bytes, or 0 when the command traces no rays. A kernel without the feature
 * bit `feat` takes no such state: -1 with EOPNOTSUPP, never a command that
 * silently drops it. */
static ssize_t
agx_aurora_v2_ray_sub(const struct agx_aurora_v2_state *st, uint64_t feat,
                      struct agx_aurora_v2_ray_sub *sub, unsigned count)
{
   static const struct drm_aurora_ray_query zero;
   bool any = false;
   for (unsigned i = 0; i < count; i++)
      any |= memcmp(&sub->rq[i], &zero, sizeof(zero)) != 0;
   if (!any)
      return 0;
   if (!(st->info.feat_compat & feat)) {
      errno = EOPNOTSUPP;
      return -1;
   }
   const size_t bytes =
      sizeof(sub->hdr) + count * sizeof(struct drm_aurora_ray_query);
   sub->hdr = (struct drm_aurora_sub_hdr){
      .type = DRM_AURORA_SUB_RAY_QUERY,
      .count = count,
      .size_bytes = bytes,
   };
   return bytes;
}

/* A compute command's shader-context scratch and intersection tables (its
 * scs_layout and the 48 bytes after prior_cdm, stock's layout) as
 * DRM_AURORA_SUB_RAY_QUERY: see agx_aurora_v2_ray_sub(). */
static ssize_t
agx_aurora_v2_compute_ray(const struct agx_aurora_v2_state *st,
                          const uint8_t *cmd, size_t size,
                          struct agx_aurora_v2_ray_sub *sub)
{
   struct drm_asahi_cmd_compute_with_prior cp;
   memset(&cp, 0, sizeof(cp));
   memcpy(&cp, cmd, MIN2(size, sizeof(cp)));
   memset(sub, 0, sizeof(*sub));
   sub->rq[0] = (struct drm_aurora_ray_query){
      .scs_layout = cp.scs_layout,
      .auxiliary = cp.cdm_auxiliary_allocation,
      .pad = cp.reserved,
      .intersection_pool = cp.intersection_pool,
      .intersection_pool_bytes = cp.intersection_pool_bytes,
      .intersection_first = cp.intersection_first,
      .intersection_count = cp.intersection_count,
      .intersection_default_program = cp.intersection_default_program,
      .intersection_default_control = cp.intersection_default_control,
   };
   return agx_aurora_v2_ray_sub(st, DRM_AURORA_FEAT_COMPUTE_RAY_QUERY, sub, 1);
}

/* A render's vertex and fragment ray-query stages as DRM_AURORA_SUB_RAY_QUERY:
 * see agx_aurora_v2_ray_sub(). Only the layouts that carry them do: a plain
 * or staged render as long as struct drm_asahi_cmd_render_with_ray_query, not
 * one whose stage-prior or stage-prefix tail takes their place. */
static ssize_t
agx_aurora_v2_render_ray(const struct agx_aurora_v2_state *st,
                         const uint8_t *cmd, size_t size,
                         struct agx_aurora_v2_ray_sub *sub)
{
   struct drm_asahi_cmd_render_with_ray_query r;
   memset(&r, 0, sizeof(r));
   memset(sub, 0, sizeof(*sub));
   memcpy(&r, cmd, MIN2(size, sizeof(r)));
   const uint32_t flags = r.legacy.legacy.flags;
   const bool carries =
      (flags & DRM_ASAHI_RENDER_STAGE_PREFIXES)
         ? size >= sizeof(struct drm_asahi_cmd_render_staged)
         : !(flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS) &&
              size >= sizeof(r);
   if (!carries)
      return 0;
   for (unsigned i = 0; i < 2; i++) {
      const struct drm_asahi_render_ray_query_stage *in = &r.ray_query[i];
      sub->rq[i] = (struct drm_aurora_ray_query){
         .scs_layout = in->scs_layout,
         .auxiliary = in->intersection_aux,
         .pad = in->intersection_pad,
         .intersection_pool = in->intersection_pool,
         .intersection_pool_bytes = in->intersection_pool_bytes,
         .intersection_first = in->intersection_first,
         .intersection_count = in->intersection_count,
         .intersection_default_program = in->intersection_default,
         .intersection_default_control = in->intersection_default_control,
      };
   }
   return agx_aurora_v2_ray_sub(st, DRM_AURORA_FEAT_RENDER_RAY_QUERY, sub, 2);
}

bool
agx_aurora_v2_compute_ray_query(const struct agx_device *dev)
{
   return dev->aurora_v2 && (dev->aurora_v2->info.feat_compat &
                             DRM_AURORA_FEAT_COMPUTE_RAY_QUERY);
}

struct agx_aurora_v2_helper_sub {
   struct drm_aurora_sub_hdr hdr;
   struct drm_aurora_scratch_helper stages[2];
};

/* Tier 3 shaders spill through a USC helper. An unused render stage still
 * occupies its slot, so a fragment-only spill cannot become a vertex spill.
 */
static size_t
agx_aurora_v2_helpers(struct agx_aurora_v2_helper_sub *sub,
                      const struct drm_asahi_helper_program *first,
                      const struct drm_asahi_helper_program *fragment)
{
   if (agx_aurora_v2_helper_is_empty(first) &&
       (!fragment || agx_aurora_v2_helper_is_empty(fragment)))
      return 0;

   unsigned count = fragment ? 2 : 1;
   sub->hdr = (struct drm_aurora_sub_hdr){
      .type = DRM_AURORA_SUB_SCRATCH_HELPERS,
      .count = count,
      .size_bytes = sizeof(sub->hdr) + count * sizeof(sub->stages[0]),
   };
   for (unsigned i = 0; i < count; i++) {
      const struct drm_asahi_helper_program *h = i ? fragment : first;
      sub->stages[i] = (struct drm_aurora_scratch_helper){
         .binary = h->binary,
         .config = h->cfg,
         .data = h->data,
      };
   }
   return sub->hdr.size_bytes;
}

/* Refuse unsupported state before writing any packet, including on kernels
 * predating Tier 3 helpers. Dropping a helper would leave scratch unset.
 */
static bool
agx_aurora_v2_unsupported_state(const struct agx_aurora_v2_state *st,
                                const uint8_t *ptr, const uint8_t *end)
{
   const bool helpers = st->info.feat_compat & DRM_AURORA_FEAT_SCRATCH_HELPERS;
   while (ptr + sizeof(struct drm_asahi_cmd_header) <= end) {
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, ptr, sizeof(hdr));
      ptr += sizeof(hdr);
      if (ptr + hdr.size > end)
         return false;

      if (!helpers && hdr.cmd_type == DRM_ASAHI_CMD_RENDER) {
         struct drm_asahi_cmd_render r;
         memset(&r, 0, sizeof(r));
         memcpy(&r, ptr, MIN2((size_t)hdr.size, sizeof(r)));
         if (!agx_aurora_v2_helper_is_empty(&r.vertex_helper) ||
             !agx_aurora_v2_helper_is_empty(&r.fragment_helper))
            return true;
      } else if (hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         struct drm_asahi_cmd_compute_with_prior c = {0};
         memcpy(&c, ptr, MIN2((size_t)hdr.size, sizeof(c)));
         if (!helpers && !agx_aurora_v2_helper_is_empty(&c.legacy.helper))
            return true;
         if (!(st->info.feat_compat & DRM_AURORA_FEAT_COMPUTE_RAY_QUERY) &&
             (c.scs_layout || c.cdm_auxiliary_allocation || c.reserved ||
              c.intersection_pool || c.intersection_pool_bytes ||
              c.intersection_first || c.intersection_count ||
              c.intersection_default_program || c.intersection_default_control))
            return true;
      }

      ptr += hdr.size;
   }
   return false;
}

/* Exact distance back from the current packet to a prior-submission ordinal
 * `prior` (1-based on this queue), after `q_submitted` packets of the same
 * type in earlier submissions and `count` packets so far in this submission.
 * Falls back conservatively to `count + 1` (the latest packet of earlier
 * submissions) when ordinals are desynced or `prior` exceeds `q_submitted`. */
static uint64_t
agx_aurora_v2_cross_submit_distance(uint64_t q_submitted, bool ordinals_valid,
                                    uint32_t count, uint64_t prior)
{
   if (ordinals_valid && prior > 0 && prior <= q_submitted) {
      uint64_t dist = (q_submitted - prior) + (uint64_t)count + 1;
      return MIN2(dist, (uint64_t)UINT32_MAX);
   }
   return (uint64_t)count + 1;
}

/* A compute command's prior_render (struct drm_aurora_pkt_compute) for hk's
 * render barrier: position `barrier` of this submission (0 for the renders of
 * earlier submissions, DRM_ASAHI_BARRIER_NONE for none) and an exact earlier
 * ordinal `prior`, after `q_submitted` renders in earlier submissions and
 * `renders` render packets of this submission. The kernel counts renders back
 * from the packet: position k is renders - k + 1 back, and an exact ordinal
 * `prior` in an earlier submission is (q_submitted - prior) + renders + 1
 * back. Without DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR the kernel takes 1, the
 * render just before the packet, which ends after any of them. */
static uint64_t
agx_aurora_v2_prior_render(uint64_t feat_compat, uint64_t q_submitted,
                           bool ordinals_valid, uint32_t renders,
                           uint16_t barrier, uint64_t prior)
{
   if (barrier == DRM_ASAHI_BARRIER_NONE && !prior)
      return 0;
   if (!(feat_compat & DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR))
      return 1;
   if (barrier != DRM_ASAHI_BARRIER_NONE && barrier != 0)
      return barrier <= renders ? (uint64_t)renders - barrier + 1 : 1;
   if (barrier == 0)
      return (uint64_t)renders + 1;
   return agx_aurora_v2_cross_submit_distance(q_submitted, ordinals_valid,
                                              renders, prior);
}

/* Exact render distance back from the current packet, distinguishing an
 * earlier-submission prior ((q_submitted - prior) + renders + 1) from the
 * immediately preceding render in this submission (1). */
static uint64_t
agx_aurora_v2_render_distance_exact(uint64_t q_submitted, bool ordinals_valid,
                                    uint32_t renders, uint16_t barrier,
                                    uint64_t prior)
{
   if (barrier == DRM_ASAHI_BARRIER_NONE) {
      return prior != 0
                ? agx_aurora_v2_cross_submit_distance(
                     q_submitted, ordinals_valid, renders, prior)
                : 0;
   }
   if (barrier == 0)
      return (uint64_t)renders + 1;
   return barrier <= renders ? (uint64_t)renders - barrier + 1 : 1;
}

/* Remember a bounded suffix of recent whole-attachment render footprints
 * within this submission. A missing or incomplete footprint, shader write,
 * overlapping span, or longer lookback keeps the conservative barrier. A
 * distance of two skips one packet. */
#define RENDER_LOOKBACK 32

struct agx_aurora_render_span {
   uint64_t start;
   uint64_t end;
};

struct agx_aurora_render_footprint {
   uint8_t count;
   struct agx_aurora_render_span ranges[DRM_AURORA_MAX_ATTACHMENTS];
};

static bool
render_footprint_contains_addr(const struct agx_aurora_render_footprint *fp,
                               uint64_t addr)
{
   if (!addr)
      return true;
   for (uint8_t i = 0; i < fp->count; ++i) {
      if (addr >= fp->ranges[i].start && addr < fp->ranges[i].end)
         return true;
   }
   return false;
}

static void
render_footprint_from_cmd(struct agx_aurora_render_footprint *out,
                          const struct agx_aurora_v2_attachments *fatt,
                          const struct drm_asahi_cmd_render *r)
{
   out->count = 0;
   if (!fatt->hdr.count || fatt->hdr.count > DRM_AURORA_MAX_ATTACHMENTS ||
       !fatt->data ||
       !(r->flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS) ||
       (r->flags & DRM_ASAHI_RENDER_SHADER_WRITES))
      return;

   for (unsigned i = 0; i < fatt->hdr.count; ++i) {
      struct drm_asahi_attachment att;
      memcpy(&att, fatt->data + (size_t)i * sizeof(att), sizeof(att));
      if (!att.size || att.pointer > UINT64_MAX - att.size)
         return;
      out->ranges[i].start = att.pointer;
      out->ranges[i].end = att.pointer + att.size;
   }
   out->count = fatt->hdr.count;

   /* Ensure any active ZLS depth/stencil data or compression metadata base
    * address is covered by the declared attachment spans before allowing this
    * render to participate in exact-prior narrowing. */
   if (!render_footprint_contains_addr(out, r->depth.base) ||
       !render_footprint_contains_addr(out, r->depth.comp_base) ||
       !render_footprint_contains_addr(out, r->stencil.base) ||
       !render_footprint_contains_addr(out, r->stencil.comp_base)) {
      out->count = 0;
   }
}

static bool
render_footprints_overlap(const struct agx_aurora_render_footprint *a,
                          const struct agx_aurora_render_footprint *b)
{
   for (uint8_t i = 0; i < a->count; ++i) {
      for (uint8_t j = 0; j < b->count; ++j) {
         if (a->ranges[i].start < b->ranges[j].end &&
             b->ranges[j].start < a->ranges[i].end)
            return true;
      }
   }
   return false;
}

static bool
disjoint_render_suffix(const struct agx_aurora_render_footprint *recent,
                       const struct agx_aurora_render_footprint *cur,
                       uint32_t renders, uint64_t back)
{
   if (back <= 1 || back > (uint64_t)renders + 1 ||
       back - 1 > RENDER_LOOKBACK || !cur->count)
      return false;

   for (uint32_t i = 1; i < back; ++i) {
      const struct agx_aurora_render_footprint *prev =
         &recent[(renders - i) % RENDER_LOOKBACK];
      if (!prev->count || render_footprints_overlap(prev, cur))
         return false;
   }
   return true;
}

/* A render stage's ta_prior_compute / frag_prior_compute (struct
 * drm_aurora_pkt_render) for Borealis's compute barrier: position `barrier` of
 * this submission (0 for earlier submissions' computes, DRM_ASAHI_BARRIER_NONE
 * for none) and exact earlier ordinal `prior`, after `q_submitted` computes in
 * earlier submissions and `computes` compute packets of this submission.
 * Mirrors agx_aurora_v2_prior_render(). */
static uint64_t
agx_aurora_v2_prior_compute(uint64_t feat_compat, uint64_t q_submitted,
                            bool ordinals_valid, uint32_t computes,
                            uint16_t barrier, uint64_t prior)
{
   if (barrier == DRM_ASAHI_BARRIER_NONE && !prior)
      return 0;
   if (!(feat_compat & DRM_AURORA_FEAT_EXACT_COMPUTE_PRIOR))
      return 1;
   if (barrier != DRM_ASAHI_BARRIER_NONE && barrier != 0)
      return barrier <= computes ? (uint64_t)computes - barrier + 1 : 1;
   if (barrier == 0)
      return (uint64_t)computes + 1;
   return agx_aurora_v2_cross_submit_distance(q_submitted, ordinals_valid,
                                              computes, prior);
}

static int
agx_aurora_v2_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                     struct agx_submit_virt *virt)
{
   (void)virt;
   struct agx_aurora_v2_state *st = dev->aurora_v2;
   if (!st) {
      errno = ENODEV;
      return -1;
   }

   /* Refuse the whole submission before anything reaches the ring, with
    * stock's errno for render helpers. */
   const uint8_t *cmds = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   if (agx_aurora_v2_unsupported_state(st, cmds, cmds + submit->cmdbuf_size)) {
      errno = EOPNOTSUPP;
      return -1;
   }

   simple_mtx_lock(&st->queues_lock);
   struct agx_aurora_v2_queue *q =
      agx_aurora_v2_find_queue_locked(st, submit->queue_id);
   simple_mtx_unlock(&st->queues_lock);
   if (!q) {
      errno = ENOENT;
      return -1;
   }

   simple_mtx_lock(&q->lock);
   if (!q->active || q->queue_id != submit->queue_id || !q->ring) {
      simple_mtx_unlock(&q->lock);
      errno = ENOENT;
      return -1;
   }

   const uint8_t *ptr = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   const uint8_t *end = ptr + submit->cmdbuf_size;
   uint32_t saved_prod = q->prod_bytes;
   int ret = 0;

   /* DRM_ASAHI_SET_COMPUTE_RESOURCES replaces the program list for the
    * following compute commands of this submit (an empty list clears it).
    * Each compute packet carries the current list as DRM_AURORA_SUB_RESOURCES,
    * which describes that packet only. */
   const uint8_t *res_progs = NULL;
   uint32_t res_count = 0;
   /* DRM_ASAHI_SET_RENDER_RESOURCES does the same for the following render
    * commands, whose packets carry it as DRM_AURORA_SUB_RESOURCES, and
    * DRM_ASAHI_SET_RENDER_RESOURCES_V2 (rres_v2) as
    * DRM_AURORA_SUB_RENDER_PROGRAMS_V2. */
   const uint8_t *rres_progs = NULL;
   uint32_t rres_count = 0;
   bool rres_v2 = false;
   /* Fragment ranges order renders across pairs. Compute ranges populate
    * the MCache write table. Each list persists until replaced or cleared
    * and is sent only on packets of its own type. */
   struct agx_aurora_v2_attachments fatt = {0}, catt = {0};
   /* The render and compute packets of the submission so far, which barriers
    * count back over (agx_aurora_v2_prior_render, agx_aurora_v2_prior_compute). */
   uint32_t renders = 0;
   uint32_t computes = 0;
   const bool narrow_render = agx_aurora_render_prior(dev);
   struct agx_aurora_render_footprint recent[RENDER_LOOKBACK];
   bool has_cmds = false;
   bool kick_no_query_access = true;

   while (ptr + sizeof(struct drm_asahi_cmd_header) <= end) {
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, ptr, sizeof(hdr));
      ptr += sizeof(hdr);

      if (ptr + hdr.size > end) {
         errno = EINVAL;
         ret = -1;
         break;
      }

      if (hdr.cmd_type == DRM_ASAHI_SET_COMPUTE_RESOURCES) {
         if (hdr.size % sizeof(struct drm_asahi_compute_program) ||
             (hdr.size && !(st->info.feat_compat &
                            DRM_AURORA_FEAT_COMPUTE_RESOURCES))) {
            errno = EINVAL;
            ret = -1;
            break;
         }
         res_progs = hdr.size ? ptr : NULL;
         res_count = hdr.size / sizeof(struct drm_asahi_compute_program);
      } else if (hdr.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES) {
         if (hdr.size % sizeof(struct drm_asahi_render_program) ||
             (hdr.size && !(st->info.feat_compat &
                            DRM_AURORA_FEAT_RENDER_RESOURCES))) {
            errno = EINVAL;
            ret = -1;
            break;
         }
         rres_progs = hdr.size ? ptr : NULL;
         rres_count = hdr.size / sizeof(struct drm_asahi_render_program);
         rres_v2 = false;
      } else if (hdr.cmd_type == DRM_ASAHI_SET_RENDER_RESOURCES_V2) {
         if (hdr.size % sizeof(struct drm_asahi_render_program_v2) ||
             (hdr.size && !(st->info.feat_compat &
                            DRM_AURORA_FEAT_RENDER_RESOURCES_V2))) {
            errno = EINVAL;
            ret = -1;
            break;
         }
         /* Render program entries cannot carry ray state. An entry with
          * render-stage scratch or intersection tables is refused with
          * EOPNOTSUPP, one with its reserved word set with EINVAL. */
         const uint32_t n = hdr.size / sizeof(struct drm_asahi_render_program_v2);
         bool scs = false, reserved = false;
         for (uint32_t i = 0; i < n; i++) {
            struct drm_asahi_render_program_v2 in;
            memcpy(&in, ptr + (size_t)i * sizeof(in), sizeof(in));
            scs |= (in.usage_flags & DRM_ASAHI_RENDER_PROGRAM_SCS) ||
                   in.scs_layout || in.auxiliary_allocation ||
                   in.intersection_pool || in.intersection_pool_bytes ||
                   in.intersection_first || in.intersection_count ||
                   in.intersection_default_program ||
                   in.intersection_default_control;
            reserved |= in.reserved != 0;
         }
         if (scs || reserved) {
            errno = scs ? EOPNOTSUPP : EINVAL;
            ret = -1;
            break;
         }
         rres_progs = hdr.size ? ptr : NULL;
         rres_count = n;
         rres_v2 = true;
      } else if ((hdr.cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS &&
                  (st->info.feat_compat & DRM_AURORA_FEAT_RENDER_ATTACHMENTS)) ||
                 (hdr.cmd_type == DRM_ASAHI_SET_COMPUTE_ATTACHMENTS &&
                  (st->info.feat_compat & DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS))) {
         const unsigned count = hdr.size / sizeof(struct drm_asahi_attachment);
         if (hdr.size % sizeof(struct drm_asahi_attachment) ||
             count > DRM_AURORA_MAX_ATTACHMENTS) {
            errno = EINVAL;
            ret = -1;
            break;
         }
         struct agx_aurora_v2_attachments *att =
            hdr.cmd_type == DRM_ASAHI_SET_COMPUTE_ATTACHMENTS ? &catt : &fatt;
         const size_t bytes =
            sizeof(att->hdr) + count * sizeof(struct drm_aurora_attachment);
         att->data = count ? ptr : NULL;
         att->hdr = (struct drm_aurora_sub_hdr){
            .type = DRM_AURORA_SUB_ATTACHMENTS,
            .count = count,
            .size_bytes = count ? bytes : 0,
         };
      } else if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER) {
         struct drm_asahi_cmd_render r;
         memset(&r, 0, sizeof(r));
         memcpy(&r, ptr, MIN2((size_t)hdr.size, sizeof(r)));

         struct {
            struct drm_aurora_pkt_hdr hdr;
            struct drm_aurora_pkt_render body;
         } pkt;
         memset(&pkt, 0, sizeof(pkt));
         pkt.hdr.type = DRM_AURORA_PKT_RENDER;
         pkt.hdr.size_bytes = sizeof(pkt);

         pkt.body.vdm_ctrl_stream_base = r.vdm_ctrl_stream_base;
         pkt.body.isp_scissor_base = r.isp_scissor_base;
         pkt.body.isp_dbias_base = r.isp_dbias_base;
         pkt.body.isp_oclqry_base = r.isp_oclqry_base;
         pkt.body.depth_base = r.depth.base;
         pkt.body.depth_comp_base = r.depth.comp_base;
         pkt.body.stencil_base = r.stencil.base;
         pkt.body.stencil_comp_base = r.stencil.comp_base;
         pkt.body.zls_ctrl = r.zls_ctrl;
         pkt.body.ppp_ctrl = r.ppp_ctrl;
         pkt.body.ppp_multisamplectl = r.ppp_multisamplectl;
         pkt.body.width_px = r.width_px;
         pkt.body.height_px = r.height_px;
         pkt.body.layers = r.layers;
         pkt.body.samples = r.samples;
         pkt.body.sample_size_bytes = r.sample_size_B;
         pkt.body.utile_width_px = r.utile_width_px;
         pkt.body.utile_height_px = r.utile_height_px;
         pkt.body.isp_merge_upper_x = r.isp_merge_upper_x;
         pkt.body.isp_merge_upper_y = r.isp_merge_upper_y;
         pkt.body.isp_zls_pixels = r.isp_zls_pixels;
         pkt.body.depth_stride_bytes = r.depth.stride;
         pkt.body.depth_comp_stride_bytes = r.depth.comp_stride;
         pkt.body.stencil_stride_bytes = r.stencil.stride;
         pkt.body.stencil_comp_stride_bytes = r.stencil.comp_stride;
         pkt.body.depth_clear_value = r.isp_bgobjdepth;
         pkt.body.isp_bgobjvals = r.isp_bgobjvals;

         uint32_t rflags = 0;
         if (r.flags & DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES)
            rflags |= DRM_AURORA_RENDER_PROCESS_EMPTY_TILES;
         if (r.flags & DRM_ASAHI_RENDER_DBIAS_IS_INT)
            rflags |= DRM_AURORA_RENDER_DBIAS_IS_INT;
         if (r.flags & DRM_ASAHI_RENDER_FEW_PRIMITIVES)
            rflags |= DRM_AURORA_RENDER_FEW_PRIMITIVES;
         /* HAL200 kernels refuse both flags, which this backend asks for there
          * only to narrow prefixes (render_footprint_from_cmd()). */
         const bool hal200 =
            st->info.hal_generation >= 200 && st->info.hal_generation < 300;
         if ((r.flags & DRM_ASAHI_RENDER_SHADER_WRITES) && !hal200)
            rflags |= DRM_AURORA_RENDER_SHADER_WRITES;
         if (r.flags & DRM_ASAHI_RENDER_VERTEX_SCRATCH)
            rflags |= DRM_AURORA_RENDER_VERTEX_SCRATCH;
         if (r.flags & DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING)
            rflags |= DRM_AURORA_RENDER_NO_VERTEX_CLUSTERING;
         if ((r.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS) && !hal200)
            rflags |= DRM_AURORA_RENDER_WHOLE_ATTACHMENTS;
         if (r.flags & DRM_ASAHI_RENDER_MESH_OUTPUT)
            rflags |= DRM_AURORA_RENDER_MESH_OUTPUT;
         pkt.body.render_flags = rflags;

         pkt.body.bg.usc_offset = r.bg.usc;
         pkt.body.bg.rsrc_spec =
            ((uint64_t)r.bg_rsrc_spec_hi << 32) | r.bg.rsrc_spec;
         pkt.body.eot.usc_offset = r.eot.usc;
         pkt.body.eot.rsrc_spec =
            ((uint64_t)r.bg_eot_rsrc_spec_hi << 32) | r.eot.rsrc_spec;
         pkt.body.partial_bg.usc_offset = r.partial_bg.usc;
         pkt.body.partial_bg.rsrc_spec =
            ((uint64_t)r.bg_partial_rsrc_spec_hi << 32) |
            r.partial_bg.rsrc_spec;
         pkt.body.partial_eot.usc_offset = r.partial_eot.usc;
         pkt.body.partial_eot.rsrc_spec =
            ((uint64_t)r.bg_eot_partial_rsrc_spec_hi << 32) |
            r.partial_eot.rsrc_spec;
         pkt.body.sampler_heap = r.sampler_heap;
         pkt.body.sampler_count = r.sampler_count;

         uint64_t prior_vdm = 0, prior_cdm = 0;
         if (hdr.size >= sizeof(struct drm_asahi_cmd_render_with_prior)) {
            struct drm_asahi_cmd_render_with_prior rp;
            memcpy(&rp, ptr, sizeof(rp));
            prior_vdm = rp.prior_vdm;
            prior_cdm = rp.prior_cdm;
         }

         const bool ordinals_valid = !q->ordinals_desynced;
         const uint64_t frag_render_exact =
            agx_aurora_v2_render_distance_exact(q->submitted_renders,
                                                ordinals_valid, renders,
                                                hdr.vdm_barrier, prior_vdm);
         const uint64_t frag_compute = agx_aurora_v2_prior_compute(
            st->info.feat_compat, q->submitted_computes, ordinals_valid,
            computes, hdr.cdm_barrier, prior_cdm);
         uint64_t ta_render_exact =
            !(r.flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) ? frag_render_exact
                                                            : 0;
         uint64_t ta_compute = frag_compute;

         if (r.flags & DRM_ASAHI_RENDER_STAGE_PREFIXES) {
            if (hdr.size >= sizeof(struct drm_asahi_cmd_render_staged)) {
               struct drm_asahi_cmd_render_staged rs;
               memcpy(&rs, ptr, sizeof(rs));
               ta_render_exact = agx_aurora_v2_render_distance_exact(
                  q->submitted_renders, ordinals_valid, renders,
                  rs.stage_prefixes.ta_vdm_barrier,
                  rs.stage_prefixes.ta_prior_vdm);
               ta_compute = agx_aurora_v2_prior_compute(
                  st->info.feat_compat, q->submitted_computes, ordinals_valid,
                  computes, rs.stage_prefixes.ta_cdm_barrier,
                  rs.stage_prefixes.ta_prior_cdm);
            } else if (hdr.size >=
                       sizeof(struct drm_asahi_cmd_render_with_stage_prefixes)) {
               struct drm_asahi_cmd_render_with_stage_prefixes rs;
               memcpy(&rs, ptr, sizeof(rs));
               ta_render_exact = agx_aurora_v2_render_distance_exact(
                  q->submitted_renders, ordinals_valid, renders,
                  rs.ta_vdm_barrier, rs.ta_prior_vdm);
               ta_compute = agx_aurora_v2_prior_compute(
                  st->info.feat_compat, q->submitted_computes, ordinals_valid,
                  computes, rs.ta_cdm_barrier, rs.ta_prior_cdm);
            }
         } else if ((r.flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS) &&
                    hdr.size >=
                       sizeof(struct drm_asahi_cmd_render_with_stage_prior)) {
            struct drm_asahi_cmd_render_with_stage_prior rs;
            memcpy(&rs, ptr, sizeof(rs));
            ta_compute = agx_aurora_v2_prior_compute(
               st->info.feat_compat, q->submitted_computes, ordinals_valid,
               computes, rs.ta_cdm_barrier, rs.ta_prior_cdm);
         }

         /* A split TA prefix is independent of attachment ordering. Only
          * narrow the fragment wait (and a matching TA wait) when every
          * skipped render in this submit has a known disjoint write. */
         bool render_prior_narrow = false;
         if (narrow_render) {
            struct agx_aurora_render_footprint cur;
            render_footprint_from_cmd(&cur, &fatt, &r);
            render_prior_narrow =
               disjoint_render_suffix(recent, &cur, renders, frag_render_exact);
            struct agx_aurora_render_footprint *dst =
               &recent[renders % RENDER_LOOKBACK];
            dst->count = cur.count;
            if (cur.count) {
               memcpy(dst->ranges, cur.ranges,
                      cur.count * sizeof(cur.ranges[0]));
            }
         }

         pkt.body.frag_prior_render =
            render_prior_narrow ? frag_render_exact : (frag_render_exact != 0);
         const bool split_ta =
            (st->info.feat_compat & DRM_AURORA_FEAT_EXACT_RENDER_PRIOR) &&
            ta_render_exact > 1 &&
            (frag_render_exact == 0 || ta_render_exact > frag_render_exact);
         pkt.body.ta_prior_render =
            (split_ta || (render_prior_narrow && ta_render_exact == frag_render_exact))
               ? ta_render_exact
               : (ta_render_exact != 0);
         pkt.body.frag_prior_compute = frag_compute;
         pkt.body.ta_prior_compute = ta_compute;

         struct {
            struct drm_aurora_sub_hdr hdr;
            struct drm_aurora_sub_timestamps ts;
         } ts_sub;
         bool emit_ts = (r.ts_vtx.start.handle | r.ts_vtx.end.handle |
                         r.ts_frag.start.handle | r.ts_frag.end.handle) != 0;
         size_t total_sz = sizeof(pkt);
         if (emit_ts) {
            memset(&ts_sub, 0, sizeof(ts_sub));
            ts_sub.hdr.type = DRM_AURORA_SUB_TIMESTAMPS;
            ts_sub.hdr.count = 1;
            ts_sub.hdr.size_bytes = sizeof(ts_sub);
            ts_sub.ts.ta_start_va = agx_aurora_v2_ts_va(dev, &r.ts_vtx.start);
            ts_sub.ts.ta_end_va = agx_aurora_v2_ts_va(dev, &r.ts_vtx.end);
            ts_sub.ts.frag_start_va = agx_aurora_v2_ts_va(dev, &r.ts_frag.start);
            ts_sub.ts.frag_end_va = agx_aurora_v2_ts_va(dev, &r.ts_frag.end);
            if (ts_sub.ts.ta_start_va | ts_sub.ts.ta_end_va |
                ts_sub.ts.frag_start_va | ts_sub.ts.frag_end_va) {
               total_sz += sizeof(ts_sub);
               pkt.hdr.size_bytes = total_sz;
            } else {
               emit_ts = false;
            }
         }

         struct drm_aurora_sub_hdr rres_sub;
         size_t rres_sz = 0;
         if (rres_count) {
            rres_sz = sizeof(rres_sub) +
                      (size_t)rres_count *
                         (rres_v2 ? sizeof(struct drm_aurora_render_program_v2)
                                  : sizeof(struct drm_aurora_render_program));
            memset(&rres_sub, 0, sizeof(rres_sub));
            rres_sub.type = rres_v2 ? DRM_AURORA_SUB_RENDER_PROGRAMS_V2
                                    : DRM_AURORA_SUB_RESOURCES;
            rres_sub.count = rres_count;
            rres_sub.size_bytes = rres_sz;
            total_sz += rres_sz;
         }
         struct {
            struct drm_aurora_sub_hdr hdr;
            struct drm_aurora_g18_render_resources res;
         } g18_rres_sub;
         size_t g18_rres_sz = 0;
         if (r.flags & DRM_ASAHI_RENDER_G18_RESOURCES) {
            if (!(st->info.feat_compat &
                  DRM_AURORA_FEAT_G18_GRAPHICS_SCRATCH)) {
               errno = EOPNOTSUPP;
               ret = -1;
               break;
            }
            if (rres_count ||
                (r.flags & (DRM_ASAHI_RENDER_STAGE_PREFIXES |
                            DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS)) ||
                hdr.size != sizeof(struct drm_asahi_cmd_render_g18)) {
               errno = EINVAL;
               ret = -1;
               break;
            }
            struct drm_asahi_g18_render_resources in;
            memcpy(&in,
                   ptr + offsetof(struct drm_asahi_cmd_render_g18, resources),
                   sizeof(in));
            memset(&g18_rres_sub, 0, sizeof(g18_rres_sub));
            g18_rres_sub.hdr.type = DRM_AURORA_SUB_G18_RENDER_RESOURCES;
            g18_rres_sub.hdr.count = 1;
            g18_rres_sub.hdr.size_bytes = sizeof(g18_rres_sub);
            g18_rres_sub.res = (struct drm_aurora_g18_render_resources){
               .version = in.version,
               .flags = in.flags,
               .vertex_registers_16 = in.vertex_registers_16,
               .vertex_scratch_bytes = in.vertex_scratch_bytes,
               .vertex_staging_16 = in.vertex_staging_16,
               .fragment_registers_16 = in.fragment_registers_16,
               .fragment_scratch_bytes = in.fragment_scratch_bytes,
               .fragment_staging_16 = in.fragment_staging_16,
            };
            memcpy(g18_rres_sub.res.tile_registers_16, in.tile_registers_16,
                   sizeof(g18_rres_sub.res.tile_registers_16));
            memcpy(g18_rres_sub.res.tile_staging_16, in.tile_staging_16,
                   sizeof(g18_rres_sub.res.tile_staging_16));
            memcpy(g18_rres_sub.res.reserved, in.reserved,
                   sizeof(g18_rres_sub.res.reserved));
            g18_rres_sz = sizeof(g18_rres_sub);
            total_sz += g18_rres_sz;
         }
         total_sz += fatt.hdr.size_bytes;
         struct agx_aurora_v2_ray_sub rq_sub;
         const ssize_t rq_sz =
            agx_aurora_v2_render_ray(st, ptr, hdr.size, &rq_sub);
         if (rq_sz < 0) {
            ret = -1;
            break;
         }
         struct agx_aurora_v2_helper_sub helper_sub;
         const size_t helper_sz =
            agx_aurora_v2_helpers(&helper_sub, &r.vertex_helper, &r.fragment_helper);
         total_sz += helper_sz;
         total_sz += rq_sz;
         if (total_sz > DRM_AURORA_MAX_PKT_BYTES) {
            fprintf(stderr,
                    "aurora: render packet with %u resource programs exceeds "
                    "%u bytes\n",
                    rres_count, (unsigned)DRM_AURORA_MAX_PKT_BYTES);
            errno = EINVAL;
            ret = -1;
            break;
         }
         pkt.hdr.size_bytes = total_sz;

         if (!agx_aurora_v2_ring_has_space(q, total_sz)) {
            errno = ENOSPC;
            ret = -1;
            break;
         }
         agx_aurora_v2_ring_write(q, &pkt, sizeof(pkt));
         if (emit_ts)
            agx_aurora_v2_ring_write(q, &ts_sub, sizeof(ts_sub));
         if (rres_sz) {
            agx_aurora_v2_ring_write(q, &rres_sub, sizeof(rres_sub));
            if (rres_v2) {
               const size_t stride = sizeof(struct drm_asahi_render_program_v2);
               for (uint32_t i = 0; i < rres_count; i++)
                  agx_aurora_v2_ring_write(q, rres_progs + i * stride,
                                           sizeof(struct drm_aurora_render_program_v2));
            } else {
               agx_aurora_v2_ring_write(q, rres_progs, rres_sz - sizeof(rres_sub));
            }
         }
         if (g18_rres_sz)
            agx_aurora_v2_ring_write(q, &g18_rres_sub, g18_rres_sz);
         agx_aurora_v2_write_attachments(q, &fatt);
         if (rq_sz)
            agx_aurora_v2_ring_write(q, &rq_sub, rq_sz);
         if (helper_sz)
            agx_aurora_v2_ring_write(q, &helper_sub, helper_sz);
         renders++;
         has_cmds = true;
      } else if (hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         struct drm_asahi_cmd_compute c;
         memset(&c, 0, sizeof(c));
         memcpy(&c, ptr, MIN2((size_t)hdr.size, sizeof(c)));

         struct {
            struct drm_aurora_pkt_hdr hdr;
            struct drm_aurora_pkt_compute body;
         } pkt;
         memset(&pkt, 0, sizeof(pkt));
         pkt.hdr.type = DRM_AURORA_PKT_COMPUTE;
         pkt.hdr.size_bytes = sizeof(pkt);

         pkt.body.cdm_ctrl_stream_base = c.cdm_ctrl_stream_base;
         pkt.body.cdm_ctrl_stream_end = c.cdm_ctrl_stream_end;
         pkt.body.sampler_heap = c.sampler_heap;
         pkt.body.sampler_count = c.sampler_count;
         uint32_t cflags = 0;
         if (c.flags & DRM_ASAHI_COMPUTE_USES_MATRIX)
            cflags |= DRM_AURORA_COMPUTE_USES_MATRIX;
         if (c.flags & DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION)
            cflags |= DRM_AURORA_COMPUTE_VISIBLE_COMPLETION;
         if (c.flags & DRM_ASAHI_COMPUTE_AS_BUILD)
            cflags |= DRM_AURORA_COMPUTE_AS_BUILD;
         /* The kernel shares a work state among the command and those before
          * it only when it touches no query, as stock does. */
         if ((c.flags & DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS) &&
             (st->info.feat_compat & DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS))
            cflags |= DRM_AURORA_COMPUTE_NO_QUERY_ACCESS;
         if (!(c.flags & DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS))
            kick_no_query_access = false;
         pkt.body.compute_flags = cflags;

         uint64_t prior_vdm = 0, prior_cdm = 0;
         if (hdr.size >=
             offsetof(struct drm_asahi_cmd_compute_with_prior, prior_cdm) +
                sizeof(uint64_t)) {
            struct drm_asahi_cmd_compute_with_prior cp;
            memset(&cp, 0, sizeof(cp));
            memcpy(&cp, ptr, MIN2((size_t)hdr.size, sizeof(cp)));
            prior_vdm = cp.prior_vdm;
            prior_cdm = cp.prior_cdm;
         }
         pkt.body.prior_render = agx_aurora_v2_prior_render(
            st->info.feat_compat, q->submitted_renders, !q->ordinals_desynced,
            renders, hdr.vdm_barrier, prior_vdm);
         if (dev->compute_placement) {
            pkt.body.compute_flags |=
               (c.flags & AGX_PLACEMENT_LIGHT) ? DRM_AURORA_COMPUTE_COST_LIGHT :
               (c.flags & AGX_PLACEMENT_HEAVY) ? DRM_AURORA_COMPUTE_COST_HEAVY :
                                                 DRM_AURORA_COMPUTE_COST_AUTO;
            pkt.body.prior_compute = agx_aurora_v2_prior_compute(
               st->info.feat_compat, q->submitted_computes,
               !q->ordinals_desynced, computes, hdr.cdm_barrier, prior_cdm);
         } else {
            pkt.body.prior_compute =
               hdr.cdm_barrier != DRM_ASAHI_BARRIER_NONE || prior_cdm != 0;
         }

         struct {
            struct drm_aurora_sub_hdr hdr;
            struct drm_aurora_sub_timestamps ts;
         } ts_sub;
         bool emit_ts = (c.ts.start.handle | c.ts.end.handle) != 0;
         size_t total_sz = sizeof(pkt);
         if (emit_ts) {
            memset(&ts_sub, 0, sizeof(ts_sub));
            ts_sub.hdr.type = DRM_AURORA_SUB_TIMESTAMPS;
            ts_sub.hdr.count = 1;
            ts_sub.hdr.size_bytes = sizeof(ts_sub);
            ts_sub.ts.compute_start_va = agx_aurora_v2_ts_va(dev, &c.ts.start);
            ts_sub.ts.compute_end_va = agx_aurora_v2_ts_va(dev, &c.ts.end);
            if (ts_sub.ts.compute_start_va | ts_sub.ts.compute_end_va)
               total_sz += sizeof(ts_sub);
            else
               emit_ts = false;
         }

         struct drm_aurora_sub_hdr res_sub;
         size_t res_sz = 0;
         if (res_count) {
            res_sz = sizeof(res_sub) +
                     (size_t)res_count * sizeof(struct drm_aurora_compute_program);
            memset(&res_sub, 0, sizeof(res_sub));
            res_sub.type = DRM_AURORA_SUB_RESOURCES;
            res_sub.count = res_count;
            res_sub.size_bytes = res_sz;
            total_sz += res_sz;
         }
         struct {
            struct drm_aurora_sub_hdr hdr;
            struct drm_aurora_g18_compute_resources res;
         } g18_res_sub;
         size_t g18_res_sz = 0;
         if (c.flags & DRM_ASAHI_COMPUTE_G18_RESOURCES) {
            if (!(st->info.feat_compat &
                  DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES)) {
               errno = EOPNOTSUPP;
               ret = -1;
               break;
            }
            if (res_count ||
                hdr.size != sizeof(struct drm_asahi_cmd_compute_g18)) {
               errno = EINVAL;
               ret = -1;
               break;
            }
            struct drm_asahi_g18_compute_resources in;
            memcpy(&in,
                   ptr + offsetof(struct drm_asahi_cmd_compute_g18, resources),
                   sizeof(in));
            memset(&g18_res_sub, 0, sizeof(g18_res_sub));
            g18_res_sub.hdr.type = DRM_AURORA_SUB_G18_COMPUTE_RESOURCES;
            g18_res_sub.hdr.count = 1;
            g18_res_sub.hdr.size_bytes = sizeof(g18_res_sub);
            g18_res_sub.res = (struct drm_aurora_g18_compute_resources){
               .version = in.version,
               .flags = in.flags,
               .registers_16 = in.registers_16,
               .scratch_bytes = in.scratch_bytes,
               .spectpr_scratch_bytes = in.spectpr_scratch_bytes,
               .staging_16 = in.staging_16,
               .constant_registers_16 = in.constant_registers_16,
               .constant_scratch_bytes = in.constant_scratch_bytes,
               .constant_staging_16 = in.constant_staging_16,
               .local_bytes = in.local_bytes,
               .imageblock_stride = in.imageblock_stride,
               .variable_shared_bytes = in.variable_shared_bytes,
               .local_size = {in.local_size[0], in.local_size[1],
                              in.local_size[2]},
               .reserved = in.reserved,
            };
            g18_res_sz = sizeof(g18_res_sub);
            total_sz += g18_res_sz;
         }
         total_sz += catt.hdr.size_bytes;
         struct agx_aurora_v2_ray_sub rq_sub;
         const ssize_t rq_sz =
            agx_aurora_v2_compute_ray(st, ptr, hdr.size, &rq_sub);
         if (rq_sz < 0) {
            ret = -1;
            break;
         }
         struct agx_aurora_v2_helper_sub helper_sub;
         const size_t helper_sz =
            agx_aurora_v2_helpers(&helper_sub, &c.helper, NULL);
         total_sz += helper_sz;
         total_sz += rq_sz;
         if (total_sz > DRM_AURORA_MAX_PKT_BYTES) {
            fprintf(stderr,
                    "aurora: compute packet with %u resource programs exceeds "
                    "%u bytes\n",
                    res_count, (unsigned)DRM_AURORA_MAX_PKT_BYTES);
            errno = EINVAL;
            ret = -1;
            break;
         }
         pkt.hdr.size_bytes = total_sz;

         if (!agx_aurora_v2_ring_has_space(q, total_sz)) {
            errno = ENOSPC;
            ret = -1;
            break;
         }
         agx_aurora_v2_ring_write(q, &pkt, sizeof(pkt));
         if (emit_ts)
            agx_aurora_v2_ring_write(q, &ts_sub, sizeof(ts_sub));
         if (res_sz) {
            agx_aurora_v2_ring_write(q, &res_sub, sizeof(res_sub));
            for (uint32_t i = 0; i < res_count; i++) {
               struct drm_asahi_compute_program in;
               memcpy(&in, res_progs + (size_t)i * sizeof(in), sizeof(in));
               const struct drm_aurora_compute_program out = {
                  .primary_bytes = in.primary_bytes,
                  .secondary_bytes = in.secondary_bytes,
                  .linked_bytes = in.linked_bytes,
                  .minimum_primary_bytes = in.minimum_primary_bytes,
                  .threadgroup_bytes = in.threadgroup_bytes,
                  .threads = in.threads,
                  .flags = in.flags,
               };
               agx_aurora_v2_ring_write(q, &out, sizeof(out));
            }
         }
         if (g18_res_sz)
            agx_aurora_v2_ring_write(q, &g18_res_sub, g18_res_sz);
         agx_aurora_v2_write_attachments(q, &catt);
         if (rq_sz)
            agx_aurora_v2_ring_write(q, &rq_sub, rq_sz);
         if (helper_sz)
            agx_aurora_v2_ring_write(q, &helper_sub, helper_sz);
         computes++;
         has_cmds = true;
      }

      ptr += hdr.size;
   }

   if (!ret) {
      __atomic_thread_fence(__ATOMIC_RELEASE);
      /* One KICK takes the whole submission with its in- and out-syncs
       * (struct drm_aurora_kick); EAGAIN and EINTR are retried and go on
       * where they stopped. */
      uint64_t kick_flags = 0;
      if (has_cmds && kick_no_query_access &&
          (st->info.feat_compat & DRM_AURORA_FEAT_KICK_NO_QUERY_ACCESS))
         kick_flags |= DRM_AURORA_KICK_NO_QUERY_ACCESS;
      struct drm_aurora_kick kick = {
         .queue_id = q->queue_id,
         .prod_bytes = q->prod_bytes,
         .in_sync_count = submit->in_sync_count,
         .out_sync_count = submit->out_sync_count,
         .syncs_ptr = submit->syncs,
         .flags = kick_flags,
      };
      ret = agx_aurora_v2_ioctl(dev, DRM_IOCTL_AURORA_KICK, &kick);
      if (!ret) {
         q->submitted_renders += renders;
         q->submitted_computes += computes;
      } else {
         int err = errno;
         /* Packets from ring_cons on were not submitted. A refusal (ENOMEM,
          * ENOSPC) committed none of them and changed no out-sync; any other
          * failure left a fence carrying it in every out-sync. */
         uint32_t cons =
            __atomic_load_n(&q->progress->ring_cons, __ATOMIC_ACQUIRE);
         if ((err == ENOMEM || err == ENOSPC) && cons != saved_prod)
            err = EIO;
         if (cons != saved_prod)
            q->ordinals_desynced = true;
         q->prod_bytes = cons;
         errno = err;
      }
   } else {
      q->prod_bytes = saved_prod;
   }

   simple_mtx_unlock(&q->lock);

   return ret;
}

const agx_device_ops_t agx_aurora_v2_ops = {
   .bo_alloc = agx_aurora_v2_bo_alloc,
   .bo_bind = agx_aurora_v2_bo_bind,
   .bo_mmap = agx_aurora_v2_bo_mmap,
   .bo_mmap_independent = true,
   .get_params = agx_aurora_v2_get_params,
   .submit = agx_aurora_v2_submit,
   .bo_bind_object = agx_aurora_v2_bo_bind_object,
   .bo_unbind_object = agx_aurora_v2_bo_unbind_object,
   .simple_ioctl = agx_aurora_v2_simple_ioctl,
   .bo_munmap = agx_drm_bo_munmap,
   .bo_free = agx_drm_bo_close,
   .bo_madvise = agx_aurora_v2_bo_madvise,
};
