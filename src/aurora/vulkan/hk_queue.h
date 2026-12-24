/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_gpu_waits.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_pack.h"
#include "hk_private.h"
#include "hk_queue_flush.h"
#include "hk_sync.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "c11/threads.h"
#include "vk_queue.h"

struct hk_device;
struct hk_pack_cache;
struct hk_packed_submit;
struct hk_render_packet;

void hk_apply_zls_depth_only(const struct agx_device *dev,
                             const struct hk_cs *cs,
                             struct drm_asahi_cmd_render *c);

static inline void
hk_queue_apply_absorbed_timestamps(const struct hk_sync_absorbed_ts *abs,
                                   struct drm_asahi_timestamp *primary_end,
                                   struct drm_asahi_timestamp end_copies[8],
                                   bool allow_copies)
{
   (void)allow_copies;
   unsigned copy_idx = 0;
   for (unsigned a = 0; a < abs->count; ++a) {
      const struct drm_asahi_timestamp ts = {
         .handle = abs->ts[a].handle,
         .offset = abs->ts[a].offset_B,
      };
      assert(ts.handle != 0);
      if (!primary_end->handle) {
         *primary_end = ts;
      } else {
         assert(allow_copies);
         assert(copy_idx < 8u);
         end_copies[copy_idx++] = ts;
      }
   }
}

/* Queues advertised per family when the kernel reports independent queues
 * (DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES), and the most Vulkan queues of one
 * device that keep a kernel queue of their own (hk_queue_independent_budget()).
 */
#define HK_ADVERTISED_QUEUES 8u

struct hk_host_qcopy_worker {
   mtx_t lock;
   cnd_t work_cond;
   cnd_t done_cond;
   bool lock_init;
   bool started;
   bool stop;
   bool disabled;
   int32_t stop_atomic;
   thrd_t thread;

   /* Host-signalled DRM timeline syncobj for this queue, initialized to point
    * 1 when dev->host_qcopy_enabled. Each armed host-qcopy job (including
    * trailing-signal barrier jobs while inflight > 0) advances next_point; the
    * worker signals timeline_syncobj at host_point via
    * DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL only after destination writes are
    * published with a release fence. */
   uint32_t timeline_syncobj;
   uint64_t next_point;
   uint64_t completed_point;
   int32_t inflight;
   /* Active jobs that write VkBuffers (op_count > 0) or own deferred user
    * output signals (signal_count > 0), requiring subsequent signal-bearing
    * submissions on this queue to FIFO-defer their signals behind the worker.
    * Pure ts_alias jobs with signal_count == 0 do not increment this counter. */
   int32_t signal_barrier_inflight;

   /* Active struct hk_host_qcopy_job nodes in FIFO order. */
   struct list_head jobs;

   uint64_t stats_offloaded_jobs;
   uint64_t stats_offloaded_cs;
   uint64_t stats_offloaded_ops;
   uint64_t stats_fallback_cs;
   uint64_t stats_fb_nonpure;
   uint64_t stats_fb_same_war;
   uint64_t stats_fb_same_waw;
   uint64_t stats_fb_other;
   uint64_t stats_conflict_waits;
   uint64_t stats_conflict_war_ts;
   uint64_t stats_conflict_war_qa;
   uint64_t stats_conflict_waw_dst;
   uint64_t stats_conflict_waw_untracked;
   uint64_t stats_conflict_waw_range;
   uint64_t stats_conflict_waw_imm;
   uint64_t stats_conflict_alias;
   uint64_t stats_conflict_events;
};

/* Kernel queues one hk_queue may spread its independent work over. */
#define HK_QUEUE_SIBLINGS_MAX 4

/* Per-queue ring of private binary syncobjs tracking asynchronous submissions
 * (DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT), sized above the kernel's per-queue
 * depth (32). Must be a power of two. */
#define HK_ASYNC_FENCE_RING 64u

/* Render stages with ray-query scratch, in drm_asahi_queue_create
 * render_scs_layout order. */
#define HK_RENDER_RQ_VERTEX   (1u << 0)
#define HK_RENDER_RQ_FRAGMENT (1u << 1)

#define HK_HOST_SEQ_MAX_SLOTS 64

struct hk_host_seq_slot {
   uint64_t signalled_value;
   uint64_t drm_gen; /* even = stable, odd = drm_id transition in progress */
   uint32_t drm_id;
   uint32_t generation; /* odd = active, even = retired/free */
   bool sib_used;
};

struct hk_queue {
   struct vk_queue vk;

   struct {
      /* Asahi kernel queue ID, UINT32_MAX until the first GPU submission. */
      uint32_t id;

      /* The render stages (HK_RENDER_RQ_*) whose ray-query scratch the
       * kernel queue reserves, which sizes its render free list. Only a
       * queue that runs such a render gets one, and only for the stages it
       * has run ray queries in: each stage's reservation scales with the
       * GPU core count, and the kernel places every queue's free list as
       * one contiguous block in one bounded window. */
      uint8_t render_rq;

      /* Whether the active kernel queue accepted
       * DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT. */
      bool async_submit;

      /* Timeline syncobj backing the queue */
      uint32_t syncobj;

      /* Ring-idx used with virtgpu, equal to priority + 1 */
      uint32_t virt_ring_idx;

      /* Current maximum timeline value for the queue's syncobj. If the
       * syncobj's value equals timeline_value, then all work is complete.
       */
      uint64_t timeline_value;

      /* The highest timeline value a host wait or syncobj query has seen
       * signalled, updated monotonically via hk_queue_note_signalled(). Every
       * value at or below it is complete. */
      uint64_t signalled_value;
      /* Monotonic timestamp (ns) and highest timeline point covered by it,
       * advanced monotonically by hk_queue_note_signalled() before publishing
       * signalled_value so observed-duration retirement never uses a stale
       * timestamp from an earlier point. */
      uint64_t signalled_ns;
      uint64_t signalled_ns_point;

      /* Dedicated timeline syncobj holding waits from submissions without
       * control streams (queue_submit_empty()). Keeping them off
       * queue->drm.syncobj prevents this queue's own prior GPU work from
       * chaining into an empty wait's fence and forcing self-waits. */
      uint32_t empty_wait_syncobj;

      /* Current maximum timeline value for empty_wait_syncobj. */
      uint64_t empty_wait_value;

      /* Latest point on empty_wait_syncobj that received the waits of a
       * submission without control streams (queue_submit_empty()), 0 once it
       * is known complete. Later kernel submissions of this queue wait for it. */
      uint64_t empty_wait_point;

      /* Highest empty_wait_point already folded into queue->drm.syncobj by an
       * empty submission that also signalled outputs. */
      uint64_t empty_wait_folded_point;

      /* Highest queue->drm.syncobj timeline point installed outside a primary
       * queue KICK (e.g. queue_submit_empty transfer or sibling kernel queue);
       * while signalled_value < non_kick_timeline_point, timeline queries fall
       * back to drmSyncobjQuery instead of the queue progress page. */
      uint64_t non_kick_timeline_point;

      /* Latest empty_wait_syncobj point transferred from an unsignalled wait
       * not proven pure device-internal GPU-submitted; 0 once complete. */
      uint64_t empty_wait_external_point;

      /* Latest queue->drm.syncobj point submitted with an unsignalled wait not
       * proven pure device-internal GPU-submitted; 0 once complete. */
      uint64_t external_wait_point;

      /* Dedicated timeline syncobj holding copies of materialized external
       * wait fences from non-empty submissions (created only when
       * dev->host_qreset_enabled), so host-side timestamp reset checks observe
       * external wait completion without waiting for the entire GPU submission
       * to retire. ext_wait_covered_point records the queue timeline_value
       * whose external waits are covered by ext_wait_pending_point. */
      uint32_t ext_wait_syncobj;
      uint64_t ext_wait_value;
      uint64_t ext_wait_pending_point;
      uint64_t ext_wait_covered_point;

      /* Latest timeline point of a submission carrying commands on each
       * subqueue (VDM / CDM), cleared to 0 once observed complete. Used so a
       * leading TOP_OF_PIPE timestamp on one subqueue takes the ordered
       * carrier whenever the other subqueue still has incomplete work. */
      uint64_t last_sq_point[HK_SYNC_NUM_SQ];

      /* Latest timeline point of a submission carrying a GPU query reset
       * (vkCmdResetQueryPool), cleared to 0 once observed complete. A submit
       * that ends with compute after a reset clears the queue tail, yet its
       * reset may still be running when the next submit's leading TOP_OF_PIPE
       * start stamp would latch. */
      uint64_t last_query_reset_point;

      /* Latest timeline point of a submission that raised the part of the
       * queue barrier tail (queue->sync.tail) a leading TOP_OF_PIPE
       * timestamp is ordered after (stamp_tail() in hk_sync.c), cleared to 0
       * once observed complete. Because queue->sync.tail holds monotonic
       * ordinals that never reset to 0, tracking its timeline point lets
       * leading TOP_OF_PIPE timestamps re-engage the fast path once the
       * barrier's source work has finished. */
      uint64_t last_tail_point;

      /* Latest timeline point of a submission using VkEvent commands, cleared
       * to 0 once observed complete. While live, host-CPU query copy stays on
       * the GPU so a conflicting submit cannot block a host vkSetEvent(). */
      uint64_t last_event_point;

      /* Latest timeline point of a submission containing a host-signaled
       * VkEvent wait (alias_host_wait), cleared atomically to 0 once observed
       * complete. While live, subsequent CBs submitted on any device queue
       * eagerly patch their late-descriptor lazy-twin sites to full emulation
       * because the host may create a custom-border sampler or minLod > base
       * image view before calling vkSetEvent(). */
      uint64_t pending_host_wait_point;

      /* Latest timeline / empty-wait points of a submission carrying an
       * unsignalled timeline/external wait (not proven pure device-internal
       * GPU work), cleared atomically to 0 once observed complete. While live,
       * subsequent CBs submitted on any device queue eagerly patch their
       * late-descriptor lazy-twin sites to full emulation because the host may
       * create a custom-border sampler or minLod > base image view and update
       * late descriptors before signalling the semaphore. */
      uint64_t pending_external_wait_point;
      uint64_t pending_empty_external_wait_point;
   } drm;

   /* Host-CPU async query copy worker state for this queue. */
   struct hk_host_qcopy_worker host_qcopy;

   /* M5 submissions whose command memory is still pinned, oldest first
    * (hk_cmd_pool.c), and the number of reaps since the oldest was last
    * seen complete. Guarded by the device's cmd_pending_lock; cmd_link is
    * in the device's cmd_pending_queues while cmd_pending is not empty. */
   struct list_head cmd_pending;
   struct list_head cmd_link;
   unsigned cmd_stalled;

   /* In-flight asynchronous submissions (guarded by dev->async_fences.lock).
    * Each async ioctl publishes syncobjs[tail & (RING - 1)] before issuing
    * DRM_IOCTL_ASAHI_SUBMIT and appends it as a binary out_sync;
    * hk_device_check_async_fences() inspects entries from head so late worker
    * errors surface as VK_ERROR_DEVICE_LOST even when vm_status_mirror stays
    * zero, no further submission follows, or a concurrent waiter observes the
    * API signal before the submit ioctl returns. */
   struct {
      struct list_head link;
      uint32_t syncobjs[HK_ASYNC_FENCE_RING];
      bool has_fence[HK_ASYNC_FENCE_RING];
      bool submitting[HK_ASYNC_FENCE_RING];
      bool checked[HK_ASYNC_FENCE_RING];
      uint64_t head;
      uint64_t tail;
      bool linked;
   } async_fences;

   /* Device-lifetime command storage for the G17P SSTT maintenance encoder.
    * Sparse image remaps submit this record before their signal operations. */
   struct agx_bo *g17p_sstt_flush_bo;

   /* Lazy command storage for an ordered end-stamp carrier when a leading
    * TOP_OF_PIPE timestamp cannot safely ride on the first command's start. */
   struct agx_bo *ts_carrier_bo;

   /* Lazy command storage for the memory-scoped cache flush that ends a
    * submission whose command buffers deferred host availability
    * (hk_sync_defer_host_flush()). */
   struct agx_bo *host_flush_bo;

   /* Kinds of streams this queue has ever run, see hk_sync.h. */
   struct hk_sync_queue sync;
   /* Counts restarts of sync's ordinals (a new kernel queue or sibling use):
    * a binary semaphore's record of them is only valid in its generation
    * (hk_gpu_waits.h). */
   uint64_t gpu_wait_generation;

   /* Transient per-submit cache valid only during hk_queue_submit() under
    * vk_queue_lock(): avoids repeating drmSyncobjQuery() across lazy-twin,
    * host-qreset, and submit-body wait checks for the same submit wait list. */
   bool waits_known_internal_active;
   struct hk_cover_shadow *cover_pending;
   const struct vk_queue_submit *cover_submit;
   bool cover_inputs_ready; /* No pending host or external dependencies. */
   uint32_t waits_known_internal_wait_count;
   const struct vk_sync_wait *waits_known_internal_waits;

   /* Scratch for queue_submit: the resolved sync fields of each stream
    * occurrence of the submission being built (hk_sync_resolve_submit()). */
   struct util_dynarray sync_resolved;
   /* CDM ordinal and dependency map for host query copy removal. */
   struct util_dynarray qcopy_remap;
   /* Scratch for submit-time bare CDM timestamp carrier coalescing/absorption. */
   struct util_dynarray absorb_mask;
   struct util_dynarray absorb_ts;

   /* Rollback log for queue->sync before the submission being built, restored
    * when the kernel refuses it without taking any of it
    * (hk_drm_submit_refusal()). */
   struct hk_sync_queue_undo sync_undo;
   /* Reusable command payload buffer for DRM_IOCTL_ASAHI_SUBMIT. */
   struct util_dynarray submit_payload;

   /* Reusable scratch for submit packing (hk_pack_runs()). */
   struct {
      struct util_dynarray members;
      struct util_dynarray runs;
      struct util_dynarray commands;
      struct util_dynarray out_map;
      /* Per member: the fused compute-pair plan and its elision state. */
      struct util_dynarray fused;
      struct util_dynarray plans;
      struct util_dynarray planned_suppressed;
      struct util_dynarray suppressed_arr;
      struct util_dynarray run_sup;
      /* Buffers the packets read until they complete: their streams, the
       * fused shaders' code, uniform loaders and root tables. */
      struct util_dynarray extra_bos;
      struct hk_packed_submit *packets;
      unsigned packets_cap;
      /* Observed completion durations for repeated multi-CB looping
       * submissions, used to budget packets safely below firmware timeouts. */
      struct hk_pack_obs_entry obs[HK_PACK_OBS_SLOTS];
      uint32_t obs_pending;
      uint64_t obs_epoch;
      uint64_t obs_tick;
   } pack;

   /* Per-queue LRU cache of immutable packed compute submissions. */
   struct hk_pack_cache *pack_cache;

   /* Reusable scratch and packets for submit-time render packing
    * (hk_render_pack_runs()). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray runs;
      struct util_dynarray targets;
      struct util_dynarray slice_cs;
      struct util_dynarray aux_cs;
      struct util_dynarray table_rebases;
      struct hk_render_packet *packets;
      unsigned packets_cap;
      struct hk_cmd_buffer *slices;
      unsigned slices_cap;
      struct agx_bo *pre_bo;
      struct agx_bo *table_bo;
   } rpack;

   /* Reusable scratch for submit-time deferred leading timestamp detachment
    * (hk_lead_ts_detach_submit()). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray cs_buf;
      struct hk_cmd_buffer *wrappers;
      unsigned wrappers_cap;
   } lead_ts_detach;

   /* Scratch buffers for submit-time materialization of host-aliased
    * timestamps that conflict with a later GPU-kept command in the same
    * submission. Reused across submits and freed in hk_queue_finish(). */
   struct {
      struct util_dynarray commands;
      struct util_dynarray cbs;
      struct util_dynarray cs_buf;
      struct util_dynarray pass_recs;
   } ts_mat;

   /* Compute kick (hk_compute_kick.c). watched is set at device creation
    * for a queue whose priority class has a kick queue. The rest is
    * protected by the kicker's lock. */
   struct {
      bool watched;

      /* Timeline point of the last submission with compute work, 0 once
       * the kicker has seen it complete. */
      uint64_t pending;

      /* Active packed global-atomic submissions guarded against concurrent
       * kick-queue activation (protected by the kicker's lock). */
      unsigned packed_atomics_inflight;
      uint64_t packed_atomics_point;

      /* Kicker thread only: the queue timeline value last seen, and when
       * the next kick is due if it stays there (0: not yet seen). */
      uint64_t seen;
      int64_t due_ns;
   } kick;
   /* G17P sibling kernel queues (N = HK_G17P_SIBLING_QUEUES on G17P,
    * otherwise 1, which is off; see hk_queue.c). Submissions that depend on no earlier submission and hold only plain
    * compute streams take turns over N kernel queues, the primary (drm.id)
    * and N - 1 siblings, so consecutive ones may run side by side. Every
    * kernel queue signals the same timeline (drm.syncobj), whose points
    * complete in order, so fences, semaphores and the queue's completed
    * point keep covering all earlier work. Command ordinals are per kernel
    * queue; sync.submitted keeps counting every command of the queue.
    */
   struct {
      /* Kernel queues in the rotation, the primary included; 1 is off. */
      uint32_t count;
      /* Next kernel queue in the rotation. */
      uint32_t next;
      /* Sibling kernel queue IDs ([0] unused), UINT32_MAX until first use. */
      uint32_t id[HK_QUEUE_SIBLINGS_MAX];
      /* Whether each sibling kernel queue accepted ASYNC_SUBMIT. */
      bool async_submit[HK_QUEUE_SIBLINGS_MAX];
      /* Commands submitted to each kernel queue, per subqueue. */
      uint64_t submitted[HK_QUEUE_SIBLINGS_MAX][HK_SYNC_NUM_SQ];
      /* A sibling has run work since the primary kernel queue started, so
       * its ordinals no longer equal sync.submitted. */
      bool used;
      /* Timeline point of the latest submission to a sibling. */
      uint64_t last_point;
      /* Timeline point of the latest packed submission containing global
       * atomics; sibling routing stays off until it completes. */
      uint64_t packed_atomic_point;
   } sib;

   /* Per-queue lazy command pool + reusable helper CB slots for cross-CB
    * Gen9 storage-RT decompression prepends. */
   struct hk_g17p_storage_queue_state g17p_storage;

   /* Device-owned host_seq slot and opaque (generation, slot) handle. */
   struct hk_host_seq_slot *host_seq_slot;
   const void *host_seq_src;
};

/* A timestamp carrier already waits for the entire prior command prefix.
 * Only an SSTT flush prepends a command that does not name that prefix. */
static inline bool
hk_queue_submit_can_lower_gpu_waits(bool exact_ordinals, bool allow_gpu_waits,
                                    bool replaced, bool flush_sstt)
{
   return exact_ordinals && allow_gpu_waits && !replaced && !flush_sstt;
}

static inline struct hk_device *
hk_queue_device(struct hk_queue *queue)
{
   return (struct hk_device *)queue->vk.base.device;
}

static inline void
hk_queue_note_signalled_at(struct hk_queue *queue, uint64_t point,
                           uint64_t now_ns)
{
   uint64_t seen = p_atomic_read(&queue->drm.signalled_value);
   if (seen >= point)
      return;

   uint64_t seen_ns = p_atomic_read(&queue->drm.signalled_ns);
   while (seen_ns < now_ns) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_ns, seen_ns, now_ns);
      if (prev == seen_ns)
         break;
      seen_ns = prev;
   }

   uint64_t seen_pt = p_atomic_read(&queue->drm.signalled_ns_point);
   while (seen_pt < point) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_ns_point, seen_pt, point);
      if (prev == seen_pt)
         break;
      seen_pt = prev;
   }

   while (seen < point) {
      const uint64_t prev =
         p_atomic_cmpxchg(&queue->drm.signalled_value, seen, point);
      if (prev == seen)
         break;
      seen = prev;
   }

   struct hk_host_seq_slot *slot = queue->host_seq_slot;
   if (slot != NULL) {
      uint64_t sseen = __atomic_load_n(&slot->signalled_value, __ATOMIC_RELAXED);
      while (sseen < point) {
         if (__atomic_compare_exchange_n(&slot->signalled_value, &sseen, point,
                                         false, __ATOMIC_RELEASE,
                                         __ATOMIC_RELAXED))
            break;
      }
   }
}

void hk_queue_set_drm_id(struct hk_queue *queue, uint32_t id);

static inline void
hk_queue_set_sib_used(struct hk_queue *queue, bool used)
{
   p_atomic_set(&queue->sib.used, used);
   if (queue->host_seq_slot != NULL)
      __atomic_store_n(&queue->host_seq_slot->sib_used, used, __ATOMIC_RELEASE);
}

static inline void
hk_queue_note_signalled(struct hk_queue *queue, uint64_t point)
{
   if (p_atomic_read(&queue->drm.signalled_value) >= point)
      return;
   hk_queue_note_signalled_at(queue, point, (uint64_t)os_time_get_nano());
}


/* Whether a queue publishes API signals from its cumulative queue timeline
 * because independent engines or sibling kernel queues may finish out of
 * order. */
static inline bool
hk_queue_uses_cumulative_signals(const struct agx_device *dev)
{
   return agx_chip_submission_model(dev->chip) == AGX_SUBMISSION_MODEL_DUAL ||
          (dev->params.features & DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES) != 0;
}

/* Whether a non-chunked submission with output signals can publish them
 * atomically inside DRM_IOCTL_ASAHI_SUBMIT via cumulative signals. */
static inline bool
hk_queue_kernel_cumulative_supported(const struct agx_device *dev,
                                     bool cumulative_signals,
                                     bool chunk_timelines,
                                     unsigned signal_count)
{
   return cumulative_signals && !chunk_timelines && signal_count > 0 &&
          (dev->params.features & DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS) != 0;
}

/* gpu_waits_token is what hk_gpu_waits_begin_submit() returned before the
 * submit ioctl on the direct path; with forward it is unused. */
static inline VkResult
hk_queue_finish_submit_signals(
   struct hk_device *dev, struct hk_queue *queue, struct vk_queue_submit *submit,
   uint64_t gpu_waits_token, VkResult result, unsigned ordered,
   uint64_t queue_point,
   VkResult (*forward)(struct hk_device *, struct hk_queue *,
                       struct vk_queue_submit *))
{
   /* With fallback transfers, this is where the payload becomes visible.
    * The direct path began before the submit ioctl. */
   if (forward) {
      gpu_waits_token = 0;
      if (result == VK_SUCCESS)
         gpu_waits_token = hk_gpu_waits_begin_submit(dev, submit->signal_count,
                                                     submit->signals);
      else
         hk_gpu_waits_forget_submit_signals(dev, submit->signal_count,
                                           submit->signals);
      const VkResult signal_result = forward(dev, queue, submit);
      if (result == VK_SUCCESS)
         result = signal_result;
   }

   hk_gpu_waits_end_submit(dev, queue, gpu_waits_token, submit->signal_count,
                           submit->signals, result, ordered, queue_point);
   return result;
}

/* Give the scheduler a cost class only for a single known grid. A
 * 64K-thread arithmetic sweep put the crossover between 256 and 384
 * iterations (about 48M and 72M thread instructions). Leave a band
 * below 64M to measured history. Avoid an overflowing work product. */
static inline uint32_t
hk_placement_cost(uint64_t threads, unsigned dispatches, bool indirect,
                  uint16_t ops)
{
   if (!threads || threads == UINT64_MAX || dispatches != 1 || indirect || !ops)
      return 0;

   const uint64_t heavy = UINT64_C(1) << 26;
   if (threads >= heavy || threads * ops >= heavy)
      return AGX_PLACEMENT_HEAVY;
   if (threads * ops <= heavy / 2)
      return AGX_PLACEMENT_LIGHT;
   return 0;
}

/* Whether a VkQueue should open sibling compute kernel queues to overlap
 * independent compute kicks within the same context. Not where the kernel
 * already spreads each queue's independent compute over several firmware
 * queues (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL): both would fan out. */
static inline bool
hk_queue_sibling_compute_supported(const struct agx_device *dev,
                                   bool exact_prior)
{
   const uint64_t required = DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                             DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS;
   return !dev->is_virtio && !(dev->debug & AGX_DBG_1QUEUE) && exact_prior &&
          hk_queue_uses_cumulative_signals(dev) &&
          (dev->params.features & required) == required &&
          !(dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL);
}

/* Whether a device/queue may execute pure host-mapped TIMESTAMP
 * vkCmdCopyQueryPoolResults streams asynchronously on a per-queue host-CPU
 * worker thread instead of stalling the GPU compute queue. */
static inline bool
hk_queue_host_qcopy_supported(const struct agx_device *dev)
{
   return !dev->is_virtio && !(dev->debug & AGX_DBG_SYNC) &&
          agx_chip_is_admitted(dev->chip);
}

/* Whether a device may elide pure VK_QUERY_TYPE_TIMESTAMP vkCmdResetQueryPool
 * command buffers and control streams on the host (enabled on
 * NO_QUERY_ACCESS devices). */
static inline bool
hk_queue_host_qreset_supported(const struct agx_device *dev)
{
   return !dev->is_virtio && !(dev->debug & AGX_DBG_TRACE) &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) != 0;
}

/* Whether a device may pack aliased end-timestamps onto a producing stream and
 * fall back to queue->ts_carrier_bo carriers when host qcopy cannot satisfy a
 * consumer. */
static inline bool
hk_queue_ts_alias_pack_supported(const struct agx_device *dev,
                                 bool host_qcopy_enabled)
{
   return host_qcopy_enabled && hk_ts_carrier_supported(dev->chip) &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) != 0;
}

struct hk_host_qcopy_op;
struct hk_host_ts_alias_op;
struct hk_ts_query_reset;

void hk_host_qcopy_execute_ops(struct hk_device *dev,
                               const struct hk_host_qcopy_op *ops,
                               unsigned op_count, const int32_t *stop_flag);
void hk_host_ts_alias_execute(const struct hk_host_ts_alias_op *ops,
                              unsigned op_count);
enum hk_host_qcopy_fb_reason {
   HK_HOST_QCOPY_FB_NONE     = 0,
   HK_HOST_QCOPY_FB_SAME_WAR = 1,
   HK_HOST_QCOPY_FB_SAME_WAW = 2,
};

unsigned hk_host_qcopy_select_streams_ex(struct hk_cmd_buffer *const *cmds,
                                         unsigned count,
                                         uint32_t current_alias_gen,
                                         bool *strip_mask,
                                         uint8_t *fb_reasons,
                                         unsigned stream_count,
                                         unsigned *op_count_out);
unsigned hk_host_qcopy_select_streams(struct hk_cmd_buffer *const *cmds,
                                      unsigned count,
                                      uint32_t current_alias_gen,
                                      bool *strip_mask,
                                      unsigned stream_count,
                                      unsigned *op_count_out);
enum hk_host_qcopy_conflict_bits {
   HK_HOST_QCOPY_CONFLICT_WAR_TS            = 1u << 0,
   HK_HOST_QCOPY_CONFLICT_WAR_QA            = 1u << 1,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED = 1u << 2,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE     = 1u << 3,
   HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM       = 1u << 4,
   HK_HOST_QCOPY_CONFLICT_WAW_DST =
      HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED |
      HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE |
      HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM,
   HK_HOST_QCOPY_CONFLICT_ALIAS             = 1u << 5,
   HK_HOST_QCOPY_CONFLICT_EVENTS            = 1u << 6,
};

uint32_t hk_host_qcopy_ops_conflict_mask(const struct hk_host_qcopy_op *ops,
                                         unsigned op_count,
                                         uint32_t job_alias_gen,
                                         uint32_t current_alias_gen,
                                         struct hk_cmd_buffer *const *cmds,
                                         unsigned count,
                                         const bool *skip_mask,
                                         unsigned skip_count);
bool hk_host_qcopy_ops_conflict(const struct hk_host_qcopy_op *ops,
                                unsigned op_count, uint32_t job_alias_gen,
                                uint32_t current_alias_gen,
                                struct hk_cmd_buffer *const *cmds,
                                unsigned count);
void hk_host_qcopy_worker_init(struct hk_device *dev, struct hk_queue *queue);
void hk_host_qcopy_worker_finish(struct hk_device *dev, struct hk_queue *queue);
void hk_host_qcopy_worker_wait_idle(struct hk_device *dev,
                                    struct hk_queue *queue);
void hk_device_wait_host_qcopy_idle(struct hk_device *dev);
void hk_device_wait_host_qcopy_range(struct hk_device *dev,
                                     uint32_t pool_handle, uint64_t start_B,
                                     uint64_t end_B);
void hk_device_flush_ready_host_ts_aliases(struct hk_device *dev,
                                           uint32_t pool_handle,
                                           uint64_t start_B, uint64_t end_B);
void hk_device_wait_host_qcopy_dst_bo(struct hk_device *dev,
                                      const struct agx_bo *bo);
bool hk_device_host_qcopy_overlaps_resets(
   struct hk_device *dev, const struct hk_ts_query_reset *resets,
   unsigned reset_count);
VkResult hk_host_qcopy_wait_pending_inputs(
   struct hk_device *dev, const struct vk_queue_submit *submit);
VkResult hk_host_qcopy_enqueue_direct(
   struct hk_device *dev, struct hk_queue *queue, uint64_t wait_point,
   uint64_t empty_wait_point, const struct hk_host_qcopy_op *ops,
   unsigned op_count, uint32_t alias_gen, uint32_t signal_count,
   const struct vk_sync_signal *signals);
VkResult hk_host_qcopy_enqueue_ts_alias_direct(
   struct hk_device *dev, struct hk_queue *queue, uint64_t wait_point,
   uint64_t empty_wait_point, const struct hk_host_ts_alias_op *ops,
   unsigned op_count, uint32_t signal_count,
   const struct vk_sync_signal *signals);

VkResult hk_queue_init(struct hk_device *dev,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

VkResult hk_queue_init_kick(struct hk_device *dev,
                           enum drm_asahi_priority priority,
                           struct hk_queue **out);

void hk_queue_finish(struct hk_device *dev, struct hk_queue *queue);

void hk_device_quiesce_lost_submissions(struct hk_device *dev);
void hk_queue_host_seq_init(struct hk_device *dev, struct hk_queue *queue);
void hk_queue_host_seq_finish(struct hk_device *dev, struct hk_queue *queue);
enum vk_host_seq_status hk_queue_host_seq_status(struct vk_device *vk_dev,
                                                 const void *src, uint32_t seq);
bool hk_queue_host_seq_passed(struct vk_device *vk_dev, const void *src,
                              uint32_t seq);
void hk_device_wait_submitted(struct hk_device *dev, uint64_t timeout_ns);

/* The first command buffer of the submission whose recording failed, or NULL.
 * Such a command buffer is not executable (vkEndCommandBuffer returned its
 * error) and its streams may be incomplete. */
struct vk_command_buffer *
hk_submit_first_errored_cmd_buffer(const struct vk_queue_submit *submit);

uint32_t hk_submit_aggregate_flags(const struct vk_queue_submit *submit,
                                   struct vk_command_buffer **errored_out);

void hk_submit_mark_skipped_timeline_waits(const struct vk_sync_wait *waits,
                                           uint32_t wait_count,
                                           bool *skip_out);

VkResult hk_queue_submit_bind_sparse_memory(struct hk_device *device,
                                            struct vk_queue_submit *submission);

VkResult hk_queue_try_host_reset_submit(struct hk_device *dev,
                                        struct hk_queue *queue,
                                        struct vk_queue_submit *submit,
                                        unsigned *elided_prefix,
                                        bool *untouched);

unsigned hk_host_qreset_select_streams(struct hk_cmd_buffer *const *cmds,
                                       unsigned count, bool *strip_mask,
                                       unsigned stream_count,
                                       unsigned *reset_count_out,
                                       unsigned *same_submit_fb_out);

bool hk_queue_has_pending_external_wait(struct hk_device *dev,
                                        struct hk_queue *queue);
bool hk_queue_has_pending_host_wait(struct hk_device *dev,
                                    struct hk_queue *queue);
bool hk_device_has_pending_external_wait(struct hk_device *dev,
                                         struct hk_queue *queue);
bool hk_submit_has_external_wait(struct hk_device *dev,
                                 const struct vk_queue_submit *submit);
bool hk_submit_forces_full_lazy_twins(struct hk_device *dev,
                                      struct hk_queue *queue,
                                      const struct vk_queue_submit *submit,
                                      bool *submit_has_host_wait_out,
                                      bool *submit_has_external_wait_out);
bool hk_queue_has_pending_external_wait_for_qreset(struct hk_device *dev,
                                                   struct hk_queue *queue);
bool hk_queue_track_external_waits(struct hk_device *dev,
                                   struct hk_queue *queue,
                                   const struct vk_queue_submit *submit,
                                   uint64_t *ext_wait_new_point_out);
void hk_queue_note_external_wait_submit(struct hk_queue *queue,
                                        bool ext_wait_tracked,
                                        uint64_t ext_wait_new_point);

uint32_t hk_queue_independent_budget(struct hk_device *dev);

bool hk_pack_atomics_allowed(struct hk_device *dev, struct hk_queue *queue);

enum drm_asahi_priority hk_queue_resolve_drm_priority(
   enum agx_chip chip, const VkDeviceQueueCreateInfo *pCreateInfo,
   uint32_t index_in_family);

void hk_queue_share(struct hk_device *dev, struct hk_queue *queue);

VkResult hk_queue_ensure_ts_carrier(struct hk_device *dev,
                                    struct hk_queue *queue);
bool hk_render_pack_overflow_stamps_ok(const struct hk_device *dev);

#define HK_QUEUE_PACK_PACKETS_MAX_RETAIN    4u
#define HK_QUEUE_RPACK_PACKETS_MAX_RETAIN   4u
#define HK_QUEUE_RPACK_SLICES_MAX_RETAIN    4u
#define HK_QUEUE_TS_MAT_CBS_MAX_RETAIN      2u
#define HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN 2u
#define HK_QUEUE_CS_SCRATCH_MAX_RETAIN      (256u * 1024u)
#define HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN    (64u * 1024u)

void hk_queue_rpack_free_packets(struct hk_queue *queue);
void hk_queue_lead_ts_detach_free(struct hk_queue *queue);
void hk_queue_trim_scratch(struct hk_queue *queue);

bool hk_render_pack_runs(struct hk_device *dev, struct hk_queue *queue,
                         const struct vk_queue_submit *submit,
                         struct vk_queue_submit *effective);

bool hk_lead_ts_detach_submit(struct hk_device *dev, struct hk_queue *queue,
                              const struct vk_queue_submit *submit,
                              struct vk_queue_submit *effective);

VkResult hk_queue_materialize_ts_aliases(
   struct hk_device *dev, struct hk_queue *queue,
   const struct vk_queue_submit *src_submit, struct vk_queue_submit *dst_submit,
   const bool *mat_mask, unsigned old_stream_count, bool **strip_mask_io,
   bool **strip_mask_heap_io, uint8_t **fb_reasons_io, unsigned stripped_qcopy,
   uint64_t recorded_sq_count[HK_SYNC_NUM_SQ],
   uint32_t sq_count[HK_SYNC_NUM_SQ], unsigned *stream_count_io,
   size_t *est_payload_bytes_io, struct hk_cs **uts_cs_io, size_t cdm_est_bytes);
