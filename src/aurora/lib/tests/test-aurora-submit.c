/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for agx_aurora_v2_submit() against the drm/aurora KICK
 * contract (struct drm_aurora_kick: one KICK per submission, retries go on,
 * refusals change nothing, other failures resync to ring_cons), and for the
 * translation of DRM_ASAHI_SET_COMPUTE_RESOURCES and
 * DRM_ASAHI_SET_RENDER_RESOURCES into DRM_AURORA_SUB_RESOURCES, of
 * fragment and compute lists into DRM_AURORA_SUB_ATTACHMENTS, and of the
 * render and compute flags, compute render barriers, helper program refusal
 * and GPU cache attributes.
 */

#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "agx_device_aurora.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm.h"
#include "util/macros.h"

#define TEST_RING_BYTES 16384u

struct mock_kick_ctx {
   struct drm_aurora_queue_progress *progress;
   const uint8_t *ring;
   uint32_t ring_bytes;

   /* Per-call script: call `i` commits up to `commit_pkts[i]` packets, then
    * fails with `fail_errno[i]` (0: commits the rest and succeeds). Calls past
    * `script_len` commit everything and succeed. */
   unsigned script_len;
   unsigned commit_pkts[4];
   int fail_errno[4];

   unsigned kick_calls;
   uint32_t last_in_sync_count;
   uint32_t last_out_sync_count;
   uint64_t last_syncs_ptr;
   uint64_t last_kick_flags;

   /* Index of each committed compute packet (from its stream base). */
   unsigned executed_ids[128];
   unsigned executed_count;

   /* DRM_IOCTL_AURORA_GET_INFO reply. */
   struct drm_aurora_device_info info;

   /* The ops of the last DRM_IOCTL_AURORA_VM_BIND. */
   unsigned bind_calls;
   unsigned bind_count;
   struct drm_aurora_vm_bind_op bind_ops[4];
};

static void
mock_ring_copy(const struct mock_kick_ctx *m, uint32_t off, void *dst,
               uint32_t len)
{
   uint32_t pos = off & (m->ring_bytes - 1);
   uint32_t first = MIN2(len, m->ring_bytes - pos);
   memcpy(dst, m->ring + pos, first);
   if (len > first)
      memcpy((uint8_t *)dst + first, m->ring, len - first);
}

static bool
mock_ring_read_pkt(const struct mock_kick_ctx *m, uint32_t *cons, uint32_t prod,
                   unsigned *id_out)
{
   if (*cons == prod)
      return false;
   struct drm_aurora_pkt_hdr hdr;
   mock_ring_copy(m, *cons, &hdr, sizeof(hdr));
   assert(hdr.size_bytes >= sizeof(hdr));
   assert(hdr.size_bytes <= prod - *cons);

   *id_out = UINT32_MAX;
   if (hdr.type == DRM_AURORA_PKT_COMPUTE) {
      struct drm_aurora_pkt_compute body;
      mock_ring_copy(m, *cons + sizeof(hdr), &body, sizeof(body));
      *id_out = (unsigned)((body.cdm_ctrl_stream_base - 0x10000ull) / 0x100ull);
   }
   *cons += hdr.size_bytes;
   return true;
}

static int
mock_ioctl(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   struct mock_kick_ctx *m = user;

   if (req == DRM_IOCTL_AURORA_GET_INFO) {
      memcpy(arg, &m->info, sizeof(m->info));
      return 0;
   }

   if (req == DRM_IOCTL_AURORA_VM_BIND) {
      const struct drm_aurora_vm_bind *b = arg;
      assert(b->op_stride == sizeof(struct drm_aurora_vm_bind_op));
      assert(b->num_ops <= ARRAY_SIZE(m->bind_ops));
      m->bind_calls++;
      m->bind_count = b->num_ops;
      memcpy(m->bind_ops, (const void *)(uintptr_t)b->ops_ptr,
             b->num_ops * sizeof(m->bind_ops[0]));
      return 0;
   }

   /* Nothing else, the syncobj signal ioctls in particular, is expected. */
   assert(req == DRM_IOCTL_AURORA_KICK);
   const struct drm_aurora_kick *k = arg;
   uint32_t cons =
      __atomic_load_n(&m->progress->ring_cons, __ATOMIC_ACQUIRE);
   assert(k->prod_bytes - cons <= m->ring_bytes);

   unsigned idx = m->kick_calls++;
   m->last_in_sync_count = k->in_sync_count;
   m->last_out_sync_count = k->out_sync_count;
   m->last_syncs_ptr = k->syncs_ptr;
   m->last_kick_flags = k->flags;
   unsigned limit = (idx < m->script_len) ? m->commit_pkts[idx] : UINT32_MAX;
   int err = (idx < m->script_len) ? m->fail_errno[idx] : 0;
   if (!err)
      limit = UINT32_MAX;

   for (unsigned i = 0; i < limit; i++) {
      unsigned id;
      if (!mock_ring_read_pkt(m, &cons, k->prod_bytes, &id))
         break;
      assert(m->executed_count < 128);
      m->executed_ids[m->executed_count++] = id;
      __atomic_store_n(&m->progress->ring_cons, cons, __ATOMIC_RELEASE);
   }

   if (err) {
      errno = err;
      return -1;
   }
   assert(cons == k->prod_bytes);
   return 0;
}

static void
setup_device_and_queue(struct agx_device *dev,
                       struct drm_aurora_queue_progress *progress,
                       uint8_t *ring_buf, struct mock_kick_ctx *m)
{
   memset(dev, 0, sizeof(*dev));
   memset(progress, 0, sizeof(*progress));
   memset(ring_buf, 0, TEST_RING_BYTES);
   memset(m, 0, sizeof(*m));

   dev->fd = -1;
   assert(agx_aurora_v2_open_device(dev));
   dev->aurora_v2->ioctl_fn = mock_ioctl;
   dev->aurora_v2->ioctl_user = m;

   struct agx_aurora_v2_queue *q = &dev->aurora_v2->queues[0];
   q->active = true;
   q->queue_id = 7;
   q->ring_bytes = TEST_RING_BYTES;
   q->prod_bytes = 0;
   q->ring = ring_buf;
   q->progress = progress;

   m->progress = progress;
   m->ring = ring_buf;
   m->ring_bytes = TEST_RING_BYTES;
}

static void
teardown_device_and_queue(struct agx_device *dev)
{
   /* Avoid munmap on stack-allocated test buffers. */
   dev->aurora_v2->queues[0].active = false;
   dev->aurora_v2->queues[0].ring = NULL;
   dev->aurora_v2->queues[0].progress = NULL;
   agx_aurora_v2_close_device(dev);
}

/* Stop at the ioctl boundary, before any mappings or queue allocation. */
static int
capture_create(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   struct drm_aurora_queue_create *captured = user;
   assert(req == DRM_IOCTL_AURORA_QUEUE_CREATE);
   assert(_IOC_SIZE(req) == 64);
   *captured = *(struct drm_aurora_queue_create *)arg;
   errno = ENOSPC;
   return -1;
}

static void
test_queue_create_layout(void)
{
   struct agx_device dev = {.fd = -1};
   assert(agx_aurora_v2_open_device(&dev));
   struct drm_aurora_queue_create out = {0};
   dev.aurora_v2->ioctl_fn = capture_create;
   dev.aurora_v2->ioctl_user = &out;
   dev.aurora_v2->info.default_submit_ring_bytes = TEST_RING_BYTES;
   struct drm_asahi_queue_create in = {
      .vm_id = 7,
      .usc_exec_base = 1ull << 36,
      .render_scs_layout = {1, 2},
      .compute_timeout_ms = 123,
   };
   const unsigned cmd = DRM_IOCTL_ASAHI_QUEUE_CREATE;
   const unsigned old = _IOC(_IOC_DIR(cmd), _IOC_TYPE(cmd), _IOC_NR(cmd),
                             offsetof(struct drm_asahi_queue_create,
                                      render_scs_layout));

   /* Poison the absent fields. Short callers must never consume them. */
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, old, &in) == -1);
   assert(errno == ENOSPC && out.vm_id == in.vm_id);
   assert(out.usc_exec_base == in.usc_exec_base && out.compute_timeout_ms == 0);
   assert(out.ring_bytes == TEST_RING_BYTES);
   assert(!out.render_scs_layout[0] && !out.render_scs_layout[1]);

   out.vm_id = 0;
   for (unsigned i = 0; i < 2; ++i) {
      in.render_scs_layout[i] = 1;
      in.render_scs_layout[1 - i] = 0;
      assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
      assert(errno == EOPNOTSUPP && out.vm_id == 0);
   }
   in.render_scs_layout[1] = 0;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
   assert(errno == ENOSPC && out.vm_id == in.vm_id);
   assert(out.compute_timeout_ms == in.compute_timeout_ms);
   assert(!out.render_scs_layout[0] && !out.render_scs_layout[1]);

   dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_RENDER_RAY_QUERY;
   in.render_scs_layout[0] = 1;
   in.render_scs_layout[1] = 2;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
   assert(errno == ENOSPC && out.render_scs_layout[0] == 1 &&
          out.render_scs_layout[1] == 2);
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, old, &in) == -1);
   assert(errno == ENOSPC && !out.render_scs_layout[0] && !out.render_scs_layout[1]);

   /* Both callers include flags. Never turn an async request into a
    * successful synchronous queue or silently clear unknown bits.
    */
   out.vm_id = 0;
   const unsigned cmds[] = {old, cmd};
   const uint32_t flags[] = {DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT, 1u << 31};
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      for (unsigned j = 0; j < ARRAY_SIZE(flags); ++j) {
         in.flags = flags[j];
         assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmds[i], &in) == -1);
         assert(errno == EINVAL && out.vm_id == 0);
      }
   }
   agx_aurora_v2_close_device(&dev);
}

struct queue_map_ctx {
   unsigned creates, destroys;
   uint64_t progress_offset;
};

static int
mock_queue_map(int fd, unsigned long cmd, void *arg, void *user)
{
   struct queue_map_ctx *ctx = user;
   if (cmd == DRM_IOCTL_AURORA_QUEUE_CREATE) {
      struct drm_aurora_queue_create *q = arg;
      q->queue_id = ++ctx->creates;
      q->progress_mmap_offset = ctx->progress_offset;
      return 0;
   }

   assert(cmd == DRM_IOCTL_AURORA_QUEUE_DESTROY);
   assert(((struct drm_aurora_queue_destroy *)arg)->queue_id == ctx->creates);
   ctx->destroys++;
   errno = EBUSY; /* Cleanup must not replace the original failure. */
   return -1;
}

static void
test_queue_create_maps(void)
{
   struct agx_device dev = {.fd = -1};
   assert(agx_aurora_v2_open_device(&dev));
   struct agx_aurora_v2_state *st = dev.aurora_v2;
   struct queue_map_ctx ctx = {.progress_offset = 1};
   st->ioctl_fn = mock_queue_map;
   st->ioctl_user = &ctx;
   st->info.default_submit_ring_bytes = TEST_RING_BYTES;
   struct drm_asahi_queue_create in = {.vm_id = 7};
   const unsigned cmd = DRM_IOCTL_ASAHI_QUEUE_CREATE;

   /* Bad ring fd wins even when the progress offset is also invalid. */
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
   assert(errno == EBADF);
   assert(ctx.creates == 1 && ctx.destroys == 1 && !in.queue_id);

   FILE *file = tmpfile();
   assert(file);
   dev.fd = fileno(file);
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
   assert(errno == EINVAL);
   assert(ctx.creates == 2 && ctx.destroys == 2 && !in.queue_id);

   ctx.progress_offset = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(st->queues); i++) {
      assert(!st->queues[i].active);
      st->queues[i].active = true;
   }
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in) == -1);
   assert(errno == ENOSPC);
   assert(ctx.creates == 3 && ctx.destroys == 3 && !in.queue_id);

   st->queues[0].active = false;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &in));
   assert(ctx.creates == 4 && ctx.destroys == 3 && in.queue_id == 4);
   assert(st->queues[0].active && st->queues[0].queue_id == in.queue_id);
   agx_aurora_v2_close_device(&dev);
   fclose(file);
}

static size_t
build_compute_cmdbuf(uint8_t *buf, unsigned count)
{
   size_t off = 0;
   for (unsigned i = 0; i < count; i++) {
      struct drm_asahi_cmd_header hdr = {
         .cmd_type = DRM_ASAHI_CMD_COMPUTE,
         .size = sizeof(struct drm_asahi_cmd_compute),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_compute c = {
         .cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull,
         .cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull,
      };
      memcpy(buf + off, &hdr, sizeof(hdr));
      off += sizeof(hdr);
      memcpy(buf + off, &c, sizeof(c));
      off += sizeof(c);
   }
   return off;
}

static int
submit_n(struct agx_device *dev, unsigned count,
         struct drm_asahi_sync *syncs, uint32_t in_count, uint32_t out_count)
{
   uint8_t cmdbuf[64 * (sizeof(struct drm_asahi_cmd_header) +
                        sizeof(struct drm_asahi_cmd_compute))];
   assert(count <= 64);
   size_t sz = build_compute_cmdbuf(cmdbuf, count);

   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .in_sync_count = in_count,
      .out_sync_count = out_count,
      .syncs = (uintptr_t)syncs,
      .cmdbuf_size = (uint32_t)sz,
      .cmdbuf = (uintptr_t)cmdbuf,
   };
   return agx_aurora_v2_ops.submit(dev, &sub, NULL);
}

/* The next submission runs its own packets only: ids 0..count-1 appended
 * after `before` executed ones. */
static void
check_next_submit_runs_alone(struct agx_device *dev, struct mock_kick_ctx *m,
                             struct drm_asahi_sync *syncs, uint32_t in_count,
                             uint32_t out_count)
{
   const unsigned before = m->executed_count;
   assert(submit_n(dev, 2, syncs, in_count, out_count) == 0);
   assert(m->executed_count == before + 2);
   assert(m->executed_ids[before] == 0 && m->executed_ids[before + 1] == 1);
   assert(dev->aurora_v2->queues[0].prod_bytes == m->progress->ring_cons);
}

/* 1. One KICK carries a whole submission, however many packets, with its in-
 *    and out-syncs. */
static void
test_single_kick(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[3] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 11},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 12, .timeline_value = 3},
   };
   assert(submit_n(&dev, 40, syncs, 1, 2) == 0);
   assert(m.kick_calls == 1);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);
   assert(m.last_syncs_ptr == (uintptr_t)syncs);
   assert(m.executed_count == 40);
   for (unsigned i = 0; i < 40; i++)
      assert(m.executed_ids[i] == i);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);

   /* A submission without commands still kicks, for its syncs. */
   assert(submit_n(&dev, 0, syncs, 1, 2) == 0);
   assert(m.kick_calls == 2 && m.executed_count == 40);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);
   assert(m.last_syncs_ptr == (uintptr_t)syncs);

   teardown_device_and_queue(&dev);
}

/* 2. A refusal (ENOMEM, ENOSPC) commits nothing: the producer offset rewinds,
 *    the errno is kept, nothing signals the out-syncs, the VM is not marked
 *    failed and the queue stays usable. */
static void
test_refusal(int err)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[2] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 11},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 22, .timeline_value = 5},
   };
   m.script_len = 1;
   m.commit_pkts[0] = 0;
   m.fail_errno[0] = err;

   assert(submit_n(&dev, 4, syncs, 0, 2) == -1);
   assert(errno == err);
   assert(m.kick_calls == 1);
   int32_t vm_err = 0;
   assert(!agx_aurora_v2_vm_failed(&dev, &vm_err));
   assert(dev.aurora_v2->queues[0].prod_bytes == 0);
   assert(m.executed_count == 0);

   check_next_submit_runs_alone(&dev, &m, syncs, 0, 2);
   teardown_device_and_queue(&dev);
}

/* 3. A failure after part of the submission committed: the producer offset
 *    resyncs to ring_cons so the dropped packets never run, and a refusal
 *    errno becomes EIO (the kernel already reports it so; Mesa holds to it
 *    whatever the kernel says). The out-syncs carry the kernel's failed fence:
 *    Mesa signals nothing itself. */
static void
test_partial_failure(int err, unsigned total, unsigned committed,
                     bool retry)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[3] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 41},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 42, .timeline_value = 12},
   };
   /* A refusal on the retry must account for the original KICK's progress. */
   m.script_len = retry ? 2 : 1;
   m.commit_pkts[0] = committed;
   m.fail_errno[0] = retry ? EAGAIN : err;
   if (retry)
      m.fail_errno[1] = err;

   assert(submit_n(&dev, total, syncs, 1, 2) == -1);
   assert(errno == (committed && (err == ENOMEM || err == ENOSPC) ? EIO : err));
   assert(m.kick_calls == m.script_len);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);
   assert(m.executed_count == committed);
   for (unsigned i = 0; i < committed; i++)
      assert(m.executed_ids[i] == i);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);
   assert((progress.ring_cons > 0) == (committed > 0));

   check_next_submit_runs_alone(&dev, &m, syncs, 1, 2);
   teardown_device_and_queue(&dev);
}

/* 4. EAGAIN after a partial commit is retried with the same arguments and
 *    goes on from ring_cons: every packet runs once and the syncs travel
 *    with each call. */
static void
test_retry_goes_on(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[2] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 55},
   };
   m.script_len = 2;
   m.commit_pkts[0] = 32;
   m.fail_errno[0] = EAGAIN;
   m.commit_pkts[1] = 0;
   m.fail_errno[1] = EINTR;

   assert(submit_n(&dev, 40, syncs, 1, 1) == 0);
   assert(m.kick_calls == 3);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 1);
   assert(m.executed_count == 40);
   for (unsigned i = 0; i < 40; i++)
      assert(m.executed_ids[i] == i);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);

   teardown_device_and_queue(&dev);
}

/* Command-stream builder for mixed SET_COMPUTE_RESOURCES / COMPUTE streams. */
struct cmd_stream {
   uint8_t buf[16384];
   size_t size;
};

static void
stream_push(struct cmd_stream *cs, uint16_t type, const void *payload,
            uint16_t size)
{
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = type,
      .size = size,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + size <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   if (size)
      memcpy(cs->buf + cs->size, payload, size);
   cs->size += size;
}

static void
stream_compute(struct cmd_stream *cs, unsigned i)
{
   struct drm_asahi_cmd_compute c = {
      .cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull,
      .cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull,
   };
   stream_push(cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
}

static int
submit_stream(struct agx_device *dev, const struct cmd_stream *cs)
{
   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .cmdbuf_size = (uint32_t)cs->size,
      .cmdbuf = (uintptr_t)cs->buf,
   };
   return agx_aurora_v2_ops.submit(dev, &sub, NULL);
}

static struct drm_asahi_compute_program
test_program(unsigned i)
{
   return (struct drm_asahi_compute_program){
      .primary_bytes = 256 * (i + 1),
      .secondary_bytes = 16 * i,
      .linked_bytes = 8 * i,
      .minimum_primary_bytes = 64 * i,
      .threadgroup_bytes = 1024 * i,
      .threads = 32 * (i + 1),
   };
}

/* Decoded view of one compute packet in the (unwrapped) test ring. */
struct ring_compute {
   uint32_t size;
   bool has_resources;
   struct drm_aurora_sub_hdr sub;
   struct drm_aurora_compute_program progs[512];
   uint32_t att_count;
   struct drm_aurora_attachment att[DRM_AURORA_MAX_ATTACHMENTS];
   uint32_t rq_count;
   struct drm_aurora_ray_query rq[2];
};

static void
ring_read_attachments(const uint8_t *ring, uint32_t p,
                      const struct drm_aurora_sub_hdr *sub, uint32_t *count,
                      struct drm_aurora_attachment *att)
{
   assert(!*count && sub->count >= 1 && sub->count <= DRM_AURORA_MAX_ATTACHMENTS);
   assert(sub->size_bytes == sizeof(*sub) + sub->count * sizeof(att[0]));
   *count = sub->count;
   memcpy(att, ring + p + sizeof(*sub), sub->count * sizeof(att[0]));
}

/* A DRM_AURORA_SUB_RAY_QUERY sub-block at `p`, `count` entries, into `rq`. */
static void
ring_read_rq(const uint8_t *ring, uint32_t p, const struct drm_aurora_sub_hdr *sub,
             uint32_t *count, struct drm_aurora_ray_query *rq)
{
   assert(!*count && (sub->count == 1 || sub->count == 2));
   assert(sub->size_bytes == sizeof(*sub) + sub->count * sizeof(rq[0]));
   *count = sub->count;
   memcpy(rq, ring + p + sizeof(*sub), sub->count * sizeof(rq[0]));
}

static uint32_t
ring_read_compute(const uint8_t *ring, uint32_t off, struct ring_compute *out)
{
   struct drm_aurora_pkt_hdr hdr;
   memset(out, 0, sizeof(*out));
   memcpy(&hdr, ring + off, sizeof(hdr));
   assert(hdr.type == DRM_AURORA_PKT_COMPUTE && hdr.flags == 0);
   assert(hdr.size_bytes % 8 == 0 && hdr.size_bytes <= DRM_AURORA_MAX_PKT_BYTES);
   out->size = hdr.size_bytes;
   uint32_t p = off + sizeof(hdr) + sizeof(struct drm_aurora_pkt_compute);
   while (p < off + hdr.size_bytes) {
      struct drm_aurora_sub_hdr sub;
      memcpy(&sub, ring + p, sizeof(sub));
      assert(sub.size_bytes % 8 == 0 && p + sub.size_bytes <= off + hdr.size_bytes);
      if (sub.type == DRM_AURORA_SUB_RESOURCES) {
         assert(!out->has_resources);
         out->has_resources = true;
         out->sub = sub;
         assert(sub.count <= 512);
         assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(out->progs[0]));
         memcpy(out->progs, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs[0]));
      } else if (sub.type == DRM_AURORA_SUB_ATTACHMENTS) {
         ring_read_attachments(ring, p, &sub, &out->att_count, out->att);
      } else if (sub.type == DRM_AURORA_SUB_RAY_QUERY) {
         ring_read_rq(ring, p, &sub, &out->rq_count, out->rq);
      }
      p += sub.size_bytes;
   }
   assert(p == off + hdr.size_bytes);
   return off + hdr.size_bytes;
}

static void
check_resources(const struct ring_compute *rc, unsigned count)
{
   assert(rc->has_resources);
   assert(rc->sub.count == count);
   assert(rc->sub.size_bytes == sizeof(struct drm_aurora_sub_hdr) +
                                   count * sizeof(struct drm_aurora_compute_program));
   for (unsigned i = 0; i < count; i++) {
      const struct drm_asahi_compute_program want = test_program(i);
      const struct drm_aurora_compute_program *got = &rc->progs[i];
      assert(got->primary_bytes == want.primary_bytes);
      assert(got->secondary_bytes == want.secondary_bytes);
      assert(got->linked_bytes == want.linked_bytes);
      assert(got->minimum_primary_bytes == want.minimum_primary_bytes);
      assert(got->threadgroup_bytes == want.threadgroup_bytes);
      assert(got->threads == want.threads);
      assert(got->flags == 0 && got->pad == 0);
   }
}

/* 5. SET_COMPUTE_RESOURCES applies to every following compute command of the
 *    submit until the next one replaces it; an empty list clears it. */
static void
test_compute_resources_emission(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RESOURCES;

   static struct cmd_stream cs;
   memset(&cs, 0, sizeof(cs));
   struct drm_asahi_compute_program progs[3] = {
      test_program(0), test_program(1), test_program(2)};
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, progs, 2 * sizeof(progs[0]));
   stream_compute(&cs, 0);
   stream_compute(&cs, 1);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, progs, sizeof(progs));
   stream_compute(&cs, 2);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, NULL, 0);
   stream_compute(&cs, 3);

   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 4);
   for (unsigned i = 0; i < 4; i++)
      assert(m.executed_ids[i] == i);

   struct ring_compute rc;
   uint32_t off = 0;
   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_compute);
   for (unsigned i = 0; i < 2; i++) {
      off = ring_read_compute(ring_buf, off, &rc);
      check_resources(&rc, 2);
      assert(rc.size == base + rc.sub.size_bytes);
   }
   off = ring_read_compute(ring_buf, off, &rc);
   check_resources(&rc, 3);
   off = ring_read_compute(ring_buf, off, &rc);
   assert(!rc.has_resources && rc.size == base);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);
   assert(off == progress.ring_cons);

   teardown_device_and_queue(&dev);
}

/* 6. Program lists the kernel cannot take are refused before anything is
 *    written: no feature bit, a malformed list, or more programs than one
 *    packet holds. The largest list that fits is accepted. */
static void
test_compute_resources_refusals(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   static struct drm_asahi_compute_program many[512];
   for (unsigned i = 0; i < 512; i++)
      many[i] = test_program(i);

   /* Without DRM_AURORA_FEAT_COMPUTE_RESOURCES. An empty list is a no-op. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, sizeof(many[0]));
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0);
   assert(m.kick_calls == 0);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, NULL, 0);
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RESOURCES;

   /* A list that is not a whole number of programs. */
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, sizeof(many[0]) + 4);
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   /* The most programs one packet holds, then one more. */
   const unsigned fit =
      (DRM_AURORA_MAX_PKT_BYTES - sizeof(struct drm_aurora_pkt_hdr) -
       sizeof(struct drm_aurora_pkt_compute) - sizeof(struct drm_aurora_sub_hdr)) /
      sizeof(struct drm_aurora_compute_program);
   assert(fit == 509);
   memset(&cs, 0, sizeof(cs));
   stream_compute(&cs, 0);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, (fit + 1) * sizeof(many[0]));
   stream_compute(&cs, 1);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, fit * sizeof(many[0]));
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   struct ring_compute rc;
   assert(ring_read_compute(ring_buf, 0, &rc) == dev.aurora_v2->queues[0].prod_bytes);
   check_resources(&rc, fit);
   assert(rc.size <= DRM_AURORA_MAX_PKT_BYTES);

   teardown_device_and_queue(&dev);
}

/* 7. DRM_ASAHI_FEATURE_COMPUTE_RESOURCES follows the kernel's feat_compat bit. */
static void
test_compute_resources_feature(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_COMPUTE_RESOURCES : 0;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES) == with);
      assert(!!(dev.aurora_v2->info.feat_compat &
                DRM_AURORA_FEAT_COMPUTE_RESOURCES) == with);
      teardown_device_and_queue(&dev);
   }
}

/* 8. DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION follows the kernel's
 * DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, whatever the part: the kernel
 * reports it where stock does (Board::firmware_cross_waits). */
static void
test_visible_completion_feature(void)
{
   static const struct {
      uint32_t generation, variant, dies;
      uint64_t feat_compat;
      bool with;
   } cases[] = {
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true}, /* M5 Pro */
      {17, 'C', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true}, /* M5 Max */
      {17, 'D', 2, 0, false},                                         /* M5 Ultra */
      {17, 'S', 1, 0, false}, /* a kernel that waits on the host */
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_RESOURCES, false},
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_MULTI_CHANNEL, false},
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_MULTI_CHANNEL |
                      DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true},
      {18, 'G', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true},
      {18, 'G', 1, 0, false},
      {18, 'G', 1, DRM_AURORA_FEAT_COMPUTE_RESOURCES, false},
      /* Synthetic GET_INFO reply with firmware waits on two dies. */
      {17, 'D', 2, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = cases[i].generation;
      m.info.gpu_variant = cases[i].variant;
      m.info.hal_generation = 300;
      m.info.num_dies = cases[i].dies;
      m.info.feat_compat = cases[i].feat_compat;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features &
                DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION) == cases[i].with);

      const bool multi = cases[i].feat_compat & DRM_AURORA_FEAT_COMPUTE_MULTI_CHANNEL;
      assert(!!(params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL) == multi);
      dev.params.features = params.features;
      assert(agx_sibling_compute_supported(&dev) == !multi);
      assert(agx_kernel_compute_overlap_supported(&dev) == multi);
      teardown_device_and_queue(&dev);
   }
}

/* 9. The render and compute flags the kernel takes reach the packets, and the
 *    backend reports the features that set them where stock's kernels do. */
static void
test_flags_and_features(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   uint8_t cmdbuf[2 * sizeof(struct drm_asahi_cmd_header) +
                  sizeof(struct drm_asahi_cmd_render) +
                  sizeof(struct drm_asahi_cmd_compute)];
   size_t off = 0;
   struct drm_asahi_cmd_header rh = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = sizeof(struct drm_asahi_cmd_render),
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   struct drm_asahi_cmd_render r = {
      .flags = DRM_ASAHI_RENDER_VERTEX_SCRATCH |
               DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING |
               DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
               DRM_ASAHI_RENDER_MESH_OUTPUT,
      .width_px = 64,
      .height_px = 64,
   };
   struct drm_asahi_cmd_header ch = {
      .cmd_type = DRM_ASAHI_CMD_COMPUTE,
      .size = sizeof(struct drm_asahi_cmd_compute),
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   struct drm_asahi_cmd_compute c = {
      .flags = DRM_ASAHI_COMPUTE_AS_BUILD,
      .cdm_ctrl_stream_base = 0x10000,
      .cdm_ctrl_stream_end = 0x10080,
   };
   memcpy(cmdbuf + off, &rh, sizeof(rh));
   off += sizeof(rh);
   memcpy(cmdbuf + off, &r, sizeof(r));
   off += sizeof(r);
   memcpy(cmdbuf + off, &ch, sizeof(ch));
   off += sizeof(ch);
   memcpy(cmdbuf + off, &c, sizeof(c));
   off += sizeof(c);
   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .cmdbuf_size = (uint32_t)off,
      .cmdbuf = (uintptr_t)cmdbuf,
   };
   assert(agx_aurora_v2_ops.submit(&dev, &sub, NULL) == 0);

   struct drm_aurora_pkt_hdr hdr;
   struct drm_aurora_pkt_render rp;
   memcpy(&hdr, ring_buf, sizeof(hdr));
   memcpy(&rp, ring_buf + sizeof(hdr), sizeof(rp));
   assert(hdr.type == DRM_AURORA_PKT_RENDER);
   assert(rp.render_flags ==
          (DRM_AURORA_RENDER_VERTEX_SCRATCH |
           DRM_AURORA_RENDER_NO_VERTEX_CLUSTERING |
           DRM_AURORA_RENDER_WHOLE_ATTACHMENTS | DRM_AURORA_RENDER_MESH_OUTPUT));
   struct drm_aurora_pkt_hdr chdr;
   struct drm_aurora_pkt_compute cp;
   memcpy(&chdr, ring_buf + hdr.size_bytes, sizeof(chdr));
   memcpy(&cp, ring_buf + hdr.size_bytes + sizeof(chdr), sizeof(cp));
   assert(chdr.type == DRM_AURORA_PKT_COMPUTE);
   assert(cp.compute_flags == DRM_AURORA_COMPUTE_AS_BUILD);

   /* Bounded AS builds and mesh output below HAL300, whole-attachment renders
    * on HAL300 only. */
   const uint64_t below = DRM_ASAHI_FEATURE_BOUNDED_AS_BUILD |
                          DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
   const unsigned hals[] = {100, 200, 300};
   for (unsigned i = 0; i < ARRAY_SIZE(hals); i++) {
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = hals[i] == 100 ? 15 : 17;
      m.info.hal_generation = hals[i];
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      const bool m5 = hals[i] >= 300;
      assert((params.features & below) == (m5 ? 0 : below));
      assert(!!(params.features & DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS) ==
             m5);
      assert(!!(params.features & DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES) ==
             m5);
      assert(!(params.features & DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH));
      /* Only HAL300 firmware keeps partial renders behind fragment waits. */
      assert(!!(params.features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS) ==
             m5);
   }
   /* ... including HAL200 silicon on the HAL300 protocol (A18 Pro, 27.2). */
   m.info.size = sizeof(m.info);
   m.info.gpu_generation = 17;
   m.info.hal_generation = 200;
   m.info.sched_tier = DRM_AURORA_TIER_SKSM_HAL300;
   {
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(params.features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS);
   }
   m.info.sched_tier = DRM_AURORA_TIER_SKSM_HAL200;
   {
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!(params.features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS));
   }
   m.info.sched_tier = 0;

   /* HAL200 asks for whole-attachment renders only from a kernel with exact
    * render prefixes and attachment lists (two render pairs), to narrow
    * prefixes; Classic never does. */
   const uint64_t two_pairs = DRM_AURORA_FEAT_EXACT_RENDER_PRIOR |
                              DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   const uint64_t pair_feats[] = {0, DRM_AURORA_FEAT_EXACT_RENDER_PRIOR,
                                  DRM_AURORA_FEAT_RENDER_ATTACHMENTS, two_pairs};
   for (unsigned h = 0; h < 2; h++) {
      for (unsigned i = 0; i < ARRAY_SIZE(pair_feats); i++) {
         m.info.size = sizeof(m.info);
         m.info.gpu_generation = h ? 17 : 15;
         m.info.hal_generation = h ? 200 : 100;
         m.info.feat_compat = pair_feats[i];
         struct drm_asahi_params_global params;
         assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
                sizeof(params));
         assert(!!(params.features &
                   DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS) ==
                (h && pair_feats[i] == two_pairs));
         assert(!!(params.features &
                   DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES) ==
                (h && pair_feats[i] == two_pairs));
         assert(!(params.features & DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS));
      }
   }
   m.info.feat_compat = 0;

   /* The kernel feature bit controls the launch format independently of
    * the firmware version reported in device info. */
   m.info.size = sizeof(m.info);
   m.info.gpu_generation = 15;
   m.info.hal_generation = 100;
   m.info.fw_abi_major = 27;
   m.info.fw_abi_minor = 2;
   m.info.feat_compat = (1ull << 11) | DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR;
   struct drm_asahi_params_global params;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(!(params.features & DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH));

   m.info.fw_abi_minor = 3;
   m.info.feat_compat |= DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(params.features & DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH);

   teardown_device_and_queue(&dev);
}

/* A fragment-only spill must leave the vertex entry zero. The next packet
 * starts immediately after both entries and has only one compute helper.
 */
static void
test_scratch_helpers(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   m.info.size = sizeof(m.info);
   m.info.gpu_generation = 13;
   m.info.hal_generation = 100;
   m.info.feat_compat |= DRM_AURORA_FEAT_SCRATCH_HELPERS;
   struct drm_asahi_params_global params;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(params.features & DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH);

   const struct drm_asahi_helper_program h = {
      .binary = 0x4001, .cfg = 1 << 16, .data = 0x100004000ull,
   };
   struct drm_asahi_cmd_render r = {
      .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
      .fragment_helper = h,
   };
   struct drm_asahi_cmd_compute c = {
      .cdm_ctrl_stream_base = 0x10100, .cdm_ctrl_stream_end = 0x10180,
      .helper = h,
   };
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 2);

   size_t off = 0;
   for (unsigned i = 0; i < 2; i++) {
      struct drm_aurora_pkt_hdr hdr;
      struct drm_aurora_sub_hdr sub;
      struct drm_aurora_scratch_helper stages[2];
      memcpy(&hdr, ring_buf + off, sizeof(hdr));
      size_t base = sizeof(hdr) + (i ? sizeof(struct drm_aurora_pkt_compute)
                                     : sizeof(struct drm_aurora_pkt_render));
      memcpy(&sub, ring_buf + off + base, sizeof(sub));
      assert(sub.type == DRM_AURORA_SUB_SCRATCH_HELPERS && sub.count == 2 - i);
      assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(stages[0]));
      assert(hdr.size_bytes == base + sub.size_bytes);
      memcpy(stages, ring_buf + off + base + sizeof(sub),
             sub.count * sizeof(stages[0]));
      if (!i)
         assert(!stages[0].binary && !stages[0].config && !stages[0].data);
      assert(stages[1 - i].binary == h.binary && stages[1 - i].config == h.cfg &&
             stages[1 - i].data == h.data);
      off += hdr.size_bytes;
   }
   assert(off == progress.ring_cons);
   teardown_device_and_queue(&dev);
}

/* 9. Without helper support, a render naming a vertex or fragment helper program, or a compute
 *    command naming a helper, refuses the whole submission with EOPNOTSUPP:
 *    no packet reaches the ring, even one before it, no KICK is issued and
 *    the queue stays usable. Any nonzero word names a helper. */
static void
test_helper_refused(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   static const uint8_t zero_ring[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   const struct drm_asahi_helper_program helpers[] = {
      {.binary = 0x4001},
      {.cfg = 1 << 16},
      {.data = 0x200000},
   };

   for (unsigned kind = 0; kind < 3; kind++) {
      for (unsigned i = 0; i < ARRAY_SIZE(helpers); i++) {
         memset(&cs, 0, sizeof(cs));
         stream_compute(&cs, 0);
         if (kind < 2) {
            struct drm_asahi_cmd_render r = {
               .width_px = 64,
               .height_px = 64,
               .layers = 1,
               .samples = 1,
            };
            if (kind == 0)
               r.vertex_helper = helpers[i];
            else
               r.fragment_helper = helpers[i];
            stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
         } else {
            struct drm_asahi_cmd_compute c = {
               .cdm_ctrl_stream_base = 0x10100,
               .cdm_ctrl_stream_end = 0x10180,
               .helper = helpers[i],
            };
            stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
         }
         stream_compute(&cs, 2);

         errno = 0;
         assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
         assert(m.kick_calls == 0 && m.executed_count == 0);
         assert(dev.aurora_v2->queues[0].prod_bytes == 0);
         assert(!memcmp(ring_buf, zero_ring, sizeof(ring_buf)));
      }
   }

   struct drm_asahi_sync syncs[1] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
   };
   check_next_submit_runs_alone(&dev, &m, syncs, 0, 1);
   teardown_device_and_queue(&dev);
}

/* 10. Intersector state cannot be dropped, even after an ordinary packet.
 * Exact prior dependencies in the same command layout remain valid. */
static void
test_compute_intersector_refused(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RESOURCES;

   const struct drm_asahi_cmd_compute_with_prior states[] = {
      {.scs_layout = 1}, {.cdm_auxiliary_allocation = 1},
      {.intersection_pool = 0x40000}, {.intersection_pool_bytes = 0x4000},
      {.intersection_first = 1}, {.intersection_count = 1},
      {.intersection_default_program = 64}, {.intersection_default_control = 1},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(states); i++) {
      struct cmd_stream cs = {0};
      stream_compute(&cs, 0);
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &states[i], sizeof(states[i]));
      assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
      assert(!m.kick_calls && !dev.aurora_v2->queues[0].prod_bytes);
   }
   struct cmd_stream cs = {0};
   struct drm_asahi_cmd_compute_with_prior c = {
      .legacy = {.cdm_ctrl_stream_base = 0x10000, .cdm_ctrl_stream_end = 0x10080},
      .prior_vdm = 1, .prior_cdm = 1,
   };
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   struct drm_aurora_pkt_compute body;
   memcpy(&body, buf + sizeof(struct drm_aurora_pkt_hdr), sizeof(body));
   assert(body.prior_render && body.prior_compute);
   teardown_device_and_queue(&dev);
}

/* 11. Advertise and forward NO_QUERY_ACCESS only when the kernel takes it,
 *     independently of visible completion. */
static void
test_no_query_access(void)
{
   for (unsigned mask = 0; mask < 4; mask++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      static struct cmd_stream cs;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      const bool with = mask & 1;
      m.info.size = sizeof(m.info);
      m.info.feat_compat =
         (with ? DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS : 0) |
         (mask & 2 ? DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION : 0);
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) ==
             with);

      memset(&cs, 0, sizeof(cs));
      struct drm_asahi_cmd_compute c = {
         .flags = DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS,
         .cdm_ctrl_stream_base = 0x10000ull,
         .cdm_ctrl_stream_end = 0x10080ull,
      };
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
      stream_compute(&cs, 1);
      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 2);

      struct drm_aurora_pkt_compute body[2];
      uint32_t off = 0;
      for (unsigned i = 0; i < 2; i++) {
         struct drm_aurora_pkt_hdr hdr;
         memcpy(&hdr, ring_buf + off, sizeof(hdr));
         memcpy(&body[i], ring_buf + off + sizeof(hdr), sizeof(body[i]));
         off += hdr.size_bytes;
      }
      assert(!!(body[0].compute_flags & DRM_AURORA_COMPUTE_NO_QUERY_ACCESS) == with);
      assert(!(body[1].compute_flags & DRM_AURORA_COMPUTE_NO_QUERY_ACCESS));
      teardown_device_and_queue(&dev);
   }
}

static void
stream_render(struct cmd_stream *cs, unsigned i)
{
   struct drm_asahi_cmd_render r = {
      .vdm_ctrl_stream_base = 0x20000ull + i * 0x100ull,
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .samples = 1,
   };
   stream_push(cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
}

static struct drm_asahi_render_program
test_render_program(unsigned i)
{
   return (struct drm_asahi_render_program){
      .stage = i & 1,
      .primary_bytes = 128 * (i + 1),
      .secondary_bytes = 16 * i,
      .linked_bytes = 8 * i,
      .minimum_primary_bytes = 32 * i,
      .auxiliary_count = (i & 1) ? i : 0,
      .threadgroup_bytes = (i & 1) ? 256 * i : 0,
      .imageblock_bytes = (i & 1) ? 1024 * i : 0,
      .multisample_bytes = (i & 1) ? 64 * i : 0,
   };
}

/* Decoded view of one render packet in the (unwrapped) test ring. */
struct ring_render {
   uint32_t size;
   bool has_resources;
   struct drm_aurora_sub_hdr sub;
   struct drm_aurora_render_program progs[400];
   /* A DRM_AURORA_SUB_RENDER_PROGRAMS_V2 list instead. */
   bool has_v2;
   struct drm_aurora_render_program_v2 progs_v2[64];
   uint32_t att_count;
   struct drm_aurora_attachment att[DRM_AURORA_MAX_ATTACHMENTS];
   uint32_t rq_count;
   struct drm_aurora_ray_query rq[2];
};

static uint32_t
ring_read_render(const uint8_t *ring, uint32_t off, struct ring_render *out)
{
   struct drm_aurora_pkt_hdr hdr;
   memset(out, 0, sizeof(*out));
   memcpy(&hdr, ring + off, sizeof(hdr));
   assert(hdr.type == DRM_AURORA_PKT_RENDER && hdr.flags == 0);
   assert(hdr.size_bytes % 8 == 0 && hdr.size_bytes <= DRM_AURORA_MAX_PKT_BYTES);
   out->size = hdr.size_bytes;
   uint32_t p = off + sizeof(hdr) + sizeof(struct drm_aurora_pkt_render);
   while (p < off + hdr.size_bytes) {
      struct drm_aurora_sub_hdr sub;
      memcpy(&sub, ring + p, sizeof(sub));
      assert(sub.size_bytes % 8 == 0 && p + sub.size_bytes <= off + hdr.size_bytes);
      if (sub.type == DRM_AURORA_SUB_RESOURCES) {
         assert(!out->has_resources);
         out->has_resources = true;
         out->sub = sub;
         assert(sub.count <= 400);
         assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(out->progs[0]));
         memcpy(out->progs, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs[0]));
      } else if (sub.type == DRM_AURORA_SUB_RENDER_PROGRAMS_V2) {
         assert(!out->has_resources && !out->has_v2);
         out->has_v2 = true;
         out->sub = sub;
         assert(sub.count <= 64);
         assert(sub.size_bytes ==
                sizeof(sub) + sub.count * sizeof(out->progs_v2[0]));
         memcpy(out->progs_v2, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs_v2[0]));
      } else if (sub.type == DRM_AURORA_SUB_ATTACHMENTS) {
         ring_read_attachments(ring, p, &sub, &out->att_count, out->att);
      } else if (sub.type == DRM_AURORA_SUB_RAY_QUERY) {
         ring_read_rq(ring, p, &sub, &out->rq_count, out->rq);
      }
      p += sub.size_bytes;
   }
   assert(p == off + hdr.size_bytes);
   return off + hdr.size_bytes;
}

static void
check_render_resources(const struct ring_render *rr, unsigned count)
{
   assert(rr->has_resources);
   assert(rr->sub.count == count);
   for (unsigned i = 0; i < count; i++) {
      const struct drm_asahi_render_program want = test_render_program(i);
      const struct drm_aurora_render_program *got = &rr->progs[i];
      assert(got->stage == want.stage);
      assert(got->primary_bytes == want.primary_bytes);
      assert(got->secondary_bytes == want.secondary_bytes);
      assert(got->linked_bytes == want.linked_bytes);
      assert(got->minimum_primary_bytes == want.minimum_primary_bytes);
      assert(got->auxiliary_count == want.auxiliary_count);
      assert(got->threadgroup_bytes == want.threadgroup_bytes);
      assert(got->imageblock_bytes == want.imageblock_bytes);
      assert(got->multisample_bytes == want.multisample_bytes);
      assert(got->flags == 0);
   }
}

/* 12. SET_RENDER_RESOURCES applies to every following render command of the
 *     submit until the next one replaces it; an empty list clears it. It is
 *     refused without DRM_AURORA_FEAT_RENDER_RESOURCES, or when malformed. */
static void
test_render_resources(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   struct drm_asahi_render_program progs[3] = {
      test_render_program(0), test_render_program(1), test_render_program(2)};

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs[0]));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs[0]) + 4);
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, 2 * sizeof(progs[0]));
   stream_render(&cs, 0);
   stream_compute(&cs, 1);
   stream_render(&cs, 2);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs));
   stream_render(&cs, 3);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, NULL, 0);
   stream_render(&cs, 4);
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 5);

   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_render);
   struct ring_render rr;
   struct ring_compute rc;
   uint32_t off = ring_read_render(ring_buf, 0, &rr);
   check_render_resources(&rr, 2);
   assert(rr.size == base + rr.sub.size_bytes);
   /* Compute packets keep their own list: none here. */
   off = ring_read_compute(ring_buf, off, &rc);
   assert(!rc.has_resources);
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 2);
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 3);
   off = ring_read_render(ring_buf, off, &rr);
   assert(!rr.has_resources && rr.size == base);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);

   /* Split the second program across the end of the ring. */
   const uint32_t offset = base + sizeof(struct drm_aurora_sub_hdr);
   const uint32_t start = TEST_RING_BYTES - offset - sizeof(progs[0]) - 8;
   dev.aurora_v2->queues[0].prod_bytes = progress.ring_cons = start;
   cs.size = 0;
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == 0);
   struct drm_aurora_render_program wrapped[3];
   mock_ring_copy(&m, start + offset, wrapped, sizeof(wrapped));
   assert(!memcmp(wrapped, progs, sizeof(progs)));

   teardown_device_and_queue(&dev);
}

/* 13. DRM_ASAHI_FEATURE_RENDER_RESOURCES follows the kernel's feat_compat bit,
 *     never its V2, which has a bit of its own (16). */
static void
test_render_resources_feature(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_RENDER_RESOURCES : 0;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES) == with);
      assert(!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2));
      teardown_device_and_queue(&dev);
   }
}

/* 14. Compressed multisample depth and stencil follow the kernel's
 *     DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION, both of stock's bits at once. */
static void
test_msaa_zls_compression_feature(void)
{
   const uint64_t msaa = DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION |
                         DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION;

   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION
                                : DRM_AURORA_FEAT_RENDER_RESOURCES;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert((params.features & msaa) == (with ? msaa : 0));
      teardown_device_and_queue(&dev);
   }
}

/* 15. The VM error word stands for stock's VM status mirror: with
 *     DRM_AURORA_FEAT_VM_STATUS_ERROR the backend reports
 *     DRM_ASAHI_FEATURE_VM_STATUS_MIRROR, and the word is the error of this
 *     device's VM status page. */
static void
test_vm_error_word(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_VM_STATUS_ERROR
                                : DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_VM_STATUS_MIRROR) == with);

      struct drm_aurora_vm_status_page page = {0};
      dev.vm_id = 3;
      dev.aurora_v2->vm_status = &page;
      dev.aurora_v2->vm_status_vm_id = 3;
      assert(agx_vm_status_word(&dev) == (with ? &page.error : NULL));
      /* Another VM's page is not this device's. */
      dev.aurora_v2->vm_status_vm_id = 4;
      assert(agx_vm_status_word(&dev) == NULL);
      dev.aurora_v2->vm_status = NULL;
      teardown_device_and_queue(&dev);
   }
}

/* 16. Version-2 render programs (mesh, object and task stages): the features
 *     follow the kernel's bits; SET_RENDER_RESOURCES_V2 reaches the following
 *     render packets as DRM_AURORA_SUB_RENDER_PROGRAMS_V2 entries until a
 *     version-1 list replaces it; without the bit it is refused, and an entry
 *     with render-stage ray-query scratch or intersection tables is refused
 *     with EOPNOTSUPP, before any packet is written. */
static void
test_render_resources_v2(void)
{
   for (unsigned bits = 0; bits < 4; bits++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat =
         ((bits & 1) ? DRM_AURORA_FEAT_RENDER_RESOURCES_V2 : 0) |
         ((bits & 2) ? DRM_AURORA_FEAT_TASK_MESH_STORAGE : 0);
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2) ==
             !!(bits & 1));
      assert(!!(params.features & DRM_ASAHI_FEATURE_TASK_MESH_STORAGE) ==
             !!(bits & 2));
      teardown_device_and_queue(&dev);
   }

   struct drm_asahi_render_program_v2 progs[3] = {
      {.legacy = test_render_program(1)},
      {.legacy = {.stage = 0, .primary_bytes = 256, .threadgroup_bytes = 4096},
       .threads = 64,
       .usage_flags = DRM_ASAHI_RENDER_PROGRAM_MESH},
      {.legacy = {.stage = 0, .primary_bytes = 128},
       .threads = 32,
       .usage_flags = DRM_ASAHI_RENDER_PROGRAM_OBJECT |
                      DRM_ASAHI_RENDER_PROGRAM_TASK},
   };
   struct drm_asahi_render_program legacy[2] = {test_render_program(0),
                                                test_render_program(1)};
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, progs, sizeof(progs));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES |
                                     DRM_AURORA_FEAT_RENDER_RESOURCES_V2 |
                                     DRM_AURORA_FEAT_TASK_MESH_STORAGE;
   struct drm_asahi_render_program_v2 rq = progs[1];
   rq.usage_flags |= DRM_ASAHI_RENDER_PROGRAM_SCS;
   rq.scs_layout = 0x1234;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, &rq, sizeof(rq));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   struct drm_asahi_render_program_v2 table = progs[2];
   table.intersection_pool = 0x40000;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, &table, sizeof(table));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, progs, sizeof(progs));
   stream_render(&cs, 0);
   stream_render(&cs, 1);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, legacy, sizeof(legacy));
   stream_render(&cs, 2);
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 3);

   struct ring_render rr;
   uint32_t off = 0;
   for (unsigned r = 0; r < 2; r++) {
      off = ring_read_render(ring_buf, off, &rr);
      assert(rr.has_v2 && !rr.has_resources && rr.sub.count == 3);
      for (unsigned i = 0; i < 3; i++) {
         const struct drm_aurora_render_program_v2 *got = &rr.progs_v2[i];
         const struct drm_asahi_render_program *want = &progs[i].legacy;
         assert(got->legacy.stage == want->stage);
         assert(got->legacy.primary_bytes == want->primary_bytes);
         assert(got->legacy.secondary_bytes == want->secondary_bytes);
         assert(got->legacy.linked_bytes == want->linked_bytes);
         assert(got->legacy.minimum_primary_bytes == want->minimum_primary_bytes);
         assert(got->legacy.auxiliary_count == want->auxiliary_count);
         assert(got->legacy.threadgroup_bytes == want->threadgroup_bytes);
         assert(got->legacy.imageblock_bytes == want->imageblock_bytes);
         assert(got->legacy.multisample_bytes == want->multisample_bytes);
         assert(got->legacy.flags == 0);
         assert(got->threads == progs[i].threads);
         assert(got->usage_flags == progs[i].usage_flags);
      }
   }
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 2);
   assert(!rr.has_v2);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);
   teardown_device_and_queue(&dev);
}

/* 17. SET_FRAGMENT_ATTACHMENTS applies to every following render command of
 *     the submit until the next one replaces it, carried as
 *     DRM_AURORA_SUB_ATTACHMENTS only with DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
 *     without it nothing is sent, as before. More attachments than the kernel
 *     takes are refused. */
static void
test_render_attachments(void)
{
   /* G17S follows the queried capability. Stock HAL300 never sent spans. */
   struct agx_aurora_v2_state backend = {0};
   struct agx_device probe = {.chip = AGX_CHIP_G17S};
   assert(!agx_uses_fragment_attachments(&probe));
   probe.aurora_v2 = &backend;
   assert(!agx_uses_fragment_attachments(&probe));
   backend.info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   assert(agx_uses_fragment_attachments(&probe));
   probe.aurora_v2 = NULL;
   probe.chip = AGX_CHIP_G17P;
   assert(agx_uses_fragment_attachments(&probe));
   probe.chip = AGX_CHIP_G18G;
   assert(agx_uses_fragment_attachments(&probe));

   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   struct drm_asahi_attachment att[DRM_AURORA_MAX_ATTACHMENTS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(att); i++) {
      att[i] = (struct drm_asahi_attachment){
         .pointer = 0x100000ull * (i + 1),
         .size = 0x1000ull * (i + 1),
      };
   }
   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_render);

   for (unsigned with = 0; with < 2; with++) {
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         with ? DRM_AURORA_FEAT_RENDER_ATTACHMENTS : 0;
      memset(&cs, 0, sizeof(cs));
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att,
                  2 * sizeof(att[0]));
      stream_render(&cs, 0);
      stream_compute(&cs, 1);
      stream_render(&cs, 2);
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, NULL, 0);
      stream_render(&cs, 3);
      assert(submit_stream(&dev, &cs) == 0);
      assert(m.executed_count == 4);

      struct ring_render rr;
      struct ring_compute rc;
      uint32_t off = 0;
      for (unsigned i = 0; i < 3; i++) {
         off = ring_read_render(ring_buf, off, &rr);
         const unsigned want = (with && i < 2) ? 2 : 0;
         assert(rr.att_count == want);
         assert(rr.size ==
                base + (want ? sizeof(struct drm_aurora_sub_hdr) +
                                  want * sizeof(rr.att[0])
                             : 0));
         for (unsigned a = 0; a < want; a++) {
            assert(rr.att[a].pointer == att[a].pointer);
            assert(rr.att[a].size == att[a].size);
            assert(rr.att[a].pad == 0 && rr.att[a].flags == 0);
         }
         if (i == 0)
            off = ring_read_compute(ring_buf, off, &rc);
      }
      assert(off == dev.aurora_v2->queues[0].prod_bytes);
      teardown_device_and_queue(&dev);
   }

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att, sizeof(att));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);
}

/* Compute MCache ranges persist across dispatches independently of the
 * fragment list, even on kernels that accept only one of the two lists. */
static void
test_compute_attachments(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   struct cmd_stream cs;
   struct drm_asahi_attachment att[DRM_AURORA_MAX_ATTACHMENTS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(att); i++) {
      att[i] = (struct drm_asahi_attachment){
         .pointer = 0x100000ull * (i + 1),
         .size = 0x1000ull * (i + 1),
      };
   }

   const uint64_t features[] = {
      0,
      DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS,
      DRM_AURORA_FEAT_RENDER_ATTACHMENTS | DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(features); i++) {
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat = features[i];
      const bool compute = features[i] & DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS;
      const bool render = features[i] & DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
      cs.size = 0;
      stream_push(&cs, DRM_ASAHI_SET_COMPUTE_ATTACHMENTS, att,
                  DRM_AURORA_MAX_ATTACHMENTS * sizeof(att[0]));
      stream_compute(&cs, 0);
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                  &att[DRM_AURORA_MAX_ATTACHMENTS], sizeof(att[0]));
      stream_render(&cs, 1);
      stream_compute(&cs, 2);
      stream_render(&cs, 3);
      stream_push(&cs, DRM_ASAHI_SET_COMPUTE_ATTACHMENTS, NULL, 0);
      stream_compute(&cs, 4);
      stream_render(&cs, 5);
      assert(submit_stream(&dev, &cs) == 0);

      struct ring_compute rc;
      struct ring_render rr;
      uint32_t off = 0;
      for (unsigned j = 0; j < 3; j++) {
         off = ring_read_compute(ring_buf, off, &rc);
         const unsigned want = (compute && j < 2) ? DRM_AURORA_MAX_ATTACHMENTS : 0;
         assert(rc.att_count == want);
         for (unsigned a = 0; a < want; a++) {
            assert(rc.att[a].pointer == att[a].pointer);
            assert(rc.att[a].size == att[a].size);
            assert(rc.att[a].pad == 0 && rc.att[a].flags == 0);
         }

         off = ring_read_render(ring_buf, off, &rr);
         assert(rr.att_count == render);
         if (rr.att_count)
            assert(rr.att[0].pointer == att[DRM_AURORA_MAX_ATTACHMENTS].pointer);
      }
      assert(off == progress.ring_cons);
      teardown_device_and_queue(&dev);
   }

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_ATTACHMENTS;
   const unsigned invalid_sizes[] = {sizeof(att[0]) - 1, sizeof(att)};
   for (unsigned i = 0; i < ARRAY_SIZE(invalid_sizes); i++) {
      cs.size = 0;
      stream_push(&cs, DRM_ASAHI_SET_COMPUTE_ATTACHMENTS, att, invalid_sizes[i]);
      stream_compute(&cs, 0);
      assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
      assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   }
   teardown_device_and_queue(&dev);
}

/* The driver reports VM failure even on devices without a mirror. A missing
 * page must never turn a signaled fence into a successful VM status query. */
static void
test_vm_status_query(void)
{
   struct agx_device dev = {.vm_id = 3, .fd = -1};
   assert(agx_aurora_v2_open_device(&dev));
   struct drm_asahi_vm_status vs = {.vm_id = 3, .error = 42};
   struct drm_asahi_get_params gp = {
      .param_group = DRM_ASAHI_PARAM_GROUP_VM_STATUS,
      .pointer = (uintptr_t)&vs,
      .size = sizeof(vs),
   };
   const unsigned cmd = DRM_IOCTL_ASAHI_GET_PARAMS;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
   assert(errno == ENOENT && vs.error == 42);

   struct drm_aurora_vm_status_page page = {0};
   dev.aurora_v2->vm_status = &page;
   dev.aurora_v2->vm_status_vm_id = 3;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && !vs.error);
   page.status = DRM_AURORA_VM_STATUS_FAULT;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == -EIO);
   page.status = DRM_AURORA_VM_STATUS_LOST;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == -ENODEV);

   /* A timed-out VM may later be lost. The error query and the direct
    * mirror both report its first failure, even after status changes. */
   dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_VM_STATUS_ERROR;
   /* The release store of error precedes the status update. */
   page.status = DRM_AURORA_VM_STATUS_OK;
   assert(!agx_device_vm_failed(&dev));
   page.error = -ETIMEDOUT;
   assert(agx_device_vm_failed(&dev));
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == -ETIMEDOUT);
   page.status = DRM_AURORA_VM_STATUS_FAULT;
   const int32_t *word = agx_vm_status_word(&dev);
   assert(word && *word == -ETIMEDOUT);
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == *word);
   page.status = DRM_AURORA_VM_STATUS_LOST;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == *word);
   page.error = -EIO;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) && vs.error == -EIO);

   vs.error = 42;
   vs.vm_id = 4;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
   assert(errno == ENOENT && vs.error == 42);
   vs.vm_id = 3;
   dev.aurora_v2->vm_status_vm_id = 4;
   assert(!agx_aurora_v2_vm_failed(&dev, &vs.error) && vs.error == 42);
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
   assert(errno == ENOENT && vs.error == 42);

   dev.aurora_v2->vm_status_vm_id = 3;
   uint32_t *reserved[] = {&vs.flags, &vs.pad, &gp.pad};
   for (unsigned i = 0; i < ARRAY_SIZE(reserved); ++i) {
      *reserved[i] = 1;
      assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
      assert(errno == EINVAL && vs.error == 42);
      *reserved[i] = 0;
   }
   gp.size--;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
   assert(errno == EINVAL && vs.error == 42);
   gp.size++;
   gp.pointer = 0;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, cmd, &gp) == -1);
   assert(errno == EFAULT);
   dev.aurora_v2->vm_status = NULL;
   agx_aurora_v2_close_device(&dev);
}

static int
mock_vm_create(int fd, unsigned long cmd, void *arg, void *user)
{
   unsigned *calls = user;
   if ((*calls)++ == 0) {
      assert(cmd == DRM_IOCTL_AURORA_VM_CREATE);
      ((struct drm_aurora_vm_create *)arg)->vm_id = fd < 0 ? 8 : 7;
   } else {
      assert(cmd == DRM_IOCTL_AURORA_VM_DESTROY);
      assert(((struct drm_aurora_vm_destroy *)arg)->vm_id == 8);
      errno = EBUSY;
      return -1;
   }
   return 0;
}

static void
test_vm_status_map_failure(void)
{
   /* The mock creates a VM, but fd -1 cannot map its status page. */
   struct agx_device dev = {.fd = -1};
   assert(agx_aurora_v2_open_device(&dev));
   unsigned calls = 0;
   dev.aurora_v2->ioctl_fn = mock_vm_create;
   dev.aurora_v2->ioctl_user = &calls;
   struct drm_asahi_vm_create create = {0};
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, DRM_IOCTL_ASAHI_VM_CREATE,
                                         &create) == -1);
   assert(errno == EBADF && calls == 2 && !create.vm_id);
   assert(!dev.aurora_v2->vm_status && !dev.aurora_v2->vm_status_vm_id);

   /* With a real status page, publish the new id and read its fault. */
   FILE *file = tmpfile();
   assert(file);
   struct drm_aurora_vm_status_page page = {.status = DRM_AURORA_VM_STATUS_FAULT};
   assert(fwrite(&page, sizeof(page), 1, file) == 1 && !fflush(file));
   dev.fd = fileno(file);
   calls = 0;
   assert(!agx_aurora_v2_ops.simple_ioctl(&dev, DRM_IOCTL_ASAHI_VM_CREATE,
                                         &create));
   assert(calls == 1 && create.vm_id == 7);
   dev.vm_id = create.vm_id;
   int32_t error;
   assert(agx_aurora_v2_vm_failed(&dev, &error) && error == -EIO);

   /* A failed replacement must leave the original VM's status readable. */
   const struct drm_aurora_vm_status_page *mapped = dev.aurora_v2->vm_status;
   dev.fd = -1;
   calls = 0;
   create.vm_id = 0;
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, DRM_IOCTL_ASAHI_VM_CREATE,
                                         &create) == -1);
   assert(errno == EBADF && calls == 2 && !create.vm_id);
   assert(dev.aurora_v2->vm_status == mapped && agx_device_vm_failed(&dev));
   fclose(file);
   agx_aurora_v2_close_device(&dev);
}

/* 18. Ray queries: a compute command's scratch and tables (scs_layout and the
 *     48 bytes after prior_cdm) and a render's two stages go to drm/aurora as
 *     DRM_AURORA_SUB_RAY_QUERY, field for field, where the kernel reports the
 *     feature bit; a command carrying them is refused with EOPNOTSUPP where it
 *     does not, before anything is written, and a command without them sends
 *     none. A render's stage-prior tail is not read as ray-query stages. */
static void
test_ray_queries(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   struct drm_asahi_cmd_compute_with_prior c = {
      .legacy = {
         .cdm_ctrl_stream_base = 0x10000ull,
         .cdm_ctrl_stream_end = 0x10080ull,
      },
      .scs_layout = 0x0130000060010070ull,
      .intersection_pool = 0x100040000ull,
      .intersection_pool_bytes = 0x4000,
      .intersection_first = 1,
      .intersection_count = 112,
      .intersection_default_program = 0x10010020000ull,
      .intersection_default_control = 0x16000000000ull,
   };
   struct drm_asahi_cmd_render_with_ray_query r = {
      .legacy.legacy = {
         .vdm_ctrl_stream_base = 0x20000ull,
         .width_px = 64,
         .height_px = 64,
         .layers = 1,
         .samples = 1,
      },
   };
   r.ray_query[1] = (struct drm_asahi_render_ray_query_stage){
      .scs_layout = c.scs_layout,
      .intersection_aux = 8,
      .intersection_pool = c.intersection_pool,
      .intersection_pool_bytes = c.intersection_pool_bytes,
      .intersection_first = 1,
      .intersection_count = 112,
      .intersection_default = c.intersection_default_program,
      .intersection_default_control = c.intersection_default_control,
   };

   /* The kernel takes them: field for field. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat =
      DRM_AURORA_FEAT_COMPUTE_RAY_QUERY | DRM_AURORA_FEAT_RENDER_RAY_QUERY;
   assert(agx_compute_ray_query(&dev));
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
   stream_compute(&cs, 1);
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
   stream_render(&cs, 3);
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 4);
   struct ring_compute rc;
   struct ring_render rr;
   uint32_t off = ring_read_compute(ring_buf, 0, &rc);
   assert(rc.rq_count == 1);
   assert(rc.rq[0].scs_layout == c.scs_layout && rc.rq[0].auxiliary == 0 &&
          rc.rq[0].pad == 0 && rc.rq[0].intersection_pool == c.intersection_pool &&
          rc.rq[0].intersection_pool_bytes == 0x4000 &&
          rc.rq[0].intersection_first == 1 && rc.rq[0].intersection_count == 112 &&
          rc.rq[0].intersection_default_program == c.intersection_default_program &&
          rc.rq[0].intersection_default_control == c.intersection_default_control);
   off = ring_read_compute(ring_buf, off, &rc);
   assert(rc.rq_count == 0);
   off = ring_read_render(ring_buf, off, &rr);
   assert(rr.rq_count == 2);
   static const struct drm_aurora_ray_query zero;
   assert(memcmp(&rr.rq[0], &zero, sizeof(zero)) == 0);
   assert(rr.rq[1].scs_layout == c.scs_layout && rr.rq[1].auxiliary == 8 &&
          rr.rq[1].intersection_pool == c.intersection_pool &&
          rr.rq[1].intersection_count == 112 &&
          rr.rq[1].intersection_default_program == c.intersection_default_program &&
          rr.rq[1].intersection_default_control == c.intersection_default_control);
   off = ring_read_render(ring_buf, off, &rr);
   assert(rr.rq_count == 0);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);
   teardown_device_and_queue(&dev);

   /* M5 carries scratch and intersection tables alongside dispatch storage,
    * without requiring render ray queries. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat =
      DRM_AURORA_FEAT_COMPUTE_RESOURCES | DRM_AURORA_FEAT_COMPUTE_RAY_QUERY;
   struct drm_asahi_compute_program prog = test_program(0);
   struct drm_asahi_cmd_compute_with_prior m5 = c;
   m5.scs_layout = 0x00800000280100e8ull;
   m5.cdm_auxiliary_allocation = 11;
   m5.intersection_count = 127;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, &prog, sizeof(prog));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &m5, sizeof(m5));
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   assert(ring_read_compute(ring_buf, 0, &rc) == dev.aurora_v2->queues[0].prod_bytes);
   check_resources(&rc, 1);
   assert(rc.rq_count == 1 && rc.rq[0].scs_layout == m5.scs_layout &&
          rc.rq[0].auxiliary == m5.cdm_auxiliary_allocation &&
          rc.rq[0].intersection_pool == m5.intersection_pool &&
          rc.rq[0].intersection_count == m5.intersection_count);
   teardown_device_and_queue(&dev);

   /* A stage-prior render's tail is its tiling compute prefix, never stages. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RAY_QUERY;
   struct drm_asahi_cmd_render_with_ray_query sp = r;
   sp.legacy.legacy.flags |= DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &sp,
               sizeof(struct drm_asahi_cmd_render_with_stage_prior));
   assert(submit_stream(&dev, &cs) == 0);
   ring_read_render(ring_buf, 0, &rr);
   assert(rr.rq_count == 0);
   teardown_device_and_queue(&dev);

   /* Without the bits: refused, nothing written or kicked. */
   for (unsigned render = 0; render < 2; render++) {
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         render ? DRM_AURORA_FEAT_COMPUTE_RAY_QUERY : 0;
      assert(agx_compute_ray_query(&dev) == !!render);
      memset(&cs, 0, sizeof(cs));
      stream_compute(&cs, 0);
      if (render)
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
      else
         stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
      assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
      assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
      teardown_device_and_queue(&dev);
   }
}

/* A compute command with render barrier position `vdm_barrier` and prior
 * render ordinal `prior_vdm`. */
static void
stream_compute_prior(struct cmd_stream *cs, unsigned i, uint16_t vdm_barrier,
                     uint64_t prior_vdm)
{
   struct drm_asahi_cmd_compute_with_prior c;
   memset(&c, 0, sizeof(c));
   c.legacy.cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull;
   c.legacy.cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull;
   c.prior_vdm = prior_vdm;
   const uint16_t size =
      offsetof(struct drm_asahi_cmd_compute_with_prior, prior_cdm) +
      sizeof(uint64_t);
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_COMPUTE,
      .size = size,
      .vdm_barrier = vdm_barrier,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + size <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   memcpy(cs->buf + cs->size, &c, size);
   cs->size += size;
}

/* The prior_render of each compute packet in the (unwrapped) ring up to `end`. */
static unsigned
ring_compute_priors(const uint8_t *ring, uint32_t end, uint64_t *out,
                    unsigned max)
{
   uint32_t off = 0;
   unsigned n = 0;
   while (off < end) {
      struct drm_aurora_pkt_hdr hdr;
      memcpy(&hdr, ring + off, sizeof(hdr));
      assert(hdr.size_bytes >= sizeof(hdr) && off + hdr.size_bytes <= end);
      if (hdr.type == DRM_AURORA_PKT_COMPUTE) {
         struct drm_aurora_pkt_compute body;
         memcpy(&body, ring + off + sizeof(hdr), sizeof(body));
         assert(n < max);
         out[n++] = body.prior_render;
      }
      off += hdr.size_bytes;
   }
   return n;
}

/* 23. A compute command's render barrier reaches the kernel as the renders back
 *     from its packet to the render it names
 *     (DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR): position k after p renders of
 *     the submission is p - k + 1 back; position 0 and a prior ordinal, which
 *     always names a render of an earlier submission, are p + 1 back, the
 *     newest of those; no barrier is 0. A position past the renders so far
 *     takes the render just before. Without the bit every barrier is 1, the
 *     render just before, as before. */
static void
test_render_prior(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         with ? DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR
              : (1ull << 11) | DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH;

      static struct cmd_stream cs;
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      stream_render(&cs, 2);
      stream_compute_prior(&cs, 0, 2, 0);
      stream_compute_prior(&cs, 1, 3, 0);
      stream_render(&cs, 3);
      stream_compute_prior(&cs, 2, 0, 0);
      stream_compute_prior(&cs, 3, DRM_ASAHI_BARRIER_NONE, 9);
      stream_compute_prior(&cs, 4, 4, 9);
      stream_compute_prior(&cs, 5, DRM_ASAHI_BARRIER_NONE, 0);
      stream_compute_prior(&cs, 6, 5, 0);
      assert(submit_stream(&dev, &cs) == 0);
      assert(m.executed_count == 11);

      uint64_t got[8];
      assert(ring_compute_priors(ring_buf, dev.aurora_v2->queues[0].prod_bytes,
                                 got, ARRAY_SIZE(got)) == 7);
      const uint64_t want[2][7] = {
         {1, 1, 1, 1, 1, 0, 1},
         {2, 1, 5, 5, 1, 0, 1},
      };
      for (unsigned i = 0; i < 7; i++)
         assert(got[i] == want[with][i]);
      teardown_device_and_queue(&dev);
   }
}

/* 24. User mappings default to uncached. AURORA_GPU_UNCACHED takes
 * precedence over AURORA_GPU_CACHED and unmaps carry no protection. */
static void
check_bind_cached(const char *cached_env, const char *uncached_env,
                  bool expect_cached)
{
   pid_t pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      if (cached_env)
         setenv("AURORA_GPU_CACHED", cached_env, 1);
      else
         unsetenv("AURORA_GPU_CACHED");
      if (uncached_env)
         setenv("AURORA_GPU_UNCACHED", uncached_env, 1);
      else
         unsetenv("AURORA_GPU_UNCACHED");

      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.vm_id = 3;

      struct drm_asahi_gem_bind_op ops[] = {
         {.flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
          .handle = 5, .addr = 0x100000, .range = 0x4000},
         {.flags = DRM_ASAHI_BIND_READ, .handle = 6, .addr = 0x200000,
          .range = 0x4000},
         {.flags = DRM_ASAHI_BIND_UNBIND, .addr = 0x300000, .range = 0x4000},
         {.flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED,
          .handle = 7, .addr = 0x400000, .range = 0x4000},
      };
      assert(agx_aurora_v2_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == 0);
      assert(m.bind_calls == 1 && m.bind_count == 4);
      unsigned exec = AGX_BO_EXEC | AGX_BO_LOW_VA;
      unsigned shader = exec | AGX_BO_SHADER_HEAP;
      bool priv_default =
         !cached_env && !(uncached_env && !strcmp(uncached_env, "1"));
      assert(agx_aurora_cache_mapping(dev.aurora_v2, shader) ==
             (expect_cached || priv_default));
      assert(agx_aurora_cache_mapping(dev.aurora_v2, AGX_BO_GPU_CACHED) ==
             (expect_cached || priv_default));
      assert(agx_aurora_cache_mapping(dev.aurora_v2, exec) == expect_cached);
      assert(!agx_aurora_cache_mapping(dev.aurora_v2, shader | AGX_BO_SHAREABLE));
      assert(!agx_aurora_cache_mapping(dev.aurora_v2, shader | AGX_BO_SHARED));
      assert(!agx_aurora_cache_mapping(dev.aurora_v2,
                                       AGX_BO_GPU_CACHED | AGX_BO_SHAREABLE));
      assert(!agx_aurora_cache_mapping(dev.aurora_v2,
                                       AGX_BO_GPU_CACHED | AGX_BO_SHARED));
      assert(!agx_aurora_cache_mapping(dev.aurora_v2,
                                       AGX_BO_GPU_CACHED | AGX_BO_HOST_PTR));
      const uint32_t cached = expect_cached ? DRM_AURORA_VM_PROT_CACHED : 0;
      const uint32_t priv_cached =
         (expect_cached || priv_default) ? DRM_AURORA_VM_PROT_CACHED : 0;
      assert(m.bind_ops[0].op == DRM_AURORA_VM_BIND_OP_MAP);
      assert(m.bind_ops[0].prot ==
             (DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE | cached));
      assert(m.bind_ops[1].prot == (DRM_AURORA_VM_PROT_READ | cached));
      assert(m.bind_ops[2].op == DRM_AURORA_VM_BIND_OP_UNMAP);
      assert(m.bind_ops[2].prot == 0);
      assert(m.bind_ops[3].op == DRM_AURORA_VM_BIND_OP_MAP);
      assert(m.bind_ops[3].prot ==
             (DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE | priv_cached));
      teardown_device_and_queue(&dev);
      _exit(0);
   }

   int status;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void
test_bind_cached_default(void)
{
   check_bind_cached(NULL, NULL, false);
   check_bind_cached("0", NULL, false);
   check_bind_cached("1", NULL, true);
   check_bind_cached("1", "1", false);
   check_bind_cached("10", NULL, false);
   check_bind_cached("1x", NULL, false);
   check_bind_cached("", NULL, false);
   check_bind_cached("1", "10", true);
   check_bind_cached(NULL, "1", false);
   check_bind_cached(NULL, "0", false);
}

static void
test_kick_no_query_access_flag(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   /* Without the compat bit, kick flags stay 0 even for NO_QUERY_ACCESS work. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   memset(&cs, 0, sizeof(cs));
   struct drm_asahi_cmd_compute c_nqa = {
      .flags = DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS,
      .cdm_ctrl_stream_base = 0x10000,
      .cdm_ctrl_stream_end = 0x10080,
   };
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c_nqa, sizeof(c_nqa));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.last_kick_flags == 0);
   teardown_device_and_queue(&dev);

   /* With the compat bit: pure NO_QUERY_ACCESS compute and render kicks set the
    * flag; any query-accessing compute or empty kick leaves it 0. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS |
                                     DRM_AURORA_FEAT_KICK_NO_QUERY_ACCESS;

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c_nqa, sizeof(c_nqa));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.last_kick_flags == DRM_AURORA_KICK_NO_QUERY_ACCESS);

   memset(&cs, 0, sizeof(cs));
   struct drm_asahi_cmd_render r = {
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .samples = 1,
      .sample_size_B = 4,
      .utile_width_px = 16,
      .utile_height_px = 16,
      .vdm_ctrl_stream_base = 0x20000,
      .isp_scissor_base = 0x21000,
   };
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.last_kick_flags == DRM_AURORA_KICK_NO_QUERY_ACCESS);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c_nqa, sizeof(c_nqa));
   stream_compute(&cs, 1); /* lacks DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS */
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.last_kick_flags == 0);

   memset(&cs, 0, sizeof(cs));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.last_kick_flags == 0);

   teardown_device_and_queue(&dev);
}

static void
test_compute_placement(void)
{
   for (unsigned with = 0; with < 2; ++with) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, buf, &m);
      m.info.size = sizeof(m.info);
      m.info.feat_compat = DRM_AURORA_FEAT_EXACT_COMPUTE_PRIOR |
                           DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION |
                           (with ? DRM_AURORA_FEAT_COMPUTE_PLACEMENT : 0);
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL) ==
             with);

      /* Two producers followed by a consumer of the first only, then
       * another consumer naming that same producer across a submit. */
      struct cmd_stream cs = {0};
      stream_compute(&cs, 0);
      stream_compute(&cs, 1);
      struct drm_asahi_cmd_compute_with_prior c = {
         .legacy = {.cdm_ctrl_stream_base = 0x12000,
                    .cdm_ctrl_stream_end = 0x12080,
                    .flags = AGX_PLACEMENT_LIGHT},
      };
      size_t start = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cs.buf + start, sizeof(hdr));
      hdr.cdm_barrier = 1;
      memcpy(cs.buf + start, &hdr, sizeof(hdr));
      assert(submit_stream(&dev, &cs) == 0);
      cs.size = 0;
      c.prior_cdm = 1;
      c.legacy.flags = AGX_PLACEMENT_HEAVY;
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
      assert(submit_stream(&dev, &cs) == 0);
      const uint32_t cost[] = {
         DRM_AURORA_COMPUTE_COST_AUTO, DRM_AURORA_COMPUTE_COST_AUTO,
         DRM_AURORA_COMPUTE_COST_LIGHT, DRM_AURORA_COMPUTE_COST_HEAVY,
      };
      const uint64_t back[2][4] = {{0, 0, 1, 1}, {0, 0, 2, 3}};
      uint32_t off = 0;
      for (unsigned i = 0; i < 4; i++) {
         struct drm_aurora_pkt_hdr ph;
         struct drm_aurora_pkt_compute body;
         memcpy(&ph, buf + off, sizeof(ph));
         memcpy(&body, buf + off + sizeof(ph), sizeof(body));
         assert(ph.type == DRM_AURORA_PKT_COMPUTE);
         assert(body.prior_compute == back[with][i]);
         assert(body.compute_flags == (with ? cost[i] : 0));
         off += ph.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }
}

static void
test_exact_compute_prior(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         with ? DRM_AURORA_FEAT_EXACT_COMPUTE_PRIOR : 0;

      static struct cmd_stream cs;
      memset(&cs, 0, sizeof(cs));
      /* 3 compute commands: indices 1, 2, 3. */
      stream_compute(&cs, 0);
      stream_compute(&cs, 1);
      stream_compute(&cs, 2);

      /* Render 0: staged with ta_cdm_barrier = 1 (distance 3), frag cdm_barrier = 3 (distance 1). */
      struct drm_asahi_cmd_render_staged rs = {
         .render = {
            .legacy = {
               .legacy = {
                  .width_px = 64,
                  .height_px = 64,
                  .layers = 1,
                  .samples = 1,
                  .sample_size_B = 4,
                  .utile_width_px = 16,
                  .utile_height_px = 16,
                  .vdm_ctrl_stream_base = 0x20000,
                  .isp_scissor_base = 0x21000,
                  .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
               },
            },
         },
         .stage_prefixes = {
            .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_cdm_barrier = 1,
         },
      };
      size_t off0 = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &rs, sizeof(rs));
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cs.buf + off0, sizeof(hdr));
      hdr.cdm_barrier = 3;
      memcpy(cs.buf + off0, &hdr, sizeof(hdr));

      /* Render 1: staged with ta_cdm_barrier = NONE & ta_prior_cdm = 7 (earlier submit -> dist 4),
       * frag cdm_barrier = 2 (distance 2). */
      rs.stage_prefixes.ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE;
      rs.stage_prefixes.ta_prior_cdm = 7;
      size_t off1 = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &rs, sizeof(rs));
      memcpy(&hdr, cs.buf + off1, sizeof(hdr));
      hdr.cdm_barrier = 2;
      memcpy(cs.buf + off1, &hdr, sizeof(hdr));

      /* Render 2: staged with TA = NONE (0), frag = 0 (earlier submit -> dist 4). */
      rs.stage_prefixes.ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE;
      rs.stage_prefixes.ta_prior_cdm = 0;
      size_t off2 = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &rs, sizeof(rs));
      memcpy(&hdr, cs.buf + off2, sizeof(hdr));
      hdr.cdm_barrier = 0;
      memcpy(cs.buf + off2, &hdr, sizeof(hdr));

      assert(submit_stream(&dev, &cs) == 0);
      assert(m.executed_count == 6);

      /* Walk the ring and verify the 3 render packets' exact compute distances. */
      uint32_t pos = 0;
      unsigned r_idx = 0;
      const uint64_t want_ta[2][3] = {{1, 1, 0}, {3, 4, 0}};
      const uint64_t want_frag[2][3] = {{1, 1, 1}, {1, 2, 4}};
      while (pos < dev.aurora_v2->queues[0].prod_bytes) {
         struct drm_aurora_pkt_hdr ph;
         memcpy(&ph, ring_buf + pos, sizeof(ph));
         if (ph.type == DRM_AURORA_PKT_RENDER) {
            struct drm_aurora_pkt_render rp;
            memcpy(&rp, ring_buf + pos + sizeof(ph), sizeof(rp));
            assert(r_idx < 3);
            assert(rp.ta_prior_compute == want_ta[with][r_idx]);
            assert(rp.frag_prior_compute == want_frag[with][r_idx]);
            r_idx++;
         }
         pos += ph.size_bytes;
      }
      assert(r_idx == 3);
      teardown_device_and_queue(&dev);
   }
}

static void
test_progress_timeline_and_large_ring(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   /* Without the feature bit, completed_timeline query returns false. */
   uint64_t done = 99;
   progress.completed_timeline = 42;
   assert(!agx_aurora_v2_has_progress_timeline(&dev));
   assert(!agx_aurora_v2_queue_completed_timeline(&dev, 7, &done));

   /* With the feature bit, reads completed_timeline from the RO progress page. */
   dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE;
   assert(agx_aurora_v2_has_progress_timeline(&dev));
   assert(agx_aurora_v2_queue_completed_timeline(&dev, 7, &done));
   assert(done == 42);
   /* Unknown queue id returns false. */
   assert(!agx_aurora_v2_queue_completed_timeline(&dev, 999, &done));

   /* get_params raises max_commands_per_submission to 256 when ring >= 256 KiB. */
   m.info.size = sizeof(m.info);
   m.info.gpu_generation = 17;
   m.info.gpu_variant = 'C';
   m.info.hal_generation = 300;
   m.info.default_submit_ring_bytes = 65536;
   m.info.max_submit_ring_bytes = 4u * 1024 * 1024;
   struct drm_asahi_params_global params;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(params.max_commands_per_submission == 256);

   /* QUEUE_CREATE requests 256 KiB ring when max_submit_ring_bytes allows it. */
   struct drm_aurora_queue_create out = {0};
   dev.aurora_v2->ioctl_fn = capture_create;
   dev.aurora_v2->ioctl_user = &out;
   struct drm_asahi_queue_create in = {.vm_id = 7};
   assert(agx_aurora_v2_ops.simple_ioctl(&dev, DRM_IOCTL_ASAHI_QUEUE_CREATE, &in) == -1);
   assert(errno == ENOSPC && out.ring_bytes == 262144u);

   teardown_device_and_queue(&dev);
}

/* The fourth render waits for the second. Skip the third only for
 * disjoint whole writes. A separate TA prefix still names the first. */
static void
test_other_pair_render_prior(void)
{
   enum { EXACT, LEGACY, NO_RANGES, OVERLAP, MISSING, SHADER, PARTIAL,
          ADJACENT, EARLIER, FRAGMENT, SPLIT, SPLIT_OVERLAP, SPLIT_LEGACY };
   static const struct {
      unsigned mode;
      uint32_t ta, frag;
   } cases[] = {
      {EXACT, 2, 2},
      {LEGACY, 1, 1},
      {NO_RANGES, 1, 1},
      {OVERLAP, 1, 1},
      {MISSING, 1, 1},
      {SHADER, 1, 1},
      {PARTIAL, 1, 1},
      {ADJACENT, 1, 1},
      {EARLIER, 1, 1},
      {FRAGMENT, 0, 2},
      {SPLIT, 3, 2},
      {SPLIT_OVERLAP, 3, 1},
      {SPLIT_LEGACY, 1, 1},
   };

   /* HAL200 (two render pairs) narrows as HAL300 does, but the packet
    * keeps the whole-attachment flag to HAL300. */
   for (unsigned c = 0; c < 2 * ARRAY_SIZE(cases); ++c) {
      const unsigned i = c % ARRAY_SIZE(cases);
      const uint32_t hal = c < ARRAY_SIZE(cases) ? 300 : 200;
      const unsigned mode = cases[i].mode;
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.hal_generation = hal;
      if (mode != NO_RANGES)
         dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
      if (mode != LEGACY && mode != SPLIT_LEGACY)
         dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;

      static struct cmd_stream cs;
      cs.size = 0;
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      for (unsigned n = 2; n <= 3; ++n) {
         struct drm_asahi_attachment att = {
            .pointer = 0x10000 * n, .size = 0x10000,
         };
         if (n == 2 && (mode == OVERLAP || mode == SPLIT_OVERLAP))
            att.size++;
         stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &att,
                     n == 2 && mode == MISSING ? 0 : sizeof(att));
         struct drm_asahi_cmd_render_staged r = {
            .render.legacy.legacy = {
               .vdm_ctrl_stream_base = 0x20000ull + n * 0x100ull,
               .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
               .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS,
            },
            .stage_prefixes = {
               .ta_vdm_barrier = 1,
               .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
            },
         };
         struct drm_asahi_cmd_render *base = &r.render.legacy.legacy;
         if (mode == SHADER && n == 2)
            base->flags |= DRM_ASAHI_RENDER_SHADER_WRITES;
         if (n == 3) {
            if (mode == PARTIAL)
               base->flags = 0;
            if (mode == FRAGMENT)
               base->flags |= DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
            if (mode == SPLIT || mode == SPLIT_OVERLAP || mode == SPLIT_LEGACY)
               base->flags |= DRM_ASAHI_RENDER_STAGE_PREFIXES;
         }
         size_t off = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r,
                     base->flags & DRM_ASAHI_RENDER_STAGE_PREFIXES
                        ? sizeof(r) : sizeof(*base));
         if (n == 3) {
            struct drm_asahi_cmd_header hdr;
            memcpy(&hdr, cs.buf + off, sizeof(hdr));
            hdr.vdm_barrier = mode == ADJACENT ? 3 : mode == EARLIER ? 0 : 2;
            memcpy(cs.buf + off, &hdr, sizeof(hdr));
         }
      }
      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 4);
      uint32_t off = 0;
      for (unsigned n = 0; n < 4; ++n) {
         struct drm_aurora_pkt_hdr hdr;
         struct drm_aurora_pkt_render r;
         memcpy(&hdr, ring_buf + off, sizeof(hdr));
         memcpy(&r, ring_buf + off + sizeof(hdr), sizeof(r));
         assert(r.ta_prior_render == (n == 3 ? cases[i].ta : 0));
         assert(r.frag_prior_render == (n == 3 ? cases[i].frag : 0));
         const bool whole = n >= 2 && !(n == 3 && mode == PARTIAL);
         assert(!!(r.render_flags & DRM_AURORA_RENDER_WHOLE_ATTACHMENTS) ==
                (whole && hal >= 300));
         const bool shader_writes = n == 2 && mode == SHADER;
         assert(!!(r.render_flags & DRM_AURORA_RENDER_SHADER_WRITES) ==
                (shader_writes && hal >= 300));
         off += hdr.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }
}

/* Verify 2-span compressed disjointness, metadata-overlap rejection, 6-mip
 * burst exact frag_prior_render, and cross-submit common predecessor. */
static void
test_other_pair_render_prior_multispan(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   /* 1. 6-mip disjoint burst after render 0: frag_prior_render = 1..6. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.hal_generation = 300;
   dev.aurora_v2->info.feat_compat |=
      DRM_AURORA_FEAT_RENDER_ATTACHMENTS | DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;
   cs.size = 0;
   stream_render(&cs, 0);
   for (unsigned mip = 0; mip < 6; ++mip) {
      struct drm_asahi_attachment att = {
         .pointer = 0x100000 + mip * 0x10000ull,
         .size = 0x8000,
      };
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &att, sizeof(att));
      struct drm_asahi_cmd_render r = {
         .vdm_ctrl_stream_base = 0x20000ull + mip * 0x100ull,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS,
      };
      size_t off = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cs.buf + off, sizeof(hdr));
      hdr.vdm_barrier = 1; /* All 6 mips wait only on render 0 (index 1). */
      memcpy(cs.buf + off, &hdr, sizeof(hdr));
   }
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 7);
   uint32_t off = 0;
   for (unsigned n = 0; n < 7; ++n) {
      struct drm_aurora_pkt_hdr hdr;
      struct drm_aurora_pkt_render r;
      memcpy(&hdr, ring_buf + off, sizeof(hdr));
      memcpy(&r, ring_buf + off + sizeof(hdr), sizeof(r));
      if (n > 0) {
         assert(r.ta_prior_render == 0);
         assert(r.frag_prior_render == n);
      }
      off += hdr.size_bytes;
   }
   teardown_device_and_queue(&dev);

   /* 2. 2-span compressed renders: disjoint data+meta narrows; overlapping
    * metadata (compressed mip 0 vs uncompressed mip tail) clamps to 1. */
   for (unsigned meta_overlap = 0; meta_overlap < 2; ++meta_overlap) {
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.hal_generation = 300;
      dev.aurora_v2->info.feat_compat |=
         DRM_AURORA_FEAT_RENDER_ATTACHMENTS | DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;
      cs.size = 0;
      stream_render(&cs, 0);
      struct drm_asahi_attachment s1[2] = {
         { .pointer = 0x100000, .size = 0x80000 },
         { .pointer = 0x300000, .size = 0x10000 },
      };
      struct drm_asahi_attachment s2[2] = {
         { .pointer = 0x180000, .size = 0x20000 },
         { .pointer = meta_overlap ? 0x300000 : 0x310000, .size = 0x10000 },
      };
      for (unsigned k = 0; k < 2; ++k) {
         stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
                     k == 0 ? s1 : s2, sizeof(s1));
         struct drm_asahi_cmd_render r = {
            .vdm_ctrl_stream_base = 0x20000ull + k * 0x100ull,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
                     DRM_ASAHI_RENDER_FRAGMENT_BARRIERS,
         };
         size_t roff = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
         struct drm_asahi_cmd_header hdr;
         memcpy(&hdr, cs.buf + roff, sizeof(hdr));
         hdr.vdm_barrier = 1;
         memcpy(cs.buf + roff, &hdr, sizeof(hdr));
      }
      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 3);
      off = 0;
      for (unsigned n = 0; n < 3; ++n) {
         struct drm_aurora_pkt_hdr hdr;
         struct drm_aurora_pkt_render r;
         memcpy(&hdr, ring_buf + off, sizeof(hdr));
         memcpy(&r, ring_buf + off + sizeof(hdr), sizeof(r));
         if (n == 2)
            assert(r.frag_prior_render == (meta_overlap ? 1u : 2u));
         off += hdr.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }

   /* 3. Cross-submit common predecessor: submit starts with two disjoint
    * renders both naming barrier=0 (previous submit); second gets distance 2. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.hal_generation = 300;
   dev.aurora_v2->info.feat_compat |=
      DRM_AURORA_FEAT_RENDER_ATTACHMENTS | DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;
   cs.size = 0;
   for (unsigned k = 0; k < 2; ++k) {
      struct drm_asahi_attachment att = {
         .pointer = 0x100000 + k * 0x20000ull, .size = 0x10000,
      };
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &att, sizeof(att));
      struct drm_asahi_cmd_render r = {
         .vdm_ctrl_stream_base = 0x20000ull + k * 0x100ull,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS,
      };
      size_t roff = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cs.buf + roff, sizeof(hdr));
      hdr.vdm_barrier = 0;
      memcpy(cs.buf + roff, &hdr, sizeof(hdr));
   }
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 2);
   off = 0;
   for (unsigned n = 0; n < 2; ++n) {
      struct drm_aurora_pkt_hdr hdr;
      struct drm_aurora_pkt_render r;
      memcpy(&hdr, ring_buf + off, sizeof(hdr));
      memcpy(&r, ring_buf + off + sizeof(hdr), sizeof(r));
      assert(r.frag_prior_render == (n == 0 ? 1u : 2u));
      off += hdr.size_bytes;
   }
   teardown_device_and_queue(&dev);
}

static void
test_split_ta_render_prior(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   const uint32_t hals[2] = { 200, 300 };

   for (unsigned hi = 0; hi < 2; ++hi) {
      for (unsigned with_exact = 0; with_exact < 2; ++with_exact) {
         setup_device_and_queue(&dev, &progress, ring_buf, &m);
         dev.aurora_v2->info.hal_generation = hals[hi];
         if (with_exact)
            dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;

         memset(&cs, 0, sizeof(cs));
         /* Render 0: baseline render in this submit. */
         struct drm_asahi_cmd_render r0 = {
            .vdm_ctrl_stream_base = 0x20000,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         };
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r0, sizeof(r0));

         /* Render 1: FRAGMENT_BARRIERS -> ta_prior_render=0, frag_prior_render=1. */
         struct drm_asahi_cmd_render r1 = {
            .vdm_ctrl_stream_base = 0x20100,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_FRAGMENT_BARRIERS,
         };
         size_t off1 = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r1, sizeof(r1));
         struct drm_asahi_cmd_header hdr;
         memcpy(&hdr, cs.buf + off1, sizeof(hdr));
         hdr.vdm_barrier = 1;
         memcpy(cs.buf + off1, &hdr, sizeof(hdr));

         /* Render 2: STAGE_PREFIXES (staged) where TA waits on earlier-submit prior
          * (distance renders+1=3) while FRAG waits on render 2 (distance 1). */
         struct drm_asahi_cmd_render_staged r2 = {
            .render.legacy.legacy = {
               .vdm_ctrl_stream_base = 0x20200,
               .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
               .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
            },
            .stage_prefixes = {
               .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
               .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
               .ta_prior_vdm = 1,
            },
         };
         size_t off2 = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r2, sizeof(r2));
         memcpy(&hdr, cs.buf + off2, sizeof(hdr));
         hdr.vdm_barrier = 2;
         memcpy(cs.buf + off2, &hdr, sizeof(hdr));

         /* Render 3: STAGE_PREFIXES (staged) where TA waits on local render 1 (distance 3)
          * while FRAG waits on local render 3 (distance 1). */
         struct drm_asahi_cmd_render_staged r3 = {
            .render.legacy.legacy = {
               .vdm_ctrl_stream_base = 0x20300,
               .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
               .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
            },
            .stage_prefixes = {
               .ta_vdm_barrier = 1,
               .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
            },
         };
         size_t off3 = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r3, sizeof(r3));
         memcpy(&hdr, cs.buf + off3, sizeof(hdr));
         hdr.vdm_barrier = 3;
         memcpy(cs.buf + off3, &hdr, sizeof(hdr));

         /* Render 4: STAGE_PREFIXES (non-staged layout) where TA waits on render 2
          * (distance 3) while FRAG waits on render 4 (distance 1). */
         struct drm_asahi_cmd_render_with_stage_prefixes r4 = {
            .legacy.legacy = {
               .vdm_ctrl_stream_base = 0x20400,
               .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
               .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
            },
            .ta_vdm_barrier = 2,
            .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         };
         size_t off4 = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r4, sizeof(r4));
         memcpy(&hdr, cs.buf + off4, sizeof(hdr));
         hdr.vdm_barrier = 4;
         memcpy(cs.buf + off4, &hdr, sizeof(hdr));

         /* Render 5: no flags, vdm_barrier=1 -> ta_render_exact == frag_render_exact == 5;
          * stays boolean 1 (only strictly narrower TA > FRAG emits > 1). */
         struct drm_asahi_cmd_render r5 = {
            .vdm_ctrl_stream_base = 0x20500,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         };
         size_t off5 = cs.size;
         stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r5, sizeof(r5));
         memcpy(&hdr, cs.buf + off5, sizeof(hdr));
         hdr.vdm_barrier = 1;
         memcpy(cs.buf + off5, &hdr, sizeof(hdr));

         assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 6);
         uint32_t off = 0;
         const uint64_t want_ta[2][6] = {
            { 0, 0, 1, 1, 1, 1 },
            { 0, 0, 3, 3, 3, 1 },
         };
         const uint64_t want_frag[6] = { 0, 1, 1, 1, 1, 1 };
         for (unsigned n = 0; n < 6; ++n) {
            struct drm_aurora_pkt_hdr phdr;
            struct drm_aurora_pkt_render pr;
            memcpy(&phdr, ring_buf + off, sizeof(phdr));
            memcpy(&pr, ring_buf + off + sizeof(phdr), sizeof(pr));
            assert(pr.ta_prior_render == want_ta[with_exact][n]);
            assert(pr.frag_prior_render == want_frag[n]);
            off += phdr.size_bytes;
         }
         teardown_device_and_queue(&dev);
      }
   }
}

static void
test_cross_submit_exact_priors(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.hal_generation = 300;
   dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR |
                                      DRM_AURORA_FEAT_COMPUTE_RENDER_PRIOR |
                                      DRM_AURORA_FEAT_EXACT_COMPUTE_PRIOR;

   /* Submit 1: 3 renders (ordinals 1..3) + 3 computes (ordinals 1..3). */
   memset(&cs, 0, sizeof(cs));
   for (unsigned i = 0; i < 3; ++i) {
      struct drm_asahi_cmd_render r = {
         .vdm_ctrl_stream_base = 0x20000 + i * 0x100,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
      };
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
   }
   for (unsigned i = 0; i < 3; ++i) {
      struct drm_asahi_cmd_compute c = {
         .cdm_ctrl_stream_base = 0x10000 + i * 0x100,
         .cdm_ctrl_stream_end = 0x10040 + i * 0x100,
      };
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
   }
   assert(submit_stream(&dev, &cs) == 0);
   assert(dev.aurora_v2->queues[0].submitted_renders == 3);
   assert(dev.aurora_v2->queues[0].submitted_computes == 3);

   /* Refused submission (ENOMEM, 0 committed) must not advance submitted counts. */
   m.script_len = 1;
   m.commit_pkts[0] = 0;
   m.fail_errno[0] = ENOMEM;
   m.kick_calls = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == ENOMEM);
   assert(dev.aurora_v2->queues[0].submitted_renders == 3);
   assert(dev.aurora_v2->queues[0].submitted_computes == 3);
   assert(!dev.aurora_v2->queues[0].ordinals_desynced);

   /* Submit 2: verify exact cross-submission distances skip the latest render/compute. */
   m.script_len = 0;
   m.kick_calls = 0;
   const uint32_t s2_start = dev.aurora_v2->queues[0].prod_bytes;
   memset(&cs, 0, sizeof(cs));

   /* Compute 0: waits on prior render ordinal 1 (skipping renders 2 and 3) -> dist = 3. */
   struct drm_asahi_cmd_compute_with_prior c0 = {
      .legacy = {
         .cdm_ctrl_stream_base = 0x11000,
         .cdm_ctrl_stream_end = 0x11040,
      },
      .prior_vdm = 1,
   };
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c0, sizeof(c0));

   /* Render 0: FRAG waits on render 3 (dist 1), TA waits on render 1 (dist 3)
    * and compute 1 (dist = (3 - 1) + 1 + 1 = 4, skipping computes 2, 3, and C0). */
   struct drm_asahi_cmd_render_staged r0 = {
      .render.legacy = {
         .legacy = {
            .vdm_ctrl_stream_base = 0x21000,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
         },
         .prior_vdm = 3,
      },
      .stage_prefixes = {
         .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_prior_vdm = 1,
         .ta_prior_cdm = 1,
      },
   };
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r0, sizeof(r0));

   /* Render 1 (renders == 1): FRAG waits on local Render 0 (barrier=1 -> dist 1),
    * TA waits on earlier-submit render 2 (dist = (3 - 2) + 1 + 1 = 3, skipping r3 and R0). */
   struct drm_asahi_cmd_render_staged r1 = {
      .render.legacy.legacy = {
         .vdm_ctrl_stream_base = 0x21100,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
      },
      .stage_prefixes = {
         .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .ta_prior_vdm = 2,
      },
   };
   size_t off_r1 = cs.size;
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r1, sizeof(r1));
   struct drm_asahi_cmd_header hdr;
   memcpy(&hdr, cs.buf + off_r1, sizeof(hdr));
   hdr.vdm_barrier = 1;
   memcpy(cs.buf + off_r1, &hdr, sizeof(hdr));

   assert(submit_stream(&dev, &cs) == 0);
   assert(dev.aurora_v2->queues[0].submitted_renders == 5);
   assert(dev.aurora_v2->queues[0].submitted_computes == 4);

   uint32_t off = s2_start;
   struct drm_aurora_pkt_hdr phdr;
   struct drm_aurora_pkt_compute pc;
   mock_ring_copy(&m, off, &phdr, sizeof(phdr));
   mock_ring_copy(&m, off + sizeof(phdr), &pc, sizeof(pc));
   assert(phdr.type == DRM_AURORA_PKT_COMPUTE && pc.prior_render == 3);
   off += phdr.size_bytes;

   struct drm_aurora_pkt_render pr0;
   mock_ring_copy(&m, off, &phdr, sizeof(phdr));
   mock_ring_copy(&m, off + sizeof(phdr), &pr0, sizeof(pr0));
   assert(phdr.type == DRM_AURORA_PKT_RENDER &&
          pr0.frag_prior_render == 1 && pr0.ta_prior_render == 3 &&
          pr0.ta_prior_compute == 4);
   off += phdr.size_bytes;

   struct drm_aurora_pkt_render pr1;
   mock_ring_copy(&m, off, &phdr, sizeof(phdr));
   mock_ring_copy(&m, off + sizeof(phdr), &pr1, sizeof(pr1));
   assert(phdr.type == DRM_AURORA_PKT_RENDER &&
          pr1.frag_prior_render == 1 && pr1.ta_prior_render == 3);

   /* Partial failure marks ordinals_desynced so subsequent submits fall back
    * conservatively to count + 1. */
   m.script_len = 1;
   m.commit_pkts[0] = 1;
   m.fail_errno[0] = EIO;
   m.kick_calls = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == EIO);
   assert(dev.aurora_v2->queues[0].ordinals_desynced);

   m.script_len = 0;
   m.kick_calls = 0;
   const uint32_t s3_start = dev.aurora_v2->queues[0].prod_bytes;
   assert(submit_stream(&dev, &cs) == 0);
   mock_ring_copy(&m, s3_start, &phdr, sizeof(phdr));
   mock_ring_copy(&m, s3_start + sizeof(phdr), &pc, sizeof(pc));
   assert(phdr.type == DRM_AURORA_PKT_COMPUTE && pc.prior_render == 1);

   teardown_device_and_queue(&dev);
}

/* Split TA prefix with no fragment render barrier (ta_render_exact > 1 &&
 * frag_render_exact == 0) must preserve exact ta_prior_render instead of
 * collapsing to 1, both within a submit and across submissions. */
static void
test_split_ta_zero_frag_render_prior(void)
{
   for (unsigned with_exact = 0; with_exact < 2; ++with_exact) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      static struct cmd_stream cs;

      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.hal_generation = 300;
      if (with_exact)
         dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;

      /* Submit 1: 3 baseline renders (ordinals 1..3). */
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      stream_render(&cs, 2);
      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 3);
      assert(dev.aurora_v2->queues[0].submitted_renders == 3);

      /* Submit 2:
       * - Render 0: baseline
       * - Render 1: TA waits on earlier-submit ordinal 1 (dist = (3-1)+1+1 = 4),
       *   FRAG has no render barrier (frag_render_exact = 0).
       * - Render 2: baseline
       * - Render 3: TA waits on local render 1 (dist = 3),
       *   FRAG has no render barrier (frag_render_exact = 0). */
      const uint32_t s2_start = dev.aurora_v2->queues[0].prod_bytes;
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 3);

      struct drm_asahi_cmd_render_staged r1 = {
         .render.legacy.legacy = {
            .vdm_ctrl_stream_base = 0x22100,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
         },
         .stage_prefixes = {
            .ta_vdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .ta_prior_vdm = 1,
         },
      };
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r1, sizeof(r1));
      stream_render(&cs, 4);

      struct drm_asahi_cmd_render_staged r3 = {
         .render.legacy.legacy = {
            .vdm_ctrl_stream_base = 0x22300,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_STAGE_PREFIXES,
         },
         .stage_prefixes = {
            .ta_vdm_barrier = 1,
            .ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         },
      };
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r3, sizeof(r3));

      assert(submit_stream(&dev, &cs) == 0);
      uint32_t off = s2_start;
      const uint64_t want_ta[2][4] = {
         { 0, 1, 0, 1 },
         { 0, 4, 0, 3 },
      };
      for (unsigned n = 0; n < 4; ++n) {
         struct drm_aurora_pkt_hdr phdr;
         struct drm_aurora_pkt_render pr;
         mock_ring_copy(&m, off, &phdr, sizeof(phdr));
         mock_ring_copy(&m, off + sizeof(phdr), &pr, sizeof(pr));
         assert(phdr.type == DRM_AURORA_PKT_RENDER);
         assert(pr.ta_prior_render == want_ta[with_exact][n]);
         assert(pr.frag_prior_render == 0);
         off += phdr.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }
}

/* Multi-attachment (MRT, compressed ZLS/shadow) disjoint_render_suffix
 * narrowing, ZLS coverage safety guard, and expanded RENDER_LOOKBACK=32. */
static void
test_mrt_and_zls_disjoint_render_prior(void)
{
   enum {
      MRT_DISJOINT,
      MRT_OVERLAP_LATER_ATT,
      ZLS_SHADOW_DISJOINT,
      ZLS_UNCOVERED_PREV,
      ZLS_UNCOVERED_CUR,
   };
   static const struct {
      unsigned mode;
      uint64_t ta, frag;
   } cases[] = {
      { MRT_DISJOINT,          2, 2 },
      { MRT_OVERLAP_LATER_ATT, 1, 1 },
      { ZLS_SHADOW_DISJOINT,   2, 2 },
      { ZLS_UNCOVERED_PREV,    1, 1 },
      { ZLS_UNCOVERED_CUR,     1, 1 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned mode = cases[i].mode;
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      static struct cmd_stream cs;

      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.hal_generation = 300;
      dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_RENDER_ATTACHMENTS |
                                         DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;

      cs.size = 0;
      stream_render(&cs, 0);
      stream_render(&cs, 1);

      /* Render 2 (skipped by Render 3): */
      struct drm_asahi_attachment att2[4];
      unsigned att2_n = 0;
      struct drm_asahi_cmd_render r2 = {
         .vdm_ctrl_stream_base = 0x20200,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS,
      };
      if (mode == ZLS_SHADOW_DISJOINT) {
         att2[0] = (struct drm_asahi_attachment){ .pointer = 0x100000, .size = 0x10000 };
         att2[1] = (struct drm_asahi_attachment){ .pointer = 0x120000, .size = 0x1000 };
         att2_n = 2;
         r2.depth.base = 0x100000;
         r2.depth.comp_base = 0x120000;
      } else {
         att2[0] = (struct drm_asahi_attachment){ .pointer = 0x100000, .size = 0x10000 };
         att2[1] = (struct drm_asahi_attachment){ .pointer = 0x110000, .size = 0x10000 };
         att2[2] = (struct drm_asahi_attachment){ .pointer = 0x120000, .size = 0x10000 };
         att2[3] = (struct drm_asahi_attachment){ .pointer = 0x130000, .size = 0x10000 };
         att2_n = 4;
         r2.depth.base = (mode == ZLS_UNCOVERED_PREV) ? 0x500000 : 0x130000;
      }
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att2,
                  att2_n * sizeof(att2[0]));
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r2, sizeof(r2));

      /* Render 3 (waits on Render 1, vdm_barrier = 2 -> dist = 2): */
      struct drm_asahi_attachment att3[4];
      unsigned att3_n = 0;
      struct drm_asahi_cmd_render r3 = {
         .vdm_ctrl_stream_base = 0x20300,
         .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
         .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS,
      };
      att3[0] = (struct drm_asahi_attachment){ .pointer = 0x200000, .size = 0x10000 };
      att3[1] = (struct drm_asahi_attachment){ .pointer = 0x210000, .size = 0x10000 };
      att3[2] = (struct drm_asahi_attachment){
         .pointer = (mode == MRT_OVERLAP_LATER_ATT) ? 0x138000 : 0x220000,
         .size = 0x10000,
      };
      att3_n = 3;
      r3.depth.base = 0x220000;
      if (mode == ZLS_SHADOW_DISJOINT) {
         att3[3] = (struct drm_asahi_attachment){ .pointer = 0x230000, .size = 0x4000 };
         att3_n = 4;
         r3.stencil.base = 0x230000;
      } else if (mode == ZLS_UNCOVERED_CUR) {
         r3.stencil.comp_base = 0x600000;
      }
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att3,
                  att3_n * sizeof(att3[0]));
      size_t off3 = cs.size;
      stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r3, sizeof(r3));
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cs.buf + off3, sizeof(hdr));
      hdr.vdm_barrier = 2;
      memcpy(cs.buf + off3, &hdr, sizeof(hdr));

      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 4);
      uint32_t off = 0;
      for (unsigned n = 0; n < 4; ++n) {
         struct drm_aurora_pkt_hdr phdr;
         struct drm_aurora_pkt_render pr;
         memcpy(&phdr, ring_buf + off, sizeof(phdr));
         memcpy(&pr, ring_buf + off + sizeof(phdr), sizeof(pr));
         assert(pr.ta_prior_render == (n == 3 ? cases[i].ta : 0));
         assert(pr.frag_prior_render == (n == 3 ? cases[i].frag : 0));
         off += phdr.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }

   /* Expanded lookback: 12 skips (dist 13) and 32 skips (dist 33, exact
    * RENDER_LOOKBACK boundary) narrow; 33 skips (dist 34) clamp to 1. */
   const unsigned skips_cases[3] = { 12, 32, 33 };
   const uint64_t want_dist[3] = { 13, 33, 1 };
   for (unsigned ci = 0; ci < 3; ++ci) {
      static uint8_t big_ring[65536];
      static uint8_t big_cmdbuf[65536];
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      struct mock_kick_ctx m;

      setup_device_and_queue(&dev, &progress, big_ring, &m);
      memset(big_ring, 0, sizeof(big_ring));
      dev.aurora_v2->queues[0].ring = big_ring;
      dev.aurora_v2->queues[0].ring_bytes = sizeof(big_ring);
      m.ring = big_ring;
      m.ring_bytes = sizeof(big_ring);
      dev.aurora_v2->info.hal_generation = 300;
      dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_RENDER_ATTACHMENTS |
                                         DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;

      size_t sz = 0;
      const unsigned total = 1 + skips_cases[ci] + 1;
      for (unsigned n = 0; n < total; ++n) {
         struct drm_asahi_attachment atts[2] = {
            { .pointer = 0x1000000ull + (uint64_t)n * 0x20000ull, .size = 0x10000 },
            { .pointer = 0x1000000ull + (uint64_t)n * 0x20000ull + 0x10000, .size = 0x10000 },
         };
         struct drm_asahi_cmd_header ahdr = {
            .cmd_type = DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS,
            .size = sizeof(atts),
            .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
            .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         };
         assert(sz + sizeof(ahdr) + sizeof(atts) <= sizeof(big_cmdbuf));
         memcpy(big_cmdbuf + sz, &ahdr, sizeof(ahdr));
         sz += sizeof(ahdr);
         memcpy(big_cmdbuf + sz, atts, sizeof(atts));
         sz += sizeof(atts);

         struct drm_asahi_cmd_render r = {
            .vdm_ctrl_stream_base = 0x30000ull + n * 0x100ull,
            .width_px = 64, .height_px = 64, .layers = 1, .samples = 1,
            .flags = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS,
         };
         struct drm_asahi_cmd_header rhdr = {
            .cmd_type = DRM_ASAHI_CMD_RENDER,
            .size = sizeof(r),
            .vdm_barrier = (n + 1 == total) ? 1 : DRM_ASAHI_BARRIER_NONE,
            .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
         };
         assert(sz + sizeof(rhdr) + sizeof(r) <= sizeof(big_cmdbuf));
         memcpy(big_cmdbuf + sz, &rhdr, sizeof(rhdr));
         sz += sizeof(rhdr);
         memcpy(big_cmdbuf + sz, &r, sizeof(r));
         sz += sizeof(r);
      }

      struct drm_asahi_submit sub = {
         .queue_id = 7,
         .cmdbuf_size = (uint32_t)sz,
         .cmdbuf = (uintptr_t)big_cmdbuf,
      };
      assert(agx_aurora_v2_ops.submit(&dev, &sub, NULL) == 0);
      assert(m.executed_count == total);

      uint32_t off = 0;
      for (unsigned n = 0; n < total; ++n) {
         struct drm_aurora_pkt_hdr phdr;
         struct drm_aurora_pkt_render pr;
         memcpy(&phdr, big_ring + off, sizeof(phdr));
         memcpy(&pr, big_ring + off + sizeof(phdr), sizeof(pr));
         if (n + 1 == total) {
            assert(pr.ta_prior_render == want_dist[ci]);
            assert(pr.frag_prior_render == want_dist[ci]);
         } else {
            assert(pr.ta_prior_render == 0 && pr.frag_prior_render == 0);
         }
         off += phdr.size_bytes;
      }
      teardown_device_and_queue(&dev);
   }
}

static void
test_zls_depth_only_feature(void)
{
   static_assert(DRM_AURORA_FEAT_ZLS_DEPTH_ONLY == (1ULL << 21),
                 "DRM_AURORA_FEAT_ZLS_DEPTH_ONLY uses bit 21 (above #6053 bits 17..19 and #6315 bit 20)");

   const uint64_t cases[3] = {
      DRM_AURORA_FEAT_KICK_NO_QUERY_ACCESS,
      DRM_AURORA_FEAT_COMPUTE_PLACEMENT,
      DRM_AURORA_FEAT_ZLS_DEPTH_ONLY,
   };
   const bool expect[3] = { false, false, true };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 16;
      m.info.gpu_variant = 'G';
      m.info.hal_generation = 200;
      m.info.feat_compat = cases[i];

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY) ==
             expect[i]);
      teardown_device_and_queue(&dev);
   }
}

static void
test_g18_hal400_features(void)
{
   const struct {
      uint32_t hal_gen;
      uint32_t max_tile_bytes;
      bool expect_base;
      bool expect_wide_tile;
   } cases[] = {
      {300, 65536, false, false},
      {300, 131072, false, false},
      {400, 65536, true, false},
      {400, 131072, true, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 18;
      m.info.gpu_variant = 'G';
      m.info.hal_generation = cases[i].hal_gen;
      m.info.max_tile_buffer_bytes = cases[i].max_tile_bytes;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      const uint64_t base_bits = DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS |
                                 DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE;
      const uint64_t wide_bits = DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES |
                                 DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B;
      assert((params.features & base_bits) ==
             (cases[i].expect_base ? base_bits : 0));
      assert((params.features & wide_bits) ==
             (cases[i].expect_wide_tile ? wide_bits : 0));
      teardown_device_and_queue(&dev);
   }
}

static void
test_g18_compute_resources(void)
{
   /* Feature bit maps 1:1 from DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES. */
   for (unsigned enable = 0; enable < 2; enable++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 18;
      m.info.gpu_variant = 'G';
      m.info.hal_generation = 400;
      m.info.feat_compat = enable ? DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES : 0;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES) ==
             (enable != 0));
      teardown_device_and_queue(&dev);
   }

   /* Submission emits DRM_AURORA_SUB_G18_COMPUTE_RESOURCES with all 16 words. */
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.hal_generation = 400;
   dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES;

   struct drm_asahi_cmd_compute_g18 cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.base.legacy.flags = DRM_ASAHI_COMPUTE_G18_RESOURCES;
   cmd.base.legacy.cdm_ctrl_stream_base = UINT64_C(0x1010000000);
   cmd.base.legacy.cdm_ctrl_stream_end = UINT64_C(0x1010000100);
   cmd.resources = (struct drm_asahi_g18_compute_resources){
      .version = 2,
      .flags = 1,
      .registers_16 = 128,
      .scratch_bytes = 384,
      .spectpr_scratch_bytes = 384,
      .staging_16 = 16,
      .local_bytes = 4096,
      .variable_shared_bytes = 256,
      .local_size = {64, 2, 1},
   };

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &cmd, sizeof(cmd));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.kick_calls == 1 && m.executed_count == 1);

   struct drm_aurora_pkt_hdr phdr;
   memcpy(&phdr, ring_buf, sizeof(phdr));
   assert(phdr.type == DRM_AURORA_PKT_COMPUTE);
   const size_t sub_off =
      sizeof(struct drm_aurora_pkt_hdr) + sizeof(struct drm_aurora_pkt_compute);
   assert(phdr.size_bytes ==
          sub_off + sizeof(struct drm_aurora_sub_hdr) +
             sizeof(struct drm_aurora_g18_compute_resources));
   struct drm_aurora_sub_hdr shdr;
   memcpy(&shdr, ring_buf + sub_off, sizeof(shdr));
   assert(shdr.type == DRM_AURORA_SUB_G18_COMPUTE_RESOURCES);
   assert(shdr.count == 1);
   assert(shdr.size_bytes ==
          sizeof(struct drm_aurora_sub_hdr) +
             sizeof(struct drm_aurora_g18_compute_resources));
   struct drm_aurora_g18_compute_resources got;
   memcpy(&got, ring_buf + sub_off + sizeof(shdr), sizeof(got));
   assert(got.version == 2 && got.flags == 1 && got.registers_16 == 128 &&
          got.scratch_bytes == 384 && got.spectpr_scratch_bytes == 384 &&
          got.staging_16 == 16 && got.local_bytes == 4096 &&
          got.variable_shared_bytes == 256 && got.local_size[0] == 64 &&
          got.local_size[1] == 2 && got.local_size[2] == 1 &&
          got.reserved == 0);

   /* Short payload is refused with EINVAL; missing feature with EOPNOTSUPP. */
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &cmd.base, sizeof(cmd.base));
   errno = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &cmd, sizeof(cmd));
   dev.aurora_v2->info.feat_compat &= ~DRM_AURORA_FEAT_G18_COMPUTE_RESOURCES;
   errno = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);

   teardown_device_and_queue(&dev);
}

static void
test_g18_graphics_scratch(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   m.info.size = sizeof(m.info);
   m.info.gpu_generation = 18;
   m.info.hal_generation = 400;
   m.info.max_tile_buffer_bytes = 131072;
   m.info.feat_compat = 0;

   struct drm_asahi_params_global params;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(!(params.features & DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH));

   m.info.feat_compat = DRM_AURORA_FEAT_G18_GRAPHICS_SCRATCH;
   assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
          sizeof(params));
   assert(params.features & DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH);
   dev.aurora_v2->info.feat_compat = m.info.feat_compat;

   struct drm_asahi_cmd_render_g18 cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.legacy.legacy.legacy.flags = DRM_ASAHI_RENDER_G18_RESOURCES;
   cmd.legacy.legacy.legacy.width_px = 64;
   cmd.legacy.legacy.legacy.height_px = 64;
   cmd.legacy.legacy.legacy.layers = 1;
   cmd.legacy.legacy.legacy.samples = 1;
   cmd.legacy.legacy.legacy.sample_size_B = 8;
   cmd.legacy.legacy.legacy.utile_width_px = 32;
   cmd.legacy.legacy.legacy.utile_height_px = 32;
   cmd.resources = (struct drm_asahi_g18_render_resources){
      .version = 1,
      .flags = 3,
      .vertex_registers_16 = 128,
      .vertex_scratch_bytes = 256,
      .vertex_staging_16 = 32,
      .fragment_registers_16 = 96,
      .fragment_scratch_bytes = 512,
      .fragment_staging_16 = 16,
      .tile_registers_16 = {32, 48, 0, 16},
      .tile_staging_16 = {8, 12, 0, 4},
   };

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &cmd, sizeof(cmd));
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.kick_calls == 1 && m.executed_count == 1);

   struct drm_aurora_pkt_hdr phdr;
   memcpy(&phdr, ring_buf, sizeof(phdr));
   assert(phdr.type == DRM_AURORA_PKT_RENDER);
   const size_t sub_off =
      sizeof(struct drm_aurora_pkt_hdr) + sizeof(struct drm_aurora_pkt_render);
   assert(phdr.size_bytes ==
          sub_off + sizeof(struct drm_aurora_sub_hdr) +
             sizeof(struct drm_aurora_g18_render_resources));
   struct drm_aurora_sub_hdr shdr;
   memcpy(&shdr, ring_buf + sub_off, sizeof(shdr));
   assert(shdr.type == DRM_AURORA_SUB_G18_RENDER_RESOURCES);
   assert(shdr.count == 1);
   assert(shdr.size_bytes ==
          sizeof(struct drm_aurora_sub_hdr) +
             sizeof(struct drm_aurora_g18_render_resources));
   struct drm_aurora_g18_render_resources got;
   memcpy(&got, ring_buf + sub_off + sizeof(shdr), sizeof(got));
   assert(got.version == 1 && got.flags == 3 &&
          got.vertex_registers_16 == 128 && got.vertex_scratch_bytes == 256 &&
          got.vertex_staging_16 == 32 && got.fragment_registers_16 == 96 &&
          got.fragment_scratch_bytes == 512 && got.fragment_staging_16 == 16 &&
          got.tile_registers_16[0] == 32 && got.tile_registers_16[1] == 48 &&
          got.tile_registers_16[2] == 0 && got.tile_registers_16[3] == 16 &&
          got.tile_staging_16[0] == 8 && got.tile_staging_16[1] == 12 &&
          got.tile_staging_16[2] == 0 && got.tile_staging_16[3] == 4 &&
          got.reserved[0] == 0 && got.reserved[1] == 0 &&
          got.reserved[2] == 0 && got.reserved[3] == 0);

   /* Short payload is refused with EINVAL; missing feature with EOPNOTSUPP. */
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &cmd.legacy.legacy.legacy,
               sizeof(cmd.legacy.legacy.legacy));
   errno = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_CMD_RENDER, &cmd, sizeof(cmd));
   dev.aurora_v2->info.feat_compat &= ~DRM_AURORA_FEAT_G18_GRAPHICS_SCRATCH;
   errno = 0;
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);

   teardown_device_and_queue(&dev);
}

int
main(void)
{
   test_queue_create_maps();
   test_queue_create_layout();
   test_single_kick();
   test_refusal(ENOMEM);
   test_refusal(ENOSPC);
   test_partial_failure(ENOMEM, 6, 3, false);
   test_partial_failure(ENOSPC, 40, 35, false);
   test_partial_failure(EIO, 40, 0, false);
   test_partial_failure(EINVAL, 40, 33, false);
   test_partial_failure(ENOMEM, 40, 32, true);
   test_partial_failure(ENOSPC, 40, 32, true);
   test_partial_failure(ENOMEM, 40, 0, true);
   test_retry_goes_on();
   test_compute_resources_emission();
   test_compute_resources_refusals();
   test_compute_resources_feature();
   test_visible_completion_feature();
   test_flags_and_features();
   test_helper_refused();
   test_scratch_helpers();
   test_compute_intersector_refused();
   test_no_query_access();
   test_render_resources();
   test_render_resources_feature();
   test_msaa_zls_compression_feature();
   test_vm_error_word();
   test_vm_status_query();
   test_vm_status_map_failure();
   test_render_resources_v2();
   test_render_attachments();
   test_compute_attachments();
   test_ray_queries();
   test_render_prior();
   test_bind_cached_default();
   test_other_pair_render_prior();
   test_other_pair_render_prior_multispan();
   test_split_ta_render_prior();
   test_split_ta_zero_frag_render_prior();
   test_mrt_and_zls_disjoint_render_prior();
   test_cross_submit_exact_priors();
   test_kick_no_query_access_flag();
   test_compute_placement();
   test_exact_compute_prior();
   test_progress_timeline_and_large_ring();
   test_zls_depth_only_feature();
   test_g18_hal400_features();
   test_g18_compute_resources();
   test_g18_graphics_scratch();
   printf("ok\n");
   return 0;
}
