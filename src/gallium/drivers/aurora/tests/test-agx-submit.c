/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Exercise the real Gallium batch/BO lifetime and submit builder, replacing
 * only the kernel submit operation. The shim supplies device setup, not GPU
 * execution. Inspect barriers and fence placement at the ioctl boundary. */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include "drm-uapi/dma-buf.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static unsigned calls, computes, renders, expected_inputs;
static struct agx_context *current_ctx;
static bool fail_submit, hold_submitted, check_custom_barriers;
static bool expect_fragment_barriers;
static uint16_t expected_vdm_barrier, expected_cdm_barrier;
static uint32_t first_output, expected_acquire;
static bool hold_retirement;
static struct {
   unsigned count;
   uint16_t size[4];
   uint32_t flags[4];
   struct drm_asahi_g18_compute_resources resources[4];
} recorded_computes;

/* Model a dma-buf's acquire and release without requiring a real GPU. */
static uint32_t expected_anchor;
static int shared_fd = -1;
static bool released;
int __real_drmIoctl(int fd, unsigned long request, void *arg);
int __wrap_drmIoctl(int fd, unsigned long request, void *arg);

int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (shared_fd >= 0 && fd == shared_fd) {
      if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
         struct dma_buf_export_sync_file *sync = arg;
         sync->fd = dup(fd);
         CHECK(sync->fd >= 0);
         return 0;
      }
      CHECK(request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE);
      CHECK(((struct dma_buf_import_sync_file *)arg)->fd >= 0);
      released = true;
      return 0;
   }
   return __real_drmIoctl(fd, request, arg);
}

int __real_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                         int64_t timeout, unsigned flags, uint32_t *first);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                         int64_t timeout, unsigned flags, uint32_t *first);

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                     int64_t timeout, unsigned flags, uint32_t *first)
{
   /* Keep submitted batches in flight for the driver's retirement poll. */
   if (timeout == 0 && (hold_submitted || (hold_retirement && first)))
      return -ETIME;
   return __real_drmSyncobjWait(fd, handles, count, timeout, flags, first);
}


static int
inspect_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   calls++;
   struct agx_context *ctx = current_ctx;
   CHECK(submit->in_sync_count == expected_inputs);
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   if (expected_acquire) {
      CHECK(syncs[0].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(syncs[0].handle == expected_acquire);
   }
   /* Once a context has sibling work, the final submission of a batch also
    * signals the context's cumulative anchor, at a fresh point. */
   if (ctx->sib.anchored && submit->out_sync_count == 4) {
      const struct drm_asahi_sync *anchor =
         &syncs[submit->in_sync_count + 3];
      CHECK(anchor->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE);
      CHECK(anchor->handle == ctx->sib.anchor);
      CHECK(anchor->timeline_value == ctx->sib.anchor_point + 1);
   } else {
      CHECK(submit->out_sync_count == 0 || submit->out_sync_count == 1 ||
            submit->out_sync_count == 3);
   }
   if (submit->out_sync_count == 1) {
      first_output = syncs[submit->in_sync_count].handle;
      CHECK(first_output);
   } else if (submit->out_sync_count >= 3) {
      CHECK(syncs[submit->in_sync_count].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(syncs[submit->in_sync_count + 1].sync_type ==
            DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
      CHECK(syncs[submit->in_sync_count + 1].timeline_value != 0);
      CHECK(syncs[submit->in_sync_count + 2].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      if (first_output)
         CHECK(syncs[submit->in_sync_count - 1].handle == first_output);
   }
   unsigned prefix[2] = {0};
   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      CHECK(submit->cmdbuf_size - cursor >= sizeof(struct drm_asahi_cmd_header));
      const struct drm_asahi_cmd_header *h = (void *)(data + cursor);
      CHECK(h->size <= submit->cmdbuf_size - cursor - sizeof(*h));
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         CHECK(h->vdm_barrier == (check_custom_barriers ? expected_vdm_barrier : 0) &&
               h->cdm_barrier == (check_custom_barriers ? expected_cdm_barrier : 0));
         if (recorded_computes.count < ARRAY_SIZE(recorded_computes.size)) {
            const unsigned idx = recorded_computes.count++;
            recorded_computes.size[idx] = h->size;
            const struct drm_asahi_cmd_compute *c =
               (const void *)(data + cursor + sizeof(*h));
            recorded_computes.flags[idx] = c->flags;
            if (h->size == sizeof(struct drm_asahi_cmd_compute_g18)) {
               const struct drm_asahi_cmd_compute_g18 *g =
                  (const void *)(data + cursor + sizeof(*h));
               recorded_computes.resources[idx] = g->resources;
            }
         }
         prefix[1]++;
         computes++;
      } else if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(h->vdm_barrier == (prefix[1] ? DRM_ASAHI_BARRIER_NONE
                                            : (check_custom_barriers ? expected_vdm_barrier : 0)));
         CHECK(h->cdm_barrier == (prefix[1] ? 1
                                            : (check_custom_barriers ? expected_cdm_barrier : 0)));
         const size_t expected_render_size =
            dev->chip == AGX_CHIP_G18G ? sizeof(struct drm_asahi_cmd_render)
                                       : agx_render_command_size(dev);
         CHECK(h->size == expected_render_size);
         const struct drm_asahi_cmd_render *r =
            (const void *)(data + cursor + sizeof(*h));
         CHECK(!!(r->flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) ==
               expect_fragment_barriers);
         prefix[0]++;
         renders++;
      } else {
         CHECK(h->cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS);
         CHECK(h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
               h->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
      }
      cursor += sizeof(*h) + h->size;
   }
   CHECK(prefix[0] <= 1 && prefix[1] <= 1);
   if (submit->out_sync_count == 1)
      expected_inputs++;
   return fail_submit ? -EINVAL : 0;
}

static void
run_batch(struct pipe_context *pctx, bool compute, bool render, bool split,
          bool fail, unsigned bo_count)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_screen *screen = agx_screen(pctx->screen);
   current_ctx = ctx;
   dev->params.max_commands_per_submission = split ? 1 : 64;
   struct agx_batch *batch = agx_get_batch(ctx);

   /* Sparse, large handles used to allocate gigabytes or overflow growth.
    * These BOs retain a caller reference, so retirement never frees them. */
   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[129] = {0};
   CHECK(bo_count <= ARRAY_SIZE(bos));
   for (unsigned i = 0; i < bo_count; i++) {
      bos[i].handle = i ? UINT32_MAX - i : 7;
      bos[i].refcnt = 1;
      bos[i].va = &va;
      bos[i].writer = agx_bo_writer(ctx->queue_id + 1, ctx->dummy_syncobj);
      agx_batch_add_bo(batch, &bos[i]);
      agx_batch_add_bo(batch, &bos[i]);
      CHECK(bos[i].refcnt == 2);
   }
   CHECK(batch->bo_list.set->entries == bo_count);
   CHECK(util_dynarray_num_elements(&batch->bo_list.list, struct agx_bo *) == bo_count);
   CHECK(batch->bo_list.list.capacity <= MAX2(64, bo_count * 2 * sizeof(void *)));
   CHECK(batch->bo_list.set->size < MAX2(32, bo_count * 4));

   /* BO inputs, an explicit acquire, and a cross-context timeline input
    * fill the capacity including both outputs and the split fallback fence. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   p_atomic_set(&screen->flush_wait_seqid, p_atomic_inc_return(&screen->flush_cur_seqid));
   p_atomic_inc(&screen->flush_pub_gen);
   calls = computes = renders = first_output = 0;
   expected_inputs = bo_count + 2;
   fail_submit = fail;
   expect_fragment_barriers = false;
   memset(&ctx->submit_perf, 0, sizeof(ctx->submit_perf));
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   uint64_t last_seqid = ctx->flush_last_seqid;
   agx_batch_submit(ctx, batch, compute ? &c : NULL, render ? &r : NULL);
   /* A HAL200 kernel limited to one command splits a mixed batch in two
    * (split_compute in agx_batch_submit()). */
   const bool split_compute =
      split && compute && render && agx_chip_native_hal200(dev->chip);
   CHECK(calls == (split_compute ? 2 : 1));
   CHECK(computes == compute && renders == render);
   CHECK(ctx->submit_perf.batches == 1);
   CHECK(ctx->submit_perf.mixed_batches == (compute && render));
   CHECK(ctx->submit_perf.submits == calls);
   CHECK(ctx->submit_perf.failures == fail);
   CHECK(ctx->any_faults == fail);
   CHECK(fail ? ctx->flush_last_seqid == last_seqid :
                ctx->flush_last_seqid > last_seqid);
   close(acquire[1]);
   if (ctx->in_sync_fd >= 0) {
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
   }
   agx_sync_all(ctx, "submit test retirement");
   for (unsigned i = 0; i < bo_count; i++)
      CHECK(bos[i].refcnt == 1);
   pctx->flush(pctx, NULL, 0);
   CHECK(ctx->submit_perf.submits == 0 && ctx->submit_perf.batches == 0);
}

struct coalesced_record {
   unsigned in_sync_count;
   unsigned in_binary_sync_count;
   unsigned in_timeline_sync_count;
   uint64_t in_timeline_value;
   unsigned out_sync_count;
   unsigned renders;
   unsigned computes;
   unsigned att_sets;
   unsigned att_clears;
   uint16_t render_vdm_barriers[32];
   uint16_t render_cdm_barriers[32];
   uint64_t render_flags[32];
   uint64_t render_zls_ctrl[32];
   uint16_t ta_vdm[32], ta_cdm[32];
   uint64_t anchor;
   uint16_t compute_vdm_barriers[32];
   uint16_t compute_cdm_barriers[32];
};

static struct coalesced_record coalesced_log[16];
static unsigned coalesced_calls;
static bool coalesced_fail;
static int exported_acquire_fd = -1;
struct late_pub_hook_state {
   bool armed;
   bool ran;
   struct agx_context *ctx_a;
   struct pipe_screen *screen;
   struct pipe_context *pctx_b;
   struct pipe_context *pctx_c;
   uint64_t seq_b;
   uint64_t gen_b;
};
static struct late_pub_hook_state late_pub_hook;

/* The no-op drm-shim stubs DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD; provide a dummy
 * file descriptor so agx_fence_create() and fence_server_sync() can run. */
int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   CHECK(handle);
   int dup_fd = exported_acquire_fd >= 0
      ? fcntl(exported_acquire_fd, F_DUPFD_CLOEXEC, 0)
      : open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dup_fd >= 0);
   *sync_file_fd = dup_fd;
   return 0;
}

static int
inspect_coalesced_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                         struct agx_submit_virt *virt)
{
   /* Deterministic hook for the 3-context late-publication race: pause
    * Context A after it reserved seqid A, run B (flush) and C (wait +
    * retire), then let A finish submitting and flush late. */
   if (late_pub_hook.armed && late_pub_hook.ctx_a &&
       submit->queue_id == late_pub_hook.ctx_a->queue_id) {
      late_pub_hook.armed = false;
      struct agx_screen *ascreen = agx_screen(late_pub_hook.screen);
      struct agx_context *ctx_b = agx_context(late_pub_hook.pctx_b);
      struct agx_context *ctx_c = agx_context(late_pub_hook.pctx_c);
      struct drm_asahi_cmd_render r = {0};

      /* B submits seqid B > seqid A and flushes normally. */
      struct agx_batch *b_b = agx_get_batch(ctx_b);
      agx_batch_queue_or_submit(ctx_b, b_b, NULL, &r);
      late_pub_hook.pctx_b->flush(late_pub_hook.pctx_b, NULL, 0);
      late_pub_hook.seq_b = ctx_b->flush_last_seqid;
      late_pub_hook.gen_b = p_atomic_read(&ascreen->flush_pub_gen);
      CHECK(late_pub_hook.seq_b > 0);
      CHECK(p_atomic_read(&ascreen->flush_wait_seqid) == late_pub_hook.seq_b);
      CHECK(late_pub_hook.gen_b == 1);

      /* C submits waiting on B (deferred flush), completes, and retires. */
      const unsigned c0_idx = coalesced_calls;
      struct agx_batch *b_c0 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c0, NULL, &r);
      late_pub_hook.pctx_c->flush(late_pub_hook.pctx_c, NULL,
                                  PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == c0_idx + 1);
      CHECK(coalesced_log[c0_idx].in_sync_count == 1);
      CHECK(coalesced_log[c0_idx].in_timeline_sync_count == 1);
      CHECK(coalesced_log[c0_idx].in_timeline_value == late_pub_hook.seq_b);

      agx_sync_all(ctx_c, "retire c0 before late a");
      CHECK(ctx_c->flush_retired_seqid == late_pub_hook.seq_b);
      CHECK(ctx_c->flush_retired_gen == late_pub_hook.gen_b);

      /* Before A publishes late, C elides the already-retired wait on B. */
      const unsigned c1_idx = coalesced_calls;
      struct agx_batch *b_c1 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c1, NULL, &r);
      late_pub_hook.pctx_c->flush(late_pub_hook.pctx_c, NULL,
                                  PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == c1_idx + 1);
      CHECK(coalesced_log[c1_idx].in_sync_count == 0);
      agx_sync_all(ctx_c, "retire c1 before late a");

      /* Keep A's read in flight while A finishes submitting and flushes. */
      hold_submitted = true;
      late_pub_hook.ran = true;
   }

   CHECK(coalesced_calls < ARRAY_SIZE(coalesced_log));
   struct coalesced_record *rec = &coalesced_log[coalesced_calls++];
   memset(rec, 0, sizeof(*rec));
   rec->in_sync_count = submit->in_sync_count;
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ) {
         rec->in_binary_sync_count++;
      } else if (syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ) {
         rec->in_timeline_sync_count++;
         rec->in_timeline_value = syncs[i].timeline_value;
      }
   }
   rec->out_sync_count = submit->out_sync_count;
   for (unsigned i = 0; i < submit->out_sync_count; ++i) {
      const struct drm_asahi_sync *out = &syncs[submit->in_sync_count + i];
      if (out->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE &&
          expected_anchor && out->handle == expected_anchor)
         rec->anchor = out->timeline_value;
   }

   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      CHECK(submit->cmdbuf_size - cursor >= sizeof(struct drm_asahi_cmd_header));
      const struct drm_asahi_cmd_header *h = (void *)(data + cursor);
      CHECK(h->size <= submit->cmdbuf_size - cursor - sizeof(*h));
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         if (rec->renders < ARRAY_SIZE(rec->render_vdm_barriers)) {
            const struct drm_asahi_cmd_render *rc = (const void *)(h + 1);
            rec->render_vdm_barriers[rec->renders] = h->vdm_barrier;
            rec->render_cdm_barriers[rec->renders] = h->cdm_barrier;
            const unsigned i = rec->renders;
            rec->render_flags[i] = rc->flags;
            rec->render_zls_ctrl[i] = rc->zls_ctrl;
            rec->ta_vdm[i] = h->vdm_barrier;
            rec->ta_cdm[i] = h->cdm_barrier;
            if (rc->flags & DRM_ASAHI_RENDER_STAGE_PREFIXES) {
               CHECK(!(rc->flags & (DRM_ASAHI_RENDER_FRAGMENT_BARRIERS |
                                    DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS)));
               if (dev->params.features &
                   DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) {
                  const struct drm_asahi_cmd_render_staged *r =
                     (const void *)rc;
                  CHECK(h->size == sizeof(*r));
                  rec->ta_vdm[i] = r->stage_prefixes.ta_vdm_barrier;
                  rec->ta_cdm[i] = r->stage_prefixes.ta_cdm_barrier;
                  CHECK(!r->stage_prefixes.ta_prior_cdm &&
                        !r->stage_prefixes.ta_prior_vdm);
               } else {
                  const struct drm_asahi_cmd_render_with_stage_prefixes *r =
                     (const void *)rc;
                  CHECK(dev->params.features &
                        DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES);
                  CHECK(h->size == sizeof(*r));
                  rec->ta_vdm[i] = r->ta_vdm_barrier;
                  rec->ta_cdm[i] = r->ta_cdm_barrier;
                  CHECK(!r->ta_prior_cdm && !r->ta_prior_vdm);
               }
            } else if (rc->flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS) {
               const struct drm_asahi_cmd_render_with_stage_prior *r =
                  (const void *)rc;
               CHECK(h->size == sizeof(*r));
               rec->ta_cdm[i] = r->ta_cdm_barrier;
            } else if (rc->flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) {
               rec->ta_vdm[i] = DRM_ASAHI_BARRIER_NONE;
            }
         }
         rec->renders++;
      } else if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         if (rec->computes < ARRAY_SIZE(rec->compute_vdm_barriers)) {
            rec->compute_vdm_barriers[rec->computes] = h->vdm_barrier;
            rec->compute_cdm_barriers[rec->computes] = h->cdm_barrier;
         }
         rec->computes++;
      } else if (h->cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS) {
         CHECK(h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
               h->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
         if (h->size > 0)
            rec->att_sets++;
         else
            rec->att_clears++;
      }
      cursor += sizeof(*h) + h->size;
   }
   return coalesced_fail ? -EINVAL : 0;
}

static void
run_stage_prefix_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved = dev->params.features;
   const bool m5 = agx_chip_g17_m5(dev->chip);
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   const uint64_t v1 = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES;
   const uint64_t v2 = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   const uint64_t compute = DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS;
   const uint64_t modes[] = {v1, v2, compute, 0};
   dev->params.max_commands_per_submission = 64;
   dev->ops.submit = inspect_coalesced_submit;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_resource *buf = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4096);
   struct pipe_resource *rt = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4096);
   CHECK(buf && rt);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};

   for (unsigned mode = 0; mode < ARRAY_SIZE(modes); ++mode) {
      dev->params.features = (saved & ~(v1 | v2 | compute)) | modes[mode] |
                             DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                             DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(rt), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      /* A clear targets an attachment, not a vertex input. */
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(buf), 0);
      if (m5) {
         struct agx_cdm_dispatch dispatch = {.end = 4};
         util_dynarray_append(&b->cdm_dispatch, dispatch);
      }
      agx_batch_queue_or_submit(ctx, b, &c, NULL);
      b = agx_get_batch(ctx);
      agx_batch_reads(b, agx_resource(rt));
      agx_batch_reads(b, agx_resource(buf));
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      /* The same compute output used as a vertex input retains the wait. */
      for (unsigned binding = 0; binding < 4; ++binding) {
         b = agx_get_batch(ctx);
         struct agx_stage *vs = &ctx->stage[MESA_SHADER_VERTEX];
         if (binding == 0) {
            struct agx_vertex_elements attr = {.num_attribs = 1};
            attr.key[0].format = PIPE_FORMAT_R32_FLOAT;
            ctx->attributes = &attr;
            ctx->vb_mask = 1;
            ctx->vertex_buffers[0].buffer.resource = buf;
            agx_upload_vbos(b);
            ctx->vertex_buffers[0].buffer.resource = NULL;
            ctx->vb_mask = 0;
            ctx->attributes = NULL;
         } else if (binding == 1) {
            vs->cb_mask = 1;
            vs->cb[0] =
               (struct pipe_constant_buffer){.buffer = buf, .buffer_size = 16};
            agx_set_cbuf_uniforms(b, MESA_SHADER_VERTEX);
            vs->cb[0] = (struct pipe_constant_buffer){0};
            vs->cb_mask = 0;
         } else if (binding == 2) {
            vs->ssbo[0] =
               (struct pipe_shader_buffer){.buffer = buf, .buffer_size = 16};
            agx_set_ssbo_uniforms(b, MESA_SHADER_VERTEX);
            vs->ssbo[0] = (struct pipe_shader_buffer){0};
         } else {
            /* Shared by sampled textures, indices and indirect arguments. */
            agx_batch_reads_stage(b, agx_resource(buf), MESA_SHADER_VERTEX);
         }
         CHECK(b->vtx_needs_compute_barrier);
         agx_batch_reads(b, agx_resource(rt));
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
      }

      hold_submitted = true;
      if (m5) {
         b = agx_get_batch(ctx);
         b->vs_preamble_scratch = 16;
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         /* Submit the TPS batch in the first group so the next disjoint render
          * lands in a second ioctl while TPS is in flight. */
         agx_submit_pending(ctx);
         b = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         /* A later barrier must not retroactively order this render. */
         agx_memory_barrier(pctx, PIPE_BARRIER_FRAMEBUFFER);
      }

      agx_submit_pending(ctx);
      const struct coalesced_record *log = coalesced_log;
      CHECK(coalesced_calls == (m5 ? 2 : 1) && log->computes == 1);
      CHECK(log->render_vdm_barriers[1] == 1 &&
            log->render_cdm_barriers[1] == 1);
      CHECK(!!(log->render_flags[1] & DRM_ASAHI_RENDER_STAGE_PREFIXES) ==
            (mode < 2));
      CHECK(log->ta_vdm[1] == (m5 || mode == 2 ? 1 : none));
      CHECK(log->ta_cdm[1] == (mode < 2 || (mode == 2 && !m5) ? none : 1));
      for (unsigned i = 2; i < 6; ++i)
         CHECK(log->ta_cdm[i] == 1);
      if (m5) {
         /* The eighth command (TPS) ends the first group. A disjoint
          * render in the next ioctl can overlap even with it in flight. */
         CHECK(log->renders == 7 && log->ta_vdm[6] == 6);
         CHECK(log[1].renders == 1 && log[1].ta_vdm[0] == none);
         CHECK(!(log->render_flags[1] & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      }

      /* Same producer, now in a prior ioctl. */
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf), MESA_SHADER_VERTEX);
      agx_batch_reads_stage(b, agx_resource(rt), MESA_SHADER_FRAGMENT);
      CHECK(b->vtx_needs_compute_barrier && !b->vtx_needs_render_barrier);
      ctx->batch = NULL;
      agx_batch_submit(ctx, b, NULL, &r);
      const struct coalesced_record *direct = &log[coalesced_calls - 1];
      CHECK(direct->renders == 1 && direct->ta_cdm[0] == 0);
      CHECK(direct->ta_vdm[0] == (m5 ? 0 : none));
      hold_submitted = false;
      agx_sync_all(ctx, "stage prefixes");
   }

   pipe_resource_reference(&buf, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   dev->params.features = saved;
}

static void
check_coalescing_limits(struct agx_context *ctx)
{
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   coalesced_calls = 0;

   /* Twenty-two batches, twenty-three hardware commands including a mixed prepass. */
   for (unsigned i = 0; i < 22; ++i) {
      struct agx_batch *b = agx_get_batch(ctx);
      b->draws = 1;
      agx_batch_queue_or_submit(ctx, b, i == 0 ? &c : NULL, &r);
      CHECK(!coalesced_calls);
   }
   CHECK(ctx->pending.hw_cmds == 23);
   agx_batch_queue_or_submit(ctx, agx_get_compute_batch(ctx), &c, NULL);
   CHECK(coalesced_calls == 1 && !ctx->pending.hw_cmds);
   CHECK(coalesced_log[0].renders == 22 && coalesced_log[0].computes == 2);

   struct agx_batch *b = agx_get_batch(ctx);
   b->draws = 15;
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 1 && ctx->pending.hw_cmds == 1);
   b = agx_get_batch(ctx);
   b->draws = 16;
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && !ctx->pending.hw_cmds);
   CHECK(coalesced_log[1].renders == 2);
   agx_sync_all(ctx, "bounded coalescing");
}

static void
check_vertex_dependencies(struct agx_context *ctx)
{
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   const unsigned barriers[] = {
      PIPE_BARRIER_FRAMEBUFFER | PIPE_BARRIER_TEXTURE,
      PIPE_BARRIER_VERTEX_BUFFER | PIPE_BARRIER_INDEX_BUFFER |
         PIPE_BARRIER_INDIRECT_BUFFER | PIPE_BARRIER_CONSTANT_BUFFER |
         PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE,
   };
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   struct pipe_resource *buf[3];
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i) {
      buf[i] = pipe_buffer_create(ctx->base.screen, PIPE_BIND_SHADER_BUFFER,
                                  PIPE_USAGE_DEFAULT, 4096);
      CHECK(buf[i]);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(barriers); ++i) {
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes_storage_range(b, agx_resource(buf[0]), 0, 16);
      b->incoherent_writes = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      struct pipe_image_view image = {
         .resource = buf[1], .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         .format = PIPE_FORMAT_R32_UINT, .u.buf.size = 16,
      };
      agx_batch_track_image(b, MESA_SHADER_COMPUTE, &image, true);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);
      ctx->base.memory_barrier(&ctx->base, barriers[i]);

      /* The same two outputs go to fragment, vertex fetch, then a VS
       * image. Keep both header waits, deferring only the unused TA ones. */
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf[0]), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf[1]), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf[2]), MESA_SHADER_VERTEX);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf[0]), MESA_SHADER_VERTEX);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_batch(ctx);
      image.shader_access = PIPE_IMAGE_ACCESS_READ;
      agx_batch_track_image(b, MESA_SHADER_VERTEX, &image, false);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);

      const struct coalesced_record *log = coalesced_log;
      CHECK(coalesced_calls == 1 && log->renders == 4 && log->computes == 1);
      CHECK(log->render_flags[1] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
      CHECK(log->render_vdm_barriers[1] == 1 && log->render_cdm_barriers[1] == 1);
      CHECK(log->ta_vdm[1] == none && log->ta_cdm[1] == none);
      CHECK(log->ta_vdm[2] == 1 && log->ta_cdm[2] == none);
      CHECK(log->ta_vdm[3] == none && log->ta_cdm[3] == 1);
      agx_sync_all(ctx, "vertex dependencies after memory barrier");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      pipe_resource_reference(&buf[i], NULL);
}

static pipe_draw_func post_barrier_orig_draw;
static unsigned post_barrier_draw_calls;

static void
observe_post_barrier_draws(struct pipe_context *pipe,
                           const struct pipe_draw_info *info,
                           unsigned drawid,
                           const struct pipe_draw_indirect_info *indirect,
                           const struct pipe_draw_start_count_bias *draws,
                           unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pipe);

   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && agx_batch_is_active(batch));
   uint64_t before = batch->work_barriers.shader_epoch;

   /* Barrier while the render batch stays open (!incoherent_writes), then a
    * repeat draw with clean descriptors (agx_draw_vbo_repeat). */
   agx_memory_barrier(pipe, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   CHECK(ctx->shader_barrier_epoch > before);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == before);
   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == ctx->shader_barrier_epoch);

   /* Barrier again, invalidate repeat template so the next draw takes
    * agx_draw_vbo() directly with unchanged descriptor state (stage.dirty == 0). */
   before = batch->work_barriers.shader_epoch;
   batch->repeat.valid = false;
   agx_memory_barrier(pipe, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   CHECK(ctx->shader_barrier_epoch > before);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == before);
   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == ctx->shader_barrier_epoch);

   post_barrier_draw_calls++;
}

static void
run_post_barrier_single_draw_check(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_Z24_UNORM_S8_UINT,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *dst = screen->resource_create(screen, &tmpl);
   struct pipe_resource *src = screen->resource_create(screen, &tmpl);
   CHECK(src && dst);
   agx_resource_set_valid(agx_resource(src), 0);
   agx_resource_set_valid(agx_resource(dst), 0);

   post_barrier_orig_draw = pctx->draw_vbo;
   post_barrier_draw_calls = 0;
   pctx->draw_vbo = observe_post_barrier_draws;

   const struct pipe_box box = {.width = 128, .height = 64, .depth = 1};
   struct pipe_blit_info blit = {
      .src = {
         .resource = src,
         .format = src->format,
         .box = box,
      },
      .dst = {
         .resource = dst,
         .format = dst->format,
         .box = box,
      },
      .mask = PIPE_MASK_Z,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   pctx->blit(pctx, &blit);
   CHECK(post_barrier_draw_calls == 1);

   pctx->draw_vbo = post_barrier_orig_draw;
   pctx->flush(pctx, NULL, 0);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
   pctx->destroy(pctx);
}

static void
run_unanchored_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved = dev->params.features;
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   dev->params.features = (saved & ~DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL) |
                          DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                          DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                          DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                          DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   dev->ops.submit = inspect_coalesced_submit;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   CHECK(ctx->sib.anchor && !ctx->sib.anchored);
   check_coalescing_limits(ctx);
   check_vertex_dependencies(ctx);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   struct agx_resource res[3] = {0};
   struct agx_va va = {.addr = 0x8000};
   struct agx_bo bos[3] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); i++) {
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};
      res[i].base.b.screen = screen;
      res[i].base.b.target = PIPE_BUFFER;
      res[i].bo = &bos[i];
   }

   coalesced_calls = 0;
   struct agx_batch *b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_compute_batch(ctx);
   agx_batch_reads(b, &res[0]);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_reads(b, &res[1]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(coalesced_calls == 0);

   /* The last shared pass must not put a sync on these six commands. */
   shared_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   CHECK(shared_fd >= 0);
   released = false;
   bos[2].prime_fd = shared_fd;
   bos[2].flags = AGX_BO_SHARED;
   hold_submitted = true;
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && released);
   CHECK(agx_batch_is_submitted(b) && !b->barrier_untracked);
   const struct coalesced_record *log = coalesced_log;
   CHECK(!log->in_sync_count && log->renders == 3 && log->computes == 3);
   CHECK(log->compute_vdm_barriers[0] == none &&
         log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_vdm_barriers[1] == 1 &&
         log->compute_cdm_barriers[1] == none);
   CHECK(log->render_vdm_barriers[2] == 1 && log->render_cdm_barriers[2] == 2);
   CHECK(log->render_flags[2] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log->ta_vdm[2] == none && log->ta_cdm[2] == none);
   CHECK(log->compute_vdm_barriers[2] == 3 &&
         log->compute_cdm_barriers[2] == 1);
   CHECK(log[1].in_binary_sync_count == 1 && log[1].renders == 1);
   CHECK(!(log[1].render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES));
   /* The shared writer is still live. The next frame's private render
    * only waits for the earlier private output in its fragment stage. */
   b = agx_get_batch(ctx);
   agx_batch_reads_stage(b, &res[0], MESA_SHADER_FRAGMENT);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 3 && !log[2].in_sync_count);
   CHECK(log[2].render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log[2].render_vdm_barriers[0] == 0 &&
         log[2].render_cdm_barriers[0] == none && log[2].ta_vdm[0] == none);

   /* Reusing the shared BO itself must reacquire and order tiling. */
   b = agx_get_batch(ctx);
   agx_batch_reads_stage(b, &res[2], MESA_SHADER_VERTEX);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 4 && log[3].in_binary_sync_count == 1);
   CHECK(log[3].ta_vdm[0] == 0 && log[3].ta_cdm[0] == 0);
   hold_submitted = false;
   agx_sync_all(ctx, "shared submit");
   close(shared_fd);
   shared_fd = -1;
   bos[2].flags = 0;

   /* Timestamp publication is a retirement side effect. Only global
    * addressing must block TA even without an explicit vertex BO. */
   coalesced_calls = 0;
   uint64_t times[2] = {0, UINT64_MAX};
   struct agx_query query = {
      .type = PIPE_QUERY_TIMESTAMP, .bo = &bos[0], .ptr.cpu = times,
   };
   b = agx_get_batch(ctx);
   agx_batch_add_timestamp_query(b, &query);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   struct pipe_resource *global = NULL;
   util_dynarray_append(&ctx->global_buffers, global);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   util_dynarray_clear(&ctx->global_buffers);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->renders == 2);
   CHECK(log->render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log->ta_vdm[0] == none && log->ta_cdm[0] == none);
   CHECK(log->ta_vdm[1] == 1 && log->ta_cdm[1] == 0);
   agx_sync_all(ctx, "timestamp and global bindings");

   /* A real full-surface clear begins as a graphics batch. Its conversion
    * at flush must leave a compute producer for both attachment types. */
   if (agx_precomp_launchable(ctx, LIBAGX_FAST_CLEAR(2, 0))) {
      for (unsigned depth = 0; depth < 2; ++depth) {
         struct pipe_resource templ = {
            .target = PIPE_TEXTURE_2D,
            .format =
               depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 256,
            .height0 = 256,
            .depth0 = 1,
            .array_size = 1,
            .nr_samples = 1,
            .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW |
                    (depth ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET),
         };
         struct pipe_resource *tex = screen->resource_create(screen, &templ);
         CHECK(tex);
         struct pipe_framebuffer_state fb = {
            .width = 256,
            .height = 256,
            .layers = 1,
            .samples = 1,
            .nr_cbufs = !depth,
         };
         struct pipe_surface *surf = depth ? &fb.zsbuf : &fb.cbufs[0];
         surf->texture = tex;
         surf->format = templ.format;
         pctx->set_framebuffer_state(pctx, &fb);
         coalesced_calls = 0;
         const union pipe_color_union color = {.f = {0.5f, 0.5f, 0.5f, 1.0f}};
         pctx->clear(pctx, depth ? PIPE_CLEAR_DEPTH : PIPE_CLEAR_COLOR0, 0xf, 0,
                     NULL, &color, 0.5, 0);
         CHECK(ctx->batch);
         agx_flush_batch(ctx, ctx->batch);
         b = agx_get_batch(ctx);
         agx_batch_init_state(b);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         CHECK(coalesced_calls == 1 && log->computes == 1 && log->renders == 1);
         CHECK(log->render_cdm_barriers[0] == 1 && log->ta_cdm[0] == none);
         agx_sync_all(ctx, "fast clear attachment");
         pipe_resource_reference(&tex, NULL);
      }
      struct pipe_framebuffer_state empty = {0};
      pctx->set_framebuffer_state(pctx, &empty);
   }

   /* Only the conflicting command in the next group waits on an earlier
    * ioctl. A query orders both subqueues without a vertex dependency. */
   coalesced_calls = 0;
   hold_submitted = true;
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_submit(ctx, b, &c, NULL);
   CHECK(log->compute_vdm_barriers[0] == none &&
         log->compute_cdm_barriers[0] == none);
   b = agx_get_batch(ctx);
   agx_batch_reads(b, &res[1]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_batch(ctx);
   agx_batch_reads(b, &res[0]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->query_access = true;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(log[1].render_cdm_barriers[0] == none);
   CHECK(log[1].render_cdm_barriers[1] == 0 && log[1].ta_cdm[1] == none);
   CHECK(log[1].compute_vdm_barriers[0] == 2 &&
         log[1].compute_cdm_barriers[0] == 0);
   CHECK(log[1].render_vdm_barriers[2] == 2 &&
         log[1].render_cdm_barriers[2] == 1);
   CHECK(log[1].ta_vdm[2] == none && log[1].ta_cdm[2] == none);
   hold_submitted = false;
   agx_sync_all(ctx, "per-command waits");

   coalesced_calls = 0;
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   b->incoherent_writes = true;
   struct agx_batch *reader = agx_get_batch(ctx);
   agx_batch_reads(reader, &res[0]);
   agx_batch_reads(reader, &res[1]);
   agx_memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   CHECK(agx_batch_is_queued(b));
   CHECK(agx_batch_is_active(reader) && ctx->pending_shader_readers);
   agx_batch_queue_or_submit(ctx, reader, NULL, &r);
   agx_flush_shader_readers(ctx);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   agx_batch_writes_storage(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   hold_submitted = true;
   agx_submit_pending(ctx);
   CHECK(log->render_cdm_barriers[0] == 1 && log->ta_cdm[0] == none);
   CHECK(log->compute_vdm_barriers[1] == 1);
   CHECK(log->compute_cdm_barriers[1] == 1);
   /* Disjoint unanchored render does not stall on tracked SHADER_BUFFER barrier. */
   b = agx_get_batch(ctx);
   ctx->batch = NULL;
   agx_batch_submit(ctx, b, NULL, &r);
   CHECK(log[1].render_cdm_barriers[0] == none &&
         log[1].render_vdm_barriers[0] == none);
   CHECK(log[1].ta_cdm[0] == none && log[1].ta_vdm[0] == none);
   /* Untracked MAPPED_BUFFER barrier still forces an unanchored render wait. */
   agx_memory_barrier(pctx, PIPE_BARRIER_MAPPED_BUFFER);
   b = agx_get_batch(ctx);
   ctx->batch = NULL;
   agx_batch_submit(ctx, b, NULL, &r);
   CHECK(log[2].render_cdm_barriers[0] == 0 &&
         log[2].render_vdm_barriers[0] == 0);
   CHECK(log[2].ta_cdm[0] == none && log[2].ta_vdm[0] == none);
   hold_submitted = false;
   agx_sync_all(ctx, "unanchored barrier");

   /* Keep the active reader until a later shader store needs ordering. */
   coalesced_calls = 0;
   reader = agx_get_compute_batch(ctx);
   agx_batch_init_state(reader);
   agx_batch_reads(reader, &res[1]);
   agx_memory_barrier(pctx, PIPE_BARRIER_IMAGE);
   CHECK(agx_batch_is_active(reader));
   agx_flush_shader_readers(ctx);
   CHECK(agx_batch_is_queued(reader));
   /* Disjoint post-barrier image store does not stall on reader of res[1]. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   b->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   /* Conflicting post-barrier image store to res[1] still orders after reader. */
   struct agx_batch *war = agx_get_compute_batch(ctx);
   war->initialized = true;
   agx_batch_writes_storage(war, &res[1], 0);
   war->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, war, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(log->computes == 3);
   CHECK(log->compute_cdm_barriers[1] == none);
   CHECK(log->compute_cdm_barriers[2] == 1);
   agx_sync_all(ctx, "deferred image barrier");

   /* Disjoint batches recorded before a tracked shader barrier must not
    * serialize on each other or stall a disjoint post-barrier batch, while a
    * conflicting post-barrier batch orders after the conflicting producer. */
   coalesced_calls = 0;
   struct pipe_framebuffer_state saved_fb = ctx->framebuffer;
   ctx->framebuffer.width = 64;
   ctx->batch = NULL;
   struct agx_batch *pre0 = agx_get_batch(ctx);
   pre0->initialized = true;
   agx_batch_writes(pre0, &res[0], 0);
   ctx->framebuffer.width = 128;
   ctx->batch = NULL;
   struct agx_batch *pre1 = agx_get_batch(ctx);
   pre1->initialized = true;
   CHECK(pre1 != pre0);
   agx_batch_writes(pre1, &res[1], 0);
   agx_memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   agx_batch_queue_or_submit(ctx, pre0, &c, NULL);
   agx_batch_queue_or_submit(ctx, pre1, &c, NULL);
   struct agx_batch *post = agx_get_compute_batch(ctx);
   post->initialized = true;
   agx_batch_writes_storage(post, &res[2], 0);
   post->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, post, &c, NULL);
   struct agx_batch *post_dep = agx_get_compute_batch(ctx);
   post_dep->initialized = true;
   agx_batch_reads(post_dep, &res[1]);
   agx_batch_queue_or_submit(ctx, post_dep, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->computes == 4);
   CHECK(log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_cdm_barriers[1] == none);
   CHECK(log->compute_cdm_barriers[2] == none);
   CHECK(log->compute_cdm_barriers[3] == 2);
   agx_sync_all(ctx, "pre-barrier disjoint flush");

   /* Untracked barrier domains (e.g. MAPPED_BUFFER) still enforce global
    * ordering across disjoint batches recorded before and after the barrier,
    * including an active pre-barrier batch that receives post-barrier work. */
   coalesced_calls = 0;
   ctx->framebuffer.width = 64;
   ctx->batch = NULL;
   pre0 = agx_get_batch(ctx);
   pre0->initialized = true;
   agx_batch_writes(pre0, &res[0], 0);
   ctx->framebuffer.width = 128;
   ctx->batch = NULL;
   pre1 = agx_get_batch(ctx);
   pre1->initialized = true;
   CHECK(pre1 != pre0);
   agx_batch_writes(pre1, &res[1], 0);
   agx_memory_barrier(pctx, PIPE_BARRIER_MAPPED_BUFFER);
   agx_batch_reads(pre1, &res[2]);
   agx_batch_queue_or_submit(ctx, pre0, &c, NULL);
   agx_batch_queue_or_submit(ctx, pre1, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->computes == 2);
   CHECK(log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_cdm_barriers[1] == 1);
   ctx->framebuffer = saved_fb;
   ctx->batch = NULL;
   agx_sync_all(ctx, "post-barrier work update");

   /* A foreign writer and a new timeline publication each start their
    * own group without attaching an acquire to an earlier render. */
   coalesced_calls = 0;
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   bos[2].writer = agx_bo_writer(ctx->queue_id + 1, ctx->dummy_syncobj);
   b = agx_get_batch(ctx);
   agx_batch_add_bo(b, &bos[2]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && !log[0].in_sync_count);
   CHECK(log[1].in_binary_sync_count == 1);
   bos[2].writer = 0;
   agx_sync_all(ctx, "foreign writer");

   coalesced_calls = 0;
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   struct agx_screen *ascreen = agx_screen(screen);
   hold_submitted = true;
   uint64_t point = p_atomic_inc_return(&ascreen->flush_cur_seqid);
   p_atomic_set(&ascreen->flush_wait_seqid, point);
   p_atomic_inc(&ascreen->flush_pub_gen);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 2 && !log[0].in_sync_count);
   CHECK(log[1].in_timeline_value == point);
   CHECK(!b->barrier_untracked);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 3 && log[2].in_timeline_value == point);
   hold_submitted = false;
   agx_sync_all(ctx, "foreign publication");
   CHECK(ctx->flush_retired_seqid == point);
   p_atomic_set(&ascreen->flush_wait_seqid, 0);

   coalesced_calls = 0;
   b = agx_get_compute_batch(ctx);
   b->storage_dispatches = 1;
   b->storage_min_threads = AGX_SIBLING_COMPUTE_MIN_THREADS - 1;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(agx_batch_is_queued(b) && !ctx->sib.anchored);
   expected_anchor = ctx->sib.anchor;
   b = agx_get_compute_batch(ctx);
   b->storage_dispatches = 1;
   b->storage_min_threads = AGX_SIBLING_COMPUTE_MIN_THREADS;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(coalesced_calls == 2 && ctx->sib.anchored);
   CHECK(log[0].compute_vdm_barriers[0] == none && !log[0].anchor);
   CHECK(log[1].anchor == ctx->sib.anchor_point && log[1].anchor == 2);
   CHECK(log[1].compute_vdm_barriers[0] == 0 &&
         log[1].compute_cdm_barriers[0] == 0);
   expected_anchor = 0;
   agx_sync_all(ctx, "anchor activation");
   pctx->destroy(pctx);
   dev->params.features = saved;
}

static void
run_coalesced_tests(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const bool agx3 =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev);
   const uint16_t none = agx3 ? DRM_ASAHI_BARRIER_NONE : 0;
   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;

   /* 1. Multi-batch render + compute coalescing + SET_FRAGMENT_ATTACHMENTS clear */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      /* Earlier scenarios leave a cross-context flush wait on the shared
       * screen, which correctly disables barrier elision. Start clean. */
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *tex = screen->resource_create(screen, &templ);
      CHECK(tex);

      struct pipe_framebuffer_state fb_att = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex, .format = templ.format},
      };
      struct pipe_framebuffer_state fb_none = {.width = 16, .height = 16};

      coalesced_calls = 0;
      coalesced_fail = false;
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      /* Batch 0: render with attachment */
      pctx->set_framebuffer_state(pctx, &fb_att);
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b0));

      /* Batch 1: attachmentless render (must clear fragment attachments) */
      pctx->set_framebuffer_state(pctx, &fb_none);
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b1));

      /* Batch 2: compute-only batch */
      struct agx_batch *b2 = agx_get_compute_batch(ctx);
      agx_batch_queue_or_submit(ctx, b2, &c, NULL);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b2));

      /* Batch 3: mixed compute + render batch */
      pctx->set_framebuffer_state(pctx, &fb_att);
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, &c, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b3));

      /* Hold retirement so the exported fence snapshots the last group. */
      struct pipe_fence_handle *group_fence = NULL;
      hold_submitted = true;
      pctx->flush(pctx, &group_fence, 0);
      CHECK(group_fence && b3->exported_fence == group_fence);
      CHECK(group_fence->syncobj && !p_atomic_read(&group_fence->signaled));
      CHECK(coalesced_calls == 1);
      CHECK(coalesced_log[0].renders == 3 && coalesced_log[0].computes == 2);
      CHECK(coalesced_log[0].out_sync_count == 4 + 2);
      CHECK(coalesced_log[0].att_sets == 2 && coalesced_log[0].att_clears == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[0] == none &&
            coalesced_log[0].render_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1) &&
            coalesced_log[0].render_cdm_barriers[1] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[0] == (agx3 ? none : 2) &&
            coalesced_log[0].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[1] == (agx3 ? none : 2) &&
            coalesced_log[0].compute_cdm_barriers[1] == (agx3 ? none : 1));
      CHECK(coalesced_log[0].render_vdm_barriers[2] == DRM_ASAHI_BARRIER_NONE &&
            coalesced_log[0].render_cdm_barriers[2] == 2);

      hold_submitted = false;
      agx_sync_all(ctx, "coalesced test 1");
      CHECK(p_atomic_read(&group_fence->signaled));
      screen->fence_reference(screen, &group_fence, NULL);
      pipe_resource_reference(&tex, NULL);
      pctx->destroy(pctx);
   }

   /* 2. Command-limit overflow splits cleanly across submissions. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      dev->params.max_commands_per_submission = 3;
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      for (unsigned i = 0; i < 5; ++i) {
         struct agx_batch *b = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
      }
      /* 4th batch overflowed limit=3 and flushed first 3. */
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 3);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 2);
      dev->params.max_commands_per_submission = 64;
      agx_sync_all(ctx, "coalesced overflow");
      pctx->destroy(pctx);
   }

   /* 3. fence_server_sync drains prior queued batches before attaching in_sync. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0);

      struct pipe_fence_handle *f = agx_fence_create(ctx);
      /* agx_fence_create drained b0 already. */
      CHECK(f && coalesced_calls == 1 && coalesced_log[0].renders == 1);

      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 1);
      int acquire[2];
      CHECK(pipe(acquire) == 0);
      exported_acquire_fd = acquire[0];
      pctx->fence_server_sync(pctx, f, 0);
      exported_acquire_fd = -1;
      /* fence_server_sync must have drained b1 before recording in_sync_fd,
       * while a subsequent batch b2 receives the explicit acquire fence.
       * Retiring b0 may drop a stale cross-context timeline wait on b1, so
       * verify the binary acquire sync count directly as well. */
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 1);
      CHECK(coalesced_log[0].in_binary_sync_count == 0);
      CHECK(coalesced_log[1].in_binary_sync_count == 0);
      CHECK(coalesced_log[1].in_sync_count <= coalesced_log[0].in_sync_count);

      struct agx_batch *b2 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b2, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 3 && coalesced_log[2].renders == 1);
      CHECK(coalesced_log[2].in_binary_sync_count == 1);
      CHECK(coalesced_log[2].in_sync_count ==
            coalesced_log[1].in_sync_count + 1);
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, NULL, &r);
      CHECK(coalesced_calls == 4 && coalesced_log[3].in_binary_sync_count == 1);
      CHECK(write(acquire[1], "x", 1) == 1);
      close(acquire[0]);
      close(acquire[1]);
      screen->fence_reference(screen, &f, NULL);
      agx_sync_all(ctx, "coalesced fence");
      pctx->destroy(pctx);
   }

   /* 4. Failed coalesced submission retires all queued batches cleanly. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = true;
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1);
      CHECK(ctx->any_faults);
      CHECK(!agx_batch_is_queued(b0) && !agx_batch_is_queued(b1));
      CHECK(!agx_batch_is_submitted(b0) && !agx_batch_is_submitted(b1));
      coalesced_fail = false;
      pctx->destroy(pctx);
   }

   /* 5. DRM_ASAHI_RENDER_FRAGMENT_BARRIERS and DRM_ASAHI_RENDER_FEW_PRIMITIVES */
   {
      const uint64_t saved_features = dev->params.features;
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *tex = screen->resource_create(screen, &templ);
      CHECK(tex);
      struct agx_resource *rsrc = agx_resource(tex);

      struct pipe_framebuffer_state fb = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex, .format = templ.format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      dev->params.features = saved_features |
                             DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                             DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      coalesced_fail = false;

      /* Render 0 writes tex; disjoint on AGX3 -> flag clear on AGX3, set otherwise. */
      struct agx_batch *b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, rsrc, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);

      /* Render 1 consumes render 0's output only in fragment. */
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_reads(b1, rsrc);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);

      /* Render 2 reads render-written tex in VS -> flag suppressed. */
      struct agx_batch *b2 = agx_get_batch(ctx);
      agx_batch_reads(b2, rsrc);
      agx_batch_note_vtx_read(b2, rsrc);
      CHECK(b2->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b2, NULL, &r);

      /* Render 3 is mixed compute+render (vdm_barrier == NONE) -> flag clear. */
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, &c, &r);

      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 4);
      CHECK(!!(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_flags[1] &
            DRM_ASAHI_RENDER_FRAGMENT_BARRIERS);
      CHECK(!(coalesced_log[0].render_flags[2] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      CHECK(!(coalesced_log[0].render_flags[3] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      /* Once the prior render retires, reading tex in VS no longer forces a
       * stale render barrier. */
      agx_sync_all(ctx, "retire render writer");
      coalesced_calls = 0;
      struct agx_batch *b_after = agx_get_batch(ctx);
      agx_batch_note_vtx_read(b_after, rsrc);
      CHECK(!b_after->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_after, NULL, &r);
      struct agx_batch *b_after2 = agx_get_batch(ctx);
      agx_batch_note_vtx_read(b_after2, rsrc);
      CHECK(!b_after2->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_after2, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));

      /* Dependent render pass (fragment-only read of prior render's output):
       * M5 keeps TA(B) ordered after 3D(A), while other chips defer the wait
       * to the fragment stage for TA/3D overlap. */
      agx_sync_all(ctx, "retire before dependent pass check");
      coalesced_calls = 0;
      struct agx_batch *b_prod = agx_get_batch(ctx);
      b_prod->initialized = true;
      agx_batch_writes(b_prod, rsrc, 0);
      agx_batch_queue_or_submit(ctx, b_prod, NULL, &r);
      struct agx_batch *b_cons = agx_get_batch(ctx);
      agx_batch_reads(b_cons, rsrc);
      CHECK(!b_cons->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_cons, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) ==
            !agx_chip_g17_m5(dev->chip));

      /* Stale inter-context wait_seqid (ctx->flush_other_seqid) is waited on
       * once, retired on clean batch completion, and elided thereafter so it
       * does not permanently suppress DRM_ASAHI_RENDER_FRAGMENT_BARRIERS. */
      agx_sync_all(ctx, "retire before flush_other_seqid check");
      struct agx_screen *ascreen = agx_screen(screen);
      const uint64_t other_seq = p_atomic_inc_return(&ascreen->flush_cur_seqid);
      const uint64_t my_seq = p_atomic_inc_return(&ascreen->flush_cur_seqid);
      const uint64_t other_gen = p_atomic_inc_return(&ascreen->flush_pub_gen);
      const uint64_t my_gen = p_atomic_inc_return(&ascreen->flush_pub_gen);
      p_atomic_set(&ascreen->flush_wait_seqid, my_seq);
      ctx->flush_my_seqid = my_seq;
      ctx->flush_my_gen = my_gen;
      ctx->flush_other_seqid = other_seq;
      ctx->flush_other_gen = other_gen;
      ctx->flush_retired_seqid = 0;
      ctx->flush_retired_gen = 0;

      coalesced_calls = 0;
      struct agx_batch *b_w0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b_w0, NULL, &r);
      struct agx_batch *b_w1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b_w1, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(coalesced_log[0].in_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_value == other_seq);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      CHECK(!(coalesced_log[0].render_flags[1] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      agx_sync_all(ctx, "retire waited flush seqid");
      CHECK(ctx->flush_retired_seqid == other_seq);
      CHECK(ctx->flush_retired_gen == other_gen);

      /* Across this context's own normal flushes with no new foreign
       * publication, the retired wait remains elided on every frame. */
      for (unsigned frame = 0; frame < 2; ++frame) {
         coalesced_calls = 0;
         struct agx_batch *b_w2 = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b_w2, NULL, &r);
         struct agx_batch *b_w3 = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b_w3, NULL, &r);
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
         CHECK(coalesced_log[0].in_sync_count == 0);
         CHECK(!!(coalesced_log[0].render_flags[1] &
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
         CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));
      }

      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_my_gen = 0;
      ctx->flush_other_seqid = 0;
      ctx->flush_other_gen = 0;
      ctx->flush_retired_seqid = 0;
      ctx->flush_retired_gen = 0;

      /* A kernel that accepts the flag but may drop the wait
       * (no ORDERED_FRAGMENT_BARRIERS) never gets it. */
      dev->params.features =
         (saved_features | DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS) &
         ~DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      struct agx_batch *b4 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b4, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      /* FEW_PRIMITIVES via real agx_cmdbuf() path on native/M5 chips. */
      if (agx_chip_agx3bc_path(dev->chip)) {
         union pipe_color_union color = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
         dev->params.features =
            saved_features | DRM_ASAHI_FEATURE_FEW_PRIMITIVES;

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 2;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_FEW_PRIMITIVES);

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 5;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 1;
         ctx->batch->prims_unknown = true;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));

         dev->params.features =
            saved_features & ~DRM_ASAHI_FEATURE_FEW_PRIMITIVES;
         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 1;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));
      }

      dev->params.features = saved_features;
      agx_sync_all(ctx, "coalesced flags");
      pipe_resource_reference(&tex, NULL);
      pctx->destroy(pctx);
   }
   /* 6. Coalesced submissions preserve inter-submission barrier elision and
    * untracked state on native AGX3 queues. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      struct agx_va va = {.addr = 0x10000};
      struct agx_bo bos[2] = {0};
      struct agx_resource res[2] = {0};
      for (unsigned i = 0; i < 2; i++) {
         bos[i].handle = 20 + i;
         bos[i].refcnt = 1;
         bos[i].va = &va;
         res[i].base.b.screen = screen;
         res[i].base.b.target = PIPE_BUFFER;
         res[i].bo = &bos[i];
      }

      hold_submitted = true;
      coalesced_calls = 0;
      coalesced_fail = false;

      /* Submit R1 writing res[0]. */
      struct agx_batch *b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res[0], 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[0] == none &&
            coalesced_log[0].render_cdm_barriers[0] == none);

      /* Coalesced disjoint C1 writing res[1] while R1 is in flight: elided. */
      struct agx_batch *b1 = agx_get_compute_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res[1], 0);
      agx_batch_queue_or_submit(ctx, b1, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 2 && coalesced_log[1].computes == 1);
      CHECK(coalesced_log[1].compute_vdm_barriers[0] == none &&
            coalesced_log[1].compute_cdm_barriers[0] == none);

      /* Coalesced C2 reading res[0] (RAW vs R1): waits on VDM only. */
      struct agx_batch *b2 = agx_get_compute_batch(ctx);
      b2->initialized = true;
      agx_batch_reads(b2, &res[0]);
      agx_batch_queue_or_submit(ctx, b2, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 3 && coalesced_log[2].computes == 1);
      CHECK(coalesced_log[2].compute_vdm_barriers[0] == 0 &&
            coalesced_log[2].compute_cdm_barriers[0] == none);

      /* Coalesced untracked batch keeps barrier_untracked so later submits
       * stay serialized until it retires. */
      struct agx_batch *b3 = agx_get_compute_batch(ctx);
      b3->initialized = true;
      b3->query_access = true;
      agx_batch_queue_or_submit(ctx, b3, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 4 && coalesced_log[3].computes == 1);
      CHECK(coalesced_log[3].compute_vdm_barriers[0] == 0 &&
            coalesced_log[3].compute_cdm_barriers[0] == 0);

      struct agx_batch *b4 = agx_get_compute_batch(ctx);
      b4->initialized = true;
      agx_batch_queue_or_submit(ctx, b4, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 5 && coalesced_log[4].computes == 1);
      CHECK(coalesced_log[4].compute_vdm_barriers[0] == none &&
            coalesced_log[4].compute_cdm_barriers[0] == 0);

      hold_submitted = false;
      agx_sync_all(ctx, "coalesced barrier elision");
      for (unsigned i = 0; i < 2; i++)
         CHECK(bos[i].refcnt == 1);
      pctx->destroy(pctx);
   }

   /* 7. 3-context out-of-order late publication race (A=1 late, B=2, C=3):
    * A reserves seqid 1 and pauses before submitting a read of private BO X;
    * B submits 2 and flushes; C submits 3 waiting on 2 (deferred flush) and
    * retires it; A then finishes submitting 1 and flushes normally while its
    * read is still running (screen flush_wait_seqid stays 2, but flush_pub_gen
    * advances). C writing X must keep the timeline wait on 2. Also verify
    * single-context multi-frame draws keep zero inter-context waits. */
   {
      const uint64_t saved_features = dev->params.features;
      dev->params.features |= DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                              DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      struct agx_screen *ascreen = agx_screen(screen);
      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);

      struct pipe_context *pctx_a = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx_b = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx_c = screen->context_create(screen, NULL, 0);
      CHECK(pctx_a && pctx_b && pctx_c);
      struct agx_context *ctx_a = agx_context(pctx_a);
      struct agx_context *ctx_b = agx_context(pctx_b);
      struct agx_context *ctx_c = agx_context(pctx_c);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx_a->set_framebuffer_state(pctx_a, &fb);
      pctx_b->set_framebuffer_state(pctx_b, &fb);
      pctx_c->set_framebuffer_state(pctx_c, &fb);

      struct pipe_resource templ = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SHADER_BUFFER,
      };
      struct pipe_resource *buf_x = screen->resource_create(screen, &templ);
      CHECK(buf_x);
      struct agx_resource *rsrc_x = agx_resource(buf_x);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      hold_submitted = false;
      late_pub_hook = (struct late_pub_hook_state){
         .armed = true,
         .ran = false,
         .ctx_a = ctx_a,
         .screen = screen,
         .pctx_b = pctx_b,
         .pctx_c = pctx_c,
      };

      /* A starts submitting a read of private BO X, pauses after reserving
       * seqid A while B flushes seqid B and C retires B, then A submits
       * and flushes late while its read is still in flight. */
      struct agx_batch *b_a = agx_get_batch(ctx_a);
      b_a->initialized = true;
      agx_batch_reads(b_a, rsrc_x);
      agx_batch_queue_or_submit(ctx_a, b_a, NULL, &r);
      pctx_a->flush(pctx_a, NULL, 0);

      CHECK(late_pub_hook.ran);
      CHECK(ctx_a->flush_last_seqid > 0 &&
            ctx_a->flush_last_seqid < late_pub_hook.seq_b);
      CHECK(p_atomic_read(&ascreen->flush_wait_seqid) == late_pub_hook.seq_b);
      CHECK(p_atomic_read(&ascreen->flush_pub_gen) == late_pub_hook.gen_b + 1);

      /* C now writes private BO X: both coalesced and direct submit paths
       * must keep the timeline wait on seq_b despite flush_retired_seqid ==
       * seq_b, because flush_pub_gen advanced when A published late. */
      coalesced_calls = 0;
      struct agx_batch *b_c_write = agx_get_batch(ctx_c);
      b_c_write->initialized = true;
      agx_batch_writes(b_c_write, rsrc_x, 0);
      agx_batch_queue_or_submit(ctx_c, b_c_write, NULL, &r);
      pctx_c->flush(pctx_c, NULL, PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].in_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_value == late_pub_hook.seq_b);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      struct agx_batch *b_c_direct = agx_get_batch(ctx_c);
      b_c_direct->initialized = true;
      agx_batch_writes(b_c_direct, rsrc_x, 0);
      agx_batch_submit(ctx_c, b_c_direct, NULL, &r);
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 1);
      CHECK(coalesced_log[1].in_sync_count == 1);
      CHECK(coalesced_log[1].in_timeline_sync_count == 1);
      CHECK(coalesced_log[1].in_timeline_value == late_pub_hook.seq_b);

      /* Once A's read and C's post-late-publish wait retire, C records the
       * new generation and elides the wait again. */
      hold_submitted = false;
      agx_sync_all(ctx_a, "retire late a");
      agx_sync_all(ctx_b, "retire b");
      agx_sync_all(ctx_c, "retire post-late c");
      CHECK(ctx_c->flush_retired_seqid == late_pub_hook.seq_b);
      CHECK(ctx_c->flush_retired_gen == late_pub_hook.gen_b + 1);

      coalesced_calls = 0;
      struct agx_batch *b_c_ok0 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c_ok0, NULL, &r);
      struct agx_batch *b_c_ok1 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c_ok1, NULL, &r);
      pctx_c->flush(pctx_c, NULL, PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(coalesced_log[0].in_sync_count == 0);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));

      agx_sync_all(ctx_c, "retire c final");
      pipe_resource_reference(&buf_x, NULL);
      pctx_a->destroy(pctx_a);
      pctx_b->destroy(pctx_b);
      pctx_c->destroy(pctx_c);

      /* Single-context multi-frame draws with normal SwapBuffers flushes
       * keep zero inter-context waits and full TA/3D overlap every frame. */
      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      struct pipe_context *pctx_s = screen->context_create(screen, NULL, 0);
      CHECK(pctx_s);
      struct agx_context *ctx_s = agx_context(pctx_s);
      pctx_s->set_framebuffer_state(pctx_s, &fb);
      for (unsigned frame = 0; frame < 3; ++frame) {
         coalesced_calls = 0;
         struct agx_batch *bs0 = agx_get_batch(ctx_s);
         agx_batch_queue_or_submit(ctx_s, bs0, NULL, &r);
         struct agx_batch *bs1 = agx_get_batch(ctx_s);
         agx_batch_queue_or_submit(ctx_s, bs1, NULL, &r);
         pctx_s->flush(pctx_s, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
         CHECK(coalesced_log[0].in_sync_count == 0);
         CHECK(!!(coalesced_log[0].render_flags[1] &
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
         CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));
      }
      agx_sync_all(ctx_s, "retire single-ctx frames");
      pctx_s->destroy(pctx_s);

      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      dev->params.features = saved_features;
   }
}

static void
submit_barrier_case(struct agx_context *ctx, struct agx_batch *batch,
                    bool is_compute, uint16_t exp_vdm, uint16_t exp_cdm)
{
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   calls = computes = renders = first_output = 0;
   expected_inputs = 0;
   fail_submit = false;
   check_custom_barriers = true;
   expected_vdm_barrier = exp_vdm;
   expected_cdm_barrier = exp_cdm;
   agx_batch_submit(ctx, batch, is_compute ? &c : NULL, is_compute ? NULL : &r);
   CHECK(calls == 1);
   CHECK(computes == is_compute && renders == !is_compute);
   check_custom_barriers = false;
}

static void
test_disjoint_cdm_barriers(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = inspect_submit;
   const bool agx3 =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev);
   const uint16_t none = agx3 ? DRM_ASAHI_BARRIER_NONE : 0;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
   ctx->flush_my_seqid = 0;
   ctx->flush_other_seqid = 0;
   dev->params.max_commands_per_submission = 64;

   /* Keep prior submissions in flight so inter-batch overlap is exercised. */
   hold_submitted = true;

   struct agx_va va = {.addr = 0x8000};
   struct agx_bo bos[3] = {0};
   struct agx_resource res[3] = {0};
   for (unsigned i = 0; i < 3; i++) {
      bos[i].handle = 10 + i;
      bos[i].refcnt = 1;
      bos[i].va = &va;
      res[i].base.b.screen = screen;
      res[i].base.b.target = PIPE_BUFFER;
      res[i].bo = &bos[i];
   }

   /* R1 writes res[0] with no prior in-flight batches: no barriers needed. */
   struct agx_batch *b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   submit_barrier_case(ctx, b, false, none, none);

   /* C1 writes disjoint res[1] while R1 is in flight: 2-pipe CDM overlap. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   submit_barrier_case(ctx, b, true, none, none);

   /* C2 reads res[0] (RAW against R1): waits on VDM only. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_reads(b, &res[0]);
   submit_barrier_case(ctx, b, true, 0, none);

   /* C3 writes res[1] (WAW against C1): waits on CDM only. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   submit_barrier_case(ctx, b, true, none, 0);

   /* C4 writes res[0] (WAW against R1 + WAR against C2): waits on both. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   submit_barrier_case(ctx, b, true, 0, 0);

   /* R2 writes disjoint res[2] while R1 and C1..C4 are in flight: no barrier. */
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   submit_barrier_case(ctx, b, false, none, none);

   /* Explicit memory barrier forces serialization until prior batches retire. */
   agx_memory_barrier(pctx, PIPE_BARRIER_ALL);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, true, 0, 0);

   /* Once pre-barrier batches retire, disjoint CDM elision resumes. */
   hold_submitted = false;
   agx_sync_all(ctx, "retire barrier test batches");
   hold_submitted = true;

   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, true, none, none);

   /* A texture barrier serializes against the in-flight compute: CDM only. */
   pctx->texture_barrier(pctx, PIPE_TEXTURE_BARRIER_SAMPLER);
   b = agx_get_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, false, none, 0);

   hold_submitted = false;
   agx_sync_all(ctx, "retire texture barrier batches");
   hold_submitted = true;

   /* A directly submitted batch with an untracked side effect takes full
    * barriers itself and keeps later disjoint batches waiting on it. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   b->query_access = true;
   submit_barrier_case(ctx, b, true, 0, 0);
   CHECK(b->barrier_untracked && b->submitted_has_cdm && !b->submitted_has_vdm);

   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   submit_barrier_case(ctx, b, false, none, 0);
   CHECK(!b->barrier_untracked && b->submitted_has_vdm && !b->submitted_has_cdm);

   hold_submitted = false;
   agx_sync_all(ctx, "cleanup barrier test batches");
   for (unsigned i = 0; i < 3; i++)
      CHECK(bos[i].refcnt == 1);
   pctx->destroy(pctx);
}

static void
run_fragment_barrier_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = inspect_submit;
   const uint64_t saved_features = dev->params.features;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   struct agx_screen *ascreen = agx_screen(screen);
   p_atomic_set(&ascreen->flush_wait_seqid, 0);
   dev->params.max_commands_per_submission = 64;

   for (unsigned mode = 0; mode < 5; mode++) {
      dev->params.features = mode == 3
         ? (saved_features & ~DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS)
         : (saved_features | DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS);

      if (mode == 4)
         dev->params.features |= DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      else
         dev->params.features &= ~DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;

      struct agx_va va = {.addr = 0x4000};
      struct agx_bo clean_bo = {.handle = 11, .refcnt = 1, .va = &va};
      struct agx_resource clean_rsrc = {.bo = &clean_bo};
      struct drm_asahi_cmd_render producer = {0};
      dev->ops.submit = inspect_coalesced_submit;
      coalesced_calls = 0;
      hold_submitted = true;
      struct agx_batch *writer = agx_get_batch(ctx);
      writer->initialized = true;
      agx_batch_writes(writer, &clean_rsrc, 0);
      agx_batch_queue_or_submit(ctx, writer, NULL, &producer);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1);
      dev->ops.submit = inspect_submit;
      struct agx_batch *batch = agx_get_batch(ctx);
      agx_batch_reads(batch, &clean_rsrc);
      CHECK(!batch->vtx_needs_render_barrier);

      if (mode == 1) {
         struct agx_bo shared_bo = {
            .handle = 12,
            .refcnt = 1,
            .va = &va,
            .flags = AGX_BO_SHARED,
         };
         struct agx_resource shared_rsrc = {.bo = &shared_bo};
         agx_batch_note_vtx_read(batch, &shared_rsrc);
         CHECK(batch->vtx_needs_render_barrier);
      }

      const bool compute = (mode == 2);
      calls = computes = renders = first_output = 0;
      expected_inputs = 0;
      fail_submit = false;
      expect_fragment_barriers = mode == 4;
      check_custom_barriers = true;
      expected_vdm_barrier = 0;
      expected_cdm_barrier =
         (agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev))
            ? DRM_ASAHI_BARRIER_NONE
            : 0;

      struct drm_asahi_cmd_compute c = {0};
      struct drm_asahi_cmd_render r = {0};
      agx_batch_submit(ctx, batch, compute ? &c : NULL, &r);
      CHECK(calls == 1 && computes == compute && renders == 1);
      check_custom_barriers = false;
      hold_submitted = false;
      agx_sync_all(ctx, "fragment barrier test retirement");
   }

   dev->params.features = saved_features;
   pctx->destroy(pctx);
}

/* Sibling kernel queues: what one compute or render batch submission named. */
static struct {
   unsigned calls;
   uint32_t queue_id;
   uint64_t anchor_wait;
   uint64_t anchor_signal;
   int fail_errno;
} sib;

static int
sibling_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   struct agx_context *ctx = current_ctx;

   sib.calls++;
   sib.queue_id = submit->queue_id;
   sib.anchor_wait = 0;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].handle == ctx->sib.anchor) {
         CHECK(syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
         sib.anchor_wait = syncs[i].timeline_value;
      }
   }

   /* The anchor appears exactly when the context has started it. */
   CHECK(submit->out_sync_count == (ctx->sib.anchored ? 4 : 3));
   if (ctx->sib.anchored) {
      const struct drm_asahi_sync *anchor =
         &syncs[submit->in_sync_count + submit->out_sync_count - 1];
      CHECK(anchor->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE);
      CHECK(anchor->handle == ctx->sib.anchor);
      CHECK(anchor->timeline_value == ctx->sib.anchor_point + 1);
      CHECK(anchor->timeline_value > sib.anchor_signal);
      if (!sib.fail_errno)
         sib.anchor_signal = anchor->timeline_value;
   }

   /* Compute commands of a sibling submission wait only on that queue. */
   const struct drm_asahi_cmd_header *h = (void *)(uintptr_t)submit->cmdbuf;
   if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
      const uint16_t wait =
         !ctx->sib.anchored &&
               (agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev))
            ? DRM_ASAHI_BARRIER_NONE
            : 0;
      CHECK(h->vdm_barrier == wait && h->cdm_barrier == wait);
   }
   return sib.fail_errno ? -sib.fail_errno : 0;
}

static void
submit_storage_dispatch(struct agx_context *ctx, struct agx_batch *batch,
                        uint64_t threads, bool coherent)
{
   batch->storage_dispatches = 1;
   batch->storage_min_threads = threads;
   batch->coherent_writes = coherent;
   /* M5 drops compute batches without a recorded dispatch, even when the
    * kernel does not advertise render resources.
    */
   if (agx_chip_g17_m5(agx_device(ctx->base.screen)->chip)) {
      struct agx_cdm_dispatch dispatch = {.end = 4};
      util_dynarray_append(&batch->cdm_dispatch, dispatch);
   }
   if (ctx->batch == batch)
      ctx->batch = NULL;

   struct drm_asahi_cmd_compute c = {0};
   CHECK(ctx->sib.anchor);
   agx_batch_queue_or_submit(ctx, batch, &c, NULL);
   if (threads < AGX_SIBLING_COMPUTE_MIN_THREADS && !ctx->sib.anchored)
      agx_submit_pending(ctx);
   CHECK(!agx_batch_is_queued(batch));
}

/* Submit one compute-only batch that dispatched `threads` threads through
 * shader storage, touching `bo`. */
static void
submit_storage_batch(struct agx_context *ctx, struct agx_bo *bo,
                     uint64_t threads, bool coherent)
{
   struct agx_batch *batch = agx_get_compute_batch(ctx);
   agx_batch_add_bo(batch, bo);
   submit_storage_dispatch(ctx, batch, threads, coherent);
}

static void
run_sibling_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);

   /* Only kernels that can keep completion ordered get siblings. */
   CHECK((ctx->sib.count > 1) == agx_sibling_compute_supported(dev));
   if (ctx->sib.count == 1) {
      CHECK(ctx->sib.id[0] == ctx->queue_id);
      pctx->destroy(pctx);
      return;
   }

   int (*saved)(struct agx_device *, struct drm_asahi_submit *,
                struct agx_submit_virt *) = dev->ops.submit;
   dev->ops.submit = sibling_submit;
   memset(&sib, 0, sizeof(sib));

   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[8] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); i++)
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};

   /* Small dispatches stay on the context's queue however deep, and do not
    * start the anchor. */
   for (unsigned i = 0; i < 4; ++i) {
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS - 1,
                           false);
      CHECK(sib.queue_id == ctx->queue_id && !sib.anchor_wait);
   }
   CHECK(!ctx->sib.anchored);
   agx_sync_all(ctx, "sibling test");

   /* Independent storage-only batches go round-robin once at least two
    * earlier submissions are in flight. */
   bool sibling_used = false;
   for (unsigned i = 0; i < 6; ++i) {
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS,
                           false);
      CHECK(ctx->sib.anchored);
      CHECK(!sib.anchor_wait);
      /* The first candidate starts the anchor on the context's queue. */
      if (i == 0)
         CHECK(sib.queue_id == ctx->queue_id);
      sibling_used |= sib.queue_id != ctx->queue_id;
      if (sib.queue_id != ctx->queue_id)
         CHECK(ctx->sib.pending_point == sib.anchor_signal);
   }
   CHECK(sibling_used);
   CHECK(ctx->sib.pending_point);
   const uint64_t pending = ctx->sib.pending_point;

   /* A batch with a coherent write waits for the sibling work, on the
    * context's own queue, and settles it for the work after. */
   submit_storage_batch(ctx, &bos[6], AGX_SIBLING_COMPUTE_MIN_THREADS, true);
   CHECK(sib.queue_id == ctx->queue_id && sib.anchor_wait == pending);
   CHECK(!ctx->sib.pending_point);

   /* A memory barrier starts a new epoch: batches recorded before it are no
    * longer exempt from the BO overlap check. The shim retires every
    * submission at once, so nothing is left in flight to overlap here and the
    * next storage-only batch stays independent. */
   const uint64_t epoch = ctx->memory_barrier_epoch;
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   CHECK(ctx->memory_barrier_epoch == epoch + 1);
   submit_storage_batch(ctx, &bos[7], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!sib.anchor_wait);

   /* A recoverable refusal after the anchor has started leaves an error fence
    * on the old anchor; retirement waits for earlier sibling points and
    * replaces the anchor so later submissions stay clean. Give the old anchor
    * a sentinel handle distinct from drm-shim's constant handle 1 so the test
    * observes the replacement. */
   for (unsigned i = 0; i < 6; ++i)
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored && ctx->sib.pending_point);
   const uint32_t poisoned_anchor = 42;
   ctx->sib.anchor = poisoned_anchor;
   const uint64_t pending_before_refusal = ctx->sib.pending_point;
   sib.fail_errno = 524; /* ENOTSUPP */
   submit_storage_batch(ctx, &bos[6], AGX_SIBLING_COMPUTE_MIN_THREADS, true);
   CHECK(sib.anchor_wait == pending_before_refusal);
   CHECK(!ctx->any_faults && !ctx->submit_quarantined);
   CHECK(ctx->sib.anchor && ctx->sib.anchor != poisoned_anchor);
   CHECK(!ctx->sib.anchored);
   CHECK(ctx->sib.anchor_point == 1 && ctx->sib.anchor_signalled == 1);
   CHECK(!ctx->sib.pending_point);

   /* Subsequent valid work starts fresh on the new anchor without waiting on
    * the discarded handle. */
   sib.fail_errno = 0;
   sib.anchor_signal = 0;
   submit_storage_batch(ctx, &bos[7], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored && !sib.anchor_wait);
   CHECK(ctx->sib.anchor_point == 2 && sib.anchor_signal == 2);
   CHECK(!ctx->any_faults);

   agx_sync_all(ctx, "sibling test retirement");
   dev->ops.submit = saved;
   pctx->destroy(pctx);
}

/* A SUBMIT the kernel refuses with ENOMEM or ENOSPC, injected here. With
 * DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED the driver gives back its BO
 * cache and sends the same submission again; refused twice, it drops the batch
 * and the context stays usable: no reset, the next batch submits and a fence
 * still exports. Without the bit, or with another errno, the context is reset
 * as before. */
static struct {
   unsigned calls, refuse;
   int error;
   uint32_t sizes[2], hashes[2];
} refusal;
static unsigned refusal_resets;

static int
refusing_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                struct agx_submit_virt *virt)
{
   if (refusal.calls < ARRAY_SIZE(refusal.sizes)) {
      const uint8_t *data = (const void *)(uintptr_t)submit->cmdbuf;
      uint32_t hash = 2166136261u;
      for (uint32_t i = 0; i < submit->cmdbuf_size; ++i)
         hash = (hash ^ data[i]) * 16777619u;
      refusal.sizes[refusal.calls] = submit->cmdbuf_size;
      refusal.hashes[refusal.calls] = hash;
   }
   refusal.calls++;
   if (refusal.refuse) {
      refusal.refuse--;
      return -refusal.error;
   }
   return 0;
}

static void
count_reset(void *data, enum pipe_reset_status status)
{
   CHECK(status == PIPE_GUILTY_CONTEXT_RESET);
   refusal_resets++;
}

static void
refusal_case(struct pipe_screen *screen, bool feature, int error,
             unsigned refuse, unsigned expect_calls, bool expect_reset)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   pctx->set_device_reset_callback(
      pctx, &(struct pipe_device_reset_callback){.reset = count_reset});
   const uint64_t saved = dev->params.features;
   if (feature)
      dev->params.features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   else
      dev->params.features &= ~DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   memset(&refusal, 0, sizeof(refusal));
   refusal_resets = 0;
   refusal.refuse = refuse;
   refusal.error = error;

   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
   CHECK(refusal.calls == expect_calls);
   if (expect_calls == 2)
      CHECK(refusal.sizes[1] == refusal.sizes[0] &&
            refusal.hashes[1] == refusal.hashes[0]);
   CHECK(ctx->any_faults == expect_reset);
   CHECK(refusal_resets == expect_reset);

   if (!expect_reset) {
      agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
      CHECK(refusal.calls == expect_calls + 1 && !ctx->any_faults);
      struct pipe_fence_handle *fence = NULL;
      pctx->flush(pctx, &fence, 0);
      CHECK(fence);
      screen->fence_reference(screen, &fence, NULL);
   }

   agx_sync_all(ctx, "refusal test retirement");
   dev->params.features = saved;
   pctx->destroy(pctx);
}

static void
run_refusal_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   int (*saved)(struct agx_device *, struct drm_asahi_submit *,
                struct agx_submit_virt *) = dev->ops.submit;
   const uint32_t saved_max = dev->params.max_commands_per_submission;
   dev->params.max_commands_per_submission = 64;
   dev->ops.submit = refusing_submit;

   refusal_case(screen, true, ENOSPC, 1, 2, false);  /* retried, accepted */
   refusal_case(screen, true, ENOMEM, 2, 2, false);  /* retried, dropped */
   refusal_case(screen, false, ENOSPC, 1, 1, true);  /* no contract */
   refusal_case(screen, true, EIO, 1, 1, true);      /* not a refusal */

   dev->ops.submit = saved;
   dev->params.max_commands_per_submission = saved_max;
}

static struct {
   bool acquire, unordered;
   uint32_t queue_id;
   unsigned inputs;
   uint64_t anchor_wait;
   uint16_t vdm_barrier, cdm_barrier;
} overlap_submit;

static int
inspect_overlap_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                       struct agx_submit_virt *virt)
{
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   memset(&overlap_submit, 0, sizeof(overlap_submit));
   overlap_submit.queue_id = submit->queue_id;
   overlap_submit.inputs = submit->in_sync_count;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ &&
          syncs[i].handle == current_ctx->in_sync_obj)
         overlap_submit.acquire = true;
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ &&
          syncs[i].handle == current_ctx->sib.anchor)
         overlap_submit.anchor_wait = syncs[i].timeline_value;
   }

   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   for (size_t offset = 0; offset < submit->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(data + offset);
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         overlap_submit.vdm_barrier = h->vdm_barrier;
         overlap_submit.cdm_barrier = h->cdm_barrier;
         overlap_submit.unordered = h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
                                    h->cdm_barrier == DRM_ASAHI_BARRIER_NONE;
      }
      offset += sizeof(*h) + h->size;
   }
   return 0;
}

static void
run_server_wait_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_features = dev->params.features;
   const bool multi_channel = agx_m5_render_resources(dev);
   if (multi_channel)
      dev->params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   CHECK(multi_channel ? agx_kernel_compute_overlap_supported(dev)
                       : agx_sibling_compute_supported(dev));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   dev->ops.submit = inspect_overlap_submit;

   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[5] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};

   /* Start the anchor and get deep enough for the next eligible batch to
    * use a sibling queue on kernels without multi-channel compute. */
   for (unsigned i = 0; i < 3; ++i)
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored);

   /* An empty pipe models a native sync file whose fence has not signalled.
    * The shim stubs its import. The intervening render must not consume the
    * acquire for a subsequent compute batch with disjoint BOs. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   struct agx_batch *batch = agx_get_batch(ctx);
   ctx->batch = NULL;
   struct drm_asahi_cmd_render render = {0};
   agx_batch_submit(ctx, batch, NULL, &render);
   CHECK(overlap_submit.acquire);

   submit_storage_batch(ctx, &bos[3], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!overlap_submit.unordered && overlap_submit.queue_id == ctx->queue_id);
   CHECK(overlap_submit.acquire);

   /* Once the acquire signals, independent work can overlap again. */
   CHECK(write(acquire[1], "x", 1) == 1);
   close(acquire[1]);
   submit_storage_batch(ctx, &bos[4], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!overlap_submit.acquire && ctx->in_sync_fd == -1);
   CHECK(multi_channel ? overlap_submit.unordered
                       : overlap_submit.queue_id != ctx->queue_id);

   agx_sync_all(ctx, "server wait test retirement");
   pctx->destroy(pctx);
   dev->params.features = saved_features;
}

static void
run_memory_barrier_checks(struct pipe_screen *screen, bool prior_read)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_features = dev->params.features;
   const bool multi_channel = agx_m5_render_resources(dev);
   if (multi_channel)
      dev->params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   CHECK(multi_channel ? agx_kernel_compute_overlap_supported(dev)
                       : agx_sibling_compute_supported(dev));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   dev->ops.submit = inspect_overlap_submit;

   struct pipe_resource *before =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         4096);
   struct pipe_resource *after =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         4096);
   CHECK(before && after);
   CHECK(agx_resource(before)->bo != agx_resource(after)->bo);

   hold_retirement = true;
   if (!multi_channel) {
      /* Start the anchor and put work on a sibling before the barrier. */
      for (unsigned i = 0; i < 3; ++i)
         submit_storage_batch(ctx, agx_resource(before)->bo,
                              AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   }

   struct agx_batch *batch = agx_get_compute_batch(ctx);
   const unsigned pre_barrier_idx = agx_batch_idx(batch);
   if (prior_read) {
      agx_batch_reads(batch, agx_resource(before));
   } else {
      agx_batch_init_state(batch);
      agx_batch_writes_storage(batch, agx_resource(before), 0);
      batch->incoherent_writes = true;
   }
   submit_storage_dispatch(ctx, batch, AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored);
   const uint64_t pending = ctx->sib.pending_point;
   CHECK((pending != 0) == !multi_channel);

   /* Gallium's translation of glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT).
    * Even a write to an unrelated SSBO must wait for every prior access. */
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(BITSET_TEST(ctx->batches.submitted, pre_barrier_idx));
      batch = agx_get_compute_batch(ctx);
      agx_batch_init_state(batch);
      agx_batch_writes_storage(batch, agx_resource(after), 0);
      batch->incoherent_writes = true;
      submit_storage_dispatch(ctx, batch, AGX_SIBLING_COMPUTE_MIN_THREADS,
                              false);
      CHECK(overlap_submit.queue_id == ctx->queue_id);
      CHECK(overlap_submit.vdm_barrier == 0 && overlap_submit.cdm_barrier == 0);
      CHECK(overlap_submit.inputs == (!i && pending ? 1 : 0));
      CHECK(overlap_submit.anchor_wait == (i ? 0 : pending));
   }

   hold_retirement = false;
   agx_sync_all(ctx, "memory barrier test retirement");
   if (multi_channel) {
      /* Subsequent independent work can overlap once older work retires. */
      hold_retirement = true;
      submit_storage_batch(ctx, agx_resource(before)->bo,
                           AGX_SIBLING_COMPUTE_MIN_THREADS, false);
      submit_storage_batch(ctx, agx_resource(after)->bo,
                           AGX_SIBLING_COMPUTE_MIN_THREADS, false);
      CHECK(overlap_submit.unordered && !overlap_submit.inputs);
      hold_retirement = false;
      agx_sync_all(ctx, "overlap test retirement");
   }
   pipe_resource_reference(&before, NULL);
   pipe_resource_reference(&after, NULL);
   pctx->destroy(pctx);
   dev->params.features = saved_features;
}

static void
run_single_compute_acquire(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   /* Model a pending native acquire at the point where server sync leaves
    * it. The DRM shim accepts the import without requiring a real sync file. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   expected_acquire = ctx->in_sync_obj;
   CHECK(expected_acquire);
   expected_inputs = 1;

   struct agx_batch *batch = agx_get_compute_batch(ctx);
   struct agx_cdm_dispatch dispatch = {
      .end = sizeof(uint32_t),
      .trace_mode = AGX_CDM_MODE_DIRECT,
   };
   util_dynarray_append(&batch->cdm_dispatch, dispatch);
   ctx->batch = NULL;

   struct drm_asahi_cmd_compute c = {0};
   agx_batch_submit(ctx, batch, &c, NULL);
   CHECK(calls == 1 && computes == 1 && renders == 0);

   close(acquire[1]);
   agx_sync_all(ctx, "single compute acquire retirement");
   pctx->destroy(pctx);
}

static void
run_g18_compute_resources(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   CHECK(dev->chip == AGX_CHIP_G18G);
   const uint64_t saved_features = dev->params.features;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   for (unsigned with_feat = 0; with_feat < 2; ++with_feat) {
      if (with_feat)
         dev->params.features = saved_features |
                                DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
      else
         dev->params.features = saved_features &
                                ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
      CHECK(agx_g18_compute_resources(dev) == (with_feat != 0));

      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));

      /* Two dispatches exercise both the intermediate prepass submit and the
       * tail submit in agx_batch_submit(). */
      struct agx_batch *batch = agx_get_compute_batch(ctx);
      struct agx_cdm_dispatch first = {
         .start = 0,
         .end = 32,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 48,
            .scratch_bytes = 128,
            .spectpr_scratch_bytes = 128,
            .staging_16 = 6,
            .local_bytes = 512,
            .local_size = {32, 2, 1},
         },
      };
      struct agx_cdm_dispatch second = {
         .start = 32,
         .end = 64,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .resources = {
            .version = 0,
            .flags = 1,
            .registers_16 = 32,
         },
      };
      util_dynarray_append(&batch->cdm_dispatch, first);
      util_dynarray_append(&batch->cdm_dispatch, second);
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(calls == 2 && computes == 2 && renders == 0);
      CHECK(recorded_computes.count == 2);
      for (unsigned i = 0; i < 2; ++i) {
         if (with_feat) {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute_g18));
            CHECK(recorded_computes.flags[i] & DRM_ASAHI_COMPUTE_G18_RESOURCES);
         } else {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute));
            CHECK(!(recorded_computes.flags[i] &
                    DRM_ASAHI_COMPUTE_G18_RESOURCES));
         }
      }
      if (with_feat) {
         CHECK(recorded_computes.resources[0].version == 2);
         CHECK(recorded_computes.resources[0].registers_16 == 48);
         CHECK(recorded_computes.resources[0].scratch_bytes == 128);
         CHECK(recorded_computes.resources[0].local_bytes == 512);
         CHECK(recorded_computes.resources[1].version == 1);
         CHECK(recorded_computes.resources[1].registers_16 == 32);
      }
      agx_sync_all(ctx, "g18 compute resources retirement");

      /* Zero-private-scratch textured dispatches: legacy kernels without
       * DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES cannot establish the bit-18
       * texture-state contract and must refuse cleanly without emitting bit 18
       * or partial prepass submits; kernels advertising bit 52 submit the
       * 264-byte versioned payload carrying both flags. */
      const struct agx_cdm_dispatch zero_scratch_buf = {
         .start = 0,
         .end = 32,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .texture_state = false,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 32,
            .scratch_bytes = 0,
            .spectpr_scratch_bytes = 0,
            .local_bytes = 0,
            .local_size = {32, 1, 1},
         },
      };
      const struct agx_cdm_dispatch zero_scratch_tex = {
         .start = 32,
         .end = 64,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .texture_state = true,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 40,
            .scratch_bytes = 0,
            .spectpr_scratch_bytes = 0,
            .local_bytes = 0,
            .local_size = {32, 1, 1},
         },
      };

      if (with_feat) {
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;

         struct agx_batch *tex_batch = agx_get_compute_batch(ctx);
         struct agx_cdm_dispatch prepass_tex = zero_scratch_tex;
         prepass_tex.start = 0;
         prepass_tex.end = 32;
         util_dynarray_append(&tex_batch->cdm_dispatch, prepass_tex);
         util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
         ctx->batch = NULL;

         struct drm_asahi_cmd_compute tc = {0};
         agx_batch_submit(ctx, tex_batch, &tc, NULL);

         CHECK(!ctx->any_faults);
         CHECK(calls == 2 && computes == 2 && renders == 0);
         CHECK(recorded_computes.count == 2);
         for (unsigned i = 0; i < 2; ++i) {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute_g18));
            CHECK((recorded_computes.flags[i] &
                   (DRM_ASAHI_COMPUTE_G18_RESOURCES |
                    DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE)) ==
                  (DRM_ASAHI_COMPUTE_G18_RESOURCES |
                   DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE));
            CHECK(recorded_computes.resources[i].version == 2);
            CHECK(recorded_computes.resources[i].registers_16 == 40);
            CHECK(recorded_computes.resources[i].scratch_bytes == 0);
            CHECK(recorded_computes.resources[i].spectpr_scratch_bytes == 0);
         }
         agx_sync_all(ctx, "g18 textured compute retirement");
      } else {
         /* Exercise textured dispatch in prepass position, tail position after
          * a buffer-only prepass, and single-dispatch tail position. */
         for (unsigned pattern = 0; pattern < 3; ++pattern) {
            calls = computes = renders = expected_inputs = 0;
            expected_acquire = first_output = 0;
            memset(&recorded_computes, 0, sizeof(recorded_computes));
            ctx->any_faults = false;

            struct agx_batch *tex_batch = agx_get_compute_batch(ctx);
            if (pattern == 0) {
               struct agx_cdm_dispatch prepass_tex = zero_scratch_tex;
               prepass_tex.start = 0;
               prepass_tex.end = 32;
               util_dynarray_append(&tex_batch->cdm_dispatch, prepass_tex);
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_buf);
            } else if (pattern == 1) {
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_buf);
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
            } else {
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
            }
            ctx->batch = NULL;

            struct drm_asahi_cmd_compute tc = {0};
            agx_batch_submit(ctx, tex_batch, &tc, NULL);

            CHECK(ctx->any_faults);
            CHECK(calls == 0 && computes == 0 && renders == 0);
            CHECK(recorded_computes.count == 0);
            ctx->any_faults = false;
            agx_sync_all(ctx, "g18 legacy textured compute refusal");
         }
      }
   }

   dev->params.features = saved_features;

   /* Empty compute passes (cdm.bo allocated with 0 recorded dispatches):
    * - On G18G, a mixed batch drops compute, submits the render, and must set
    *   batch->compute_dropped so query_state[].has_cdm stays false and
    *   retirement does not consume unwritten compute timestamps.
    * - On G17G (base M5), a mixed batch must follow the shared M5 path
    *   (drop compute, set batch->compute_dropped, and submit the render)
    *   instead of rejecting the whole batch; a compute-only empty batch must
    *   retire cleanly without native_rejected. */
   {
      const enum agx_chip saved_chip = dev->chip;
      const enum agx_chip chips[2] = {AGX_CHIP_G18G, AGX_CHIP_G17G};

      for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
         dev->chip = chips[ci];
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;
         hold_submitted = true;

         struct agx_batch *mixed = agx_get_batch(ctx);
         const unsigned idx = agx_batch_idx(mixed);
         mixed->cdm = agx_encoder_allocate(mixed, dev);
         ctx->batch = NULL;

         struct drm_asahi_cmd_compute c = {0};
         struct drm_asahi_cmd_render r = {0};
         agx_batch_submit(ctx, mixed, &c, &r);

         CHECK(!mixed->native_rejected);
         CHECK(mixed->compute_dropped);
         CHECK(calls == 1 && computes == 0 && renders == 1);
         CHECK(!ctx->batches.query_state[idx].has_cdm);
         CHECK(ctx->batches.query_state[idx].has_vdm);

         hold_submitted = false;
         agx_sync_all(ctx, "empty compute mixed batch retirement");
      }

      /* G17G compute-only batch with 0 dispatches retires cleanly via
       * compute_dropped without native_rejected. */
      dev->chip = AGX_CHIP_G17G;
      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));
      ctx->any_faults = false;

      struct agx_batch *empty_cs = agx_get_compute_batch(ctx);
      ctx->batch = NULL;
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, empty_cs, &c, NULL);

      CHECK(!empty_cs->native_rejected);
      CHECK(empty_cs->compute_dropped);
      CHECK(calls == 0 && computes == 0 && renders == 0);

      /* Dropped render on HAL300 (all draws refused in a mixed batch):
       * compute still submits, batch->render_dropped is set so
       * query_state[].has_vdm stays false, and retirement folds only compute
       * timestamps instead of unwritten/stale render timestamps. */
      for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
         dev->chip = chips[ci];
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;
         hold_submitted = true;

         struct agx_batch *mixed = agx_get_batch(ctx);
         const unsigned idx = agx_batch_idx(mixed);
         mixed->vdm = agx_encoder_allocate(mixed, dev);
         mixed->cdm = agx_encoder_allocate(mixed, dev);
         struct agx_cdm_dispatch dispatch = {
            .start = 0,
            .end = 32,
            .trace_mode = AGX_CDM_MODE_DIRECT,
            .resources = {.version = 0, .flags = 1, .registers_16 = 32},
         };
         util_dynarray_append(&mixed->cdm_dispatch, dispatch);
         mixed->draws_refused = 1;
         mixed->draws = 0;

         uint64_t qvals[2] = {0, UINT64_MAX};
         struct agx_batch_timestamp qts = {.cpu = qvals};
         util_dynarray_append(&mixed->timestamps, qts);
         mixed->has_cdm_end_ts = true;
         struct agx_timestamps *ts_map =
            ctx->timestamps ? agx_bo_map(ctx->timestamps) : NULL;
         CHECK(ts_map);
         ts_map[idx].comp_start = 500;
         ts_map[idx].comp_end = 600;
         ts_map[idx].vtx_start = 1;
         ts_map[idx].frag_end = 999999;

         ctx->batch = NULL;
         struct drm_asahi_cmd_compute c = {0};
         struct drm_asahi_cmd_render r = {0};
         agx_batch_submit(ctx, mixed, &c, &r);

         CHECK(!mixed->native_rejected);
         CHECK(mixed->render_dropped);
         CHECK(!mixed->compute_dropped);
         CHECK(calls == 1 && computes == 1 && renders == 0);
         CHECK(ctx->batches.query_state[idx].has_cdm);
         CHECK(!ctx->batches.query_state[idx].has_vdm);

         hold_submitted = false;
         agx_sync_all(ctx, "dropped render mixed batch retirement");
         CHECK(qvals[1] == 500 && qvals[0] == 600);
      }

      /* Native-rejected batch must never fold unwritten/stale timestamps on
       * retirement. */
      dev->chip = AGX_CHIP_G17G;
      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));
      ctx->any_faults = false;

      struct agx_batch *rejected = agx_get_batch(ctx);
      const unsigned ridx = agx_batch_idx(rejected);
      rejected->vdm = agx_encoder_allocate(rejected, dev);
      rejected->cdm = agx_encoder_allocate(rejected, dev);
      rejected->native_rejected = true;

      uint64_t rqvals[2] = {0, UINT64_MAX};
      struct agx_batch_timestamp rqts = {.cpu = rqvals};
      util_dynarray_append(&rejected->timestamps, rqts);
      struct agx_timestamps *rts_map =
         ctx->timestamps ? agx_bo_map(ctx->timestamps) : NULL;
      CHECK(rts_map);
      rts_map[ridx].comp_start = 10;
      rts_map[ridx].comp_end = 20;
      rts_map[ridx].vtx_start = 1;
      rts_map[ridx].frag_end = 999999;

      ctx->batch = NULL;
      struct drm_asahi_cmd_compute rc = {0};
      struct drm_asahi_cmd_render rr = {0};
      agx_batch_submit(ctx, rejected, &rc, &rr);

      CHECK(calls == 0 && computes == 0 && renders == 0);
      CHECK(rqvals[0] == 0 && rqvals[1] == UINT64_MAX);

      dev->chip = saved_chip;
   }

   pctx->destroy(pctx);
}


static struct pipe_resource *
create_test_tex2d(struct pipe_screen *screen, enum pipe_format fmt, unsigned w,
                  unsigned h, unsigned bind)
{
   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = fmt,
      .width0 = w,
      .height0 = h,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 1,
      .bind = bind,
   };
   struct pipe_resource *r = screen->resource_create(screen, &tmpl);
   CHECK(r);
   return r;
}

static void
run_clear_absorption_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   if (agx_chip_g17_m5(dev->chip))
      return;

   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;

   /* 1. Whole-batch absorption across distinct FBO keys (RT remap + depth). */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      coalesced_calls = 0;

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *depth_a = create_test_tex2d(
         screen, PIPE_FORMAT_Z32_FLOAT, 32, 32,
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .zsbuf = {.texture = depth_a, .format = depth_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0xffffffff, 0xff,
                  NULL, &col, 0.25, 0);

      struct agx_batch *w = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(w && agx_batch_is_active(w));
      CHECK(w->clear == (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH));

      /* Switch to FBO B: tex_a remapped to RT1, depth_a kept, tex_b added at RT0. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
         .cbufs[1] = {.texture = tex_a, .format = tex_a->format},
         .zsbuf = {.texture = depth_a, .format = depth_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(!agx_batch_is_active(w));
      CHECK(b->clear == (PIPE_CLEAR_COLOR1 | PIPE_CLEAR_DEPTH));
      CHECK(b->resolve == (PIPE_CLEAR_COLOR1 | PIPE_CLEAR_DEPTH));
      CHECK(!(b->load & PIPE_CLEAR_COLOR1));
      CHECK(b->clear_depth == 0.25);
      CHECK(b->clear_color[1].f[0] == 0.25f && b->clear_color[1].f[1] == 0.5f &&
            b->clear_color[1].f[2] == 0.75f && b->clear_color[1].f[3] == 1.0f);
      CHECK(b->uploaded_clear_color[1] != 0);
      CHECK(agx_writer_get(ctx, agx_resource(tex_a)->bo->handle) == b);
      CHECK(agx_writer_get(ctx, agx_resource(depth_a)->bo->handle) == b);
      CHECK(coalesced_calls == 0);

      agx_sync_all(ctx, "clear absorb positive");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pipe_resource_reference(&depth_a, NULL);
      pctx->destroy(pctx);
   }

   /* 2. Partial coverage must NOT leave w half-absorbed. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      coalesced_calls = 0;

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .cbufs[1] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_COLOR1, 0xffffffff, 0xff,
                  NULL, &col, 1.0, 0);

      struct agx_batch *w = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(w && agx_batch_is_active(w));

      /* FBO B only binds tex_a, missing cleared tex_b -> cannot absorb w. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);
      CHECK(b->load & PIPE_CLEAR_COLOR0);
      CHECK(!agx_batch_is_active(w)); /* flushed normally by agx_batch_writes */

      agx_sync_all(ctx, "clear absorb partial reject");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }

   /* 3. Dimension mismatch (mip 0 vs mip 1) must NOT absorb. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format, .level = 0},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.4f, 0.5f, 0.6f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col, 1.0, 0);

      struct pipe_framebuffer_state fb_b = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format, .level = 1},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);

      agx_sync_all(ctx, "clear absorb dim mismatch");
      pipe_resource_reference(&tex_a, NULL);
      pctx->destroy(pctx);
   }

   /* 4. Re-clearing an absorbed attachment on a different FBO with a new clear
    * value V2 must preserve V2 rather than letting absorption overwrite it with
    * the earlier clear value V1 (including on AGX2 / G18G). */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col_v1 = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col_v1, 0.25, 0);

      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
         .cbufs[1] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      union pipe_color_union col_v2 = {.f = {0.9f, 0.8f, 0.7f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR1, 0xffffffff, 0xff, NULL, &col_v2, 0.75, 0);

      struct agx_batch *b = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(b && agx_batch_is_active(b));
      CHECK((b->clear & PIPE_CLEAR_COLOR1) != 0);
      CHECK(b->clear_color[1].f[0] == col_v2.f[0] &&
            b->clear_color[1].f[1] == col_v2.f[1] &&
            b->clear_color[1].f[2] == col_v2.f[2]);

      agx_sync_all(ctx, "clear absorb V1->V2");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }

   /* 5. Uncleared companion attachment rejection: if FBO A binds tex_b without
    * clearing it (taking over ctx->writers[tex_b] from an earlier writer w0),
    * FBO B binding only tex_a must refuse absorption so ctx->writers[tex_b] is
    * never cleared to NULL while w0 is still in flight. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      /* Prior writer w0 on tex_b */
      struct pipe_framebuffer_state fb_b0 = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b0);
      union pipe_color_union col0 = {.f = {0.4f, 0.5f, 0.6f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col0, 1.0, 0);

      /* FBO A binds {tex_a, tex_b} but clears ONLY COLOR0 (tex_a). */
      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .cbufs[1] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col1 = {.f = {0.2f, 0.3f, 0.4f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col1, 1.0, 0);

      /* FBO B binds ONLY tex_a: must refuse absorbing FBO A and keep tex_b's writer. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);
      CHECK(agx_writer_get(ctx, agx_resource(tex_b)->bo->handle) != NULL);

      agx_sync_all(ctx, "clear absorb companion writer");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }
}

static void
run_zls_depth_only_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   int (*saved_submit)(struct agx_device *, struct drm_asahi_submit *,
                       struct agx_submit_virt *) = dev->ops.submit;
   dev->ops.submit = inspect_coalesced_submit;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const uint64_t saved_features = dev->params.features;
   const bool chip_eligible = agx_chip_zls_depth_only(dev->chip);

   struct pipe_resource z32_templ = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_Z32_FLOAT,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *z32 = screen->resource_create(screen, &z32_templ);
   CHECK(z32);

   struct pipe_resource z16_templ = z32_templ;
   z16_templ.format = PIPE_FORMAT_Z16_UNORM;
   struct pipe_resource *z16 = screen->resource_create(screen, &z16_templ);
   CHECK(z16);

   struct pipe_resource zs_templ = z32_templ;
   zs_templ.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   struct pipe_resource *zs = screen->resource_create(screen, &zs_templ);
   CHECK(zs);

   struct pipe_resource ms_templ = z32_templ;
   ms_templ.nr_samples = ms_templ.nr_storage_samples = 4;
   struct pipe_resource *z32_ms = screen->resource_create(screen, &ms_templ);
   CHECK(z32_ms);

   struct pipe_resource col_templ = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *col = screen->resource_create(screen, &col_templ);
   CHECK(col);

   const union pipe_color_union clear_col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};

   /* 1. Single-sample depth-only (Z32F and Z16) with feature bit set. */
   dev->params.features = saved_features | DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;
   struct pipe_resource *depths[2] = {z32, z16};
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = depths[i], .format = depths[i]->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!!(coalesced_log[0].render_zls_ctrl[0] & 1ull) == chip_eligible);
   }

   /* 2. Negative: missing DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY clears bit 0 on gated AGX3B. */
   dev->params.features = saved_features & ~DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = z32, .format = z32->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      const bool expect_without_feat =
         chip_eligible &&
         agx_chip_submission_model(dev->chip) != AGX_SUBMISSION_MODEL_CLASSIC;
      CHECK(!!(coalesced_log[0].render_zls_ctrl[0] & 1ull) == expect_without_feat);
   }

   dev->params.features = saved_features | DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;

   /* 3. Negative: colour attachment present -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col, .format = col->format},
         .zsbuf = {.texture = z32, .format = z32->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0x1, 0, NULL,
                  &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 4. Negative: stencil attachment present -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = zs, .format = zs->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL, 0, 0, NULL,
                  &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 5. Negative: multisampled (4x) depth-only pass -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .samples = 4,
         .zsbuf = {.texture = z32_ms, .format = z32_ms->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 6. Negative: shader memory writes in batch -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = z32, .format = z32->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      ctx->batch->m5_shader_writes = true;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   struct pipe_framebuffer_state none = {0};
   pctx->set_framebuffer_state(pctx, &none);
   dev->params.features = saved_features;
   dev->ops.submit = saved_submit;
   agx_sync_all(ctx, "zls depth only");
   pipe_resource_reference(&z32, NULL);
   pipe_resource_reference(&z16, NULL);
   pipe_resource_reference(&zs, NULL);
   pipe_resource_reference(&z32_ms, NULL);
   pipe_resource_reference(&col, NULL);
   pctx->destroy(pctx);
}

int
main(int argc, char **argv)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct agx_device *dev = agx_device(screen);
   if (argc == 2 && !strcmp(argv[1], "stage-prefixes")) {
      run_stage_prefix_checks(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "server-wait")) {
      run_server_wait_checks(screen);
      goto done;
   }
   if (argc == 3 && !strcmp(argv[1], "memory-barrier")) {
      run_memory_barrier_checks(screen, !strcmp(argv[2], "read"));
      goto done;
   }
   dev->debug |= AGX_DBG_PERF;
   dev->ops.submit = inspect_submit;
   if (argc == 2 && !strcmp(argv[1], "single-compute-acquire")) {
      run_single_compute_acquire(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "g18-compute-resources")) {
      run_g18_compute_resources(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "zls-depth-only")) {
      run_zls_depth_only_checks(screen);
      goto done;
   }

   /* Each scenario gets a fresh context, including after injected failure. */
   for (unsigned scenario = 0; scenario < 7; scenario++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      run_batch(pctx, scenario != 0, scenario != 1,
                scenario == 3, scenario == 4,
                scenario == 5 ? 129 : scenario == 6 ? 0 : 2);
      if (scenario == 2)
         run_batch(pctx, true, true, false, false, 2);
      pctx->destroy(pctx);
   }
   const uint64_t saved_features = dev->params.features;
   const uint64_t single_queue =
      saved_features & ~(DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                         DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL |
                         DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                         DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS);

   /* Stage prefixes take precedence over fragment barriers even when
    * fragment deferral is off. Exercise the base command and fragment
    * fallback separately from the formats in run_stage_prefix_checks().
    */
   const uint64_t stage_features = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                                   DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                                   DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS;
   dev->params.features = single_queue & ~stage_features;
   test_disjoint_cdm_barriers(screen);
   run_coalesced_tests(screen);
   dev->params.features = single_queue;
   run_clear_absorption_checks(screen);
   dev->params.features = saved_features & ~stage_features;
   run_fragment_barrier_checks(screen);
   dev->params.features = saved_features;
   run_refusal_checks(screen);
   run_sibling_checks(screen);
   if (agx_chip_native_agx3(dev->chip)) {
      run_unanchored_checks(screen);
      run_post_barrier_single_draw_check(screen);
      run_stage_prefix_checks(screen);
   }
   run_zls_depth_only_checks(screen);
done:
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
