/* SPDX-License-Identifier: MIT
 * Calls real hk_sync and production split-rebase helper; no GPU or DRM calls.
 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "drm-uapi/drm_fourcc.h"
#include "util/ralloc.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_device.h"
#include "hk_agx3c_acceleration_structure.h"
#include "hk_drm_prior_core.h"
#include "hk_queue.h"
#include "agx_chip.h"
#include "agx_vdm_barrier_core.h"
_Static_assert(sizeof(struct drm_asahi_cmd_render) == 320, "legacy render");
_Static_assert(sizeof(struct drm_asahi_cmd_compute) == 128,
               "legacy Mesa compute");
_Static_assert(sizeof(struct drm_asahi_cmd_render_with_prior) == 336,
               "render wire");
_Static_assert(offsetof(struct drm_asahi_cmd_render_with_prior, prior_vdm) ==
                  320,
               "render prior vdm");
_Static_assert(offsetof(struct drm_asahi_cmd_render_with_prior, prior_cdm) ==
                  328,
               "render prior cdm");
_Static_assert(sizeof(struct drm_asahi_cmd_compute_with_prior) == 200,
               "compute wire");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, scs_layout) ==
                  128,
               "kernel scs_layout gap");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, prior_vdm) ==
                  136,
               "compute prior vdm");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, prior_cdm) ==
                  144,
               "compute prior cdm");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        cdm_auxiliary_allocation) == 152,
               "compute auxiliary allocation");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        intersection_pool) == 160,
               "compute intersection pool");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        intersection_default_control) == 192,
               "compute intersection default control");
static unsigned tests, failures;
static void *test_context;

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
   (void)cmd;
   (void)lo;
   (void)hi;
}

/* Fixtures need only the recorded synchronization fields, not a Vulkan device.
 * Keep all fixture allocations under one owner, including the overflow case. */
static void *
test_alloc(size_t size)
{
   void *ptr = rzalloc_size(test_context, size);
   if (!ptr) {
      fputs("Failed to allocate synchronization test fixture\n", stderr);
      exit(EXIT_FAILURE);
   }
   return ptr;
}
#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line%d\n", name, __LINE__);                           \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)
static struct hk_queue *
new_queue(bool exact)
{
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = exact;
   return q;
}

static void
test_submit_stream_count(void)
{
   const uint64_t max_streams = UINT32_MAX / 2 - 2;
   const uint64_t empty[] = {0, 0};
   const uint64_t at_limit[] = {max_streams - 1, 1};
   const uint64_t over_limit[] = {max_streams - 1, 2};
   const uint64_t wrapped_32[] = {UINT32_MAX, 1};
   const uint64_t wrapped_64[] = {1, UINT64_MAX};
   T("empty stream count fits", hk_sync_submit_stream_count_fits(empty));
   T("stream count leaves room for both injected commands",
     hk_sync_submit_stream_count_fits(at_limit));
   T("combined stream count over the limit is rejected",
     !hk_sync_submit_stream_count_fits(over_limit));
   T("stream count cannot wrap to an empty submission",
     !hk_sync_submit_stream_count_fits(wrapped_32));
   T("count limit comparison does not overflow",
     !hk_sync_submit_stream_count_fits(wrapped_64));
}

/* On an exact-prior queue, a tile hazard against a possibly still running
 * earlier submission names everything before the submission by its starting
 * ordinal, in both halves of a render, and no relative barrier: a relative
 * zero would name everything before a later ioctl of a split submission. */
static bool
waits_on_history(const struct hk_cs *cs, unsigned sq, uint64_t start)
{
   return start != 0 &&
          cs->sync.resolved.barrier[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior[sq] == start &&
          cs->sync.resolved.barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior_ta[sq] == start;
}

/* No wait on subqueue sq in either half. */
static bool
waits_on_nothing(const struct hk_cs *cs, unsigned sq)
{
   return cs->sync.resolved.barrier[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior[sq] == 0 &&
          cs->sync.resolved.barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior_ta[sq] == 0;
}
static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_cmd_buffer *c = test_alloc(sizeof(*c));
   /* Stream creation reads device-wide options (the frame anatomy flag):
    * give each fixture a zeroed device. */
   c->vk.base.device = test_alloc(sizeof(struct hk_device));
   list_inithead(&c->control_streams);
   util_dynarray_init(&c->sync_pass_records, NULL);
   return c;
}
static struct hk_cs *
add(struct hk_cmd_buffer *c, bool compute)
{
   struct hk_cs *s = test_alloc(sizeof(*s));
   s->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&s->node, &c->control_streams);
   hk_sync_stream_created(c, s, &s, compute);
   return s;
}
static bool
submit(struct hk_queue *q, struct hk_cmd_buffer *c)
{
   struct hk_cmd_buffer *cs[] = {c};
   return hk_sync_resolve_submit(q, cs, 1, false, false, 0, NULL);
}

static struct hk_cmd_buffer *
timestamp_cmd(enum agx_chip chip, bool exact)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_device *dev = test_alloc(sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.params.features = exact ? DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS : 0;
   cmd->vk.base.device = &dev->vk;
   return cmd;
}

static void
end_timestamp(struct hk_cmd_buffer *cmd, uint32_t query)
{
   const struct agx_timestamp_req req = {
      .handle = 1, .addr = 0x10000 + 8 * query, .offset_B = 8 * query};
   hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req);
}

/* Chips whose start stamps latch before a command's waits (hk_sync.c,
 * start_stamps_ordered()): G17P and M5. */
static const enum agx_chip end_stamp_chips[] = {
   AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D};

/* G17P and M5: ResetQueryPool leaves a reusable compute stream. A TOP_OF_PIPE
 * stamp after it ends that stream's command: start stamps latch before the
 * command's waits, so the stamp must not become the start of the dispatch that
 * reuses the stream, and ending the reset's command keeps it after the reset.
 * The dispatch gets a command of its own and the bottom stamp ends it.
 */
static void
test_timestamp_reused_compute(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], exact);
         cmd->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *reset = add(cmd, true);
         cmd->sync.kind_override = 0;
         cmd->current_cs.cs = reset;
         reset->g17p_timestamp_query = true;
         reset->stats.cmds = 1;
         hk_sync_after_stream(cmd, reset, HK_SYNC_ALL);

         const struct agx_timestamp_req start = {
            .handle = 1, .addr = 0x10000, .offset_B = 0};
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, start);
         T("top timestamp is no pending start", !cmd->sync.pending_start_ts.handle);
         T("top timestamp ends the reset's command",
           reset->timestamp.end.handle == start.handle &&
           reset->timestamp.end.offset_B == start.offset_B &&
           !reset->timestamp.start.handle);
         T("top timestamp closes the reset stream", !cmd->current_cs.cs);

         /* The next dispatch opens a stream of its own (the CPU fixture cannot
          * allocate one through hk_cmd_buffer_get_cs()). */
         struct hk_cs *dispatch = add(cmd, true);
         cmd->current_cs.cs = dispatch;
         T("dispatch takes no start stamp", !dispatch->timestamp.start.handle);
         dispatch->stats.cmds++;
         end_timestamp(cmd, 1);
         T("bottom timestamp ends the dispatch's command",
           dispatch->timestamp.end.handle == 1 &&
           dispatch->timestamp.end.offset_B == 8);
         T("bottom timestamp closes the timed stream", !cmd->current_cs.cs);
         T("timed reset and dispatch resolve", submit(new_queue(exact), cmd));
      }
   }
}

/* G17P and M5: a TOP_OF_PIPE stamp inside a render pass instance ends the
 * render (fragment end), never its vertex start: start stamps latch before the
 * render's waits, so a query reset before the pass could overwrite one. */
static void
test_timestamp_top_in_pass(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *render = test_alloc(sizeof(*render));
      render->type = HK_CS_VDM;
      list_addtail(&render->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = render;
      render->stats.cmds++;
      const struct agx_timestamp_req top = {.handle = 1, .addr = 0x10000, .offset_B = 0};
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("in-pass top stamp ends the render",
        render->timestamp.end.handle == 1 && render->timestamp.end.offset_B == 0);
      T("in-pass top stamp takes no vertex start", !render->timestamp.start.handle);
   }
}

/* G17P and M5: a leading TOP_OF_PIPE timestamp with no earlier work or barrier
 * in the command buffer rides on the first stream as an unordered start stamp
 * (saving a separate carrier command when submission has no prior barrier,
 * input wait, or GPU query reset), while a TOP_OF_PIPE after a barrier stays
 * on the end-stamp path. */
static void
test_timestamp_leading_top(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      /* Compute: leading TOP_OF_PIPE + dispatch + ALL_COMMANDS -> one stream. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], true);
      const struct agx_timestamp_req top = {
         .handle = 1, .addr = 0x10000, .offset_B = 0};
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("leading top stamp defers to pending start",
        cmd->sync.pending_start_ts.handle == 1 &&
        cmd->sync.pending_start_ts_unordered &&
        list_is_empty(&cmd->control_streams));

      struct hk_cs *dispatch = add(cmd, true);
      cmd->current_cs.cs = dispatch;
      dispatch->stats.cmds++;
      T("first compute stream takes unordered start stamp",
        dispatch->timestamp.start.handle == 1 &&
        dispatch->timestamp.start.offset_B == 0 &&
        dispatch->unordered_start_ts &&
        cmd->sync.has_unordered_start_ts &&
        !cmd->sync.pending_start_ts.handle &&
        !cmd->sync.pending_start_ts_unordered);

      end_timestamp(cmd, 1);
      T("leading top plus bottom stays one stream",
        list_length(&cmd->control_streams) == 1 &&
        dispatch->timestamp.end.handle == 1 &&
        dispatch->timestamp.end.offset_B == 8);

      /* Clean queue has no tail; barrier-only submit raises tail once and
       * later unbarriered submits do not raise it again; fallback carrier
       * shifts ordinal to 2. */
      struct hk_queue *q = new_queue(true);
      uint64_t zero_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {0};
      T("fresh queue has zero tail",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) == 0);
      T("leading top resolves on clean queue", submit(q, cmd));
      T("unbarriered submit leaves tail unchanged",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) == 0);

      struct hk_cmd_buffer *bar = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_barrier(bar, HK_SYNC_ALL, HK_SYNC_ALL);
      T("barrier-only submit resolves", submit(q, bar));
      T("barrier-only submit raises queue tail",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) != 0);

      uint64_t saved_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
      memcpy(saved_tail, q->sync.tail, sizeof(saved_tail));
      struct hk_cmd_buffer *one[] = {cmd};
      T("fallback carrier resolves with shifted ordinal",
        hk_sync_resolve_submit(q, one, 1, true, false, 0, NULL) &&
        dispatch->sync.resolved.index == 2 &&
        dispatch->sync.resolved.barrier[HK_SYNC_CDM] == 1);
      T("unbarriered submit after tail does not raise tail further",
        memcmp(q->sync.tail, saved_tail, sizeof(saved_tail)) == 0);

      /* Render: leading TOP_OF_PIPE before BeginRendering rides on VDM start. */
      struct hk_cmd_buffer *rcmd = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_write_timestamp(rcmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      hk_sync_begin_rendering(rcmd, false);
      struct hk_cs *render = add(rcmd, false);
      T("first render takes unordered start stamp",
        render->timestamp.start.handle == 1 &&
        render->unordered_start_ts &&
        rcmd->sync.has_unordered_start_ts);

      /* A TOP_OF_PIPE recorded after a barrier in the same command buffer
       * must NOT defer to unordered_start_ts -- even when no stream has been
       * recorded yet (exercises the sync_state_has_req() branch directly). */
      struct hk_cmd_buffer *bcmd = timestamp_cmd(end_stamp_chips[c], true);
      T("fresh cmdbuf can defer leading top stamp",
        hk_sync_can_defer_unordered_start_ts(bcmd));
      hk_sync_barrier(bcmd, HK_SYNC_ALL, HK_SYNC_ALL);
      T("barrier records pending req before top stamp",
        bcmd->sync.req[0][HK_SYNC_VDM].prior != 0);
      T("barrier with no stream prevents unordered top deferral",
        !hk_sync_can_defer_unordered_start_ts(bcmd));
      struct hk_cs *prev = add(bcmd, true);
      prev->stats.cmds++;
      hk_sync_write_timestamp(bcmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("top stamp after barrier stays ordered end stamp",
        !bcmd->sync.pending_start_ts.handle &&
        !bcmd->sync.has_unordered_start_ts &&
        prev->timestamp.end.handle == 1);
   }
}

/* Exercise actual timestamp placement, barriers and the submission resolver.
 * Existing query-command scopes are not removed by the timestamp scope's
 * redundant same-engine execution edge. No command payload or GPU is needed.
 */
static void
test_timestamp_execution_scopes(void)
{
   T("start_stamps_ordered distinguishes G16G/AGX2 from G17P/M5",
     agx_chip_start_stamps_ordered(AGX_CHIP_G13G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G14G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G15G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G16G) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17P) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17G) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17S) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17C));

   const enum agx_chip ts_chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(ts_chips); ++c) {
      const enum agx_chip chip = ts_chips[c];
      for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_queue *queue = new_queue(exact);
      struct hk_cmd_buffer *first = timestamp_cmd(chip, exact);
      add(first, true);
      end_timestamp(first, 0);
      T("first timed compute resolves", submit(queue, first));
      struct hk_cmd_buffer *second = timestamp_cmd(chip, exact);
      struct hk_cs *timed = add(second, true);
      end_timestamp(second, 1);
      T("next timed compute resolves", submit(queue, second));
      T("timestamp execution scope follows the exact-prior capability",
        exact ? timed->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   timed->sync.resolved.prior[HK_SYNC_CDM] == 0
              : timed->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      /* Query copy/reset commands use an ALL earlier-work scope. Record
       * that genuine scope through the production barrier entry point before
       * the consumer, then add a timestamp to it and resolve both submissions.
       */
      struct hk_cmd_buffer *query = timestamp_cmd(chip, exact);
      hk_sync_barrier(query, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *copy = add(query, true);
      copy->g17p_timestamp_query = true;
      end_timestamp(query, 2);
      T("query consumer plus timestamp resolves", submit(queue, query));
      T("query memory consumer retains the completed producer prefix",
        exact ? copy->sync.resolved.prior[HK_SYNC_CDM] == 2
              : copy->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      struct hk_cmd_buffer *barrier = timestamp_cmd(chip, exact);
      hk_sync_barrier(barrier, HK_SYNC_ALL, HK_SYNC_ALL);
      T("standalone query ordering resolves", submit(queue, barrier));
      struct hk_cmd_buffer *after = timestamp_cmd(chip, exact);
      struct hk_cs *inherited = add(after, true);
      end_timestamp(after, 3);
      T("later timestamp with carried requirements resolves", submit(queue, after));
      T("timestamp preserves a carried query-memory requirement",
        exact ? inherited->sync.resolved.prior[HK_SYNC_CDM] == 3
              : inherited->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, false);
      T("earlier render resolves", submit(queue, first));
      second = timestamp_cmd(chip, exact);
      timed = add(second, true);
      end_timestamp(second, 4);
      T("timestamp after render resolves", submit(queue, second));
      T("timestamp cross-engine scope is preserved",
        exact ? timed->sync.resolved.prior[HK_SYNC_VDM] == 1
              : timed->sync.resolved.barrier[HK_SYNC_VDM] == 0);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, true);
      end_timestamp(first, 5);
      T("reset producer timestamp resolves", submit(queue, first));
      struct hk_cmd_buffer *reset_cmd = timestamp_cmd(chip, exact);
      hk_sync_barrier(reset_cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *reset = add(reset_cmd, true);
      reset->g17p_timestamp_query = true;
      hk_sync_after_stream(reset_cmd, reset, HK_SYNC_ALL);
      struct hk_cs *later = add(reset_cmd, true);
      end_timestamp(reset_cmd, 6);
      T("reset then later stamped stream resolves", submit(queue, reset_cmd));
      T("reset keeps the earlier timestamp publication requirement",
        exact ? reset->sync.resolved.prior[HK_SYNC_CDM] == 1
              : reset->sync.resolved.barrier[HK_SYNC_CDM] == 0);
      T("later stamp keeps reset stream ordering",
        later->sync.resolved.barrier[HK_SYNC_CDM] == 1);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, true);
      T("render timestamp compute source resolves", submit(queue, first));
      second = timestamp_cmd(chip, exact);
      struct hk_cs *render = add(second, false);
      end_timestamp(second, 7);
      T("render end timestamp resolves", submit(queue, second));
      T("render timestamp keeps the original compute scope",
        exact ? render->sync.resolved.prior[HK_SYNC_CDM] == 1
              : render->sync.resolved.barrier[HK_SYNC_CDM] == 0);
   }

   }

   /* Admitted AGX2 and G18G targets also use queue-ordered CDM stamps when
    * exact-prior barriers are advertised without multi-channel compute. */
   for (unsigned chip = 0; chip < 2; ++chip) {
      const enum agx_chip target = chip ? AGX_CHIP_G18G : AGX_CHIP_G13G;
      struct hk_queue *queue = new_queue(true);
      struct hk_cmd_buffer *first = timestamp_cmd(target, true);
      add(first, true);
      T("other target source resolves", submit(queue, first));
      struct hk_cmd_buffer *second = timestamp_cmd(target, true);
      struct hk_cs *timed = add(second, true);
      end_timestamp(second, 0);
      T("other target timestamp resolves", submit(queue, second));
      T("admitted target drops redundant same-CDM timestamp prefix",
        timed->sync.resolved.prior[HK_SYNC_CDM] == 0);
   }
}
/* A timestamp-only command (HK_SYNC_STAMP) waits like work of every class
 * but is in no application first scope: a barrier, a later command buffer
 * and a later submission order renders and dispatches after the work around
 * it, never after it. Query commands still follow it. */
static void
test_stamp_kind_isolation(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, exact);
      struct hk_cs *work = add(cmd, true);
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      cmd->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *carrier = add(cmd, true);
      cmd->sync.kind_override = 0;
      T("timestamp stream takes the requirements of every class",
        carrier->sync.dep[HK_SYNC_CDM].cut == work &&
        (hk_sync_full_kinds(carrier->sync.kind) & HK_SYNC_ALL) == HK_SYNC_ALL);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *render = add(cmd, false);
      struct hk_cs *after = add(cmd, true);
      T("ALL_COMMANDS barrier orders later work after work, not the stamp",
        render->sync.dep[HK_SYNC_CDM].cut == work &&
        after->sync.dep[HK_SYNC_CDM].cut == work);
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, HK_SYNC_ALL, NULL, dep);
      T("application scope skips the stamp",
        dep[HK_SYNC_CDM].cut == after);
      hk_sync_src_dep(cmd, hk_sync_stamp_scope(HK_SYNC_GFX), NULL, dep);
      T("a timestamp's scope names the stamp",
        dep[HK_SYNC_CDM].cut == carrier);
      T("an empty timestamp scope names nothing",
        hk_sync_stamp_scope(0) == 0);

      /* Across submissions: the stamp alone on the compute subqueue. */
      struct hk_queue *q = new_queue(exact);
      struct hk_cmd_buffer *first = timestamp_cmd(AGX_CHIP_G17S, exact);
      add(first, false);
      first->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *stamp = add(first, true);
      first->sync.kind_override = 0;
      T("stamp submission resolves", submit(q, first));
      struct hk_cmd_buffer *app = timestamp_cmd(AGX_CHIP_G17S, exact);
      hk_sync_barrier(app, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *dispatch = add(app, true);
      T("later dispatch resolves", submit(q, app));
      T("later dispatch does not wait for the stamp",
        dispatch->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.prior[HK_SYNC_CDM] == 0);
      /* And a query command right after it, on a queue of its own. */
      struct hk_queue *qq = new_queue(exact);
      struct hk_cmd_buffer *stamped = timestamp_cmd(AGX_CHIP_G17S, exact);
      add(stamped, false);
      stamped->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *only = add(stamped, true);
      stamped->sync.kind_override = 0;
      T("second stamp submission resolves", submit(qq, stamped));
      struct hk_cmd_buffer *query = timestamp_cmd(AGX_CHIP_G17S, exact);
      hk_sync_barrier(query, HK_SYNC_QUERY_SCOPE, HK_SYNC_ALL);
      struct hk_cs *copy = add(query, true);
      T("later query command resolves", submit(qq, query));
      T("later query command waits for the stamp",
        exact ? copy->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   copy->sync.resolved.prior[HK_SYNC_CDM] == only->sync.resolved.index
              : copy->sync.resolved.barrier[HK_SYNC_CDM] == 0);
      T("the stamp submission's compute command is the stamp",
        stamp->sync.resolved.index == 1 && only->sync.resolved.index == 1);
   }
}

/* Fixtures never queue immediate writes. Emitting one is a bug. */
void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* hk_cmd_buffer_get_cs_general() serves every stream slot; fixtures never
 * open a graphics or pre-graphics stream through it. */
void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* The depth value tracking counts here; nothing reads the counters. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

/* No robust-index repairs are queued here. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* Fixtures never copy timestamps. Emitting a copy is a bug. */
void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   (void)cmd;
   (void)cs;
   (void)copies;
   (void)count;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* These devices never map memory at a second address, so the real
 * function adds no flush either.
 */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

/* Reset-stream fixtures model the ordering, without emitting reset payloads. */
void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (cs->query_reset_pending)
      abort();
}

/* Timestamp recording references payload/allocation entry points for other
 * branches. These tests attach end stamps to already-created closed streams;
 * reaching a payload emission branch would invalidate that fixture contract.
 */
void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   (void)cmd; (void)target; (void)address; (void)size; (void)value;
   abort();
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                         uint32_t size, uint32_t alignment,
                         enum hk_cmd_bo_type type)
{
   (void)cmd; (void)uploader; (void)size; (void)alignment; (void)type;
   abort();
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd; (void)size; (void)alignment;
   abort();
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   (void)set;
   abort();
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                     enum agx_barrier barrier, enum libagx_program idx,
                     void *data, size_t data_size)
{
   (void)cmd; (void)grid; (void)barrier; (void)idx; (void)data; (void)data_size;
   abort();
}

/* Record a real full-frame pass with a sparse-mask preservation footprint.
 * Layer ranges describe BG/EOT's physical access, not just enabled views. */
static struct hk_cs *
render_pass(struct hk_cmd_buffer *cmd, const void *image, uint32_t layers,
            bool preserve_layers)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, layers, 32, 32,
                         (VkRect2D){{0, 0}, {32, 32}}, preserve_layers, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}


static void
test_precise_tile_evictions(void)
{
   const void *image = (void *)0x9876;
   struct hk_cmd_buffer *full = new_cmd(), *partial = new_cmd();
   struct hk_cs *write = render_pass(full, image, 1, false);
   struct hk_cs *preserve = render_pass(partial, image, 1, true);
   struct hk_cmd_buffer *one[] = {full};
   struct hk_queue *q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   bool no_query = true, no_barrier = true, resolved = true;
   for (unsigned i = 1; i <= HK_SYNC_RECENT_FOOTPRINTS + 2; ++i) {
      q->drm.timeline_value = i;
      no_query &= !hk_sync_submit_needs_completed(q, one, 1);
      resolved &= submit(q, full);
      no_barrier &= waits_on_nothing(write, HK_SYNC_VDM);
   }
   T("complete writes skip retirement query through ring wrap", no_query);
   T("complete writes keep overlap through ring wrap", resolved && no_barrier);
   T("complete history retained for later partial pass",
     q->sync.recent_count == HK_SYNC_RECENT_FOOTPRINTS && q->sync.evicted > 0 &&
     q->sync.last_preserve == 0 && q->sync.evicted_preserve == 0);
   struct hk_cmd_buffer *p[] = {partial};
   T("later preserving pass queries complete history",
     hk_sync_submit_needs_completed(q, p, 1));
   const uint64_t point = ++q->drm.timeline_value;
   uint64_t start = q->sync.submitted[HK_SYNC_VDM];
   T("later preserving pass resolves", submit(q, partial));
   T("later preserving pass waits on evicted complete writes",
     waits_on_history(preserve, HK_SYNC_VDM, start) &&
     q->sync.last_preserve == point);
   T("complete pass queries preserving history",
     hk_sync_submit_needs_completed(q, one, 1));
   ++q->drm.timeline_value;
   start = q->sync.submitted[HK_SYNC_VDM];
   T("complete pass resolves against preserving history", submit(q, full));
   T("complete pass waits on live preserving pass",
     waits_on_history(write, HK_SYNC_VDM, start));

   /* Evict the preserving entry, then retire only through that entry. Later
    * complete writes still run. They must remain independent of a full write,
    * while a new partial write must wait for those same complete writes. */
   for (unsigned i = 0; i < HK_SYNC_RECENT_FOOTPRINTS; ++i) {
      ++q->drm.timeline_value;
      resolved &= submit(q, full);
   }
   T("preserving eviction tracked separately from complete writes",
     resolved && q->sync.evicted_preserve == point && q->sync.evicted > point);
   ++q->drm.timeline_value;
   T("retired preserving pass allows complete write",
     hk_sync_resolve_submit(q, one, 1, false, false, point, NULL) &&
     waits_on_nothing(write, HK_SYNC_VDM));
   ++q->drm.timeline_value;
   start = q->sync.submitted[HK_SYNC_VDM];
   T("partial pass still waits on live evicted complete writes",
     hk_sync_resolve_submit(q, p, 1, false, false, point, NULL) &&
     waits_on_history(preserve, HK_SYNC_VDM, start));

   q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   q->drm.timeline_value = 1;
   struct hk_cmd_buffer *pair[] = {partial, full};
   T("partial then full in one submit retains dependency",
     hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL) &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == preserve->sync.resolved.index);
   q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   q->drm.timeline_value = 1;
   struct hk_cmd_buffer *reverse[] = {full, partial};
   T("full then partial in one submit retains dependency",
     hk_sync_resolve_submit(q, reverse, 2, false, false, 0, NULL) &&
     preserve->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   q = new_queue(true);
   q->drm.timeline_value = 1;
   T("other-device complete history resolves", submit(q, full));
   T("other devices retain retirement query policy",
     hk_sync_submit_needs_completed(q, one, 1));
}


/* Transfer one range [lo, hi) into a new compute stream, as the G17P
 * transfer entry points and hk_cmd_buffer_get_cs_general() do. */
static struct hk_cs *
xfer_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi, bool bda)
{
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = lo, .hi = hi, .valid = lo < hi, .device_address = bda};
   struct hk_cs *cs = add(cmd, true);
   hk_sync_note_xfer_write(cmd, cs);
   cmd->sync.xfer_depth = 0;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){0};
   return cs;
}

/* G17P transfer writes: only work that may access the written range is
 * ordered after the transfer, everything else keeps its overlap. */
static void
test_xfer_write_order(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   /* CTS null_as: the AS-build destination is never executed. */
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   T("non-graphics destination keeps the note", cmd->sync.xfer_write_count == 1);
   T("an access inside the written range matches",
     hk_sync_xfer_match(cmd, 0x18000, 0x18001, NULL) == xfer);
   T("an unrelated resource does not match",
     hk_sync_xfer_match(cmd, 0x20000, 0x30000, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x0, 0x10000, NULL) == NULL);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx = add(cmd, false);
   T("a pass that does not access it keeps the overlap",
     gfx->sync.dep[HK_SYNC_CDM].cut == NULL &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut == NULL);
   cmd->current_cs.gfx = gfx;
   struct hk_cs *pre = test_alloc(sizeof(*pre));
   pre->type = HK_CS_CDM;
   list_addtail(&pre->node, &gfx->node);
   hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
   cmd->current_cs.pre_gfx = pre;
   T("pre-graphics work starts unordered", pre->sync.dep[HK_SYNC_CDM].cut == NULL);
   /* A draw binds the cleared image. */
   hk_sync_order_xfer(cmd, xfer);
   /* The render already waits on its pre-graphics stream, a later prefix. */
   T("the open render waits in both halves",
     gfx->sync.dep[HK_SYNC_CDM].cut &&
        gfx->sync.dep[HK_SYNC_CDM].cut->sync.seq >= xfer->sync.seq &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut->sync.seq >= xfer->sync.seq);
   T("its pre-graphics work waits", pre->sync.dep[HK_SYNC_CDM].cut == xfer);
   T("the ordered note is dropped", !hk_sync_xfer_pending(&cmd->sync));
   cmd->current_cs.pre_gfx = NULL;
   cmd->current_cs.gfx = NULL;
   hk_sync_end_rendering(cmd, false);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx2 = add(cmd, false);
   T("later graphics stays ordered", gfx2->sync.dep[HK_SYNC_CDM].cut == xfer);
   hk_sync_end_rendering(cmd, false);
   struct hk_queue *queue = new_queue(true);
   T("ordered transfer resolves", submit(queue, cmd));
   T("pre-graphics waits for the exact transfer ordinal",
     pre->sync.resolved.barrier[HK_SYNC_CDM] == xfer->sync.resolved.index);

   /* Ordered at the next pass begin (an attachment). */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   hk_sync_begin_rendering(cmd, false);
   T("attachment match", hk_sync_xfer_match(cmd, 0x10000, 0x10001, NULL) == xfer);
   hk_sync_order_xfer(cmd, xfer);
   gfx = add(cmd, false);
   T("the render created after waits in both halves",
     gfx->sync.dep[HK_SYNC_CDM].cut == xfer &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut == xfer);
   T("robustness does not import earlier command buffers",
     cmd->sync.req[0][HK_SYNC_CDM].prior == 0);
   hk_sync_end_rendering(cmd, false);

   /* Dependencies the application records into graphics stages. */
   const uint16_t gfx_dsts[] = {HK_SYNC_GFX, HK_SYNC_GFX_FRAG,
                               HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG, HK_SYNC_ALL};
   for (unsigned i = 0; i < ARRAY_SIZE(gfx_dsts); ++i) {
      cmd = new_cmd();
      xfer_write(cmd, 0x10000, 0x20000, false);
      hk_sync_barrier(cmd, HK_SYNC_XFER, gfx_dsts[i]);
      T("a transfer-to-graphics dependency drops the note",
        !hk_sync_xfer_pending(&cmd->sync));
   }
   cmd = new_cmd();
   xfer_write(cmd, 0x10000, 0x20000, false);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("a compute-to-graphics dependency does not cover a transfer",
     hk_sync_xfer_pending(&cmd->sync));
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
   T("ALL_COMMANDS covers it", !hk_sync_xfer_pending(&cmd->sync));
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   T("a write after the dependency is noted again",
     hk_sync_xfer_match(cmd, 0x10000, 0x20000, NULL) == xfer);

   /* The same stream launching again for one transfer is one note. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x20000, .hi = 0x28000, .valid = true};
   hk_sync_note_xfer_write(cmd, xfer);
   cmd->sync.xfer_depth = 0;
   T("an adjacent launch widens the note",
     cmd->sync.xfer_write_count == 1 && cmd->sync.xfer_writes[0].hi == 0x28000);

   /* What a draw cannot see matches every access. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, true);
   T("a device-address buffer matches any access",
     hk_sync_xfer_match(cmd, 0x90000, 0x90001, NULL) == xfer);
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0, 0, false);
   T("an unknown destination matches any access",
     hk_sync_xfer_match(cmd, 0x90000, 0x90001, NULL) == xfer);
   cmd = new_cmd();
   struct hk_cs *last = NULL;
   for (unsigned i = 0; i <= HK_SYNC_XFER_WRITES; ++i)
      last = xfer_write(cmd, 0x10000 * (i + 1), 0x10000 * (i + 1) + 0x100, false);
   T("a write past the bound matches any access",
     cmd->sync.xfer_write_count == HK_SYNC_XFER_WRITES &&
        hk_sync_xfer_match(cmd, 0x900000, 0x900001, NULL) == last);
   T("and every noted stream is matched by match_all",
     hk_sync_xfer_match_all(cmd, NULL) == last);
   /* Ordering a middle stream drops only the notes it covers. */
   struct hk_cs *mid = cmd->sync.xfer_writes[3].cs;
   hk_sync_order_xfer(cmd, mid);
   T("a prefix covers the notes at or before it",
     cmd->sync.xfer_write_count == HK_SYNC_XFER_WRITES - 4 &&
        cmd->sync.xfer_any == last);

   /* Application compute is never noted. */
   cmd = new_cmd();
   add(cmd, true);
   T("application compute is not a transfer write",
     !hk_sync_xfer_pending(&cmd->sync));

   /* Stream bookkeeping. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   struct hk_cs *later = xfer_write(cmd, 0x30000, 0x40000, false);
   hk_sync_merge(cmd, xfer, later);
   T("a merged stream's note follows it",
     hk_sync_xfer_match(cmd, 0x30000, 0x30001, NULL) == xfer);
   hk_sync_forget_stream(cmd, xfer);
   T("a removed first stream's notes are dropped",
     !hk_sync_xfer_pending(&cmd->sync));
   xfer_write(cmd, 0x10000, 0x20000, true);
   hk_sync_reset(cmd);
   T("command buffer reset drops the notes", !hk_sync_xfer_pending(&cmd->sync));
}

static void
test_xfer_bounds_and_fast_reject(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();

   /* Empty state: bounds [0, 0) and latest == NULL; normal, empty, and wrapped
    * ranges all fast-reject and match slow scan identically. */
   T("xfer bounds empty init",
     cmd->sync.xfer_min_lo == 0 && cmd->sync.xfer_max_hi == 0 &&
        cmd->sync.xfer_latest_cs == NULL);
   T("xfer empty rejects all shapes",
     hk_sync_xfer_match(cmd, 0, UINT64_MAX, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x1000, 0x1000, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x2000, 0x1000, NULL) == NULL &&
        hk_sync_xfer_match_all(cmd, NULL) == NULL);

   /* Record three disjoint writes; verify tight [xfer_min_lo, xfer_max_hi) and
    * xfer_latest_cs. */
   struct hk_cs *w1 = xfer_write(cmd, 0x20000, 0x30000, false);
   struct hk_cs *w2 = xfer_write(cmd, 0x80000, 0x90000, false);
   struct hk_cs *w3 = xfer_write(cmd, 0x10000, 0x18000, false);
   T("xfer bounds enclose all three writes",
     cmd->sync.xfer_min_lo == 0x10000 && cmd->sync.xfer_max_hi == 0x90000 &&
        cmd->sync.xfer_latest_cs == w3);

   /* Fast-reject outside bounding box, including touching half-open boundaries,
    * empty ranges, and wrapped [hi < lo) ranges; compare inline vs slow scan. */
   struct {
      uint64_t lo, hi;
      struct hk_cs *expect;
   } cases[] = {
      /* Below / touching min_lo */
      {0x0, 0x10000, NULL},
      {0x0, 0xffff, NULL},
      /* Above / touching max_hi */
      {0x90000, 0xa0000, NULL},
      {UINT64_MAX - 16, UINT64_MAX, NULL},
      /* Gap inside bounding box between writes */
      {0x18000, 0x20000, NULL},
      {0x30000, 0x80000, NULL},
      /* Exact boundary overlaps */
      {0xffff, 0x10001, w3},
      {0x17fff, 0x18000, w3},
      {0x20000, 0x20001, w1},
      {0x2ffff, 0x30001, w1},
      {0x80000, 0x80001, w2},
      {0x8ffff, 0x90001, w2},
      /* Multi-write span selects highest seq */
      {0x10000, 0x90000, w3},
      {0x25000, 0x85000, w2},
      /* Empty ranges inside and outside writes */
      {0x10000, 0x10000, NULL},
      {0x14000, 0x14000, NULL},
      {0x50000, 0x50000, NULL},
      {0x90000, 0x90000, NULL},
      /* Wrapped ranges (lo > hi): conservatively match latest transfer stream */
      {0x90000, 0x10000, w3},
      {0x25000, 0x15000, w3},
      {0x12000, 0x10000, w3},
      {0x12000, 0x11000, w3},
      {UINT64_MAX, 0, w3},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_cs *fast = hk_sync_xfer_match(cmd, cases[i].lo, cases[i].hi, NULL);
      struct hk_cs *slow =
         hk_sync_xfer_match_slow(cmd, cases[i].lo, cases[i].hi, NULL);
      T("xfer match parity with slow scan",
        fast == slow && fast == cases[i].expect);
   }

   /* Existing `best` earlier or later than a match is preserved on fast-reject. */
   T("xfer fast-reject preserves caller best",
     hk_sync_xfer_match(cmd, 0x0, 0x10000, w2) == w2);
   T("xfer match_all returns latest",
     hk_sync_xfer_match_all(cmd, NULL) == w3 &&
        hk_sync_xfer_match_all(cmd, w1) == w3);

   /* Widening an existing note updates bounding box. */
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x90000, .hi = 0xa0000, .valid = true};
   hk_sync_note_xfer_write(cmd, w2);
   cmd->sync.xfer_depth = 0;
   T("xfer widen updates xfer_max_hi",
     cmd->sync.xfer_min_lo == 0x10000 && cmd->sync.xfer_max_hi == 0xa0000 &&
        hk_sync_xfer_match(cmd, 0x98000, 0x98001, NULL) == w2);

   /* Partial forget shrinks bounding box to remaining writes. */
   hk_sync_order_xfer(cmd, w2);
   T("xfer partial forget shrinks bounds to w3 only",
     cmd->sync.xfer_write_count == 1 && cmd->sync.xfer_min_lo == 0x10000 &&
        cmd->sync.xfer_max_hi == 0x18000 && cmd->sync.xfer_latest_cs == w3 &&
        hk_sync_xfer_match(cmd, 0x20000, 0xa0000, NULL) == NULL);

   /* xfer_any alongside xfer_writes: fast-reject outside bounds STILL returns
    * xfer_any and xfer_latest_cs tracks max(xfer_writes, xfer_any). */
   struct hk_cs *any = xfer_write(cmd, 0x500000, 0x501000, true);
   T("xfer_any updates latest and survives fast-reject",
     cmd->sync.xfer_any == any && cmd->sync.xfer_latest_cs == any &&
        hk_sync_xfer_match(cmd, 0x0, 0x1000, NULL) == any &&
        hk_sync_xfer_match(cmd, 0x14000, 0x14001, NULL) == any &&
        hk_sync_xfer_match_all(cmd, NULL) == any);

   /* Ordering latest clears bounds and xfer_latest_cs back to empty. */
   hk_sync_order_xfer(cmd, any);
   T("xfer full forget resets bounds to empty",
     cmd->sync.xfer_write_count == 0 && cmd->sync.xfer_any == NULL &&
        cmd->sync.xfer_min_lo == 0 && cmd->sync.xfer_max_hi == 0 &&
        cmd->sync.xfer_latest_cs == NULL);

   /* Merging / forgetting streams updates xfer_latest_cs and bounds:
    * 1) forgetting a non-first stream moves its notes onto its predecessor;
    * 2) forgetting the first stream drops all notes and resets bounds. */
   struct hk_cs *m1 = xfer_write(cmd, 0x40000, 0x50000, false);
   struct hk_cs *m2 = xfer_write(cmd, 0x60000, 0x70000, false);
   T("xfer before merge", cmd->sync.xfer_latest_cs == m2 &&
                             cmd->sync.xfer_min_lo == 0x40000 &&
                             cmd->sync.xfer_max_hi == 0x70000);
   hk_sync_merge(cmd, m1, m2);
   T("xfer after merge updates latest to m1",
     cmd->sync.xfer_latest_cs == m1 && cmd->sync.xfer_min_lo == 0x40000 &&
        cmd->sync.xfer_max_hi == 0x70000);
   hk_sync_forget_stream(cmd, m1);
   T("xfer after forget moves latest to predecessor",
     cmd->sync.xfer_write_count == 2 && cmd->sync.xfer_latest_cs == any &&
        cmd->sync.xfer_min_lo == 0x40000 && cmd->sync.xfer_max_hi == 0x70000);

   struct hk_cmd_buffer *fresh = new_cmd();
   struct hk_cs *f1 = xfer_write(fresh, 0x40000, 0x50000, false);
   struct hk_cs *f2 = xfer_write(fresh, 0x60000, 0x70000, false);
   hk_sync_merge(fresh, f1, f2);
   hk_sync_forget_stream(fresh, f1);
   T("xfer after forgetting first stream resets bounds",
     fresh->sync.xfer_write_count == 0 && fresh->sync.xfer_min_lo == 0 &&
        fresh->sync.xfer_max_hi == 0 && fresh->sync.xfer_latest_cs == NULL);
}

static void
test_multiview_layer_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *first = render_pass(cmd, image, 1, false);
   struct hk_cs *sparse = render_pass(cmd, image, 2, true);
   T("sparse layer store waits on full XY layer0 clear",
     sparse->sync.dep[HK_SYNC_VDM].cut == first);
   T("sparse layer store vertex half waits on the clear too",
     sparse->sync.dep_ta[HK_SYNC_VDM].cut == first);
   struct hk_queue *queue = new_queue(true);
   T("multiview same command buffer submit", submit(queue, cmd));
   T("layer preservation resolves to exact earlier render",
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == first->sync.resolved.index &&
     sparse->sync.resolved.barrier_ta[HK_SYNC_VDM] == first->sync.resolved.index);

   cmd = new_cmd();
   first = render_pass(cmd, image, 2, false);
   struct hk_cs *whole = render_pass(cmd, image, 2, false);
   T("complete layer writes do not add a tile dependency",
     !whole->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *different = render_pass(cmd, (void *)0x5678, 2, true);
   T("different attachment does not add a layer dependency",
     !different->sync.dep[HK_SYNC_VDM].cut);

   queue = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   first = render_pass(a, image, 1, false);
   sparse = render_pass(b, image, 2, true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("multiview across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("across command buffers keeps layer store ordered",
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == first->sync.resolved.index &&
     sparse->sync.resolved.barrier_ta[HK_SYNC_VDM] == first->sync.resolved.index);

   queue = new_queue(true);
   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   sparse = render_pass(b, image, 2, true);
   queue->drm.timeline_value = 1;
   T("multiview first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("multiview later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("across queue submissions waits on prior layer store",
     waits_on_history(sparse, HK_SYNC_VDM, start));
}

/* The empty-render optimizer executes the API clear on the compute engine. */
static struct hk_cs *
compute_clear_pass(struct hk_cmd_buffer *cmd, const void *image,
                   uint32_t base_layer, bool end)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, base_layer, base_layer + 1, 32, 32,
                         (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   struct hk_cs *clear = test_alloc(sizeof(*clear));
   clear->type = HK_CS_CDM;
   clear->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, clear, &cmd->current_cs.cs, true);
   list_addtail(&clear->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_pass_fill(cmd, image, 0, base_layer, base_layer + 1);
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   if (end)
      hk_sync_end_rendering(cmd, false);
   return clear;
}

/* The same over two attachments where every fill dispatch seals its stream
 * (G18G): one compute stream per fill, x first. With fill_y false, y is
 * bound but not cleared and gets no fill. A carrier is a timestamp stream
 * the first fill's creation can flush ahead of it. */
static void
compute_clear_pass2(struct hk_cmd_buffer *cmd, const void *x, const void *y,
                    bool fill_y, struct hk_cs **carrier, struct hk_cs *fills[2])
{
   const void *images[] = {x, y};
   hk_sync_begin_rendering(cmd, false);
   for (unsigned i = 0; i < 2; ++i)
      hk_sync_pass_footprint(cmd, images[i], 0, 0, 1, 32, 32,
                             (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   if (carrier) {
      *carrier = test_alloc(sizeof(**carrier));
      (*carrier)->type = HK_CS_CDM;
      (*carrier)->stats.cmds = 1;
      cmd->sync.kind_override = HK_SYNC_STAMP;
      hk_sync_stream_created(cmd, *carrier, &cmd->current_cs.cs, true);
      list_addtail(&(*carrier)->node, &cmd->control_streams);
   }
   for (unsigned i = 0; i < 2; ++i) {
      fills[i] = NULL;
      if (i && !fill_y)
         continue;
      hk_sync_pass_fill(cmd, images[i], 0, 0, 1);
      fills[i] = test_alloc(sizeof(*fills[i]));
      fills[i]->type = HK_CS_CDM;
      fills[i]->stats.cmds = 1;
      cmd->sync.kind_override = HK_SYNC_GFX;
      hk_sync_stream_created(cmd, fills[i], &cmd->current_cs.cs, true);
      list_addtail(&fills[i]->node, &cmd->control_streams);
   }
   cmd->sync.kind_override = 0;
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);
}

/* A clear-only instance that binds two views of one image at one level: it
 * clears the layers [fill0, fill1) and binds the layers [bound0, bound1)
 * through another view without clearing them. One fill. */
static struct hk_cs *
compute_clear_pass_views(struct hk_cmd_buffer *cmd, const void *image,
                         uint32_t fill0, uint32_t fill1, uint32_t bound0,
                         uint32_t bound1, bool bound_load)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, fill0, fill1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprint(cmd, image, 0, bound0, bound1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, bound_load);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   hk_sync_pass_fill(cmd, image, 0, fill0, fill1);
   struct hk_cs *fill = test_alloc(sizeof(*fill));
   fill->type = HK_CS_CDM;
   fill->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, fill, &cmd->current_cs.cs, true);
   list_addtail(&fill->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);
   return fill;
}

/* A pass that writes the layers [layer0, layer1) of an image whole. */
static struct hk_cs *
render_layers(struct hk_cmd_buffer *cmd, const void *image, uint32_t layer0,
              uint32_t layer1)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, layer0, layer1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

/* An empty suspended instance whose render was replaced by a compute clear:
 * the resuming instance continues the same render pass and loads what the
 * clear wrote, whatever its footprint. */
static void
test_resume_after_compute_clear(void)
{
   const void *image = (void *)0x4321;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, false);
   hk_sync_end_rendering(cmd, true);
   hk_sync_begin_rendering(cmd, true);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *resumed = add(cmd, false);
   T("resumed instance waits on the suspended instance's compute clear",
     resumed->sync.dep[HK_SYNC_CDM].cut == clear);
   struct hk_cs *next = add(cmd, false);
   T("later streams of the resumed instance chain on it",
     next->sync.dep[HK_SYNC_VDM].cut == resumed);
   hk_sync_end_rendering(cmd, false);
   T("resume after compute clear submit", submit(new_queue(true), cmd));
   T("resumed instance resolves to the clear's compute prefix",
     resumed->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index);

   /* A new instance is not a continuation: a whole-tile pass keeps
    * overlapping the earlier one. */
   cmd = new_cmd();
   compute_clear_pass(cmd, image, 0, true);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *fresh = add(cmd, false);
   T("a new instance does not wait as a continuation",
     fresh->sync.dep[HK_SYNC_CDM].cut == NULL);
   hk_sync_end_rendering(cmd, false);

   /* Resumed in a later command buffer: earlier graphics work on both
    * subqueues may have produced the attachments. */
   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, true);
   resumed = add(cmd, false);
   T("cross-buffer resume waits on earlier graphics on both subqueues",
     (resumed->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX) &&
        (resumed->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_GFX));
   hk_sync_end_rendering(cmd, false);
}

static void
test_loaded_color_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *load = render_pass(cmd, image, 1, true);
   T("full-area color load waits on its compute clear",
     load->sync.dep[HK_SYNC_CDM].cut == clear &&
     !load->sync.dep[HK_SYNC_VDM].cut);
   struct hk_queue *queue = new_queue(true);
   T("loaded color submit", submit(queue, cmd));
   T("loaded color names the exact compute producer",
     load->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *other = render_pass(cmd, (void *)0x5678, 1, true);
   T("unrelated loaded image remains independent",
     !other->sync.dep[HK_SYNC_CDM].cut &&
     !other->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *overwrite = render_pass(cmd, image, 1, false);
   T("complete clear or discard still lands after its compute clear",
     overwrite->sync.dep[HK_SYNC_CDM].cut == clear &&
     !overwrite->sync.dep[HK_SYNC_VDM].cut);

   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   load = render_pass(b, image, 1, true);
   queue = new_queue(true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("loaded color across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("loaded color across command buffers retains compute clear",
     load->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   load = render_pass(b, (void *)0x5678, 1, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("unrelated color across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("unrelated color across command buffers stays independent",
     load->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 1, true);
   load = render_pass(cmd, image, 1, true);
   T("loaded layer zero does not wait on disjoint layer one",
     !load->sync.dep[HK_SYNC_CDM].cut);
   load = render_pass(cmd, image, 2, true);
   T("loaded layer range waits on overlapping compute clear",
     load->sync.dep[HK_SYNC_CDM].cut == clear);

   a = new_cmd(); b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   load = render_pass(b, image, 1, true);
   queue = new_queue(true);
   queue->drm.timeline_value = 1;
   T("loaded color producer submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("loaded color consumer submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("loaded color waits on prior compute history",
     waits_on_history(load, HK_SYNC_CDM, start) &&
     waits_on_nothing(load, HK_SYNC_VDM));
}

static void
test_compute_clear_layer_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *sparse = render_pass(cmd, image, 2, true);
   T("sparse layer store waits on compute replacement clear",
     sparse->sync.dep[HK_SYNC_CDM].cut == clear);
   T("compute replacement does not fabricate render dependency",
     sparse->sync.dep[HK_SYNC_VDM].cut == NULL);
   struct hk_queue *queue = new_queue(true);
   T("compute clear same command buffer submit", submit(queue, cmd));
   T("compute clear resolves to correct engine prefix",
     sparse->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   queue = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   sparse = render_pass(b, image, 2, true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("compute clear across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("across command buffers names compute not render engine",
     sparse->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   queue = new_queue(true);
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   sparse = render_pass(b, image, 2, true);
   queue->drm.timeline_value = 1;
   T("compute clear first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("compute clear later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("prior compute clear hazard names only compute history",
     waits_on_history(sparse, HK_SYNC_CDM, start) &&
     waits_on_nothing(sparse, HK_SYNC_VDM));
   T("completed prior clear submission", hk_sync_resolve_submit(
      queue, single, 1, false, false, 1, NULL));
   T("completed prior clear has no remaining hazard",
     waits_on_nothing(sparse, HK_SYNC_CDM));

   /* Separate API layers are written on separate engines; preserving both
    * needs both producers, not just whichever has the larger sequence. */
   cmd = new_cmd();
   struct hk_cs *graphics = render_pass(cmd, image, 1, false);
   clear = compute_clear_pass(cmd, image, 1, true);
   sparse = render_pass(cmd, image, 3, true);
   T("sparse third layer waits on both physical producers",
     sparse->sync.dep[HK_SYNC_VDM].cut == graphics &&
     sparse->sync.dep[HK_SYNC_CDM].cut == clear);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 0, false);
   struct hk_cs *continued = test_alloc(sizeof(*continued));
   continued->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, continued, &cmd->current_cs.gfx, false);
   list_addtail(&continued->node, &cmd->control_streams);
   T("render continuation waits on replaced clear",
     continued->sync.dep[HK_SYNC_CDM].cut == clear);
   hk_sync_end_rendering(cmd, false);
}

/* A clear done as a compute fill and a render that writes the same tiles
 * whole. Neither reads what the other wrote, but both write the same memory
 * and no ring holds both: the later one waits for the earlier one, whichever
 * it is, or the earlier write lands last. */
static void
test_compute_clear_complete_writes(void)
{
   const void *image = (void *)0x2468;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *write = render_pass(cmd, image, 1, false);
   T("complete write waits on an earlier compute clear of its tiles",
     write->sync.dep[HK_SYNC_CDM].cut == clear &&
     write->sync.dep_ta[HK_SYNC_CDM].cut == clear &&
     !write->sync.dep[HK_SYNC_VDM].cut);
   struct hk_queue *queue = new_queue(true);
   T("complete write after compute clear submit", submit(queue, cmd));
   T("complete write names the compute clear in both halves",
     write->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        clear->sync.resolved.index &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   compute_clear_pass(cmd, image, 1, true);
   write = render_pass(cmd, image, 1, false);
   T("complete write of another layer does not wait on the compute clear",
     !write->sync.dep[HK_SYNC_CDM].cut);
   write = render_pass(cmd, (void *)0x1357, 2, false);
   T("complete write of another image does not wait on the compute clear",
     !write->sync.dep[HK_SYNC_CDM].cut);

   cmd = new_cmd();
   write = render_pass(cmd, image, 1, false);
   struct hk_cs *second = render_pass(cmd, image, 1, false);
   T("two complete render writes stay unordered by the driver",
     !second->sync.dep[HK_SYNC_VDM].cut);
   clear = compute_clear_pass(cmd, image, 0, true);
   T("compute clear waits on the earlier complete writes of its tiles",
     clear->sync.dep[HK_SYNC_VDM].cut == second);
   queue = new_queue(true);
   T("compute clear after complete write submit", submit(queue, cmd));
   T("compute clear names the earlier render",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == second->sync.resolved.index);

   cmd = new_cmd();
   render_pass(cmd, image, 1, false);
   clear = compute_clear_pass(cmd, image, 1, true);
   T("compute clear of another layer does not wait on the render",
     !clear->sync.dep[HK_SYNC_VDM].cut);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   write = render_pass(b, image, 1, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("compute clear then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the compute clear",
     write->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        clear->sync.resolved.index &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   a = new_cmd(); b = new_cmd();
   write = render_pass(a, image, 1, false);
   clear = compute_clear_pass(b, image, 0, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("complete write then compute clear across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("compute clear in a later command buffer names the render",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 1, true);
   write = render_pass(b, image, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("disjoint layers across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("disjoint layers across command buffers stay independent",
     write->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

   /* Against an earlier submission that may still run, both ways, with the
    * precise eviction rule the driver uses. */
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   write = render_pass(b, image, 1, false);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("compute clear first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("complete write later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("complete write waits on the running compute clear",
     waits_on_history(write, HK_SYNC_CDM, start) &&
     waits_on_nothing(write, HK_SYNC_VDM));

   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   clear = compute_clear_pass(b, image, 0, true);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   single[0] = b;
   start = queue->sync.submitted[HK_SYNC_VDM];
   T("compute clear later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("compute clear waits on the running complete write",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     clear->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
}

/* A clear-only instance done as several compute streams: the first fill
 * holds the waits on the earlier writers of every filled attachment, the
 * others follow it, and a later writer that waits on the last one waits on
 * them all. */
static void
test_compute_clear_fill_streams(void)
{
   const void *x = (void *)0x3690, *y = (void *)0x3691;
   struct hk_cs *fills[2], *carrier;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *write = render_pass(cmd, x, 1, false);
   compute_clear_pass2(cmd, x, y, true, &carrier, fills);
   T("first of two fills waits on the earlier complete write",
     fills[0]->sync.dep[HK_SYNC_VDM].cut == write);
   T("second fill follows the first",
     fills[1]->sync.dep[HK_SYNC_CDM].cut == fills[0]);
   T("a timestamp carrier ahead of the fills is not one of them",
     !carrier->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *later = render_pass(cmd, x, 1, false);
   T("complete write after two fills waits on the last, and so on both",
     later->sync.dep[HK_SYNC_CDM].cut == fills[1] &&
     later->sync.dep_ta[HK_SYNC_CDM].cut == fills[1]);
   struct hk_queue *queue = new_queue(true);
   T("two fills submit", submit(queue, cmd));
   T("first of two fills names the earlier render",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] ==
        write->sync.resolved.index);
   T("second fill names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   cmd = new_cmd();
   write = render_pass(cmd, y, 1, false);
   compute_clear_pass2(cmd, x, y, true, NULL, fills);
   T("an earlier write of the second attachment holds back the first fill",
     fills[0]->sync.dep[HK_SYNC_VDM].cut == write &&
     fills[1]->sync.dep[HK_SYNC_CDM].cut == fills[0]);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   write = render_pass(a, x, 1, false);
   compute_clear_pass2(b, x, y, true, NULL, fills);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("complete write then two fills across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("first of two fills in a later command buffer names the render",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] ==
        write->sync.resolved.index);
   T("second fill in a later command buffer names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass2(a, x, y, true, NULL, fills);
   write = render_pass(b, x, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("two fills then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the last fill",
     write->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[1]->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        fills[1]->sync.resolved.index);

   /* Against an earlier submission that may still run. */
   a = new_cmd(); b = new_cmd();
   render_pass(a, x, 1, false);
   compute_clear_pass2(b, x, y, true, NULL, fills);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write before two fills queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("two fills later queue submission", submit(queue, b));
   T("first of two fills waits on the running complete write",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     fills[0]->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
   T("second fill still names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   /* Only what a fill writes is ordered like this: an attachment the
    * instance binds without clearing keeps the rule for renders. */
   cmd = new_cmd();
   compute_clear_pass2(cmd, x, y, false, NULL, fills);
   write = render_pass(cmd, y, 1, false);
   T("complete write of an attachment the fill does not write does not wait",
     !write->sync.dep[HK_SYNC_CDM].cut);
   write = render_pass(cmd, x, 1, false);
   T("complete write of the filled attachment waits",
     write->sync.dep[HK_SYNC_CDM].cut == fills[0]);

   /* Two fills of the same tiles, in a command buffer, across command
    * buffers and across submissions. */
   const void *image = (void *)0x3692;
   cmd = new_cmd();
   struct hk_cs *one = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *two = compute_clear_pass(cmd, image, 0, true);
   T("a fill waits on an earlier fill of its tiles",
     two->sync.dep[HK_SYNC_CDM].cut == one);
   a = new_cmd(); b = new_cmd();
   one = compute_clear_pass(a, image, 0, true);
   two = compute_clear_pass(b, image, 0, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("fill then fill across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("a fill in a later command buffer names the earlier fill",
     two->sync.resolved.barrier[HK_SYNC_CDM] == one->sync.resolved.index);
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   two = compute_clear_pass(b, image, 0, true);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("fill first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   start = queue->sync.submitted[HK_SYNC_CDM];
   T("fill later queue submission", submit(queue, b));
   T("a fill waits on the running earlier fill",
     two->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     two->sync.resolved.prior[HK_SYNC_CDM] == start && start != 0);

   /* Where a pass that loads whole tiles waits in its fragment half alone
    * (hk_sync_queue::load_hazard_frag), a fill still waits whole on the
    * earlier render: it has no fragment half. */
   for (unsigned exact = 0; exact < 2; ++exact) {
      cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = true;
      write = render_pass(cmd, image, 1, false);
      one = compute_clear_pass(cmd, image, 0, true);
      T("fill waits whole on the earlier render (fragment-only loads)",
        one->sync.dep[HK_SYNC_VDM].cut == write);
      later = render_pass(cmd, image, 1, false);
      T("complete write waits whole on the fill (fragment-only loads)",
        later->sync.dep[HK_SYNC_CDM].cut == one &&
        later->sync.dep_ta[HK_SYNC_CDM].cut == one);

      a = new_cmd(); b = new_cmd();
      hk_cmd_buffer_device(a)->load_hazard_frag = true;
      hk_cmd_buffer_device(b)->load_hazard_frag = true;
      write = render_pass(a, image, 1, false);
      one = compute_clear_pass(b, image, 0, true);
      pair[0] = a; pair[1] = b;
      queue = new_queue(exact);
      queue->sync.precise_tile_evictions = true;
      queue->sync.load_hazard_frag = true;
      T("render then fill across command buffers submit (fragment-only loads)",
        hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
      T("fill in a later command buffer names the render (fragment-only loads)",
        one->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

      a = new_cmd(); b = new_cmd();
      hk_cmd_buffer_device(a)->load_hazard_frag = true;
      hk_cmd_buffer_device(b)->load_hazard_frag = true;
      render_pass(a, image, 1, false);
      one = compute_clear_pass(b, image, 0, true);
      queue = new_queue(exact);
      queue->sync.precise_tile_evictions = true;
      queue->sync.load_hazard_frag = true;
      queue->drm.timeline_value = 1;
      T("render first queue submission (fragment-only loads)",
        submit(queue, a));
      queue->drm.timeline_value = 2;
      start = queue->sync.submitted[HK_SYNC_VDM];
      T("fill later queue submission (fragment-only loads)", submit(queue, b));
      if (exact) {
         T("fill waits on the running render (fragment-only loads)",
           one->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
      } else {
         T("fill waits on earlier ioctls (fragment-only loads)",
           one->sync.resolved.barrier[HK_SYNC_VDM] == 0);
      }
   }
}

/* Two views of one array image bound in a clear-only instance, one cleared
 * and one not: only the layers the fill writes are ordered like a fill. The
 * other layers keep the rule for renders, so a complete write of them and
 * the fill do not wait for each other. */
static void
test_compute_clear_fill_layers(void)
{
   const void *image = (void *)0x3694;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *other = render_layers(cmd, image, 1, 2);
   struct hk_cs *fill =
      compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 does not wait on a complete write of bound layer 1",
     !fill->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *write = render_layers(cmd, image, 1, 2);
   T("complete write of bound layer 1 does not wait on the fill of layer 0",
     !write->sync.dep[HK_SYNC_CDM].cut && !write->sync.dep_ta[HK_SYNC_CDM].cut);
   write = render_layers(cmd, image, 0, 1);
   T("complete write of the filled layer waits on the fill",
     write->sync.dep[HK_SYNC_CDM].cut == fill &&
     write->sync.dep_ta[HK_SYNC_CDM].cut == fill);
   (void)other;

   cmd = new_cmd();
   other = render_layers(cmd, image, 0, 1);
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 waits on an earlier complete write of layer 0",
     fill->sync.dep[HK_SYNC_VDM].cut == other);

   /* A pass that writes both layers shares the filled one. */
   cmd = new_cmd();
   other = render_layers(cmd, image, 0, 2);
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 waits on an earlier complete write of both layers",
     fill->sync.dep[HK_SYNC_VDM].cut == other);
   write = render_layers(cmd, image, 0, 2);
   T("complete write of both layers waits on the fill of layer 0",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* The cleared view covers the other one: a layered clear of both layers
    * with layer 1 also bound alone, and a fill of the upper layers with the
    * bound view reaching into them. Every footprint names a filled layer. */
   cmd = new_cmd();
   other = render_layers(cmd, image, 1, 2);
   fill = compute_clear_pass_views(cmd, image, 0, 2, 1, 2, false);
   T("layered fill waits on an earlier complete write of its second layer",
     fill->sync.dep[HK_SYNC_VDM].cut == other);
   write = render_layers(cmd, image, 1, 2);
   T("complete write of the second layer waits on the layered fill",
     write->sync.dep[HK_SYNC_CDM].cut == fill);
   cmd = new_cmd();
   fill = compute_clear_pass_views(cmd, image, 1, 3, 0, 2, false);
   write = render_layers(cmd, image, 0, 1);
   T("complete write under a bound view that reaches a filled layer waits",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* A bound layer the instance loads is preserved by it as by any render:
    * a later complete write of it waits for the instance. */
   cmd = new_cmd();
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, true);
   write = render_layers(cmd, image, 1, 2);
   T("complete write of a loaded bound layer waits on the instance",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   fill = compute_clear_pass_views(a, image, 0, 1, 1, 2, false);
   write = render_layers(b, image, 1, 2);
   struct hk_cs *write0 = render_layers(b, image, 0, 1);
   struct hk_cmd_buffer *pair[] = {a, b};
   struct hk_queue *queue = new_queue(true);
   T("fill of layer 0 then writes across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write of bound layer 1 in a later command buffer stays free",
     write->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
   T("complete write of layer 0 in a later command buffer names the fill",
     write0->sync.resolved.barrier[HK_SYNC_CDM] == fill->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   render_layers(a, image, 1, 2);
   fill = compute_clear_pass_views(b, image, 0, 1, 1, 2, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("write of layer 1 then fill of layer 0 across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("fill of layer 0 in a later command buffer does not name the render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   /* Against an earlier submission that may still run, both ways. */
   a = new_cmd(); b = new_cmd();
   compute_clear_pass_views(a, image, 0, 1, 1, 2, false);
   write = render_layers(b, image, 1, 2);
   write0 = render_layers(b, image, 0, 1);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("fill of layer 0 first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("writes later queue submission", submit(queue, b));
   T("complete write of bound layer 1 does not wait on the running fill",
     waits_on_nothing(write, HK_SYNC_CDM));
   T("complete write of layer 0 waits on the running fill",
     waits_on_history(write0, HK_SYNC_CDM, start));

   a = new_cmd(); b = new_cmd();
   render_layers(a, image, 1, 2);
   fill = compute_clear_pass_views(b, image, 0, 1, 1, 2, false);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("write of layer 1 first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   T("fill of layer 0 later queue submission", submit(queue, b));
   T("fill of layer 0 does not wait on the running write of layer 1",
     waits_on_nothing(fill, HK_SYNC_VDM));
}

/* A whole-image clear-only instance whose clear is deferred: its render is
 * dropped when the instance ends, and when nothing takes the clear it is
 * recorded as a compute fill later, outside any instance, followed by the
 * barrier that orders later work after it. */
static struct hk_cs *
deferred_clear_fill(struct hk_cmd_buffer *cmd, const void *image)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);

   const struct list_head *after = cmd->control_streams.prev;
   struct hk_cs *fill = test_alloc(sizeof(*fill));
   fill->type = HK_CS_CDM;
   fill->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, fill, &cmd->current_cs.cs, true);
   list_addtail(&fill->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_flushed_fill(cmd, after, image, 32, 32);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_ALL);
   return fill;
}

/* Such a fill is a compute write of tiles earlier instances wrote: it waits
 * for them like a fill recorded inside its instance, complete writes
 * included. */
static void
test_deferred_clear_fill(void)
{
   const void *image = (void *)0x5791;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *write = render_pass(cmd, image, 1, false);
   struct hk_cs *fill = deferred_clear_fill(cmd, image);
   T("deferred fill waits on the earlier complete write of its image",
     fill->sync.dep[HK_SYNC_VDM].cut == write);
   struct hk_cs *later = render_pass(cmd, image, 1, false);
   T("complete write after a deferred fill waits on it",
     later->sync.dep[HK_SYNC_CDM].cut == fill &&
     later->sync.dep_ta[HK_SYNC_CDM].cut == fill);
   struct hk_queue *queue = new_queue(true);
   T("deferred fill submit", submit(queue, cmd));
   T("deferred fill names the earlier render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   cmd = new_cmd();
   render_pass(cmd, (void *)0x5792, 1, false);
   fill = deferred_clear_fill(cmd, image);
   T("deferred fill does not wait on a write of another image",
     !fill->sync.dep[HK_SYNC_VDM].cut);

   cmd = new_cmd();
   fill = deferred_clear_fill(cmd, image);
   T("deferred fill in an empty command buffer waits on nothing in it",
     !fill->sync.dep[HK_SYNC_VDM].cut && !fill->sync.dep[HK_SYNC_CDM].cut);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   write = render_pass(a, image, 1, false);
   fill = deferred_clear_fill(b, image);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("complete write then deferred fill across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("deferred fill in a later command buffer names the render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   fill = deferred_clear_fill(a, image);
   write = render_pass(b, image, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("deferred fill then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the deferred fill",
     write->sync.resolved.barrier[HK_SYNC_CDM] == fill->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        fill->sync.resolved.index);

   /* Against an earlier submission that may still run. */
   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   fill = deferred_clear_fill(b, image);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write before a deferred fill queue submission",
     submit(queue, a));
   queue->drm.timeline_value = 2;
   const uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("deferred fill later queue submission", submit(queue, b));
   T("deferred fill waits on the running complete write",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     fill->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
}

/* XFB counter copies can precede creation of their consuming render stream.
 * A self-dependency between captures must order both physical engines, and
 * must end with the pass rather than turn into a queue-wide requirement. */
static struct hk_cs *
add_slot(struct hk_cmd_buffer *cmd, struct hk_cs **slot, bool compute)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   /* Match the real allocator when software work is introduced after the
    * consuming render has already been opened. */
   if (slot == &cmd->current_cs.pre_gfx && cmd->current_cs.gfx)
      list_addtail(&cs->node, &cmd->current_cs.gfx->node);
   else
      list_addtail(&cs->node, &cmd->control_streams);
   *slot = cs;
   hk_sync_stream_created(cmd, cs, slot, compute);
   return cs;
}

/* A render in a later ioctl of a split submission, with a live tile hazard
 * against an earlier submission and a fragment-only dependency on a render
 * in an earlier ioctl of its own submission. After rebasing its staged
 * packet, its tiling prefix covers the history without naming more than its
 * whole-render prefix (the kernel rejects a tiling prefix past the whole
 * one). */
static void
test_history_tile_hazard_split(void)
{
   const void *image = (void *)0x5151, *other = (void *)0x5252,
              *third = (void *)0x5353;
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   render_pass(a, image, 1, false);
   q->drm.timeline_value = 1;
   T("split history first submission", submit(q, a));

   struct hk_cs *x = render_pass(b, other, 1, false);
   hk_sync_barrier(b, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   struct hk_cs *z = render_pass(b, third, 1, false);
   struct hk_cs *y = render_pass(b, image, 1, true);
   const uint64_t initial[2] = {q->sync.submitted[HK_SYNC_VDM],
                                q->sync.submitted[HK_SYNC_CDM]};
   q->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   T("split history later submission",
     hk_sync_resolve_submit(q, single, 1, false, false, 0, NULL));
   T("split history whole render waits on X and history",
     y->sync.resolved.barrier[HK_SYNC_VDM] == x->sync.resolved.index &&
     y->sync.resolved.prior[HK_SYNC_VDM] == initial[HK_SYNC_VDM]);
   T("split history tiling waits on history alone",
     y->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     y->sync.resolved.prior_ta[HK_SYNC_VDM] == initial[HK_SYNC_VDM]);

   /* Y goes in a later ioctl than X and Z. */
   struct drm_asahi_cmd_render_staged staged = {0};
   staged.render.legacy.legacy.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES;
   staged.render.legacy.prior_vdm = y->sync.resolved.prior[HK_SYNC_VDM];
   staged.render.legacy.prior_cdm = y->sync.resolved.prior[HK_SYNC_CDM];
   staged.stage_prefixes.ta_vdm_barrier = y->sync.resolved.barrier_ta[HK_SYNC_VDM];
   staged.stage_prefixes.ta_prior_vdm = y->sync.resolved.prior_ta[HK_SYNC_VDM];
   staged.stage_prefixes.ta_cdm_barrier = y->sync.resolved.barrier_ta[HK_SYNC_CDM];
   staged.stage_prefixes.ta_prior_cdm = y->sync.resolved.prior_ta[HK_SYNC_CDM];
   struct drm_asahi_cmd_header h = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = sizeof(staged),
      .vdm_barrier = y->sync.resolved.barrier[HK_SYNC_VDM],
      .cdm_barrier = y->sync.resolved.barrier[HK_SYNC_CDM],
   };
   const uint32_t vdm_before = z->sync.resolved.index;
   T("split history rebases",
     hk_drm_rebase_prior(&h, &staged, vdm_before, 0, initial, true));
   const uint64_t base = initial[HK_SYNC_VDM] + vdm_before;
   const uint64_t whole = hk_drm_render_prefix(
      base, h.vdm_barrier, staged.render.legacy.prior_vdm);
   const uint64_t tiling = hk_drm_render_prefix(
      base, staged.stage_prefixes.ta_vdm_barrier,
      staged.stage_prefixes.ta_prior_vdm);
   T("split history tiling covers history", tiling >= initial[HK_SYNC_VDM]);
   T("split history whole covers X",
     whole >= initial[HK_SYNC_VDM] + x->sync.resolved.index);
   T("split history tiling within whole", tiling <= whole);
}

/* A 64x64 pass instance of image over area, loading its attachment or not. */
static struct hk_cs *
load_pass(struct hk_cmd_buffer *cmd, const void *image, bool load,
          VkRect2D area)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 64, 64, area, false, load);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

/* A pass that only loads whole tiles an earlier render stored waits for that
 * render in its fragment half alone when the kernel orders fragment work
 * after the previous render's (hk_sync_queue::load_hazard_frag), in the
 * command buffer, across command buffers and across submissions. Partly
 * covered tiles and compute producers keep both halves. */
static void
test_load_hazard_frag(void)
{
   const VkRect2D full = {{0, 0}, {64, 64}}, part = {{0, 0}, {40, 40}};
   for (unsigned frag = 0; frag < 2; ++frag) {
#define N(s) (frag ? s " (fragment-only)" : s " (both halves)")
      const void *image = (void *)0x7171;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = frag;
      struct hk_cs *a = load_pass(cmd, image, false, full);
      struct hk_cs *b = load_pass(cmd, image, true, full);
      T(N("a loading pass waits for the earlier render"),
        b->sync.dep[HK_SYNC_VDM].cut == a);
      T(N("its tiling waits for it unless only whole tiles are loaded"),
        b->sync.dep_ta[HK_SYNC_VDM].cut == (frag ? NULL : a));
      struct hk_cs *c = load_pass(cmd, image, true, part);
      T(N("a partly covered tile keeps both halves"),
        c->sync.dep[HK_SYNC_VDM].cut == b &&
           c->sync.dep_ta[HK_SYNC_VDM].cut == b);

      /* A clear the empty-render optimizer runs on compute. */
      struct hk_cmd_buffer *k = new_cmd();
      hk_cmd_buffer_device(k)->load_hazard_frag = frag;
      struct hk_cs *clear = compute_clear_pass(k, image, 0, true);
      struct hk_cs *after = load_pass(k, image, true, full);
      T(N("a compute producer keeps both halves"),
        after->sync.dep[HK_SYNC_CDM].cut == clear &&
           after->sync.dep_ta[HK_SYNC_CDM].cut == clear);

      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Across command buffers of one submission. */
         struct hk_queue *q = new_queue(exact);
         q->sync.precise_tile_evictions = true;
         q->sync.load_hazard_frag = frag;
         struct hk_cmd_buffer *x = new_cmd(), *y = new_cmd();
         struct hk_cs *xa = load_pass(x, image, false, full);
         struct hk_cs *yb = load_pass(y, image, true, full);
         struct hk_cmd_buffer *both[] = {x, y};
         T(N("two command buffers resolve"),
           hk_sync_resolve_submit(q, both, 2, false, false, 0, NULL));
         T(N("the loading pass's whole render waits for the earlier one"),
           yb->sync.resolved.barrier[HK_SYNC_VDM] == xa->sync.resolved.index);
         T(N("and its tiling unless only whole tiles are loaded"),
           yb->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              (frag ? DRM_ASAHI_BARRIER_NONE : xa->sync.resolved.index));

         /* Across submissions, the earlier one possibly still running. */
         struct hk_queue *h = new_queue(exact);
         h->sync.precise_tile_evictions = true;
         h->sync.load_hazard_frag = frag;
         struct hk_cmd_buffer *first = new_cmd(), *later = new_cmd();
         load_pass(first, image, false, full);
         h->drm.timeline_value = 1;
         T(N("earlier submission"), submit(h, first));
         struct hk_cs *lb = load_pass(later, image, true, full);
         const uint64_t start = h->sync.submitted[HK_SYNC_VDM];
         h->drm.timeline_value = 2;
         T(N("later submission"), submit(h, later));
         if (exact) {
            T(N("whole render waits for the earlier submission"),
              lb->sync.resolved.prior[HK_SYNC_VDM] == start);
            T(N("tiling too unless only whole tiles are loaded"),
              lb->sync.resolved.prior_ta[HK_SYNC_VDM] == (frag ? 0 : start));
         } else {
            T(N("whole render waits for earlier ioctls"),
              lb->sync.resolved.barrier[HK_SYNC_VDM] == 0);
            T(N("tiling too unless only whole tiles are loaded"),
              lb->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
                 (frag ? DRM_ASAHI_BARRIER_NONE : 0));
         }
      }
#undef N
   }
}

static void
test_pass_software_graphics_dependencies(void)
{
   struct hk_cmd_buffer *local = new_cmd();
   hk_sync_begin_rendering(local, false);
   struct hk_cs *render = add_slot(local, &local->current_cs.gfx, false);
   hk_sync_pass_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   struct hk_cs *pre = add_slot(local, &local->current_cs.pre_gfx, true);
   T("software vertex work does not wait on fragment-only destination",
     !pre->sync.dep[HK_SYNC_VDM].cut);
   T("render still waits on its new pre-graphics producer",
     render->sync.dep[HK_SYNC_CDM].cut == pre);
   hk_sync_end_rendering(local, false);
   struct hk_queue *local_queue = new_queue(true);
   T("local barrier and later software draw resolve without cycle",
     submit(local_queue, local));

   local = new_cmd();
   struct hk_cs *external = add(local, false);
   hk_sync_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   hk_sync_begin_rendering(local, false);
   render = add_slot(local, &local->current_cs.gfx, false);
   hk_sync_pass_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   pre = add_slot(local, &local->current_cs.pre_gfx, true);
   T("pre-graphics producer retains external fragment requirements",
     pre->sync.dep[HK_SYNC_VDM].cut == external);
   T("local requirement does not replace producer's external source",
     pre->sync.dep[HK_SYNC_VDM].cut != render);
   hk_sync_end_rendering(local, false);
   local_queue = new_queue(true);
   T("external and local requirements resolve without cycle",
     submit(local_queue, local));

   struct hk_cmd_buffer *cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *first_pre =
      add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   struct hk_cs *first = add_slot(cmd, &cmd->current_cs.gfx, false);
   T("render consumes pre-graphics stream opened by counter copy",
     first->sync.dep[HK_SYNC_CDM].cut == first_pre &&
     first->sync.dep_ta[HK_SYNC_CDM].cut == first_pre);

   hk_sync_pass_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   /* The API entry point ends both open streams at a memory dependency. */
   cmd->current_cs.gfx = cmd->current_cs.pre_gfx = NULL;
   struct hk_cs *resume = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("resumed software graphics waits for earlier capture on CDM",
     resume->sync.dep[HK_SYNC_CDM].cut == first_pre);
   T("resumed software graphics waits for earlier render on VDM",
     resume->sync.dep[HK_SYNC_VDM].cut == first);
   struct hk_cs *second = add_slot(cmd, &cmd->current_cs.gfx, false);
   T("second render consumes already-open resumed capture",
     second->sync.dep[HK_SYNC_CDM].cut == resume &&
     second->sync.dep_ta[HK_SYNC_CDM].cut == resume);
   hk_sync_end_rendering(cmd, false);
   cmd->current_cs.gfx = cmd->current_cs.pre_gfx = NULL;
   struct hk_cs *outside = add(cmd, false);
   T("self-dependency has no scope after the pass",
     !outside->sync.dep[HK_SYNC_CDM].cut &&
     !outside->sync.dep[HK_SYNC_VDM].cut &&
     !outside->sync.dep[HK_SYNC_CDM].prior &&
     !outside->sync.dep[HK_SYNC_VDM].prior);

   struct hk_queue *queue = new_queue(true);
   T("submit software graphics self-dependency", submit(queue, cmd));
   T("resumed capture resolves exact earlier CDM prefix",
     resume->sync.resolved.barrier[HK_SYNC_CDM] == first_pre->sync.resolved.index);
   T("render resolves exact resumed CDM prefix",
     second->sync.resolved.barrier[HK_SYNC_CDM] == resume->sync.resolved.index);

   cmd = new_cmd();
   add(cmd, true);
   add(cmd, false);
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_barrier(cmd, HK_SYNC_ALL, HK_SYNC_GFX);
   struct hk_cs *unrelated = add(cmd, false);
   T("self-dependency has no source before the pass",
     !unrelated->sync.dep[HK_SYNC_CDM].cut &&
     !unrelated->sync.dep[HK_SYNC_VDM].cut &&
     !unrelated->sync.dep[HK_SYNC_CDM].prior &&
     !unrelated->sync.dep[HK_SYNC_VDM].prior);
   hk_sync_end_rendering(cmd, false);

   cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, (void *)0x1234, 0, false);
   hk_sync_pass_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   struct hk_cs *after_clear = add(cmd, false);
   T("self-dependency follows an empty render replaced by compute clear",
     after_clear->sync.dep[HK_SYNC_CDM].cut == clear &&
     !after_clear->sync.dep[HK_SYNC_VDM].cut);
   hk_sync_end_rendering(cmd, false);
}

/* Kernels without per-command input syncs attach the ioctl's waits to the
 * first command only, so every later command is chained onto it. The first
 * command belongs to the first command buffer that emits a stream: chaining
 * onto a subqueue with no earlier command gives the kernel a barrier it
 * rejects with EINVAL. */
/* G17P, like M5: a dependency from graphics to every stage (Kyty records
 * ALL_COMMANDS -> ALL_COMMANDS for guest flushes) orders the next render's
 * vertex half only after renders that wrote memory other than their
 * attachments; its fragment half waits on everything. Other chips keep the
 * whole dependency for both halves. */
static void
test_g17p_vertex_after_memory_writers(void)
{
   for (unsigned writes = 0; writes < 2; ++writes) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *writer = add(cmd, false);
      hk_sync_note_memory_write(cmd, writer);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *plain = add(cmd, false);
      if (writes)
         hk_sync_note_memory_write(cmd, plain);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *next = add(cmd, false);
      T("G17P fragment half waits on the previous render",
        next->sync.dep[HK_SYNC_VDM].cut == plain);
      T("G17P vertex half waits on the latest memory writer",
        next->sync.dep_ta[HK_SYNC_VDM].cut == (writes ? plain : writer));
      struct hk_queue *queue = new_queue(true);
      T("G17P memory-writer submit", submit(queue, cmd));
      T("G17P resolved vertex half",
        next->sync.resolved.barrier[HK_SYNC_VDM] == 2 &&
        next->sync.resolved.barrier_ta[HK_SYNC_VDM] == (writes ? 2 : 1) &&
        next->sync.resolved.ta_split == !writes);

      /* The requirement carried into a later submission (the second
       * barrier's) narrows the same way. */
      struct hk_cmd_buffer *later = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *carried = add(later, false);
      T("G17P carried submit", submit(queue, later));
      T("G17P carried vertex half",
        carried->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        carried->sync.resolved.prior_ta[HK_SYNC_VDM] == (writes ? 2 : 1));
   }

   /* A render whose attachments can alias other memory writes memory with
    * its loads and stores alone: a draw-less clear or resolve. */
   struct hk_cmd_buffer *clear = timestamp_cmd(AGX_CHIP_G17P, true);
   clear->state.gfx.render.m5_attachments_reach_memory = true;
   struct hk_cs *cleared = add(clear, false);
   clear->state.gfx.render.m5_attachments_reach_memory = false;
   hk_sync_barrier(clear, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *after_clear = add(clear, false);
   T("G17P aliasing attachments without a draw count as a memory writer",
     (cleared->sync.kind & HK_SYNC_GFX_MEM) &&
     after_clear->sync.dep_ta[HK_SYNC_VDM].cut == cleared);

   /* An optimal ALIAS_BIT attachment whose memory has no buffer binding is
    * exempted from HK_SYNC_GFX_MEM while buffer_alias_mem_gen is unchanged,
    * allowing vertex/fragment overlap; if a buffer is later bound to an
    * image-bearing memory (advancing buffer_alias_mem_gen), submit-time
    * resolution upgrades it conservatively and widens intra-CB vertex waits. */
   for (unsigned stale = 0; stale < 2; ++stale) {
      struct hk_cmd_buffer *ac = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *adev = hk_cmd_buffer_device(ac);
      ac->sync.has_alias_image_render = true;
      ac->sync.buffer_alias_mem_gen = adev->buffer_alias_mem_gen;
      ac->state.gfx.render.m5_attachments_alias_image = true;
      struct hk_cs *aliased = add(ac, false);
      ac->state.gfx.render.m5_attachments_alias_image = false;
      hk_sync_barrier(ac, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *after_alias = add(ac, false);
      T("alias-image render skips HK_SYNC_GFX_MEM at record time",
        !(aliased->sync.kind & HK_SYNC_GFX_MEM) &&
        aliased->sync.alias_image_render &&
        after_alias->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      if (stale)
         adev->buffer_alias_mem_gen++;
      struct hk_queue *aq = new_queue(true);
      T("alias-image render submit", submit(aq, ac));
      T("alias-image render submit-time gen check",
        ((aliased->sync.kind & HK_SYNC_GFX_MEM) != 0) == (stale != 0) &&
        after_alias->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        after_alias->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
           (stale ? 1 : DRM_ASAHI_BARRIER_NONE) &&
        after_alias->sync.resolved.ta_split == !stale);
   }

   /* All native AGX3 chips (G15G, G15S, G15C, G16G, and G17P above) share the
    * vertex/fragment split for render-to-render barriers. */
   const enum agx_chip native_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native_chips); ++i) {
      struct hk_cmd_buffer *ncmd = timestamp_cmd(native_chips[i], true);
      struct hk_cs *nwriter = add(ncmd, false);
      hk_sync_note_memory_write(ncmd, nwriter);
      hk_sync_barrier(ncmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *nplain = add(ncmd, false);
      hk_sync_barrier(ncmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *nnext = add(ncmd, false);
      T("native AGX3 fragment half waits on the previous render",
        nnext->sync.dep[HK_SYNC_VDM].cut == nplain);
      T("native AGX3 vertex half waits on the latest memory writer",
        nnext->sync.dep_ta[HK_SYNC_VDM].cut == nwriter);
      struct hk_queue *nqueue = new_queue(true);
      T("native AGX3 memory-writer submit", submit(nqueue, ncmd));
      T("native AGX3 resolved vertex half",
        nnext->sync.resolved.barrier[HK_SYNC_VDM] == 2 &&
        nnext->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1 &&
        nnext->sync.resolved.ta_split);
   }

   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G14G, true);
   struct hk_cs *plain = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *next = add(cmd, false);
   T("AGX2 chips: vertex half keeps the whole dependency",
     next->sync.dep_ta[HK_SYNC_VDM].cut == plain);
}

/* G17P tiling order: a render whose whole prefix holds the latest earlier
 * render may leave a vertex requirement the earlier tiling kicks already
 * covered to the fragment half. Writer W (ordinal 1), plain P (2), reader R
 * (3): P's vertex half needs W, which no tiling kick covered yet; R's needs W
 * too, which P's tiling kick (submitted with its whole prefix) covers. */
static void
test_g17p_tiling_order(void)
{
   T("render prefix of the header barrier",
     hk_drm_render_prefix(10, 2, 0) == 12 &&
     hk_drm_render_prefix(10, 0, 0) == 10 &&
     hk_drm_render_prefix(10, DRM_ASAHI_BARRIER_NONE, 7) == 7 &&
     hk_drm_render_prefix(10, 1, 12) == 12 &&
     hk_drm_render_prefix(10, DRM_ASAHI_BARRIER_NONE, 0) == 0);

   uint64_t cover = 0;
   /* W: no render dependency. */
   T("no render prefix is never fragment-ordered",
     !hk_drm_g17p_tiling_ordered(0, 0, 0, 0, false, &cover) && cover == 0);
   /* P: whole 1, vertex 1. */
   T("vertex half naming an uncovered render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 1, 1, 1, false, &cover));
   T("a render without the flag raises the cover", cover == 1);
   /* R: whole 2, vertex 1. */
   uint64_t c = cover;
   T("vertex half covered by earlier tiling",
     hk_drm_g17p_tiling_ordered(0, 2, 2, 1, false, &c) && c == 1);
   c = cover;
   T("vertex half naming the previous render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 2, 2, 2, false, &c) && c == 2);
   c = cover;
   T("whole prefix without the latest earlier render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 2, 1, 0, false, &c) && c == 1);
   c = cover;
   T("an already flagged render leaves the cover",
     hk_drm_g17p_tiling_ordered(0, 2, 2, 2, true, &c) && c == 1);
   c = 39;
   T("ordinals across submissions",
     hk_drm_g17p_tiling_ordered(40, 0, 40, 39, false, &c) && c == 39 &&
     !hk_drm_g17p_tiling_ordered(40, 0, 40, 40, false, &c) && c == 40);
}

/* Sibling kernel queues: once siblings have run compute work, the primary
 * kernel queue's compute ordinals run ahead of the queue's own (base 20,
 * kernel queue 50). Both prefixes of a split render, the whole one and the
 * tiling half's, are rewritten the same way. */
static void
test_sibling_prefix(void)
{
   const uint64_t base[2] = {10, 20};
   const uint64_t kq_base[2] = {10, 50};
   const uint16_t none[2] = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE};

   bool earlier = false;
   uint64_t whole[2] = {12, 23};
   hk_drm_sibling_prefix(whole, none, base, kq_base, &earlier);
   T("a command of this submission keeps its offset",
     whole[0] == 12 && whole[1] == 53 && !earlier);

   uint64_t tiling[2] = {0, 22};
   hk_drm_sibling_prefix(tiling, none, base, kq_base, &earlier);
   T("the tiling half's prior moves with the whole prior",
     tiling[0] == 0 && tiling[1] == 52 && !earlier);

   uint64_t older[2] = {0, 15};
   hk_drm_sibling_prefix(older, none, base, kq_base, &earlier);
   T("an earlier submission's command names the kernel queue's earlier work",
     older[0] == 0 && older[1] == 50 && earlier);

   earlier = false;
   const uint16_t zero_cdm[2] = {DRM_ASAHI_BARRIER_NONE, 0};
   uint64_t header0[2] = {0, 0};
   hk_drm_sibling_prefix(header0, zero_cdm, base, kq_base, &earlier);
   T("a zero tiling barrier waits for the siblings' work",
     header0[0] == 0 && header0[1] == 0 && earlier);
}

/* G17P image barriers order a render's vertex half only once it draws with a
 * pre-rasterization shader that reads images (HK_SYNC_GFX_IMG). */
static void
test_image_barrier_vertex_class(void)
{
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   };
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
   };
   const VkDependencyInfo image_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image,
   };
   const VkDependencyInfo memory_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   uint16_t src, dst;
   hk_sync_dependency_kinds(&image_dep, true, &src, &dst);
   T("image barrier names the fragment and image classes",
     src == HK_SYNC_GFX && dst == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));
   hk_sync_dependency_kinds(&image_dep, false, &src, &dst);
   T("without the image class an image barrier names graphics",
     dst == HK_SYNC_GFX);
   hk_sync_dependency_kinds(&memory_dep, true, &src, &dst);
   T("memory barrier still names graphics", dst == HK_SYNC_GFX);

   /* One image barrier's scopes, as a driver-performed layout transition
    * takes them (brl_sync_transition_kinds()). */
   const VkImageMemoryBarrier2 compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   src = dst = 0;
   brl_sync_image_barrier_kinds(&image, true, &src, &dst);
   T("one image barrier names its own classes",
     src == HK_SYNC_GFX && dst == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));
   src = dst = 0;
   brl_sync_image_barrier_kinds(&compute, true, &src, &dst);
   T("a compute image barrier from the top names compute only",
     src == 0 && dst == HK_SYNC_COMPUTE);
   brl_sync_image_barrier_kinds(&image, true, &src, &dst);
   T("image barrier scopes accumulate",
     src == HK_SYNC_GFX &&
        dst == (HK_SYNC_COMPUTE | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));

   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *plain = add(cmd, false);
   T("fragment half waits on the image producer",
     plain->sync.dep[HK_SYNC_VDM].cut == producer);
   T("vertex half without image reads does not",
     !plain->sync.dep_ta[HK_SYNC_VDM].cut);
   struct hk_cs *reader = add(cmd, false);
   hk_sync_vertex_images(cmd, reader);
   T("image-reading vertex half waits on the image producer",
     reader->sync.dep_ta[HK_SYNC_VDM].cut == producer);
   struct hk_queue *queue = new_queue(true);
   T("image class submit", submit(queue, cmd));
   T("plain render splits its vertex half off",
     plain->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     plain->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     (plain->sync.resolved.barrier[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE ||
      plain->sync.resolved.prior[HK_SYNC_VDM] != 0));
   T("image-reading render keeps its vertex half ordered",
     reader->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
        reader->sync.resolved.barrier[HK_SYNC_VDM] &&
     reader->sync.resolved.prior_ta[HK_SYNC_VDM] == reader->sync.resolved.prior[HK_SYNC_VDM]);

   /* Carried into a later command buffer of the same submission. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   producer = add(a, false);
   hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   plain = add(b, false);
   reader = add(b, false);
   hk_sync_vertex_images(b, reader);
   queue = new_queue(true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("carried image class submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("carried image class leaves a plain vertex half unordered",
     plain->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     plain->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
   T("carried image class orders an image-reading vertex half",
     reader->sync.resolved.barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE ||
     reader->sync.resolved.prior_ta[HK_SYNC_VDM] != 0);

   /* Pre-graphics work without software pre-rasterization stages skips
    * HK_SYNC_GFX_IMG unless the render pass spills colour attachments and
    * therefore decompresses them in pre_gfx. */
   cmd = new_cmd();
   producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);
   hk_sync_begin_rendering(cmd, false);
   add_slot(cmd, &cmd->current_cs.gfx, false);
   struct hk_cs *pre_plain = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("non-spilling pre-graphics without pre-raster stages skips image class",
     !pre_plain->sync.dep[HK_SYNC_VDM].cut);
   hk_sync_end_rendering(cmd, false);

   cmd = new_cmd();
   producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.tilebuffer.spilled[0] = true;
   add_slot(cmd, &cmd->current_cs.gfx, false);
   struct hk_cs *pre_spill = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("spilling pre-graphics honours image class",
     pre_spill->sync.dep[HK_SYNC_VDM].cut == producer);
   hk_sync_end_rendering(cmd, false);
}

static void
test_depth_only_pre_graphics(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16S, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      for (unsigned separate = 0; separate < 2; separate++) {
         for (unsigned color = 0; color < 2; color++) {
            struct hk_cmd_buffer *a = timestamp_cmd(chips[i], true);
            struct hk_cmd_buffer *b = separate ? timestamp_cmd(chips[i], true) : a;
            struct hk_cs *producer = add(a, false);
            hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

            hk_sync_begin_rendering(b, false);
            b->state.gfx.render.color_att_count = color;
            b->state.gfx.render.depth_att.iview =
               (struct hk_image_view *)(uintptr_t)1;
            struct hk_cs *render = add_slot(b, &b->current_cs.gfx, false);
            struct hk_cs *pre = add_slot(b, &b->current_cs.pre_gfx, true);
            if (!separate) {
               T("the local fragment wait stays off depth-only pre-graphics",
                 pre->sync.dep[HK_SYNC_VDM].cut == (color ? producer : NULL));
            }
            hk_sync_end_rendering(b, false);

            struct hk_queue *queue = new_queue(true);
            struct hk_cmd_buffer *pair[] = {a, b};
            T("depth-only pre-graphics submit resolves",
              hk_sync_resolve_submit(queue, pair, separate ? 2 : 1,
                                     false, false, 0, NULL));
            T("fragment-only dependency does not reach depth-only CDM",
              waits_on_nothing(pre, HK_SYNC_VDM) == !color);
            T("the render keeps the fragment wait and its draw-data producer",
              render->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
              render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);
         }
      }
   }
}

static void
test_vertex_image_bloom(void)
{
   /* Find three distinct keys with pairwise-disjoint 64-bit bloom bits. */
   const uint64_t k_a = UINT64_C(0x100000);
   uint64_t k_b = UINT64_C(0x200000);
   while (hk_sync_image_bloom(k_b) == hk_sync_image_bloom(k_a))
      k_b += 0x10000;
   uint64_t k_c = k_b + 0x10000;
   while (hk_sync_image_bloom(k_c) == hk_sync_image_bloom(k_a) ||
          hk_sync_image_bloom(k_c) == hk_sync_image_bloom(k_b))
      k_c += 0x10000;
   const uint64_t b_a = hk_sync_image_bloom(k_a);
   const uint64_t b_b = hk_sync_image_bloom(k_b);
   const uint64_t b_c = hk_sync_image_bloom(k_c);

   /* In-CB: disjoint attachment vs VS bloom splits TA while fragment waits. */
   struct hk_cmd_buffer *cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_a;
   struct hk_cs *p1 = add(cmd, false);
   hk_sync_end_rendering(cmd, false);

   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_b;
   struct hk_cs *p2 = add(cmd, false);
   hk_sync_end_rendering(cmd, false);

   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);

   /* Disjoint reader (reads C): waits on neither P1 nor P2 in vertex half. */
   struct hk_cs *r_disjoint = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_disjoint, b_c);
   T("in-CB disjoint bloom splits vertex half",
     !r_disjoint->sync.dep_ta[HK_SYNC_VDM].cut &&
     r_disjoint->sync.dep[HK_SYNC_VDM].cut == p2);

   /* Reader of A: waits on P1, not P2. */
   struct hk_cs *r_match_a = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_match_a, b_a);
   T("in-CB bloom waits on matching earlier render only",
     r_match_a->sync.dep_ta[HK_SYNC_VDM].cut == p1 &&
     r_match_a->sync.dep[HK_SYNC_VDM].cut == p2);

   /* Adding a second draw reading B upgrades cut to P2. */
   hk_sync_vertex_images_bloom(cmd, r_match_a, b_b);
   T("in-CB second draw widens bloom cut to P2",
     r_match_a->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   /* Upgrading to unsafe forces full conservative HK_SYNC_GFX_IMG wait. */
   hk_sync_vertex_images(cmd, r_disjoint);
   T("in-CB unsafe upgrade forces full wait",
     r_disjoint->sync.vtx_img_unsafe &&
     r_disjoint->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   /* In-CB HK_SYNC_GFX_MEM producer always orders even disjoint bloom. */
   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_a;
   struct hk_cs *pmem = add(cmd, false);
   hk_sync_note_memory_write(cmd, pmem);
   hk_sync_end_rendering(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_after_mem = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_after_mem, b_c);
   T("in-CB memory-writing render orders disjoint bloom reader",
     r_after_mem->sync.dep_ta[HK_SYNC_VDM].cut == pmem);

   /* Cross-submit with exact_prior: disjoint splits, matching hits exact ordinal. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *s1 = new_cmd();
   hk_sync_begin_rendering(s1, false);
   s1->state.gfx.render.att_bloom = b_a;
   add(s1, false); /* ordinal 1: att A */
   hk_sync_end_rendering(s1, false);
   hk_sync_begin_rendering(s1, false);
   s1->state.gfx.render.att_bloom = b_b;
   add(s1, false); /* ordinal 2: att B */
   hk_sync_end_rendering(s1, false);
   hk_sync_barrier(s1, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("bloom cross-submit producer", submit(q, s1));

   struct hk_cmd_buffer *s2 = new_cmd();
   struct hk_cs *c_disjoint = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_disjoint, b_c);
   struct hk_cs *c_match_a = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_match_a, b_a);
   struct hk_cs *c_zero = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_zero, 0);
   struct hk_cs *c_unsafe = add(s2, false);
   hk_sync_vertex_images(s2, c_unsafe);
   T("bloom cross-submit consumers", submit(q, s2));

   T("cross-submit disjoint bloom skips prior renders on VDM TA",
     c_disjoint->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_disjoint->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     c_disjoint->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
     c_disjoint->sync.resolved.ta_split);
   T("cross-submit matching bloom waits on exact matching ordinal 1, not 2",
     c_match_a->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_match_a->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
     c_match_a->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
     c_match_a->sync.resolved.ta_split);
   T("cross-submit empty bloom (null descriptors) skips prior renders",
     c_zero->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_zero->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     c_zero->sync.resolved.ta_split);
   T("cross-submit unsafe reader waits on full prior ordinal 2",
     c_unsafe->sync.resolved.prior_ta[HK_SYNC_VDM] == 2 &&
     !c_unsafe->sync.resolved.ta_split);

   /* Cross-submit ring eviction stays conservative at evicted ordinal. */
   struct hk_queue *qe = new_queue(true);
   struct hk_cmd_buffer *se = new_cmd();
   for (unsigned i = 0; i < HK_SYNC_RECENT_VDM_ATT + 4; ++i) {
      hk_sync_begin_rendering(se, false);
      se->state.gfx.render.att_bloom = b_a;
      add(se, false);
      hk_sync_end_rendering(se, false);
   }
   hk_sync_barrier(se, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("bloom eviction producer submit", submit(qe, se));
   struct hk_cmd_buffer *sc = new_cmd();
   struct hk_cs *c_ev = add(sc, false);
   hk_sync_vertex_images_bloom(sc, c_ev, b_c);
   T("bloom eviction consumer submit", submit(qe, sc));
   T("cross-submit ring eviction waits conservatively on evicted ordinal",
     c_ev->sync.resolved.prior_ta[HK_SYNC_VDM] == 4 &&
     c_ev->sync.resolved.prior[HK_SYNC_VDM] == HK_SYNC_RECENT_VDM_ATT + 4 &&
     c_ev->sync.resolved.ta_split);

   /* Legacy queue (exact_prior == false) falls back conservatively. */
   struct hk_queue *ql = new_queue(false);
   struct hk_cmd_buffer *la = new_cmd(), *lb = new_cmd();
   hk_sync_begin_rendering(la, false);
   la->state.gfx.render.att_bloom = b_a;
   add(la, false);
   hk_sync_end_rendering(la, false);
   hk_sync_barrier(la, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *lr = add(lb, false);
   hk_sync_vertex_images_bloom(lb, lr, b_c);
   struct hk_cmd_buffer *lpair[] = {la, lb};
   T("legacy bloom submit",
     hk_sync_resolve_submit(ql, lpair, 2, false, false, 0, NULL));
   T("legacy queue keeps conservative vertex wait",
     lr->sync.resolved.barrier_ta[HK_SYNC_VDM] == lr->sync.resolved.barrier[HK_SYNC_VDM] &&
     lr->sync.resolved.barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);
}

/* Dropped ring entries are told apart by subqueue: a dropped whole-tile
 * render footprint keeps a whole-tile loading pass fragment-only under
 * load_hazard_frag, like a live one; dropped partial-tile render footprints
 * and dropped compute footprints keep both halves. */
static void
test_evicted_footprint_subqueues(void)
{
   static_assert(HK_SYNC_RECENT_FOOTPRINTS == 512, "ring size");
   const VkRect2D full = {{0, 0}, {64, 64}}, part = {{0, 0}, {40, 40}};
   const void *image = (void *)0x7272, *other = (void *)0x7373;
   for (unsigned frag = 0; frag < 2; ++frag) {
      for (unsigned partial = 0; partial < 2; ++partial) {
#define N(s) (frag ? (partial ? s " (frag, partial evicted)" : s " (frag, whole evicted)") \
                   : (partial ? s " (both, partial evicted)" : s " (both, whole evicted)"))
         struct hk_queue *h = new_queue(true);
         h->sync.load_hazard_frag = frag;
         struct hk_cmd_buffer *w = new_cmd(), *o = new_cmd();
         load_pass(w, image, true, partial ? part : full);
         load_pass(o, other, true, full);
         bool ok = true;
         uint64_t t = 0;
         for (unsigned i = 0; i < 8; ++i) {
            h->drm.timeline_value = ++t;
            ok &= submit(h, w);
         }
         /* Push every footprint of image out of the ring. */
         for (unsigned i = 0; i < HK_SYNC_RECENT_FOOTPRINTS; ++i) {
            h->drm.timeline_value = ++t;
            ok &= submit(h, o);
         }
         T(N("eviction fill resolves"), ok);
         T(N("dropped render footprints tracked per subqueue"),
           h->sync.evicted_vdm == h->sync.evicted && h->sync.evicted_cdm == 0 &&
              (h->sync.evicted_vdm_partial != 0) == (partial != 0));
         struct hk_cmd_buffer *later = new_cmd();
         struct hk_cs *lb = load_pass(later, image, true, full);
         const uint64_t start = h->sync.submitted[HK_SYNC_VDM];
         h->drm.timeline_value = ++t;
         T(N("loading pass after eviction resolves"), submit(h, later));
         T(N("whole render waits on the possibly running history"),
           lb->sync.resolved.prior[HK_SYNC_VDM] == start);
         T(N("tiling waits only for dropped partial tiles or without the "
             "kernel guarantee"),
           lb->sync.resolved.prior_ta[HK_SYNC_VDM] ==
              ((frag && !partial) ? 0 : start));
         struct hk_cmd_buffer *later_part = new_cmd();
         struct hk_cs *lp = load_pass(later_part, image, true, part);
         const uint64_t start_p = h->sync.submitted[HK_SYNC_VDM];
         h->drm.timeline_value = ++t;
         T(N("partly covered pass after eviction resolves"),
           submit(h, later_part));
         T(N("a partly covered pass keeps both halves on dropped entries"),
           lp->sync.resolved.prior[HK_SYNC_VDM] == start_p &&
              lp->sync.resolved.prior_ta[HK_SYNC_VDM] == start_p);
#undef N
      }
   }

   /* recent_conflict() on hand-built eviction state, fast path against the
    * reference scan. The one live entry names another image, so the probe
    * also takes the early bloom rejection. */
   struct hk_sync_queue *q = test_alloc(sizeof(*q));
   q->recent[0] = (struct hk_sync_recent){
      .fp = {.image = other, .preserve = true, .layer1 = 1},
      .point = 30,
      .sq = HK_SYNC_VDM,
   };
   q->recent_count = 1;
   q->recent_next = 1;
   q->recent_max = 30;
   q->recent_last_point = 30;
   struct hk_sync_footprint whole = {.image = image, .preserve = true,
                                     .layer1 = 1, .cx1 = 1, .cy1 = 1};
   struct hk_sync_footprint partly = whole;
   partly.partial = true;
   const uint8_t vdm = BITFIELD_BIT(HK_SYNC_VDM), cdm = BITFIELD_BIT(HK_SYNC_CDM);
   uint8_t eng, fo;

   q->load_hazard_frag = true;
   q->evicted = q->evicted_vdm = 25;
   T("dropped whole render footprint: fragment-only",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == vdm && fo == vdm);
   T("dropped render footprint: partly covered probe keeps both halves",
     hk_sync_test_recent_conflict_parity(q, &partly, 20, &eng, &fo) &&
        eng == vdm && fo == 0);
   T("dropped render footprint retired: no conflict",
     hk_sync_test_recent_conflict_parity(q, &whole, 25, &eng, &fo) &&
        eng == 0 && fo == 0);
   q->evicted_vdm_partial = 22;
   T("dropped partial render footprint keeps both halves",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == vdm && fo == 0);
   T("retired partial drop leaves the later whole drop fragment-only",
     hk_sync_test_recent_conflict_parity(q, &whole, 22, &eng, &fo) &&
        eng == vdm && fo == vdm);
   q->evicted_vdm_partial = 0;
   q->load_hazard_frag = false;
   T("without the kernel guarantee a dropped render keeps both halves",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == vdm && fo == 0);
   q->load_hazard_frag = true;
   q->evicted_vdm = 0;
   q->evicted_cdm = 25;
   T("dropped compute footprint orders both halves on compute only",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == cdm && fo == 0);
   q->evicted_vdm = 25;
   T("dropped footprints on both subqueues",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == (vdm | cdm) && fo == vdm);
   q->evicted_vdm = q->evicted_cdm = 0;
   T("evicted without a subqueue fails closed",
     hk_sync_test_recent_conflict_parity(q, &whole, 20, &eng, &fo) &&
        eng == BITFIELD_MASK(HK_SYNC_NUM_SQ) && fo == 0);
}

/* Identities of the images of test_vertex_image_excl(), never dereferenced. */
static const char excl_img_a, excl_img_b;

/* The pass instance's attachment lists: writes w0/w1 (layers [0, w_layers)),
 * binds x0/x1 in attachment-only layouts (layers [0, 1)). */
static void
set_render_atts(struct hk_cmd_buffer *cmd, bool exact, const void *w0,
                const void *w1, uint32_t w_layers, uint8_t w_aspects,
                const void *x0, const void *x1, uint8_t x_aspects)
{
   struct hk_rendering_state *r = &cmd->state.gfx.render;
   r->sync_atts_exact = exact;
   r->sync_written_atts.count = 0;
   r->sync_excl_atts.count = 0;
   if (w0)
      hk_sync_att_list_add(&r->sync_written_atts, w0, 0, 0, w_layers,
                           w_aspects);
   if (w1)
      hk_sync_att_list_add(&r->sync_written_atts, w1, 0, 0, w_layers,
                           w_aspects);
   if (x0)
      hk_sync_att_list_add(&r->sync_excl_atts, x0, 0, 0, 1, x_aspects);
   if (x1)
      hk_sync_att_list_add(&r->sync_excl_atts, x1, 0, 0, 1, x_aspects);
}

static struct hk_cs *
att_render(struct hk_cmd_buffer *cmd, const void *w0, uint32_t w_layers,
           uint8_t w_aspects)
{
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, true, w0, NULL, w_layers, w_aspects, NULL, NULL, 0);
   struct hk_cs *cs = add(cmd, false);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

/* A render whose vertex shader reads images through descriptors the driver
 * cannot enumerate, and that binds x0/x1 in attachment-only layouts. */
static struct hk_cs *
excl_reader(struct hk_cmd_buffer *cmd, const void *x0, const void *x1,
            uint8_t x_aspects)
{
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, true, x0, x1, 1, x_aspects, x0, x1, x_aspects);
   struct hk_cs *cs = add(cmd, false);
   hk_sync_vertex_images_readonly(cmd, cs);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static void
test_vertex_image_excl(void)
{
   const void *a = &excl_img_a, *b = &excl_img_b;
   const uint8_t C = HK_SYNC_ATT_COLOR;

   /* List helpers. */
   {
      struct hk_sync_att_list w = {0}, x = {0};
      hk_sync_att_list_add(&w, a, 0, 0, 2, HK_SYNC_ATT_DEPTH | HK_SYNC_ATT_STENCIL);
      hk_sync_att_list_add(&x, a, 0, 0, 4, HK_SYNC_ATT_DEPTH);
      T("excl: a written aspect outside the exclusion is not covered",
        !hk_sync_atts_covered_by(&w, &x));
      hk_sync_att_list_add(&x, a, 0, 0, 4, HK_SYNC_ATT_STENCIL);
      T("excl: aspects of one range accumulate", x.count == 1 &&
        hk_sync_atts_covered_by(&w, &x));
      struct hk_sync_att_list y = {0};
      hk_sync_att_list_add(&y, a, 0, 1, 4, HK_SYNC_ATT_DEPTH | HK_SYNC_ATT_STENCIL);
      T("excl: a written layer outside the exclusion is not covered",
        !hk_sync_atts_covered_by(&w, &y));
      struct hk_sync_att_list z = {0};
      hk_sync_att_list_add(&z, a, 1, 0, 4, HK_SYNC_ATT_DEPTH | HK_SYNC_ATT_STENCIL);
      T("excl: another level is not covered", !hk_sync_atts_covered_by(&w, &z));
      struct hk_sync_att_list empty = {0};
      T("excl: an empty exclusion covers nothing",
        !hk_sync_atts_covered_by(&empty, &empty));
      T("excl: a render writing nothing is covered by any exclusion",
        hk_sync_atts_covered_by(&empty, &x));
      struct hk_sync_att_list i = x;
      T("excl: intersection with a superset keeps the list",
        !hk_sync_att_list_intersect(&i, &x) && i.count == 1);
      T("excl: intersection with a partial cover drops the entry",
        hk_sync_att_list_intersect(&i, &y) && i.count == 0);
      struct hk_sync_att_list full = {0};
      bool fits = true;
      for (uintptr_t k = 1; k <= HK_SYNC_MAX_ATT_REFS; ++k)
         fits &= hk_sync_att_list_add(&full, (void *)(k << 4), 0, 0, 1, C);
      T("excl: an overflowing list says so",
        fits && !hk_sync_att_list_add(&full, (void *)0x9990, 0, 0, 1, C));
   }

   /* In-CB: P1 writes A, P2 writes B. */
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *p1 = att_render(cmd, a, 1, C);
   struct hk_cs *p2 = att_render(cmd, b, 1, C);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);

   struct hk_cs *r_ab = excl_reader(cmd, a, b, C);
   T("excl in-CB: renders writing only excluded attachments skip the tiling wait",
     r_ab->sync.vtx_img_unsafe && !r_ab->sync.vtx_img_full &&
        !r_ab->sync.dep_ta[HK_SYNC_VDM].cut &&
        r_ab->sync.dep[HK_SYNC_VDM].cut == p2);
   struct hk_cs *r_a = excl_reader(cmd, a, NULL, C);
   T("excl in-CB: a render writing a non-excluded image keeps the wait",
     r_a->sync.dep_ta[HK_SYNC_VDM].cut == p2 &&
        r_a->sync.dep[HK_SYNC_VDM].cut == p2);
   struct hk_cs *r_b = excl_reader(cmd, b, NULL, C);
   T("excl in-CB: waits on the latest render it may read, not the latest",
     r_b->sync.dep_ta[HK_SYNC_VDM].cut == p1 &&
        r_b->sync.dep[HK_SYNC_VDM].cut == p2);
   hk_sync_vertex_images_bloom(cmd, r_b, 1u);
   T("excl in-CB: an enumerated read keeps the narrowed wait",
     r_b->sync.dep_ta[HK_SYNC_VDM].cut == p1 && !r_b->sync.vtx_img_full);
   hk_sync_vertex_images(cmd, r_b);
   T("excl in-CB: a full wait in the same epoch replaces the narrowed one",
     r_b->sync.vtx_img_full && r_b->sync.dep_ta[HK_SYNC_VDM].cut == p2);
   hk_sync_vertex_images_readonly(cmd, r_b);
   T("excl in-CB: a full wait stays full",
     r_b->sync.vtx_img_full && r_b->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   struct hk_cs *r_none = excl_reader(cmd, NULL, NULL, C);
   T("excl in-CB: no excluded attachment falls back to the full wait",
     r_none->sync.vtx_img_full && r_none->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   /* Producers whose writes are not known by image keep the wait. */
   cmd = new_cmd();
   att_render(cmd, a, 1, C);
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, true, a, NULL, 1, C, NULL, NULL, 0);
   struct hk_cs *pmem = add(cmd, false);
   hk_sync_note_memory_write(cmd, pmem);
   hk_sync_end_rendering(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_mem = excl_reader(cmd, a, b, C);
   T("excl in-CB: a memory-writing render keeps the wait",
     r_mem->sync.dep_ta[HK_SYNC_VDM].cut == pmem);

   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, false, a, NULL, 1, C, NULL, NULL, 0);
   struct hk_cs *pinexact = add(cmd, false);
   hk_sync_end_rendering(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_inexact = excl_reader(cmd, a, b, C);
   T("excl in-CB: a render with an incomplete written list keeps the wait",
     r_inexact->sync.dep_ta[HK_SYNC_VDM].cut == pinexact);

   cmd = new_cmd();
   struct hk_cs *player = att_render(cmd, a, 2, C);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_layer = excl_reader(cmd, a, NULL, C);
   T("excl in-CB: a written layer outside the exclusion keeps the wait",
     r_layer->sync.dep_ta[HK_SYNC_VDM].cut == player);

   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, true, NULL, NULL, 1, C, NULL, NULL, 0);
   struct hk_cs *pout = add(cmd, false);
   pout->sync.atts_exact = false;
   hk_sync_end_rendering(cmd, false);
   struct hk_cs *pnone = add(cmd, false); /* out of pass: unknown writes */
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_out = excl_reader(cmd, a, b, C);
   T("excl in-CB: an out-of-pass render keeps the wait",
     !pnone->sync.atts_exact && r_out->sync.dep_ta[HK_SYNC_VDM].cut == pnone);

   /* Compute producers keep the tiling wait: the images read are unknown. */
   cmd = new_cmd();
   struct hk_cs *cp = add(cmd, true);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_cdm = excl_reader(cmd, a, b, C);
   T("excl in-CB: a compute producer keeps the tiling wait",
     r_cdm->sync.dep_ta[HK_SYNC_CDM].cut == cp &&
        r_cdm->sync.dep[HK_SYNC_CDM].cut == cp);

   /* A continuation narrows the exclusion list and re-derives the wait. */
   cmd = new_cmd();
   att_render(cmd, a, 1, C);
   struct hk_cs *mp2 = att_render(cmd, b, 1, C);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   hk_sync_begin_rendering(cmd, false);
   set_render_atts(cmd, true, a, b, 1, C, a, b, C);
   struct hk_cs *merged = add(cmd, false);
   hk_sync_vertex_images_readonly(cmd, merged);
   hk_sync_end_rendering(cmd, false);
   T("excl merge: the first instance skips both renders",
     !merged->sync.dep_ta[HK_SYNC_VDM].cut);
   /* The continuation instance (hk_m5_pass_merge_begin()). */
   set_render_atts(cmd, true, a, NULL, 1, C, a, NULL, C);
   hk_sync_merge_rendering(cmd, merged);
   hk_sync_end_rendering(cmd, false);
   T("excl merge: the continuation's exclusions intersect",
     merged->sync.excl_atts.count == 1 &&
        merged->sync.excl_atts.refs[0].image == a &&
        merged->sync.written_atts.count == 2 && merged->sync.atts_exact);
   T("excl merge: the continuation re-derives the tiling wait",
     merged->sync.dep_ta[HK_SYNC_VDM].cut == mp2);

   /* Stream merges intersect the lists and keep the narrowed priors only
    * while the proof holds. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_sync_begin_rendering(m, false);
      set_render_atts(m, true, a, NULL, 1, C, a, b, C);
      struct hk_cs *into = add(m, false);
      set_render_atts(m, true, b, NULL, 1, C, b, NULL, C);
      struct hk_cs *from = add(m, false);
      hk_sync_end_rendering(m, false);
      into->sync.vtx_images = into->sync.vtx_img_unsafe = true;
      into->sync.dep_ta_img_prior = HK_SYNC_GFX_IMG;
      hk_sync_merge(m, into, from);
      list_del(&from->node);
      T("excl stream merge: lists union and intersect",
        into->sync.written_atts.count == 2 && into->sync.atts_exact &&
           into->sync.excl_atts.count == 1 &&
           into->sync.excl_atts.refs[0].image == b);
      T("excl stream merge: narrowed prior kept while the proof holds",
        into->sync.dep_ta_img_prior == HK_SYNC_GFX_IMG);
   }

   /* Across submissions (exact priors): P1 writes B, P2 writes A. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *s1 = new_cmd();
   att_render(s1, b, 1, C); /* ordinal 1 */
   att_render(s1, a, 1, C); /* ordinal 2 */
   hk_sync_barrier(s1, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("excl cross-submit: producer", submit(q, s1));
   T("excl cross-submit: ring keeps exact written lists",
     q->sync.recent_vdm_att_count == 2 && q->sync.recent_vdm_att[0].atts_exact &&
        q->sync.recent_vdm_att[0].written_atts.count == 1 &&
        q->sync.recent_vdm_att[0].written_atts.refs[0].image == b);

   struct hk_cmd_buffer *s2 = new_cmd();
   struct hk_cs *c_a = excl_reader(s2, a, NULL, C);
   struct hk_cs *c_ab = excl_reader(s2, a, b, C);
   struct hk_cs *c_none = excl_reader(s2, NULL, NULL, C);
   T("excl cross-submit: consumers", submit(q, s2));
   T("excl cross-submit: waits on the exact ordinal of the non-excluded write",
     c_a->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        c_a->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
        c_a->sync.resolved.prior[HK_SYNC_VDM] == 2 && c_a->sync.resolved.ta_split);
   T("excl cross-submit: every earlier write excluded skips the tiling wait",
     c_ab->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        c_ab->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        c_ab->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        c_ab->sync.resolved.ta_split);
   T("excl cross-submit: no exclusion keeps the full wait",
     c_none->sync.resolved.prior_ta[HK_SYNC_VDM] == 2 &&
        !c_none->sync.resolved.ta_split);

   /* A memory-writing render enters the ring without a written list. */
   struct hk_queue *qm = new_queue(true);
   struct hk_cmd_buffer *s3 = new_cmd();
   hk_sync_begin_rendering(s3, false);
   set_render_atts(s3, true, a, NULL, 1, C, NULL, NULL, 0);
   struct hk_cs *pm = add(s3, false);
   hk_sync_note_memory_write(s3, pm);
   hk_sync_end_rendering(s3, false);
   att_render(s3, a, 1, C);
   hk_sync_barrier(s3, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("excl cross-submit: memory writer producer", submit(qm, s3));
   struct hk_cmd_buffer *s4 = new_cmd();
   struct hk_cs *c_m = excl_reader(s4, a, b, C);
   T("excl cross-submit: memory writer consumer", submit(qm, s4));
   T("excl cross-submit: a memory-writing render keeps the tiling wait",
     !qm->sync.recent_vdm_att[0].atts_exact &&
        c_m->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
        c_m->sync.resolved.prior[HK_SYNC_VDM] == 2);

   /* Legacy queue (no exact priors) keeps the conservative wait. */
   struct hk_queue *ql = new_queue(false);
   struct hk_cmd_buffer *la = new_cmd(), *lb = new_cmd();
   att_render(la, a, 1, C);
   hk_sync_barrier(la, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *lr = excl_reader(lb, a, b, C);
   struct hk_cmd_buffer *lpair[] = {la, lb};
   T("excl legacy submit",
     hk_sync_resolve_submit(ql, lpair, 2, false, false, 0, NULL));
   T("excl legacy queue keeps the conservative tiling wait",
     lr->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
           lr->sync.resolved.barrier[HK_SYNC_VDM] &&
        lr->sync.resolved.barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);

   /* hk_sync_atts_from_info(): effective ops under SUSPENDING/RESUMING, plus
    * ALIAS_BIT, NONE/NONE, multi-planar color, and sparse multiview guards. */
   {
      struct hk_image img = {0};
      img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img.plane_count = 1;
      struct hk_image_view view = {0};
      view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      view.vk.image = &img.vk;
      const VkImageView iv = hk_image_view_to_handle(&view);
      struct hk_sync_att_list w, e;
      bool exact;

      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };

      /* Normal color attachment enters both written and excl. */
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: normal clear/store enters excl",
        exact && w.count == 1 && e.count == 1 && e.refs[0].image == &img);

      /* Plain NONE/NONE rejected; DONT_CARE/DONT_CARE accepted. */
      att.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: NONE/NONE rejected", exact && w.count == 1 && e.count == 0);

      att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: DONT_CARE/DONT_CARE enters excl",
        exact && w.count == 1 && e.count == 1);

      /* RESUMING masks loadOp to NONE. */
      info.flags = VK_RENDERING_RESUMING_BIT;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: resuming clear/NONE becomes NONE/NONE and is rejected",
        w.count == 1 && e.count == 0);

      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: resuming clear/store keeps excl on non-aliased image",
        w.count == 1 && e.count == 1);

      /* SUSPENDING masks storeOp to NONE. */
      info.flags = VK_RENDERING_SUSPENDING_BIT;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: suspending NONE/store becomes NONE/NONE and is rejected",
        w.count == 1 && e.count == 0);

      att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: suspending load/store keeps excl on non-aliased image",
        w.count == 1 && e.count == 1);

      /* Middle spanning pass (RESUMING | SUSPENDING) masks both ops to NONE. */
      info.flags = VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: resuming+suspending rejected", w.count == 1 && e.count == 0);

      /* ALIAS_BIT: ignored clear or store cannot satisfy the write guard. */
      img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      info.flags = 0;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias clear/dont_care enters excl without resuming",
        e.count == 1);

      info.flags = VK_RENDERING_RESUMING_BIT;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias clear/dont_care rejected when resuming", e.count == 0);

      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias clear/store enters excl when resuming", e.count == 1);

      info.flags = 0;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias load/store enters excl without suspending",
        e.count == 1);

      info.flags = VK_RENDERING_SUSPENDING_BIT;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias load/store rejected when suspending", e.count == 0);

      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: alias clear/store enters excl when suspending", e.count == 1);

      /* Depth/stencil loop also masks ops under RESUMING/SUSPENDING. */
      struct hk_image ds_img = {0};
      ds_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      ds_img.vk.image_type = VK_IMAGE_TYPE_2D;
      ds_img.vk.format = VK_FORMAT_D32_SFLOAT;
      ds_img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ds_img.plane_count = 1;
      struct hk_image_view ds_view = {0};
      ds_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      ds_view.vk.image = &ds_img.vk;
      VkRenderingAttachmentInfo ds_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_view),
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_NONE,
      };
      VkRenderingInfo ds_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_RESUMING_BIT,
         .pDepthAttachment = &ds_att,
      };
      hk_sync_atts_from_info(&ds_info, 1, &w, &e, &exact);
      T("excl info: depth alias clear/NONE rejected when resuming",
        w.count == 1 && e.count == 0);

      ds_info.flags = VK_RENDERING_SUSPENDING_BIT;
      ds_att.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
      ds_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&ds_info, 1, &w, &e, &exact);
      T("excl info: depth alias NONE/store rejected when suspending",
        w.count == 1 && e.count == 0);

      /* Positive depth cases (prove the depth path accepts valid ops). */
      ds_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      ds_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&ds_info, 1, &w, &e, &exact);
      T("excl info: depth alias clear/store enters excl when suspending",
        w.count == 1 && e.count == 1 &&
           e.refs[0].aspects == HK_SYNC_ATT_DEPTH);

      ds_img.vk.create_flags = 0;
      ds_info.flags = VK_RENDERING_RESUMING_BIT;
      ds_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      ds_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&ds_info, 1, &w, &e, &exact);
      T("excl info: depth load/store enters excl when resuming",
        w.count == 1 && e.count == 1);

      /* Stencil attachment masking under RESUMING/SUSPENDING. */
      struct hk_image s_img = {0};
      s_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      s_img.vk.image_type = VK_IMAGE_TYPE_2D;
      s_img.vk.format = VK_FORMAT_S8_UINT;
      s_img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      s_img.plane_count = 1;
      struct hk_image_view s_view = {0};
      s_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      s_view.vk.image = &s_img.vk;
      VkRenderingAttachmentInfo s_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&s_view),
         .imageLayout = VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo s_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_SUSPENDING_BIT,
         .pStencilAttachment = &s_att,
      };
      hk_sync_atts_from_info(&s_info, 1, &w, &e, &exact);
      T("excl info: stencil alias load/store rejected when suspending",
        w.count == 1 && e.count == 0);

      s_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      hk_sync_atts_from_info(&s_info, 1, &w, &e, &exact);
      T("excl info: stencil alias clear/store enters excl when suspending",
        w.count == 1 && e.count == 1 &&
           e.refs[0].aspects == HK_SYNC_ATT_STENCIL);

      /* Resolve target enters written, never excl (even under SUSPENDING). */
      struct hk_image res_img = {0};
      res_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      res_img.vk.image_type = VK_IMAGE_TYPE_2D;
      res_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      res_img.plane_count = 1;
      struct hk_image_view res_view = {0};
      res_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      res_view.vk.image = &res_img.vk;
      img.vk.create_flags = 0;
      img.plane_count = 1;
      info.flags = VK_RENDERING_SUSPENDING_BIT;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      att.resolveImageView = hk_image_view_to_handle(&res_view);
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: resolve target lands in written only",
        w.count == 2 && e.count == 1 && e.refs[0].image == &img);
      att.resolveMode = VK_RESOLVE_MODE_NONE;
      att.resolveImageView = VK_NULL_HANDLE;

      /* Multi-planar color rejected. */
      img.vk.create_flags = 0;
      img.plane_count = 2;
      info.flags = 0;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      hk_sync_atts_from_info(&info, 1, &w, &e, &exact);
      T("excl info: multi-planar color rejected", w.count == 1 && e.count == 0);

      /* Sparse vs contiguous multiview viewMask. */
      img.plane_count = 1;
      info.viewMask = 0x2;
      hk_sync_atts_from_info(&info, 2, &w, &e, &exact);
      T("excl info: sparse viewMask omits excl", w.count == 1 && e.count == 0);

      info.viewMask = 0x3;
      hk_sync_atts_from_info(&info, 2, &w, &e, &exact);
      T("excl info: contiguous viewMask keeps excl",
        w.count == 1 && e.count == 1);
   }
}

/* A layout transition the driver performs as work (the metadata clear of a
 * discarded compressed storage image): brl_sync_transition_*(), recorded the
 * way brl_discard_init_prepare()/_record() and hk_CmdWaitEvents2() record it.
 */
static struct hk_cs *
transition(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
           const VkImageMemoryBarrier2 *bar, bool acquire, bool render_pass)
{
   uint16_t src = 0, dst = 0;
   brl_sync_transition_kinds(info, bar, true, acquire, render_pass, &src,
                             &dst);
   brl_sync_transition_prepare(cmd, src);

   uint16_t all_src, all_dst;
   hk_sync_dependency_kinds(info, true, &all_src, &all_dst);
   hk_sync_barrier(cmd, all_src, all_dst);

   brl_sync_transition_begin(cmd);
   struct hk_cs *clear = add(cmd, true);
   clear->stats.cmds = 1;
   brl_sync_transition_end(cmd, dst);
   return clear;
}

static void
test_discard_transition(void)
{
   const VkImageMemoryBarrier2 to_input = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkMemoryBarrier2 external = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   };
   const VkDependencyInfo subpass = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &external,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_input,
   };

   /* An automatic render-pass transition (the common runtime's
    * runtime_rp_barrier): the image barrier names no source stage, the
    * VK_SUBPASS_EXTERNAL dependency comes as a memory barrier. */
   uint16_t src = 0, dst = 0;
   brl_sync_transition_kinds(&subpass, &to_input, true, false, false, &src,
                             &dst);
   T("automatic transition: the image barrier alone names no source",
     src == 0 && dst == HK_SYNC_GFX_FRAG);
   src = dst = 0;
   brl_sync_transition_kinds(&subpass, &to_input, true, false, true, &src,
                             &dst);
   T("automatic transition takes the subpass dependency's first scope",
     src == HK_SYNC_GFX && dst == HK_SYNC_GFX_FRAG);

   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *render = add(cmd, false);
   struct hk_cs *clear = transition(cmd, &subpass, &to_input, false, true);
   T("automatic transition: the clear waits on the earlier render",
     clear->sync.dep[HK_SYNC_VDM].cut == render);
   T("the clear is transfer-class work", clear->sync.kind & HK_SYNC_XFER);
   struct hk_cs *next = add(cmd, false);
   T("the subpass's render waits on the clear",
     next->sync.dep[HK_SYNC_CDM].cut == clear);
   T("automatic transition submits", submit(new_queue(true), cmd));

   /* A discard barrier next to an unrelated one in the same dependency. */
   const VkImageMemoryBarrier2 to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkMemoryBarrier2 frag_to_copy = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
   };
   const VkDependencyInfo mixed = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &frag_to_copy,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   clear = transition(cmd, &mixed, &to_compute, false, false);
   T("mixed dependency: the clear inherits no unrelated cut",
     !clear->sync.dep[HK_SYNC_VDM].cut && !clear->sync.dep[HK_SYNC_CDM].cut &&
        !(clear->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX) &&
        !(clear->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_GFX));
   hk_sync_xfer_begin(cmd);
   struct hk_cs *copy = add(cmd, true);
   hk_sync_xfer_end(cmd);
   T("mixed dependency: a later copy keeps the application's dependency",
     copy->sync.dep[HK_SYNC_VDM].cut == render);
   T("mixed dependency: a later copy does not wait on the clear",
     copy->sync.dep[HK_SYNC_CDM].cut != clear);
   struct hk_cs *dispatch = add(cmd, true);
   T("mixed dependency: the second scope waits on the clear",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear);
   T("mixed dependency submits", submit(new_queue(true), cmd));

   /* A fragment-to-compute discard leaves no fragment requirement on later
    * transfer work. */
   const VkImageMemoryBarrier2 frag_to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo frag_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &frag_to_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   clear = transition(cmd, &frag_dep, &frag_to_compute, false, false);
   T("fragment-to-compute discard: the clear waits on the render",
     clear->sync.dep[HK_SYNC_VDM].cut == render);
   hk_sync_xfer_begin(cmd);
   copy = add(cmd, true);
   hk_sync_xfer_end(cmd);
   T("fragment-to-compute discard: no lasting fragment-to-transfer wait",
     !copy->sync.dep[HK_SYNC_VDM].cut && !copy->sync.dep[HK_SYNC_CDM].cut);

   /* An empty second scope. */
   const VkImageMemoryBarrier2 to_nothing = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo empty_dst = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_nothing,
   };
   const VkDependencyInfo compute_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *producer = add(a, true);
   struct hk_cs *first = transition(a, &empty_dst, &to_nothing, false, false);
   T("empty second scope: the clear waits on its first scope",
     first->sync.dep[HK_SYNC_CDM].cut == producer);
   render = add(a, false);
   dispatch = add(a, true);
   T("empty second scope: later work does not wait on the clear",
     render->sync.dep[HK_SYNC_CDM].cut != first &&
        dispatch->sync.dep[HK_SYNC_CDM].cut != first);
   struct hk_cs *second =
      transition(a, &compute_dep, &to_compute, false, false);
   T("layout transitions stay in submission order",
     second->sync.dep[HK_SYNC_CDM].cut == first);
   T("a transition follows earlier command buffers' transitions",
     (second->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_XFER) &&
        (second->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_XFER));
   struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *later = transition(b, &compute_dep, &to_compute, false, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("transitions across command buffers submit",
     hk_sync_resolve_submit(new_queue(true), pair, 2, false, false, 0, NULL));
   T("a later command buffer's transition waits on the earlier ones",
     later->sync.resolved.barrier[HK_SYNC_CDM] != DRM_ASAHI_BARRIER_NONE ||
        later->sync.resolved.prior[HK_SYNC_CDM] != 0);

   /* Queue family acquire: the source stages are ignored by default. */
   const VkImageMemoryBarrier2 acquire = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = 1,
      .dstQueueFamilyIndex = 0,
   };
   VkDependencyInfo acquire_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &acquire,
   };
   src = dst = 0;
   brl_sync_transition_kinds(&acquire_dep, &acquire, true, true, false, &src,
                             &dst);
   T("an acquire ignores its source stages",
     src == 0 && dst == HK_SYNC_COMPUTE);
   acquire_dep.dependencyFlags =
      VK_DEPENDENCY_QUEUE_FAMILY_OWNERSHIP_TRANSFER_USE_ALL_STAGES_BIT_KHR;
   src = dst = 0;
   brl_sync_transition_kinds(&acquire_dep, &acquire, true, true, false, &src,
                             &dst);
   T("an acquire with USE_ALL_STAGES keeps them",
     src == HK_SYNC_COMPUTE && dst == HK_SYNC_COMPUTE);

   /* Event waits. G17P polls the event: the transition follows the poll,
    * also when its barriers come in a later dependency (the legacy
    * vkCmdWaitEvents route) whose first scope names only the host, which
    * set the event before submitting the wait. */
   const VkImageMemoryBarrier2 from_host = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_host,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17P, true);
   cmd->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *poll = add(cmd, true);
   cmd->sync.kind_override = 0;
   poll->stats.cmds = 1;
   hk_sync_after_stream(cmd, poll, 0);
   brl_sync_event_poll(cmd, poll);
   clear = transition(cmd, &host_dep, &from_host, false, false);
   T("event wait: the clear follows the poll",
     clear->sync.dep[HK_SYNC_CDM].cut == poll);
   brl_sync_event_done(cmd);
   T("the event wait ends", !cmd->sync.brl_event_poll);
   dispatch = add(cmd, true);
   T("event wait: the second scope follows the clear",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear);

   /* Without a poll, a wait on an event the host set before submitting the
    * command buffer (VUID-vkSetEvent-event-09543) needs no GPU wait for the
    * host: unrelated earlier fragment work does not hold up the clear or the
    * compute work that consumes the image. */
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   render->stats.cmds = 1;
   clear = transition(cmd, &host_dep, &from_host, false, false);
   dispatch = add(cmd, true);
   T("host event set before submission: the clear waits on no render",
     !clear->sync.dep[HK_SYNC_VDM].cut && !clear->sync.dep[HK_SYNC_CDM].cut &&
        !(clear->sync.dep[HK_SYNC_VDM].prior & ~HK_SYNC_XFER) &&
        !(clear->sync.dep[HK_SYNC_CDM].prior & ~HK_SYNC_XFER));
   T("host event set before submission: the consumer waits on the clear only",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear &&
        !dispatch->sync.dep[HK_SYNC_VDM].cut);
   T("host event set before submission submits",
     submit(new_queue(true), cmd) &&
        clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   /* A device-set event, and a legacy wait on host and device events (the
    * common lowering's pipeline barrier names both source stages), keep the
    * device stages of the wait's first scope. */
   const VkImageMemoryBarrier2 from_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo device_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   producer = add(cmd, true);
   clear = transition(cmd, &device_dep, &from_compute, false, false);
   T("device-set event: the clear follows the wait's first scope",
     clear->sync.dep[HK_SYNC_CDM].cut == producer &&
        !clear->sync.dep[HK_SYNC_VDM].cut);

   const VkImageMemoryBarrier2 from_host_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask =
         VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo legacy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_host_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   producer = add(cmd, true);
   clear = transition(cmd, &legacy_dep, &from_host_compute, false, false);
   T("host and device events: the clear keeps the device stages",
     clear->sync.dep[HK_SYNC_CDM].cut == producer &&
        !clear->sync.dep[HK_SYNC_VDM].cut);
}

/* A transition in a later command buffer than an unrelated
 * FRAGMENT_SHADER -> COPY dependency: it follows earlier transfer work, but
 * what that dependency asks of later transfer work stays with that work. */
static void
test_discard_transition_carry(void)
{
   const VkImageMemoryBarrier2 to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo discard = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   const VkImageMemoryBarrier2 compute_to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo chained = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &compute_to_compute,
   };
   const VkMemoryBarrier2 frag_to_copy = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
   };
   const VkMemoryBarrier2 frag_to_compute = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   const VkMemoryBarrier2 *const tails[] = {&frag_to_copy, &frag_to_compute};

   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned split = 0; split < 2; ++split) {
         /* Legacy priors carry requirements only within one submission. */
         if (split && !exact)
            continue;
         for (unsigned t = 0; t < 2; ++t) {
            /* A: earlier transfer work, an unrelated render, then a
             * dependency from fragment work to copies (t = 0), or to compute
             * work, which a discard from compute chains with (t = 1). */
            struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, exact);
            hk_sync_xfer_begin(a);
            struct hk_cs *copy = add(a, true);
            copy->stats.cmds = 1;
            hk_sync_xfer_end(a);
            struct hk_cs *render = add(a, false);
            render->stats.cmds = 1;
            const VkDependencyInfo tail = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = tails[t],
            };
            uint16_t src, dst;
            hk_sync_dependency_kinds(&tail, true, &src, &dst);
            hk_sync_barrier(a, src, dst);

            /* B: the discard, its consumer, and a later copy. */
            struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, exact);
            struct hk_cs *clear =
               t ? transition(b, &chained, &compute_to_compute, false, false)
                 : transition(b, &discard, &to_compute, false, false);
            struct hk_cs *dispatch = add(b, true);
            dispatch->stats.cmds = 1;
            hk_sync_xfer_begin(b);
            struct hk_cs *later = add(b, true);
            later->stats.cmds = 1;
            hk_sync_xfer_end(b);

            struct hk_queue *q = new_queue(exact);
            bool ok;
            if (split) {
               ok = submit(q, a) && submit(q, b);
            } else {
               struct hk_cmd_buffer *pair[] = {a, b};
               ok = hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL);
            }
            T("transition after a carried dependency submits", ok);

            /* The render is VDM command 1 and the copy CDM command 1, of
             * this ioctl or (split, exact) as an absolute position. */
            const bool waits_render =
               split ? clear->sync.resolved.prior[HK_SYNC_VDM] == 1
                     : clear->sync.resolved.barrier[HK_SYNC_VDM] == 1;
            const bool no_render =
               clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
               clear->sync.resolved.prior[HK_SYNC_VDM] == 0;
            if (t) {
               T("chained discard waits on the earlier render", waits_render);
            } else {
               T("discard does not take the carried transfer requirement",
                 no_render);
               T("its consumer does not wait on the render",
                 dispatch->sync.resolved.barrier[HK_SYNC_VDM] ==
                       DRM_ASAHI_BARRIER_NONE &&
                    dispatch->sync.resolved.prior[HK_SYNC_VDM] == 0);
            }
            T("discard follows earlier transfer work",
              split ? clear->sync.resolved.prior[HK_SYNC_CDM] == 1
                    : clear->sync.resolved.barrier[HK_SYNC_CDM] == copy->sync.resolved.index);
            T("a later copy keeps the carried requirement",
              t || (split ? later->sync.resolved.prior[HK_SYNC_VDM] == 1
                          : later->sync.resolved.barrier[HK_SYNC_VDM] ==
                               render->sync.resolved.index));
         }
      }
   }

   /* A transition merged into a compute stream: the merged stream takes the
    * carried requirements of compute work and of the transition's first
    * scope, still not those of transfer work. */
   struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *render = add(a, false);
   render->stats.cmds = 1;
   hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_XFER);
   struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *dispatch = add(b, true);
   dispatch->stats.cmds = 1;
   struct hk_cs *clear = transition(b, &discard, &to_compute, false, false);
   hk_sync_merge(b, dispatch, clear);
   list_del(&clear->node);
   T("merged transition keeps an explicit carry",
     dispatch->sync.brl_transition &&
        (dispatch->sync.brl_carry & HK_SYNC_COMPUTE) &&
        !(dispatch->sync.brl_carry & HK_SYNC_XFER));
   struct hk_cmd_buffer *pair[] = {a, b};
   T("merged transition submits",
     hk_sync_resolve_submit(new_queue(true), pair, 2, false, false, 0, NULL));
   T("merged transition does not take the carried transfer requirement",
     dispatch->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.prior[HK_SYNC_VDM] == 0);

   /* Merging a pre-graphics CDM stream that carries a geometry heap slot into
    * a preceding compute stream preserves the heap slot and slot pointer. */
   struct hk_cmd_buffer *hc = new_cmd();
   struct hk_cs *api_cs = add(hc, true);
   struct hk_cs *pre_cs = add(hc, true);
   pre_cs->sync.heap_slot = 3;
   hc->sync.last_heap_slot[2][HK_SYNC_CDM] = pre_cs;
   hk_sync_merge(hc, api_cs, pre_cs);
   list_del(&pre_cs->node);
   T("merged pre-graphics stream preserves heap_slot and last_heap_slot",
     api_cs->sync.heap_slot == 3 &&
        hc->sync.last_heap_slot[2][HK_SYNC_CDM] == api_cs);
}

static void
test_timestamp_carrier_with_lowered_wait(void)
{
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add(cmd, false);
   struct hk_cmd_buffer *cmds[] = {cmd};
   q->sync.submitted[HK_SYNC_VDM] = 14;
   q->sync.submitted[HK_SYNC_CDM] = 17;
   q->sync.wait_floor[HK_SYNC_VDM] = 10;
   q->sync.wait_floor[HK_SYNC_CDM] = 12;

   T("timestamp carrier permits lowering on the original exact queue",
     hk_queue_submit_can_lower_gpu_waits(true, true, false, false));
   T("legacy queues, segmented submits, queue replacement and SSTT flushes "
     "retain their kernel waits",
     !hk_queue_submit_can_lower_gpu_waits(false, true, false, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, false, false, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, true, true, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, true, false, true));
   T("timestamp carrier resolves without a kernel input wait",
     hk_sync_resolve_submit(q, cmds, 1, true, false, 0, NULL));
   T("both halves of the render follow the carrier",
     render->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
     render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);
   T("both halves retain the lowered render floor",
     render->sync.resolved.prior[HK_SYNC_VDM] == 10 &&
     render->sync.resolved.prior_ta[HK_SYNC_VDM] == 10);
}

static void
test_chain_first_skips_empty_buffers(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_queue *q = new_queue(exact);
      struct hk_cmd_buffer *empty = new_cmd();
      struct hk_cmd_buffer *a = new_cmd();
      struct hk_cmd_buffer *b = new_cmd();
      struct hk_cs *compute = add(a, true);
      struct hk_cs *render = add(b, false);
      struct hk_cmd_buffer *ecr[] = {empty, a, b};
      T("chain [empty, compute, render]",
        hk_sync_resolve_submit(q, ecr, 3, false, true, 0, NULL));
      T("chain first command has no barrier",
        compute->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      T("chain no barrier on VDM before any render",
        render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("chain render follows the first compute",
        render->sync.resolved.barrier[HK_SYNC_CDM] == 1);
      T("chain vertex half matches",
        render->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

      q = new_queue(exact);
      empty = new_cmd();
      a = new_cmd();
      b = new_cmd();
      render = add(a, false);
      compute = add(b, true);
      struct hk_cmd_buffer *erc[] = {empty, a, b};
      T("chain [empty, render, compute]",
        hk_sync_resolve_submit(q, erc, 3, false, true, 0, NULL));
      T("chain no barrier on CDM before any compute",
        compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           compute->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

      /* Unchanged when the first command buffer has work. */
      q = new_queue(exact);
      a = new_cmd();
      b = new_cmd();
      compute = add(a, true);
      render = add(b, false);
      struct hk_cmd_buffer *cr[] = {a, b};
      T("chain [compute, render]",
        hk_sync_resolve_submit(q, cr, 2, false, true, 0, NULL));
      T("chain [compute, render] render follows compute",
        compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_CDM] == 1);

      /* No command at all: nothing to chain. */
      q = new_queue(exact);
      struct hk_cmd_buffer *ee[] = {new_cmd(), new_cmd()};
      T("chain without commands",
        hk_sync_resolve_submit(q, ee, 2, false, true, 0, NULL) &&
           q->sync.submitted[HK_SYNC_VDM] == 0 &&
           q->sync.submitted[HK_SYNC_CDM] == 0);
   }
}

/* One simultaneous-use recording twice in a submission, {a, b, a}: each
 * occurrence resolves at its own position, so every stream waits on the one
 * just before it and never on itself or a later command. */
static void
test_repeated_recording(void)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      struct hk_queue *q = new_queue(mode & 1);
      struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
      for (unsigned i = 0; i < 4; ++i) {
         hk_sync_barrier(i < 2 ? a : b, HK_SYNC_ALL, HK_SYNC_ALL);
         add(i < 2 ? a : b, true);
      }
      a->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      hk_sync_assign_submit_slots(a);
      struct hk_cmd_buffer *cmds[] = {a, b, a};
      struct hk_sync_resolved out[6];
      T("repeated recording submission",
        hk_sync_resolve_submit(q, cmds, 3, false, mode & 2, 0, out));
      bool ordered = true;
      for (unsigned i = 0; i < 6; ++i) {
         ordered &= out[i].barrier[HK_SYNC_CDM] ==
                       (i ? i : DRM_ASAHI_BARRIER_NONE) &&
                    out[i].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                    !out[i].prior[HK_SYNC_CDM] && !out[i].prior[HK_SYNC_VDM];
      }
      T("repeated recording waits on the previous occurrence", ordered);
      T("repeated recording ordinals",
        !(mode & 1) || q->sync.submitted[HK_SYNC_CDM] == 6);
   }
}

/* The same recording can have a different compute prefix on each queue. */
static void
test_simultaneous_recording(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   cmd->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct hk_cs *producer = add(cmd, true);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *consumer = add(cmd, false);
   hk_sync_assign_submit_slots(cmd);

   unsigned char producer_sync[sizeof(producer->sync)];
   unsigned char consumer_sync[sizeof(consumer->sync)];
   memcpy(producer_sync, &producer->sync, sizeof(producer_sync));
   memcpy(consumer_sync, &consumer->sync, sizeof(consumer_sync));

   struct hk_queue *q1 = new_queue(true), *q2 = new_queue(true);
   struct hk_cmd_buffer *cmds[] = {cmd};
   struct hk_sync_resolved first[2], second[2];
   T("two queues resolve the same simultaneous-use recording",
     hk_sync_resolve_submit(q1, cmds, 1, false, false, 0, first) &&
     hk_sync_resolve_submit(q2, cmds, 1, true, false, 0, second));
   T("each queue reads its own positions and prefixes",
     first[0].index == 1 && first[1].barrier[HK_SYNC_CDM] == 1 &&
     second[0].index == 2 && second[1].barrier[HK_SYNC_CDM] == 2);
   T("simultaneous-use recording retains its full sync state",
     memcmp(producer_sync, &producer->sync, sizeof(producer_sync)) == 0 &&
     memcmp(consumer_sync, &consumer->sync, sizeof(consumer_sync)) == 0);
}

/* Native ray tracing sends the extended compute command, which only a
 * kernel advertising both the exact-prior layout and ray query state parses.
 * Anything less keeps ray tracing off. */
static void
test_rt_kernel_gate(void)
{
   struct agx_device *dev = test_alloc(sizeof(*dev));
   dev->chip = AGX_CHIP_G17P;
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                          DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt on with exact prior and ray query", hk_g17p_rt_enabled(dev));
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   T("rt off without ray query", !hk_g17p_rt_enabled(dev));
   dev->params.features = DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt off without exact prior", !hk_g17p_rt_enabled(dev));
   dev->params.features = 0;
   T("rt off on a kernel without either", !hk_g17p_rt_enabled(dev));
   dev->chip = AGX_CHIP_G13G;
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                          DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt off outside G17P", !hk_g17p_rt_enabled(dev));
}

/* Exercise the production payload helper against upstream's prefix contract.
 * A packet is private to an occurrence, even when its hk_cs is shared. */
static void
check_classic_packet(struct hk_cs *cs, const unsigned prefix[2],
                      const uint64_t base[2], bool exact)
{
   struct drm_asahi_cmd_header packet = agx_cmd_header(
      cs->type == HK_CS_CDM, cs->sync.resolved.barrier[0], cs->sync.resolved.barrier[1]);
   uint64_t prior[2] = {cs->sync.resolved.prior[0], cs->sync.resolved.prior[1]};
   T("classic payload prefix", hk_drm_serialize_prefix(
        &packet, prior, prefix[0], prefix[1], base, exact));
   const unsigned barriers[2] = {packet.vdm_barrier, packet.cdm_barrier};
   for (unsigned sq = 0; sq < 2; ++sq) {
      bool historical = exact && prefix[sq] == 0;
      T("classic upstream prefix", barriers[sq] ==
         (historical ? DRM_ASAHI_BARRIER_NONE : prefix[sq]));
      T("classic prior ordinal", prior[sq] == (historical ? base[sq] : 0));
   }
}

static void
test_classic_submission_order(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned groups = 1; groups <= 4; groups *= 2) {
         for (unsigned mix = 0; mix < 16; ++mix) {
            struct hk_queue *q = new_queue(exact);
            q->sync.serialize = true;
            q->sync.submitted[0] = 7;
            q->sync.submitted[1] = 11;
            struct hk_cmd_buffer *cmds[4];
            struct hk_cs *streams[4];
            for (unsigned i = 0; i < groups; ++i)
               cmds[i] = new_cmd();
            for (unsigned i = 0; i < 4; ++i)
               streams[i] = add(cmds[i * groups / 4], mix & (1u << i));
            T("classic mixed submission", hk_sync_resolve_submit(
                 q, cmds, groups, false, false, 0, NULL));
            unsigned prefix[2] = {0, 0};
            const uint64_t base[2] = {7, 11};
            for (unsigned i = 0; i < 4; ++i) {
               check_classic_packet(streams[i], prefix, base, exact);
               prefix[hk_sync_sq(streams[i])]++;
            }
            struct hk_cmd_buffer *next = new_cmd();
            struct hk_cs *read = add(next, true);
            const uint64_t next_base[2] = {7 + prefix[0], 11 + prefix[1]};
            const unsigned zero[2] = {0, 0};
            T("classic later read submission", submit(q, next));
            check_classic_packet(read, zero, next_base, exact);
         }
      }

      /* NONE event set/reset reuses one simultaneous-use recording in two
       * merged VkSubmitInfo2 entries. Include empty buffers and graphics too. */
      struct hk_queue *q = new_queue(exact);
      q->sync.serialize = true;
      q->sync.submitted[0] = 7;
      q->sync.submitted[1] = 11;
      struct hk_cmd_buffer *empty = new_cmd(), *event = new_cmd();
      struct hk_cmd_buffer *draw = new_cmd();
      add(event, true);
      add(draw, false);
      struct hk_cmd_buffer *cmds[] = {empty, event, event, draw, event};
      T("classic repeated recording", hk_sync_resolve_submit(
           q, cmds, 5, false, false, 0, NULL));
      unsigned prefix[2] = {0, 0};
      const uint64_t base[2] = {7, 11};
      for (unsigned i = 0; i < 5; ++i) {
         list_for_each_entry(struct hk_cs, cs, &cmds[i]->control_streams, node) {
            check_classic_packet(cs, prefix, base, exact);
            prefix[hk_sync_sq(cs)]++;
         }
      }
      T("classic repeated ordinals", !exact ||
         (q->sync.submitted[0] == 8 && q->sync.submitted[1] == 14));
   }

   struct drm_asahi_cmd_header packet = agx_cmd_header(true, 0, 0);
   struct drm_asahi_cmd_header saved = packet;
   uint64_t prior[2] = {3, 5}, base[2] = {7, 11};
   T("classic prefix overflow rejected", !hk_drm_serialize_prefix(
        &packet, prior, DRM_ASAHI_BARRIER_NONE, 0, base, true));
   T("classic prefix overflow no mutation", !memcmp(&packet, &saved,
      sizeof(packet)) && prior[0] == 3 && prior[1] == 5);

   /* Native independent streams keep their original graph policy. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *cmd = new_cmd();
   add(cmd, false);
   struct hk_cs *compute = add(cmd, true);
   T("native independent submission", submit(q, cmd));
   T("native remains unordered", compute->sync.resolved.barrier[0] ==
      DRM_ASAHI_BARRIER_NONE && compute->sync.resolved.prior[0] == 0);
}

static void
test_barrier_chains_without_work(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   struct hk_cs *copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *draw = add(cmd, false);
   T("transfer-compute-graphics chain retains transfer source",
     draw->sync.dep[HK_SYNC_CDM].cut == copy);
   T("transfer-compute-graphics chain reaches vertex work",
     draw->sync.dep_ta[HK_SYNC_CDM].cut == copy);

   cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   draw = add(cmd, false);
   T("disjoint barrier scopes do not serialize unrelated graphics",
     draw->sync.dep[HK_SYNC_CDM].cut == NULL);

   cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_GFX_FRAG);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
   struct hk_cs *compute = add(cmd, true);
   T("fragment destination chains into a later graphics source",
     compute->sync.dep[HK_SYNC_CDM].cut == copy);
}

/* Differential check of production resolution and history, including ring
 * wrap, retired points, mixed engines, empty buffers and multi-buffer fallback.
 * The two queues consume the same immutable recordings in the same order.
 */
static void
test_direct_single_footprints(void)
{
   const unsigned sizes[] = {0, 1, 2, HK_SYNC_RECENT_FOOTPRINTS + 1};
   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned serialized = 0; serialized < 2; ++serialized) {
         for (unsigned count = 0; count <= 2; ++count) {
            for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
               struct hk_queue *a = new_queue(exact), *b = new_queue(exact);
               a->sync.serialize = b->sync.serialize = serialized;
               a->sync.precise_tile_evictions = b->sync.precise_tile_evictions = true;
               b->sync.direct_single_footprints = true;
               struct hk_cmd_buffer *cmds[] = {new_cmd(), new_cmd()};
               struct hk_cs **streams = test_alloc(
                  sizeof(*streams) * MAX2(1, 2 * sizes[s]));
               struct hk_sync_resolved *saved = test_alloc(
                  sizeof(*saved) * MAX2(1, 2 * sizes[s]));
               unsigned n = 0;
               for (unsigned c = 0; c < count; ++c) {
                  for (unsigned p = 0; p < sizes[s]; ++p) {
                     const void *image = (void *)(uintptr_t)(0x1000 + (p % 3) * 16);
                     streams[n++] = (p & 1)
                        ? compute_clear_pass(cmds[c], image, 0, true)
                        : render_pass(cmds[c], image, 1, p % 3 == 0);
                  }
               }
               bool same = true;
               const unsigned rounds = sizes[s]
                  ? HK_SYNC_RECENT_FOOTPRINTS / sizes[s] + 3 : 3;
               for (unsigned r = 0; r < rounds; ++r) {
                  a->drm.timeline_value = b->drm.timeline_value = r + 1;
                  const uint64_t completed = r % 4 ? 0 : r;
                  const bool flush = r % 7 == 0, chain = r % 3 == 0;
                  same &= hk_sync_resolve_submit(a, cmds, count, flush, chain, completed, NULL);
                  for (unsigned j = 0; j < n; ++j)
                     saved[j] = streams[j]->sync.resolved;
                  same &= hk_sync_resolve_submit(b, cmds, count, flush, chain, completed, NULL);
                  for (unsigned j = 0; j < n; ++j) {
                     const struct hk_sync_resolved *sync =
                        &streams[j]->sync.resolved;
                     same &= saved[j].index == sync->index &&
                             saved[j].ta_split == sync->ta_split;
                     for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
                        same &= saved[j].barrier[sq] == sync->barrier[sq] &&
                                saved[j].prior[sq] == sync->prior[sq] &&
                                saved[j].barrier_ta[sq] == sync->barrier_ta[sq] &&
                                saved[j].prior_ta[sq] == sync->prior_ta[sq];
                     }
                  }
                  same &= a->sync.recent_count == b->sync.recent_count &&
                          a->sync.recent_next == b->sync.recent_next &&
                          a->sync.recent_max == b->sync.recent_max &&
                          a->sync.evicted == b->sync.evicted &&
                          a->sync.last_preserve == b->sync.last_preserve &&
                          a->sync.evicted_preserve == b->sync.evicted_preserve;
                  same &= memcmp(a->sync.ever, b->sync.ever, sizeof(a->sync.ever)) == 0 &&
                          memcmp(a->sync.tail, b->sync.tail, sizeof(a->sync.tail)) == 0 &&
                          memcmp(a->sync.last_absolute, b->sync.last_absolute,
                                 sizeof(a->sync.last_absolute)) == 0 &&
                          memcmp(a->sync.submitted, b->sync.submitted,
                                 sizeof(a->sync.submitted)) == 0;
                  for (unsigned j = 0; j < a->sync.recent_count; ++j) {
                     const struct hk_sync_recent *x = &a->sync.recent[j], *y = &b->sync.recent[j];
                     same &= x->point == y->point && x->sq == y->sq &&
                             x->fp.image == y->fp.image && x->fp.level == y->fp.level &&
                             x->fp.preserve == y->fp.preserve &&
                             x->fp.layer0 == y->fp.layer0 && x->fp.layer1 == y->fp.layer1 &&
                             x->fp.cx0 == y->fp.cx0 && x->fp.cx1 == y->fp.cx1 &&
                             x->fp.cy0 == y->fp.cy0 && x->fp.cy1 == y->fp.cy1;
                  }
               }
               T("direct single-buffer footprint resolution/history matches", same);
            }
         }
      }
   }
}

/* A dependency into DRAW_INDIRECT names every logically later graphics stage
 * too (Vulkan 1.4, 7.1.2), so a render of direct draws waits for the compute
 * work in its vertex half as in its fragment half. The same dependency
 * recorded by an acceleration-structure build between its own dispatches
 * orders only the build's compute work; the application's dependency on the
 * build still orders later renders. */
static void
test_draw_indirect_scope(void)
{
   const uint16_t src = hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   const uint16_t dst = hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   T("DRAW_INDIRECT names graphics and compute work",
     (dst & HK_SYNC_GFX) && (dst & HK_SYNC_COMPUTE));

   for (unsigned build = 0; build < 2; ++build) {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *comp = add(cmd, true);
      cmd->sync.as_build = build;
      hk_sync_barrier(cmd, src, dst);
      struct hk_cs *next = add(cmd, true);
      cmd->sync.as_build = false;

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *gfx = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("the dependency orders the next dispatch",
        next->sync.dep[HK_SYNC_CDM].cut == comp);
      if (!build) {
         T("a render of direct draws waits in its vertex half",
           gfx->sync.dep_ta[HK_SYNC_CDM].cut &&
              gfx->sync.dep_ta[HK_SYNC_CDM].cut->sync.seq >= comp->sync.seq);
         T("and in its fragment half",
           gfx->sync.dep[HK_SYNC_CDM].cut &&
              gfx->sync.dep[HK_SYNC_CDM].cut->sync.seq >= comp->sync.seq);
      } else {
         T("a build's own dependency leaves the render unordered",
           gfx->sync.dep_ta[HK_SYNC_CDM].cut == NULL &&
              gfx->sync.dep[HK_SYNC_CDM].cut == NULL);
      }

      /* The application's dependency after the build. */
      hk_sync_barrier(cmd, src, dst);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *later = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("an application dependency after the build orders later renders",
        later->sync.dep_ta[HK_SYNC_CDM].cut == next &&
           later->sync.dep[HK_SYNC_CDM].cut == next);
   }
}

/* U1/U2: single-die AGX3 chips (native AGX3B and single-die M5) keep
 * compute streams split so later barriers do not retroactively stall earlier
 * compute behind a render or delay a graphics consumer behind independent
 * post-barrier compute, while pure compute ALL->ALL chains stay coalesced. */
static void
test_cdm_overlap_splits(void)
{
   unsigned tested = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(end_stamp_chips); ++i) {
      const enum agx_chip chip = end_stamp_chips[i];
      if (!agx_chip_is_agx3_single_die(chip))
         continue;
      tested++;

      /* U1 same-CB: R1 -> C1(indep) -> barrier(GFX->COMPUTE) -> C2 */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
         hk_sync_check_cs(cmd);
         T("U1 same-CB closes C1 before render-dependent C2",
           cmd->current_cs.cs == NULL);
         T("U1 same-CB C1 keeps no VDM wait",
           c1->sync.dep[HK_SYNC_VDM].cut == NULL &&
           c1->sync.dep[HK_SYNC_VDM].prior == 0);
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         T("U1 same-CB C2 waits for R1", c2->sync.dep[HK_SYNC_VDM].cut == r1);
         T("U1 same-CB merge_delays preserves split",
           hk_sync_merge_delays(cmd, c1, c2));
         T("U1 same-CB resolves", submit(q, cmd));
         T("U1 same-CB C1 has no VDM barrier, C2 waits for R1",
           c1->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           c1->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
           c2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      }

      /* U1 cross-CB prior: CB1(R1), CB2(C1 -> barrier(GFX->COMPUTE) -> C2) */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cb1 = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cb1, false);
         r1->stats.cmds = 1;
         T("U1 cross-CB CB1 resolves", submit(q, cb1));

         struct hk_cmd_buffer *cb2 = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cb2, true);
         cb2->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cb2, HK_SYNC_GFX, HK_SYNC_COMPUTE);
         hk_sync_check_cs(cb2);
         T("U1 cross-CB closes C1 before prior-VDM-dependent C2",
           cb2->current_cs.cs == NULL);
         T("U1 cross-CB C1 keeps no prior VDM wait",
           c1->sync.dep[HK_SYNC_VDM].prior == 0);
         struct hk_cs *c2 = add(cb2, true);
         c2->stats.cmds = 1;
         T("U1 cross-CB C2 carries prior VDM wait",
           c2->sync.dep[HK_SYNC_VDM].prior != 0);
         T("U1 cross-CB merge_delays preserves split",
           hk_sync_merge_delays(cb2, c1, c2));
         T("U1 cross-CB CB2 resolves", submit(q, cb2));
         T("U1 cross-CB C1 prior_vdm=0, C2 prior_vdm=1",
           c1->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
           c2->sync.resolved.prior[HK_SYNC_VDM] == 1);
      }

      /* U2 same-CB: C1 -> barrier(COMPUTE->GFX) -> C2(indep) -> R1 */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cmd);
         T("U2 same-CB closes C1 after COMPUTE->GFX barrier",
           cmd->current_cs.cs == NULL);
         struct hk_cs *c2 = add(cmd, true);
         cmd->current_cs.cs = c2;
         c2->stats.cmds = 1;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         T("U2 same-CB R1 waits on C1 not C2",
           r1->sync.dep[HK_SYNC_CDM].cut == c1);
         T("U2 same-CB merge_delays preserves C1/C2 split",
           hk_sync_merge_delays(cmd, c1, c2));
         T("U2 same-CB resolves", submit(q, cmd));
         T("U2 same-CB R1 barrier_cdm=1 while C2 index=2",
           r1->sync.resolved.barrier[HK_SYNC_CDM] == 1 && c2->sync.resolved.index == 2);
      }

      /* U2 cross-CB: CB1(C1 -> barrier(COMPUTE->GFX) -> C2), CB2(R1) */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cb1 = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cb1, true);
         cb1->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cb1, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cb1);
         T("U2 cross-CB closes C1", cb1->current_cs.cs == NULL);
         struct hk_cs *c2 = add(cb1, true);
         c2->stats.cmds = 1;
         T("U2 cross-CB merge_delays preserves C1/C2 split for tail GFX req",
           hk_sync_merge_delays(cb1, c1, c2));
         T("U2 cross-CB CB1 resolves", submit(q, cb1));

         struct hk_cmd_buffer *cb2 = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cb2, false);
         r1->stats.cmds = 1;
         T("U2 cross-CB CB2 resolves", submit(q, cb2));
         T("U2 cross-CB R1 prior_cdm=1 (C1) not 2 (C2)",
           r1->sync.resolved.prior[HK_SYNC_CDM] == 1 && q->sync.submitted[HK_SYNC_CDM] == 2);
      }

      /* Pure compute chain with ALL_COMMANDS -> ALL_COMMANDS must NOT split C1
       * when no render stream waits on C1 (preserves stream coalescing & CDM
       * multi-CB packing). Once an actual render waits on C1, later compute
       * still splits so the render does not wait on it. */
      {
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         hk_sync_check_cs(cmd);
         T("ALL->ALL pure compute chain keeps C1 open (no spurious CDM split)",
           cmd->current_cs.cs == c1);

         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         hk_sync_check_cs(cmd);
         T("ALL->ALL followed by actual render R1 still splits C1 before later compute",
           cmd->current_cs.cs == NULL);
      }

      /* Deferred transfer-visibility uploads keep the CDM stream open across
       * per-texture TRANSFER -> GFX barriers so flushes coalesce, while
       * non-upload compute and already-recorded renders waiting on C1 still
       * split normally. */
      {
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         hk_sync_xfer_begin(cmd);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_xfer_end(cmd);
         hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
         c1->pending_xfer_visibility_flush = true;

         hk_sync_xfer_begin(cmd);
         cmd->state.xfer_upload_recording = true;
         hk_sync_check_cs(cmd);
         T("batched xfer upload keeps C1 open across deferred TRANSFER->GFX barrier",
           cmd->current_cs.cs == c1);
         cmd->state.xfer_upload_recording = false;
         hk_sync_xfer_end(cmd);

         /* Non-upload compute work after TRANSFER->GFX still splits C1. */
         hk_sync_check_cs(cmd);
         T("non-upload compute after deferred TRANSFER->GFX still splits C1",
           cmd->current_cs.cs == NULL);

         /* Once an actual VDM render waits on C2, even an xfer upload splits it. */
         hk_sync_xfer_begin(cmd);
         struct hk_cs *c2 = add(cmd, true);
         cmd->current_cs.cs = c2;
         c2->stats.cmds = 1;
         hk_sync_xfer_end(cmd);
         hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
         c2->pending_xfer_visibility_flush = true;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         r1->sync.dep[HK_SYNC_CDM].cut = c2;
         cmd->current_cs.cs = c2;
         hk_sync_xfer_begin(cmd);
         cmd->state.xfer_upload_recording = true;
         hk_sync_check_cs(cmd);
         T("recorded render waiting on C2 still splits even for xfer upload",
           cmd->current_cs.cs == NULL);
         cmd->state.xfer_upload_recording = false;
         hk_sync_xfer_end(cmd);
      }

      /* U2 re-merge: C1 -> bar(C->G) -> C2 -> bar(C->G) allows merging C1+C2 */
      {
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cmd);
         struct hk_cs *c2 = add(cmd, true);
         cmd->current_cs.cs = c2;
         c2->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         T("U2 later COMPUTE->GFX barrier lets C1 and C2 merge",
           !hk_sync_merge_delays(cmd, c1, c2));
      }
   }

   T("at least one chip tests CDM overlap splits", tested > 0);

   /* Multi-die G17D does not enable compute overlap splits. */
   const enum agx_chip excluded[] = {AGX_CHIP_G17D};
   for (unsigned i = 0; i < ARRAY_SIZE(excluded); ++i) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(excluded[i], true);
      struct hk_cs *c1 = add(cmd, true);
      cmd->current_cs.cs = c1;
      c1->stats.cmds = 1;
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      hk_sync_check_cs(cmd);
      T("multi-die G17D keeps C1 open (no extra CDM split)",
        cmd->current_cs.cs == c1);
   }
}

/* A compute barrier recorded while a compute stream is open names that stream
 * as its compute cut, and the cut covers every compute stream before it too.
 * Work after the barrier may go into the open stream only if the stream
 * already waits for the stream before it: the kernel may run earlier compute
 * streams of the queue on other firmware channels
 * (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL). */
static void
test_compute_self_cut(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Dispatch A in c1, which a timestamp or a render pass ended, then
          * unrelated dispatch X' in c2, a compute barrier, and dispatch B. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut: c2 does not wait for c1",
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: the barrier ends c2", cmd->current_cs.cs == NULL);
            T("self cut: c2 keeps its own waits",
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
            struct hk_cs *c3 = add(cmd, true);
            c3->stats.cmds = 1;
            T("self cut: B waits for c2 and the streams before it",
              c3->sync.dep[HK_SYNC_CDM].cut == c2);
            T("self cut: resolves", submit(new_queue(exact), cmd));
            T("self cut: B's barrier names c2",
              c2->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
              c3->sync.resolved.barrier[HK_SYNC_CDM] == c2->sync.resolved.index);
         }

         /* c2 already waits for c1: B goes into c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: a stream waiting for the one before it stays open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
         }

         /* The first compute stream has nothing before it. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            cmd->current_cs.cs = c1;
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: the first compute stream stays open",
              cmd->current_cs.cs == c1);
         }

         /* Compute, a barrier to graphics, a render, a barrier back to
          * compute: the barriers chain, so c2 waits for c1 and B goes into
          * c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            cmd->current_cs.cs = c1;
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
            hk_sync_check_cs(cmd);
            cmd->current_cs.cs = NULL;
            struct hk_cs *r1 = add(cmd, false);
            r1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut after a render: c2 waits for r1 and c1",
              c2->sync.dep[HK_SYNC_VDM].cut == r1 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut after a render: c2 stays open",
              cmd->current_cs.cs == c2);
         }

         /* A command that needs a stream after the barrier
          * (hk_sync_get_cs_after()): c2 ends. The fixture records into an
          * errored command buffer, which opens no new stream. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            struct hk_sync_dep none[HK_SYNC_NUM_SQ] = {0};
            hk_sync_get_cs_after(cmd, none);
            T("self cut: a command after the barrier ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* A pinned stream cannot end: it waits for c1 instead. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->sync.pin_cs = true;
            struct hk_sync_dep none[HK_SYNC_NUM_SQ] = {0};
            T("self cut: a pinned stream is kept",
              hk_sync_get_cs_after(cmd, none) == c2);
            T("self cut: a pinned stream waits for the stream before it",
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
         }

         /* A host-availability flush with c2 open. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            const VkMemoryBarrier2 host = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
               .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            };
            const VkDependencyInfo info = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &host,
            };
            /* Recorded into c2, or deferred to the end of the submission
             * where it follows every stream. */
            struct hk_cs *flush = hk_sync_host_flush(cmd, &info);
            T("self cut: a host flush in c2 makes c2 wait for c1",
              flush == c2 ? c2->sync.dep[HK_SYNC_CDM].cut == c1
                          : !flush && (cmd->sync.host_flush_kinds &
                                       HK_SYNC_COMPUTE));
         }

         /* A pure query-memory predecessor (HK_SYNC_STAMP or HK_SYNC_QRESET)
          * is never named by an application barrier: c2 stays open across a
          * compute barrier when no earlier HK_SYNC_ALL compute stream sits
          * behind it. */
         const uint16_t non_app[] = {HK_SYNC_STAMP, HK_SYNC_QRESET};
         for (unsigned k = 0; k < ARRAY_SIZE(non_app); ++k) {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = non_app[k];
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: pure query-memory predecessor keeps c2 open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* An earlier unwaited application compute stream behind a pure
          * HK_SYNC_STAMP stream still forces c2 to end across a barrier. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c0 = add(cmd, true);
            c0->stats.cmds = 1;
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s1 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: unwaited compute behind stamp stream still ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* Once c2 already waits for the earlier application compute stream
          * c0, an intervening pure HK_SYNC_STAMP stream s1 does not split c2
          * across a compute barrier. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c0 = add(cmd, true);
            c0->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s1 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut: c2 waits on c0 and skips intervening stamp stream",
              c2->sync.dep[HK_SYNC_CDM].cut == c0);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: intervening stamp stream keeps waited c2 open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c0);
         }

         /* A query/event caller through hk_sync_get_cs_after() with a
          * dependency on an earlier HK_SYNC_STAMP stream must still end c2
          * (or make a pinned c2 wait on the stamp stream) when a compute
          * barrier produced a self cut at c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_sync_dep qdep[HK_SYNC_NUM_SQ];
            hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, c2, qdep);
            cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_sync_get_cs_after(cmd, qdep);
            T("self cut: query scope after stamp stream still ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_sync_dep qdep[HK_SYNC_NUM_SQ];
            hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, c2, qdep);
            cmd->sync.pin_cs = true;
            T("self cut: pinned query scope after stamp stream waits on s0",
              hk_sync_get_cs_after(cmd, qdep) == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == s0);
         }
      }
   }
}

/* An end stamp on a compute command follows earlier compute commands through
 * the compute subqueue alone only while the kernel runs a queue's compute on
 * one firmware channel. */
static void
test_multi_channel_stamp(void)
{
   for (unsigned multi = 0; multi < 2; ++multi) {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *first = timestamp_cmd(AGX_CHIP_G17S, true);
      add(first, true)->stats.cmds = 1;
      T("multi-channel stamp: first submission resolves", submit(q, first));

      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (multi)
         dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      struct hk_cs *c2 = add(cmd, true);
      cmd->current_cs.cs = c2;
      c2->stats.cmds = 1;
      end_timestamp(cmd, 0);
      T("multi-channel stamp: the stamp ends c2",
        c2->timestamp.end.handle == 1 && !cmd->current_cs.cs);
      T("multi-channel stamp: c2 waits for c1 only with several channels",
        multi ? c2->sync.dep[HK_SYNC_CDM].cut == c1
              : c2->sync.dep[HK_SYNC_CDM].cut == NULL);
      T("multi-channel stamp: resolves", submit(q, cmd));
      T("multi-channel stamp: c2 waits for the compute prefix through c1 "
        "only with several channels",
        multi ? c2->sync.resolved.barrier[HK_SYNC_CDM] == c1->sync.resolved.index
              : c2->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   c2->sync.resolved.prior[HK_SYNC_CDM] == 0);

      /* The stamp on the first compute command of a submission waits for
       * the earlier submission's compute only with several channels. */
      struct hk_cmd_buffer *next = timestamp_cmd(AGX_CHIP_G17S, true);
      if (multi)
         hk_cmd_buffer_device(next)->dev.params.features |=
            DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      struct hk_cs *timed = add(next, true);
      next->current_cs.cs = timed;
      timed->stats.cmds = 1;
      end_timestamp(next, 1);
      T("multi-channel stamp: next submission resolves", submit(q, next));
      T("multi-channel stamp: the first stamp of a submission waits for the "
        "earlier one only with several channels",
        timed->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        (multi ? timed->sync.resolved.prior[HK_SYNC_CDM] != 0
               : timed->sync.resolved.prior[HK_SYNC_CDM] == 0));
   }
}

static void
test_retired_history(void)
{
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *compute = new_cmd();
   struct hk_cmd_buffer *render = new_cmd();
   add(compute, true);
   add(render, false);
   struct hk_cmd_buffer *empty = new_cmd();

   for (unsigned i = 1; i <= 2 * HK_SYNC_RETIRED_RING; ++i) {
      q->drm.timeline_value = i;
      struct hk_cmd_buffer *cb = (i & 1) ? compute : render;
      T("record a mixed-engine submission",
        hk_sync_resolve_submit(q, &cb, 1, false, false, 0, NULL));
   }
   uint64_t point = HK_SYNC_RETIRED_RING;
   T("an evicted point cannot credit a newer submission",
     hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
     q->sync.retired_ord[HK_SYNC_VDM] == 0 &&
     q->sync.retired_ord[HK_SYNC_CDM] == 0);
   for (unsigned i = 1; i <= HK_SYNC_RETIRED_RING; ++i) {
      ++point;
      T("consume only the completed prefix across wrap",
        hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
        q->sync.retired_ord[HK_SYNC_VDM] == point / 2 &&
        q->sync.retired_ord[HK_SYNC_CDM] == (point + 1) / 2 &&
        q->sync.retired_count == HK_SYNC_RETIRED_RING - i);
   }

   q->drm.timeline_value = point + 3;
   T("record higher point", hk_sync_resolve_submit(q, &render, 1, false, false, point, NULL));
   q->drm.timeline_value = point;
   T("record earlier point after completion check",
     hk_sync_resolve_submit(q, &compute, 1, false, false, point, NULL));
   T("repeated completion check sees the cumulative ordinals at the inserted point",
     hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
     q->sync.retired_ord[HK_SYNC_VDM] == point / 2 + 1 &&
     q->sync.retired_ord[HK_SYNC_CDM] == point / 2 + 1 &&
     q->sync.retired_count == 0);
}

static void
test_m5_as_update_barrier(void)
{
   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17C, true);
   struct hk_cs *deform = add(cmd, true);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *grid = add(cmd, true);

   const VkDependencyInfo *dep = hk_m5_update_barrier_info();
   uint16_t src, dst;
   hk_sync_dependency_kinds(dep, false, &src, &dst);
   T("M5 refit grid publication is a compute-only memory dependency",
     src == HK_SYNC_COMPUTE && dst == HK_SYNC_COMPUTE &&
        dep->pMemoryBarriers[0].srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT &&
        (dep->pMemoryBarriers[0].dstAccessMask & VK_ACCESS_2_SHADER_READ_BIT));
   hk_sync_barrier(cmd, src, dst);
   struct hk_cs *refit = add(cmd, true);
   T("M5 indirect refit waits for its grid",
     refit->sync.dep[HK_SYNC_CDM].cut == grid);

   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX_FRAG);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx = add(cmd, false);
   hk_sync_end_rendering(cmd, false);
   T("M5 refit leaves tiling waiting only for deformation",
     gfx->sync.dep_ta[HK_SYNC_CDM].cut == deform &&
        gfx->sync.dep[HK_SYNC_CDM].cut == refit);
   T("M5 refit preserves the resolved tiling split",
     submit(new_queue(true), cmd) && gfx->sync.resolved.ta_split);
}


static struct hk_cmd_buffer *
color_att_cmd(void)
{
   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17C, true);
   hk_cmd_buffer_device(cmd)->load_hazard_frag = true;
   return cmd;
}

static void
test_color_att_only_barrier_narrowing(void)
{
   const VkRect2D area_full = {{0, 0}, {256, 128}};
   const VkRect2D area_left = {{0, 0}, {128, 128}};
   const VkRect2D area_right = {{128, 0}, {128, 128}};
   const VkMemoryBarrier2 att_only_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_only_mb,
   };
   int img1_obj = 1, img2_obj = 2, img3_obj = 3;

   /* 1. Disjoint mip levels of the same image across COLOR_ATT_OUT ->
    * COLOR_ATT_OUT (blur-chain pattern): no vdm_barrier between mips. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, true, true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 1, 0, 1, 128, 64,
                                (VkRect2D){{0, 0}, {128, 64}}, false, true,
                                true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 2, 0, 1, 64, 32,
                                (VkRect2D){{0, 0}, {64, 32}}, false, false,
                                true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("disjoint mips resolve across color-att-only barrier", submit(q, cmd));
      T("disjoint mip r2 has no vdm barrier on r1",
        r1->sync.resolved.index == 1 && r2->sync.resolved.index == 2 &&
        waits_on_nothing(r2, HK_SYNC_VDM));
      T("disjoint mip r3 has no vdm barrier on r2",
        r3->sync.resolved.index == 3 && waits_on_nothing(r3, HK_SYNC_VDM));
   }

   /* 2. Disjoint images with non-overlapping GPU VA ranges: no vdm_barrier. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, true, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, true, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("disjoint images resolve across color-att-only barrier", submit(q, cmd));
      T("disjoint images have no vdm barrier",
        r1->sync.resolved.index == 1 && waits_on_nothing(r2, HK_SYNC_VDM));
   }

   /* 3. Same image, same mip, overlapping layer (even tile-disjoint & WAW):
    * MUST keep vdm_barrier (covers WAW and shared compression metadata). */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_left,
                                false, false, true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_right,
                                false, false, true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("same-subresource WAW resolves", submit(q, cmd));
      T("same-subresource WAW keeps fragment vdm barrier on r1",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 4. Different images with overlapping VA ranges (aliased memory): MUST wait. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 1, 0, 1, 128, 64,
                                (VkRect2D){{0, 0}, {128, 64}}, false, false,
                                true, 0x180000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("aliased VA images resolve", submit(q, cmd));
      T("aliased VA images keep fragment vdm barrier on r1",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* Full writes via shifted bindings. The last page of one plane can
    * alias the first page of the next even though the image starts differ.
    * A neighboring plane that only touches the end is disjoint.
    */
   const struct {
      uint64_t start, end;
      bool ordered, wait, full_ta_wait;
   } bindings[] = {
      {0x1fc000, 0x2fc000, true, true, false},
      {0x004000, 0x104000, true, true, false},
      {0x140000, 0x180000, true, true, false},
      {0x200000, 0x300000, true, false, false},
      /* On !load_hazard_frag (HAL200 two-pair), exact VA spans still allow
       * disjoint planes to overlap, while overlapping planes take a full
       * TA+FRAG barrier (not frag-only). */
      {0x200000, 0x300000, false, false, false},
      {0x1fc000, 0x2fc000, false, true, true},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); ++i) {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = bindings[i].ordered;
      q->sync.load_hazard_frag = bindings[i].ordered;
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x200000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *producer = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, bindings[i].start,
                                bindings[i].end);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *consumer = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("shifted attachment bindings resolve", submit(q, cmd));
      T("exact VA attachment barrier skips disjoint planes and orders overlaps",
        producer->sync.resolved.index == 1 &&
        (bindings[i].wait
            ? (consumer->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
               (!bindings[i].full_ta_wait ||
                consumer->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1))
            : waits_on_nothing(consumer, HK_SYNC_VDM)));
   }

   /* 5. Inexact footprints (producer or consumer): MUST wait. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img3_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprint_inexact(cmd);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("inexact footprints resolve", submit(q, cmd));
      T("inexact producer forces vdm barrier on r2",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      T("inexact consumer forces vdm barrier on r3",
        r2->sync.resolved.index == 2 &&
        r3->sync.resolved.barrier[HK_SYNC_VDM] == 2);
   }

   /* 6. HK_SYNC_GFX_MEM producer and retroactive consumer write: MUST wait. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_note_memory_write(cmd, r1);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img3_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      T("disjoint r3 initially skips r2", r3->sync.dep[HK_SYNC_VDM].cut == r1);
      hk_sync_note_memory_write(cmd, r3);
      hk_sync_end_rendering(cmd, false);

      T("gfx-mem producer and retroactive consumer resolve", submit(q, cmd));
      T("gfx-mem r1 forces barrier on r2",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      T("retroactive gfx-mem on r3 restores barrier on r2",
        r2->sync.resolved.index == 2 &&
        r3->sync.resolved.barrier[HK_SYNC_VDM] == 2);
   }

   /* 7. Execution dependency chain across deferred barrier + image barrier. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_image other_img = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x900000}},
      };

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      r1->sync.att_bloom = hk_sync_image_bloom(0x100000);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .image = hk_image_to_handle(&other_img),
      };
      const VkDependencyInfo ib_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &ib_dep, true);

      struct hk_cs *c1 = add(cmd, true);
      T("chained image barrier resolves", submit(q, cmd));
      T("chained image barrier preserves wait on deferred att_barrier_vdm r1",
        r1->sync.resolved.index == 1 &&
        c1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 8. Co-batched color-att-only memory barrier + image barrier does not
    * poison vdm_bloom_ok for the image barrier in the same call. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_image img_a = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x100000}},
      };

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_a.vk, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x100000);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x200000);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo batched = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &att_only_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &batched, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img3_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x300000);
      struct hk_cs *r3 = add(cmd, false);
      /* r3 samples img_a (0x100000) in fragment shader: must wait on r1 (which
       * wrote img_a), NOT r2 (which wrote img2). */
      hk_sync_frag_images(cmd, r3, hk_sync_image_bloom(0x100000));
      hk_sync_end_rendering(cmd, false);

      T("co-batched att-only + image barrier resolves", submit(q, cmd));
      T("co-batched att-only memory barrier does not poison image barrier bloom",
        r1->sync.resolved.index == 1 && r2->sync.resolved.index == 2 &&
        r3->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 9. In-pass query fallback and cross-CB tail carry. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = color_att_cmd();

      hk_sync_begin_rendering(cb1, false);
      hk_sync_pass_footprint_va(cb1, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cb1);
      struct hk_cs *r1 = add(cb1, false);
      hk_sync_end_rendering(cb1, false);

      hk_sync_pipeline_barrier_info(cb1, &att_only_dep, true);

      hk_sync_begin_rendering(cb1, false);
      hk_sync_pass_footprint_va(cb1, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cb1);
      struct hk_cs *r2 = add(cb1, false);
      cb1->current_cs.gfx = r2;
      T("r2 initially skips r1 before query", r2->sync.dep[HK_SYNC_VDM].cut == NULL);
      hk_sync_note_pass_query(cb1);
      cb1->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb1, false);
      hk_sync_fold_att_barrier(cb1);

      T("cb1 with in-pass query and folded tail resolves", submit(q, cb1));
      T("in-pass query restores barrier on r1",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      struct hk_cmd_buffer *cb2 = color_att_cmd();
      hk_sync_begin_rendering(cb2, false);
      hk_sync_pass_footprint_va(cb2, &img3_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cb2);
      struct hk_cs *r3 = add(cb2, false);
      hk_sync_end_rendering(cb2, false);

      T("cb2 after folded att_barrier resolves", submit(q, cb2));
      T("cross-CB tail carry waits on r1 from cb1",
        r3->sync.resolved.prior[HK_SYNC_VDM] == 1);
   }

   /* 10. Non-color-att-only memory barrier (e.g. FRAGMENT_SHADER or MEMORY_WRITE)
    * is NOT deferred. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      const VkMemoryBarrier2 wide_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      };
      const VkDependencyInfo wide_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &wide_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &wide_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("wide access memory barrier resolves", submit(q, cmd));
      T("wide access memory barrier is not deferred",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 11. Sampled-then-rendered WAR execution dependency: R1 renders X and
    * samples Y; color-att barrier; R2 renders Y -> R2 must wait on R1,
    * while R3 rendering unrelated Z does not. Repeat with a split after
    * the sample so the last stream has no image reads of its own. */
   for (unsigned split = 0; split < 2; ++split) {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      /* R1's fragment shader samples img2 (VA 0x200000). */
      r1->sync.read_img_bloom |= hk_sync_image_bloom(0x200000);
      if (split) {
         r1 = add(cmd, false);
         T("split render retains earlier sampled images",
           r1->sync.read_img_bloom == hk_sync_image_bloom(0x200000));
      }
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      /* R3 renders unrelated Z (VA 0x300000): disjoint attachment & read bloom. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img3_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* R2 renders Y (VA 0x200000), which R1 sampled: must wait on R1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("sampled-then-rendered WAR resolves", submit(q, cmd));
      T("unrelated Z after sampled-Y render does not wait on R1",
        waits_on_nothing(r3, HK_SYNC_VDM));
      T("render to sampled Y waits on R1 for WAR execution order",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 12. Consumer render whose attachments reach buffer memory
    * (m5_attachments_reach_memory) takes full att_barrier_vdm wait. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.m5_attachments_reach_memory = true;
      struct hk_cs *r2 = add(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory = false;
      hk_sync_end_rendering(cmd, false);

      T("memory-reaching consumer resolves", submit(q, cmd));
      T("memory-reaching consumer takes full att_barrier_vdm",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 13. Pre-graphics stream of a depth-only pass does not inherit
    * pass_att_wait (which belongs to HK_SYNC_GFX_FRAG). */
   {
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      T("depth pass has pass_att_wait == r1", cmd->sync.pass_att_wait == r1);

      cmd->state.gfx.render.color_att_count = 0;
      cmd->state.gfx.render.depth_att.iview =
         (struct hk_image_view *)(uintptr_t)1;
      struct hk_cs *r2 = add(cmd, false);
      cmd->current_cs.gfx = r2;
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
      cmd->current_cs.gfx = NULL;
      cmd->state.gfx.render.depth_att.iview = NULL;
      hk_sync_end_rendering(cmd, false);

      T("depth-only pre_gfx skips pass_att_wait",
        pre->sync.depth_only_pre_gfx && pre->sync.dep[HK_SYNC_VDM].cut == NULL);
   }

   /* 14. Query begun outside pass folds att_barrier_vdm; pass with one exact
    * and one inexact attachment takes full att_barrier_vdm. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);
      hk_sync_note_pass_query(cmd);
      T("out-of-pass query folds att_barrier_vdm",
        cmd->sync.att_barrier_vdm == NULL);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("out-of-pass query wait resolves", submit(q, cmd));
      T("pass after out-of-pass query waits on r1",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprint(cmd, &img3_obj, 0, 0, 1, 256, 128, area_full,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("mixed exact/inexact pass resolves", submit(q, cmd));
      T("mixed exact/inexact pass takes full att_barrier_vdm",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 15. Image classification is required to defer attachment barriers;
    * without load_hazard_frag, disjoint exact-VA attachments can still defer,
    * while overlapping or fallback waits take a full TA+FRAG VDM wait. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = true;

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, false);
      T("missing image_class prevents deferring the attachment barrier",
        cmd->sync.att_barrier_vdm == NULL);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("fallback attachment barrier resolves", submit(q, cmd));
      T("fallback attachment barrier keeps full VDM wait",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }
   {
      struct hk_queue *q = new_queue(false);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img1_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);
      T("HAL200 !load_hazard_frag defers exact-VA attachment barrier",
        cmd->sync.att_barrier_vdm == r1);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img2_obj, 0, 0, 1, 256, 128, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("HAL200 !load_hazard_frag disjoint pass resolves", submit(q, cmd));
      T("HAL200 !load_hazard_frag disjoint pass skips VDM wait",
        waits_on_nothing(r2, HK_SYNC_VDM));
   }

   /* 16. Attachment-optimal layout (shader_read_layout=false) without a layout
    * transition skips WAR against read_img_bloom=UINT64_MAX; GENERAL
    * (shader_read_layout=true) keeps WAR; depth/non-shader-read
    * (color_war_eligible=false) skips WAR. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img1_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      r1->sync.read_img_bloom = UINT64_MAX;
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      /* R2: COLOR_ATTACHMENT_OPTIMAL (shader_read_layout=false), no transition -> skips R1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img2_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* R3: non-shader-read attachment (war_eligible=false) -> skips R1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img3_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, false,
                                       true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* R4: GENERAL (shader_read_layout=true, war_eligible=true) -> waits on R1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img2_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       true, 0x400000, 0x480000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r4 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("layout-aware WAR resolves", submit(q, cmd));
      T("COLOR_ATTACHMENT_OPTIMAL without transition skips UAB WAR",
        waits_on_nothing(r2, HK_SYNC_VDM));
      T("non-shader-read attachment skips UAB WAR",
        waits_on_nothing(r3, HK_SYNC_VDM));
      T("GENERAL shader-read-eligible attachment keeps WAR against UAB",
        r4->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 17. Unwaited layout transition (oldLayout != newLayout) raises
    * att_transition_bloom so COLOR_ATTACHMENT_OPTIMAL still waits on R1. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_image img_b = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x200000}},
      };

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img1_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x100000);
      struct hk_cs *r1 = add(cmd, false);
      r1->sync.read_img_bloom = UINT64_MAX;
      hk_sync_end_rendering(cmd, false);

      const VkImageMemoryBarrier2 trans_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .image = hk_image_to_handle(&img_b),
      };
      const VkDependencyInfo trans_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &att_only_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &trans_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &trans_dep, true);
      T("narrowed image barrier does not raise blanket req[GFX_FRAG][VDM]",
        cmd->sync.att_barrier_vdm == r1 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == NULL);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_b.vk, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("layout-transition WAR resolves", submit(q, cmd));
      T("transitioned COLOR_ATTACHMENT_OPTIMAL waits on R1 for WAR",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 18. Batched color-att memory barrier + depth image barrier transitioning
    * a sampled depth image from DEPTH_STENCIL_READ_ONLY_OPTIMAL to
    * DEPTH_ATTACHMENT_OPTIMAL preserves WAR against R1's fragment read, and a
    * subsequent full GFX -> GFX_FRAG barrier clears att_barrier_vdm. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_image img_d = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x200000}},
      };

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img1_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x100000);
      struct hk_cs *r1 = add(cmd, false);
      /* R1's fragment shader samples depth image D (VA 0x200000). */
      r1->sync.read_img_bloom |= hk_sync_image_bloom(0x200000);
      hk_sync_end_rendering(cmd, false);

      const VkImageMemoryBarrier2 depth_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .image = hk_image_to_handle(&img_d),
      };
      const VkDependencyInfo mixed_depth_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &att_only_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &depth_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &mixed_depth_dep, true);
      T("batched depth image barrier stays narrowed on att_bloom",
        cmd->sync.att_barrier_vdm == r1 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == NULL);

      /* R2 writes disjoint C2 and depth D (war_eligible=true, attachment-optimal). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img3_obj, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x300000, 0x380000);
      hk_sync_pass_footprint_va_layout(cmd, &img_d.vk, 0, 0, 1, 256, 128,
                                       area_full, false, false, true, true,
                                       false, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("batched depth-transition WAR resolves", submit(q, cmd));
      T("depth attachment after sampled read + batched color barrier waits on R1",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);

      /* A subsequent full GFX -> GFX_FRAG barrier covering att_barrier_vdm clears it. */
      const VkMemoryBarrier2 full_frag_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo full_frag_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &full_frag_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &full_frag_dep, true);
      T("full GFX -> GFX_FRAG barrier clears covered att_barrier_vdm",
        cmd->sync.att_barrier_vdm == NULL);
   }

   /* 19. 6-mip R11 bloom/downsample chain (512x256..16x8, single layer of a
    * 32-layer array) after a common predecessor R0 + C0: every mip uses
    * COLOR_ATTACHMENT_OPTIMAL (shader_read_layout=false) and exact per-mip
    * subresource spans, separated only by vkd3d-style COLOR_ATT_OUT ->
    * COLOR_ATT_OUT memory barriers. All 6 mips share R0 as their VDM barrier
    * (zero inter-mip VDM waits), and a closing compute barrier after mip 5
    * waits on all 6 mips (R6). */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      const uint64_t plane_base = 0x10000000ull;
      const uint64_t plane_end = plane_base + 0x1580000ull;
      static const uint32_t mip_w[6] = {512, 256, 128, 64, 32, 16};
      static const uint32_t mip_h[6] = {256, 128, 64, 32, 16, 8};
      static const uint64_t mip_off[7] = {
         0x000000, 0x080000, 0x0a0000, 0x0a8000, 0x0aa000, 0x0aa800, 0x0ab000,
      };
      const VkMemoryBarrier2 pre_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo pre_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &pre_mb,
      };

      /* Common predecessor render + compute before the 6-mip chain. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(cmd, &img2_obj, 0, 0, 1, 256, 128,
                                      area_full, false, false, true, true,
                                      false, 0x20000000ull, 0x20100000ull,
                                      0x20000000ull, 0x20100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r0 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      struct hk_cs *c0 = add(cmd, true);
      hk_sync_pipeline_barrier_info(cmd, &pre_dep, true);

      struct hk_cs *mips[6];
      for (unsigned m = 0; m < 6; ++m) {
         const VkRect2D area = {{0, 0}, {mip_w[m], mip_h[m]}};
         hk_sync_begin_rendering(cmd, false);
         hk_sync_pass_footprint_va_spans(
            cmd, &img1_obj, m, 3, 4, mip_w[m], mip_h[m], area, false, true,
            true, true, false, plane_base, plane_end,
            plane_base + mip_off[m], plane_base + mip_off[m + 1], 0, 0);
         hk_sync_pass_footprints_done(cmd);
         mips[m] = add(cmd, false);
         /* Simulate descriptor-buffer fragment reads (read_img_bloom=ALL):
          * COLOR_ATTACHMENT_OPTIMAL without an unwaited transition cannot be
          * legally sampled, so WAR does not serialize disjoint mips. */
         mips[m]->sync.read_img_bloom = UINT64_MAX;
         hk_sync_end_rendering(cmd, false);
         hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);
      }

      /* Closing compute consumes all 6 mips via COLOR_ATT_OUT -> COMPUTE. */
      const VkMemoryBarrier2 post_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo post_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &post_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &post_dep, true);
      struct hk_cs *c1 = add(cmd, true);

      T("6-mip R11 chain resolves", submit(q, cmd));
      T("all 6 R11 mips wait only on common predecessor r0 and c0",
        r0->sync.resolved.index == 1 && c0->sync.resolved.index == 1 &&
        mips[0]->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        mips[1]->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        mips[2]->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        mips[3]->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        mips[4]->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        mips[5]->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      T("closing compute waits for the entire 6-mip chain",
        c1->sync.resolved.barrier[HK_SYNC_VDM] ==
           mips[5]->sync.resolved.index);
   }

   /* 20. Exact subresource byte-span checks for compressed metadata tails
    * and whole-plane fallbacks:
    * - Negative: compressed mip 0 vs uncompressed mip tail (mip 5) on the
    *   same layer has disjoint data spans but overlapping layer metadata ->
    *   MUST keep the VDM barrier.
    * - Positive: compressed mip 0 on layer 0 vs uncompressed mip tail on
    *   layer 1 has disjoint data AND metadata -> skips VDM barrier.
    * - Positive: compressed mip 0 vs compressed mip 1 on the same layer with
    *   disjoint cacheline-aligned metadata slices -> skips VDM barrier.
    * - Negative: whole-plane subresource fallback (unaligned layout) on two
    *   different mips -> MUST keep the VDM barrier.
    * - Negative: mixed spans (one side has subresource spans, other doesn't)
    *   -> fails closed and MUST keep the VDM barrier. */
   {
      const uint64_t plane_base = 0x30000000ull;
      const uint64_t plane_end = 0x30400000ull;
      const uint64_t meta_l0 = 0x30300000ull;
      const uint64_t meta_l1 = 0x30320000ull;

      /* (a) Same layer, compressed mip 0 vs uncompressed mip tail (full layer
       * metadata): MUST wait. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 0, 0, 1, 256, 128, area_full, false, false, true,
         true, false, plane_base, plane_end, plane_base, plane_base + 0x80000,
         meta_l0, meta_l0 + 0x10000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 5, 0, 1, 8, 4, (VkRect2D){{0, 0}, {8, 4}}, false,
         false, true, true, false, plane_base, plane_end,
         plane_base + 0xaa000, plane_base + 0xaa800, meta_l0,
         meta_l0 + 0x20000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("compressed mip-tail same-layer case resolves", submit(q, cmd));
      T("compressed mip 0 -> same-layer mip tail MUST keep VDM barrier",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      /* (b) Different layers, compressed mip 0 (layer 0) vs uncompressed mip
       * tail (layer 1): disjoint data + metadata -> no wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 0, 0, 1, 256, 128, area_full, false, false, true,
         true, false, plane_base, plane_end, plane_base, plane_base + 0x80000,
         meta_l0, meta_l0 + 0x10000);
      hk_sync_pass_footprints_done(cmd);
      r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 5, 1, 2, 8, 4, (VkRect2D){{0, 0}, {8, 4}}, false,
         false, true, true, false, plane_base, plane_end,
         plane_base + 0x1aa000, plane_base + 0x1aa800, meta_l1,
         meta_l1 + 0x20000);
      hk_sync_pass_footprints_done(cmd);
      r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("compressed mip-tail cross-layer case resolves", submit(q, cmd));
      T("compressed mip 0 (L0) -> mip tail (L1) skips VDM barrier",
        r1->sync.resolved.index == 1 && waits_on_nothing(r2, HK_SYNC_VDM));

      /* (c) Same layer, compressed mip 0 vs compressed mip 1 with disjoint
       * metadata slices -> no wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 0, 0, 1, 256, 128, area_full, false, false, true,
         true, false, plane_base, plane_end, plane_base, plane_base + 0x80000,
         meta_l0, meta_l0 + 0x10000);
      hk_sync_pass_footprints_done(cmd);
      r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 1, 0, 1, 128, 64, (VkRect2D){{0, 0}, {128, 64}},
         false, false, true, true, false, plane_base, plane_end,
         plane_base + 0x80000, plane_base + 0xa0000, meta_l0 + 0x10000,
         meta_l0 + 0x14000);
      hk_sync_pass_footprints_done(cmd);
      r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("compressed disjoint mip0/mip1 resolves", submit(q, cmd));
      T("compressed disjoint mip0/mip1 skips VDM barrier",
        r1->sync.resolved.index == 1 && waits_on_nothing(r2, HK_SYNC_VDM));

      /* (d) Whole-plane subresource fallback on different mips -> MUST wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 0, 0, 1, 256, 128, area_full, false, false, true,
         true, false, plane_base, plane_end, plane_base, plane_end, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 1, 0, 1, 128, 64, (VkRect2D){{0, 0}, {128, 64}},
         false, false, true, true, false, plane_base, plane_end, plane_base,
         plane_end, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("whole-plane fallback resolves", submit(q, cmd));
      T("whole-plane fallback on different mips MUST keep VDM barrier",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      /* (e) Mixed spans (one side has spans, other doesn't) -> MUST wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img1_obj, 0, 0, 1, 256, 128, area_full, false, false, true,
         true, false, plane_base, plane_end, plane_base, plane_base + 0x80000,
         meta_l0, meta_l0 + 0x10000);
      hk_sync_pass_footprints_done(cmd);
      r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(
         cmd, &img1_obj, 1, 0, 1, 128, 64, (VkRect2D){{0, 0}, {128, 64}},
         false, false, true, true, false, plane_base, plane_end);
      hk_sync_pass_footprints_done(cmd);
      r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("mixed span vs legacy footprint resolves", submit(q, cmd));
      T("mixed span vs legacy footprint on different mips MUST keep VDM barrier",
        r1->sync.resolved.index == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 21. Attachment-only VkImageMemoryBarrier2 (including depth/stencil
    * EARLY|LATE_FRAGMENT_TESTS | COLOR_ATTACHMENT_OUTPUT -> same, access
    * COLOR_ATTACHMENT_WRITE | DEPTH_STENCIL_ATTACHMENT_WRITE) defers into
    * att_barrier_vdm for exact per-subresource checking:
    * - (a) 6 cubemap faces with disjoint color + depth layers: zero inter-face
    *   VDM barriers, while a closing compute barrier waits on all 6 faces.
    * - (b) 2 cubemap faces sharing a single 2D depth layer: MUST keep VDM
    *   barrier (strictly preserving dependent render ordering).
    * - (c) 2 renders targeting the same cubemap layer: MUST keep VDM barrier.
    * - (d) Aliasing image (has_va_alias != 0) or non-attachment access: NOT
    *   narrowed, keeps blanket VDM barrier. */
   {
      struct hk_image cube_rt0 = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x40000000ull}},
      };
      struct hk_image cube_rt1 = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x41000000ull}},
      };
      struct hk_image cube_ds = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x42000000ull}},
      };
      const VkImageMemoryBarrier2 face_ibs[3] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&cube_rt0),
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&cube_rt1),
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&cube_ds),
         },
      };
      const VkDependencyInfo face_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 3,
         .pImageMemoryBarriers = face_ibs,
      };
      const VkRect2D area_512 = {{0, 0}, {512, 512}};
      const uint64_t face_stride = 0x100000ull;

      /* (a) 6 disjoint cubemap faces (rt0 + rt1 + ds). */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_cs *faces[6];
      for (unsigned f = 0; f < 6; ++f) {
         hk_sync_begin_rendering(cmd, false);
         hk_sync_pass_footprint_va_spans(
            cmd, &cube_rt0.vk, 0, f, f + 1, 512, 512, area_512, false, false,
            true, true, false, 0x40000000ull, 0x40600000ull,
            0x40000000ull + f * face_stride,
            0x40000000ull + (f + 1) * face_stride, 0, 0);
         hk_sync_pass_footprint_va_spans(
            cmd, &cube_rt1.vk, 0, f, f + 1, 512, 512, area_512, false, false,
            true, true, false, 0x41000000ull, 0x41600000ull,
            0x41000000ull + f * face_stride,
            0x41000000ull + (f + 1) * face_stride, 0, 0);
         hk_sync_pass_footprint_va_spans(
            cmd, &cube_ds.vk, 0, f, f + 1, 512, 512, area_512, false, false,
            true, true, false, 0x42000000ull, 0x42600000ull,
            0x42000000ull + f * face_stride,
            0x42000000ull + (f + 1) * face_stride, 0, 0);
         hk_sync_pass_footprints_done(cmd);
         cmd->state.gfx.render.att_bloom =
            hk_sync_image_bloom(0x40000000ull) |
            hk_sync_image_bloom(0x41000000ull) |
            hk_sync_image_bloom(0x42000000ull);
         faces[f] = add(cmd, false);
         hk_sync_end_rendering(cmd, false);
         if (f < 5)
            hk_sync_pipeline_barrier_info(cmd, &face_dep, true);
      }
      const VkImageMemoryBarrier2 post_cs_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .image = hk_image_to_handle(&cube_rt0),
      };
      const VkDependencyInfo post_cs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &post_cs_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &post_cs_dep, true);
      struct hk_cs *c_light = add(cmd, true);

      T("6-face cubemap att-only image barriers resolve", submit(q, cmd));
      bool faces_independent = true;
      for (unsigned f = 0; f < 6; ++f) {
         faces_independent &=
            faces[f]->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE;
      }
      T("6 disjoint cubemap faces have zero inter-face VDM barriers",
        faces_independent);
      T("closing compute waits for all 6 cubemap faces",
        c_light->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[5]->sync.resolved.index);

      /* (b) Shared 2D depth buffer across two cubemap color faces: MUST wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt0.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x40000000ull, 0x40600000ull, 0x40000000ull,
         0x40100000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x42000000ull, 0x42100000ull, 0x42000000ull,
         0x42100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom =
         hk_sync_image_bloom(0x40000000ull) | hk_sync_image_bloom(0x42000000ull);
      struct hk_cs *f0 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &face_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt0.vk, 0, 1, 2, 512, 512, area_512, false, false, true,
         true, false, 0x40000000ull, 0x40600000ull, 0x40100000ull,
         0x40200000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x42000000ull, 0x42100000ull, 0x42000000ull,
         0x42100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *f1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("shared-depth cubemap faces resolve", submit(q, cmd));
      T("shared 2D depth layer MUST keep VDM barrier on face 0",
        f0->sync.resolved.index == 1 &&
        f1->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      /* (c) Overlapping same cubemap layer: MUST wait. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt0.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x40000000ull, 0x40600000ull, 0x40000000ull,
         0x40100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x40000000ull);
      f0 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &face_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt0.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x40000000ull, 0x40600000ull, 0x40000000ull,
         0x40100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      f1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("same cubemap layer resolves", submit(q, cmd));
      T("same cubemap layer MUST keep VDM barrier on face 0",
        f0->sync.resolved.index == 1 &&
        f1->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      /* (d) Aliasing image (has_va_alias != 0) falls back to blanket wait. */
      struct hk_image alias_img = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .has_va_alias = 1,
         .planes = {{.addr = 0x43000000ull}},
      };
      VkImageMemoryBarrier2 alias_ib = face_ibs[0];
      alias_ib.image = hk_image_to_handle(&alias_img);
      const VkDependencyInfo alias_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &alias_ib,
      };
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt0.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x40000000ull, 0x40600000ull, 0x40000000ull,
         0x40100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      f0 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &alias_dep, true);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt1.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x41000000ull, 0x41600000ull, 0x41000000ull,
         0x41100000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      f1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("aliasing att-only image barrier resolves", submit(q, cmd));
      T("aliasing att-only image barrier keeps blanket VDM wait",
        f0->sync.resolved.index == 1 &&
        f1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 22. Deferred read_img_bloom filtering for non-aliasing
    * ATTACHMENT -> FRAGMENT_SHADER (SHADER_READ) VkImageMemoryBarrier2:
    * - (a) 5 disjoint 32x32 cubemap faces separated by COLOR_ATT_OUT ->
    *   FRAGMENT|PRE_RASTER|COMPUTE (SHADER_READ) image barriers: faces 1..4
    *   do not read the cubemap -> zero inter-face VDM barriers; a later render
    *   sampling the cubemap waits on face 4; compute waits on face 4.
    * - (b) Unrelated sampled image does not trigger wait; untracked
    *   UINT64_MAX read fails closed and waits on face 4.
    * - (c) Meta render (in_meta) fails closed and waits on deferred barrier.
    * - (d) Table overflow (> HK_SYNC_FRAG_IMG_BARRIERS distinct images) folds
    *   all entries into blanket req[GFX_FRAG][VDM].
    * - (e) ALIAS_BIT image and execution-only (dstAccessMask == 0) barriers
    *   are NOT deferred. */
   {
      struct hk_image sky_cube = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x50000000ull}},
      };
      const VkImageMemoryBarrier2 sky_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .image = hk_image_to_handle(&sky_cube),
      };
      const VkDependencyInfo sky_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &sky_ib,
      };
      const VkRect2D area_32 = {{0, 0}, {32, 32}};

      /* (a) + (b) 5 disjoint sky cubemap faces + unrelated reader + sky reader +
       * untracked reader + compute reader. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();
      struct hk_cs *faces[5];
      for (unsigned f = 0; f < 5; ++f) {
         hk_sync_begin_rendering(cmd, false);
         hk_sync_pass_footprint_va_spans(
            cmd, &sky_cube.vk, 0, f, f + 1, 32, 32, area_32, false, false, true,
            true, false, 0x50000000ull, 0x50050000ull,
            0x50000000ull + f * 0x10000ull,
            0x50000000ull + (f + 1) * 0x10000ull, 0, 0);
         hk_sync_pass_footprints_done(cmd);
         cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ull);
         faces[f] = add(cmd, false);
         /* Face draws read an unrelated texture (0x60000000). */
         faces[f]->sync.read_img_bloom |= hk_sync_image_bloom(0x60000000ull);
         hk_sync_frag_images(cmd, faces[f], faces[f]->sync.read_img_bloom);
         hk_sync_end_rendering(cmd, false);
         hk_sync_pipeline_barrier_info(cmd, &sky_dep, true);
      }
      T("5 same-image att->frag-read barriers coalesce into 1 deferred slot",
        cmd->sync.frag_img_barrier_count == 1 &&
        cmd->sync.frag_img_barrier_max_vdm == faces[4]);

      /* Unrelated render sampling another image does not wait. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img2_obj, 0, 0, 1, 256, 128, area_full, false, false, true, true,
         false, 0x61000000ull, 0x61100000ull, 0x61000000ull, 0x61100000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_unrel = add(cmd, false);
      r_unrel->sync.read_img_bloom |= hk_sync_image_bloom(0x62000000ull);
      hk_sync_frag_images(cmd, r_unrel, r_unrel->sync.read_img_bloom);
      hk_sync_end_rendering(cmd, false);

      /* Render sampling sky_cube waits on face 4 (index 5). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img3_obj, 0, 0, 1, 256, 128, area_full, false, false, true, true,
         false, 0x63000000ull, 0x63100000ull, 0x63000000ull, 0x63100000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_sky = add(cmd, false);
      r_sky->sync.read_img_bloom |= hk_sync_image_bloom(0x50000000ull);
      hk_sync_frag_images(cmd, r_sky, r_sky->sync.read_img_bloom);
      hk_sync_end_rendering(cmd, false);

      /* Render with untracked descriptor buffer (UINT64_MAX) fails closed. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img3_obj, 0, 1, 2, 256, 128, area_full, false, false, true, true,
         false, 0x63000000ull, 0x63200000ull, 0x63100000ull, 0x63200000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_untracked = add(cmd, false);
      hk_sync_frag_images(cmd, r_untracked, UINT64_MAX);
      hk_sync_end_rendering(cmd, false);

      /* Vertex shader sampling unrelated image does not wait; sampling
       * sky_cube waits on face 4 (both TA and fragment); untracked vertex
       * image reader fails closed on face 4. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img3_obj, 0, 2, 3, 256, 128, area_full, false, false, true, true,
         false, 0x63000000ull, 0x63500000ull, 0x63200000ull, 0x63300000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_vtx_unrel = add(cmd, false);
      hk_sync_vertex_images_bloom(cmd, r_vtx_unrel,
                                  hk_sync_image_bloom(0x62000000ull));
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img3_obj, 0, 3, 4, 256, 128, area_full, false, false, true, true,
         false, 0x63000000ull, 0x63500000ull, 0x63300000ull, 0x63400000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_vtx_sky = add(cmd, false);
      hk_sync_vertex_images_bloom(cmd, r_vtx_sky,
                                  hk_sync_image_bloom(0x50000000ull));
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img3_obj, 0, 4, 5, 256, 128, area_full, false, false, true, true,
         false, 0x63000000ull, 0x63500000ull, 0x63400000ull, 0x63500000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_vtx_unsafe = add(cmd, false);
      hk_sync_vertex_images(cmd, r_vtx_unsafe);
      hk_sync_end_rendering(cmd, false);

      /* Compute reader still waits on face 4 via normal HK_SYNC_COMPUTE. */
      struct hk_cs *c_sky = add(cmd, true);

      T("deferred att->frag-read resolves", submit(q, cmd));
      bool sky_faces_free = true;
      for (unsigned f = 0; f < 5; ++f) {
         sky_faces_free &=
            faces[f]->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE;
      }
      T("5 sky cubemap faces have zero inter-face VDM barriers",
        sky_faces_free);
      T("unrelated fragment reader has no VDM barrier",
        r_unrel->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("sky fragment reader waits on face 4",
        r_sky->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index);
      T("untracked UINT64_MAX fragment reader fails closed on face 4",
        r_untracked->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index);
      T("unrelated vertex image reader has no VDM barrier",
        r_vtx_unrel->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r_vtx_unrel->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("sky vertex image reader waits on face 4",
        r_vtx_sky->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index &&
        r_vtx_sky->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index);
      T("unsafe vertex image reader fails closed on face 4",
        r_vtx_unsafe->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index &&
        r_vtx_unsafe->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index);
      T("compute consumer still waits on face 4",
        c_sky->sync.resolved.barrier[HK_SYNC_VDM] ==
           faces[4]->sync.resolved.index);

      /* (c) Meta render fails closed and waits on deferred barrier. */
      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &sky_cube.vk, 0, 0, 1, 32, 32, area_32, false, false, true, true,
         false, 0x50000000ull, 0x50010000ull, 0x50000000ull, 0x50010000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ull);
      struct hk_cs *r_prod = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      hk_sync_pipeline_barrier_info(cmd, &sky_dep, true);

      cmd->in_meta = true;
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &img2_obj, 0, 0, 1, 256, 128, area_full, false, false, true, true,
         false, 0x61000000ull, 0x61100000ull, 0x61000000ull, 0x61100000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r_meta = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      cmd->in_meta = false;
      T("meta consumer after deferred att->frag-read resolves", submit(q, cmd));
      T("meta consumer fails closed on producer",
        r_prod->sync.resolved.index == 1 &&
        r_meta->sync.resolved.barrier[HK_SYNC_VDM] == 1);

      /* (d) Table overflow (> HK_SYNC_FRAG_IMG_BARRIERS distinct blooms) folds
       * into blanket req[HK_SYNC_GFX_FRAG][VDM]. */
      q = new_queue(true);
      cmd = color_att_cmd();
      struct hk_image imgs[HK_SYNC_FRAG_IMG_BARRIERS + 1];
      struct hk_cs *last_r = NULL;
      uint64_t seen_bloom = 0;
      uint64_t next_va = 0x70000000ull;
      for (unsigned k = 0; k <= HK_SYNC_FRAG_IMG_BARRIERS; ++k) {
         while (seen_bloom & hk_sync_image_bloom(next_va))
            next_va += 0x10000ull;
         const uint64_t va = next_va;
         seen_bloom |= hk_sync_image_bloom(va);
         next_va += 0x10000ull;
         imgs[k] = (struct hk_image){
            .vk = {
               .base = {.type = VK_OBJECT_TYPE_IMAGE},
               .tiling = VK_IMAGE_TILING_OPTIMAL,
            },
            .plane_count = 1,
            .planes = {{.addr = va}},
         };
         hk_sync_begin_rendering(cmd, false);
         hk_sync_pass_footprint_va_spans(
            cmd, &imgs[k].vk, 0, 0, 1, 32, 32, area_32, false, false, true,
            true, false, va, va + 0x10000ull, va, va + 0x10000ull, 0, 0);
         hk_sync_pass_footprints_done(cmd);
         cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(va);
         last_r = add(cmd, false);
         hk_sync_end_rendering(cmd, false);
         VkImageMemoryBarrier2 ib = sky_ib;
         ib.image = hk_image_to_handle(&imgs[k]);
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         hk_sync_pipeline_barrier_info(cmd, &dep, true);
      }
      T("overflow clears deferred table and folds into req[GFX_FRAG][VDM]",
        cmd->sync.frag_img_barrier_count == 0 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
           last_r);

      /* (e) ALIAS_BIT image and execution-only (dstAccessMask == 0) barriers
       * are NOT deferred. */
      q = new_queue(true);
      cmd = color_att_cmd();
      struct hk_image alias_sky = sky_cube;
      alias_sky.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      alias_sky.va_bind_tracked = true;
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &alias_sky.vk, 0, 0, 1, 32, 32, area_32, false, false, true, true,
         false, 0x50000000ull, 0x50010000ull, 0x50000000ull, 0x50010000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ull);
      r_prod = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      VkImageMemoryBarrier2 alias_sky_ib = sky_ib;
      alias_sky_ib.image = hk_image_to_handle(&alias_sky);
      const VkDependencyInfo alias_sky_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &alias_sky_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &alias_sky_dep, true);
      T("ALIAS_BIT att->frag-read barrier is not deferred",
        cmd->sync.frag_img_barrier_count == 0 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
           r_prod);

      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &sky_cube.vk, 0, 0, 1, 32, 32, area_32, false, false, true, true,
         false, 0x50000000ull, 0x50010000ull, 0x50000000ull, 0x50010000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ull);
      r_prod = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      VkImageMemoryBarrier2 exec_only_ib = sky_ib;
      exec_only_ib.dstAccessMask = 0;
      const VkDependencyInfo exec_only_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &exec_only_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &exec_only_dep, true);
      T("execution-only att->frag-read barrier is not deferred",
        cmd->sync.frag_img_barrier_count == 0 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
           r_prod);

      q = new_queue(true);
      cmd = color_att_cmd();
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &sky_cube.vk, 0, 0, 1, 32, 32, area_32, false, false, true, true,
         false, 0x50000000ull, 0x50010000ull, 0x50000000ull, 0x50010000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x50000000ull);
      r_prod = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      VkImageMemoryBarrier2 top_frag_ib = sky_ib;
      top_frag_ib.dstStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkDependencyInfo top_frag_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &top_frag_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &top_frag_dep, true);
      T("TOP_OF_PIPE | FRAGMENT_SHADER att->frag-read barrier is not deferred",
        cmd->sync.frag_img_barrier_count == 0 &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
           r_prod &&
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut ==
           r_prod);
   }

   /* Split depth/stencil (D32_SFLOAT_S8_UINT, 2 planes) + sequence-bound
    * att_transition_vdm (cubemap G-buffer pattern: prior render R0 -> layout
    * transition B1 -> face 0 R1 (with descriptor-buffer UINT64_MAX read bloom)
    * -> attachment-only barrier B2 (oldLayout == newLayout) -> face 1 R2).
    * Disjoint faces must not serialize R2 behind R1 while still preserving B1
    * against R0; overlapping faces or a new layout transition in B2 must
    * serialize strictly. */
   {
      struct hk_image cube_rt = {0};
      cube_rt.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      cube_rt.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      cube_rt.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      cube_rt.plane_count = 1;
      cube_rt.planes[0].addr = 0x60000000ull;
      cube_rt.planes[0].layout.size_B = 0x600000ull;

      struct hk_image cube_ds = {0};
      cube_ds.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      cube_ds.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      cube_ds.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      cube_ds.plane_count = 2;
      cube_ds.planes[0].addr = 0x61000000ull; /* depth plane */
      cube_ds.planes[0].layout.size_B = 0x600000ull;
      cube_ds.planes[1].addr = 0x62000000ull; /* stencil plane */
      cube_ds.planes[1].layout.size_B = 0x180000ull;

      struct hk_image prev_img = {0};
      prev_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      prev_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      prev_img.vk.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      prev_img.plane_count = 1;
      prev_img.planes[0].addr = 0x63000000ull;
      prev_img.planes[0].layout.size_B = 0x10000ull;

      const VkRect2D area_512 = {.extent = {512, 512}};
      const uint64_t cube_bloom = hk_sync_image_bloom(0x60000000ull) |
                                  hk_sync_image_bloom(0x61000000ull) |
                                  hk_sync_image_bloom(0x62000000ull);

      /* 1. R0 (reads arbitrary images) -> B1 (layout transition on cubemap
       * rt + ds) -> R1 (face 0, descriptor-buffer read_img_bloom=UINT64_MAX)
       * -> B2 (att-only oldLayout == newLayout) -> R2 (face 1). */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = color_att_cmd();

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &prev_img.vk, 0, 0, 1, 32, 32, area_512, false, false, true, true,
         false, 0x63000000ull, 0x63010000ull, 0x63000000ull, 0x63010000ull, 0,
         0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x63000000ull);
      struct hk_cs *r0 = add(cmd, false);
      r0->sync.read_img_bloom = UINT64_MAX;
      hk_sync_end_rendering(cmd, false);

      /* B1: layout transition on cube_rt and cube_ds before face 0, using
       * att-only stages so att_transition_bloom + att_transition_vdm track R0
       * without folding via frag_cut. */
      const VkImageMemoryBarrier2 b1_ibs[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = vk_image_to_handle(&cube_rt.vk),
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = vk_image_to_handle(&cube_ds.vk),
         },
      };
      const VkDependencyInfo b1_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = b1_ibs,
      };
      hk_sync_pipeline_barrier_info(cmd, &b1_dep, true);
      T("B1 records att_transition_vdm at R0",
        cmd->sync.att_transition_vdm == r0 &&
        (cmd->sync.att_transition_bloom & cube_bloom) == cube_bloom);

      /* R1: face 0 with split D32_S8 (depth plane + stencil plane) and color,
       * descriptor-buffer read_img_bloom == UINT64_MAX. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x60000000ull, 0x60600000ull, 0x60000000ull,
         0x60100000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x61000000ull, 0x61600000ull, 0x61000000ull,
         0x61100000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 0, 1, 512, 512, area_512, false, false, true,
         true, false, 0x62000000ull, 0x62180000ull, 0x62000000ull,
         0x62040000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = cube_bloom;
      struct hk_cs *r1 = add(cmd, false);
      r1->sync.read_img_bloom = UINT64_MAX;
      hk_sync_end_rendering(cmd, false);

      /* B2: att-only barrier (oldLayout == newLayout) between face 0 and face 1. */
      const VkImageMemoryBarrier2 b2_ibs[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = vk_image_to_handle(&cube_rt.vk),
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = vk_image_to_handle(&cube_ds.vk),
         },
      };
      const VkDependencyInfo b2_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = b2_ibs,
      };
      hk_sync_pipeline_barrier_info(cmd, &b2_dep, true);
      T("B2 without layout transition keeps att_transition_vdm at R0",
        cmd->sync.att_transition_vdm == r0 && cmd->sync.att_barrier_vdm == r1);

      /* R2: face 1 (disjoint sub_va on color, depth, AND stencil). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt.vk, 0, 1, 2, 512, 512, area_512, false, false, true,
         true, false, 0x60000000ull, 0x60600000ull, 0x60100000ull,
         0x60200000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 1, 2, 512, 512, area_512, false, false, true,
         true, false, 0x61000000ull, 0x61600000ull, 0x61100000ull,
         0x61200000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 1, 2, 512, 512, area_512, false, false, true,
         true, false, 0x62000000ull, 0x62180000ull, 0x62040000ull,
         0x62080000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = cube_bloom;
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("disjoint split D32_S8 face 1 waits on R0 (B1 WAR) but NOT R1",
        r1->sync.dep[HK_SYNC_VDM].cut == r0 &&
        r2->sync.dep[HK_SYNC_VDM].cut == r0);

      /* 2. Overlapping stencil face (face 1 again) MUST serialize on R2! */
      hk_sync_pipeline_barrier_info(cmd, &b2_dep, true);
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt.vk, 0, 2, 3, 512, 512, area_512, false, false, true,
         true, false, 0x60000000ull, 0x60600000ull, 0x60200000ull,
         0x60300000ull, 0, 0);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 2, 3, 512, 512, area_512, false, false, true,
         true, false, 0x61000000ull, 0x61600000ull, 0x61200000ull,
         0x61300000ull, 0, 0);
      /* Intentionally overlap stencil sub_va with R2 (face 1)! */
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_ds.vk, 0, 1, 2, 512, 512, area_512, false, false, true,
         true, false, 0x62000000ull, 0x62180000ull, 0x62040000ull,
         0x62080000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = cube_bloom;
      struct hk_cs *r3 = add(cmd, false);
      r3->sync.read_img_bloom = UINT64_MAX;
      hk_sync_end_rendering(cmd, false);
      T("overlapping split stencil plane strictly serializes on R2",
        r3->sync.dep[HK_SYNC_VDM].cut == r2);

      /* 3. A layout transition AFTER R3 advances att_transition_vdm to R3,
       * so even a disjoint face R4 must wait on R3's UINT64_MAX read bloom. */
      hk_sync_pipeline_barrier_info(cmd, &b1_dep, true);
      T("post-R3 layout transition advances att_transition_vdm to R3",
        cmd->sync.att_transition_vdm == r3);
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_spans(
         cmd, &cube_rt.vk, 0, 3, 4, 512, 512, area_512, false, false, true,
         true, false, 0x60000000ull, 0x60600000ull, 0x60300000ull,
         0x60400000ull, 0, 0);
      hk_sync_pass_footprints_done(cmd);
      cmd->state.gfx.render.att_bloom = cube_bloom;
      struct hk_cs *r4 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("post-R3 layout transition serializes R4 behind R3",
        r4->sync.dep[HK_SYNC_VDM].cut == r3);
      T("split D32_S8 + att_transition_vdm submit resolves", submit(q, cmd));
   }
}

static struct hk_cmd_buffer *
usc_inval_cmd(enum agx_chip chip)
{
   struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   dev->load_hazard_frag = true;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   return cmd;
}

static struct hk_cs *
add_vdm_with_barrier(struct hk_cmd_buffer *c, uint32_t *barrier_word)
{
   *barrier_word = AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
   struct hk_cs *s = test_alloc(sizeof(*s));
   s->type = HK_CS_VDM;
   s->agx3_vdm_barrier_ptr = barrier_word;
   list_addtail(&s->node, &c->control_streams);
   hk_sync_stream_created(c, s, &c->current_cs.gfx, false);
   return s;
}

static void
test_usc_inval_elision(void)
{
   const uint32_t word_inval =
      AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
   const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;
   const VkMemoryBarrier2 frag_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo frag_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &frag_mb,
   };

   /* 1. All single-die AGX3B/AGX3C/AGX3D chips with load_hazard_frag: ordered
    * consecutive clean renders elide render-start USC invalidate once the
    * anchor covers the same prior waits. */
   {
      const enum agx_chip enabled[] = {
         AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
         AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
         AGX_CHIP_G18G};
      for (unsigned i = 0; i < ARRAY_SIZE(enabled); ++i) {
         struct hk_cmd_buffer *cmd = usc_inval_cmd(enabled[i]);
         uint32_t b1 = 0, b2 = 0, b3 = 0;

         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);

         T("enabled chip anchor r1 keeps USC inval",
           b1 == word_inval && !r1->sync.usc_inval_elided &&
           cmd->sync.usc_inval_vdm == r1);
         T("enabled chip ordered r2 elides USC inval",
           b2 == word_plain && r2->sync.usc_inval_elided &&
           cmd->sync.has_usc_inval_elided);
         T("enabled chip ordered r3 elides USC inval",
           b3 == word_plain && r3->sync.usc_inval_elided);
      }
   }

   /* 2. Chips without agx_chip_vdm_usc_inval_elide() and M5 !load_hazard_frag
    * never elide. */
   {
      const enum agx_chip blocked[] = {AGX_CHIP_G17D};
      for (unsigned i = 0; i < ARRAY_SIZE(blocked); ++i) {
         struct hk_cmd_buffer *cmd = usc_inval_cmd(blocked[i]);
         uint32_t b1 = 0, b2 = 0;
         add_vdm_with_barrier(cmd, &b1);
         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
         T("blocked chip never elides USC inval",
           b1 == word_inval && b2 == word_inval && !r2->sync.usc_inval_elided &&
           !cmd->sync.has_usc_inval_elided);
      }

      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;
      uint32_t b1 = 0, b2 = 0;
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("missing load_hazard_frag never elides USC inval on M5",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }

   /* 3. Unordered second render does not elide, and becomes new anchor. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0, b3 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);

      T("unordered r2 keeps USC inval and becomes anchor",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r2);
      T("ordered r3 after unordered r2 elides USC inval",
        b3 == word_plain && r3->sync.usc_inval_elided);
   }

   /* 4. Intervening CDM stream clears anchor. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0;

      add_vdm_with_barrier(cmd, &b1);
      add(cmd, true);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);

      T("intervening CDM forces USC inval on r2",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }

   /* 5. HK_SYNC_GFX_MEM on anchor or retroactive memory write / pre_gfx /
    * vtx_images on elided render restores USC inval. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;

      const VkMemoryBarrier2 all_gfx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo all_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &all_gfx_mb,
      };

      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_note_memory_write(cmd, r1);
      /* Fragment-only barrier after GFX_MEM does not order r2_frag's VDM-start
       * invalidate after r1, so r2_frag must not become the anchor. */
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2_frag = add_vdm_with_barrier(cmd, &b2);
      T("gfx-mem r1 with frag-only wait prevents r2_frag from becoming anchor",
        b2 == word_inval && !r2_frag->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);

      /* Full ALL_GRAPHICS barrier orders r2's VDM/TA after r1, making r2 a
       * valid anchor; r3 elides, then note_memory_write restores. */
      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("gfx-mem r1 prevents elision on r2 but full TA wait makes r2 anchor",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r2);

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("r3 initially elides USC inval", b3 == word_plain && r3->sync.usc_inval_elided);
      hk_sync_note_memory_write(cmd, r3);
      T("retroactive memory write restores USC inval on r3",
        b3 == word_inval && !r3->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);

      /* Re-anchor on r4 (after ALL_GRAPHICS wait on r3), elide r5, then attach
       * pre_gfx to r5 -> restores. */
      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      add_vdm_with_barrier(cmd, &b4);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r5 = add_vdm_with_barrier(cmd, &b5);
      cmd->current_cs.gfx = r5;
      T("r5 initially elides USC inval", b5 == word_plain && r5->sync.usc_inval_elided);
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
      cmd->current_cs.gfx = NULL;
      T("retroactive pre_gfx restores USC inval on r5",
        b5 == word_inval && !r5->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);
   }

   /* 6. Retroactive vtx_images, HOST src barrier, forget_stream, and
    * SIMULTANEOUS_USE_BIT all stay safe. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0, b3 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("r2 initially elides before vtx_images", b2 == word_plain);
      hk_sync_vertex_images_bloom(cmd, r2, 1u);
      T("vtx_images_bloom restores USC inval on r2",
        b2 == word_inval && !r2->sync.usc_inval_elided);

      const VkMemoryBarrier2 host_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo host_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &host_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &host_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("HOST src barrier clears anchor and keeps USC inval on r3",
        b3 == word_inval && !r3->sync.usc_inval_elided);
      (void)r1;
   }

   /* 7. Forgetting anchor restores USC inval on later elided renders. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("r2 elided before anchor forgotten",
        b2 == word_plain && r2->sync.usc_inval_elided);
      hk_sync_forget_stream(cmd, r1);
      T("forgetting anchor restores USC inval on r2",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);
   }

   /* 8. SIMULTANEOUS_USE_BIT never elides. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      cmd->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      uint32_t b1 = 0, b2 = 0;

      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("simultaneous-use CB never elides USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.has_usc_inval_elided);
   }

   /* 9. Clean render unordered after an earlier GFX_MEM render must not
    * become an anchor that lets a later waiting render elide USC inval. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t bg = 0, ba = 0, bb = 0;

      struct hk_cs *g = add_vdm_with_barrier(cmd, &bg);
      hk_sync_note_memory_write(cmd, g);
      /* Render A does not wait on G, so A's USC inval can race with G. */
      struct hk_cs *a = add_vdm_with_barrier(cmd, &ba);
      T("unordered clean render after GFX_MEM does not become anchor",
        cmd->sync.usc_inval_vdm == NULL);
      /* Render B waits on G and A; B must keep its USC inval. */
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *b = add_vdm_with_barrier(cmd, &bb);
      T("render B waiting on earlier GFX_MEM keeps USC inval",
        bb == word_inval && !b->sync.usc_inval_elided);
      (void)a;
   }

   /* 10. Later render with wider prior wait than anchor keeps USC inval. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t b1 = 0, b2 = 0;

      /* r1 runs with no prior waits and becomes anchor. */
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      T("r1 becomes anchor with no prior waits",
        cmd->sync.usc_inval_vdm == r1);
      /* Barrier introduces a prior CDM wait that r1 never waited on. */
      const VkMemoryBarrier2 cdm_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo cdm_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cdm_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &cdm_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("r2 with wider prior CDM wait than anchor keeps USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }

   /* 11. Fragment-only CDM anchor covers another fragment-only render with
    * identical CDM coverage, but a later render whose TA transitively waits
    * on c0 (via dep_ta[VDM]) keeps its USC invalidate and becomes the new
    * anchor with ta_cdm_covered == c0. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t ba = 0, b1 = 0, b2 = 0, b3 = 0;

      struct hk_cs *c0 = add(cmd, true);
      const VkMemoryBarrier2 c0_frag_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo c0_frag_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &c0_frag_mb,
      };
      const VkMemoryBarrier2 all_gfx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo all_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &all_gfx_mb,
      };

      hk_sync_pipeline_barrier_info(cmd, &c0_frag_dep, true);
      struct hk_cs *a = add_vdm_with_barrier(cmd, &ba);
      T("anchor waits on c0 in fragment only (ta_cdm_covered is NULL)",
        a->sync.frag_cdm_covered == c0 && a->sync.ta_cdm_covered == NULL);

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      T("r1 with identical frag-only c0 coverage elides USC inval",
        b1 == word_plain && r1->sync.usc_inval_elided);

      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("r2 whose TA transitively covers c0 keeps USC inval and re-anchors",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        r2->sync.ta_cdm_covered == c0 && cmd->sync.usc_inval_vdm == r2);

      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("r3 after TA-covered anchor r2 elides USC inval",
        b3 == word_plain && r3->sync.usc_inval_elided);
   }

   /* 12. Anchor that did not wait on c0 does not let a later render waiting
    * on c0 in fragment elide USC inval. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t ba = 0, b1 = 0;

      add(cmd, true);
      struct hk_cs *a = add_vdm_with_barrier(cmd, &ba);
      T("a has no CDM coverage", a->sync.frag_cdm_covered == NULL);

      const VkMemoryBarrier2 c0_and_att_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo c0_and_att_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &c0_and_att_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &c0_and_att_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      T("r1 waiting on c0 after uncovered anchor keeps USC inval",
        b1 == word_inval && !r1->sync.usc_inval_elided);
   }

   /* 13. hk_sync_merge_rendering refreshes coverage and restores USC inval
    * when a merged pass introduces a wait not covered by the anchor. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t ba = 0, b1 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &ba);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      T("r1 initially elides before merge_rendering",
        b1 == word_plain && r1->sync.usc_inval_elided);

      const VkMemoryBarrier2 cdm_prior_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo cdm_prior_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cdm_prior_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &cdm_prior_dep, true);
      hk_sync_merge_rendering(cmd, r1);
      T("merge_rendering with new prior CDM wait restores USC inval on r1",
        b1 == word_inval && !r1->sync.usc_inval_elided);
   }

   /* 14. Non-plain-GFX renders (HK_SYNC_XFER / brl_transition) neither become
    * the anchor nor elide (avoiding submit-time carry-kind mismatch), and pure
    * attachment-only XFER renders preserve an existing plain-GFX anchor. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      uint32_t bt = 0, b1 = 0, bt2 = 0, b2 = 0, bbrl = 0, b3 = 0;

      /* Transfer render first: must not become anchor. */
      cmd->sync.xfer_depth = 1;
      struct hk_cs *t1 = add_vdm_with_barrier(cmd, &bt);
      cmd->sync.xfer_depth = 0;
      T("XFER render keeps USC inval and does not become anchor",
        bt == word_inval && !t1->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == NULL);

      /* First plain-GFX render after t1 keeps its USC inval and anchors. */
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      T("plain GFX render after XFER render keeps USC inval and anchors",
        b1 == word_inval && !r1->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);

      /* Pure attachment-only XFER render keeps its own inval and preserves r1. */
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      cmd->sync.xfer_depth = 1;
      struct hk_cs *t2 = add_vdm_with_barrier(cmd, &bt2);
      cmd->sync.xfer_depth = 0;
      T("attachment-only XFER render does not elide and preserves GFX anchor",
        bt2 == word_inval && !t2->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);

      /* Next plain-GFX render ordered after r1 still elides across t2. */
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("plain GFX render after XFER render still elides against r1",
        b2 == word_plain && r2->sync.usc_inval_elided);

      /* Layout-transition (brl_transition) render does not elide or anchor,
       * and a subsequent render waiting on it inherits its HK_SYNC_XFER prior
       * wait so it conservatively keeps its USC inval. */
      brl_sync_transition_prepare(cmd, HK_SYNC_GFX);
      brl_sync_transition_begin(cmd);
      struct hk_cs *tbrl = add_vdm_with_barrier(cmd, &bbrl);
      brl_sync_transition_end(cmd, HK_SYNC_GFX_FRAG);
      T("brl_transition render does not elide and preserves GFX anchor",
        bbrl == word_inval && !tbrl->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);

      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("plain GFX render inheriting brl_transition XFER prior keeps USC inval",
        b3 == word_inval && !r3->sync.usc_inval_elided);
   }

   /* 15. Submit-time alias_mem_stale restores USC inval on all elided renders
    * in a single-use command buffer. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->buffer_alias_mem_gen = 1;
      cmd->sync.has_alias_image_render = true;
      cmd->sync.buffer_alias_mem_gen = 1;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      cmd->state.gfx.render.m5_attachments_alias_image = true;
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      cmd->state.gfx.render.m5_attachments_alias_image = false;
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("r2 elides before alias_mem_gen advances",
        r1->sync.alias_image_render && b2 == word_plain &&
        r2->sync.usc_inval_elided && cmd->sync.has_usc_inval_elided);

      dev->buffer_alias_mem_gen = 2;
      T("stale-alias submit resolves", submit(q, cmd));
      T("stale-alias submit restores USC inval on r2",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.has_usc_inval_elided);
   }

   /* 16. Without RENDER_STAGE_PREFIXES_V2, render-start USC inval never elides. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17C, true);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = true;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("missing RENDER_STAGE_PREFIXES_V2 never elides USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.has_usc_inval_elided);
   }

   /* 17. Render whose TA waits on an earlier render's 3D completion (e.g.
    * partial-tile hazard raising dep_ta[VDM]) picks up submit-time fragment
    * carries (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG) that the anchor's TA did not
    * carry, so it keeps its USC inval and becomes the stronger anchor for
    * subsequent renders. */
   {
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17C);
      const VkRect2D area_partial = {{0, 0}, {16, 16}};
      int img_obj = 0;
      uint32_t ba = 0, be = 0, bf = 0;

      /* Anchor A has no dep_ta[VDM], so its TA carries only HK_SYNC_GFX. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_obj, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *a = add_vdm_with_barrier(cmd, &ba);
      hk_sync_end_rendering(cmd, false);
      T("anchor A TA carries only HK_SYNC_GFX",
        cmd->sync.usc_inval_vdm == a && a->sync.ta_carry_covered == HK_SYNC_GFX);

      /* E shares a partial tile with A, so E's dep_ta[VDM] == A (ordering E's
       * TA after A's 3D completion and any prior CB's GFX_FRAG/GFX_IMG carry). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_obj, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *e = add_vdm_with_barrier(cmd, &be);
      hk_sync_end_rendering(cmd, false);
      T("render E with 3D-wait TA carry keeps USC inval and re-anchors",
        e->sync.dep_ta[HK_SYNC_VDM].cut == a &&
        be == word_inval && !e->sync.usc_inval_elided &&
        (e->sync.ta_carry_covered & HK_SYNC_GFX_FRAG) &&
        cmd->sync.usc_inval_vdm == e);

      /* Subsequent render F waiting on E's 3D completion has identical carry
       * coverage and elides against E. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_obj, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *f = add_vdm_with_barrier(cmd, &bf);
      hk_sync_end_rendering(cmd, false);
      T("render F after carry-covered anchor E elides USC inval",
        f->sync.dep_ta[HK_SYNC_VDM].cut == e &&
        bf == word_plain && f->sync.usc_inval_elided);
   }

   /* 18. G17P (T6041 26B123 / T6040 25G83) with load_hazard_frag == false and
    * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 == true: positive elision on
    * back-to-back clean ordered renders, and negative refusal when
    * RENDER_STAGE_PREFIXES_V2 is absent or HK_SYNC_GFX_MEM, brl_transition,
    * or vtx_images is set. */
   {
      /* 18a. Positive elision with load_hazard_frag == false. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0, b3 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);

      T("G17P !load_hazard_frag anchor r1 keeps USC inval",
        b1 == word_inval && !r1->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);
      T("G17P !load_hazard_frag ordered r2 elides USC inval",
        b2 == word_plain && r2->sync.usc_inval_elided &&
        cmd->sync.has_usc_inval_elided);
      T("G17P !load_hazard_frag ordered r3 elides USC inval",
        b3 == word_plain && r3->sync.usc_inval_elided);
   }
   {
      /* 18b. Negative: missing RENDER_STAGE_PREFIXES_V2 refuses on G17P. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);

      T("G17P missing RENDER_STAGE_PREFIXES_V2 never elides USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.has_usc_inval_elided);
   }
   {
      /* 18c. Negative: HK_SYNC_GFX_MEM refuses elision and restores on G17P. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;

      const VkMemoryBarrier2 all_gfx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo all_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &all_gfx_mb,
      };

      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_note_memory_write(cmd, r1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G17P HK_SYNC_GFX_MEM with frag-only wait refuses elision and anchor",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);

      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("G17P full TA wait after HK_SYNC_GFX_MEM re-anchors cleanly",
        b3 == word_inval && !r3->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r3);

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r4 = add_vdm_with_barrier(cmd, &b4);
      T("G17P r4 elides before retroactive HK_SYNC_GFX_MEM",
        b4 == word_plain && r4->sync.usc_inval_elided);
      hk_sync_note_memory_write(cmd, r4);
      T("G17P retroactive HK_SYNC_GFX_MEM restores USC inval",
        b4 == word_inval && !r4->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);
   }
   {
      /* 18d. Negative: brl_transition refuses elision on G17P. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, bbrl = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      brl_sync_transition_prepare(cmd, HK_SYNC_GFX);
      brl_sync_transition_begin(cmd);
      struct hk_cs *tbrl = add_vdm_with_barrier(cmd, &bbrl);
      brl_sync_transition_end(cmd, HK_SYNC_GFX_FRAG);
      T("G17P brl_transition render refuses elision",
        bbrl == word_inval && !tbrl->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);

      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G17P render inheriting brl_transition XFER prior keeps USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }
   {
      /* 18e. Negative: vtx_images refuses/restores elision on G17P. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G17P r2 elides before vtx_images",
        b2 == word_plain && r2->sync.usc_inval_elided);

      hk_sync_vertex_images_bloom(cmd, r2, 1u);
      T("G17P vtx_images restores USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }

   /* 19. G16G (M4) with load_hazard_frag == false and
    * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 == true: positive elision on
    * back-to-back clean ordered renders, and negative refusal when
    * RENDER_STAGE_PREFIXES_V2 is absent or HK_SYNC_GFX_MEM, brl_transition,
    * or vtx_images is set. */
   {
      /* 19a. Positive elision with load_hazard_frag == false. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G16G, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0, b3 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);

      T("G16G !load_hazard_frag anchor r1 keeps USC inval",
        b1 == word_inval && !r1->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);
      T("G16G !load_hazard_frag ordered r2 elides USC inval",
        b2 == word_plain && r2->sync.usc_inval_elided &&
        cmd->sync.has_usc_inval_elided);
      T("G16G !load_hazard_frag ordered r3 elides USC inval",
        b3 == word_plain && r3->sync.usc_inval_elided);
   }
   {
      /* 19b. Negative: missing RENDER_STAGE_PREFIXES_V2 refuses on G16G. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G16G, true);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);

      T("G16G missing RENDER_STAGE_PREFIXES_V2 never elides USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.has_usc_inval_elided);
   }
   {
      /* 19c. Negative: HK_SYNC_GFX_MEM refuses elision and restores on G16G. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G16G, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;

      const VkMemoryBarrier2 all_gfx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo all_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &all_gfx_mb,
      };

      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      hk_sync_note_memory_write(cmd, r1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G16G HK_SYNC_GFX_MEM with frag-only wait refuses elision and anchor",
        b2 == word_inval && !r2->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);

      hk_sync_pipeline_barrier_info(cmd, &all_gfx_dep, true);
      struct hk_cs *r3 = add_vdm_with_barrier(cmd, &b3);
      T("G16G full TA wait after HK_SYNC_GFX_MEM re-anchors cleanly",
        b3 == word_inval && !r3->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r3);

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r4 = add_vdm_with_barrier(cmd, &b4);
      T("G16G r4 elides before retroactive HK_SYNC_GFX_MEM",
        b4 == word_plain && r4->sync.usc_inval_elided);
      hk_sync_note_memory_write(cmd, r4);
      T("G16G retroactive HK_SYNC_GFX_MEM restores USC inval",
        b4 == word_inval && !r4->sync.usc_inval_elided &&
        !cmd->sync.usc_inval_vdm);
   }
   {
      /* 19d. Negative: brl_transition refuses elision on G16G. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G16G, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, bbrl = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
      brl_sync_transition_prepare(cmd, HK_SYNC_GFX);
      brl_sync_transition_begin(cmd);
      struct hk_cs *tbrl = add_vdm_with_barrier(cmd, &bbrl);
      brl_sync_transition_end(cmd, HK_SYNC_GFX_FRAG);
      T("G16G brl_transition render refuses elision",
        bbrl == word_inval && !tbrl->sync.usc_inval_elided &&
        cmd->sync.usc_inval_vdm == r1);

      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G16G render inheriting brl_transition XFER prior keeps USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }
   {
      /* 19e. Negative: vtx_images refuses/restores elision on G16G. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G16G, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      dev->load_hazard_frag = false;
      dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
      uint32_t b1 = 0, b2 = 0;

      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      add_vdm_with_barrier(cmd, &b1);
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);
      T("G16G r2 elides before vtx_images",
        b2 == word_plain && r2->sync.usc_inval_elided);

      hk_sync_vertex_images_bloom(cmd, r2, 1u);
      T("G16G vtx_images restores USC inval",
        b2 == word_inval && !r2->sync.usc_inval_elided);
   }

   /* 20. G15G/G15S/G15C with load_hazard_frag == false and
    * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2: positive elision when V2 is
    * advertised, negative refusal when V2 is absent. */
   {
      const enum agx_chip g15_chips[] = {
         AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C};
      for (unsigned i = 0; i < ARRAY_SIZE(g15_chips); ++i) {
         struct hk_cmd_buffer *cmd = timestamp_cmd(g15_chips[i], true);
         struct hk_device *dev = hk_cmd_buffer_device(cmd);
         dev->load_hazard_frag = false;
         dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
         uint32_t b1 = 0, b2 = 0;

         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r1 = add_vdm_with_barrier(cmd, &b1);
         hk_sync_pipeline_barrier_info(cmd, &frag_dep, true);
         struct hk_cs *r2 = add_vdm_with_barrier(cmd, &b2);

         T("G15 !load_hazard_frag anchor r1 keeps USC inval",
           b1 == word_inval && !r1->sync.usc_inval_elided &&
           cmd->sync.usc_inval_vdm == r1);
         T("G15 !load_hazard_frag ordered r2 elides USC inval",
           b2 == word_plain && r2->sync.usc_inval_elided &&
           cmd->sync.has_usc_inval_elided);

         struct hk_cmd_buffer *cmd_nov2 = timestamp_cmd(g15_chips[i], true);
         hk_cmd_buffer_device(cmd_nov2)->load_hazard_frag = false;
         uint32_t nb1 = 0, nb2 = 0;
         add_vdm_with_barrier(cmd_nov2, &nb1);
         hk_sync_pipeline_barrier_info(cmd_nov2, &frag_dep, true);
         struct hk_cs *nr2 = add_vdm_with_barrier(cmd_nov2, &nb2);
         T("G15 missing RENDER_STAGE_PREFIXES_V2 never elides USC inval",
           nb1 == word_inval && nb2 == word_inval &&
           !nr2->sync.usc_inval_elided);
      }
   }
}

/* Use the same resolver and strip mask as the all-host queue bypass. */
static void
submit_host_copy(struct hk_queue *q, struct hk_cmd_buffer *cmd)
{
   const bool strip = true;
   bool raised = false;
   uint32_t cdm = 1;
   const uint64_t base = q->sync.submitted[HK_SYNC_CDM];
   T("reserve host copy scratch", hk_sync_prepare_host_qcopies(q, 1, cdm));
   T("resolve all-host copy",
     hk_sync_resolve_host_qcopies(q, &cmd, 1, false, false, 0, &cdm, 1, &strip,
                                  1, &raised));
   T("host copy consumes no GPU ordinal",
     !cdm && q->sync.submitted[HK_SYNC_CDM] == base);
   util_dynarray_fini(&q->sync_resolved);
   util_dynarray_fini(&q->qcopy_remap);
}

static void
test_host_copy_tails(void)
{
   struct hk_image image = {0};
   image.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image.plane_count = 1;
   image.planes[0].addr = 0x20000000;
   const uint64_t bloom = hk_image_att_bloom(&image.vk);
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      .image = hk_image_to_handle(&image),
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
   };

   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *producer = new_cmd();
   add(producer, true);
   q->drm.timeline_value = 1;
   T("submit compute image writer", submit(q, producer));

   struct hk_cmd_buffer *copy = new_cmd();
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(copy, HK_SYNC_QUERY_SCOPE, NULL, dep);
   copy->sync.kind_override = HK_SYNC_ALL;
   hk_sync_apply_dep(copy, add(copy, true), dep);
   hk_sync_pipeline_barrier_info(copy, &info, true);
   submit_host_copy(q, copy);
   T("host copy preserves compute image barrier and bloom",
     q->sync.tail[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM] == 1 &&
     q->sync.tail_cdm_img_bloom == bloom && bloom && bloom != UINT64_MAX);
   T("retirement still names the actual GPU command",
     q->sync.retired_count == 1 && q->sync.retired[0].ord[HK_SYNC_CDM] == 1);

   struct hk_cmd_buffer *reader = new_cmd();
   struct hk_cs *render = add(reader, false);
   hk_sync_vertex_images_bloom(reader, render, bloom);
   T("matching vertex read waits for the compute image writer",
     submit(q, reader) && render->sync.resolved.prior_ta[HK_SYNC_CDM] == 1);

   /* Isolate the XFER carry: no direct graphics source on the copy. */
   q = new_queue(true);
   producer = new_cmd();
   add(producer, false);
   hk_sync_barrier(producer, HK_SYNC_GFX, HK_SYNC_XFER);
   const unsigned xfer = util_logbase2(HK_SYNC_XFER);
   const unsigned compute = util_logbase2(HK_SYNC_COMPUTE);
   T("GFX raises only the transfer tail",
     submit(q, producer) && q->sync.tail[xfer][HK_SYNC_VDM] == 1 &&
     !q->sync.last_absolute[xfer][HK_SYNC_VDM] &&
     !q->sync.tail[compute][HK_SYNC_VDM]);

   copy = new_cmd();
   copy->sync.kind_override = HK_SYNC_XFER;
   struct hk_cs *transfer = add(copy, true);
   hk_sync_barrier(copy, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   T("transfer barrier cuts at the copy",
     copy->sync.req[compute][HK_SYNC_CDM].cut == transfer);
   submit_host_copy(q, copy);
   T("removed transfer forwards the VDM carry",
     q->sync.tail[compute][HK_SYNC_VDM] == 1 &&
     !q->sync.tail[compute][HK_SYNC_CDM]);
   reader = new_cmd();
   struct hk_cs *dispatch = add(reader, true);
   T("later compute waits for the original render",
     submit(q, reader) && dispatch->sync.resolved.prior[HK_SYNC_VDM] == 1);
}

static void
test_xfer_mem_vdm_provenance(void)
{
   /* 1. Pure COPY -> VERTEX across command buffers after an unrelated
    * memory-writing graphics render and a CDM copy: vertex tiling waits on
    * the CDM copy only, not the graphics render. */
   for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_queue *q = new_queue(exact != 0);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17C, exact != 0);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17C, exact != 0);

      struct hk_cs *r1 = add(cb1, false);
      hk_sync_note_memory_write(cb1, r1);
      cb1->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *c1 = add(cb1, true);
      cb1->sync.kind_override = 0;
      hk_sync_barrier(cb1, HK_SYNC_XFER, HK_SYNC_GFX);

      struct hk_cs *r2 = add(cb2, false);

      T("gfx memory-write render does not carry HK_SYNC_XFER_MEM",
        r1->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
        !(r1->sync.kind & HK_SYNC_XFER_MEM));
      T("cdm xfer stream does not carry HK_SYNC_XFER_MEM",
        !(c1->sync.kind & HK_SYNC_XFER_MEM));
      T("pure COPY->VERTEX narrows VDM prior to HK_SYNC_XFER_MEM",
        cb1->sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].prior ==
           HK_SYNC_XFER_MEM);

      struct hk_cmd_buffer *pair[] = {cb1, cb2};
      T("pure COPY->VERTEX multi-CB submit resolves",
        hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
      T("pure COPY->VERTEX skips unrelated GFX_MEM render on VDM",
        waits_on_nothing(r2, HK_SYNC_VDM));
      T("pure COPY->VERTEX waits on CDM copy in both halves",
        r2->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1 &&
        r2->sync.resolved.barrier[HK_SYNC_CDM] == 1);
   }

   /* 2. Cross-submit: image barrier on R1, then unrelated GFX_MEM render R2 +
    * CDM copy + pure COPY -> VERTEX barrier. Next submit's image-reading
    * vertex render R3 waits on R1 (not R2) on VDM TA and on CDM copy. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17C, true);

      add(cb1, false); /* R1: ordinal 1 */
      hk_sync_barrier(cb1, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
      struct hk_cs *r2 = add(cb1, false); /* R2: ordinal 2 */
      hk_sync_note_memory_write(cb1, r2);
      cb1->sync.kind_override = HK_SYNC_XFER;
      add(cb1, true); /* C1: ordinal 1 */
      cb1->sync.kind_override = 0;
      hk_sync_barrier(cb1, HK_SYNC_XFER, HK_SYNC_GFX);

      struct hk_cs *r3 = add(cb2, false);
      r3->sync.vtx_images = true;
      r3->sync.vtx_img_unsafe = true;

      T("cross-submit cb1 resolves", submit(q, cb1));
      T("cross-submit cb2 resolves", submit(q, cb2));
      T("image-reading vertex render waits on R1 (not R2) in TA and frag",
        r3->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r3->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
        r3->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r3->sync.resolved.prior[HK_SYNC_VDM] == 1);
      T("image-reading vertex render waits on CDM copy C1",
        r3->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        r3->sync.resolved.prior_ta[HK_SYNC_CDM] == 1);
   }

   /* 3. Attachment-only VDM transfer render + pure COPY -> VERTEX: tiling
    * still skips it while fragment waits on it. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17C, true);

      cb1->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *x1 = add(cb1, false);
      cb1->sync.kind_override = 0;
      hk_sync_barrier(cb1, HK_SYNC_XFER, HK_SYNC_GFX);

      struct hk_cs *r1 = add(cb2, false);

      T("attachment-only VDM transfer render lacks HK_SYNC_XFER_MEM",
        x1->sync.kind == HK_SYNC_XFER);
      struct hk_cmd_buffer *pair[] = {cb1, cb2};
      T("attachment-only VDM transfer submit resolves",
        hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
      T("tiling skips attachment-only VDM transfer render, frag waits on it",
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        r1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 4. Memory-writing VDM transfer render + pure COPY -> VERTEX across CBs
    * and across submits: tiling MUST wait on it via HK_SYNC_XFER_MEM. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cmd_buffer *cb3 = timestamp_cmd(AGX_CHIP_G17C, true);

      cb1->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *x1 = add(cb1, false);
      cb1->sync.kind_override = 0;
      hk_sync_note_memory_write(cb1, x1);

      hk_sync_barrier(cb2, HK_SYNC_XFER, HK_SYNC_GFX);
      struct hk_cs *r1 = add(cb2, false);

      hk_sync_barrier(cb3, HK_SYNC_XFER, HK_SYNC_GFX);
      struct hk_cs *r2 = add(cb3, false);

      T("memory-writing VDM transfer render carries HK_SYNC_XFER_MEM",
        (x1->sync.kind & (HK_SYNC_XFER | HK_SYNC_GFX_MEM | HK_SYNC_XFER_MEM)) ==
           (HK_SYNC_XFER | HK_SYNC_GFX_MEM | HK_SYNC_XFER_MEM));
      struct hk_cmd_buffer *pair[] = {cb1, cb2};
      T("memory-writing VDM transfer same-submit resolves",
        hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
      T("same-submit COPY->VERTEX waits on memory-writing VDM transfer in TA",
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1);
      T("memory-writing VDM transfer cross-submit resolves", submit(q, cb3));
      T("cross-submit COPY->VERTEX waits on memory-writing VDM transfer in TA",
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 1);
   }

   /* 5. Submit-time alias_mem_stale upgrade on an attachment-only VDM transfer
    * render promotes it to HK_SYNC_XFER_MEM so later COPY -> VERTEX waits on
    * it in TA. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_device *dev1 = hk_cmd_buffer_device(cb1);
      dev1->buffer_alias_mem_gen = 1;
      cb1->sync.has_alias_image_render = true;
      cb1->sync.buffer_alias_mem_gen = 1;

      cb1->state.gfx.render.m5_attachments_alias_image = true;
      cb1->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *x1 = add(cb1, false);
      cb1->sync.kind_override = 0;
      cb1->state.gfx.render.m5_attachments_alias_image = false;

      hk_sync_barrier(cb2, HK_SYNC_XFER, HK_SYNC_GFX);
      struct hk_cs *r1 = add(cb2, false);

      dev1->buffer_alias_mem_gen = 2;
      struct hk_cmd_buffer *pair[] = {cb1, cb2};
      T("stale-alias VDM transfer submit resolves",
        hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
      T("stale-alias VDM transfer promoted to HK_SYNC_XFER_MEM",
        (x1->sync.kind & HK_SYNC_XFER_MEM) != 0);
      T("stale-alias VDM transfer waited by later COPY->VERTEX TA",
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1);
   }

   /* 6. Same-CB chained GFX -> XFER -> VERTEX after a memory-writing graphics
    * render still waits on the graphics render in TA. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb = timestamp_cmd(AGX_CHIP_G17C, true);
      struct hk_cs *r1 = add(cb, false);
      hk_sync_note_memory_write(cb, r1);
      hk_sync_barrier(cb, HK_SYNC_GFX, HK_SYNC_XFER);
      hk_sync_barrier(cb, HK_SYNC_XFER, HK_SYNC_GFX);
      struct hk_cs *r2 = add(cb, false);

      T("same-CB GFX->XFER->VERTEX resolves", submit(q, cb));
      T("same-CB GFX->XFER->VERTEX waits on GFX_MEM render in TA",
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1);
   }
}

static void
test_false_gfx_mem_alias_split(void)
{
   const uint32_t word_inval =
      AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
   const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;

   struct agx_va va_a = {.addr = 0x40000000ULL};
   struct agx_va va_b = {.addr = 0x50000000ULL};
   while (hk_sync_image_bloom(va_a.addr) == hk_sync_image_bloom(va_b.addr))
      va_b.addr += 0x1000000ULL;
   struct agx_va va_c = {.addr = 0x60000000ULL};
   while (hk_sync_image_bloom(va_c.addr) == hk_sync_image_bloom(va_a.addr) ||
          hk_sync_image_bloom(va_c.addr) == hk_sync_image_bloom(va_b.addr))
      va_c.addr += 0x1000000ULL;

   struct agx_bo bo_a = {.va = &va_a, .size = 0x1000000};
   struct agx_bo bo_b = {.va = &va_b, .size = 0x1000000};
   struct agx_bo bo_c = {.va = &va_c, .size = 0x1000000};

   /* 1. Part A: TRANSFER_DST-only clear buffer on a DENY_BUFFERS heap preserves
    * has_buffer_binding for sparse VA-alias tracking but does NOT set
    * has_non_clear_buffer_binding, does NOT bump buffer_alias_mem_gen, and
    * does NOT poison optimal ALIAS_BIT RTs with HK_SYNC_GFX_MEM. */
   {
      struct hk_device dev = {0};
      struct hk_device_memory mem_deny = {.bo = &bo_a, .has_image_binding = true};
      hk_sync_note_buffer_bind(&dev, &mem_deny, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      T("TRANSFER_DST-only clear buffer keeps has_buffer_binding for sparse",
        mem_deny.has_buffer_binding && !mem_deny.has_non_clear_buffer_binding &&
        dev.buffer_alias_mem_gen == 0);

      struct hk_image rt_deny = {0};
      rt_deny.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      rt_deny.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      rt_deny.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      rt_deny.plane_count = 1;
      rt_deny.planes[0].mem = &mem_deny;
      rt_deny.planes[0].addr = va_a.addr + 0x20000ULL;

      bool alias_img = false;
      T("optimal ALIAS_BIT RT on TRANSFER_DST-only heap skips HK_SYNC_GFX_MEM",
        !hk_image_attachment_reaches_memory(&rt_deny, &alias_img) && !alias_img);

      /* COLOR_ATTACHMENT_WRITE -> TRANSFER_WRITE (vkCmdFillBuffer WAW) still
       * strictly waits on the optimal RT render (same-CB and cross-submit). */
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory =
         hk_image_attachment_reaches_memory(&rt_deny, NULL);
      cmd->state.gfx.render.att_bloom = hk_image_att_bloom(&rt_deny.vk);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      const VkBufferMemoryBarrier2 bb_fill = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      const VkDependencyInfo dep_fill = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_fill,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep_fill, true);
      cmd->sync.xfer_depth = 1;
      struct hk_cs *fill = add(cmd, true);
      cmd->sync.xfer_depth = 0;

      T("DENY_BUFFERS optimal RT has no HK_SYNC_GFX_MEM yet orders fill WAW",
        !(r1->sync.kind & HK_SYNC_GFX_MEM) &&
        fill->sync.dep[HK_SYNC_VDM].cut == r1);
      struct hk_queue *q = new_queue(true);
      T("DENY_BUFFERS fill WAW submit resolves", submit(q, cmd));
      T("DENY_BUFFERS fill WAW resolved VDM barrier waits on r1",
        fill->sync.resolved.barrier[HK_SYNC_VDM] == 1);
   }

   /* 2. Part B: Optimal ALIAS_BIT RT on a Tier 2 mixed heap (full-usage buffer)
    * does NOT set HK_SYNC_GFX_MEM, enables AGX_CAP_VDM_USC_INVAL_ELIDE,
    * preserves TA||3D overlap across GFX->VERTEX read barriers (even when a
    * global memory barrier names SHADER_WRITE for other stages), and keeps
    * conservative UINT64_MAX att_bloom for ALIAS_BIT images. */
   {
      struct hk_device dev = {0};
      struct hk_device_memory mem_t2_a = {.bo = &bo_a, .has_image_binding = true};
      struct hk_device_memory mem_t2_b = {.bo = &bo_b, .has_image_binding = true};
      hk_sync_note_buffer_bind(
         &dev, &mem_t2_a,
         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
      hk_sync_note_buffer_bind(&dev, &mem_t2_b,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);
      T("Tier 2 full-usage buffer sets has_non_clear_buffer_binding & bumps gen",
        mem_t2_a.has_buffer_binding && mem_t2_a.has_non_clear_buffer_binding &&
        dev.buffer_alias_mem_gen == 2);

      struct hk_image rt_a1 = {0}, rt_a2 = {0}, rt_b = {0};
      rt_a1.vk.base.type = rt_a2.vk.base.type = rt_b.vk.base.type =
         VK_OBJECT_TYPE_IMAGE;
      rt_a1.vk.tiling = rt_a2.vk.tiling = rt_b.vk.tiling =
         VK_IMAGE_TILING_OPTIMAL;
      rt_a1.vk.create_flags = rt_a2.vk.create_flags = rt_b.vk.create_flags =
         VK_IMAGE_CREATE_ALIAS_BIT;
      rt_a1.plane_count = rt_a2.plane_count = rt_b.plane_count = 1;
      rt_a1.planes[0].mem = &mem_t2_a;
      rt_a1.planes[0].addr = va_a.addr + 0x10000ULL;
      rt_a2.planes[0].mem = &mem_t2_a;
      rt_a2.planes[0].addr = va_a.addr + 0x90000ULL;
      rt_b.planes[0].mem = &mem_t2_b;
      rt_b.planes[0].addr = va_b.addr + 0x10000ULL;

      bool alias_img = false;
      T("Tier 2 optimal ALIAS_BIT RT does not reach memory",
        !hk_image_attachment_reaches_memory(&rt_a1, &alias_img) && !alias_img);
      const uint64_t bloom_a1 = hk_image_att_bloom(&rt_a1.vk);
      const uint64_t bloom_a2 = hk_image_att_bloom(&rt_a2.vk);
      const uint64_t bloom_b = hk_image_att_bloom(&rt_b.vk);
      T("ALIAS_BIT optimal RTs keep conservative UINT64_MAX att_bloom",
        bloom_a1 == UINT64_MAX && bloom_a2 == UINT64_MAX &&
        bloom_b == UINT64_MAX);

      /* 2a. GFX->VERTEX read barrier (and ALL_COMMANDS barrier with
       * SHADER_WRITE as emitted by vkd3d-proton) allows TA||3D overlap when
       * Pass 2 has read-only vertex shaders, and elides render-start USC inval
       * on G17P. */
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17P);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;
      uint32_t bw1 = 0, bw2 = 0;

      const VkMemoryBarrier2 mb_vtx = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT,
      };
      const VkDependencyInfo dep_vtx = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vtx,
      };
      /* Initial barrier covers prior-submit waits on the anchor r1. */
      hk_sync_pipeline_barrier_info(cmd, &dep_vtx, true);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory =
         hk_image_attachment_reaches_memory(&rt_a1, NULL);
      cmd->state.gfx.render.att_bloom = bloom_a1;
      struct hk_cs *r1 = add_vdm_with_barrier(cmd, &bw1);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &dep_vtx, true);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory =
         hk_image_attachment_reaches_memory(&rt_b, NULL);
      cmd->state.gfx.render.att_bloom = bloom_b;
      struct hk_cs *r2 = add_vdm_with_barrier(cmd, &bw2);
      hk_sync_end_rendering(cmd, false);

      T("Tier 2 optimal RT skips HK_SYNC_GFX_MEM, splits TA, and elides USC inval",
        !(r1->sync.kind & HK_SYNC_GFX_MEM) &&
        !(r2->sync.kind & HK_SYNC_GFX_MEM) &&
        r2->sync.dep[HK_SYNC_VDM].cut == r1 &&
        r2->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
        bw2 == word_plain && r2->sync.usc_inval_elided);

      struct hk_queue *q = new_queue(true);
      T("Tier 2 TA-split submit resolves", submit(q, cmd));
      T("Tier 2 TA-split resolved: FRAG waits on r1, TA overlaps",
        r2->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r2->sync.resolved.ta_split);

      /* Cross-submit: carried GFX->VERTEX barrier also splits TA for read-only
       * VS, while a VS memory writer (hk_sync_vertex_images) strictly waits. */
      struct hk_cmd_buffer *cb_bar = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_pipeline_barrier_info(cb_bar, &dep_vtx, true);
      T("Tier 2 cross-submit barrier resolves", submit(q, cb_bar));

      struct hk_cmd_buffer *cb_ro = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r_ro = add(cb_ro, false);
      struct hk_queue q_ro = *q;
      T("Tier 2 cross-submit read-only VS resolves", submit(&q_ro, cb_ro));
      T("Tier 2 cross-submit read-only VS overlaps TA while FRAG waits",
        r_ro->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_ro->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        r_ro->sync.resolved.ta_split);

      struct hk_cmd_buffer *cb_waw = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r_waw = add(cb_waw, false);
      hk_sync_vertex_images(cb_waw, r_waw);
      struct hk_queue q_waw = *q;
      T("Tier 2 cross-submit VS-write WAW resolves", submit(&q_waw, cb_waw));
      T("Tier 2 cross-submit VS-write WAW strictly waits on optimal RT in TA",
        r_waw->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_waw->sync.resolved.prior_ta[HK_SYNC_VDM] == 2 &&
        !r_waw->sync.resolved.ta_split);

      /* 2b. WAW ordering in same CB: Compute write, Transfer write, Fragment
       * write, VS/XFB write, and UNDEFINED image transition on same-heap alias
       * rt_a2 all strictly wait on r1; disjoint-heap rt_b is skipped by
       * rt_a2's image barrier. */
      struct hk_cmd_buffer *cbw = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cbw, false);
      cbw->state.gfx.render.att_bloom = bloom_a1;
      struct hk_cs *wa = add(cbw, false);
      hk_sync_end_rendering(cbw, false);

      hk_sync_begin_rendering(cbw, false);
      cbw->state.gfx.render.att_bloom = bloom_b;
      struct hk_cs *wb = add(cbw, false);
      hk_sync_end_rendering(cbw, false);

      /* UNDEFINED transition of same-heap alias rt_a2 -> COMPUTE WAW
       * conservatively orders all prior ALIAS_BIT renders (wa and wb). */
      const VkImageMemoryBarrier2 ib_undef = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&rt_a2),
      };
      const VkDependencyInfo dep_undef = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_undef,
      };
      hk_sync_pipeline_barrier_info(cbw, &dep_undef, true);
      struct hk_cs *cs_alias = add(cbw, true);
      T("Tier 2 UNDEFINED alias transition conservatively orders prior ALIAS_BIT renders",
        wa != NULL && cs_alias->sync.dep[HK_SYNC_VDM].cut == wb &&
        wb->sync.seq > wa->sync.seq);

      /* Buffer barrier COLOR_ATTACHMENT_WRITE -> COMPUTE/TRANSFER/VERTEX WRITE
       * orders all three (and widens depth-only pre_gfx on retroactive
       * hk_sync_vertex_images). */
      const VkBufferMemoryBarrier2 bb_waw = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      const VkDependencyInfo dep_waw = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_waw,
      };
      hk_sync_pipeline_barrier_info(cbw, &dep_waw, true);
      struct hk_cs *cs_waw = add(cbw, true);
      cbw->sync.xfer_depth = 1;
      struct hk_cs *xf_waw = add(cbw, true);
      cbw->sync.xfer_depth = 0;

      /* Depth-only pass opens pre_gfx without HK_SYNC_GFX_IMG, then binds a
       * VS/GS memory writer calling hk_sync_vertex_exec -> both TA and
       * pre_gfx wait strictly on wb. */
      hk_sync_begin_rendering(cbw, false);
      cbw->state.gfx.render.color_att_count = 0;
      cbw->state.gfx.render.depth_att.iview =
         (struct hk_image_view *)(uintptr_t)0x1000;
      struct hk_cs *r_depth = test_alloc(sizeof(*r_depth));
      r_depth->type = HK_CS_VDM;
      list_addtail(&r_depth->node, &cbw->control_streams);
      hk_sync_stream_created(cbw, r_depth, &cbw->current_cs.gfx, false);
      cbw->current_cs.gfx = r_depth;
      struct hk_cs *pre_depth = test_alloc(sizeof(*pre_depth));
      pre_depth->type = HK_CS_CDM;
      list_addtail(&pre_depth->node, &cbw->control_streams);
      hk_sync_stream_created(cbw, pre_depth, &cbw->current_cs.pre_gfx, true);
      cbw->current_cs.pre_gfx = pre_depth;
      T("depth-only pre_gfx initially skips optimal RT before VS/GS write",
        pre_depth->sync.depth_only_pre_gfx &&
        pre_depth->sync.dep[HK_SYNC_VDM].cut == NULL);
      hk_sync_vertex_exec(cbw, r_depth);
      cbw->current_cs.gfx = NULL;
      cbw->current_cs.pre_gfx = NULL;
      cbw->state.gfx.render.depth_att.iview = NULL;
      hk_sync_end_rendering(cbw, false);

      T("Tier 2 WAW buffer barrier orders compute, transfer, TA-writer, and depth pre_gfx",
        cs_waw->sync.dep[HK_SYNC_VDM].cut == wb &&
        xf_waw->sync.dep[HK_SYNC_VDM].cut == wb &&
        r_depth->sync.dep[HK_SYNC_VDM].cut == wb &&
        r_depth->sync.dep_ta[HK_SYNC_VDM].cut == wb &&
        pre_depth->sync.dep[HK_SYNC_VDM].cut == wb);
   }

   /* 3. Negative controls: linear, sparse, external/imported/exported/host-ptr,
    * unbound, and shader-writing RTs MUST still set HK_SYNC_GFX_MEM and block
    * USC inval elision & TA overlap. */
   {
      struct hk_device_memory mem_priv = {.bo = &bo_c};
      struct hk_device_memory mem_imp = {.bo = &bo_c, .alias_import = true};
      struct hk_device_memory mem_fd = {.bo = &bo_c, .alias_fd = true};
      struct hk_device_memory mem_host = {.bo = &bo_c,
                                          .host_alias_tracked = true};
      struct hk_device_memory mem_exp = {.bo = &bo_c};
      mem_exp.vk.export_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

      struct hk_image img_lin = {0};
      img_lin.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_lin.vk.tiling = VK_IMAGE_TILING_LINEAR;
      img_lin.plane_count = 1;
      img_lin.planes[0].mem = &mem_priv;
      img_lin.planes[0].addr = va_c.addr;

      struct hk_image img_sparse = img_lin;
      img_sparse.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_sparse.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;

      struct hk_image img_imp = img_lin;
      img_imp.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_imp.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_imp.planes[0].mem = &mem_imp;

      struct hk_image img_fd = img_imp;
      img_fd.planes[0].mem = &mem_fd;

      struct hk_image img_host = img_imp;
      img_host.planes[0].mem = &mem_host;

      struct hk_image img_exp = img_imp;
      img_exp.planes[0].mem = &mem_exp;

      struct hk_image img_unbound = img_imp;
      img_unbound.planes[0].mem = NULL;

      T("negative controls reach memory and return UINT64_MAX bloom",
        hk_image_attachment_reaches_memory(&img_lin, NULL) &&
        hk_image_att_bloom(&img_lin.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_sparse, NULL) &&
        hk_image_att_bloom(&img_sparse.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_imp, NULL) &&
        hk_image_att_bloom(&img_imp.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_fd, NULL) &&
        hk_image_att_bloom(&img_fd.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_host, NULL) &&
        hk_image_att_bloom(&img_host.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_exp, NULL) &&
        hk_image_att_bloom(&img_exp.vk) == UINT64_MAX &&
        hk_image_attachment_reaches_memory(&img_unbound, NULL) &&
        hk_image_att_bloom(&img_unbound.vk) == UINT64_MAX);

      /* Linear RT sets HK_SYNC_GFX_MEM, blocks USC elision, and stalls TA. */
      struct hk_cmd_buffer *cmd = usc_inval_cmd(AGX_CHIP_G17P);
      hk_cmd_buffer_device(cmd)->load_hazard_frag = false;
      uint32_t bw1 = 0, bw2 = 0;
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory =
         hk_image_attachment_reaches_memory(&img_lin, NULL);
      struct hk_cs *r_lin = add_vdm_with_barrier(cmd, &bw1);
      hk_sync_end_rendering(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.m5_attachments_reach_memory = false;
      struct hk_cs *r_next = add_vdm_with_barrier(cmd, &bw2);
      hk_sync_end_rendering(cmd, false);

      T("linear RT still sets HK_SYNC_GFX_MEM, blocks USC elision & stalls TA",
        (r_lin->sync.kind & HK_SYNC_GFX_MEM) != 0 &&
        r_next->sync.dep_ta[HK_SYNC_VDM].cut == r_lin &&
        bw2 == word_inval && !r_next->sync.usc_inval_elided);

      /* Shader-writing optimal RT on Tier 2 heap still sets HK_SYNC_GFX_MEM,
       * restores USC inval, and stalls TA. */
      struct hk_cmd_buffer *cmd_sw = usc_inval_cmd(AGX_CHIP_G17P);
      hk_cmd_buffer_device(cmd_sw)->load_hazard_frag = false;
      uint32_t sw1 = 0, sw2 = 0;
      hk_sync_barrier(cmd_sw, HK_SYNC_GFX, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd_sw, false);
      cmd_sw->state.gfx.render.m5_attachments_reach_memory = false;
      struct hk_cs *r_sw = add_vdm_with_barrier(cmd_sw, &sw1);
      hk_sync_note_memory_write(cmd_sw, r_sw);
      hk_sync_end_rendering(cmd_sw, false);
      hk_sync_barrier(cmd_sw, HK_SYNC_GFX, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd_sw, false);
      struct hk_cs *r_after_sw = add_vdm_with_barrier(cmd_sw, &sw2);
      hk_sync_end_rendering(cmd_sw, false);

      T("shader-writing RT still sets HK_SYNC_GFX_MEM, blocks USC elision & stalls TA",
        (r_sw->sync.kind & HK_SYNC_GFX_MEM) != 0 &&
        r_after_sw->sync.dep_ta[HK_SYNC_VDM].cut == r_sw &&
        sw2 == word_inval && !r_after_sw->sync.usc_inval_elided);

      /* 3b. VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT (DRM_FORMAT_MOD_LINEAR) +
       * VK_IMAGE_CREATE_ALIAS_BIT on private memory MUST retain HK_SYNC_GFX_MEM
       * and TA waits on COLOR_ATTACHMENT_WRITE -> VERTEX_ATTRIBUTE_READ
       * (VERTEX_INPUT | VERTEX_SHADER), including when a vertex buffer is
       * bound late after recording the render. */
      struct hk_device dev_drm = {0};
      struct hk_device_memory mem_drm = {.bo = &bo_c, .has_image_binding = true};
      struct hk_image img_drm_lin = {0};
      img_drm_lin.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_drm_lin.vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
      img_drm_lin.vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
      img_drm_lin.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_drm_lin.plane_count = 1;
      img_drm_lin.planes[0].mem = &mem_drm;
      img_drm_lin.planes[0].addr = va_c.addr;

      T("DRM_FORMAT_MOD_LINEAR ALIAS_BIT image reaches memory and returns UINT64_MAX bloom",
        hk_image_attachment_reaches_memory(&img_drm_lin, NULL) &&
        hk_image_att_bloom(&img_drm_lin.vk) == UINT64_MAX);

      struct hk_cmd_buffer *cmd_drm = usc_inval_cmd(AGX_CHIP_G17P);
      hk_cmd_buffer_device(cmd_drm)->load_hazard_frag = false;
      uint32_t dbw1 = 0, dbw2 = 0;
      const VkMemoryBarrier2 mb_vtx_attr = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep_vtx_attr = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vtx_attr,
      };
      hk_sync_pipeline_barrier_info(cmd_drm, &dep_vtx_attr, true);

      hk_sync_begin_rendering(cmd_drm, false);
      cmd_drm->state.gfx.render.m5_attachments_reach_memory =
         hk_image_attachment_reaches_memory(&img_drm_lin, NULL);
      cmd_drm->state.gfx.render.att_bloom = hk_image_att_bloom(&img_drm_lin.vk);
      struct hk_cs *r_drm = add_vdm_with_barrier(cmd_drm, &dbw1);
      hk_sync_end_rendering(cmd_drm, false);

      /* Late buffer binding onto the same VkDeviceMemory after Pass 1. */
      hk_sync_note_buffer_bind(&dev_drm, &mem_drm,
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
      hk_sync_pipeline_barrier_info(cmd_drm, &dep_vtx_attr, true);

      hk_sync_begin_rendering(cmd_drm, false);
      cmd_drm->state.gfx.render.m5_attachments_reach_memory = false;
      struct hk_cs *r_drm_vtx = add_vdm_with_barrier(cmd_drm, &dbw2);
      hk_sync_vertex_vb(cmd_drm, r_drm_vtx);
      hk_sync_end_rendering(cmd_drm, false);

      T("DRM_FORMAT_MOD_LINEAR ALIAS_BIT retains HK_SYNC_GFX_MEM and TA wait (late buffer bind)",
        (r_drm->sync.kind & HK_SYNC_GFX_MEM) != 0 &&
        r_drm_vtx->sync.dep[HK_SYNC_VDM].cut == r_drm &&
        r_drm_vtx->sync.dep_ta[HK_SYNC_VDM].cut == r_drm &&
        dbw2 == word_inval && !r_drm_vtx->sync.usc_inval_elided);

      struct hk_queue *q_drm = new_queue(true);
      T("DRM_FORMAT_MOD_LINEAR ALIAS_BIT submit resolves", submit(q_drm, cmd_drm));
      T("DRM_FORMAT_MOD_LINEAR ALIAS_BIT resolved TA waits on r_drm without split",
        r_drm_vtx->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        r_drm_vtx->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1 &&
        !r_drm_vtx->sync.resolved.ta_split);

      /* 3c. Mixed ALIAS_BIT and non-ALIAS_BIT optimal images bound at the same
       * nonzero offset on the same VkDeviceMemory MUST retain the compute
       * dependency in BOTH directions regardless of bind/record order. */
      struct hk_device_memory mem_mix = {.bo = &bo_a, .has_image_binding = true};
      uint64_t shared_off = 0x20000ULL;
      while (hk_sync_image_bloom(va_a.addr + shared_off) ==
             hk_sync_image_bloom(va_a.addr))
         shared_off += 0x10000ULL;

      struct hk_image img_mix_alias = {0};
      img_mix_alias.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_mix_alias.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_mix_alias.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_mix_alias.plane_count = 1;
      img_mix_alias.planes[0].mem = &mem_mix;
      img_mix_alias.planes[0].addr = va_a.addr + shared_off;

      struct hk_image img_mix_ord = {0};
      img_mix_ord.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_mix_ord.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_mix_ord.vk.create_flags = 0;
      img_mix_ord.plane_count = 1;
      img_mix_ord.planes[0].mem = &mem_mix;
      img_mix_ord.planes[0].addr = va_a.addr + shared_off;

      /* Direction 1: A = ALIAS_BIT render -> image barrier on B = ordinary -> Compute. */
      struct hk_cmd_buffer *cb_ab = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cb_ab, false);
      cb_ab->state.gfx.render.att_bloom = hk_image_att_bloom(&img_mix_alias.vk);
      struct hk_cs *r_ab = add(cb_ab, false);
      hk_sync_end_rendering(cb_ab, false);

      const VkImageMemoryBarrier2 ib_to_ord = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_mix_ord),
      };
      const VkDependencyInfo dep_to_ord = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_to_ord,
      };
      hk_sync_pipeline_barrier_info(cb_ab, &dep_to_ord, true);
      struct hk_cs *cs_ab = add(cb_ab, true);
      T("mixed ALIAS_BIT -> ordinary optimal image at same nonzero offset retains compute dep",
        cs_ab->sync.dep[HK_SYNC_VDM].cut == r_ab);

      /* Direction 2: A = ordinary render -> image barrier on B = ALIAS_BIT -> Compute. */
      struct hk_cmd_buffer *cb_ba = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cb_ba, false);
      cb_ba->state.gfx.render.att_bloom = hk_image_att_bloom(&img_mix_ord.vk);
      struct hk_cs *r_ba = add(cb_ba, false);
      hk_sync_end_rendering(cb_ba, false);

      const VkImageMemoryBarrier2 ib_to_alias = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_mix_alias),
      };
      const VkDependencyInfo dep_to_alias = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_to_alias,
      };
      hk_sync_pipeline_barrier_info(cb_ba, &dep_to_alias, true);
      struct hk_cs *cs_ba = add(cb_ba, true);
      T("mixed ordinary -> ALIAS_BIT optimal image at same nonzero offset retains compute dep",
        cs_ba->sync.dep[HK_SYNC_VDM].cut == r_ba);
   }
}

static struct hk_api_shader *
test_api_shader(mesa_shader_stage stage)
{
   struct hk_api_shader *s = test_alloc(sizeof(*s) +
                                        hk_num_variants(stage) *
                                           sizeof(struct hk_shader));
   s->vk.stage = stage;
   return s;
}

static void
test_ta_img_sync_tight(void)
{
   /* 1. Texel-buffer-only VS (reads_images=false, reads_texel_buffers=true):
    * must NOT force HK_SYNC_GFX_IMG on dep_ta. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs = test_api_shader(MESA_SHADER_VERTEX);
      vs->variants[HK_VS_VARIANT_HW].info.reads_images = false;
      vs->variants[HK_VS_VARIANT_HW].info.reads_texel_buffers = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.gfx.descriptors.buffer_active = true;

      struct hk_cs *r1 = add(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
      struct hk_cs *r2 = add(cmd, false);
      hk_note_pre_raster_images(cmd, r2);
      T("texel-buffer-only VS does not force vtx_images under tight mode",
        !r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
        r2->sync.dep[HK_SYNC_VDM].cut == r1);
      T("texel-buffer-only VS submit resolves with TA split",
        submit(q, cmd) && r2->sync.resolved.ta_split &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 2. Image-free GS (e.g. FWriteToSliceGS): neither VDM dep_ta nor pre_gfx
    * waits on HK_SYNC_GFX_IMG; depth-only pre_gfx also skips HK_SYNC_GFX_FRAG
    * so the whole render splits TA cleanly. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs = test_api_shader(MESA_SHADER_VERTEX);
      struct hk_api_shader *gs = test_api_shader(MESA_SHADER_GEOMETRY);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs;

      struct hk_cs *r1 = add(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.color_att_count = 0;
      cmd->state.gfx.render.depth_att.iview =
         (struct hk_image_view *)(uintptr_t)1;
      struct hk_cs *r2 = test_alloc(sizeof(*r2));
      r2->type = HK_CS_VDM;
      list_addtail(&r2->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, r2, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = r2;
      hk_note_pre_raster_images(cmd, r2);
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
      cmd->current_cs.pre_gfx = pre;
      hk_sync_end_rendering(cmd, false);
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.pre_gfx = NULL;

      T("image-free GS does not force vtx_images or pre_gfx VDM image wait",
        !r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
        pre->sync.pre_gfx_no_img_sync &&
        pre->sync.dep[HK_SYNC_VDM].cut == NULL &&
        r2->sync.dep[HK_SYNC_VDM].cut == r1);
      T("image-free GS submit resolves with TA split",
        submit(q, cmd) && r2->sync.resolved.ta_split &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index &&
        pre->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   }

   /* 3. Image-reading GS negative control: MUST force HK_SYNC_GFX_IMG on
    * both VDM dep_ta and an already-open pre_gfx stream (even on a color pass
    * where only HK_SYNC_GFX_IMG was raised). */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs = test_api_shader(MESA_SHADER_VERTEX);
      struct hk_api_shader *gs_clean = test_api_shader(MESA_SHADER_GEOMETRY);
      struct hk_api_shader *gs_img = test_api_shader(MESA_SHADER_GEOMETRY);
      gs_img->variants[HK_GS_VARIANT_MAIN].info.reads_images = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_clean;

      struct hk_cs *r1 = add(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r2 = test_alloc(sizeof(*r2));
      r2->type = HK_CS_VDM;
      list_addtail(&r2->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, r2, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = r2;
      /* First draw uses image-free GS, opening pre_gfx without HK_SYNC_GFX_IMG. */
      hk_note_pre_raster_images(cmd, r2);
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
      cmd->current_cs.pre_gfx = pre;
      T("pre_gfx starts without HK_SYNC_GFX_IMG before image-reading GS draw",
        pre->sync.pre_gfx_no_img_sync && pre->sync.dep[HK_SYNC_VDM].cut == NULL);

      /* Second draw binds an image-reading GS: must upgrade both r2 and pre. */
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_img;
      hk_note_pre_raster_images(cmd, r2);
      T("image-reading GS upgrades both r2 dep_ta and open pre_gfx to wait on R1",
        r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == r1 &&
        !pre->sync.pre_gfx_no_img_sync && pre->sync.dep[HK_SYNC_VDM].cut == r1);
      hk_sync_end_rendering(cmd, false);
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.pre_gfx = NULL;
   }

   /* 4. Image-reading TES and image-reading SW VS + image-free GS negative
    * controls: both MUST still call hk_sync_vertex_images(). */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs = test_api_shader(MESA_SHADER_VERTEX);
      struct hk_api_shader *tes_img = test_api_shader(MESA_SHADER_TESS_EVAL);
      tes_img->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.gfx.shaders[MESA_SHADER_TESS_EVAL] = tes_img;

      struct hk_cs *r1 = add(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
      struct hk_cs *r2 = add(cmd, false);
      hk_note_pre_raster_images(cmd, r2);
      T("image-reading TES forces vtx_images and dep_ta wait on R1",
        r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == r1);

      struct hk_cmd_buffer *cmd2 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_img = test_api_shader(MESA_SHADER_VERTEX);
      vs_img->variants[HK_VS_VARIANT_SW].info.reads_images = true;
      struct hk_api_shader *gs_clean = test_api_shader(MESA_SHADER_GEOMETRY);
      cmd2->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd2->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_clean;
      struct hk_cs *r3 = add(cmd2, false);
      hk_sync_barrier(cmd2, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
      struct hk_cs *r4 = add(cmd2, false);
      hk_note_pre_raster_images(cmd2, r4);
      T("image-reading SW VS paired with image-free GS still forces vtx_images",
        r4->sync.vtx_images && r4->sync.dep_ta[HK_SYNC_VDM].cut == r3);
   }

   /* 5. Buffer-only VkBufferMemoryBarrier2 and buffer-only VkMemoryBarrier2
    * do NOT pollute HK_SYNC_GFX_IMG for read-only image-sampling VS (even with
    * VK_EXT_descriptor_buffer active). */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_img = test_api_shader(MESA_SHADER_VERTEX);
      vs_img->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.descriptors.buffer_active = true;

      struct hk_cs *r1 = add(cmd, false);

      const VkBufferMemoryBarrier2 buf_bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo buf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buf_bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &buf_dep, true);

      const VkMemoryBarrier2 mem_buf_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT |
                          VK_ACCESS_2_INDEX_READ_BIT |
                          VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
      };
      const VkDependencyInfo mem_buf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_buf_bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &mem_buf_dep, true);

      struct hk_cs *r2 = add(cmd, false);
      hk_note_pre_raster_images(cmd, r2);
      T("buffer-only barriers do not stall image-reading VS TA behind att-only R1",
        r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
        r2->sync.dep[HK_SYNC_VDM].cut == r1);
      T("buffer-only barriers resolve with TA split",
        submit(q, cmd) && r2->sync.resolved.ta_split &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 6. Global VkMemoryBarrier2 negative controls: SHADER_SAMPLED_READ,
    * SHADER_READ, MEMORY_READ, execution-only dstAccessMask==0, and
    * COLOR_ATTACHMENT_WRITE availability chain MUST still populate
    * HK_SYNC_GFX_IMG and stall image-reading VS TA behind R1. */
   const struct {
      const char *name;
      VkAccessFlags2 src_access;
      VkAccessFlags2 dst_access;
   } global_cases[] = {
      {"SHADER_SAMPLED_READ", VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
      {"SHADER_READ", VK_ACCESS_2_SHADER_WRITE_BIT,
       VK_ACCESS_2_SHADER_READ_BIT},
      {"MEMORY_READ", VK_ACCESS_2_SHADER_WRITE_BIT,
       VK_ACCESS_2_MEMORY_READ_BIT},
      {"exec-only dstAccess==0", 0, 0},
      {"COLOR_ATT_WRITE chain", VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
       VK_ACCESS_2_UNIFORM_READ_BIT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(global_cases); ++i) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_img = test_api_shader(MESA_SHADER_VERTEX);
      vs_img->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.descriptors.buffer_active = true;

      struct hk_cs *r1 = add(cmd, false);
      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = global_cases[i].src_access,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = global_cases[i].dst_access,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      struct hk_cs *r2 = add(cmd, false);
      hk_note_pre_raster_images(cmd, r2);
      T("global VkMemoryBarrier2 still stalls image-reading VS TA behind R1",
        r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == r1);
   }

   /* 7. WAR execution-dependency negative control: VS writing external memory
    * MUST still wait on R1 even after a VkBufferMemoryBarrier2 (in-CB and
    * cross-CB) via hk_sync_vertex_exec(). */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r1 = add(cb1, false);
      const VkBufferMemoryBarrier2 war_bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      const VkDependencyInfo war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &war_bar,
      };
      hk_sync_pipeline_barrier_info(cb1, &war_dep, true);

      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_wr = test_api_shader(MESA_SHADER_VERTEX);
      vs_wr->variants[HK_VS_VARIANT_HW].info.writes_external_memory = true;
      cb2->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_wr;
      struct hk_cs *r2 = add(cb2, false);
      hk_note_pre_raster_images(cb2, r2);
      T("VS writes_external_memory sets vtx_exec", r2->sync.vtx_exec);
      struct hk_cmd_buffer *cbs[2] = {cb1, cb2};
      T("cross-CB WAR execution barrier resolves",
        hk_sync_resolve_submit(q, cbs, 2, false, false, 0, NULL));
      T("VS writes_external_memory TA waits on R1 across buffer WAR barrier",
        !r2->sync.resolved.ta_split &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == r1->sync.resolved.index);
   }

   /* 8. J -> K -> M regression: Draw J sets vtx_exec on R2 before pre_gfx
    * exists; Draw K opens pre_gfx with pre_gfx_no_img_sync=true (image-free
    * GS); Draw M binds an image-reading GS. hk_note_pre_raster_images() MUST
    * NOT early-return on cs->sync.vtx_exec and MUST upgrade pre_gfx to wait
    * on R1. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_wr = test_api_shader(MESA_SHADER_VERTEX);
      vs_wr->variants[HK_VS_VARIANT_HW].info.writes_external_memory = true;
      struct hk_api_shader *vs_clean = test_api_shader(MESA_SHADER_VERTEX);
      struct hk_api_shader *gs_clean = test_api_shader(MESA_SHADER_GEOMETRY);
      struct hk_api_shader *gs_img = test_api_shader(MESA_SHADER_GEOMETRY);
      gs_img->variants[HK_GS_VARIANT_MAIN].info.reads_images = true;

      struct hk_cs *r1 = add(cmd, false);
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r2 = test_alloc(sizeof(*r2));
      r2->type = HK_CS_VDM;
      list_addtail(&r2->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, r2, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = r2;

      /* Draw J: VS writes external memory -> sets r2->sync.vtx_exec before
       * pre_gfx exists. */
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_wr;
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = NULL;
      hk_note_pre_raster_images(cmd, r2);
      T("J->K->M: Draw J sets vtx_exec on R2 before pre_gfx exists",
        r2->sync.vtx_exec && cmd->current_cs.pre_gfx == NULL);

      /* Draw K: image-free GS opens pre_gfx with pre_gfx_no_img_sync=true. */
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_clean;
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_clean;
      hk_note_pre_raster_images(cmd, r2);
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
      cmd->current_cs.pre_gfx = pre;
      T("J->K->M: Draw K opens pre_gfx without HK_SYNC_GFX_IMG",
        pre->sync.pre_gfx_no_img_sync && pre->sync.dep[HK_SYNC_VDM].cut == NULL);

      /* Draw M: image-reading GS MUST upgrade pre_gfx even though r2 already
       * has vtx_exec at the current epoch. */
      cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_img;
      hk_note_pre_raster_images(cmd, r2);
      T("J->K->M: Draw M upgrades pre_gfx to wait on R1 despite r2->sync.vtx_exec",
        !pre->sync.pre_gfx_no_img_sync && pre->sync.dep[HK_SYNC_VDM].cut == r1);

      hk_sync_end_rendering(cmd, false);
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.pre_gfx = NULL;
   }

   /* 9. Cross-CB WAR data race regression on depth-only pre_gfx streams:
    * CB1 runs a read-only fragment shader R1 followed by a
    * VkBufferMemoryBarrier2(FRAGMENT_SHADER -> GEOMETRY_SHADER /
    * SHADER_STORAGE_WRITE), which records R1 only in HK_SYNC_GFX_FRAG.
    * CB2 runs a depth-only render pass with a
    * memory-writing GS on pre_gfx. Both when pre_gfx is created after the GS
    * is bound and when pre_gfx is upgraded via hk_sync_vertex_exec(),
    * depth_only_pre_gfx must be cleared so pre_gfx carries the VDM barrier
    * on R1 at submit resolution. */
   {
      const VkBufferMemoryBarrier2 war_gs_bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      const VkDependencyInfo war_gs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &war_gs_bar,
      };
      struct hk_api_shader *vs_clean = test_api_shader(MESA_SHADER_VERTEX);
      struct hk_api_shader *gs_clean = test_api_shader(MESA_SHADER_GEOMETRY);
      struct hk_api_shader *gs_wr = test_api_shader(MESA_SHADER_GEOMETRY);
      gs_wr->variants[HK_GS_VARIANT_MAIN].info.writes_external_memory = true;

      /* (a) pre_gfx opens first with depth_only_pre_gfx=true, then a draw
       * binds a memory-writing GS and calls hk_note_pre_raster_images() ->
       * hk_sync_vertex_exec() must clear depth_only_pre_gfx. */
      struct hk_queue *q1 = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r1 = add(cb1, false);
      hk_sync_pipeline_barrier_info(cb1, &war_gs_dep, true);

      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cb2, false);
      cb2->state.gfx.render.color_att_count = 0;
      cb2->state.gfx.render.depth_att.iview = (struct hk_image_view *)0x1;
      struct hk_cs *r2 = test_alloc(sizeof(*r2));
      r2->type = HK_CS_VDM;
      list_addtail(&r2->node, &cb2->control_streams);
      hk_sync_stream_created(cb2, r2, &cb2->current_cs.gfx, false);
      cb2->current_cs.gfx = r2;

      cb2->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_clean;
      cb2->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_clean;
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &cb2->control_streams);
      hk_sync_stream_created(cb2, pre, &cb2->current_cs.pre_gfx, true);
      cb2->current_cs.pre_gfx = pre;
      T("depth-only clean GS opens pre_gfx with depth_only_pre_gfx=true",
        pre->sync.depth_only_pre_gfx);

      cb2->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_wr;
      hk_note_pre_raster_images(cb2, r2);
      T("hk_sync_vertex_exec clears depth_only_pre_gfx on open pre_gfx",
        !pre->sync.depth_only_pre_gfx && !pre->sync.pre_gfx_no_img_sync);
      hk_sync_end_rendering(cb2, false);
      cb2->current_cs.gfx = NULL;
      cb2->current_cs.pre_gfx = NULL;

      struct hk_cmd_buffer *cbs1[2] = {cb1, cb2};
      T("cross-CB depth-only pre_gfx upgrade WAR resolves",
        hk_sync_resolve_submit(q1, cbs1, 2, false, false, 0, NULL));
      T("cross-CB depth-only pre_gfx upgrade carries VDM barrier on R1",
        pre->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index);

      /* (b) memory-writing GS already bound when pre_gfx is created in
       * hk_sync_stream_created() suppresses depth_only_pre_gfx directly. */
      struct hk_queue *q2 = new_queue(true);
      struct hk_cmd_buffer *cb3 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r3 = add(cb3, false);
      hk_sync_pipeline_barrier_info(cb3, &war_gs_dep, true);

      struct hk_cmd_buffer *cb4 = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cb4, false);
      cb4->state.gfx.render.color_att_count = 0;
      cb4->state.gfx.render.depth_att.iview = (struct hk_image_view *)0x1;
      struct hk_cs *r4 = test_alloc(sizeof(*r4));
      r4->type = HK_CS_VDM;
      list_addtail(&r4->node, &cb4->control_streams);
      hk_sync_stream_created(cb4, r4, &cb4->current_cs.gfx, false);
      cb4->current_cs.gfx = r4;

      cb4->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_clean;
      cb4->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_wr;
      struct hk_cs *pre2 = test_alloc(sizeof(*pre2));
      pre2->type = HK_CS_CDM;
      list_addtail(&pre2->node, &cb4->control_streams);
      hk_sync_stream_created(cb4, pre2, &cb4->current_cs.pre_gfx, true);
      cb4->current_cs.pre_gfx = pre2;
      T("depth-only memory-writing GS suppresses depth_only_pre_gfx at creation",
        !pre2->sync.depth_only_pre_gfx);
      hk_sync_end_rendering(cb4, false);
      cb4->current_cs.gfx = NULL;
      cb4->current_cs.pre_gfx = NULL;

      struct hk_cmd_buffer *cbs2[2] = {cb3, cb4};
      T("cross-CB depth-only pre_gfx creation WAR resolves",
        hk_sync_resolve_submit(q2, cbs2, 2, false, false, 0, NULL));
      T("cross-CB depth-only pre_gfx creation carries VDM barrier on R1",
        pre2->sync.resolved.barrier[HK_SYNC_VDM] == r3->sync.resolved.index);

      /* (c) Prior draw in depth-only pass set r->sync.vtx_exec before pre_gfx
       * opened: hk_sync_stream_created() also suppresses depth_only_pre_gfx. */
      struct hk_cmd_buffer *cb5 = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_begin_rendering(cb5, false);
      cb5->state.gfx.render.color_att_count = 0;
      cb5->state.gfx.render.depth_att.iview = (struct hk_image_view *)0x1;
      struct hk_cs *r5 = test_alloc(sizeof(*r5));
      r5->type = HK_CS_VDM;
      list_addtail(&r5->node, &cb5->control_streams);
      hk_sync_stream_created(cb5, r5, &cb5->current_cs.gfx, false);
      cb5->current_cs.gfx = r5;
      r5->sync.vtx_exec = true;

      cb5->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_clean;
      cb5->state.gfx.shaders[MESA_SHADER_GEOMETRY] = gs_clean;
      struct hk_cs *pre3 = test_alloc(sizeof(*pre3));
      pre3->type = HK_CS_CDM;
      list_addtail(&pre3->node, &cb5->control_streams);
      hk_sync_stream_created(cb5, pre3, &cb5->current_cs.pre_gfx, true);
      cb5->current_cs.pre_gfx = pre3;
      T("depth-only pre_gfx after vtx_exec suppresses depth_only_pre_gfx",
        !pre3->sync.depth_only_pre_gfx);
      hk_sync_end_rendering(cb5, false);
      cb5->current_cs.gfx = NULL;
      cb5->current_cs.pre_gfx = NULL;
   }

   /* 11. Two-barrier VDM transfer availability chain:
    * BLIT/TRANSFER_WRITE -> VERTEX_INPUT/VERTEX_ATTRIBUTE_READ, then
    * VERTEX_INPUT/0 -> VERTEX_SHADER/SHADER_SAMPLED_READ.
    * An attachment-only VDM transfer render (HK_SYNC_XFER without
    * HK_SYNC_XFER_MEM) must stay visible in req[HK_SYNC_GFX_IMG][VDM] and
    * stall an image-reading VS TA behind the blit render. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_api_shader *vs_img = test_api_shader(MESA_SHADER_VERTEX);
      vs_img->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.descriptors.buffer_active = true;

      cmd->sync.kind_override = HK_SYNC_XFER;
      struct hk_cs *blit = add(cmd, false);
      cmd->sync.kind_override = 0;
      T("VDM blit transfer render records HK_SYNC_XFER without HK_SYNC_XFER_MEM",
        blit->sync.kind == HK_SYNC_XFER);

      const VkMemoryBarrier2 bar1 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar1,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep1, true);

      const VkMemoryBarrier2 bar2 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar2,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep2, true);

      T("2-barrier BLIT/TRANSFER_WRITE chain preserves HK_SYNC_XFER in req[GFX_IMG][VDM]",
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut == blit);

      struct hk_cs *r2 = add(cmd, false);
      hk_note_pre_raster_images(cmd, r2);
      T("image-reading VS TA waits on VDM blit render after 2-barrier chain",
        r2->sync.vtx_images && r2->sync.dep_ta[HK_SYNC_VDM].cut == blit);
      T("2-barrier BLIT/TRANSFER_WRITE chain resolves with TA barrier on blit",
        submit(q, cmd) && !r2->sync.resolved.ta_split &&
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == blit->sync.resolved.index);
   }
}

static void
test_pass_merge_unrelated_barrier_vdm_wait(void)
{
   /* Blocker 1 regression: intra-CB Pass 0 (imgA) -> Pass 1 (imgB, unwaited) ->
    * unrelated VkImageMemoryBarrier2 on imgA (ALIAS_BIT or ALL_GRAPHICS_BIT)
    * setting req[GFX_FRAG/IMG][VDM].cut = cs1 -> Pass 2 merged into cs1.
    * Both FS and VS (bloom and unsafe) paths must clamp cut == cs1 to
    * latest_before(cmd, VDM, cs1) == cs0 rather than discarding cut == cs1. */
   struct hk_image img_a = {0}, img_b = {0};
   img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img_a.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   img_b.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   const uint64_t bloom_a = hk_image_att_bloom(&img_a.vk);
   const uint64_t bloom_b = hk_image_att_bloom(&img_b.vk);

   /* 1. FS sampling after merge across ALL_GRAPHICS_BIT / ALIAS_BIT barrier. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs0 = add(cmd, false);
      cs0->sync.att_bloom = bloom_a;
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      hk_sync_end_rendering(cmd, false);
      T("pass-merge unrelated barrier FS: cs1 starts unwaited on VDM",
        cs1->sync.dep[HK_SYNC_VDM].cut == NULL);

      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      T("pass-merge unrelated barrier FS: req[GFX_FRAG][VDM].cut advances to cs1",
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == cs1);

      hk_sync_merge_rendering(cmd, cs1);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge unrelated barrier FS: merged cs1 clamps VDM cut to cs0",
        cs1->sync.dep[HK_SYNC_VDM].cut == cs0);

      struct hk_queue *q = new_queue(true);
      T("pass-merge unrelated barrier FS: submit resolves", submit(q, cmd));
      T("pass-merge unrelated barrier FS: merged cs1 waits on cs0",
        cs1->sync.resolved.barrier[HK_SYNC_VDM] == cs0->sync.resolved.index);
   }

   /* 2. VS sampling (bloom + unsafe) after merge across ALIAS_BIT barrier. */
   for (unsigned unsafe_vs = 0; unsafe_vs < 2; ++unsafe_vs) {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs0 = add(cmd, false);
      cs0->sync.att_bloom = bloom_a;
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      hk_sync_end_rendering(cmd, false);

      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      T("pass-merge unrelated barrier VS: req[GFX_IMG][VDM].cut advances to cs1",
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut == cs1);

      hk_sync_merge_rendering(cmd, cs1);
      if (unsafe_vs)
         hk_sync_vertex_images(cmd, cs1);
      else
         hk_sync_vertex_images_bloom(cmd, cs1, bloom_a);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge unrelated barrier VS: merged cs1 clamps dep & dep_ta to cs0",
        cs1->sync.dep[HK_SYNC_VDM].cut == cs0 &&
           cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);

      struct hk_queue *q = new_queue(true);
      T("pass-merge unrelated barrier VS: submit resolves", submit(q, cmd));
      T("pass-merge unrelated barrier VS: merged cs1 waits on cs0 in frag & TA",
        cs1->sync.resolved.barrier[HK_SYNC_VDM] == cs0->sync.resolved.index &&
           cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              cs0->sync.resolved.index);
   }

   /* 3. Pre-existing VS image reads on cs1 before merge (both bloom and unsafe). */
   for (unsigned unsafe_vs = 0; unsafe_vs < 2; ++unsafe_vs) {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs0 = add(cmd, false);
      cs0->sync.att_bloom = bloom_a;
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      if (unsafe_vs)
         hk_sync_vertex_images(cmd, cs1);
      else
         hk_sync_vertex_images_bloom(cmd, cs1, bloom_a);
      hk_sync_end_rendering(cmd, false);

      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);

      hk_sync_merge_rendering(cmd, cs1);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge pre-existing VS: merged cs1 clamps dep & dep_ta to cs0",
        cs1->sync.dep[HK_SYNC_VDM].cut == cs0 &&
           cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);

      struct hk_queue *q = new_queue(true);
      T("pass-merge pre-existing VS: submit resolves", submit(q, cmd));
      T("pass-merge pre-existing VS: merged cs1 waits on cs0 in frag & TA",
        cs1->sync.resolved.barrier[HK_SYNC_VDM] == cs0->sync.resolved.index &&
           cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              cs0->sync.resolved.index);
   }

   /* 4. Negative control: when cs1 has no earlier VDM in the CB, clamping
    * cut == cs1 yields NULL (no spurious in-CB VDM barrier). */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      hk_sync_end_rendering(cmd, false);

      hk_sync_after_stream(cmd, cs1, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
      hk_sync_merge_rendering(cmd, cs1);
      hk_sync_vertex_images_bloom(cmd, cs1, bloom_a);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge no earlier VDM: clamped cut is NULL",
        cs1->sync.dep[HK_SYNC_VDM].cut == NULL &&
           cs1->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   }

   /* 5. vtx_exec (post-merge hk_sync_vertex_exec and pre-existing vtx_exec
    * across hk_sync_merge_rendering): self-cut cut == cs1 must clamp to cs0. */
   for (unsigned pre_existing = 0; pre_existing < 2; ++pre_existing) {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs0 = add(cmd, false);
      cs0->sync.att_bloom = bloom_a;
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      if (pre_existing)
         hk_sync_vertex_exec(cmd, cs1);
      hk_sync_end_rendering(cmd, false);

      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      T("pass-merge unrelated barrier vtx_exec: req[GFX_IMG][VDM].cut == cs1",
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut == cs1);

      hk_sync_merge_rendering(cmd, cs1);
      if (!pre_existing)
         hk_sync_vertex_exec(cmd, cs1);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge unrelated barrier vtx_exec: merged cs1 clamps dep & dep_ta to cs0",
        cs1->sync.dep[HK_SYNC_VDM].cut == cs0 &&
           cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);

      struct hk_queue *q = new_queue(true);
      T("pass-merge unrelated barrier vtx_exec: submit resolves", submit(q, cmd));
      T("pass-merge unrelated barrier vtx_exec: merged cs1 waits on cs0 in frag & TA",
        cs1->sync.resolved.barrier[HK_SYNC_VDM] == cs0->sync.resolved.index &&
           cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              cs0->sync.resolved.index);
   }

   /* 6. vtx_mem (post-merge hk_sync_vertex_mem and pre-existing vtx_mem
    * across hk_sync_merge_rendering): self-cut cut == cs1 must clamp to cs0. */
   for (unsigned pre_existing = 0; pre_existing < 2; ++pre_existing) {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs0 = add(cmd, false);
      cs0->sync.att_bloom = bloom_a;
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *cs1 = add(cmd, false);
      cs1->sync.att_bloom = bloom_b;
      if (pre_existing)
         hk_sync_vertex_mem(cmd, cs1);
      hk_sync_end_rendering(cmd, false);

      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      T("pass-merge unrelated barrier vtx_mem: req[GFX_VTX_MEM][VDM].cut == cs1",
        cmd->sync.req[util_logbase2(HK_SYNC_GFX_VTX_MEM)][HK_SYNC_VDM].cut == cs1);

      hk_sync_merge_rendering(cmd, cs1);
      if (!pre_existing)
         hk_sync_vertex_mem(cmd, cs1);
      hk_sync_end_rendering(cmd, false);
      T("pass-merge unrelated barrier vtx_mem: merged cs1 clamps dep & dep_ta to cs0",
        cs1->sync.dep[HK_SYNC_VDM].cut == cs0 &&
           cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);

      struct hk_queue *q = new_queue(true);
      T("pass-merge unrelated barrier vtx_mem: submit resolves", submit(q, cmd));
      T("pass-merge unrelated barrier vtx_mem: merged cs1 waits on cs0 in frag & TA",
        cs1->sync.resolved.barrier[HK_SYNC_VDM] == cs0->sync.resolved.index &&
           cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              cs0->sync.resolved.index);
   }
}

static void
test_ta_gfx_mem_gate(void)
{
   const VkMemoryBarrier2 mb_shader_read = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo dep_shader_read = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_shader_read,
   };

   /* vkd3d-proton UAV barrier shape: 0x4000000b80 / 0x260 */
   const VkMemoryBarrier2 mb_vkd3d_uav = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
   };
   const VkDependencyInfo dep_vkd3d_uav = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_vkd3d_uav,
   };

   /* 0. Dependency-kind classification check. */
   uint16_t src = 0, dst = 0;
   hk_sync_dependency_kinds(&dep_shader_read, true, &src, &dst);
   T("SHADER_WRITE->PRE_RASTER/SHADER_READ narrows to FRAG|IMG|VTX_MEM|VTX_UBO",
     src == HK_SYNC_GFX &&
     dst == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_GFX_VTX_MEM |
             HK_SYNC_GFX_VTX_UBO));
   {
      const VkAccessFlags2 non_ubo_shader_reads[] = {
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(non_ubo_shader_reads); ++i) {
         VkMemoryBarrier2 mb_non_ubo = mb_shader_read;
         mb_non_ubo.dstAccessMask = non_ubo_shader_reads[i];
         const VkDependencyInfo dep_non_ubo = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb_non_ubo,
         };
         uint16_t s_nu = 0, d_nu = 0;
         hk_sync_dependency_kinds(&dep_non_ubo, true, &s_nu, &d_nu);
         T("SHADER_SAMPLED_READ/SHADER_STORAGE_READ exclude VTX_UBO",
           s_nu == HK_SYNC_GFX &&
           d_nu == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_GFX_VTX_MEM));
      }
   }
   hk_sync_dependency_kinds(&dep_shader_read, false, &src, &dst);
   T("without image_class SHADER_READ barrier keeps HK_SYNC_GFX",
     dst == HK_SYNC_GFX);

   /* 1. Positive: fullscreen VS (0 SSBO/BDA/texel/image reads) after kind=0x21
    *    render + SHADER_WRITE -> PRE_RASTER/SHADER_READ (and vkd3d UAV shape)
    *    unlocks TA(B) || 3D(A) while fragment half still waits on R0. */
   for (unsigned variant = 0; variant < 2; ++variant) {
      const VkDependencyInfo *dep =
         variant == 0 ? &dep_shader_read : &dep_vkd3d_uav;
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0 = add(cmd, false);
      hk_sync_note_memory_write(cmd, r0);
      struct hk_cs *c0 = add(cmd, true);
      hk_sync_pipeline_barrier_info(cmd, dep, true);
      struct hk_cs *r1 = add(cmd, false);

      T("fullscreen VS skips dep_ta VDM wait on kind=0x21 R0 while frag waits",
        (r0->sync.kind & HK_SYNC_GFX_MEM) != 0 &&
        r1->sync.dep[HK_SYNC_VDM].cut == r0 &&
        r1->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      if (variant == 1) {
         T("fullscreen VS skips dep_ta CDM wait on C0 while frag waits",
           r1->sync.dep[HK_SYNC_CDM].cut == c0 &&
           r1->sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      }

      struct hk_queue *q = new_queue(true);
      T("fullscreen VS TA-split submit resolves", submit(q, cmd));
      T("fullscreen VS resolved TA overlaps R0 while FRAG waits on R0",
        r1->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r1->sync.resolved.ta_split);

      /* Cross-submit: fullscreen VS still overlaps R0 in TA, while a VS
       * calling hk_sync_vertex_mem() strictly waits on R0 in TA. */
      struct hk_cmd_buffer *cb_bar = timestamp_cmd(AGX_CHIP_G17P, true);
      hk_sync_pipeline_barrier_info(cb_bar, dep, true);
      T("cross-submit TA gate barrier resolves", submit(q, cb_bar));

      struct hk_cmd_buffer *cb_fs = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r_fs = add(cb_fs, false);
      struct hk_queue q_fs = *q;
      T("cross-submit fullscreen VS single-stream resolves",
        submit(&q_fs, cb_fs));
      T("cross-submit fullscreen VS overlaps R0 in TA while FRAG waits",
        r_fs->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_fs->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        r_fs->sync.resolved.ta_split);

      struct hk_cmd_buffer *cb_ssbo = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r_ssbo = add(cb_ssbo, false);
      hk_sync_vertex_mem(cb_ssbo, r_ssbo);
      struct hk_queue q_ssbo = *q;
      T("cross-submit SSBO VS single-stream resolves",
        submit(&q_ssbo, cb_ssbo));
      T("cross-submit SSBO VS waits on R0 in TA (not split)",
        r_ssbo->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_ssbo->sync.resolved.prior_ta[HK_SYNC_VDM] == 1);

      /* Combined bloom-filtered vertex images + vertex SSBO reads must still
       * include HK_SYNC_GFX_VTX_MEM in resolve_exact_vdm_ta_bloom(). */
      struct hk_cmd_buffer *cb_both = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r_both = add(cb_both, false);
      hk_sync_vertex_images_bloom(cb_both, r_both, UINT64_C(1) << 7);
      hk_sync_vertex_mem(cb_both, r_both);
      struct hk_queue q_both = *q;
      T("cross-submit bloom-img + SSBO VS resolves",
        submit(&q_both, cb_both));
      T("cross-submit bloom-img + SSBO VS waits on R0 in TA",
        r_both->sync.resolved.prior_ta[HK_SYNC_VDM] >= 1);
   }

   /* 2. Negative: VS reading SSBO / BDA / texel buffer (hk_sync_vertex_mem)
    *    MUST wait on R0 (kind=0x21) in dep_ta (and skips attachment-only R_att
    *    recorded after R0), and waits on CDM C0 too. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0 = add(cmd, false);
      hk_sync_note_memory_write(cmd, r0);
      struct hk_cs *r_att = add(cmd, false);
      struct hk_cs *c0 = add(cmd, true);
      hk_sync_pipeline_barrier_info(cmd, &dep_vkd3d_uav, true);
      struct hk_cs *r_ssbo = add(cmd, false);
      hk_sync_vertex_mem(cmd, r_ssbo);
      T("SSBO/BDA/texel VS waits on R0 (memory_cut) and C0 in dep_ta, FRAG on R_att",
        r_ssbo->sync.vtx_mem &&
        r_ssbo->sync.dep[HK_SYNC_VDM].cut == r_att &&
        r_ssbo->sync.dep_ta[HK_SYNC_VDM].cut == r0 &&
        r_ssbo->sync.dep_ta[HK_SYNC_CDM].cut == c0);

      struct hk_queue *q = new_queue(true);
      T("SSBO VS in-CB submit resolves", submit(q, cmd));
      T("SSBO VS resolved barrier_ta waits on R0 and C0",
        r_ssbo->sync.resolved.barrier[HK_SYNC_VDM] == 2 &&
        r_ssbo->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1 &&
        r_ssbo->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);
   }

   /* 3. Negative: indirect / descriptor-buffer / MEMORY_READ barriers and QFOT
    *    buffer barriers MUST wait on R0 unconditionally. */
   {
      const VkAccessFlags2 unconditional_accesses[] = {
         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
         VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
         VK_ACCESS_2_MEMORY_READ_BIT,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(unconditional_accesses); ++i) {
         const VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
            .dstAccessMask =
               VK_ACCESS_2_SHADER_READ_BIT | unconditional_accesses[i],
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
         };
         struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
         struct hk_cs *r0 = add(cmd, false);
         hk_sync_note_memory_write(cmd, r0);
         hk_sync_pipeline_barrier_info(cmd, &dep, true);
         struct hk_cs *r1 = add(cmd, false);
         T("indirect/desc/MEMORY_READ barrier waits on R0 in dep_ta",
           r1->sync.dep_ta[HK_SYNC_VDM].cut == r0);
      }

      /* Same-QF buffer barrier narrows; cross-QF buffer barrier stays unconditional. */
      const VkBufferMemoryBarrier2 bb_same = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
      const VkDependencyInfo dep_bb_same = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_same,
      };
      struct hk_cmd_buffer *cmd_bb = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0_bb = add(cmd_bb, false);
      hk_sync_note_memory_write(cmd_bb, r0_bb);
      hk_sync_pipeline_barrier_info(cmd_bb, &dep_bb_same, true);
      struct hk_cs *r1_bb = add(cmd_bb, false);
      T("same-QF buffer SHADER_STORAGE_READ barrier skips dep_ta for fullscreen VS",
        r1_bb->sync.dep[HK_SYNC_VDM].cut == r0_bb &&
        r1_bb->sync.dep_ta[HK_SYNC_VDM].cut == NULL);

      VkBufferMemoryBarrier2 bb_qf = bb_same;
      bb_qf.srcQueueFamilyIndex = 0;
      bb_qf.dstQueueFamilyIndex = 1;
      const VkDependencyInfo dep_bb_qf = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_qf,
      };
      struct hk_cmd_buffer *cmd_qf = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0_qf = add(cmd_qf, false);
      hk_sync_note_memory_write(cmd_qf, r0_qf);
      hk_sync_pipeline_barrier_info(cmd_qf, &dep_bb_qf, true);
      struct hk_cs *r1_qf = add(cmd_qf, false);
      T("QFOT buffer barrier keeps unconditional dep_ta wait on R0",
        r1_qf->sync.dep_ta[HK_SYNC_VDM].cut == r0_qf);
   }

   /* 4. Negative: Execution-only dstAccessMask == 0 WAR barrier and
    *    execution dependency chain into VERTEX_INPUT MUST wait on R0. */
   {
      const VkMemoryBarrier2 mb_exec = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT,
         .dstAccessMask = 0,
      };
      const VkDependencyInfo dep_exec = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_exec,
      };
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0 = add(cmd, false);
      hk_sync_note_memory_write(cmd, r0);
      hk_sync_pipeline_barrier_info(cmd, &dep_exec, true);
      struct hk_cs *r1 = add(cmd, false);
      T("execution-only dstAccessMask==0 WAR barrier waits on R0 in dep_ta",
        r1->sync.dep_ta[HK_SYNC_VDM].cut == r0);

      /* Barrier chain: R0 -> PRE_RASTER/SHADER_READ -> VERTEX_SHADER/0 ->
       * VERTEX_INPUT/VERTEX_ATTRIBUTE_READ chains R0 into HK_SYNC_GFX_VTX_VB
       * (stalls TA once VB/IB is used, stays split for procedural draw), while
       * chaining into DRAW_INDIRECT/INDIRECT_COMMAND_READ stalls TA
       * unconditionally. */
      const VkMemoryBarrier2 mb_chain_vb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
      };
      const VkDependencyInfo dep_chain_vb = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_chain_vb,
      };
      struct hk_cmd_buffer *cmd_ch = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0_ch = add(cmd_ch, false);
      hk_sync_note_memory_write(cmd_ch, r0_ch);
      hk_sync_pipeline_barrier_info(cmd_ch, &dep_shader_read, true);
      hk_sync_pipeline_barrier_info(cmd_ch, &dep_chain_vb, true);
      struct hk_cs *r1_ch = add(cmd_ch, false);
      T("barrier chain into VERTEX_INPUT/VERTEX_ATTRIBUTE_READ keeps procedural TA split",
        r1_ch->sync.dep[HK_SYNC_VDM].cut == r0_ch &&
        r1_ch->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      hk_sync_vertex_vb(cmd_ch, r1_ch);
      T("barrier chain into VERTEX_INPUT/VERTEX_ATTRIBUTE_READ stalls TA on vtx_vb",
        r1_ch->sync.dep_ta[HK_SYNC_VDM].cut == r0_ch);

      const VkMemoryBarrier2 mb_chain_ind = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
      };
      const VkDependencyInfo dep_chain_ind = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_chain_ind,
      };
      struct hk_cmd_buffer *cmd_ind = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0_ind = add(cmd_ind, false);
      hk_sync_note_memory_write(cmd_ind, r0_ind);
      hk_sync_pipeline_barrier_info(cmd_ind, &dep_shader_read, true);
      hk_sync_pipeline_barrier_info(cmd_ind, &dep_chain_ind, true);
      struct hk_cs *r1_ind = add(cmd_ind, false);
      T("barrier chain into DRAW_INDIRECT waits on R0 unconditionally in dep_ta",
        r1_ind->sync.dep_ta[HK_SYNC_VDM].cut == r0_ind);
   }

   /* 4b. Granular HK_SYNC_GFX_VTX_VB (VERTEX_ATTRIBUTE_READ / INDEX_READ) and
    *     HK_SYNC_GFX_VTX_UBO (UNIFORM_READ) TA-split gating. */
   {
      const VkMemoryBarrier2 mb_vb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_INDEX_READ_BIT,
      };
      const VkDependencyInfo dep_vb = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vb,
      };
      uint16_t s_vb = 0, d_vb = 0;
      hk_sync_dependency_kinds(&dep_vb, true, &s_vb, &d_vb);
      T("VERTEX_ATTRIBUTE_READ|INDEX_READ narrows to FRAG|VTX_VB",
        s_vb == HK_SYNC_COMPUTE &&
        d_vb == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_VTX_VB));

      /* Procedural non-indexed draw (attribs_read == 0) does NOT stall TA. */
      struct hk_api_shader *vs_proc = test_api_shader(MESA_SHADER_VERTEX);
      vs_proc->variants[HK_VS_VARIANT_HW].info.vs.attribs_read = 0;
      vs_proc->variants[HK_VS_VARIANT_HW].info.reads_external_memory = false;
      vs_proc->variants[HK_VS_VARIANT_HW].info.reads_ubo = false;

      struct hk_cmd_buffer *cb_proc = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c0 = add(cb_proc, true);
      hk_sync_pipeline_barrier_info(cb_proc, &dep_vb, true);
      struct hk_cs *r_proc = add(cb_proc, false);
      cb_proc->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_proc;
      hk_note_pre_raster_images_ex(cb_proc, r_proc, false);
      struct hk_queue *q_proc = new_queue(true);
      T("procedural non-indexed draw after VB/IB barrier resolves",
        submit(q_proc, cb_proc));
      T("procedural non-indexed draw does NOT stall TA on VB/IB barrier",
        !r_proc->sync.vtx_vb &&
        r_proc->sync.dep[HK_SYNC_CDM].cut == c0 &&
        r_proc->sync.dep_ta[HK_SYNC_CDM].cut == NULL &&
        r_proc->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_proc->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        r_proc->sync.resolved.ta_split);

      /* Draw with attribs_read != 0 DOES stall TA on VB/IB barrier. */
      struct hk_api_shader *vs_attr = test_api_shader(MESA_SHADER_VERTEX);
      vs_attr->variants[HK_VS_VARIANT_HW].info.vs.attribs_read = BITFIELD_BIT(0);
      vs_attr->variants[HK_VS_VARIANT_HW].info.reads_external_memory = false;
      vs_attr->variants[HK_VS_VARIANT_HW].info.reads_ubo = false;

      struct hk_cmd_buffer *cb_attr = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_attr = add(cb_attr, true);
      hk_sync_pipeline_barrier_info(cb_attr, &dep_vb, true);
      struct hk_cs *r_attr = add(cb_attr, false);
      cb_attr->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_attr;
      hk_note_pre_raster_images_ex(cb_attr, r_attr, false);
      struct hk_queue *q_attr = new_queue(true);
      T("attribs_read!=0 draw after VB/IB barrier resolves",
        submit(q_attr, cb_attr));
      T("attribs_read!=0 draw stalls TA on VB/IB barrier",
        r_attr->sync.vtx_vb &&
        r_attr->sync.dep_ta[HK_SYNC_CDM].cut == c_attr &&
        r_attr->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_attr->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1 &&
        !r_attr->sync.resolved.ta_split);

      /* Indexed draw with attribs_read == 0 DOES stall TA on VB/IB barrier. */
      struct hk_cmd_buffer *cb_idx = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_idx = add(cb_idx, true);
      hk_sync_pipeline_barrier_info(cb_idx, &dep_vb, true);
      struct hk_cs *r_idx = add(cb_idx, false);
      cb_idx->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_proc;
      hk_note_pre_raster_images_ex(cb_idx, r_idx, true);
      struct hk_queue *q_idx = new_queue(true);
      T("indexed procedural draw after VB/IB barrier resolves",
        submit(q_idx, cb_idx));
      T("indexed draw stalls TA on VB/IB barrier",
        r_idx->sync.vtx_vb &&
        r_idx->sync.dep_ta[HK_SYNC_CDM].cut == c_idx &&
        r_idx->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_idx->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1 &&
        !r_idx->sync.resolved.ta_split);

      /* UNIFORM_READ barrier: VS without UBO does NOT stall TA, VS with UBO DOES. */
      const VkMemoryBarrier2 mb_ubo = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo dep_ubo = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_ubo,
      };
      uint16_t s_ubo = 0, d_ubo = 0;
      hk_sync_dependency_kinds(&dep_ubo, true, &s_ubo, &d_ubo);
      T("UNIFORM_READ narrows to FRAG|VTX_UBO",
        s_ubo == HK_SYNC_COMPUTE &&
        d_ubo == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_VTX_UBO));

      struct hk_cmd_buffer *cb_noubo = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_noubo = add(cb_noubo, true);
      hk_sync_pipeline_barrier_info(cb_noubo, &dep_ubo, true);
      struct hk_cs *r_noubo = add(cb_noubo, false);
      cb_noubo->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_proc;
      hk_note_pre_raster_images_ex(cb_noubo, r_noubo, false);
      struct hk_queue *q_noubo = new_queue(true);
      T("no-UBO VS after UNIFORM_READ barrier resolves",
        submit(q_noubo, cb_noubo));
      T("no-UBO VS does NOT stall TA on UNIFORM_READ barrier",
        !r_noubo->sync.vtx_ubo &&
        r_noubo->sync.dep[HK_SYNC_CDM].cut == c_noubo &&
        r_noubo->sync.dep_ta[HK_SYNC_CDM].cut == NULL &&
        r_noubo->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_noubo->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        r_noubo->sync.resolved.ta_split);

      struct hk_api_shader *vs_ubo = test_api_shader(MESA_SHADER_VERTEX);
      vs_ubo->variants[HK_VS_VARIANT_HW].info.vs.attribs_read = 0;
      vs_ubo->variants[HK_VS_VARIANT_HW].info.reads_external_memory = false;
      vs_ubo->variants[HK_VS_VARIANT_HW].info.reads_ubo = true;

      struct hk_cmd_buffer *cb_ubo = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_ubo = add(cb_ubo, true);
      hk_sync_pipeline_barrier_info(cb_ubo, &dep_ubo, true);
      struct hk_cs *r_ubo = add(cb_ubo, false);
      cb_ubo->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_ubo;
      hk_note_pre_raster_images_ex(cb_ubo, r_ubo, false);
      struct hk_queue *q_ubo = new_queue(true);
      T("UBO-reading VS after UNIFORM_READ barrier resolves",
        submit(q_ubo, cb_ubo));
      T("UBO-reading VS stalls TA on UNIFORM_READ barrier",
        r_ubo->sync.vtx_ubo &&
        r_ubo->sync.dep_ta[HK_SYNC_CDM].cut == c_ubo &&
        r_ubo->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_ubo->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1 &&
        !r_ubo->sync.resolved.ta_split);

      /* Combined DX12 GENERIC_READ barrier: procedural fullscreen VS stays TA-split. */
      const VkMemoryBarrier2 mb_generic = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_UNIFORM_READ_BIT |
                          VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_INDEX_READ_BIT,
      };
      const VkDependencyInfo dep_generic = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_generic,
      };
      struct hk_cmd_buffer *cb_gen = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_gen = add(cb_gen, true);
      hk_sync_pipeline_barrier_info(cb_gen, &dep_generic, true);
      struct hk_cs *r_gen = add(cb_gen, false);
      cb_gen->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_proc;
      hk_note_pre_raster_images_ex(cb_gen, r_gen, false);
      struct hk_queue *q_gen = new_queue(true);
      T("DX12 GENERIC_READ procedural fullscreen draw resolves",
        submit(q_gen, cb_gen));
      T("DX12 GENERIC_READ procedural fullscreen draw stays TA-split",
        r_gen->sync.dep[HK_SYNC_CDM].cut == c_gen &&
        r_gen->sync.dep_ta[HK_SYNC_CDM].cut == NULL &&
        r_gen->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_gen->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        r_gen->sync.resolved.ta_split);

      /* INDIRECT_COMMAND_READ barrier STILL stays coarse HK_SYNC_GFX and stalls TA. */
      const VkMemoryBarrier2 mb_ind = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
      };
      const VkDependencyInfo dep_ind = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_ind,
      };
      uint16_t s_ind = 0, d_ind = 0;
      hk_sync_dependency_kinds(&dep_ind, true, &s_ind, &d_ind);
      T("INDIRECT_COMMAND_READ stays coarse HK_SYNC_GFX",
        (d_ind & HK_SYNC_GFX) != 0);
      struct hk_cmd_buffer *cb_i = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *c_i = add(cb_i, true);
      hk_sync_pipeline_barrier_info(cb_i, &dep_ind, true);
      struct hk_cs *r_i = add(cb_i, false);
      cb_i->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_proc;
      hk_note_pre_raster_images_ex(cb_i, r_i, false);
      struct hk_queue *q_i = new_queue(true);
      T("INDIRECT_COMMAND_READ procedural draw resolves", submit(q_i, cb_i));
      T("INDIRECT_COMMAND_READ stalls TA even for procedural VS",
        r_i->sync.dep_ta[HK_SYNC_CDM].cut == c_i &&
        r_i->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r_i->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1 &&
        !r_i->sync.resolved.ta_split);

      /* Explicit VERTEX_INPUT stage without VB/IB access stays coarse HK_SYNC_GFX. */
      const VkMemoryBarrier2 mb_vi_no_vb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo dep_vi_no_vb = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vi_no_vb,
      };
      uint16_t s_vi = 0, d_vi = 0;
      hk_sync_dependency_kinds(&dep_vi_no_vb, true, &s_vi, &d_vi);
      T("explicit VERTEX_INPUT without VB/IB access stays coarse HK_SYNC_GFX",
        (d_vi & HK_SYNC_GFX) != 0);
   }

   /* 5. USC invalidate elision interaction with hk_sync_vertex_mem():
    *    (a) When anchor r1 lacks HK_SYNC_GFX_VTX_MEM in ta_carry_covered,
    *        r2 joining vtx_mem restores render-start USC invalidate (cross-CB
    *        carry could delay r2's TA past r1's USC invalidate).
    *    (b) When anchor r1 itself joins vtx_mem, r1 stays anchor with
    *        HK_SYNC_GFX_VTX_MEM in ta_carry_covered, so ordered r2 joining
    *        vtx_mem without new barriers keeps USC invalidate elided! */
   {
      const uint32_t word_inval =
         AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
      const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;
      const VkMemoryBarrier2 frag_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo frag_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &frag_mb,
      };
      struct hk_cmd_buffer *u1 = usc_inval_cmd(AGX_CHIP_G17P);
      uint32_t c1 = 0, c2 = 0;
      hk_sync_pipeline_barrier_info(u1, &frag_dep, true);
      struct hk_cs *cr1 = add_vdm_with_barrier(u1, &c1);
      hk_sync_pipeline_barrier_info(u1, &frag_dep, true);
      struct hk_cs *cr2 = add_vdm_with_barrier(u1, &c2);
      T("pre-vtx_mem ordered r2 starts with USC inval elided",
        c1 == word_inval && c2 == word_plain && cr2->sync.usc_inval_elided &&
        u1->sync.usc_inval_vdm == cr1);
      hk_sync_vertex_mem(u1, cr2);
      T("r2 joining vtx_mem behind non-vtx_mem anchor restores USC inval",
        cr2->sync.vtx_mem && c2 == word_inval && !cr2->sync.usc_inval_elided);

      struct hk_cmd_buffer *u2 = usc_inval_cmd(AGX_CHIP_G17P);
      uint32_t d1 = 0, d2 = 0;
      hk_sync_pipeline_barrier_info(u2, &frag_dep, true);
      struct hk_cs *dr1 = add_vdm_with_barrier(u2, &d1);
      hk_sync_vertex_mem(u2, dr1);
      T("anchor r1 joining vtx_mem stays anchor with VTX_MEM ta_carry coverage",
        dr1->sync.vtx_mem && d1 == word_inval &&
        u2->sync.usc_inval_vdm == dr1 &&
        (dr1->sync.ta_carry_covered & HK_SYNC_GFX_VTX_MEM));
      hk_sync_pipeline_barrier_info(u2, &frag_dep, true);
      struct hk_cs *dr2 = add_vdm_with_barrier(u2, &d2);
      hk_sync_vertex_mem(u2, dr2);
      T("ordered r2 joining vtx_mem behind vtx_mem anchor keeps USC inval elided",
        dr2->sync.vtx_mem && d2 == word_plain && dr2->sync.usc_inval_elided);
      uint32_t d3 = 0;
      hk_sync_pipeline_barrier_info(u2, &dep_shader_read, true);
      struct hk_cs *dr3 = add_vdm_with_barrier(u2, &d3);
      hk_sync_vertex_mem(u2, dr3);
      T("r3 joining vtx_mem after new VTX_MEM prior barrier restores USC inval",
        dr3->sync.vtx_mem && d3 == word_inval && !dr3->sync.usc_inval_elided);

      /* Prior-prune does not force an unnecessary query solely for vtx_mem when
       * queue tail is already retired. */
      struct hk_queue *pq = new_queue(true);
      struct hk_cmd_buffer *p_prev = timestamp_cmd(AGX_CHIP_G17P, true);
      add(p_prev, false);
      pq->drm.timeline_value = 5;
      T("prior-prune setup prev render",
        hk_sync_resolve_submit(pq, &p_prev, 1, false, false, 0, NULL));
      struct hk_cmd_buffer *p_vtx = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *pv = add(p_vtx, false);
      hk_sync_vertex_mem(p_vtx, pv);
      const uint64_t zero_floor[HK_SYNC_NUM_SQ] = {0, 0};
      T("vtx_mem alone does not force prior-prune query when queue tail is empty",
        pv->sync.vtx_mem && hk_sync_submit_has_unretired_priors(pq) &&
        !hk_sync_submit_needs_prior_prune(pq, &p_vtx, 1, zero_floor, false));

      /* 7. In-pass split barrier + color-attachment pre_gfx (software GS/Tess):
       *    Inside a color-attachment render pass (in_pass == true,
       *    depth_only_pre_gfx == false), an in-pass split SHADER_WRITE ->
       *    pre-raster SHADER_READ memory/buffer barrier records r1 only in
       *    st->pass_req[FRAG|IMG|VTX_MEM][VDM]. A following pre_gfx stream
       *    (CDM) must merge st->pass_req[k][sq] for non-fragment classes so
       *    Draw 2's software GS/Tess SSBO read waits on r1's VDM write, while
       *    an in-pass fragment-only barrier (pass_req[HK_SYNC_GFX_FRAG])
       *    still does NOT leak into pre_gfx. */
      {
         const VkMemoryBarrier2 mb_gs_ssbo = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         };
         const VkDependencyInfo dep_gs_ssbo = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb_gs_ssbo,
         };
         struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
         hk_sync_begin_rendering(cmd, false);
         cmd->state.gfx.render.color_att_count = 1;

         struct hk_cs *r1 = test_alloc(sizeof(*r1));
         r1->type = HK_CS_VDM;
         list_addtail(&r1->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r1, &cmd->current_cs.gfx, false);
         cmd->current_cs.gfx = r1;
         hk_sync_note_memory_write(cmd, r1);

         /* In-pass split barrier ends r1 while keeping in_pass == true. */
         cmd->current_cs.gfx = NULL;
         hk_sync_pass_pipeline_barrier(cmd, &dep_gs_ssbo, true);
         T("in-pass GS SHADER_STORAGE_READ barrier populates pass_req[VTX_MEM] not pass_req[GFX]",
           cmd->sync.pass_req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == NULL &&
           cmd->sync.pass_req[util_logbase2(HK_SYNC_GFX_VTX_MEM)][HK_SYNC_VDM].cut == r1 &&
           cmd->sync.req[util_logbase2(HK_SYNC_GFX_VTX_MEM)][HK_SYNC_VDM].cut == NULL);

         /* Draw 2 opens r2 and a color-attachment pre_gfx CDM stream for GS. */
         struct hk_cs *r2 = test_alloc(sizeof(*r2));
         r2->type = HK_CS_VDM;
         list_addtail(&r2->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r2, &cmd->current_cs.gfx, false);
         cmd->current_cs.gfx = r2;

         struct hk_api_shader *dummy_gs = test_api_shader(MESA_SHADER_GEOMETRY);
         dummy_gs->variants[0].info.reads_external_memory = true;
         cmd->state.gfx.shaders[MESA_SHADER_GEOMETRY] = dummy_gs;
         struct hk_cs *pre = test_alloc(sizeof(*pre));
         pre->type = HK_CS_CDM;
         list_addtail(&pre->node, &r2->node);
         hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
         cmd->current_cs.pre_gfx = pre;
         hk_sync_end_rendering(cmd, false);
         cmd->current_cs.gfx = NULL;
         cmd->current_cs.pre_gfx = NULL;

         T("in-pass split barrier + color-att pre_gfx waits on r1 VDM",
           !pre->sync.depth_only_pre_gfx &&
           pre->sync.dep[HK_SYNC_VDM].cut == r1 &&
           pre->sync.dep_ta[HK_SYNC_VDM].cut == r1 &&
           r2->sync.dep[HK_SYNC_CDM].cut == pre &&
           r2->sync.dep_ta[HK_SYNC_CDM].cut == pre);

         struct hk_queue *q = new_queue(true);
         T("in-pass split barrier + color-att pre_gfx submit resolves",
           submit(q, cmd));
         T("in-pass split barrier + color-att pre_gfx resolved barrier waits on r1",
           pre->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           r2->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

         /* Negative: an in-pass fragment-only barrier (pass_req[GFX_FRAG])
          * must NOT leak into pre_gfx. */
         struct hk_cmd_buffer *cmd_frag = timestamp_cmd(AGX_CHIP_G17P, true);
         hk_sync_begin_rendering(cmd_frag, false);
         cmd_frag->state.gfx.render.color_att_count = 1;
         struct hk_cs *fr1 = test_alloc(sizeof(*fr1));
         fr1->type = HK_CS_VDM;
         list_addtail(&fr1->node, &cmd_frag->control_streams);
         hk_sync_stream_created(cmd_frag, fr1, &cmd_frag->current_cs.gfx, false);
         cmd_frag->current_cs.gfx = fr1;
         cmd_frag->current_cs.gfx = NULL;
         hk_sync_pass_pipeline_barrier(cmd_frag, &frag_dep, true);
         struct hk_cs *fr2 = test_alloc(sizeof(*fr2));
         fr2->type = HK_CS_VDM;
         list_addtail(&fr2->node, &cmd_frag->control_streams);
         hk_sync_stream_created(cmd_frag, fr2, &cmd_frag->current_cs.gfx, false);
         cmd_frag->current_cs.gfx = fr2;
         struct hk_cs *fpre = test_alloc(sizeof(*fpre));
         fpre->type = HK_CS_CDM;
         list_addtail(&fpre->node, &fr2->node);
         hk_sync_stream_created(cmd_frag, fpre, &cmd_frag->current_cs.pre_gfx,
                                true);
         hk_sync_end_rendering(cmd_frag, false);
         T("in-pass fragment-only pass_req[GFX_FRAG] does not leak into pre_gfx",
           !fpre->sync.depth_only_pre_gfx &&
           fpre->sync.dep[HK_SYNC_VDM].cut == NULL);
      }
   }
}

static void
test_pre_gfx_wait_all_clears_narrowing(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *pre = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   pre->sync.depth_only_pre_gfx = true;
   pre->sync.robust_index_pre_gfx = true;
   pre->sync.pre_gfx_no_img_sync = true;

   const uint16_t narrowed_carry =
      hk_sync_stream_carry(&pre->sync, pre->sync.kind);
   T("narrowed pre_gfx strips HK_SYNC_GFX_IMG and HK_SYNC_GFX_FRAG",
     (narrowed_carry & (HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG)) == 0);

   hk_sync_pre_gfx_wait_all(cmd, pre);
   T("hk_sync_pre_gfx_wait_all clears all pre_gfx narrowing flags",
     !pre->sync.depth_only_pre_gfx &&
     !pre->sync.robust_index_pre_gfx &&
     !pre->sync.pre_gfx_no_img_sync);

   const uint16_t widened_carry =
      hk_sync_stream_carry(&pre->sync, pre->sync.kind);
   T("widened pre_gfx preserves HK_SYNC_GFX_IMG and HK_SYNC_GFX_FRAG",
     (widened_carry & (HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG)) ==
     (HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG));
   hk_sync_end_rendering(cmd, false);
}

static void
test_cdm_general_to_ro_frag_sync(void)
{
   /* Pick two addresses whose image blooms are guaranteed disjoint. */
   const uint64_t va_a = 0x90000000ull;
   uint64_t va_b = 0x91000000ull;
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += 0x10000ull;
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);

   struct hk_image img_a = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_a}},
   };

   struct hk_descriptor_set_layout layout = {0};
   struct hk_descriptor_set set_a = {
      .layout = &layout,
      .gfx_img_bloom = bloom_a,
      .vs_img_bloom = bloom_a,
   };
   struct hk_descriptor_set set_b = {
      .layout = &layout,
      .gfx_img_bloom = bloom_b,
      .vs_img_bloom = bloom_b,
   };

   struct hk_api_shader *vs_plain = test_api_shader(MESA_SHADER_VERTEX);
   struct hk_api_shader *vs_img = test_api_shader(MESA_SHADER_VERTEX);
   vs_img->variants[HK_VS_VARIANT_HW].info.reads_images = true;
   struct hk_api_shader *fs_img = test_api_shader(MESA_SHADER_FRAGMENT);
   fs_img->variants[0].info.reads_images = true;

   /* 1. Intra-CB GENERAL -> SHADER_READ_ONLY_OPTIMAL (COMPUTE -> COMPUTE,
    *    SHADER_WRITE -> SHADER_READ, omitting FRAGMENT_SHADER_BIT) on G17P
    *    with load_hazard_frag == false (HAL200). */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;
      T("cdm-ro: G17P test fixture has load_hazard_frag == false",
        !hk_sync_load_hazard_frag(hk_cmd_buffer_device(cmd)));

      struct hk_cs *c0 = add(cmd, true);

      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));

      T("cdm-ro: barrier deferred into cdm_ro_img_barriers[]",
        cmd->sync.cdm_ro_img_barrier_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_max_cdm == c0 &&
           cmd->sync.cdm_ro_img_barrier_bloom == bloom_a);

      /* Unrelated VDM render reading only img_b: zero bubble! */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_unrel = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_b;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_unrel);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: unrelated VDM render reading img_b has zero CDM wait",
        r_unrel->sync.dep[HK_SYNC_CDM].cut == NULL &&
           r_unrel->sync.dep[HK_SYNC_CDM].prior == 0 &&
           r_unrel->sync.dep_ta[HK_SYNC_CDM].cut == NULL);

      /* Sampling VDM render reading img_a: gets CDM cut c0 and restores USC
       * invalidation even with load_hazard_frag == false, while keeping TA
       * free when only FS samples. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_samp = add(cmd, false);
      uint32_t vdm_barrier_word = 0;
      r_samp->agx3_vdm_barrier_ptr = &vdm_barrier_word;
      r_samp->sync.usc_inval_elided = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_samp);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: sampling VDM render reading img_a gets dep[CDM].cut == c0",
        r_samp->sync.dep[HK_SYNC_CDM].cut == c0 &&
           r_samp->sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      T("cdm-ro: sampling VDM render restores USC invalidation",
        !r_samp->sync.usc_inval_elided &&
           (vdm_barrier_word & AGX_VDM_BARRIER_CORE_USC_INVAL) != 0);

      /* Conservative UINT64_MAX read bloom fallback (e.g. descriptor buffers). */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_descbuf = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.buffer_active = true;
      hk_note_pre_raster_images(cmd, r_descbuf);
      cmd->state.gfx.descriptors.buffer_active = false;
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: conservative UINT64_MAX read bloom gets dep[CDM].cut == c0",
        r_descbuf->sync.read_img_bloom == UINT64_MAX &&
           r_descbuf->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Vertex-stage sampling of unrelated img_b: zero bubble on TA and FRAG. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_vtx_unrel = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_b;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_vtx_unrel);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: vertex render reading unrelated img_b has zero CDM wait",
        r_vtx_unrel->sync.dep[HK_SYNC_CDM].cut == NULL &&
           r_vtx_unrel->sync.dep_ta[HK_SYNC_CDM].cut == NULL);

      /* Vertex-stage sampling of img_a: BOTH dep_ta[CDM] and dep[CDM] wait on c0. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_vtx_a = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_vtx_a);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: vertex render reading img_a waits on c0 in TA and FRAG",
        r_vtx_a->sync.dep_ta[HK_SYNC_CDM].cut == c0 &&
           r_vtx_a->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Untracked vertex image reader fails closed on c0. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_vtx_unsafe = add(cmd, false);
      hk_sync_vertex_images(cmd, r_vtx_unsafe);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: untracked vertex image reader waits on c0 in TA and FRAG",
        r_vtx_unsafe->sync.dep_ta[HK_SYNC_CDM].cut == c0 &&
           r_vtx_unsafe->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Subsequent full COMPUTE -> ALL_GRAPHICS barrier prunes deferred entry. */
      const VkMemoryBarrier2 full_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo full_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &full_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &full_dep, hk_sync_image_class(cmd));
      T("cdm-ro: full COMPUTE -> ALL_GRAPHICS barrier prunes deferred entry",
        cmd->sync.cdm_ro_img_barrier_count == 0 &&
           cmd->sync.cdm_ro_img_barrier_max_cdm == NULL);
   }

   /* 2. READ_ONLY_OPTIMAL + execution-only (srcAccessMask == 0) + stream merge. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c0 = add(cmd, true);
      struct hk_cs *c1 = add(cmd, true);

      const VkImageMemoryBarrier2 ib_ro = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = 0,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_ro = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_ro,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep_ro, hk_sync_image_class(cmd));
      T("cdm-ro: GENERAL -> READ_ONLY_OPTIMAL (srcAccess=0) defers c1",
        cmd->sync.cdm_ro_img_barrier_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_max_cdm == c1);

      /* Merging c1 into c0 rewrites the deferred cut pointer cleanly. */
      hk_sync_merge(cmd, c0, c1);
      list_del(&c1->node);
      T("cdm-ro: hk_sync_merge rewrites deferred cdm_cut from c1 to c0",
        cmd->sync.cdm_ro_img_barrier_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_max_cdm == c0);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r = add(cmd, false);
      hk_sync_frag_images(cmd, r, bloom_a);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: sampling render after merge waits on c0",
        r->sync.dep[HK_SYNC_CDM].cut == c0);
   }

   /* 3. Pure WAR negative tests: SHADER_READ_ONLY_OPTIMAL -> GENERAL and
    *    GENERAL -> SHADER_READ_ONLY_OPTIMAL with read-only srcAccessMask. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c0 = add(cmd, true);
      (void)c0;

      const VkImageMemoryBarrier2 war_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &war_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &war_dep, hk_sync_image_class(cmd));
      T("cdm-ro: pure WAR (RO -> GENERAL) adds no deferred CDM barrier",
        cmd->sync.cdm_ro_img_barrier_count == 0);

      const VkImageMemoryBarrier2 ro_read_only_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo ro_read_only_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ro_read_only_ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &ro_read_only_dep,
                                    hk_sync_image_class(cmd));
      T("cdm-ro: read-only srcAccessMask GENERAL -> RO adds no deferred barrier",
        cmd->sync.cdm_ro_img_barrier_count == 0);

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r = add(cmd, false);
      hk_sync_frag_images(cmd, r, bloom_a);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: pure WAR does not stall subsequent VDM render",
        r->sync.dep[HK_SYNC_CDM].cut == NULL &&
           r->sync.dep[HK_SYNC_CDM].prior == 0);
   }

   /* 4. Cross-CB fallback: CB1 writes img_a in compute; CB2 transitions
    *    GENERAL -> SHADER_READ_ONLY_OPTIMAL (omitting graphics) before any
    *    intra-CB compute and samples in VDM. Also verify CB1 folding across
    *    CB boundaries via hk_sync_fold_cdm_ro_img_barriers(). */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb1 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cmd_buffer *cb2 = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cb1->vk.base.device)->load_hazard_frag = false;
      ((struct hk_device *)cb2->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c_prev = add(cb1, true);
      (void)c_prev;

      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cb2, &dep, hk_sync_image_class(cb2));

      hk_sync_begin_rendering(cb2, false);
      struct hk_cs *r_samp = add(cb2, false);
      hk_sync_end_rendering(cb2, false);

      T("cdm-ro: cross-CB fallback propagates HK_SYNC_COMPUTE prior to VDM",
        (r_samp->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_COMPUTE) != 0);

      struct hk_cmd_buffer *cbs[2] = {cb1, cb2};
      T("cdm-ro: cross-CB submit resolves",
        hk_sync_resolve_submit(q, cbs, 2, false, false, 0, NULL));
      T("cdm-ro: cross-CB sampling VDM waits on CB1 compute stream",
        r_samp->sync.resolved.barrier[HK_SYNC_CDM] == 1);

      /* CB1 deferred fold at CB end propagates to CB3 in same submission. */
      struct hk_queue *q2 = new_queue(true);
      struct hk_cmd_buffer *cb3 = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cmd_buffer *cb4 = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cb3->vk.base.device)->load_hazard_frag = false;
      ((struct hk_device *)cb4->vk.base.device)->load_hazard_frag = false;

      add(cb3, true);
      hk_sync_pipeline_barrier_info(cb3, &dep, hk_sync_image_class(cb3));
      T("cdm-ro: CB3 defers intra-CB barrier before CB end",
        cb3->sync.cdm_ro_img_barrier_count == 1);
      hk_sync_fold_cdm_ro_img_barriers(cb3);
      T("cdm-ro: hk_sync_fold_cdm_ro_img_barriers clears deferred table",
        cb3->sync.cdm_ro_img_barrier_count == 0);

      hk_sync_begin_rendering(cb4, false);
      struct hk_cs *r_cb4 = add(cb4, false);
      hk_sync_end_rendering(cb4, false);

      struct hk_cmd_buffer *cbs2[2] = {cb3, cb4};
      T("cdm-ro: folded CB3 -> CB4 submit resolves",
        hk_sync_resolve_submit(q2, cbs2, 2, false, false, 0, NULL));
      T("cdm-ro: CB4 render waits on CB3 folded compute cut",
        r_cb4->sync.resolved.barrier[HK_SYNC_CDM] == 1);
   }

   /* 5. Deferred table overflow (> HK_SYNC_CDM_RO_IMG_BARRIERS distinct blooms)
    *    folds conservatively without losing earlier entries. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c0 = add(cmd, true);
      uint64_t used_blooms = 0;
      uint64_t next_va = 0xa0000000ull;
      for (unsigned i = 0; i <= HK_SYNC_CDM_RO_IMG_BARRIERS; ++i) {
         while (hk_sync_image_bloom(next_va) & used_blooms)
            next_va += 0x10000ull;
         used_blooms |= hk_sync_image_bloom(next_va);
         struct hk_image img_i = {
            .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
                   .tiling = VK_IMAGE_TILING_OPTIMAL},
            .plane_count = 1,
            .planes = {{.addr = next_va}},
         };
         const VkImageMemoryBarrier2 ib_i = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img_i),
         };
         const VkDependencyInfo dep_i = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_i,
         };
         hk_sync_pipeline_barrier_info(cmd, &dep_i, hk_sync_image_class(cmd));
         next_va += 0x10000ull;
      }

      T("cdm-ro: table overflow folds into req and clears deferred table",
        cmd->sync.cdm_ro_img_barrier_count == 0 &&
           cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].cut ==
              c0 &&
           cmd->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM].cut ==
              c0);
   }

   /* 6. Depth-only render (!fs && !in_meta) does NOT stall on deferred
    *    cdm_ro_img_barriers, while in_meta with !fs still fails closed, and a
    *    depth-only draw whose vertex shader samples img_a still waits via
    *    vertex image sync. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c0 = add(cmd, true);
      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));

      /* Depth-only draw (fs == NULL, !in_meta, plain VS): zero CDM stall even
       * when set_a or descriptor buffers are bound. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_depth = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_depth);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: depth-only pass (!fs && !in_meta) does not stall on CDM",
        r_depth->sync.dep[HK_SYNC_CDM].cut == NULL &&
           r_depth->sync.dep_ta[HK_SYNC_CDM].cut == NULL);

      /* Depth-only draw with vertex shader sampling img_a: vertex sync still
       * materializes CDM wait in both TA and FRAG. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_depth_vs = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_depth_vs);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: depth-only pass with VS sampling img_a waits via vertex sync",
        r_depth_vs->sync.dep_ta[HK_SYNC_CDM].cut == c0 &&
           r_depth_vs->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Meta draw with !fs still fails closed on c0. */
      cmd->in_meta = true;
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_meta = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      hk_note_pre_raster_images(cmd, r_meta);
      hk_sync_end_rendering(cmd, false);
      cmd->in_meta = false;
      T("cdm-ro: meta pass (!fs && in_meta) still fails closed on c0",
        r_meta->sync.dep[HK_SYNC_CDM].cut == c0);
   }

   /* 7. FRAGMENT_SHADER-only barrier prunes the frag pending bit while keeping
    *    vertex pending until covered; transitions out of READ_ONLY prune exact
    *    non-aliased single-bit entries while preserving partial subresource
    *    transitions and bloom-colliding images. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_cs *c0 = add(cmd, true);
      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));
      T("cdm-ro: initial deferred entry has both frag and vtx pending",
        cmd->sync.cdm_ro_img_barrier_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_frag_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_vtx_count == 1);

      /* FRAGMENT_SHADER-only barrier clears frag pending bit, leaving vtx. */
      const VkMemoryBarrier2 frag_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo frag_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &frag_mb,
      };
      hk_sync_pipeline_barrier_info(cmd, &frag_dep, hk_sync_image_class(cmd));
      T("cdm-ro: FRAGMENT_SHADER-only barrier prunes frag pending bit",
        cmd->sync.cdm_ro_img_barrier_count == 1 &&
           cmd->sync.cdm_ro_img_barrier_frag_count == 0 &&
           cmd->sync.cdm_ro_img_barrier_frag_bloom == 0 &&
           cmd->sync.cdm_ro_img_barrier_vtx_count == 1);

      /* hk_note_gfx_read_images() still records read_img_bloom for exact-VA
       * attachment WAR tracking on load_hazard_frag == false, while
       * short-circuiting the deferred cdm-ro barrier check when frag pending
       * count is 0. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_frag_cov = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_frag_cov);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: frag-pruned entry skips deferred barrier check in hk_note_gfx_read_images",
        r_frag_cov->sync.read_img_bloom == bloom_a &&
           r_frag_cov->sync.read_img_def_gen == 0 &&
           r_frag_cov->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Vertex-stage sampling of img_a still materializes c0 on TA. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r_vtx_still = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_img;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation++;
      hk_note_pre_raster_images(cmd, r_vtx_still);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: vtx pending bit still materializes TA CDM wait on c0",
        r_vtx_still->sync.dep_ta[HK_SYNC_CDM].cut == c0);

      /* Transitioning img_a out of READ_ONLY prunes the entry completely. */
      const VkImageMemoryBarrier2 exit_ro = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo exit_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &exit_ro,
      };
      hk_sync_pipeline_barrier_info(cmd, &exit_dep, hk_sync_image_class(cmd));
      T("cdm-ro: transition out of READ_ONLY prunes matching deferred entry",
        cmd->sync.cdm_ro_img_barrier_count == 0 &&
           cmd->sync.cdm_ro_img_barrier_vtx_count == 0);

      /* Partial subresource transition on a multi-mip image must NOT prune. */
      struct hk_image img_mip = img_a;
      img_mip.vk.mip_levels = 4;
      img_mip.vk.array_layers = 1;
      struct hk_cs *c1 = add(cmd, true);
      (void)c1;
      VkImageMemoryBarrier2 ib_mip = ib;
      ib_mip.image = hk_image_to_handle(&img_mip);
      const VkDependencyInfo dep_mip = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_mip,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep_mip, hk_sync_image_class(cmd));
      T("cdm-ro: multi-mip image defers normally",
        cmd->sync.cdm_ro_img_barrier_count == 1);

      VkImageMemoryBarrier2 partial_exit = exit_ro;
      partial_exit.image = hk_image_to_handle(&img_mip);
      partial_exit.subresourceRange = (VkImageSubresourceRange){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };
      const VkDependencyInfo partial_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &partial_exit,
      };
      hk_sync_pipeline_barrier_info(cmd, &partial_dep,
                                    hk_sync_image_class(cmd));
      T("cdm-ro: partial mip exit transition does not falsely prune entry",
        cmd->sync.cdm_ro_img_barrier_count == 1);

      /* Different image colliding on same bloom bit must NOT falsely prune. */
      uint64_t va_coll = va_a + 0x10000ull;
      while (hk_sync_image_bloom(va_coll) != bloom_a)
         va_coll += 0x10000ull;
      struct hk_image img_coll = img_a;
      img_coll.planes[0].addr = va_coll;
      VkImageMemoryBarrier2 coll_exit = exit_ro;
      coll_exit.image = hk_image_to_handle(&img_coll);
      const VkDependencyInfo coll_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &coll_exit,
      };
      hk_sync_pipeline_barrier_info(cmd, &coll_dep, hk_sync_image_class(cmd));
      T("cdm-ro: bloom-colliding distinct image transition does not prune",
        cmd->sync.cdm_ro_img_barrier_count == 1);

      /* Full subresource exit on img_mip prunes it cleanly. */
      VkImageMemoryBarrier2 full_exit = partial_exit;
      full_exit.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
      full_exit.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
      const VkDependencyInfo full_exit_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &full_exit,
      };
      hk_sync_pipeline_barrier_info(cmd, &full_exit_dep,
                                    hk_sync_image_class(cmd));
      T("cdm-ro: full subresource exit transition prunes multi-mip entry",
        cmd->sync.cdm_ro_img_barrier_count == 0);
   }

   /* 8. O(1) short-circuit when stream already covers cdm_ro_img_barrier_max_cdm
    *    and descriptor-generation memoization across repeated draws. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = false;

      struct hk_api_shader *fs_plain = test_api_shader(MESA_SHADER_FRAGMENT);
      struct hk_cs *c0 = add(cmd, true);
      const VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));

      /* Repeated draws with unchanged desc->non_dynbuf_generation hit memo,
       * then rebinding set_a (bumping non_dynbuf_generation) materializes c0,
       * and subsequent draws short-circuit because dep[CDM].cut >= c0. */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_plain;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation = 10;

      /* Draw 1: non-reading FS must NOT poison read_img_desc_gen. */
      hk_note_pre_raster_images(cmd, r);
      T("cdm-ro: non-reading FS leaves read_img_desc_gen unset and no wait",
        r->sync.read_img_bloom == 0 && r->sync.read_img_desc_gen == 0 &&
           r->sync.dep[HK_SYNC_CDM].cut == NULL);

      /* Draw 2: bind unrelated set_b with reading FS -> populates memo. */
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      cmd->state.gfx.descriptors.sets[0] = &set_b;
      cmd->state.gfx.descriptors.non_dynbuf_generation = 11;
      hk_note_pre_raster_images(cmd, r);
      T("cdm-ro: reading FS with set_b records memoized gens without CDM wait",
        r->sync.read_img_bloom == bloom_b &&
           r->sync.read_img_desc_gen == 12 &&
           r->sync.read_img_def_gen == cmd->sync.def_img_barrier_gen + 1 &&
           r->sync.dep[HK_SYNC_CDM].cut == NULL);

      /* Draw 3: unchanged non_dynbuf_generation (e.g. push constants / dynbuf
       * offset update) skips descriptor scan in O(1). */
      cmd->state.gfx.descriptors.generation++;
      hk_note_pre_raster_images(cmd, r);
      T("cdm-ro: unchanged non_dynbuf_generation keeps exact memo state",
        r->sync.read_img_bloom == bloom_b &&
           r->sync.dep[HK_SYNC_CDM].cut == NULL);

      /* Draw 4: rebind set_a (advances non_dynbuf_generation) -> scans and
       * materializes c0 onto r. */
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.non_dynbuf_generation = 12;
      hk_note_pre_raster_images(cmd, r);
      T("cdm-ro: rebinding set_a invalidates memo and materializes c0",
        (r->sync.read_img_bloom & bloom_a) == bloom_a &&
           r->sync.read_img_desc_gen == 13 &&
           r->sync.dep[HK_SYNC_CDM].cut == c0);

      /* Draw 5: r already covers cdm_ro_img_barrier_frag_max_cdm -> O(1)
       * short-circuit skips the deferred barrier check while continuing to
       * track read_img_bloom for attachment WAR safety. */
      cmd->state.gfx.descriptors.sets[0] = &set_b;
      cmd->state.gfx.descriptors.non_dynbuf_generation = 13;
      hk_note_pre_raster_images(cmd, r);
      T("cdm-ro: stream already covering max_cdm skips deferred barrier check in O(1)",
        r->sync.read_img_def_gen == cmd->sync.def_img_barrier_gen + 1 &&
           r->sync.dep[HK_SYNC_CDM].cut == c0);
      hk_sync_end_rendering(cmd, false);

      /* Also verify Draw 1 (non-reading FS) -> Draw 2 (reading FS) with
       * UNCHANGED non_dynbuf_generation still scans and materializes c0! */
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *r2 = add(cmd, false);
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_plain;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_plain;
      cmd->state.gfx.descriptors.sets[0] = &set_a;
      cmd->state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.gfx.descriptors.non_dynbuf_generation = 20;
      hk_note_pre_raster_images(cmd, r2);
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_img;
      hk_note_pre_raster_images(cmd, r2);
      hk_sync_end_rendering(cmd, false);
      T("cdm-ro: switching non-reading FS to reading FS at same desc gen materializes c0",
        r2->sync.dep[HK_SYNC_CDM].cut == c0);
   }
}


static void
test_robust_index_pre_gfx_sync(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16S, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      for (unsigned separate = 0; separate < 2; separate++) {
         /* 1. Color pass with fragment-only + image-only barriers: pure
          *    robust-index pre_gfx skips fragment/image waits while the render
          *    stream keeps them and waits on pre_gfx. */
         struct hk_cmd_buffer *a = timestamp_cmd(chips[i], true);
         struct hk_cmd_buffer *b = separate ? timestamp_cmd(chips[i], true) : a;
         add(a, false);
         hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);

         hk_sync_begin_rendering(b, false);
         b->state.gfx.render.color_att_count = 6;
         b->state.gfx.render.depth_att.iview =
            (struct hk_image_view *)(uintptr_t)1;
         struct hk_cs *render = add_slot(b, &b->current_cs.gfx, false);
         b->state.robust_index_recording = true;
         struct hk_cs *pre = add_slot(b, &b->current_cs.pre_gfx, true);
         b->state.robust_index_recording = false;
         T("pure robust-index pre_gfx sets robust_index_pre_gfx on color pass",
           pre->sync.robust_index_pre_gfx && !pre->sync.depth_only_pre_gfx);
         if (!separate) {
            T("local frag/img wait stays off pure robust-index pre_gfx",
              pre->sync.dep[HK_SYNC_VDM].cut == NULL);
         }
         hk_sync_end_rendering(b, false);

         struct hk_queue *queue = new_queue(true);
         struct hk_cmd_buffer *pair[] = {a, b};
         T("robust-index pre_gfx color pass submit resolves",
           hk_sync_resolve_submit(queue, pair, separate ? 2 : 1,
                                  false, false, 0, NULL));
         T("fragment/image-only dependency does not stall robust-index pre_gfx",
           waits_on_nothing(pre, HK_SYNC_VDM));
         T("render keeps fragment wait and waits on robust-index pre_gfx",
           render->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

         /* 2. Draw-indirect / vertex-input (HK_SYNC_GFX) barrier MUST still
          *    order pure robust-index pre_gfx. */
         struct hk_cmd_buffer *c1 = timestamp_cmd(chips[i], true);
         struct hk_cmd_buffer *c2 = separate ? timestamp_cmd(chips[i], true) : c1;
         struct hk_cs *comp = add(c1, true);
         hk_sync_barrier(c1, HK_SYNC_COMPUTE, HK_SYNC_GFX);

         hk_sync_begin_rendering(c2, false);
         c2->state.gfx.render.color_att_count = 4;
         struct hk_cs *r2 = add_slot(c2, &c2->current_cs.gfx, false);
         c2->state.robust_index_recording = true;
         struct hk_cs *pre2 = add_slot(c2, &c2->current_cs.pre_gfx, true);
         c2->state.robust_index_recording = false;
         if (!separate) {
            T("compute->GFX barrier orders local robust-index pre_gfx",
              pre2->sync.dep[HK_SYNC_CDM].cut == comp);
         }
         hk_sync_end_rendering(c2, false);
         struct hk_queue *q2 = new_queue(true);
         struct hk_cmd_buffer *pair2[] = {c1, c2};
         T("compute->GFX robust-index submit resolves",
           hk_sync_resolve_submit(q2, pair2, separate ? 2 : 1,
                                  false, false, 0, NULL));
         T("compute->GFX dependency orders robust-index pre_gfx",
           pre2->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
           r2->sync.resolved.barrier_ta[HK_SYNC_CDM] == 2);

         /* 3. Promoting robust-index pre_gfx restores fragment/image wait when
          *    non-robust-index work later joins the same pre_gfx stream. */
         struct hk_cmd_buffer *p1 = timestamp_cmd(chips[i], true);
         struct hk_cmd_buffer *p2 = separate ? timestamp_cmd(chips[i], true) : p1;
         struct hk_cs *prod_p = add(p1, false);
         hk_sync_barrier(p1, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

         hk_sync_begin_rendering(p2, false);
         p2->state.gfx.render.color_att_count = 2;
         add_slot(p2, &p2->current_cs.gfx, false);
         p2->state.robust_index_recording = true;
         struct hk_cs *pre_p = add_slot(p2, &p2->current_cs.pre_gfx, true);
         p2->state.robust_index_recording = false;
         hk_sync_promote_robust_index_pre_gfx(p2, pre_p);
         T("promotion clears robust_index_pre_gfx",
           !pre_p->sync.robust_index_pre_gfx);
         if (!separate) {
            T("promotion restores local fragment wait on pre_gfx",
              pre_p->sync.dep[HK_SYNC_VDM].cut == prod_p);
         }
         hk_sync_end_rendering(p2, false);
         struct hk_queue *qp = new_queue(true);
         struct hk_cmd_buffer *pair_p[] = {p1, p2};
         T("promoted pre_gfx submit resolves",
           hk_sync_resolve_submit(qp, pair_p, separate ? 2 : 1,
                                  false, false, 0, NULL));
         T("promoted pre_gfx waits on prior fragment producer",
           pre_p->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      }
   }
}

static void
test_m5_fs2cs_compute_coalesce_for_chip(enum agx_chip chip)
{
   /* 1. COMPUTE -> barrier(COMPUTE -> GFX) -> empty primary render pass:
    *    hk_sync_stream_created() and hk_sync_first_render_stream() defer
    *    closing the plain compute stream so FS2CS can coalesce into it. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      struct hk_cs *cs = add(cmd, true);
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;

      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *vdm = test_alloc(sizeof(*vdm));
      vdm->type = HK_CS_VDM;
      vdm->g17p_pass_begins = true;
      list_addtail(&vdm->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm;
      hk_sync_stream_created(cmd, vdm, &cmd->current_cs.gfx, false);

      T("FS2CS compute->FS2CS: hk_sync_stream_created defers closing compute cs",
        cmd->current_cs.cs == cs && vdm->sync.dep[HK_SYNC_CDM].cut == cs);

      hk_sync_first_render_stream(cmd, vdm);
      T("FS2CS compute->FS2CS: hk_sync_first_render_stream keeps compute cs open",
        cmd->current_cs.cs == cs);

      T("FS2CS compute->FS2CS: hk_sync_can_reuse_fs2cs_cs admits compute cs",
        hk_sync_can_reuse_fs2cs_cs(cmd, vdm, cs));

      hk_sync_replace_render_into_cs(cmd, vdm, cs, HK_SYNC_GFX);
      T("FS2CS compute->FS2CS: replace_render_into_cs unions GFX into compute cs",
        (cs->sync.kind & (HK_SYNC_GFX | HK_SYNC_COMPUTE)) ==
           (HK_SYNC_GFX | HK_SYNC_COMPUTE));
   }

   /* 1b. hk_sync_can_reuse_fs2cs_cs_ex() accurately reports attachment overlap
    *     against earlier FS2CS passes in open_cs (disjoint -> false,
    *     overlapping even with loadOp=CLEAR -> true). */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      const int img_a = 1, img_b = 2;
      const VkRect2D area = {.extent = {256, 256}};

      /* First FS2CS pass writes img_a into cs. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_a, 0, 0, 1, 256, 256, area,
                                       false, false, true, true, false,
                                       0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *vdm0 = test_alloc(sizeof(*vdm0));
      vdm0->type = HK_CS_VDM;
      list_addtail(&vdm0->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm0;
      hk_sync_stream_created(cmd, vdm0, &cmd->current_cs.gfx, false);
      const struct list_head *before = cmd->control_streams.prev;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = add(cmd, true);
      cmd->sync.kind_override = 0;
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;
      hk_sync_pass_fill(cmd, &img_a, 0, 0, 1);
      hk_sync_replace_render(cmd, vdm0, before);
      list_del(&vdm0->node);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);

      /* Second FS2CS pass writes disjoint img_b -> overlaps_cs == false. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_b, 0, 0, 1, 256, 256, area,
                                       false, false, true, true, false,
                                       0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *vdm1 = test_alloc(sizeof(*vdm1));
      vdm1->type = HK_CS_VDM;
      list_addtail(&vdm1->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm1;
      hk_sync_stream_created(cmd, vdm1, &cmd->current_cs.gfx, false);
      bool overlaps_disjoint = true;
      T("FS2CS->FS2CS disjoint attachment reports overlaps_cs=false",
        hk_sync_can_reuse_fs2cs_cs_ex(cmd, vdm1, cs, &overlaps_disjoint) &&
           !overlaps_disjoint);
      hk_sync_pass_fill(cmd, &img_b, 0, 0, 1);
      hk_sync_replace_render_into_cs(cmd, vdm1, cs, HK_SYNC_GFX);
      list_del(&vdm1->node);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);

      /* Third FS2CS pass overwrites img_a (loadOp=CLEAR) -> overlaps_cs == true. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_a, 0, 0, 1, 256, 256, area,
                                       false, false, true, true, false,
                                       0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *vdm2 = test_alloc(sizeof(*vdm2));
      vdm2->type = HK_CS_VDM;
      list_addtail(&vdm2->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm2;
      hk_sync_stream_created(cmd, vdm2, &cmd->current_cs.gfx, false);
      bool overlaps_same = false;
      T("FS2CS->FS2CS overlapping attachment reports overlaps_cs=true",
        hk_sync_can_reuse_fs2cs_cs_ex(cmd, vdm2, cs, &overlaps_same) &&
           overlaps_same);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);
   }

   /* 1c. Leading TOP_OF_PIPE start timestamp on an FS2CS render transfers
    *     onto the replacement CDM stream (clearing from->timestamp.start so
    *     hk_sync_forget_stream() does not re-pend it), and a following FS2CS
    *     pass without its own start timestamp coalesces into that stream. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      const int img_a = 1, img_b = 2;
      const VkRect2D area = {.extent = {256, 256}};

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_a, 0, 0, 1, 256, 256, area,
                                       false, false, true, true, false,
                                       0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *vdm0 = test_alloc(sizeof(*vdm0));
      vdm0->type = HK_CS_VDM;
      vdm0->timestamp.start =
         (struct agx_timestamp_req){.handle = 1, .offset_B = 32};
      vdm0->unordered_start_ts = !agx_chip_start_stamps_ordered(chip);
      list_addtail(&vdm0->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm0;
      hk_sync_stream_created(cmd, vdm0, &cmd->current_cs.gfx, false);

      const struct list_head *before = cmd->control_streams.prev;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = add(cmd, true);
      cmd->sync.kind_override = 0;
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;
      hk_sync_pass_fill(cmd, &img_a, 0, 0, 1);
      hk_sync_replace_render(cmd, vdm0, before);
      hk_sync_forget_stream(cmd, vdm0);
      list_del(&vdm0->node);
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);

      T("FS2CS replace transfers start timestamp and clears pending",
        cs->timestamp.start.handle == 1 && cs->timestamp.start.offset_B == 32 &&
           cs->unordered_start_ts == !agx_chip_start_stamps_ordered(chip) &&
           !cmd->sync.pending_start_ts.handle &&
           hk_fs2cs_cs_coalesceable(cs));

      /* Following pass without a start stamp coalesces into cs. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va_layout(cmd, &img_b, 0, 0, 1, 256, 256, area,
                                       false, false, true, true, false,
                                       0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *vdm1 = test_alloc(sizeof(*vdm1));
      vdm1->type = HK_CS_VDM;
      list_addtail(&vdm1->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm1;
      hk_sync_stream_created(cmd, vdm1, &cmd->current_cs.gfx, false);
      T("FS2CS following pass coalesces into start-timestamped CDM stream",
        hk_sync_can_reuse_fs2cs_cs(cmd, vdm1, cs));

      /* A second start timestamp on the incoming pass must still refuse. */
      vdm1->timestamp.start =
         (struct agx_timestamp_req){.handle = 1, .offset_B = 40};
      T("FS2CS incoming pass with own start timestamp refuses coalesce",
        !hk_sync_can_reuse_fs2cs_cs(cmd, vdm1, cs));
      vdm1->timestamp.start = (struct agx_timestamp_req){0};
      cmd->current_cs.gfx = NULL;
      hk_sync_end_rendering(cmd, false);
   }

   /* 2. FS2CS -> barrier(GFX -> COMPUTE) -> plain COMPUTE:
    *    hk_sync_check_cs() keeps the FS2CS stream open and unions COMPUTE. */
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = add(cmd, true);
      cmd->sync.kind_override = 0;
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;

      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      hk_sync_check_cs(cmd);
      T("FS2CS->compute: hk_sync_check_cs keeps FS2CS stream open",
        cmd->current_cs.cs == cs &&
        (cs->sync.kind & (HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM)) ==
           (HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM));
   }

   /* 3. FS2CS -> non-compute CDM work (XFER, ALL/query-copy, QRESET, AS build):
    *    hk_sync_check_cs() must still split the FS2CS stream. */
   const uint16_t split_kinds[] = {
      HK_SYNC_XFER,
      HK_SYNC_ALL,
      HK_SYNC_QRESET,
      HK_SYNC_STAMP,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(split_kinds); ++i) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = add(cmd, true);
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;

      cmd->sync.kind_override = split_kinds[i];
      hk_sync_check_cs(cmd);
      cmd->sync.kind_override = 0;
      T("FS2CS->non-compute kind closes FS2CS stream",
        cmd->current_cs.cs == NULL);
   }
   {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = add(cmd, true);
      cmd->sync.kind_override = 0;
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;

      cmd->state.as_build_recording = true;
      hk_sync_check_cs(cmd);
      cmd->state.as_build_recording = false;
      T("FS2CS->AS build recording closes FS2CS stream",
        cmd->current_cs.cs == NULL);
   }

   /* 4. Unsafe open compute streams (as_build, m5_native_rq,
    *    cdm_barrier_split, query_access, timestamp) must NOT defer closing
    *    ahead of a render. */
   for (unsigned mode = 0; mode < 5; ++mode) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      struct hk_cs *cs = add(cmd, true);
      cmd->current_cs.cs = cs;
      cs->stats.cmds = 1;
      if (mode == 0)
         cs->as_build = true;
      else if (mode == 1)
         cs->m5_native_rq = true;
      else if (mode == 2)
         cs->cdm_barrier_split = true;
      else if (mode == 3)
         cs->query_access = true;
      else
         cs->timestamp.end.handle = 1;

      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *vdm = test_alloc(sizeof(*vdm));
      vdm->type = HK_CS_VDM;
      vdm->g17p_pass_begins = true;
      list_addtail(&vdm->node, &cmd->control_streams);
      cmd->current_cs.gfx = vdm;
      hk_sync_stream_created(cmd, vdm, &cmd->current_cs.gfx, false);

      T("FS2CS unsafe compute stream closes immediately before render",
        cmd->current_cs.cs == NULL);
   }
}

static void
test_m5_fs2cs_compute_coalesce(void)
{
   test_m5_fs2cs_compute_coalesce_for_chip(AGX_CHIP_G13G);
   test_m5_fs2cs_compute_coalesce_for_chip(AGX_CHIP_G14G);
   test_m5_fs2cs_compute_coalesce_for_chip(AGX_CHIP_G17P);
   test_m5_fs2cs_compute_coalesce_for_chip(AGX_CHIP_G17S);
   test_m5_fs2cs_compute_coalesce_for_chip(AGX_CHIP_G18G);
}

static void
test_alias_bit_exact_va_bloom(void)
{
   /* 1. Non-overlapping ALIAS_BIT placed images in the same VkDeviceMemory get
    *    exact bloom and enable in-CB + cross-submit narrowing. */
   {
      struct hk_device *dev = test_alloc(sizeof(*dev));
      dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
      dev->dev.chip = AGX_CHIP_G17P;
      dev->load_hazard_frag = true;
      simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);

      struct agx_va va = {.addr = 0x40000000ULL, .size_B = 0x1000000ULL};
      struct agx_bo bo = {.size = 0x1000000ULL, .va = &va};
      struct hk_device_memory mem = {0};
      mem.bo = &bo;
      mem.vk.size = bo.size;
      list_inithead(&mem.image_va_binds);

      struct hk_image img_a = {0}, img_b = {0};
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.base.device = &dev->vk;
      img_a.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_a.plane_count = 1;
      img_a.planes[0].mem = &mem;
      img_a.planes[0].bo_offset_B = 0x0;
      img_a.planes[0].layout.size_B = 0x40000;
      img_a.planes[0].addr = va.addr + img_a.planes[0].bo_offset_B;

      img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_b.vk.base.device = &dev->vk;
      img_b.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_b.plane_count = 1;
      img_b.planes[0].mem = &mem;
      img_b.planes[0].bo_offset_B = 0x100000;
      img_b.planes[0].layout.size_B = 0x40000;
      img_b.planes[0].addr = va.addr + img_b.planes[0].bo_offset_B;
      while (hk_sync_image_bloom(img_a.planes[0].addr) ==
             hk_sync_image_bloom(img_b.planes[0].addr)) {
         img_b.planes[0].bo_offset_B += 0x40000;
         img_b.planes[0].addr = va.addr + img_b.planes[0].bo_offset_B;
      }

      /* Before bind tracking, ALIAS_BIT fails closed to UINT64_MAX. */
      T("untracked ALIAS_BIT image returns UINT64_MAX bloom",
        hk_image_att_bloom(&img_a.vk) == UINT64_MAX);

      hk_sync_note_image_bind(dev, &img_a, &mem);
      hk_sync_note_image_bind(dev, &img_b, &mem);
      const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
      const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
      T("non-overlapping ALIAS_BIT images get exact blooms",
        img_a.va_bind_tracked && !img_a.has_va_alias &&
        img_b.va_bind_tracked && !img_b.has_va_alias &&
        dev->image_va_alias_gen == 0 &&
        hk_image_att_bloom(&img_a.vk) == bloom_a &&
        hk_image_att_bloom(&img_b.vk) == bloom_b &&
        bloom_a != bloom_b);

      /* In-CB narrowing: R1(A), R2(B), barrier(A -> CDM) waits on R1, not R2. */
      const VkImageMemoryBarrier2 bar_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_cdm,
      };
      struct hk_cmd_buffer *cb = new_cmd();
      cb->vk.base.device = &dev->vk;
      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(cb, &img_a.vk);
      struct hk_cs *r1 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(cb, &img_b.vk);
      struct hk_cs *r2 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_pipeline_barrier_info(cb, &dep_a_cdm, true);
      struct hk_cs *c1 = add(cb, true);
      T("non-overlapping ALIAS_BIT in-CB barrier narrows to matching render",
        cb->sync.used_alias_att_bloom && cb->sync.alias_att_bloom_gen == 0 &&
        c1->sync.dep[HK_SYNC_VDM].cut == r1 &&
        c1->sync.dep[HK_SYNC_VDM].cut != r2);

      /* Cross-submit: submit R1(A)+R2(B), then CB2 with barrier(A->CDM) skips R2. */
      struct hk_cmd_buffer *s1 = new_cmd();
      s1->vk.base.device = &dev->vk;
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(s1, &img_a.vk);
      add(s1, false);
      hk_sync_end_rendering(s1, false);
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(s1, &img_b.vk);
      add(s1, false);
      hk_sync_end_rendering(s1, false);

      struct hk_cmd_buffer *s2_ok = new_cmd();
      s2_ok->vk.base.device = &dev->vk;
      hk_sync_pipeline_barrier_info(s2_ok, &dep_a_cdm, true);
      struct hk_cs *c2_ok = add(s2_ok, true);

      struct hk_cmd_buffer *s2_late = new_cmd();
      s2_late->vk.base.device = &dev->vk;
      hk_sync_pipeline_barrier_info(s2_late, &dep_a_cdm, true);
      struct hk_cs *c2_late = add(s2_late, true);

      struct hk_queue *q1 = new_queue(true);
      T("non-overlapping ALIAS_BIT submit s1", submit(q1, s1));
      T("non-overlapping ALIAS_BIT submit s2_ok", submit(q1, s2_ok));
      T("non-overlapping ALIAS_BIT cross-submit barrier skips disjoint R2",
        c2_ok->sync.resolved.prior[HK_SYNC_VDM] == 1);

      /* 2. Overlapping ALIAS_BIT bind degrades both images to UINT64_MAX and
       *    bumps image_va_alias_gen, causing pre-recorded s2_late to degrade
       *    at submit time (waiting on R2 = ordinal 2 instead of skipping). */
      struct hk_image img_overlap = {0};
      img_overlap.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_overlap.vk.base.device = &dev->vk;
      img_overlap.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_overlap.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_overlap.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_overlap.plane_count = 1;
      img_overlap.planes[0].mem = &mem;
      img_overlap.planes[0].bo_offset_B = 0x10000; /* overlaps img_a [0, 0x40000) */
      img_overlap.planes[0].layout.size_B = 0x40000;
      img_overlap.planes[0].addr = va.addr + img_overlap.planes[0].bo_offset_B;
      hk_sync_note_image_bind(dev, &img_overlap, &mem);

      T("overlapping ALIAS_BIT bind degrades both images and bumps alias gen",
        img_a.has_va_alias == 1 && img_overlap.has_va_alias == 1 &&
        img_b.has_va_alias == 0 && dev->image_va_alias_gen == 1 &&
        hk_image_att_bloom(&img_a.vk) == UINT64_MAX &&
        hk_image_att_bloom(&img_overlap.vk) == UINT64_MAX &&
        hk_image_att_bloom(&img_b.vk) == bloom_b);

      T("late-alias submit s2_late resolves", submit(q1, s2_late));
      T("late-alias degrades pre-recorded CB barrier to wait on R2 (ord 2)",
        c2_late->sync.resolved.prior[HK_SYNC_VDM] == 2);

      /* Single-stream CB recorded before late alias also degrades its
       * vdm_att_ring entry to UINT64_MAX at submit time. */
      struct hk_cmd_buffer *s_single = new_cmd();
      s_single->vk.base.device = &dev->vk;
      hk_sync_begin_rendering(s_single, false);
      s_single->state.gfx.render.att_bloom =
         hk_image_att_bloom_cmd(s_single, &img_b.vk);
      add(s_single, false);
      hk_sync_end_rendering(s_single, false);
      T("single-stream CB captured gen=1 for img_b",
        s_single->sync.used_alias_att_bloom &&
        s_single->sync.alias_att_bloom_gen == 1);

      /* Destroy img_a -> bumps image_va_alias_gen to 2 so s_single is stale. */
      hk_sync_note_image_destroy(dev, &img_a);
      T("destroying tracked ALIAS_BIT image unlinks and bumps alias gen",
        !img_a.va_bind_tracked && img_a.va_bind_mem == NULL &&
        dev->image_va_alias_gen == 2);

      struct hk_queue *q2 = new_queue(true);
      T("stale single-stream CB resolves", submit(q2, s_single));
      T("stale single-stream CB records UINT64_MAX in vdm_att_ring",
        q2->sync.recent_vdm_att_count == 1 &&
        q2->sync.recent_vdm_att[0].att_bloom == UINT64_MAX);

      /* 3. Untracked / linear image bound to memory with live tracked img_b
       *    marks img_b aliased and bumps image_va_alias_gen. */
      struct hk_image img_lin = {0};
      img_lin.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_lin.vk.base.device = &dev->vk;
      img_lin.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_lin.vk.tiling = VK_IMAGE_TILING_LINEAR;
      img_lin.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_lin.plane_count = 1;
      img_lin.planes[0].mem = &mem;
      img_lin.planes[0].bo_offset_B = 0x800000;
      img_lin.planes[0].layout.size_B = 0x40000;
      img_lin.planes[0].addr = va.addr + 0x800000;
      hk_sync_note_image_bind(dev, &img_lin, &mem);
      T("linear image stays UINT64_MAX and aliases live tracked images on same mem",
        !img_lin.va_bind_tracked &&
        hk_image_att_bloom(&img_lin.vk) == UINT64_MAX &&
        img_b.has_va_alias == 1 &&
        hk_image_att_bloom(&img_b.vk) == UINT64_MAX &&
        dev->image_va_alias_gen == 3);

      /* 4. Freeing memory before destroying images unlinks cleanly (no UAF)
       *    and bumps image_va_alias_gen symmetrically with image destroy. */
      hk_sync_note_memory_free(dev, &mem);
      T("memory free before image destroy clears va_bind_mem safely and bumps gen",
        img_b.va_bind_mem == NULL && img_overlap.va_bind_mem == NULL &&
        dev->image_va_alias_gen == 4);
      hk_sync_note_image_destroy(dev, &img_b);
      hk_sync_note_image_destroy(dev, &img_overlap);
      T("post-free image destroy does not double-bump image_va_alias_gen",
        dev->image_va_alias_gen == 4);

      /* 5. External, imported, host-ptr, sparse, and multi-planar stay UINT64_MAX. */
      struct hk_device_memory ext_mem = {0};
      ext_mem.bo = &bo;
      ext_mem.vk.size = bo.size;
      ext_mem.alias_import = true;
      list_inithead(&ext_mem.image_va_binds);

      struct hk_image img_ext = {0};
      img_ext.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_ext.vk.base.device = &dev->vk;
      img_ext.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_ext.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_ext.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_ext.plane_count = 1;
      img_ext.planes[0].mem = &ext_mem;
      img_ext.planes[0].bo_offset_B = 0;
      img_ext.planes[0].layout.size_B = 0x40000;
      img_ext.planes[0].addr = va.addr;
      hk_sync_note_image_bind(dev, &img_ext, &ext_mem);
      T("imported external memory ALIAS_BIT stays UINT64_MAX",
        !img_ext.va_bind_tracked &&
        hk_image_att_bloom(&img_ext.vk) == UINT64_MAX);

      struct hk_image img_sparse = img_ext;
      img_sparse.vk.create_flags =
         VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      img_sparse.va_bind_tracked = true;
      img_sparse.has_va_alias = 0;
      T("sparse ALIAS_BIT stays UINT64_MAX",
        hk_image_att_bloom(&img_sparse.vk) == UINT64_MAX);

      struct hk_image img_ycbcr = img_ext;
      img_ycbcr.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      img_ycbcr.vk.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      img_ycbcr.plane_count = 2;
      img_ycbcr.planes[1] = img_ycbcr.planes[0];
      img_ycbcr.va_bind_tracked = true;
      img_ycbcr.has_va_alias = 0;
      T("multi-planar YCbCr ALIAS_BIT stays UINT64_MAX",
        hk_image_att_bloom(&img_ycbcr.vk) == UINT64_MAX);

      /* 6. Overlapping buffer + ALIAS_BIT image WAW regression (both bind
       *    orders): FillBuffer(buf) CDM XFER -> ImageMemoryBarrier2(img_a,
       *    TRANSFER_WRITE -> COLOR_ATTACHMENT_WRITE) -> R1(img_a) must keep
       *    the CDM->VDM barrier instead of dropping it. */
      for (unsigned order = 0; order < 2; ++order) {
         struct hk_device_memory mem_ov = {0};
         mem_ov.bo = &bo;
         mem_ov.vk.size = bo.size;
         list_inithead(&mem_ov.image_va_binds);
         list_inithead(&mem_ov.buffer_va_binds);

         struct hk_buffer buf = {0};
         buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf.vk.base.device = &dev->vk;
         buf.vk.size = 0x40000;
         buf.vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

         struct hk_image img_ov = {0};
         img_ov.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img_ov.vk.base.device = &dev->vk;
         img_ov.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         img_ov.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img_ov.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
         img_ov.plane_count = 1;
         img_ov.planes[0].mem = &mem_ov;
         img_ov.planes[0].bo_offset_B = 0x0;
         img_ov.planes[0].layout.size_B = 0x40000;
         img_ov.planes[0].addr = va.addr;

         struct hk_cmd_buffer *cb_pre = NULL;
         const uint64_t gen_start = dev->image_va_alias_gen;
         if (order == 0) {
            /* buf first, then img_ov */
            hk_sync_note_buffer_va_bind(dev, &buf, &mem_ov, 0x0);
            hk_sync_note_image_bind(dev, &img_ov, &mem_ov);
         } else {
            /* img_ov first, pre-record CB, then overlapping buf */
            hk_sync_note_image_bind(dev, &img_ov, &mem_ov);
            cb_pre = new_cmd();
            cb_pre->vk.base.device = &dev->vk;
            hk_sync_begin_rendering(cb_pre, false);
            cb_pre->state.gfx.render.att_bloom =
               hk_image_att_bloom_cmd(cb_pre, &img_ov.vk);
            add(cb_pre, false);
            hk_sync_end_rendering(cb_pre, false);
            T("pre-overlap CB captured exact bloom before late buffer bind",
              img_ov.has_va_alias == 0 && cb_pre->sync.used_alias_att_bloom &&
              cb_pre->sync.alias_att_bloom_gen == gen_start &&
              cb_pre->state.gfx.render.att_bloom ==
                 hk_sync_image_bloom(img_ov.planes[0].addr));
            hk_sync_note_buffer_va_bind(dev, &buf, &mem_ov, 0x0);
         }

         struct hk_cmd_buffer *cb_waw = new_cmd();
         cb_waw->vk.base.device = &dev->vk;
         T("overlapping buffer+ALIAS_BIT image marks has_va_alias and UINT64_MAX bloom",
           img_ov.has_va_alias == 1 &&
           dev->image_va_alias_gen == gen_start + 1 &&
           hk_image_att_bloom_cmd(cb_waw, &img_ov.vk) == UINT64_MAX);

         /* Record buffer fill (CDM HK_SYNC_XFER with xfer_img_bloom == 0),
          * image barrier (TRANSFER_WRITE -> COLOR_ATTACHMENT_WRITE), then R1. */
         cb_waw->sync.xfer_dst = (struct hk_sync_xfer_dst){
            .lo = va.addr,
            .hi = va.addr + 0x40000,
            .img_bloom = 0,
            .valid = true,
            .img_bloom_known = true,
         };
         cb_waw->sync.xfer_depth = 1;
         struct hk_cs *x0 = add(cb_waw, true);
         hk_sync_xfer_end(cb_waw);

         const VkImageMemoryBarrier2 ib_waw = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&img_ov),
         };
         const VkDependencyInfo dep_waw = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_waw,
         };
         hk_sync_pipeline_barrier_info(cb_waw, &dep_waw, true);

         hk_sync_begin_rendering(cb_waw, false);
         cb_waw->state.gfx.render.att_bloom =
            hk_image_att_bloom_cmd(cb_waw, &img_ov.vk);
         struct hk_cs *r1 = add(cb_waw, false);
         hk_sync_end_rendering(cb_waw, false);

         T("overlapping buffer->ALIAS_BIT image preserves in-CB CDM->VDM barrier",
           x0->sync.xfer_img_bloom == 0 &&
           r1->sync.dep[HK_SYNC_CDM].cut == x0);

         struct hk_queue *q_waw = new_queue(true);
         T("overlapping buffer->ALIAS_BIT WAW submit resolves",
           submit(q_waw, cb_waw));
         T("overlapping buffer->ALIAS_BIT WAW resolved CDM barrier waits on X0",
           r1->sync.resolved.barrier[HK_SYNC_CDM] == 1);

         if (cb_pre) {
            struct hk_queue *q_pre = new_queue(true);
            T("pre-overlap CB resolves after late buffer bind",
              submit(q_pre, cb_pre));
            T("pre-overlap CB degrades vdm_att_ring to UINT64_MAX after late buffer bind",
              q_pre->sync.recent_vdm_att_count == 1 &&
              q_pre->sync.recent_vdm_att[0].att_bloom == UINT64_MAX);
         }

         hk_sync_note_buffer_destroy(dev, &buf);
         T("destroying overlapping buffer keeps img has_va_alias monotonic",
           !buf.va_bind_tracked && buf.va_bind_mem == NULL &&
           img_ov.has_va_alias == 1);
         hk_sync_note_image_destroy(dev, &img_ov);
      }

      /* 7. Non-overlapping Tier-2 buffer [0, 0x40000) + ALIAS_BIT image
       *    [0x40000, 0x80000) on shared mem retains exact single-bit bloom
       *    in both bind orders. */
      for (unsigned order = 0; order < 2; ++order) {
         struct hk_device_memory mem_t2 = {0};
         mem_t2.bo = &bo;
         mem_t2.vk.size = bo.size;
         list_inithead(&mem_t2.image_va_binds);
         list_inithead(&mem_t2.buffer_va_binds);

         struct hk_buffer buf = {0};
         buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf.vk.base.device = &dev->vk;
         buf.vk.size = 0x40000;
         buf.vk.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

         struct hk_image img_t2 = {0};
         img_t2.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img_t2.vk.base.device = &dev->vk;
         img_t2.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         img_t2.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img_t2.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
         img_t2.plane_count = 1;
         img_t2.planes[0].mem = &mem_t2;
         img_t2.planes[0].bo_offset_B = 0x40000;
         img_t2.planes[0].layout.size_B = 0x40000;
         img_t2.planes[0].addr = va.addr + 0x40000;

         const uint64_t gen_start = dev->image_va_alias_gen;
         if (order == 0) {
            hk_sync_note_buffer_va_bind(dev, &buf, &mem_t2, 0x0);
            hk_sync_note_image_bind(dev, &img_t2, &mem_t2);
         } else {
            hk_sync_note_image_bind(dev, &img_t2, &mem_t2);
            hk_sync_note_buffer_va_bind(dev, &buf, &mem_t2, 0x0);
         }

         struct hk_cmd_buffer *cb_t2 = new_cmd();
         cb_t2->vk.base.device = &dev->vk;
         const uint64_t expected_bloom =
            hk_sync_image_bloom(img_t2.planes[0].addr);
         T("non-overlapping Tier-2 buffer + ALIAS_BIT image keeps exact single-bit bloom",
           img_t2.has_va_alias == 0 &&
           dev->image_va_alias_gen == gen_start &&
           hk_image_att_bloom_cmd(cb_t2, &img_t2.vk) == expected_bloom &&
           util_bitcount64(expected_bloom) == 1);

         hk_sync_note_buffer_destroy(dev, &buf);
         T("destroying non-overlapping buffer keeps exact bloom and gen",
           !buf.va_bind_tracked && buf.va_bind_mem == NULL &&
           img_t2.has_va_alias == 0 &&
           dev->image_va_alias_gen == gen_start &&
           hk_image_att_bloom(&img_t2.vk) == expected_bloom);
         hk_sync_note_image_destroy(dev, &img_t2);
      }

      /* 8. vkFreeMemory before vkDestroyBuffer lifetime safety, ALIAS_BIT
       *    image_va_alias_gen symmetry on memory free, plus overflow/sparse
       *    fail-closed poisoning. */
      {
         struct hk_device_memory mem_life = {0};
         mem_life.bo = &bo;
         mem_life.vk.size = bo.size;
         list_inithead(&mem_life.image_va_binds);
         list_inithead(&mem_life.buffer_va_binds);

         struct hk_buffer buf_life = {0};
         buf_life.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf_life.vk.base.device = &dev->vk;
         buf_life.vk.size = 0x40000;

         struct hk_image img_life = {0};
         img_life.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img_life.vk.base.device = &dev->vk;
         img_life.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         img_life.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img_life.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
         img_life.plane_count = 1;
         img_life.planes[0].mem = &mem_life;
         img_life.planes[0].bo_offset_B = 0x40000;
         img_life.planes[0].layout.size_B = 0x40000;
         img_life.planes[0].addr = va.addr + 0x40000;

         hk_sync_note_buffer_va_bind(dev, &buf_life, &mem_life, 0x0);
         hk_sync_note_image_bind(dev, &img_life, &mem_life);
         const uint64_t gen_before_free = dev->image_va_alias_gen;

         hk_sync_note_memory_free(dev, &mem_life);
         T("vkFreeMemory before vkDestroyBuffer unlinks cleanly and bumps gen for ALIAS_BIT image",
           buf_life.va_bind_mem == NULL && img_life.va_bind_mem == NULL &&
           dev->image_va_alias_gen == gen_before_free + 1);

         hk_sync_note_buffer_destroy(dev, &buf_life);
         hk_sync_note_image_destroy(dev, &img_life);
         T("post-free buffer and image destroy are no-ops without double bump",
           !buf_life.va_bind_tracked && !img_life.va_bind_tracked &&
           dev->image_va_alias_gen == gen_before_free + 1);

         /* Degenerate/overflowing buffer range fails closed. */
         struct hk_device_memory mem_ovf = {0};
         mem_ovf.bo = &bo;
         mem_ovf.vk.size = bo.size;
         struct hk_image img_ovf = img_life;
         img_ovf.va_bind_mem = NULL;
         img_ovf.va_bind_tracked = false;
         img_ovf.has_va_alias = 0;
         img_ovf.planes[0].mem = &mem_ovf;
         hk_sync_note_image_bind(dev, &img_ovf, &mem_ovf);

         struct hk_buffer buf_ovf = {0};
         buf_ovf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf_ovf.vk.base.device = &dev->vk;
         buf_ovf.vk.size = 0x40000;
         const uint64_t gen_before_ovf = dev->image_va_alias_gen;
         hk_sync_note_buffer_va_bind(dev, &buf_ovf, &mem_ovf,
                                     UINT64_MAX - 0x1000);
         T("overflowing buffer bind poisons tracked images on mem and bumps gen",
           !buf_ovf.va_bind_tracked && img_ovf.has_va_alias == 1 &&
           hk_image_att_bloom(&img_ovf.vk) == UINT64_MAX &&
           dev->image_va_alias_gen == gen_before_ovf + 1);
         hk_sync_note_memory_free(dev, &mem_ovf);
         hk_sync_note_image_destroy(dev, &img_ovf);

         /* Sparse memory alias fails closed on tracked images. */
         struct hk_device_memory mem_sp = {0};
         mem_sp.bo = &bo;
         mem_sp.vk.size = bo.size;
         struct hk_image img_sp = img_life;
         img_sp.va_bind_mem = NULL;
         img_sp.va_bind_tracked = false;
         img_sp.has_va_alias = 0;
         img_sp.planes[0].mem = &mem_sp;
         hk_sync_note_image_bind(dev, &img_sp, &mem_sp);
         const uint64_t gen_before_sp = dev->image_va_alias_gen;
         hk_sync_note_memory_va_alias_all(dev, &mem_sp);
         T("sparse memory bind poisons tracked images on mem and bumps gen",
           img_sp.has_va_alias == 1 &&
           hk_image_att_bloom(&img_sp.vk) == UINT64_MAX &&
           dev->image_va_alias_gen == gen_before_sp + 1);
         hk_sync_note_memory_free(dev, &mem_sp);
         hk_sync_note_image_destroy(dev, &img_sp);
      }

      /* 9. Sparse buffer (buffer->va != NULL) and raw-address wrapper
       *    (buffer->raw_addr_wrapper) recorded BEFORE vkQueueBindSparse must
       *    widen xfer_img_bloom to UINT64_MAX so in-CB CDM->VDM barriers are
       *    preserved at record time and emitted at submit time (both WAW via
       *    FillBuffer and WAR via CopyBufferToImage with sparse src_buf). */
      {
         struct hk_device_memory mem_sp_rec = {0};
         mem_sp_rec.bo = &bo;
         mem_sp_rec.vk.size = bo.size;
         list_inithead(&mem_sp_rec.image_va_binds);
         list_inithead(&mem_sp_rec.buffer_va_binds);

         struct hk_image img_sp_rec = {0};
         img_sp_rec.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img_sp_rec.vk.base.device = &dev->vk;
         img_sp_rec.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         img_sp_rec.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img_sp_rec.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
         img_sp_rec.plane_count = 1;
         img_sp_rec.planes[0].mem = &mem_sp_rec;
         img_sp_rec.planes[0].bo_offset_B = 0x0;
         img_sp_rec.planes[0].layout.size_B = 0x40000;
         img_sp_rec.planes[0].addr = va.addr;
         hk_sync_note_image_bind(dev, &img_sp_rec, &mem_sp_rec);

         struct agx_va sp_va = { .addr = 0x200000000ULL, .size_B = 0x40000 };
         struct hk_buffer sparse_buf = {0};
         sparse_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         sparse_buf.vk.base.device = &dev->vk;
         sparse_buf.vk.size = 0x40000;
         sparse_buf.va = &sp_va;

         struct hk_buffer raw_buf = {0};
         raw_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         raw_buf.vk.base.device = &dev->vk;
         raw_buf.vk.size = 0x40000;
         raw_buf.raw_addr_wrapper = true;

         struct hk_buffer normal_buf = {0};
         normal_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         normal_buf.vk.base.device = &dev->vk;
         normal_buf.vk.size = 0x40000;

         T("hk_buffer_xfer_img_bloom widens sparse and raw-addr buffers only",
           hk_buffer_xfer_img_bloom(&sparse_buf) == UINT64_MAX &&
           hk_buffer_xfer_img_bloom(&raw_buf) == UINT64_MAX &&
           hk_buffer_xfer_img_bloom(&normal_buf) == 0);

         /* 9a. Sparse FillBuffer -> ImageMemoryBarrier2 -> Render recorded
          *     BEFORE hk_sync_note_memory_va_alias_all(), submitted after. */
         struct hk_cmd_buffer *cb_sp = new_cmd();
         cb_sp->vk.base.device = &dev->vk;
         T("sparse pre-bind image starts with exact single-bit att_bloom",
           img_sp_rec.has_va_alias == 0 &&
           hk_image_att_bloom_cmd(cb_sp, &img_sp_rec.vk) ==
              hk_sync_image_bloom(img_sp_rec.planes[0].addr));

         hk_sync_xfer_begin_dst_bloom(cb_sp, sp_va.addr, sp_va.addr + 0x40000,
                                      true,
                                      hk_buffer_xfer_img_bloom(&sparse_buf));
         struct hk_cs *x_sp = add(cb_sp, true);
         hk_sync_xfer_end(cb_sp);

         const VkImageMemoryBarrier2 ib_sp = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&img_sp_rec),
         };
         const VkDependencyInfo dep_sp = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_sp,
         };
         hk_sync_pipeline_barrier_info(cb_sp, &dep_sp, true);

         hk_sync_begin_rendering(cb_sp, false);
         cb_sp->state.gfx.render.att_bloom =
            hk_image_att_bloom_cmd(cb_sp, &img_sp_rec.vk);
         struct hk_cs *r_sp = add(cb_sp, false);
         hk_sync_end_rendering(cb_sp, false);

         T("sparse FillBuffer preserves in-CB CDM->VDM cut before bind",
           x_sp->sync.xfer_img_bloom == UINT64_MAX &&
           r_sp->sync.dep[HK_SYNC_CDM].cut == x_sp);

         /* 9b. Raw-address wrapper FillBuffer -> ImageMemoryBarrier2 -> Render
          *     preserves in-CB CDM->VDM cut even while img has exact bloom. */
         struct hk_cmd_buffer *cb_raw = new_cmd();
         cb_raw->vk.base.device = &dev->vk;
         hk_sync_xfer_begin_dst_bloom(cb_raw, va.addr, va.addr + 0x40000, true,
                                      hk_buffer_xfer_img_bloom(&raw_buf));
         struct hk_cs *x_raw = add(cb_raw, true);
         hk_sync_xfer_end(cb_raw);
         hk_sync_pipeline_barrier_info(cb_raw, &dep_sp, true);
         hk_sync_begin_rendering(cb_raw, false);
         cb_raw->state.gfx.render.att_bloom =
            hk_image_att_bloom_cmd(cb_raw, &img_sp_rec.vk);
         struct hk_cs *r_raw = add(cb_raw, false);
         hk_sync_end_rendering(cb_raw, false);

         T("raw-addr wrapper FillBuffer preserves in-CB CDM->VDM cut",
           x_raw->sync.xfer_img_bloom == UINT64_MAX &&
           r_raw->sync.dep[HK_SYNC_CDM].cut == x_raw);

         /* 9c. CopyBufferToImage with sparse src_buf into disjoint dst_img
          *     preserves WAR CDM->VDM barrier onto img_sp_rec before bind. */
         struct hk_image img_dst = {0};
         img_dst.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         img_dst.vk.base.device = &dev->vk;
         img_dst.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
         img_dst.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
         img_dst.plane_count = 1;
         img_dst.planes[0].addr = va.addr + 0x80000;

         struct hk_cmd_buffer *cb_c2i = new_cmd();
         cb_c2i->vk.base.device = &dev->vk;
         hk_sync_xfer_begin_dst_bloom(cb_c2i, img_dst.planes[0].addr,
                                      img_dst.planes[0].addr + 0x40000, false,
                                      hk_image_att_bloom_cmd(cb_c2i, &img_dst.vk));
         cb_c2i->sync.xfer_dst.img_bloom |= hk_buffer_xfer_img_bloom(&sparse_buf);
         struct hk_cs *x_c2i = add(cb_c2i, true);
         hk_sync_xfer_end(cb_c2i);

         const VkImageMemoryBarrier2 ib_war = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&img_sp_rec),
         };
         const VkDependencyInfo dep_war = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_war,
         };
         hk_sync_pipeline_barrier_info(cb_c2i, &dep_war, true);

         hk_sync_begin_rendering(cb_c2i, false);
         cb_c2i->state.gfx.render.att_bloom =
            hk_image_att_bloom_cmd(cb_c2i, &img_sp_rec.vk);
         struct hk_cs *r_c2i = add(cb_c2i, false);
         hk_sync_end_rendering(cb_c2i, false);

         T("CopyBufferToImage with sparse src_buf preserves WAR CDM->VDM cut",
           x_c2i->sync.xfer_img_bloom == UINT64_MAX &&
           r_c2i->sync.dep[HK_SYNC_CDM].cut == x_c2i);

         /* Now vkQueueBindSparse aliases mem_sp_rec and we submit all three. */
         hk_sync_note_memory_va_alias_all(dev, &mem_sp_rec);

         struct hk_queue *q_sp = new_queue(true);
         T("sparse FillBuffer CB submits and emits CDM->VDM barrier",
           submit(q_sp, cb_sp) &&
           r_sp->sync.resolved.barrier[HK_SYNC_CDM] == 1);

         struct hk_queue *q_raw = new_queue(true);
         T("raw-addr wrapper CB submits and emits CDM->VDM barrier",
           submit(q_raw, cb_raw) &&
           r_raw->sync.resolved.barrier[HK_SYNC_CDM] == 1);

         struct hk_queue *q_c2i = new_queue(true);
         T("CopyBufferToImage sparse src_buf CB submits and emits CDM->VDM barrier",
           submit(q_c2i, cb_c2i) &&
           r_c2i->sync.resolved.barrier[HK_SYNC_CDM] == 1);

         hk_sync_note_memory_free(dev, &mem_sp_rec);
         hk_sync_note_image_destroy(dev, &img_sp_rec);
      }

      simple_mtx_destroy(&dev->image_va_binds_lock);
   }
}

static void
test_hal200_vdm_bloom_and_ta_fast_copy(void)
{
   /* 1. Without load_hazard_frag (HAL200 2-pair, ORDERED_PARTIAL_RENDERS off),
    *    attachment-only image barriers must NOT narrow VDM render cuts or
    *    rpack_vdm_img_bloom via vdm_bloom_for_dst (both in-CB and cross-submit). */
   {
      struct hk_image img_a = {0}, img_b = {0};
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_a.plane_count = 1;
      img_a.planes[0].addr = 0x50000000ULL;
      img_b.plane_count = 1;
      img_b.planes[0].addr = 0x50010000ULL;
      while (hk_image_att_bloom(&img_a.vk) == hk_image_att_bloom(&img_b.vk))
         img_b.planes[0].addr += 0x10000ULL;

      const VkImageMemoryBarrier2 bar_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_cdm,
      };
      const VkImageMemoryBarrier2 bar_a_frg = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_frg = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_frg,
      };

      /* In-CB with load_hazard_frag == false: keeps full wait on r2. */
      struct hk_cmd_buffer *cb = new_cmd();
      hk_cmd_buffer_device(cb)->load_hazard_frag = false;
      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *r1 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *r2 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_pipeline_barrier_info(cb, &dep_a_cdm, true);
      struct hk_cs *c1 = add(cb, true);
      T("HAL200 !load_hazard_frag in-CB VDM->CDM keeps full cut on r2",
        c1->sync.dep[HK_SYNC_VDM].cut == r2 &&
        c1->sync.dep[HK_SYNC_VDM].cut != r1 &&
        (c1->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == 0 ||
         c1->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == UINT64_MAX));

      hk_sync_pipeline_barrier_info(cb, &dep_a_frg, true);
      struct hk_cs *r3 = add(cb, false);
      T("HAL200 !load_hazard_frag in-CB VDM->FRG keeps full cut on r2",
        r3->sync.dep[HK_SYNC_VDM].cut == r2 &&
        (r3->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == 0 ||
         r3->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == UINT64_MAX));

      /* Cross-submit with exact_prior and load_hazard_frag == false: waits on ordinal 2. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *s1 = new_cmd();
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      add(s1, false); /* ordinal 1 */
      hk_sync_end_rendering(s1, false);
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      add(s1, false); /* ordinal 2 */
      hk_sync_end_rendering(s1, false);
      T("HAL200 cross-submit producer resolves", submit(q, s1));

      struct hk_cmd_buffer *s2 = new_cmd();
      hk_cmd_buffer_device(s2)->load_hazard_frag = false;
      hk_sync_pipeline_barrier_info(s2, &dep_a_cdm, true);
      struct hk_cs *c_x = add(s2, true);
      T("HAL200 cross-submit consumer resolves", submit(q, s2));
      T("HAL200 !load_hazard_frag cross-submit waits on full ordinal 2",
        (c_x->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == 0 ||
         c_x->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom == UINT64_MAX) &&
        c_x->sync.resolved.prior[HK_SYNC_VDM] == 2);

      /* In-pass pipeline barrier also keeps full VDM cut even with load_hazard_frag. */
      struct hk_cmd_buffer *cb_in = new_cmd();
      hk_cmd_buffer_device(cb_in)->load_hazard_frag = true;
      hk_sync_begin_rendering(cb_in, false);
      cb_in->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *ip1 = add(cb_in, false);
      cb_in->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *ip2 = add(cb_in, false);
      hk_sync_pass_pipeline_barrier(cb_in, &dep_a_frg, true);
      T("in-pass pipeline barrier keeps full VDM cut on ip2",
        cb_in->sync.pass_req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == ip2 &&
        cb_in->sync.pass_req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut != ip1);
      hk_sync_end_rendering(cb_in, false);
   }

   /* 2. Non-ALIAS_BIT va_bind_tracked images (transient RT pools) must still
    *    record alias_att_bloom_gen on command buffers and bump image_va_alias_gen
    *    on image destroy, memory free, and late overlapping binds. */
   {
      struct hk_device *dev = test_alloc(sizeof(*dev));
      dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
      dev->dev.chip = AGX_CHIP_G17P;
      dev->load_hazard_frag = true;
      simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);

      struct agx_va va = {.addr = 0x60000000ULL, .size_B = 0x1000000ULL};
      struct agx_bo bo = {.size = 0x1000000ULL, .va = &va};
      struct hk_device_memory mem = {0};
      mem.bo = &bo;
      mem.vk.size = bo.size;
      list_inithead(&mem.image_va_binds);
      list_inithead(&mem.buffer_va_binds);

      struct hk_image img_plain = {0};
      img_plain.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_plain.vk.base.device = &dev->vk;
      img_plain.vk.create_flags = 0; /* NO VK_IMAGE_CREATE_ALIAS_BIT */
      img_plain.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_plain.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_plain.plane_count = 1;
      img_plain.planes[0].mem = &mem;
      img_plain.planes[0].bo_offset_B = 0x0;
      img_plain.planes[0].layout.size_B = 0x40000;
      img_plain.planes[0].addr = va.addr;

      hk_sync_note_image_bind(dev, &img_plain, &mem);
      const uint64_t gen0 = dev->image_va_alias_gen;

      struct hk_cmd_buffer *cb_plain = new_cmd();
      cb_plain->vk.base.device = &dev->vk;
      hk_sync_begin_rendering(cb_plain, false);
      cb_plain->state.gfx.render.att_bloom =
         hk_image_att_bloom_cmd(cb_plain, &img_plain.vk);
      add(cb_plain, false);
      hk_sync_end_rendering(cb_plain, false);

      T("non-ALIAS_BIT tracked image records alias_att_bloom_gen on CB",
        img_plain.va_bind_tracked && !img_plain.has_va_alias &&
        cb_plain->sync.used_alias_att_bloom &&
        cb_plain->sync.alias_att_bloom_gen == gen0 &&
        cb_plain->state.gfx.render.att_bloom ==
           hk_sync_image_bloom(img_plain.planes[0].addr));

      /* Destroy non-ALIAS_BIT tracked image -> bumps image_va_alias_gen so
       * pre-recorded single-stream cb_plain degrades vdm_att_ring to UINT64_MAX. */
      hk_sync_note_image_destroy(dev, &img_plain);
      T("destroying non-ALIAS_BIT tracked image bumps image_va_alias_gen",
        !img_plain.va_bind_tracked && img_plain.va_bind_mem == NULL &&
        dev->image_va_alias_gen == gen0 + 1);

      struct hk_queue *q_plain = new_queue(true);
      T("stale non-ALIAS_BIT single-stream CB resolves via general fallback",
        submit(q_plain, cb_plain));
      T("stale non-ALIAS_BIT CB degrades vdm_att_ring to UINT64_MAX",
        q_plain->sync.recent_vdm_att_count == 1 &&
        q_plain->sync.recent_vdm_att[0].att_bloom == UINT64_MAX);

      /* Memory free before destroy also bumps image_va_alias_gen for non-ALIAS_BIT
       * tracked images without double-bumping on subsequent image destroy. */
      struct hk_device_memory mem2 = {0};
      mem2.bo = &bo;
      mem2.vk.size = bo.size;
      list_inithead(&mem2.image_va_binds);
      list_inithead(&mem2.buffer_va_binds);

      struct hk_image img_memfree = {0};
      img_memfree.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_memfree.vk.base.device = &dev->vk;
      img_memfree.vk.create_flags = 0;
      img_memfree.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_memfree.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_memfree.plane_count = 1;
      img_memfree.planes[0].mem = &mem2;
      img_memfree.planes[0].bo_offset_B = 0x40000;
      img_memfree.planes[0].layout.size_B = 0x40000;
      img_memfree.planes[0].addr = va.addr + 0x40000;

      hk_sync_note_image_bind(dev, &img_memfree, &mem2);
      const uint64_t gen_before_free = dev->image_va_alias_gen;
      hk_sync_note_memory_free(dev, &mem2);
      T("memory free bumps image_va_alias_gen for non-ALIAS_BIT tracked image",
        img_memfree.va_bind_mem == NULL &&
        dev->image_va_alias_gen == gen_before_free + 1);
      hk_sync_note_image_destroy(dev, &img_memfree);
      T("post-free non-ALIAS_BIT image destroy does not double-bump gen",
        !img_memfree.va_bind_tracked &&
        dev->image_va_alias_gen == gen_before_free + 1);

      /* Late overlapping buffer bind against pre-recorded non-ALIAS_BIT CB
       * degrades vdm_att_ring to UINT64_MAX at submit time. */
      struct hk_device_memory mem3 = {0};
      mem3.bo = &bo;
      mem3.vk.size = bo.size;
      list_inithead(&mem3.image_va_binds);
      list_inithead(&mem3.buffer_va_binds);

      struct hk_image img_late = {0};
      img_late.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_late.vk.base.device = &dev->vk;
      img_late.vk.create_flags = 0;
      img_late.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_late.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img_late.plane_count = 1;
      img_late.planes[0].mem = &mem3;
      img_late.planes[0].bo_offset_B = 0x80000;
      img_late.planes[0].layout.size_B = 0x40000;
      img_late.planes[0].addr = va.addr + 0x80000;
      hk_sync_note_image_bind(dev, &img_late, &mem3);

      struct hk_cmd_buffer *cb_late = new_cmd();
      cb_late->vk.base.device = &dev->vk;
      hk_sync_begin_rendering(cb_late, false);
      cb_late->state.gfx.render.att_bloom =
         hk_image_att_bloom_cmd(cb_late, &img_late.vk);
      add(cb_late, false);
      hk_sync_end_rendering(cb_late, false);

      struct hk_buffer buf_ov = {0};
      buf_ov.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_ov.vk.base.device = &dev->vk;
      buf_ov.vk.size = 0x40000;
      hk_sync_note_buffer_va_bind(dev, &buf_ov, &mem3, 0x80000);

      struct hk_queue *q_late = new_queue(true);
      T("late-aliased non-ALIAS_BIT CB resolves", submit(q_late, cb_late));
      T("late-aliased non-ALIAS_BIT CB degrades vdm_att_ring to UINT64_MAX",
        q_late->sync.recent_vdm_att_count == 1 &&
        q_late->sync.recent_vdm_att[0].att_bloom == UINT64_MAX);

      hk_sync_note_buffer_destroy(dev, &buf_ov);
      hk_sync_note_image_destroy(dev, &img_late);
      simple_mtx_destroy(&dev->image_va_binds_lock);
   }

   /* 3. TA fast-copy in resolve_submit_general() and resolve_submit_single_stream()
    *    must check rpack_vdm_img_bloom equality on HK_SYNC_VDM so differing
    *    fragment vs TA VDM blooms never copy the wrong resolved ordinal. */
   {
      const uint64_t addr_a = 0x70000000ULL;
      uint64_t addr_b = 0x70010000ULL;
      while (hk_sync_image_bloom(addr_a) == hk_sync_image_bloom(addr_b))
         addr_b += 0x10000ULL;
      const uint64_t bloom_a = hk_sync_image_bloom(addr_a);
      const uint64_t bloom_b = hk_sync_image_bloom(addr_b);

      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *prod = new_cmd();
      hk_sync_begin_rendering(prod, false);
      prod->state.gfx.render.att_bloom = bloom_a;
      add(prod, false); /* ordinal 1: img A */
      hk_sync_end_rendering(prod, false);
      hk_sync_begin_rendering(prod, false);
      prod->state.gfx.render.att_bloom = bloom_b;
      add(prod, false); /* ordinal 2: img B */
      hk_sync_end_rendering(prod, false);
      T("TA fast-copy bloom producer resolves", submit(q, prod));

      /* 3a. resolve_submit_general(): frag narrowed to bloom_a (ord 1), TA wide
       *     via dep_ta_img_prior -> UINT64_MAX (ord 2) with ta_carry == carry,
       *     t.cut == d.cut, t.prior == d.prior. TA must NOT copy ord 1. */
      struct hk_cmd_buffer *cb_gen_wide = new_cmd();
      struct hk_cs *r_wide = add(cb_gen_wide, false);
      add(cb_gen_wide, true); /* 2 streams -> forces resolve_submit_general() */
      r_wide->sync.vtx_images = true;
      r_wide->sync.vtx_img_unsafe = true;
      r_wide->sync.vtx_exec = true;
      r_wide->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
      r_wide->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom = bloom_a;
      r_wide->sync.dep_ta[HK_SYNC_VDM].prior = 0;
      r_wide->sync.dep_ta[HK_SYNC_VDM].rpack_vdm_img_bloom = 0;
      r_wide->sync.dep_ta_img_prior = HK_SYNC_GFX;
      T("TA fast-copy general wide-TA resolves", submit(q, cb_gen_wide));
      T("TA fast-copy general does not copy narrowed frag bloom into wide TA",
        r_wide->sync.resolved.prior[HK_SYNC_VDM] == 1 &&
        r_wide->sync.resolved.prior_ta[HK_SYNC_VDM] == 2 &&
        r_wide->sync.resolved.ta_split);

      /* 3b. Reverse in resolve_submit_general(): frag wide (UINT64_MAX -> ord 2),
       *     TA narrowed to bloom_a (ord 1) with equal cut/prior/carry. */
      struct hk_queue *q_narrow = new_queue(true);
      struct hk_cmd_buffer *prod_n = new_cmd();
      hk_sync_begin_rendering(prod_n, false);
      prod_n->state.gfx.render.att_bloom = bloom_a;
      add(prod_n, false);
      hk_sync_end_rendering(prod_n, false);
      hk_sync_begin_rendering(prod_n, false);
      prod_n->state.gfx.render.att_bloom = bloom_b;
      add(prod_n, false);
      hk_sync_end_rendering(prod_n, false);
      T("TA fast-copy narrow-TA producer resolves", submit(q_narrow, prod_n));

      struct hk_cmd_buffer *cb_gen_narrow = new_cmd();
      struct hk_cs *r_narrow = add(cb_gen_narrow, false);
      add(cb_gen_narrow, true);
      r_narrow->sync.vtx_exec = true;
      r_narrow->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
      r_narrow->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom = UINT64_MAX;
      r_narrow->sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX;
      r_narrow->sync.dep_ta[HK_SYNC_VDM].rpack_vdm_img_bloom = bloom_a;
      T("TA fast-copy general narrow-TA resolves", submit(q_narrow, cb_gen_narrow));
      T("TA fast-copy general preserves narrower TA VDM bloom ordinal",
        r_narrow->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_narrow->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
        r_narrow->sync.resolved.ta_split);

      /* 3c. resolve_submit_single_stream(): differing 0 vs UINT64_MAX blooms
       *     with equal cut/prior/carry resolve cleanly without mismatch. */
      struct hk_queue *q_single = new_queue(true);
      struct hk_cmd_buffer *prod_s = new_cmd();
      hk_sync_begin_rendering(prod_s, false);
      prod_s->state.gfx.render.att_bloom = bloom_a;
      add(prod_s, false);
      hk_sync_end_rendering(prod_s, false);
      hk_sync_begin_rendering(prod_s, false);
      prod_s->state.gfx.render.att_bloom = bloom_b;
      add(prod_s, false);
      hk_sync_end_rendering(prod_s, false);
      T("TA fast-copy single-stream producer resolves", submit(q_single, prod_s));

      struct hk_cmd_buffer *cb_single = new_cmd();
      struct hk_cs *r_single = add(cb_single, false);
      r_single->sync.vtx_images = true;
      r_single->sync.vtx_img_unsafe = true;
      r_single->sync.vtx_exec = true;
      r_single->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
      r_single->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom = 0;
      r_single->sync.dep_ta[HK_SYNC_VDM].prior = 0;
      r_single->sync.dep_ta[HK_SYNC_VDM].rpack_vdm_img_bloom = 0;
      r_single->sync.dep_ta_img_prior = HK_SYNC_GFX;
      T("TA fast-copy single-stream differing blooms resolves",
        submit(q_single, cb_single));
      T("TA fast-copy single-stream keeps full prior ordinal on both halves",
        r_single->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        r_single->sync.resolved.prior_ta[HK_SYNC_VDM] == 2);
   }
}

static void
test_pass_footprints_reverse_scan(void)
{
   const VkRect2D area_full = {{0, 0}, {64, 64}};
   const VkRect2D area_partial = {{0, 0}, {20, 20}};
   const VkMemoryBarrier2 att_only_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_only_mb,
   };
   int img_a = 1, img_b = 2, img_c = 3, img_d = 4;

   /* 1. Multi-pass reverse scan with VDM + CDM records: selects latest
    * overlapping VDM and CDM passes and maintains monotonic/has_cdm flags. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_reset(cmd);
      T("hk_sync_reset sets monotonic=true and has_cdm=false",
        cmd->sync_pass_records_monotonic && !cmd->sync_pass_has_cdm);

      /* Pass 1: VDM partial on img_a */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      (void)r1;

      /* Pass 2: VDM partial on img_b (unrelated) */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_b, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      (void)r2;

      /* Pass 3: VDM partial on img_a (latest VDM overlap) */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("vdm-only passes stay monotonic with has_cdm=false",
        cmd->sync_pass_records_monotonic && !cmd->sync_pass_has_cdm);

      /* Flushed CDM fill on img_a (earliest CDM overlap) */
      struct list_head *after_r3 = &r3->node;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *c1 = add(cmd, true);
      cmd->sync.kind_override = 0;
      hk_sync_flushed_fill(cmd, after_r3, &img_a, 64, 64);
      T("cdm flushed fill sets has_cdm=true and keeps monotonic=true",
        cmd->sync_pass_records_monotonic && cmd->sync_pass_has_cdm);

      /* Later flushed CDM fill on img_a (latest CDM overlap) */
      struct list_head *after_c1 = &c1->node;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *c2 = add(cmd, true);
      cmd->sync.kind_override = 0;
      hk_sync_flushed_fill(cmd, after_c1, &img_a, 64, 64);

      /* Trailing unrelated VDM pass on img_c */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_c, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r4 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      (void)r4;

      /* Query pass on img_a: must pick r3 (VDM) and c2 (CDM). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      T("reverse scan picks latest VDM and CDM overlapping passes",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r3 &&
        cmd->sync.pass_tile_wait[HK_SYNC_CDM] == c2 &&
        cmd->sync.pass_tile_wait_frag == NULL);
      hk_sync_end_rendering(cmd, false);
   }

   /* 2. Whole-tile frag vs non-whole VDM ordering with load_hazard_frag. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_reset(cmd);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = true;

      /* r1: partial on img_a */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* r2: whole-tile load on img_a (later than r1) */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* Query whole-tile load on img_a: must NOT early-break on r2's frag,
       * must find both wait[VDM]==r1 and frag==r2. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      T("whole-tile later pass sets frag without hiding earlier partial VDM wait",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r1 &&
        cmd->sync.pass_tile_wait_frag == r2);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* Query again after r3 (another whole-tile load): frag advances to r3
       * while wait[VDM] remains r1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      T("second whole-tile pass advances frag while preserving partial wait[VDM]",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r1 &&
        cmd->sync.pass_tile_wait_frag == r3);
      hk_sync_end_rendering(cmd, false);

      /* r4: partial on img_a supersedes earlier whole-tile frag waits. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r4 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      T("later partial pass supersedes earlier whole-tile frag wait",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r4 &&
        cmd->sync.pass_tile_wait_frag == NULL);
      hk_sync_end_rendering(cmd, false);

      /* Same-stream mixed whole+partial records in both orders yield
       * wait[VDM]==r_mix and frag==NULL. */
      for (unsigned order = 0; order < 2; ++order) {
         struct hk_cmd_buffer *c_mix = new_cmd();
         hk_sync_reset(c_mix);
         ((struct hk_device *)c_mix->vk.base.device)->load_hazard_frag = true;

         hk_sync_begin_rendering(c_mix, false);
         if (order == 0) {
            hk_sync_pass_footprint(c_mix, &img_a, 0, 0, 1, 64, 64, area_partial,
                                   false, false);
            hk_sync_pass_footprint(c_mix, &img_b, 0, 0, 1, 64, 64, area_full,
                                   false, true);
         } else {
            hk_sync_pass_footprint(c_mix, &img_b, 0, 0, 1, 64, 64, area_full,
                                   false, true);
            hk_sync_pass_footprint(c_mix, &img_a, 0, 0, 1, 64, 64, area_partial,
                                   false, false);
         }
         hk_sync_pass_footprints_done(c_mix);
         struct hk_cs *r_mix = add(c_mix, false);
         hk_sync_end_rendering(c_mix, false);

         hk_sync_begin_rendering(c_mix, false);
         hk_sync_pass_footprint(c_mix, &img_a, 0, 0, 1, 64, 64, area_full,
                                false, true);
         hk_sync_pass_footprint(c_mix, &img_b, 0, 0, 1, 64, 64, area_full,
                                false, true);
         hk_sync_pass_footprints_done(c_mix);
         T("same-stream mixed whole+partial yields full wait and NULL frag",
           c_mix->sync.pass_tile_wait[HK_SYNC_VDM] == r_mix &&
           c_mix->sync.pass_tile_wait_frag == NULL);
         hk_sync_end_rendering(c_mix, false);
      }
   }

   /* 3. Tile bloom rejection vs hit and pass_any_preserve pre-filter. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_sync_reset(cmd);

      /* Prior non-preserving full-tile write on img_a mip 0. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* Current non-preserving full-tile write on img_a mip 0: neither side
       * preserves, so pass_any_preserve pre-filter skips it cleanly. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      T("non-preserving passes reject tile hazard",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == NULL &&
        cmd->sync.pass_tile_wait_frag == NULL);
      hk_sync_end_rendering(cmd, false);

      /* Preserving pass on disjoint mip (img_a mip 1) and disjoint image
       * (img_d mip 0): rejected by bloom/predicate. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 1, 0, 1, 32, 32,
                             (VkRect2D){{0, 0}, {32, 32}}, false, true);
      hk_sync_pass_footprint(cmd, &img_d, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      T("disjoint mip and image rejected by bloom pre-filter",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == NULL);
      hk_sync_end_rendering(cmd, false);

      /* Preserving pass on matching img_a mip 0: bloom hits and waits on r1. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                             false, true);
      hk_sync_pass_footprints_done(cmd);
      T("matching image+mip hits bloom and waits on r1",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r1);
      hk_sync_end_rendering(cmd, false);
   }

   /* 4. VA-range pre-filter: disjoint vs overlap + conservative inexact prior. */
   {
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_sync_reset(cmd);

      /* r1: [0x100000, 0x180000) */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_a, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* r2: [0x300000, 0x380000) */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_b, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x300000, 0x380000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);

      /* Disjoint [0x200000, 0x280000): skipped by [pass_va_min, pass_va_max). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_c, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      T("disjoint VA range has NULL pass_att_wait",
        cmd->sync.pass_att_wait == NULL);
      hk_sync_end_rendering(cmd, false);

      /* Multi-attachment bounding box overlapping r2's VA range. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_c, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x050000, 0x080000);
      hk_sync_pass_footprint_va(cmd, &img_d, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x340000, 0x3c0000);
      hk_sync_pass_footprints_done(cmd);
      T("multi-attachment VA bounding box finds overlapping r2",
        cmd->sync.pass_att_wait == r2);
      hk_sync_end_rendering(cmd, false);

      /* Overlap with r1 only. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_d, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x140000, 0x190000);
      hk_sync_pass_footprints_done(cmd);
      T("overlapping VA range finds r1",
        cmd->sync.pass_att_wait == r1);
      hk_sync_end_rendering(cmd, false);

      /* Inexact prior record must NOT be skipped by the VA pre-filter. */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, &img_d, 0, 0, 1, 64, 64, area_full,
                             false, false);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      cmd->sync.att_barrier_vdm = r3;

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_c, 0, 0, 1, 64, 64, area_full,
                                false, false, true, 0x500000, 0x580000);
      hk_sync_pass_footprints_done(cmd);
      T("inexact prior record bypasses VA pre-filter conservatively",
        cmd->sync.pass_att_wait == r3);
      hk_sync_end_rendering(cmd, false);
   }

   /* 5. Post-records_replace_stream non-monotonic equivalence: hk_sync_merge()
    * rewrites a later record's `last` to an earlier stream so record order is
    * [seq 2, seq 4, seq 2]. Reverse scan must NOT break early and must still
    * select seq 4 (r2) over seq 2 (r1) for tile wait, frag wait, and att_wait. */
   {
      struct hk_cmd_buffer *cmd = color_att_cmd();
      hk_sync_reset(cmd);
      ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = true;

      /* r1 (seq 2): img_a */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_a, 0, 0, 1, 64, 64, area_partial,
                                false, false, true, 0x100000, 0x180000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r1 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* r2 (seq 4): img_b partial */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_b, 0, 0, 1, 64, 64, area_partial,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r2 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      /* r3 (seq 6): img_b partial, later merged back into r1 (seq 2). */
      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_b, 0, 0, 1, 64, 64, area_partial,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *r3 = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      hk_sync_pipeline_barrier_info(cmd, &att_only_dep, true);
      T("monotonic before hk_sync_merge", cmd->sync_pass_records_monotonic);

      /* Merge r3 back into r1: records now have last=[r1, r2, r1]. */
      hk_sync_merge(cmd, r1, r3);
      list_del(&r3->node);
      T("hk_sync_merge clears sync_pass_records_monotonic",
        !cmd->sync_pass_records_monotonic);
      /* Advance att_barrier_vdm to r2 so both r1 and r2 are eligible. */
      cmd->sync.att_barrier_vdm = r2;

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint_va(cmd, &img_b, 0, 0, 1, 64, 64, area_partial,
                                false, false, true, 0x200000, 0x280000);
      hk_sync_pass_footprints_done(cmd);
      T("non-monotonic reverse scan still selects higher-seq r2 over trailing r1",
        cmd->sync.pass_tile_wait[HK_SYNC_VDM] == r2 &&
        cmd->sync.pass_att_wait == r2 &&
        cmd->sync.pass_tile_wait_frag == NULL);
      hk_sync_end_rendering(cmd, false);

      hk_sync_reset(cmd);
      T("hk_sync_reset restores monotonic=true after non-monotonic CB",
        cmd->sync_pass_records_monotonic && !cmd->sync_pass_has_cdm);
   }
}

static void
test_g18g_native_barrier_narrowing(void)
{
   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G18G, true);
   ((struct hk_device *)cmd->vk.base.device)->load_hazard_frag = true;
   T("G18G enables hk_sync_image_class()", hk_sync_image_class(cmd));

   /* Render 1 (attachment write only, no external memory write). */
   struct hk_cs *r1 = add(cmd, false);

   /* COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER | VERTEX_SHADER memory barrier
    * narrows vertex tiling away from r1 (r1 wrote only attachments) while
    * ordering r2's fragment stage after r1. */
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep, hk_sync_image_class(cmd));

   struct hk_cs *r2 = add(cmd, false);
   T("G18G COLOR_ATTACHMENT_OUTPUT -> VS|FS keeps r2 TA free of r1",
     r2->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   T("G18G COLOR_ATTACHMENT_OUTPUT -> VS|FS orders r2 fragment after r1",
     r2->sync.dep[HK_SYNC_VDM].cut == r1);
}

int
main(void)
{
   test_context = ralloc_context(NULL);
   test_classic_submission_order();
   if (!test_context)
      return EXIT_FAILURE;
   test_submit_stream_count();
   test_host_copy_tails();
   test_retired_history();
   test_precise_tile_evictions();
   test_direct_single_footprints();
   test_xfer_write_order();
   test_xfer_bounds_and_fast_reject();
   test_draw_indirect_scope();
   test_m5_as_update_barrier();
   test_barrier_chains_without_work();
   test_multiview_layer_preservation();
   test_compute_clear_layer_preservation();
   test_compute_clear_complete_writes();
   test_compute_clear_fill_streams();
   test_compute_clear_fill_layers();
   test_deferred_clear_fill();
   test_resume_after_compute_clear();
   test_loaded_color_preservation();
   test_history_tile_hazard_split();
   test_load_hazard_frag();
   test_pass_software_graphics_dependencies();
   test_image_barrier_vertex_class();
   test_discard_transition();
   test_discard_transition_carry();
   test_g17p_vertex_after_memory_writers();
   test_g17p_tiling_order();
   test_sibling_prefix();
   test_chain_first_skips_empty_buffers();
   test_timestamp_carrier_with_lowered_wait();
   test_repeated_recording();
   test_simultaneous_recording();
   test_rt_kernel_gate();
   test_timestamp_execution_scopes();
   test_timestamp_reused_compute();
   test_timestamp_top_in_pass();
   test_timestamp_leading_top();
   test_stamp_kind_isolation();
   test_cdm_overlap_splits();
   test_compute_self_cut();
   test_multi_channel_stamp();
   {
      /* A submission longer than the 16-bit barrier field: a wait on a
       * command past it is named by its ordinal (that command went in an
       * earlier ioctl). vkd3d-proton's test_resolve_image_exhaustive_descriptors
       * records 65536 resolves in one command list. */
      struct hk_queue *lq = new_queue(true);
      struct hk_cmd_buffer *lc = new_cmd();
      const unsigned n = 70000;
      for (unsigned k = 0; k < n; ++k)
         add(lc, true);
      hk_sync_barrier(lc, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      struct hk_cs *g = add(lc, false);
      T("long submission resolves", submit(lq, lc));
      T("far wait becomes an ordinal",
        g->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE && g->sync.resolved.prior[1] == n);
   }

   /* Each matching destination retains the exact old source prefix, including
    * reuse of a recording and independent physical destinations on the queue. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *d = add(b, false);
   T("first submit", submit(q, a));
   T("later graphics submit", submit(q, b));
   T("exact old compute prefix",
     d->sync.resolved.prior[1] == 1 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *i = add(c, true);
   T("unrelated compute submit", submit(q, c));
   T("unrelated compute no graphics dependency",
     i->sync.resolved.prior[0] == 0 && i->sync.resolved.barrier[0] == DRM_ASAHI_BARRIER_NONE);
   T("repeat recorded graphics", submit(q, b));
   T("repeat still names original1 not newer2",
     d->sync.resolved.prior[1] == 1 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   c = new_cmd();
   add(c, true);
   hk_sync_barrier(c, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("new tail submit", submit(q, c));
   T("repeat after new barrier", submit(q, b));
   T("new tail names compute3", d->sync.resolved.prior[1] == 3);
   struct hk_queue *isolated = new_queue(true);
   T("other queue same CB", submit(isolated, b));
   T("queue isolation no inherited dependency",
     d->sync.resolved.prior[1] == 0 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   T("original queue same CB again", submit(q, b));
   T("no baked queue-specific prior in recording", d->sync.resolved.prior[1] == 3);
   q = new_queue(true);
   a = new_cmd();
   b = new_cmd();
   c = new_cmd();
   add(a, false);
   hk_sync_barrier(b, HK_SYNC_GFX, HK_SYNC_COMPUTE);
   d = add(c, true);
   T("barrier-only source", submit(q, a));
   T("barrier-only submit", submit(q, b));
   T("barrier-only destination", submit(q, c));
   T("barrier-only prior render1",
     d->sync.resolved.prior[0] == 1 && d->sync.resolved.barrier[0] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   a = new_cmd();
   b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   d = add(b, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("same-submit", hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
   T("same-submit keeps relative1",
     d->sync.resolved.barrier[1] == 1 && d->sync.resolved.prior[1] == 0);
   q = new_queue(true);
   a = new_cmd();
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("empty source barrier", submit(q, a));
   b = new_cmd();
   d = add(b, false);
   T("empty source destination", submit(q, b));
   T("empty source no future dependency",
     d->sync.resolved.prior[1] == 0 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   T("synthetic SSTT only", hk_sync_resolve_submit(q, NULL, 0, true, false, 0, NULL));
   T("SSTT increments actual CDM ordinal",
     q->sync.submitted[1] == 1 && q->sync.last_absolute[1][1] == 1);
   a = new_cmd();
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("tail after SSTT", submit(q, a));
   b = new_cmd();
   d = add(b, false);
   T("destination after SSTT tail", submit(q, b));
   T("SSTT historical dependency1", d->sync.resolved.prior[1] == 1);
   q = new_queue(false);
   a = new_cmd();
   b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   d = add(b, false);
   T("legacy source", submit(q, a));
   T("legacy destination", submit(q, b));
   T("legacy unchanged no new history",
     d->sync.resolved.prior[1] == 0 && q->sync.submitted[1] == 0 &&
        d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   q->sync.submitted[1] = UINT64_MAX;
   a = new_cmd();
   d = add(a, true);
   d->sync.resolved.index = 73;
   T("ordinal overflow rejected", !submit(q, a));
   T("overflow no counter/stream mutation",
     q->sync.submitted[1] == UINT64_MAX && d->sync.resolved.index == 73);
   struct drm_asahi_cmd_render_with_prior r = {0};
   struct drm_asahi_cmd_header h = {.cmd_type = DRM_ASAHI_CMD_RENDER,
                                    .size = sizeof(r),
                                    .vdm_barrier = 2,
                                    .cdm_barrier = 5};
   uint64_t base[] = {10, 20};
   T("split rebase", hk_drm_rebase_prior(&h, &r, 3, 4, base, true));
   T("prior slice gets exact global12",
     h.vdm_barrier == DRM_ASAHI_BARRIER_NONE && r.prior_vdm == 12);
   T("same slice keeps relative1", h.cdm_barrier == 1 && r.prior_cdm == 0);
   h.vdm_barrier = 0;
   h.cdm_barrier = DRM_ASAHI_BARRIER_NONE;
   T("deliberate zero rebase", hk_drm_rebase_prior(&h, &r, 7, 8, base, true));
   T("deliberate zero preserved", h.vdm_barrier == 0 && r.prior_vdm == 12);
   struct drm_asahi_cmd_compute_with_prior co = {0};
   h = (struct drm_asahi_cmd_header){.cmd_type = DRM_ASAHI_CMD_COMPUTE,
                                     .size = sizeof(co),
                                     .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
                                     .cdm_barrier = 1};
   T("compute split layout", hk_drm_rebase_prior(&h, &co, 0, 1, base, true));
   T("compute prior21 scs remains zero",
     co.prior_cdm == 21 && co.scs_layout == 0 &&
        h.cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   h.cdm_barrier = 1;
   base[1] = UINT64_MAX;
   struct drm_asahi_cmd_header before = h;
   T("split overflow rejected",
     !hk_drm_rebase_prior(&h, &co, 0, 1, base, true));
   T("split overflow no header mutation", !memcmp(&h, &before, sizeof(h)));
   h.size = 64;
   h.cdm_barrier = 1;
   base[1] = 20;
   T("legacy split", hk_drm_rebase_prior(&h, &co, 0, 1, base, false));
   T("legacy split old zero", h.cdm_barrier == 0);

   /* CDM 65536 is last in the slice after 65472 CDMs. An absolute
    * dependency on another CDM in that slice must become local. */
   const uint64_t zero_base[2] = {0, 0};
   const unsigned slice_base = 65472;
   const uint64_t in_slice_priors[] = {65535, 65500};
   h.size = sizeof(co);
   h.vdm_barrier = DRM_ASAHI_BARRIER_NONE;
   for (unsigned i = 0; i < ARRAY_SIZE(in_slice_priors); ++i) {
      h.cdm_barrier = i == 0 ? DRM_ASAHI_BARRIER_NONE : slice_base + 10;
      co.prior_cdm = in_slice_priors[i];
      T("in-slice absolute CDM dependency rebases",
        hk_drm_rebase_prior(&h, &co, 0, slice_base, zero_base, true));
      T("in-slice absolute CDM dependency folds into local barrier",
        h.cdm_barrier == in_slice_priors[i] - slice_base &&
        co.prior_cdm == slice_base);
   }

   /* Sparse maintenance contributes exactly one hardware ordinal before app
    * streams. */
   q = new_queue(true);
   a = new_cmd();
   d = add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cmd_buffer *single[] = {a};
   T("SSTT plus application",
     hk_sync_resolve_submit(q, single, 1, true, false, 0, NULL));
   T("SSTT plus app counters", q->sync.submitted[1] == 2 &&
                                  d->sync.resolved.index == 2 &&
                                  d->sync.resolved.barrier[1] == 1);
   b = new_cmd();
   d = add(b, false);
   T("SSTT app later destination", submit(q, b));
   T("SSTT app exact prefix2", d->sync.resolved.prior[1] == 2);
   /* A later barrier-only buffer with both source kinds keeps distinct engine
    * ordinals. */
   q = new_queue(true);
   a = new_cmd();
   add(a, true);
   add(a, false);
   T("both engine sources", submit(q, a));
   b = new_cmd();
   hk_sync_barrier(b, HK_SYNC_ALL, HK_SYNC_ALL);
   T("all-kind standalone barrier", submit(q, b));
   c = new_cmd();
   d = add(c, true);
   T("all-kind destination", submit(q, c));
   T("VDM CDM order",
     d->sync.resolved.prior[HK_SYNC_VDM] == 1 && d->sync.resolved.prior[HK_SYNC_CDM] == 1);
   /* A submission past the 16-bit relative fields resolves (far waits become
    * ordinals) and the queue counts every command. */
   q = new_queue(true);
   a = new_cmd();
   for (unsigned n = 0; n < 65535; n++)
      add(a, true);
   T("relative overflow resolves", submit(q, a));
   T("relative overflow counted", q->sync.submitted[1] == 65535);
   /* Legacy packet prefixes retain all original bytes, extensions are omitted.
    */
   struct drm_asahi_cmd_render lr;
   memset(&lr, 0xa5, sizeof(lr));
   struct drm_asahi_cmd_render_with_prior er = {.legacy = lr,
                                                .prior_vdm = 17,
                                                .prior_cdm = 29};
   T("legacy render bytes", memcmp(&lr, &er, sizeof(lr)) == 0);
   struct drm_asahi_cmd_compute lc;
   memset(&lc, 0x5a, sizeof(lc));
   struct drm_asahi_cmd_compute_with_prior ec = {.legacy = lc,
                                                 .prior_vdm = 17,
                                                 .prior_cdm = 29};
   T("legacy compute bytes", memcmp(&lc, &ec, sizeof(lc)) == 0);
   /* Do not merge a later independent compute stream into an earlier compute
    * stream that a subsequent graphics pass waits on (e.g. AS build after
    * deform ahead of a G-buffer pass). */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;
      struct hk_cs *deform = add(m, true);
      deform->stats.cmds = 1;
      struct hk_cs *as_build = add(m, true);
      as_build->stats.cmds = 1;
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      render->sync.dep[HK_SYNC_CDM].cut = deform;
      T("merge delays when later render waits on earlier compute",
        hk_sync_merge_delays(m, deform, as_build));
      render->sync.dep[HK_SYNC_CDM].cut = NULL;
      render->sync.dep_ta[HK_SYNC_CDM].cut = deform;
      T("merge delays when later render TA waits on earlier compute",
        hk_sync_merge_delays(m, deform, as_build));
      render->sync.dep_ta[HK_SYNC_CDM].cut = NULL;
      T("merge allowed when later render does not wait on earlier compute",
        !hk_sync_merge_delays(m, deform, as_build));
   }
   /* Full M5 deform -> AS build -> G-buffer -> RT sequence:
    * hk_sync_end_cs_if_gfx_waits() splits the deform stream before the build
    * and cmd->sync.as_build keeps internal DRAW_INDIRECT build barriers from
    * ordering the G-buffer render pass behind the AS build. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      struct hk_cs *deform = add(m, true);
      m->current_cs.cs = deform;
      deform->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                           VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));

      hk_sync_end_cs_if_gfx_waits(m);
      T("M5 AS build splits compute stream waited on by graphics",
        m->current_cs.cs == NULL);

      const bool was_as_build = m->sync.as_build;
      m->sync.as_build = true;
      struct hk_cs *as_build = add(m, true);
      m->current_cs.cs = as_build;
      as_build->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      m->sync.as_build = was_as_build;

      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));

      hk_sync_begin_rendering(m, false);
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      hk_sync_end_rendering(m, false);

      T("G-buffer render waits on deform only, overlapping M5 AS build",
        render->sync.dep[HK_SYNC_CDM].cut == deform &&
           render->sync.dep_ta[HK_SYNC_CDM].cut == deform);
      T("merge keeps deform separate from M5 AS build",
        hk_sync_merge_delays(m, deform, as_build));

      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      struct hk_cs *rt = add(m, true);
      T("post-render RT dispatch waits on both render and M5 AS build",
        rt->sync.dep[HK_SYNC_VDM].cut == render &&
           rt->sync.dep[HK_SYNC_CDM].cut == as_build);
   }
   /* Deferred clear flushed before an M5 AS build: flushing before
    * hk_sync_end_cs_if_gfx_waits() and cmd->sync.as_build keeps the clear's
    * graphics barrier intact so a later render pass waits on the clear stream
    * while still overlapping the AS build. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      /* Flush a deferred clear before the split: emits a compute fill and a
       * graphics-visible barrier while cmd->sync.as_build is still false. */
      hk_sync_xfer_begin(m);
      struct hk_cs *clear = add(m, true);
      m->current_cs.cs = clear;
      clear->stats.cmds = 1;
      hk_sync_xfer_end(m);
      hk_sync_barrier(m, HK_SYNC_XFER, HK_SYNC_ALL);

      hk_sync_end_cs_if_gfx_waits(m);
      T("deferred clear before AS build splits into its own stream",
        m->current_cs.cs == NULL);

      const bool was_as_build = m->sync.as_build;
      m->sync.as_build = true;
      struct hk_cs *as_build = add(m, true);
      m->current_cs.cs = as_build;
      as_build->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      m->sync.as_build = was_as_build;

      hk_sync_begin_rendering(m, false);
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      hk_sync_end_rendering(m, false);

      T("render after deferred clear + AS build waits on clear only",
        render->sync.dep[HK_SYNC_CDM].cut == clear &&
           render->sync.dep_ta[HK_SYNC_CDM].cut == clear);
      T("merge keeps deferred clear separate from AS build",
        hk_sync_merge_delays(m, clear, as_build));
   }
   /* A run of acceleration-structure builds with an application barrier into
    * every stage after each, as for one build per bottom-level structure:
    * the stream that ends with the previous build stays open, so the run
    * shares one stream. Other compute work after a build still splits. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      struct hk_cs *builds = add(m, true);
      m->current_cs.cs = builds;
      builds->stats.cmds = 3;
      hk_sync_note_as_build_end(m);
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));

      hk_sync_end_cs_if_gfx_waits(m);
      T("AS build right after a build keeps the build stream open",
        m->current_cs.cs == builds);

      builds->stats.cmds = 6;
      hk_sync_note_as_build_end(m);
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
      /* An application dispatch after the build. */
      builds->stats.cmds = 7;
      hk_sync_end_cs_if_gfx_waits(m);
      T("AS build after other compute work splits the stream",
        m->current_cs.cs == NULL);
   }
   /* hk_sync_resolve_submit_ex() tail_raised_out and barrier-free empty CBs. */
   {
      struct hk_queue *eq = new_queue(true);
      struct hk_cmd_buffer *empty = new_cmd();
      T("barrier-free empty CB has epoch 0", empty->sync.epoch == 0);
      bool tail_raised = true;
      T("empty CB on idle queue",
        hk_sync_resolve_submit_ex(eq, &empty, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Barrier-only CB on idle queue cannot raise tail from 0. */
      struct hk_cmd_buffer *bar = new_cmd();
      hk_sync_barrier(bar, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      T("barrier-only CB sets epoch", bar->sync.epoch != 0);
      tail_raised = true;
      T("barrier-only CB on idle queue does not raise tail",
        hk_sync_resolve_submit_ex(eq, &bar, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Non-empty render without trailing barrier does not raise tail. */
      struct hk_cmd_buffer *src = new_cmd();
      add(src, false);
      tail_raised = true;
      T("render without barrier does not raise tail",
        hk_sync_resolve_submit_ex(eq, &src, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Barrier-free empty CB after render does not change tail or ordinals. */
      uint64_t tail_before[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
      memcpy(tail_before, eq->sync.tail, sizeof(tail_before));
      tail_raised = true;
      T("barrier-free empty CB after render leaves tail unchanged",
        hk_sync_resolve_submit_ex(eq, &empty, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised &&
           memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) == 0 &&
           eq->sync.submitted[HK_SYNC_VDM] == 1 &&
           eq->sync.submitted[HK_SYNC_CDM] == 0);

      /* A barrier into compute shaders alone orders later dispatches, not a
       * later leading top-of-pipe timestamp: the queue tail rises, the
       * stamp's part of it does not. */
      tail_raised = true;
      T("compute-destination barrier after render does not raise the stamp tail",
        hk_sync_resolve_submit_ex(eq, &bar, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised &&
           memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) != 0);

      /* A TOP_OF_PIPE destination holds the stamp: raised once, not on
       * repeat. */
      struct hk_cmd_buffer *top = new_cmd();
      hk_sync_barrier(top, HK_SYNC_GFX,
                      hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT));
      tail_raised = false;
      T("top-of-pipe-destination barrier-only CB after render raises tail",
        hk_sync_resolve_submit_ex(eq, &top, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);
      tail_raised = true;
      T("repeated barrier-only CB with no new work does not raise tail again",
        hk_sync_resolve_submit_ex(eq, &top, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Back-to-back verified dispatches (GPUBench query kind=timestamp
       * --verify): every command buffer makes its dispatch wait for the
       * earlier one, ALL_COMMANDS into COMPUTE_SHADER. The compute tail
       * rises with each submission; the stamp's does not. */
      for (unsigned i = 0; i < 3; ++i) {
         struct hk_cmd_buffer *disp = new_cmd();
         hk_sync_barrier(disp,
                         hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
         add(disp, true);
         memcpy(tail_before, eq->sync.tail, sizeof(tail_before));
         tail_raised = true;
         T("dispatch after a compute-only barrier does not raise the stamp tail",
           hk_sync_resolve_submit_ex(eq, &disp, 1, false, false, 0, NULL,
                                     &tail_raised) &&
              !tail_raised &&
              (i == 0 ||
               memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) != 0));
      }

      /* The same dispatches behind an ALL_COMMANDS destination raise it. */
      struct hk_cmd_buffer *all = new_cmd();
      hk_sync_barrier(all, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                      hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
      add(all, true);
      tail_raised = false;
      T("dispatch after an all-commands barrier raises the stamp tail",
        hk_sync_resolve_submit_ex(eq, &all, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);

      /* So does a TOP_OF_PIPE image barrier, whose graphics class becomes the
       * fragment and image-reading classes (brl_sync_image_barrier_kinds()). */
      const VkImageMemoryBarrier2 image_top = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      };
      uint16_t image_src = 0, image_dst = 0;
      brl_sync_image_barrier_kinds(&image_top, true, &image_src, &image_dst);
      T("top-of-pipe image barrier keeps compute and transfer classes",
        !(image_dst & HK_SYNC_GFX) &&
           (image_dst & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) ==
              (HK_SYNC_COMPUTE | HK_SYNC_XFER));
      struct hk_cmd_buffer *img = new_cmd();
      add(img, true);
      hk_sync_barrier(img, image_src, image_dst);
      tail_raised = false;
      T("compute with a trailing top-of-pipe image barrier raises the stamp tail",
        hk_sync_resolve_submit_ex(eq, &img, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);

      /* A barrier into graphics stages alone does not. */
      struct hk_cmd_buffer *src2 = new_cmd();
      add(src2, true);
      hk_sync_barrier(src2, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      tail_raised = true;
      T("compute with a trailing graphics-only barrier does not raise the stamp tail",
        hk_sync_resolve_submit_ex(eq, &src2, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Legacy queue (exact_prior == false) never sets tail_raised. */
      struct hk_queue *lq = new_queue(false);
      tail_raised = true;
      T("legacy queue never raises exact tail",
        hk_sync_resolve_submit_ex(lq, &src2, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);
   }
   /* ta_carry == carry dedup keeps identical TA fields on compute and split
    * fields on fragment-only graphics barriers. */
   {
      struct hk_queue *tq = new_queue(true);
      struct hk_cmd_buffer *s0 = new_cmd();
      add(s0, false);
      hk_sync_barrier(s0, HK_SYNC_GFX, HK_SYNC_COMPUTE | HK_SYNC_GFX_FRAG);
      T("ta dedup setup submit", submit(tq, s0));

      struct hk_cmd_buffer *s1 = new_cmd();
      struct hk_cs *cs_cdm = add(s1, true);
      struct hk_cs *cs_vdm = add(s1, false);
      T("ta dedup consumer submit", submit(tq, s1));
      T("compute dedup matches main and TA fields",
        cs_cdm->sync.resolved.prior[HK_SYNC_VDM] == 1 &&
           cs_cdm->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
           cs_cdm->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           cs_cdm->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("render fragment-only barrier still splits TA",
        cs_vdm->sync.resolved.prior[HK_SYNC_VDM] == 1 &&
           cs_vdm->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 && cs_vdm->sync.resolved.ta_split);
   }
   /* hk_queue_note_signalled() advances monotonically without regressing. */
   {
      struct hk_queue *mq = new_queue(true);
      mq->drm.signalled_value = 0;
      hk_queue_note_signalled(mq, 5);
      T("signalled_value advances from 0 to 5",
        p_atomic_read(&mq->drm.signalled_value) == 5);
      hk_queue_note_signalled(mq, 12);
      T("signalled_value advances from 5 to 12",
        p_atomic_read(&mq->drm.signalled_value) == 12);
      hk_queue_note_signalled(mq, 7);
      T("signalled_value ignores lower point",
        p_atomic_read(&mq->drm.signalled_value) == 12);
      hk_queue_note_signalled(mq, 12);
      T("signalled_value ignores equal point",
        p_atomic_read(&mq->drm.signalled_value) == 12);
   }
   /* Same-queue semaphore waits (hk_gpu_waits.h): a wait floor makes every
    * command of the submission wait through the signalling submission's
    * ordinals, on both subqueues, whatever its own dependencies; it never
    * lowers a later in-submission wait, applies to a deferred host flush,
    * and is not carried to the next submission. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *first = new_cmd();
      add(first, false);
      add(first, true);
      add(first, false);
      T("floor: producer resolves", submit(q, first));
      T("floor: producer ordinals",
        q->sync.submitted[HK_SYNC_VDM] == 2 && q->sync.submitted[HK_SYNC_CDM] == 1);
      const uint64_t floor_vdm = q->sync.submitted[HK_SYNC_VDM];
      const uint64_t floor_cdm = q->sync.submitted[HK_SYNC_CDM];

      struct hk_cmd_buffer *mid = new_cmd();
      add(mid, true);
      T("floor: middle resolves", submit(q, mid));

      struct hk_cmd_buffer *c = new_cmd();
      struct hk_cs *r = add(c, false);
      struct hk_cs *k = add(c, true);
      hk_sync_barrier(c, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      struct hk_cs *r2 = add(c, false);
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: consumer resolves", submit(q, c));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));

      T("floor: render waits through the producer",
        r->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        r->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm &&
        r->sync.resolved.prior_ta[HK_SYNC_VDM] >= floor_vdm &&
        r->sync.resolved.prior_ta[HK_SYNC_CDM] >= floor_cdm);
      T("floor: compute waits through the producer",
        k->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        k->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm);
      T("floor: in-submission wait kept",
        r2->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r2->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm);

      /* A render that samples images in its vertex half takes a vertex
       * prefix from the image bloom alone; the floor still applies to it. */
      struct hk_cmd_buffer *vi = new_cmd();
      struct hk_cs *v = add(vi, false);
      hk_sync_vertex_images_bloom(vi, v, 1);
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: vertex-image consumer resolves", submit(q, vi));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));
      T("floor: vertex-image render waits through the producer in both halves",
        v->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        v->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm &&
        v->sync.resolved.prior_ta[HK_SYNC_VDM] >= floor_vdm &&
        v->sync.resolved.prior_ta[HK_SYNC_CDM] >= floor_cdm);

      /* Deferred host flush on a barrier-only submission also respects
       * wait_floor when no stream ran on either subqueue. */
      uint16_t fb[HK_SYNC_NUM_SQ];
      uint64_t fp[HK_SYNC_NUM_SQ];
      const uint32_t zero_count[HK_SYNC_NUM_SQ] = {0, 0};
      const uint64_t base_now[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: host flush prefix resolves",
        hk_sync_host_flush_prefix(&q->sync, 0, base_now, zero_count, fb, fp));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));
      T("floor: host flush respects wait_floor",
        fb[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        fb[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        fp[HK_SYNC_VDM] >= floor_vdm && fp[HK_SYNC_CDM] >= floor_cdm);

      struct hk_cmd_buffer *next = new_cmd();
      struct hk_cs *n = add(next, true);
      T("floor: next resolves", submit(q, next));
      T("floor: not carried to the next submission",
        n->sync.resolved.prior[HK_SYNC_VDM] == 0 && n->sync.resolved.prior[HK_SYNC_CDM] == 0 &&
        n->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        n->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
   }
   test_depth_only_pre_graphics();
   test_vertex_image_bloom();
   test_vertex_image_excl();
   test_evicted_footprint_subqueues();
   /* Forgetting a singleton render pass (such as an absorbed deferred-clear
    * VDM render) drops its pass footprint instead of rebinding it to an
    * earlier unrelated render on the subqueue. */
   {
      const void *img_a = (const void *)0x1111;
      const void *img_b = (const void *)0x2222;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *pass_a = render_pass(cmd, img_a, 1, false);
      struct hk_cs *clear_b = render_pass(cmd, img_b, 1, false);
      hk_sync_forget_stream(cmd, clear_b);
      list_del(&clear_b->node);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, img_b, 0, 0, 1, 32, 32,
                             (VkRect2D){{0, 0}, {32, 32}}, false, true);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *draw_b = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("forgotten singleton clear leaves no false dependency on earlier pass",
        draw_b->sync.dep[HK_SYNC_VDM].cut == NULL &&
           draw_b->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
           pass_a->sync.seq != 0);
   }
   /* Retired exact prior pruning drops completed VDM/CDM ordinals while
    * preserving unretired dependencies and FRAGMENT_BARRIERS ta_split. */
   {
      struct hk_queue *rq = new_queue(true);
      /* Submit 1 (point 10): HK_SYNC_GFX_MEM render (ord 1) + barrier. */
      rq->drm.timeline_value = 10;
      struct hk_cmd_buffer *s1 = new_cmd();
      struct hk_cs *r_mem = add(s1, false);
      hk_sync_note_memory_write(s1, r_mem);
      hk_sync_barrier(s1, HK_SYNC_ALL, HK_SYNC_ALL);
      T("retired-prior setup s1",
        hk_sync_resolve_submit(rq, &s1, 1, false, false, 0, NULL));
      T("retired-prior reports unretired priors after s1",
        hk_sync_submit_has_unretired_priors(rq));

      /* Submit 2 (point 11): plain render (ord 2) + fragment-only barrier,
       * while point 10 is still in flight (completed = 0). */
      rq->drm.timeline_value = 11;
      struct hk_cmd_buffer *s2 = new_cmd();
      struct hk_cs *r2 = add(s2, false);
      hk_sync_barrier(s2, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      T("retired-prior s2 unretired",
        hk_sync_resolve_submit(rq, &s2, 1, false, false, 0, NULL));
      T("retired-prior keeps unretired GFX_MEM prior_ta",
        r2->sync.resolved.prior[HK_SYNC_VDM] == 1 && r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 1);

      /* Submit 3 (point 12): point 10 has retired (completed = 10), point 11
       * is still live -> prior_ta[VDM] (1) prunes to 0 while prior[VDM] (2)
       * stays live with ta_split=true! */
      rq->drm.timeline_value = 12;
      struct hk_cmd_buffer *s3 = new_cmd();
      struct hk_cs *r3 = add(s3, false);
      T("retired-prior s3 partial retirement",
        hk_sync_resolve_submit(rq, &s3, 1, false, false, 10, NULL));
      T("retired-prior prunes retired prior_ta while keeping live fragment prior",
        r3->sync.resolved.prior[HK_SYNC_VDM] == 2 && r3->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
           r3->sync.resolved.ta_split);

      /* Submit 4 (point 13): everything through point 12 has retired -> both
       * prior and prior_ta prune to 0 and ta_split clears. */
      rq->drm.timeline_value = 13;
      struct hk_cmd_buffer *s4 = new_cmd();
      struct hk_cs *r4 = add(s4, false);
      T("retired-prior s4 full retirement",
        hk_sync_resolve_submit(rq, &s4, 1, false, false, 12, NULL));
      T("retired-prior clears both priors and ta_split when all retired",
        r4->sync.resolved.prior[HK_SYNC_VDM] == 0 && r4->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
           !r4->sync.resolved.ta_split);

      /* Independent submit with no tail, no wait_floor, no host_flush, and no
       * cross-submit prior dependency does not need a syncobj query to prune. */
      struct hk_queue *nq = new_queue(true);
      nq->drm.timeline_value = 20;
      struct hk_cmd_buffer *ind1 = new_cmd();
      add(ind1, true);
      T("prior-prune setup ind1",
        hk_sync_resolve_submit(nq, &ind1, 1, false, false, 0, NULL));
      struct hk_cmd_buffer *ind2 = new_cmd();
      add(ind2, true);
      const uint64_t zero_floor[HK_SYNC_NUM_SQ] = {0, 0};
      const uint64_t live_floor[HK_SYNC_NUM_SQ] = {0, 1};
      T("prior-prune skips query for independent compute submit",
        hk_sync_submit_has_unretired_priors(nq) &&
           !hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, false));
      T("prior-prune requests query when host_flush is set",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, true));
      T("prior-prune requests query when wait_floor is live",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, live_floor, false));

      struct hk_cmd_buffer *bar = new_cmd();
      hk_sync_barrier(bar, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      add(bar, true);
      T("prior-prune requests query when submit has cross-submit dep",
        hk_sync_submit_needs_prior_prune(nq, &bar, 1, zero_floor, false));

      nq->drm.timeline_value = 21;
      struct hk_cmd_buffer *tail_cb = new_cmd();
      add(tail_cb, true);
      hk_sync_barrier(tail_cb, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      T("prior-prune setup tail_cb",
        hk_sync_resolve_submit(nq, &tail_cb, 1, false, false, 0, NULL));
      T("prior-prune requests query when queue tail is live",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, false));
   }
   /* Bounded live recent tile-hazard fast path (<= 16 live entries),
    * spill-to-hash (> 16 live entries), and non-monotonic fallback all detect
    * the exact same cross-submission tile hazards. */
   {
      const void *img_hit = (const void *)0xdead0100;
      const void *img_other = (const void *)0xdead0200;
      struct hk_queue *tq = new_queue(true);
      tq->sync.precise_tile_evictions = true;
      tq->sync.direct_single_footprints = true;

      /* Seed 30 retired submits so recent[] has stale history ahead of live. */
      for (unsigned i = 0; i < 30; ++i) {
         tq->drm.timeline_value = 10 + i;
         struct hk_cmd_buffer *c = new_cmd();
         render_pass(c, (const void *)(uintptr_t)(0x40000 + i * 0x100), 1, true);
         T("recent-fast seed", hk_sync_resolve_submit(tq, &c, 1, false, false, 0, NULL));
      }

      /* 11 live preserving footprints (<= 16 -> live_recent fast path). */
      tq->drm.timeline_value = 40;
      struct hk_cmd_buffer *live11 = new_cmd();
      render_pass(live11, img_hit, 1, true);
      for (unsigned i = 0; i < 10; ++i)
         render_pass(live11, (const void *)(uintptr_t)(0x50000 + i * 0x100), 1, true);
      T("recent-fast live11",
        hk_sync_resolve_submit(tq, &live11, 1, false, false, 39, NULL));
      const uint64_t expected_ord = tq->sync.submitted[HK_SYNC_VDM];

      /* Matching footprint at completed=39 hits live_recent fast path. */
      tq->drm.timeline_value = 41;
      struct hk_cmd_buffer *probe_hit = new_cmd();
      struct hk_cs *ph = render_pass(probe_hit, img_hit, 1, true);
      T("recent-fast probe hit",
        hk_sync_resolve_submit(tq, &probe_hit, 1, false, false, 39, NULL));
      T("recent-fast detects live conflict",
        ph->sync.resolved.prior[HK_SYNC_VDM] == expected_ord);

      /* Non-matching footprint at completed=39 sees no conflict. */
      tq->drm.timeline_value = 42;
      struct hk_cmd_buffer *probe_miss = new_cmd();
      struct hk_cs *pm = render_pass(probe_miss, img_other, 1, true);
      T("recent-fast probe miss",
        hk_sync_resolve_submit(tq, &probe_miss, 1, false, false, 39, NULL));
      T("recent-fast ignores disjoint image",
        pm->sync.resolved.prior[HK_SYNC_VDM] == 0);

      /* Exceed 16 live footprints (> 16 -> hash table spill) and verify hit. */
      tq->drm.timeline_value = 43;
      struct hk_cmd_buffer *live20 = new_cmd();
      for (unsigned i = 0; i < 20; ++i)
         render_pass(live20, (const void *)(uintptr_t)(0x60000 + i * 0x100), 1, true);
      T("recent-fast live20",
        hk_sync_resolve_submit(tq, &live20, 1, false, false, 39, NULL));
      const uint64_t expected_ord2 = tq->sync.submitted[HK_SYNC_VDM];

      tq->drm.timeline_value = 44;
      struct hk_cmd_buffer *probe_spill = new_cmd();
      struct hk_cs *ps = render_pass(probe_spill, img_hit, 1, true);
      T("recent-fast spill probe",
        hk_sync_resolve_submit(tq, &probe_spill, 1, false, false, 39, NULL));
      T("recent-fast spill detects conflict",
        ps->sync.resolved.prior[HK_SYNC_VDM] == expected_ord2);

      /* Non-monotonic timeline point falls back to full scan safely. */
      tq->drm.timeline_value = 41;
      struct hk_cmd_buffer *nonmono = new_cmd();
      render_pass(nonmono, img_other, 1, true);
      T("recent-fast non-monotonic submit",
        hk_sync_resolve_submit(tq, &nonmono, 1, false, false, 39, NULL));
      T("recent-fast records non-monotonic flag", tq->sync.recent_non_monotonic);

      tq->drm.timeline_value = 45;
      struct hk_cmd_buffer *probe_nm = new_cmd();
      struct hk_cs *pnm = render_pass(probe_nm, img_other, 1, true);
      T("recent-fast non-monotonic probe",
        hk_sync_resolve_submit(tq, &probe_nm, 1, false, false, 40, NULL));
      T("recent-fast non-monotonic detects conflict",
        pnm->sync.resolved.prior[HK_SYNC_VDM] > 0);
   }
   {
      /* Serialized AGX2 queue with stage_overlap: fragment-only end-of-render
       * and fragment-only pipeline barriers keep the next render's tiling half
       * free of render-subqueue dependencies (so DRM_ASAHI_RENDER_FRAGMENT_BARRIERS
       * fires), while a vertex-destination barrier still blocks tiling. */
      struct hk_queue *sq = new_queue(false);
      sq->sync.serialize = true;
      sq->sync.stage_overlap = true;

      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *r0 = add(cmd, false);
      (void)r0;
      /* End-of-render implicit fragment ordering (hk_cmd_draw.c). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      /* Fragment-only application barrier (e.g. COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      struct hk_cs *r1 = add(cmd, false);
      /* Vertex-reading application barrier (e.g. COLOR_ATTACHMENT_OUTPUT -> VERTEX_SHADER). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cs *r2 = add(cmd, false);

      T("agx2 stage_overlap resolve",
        hk_sync_resolve_submit(sq, &cmd, 1, false, false, 0, NULL));
      T("agx2 stage_overlap r1 keeps fragment dep on r0",
        r1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      T("agx2 stage_overlap r1 tiling stays clear for fragment barriers",
        r1->sync.resolved.ta_split &&
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      T("agx2 stage_overlap r2 vertex barrier blocks tiling",
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == 2);

      /* An uncompleted semaphore wait reaching vertex/transfer stages must
       * keep the first render's barrier on the vertex half (issue #2370),
       * while a second render in the same submission or a fragment-only wait
       * (e.g. COLOR_ATTACHMENT_OUTPUT swapchain acquire) may still overlap. */
      T("agx2 stage_overlap allows overlap without vertex wait",
        hk_drm_stage_overlap_fragment_barriers(
           true, false, 0, false, DRM_ASAHI_BARRIER_NONE, 0,
           DRM_ASAHI_BARRIER_NONE, 0));
      T("agx2 stage_overlap blocks first render on vertex-reaching wait",
        !hk_drm_stage_overlap_fragment_barriers(
           true, true, 0, false, DRM_ASAHI_BARRIER_NONE, 0,
           DRM_ASAHI_BARRIER_NONE, 0));
      T("agx2 stage_overlap blocks split first render on vertex-reaching wait",
        !hk_drm_stage_overlap_fragment_barriers(
           true, true, 0, true, 0, 0, DRM_ASAHI_BARRIER_NONE, 0));
      T("agx2 stage_overlap allows second render after first waited",
        hk_drm_stage_overlap_fragment_barriers(
           true, true, 1, true, 1, 0, DRM_ASAHI_BARRIER_NONE, 0));
      T("agx2 stage_overlap vertex wait stage classification",
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) != 0 &&
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) != 0 &&
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) != 0 &&
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_TRANSFER_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) != 0 &&
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) == 0 &&
        (hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) &
         (HK_SYNC_GFX | HK_SYNC_XFER)) == 0);

      /* AGX2 serialized stage_overlap with per-slot geometry heap ring:
       * heap resets are never deferred on serialized queues, same-slot reuse
       * raises both fragment and TA barriers (within and across submits), and
       * distinct slots do not falsely serialize TA. */
      struct hk_queue *shq = new_queue(false);
      shq->sync.serialize = true;
      shq->sync.stage_overlap = true;

      struct hk_cmd_buffer *hc = new_cmd();
      hk_sync_begin_rendering(hc, false);
      struct hk_cs *hr0 = test_alloc(sizeof(*hr0));
      hr0->type = HK_CS_VDM;
      list_addtail(&hr0->node, &hc->control_streams);
      hk_sync_stream_created(hc, hr0, &hc->current_cs.gfx, false);
      hc->current_cs.gfx = hr0;
      hk_sync_heap_slot_used(hc, 0);
      hc->sync.heap_reset_recording = true;
      struct hk_cs *rst0 = test_alloc(sizeof(*rst0));
      rst0->type = HK_CS_CDM;
      list_addtail(&rst0->node, &hc->control_streams);
      hk_sync_stream_created(hc, rst0, &hc->current_cs.post_gfx, true);
      hc->sync.heap_reset_recording = false;
      rst0->stats.cmds = 1;
      hk_sync_end_rendering(hc, false);
      hc->current_cs.gfx = NULL;
      hc->current_cs.post_gfx = NULL;
      hk_sync_barrier(hc, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

      /* Second pass uses slot 1 (disjoint from slot 0). */
      hk_sync_begin_rendering(hc, false);
      struct hk_cs *hr1 = test_alloc(sizeof(*hr1));
      hr1->type = HK_CS_VDM;
      list_addtail(&hr1->node, &hc->control_streams);
      hk_sync_stream_created(hc, hr1, &hc->current_cs.gfx, false);
      hc->current_cs.gfx = hr1;
      hk_sync_heap_slot_used(hc, 1);
      hc->sync.heap_reset_recording = true;
      struct hk_cs *rst1 = test_alloc(sizeof(*rst1));
      rst1->type = HK_CS_CDM;
      list_addtail(&rst1->node, &hc->control_streams);
      hk_sync_stream_created(hc, rst1, &hc->current_cs.post_gfx, true);
      hc->sync.heap_reset_recording = false;
      rst1->stats.cmds = 1;
      hk_sync_end_rendering(hc, false);
      hc->current_cs.gfx = NULL;
      hc->current_cs.post_gfx = NULL;
      hk_sync_barrier(hc, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

      /* Third pass reuses slot 0 in the same submit -> must block TA on rst0. */
      hk_sync_begin_rendering(hc, false);
      struct hk_cs *hr2 = test_alloc(sizeof(*hr2));
      hr2->type = HK_CS_VDM;
      list_addtail(&hr2->node, &hc->control_streams);
      hk_sync_stream_created(hc, hr2, &hc->current_cs.gfx, false);
      hc->current_cs.gfx = hr2;
      hk_sync_heap_slot_used(hc, 0);
      hk_sync_end_rendering(hc, false);
      hc->current_cs.gfx = NULL;

      T("agx2 serialized heap reset is never deferred",
        !hk_sync_cs_is_deferrable_heap_reset(shq, rst0));
      T("agx2 stage_overlap heap ring submit 1 resolves",
        hk_sync_resolve_submit(shq, &hc, 1, false, false, 0, NULL));
      T("agx2 stage_overlap disjoint slot 1 keeps TA clear of slot 0",
        hr1->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        hr1->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      T("agx2 stage_overlap same-submit slot 0 reuse blocks TA on slot 0 reset",
        hr2->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1 &&
        hr2->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

      /* Next submit reusing slot 1 must block TA on prior submit via heap_slot_ever. */
      struct hk_cmd_buffer *hc2 = new_cmd();
      hk_sync_begin_rendering(hc2, false);
      struct hk_cs *hr3 = test_alloc(sizeof(*hr3));
      hr3->type = HK_CS_VDM;
      list_addtail(&hr3->node, &hc2->control_streams);
      hk_sync_stream_created(hc2, hr3, &hc2->current_cs.gfx, false);
      hc2->current_cs.gfx = hr3;
      hk_sync_heap_slot_used(hc2, 1);
      hk_sync_end_rendering(hc2, false);
      hc2->current_cs.gfx = NULL;
      T("agx2 stage_overlap heap ring submit 2 resolves",
        hk_sync_resolve_submit(shq, &hc2, 1, false, false, 0, NULL));
      T("agx2 stage_overlap cross-submit slot 1 reuse blocks TA via heap_slot_ever",
        hr3->sync.resolved.barrier_ta[HK_SYNC_VDM] == 0 &&
        hr3->sync.resolved.barrier_ta[HK_SYNC_CDM] == 0);
   }
   {
      /* Per-slot sync_undo rollback restores hk_sync_queue byte-for-byte
       * across inline ring writes with wraparound, inline-cap overflow
       * fallback, non-monotonic retired-ring pops, and scalar mutations. */
      struct hk_queue *uq = new_queue(true);
      uq->sync.precise_tile_evictions = true;
      uq->sync.direct_single_footprints = true;

      /* Pre-fill all three rings so recent[] is 2 slots shy of wrapping. */
      for (unsigned i = 0; i < HK_SYNC_RECENT_FOOTPRINTS - 2; ++i) {
         uq->drm.timeline_value = 10 + i;
         struct hk_cmd_buffer *c = new_cmd();
         render_pass(c, (const void *)(uintptr_t)(0x80000 + i * 0x100), 1,
                     (i & 3) == 0);
         T("undo seed",
           hk_sync_resolve_submit(uq, &c, 1, false, false, 0, NULL));
      }

      /* 1. Inline undo log across recent[] wraparound + host flush + ta_cover. */
      struct hk_sync_queue before;
      memcpy(&before, &uq->sync, sizeof(before));
      T("undo detached before submit", uq->sync.undo == NULL);

      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 400;
      struct hk_cmd_buffer *small = new_cmd();
      for (unsigned i = 0; i < 4; ++i)
         render_pass(small, (const void *)(uintptr_t)(0x90000 + i * 0x100), 1,
                     true);
      add(small, true);
      add(small, true);
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         uq->sync.submitted[HK_SYNC_VDM], uq->sync.submitted[HK_SYNC_CDM],
      };
      const uint32_t sq_count[HK_SYNC_NUM_SQ] = {4, 2};
      T("undo small resolve",
        hk_sync_resolve_submit(uq, &small, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);
      uint16_t fb[HK_SYNC_NUM_SQ];
      uint64_t fp[HK_SYNC_NUM_SQ];
      T("undo small host flush",
        hk_sync_host_flush_prefix(&uq->sync, HK_SYNC_GFX, prior_base, sq_count,
                                  fb, fp));
      uq->sync.ta_cover = 999;

      T("undo detached after resolve", uq->sync.undo == NULL);
      T("undo small stays inline",
        !uq->sync_undo.recent_full_saved && !uq->sync_undo.vdm_att_full_saved &&
        !uq->sync_undo.retired_full_saved && uq->sync_undo.recent_count == 4 &&
        uq->sync_undo.vdm_att_count == 4 && uq->sync_undo.retired_count == 1);
      T("undo small mutated queue state",
        memcmp(&uq->sync, &before, sizeof(before)) != 0);

      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo small rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);

      /* 2. Inline-cap overflow fallback (> 32 footprints and > 64 VDM renders,
       * wrapping recent_vdm_att[] past a full ring). */
      memcpy(&before, &uq->sync, sizeof(before));
      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 401;
      struct hk_cmd_buffer *giant = new_cmd();
      for (unsigned i = 0; i < HK_SYNC_RECENT_VDM_ATT + 10; ++i)
         render_pass(giant, (const void *)(uintptr_t)(0xa0000 + i * 0x100), 1,
                     (i & 1) == 0);
      T("undo giant resolve",
        hk_sync_resolve_submit(uq, &giant, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);

      T("undo giant triggers full fallback for recent and vdm_att",
        uq->sync_undo.recent_full_saved && uq->sync_undo.vdm_att_full_saved &&
        !uq->sync_undo.retired_full_saved);
      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo giant rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);

      /* 3. Non-monotonic retired-ring pop + overwrite rolls back cleanly. */
      memcpy(&before, &uq->sync, sizeof(before));
      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 250;
      struct hk_cmd_buffer *nonmono = new_cmd();
      render_pass(nonmono, (const void *)0xb0000, 1, true);
      T("undo nonmono resolve",
        hk_sync_resolve_submit(uq, &nonmono, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);
      T("undo nonmono popped retired entries",
        uq->sync.retired_count < before.retired_count);

      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo nonmono rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);
   }
   /* Differential check: single-stream exact-prior fast path (count == 1)
    * matches the general resolver (count == 2 with a leading empty CB)
    * bit-for-bit across compute, render (ta_split, m5_vertex_tps,
    * dep_ta_img_prior, retired pruning, wait_floor, tail_raised_out, out),
    * undo rollback, overflow refusal, and general-path heap_slot / legacy. */
   {
      struct hk_queue *qf = new_queue(true);
      struct hk_queue *qg = new_queue(true);
      qf->sync.precise_tile_evictions = true;
      qf->sync.direct_single_footprints = true;
      qf->sync.wait_floor[HK_SYNC_CDM] = 1;
      *qg = *qf;

      struct hk_cmd_buffer *empty = new_cmd();

      /* 1. Compute stream with tail barrier raising COMPUTE only (tail_raised=false). */
      struct hk_cmd_buffer *c1f = new_cmd(), *c1g = new_cmd();
      struct hk_cs *s1f = add(c1f, true), *s1g = add(c1g, true);
      hk_sync_barrier(c1f, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      hk_sync_barrier(c1g, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      qf->drm.timeline_value = qg->drm.timeline_value = 1;
      struct hk_sync_resolved out1f = {0}, out1g = {0};
      bool tr1f = true, tr1g = true;
      struct hk_cmd_buffer *g1[] = {empty, c1g};
      T("single-fast step 1 compute resolve",
        hk_sync_resolve_submit_ex(qf, &c1f, 1, false, false, 0, &out1f, &tr1f) &&
        hk_sync_resolve_submit_ex(qg, g1, 2, false, false, 0, &out1g, &tr1g));
      T("single-fast step 1 exact parity",
        tr1f == false && tr1f == tr1g &&
        memcmp(&out1f, &out1g, sizeof(out1f)) == 0 &&
        memcmp(&s1f->sync.resolved, &s1g->sync.resolved, sizeof(out1f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 2. Compute stream raising BOTH COMPUTE & XFER tails (tail_raised=true)
       *    and consuming carried prior from step 1. */
      struct hk_cmd_buffer *c2f = new_cmd(), *c2g = new_cmd();
      struct hk_cs *s2f = add(c2f, true), *s2g = add(c2g, true);
      hk_sync_barrier(c2f, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE | HK_SYNC_XFER);
      hk_sync_barrier(c2g, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE | HK_SYNC_XFER);
      qf->drm.timeline_value = qg->drm.timeline_value = 2;
      struct hk_sync_resolved out2f = {0}, out2g = {0};
      bool tr2f = false, tr2g = false;
      struct hk_cmd_buffer *g2[] = {empty, c2g};
      T("single-fast step 2 compute tail raise",
        hk_sync_resolve_submit_ex(qf, &c2f, 1, false, false, 0, &out2f, &tr2f) &&
        hk_sync_resolve_submit_ex(qg, g2, 2, false, false, 0, &out2g, &tr2g));
      T("single-fast step 2 exact parity",
        tr2f == true && tr2f == tr2g &&
        s2f->sync.resolved.prior[HK_SYNC_CDM] == 1 &&
        memcmp(&out2f, &out2g, sizeof(out2f)) == 0 &&
        memcmp(&s2f->sync.resolved, &s2g->sync.resolved, sizeof(out2f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 3. Render pass (non-preserving) with fragment-only end-of-render tail
       *    and att_bloom recording, plus completed=1 retiring step 1 priors. */
      const void *img_r = (const void *)0xbeef0100;
      struct hk_cmd_buffer *r1f = new_cmd(), *r1g = new_cmd();
      struct hk_cs *rs1f = render_pass(r1f, img_r, 1, false);
      struct hk_cs *rs1g = render_pass(r1g, img_r, 1, false);
      rs1f->sync.att_bloom = rs1g->sync.att_bloom = 0x55aaULL;
      hk_sync_barrier(r1f, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      hk_sync_barrier(r1g, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      qf->drm.timeline_value = qg->drm.timeline_value = 3;
      struct hk_sync_resolved out3f = {0}, out3g = {0};
      bool tr3f = true, tr3g = true;
      struct hk_cmd_buffer *g3[] = {empty, r1g};
      T("single-fast step 3 render pass",
        hk_sync_resolve_submit_ex(qf, &r1f, 1, false, false, 1, &out3f, &tr3f) &&
        hk_sync_resolve_submit_ex(qg, g3, 2, false, false, 1, &out3g, &tr3g));
      T("single-fast step 3 exact parity",
        tr3f == tr3g &&
        memcmp(&out3f, &out3g, sizeof(out3f)) == 0 &&
        memcmp(&rs1f->sync.resolved, &rs1g->sync.resolved, sizeof(out3f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 4. Next render pass sees GFX_FRAG tail -> ta_split == true;
       *    test both normal (ta_split=true) and m5_vertex_tps (ta_split=false). */
      for (unsigned tps = 0; tps < 2; ++tps) {
         struct hk_queue qf_copy = *qf, qg_copy = *qg;
         struct hk_cmd_buffer *r2f = new_cmd(), *r2g = new_cmd();
         struct hk_cs *rs2f = render_pass(r2f, img_r, 1, false);
         struct hk_cs *rs2g = render_pass(r2g, img_r, 1, false);
         rs2f->m5_vertex_tps = rs2g->m5_vertex_tps = (tps != 0);
         if (!tps) {
            rs2f->sync.dep_ta_img_prior = HK_SYNC_GFX_IMG;
            rs2g->sync.dep_ta_img_prior = HK_SYNC_GFX_IMG;
         }
         qf_copy.drm.timeline_value = qg_copy.drm.timeline_value = 4;
         struct hk_sync_resolved out4f = {0}, out4g = {0};
         bool tr4f = true, tr4g = true;
         struct hk_cmd_buffer *g4[] = {empty, r2g};
         T("single-fast step 4 render ta_split",
           hk_sync_resolve_submit_ex(&qf_copy, &r2f, 1, false, false, 1, &out4f, &tr4f) &&
           hk_sync_resolve_submit_ex(&qg_copy, g4, 2, false, false, 1, &out4g, &tr4g));
         T("single-fast step 4 exact parity",
           rs2f->sync.resolved.ta_split == !tps &&
           tr4f == tr4g &&
           memcmp(&out4f, &out4g, sizeof(out4f)) == 0 &&
           memcmp(&rs2f->sync.resolved, &rs2g->sync.resolved, sizeof(out4f)) == 0 &&
           memcmp(&qf_copy.sync, &qg_copy.sync, sizeof(qf_copy.sync)) == 0);
      }

      /* 5. Overflow refusal on single-stream path returns false cleanly. */
      struct hk_queue q_ovf = *qf;
      q_ovf.sync.submitted[HK_SYNC_CDM] = UINT64_MAX;
      struct hk_cmd_buffer *ovf_cb = new_cmd();
      add(ovf_cb, true);
      T("single-fast overflow refusal",
        !hk_sync_resolve_submit_ex(&q_ovf, &ovf_cb, 1, false, false, 0, NULL, NULL));

      /* 6. General-path heap_slot bitmask tracking across exact & legacy queues. */
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_queue *hq = new_queue(exact != 0);
         struct hk_cmd_buffer *ha = new_cmd(), *hb = new_cmd();
         struct hk_cs *hsa = add(ha, true), *hsb = add(hb, true);
         hsa->sync.heap_slot = 2;
         hsb->sync.heap_slot = 2;
         struct hk_cmd_buffer *pair[] = {ha, hb};
         hq->drm.timeline_value = 1;
         T("heap_mask multi-CB resolve",
           hk_sync_resolve_submit(hq, pair, 2, false, false, 0, NULL));
         T("heap_mask orders second CB on same slot",
           hsb->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
           (hq->sync.heap_slot_ever[HK_SYNC_CDM] & BITFIELD_BIT(1)) &&
           (!exact || hq->sync.last_heap_slot[1][HK_SYNC_CDM] == 2));
      }
      /* 7. Single-stream fast path integrates cleanly with per-slot sync_undo. */
      {
         struct hk_sync_queue before;
         memcpy(&before, &qf->sync, sizeof(before));
         hk_sync_queue_undo_begin(&qf->sync, &qf->sync_undo);
         qf->drm.timeline_value = 9;
         struct hk_cmd_buffer *ru = new_cmd();
         struct hk_cs *rsu = render_pass(ru, img_r, 1, false);
         rsu->sync.att_bloom = 0x1234ULL;
         hk_sync_barrier(ru, HK_SYNC_GFX, HK_SYNC_ALL);
         T("single-fast undo resolve",
           hk_sync_resolve_submit_ex(qf, &ru, 1, false, false, 1, NULL, NULL));
         hk_sync_queue_undo_end(&qf->sync);
         T("single-fast undo logged inline slots",
           !qf->sync_undo.recent_full_saved && !qf->sync_undo.vdm_att_full_saved &&
           !qf->sync_undo.retired_full_saved && qf->sync_undo.recent_count == 1 &&
           qf->sync_undo.vdm_att_count == 1 && qf->sync_undo.retired_count == 1);
         hk_sync_queue_undo_rollback(&qf->sync, &qf->sync_undo);
         T("single-fast undo rollback byte-identical",
           memcmp(&qf->sync, &before, sizeof(before)) == 0);
      }
   }
   /* Attachment-only VDM image barriers narrow VDM->CDM and VDM->FRG waits
    * both within a command buffer and across submits using att_bloom. */
   {
      struct hk_image img_a = {0}, img_b = {0};
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.plane_count = 1;
      img_a.planes[0].addr = 0x20000000ULL;
      img_b.plane_count = 1;
      img_b.planes[0].addr = 0x20010000ULL;
      while (hk_image_att_bloom(&img_a.vk) == hk_image_att_bloom(&img_b.vk))
         img_b.planes[0].addr += 0x10000ULL;

      const VkImageMemoryBarrier2 bar_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_cdm,
      };
      const VkImageMemoryBarrier2 bar_a_frg = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_frg = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_frg,
      };
      const VkImageMemoryBarrier2 bar_nonatt_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_nonatt_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_nonatt_cdm,
      };

      /* In-CB: R1(A), R2(B), barrier(A -> CDM) => C waits on R1, not R2
       * (requires load_hazard_frag / ORDERED_PARTIAL_RENDERS). */
      struct hk_cmd_buffer *cb = new_cmd();
      hk_cmd_buffer_device(cb)->load_hazard_frag = true;
      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *r1 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *r2 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_pipeline_barrier_info(cb, &dep_a_cdm, true);
      struct hk_cs *c1 = add(cb, true);
      T("in-CB VDM->CDM attachment barrier narrows to matching render",
        c1->sync.dep[HK_SYNC_VDM].cut == r1 && c1->sync.dep[HK_SYNC_VDM].cut != r2);

      hk_sync_pipeline_barrier_info(cb, &dep_a_frg, true);
      struct hk_cs *r3 = add(cb, false);
      T("in-CB VDM->FRG attachment barrier narrows to matching render",
        r3->sync.dep[HK_SYNC_VDM].cut == r1 && r3->sync.dep[HK_SYNC_VDM].cut != r2);

      /* Non-attachment srcStage stays conservative (waits on latest render R3). */
      hk_sync_pipeline_barrier_info(cb, &dep_nonatt_cdm, true);
      struct hk_cs *c2 = add(cb, true);
      T("in-CB non-attachment srcStage stays conservative",
        c2->sync.dep[HK_SYNC_VDM].cut == r3);

      /* Cross-submit with exact_prior: Submit 1 [R1(A), R2(B)], Submit 2 [bar(A->CDM), C]. */
      struct hk_queue *vq = new_queue(true);
      struct hk_cmd_buffer *s1 = new_cmd();
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      add(s1, false); /* ordinal 1 */
      hk_sync_end_rendering(s1, false);
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      add(s1, false); /* ordinal 2 */
      hk_sync_end_rendering(s1, false);
      T("vdm-bloom cross-submit producer", submit(vq, s1));

      struct hk_cmd_buffer *s2 = new_cmd();
      hk_cmd_buffer_device(s2)->load_hazard_frag = true;
      hk_sync_pipeline_barrier_info(s2, &dep_a_cdm, true);
      struct hk_cs *c_x = add(s2, true);
      T("vdm-bloom cross-submit consumer", submit(vq, s2));
      T("cross-submit VDM->CDM attachment barrier resolves exact matching ordinal",
        c_x->sync.resolved.prior[HK_SYNC_VDM] == 1);

      struct hk_cmd_buffer *s3 = new_cmd();
      hk_sync_pipeline_barrier_info(s3, &dep_nonatt_cdm, true);
      struct hk_cs *c_nonatt = add(s3, true);
      T("vdm-bloom cross-submit non-att consumer", submit(vq, s3));
      T("cross-submit non-attachment barrier resolves latest ordinal",
        c_nonatt->sync.resolved.prior[HK_SYNC_VDM] == 2);

      /* Mixed batch: COMPUTE buffer barrier + COLOR_ATTACHMENT image barrier
       * targeting FRAGMENT_SHADER must NOT poison vdm_bloom_ok for img_a. */
      struct hk_cmd_buffer *cbm = new_cmd();
      hk_cmd_buffer_device(cbm)->load_hazard_frag = true;
      hk_sync_begin_rendering(cbm, false);
      cbm->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *rm1 = add(cbm, false);
      hk_sync_end_rendering(cbm, false);
      hk_sync_begin_rendering(cbm, false);
      cbm->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *rm2 = add(cbm, false);
      hk_sync_end_rendering(cbm, false);
      VkBufferMemoryBarrier2 buf_cdm_frg = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      };
      VkDependencyInfo dep_mixed_cdm_att = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buf_cdm_frg,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_frg,
      };
      hk_sync_pipeline_barrier_info(cbm, &dep_mixed_cdm_att, true);
      struct hk_cs *rm3 = add(cbm, false);
      T("mixed COMPUTE buffer + COLOR_ATTACHMENT image barrier preserves VDM bloom",
        rm3->sync.dep[HK_SYNC_VDM].cut == rm1 && rm3->sync.dep[HK_SYNC_VDM].cut != rm2);

      /* Cross-submit mixed batch preserves exact matching ordinal 1. */
      struct hk_cmd_buffer *s4 = new_cmd();
      hk_cmd_buffer_device(s4)->load_hazard_frag = true;
      hk_sync_pipeline_barrier_info(s4, &dep_mixed_cdm_att, true);
      struct hk_cs *r_mixed = add(s4, false);
      T("mixed cross-submit consumer", submit(vq, s4));
      T("cross-submit mixed COMPUTE buffer + attachment barrier resolves ordinal 1",
        r_mixed->sync.resolved.prior[HK_SYNC_VDM] == 1);

      /* WS38: TRANSFER image barrier skips pure buffer transfer and unrelated image transfer. */
      struct hk_cmd_buffer *cbx = new_cmd();
      struct hk_cs *x_img_a = add(cbx, true);
      x_img_a->sync.kind = HK_SYNC_XFER;
      x_img_a->sync.xfer_img_bloom = hk_image_att_bloom(&img_a.vk);
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_img_a;
      struct hk_cs *x_buf = add(cbx, true);
      x_buf->sync.kind = HK_SYNC_XFER;
      x_buf->sync.xfer_img_bloom = 0; /* pure buffer copy */
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_buf;
      struct hk_cs *x_img_b = add(cbx, true);
      x_img_b->sync.kind = HK_SYNC_XFER;
      x_img_b->sync.xfer_img_bloom = hk_image_att_bloom(&img_b.vk);
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_img_b;

      VkImageMemoryBarrier2 bar_xfer_a = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep_xfer_a = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_xfer_a,
      };
      hk_sync_pipeline_barrier_info(cbx, &dep_xfer_a, true);
      struct hk_cs *rx = add(cbx, false);
      T("TRANSFER image barrier narrows CDM cut past buffer & unrelated image transfers",
        rx->sync.dep[HK_SYNC_CDM].cut == x_img_a &&
        rx->sync.dep[HK_SYNC_CDM].cut != x_img_b &&
        rx->sync.dep[HK_SYNC_CDM].cut != x_buf);

      struct hk_cs *x_trans = add(cbx, true);
      x_trans->sync.kind = HK_SYNC_XFER;
      x_trans->sync.brl_transition = true;
      x_trans->sync.xfer_img_bloom = 0;
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_trans;
      hk_sync_pipeline_barrier_info(cbx, &dep_xfer_a, true);
      struct hk_cs *rx2 = add(cbx, false);
      T("TRANSFER image barrier never skips a layout-transition CDM stream",
        rx2->sync.dep[HK_SYNC_CDM].cut == x_trans);

      /* Backward scan from gfx_cut/xfer_cut and multi-dst tuple dedup:
       * 1) Multiple matching VDM renders pick the LATEST matching render (r3).
       * 2) Multi-dst barrier sharing the same tuple resolves identical cuts.
       * 3) Distinct per-dst blooms in one VkDependencyInfo stay independent.
       * 4) non_gfx_cut / non_xfer_cut lower bounds stop the backward walk. */
      {
         struct hk_cmd_buffer *cb_bw = new_cmd();
         hk_cmd_buffer_device(cb_bw)->load_hazard_frag = true;
         hk_sync_begin_rendering(cb_bw, false);
         cb_bw->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
         struct hk_cs *r1 = add(cb_bw, false);
         hk_sync_end_rendering(cb_bw, false);

         hk_sync_begin_rendering(cb_bw, false);
         cb_bw->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
         struct hk_cs *r2 = add(cb_bw, false);
         hk_sync_end_rendering(cb_bw, false);

         hk_sync_begin_rendering(cb_bw, false);
         cb_bw->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
         struct hk_cs *r3 = add(cb_bw, false);
         hk_sync_end_rendering(cb_bw, false);

         hk_sync_begin_rendering(cb_bw, false);
         cb_bw->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
         struct hk_cs *r4 = add(cb_bw, false);
         hk_sync_end_rendering(cb_bw, false);

         VkImageMemoryBarrier2 bar_multi_dst = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .image = hk_image_to_handle(&img_a),
         };
         VkDependencyInfo dep_multi_dst = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar_multi_dst,
         };
         hk_sync_pipeline_barrier_info(cb_bw, &dep_multi_dst, true);
         struct hk_cs *c_m = add(cb_bw, true);
         T("backward scan picks latest matching VDM render r3 (not r1 or r4)",
           c_m->sync.dep[HK_SYNC_VDM].cut == r3 &&
           c_m->sync.dep[HK_SYNC_VDM].cut != r1 &&
           c_m->sync.dep[HK_SYNC_VDM].cut != r2 &&
           c_m->sync.dep[HK_SYNC_VDM].cut != r4);
         T("multi-dst tuple dedup sets identical VDM cut on FRAG and GFX_IMG",
           cb_bw->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == r3 &&
           cb_bw->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut == r3);

         /* Distinct per-dst blooms in one VkDependencyInfo must not alias. */
         struct hk_cmd_buffer *cb_diff = new_cmd();
         hk_cmd_buffer_device(cb_diff)->load_hazard_frag = true;
         hk_sync_begin_rendering(cb_diff, false);
         cb_diff->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
         struct hk_cs *da = add(cb_diff, false);
         hk_sync_end_rendering(cb_diff, false);
         hk_sync_begin_rendering(cb_diff, false);
         cb_diff->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
         struct hk_cs *db = add(cb_diff, false);
         hk_sync_end_rendering(cb_diff, false);

         VkImageMemoryBarrier2 two_bars[2] = {
            {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
               .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
               .image = hk_image_to_handle(&img_a),
            },
            {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
               .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
               .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
               .image = hk_image_to_handle(&img_b),
            },
         };
         VkDependencyInfo dep_two = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 2,
            .pImageMemoryBarriers = two_bars,
         };
         hk_sync_pipeline_barrier_info(cb_diff, &dep_two, true);
         T("tuple dedup keeps distinct per-dst blooms independent",
           cb_diff->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut == da &&
           cb_diff->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut == db);

         /* non_xfer_cut lower bound stops CDM backward walk; multiple xfer
          * matches pick the latest matching transfer. */
         struct hk_cmd_buffer *cb_xbw = new_cmd();
         cb_xbw->sync.kind_override = HK_SYNC_XFER;
         struct hk_cs *x1 = add(cb_xbw, true);
         x1->sync.xfer_img_bloom = hk_image_att_bloom(&img_a.vk);
         cb_xbw->sync.kind_override = 0;
         struct hk_cs *c_comp = add(cb_xbw, true);
         cb_xbw->sync.kind_override = HK_SYNC_XFER;
         struct hk_cs *x2 = add(cb_xbw, true);
         x2->sync.xfer_img_bloom = hk_image_att_bloom(&img_b.vk);
         cb_xbw->sync.kind_override = 0;

         VkBufferMemoryBarrier2 bar_comp_frag = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         };
         VkImageMemoryBarrier2 bar_ximg = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .image = hk_image_to_handle(&img_a),
         };
         VkDependencyInfo dep_xcomp = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers = &bar_comp_frag,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar_ximg,
         };
         hk_sync_pipeline_barrier_info(cb_xbw, &dep_xcomp, true);
         T("CDM backward scan stops at non_xfer_cut lower bound",
           cb_xbw->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].cut == c_comp);

         cb_xbw->sync.kind_override = HK_SYNC_XFER;
         struct hk_cs *x3 = add(cb_xbw, true);
         x3->sync.xfer_img_bloom = hk_image_att_bloom(&img_a.vk);
         struct hk_cs *x4 = add(cb_xbw, true);
         x4->sync.xfer_img_bloom = hk_image_att_bloom(&img_b.vk);
         cb_xbw->sync.kind_override = 0;
         hk_sync_pipeline_barrier_info(cb_xbw, &dep_xcomp, true);
         T("CDM backward scan picks latest matching transfer x3 past non_xfer_cut",
           cb_xbw->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].cut == x3);
      }

      /* hk_sync_after_stream() on CDM marks cdm_img_bloom = UINT64_MAX so a
       * following vertex-image render TA does not drop its CDM wait, both
       * within a CB and across submissions. */
      struct hk_cmd_buffer *cb_after = new_cmd();
      struct hk_cs *c_after = add(cb_after, true);
      hk_sync_after_stream(cb_after, c_after, HK_SYNC_GFX_IMG);
      T("hk_sync_after_stream sets cdm_img_bloom to UINT64_MAX",
        cb_after->sync.cdm_img_bloom == UINT64_MAX);
      struct hk_cs *r_after = add(cb_after, false);
      hk_sync_vertex_images_bloom(cb_after, r_after, hk_image_att_bloom(&img_a.vk));
      T("hk_sync_after_stream keeps CDM TA cut for vertex-image render",
        r_after->sync.dep_ta[HK_SYNC_CDM].cut == c_after);

      struct hk_queue *qa = new_queue(true);
      struct hk_cmd_buffer *cb_prod = new_cmd();
      struct hk_cs *c_prod = add(cb_prod, true);
      hk_sync_after_stream(cb_prod, c_prod, HK_SYNC_GFX_IMG);
      T("hk_sync_after_stream cross-submit prod resolve",
        hk_sync_resolve_submit(qa, &cb_prod, 1, false, false, 0, NULL));
      T("hk_sync_after_stream cross-submit sets tail_cdm_img_bloom",
        qa->sync.tail_cdm_img_bloom == UINT64_MAX);
      struct hk_cmd_buffer *cb_cons = new_cmd();
      struct hk_cs *r_cons = add(cb_cons, false);
      hk_sync_vertex_images_bloom(cb_cons, r_cons, hk_image_att_bloom(&img_a.vk));
      T("hk_sync_after_stream cross-submit cons resolve",
        hk_sync_resolve_submit(qa, &cb_cons, 1, false, false, 0, NULL));
      T("hk_sync_after_stream cross-submit preserves CDM TA prior wait",
        r_cons->sync.resolved.prior_ta[HK_SYNC_CDM] == 1);

      /* Merging narrowed and unnarrowed VDM priors widens rpack_vdm_img_bloom
       * to UINT64_MAX rather than keeping only the narrowed bloom. */
      struct hk_sync_dep d_narrow = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = hk_image_att_bloom(&img_a.vk),
      };
      hk_sync_dep_merge_prior(&d_narrow, HK_SYNC_GFX, 0);
      T("narrowed + unnarrowed VDM prior widens bloom to UINT64_MAX",
        d_narrow.rpack_vdm_img_bloom == UINT64_MAX);

      struct hk_sync_dep d_wide = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = 0,
      };
      hk_sync_dep_merge_prior(&d_wide, HK_SYNC_GFX, hk_image_att_bloom(&img_a.vk));
      T("unnarrowed + narrowed VDM prior widens bloom to UINT64_MAX",
        d_wide.rpack_vdm_img_bloom == UINT64_MAX);

      struct hk_sync_dep d_two = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = hk_image_att_bloom(&img_a.vk),
      };
      hk_sync_dep_merge_prior(&d_two, HK_SYNC_GFX, hk_image_att_bloom(&img_b.vk));
      T("two narrowed VDM priors union their blooms",
        d_two.rpack_vdm_img_bloom ==
           (hk_image_att_bloom(&img_a.vk) | hk_image_att_bloom(&img_b.vk)));

      /* Pure ring-heap-slot post-graphics reset deferral behind disjoint CDM
       * work, promotion on non-heap work, same-slot flush, and cross-submit
       * last_heap_slot writeback. */
      {
         struct hk_queue *hq = new_queue(true);
         struct hk_cmd_buffer *hc = new_cmd();

         /* Pass 1 on ring slot 0 (encoded heap_slot = 1) with a pure
          * heap_reset_only post_gfx CDM. */
         hk_sync_begin_rendering(hc, false);
         struct hk_cs *r1 = test_alloc(sizeof(*r1));
         r1->type = HK_CS_VDM;
         list_addtail(&r1->node, &hc->control_streams);
         hk_sync_stream_created(hc, r1, &hc->current_cs.gfx, false);
         hc->current_cs.gfx = r1;
         hk_sync_heap_slot_used(hc, 0);

         hc->sync.heap_reset_recording = true;
         struct hk_cs *hr1 = test_alloc(sizeof(*hr1));
         hr1->type = HK_CS_CDM;
         list_addtail(&hr1->node, &hc->control_streams);
         hk_sync_stream_created(hc, hr1, &hc->current_cs.post_gfx, true);
         hc->sync.heap_reset_recording = false;
         hc->current_cs.post_gfx = hr1;
         hr1->stats.cmds = 1;
         hk_sync_end_rendering(hc, false);
         hc->current_cs.gfx = NULL;
         hc->current_cs.post_gfx = NULL;

         T("pure ring-heap-slot post_gfx marks heap_reset_only and kind 0",
           hr1->sync.heap_reset_only && hr1->sync.kind == 0 &&
           hr1->sync.heap_slot == 1 &&
           hk_sync_cs_is_deferrable_heap_reset(hq, hr1));
         T("heap_reset_only post_gfx does not advance last_any[CDM]",
           hc->sync.last_any[HK_SYNC_CDM] == NULL);

         /* Independent CDM dispatch after the pass does not wait on hr1. */
         struct hk_cs *c1 = add(hc, true);
         c1->stats.cmds = 1;
         T("independent CDM after heap_reset_only does not cut on hr1",
           c1->sync.dep[HK_SYNC_CDM].cut == NULL);

         /* Resolve: c1 gets CDM ordinal 1, deferred hr1 flushes at submit end
          * as CDM ordinal 2, waiting only on r1 (VDM 1), not on c1! */
         T("deferred heap_reset_only submit resolves", submit(hq, hc));
         T("disjoint CDM runs before deferred heap_reset_only",
           c1->sync.resolved.index == 1 && hr1->sync.resolved.index == 2 &&
           hr1->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           hr1->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
         T("deferred heap_reset_only updates queue last_heap_slot[0][CDM]",
           hq->sync.last_heap_slot[0][HK_SYNC_CDM] == 2);

         /* Next submit reusing slot 0 waits on previous submit's deferred
          * heap reset (CDM ordinal 2). */
         struct hk_cmd_buffer *hc2 = new_cmd();
         hk_sync_begin_rendering(hc2, false);
         struct hk_cs *r2 = test_alloc(sizeof(*r2));
         r2->type = HK_CS_VDM;
         list_addtail(&r2->node, &hc2->control_streams);
         hk_sync_stream_created(hc2, r2, &hc2->current_cs.gfx, false);
         hc2->current_cs.gfx = r2;
         hk_sync_heap_slot_used(hc2, 0);
         hk_sync_end_rendering(hc2, false);
         T("cross-submit slot-1 reuse resolves", submit(hq, hc2));
         T("cross-submit slot-1 reuse waits on prior deferred reset ordinal",
           r2->sync.resolved.prior[HK_SYNC_CDM] == 2 &&
           r2->sync.resolved.prior_ta[HK_SYNC_CDM] == 2);

         /* Same-submit slot-1 reuse flushes hr_a before r_b, while disjoint
          * CDM c_mid still overtakes hr_a. */
         struct hk_queue *hq2 = new_queue(true);
         struct hk_cmd_buffer *hc3 = new_cmd();
         hk_sync_begin_rendering(hc3, false);
         struct hk_cs *r_a = test_alloc(sizeof(*r_a));
         r_a->type = HK_CS_VDM;
         list_addtail(&r_a->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, r_a, &hc3->current_cs.gfx, false);
         hc3->current_cs.gfx = r_a;
         hk_sync_heap_slot_used(hc3, 1);
         hc3->sync.heap_reset_recording = true;
         struct hk_cs *hr_a = test_alloc(sizeof(*hr_a));
         hr_a->type = HK_CS_CDM;
         list_addtail(&hr_a->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, hr_a, &hc3->current_cs.post_gfx, true);
         hc3->sync.heap_reset_recording = false;
         hr_a->stats.cmds = 1;
         hk_sync_end_rendering(hc3, false);
         hc3->current_cs.gfx = NULL;
         hc3->current_cs.post_gfx = NULL;

         struct hk_cs *c_mid = add(hc3, true);
         c_mid->stats.cmds = 1;

         hk_sync_begin_rendering(hc3, false);
         struct hk_cs *r_b = test_alloc(sizeof(*r_b));
         r_b->type = HK_CS_VDM;
         list_addtail(&r_b->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, r_b, &hc3->current_cs.gfx, false);
         hc3->current_cs.gfx = r_b;
         hk_sync_heap_slot_used(hc3, 1);
         hk_sync_end_rendering(hc3, false);

         T("same-submit slot-1 reuse resolves", submit(hq2, hc3));
         T("same-submit slot-1 reuse flushes deferred reset after disjoint CDM and before r_b",
           c_mid->sync.resolved.index == 1 && hr_a->sync.resolved.index == 2 &&
           r_b->sync.resolved.barrier[HK_SYNC_CDM] == 2 &&
           r_b->sync.resolved.barrier_ta[HK_SYNC_CDM] == 2);

         /* Promotion turns heap_reset_only into a regular GFX|GFX_MEM post_gfx
          * stream and advances last_any[CDM] so later barriers see it. */
         struct hk_cmd_buffer *hc4 = new_cmd();
         hk_sync_begin_rendering(hc4, false);
         struct hk_cs *r_p = test_alloc(sizeof(*r_p));
         r_p->type = HK_CS_VDM;
         list_addtail(&r_p->node, &hc4->control_streams);
         hk_sync_stream_created(hc4, r_p, &hc4->current_cs.gfx, false);
         hc4->current_cs.gfx = r_p;
         hk_sync_heap_slot_used(hc4, 2);
         hc4->sync.heap_reset_recording = true;
         struct hk_cs *hr_p = test_alloc(sizeof(*hr_p));
         hr_p->type = HK_CS_CDM;
         list_addtail(&hr_p->node, &hc4->control_streams);
         hk_sync_stream_created(hc4, hr_p, &hc4->current_cs.post_gfx, true);
         hc4->sync.heap_reset_recording = false;
         hk_sync_promote_heap_reset(hc4, hr_p);
         T("hk_sync_promote_heap_reset clears heap_reset_only and restores GFX|GFX_MEM",
           !hr_p->sync.heap_reset_only &&
           hr_p->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
           hc4->sync.last_any[HK_SYNC_CDM] == hr_p &&
           !hk_sync_cs_is_deferrable_heap_reset(hq2, hr_p));

         /* Untracked query access or vtx_end timestamp prevents deferral. */
         struct hk_cs hr_bad = *hr1;
         hr_bad.query_access_untracked = true;
         T("query_access_untracked blocks heap-reset deferral",
           !hk_sync_cs_is_deferrable_heap_reset(hq2, &hr_bad));
         hr_bad = *hr1;
         hr_bad.timestamp.vtx_end.handle = 1;
         T("vtx_end timestamp blocks heap-reset deferral",
           !hk_sync_cs_is_deferrable_heap_reset(hq2, &hr_bad));

         /* A query ended after its render pass (a secondary command buffer
          * inheriting the query) writes availability in a new post-graphics
          * stream, which hk_cmd_buffer_merge_control_streams() folds into
          * the pass's pure heap reset. A later WAIT copy polls that
          * availability on the same subqueue, so the merged stream must not
          * be deferred behind it. */
         struct hk_queue *hq3 = new_queue(true);
         struct hk_cmd_buffer *hc5 = new_cmd();
         hk_sync_begin_rendering(hc5, false);
         struct hk_cs *r_q = test_alloc(sizeof(*r_q));
         r_q->type = HK_CS_VDM;
         list_addtail(&r_q->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, r_q, &hc5->current_cs.gfx, false);
         hc5->current_cs.gfx = r_q;
         hk_sync_heap_slot_used(hc5, 3);
         hc5->sync.heap_reset_recording = true;
         struct hk_cs *hr_q = test_alloc(sizeof(*hr_q));
         hr_q->type = HK_CS_CDM;
         list_addtail(&hr_q->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, hr_q, &hc5->current_cs.post_gfx, true);
         hc5->sync.heap_reset_recording = false;
         hr_q->stats.cmds = 1;
         hk_sync_end_rendering(hc5, false);
         hc5->current_cs.gfx = NULL;
         hc5->current_cs.post_gfx = NULL;

         hc5->sync.kind_override = HK_SYNC_STAMP;
         struct hk_cs *avail = test_alloc(sizeof(*avail));
         avail->type = HK_CS_CDM;
         list_addtail(&avail->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, avail, &hc5->current_cs.post_gfx, true);
         hc5->sync.kind_override = HK_SYNC_ALL;
         avail->stats.cmds = 1;
         hc5->current_cs.post_gfx = NULL;

         struct hk_cs *copy = add(hc5, true);
         hc5->sync.kind_override = 0;
         copy->stats.calls = 1;
         copy->stats.cmds = 1;

         T("pure heap reset before the availability merge is deferrable",
           hr_q->sync.heap_reset_only &&
           hk_sync_cs_is_deferrable_heap_reset(hq3, hr_q));
         hk_sync_merge(hc5, hr_q, avail);
         list_del(&avail->node);
         T("heap reset that takes in availability is no longer deferrable",
           !hr_q->sync.heap_reset_only &&
           (hr_q->sync.kind & HK_SYNC_STAMP) && hr_q->sync.heap_slot == 4 &&
           !hk_sync_cs_is_deferrable_heap_reset(hq3, hr_q));
         T("merged availability submit resolves", submit(hq3, hc5));
         T("merged availability runs before the copy that polls it",
           hr_q->sync.resolved.index == 1 && copy->sync.resolved.index == 2);
      }
   }
   test_color_att_only_barrier_narrowing();
   test_usc_inval_elision();
   test_xfer_mem_vdm_provenance();
   test_false_gfx_mem_alias_split();
   test_pass_merge_unrelated_barrier_vdm_wait();
   test_ta_img_sync_tight();
   test_ta_gfx_mem_gate();
   test_cdm_general_to_ro_frag_sync();
   test_robust_index_pre_gfx_sync();
   test_pre_gfx_wait_all_clears_narrowing();
   test_alias_bit_exact_va_bloom();
   test_hal200_vdm_bloom_and_ta_fast_copy();
   test_m5_fs2cs_compute_coalesce();
   test_pass_footprints_reverse_scan();
   test_g18g_native_barrier_narrowing();
   printf("RESULT checks=%u failures=%u\n", tests, failures);
   ralloc_free(test_context);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
