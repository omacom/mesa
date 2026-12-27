/* SPDX-License-Identifier: MIT
 *
 * Timestamp recording through the real hk_sync: which commands carry stamps,
 * which stamps are copies of earlier ones and when the copies are launched,
 * and which later streams wait for timestamp-only commands. Streams are
 * created through the production helpers on CPU memory; the copy launch
 * itself (hk_record_stamp_copies()) is logged instead of emitted. No GPU or
 * DRM calls.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/ralloc.h"
#include "util/u_math.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"

static unsigned tests, failures;
static void *test_context;

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line%d\n", name, __LINE__);                           \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)

static void *
test_alloc(size_t size)
{
   void *ptr = rzalloc_size(test_context, size);
   if (!ptr) {
      fputs("Failed to allocate timestamp test fixture\n", stderr);
      exit(EXIT_FAILURE);
   }
   return ptr;
}

/* Copy launches, as hk_record_stamp_copies() received them. */
#define MAX_RECORDS 16
#define MAX_RECORD_COPIES 64
static struct {
   struct hk_cs *cs;
   unsigned count;
   struct hk_stamp_copy copies[MAX_RECORD_COPIES];
} records[MAX_RECORDS];
static unsigned record_count;

void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   (void)cmd;
   if (record_count >= MAX_RECORDS || count > MAX_RECORD_COPIES ||
       cs->type != HK_CS_CDM || !count)
      abort();
   records[record_count].cs = cs;
   records[record_count].count = count;
   memcpy(records[record_count].copies, copies, count * sizeof(*copies));
   record_count++;
   /* One launch, as the real helper records. */
   cs->stats.cmds++;
}

/* Streams live on CPU memory: the root of a control stream, and pool memory
 * for the native AGX3 carrier's scratch store. Optional fail-after counter
 * lets tests verify allocation-failure handling mid-batch. */
static unsigned cs_alloc_fail_after;
static unsigned cs_alloc_calls;

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)alignment;
   cs_alloc_calls++;
   if (cs_alloc_fail_after && cs_alloc_calls > cs_alloc_fail_after)
      return (struct agx_ptr){0};
   void *p = test_alloc(size);
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   (void)cmd;
   (void)uploader;
   (void)alignment;
   (void)type;
   void *p = test_alloc(size);
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   memset(set, 0, sizeof(*set));
}

bool
hk_oq_render_stamps_supported(const struct agx_device *dev)
{
   return !dev->is_virtio;
}

/* The native AGX3 carrier's executable store is a launch in the target.
 * Reacquire through hk_cmd_buffer_get_cs_general() just like the real meta
 * dispatch so any reclassification or stream replacement is caught. */
void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   (void)address;
   (void)size;
   (void)value;
   if (target == &cmd->current_cs.cs) {
      if (cmd->sync.kind_override != HK_SYNC_STAMP || !cmd->sync.pin_cs)
         abort();
      struct hk_cs *before = *target;
      struct hk_cs *got = hk_cmd_buffer_get_cs(cmd, true);
      if (got != before)
         abort();
   }
   (*target)->stats.cmds++;
}

/* These devices never map memory at a second address. */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

/* Fixtures never queue resets, immediate writes, deferred clears or other
 * helper launches. Reaching one is a bug. */
void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (cs->query_reset_pending)
      abort();
}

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

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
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
   (void)cmd;
   (void)grid;
   (void)barrier;
   (void)idx;
   (void)data;
   (void)data_size;
   abort();
}

static struct hk_queue *
new_queue(bool exact)
{
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = exact;
   return q;
}

static struct hk_cmd_buffer *
new_cmd(enum agx_chip chip, bool exact)
{
   struct hk_cmd_buffer *cmd = test_alloc(sizeof(*cmd));
   struct hk_device *dev = test_alloc(sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.params.features =
      exact ? DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS : 0;
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, NULL);
   return cmd;
}

static bool
submit(struct hk_queue *q, struct hk_cmd_buffer *const *cmds, unsigned n)
{
   return hk_sync_resolve_submit(q, cmds, n, false, false, 0, NULL);
}

static struct agx_timestamp_req
query(uint32_t q)
{
   return (struct agx_timestamp_req){
      .addr = 0x10000 + 8 * q, .handle = 1, .offset_B = 8 * q};
}

static void
stamp(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 stage, uint32_t q)
{
   hk_sync_write_timestamp(cmd, stage, query(q));
}

static void
stamp_all(struct hk_cmd_buffer *cmd, uint32_t q)
{
   stamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, q);
}

/* A vkCmdDispatch: work in the general compute stream. */
static struct hk_cs *
dispatch(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   cs->stats.cmds++;
   return cs;
}

/* A render pass instance with one draw, still open. */
static struct hk_cs *
begin_render(struct hk_cmd_buffer *cmd)
{
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *r = test_alloc(sizeof(*r));
   r->type = HK_CS_VDM;
   list_addtail(&r->node, &cmd->control_streams);
   cmd->current_cs.gfx = r;
   hk_sync_stream_created(cmd, r, &cmd->current_cs.gfx, false);
   r->stats.cmds++;
   return r;
}

static void
end_render(struct hk_cmd_buffer *cmd)
{
   cmd->current_cs.gfx = NULL;
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
   hk_sync_end_rendering(cmd, false);
}

static struct hk_cs *
render(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *r = begin_render(cmd);
   end_render(cmd);
   return r;
}

static struct hk_cs *
begin_render_draws(struct hk_cmd_buffer *cmd, uint32_t draws)
{
   struct hk_cs *r = begin_render(cmd);
   r->stats.cmds = draws;
   return r;
}

static bool
same_req(struct agx_timestamp_req a, struct agx_timestamp_req b)
{
   return a.addr == b.addr && a.handle == b.handle && a.offset_B == b.offset_B;
}

static bool
is_end(const struct hk_cs *cs, uint32_t q)
{
   return same_req(cs->timestamp.end, query(q));
}

static bool
copy_is(const struct hk_stamp_copy *c, uint32_t dst, struct agx_timestamp_req src)
{
   return same_req(c->dst, query(dst)) && same_req(c->src, src);
}

static unsigned
stamped_streams(struct hk_cmd_buffer *cmd)
{
   unsigned n = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      n += cs->timestamp.start.handle || cs->timestamp.end.handle;
   return n;
}

static struct hk_cs *
last_cs(struct hk_cmd_buffer *cmd)
{
   return list_last_entry(&cmd->control_streams, struct hk_cs, node);
}

/* M5 parts, whose end stamps take every stamp, and G17P, whose carriers also
 * need an executable store. */
static const enum agx_chip chips[] = {
   AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17G, AGX_CHIP_G17P};

/* Whether a stamp on a compute command is ordered through the compute queue
 * alone, as stamp_wait() decides: exact-prior barriers on a native AGX3 or
 * M5 part. */
static bool
cdm_stamp_queue_ordered(enum agx_chip chip, bool exact)
{
   return agx_chip_agx3bc_path(chip) && exact;
}

/* A timestamp-only command is no producer for application work: a barrier,
 * even ALL_COMMANDS, orders later renders and dispatches after the work
 * before it, not after the carrier. Within the command buffer, across
 * command buffers of a submission and across submissions. */
static void
test_carriers_order_no_application_work(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         /* A compute-stage stamp rides on the render; an ALL_COMMANDS one
          * after it needs more than the render waited for, so it gets a
          * carrier of its own. */
         struct hk_cs *r0 = render(cmd);
         stamp(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
         T("compute-stage stamp ends the render", is_end(r0, 0));
         stamp_all(cmd, 1);
         struct hk_cs *k = last_cs(cmd);
         T("wider stamp gets a carrier",
           k != r0 && k->type == HK_CS_CDM && is_end(k, 1) &&
           !cmd->sync.stamp_copy_count);
         T("carrier is a timestamp stream only",
           (k->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("carrier follows the render it is stamped after",
           k->sync.dep[HK_SYNC_VDM].cut == r0);
         T("carrier is no producer of any application class",
           !cmd->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM] &&
           !cmd->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] &&
           !cmd->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] &&
           cmd->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] == k);

         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *r1 = render(cmd);
         T("render after an ALL_COMMANDS barrier skips the carrier",
           r1->sync.dep[HK_SYNC_CDM].cut == NULL &&
           r1->sync.dep[HK_SYNC_VDM].cut == r0);
         struct hk_cs *d = dispatch(cmd);
         T("dispatch after the barrier skips the carrier",
           d->sync.dep[HK_SYNC_CDM].cut == NULL &&
           d->sync.dep[HK_SYNC_VDM].cut == r0);

         struct hk_queue *q = new_queue(exact);
         struct hk_cmd_buffer *next = new_cmd(chips[c], exact);
         hk_sync_barrier(next, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *e = dispatch(next);
         struct hk_cmd_buffer *both[] = {cmd, next};
         T("submission with a carrier resolves", submit(q, both, 2));
         T("later command buffer's dispatch does not wait for the carrier",
           e->sync.resolved.barrier[HK_SYNC_CDM] == d->sync.resolved.index &&
           d->sync.resolved.index > k->sync.resolved.index);

         /* Across submissions, the carrier alone on the compute subqueue. */
         struct hk_queue *q2 = new_queue(exact);
         struct hk_cmd_buffer *first = new_cmd(chips[c], exact);
         struct hk_cs *fr = render(first);
         stamp(first, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
         stamp_all(first, 1);
         T("carrier-only compute submission resolves",
           submit(q2, &first, 1) && is_end(last_cs(first), 1) &&
           last_cs(first) != fr);
         struct hk_cmd_buffer *second = new_cmd(chips[c], exact);
         hk_sync_barrier(second, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *later = dispatch(second);
         T("later submission resolves", submit(q2, &second, 1));
         T("later submission's dispatch does not wait for the carrier",
           later->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           later->sync.resolved.prior[HK_SYNC_CDM] == 0);
      }
   }
}

/* Query commands and later timestamps still follow every carrier. */
static void
test_query_commands_follow_carriers(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         render(cmd);
         stamp(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
         stamp_all(cmd, 1);
         struct hk_cs *k = last_cs(cmd);

         /* hk_query_command_cs(): the query command's scope. */
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, NULL, dep);
         struct hk_cs *copy = hk_sync_get_cs_after(cmd, dep);
         T("query command in this command buffer follows the carrier",
           copy != k && copy->sync.dep[HK_SYNC_CDM].cut == k);

         /* A query command in a later command buffer, after one whose only
          * compute command is a carrier: in one submission, then in the
          * next. */
         for (unsigned split = 0; split < 2; ++split) {
            struct hk_cmd_buffer *first = new_cmd(chips[c], exact);
            render(first);
            stamp(first, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
            stamp_all(first, 1);
            struct hk_cs *fk = last_cs(first);
            struct hk_cmd_buffer *next = new_cmd(chips[c], exact);
            hk_sync_src_dep(next, HK_SYNC_QUERY_SCOPE, NULL, dep);
            struct hk_cs *reset = hk_sync_get_cs_after(next, dep);
            reset->stats.cmds++;
            struct hk_queue *q = new_queue(exact);
            struct hk_cmd_buffer *both[] = {first, next};
            if (split) {
               T("carrier submission resolves", submit(q, &first, 1));
               T("query submission resolves", submit(q, &next, 1));
               T("query command in a later submission follows the carrier",
                 exact ? reset->sync.resolved.barrier[HK_SYNC_CDM] ==
                               DRM_ASAHI_BARRIER_NONE &&
                            reset->sync.resolved.prior[HK_SYNC_CDM] == fk->sync.resolved.index
                       : reset->sync.resolved.barrier[HK_SYNC_CDM] == 0);
            } else {
               T("query submission resolves", submit(q, both, 2));
               T("query command in a later command buffer follows the carrier",
                 fk->type == HK_CS_CDM &&
                 reset->sync.resolved.barrier[HK_SYNC_CDM] == fk->sync.resolved.index);
            }
         }

         /* A carrier after a query reset follows the reset. */
         struct hk_cmd_buffer *rc = new_cmd(chips[c], exact);
         hk_sync_src_dep(rc, HK_SYNC_QUERY_SCOPE, NULL, dep);
         struct hk_cs *reset = hk_sync_get_cs_after(rc, dep);
         reset->stats.cmds++;
         hk_sync_after_stream(rc, reset, HK_SYNC_ALL);
         hk_cmd_buffer_end_compute(rc);
         struct hk_cs *r2 = render(rc);
         stamp(rc, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2);
         stamp_all(rc, 3);
         struct hk_cs *k2 = last_cs(rc);
         T("carrier after a reset follows the reset",
           is_end(r2, 2) && k2 != r2 && is_end(k2, 3) &&
           k2->sync.dep[HK_SYNC_CDM].cut == reset);

         /* A later ALL_COMMANDS stamp follows the carrier. */
         struct hk_cmd_buffer *mono = new_cmd(chips[c], exact);
         render(mono);
         stamp(mono, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
         stamp_all(mono, 1);
         struct hk_cs *mk = last_cs(mono);
         struct hk_cs *r = render(mono);
         stamp_all(mono, 2);
         T("later stamp's render follows the earlier carrier",
           is_end(r, 2) && r->sync.dep[HK_SYNC_CDM].cut == mk);
         T("no copies pending", !mono->sync.stamp_copy_count);
      }
   }
}

/* Back-to-back stamps with nothing between them copy the first one. */
static void
test_consecutive_stamps_coalesce(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         struct hk_cs *d = dispatch(cmd);
         for (unsigned i = 0; i < 5; ++i)
            stamp_all(cmd, i);
         T("first stamp ends the dispatch", is_end(d, 0));

         /* Both exact-prior queue-ordered compute stamps and legacy prefix
          * waits coalesce all five consecutive stamps onto the dispatch with
          * no extra carrier stream. */
         T("a run of stamps records no extra carrier",
           list_length(&cmd->control_streams) == 1 &&
           stamped_streams(cmd) == 1);
         T("the rest are pending copies of the dispatch",
           cmd->sync.stamp_copy_count == 4 &&
           cmd->sync.stamp_copy_after[HK_SYNC_CDM] == d &&
           !cmd->sync.stamp_copy_after[HK_SYNC_VDM] && !record_count);
         bool sources = true;
         for (unsigned i = 0; i < 4; ++i) {
            sources &= copy_is(&cmd->sync.stamp_copies[i], 1 + i,
                               d->timestamp.end);
         }
         T("each copy reads the stamp it repeats", sources);

         hk_sync_flush_stamp_copies(cmd);
         struct hk_cs *f = last_cs(cmd);
         T("flush launches every copy once",
           record_count == 1 && records[0].cs == f &&
           records[0].count == 4 && !cmd->sync.stamp_copy_count);
         T("flush stream follows the stamp it reads",
           f->sync.dep[HK_SYNC_CDM].cut == d &&
           (f->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("flush stream is ended", !cmd->current_cs.cs);

         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, NULL, dep);
         T("a query command follows the copies",
           dep[HK_SYNC_CDM].cut == f);
         T("coalesced recording resolves", submit(new_queue(exact), &cmd, 1));

         /* A run after a render copies the render's end stamp. */
         record_count = 0;
         struct hk_cmd_buffer *rcmd = new_cmd(chips[c], exact);
         struct hk_cs *r = render(rcmd);
         stamp_all(rcmd, 0);
         stamp_all(rcmd, 1);
         stamp(rcmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
         T("render run is one stamped command",
           is_end(r, 0) && list_length(&rcmd->control_streams) == 1 &&
           rcmd->sync.stamp_copy_count == 2 &&
           rcmd->sync.stamp_copy_after[HK_SYNC_VDM] == r &&
           copy_is(&rcmd->sync.stamp_copies[0], 1, query(0)) &&
           copy_is(&rcmd->sync.stamp_copies[1], 2, query(0)));
         hk_sync_flush_stamp_copies(rcmd);
         T("render copies follow the render",
           record_count == 1 && records[0].count == 2 &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == r);
      }
   }
}

/* A timestamp-only carrier touches no query word, so submission gives its
 * compute command DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS
 * (hk_query_stamps_conflict() with no recorded range; the flag itself is
 * pinned in hk_query_no_access_test) and the kernel never holds it on the
 * host for an earlier command's stamp. */
static bool
no_query_access(const struct hk_cs *cs)
{
   return !cs->query_access && !cs->query_access_untracked &&
          !cs->query_access_ranges.size;
}

static struct hk_cmd_buffer *
new_host_published_cmd(enum agx_chip chip, bool exact)
{
   struct hk_cmd_buffer *cmd = new_cmd(chip, exact);
   hk_cmd_buffer_device(cmd)->dev.params.features |=
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   return cmd;
}

/* A timestamp-only carrier is the barrier-only compute command only on a chip
 * with AGX_RECORD_CDM_BARRIER_ONLY_COMMAND (G17P). Every other native AGX3
 * chip keeps the carrier's launch: G15S never completes the barrier-only
 * command (mesa#2233). The recording is the out-of-render-pass case of the
 * pipeline timestamp tests: a render, then a top-of-pipe and a later stamp
 * where the kernel publishes stamps on the host. The top-of-pipe stamp ends
 * the render, so the later one gets a carrier of its own. */
static void
test_native_carriers_keep_launch_unless_barrier_only(void)
{
   static const enum agx_chip native[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(native); ++c) {
      const enum agx_chip chip = native[c];
      const bool barrier_only =
         agx_chip_has_record(chip, AGX_RECORD_CDM_BARRIER_ONLY_COMMAND);
      T("only G17P takes the barrier-only command",
        barrier_only == (chip == AGX_CHIP_G17P));

      /* The strong barrier a barrier-only carrier holds. */
      const struct agx3_cdm_barrier_info info = {.chip = chip, .flags = 0x5};
      uint8_t barrier[AGX3_CDM_BARRIER_SIZE];
      T("strong barrier packs", agx3_cdm_barrier_pack(&info, barrier));

      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = new_host_published_cmd(chip, exact);
         struct hk_cs *r = render(cmd);
         stamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
         stamp(cmd, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, 1);
         struct hk_cs *k = last_cs(cmd);
         T("native: the top-of-pipe stamp ends the render", is_end(r, 0));
         T("native: the later stamp has a carrier after the render",
           k != r && k->type == HK_CS_CDM && is_end(k, 1) &&
           (k->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           k->sync.dep[HK_SYNC_VDM].cut == r && no_query_access(k));

         const size_t bytes = (size_t)(k->current - k->start);
         const bool starts_with_barrier =
            bytes >= sizeof(barrier) &&
            !memcmp(k->start, barrier, sizeof(barrier));
         if (barrier_only) {
            T("G17P: the carrier is the barrier alone",
              !k->stats.cmds && bytes == sizeof(barrier) &&
              starts_with_barrier);
         } else {
            T("G15/G16G: the carrier keeps its launch",
              k->stats.cmds == 1 && !starts_with_barrier);
         }
         T("native: recording resolves", submit(new_queue(exact), &cmd, 1));
      }
   }
}

/* Where the kernel publishes stamps on the host, a later stamp is not a copy
 * of the one before: each gets a timestamp-only carrier, and no copy launch
 * reads a stamp still waiting for its writer to retire. Each carrier waits
 * for the command whose stamp precedes it, so the stamps stay in order. */
static void
test_host_published_stamps_get_carriers(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_host_published_cmd(chips[c], exact);
         struct hk_cs *d = dispatch(cmd);
         for (unsigned i = 0; i < 3; ++i)
            stamp_all(cmd, i);
         T("first stamp ends the dispatch", is_end(d, 0));
         T("no copies pend", !cmd->sync.stamp_copy_count && !record_count);
         T("each later stamp has a carrier",
           list_length(&cmd->control_streams) == 3 &&
           stamped_streams(cmd) == 3);
         struct hk_cs *k1 = list_entry(d->node.next, struct hk_cs, node);
         struct hk_cs *k2 = last_cs(cmd);
         T("carriers hold the stamps in order",
           is_end(k1, 1) && is_end(k2, 2) &&
           (k1->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           (k2->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("each carrier follows the stamp before it",
           k1->type == HK_CS_CDM && k2->type == HK_CS_CDM &&
           k1->sync.dep[HK_SYNC_CDM].cut == d &&
           k2->sync.dep[HK_SYNC_CDM].cut == k1 &&
           !k1->sync.dep[HK_SYNC_VDM].cut && !k2->sync.dep[HK_SYNC_VDM].cut);
         T("carriers touch no query word",
           no_query_access(k1) && no_query_access(k2));
         T("host-published recording resolves",
           submit(new_queue(exact), &cmd, 1));
         T("resolved carriers wait for the command before them",
           d->sync.resolved.index < k1->sync.resolved.index && k1->sync.resolved.index < k2->sync.resolved.index &&
           (exact ? k1->sync.resolved.prior[HK_SYNC_CDM] >= d->sync.resolved.index ||
                       k1->sync.resolved.barrier[HK_SYNC_CDM] == d->sync.resolved.index
                  : k1->sync.resolved.barrier[HK_SYNC_CDM] == d->sync.resolved.index) &&
           (exact ? k2->sync.resolved.prior[HK_SYNC_CDM] >= k1->sync.resolved.index ||
                       k2->sync.resolved.barrier[HK_SYNC_CDM] == k1->sync.resolved.index
                  : k2->sync.resolved.barrier[HK_SYNC_CDM] == k1->sync.resolved.index));

         /* After a render: the carrier waits for the render's end stamp. */
         record_count = 0;
         struct hk_cmd_buffer *rcmd = new_host_published_cmd(chips[c], exact);
         struct hk_cs *r = render(rcmd);
         stamp_all(rcmd, 0);
         stamp_all(rcmd, 1);
         struct hk_cs *rk = last_cs(rcmd);
         T("render: the later stamp has a carrier after the render",
           is_end(r, 0) && rk != r && rk->type == HK_CS_CDM &&
           is_end(rk, 1) && !rcmd->sync.stamp_copy_count && !record_count &&
           (rk->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           rk->sync.dep[HK_SYNC_VDM].cut == r && no_query_access(rk));
         T("render: recording resolves", submit(new_queue(exact), &rcmd, 1));
         T("render: the resolved carrier waits for the render alone",
           rk->sync.resolved.barrier[HK_SYNC_VDM] == r->sync.resolved.index &&
           rk->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

         /* A run longer than HK_SYNC_STAMP_CARRIER_RUN: that many carriers,
          * then copies of the last one, so the run does not cost a command
          * per stamp. */
         for (unsigned store_kinds = 0; store_kinds < 2; ++store_kinds) {
            record_count = 0;
            struct hk_cmd_buffer *lcmd = new_host_published_cmd(chips[c], exact);
            struct hk_cs *ld = dispatch(lcmd);
            const unsigned extra = 5;
            const unsigned run = 1 + HK_SYNC_STAMP_CARRIER_RUN + extra;
            for (unsigned i = 0; i < run; ++i) {
               stamp_all(lcmd, i);
               /* Where a carrier needs an executable store, the store's launch
                * gives the carrier kinds of its own (stamp_carrier_launch());
                * the run still counts it. */
               struct hk_cs *last = last_cs(lcmd);
               if (store_kinds && last != ld && last->timestamp.end.handle)
                  last->sync.kind |= HK_SYNC_COMPUTE;
            }
            bool chained = is_end(ld, 0);
            struct hk_cs *prev = ld;
            unsigned q = 1;
            list_for_each_entry(struct hk_cs, cs, &lcmd->control_streams, node) {
               if (cs == ld)
                  continue;
               chained &= is_end(cs, q++) &&
                          cs->sync.dep[HK_SYNC_CDM].cut == prev &&
                          no_query_access(cs) &&
                          (cs->sync.kind & HK_SYNC_STREAM_KINDS) ==
                             (store_kinds ? HK_SYNC_STAMP | HK_SYNC_COMPUTE
                                          : HK_SYNC_STAMP);
               prev = cs;
            }
            T("long run: carriers up to the limit, each after the last",
              chained && q == 1 + HK_SYNC_STAMP_CARRIER_RUN &&
              list_length(&lcmd->control_streams) ==
                 1 + HK_SYNC_STAMP_CARRIER_RUN);
            bool copies = lcmd->sync.stamp_copy_count == extra &&
                          lcmd->sync.stamp_copy_after[HK_SYNC_CDM] == prev &&
                          !record_count;
            for (unsigned i = 0; copies && i < extra; ++i)
               copies &= copy_is(&lcmd->sync.stamp_copies[i],
                                 1 + HK_SYNC_STAMP_CARRIER_RUN + i,
                                 query(HK_SYNC_STAMP_CARRIER_RUN));
            T("long run: the rest copy the last carrier's stamp", copies);
            hk_sync_flush_stamp_copies(lcmd);
            T("long run: one launch after the last carrier",
              record_count == 1 && records[0].count == extra &&
              records[0].cs->sync.dep[HK_SYNC_CDM].cut == prev);
            T("long run resolves", submit(new_queue(exact), &lcmd, 1));
         }

         /* Past a full copy batch too, the run stays a few commands. Also
          * for top-of-pipe stamps (vkd3d-proton initializes a timestamp
          * query heap so): their commands wait for the query resets alone,
          * never for what a full batch reads, so the batch must launch
          * before the next stamp rather than pend to the end. */
         static const VkPipelineStageFlags2 vstages[] = {
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_NONE};
         for (unsigned st = 0; st < ARRAY_SIZE(vstages); ++st) {
            record_count = 0;
            struct hk_cmd_buffer *vcmd = new_host_published_cmd(chips[c], exact);
            dispatch(vcmd);
            const unsigned vrun = 2 * HK_SYNC_STAMP_COPIES + 3;
            for (unsigned i = 0; i < vrun; ++i)
               stamp(vcmd, vstages[st], i);
            hk_sync_flush_stamp_copies(vcmd);
            unsigned launched = 0;
            for (unsigned i = 0; i < record_count; ++i)
               launched += records[i].count;
            T("very long run: every stamp is carried or copied once",
              stamped_streams(vcmd) + launched == vrun &&
              list_length(&vcmd->control_streams) <=
                 2 + HK_SYNC_STAMP_CARRIER_RUN + vrun / HK_SYNC_STAMP_COPIES);
            T("very long run resolves", submit(new_queue(exact), &vcmd, 1));
         }
      }
   }
}

static uint16_t vertex_barrier(const struct hk_cs *r, unsigned sq);

/* Where stamps are host-published, copies that would otherwise launch get
 * timestamp-only carriers of their own when flushed: a launch reads stamps
 * whose writers may not have retired, and the kernel would hold it, and the
 * whole compute queue behind it, until they are published. The carriers read
 * no query word, follow the commands the copies would have read, and stay in
 * recording order. */
static void
test_host_published_copies_get_carriers(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Two stamps and nothing else, flushed as vkEndCommandBuffer does:
          * the leading stamp's carrier, then a carrier for the second. */
         record_count = 0;
         struct hk_cmd_buffer *q2 = new_host_published_cmd(chips[c], exact);
         hk_sync_barrier(q2, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp_all(q2, 10);
         stamp_all(q2, 11);
         T("host-published: second leading stamp is still a pending copy",
           list_is_empty(&q2->control_streams) && q2->sync.lead_ts.handle &&
           q2->sync.stamp_copy_count == 1);
         hk_sync_flush_stamp_copies(q2);
         hk_sync_flush_pending_timestamp(q2);
         struct hk_cs *k0 = list_first_entry(&q2->control_streams,
                                             struct hk_cs, node);
         struct hk_cs *k1 = last_cs(q2);
         T("host-published leading stamps: two carriers, no launch",
           list_length(&q2->control_streams) == 2 && !record_count &&
           !q2->sync.stamp_copy_count && is_end(k0, 10) && is_end(k1, 11) &&
           k0->type == HK_CS_CDM && k1->type == HK_CS_CDM &&
           (k0->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           (k1->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("host-published leading stamps: the second carrier follows the first",
           k1->sync.dep[HK_SYNC_CDM].cut == k0);
         T("host-published leading stamps: carriers touch no query word",
           no_query_access(k0) && no_query_access(k1));
         T("host-published leading stamps resolve",
           submit(new_queue(exact), &q2, 1));
         T("host-published leading stamps: resolved in order",
           k0->sync.resolved.index < k1->sync.resolved.index &&
           (exact ? k1->sync.resolved.prior[HK_SYNC_CDM] >= k0->sync.resolved.index ||
                       k1->sync.resolved.barrier[HK_SYNC_CDM] == k0->sync.resolved.index
                  : k1->sync.resolved.barrier[HK_SYNC_CDM] == k0->sync.resolved.index));

         /* With a render: pending leading copies flush into carriers before the
          * render opens so both begin stamps stay ahead of the render, leaving
          * the render free to take an end stamp. */
         record_count = 0;
         struct hk_cmd_buffer *p = new_cmd(chips[c], exact);
         struct hk_cs *pd = dispatch(p);
         struct hk_cmd_buffer *two = new_host_published_cmd(chips[c], exact);
         hk_sync_barrier(two, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(two, VK_PIPELINE_STAGE_2_NONE, 8);
         stamp_all(two, 9);
         struct hk_cs *rp = render(two);
         stamp_all(two, 10);
         hk_sync_flush_stamp_copies(two);
         struct hk_cs *rk0 = list_first_entry(&two->control_streams,
                                              struct hk_cs, node);
         struct hk_cs *rk1 = list_entry(rk0->node.next, struct hk_cs, node);
         T("host-published render: leading stamps get carriers before the render",
           rk0->type == HK_CS_CDM && rk1->type == HK_CS_CDM &&
           is_end(rk0, 8) && is_end(rk1, 9) && is_end(rp, 10) &&
           !rp->timestamp.vtx_end.handle && !record_count &&
           list_length(&two->control_streams) == 3 &&
           rk0->sync.seq < rk1->sync.seq && rk1->sync.seq < rp->sync.seq &&
           rk1->sync.dep[HK_SYNC_CDM].cut == rk0 &&
           no_query_access(rk0) && no_query_access(rk1));
         struct hk_cmd_buffer *ptwo[] = {p, two};
         T("host-published render resolves", submit(new_queue(exact), ptwo, 2));
         T("host-published render: leading carriers follow earlier work and precede render end",
           rk0->sync.resolved.barrier[HK_SYNC_CDM] == pd->sync.resolved.index &&
           rp->sync.resolved.barrier[HK_SYNC_CDM] == rk1->sync.resolved.index);

         /* Leading copies before a dispatch flush into carriers before the
          * dispatch opens so the begin stamp precedes the dispatch and the
          * end stamp rides on the dispatch itself (Q0 <= Q1 <= work <= Q2 <= Q3). */
         record_count = 0;
         struct hk_cmd_buffer *w = new_host_published_cmd(chips[c], exact);
         hk_sync_barrier(w, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp_all(w, 0);
         stamp_all(w, 1);
         struct hk_cs *wd = dispatch(w);
         stamp_all(w, 2);
         stamp_all(w, 3);
         struct hk_cs *w0 = list_first_entry(&w->control_streams,
                                             struct hk_cs, node);
         struct hk_cs *w1 = list_entry(w0->node.next, struct hk_cs, node);
         struct hk_cs *w3 = last_cs(w);
         bool none = true;
         list_for_each_entry(struct hk_cs, cs, &w->control_streams, node) {
            if (cs != wd)
               none &= no_query_access(cs);
         }
         T("host-published: pending copy gets a carrier before dispatch",
           list_length(&w->control_streams) == 4 && is_end(w0, 0) &&
           is_end(w1, 1) && is_end(wd, 2) && is_end(w3, 3) &&
           !record_count && !w->sync.stamp_copy_count && none &&
           w0->sync.seq < w1->sync.seq && w1->sync.seq < wd->sync.seq &&
           wd->sync.seq < w3->sync.seq);
         T("host-published: carriers stay ordered before and after dispatch",
           w1->sync.dep[HK_SYNC_CDM].cut == w0 &&
           w3->sync.dep[HK_SYNC_CDM].cut == wd);
         T("host-published: later stamp resolves", submit(new_queue(exact), &w, 1));

         /* Leading Q0 and Q1 before a render, then Q2 inside the render:
          * Q0 and Q1 become carriers before the render, and Q2 rides on the
          * render's fragment end ordered after Q1 (Q0 <= Q1 <= Q2). */
         record_count = 0;
         struct hk_cmd_buffer *ip = new_host_published_cmd(chips[c], exact);
         stamp_all(ip, 20);
         stamp_all(ip, 21);
         struct hk_cs *ipr = begin_render(ip);
         stamp_all(ip, 22);
         end_render(ip);
         hk_sync_flush_stamp_copies(ip);
         struct hk_cs *ip0 = list_first_entry(&ip->control_streams,
                                              struct hk_cs, node);
         struct hk_cs *ip1 = list_entry(ip0->node.next, struct hk_cs, node);
         T("host-published in-pass Q2: leading copies become carriers before render",
           !ipr->timestamp.vtx_end.handle && is_end(ip0, 20) &&
           is_end(ip1, 21) && is_end(ipr, 22) && !record_count &&
           list_length(&ip->control_streams) == 3 &&
           ip0->sync.seq < ip1->sync.seq && ip1->sync.seq < ipr->sync.seq &&
           ipr->sync.dep[HK_SYNC_CDM].cut == ip1);
         T("host-published in-pass Q2 resolves",
           submit(new_queue(exact), &ip, 1));

         /* Same with an open pass-merge candidate: leading Q0/Q1 flush before
          * the render, render ends as a candidate, post-pass Q2 rides on
          * render end and pass-merge candidacy still holds. */
         record_count = 0;
         struct hk_cmd_buffer *pm = new_host_published_cmd(chips[c], exact);
         stamp_all(pm, 30);
         stamp_all(pm, 31);
         struct hk_cs *pmr = render(pm);
         pm->pass_merge.valid = true;
         pm->pass_merge.cs = pmr;
         pm->pass_merge.next_seq = pm->sync.next_seq;
         pm->pass_merge.sync_epoch = pm->sync.epoch;
         stamp_all(pm, 32);
         T("host-published pass-merge Q2: candidacy holds",
           pm->pass_merge.valid && pm->pass_merge.sync_epoch == pm->sync.epoch &&
           !pmr->timestamp.vtx_end.handle && is_end(pmr, 32));
         pm->pass_merge.valid = false;
         hk_sync_flush_stamp_copies(pm);
         T("host-published pass-merge Q2: no copy launch needed",
           !record_count && list_length(&pm->control_streams) == 3);
         T("host-published pass-merge Q2 resolves",
           submit(new_queue(exact), &pm, 1));

         /* Over-limit leading copies (> HK_SYNC_STAMP_CARRIER_RUN) before a
          * render with in-pass Q2 keep Q0 on vertex end and stay a value copy
          * launch so Q0 == Q1..Qn <= Q2 without converting late. */
         record_count = 0;
         struct hk_cmd_buffer *ov = new_host_published_cmd(chips[c], exact);
         const unsigned ov_copies = HK_SYNC_STAMP_CARRIER_RUN + 1;
         stamp_all(ov, 40);
         for (unsigned i = 0; i < ov_copies; ++i)
            stamp_all(ov, 41 + i);
         struct hk_cs *ovr = begin_render(ov);
         stamp_all(ov, 60);
         end_render(ov);
         hk_sync_flush_stamp_copies(ov);
         T("host-published over-limit leading copies before render stay value copies",
           same_req(ovr->timestamp.vtx_end, query(40)) && is_end(ovr, 60) &&
           record_count == 1 && records[0].count == ov_copies &&
           copy_is(&records[0].copies[0], 41, query(40)) &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == ovr);
         T("host-published over-limit leading copies resolve",
           submit(new_queue(exact), &ov, 1));

         /* Conversion batch limit: exactly HK_SYNC_STAMP_CARRIER_RUN pending
          * copies convert to carriers; one more stays a single copy launch. */
         for (unsigned over = 0; over < 2; ++over) {
            record_count = 0;
            struct hk_cmd_buffer *bc = new_host_published_cmd(chips[c], exact);
            const unsigned ncopies = HK_SYNC_STAMP_CARRIER_RUN + over;
            stamp_all(bc, 100);
            for (unsigned i = 0; i < ncopies; ++i)
               stamp_all(bc, 101 + i);
            hk_sync_flush_stamp_copies(bc);
            if (!over) {
               T("host-published batch at limit: all copies become carriers",
                 !record_count &&
                 list_length(&bc->control_streams) == 1 + ncopies);
            } else {
               T("host-published batch over limit: keeps one copy launch",
                 record_count == 1 && records[0].count == ncopies &&
                 list_length(&bc->control_streams) == 2);
            }
            T("host-published batch resolves", submit(new_queue(exact), &bc, 1));
         }
      }
   }
}

/* After the open pass-merge candidate a carrier would be a later stream and
 * end the candidacy, so there the later stamp still copies the render's,
 * with host-published stamps too, and the candidacy holds. */
static void
test_host_published_stamps_keep_pass_merge(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_host_published_cmd(chips[c], exact);
         struct hk_cs *r = render(cmd);
         /* As hk_cmd_buffer_end_rendering() leaves a continuable instance. */
         cmd->pass_merge.valid = true;
         cmd->pass_merge.cs = r;
         cmd->pass_merge.next_seq = cmd->sync.next_seq;
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
         stamp_all(cmd, 0);
         stamp_all(cmd, 1);
         T("candidate: no carrier after the candidate render",
           is_end(r, 0) && list_length(&cmd->control_streams) == 1 &&
           last_cs(cmd) == r);
         T("candidate: the later stamp copies the render's",
           cmd->sync.stamp_copy_count == 1 &&
           copy_is(&cmd->sync.stamp_copies[0], 1, query(0)) &&
           cmd->sync.stamp_copy_after[HK_SYNC_VDM] == r && !record_count);
         T("candidate: candidacy holds",
           cmd->pass_merge.valid && cmd->pass_merge.cs == r &&
           cmd->pass_merge.next_seq == cmd->sync.next_seq &&
           cmd->pass_merge.sync_epoch == cmd->sync.epoch);
         hk_sync_flush_stamp_copies(cmd);
         /* Flushed, the copy is a carrier of its own after the render, not
          * a launch that reads the render's stamp before it is published. */
         struct hk_cs *mk = last_cs(cmd);
         T("candidate: the flushed copy is a carrier after the render",
           !record_count && !cmd->sync.stamp_copy_count &&
           list_length(&cmd->control_streams) == 2 && mk != r &&
           mk->type == HK_CS_CDM && is_end(mk, 1) &&
           (mk->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           mk->sync.dep[HK_SYNC_VDM].cut == r && no_query_access(mk));

         /* Once the candidacy has ended, the carrier is back. */
         record_count = 0;
         struct hk_cmd_buffer *ended = new_host_published_cmd(chips[c], exact);
         struct hk_cs *er = render(ended);
         ended->pass_merge.valid = false;
         ended->pass_merge.cs = er;
         ended->pass_merge.next_seq = ended->sync.next_seq;
         stamp_all(ended, 0);
         stamp_all(ended, 1);
         T("no candidate: the later stamp has a carrier",
           list_length(&ended->control_streams) == 2 &&
           is_end(last_cs(ended), 1) && !ended->sync.stamp_copy_count);
      }
   }
}

/* Pending stamp copies must never slide past later work and collapse GPU
 * profiler zones toward zero. Covers all six zone patterns (A-F) across
 * host-published chips and exact/legacy priors, plus the stamp_copies_current()
 * fallback when work intervenes before a carrier can be emitted. */
static void
test_host_published_zone_placement(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Case A: Q0, Q1 (begin), dispatch, Q2 (end). */
         record_count = 0;
         struct hk_cmd_buffer *a = new_host_published_cmd(chips[c], exact);
         stamp_all(a, 0);
         stamp_all(a, 1);
         struct hk_cs *ad = dispatch(a);
         stamp_all(a, 2);
         hk_sync_flush_stamp_copies(a);
         struct hk_cs *a0 = list_first_entry(&a->control_streams,
                                             struct hk_cs, node);
         struct hk_cs *a1 = list_entry(a0->node.next, struct hk_cs, node);
         T("zone A (Q0, Q1, dispatch, Q2): Q1 before dispatch, Q2 at dispatch end",
           list_length(&a->control_streams) == 3 && !record_count &&
           is_end(a0, 0) && is_end(a1, 1) && is_end(ad, 2) &&
           a0->sync.seq < a1->sync.seq && a1->sync.seq < ad->sync.seq &&
           no_query_access(a0) && no_query_access(a1) &&
           submit(new_queue(exact), &a, 1) &&
           a0->sync.resolved.index < a1->sync.resolved.index &&
           a1->sync.resolved.index < ad->sync.resolved.index);

         /* Case B: Q0, Q1 (begin), render, Q2 (end). */
         record_count = 0;
         struct hk_cmd_buffer *b = new_host_published_cmd(chips[c], exact);
         stamp_all(b, 0);
         stamp_all(b, 1);
         struct hk_cs *br = render(b);
         stamp_all(b, 2);
         hk_sync_flush_stamp_copies(b);
         struct hk_cs *b0 = list_first_entry(&b->control_streams,
                                             struct hk_cs, node);
         struct hk_cs *b1 = list_entry(b0->node.next, struct hk_cs, node);
         T("zone B (Q0, Q1, render, Q2): Q1 before render, Q2 at render end",
           list_length(&b->control_streams) == 3 && !record_count &&
           is_end(b0, 0) && is_end(b1, 1) && is_end(br, 2) &&
           b0->sync.seq < b1->sync.seq && b1->sync.seq < br->sync.seq &&
           no_query_access(b0) && no_query_access(b1) &&
           submit(new_queue(exact), &b, 1) &&
           b1->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           br->sync.resolved.barrier[HK_SYNC_CDM] == b1->sync.resolved.index);

         /* Case C: render (pass-merge candidate), Q0 (end), Q1 TOP_OF_PIPE
          * (begin), dispatch, Q2 (end). */
         record_count = 0;
         struct hk_cmd_buffer *cc = new_host_published_cmd(chips[c], exact);
         struct hk_cs *cr = render(cc);
         cc->pass_merge.valid = true;
         cc->pass_merge.cs = cr;
         cc->pass_merge.next_seq = cc->sync.next_seq;
         cc->pass_merge.sync_epoch = cc->sync.epoch;
         stamp_all(cc, 0);
         stamp(cc, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 1);
         T("zone C: pass-merge candidacy holds until dispatch opens",
           cc->pass_merge.valid && cc->sync.stamp_copy_count == 1 &&
           list_length(&cc->control_streams) == 1);
         struct hk_cs *cd = dispatch(cc);
         stamp_all(cc, 2);
         hk_sync_flush_stamp_copies(cc);
         struct hk_cs *ck = list_entry(cr->node.next, struct hk_cs, node);
         T("zone C (candidate render, Q0, Q1 TOP_OF_PIPE, dispatch, Q2): Q1 before dispatch",
           list_length(&cc->control_streams) == 3 && !record_count &&
           is_end(cr, 0) && ck != cd && ck->type == HK_CS_CDM &&
           is_end(ck, 1) && is_end(cd, 2) &&
           cr->sync.seq < ck->sync.seq && ck->sync.seq < cd->sync.seq &&
           no_query_access(ck) && submit(new_queue(exact), &cc, 1) &&
           ck->sync.resolved.barrier[HK_SYNC_VDM] == cr->sync.resolved.index &&
           ck->sync.resolved.index < cd->sync.resolved.index);

         /* Case D: Case C with ALL_COMMANDS and a render->compute barrier. */
         record_count = 0;
         struct hk_cmd_buffer *dd = new_host_published_cmd(chips[c], exact);
         struct hk_cs *dr = render(dd);
         dd->pass_merge.valid = true;
         dd->pass_merge.cs = dr;
         dd->pass_merge.next_seq = dd->sync.next_seq;
         dd->pass_merge.sync_epoch = dd->sync.epoch;
         stamp_all(dd, 0);
         stamp_all(dd, 1);
         hk_sync_barrier(dd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
         struct hk_cs *dc = dispatch(dd);
         stamp_all(dd, 2);
         hk_sync_flush_stamp_copies(dd);
         struct hk_cs *dk = list_entry(dr->node.next, struct hk_cs, node);
         T("zone D (candidate render, Q0, Q1 ALL, barrier, dispatch, Q2): Q1 before dispatch",
           list_length(&dd->control_streams) == 3 && !record_count &&
           is_end(dr, 0) && dk != dc && dk->type == HK_CS_CDM &&
           is_end(dk, 1) && is_end(dc, 2) &&
           dr->sync.seq < dk->sync.seq && dk->sync.seq < dc->sync.seq &&
           no_query_access(dk) && submit(new_queue(exact), &dd, 1) &&
           dk->sync.resolved.barrier[HK_SYNC_VDM] == dr->sync.resolved.index &&
           dc->sync.resolved.barrier[HK_SYNC_VDM] == dr->sync.resolved.index &&
           dk->sync.resolved.index < dc->sync.resolved.index);

         /* Case E: >8 stamps in a row, dispatch, end. Overflow copy keeps the
          * copy launch reading the 9th carrier (before work), never converting
          * into a late carrier after work. */
         record_count = 0;
         struct hk_cmd_buffer *ee = new_host_published_cmd(chips[c], exact);
         struct hk_cs *ed0 = dispatch(ee);
         for (unsigned i = 0; i <= HK_SYNC_STAMP_CARRIER_RUN + 1; ++i)
            stamp_all(ee, i);
         struct hk_cs *ec8 = last_cs(ee);
         struct hk_cs *ed1 = dispatch(ee);
         stamp_all(ee, HK_SYNC_STAMP_CARRIER_RUN + 2);
         hk_sync_flush_stamp_copies(ee);
         T("zone E (>8 stamps in a row, dispatch, end): overflow stays value copy of carrier 9",
           is_end(ed0, 0) && is_end(ec8, HK_SYNC_STAMP_CARRIER_RUN) &&
           is_end(ed1, HK_SYNC_STAMP_CARRIER_RUN + 2) &&
           ec8->sync.seq < ed1->sync.seq && record_count == 1 &&
           records[0].count == 1 &&
           copy_is(&records[0].copies[0], HK_SYNC_STAMP_CARRIER_RUN + 1,
                   query(HK_SYNC_STAMP_CARRIER_RUN)) &&
           records[0].cs->sync.dep[HK_SYNC_CDM].cut == ec8 &&
           submit(new_queue(exact), &ee, 1) &&
           ec8->sync.resolved.index < ed1->sync.resolved.index);

         /* Case F: two stamps inside one render, dispatch, end. */
         record_count = 0;
         struct hk_cmd_buffer *ff = new_host_published_cmd(chips[c], exact);
         struct hk_cs *fr = begin_render(ff);
         stamp_all(ff, 0);
         stamp_all(ff, 1);
         end_render(ff);
         struct hk_cs *fd = dispatch(ff);
         stamp_all(ff, 2);
         hk_sync_flush_stamp_copies(ff);
         struct hk_cs *fk = list_entry(fr->node.next, struct hk_cs, node);
         T("zone F (two stamps inside render, dispatch, end): Q1 before dispatch",
           list_length(&ff->control_streams) == 3 && !record_count &&
           is_end(fr, 0) && fk != fd && fk->type == HK_CS_CDM &&
           is_end(fk, 1) && is_end(fd, 2) &&
           fr->sync.seq < fk->sync.seq && fk->sync.seq < fd->sync.seq &&
           no_query_access(fk) && submit(new_queue(exact), &ff, 1) &&
           fk->sync.resolved.barrier[HK_SYNC_VDM] == fr->sync.resolved.index &&
           fk->sync.resolved.index < fd->sync.resolved.index);

         /* Mid-pass render split after an in-pass copy: stamp_copies_current()
          * refuses late carrier conversion after the second render stream so
          * Q1 stays a value copy of the first render stream's end stamp. */
         record_count = 0;
         struct hk_cmd_buffer *sp = new_host_published_cmd(chips[c], exact);
         struct hk_cs *sr1 = begin_render(sp);
         stamp_all(sp, 0);
         stamp_all(sp, 1);
         sp->current_cs.gfx = NULL;
         struct hk_cs *sr2 = test_alloc(sizeof(*sr2));
         sr2->type = HK_CS_VDM;
         list_addtail(&sr2->node, &sp->control_streams);
         sp->current_cs.gfx = sr2;
         hk_sync_stream_created(sp, sr2, &sp->current_cs.gfx, false);
         sr2->stats.cmds++;
         end_render(sp);
         struct hk_cs *sd = dispatch(sp);
         stamp_all(sp, 2);
         hk_sync_flush_stamp_copies(sp);
         T("mid-pass split: Q1 stays value copy of first render stream",
           is_end(sr1, 0) && !sr2->timestamp.end.handle && is_end(sd, 2) &&
           record_count == 1 && records[0].count == 1 &&
           copy_is(&records[0].copies[0], 1, query(0)) &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == sr1 &&
           submit(new_queue(exact), &sp, 1));

         /* Open independent compute stream staying open across a render with
          * in-pass copies, accepting a second dispatch, and then closing on a
          * barrier + third dispatch: the append to the open stream locks the
          * pending batch to a value copy so closing the stream later cannot
          * convert Q1 into a post-barrier carrier waiting on D1. */
         record_count = 0;
         struct hk_cmd_buffer *oc = new_host_published_cmd(chips[c], exact);
         struct hk_cs *od0 = dispatch(oc);
         struct hk_cs *or0 = begin_render(oc);
         stamp(oc, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, 0);
         stamp(oc, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, 1);
         end_render(oc);
         struct hk_cs *od1 = dispatch(oc);
         T("open compute across render: reuses stream and locks copy",
           od1 == od0 && oc->sync.stamp_copy_count == 1 &&
           oc->sync.stamp_copy_must_copy && !record_count);
         hk_sync_barrier(oc, HK_SYNC_ALL, HK_SYNC_COMPUTE);
         struct hk_cs *od2 = dispatch(oc);
         T("open compute closed by barrier: Q1 still pending, not a post-barrier carrier",
           od2 != od0 && oc->sync.stamp_copy_count == 1 && !record_count &&
           !od2->timestamp.end.handle);
         stamp_all(oc, 2);
         hk_sync_flush_stamp_copies(oc);
         T("open compute across render: flushes as value copy of render end",
           is_end(od2, 2) && record_count == 1 && records[0].count == 1 &&
           copy_is(&records[0].copies[0], 1, query(0)) &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == or0 &&
           submit(new_queue(exact), &oc, 1));
      }
   }

   /* G16G (start-stamps-ordered + host-published): Cases D and F place Q1
    * ahead of the dispatch with zero copy launches. */
   for (unsigned exact = 0; exact < 2; ++exact) {
      record_count = 0;
      struct hk_cmd_buffer *g16d = new_host_published_cmd(AGX_CHIP_G16G, exact);
      struct hk_cs *r = render(g16d);
      g16d->pass_merge.valid = true;
      g16d->pass_merge.cs = r;
      g16d->pass_merge.next_seq = g16d->sync.next_seq;
      g16d->pass_merge.sync_epoch = g16d->sync.epoch;
      stamp_all(g16d, 0);
      stamp_all(g16d, 1);
      hk_sync_barrier(g16d, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cs *d = dispatch(g16d);
      stamp_all(g16d, 2);
      hk_sync_flush_stamp_copies(g16d);
      struct hk_cs *k = list_entry(r->node.next, struct hk_cs, node);
      T("zone D on G16G: Q1 before dispatch, no copy launch",
        list_length(&g16d->control_streams) == 3 && !record_count &&
        is_end(r, 0) && is_end(k, 1) && is_end(d, 2) &&
        r->sync.seq < k->sync.seq && k->sync.seq < d->sync.seq &&
        no_query_access(k) && submit(new_queue(exact), &g16d, 1));

      record_count = 0;
      struct hk_cmd_buffer *g16f = new_host_published_cmd(AGX_CHIP_G16G, exact);
      struct hk_cs *fr = begin_render(g16f);
      stamp_all(g16f, 0);
      stamp_all(g16f, 1);
      end_render(g16f);
      struct hk_cs *fd = dispatch(g16f);
      stamp_all(g16f, 2);
      hk_sync_flush_stamp_copies(g16f);
      struct hk_cs *fk = list_entry(fr->node.next, struct hk_cs, node);
      T("zone F on G16G: Q1 before dispatch, no copy launch",
        list_length(&g16f->control_streams) == 3 && !record_count &&
        is_end(fr, 0) && is_end(fk, 1) && is_end(fd, 2) &&
        fr->sync.seq < fk->sync.seq && fk->sync.seq < fd->sync.seq &&
        no_query_access(fk) && submit(new_queue(exact), &g16f, 1));
   }

   /* Allocation failure partway through stamp_copies_carry() records an
    * out-of-host-memory error on the command buffer rather than silently
    * dropping remaining timestamps. */
   record_count = 0;
   struct hk_cmd_buffer *oom = new_host_published_cmd(AGX_CHIP_G17C, true);
   stamp_all(oom, 0);
   stamp_all(oom, 1);
   stamp_all(oom, 2);
   cs_alloc_calls = 0;
   cs_alloc_fail_after = 2; /* lead carrier + first copy carrier succeed; second fails */
   hk_sync_flush_stamp_copies(oom);
   cs_alloc_fail_after = 0;
   T("carrier allocation failure mid-batch records command-buffer error",
     vk_command_buffer_has_error(&oom->vk) &&
     vk_command_buffer_get_record_result(&oom->vk) ==
        VK_ERROR_OUT_OF_HOST_MEMORY);
}

/* Renders that follow one another in one command buffer, each with an end
 * stamp and the next zone's begin stamp: no carrier goes between two renders.
 * The begin stamps stay value copies of the render before them and share one
 * launch at the end. Stamps after a pass-merge candidate that the next render
 * does not continue, and stamps inside the render pass instance. A single
 * such render at the end of the command buffer still gets a carrier. */
static void
test_host_published_render_zones_share_a_launch(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips) + 1; ++c) {
      const enum agx_chip chip =
         c < ARRAY_SIZE(chips) ? chips[c] : AGX_CHIP_G16G;
      for (unsigned exact = 0; exact < 2; ++exact) {
         for (unsigned in_pass = 0; in_pass < 2; ++in_pass) {
            for (unsigned n = 1; n <= 4; ++n) {
               record_count = 0;
               struct hk_cmd_buffer *cmd = new_host_published_cmd(chip, exact);
               struct hk_cs *r[4];
               for (unsigned i = 0; i < n; ++i) {
                  r[i] = begin_render(cmd);
                  if (in_pass) {
                     stamp_all(cmd, 2 * i);
                     stamp_all(cmd, 2 * i + 1);
                     end_render(cmd);
                  } else {
                     end_render(cmd);
                     cmd->pass_merge.valid = true;
                     cmd->pass_merge.cs = r[i];
                     cmd->pass_merge.next_seq = cmd->sync.next_seq;
                     cmd->pass_merge.sync_epoch = cmd->sync.epoch;
                     stamp_all(cmd, 2 * i);
                     stamp_all(cmd, 2 * i + 1);
                  }
               }
               cmd->pass_merge.valid = false;
               hk_sync_flush_stamp_copies(cmd);

               bool ends = true, copies = true;
               for (unsigned i = 0; i < n; ++i)
                  ends &= is_end(r[i], 2 * i);
               if (n == 1) {
                  T("render zones: a lone copy is a carrier",
                    ends && !record_count && is_end(last_cs(cmd), 1) &&
                    list_length(&cmd->control_streams) == 2);
               } else {
                  for (unsigned i = 0; i < n; ++i) {
                     copies &= record_count == 1 && records[0].count == n &&
                               copy_is(&records[0].copies[i], 2 * i + 1,
                                       query(2 * i));
                  }
                  T("render zones: no carrier between renders, one copy launch",
                    ends && copies &&
                    list_length(&cmd->control_streams) == n + 1 &&
                    records[0].cs == last_cs(cmd) &&
                    records[0].cs->sync.dep[HK_SYNC_VDM].cut == r[n - 1]);
               }
               T("render zones resolve", submit(new_queue(exact), &cmd, 1));
            }
         }
      }
   }
}

/* Work or a wider scope between two stamps keeps them distinct. */
static void
test_stamps_with_work_stay_distinct(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         struct hk_cs *d0 = dispatch(cmd);
         stamp_all(cmd, 0);
         struct hk_cs *d1 = dispatch(cmd);
         stamp_all(cmd, 1);
         struct hk_cs *r = render(cmd);
         stamp_all(cmd, 2);
         T("each stamp after work ends that work",
           d0 != d1 && is_end(d0, 0) && is_end(d1, 1) && is_end(r, 2) &&
           !cmd->sync.stamp_copy_count);
         T("later stamped work follows the earlier stamp",
           d1->sync.dep[HK_SYNC_CDM].cut == d0 ||
           cdm_stamp_queue_ordered(chips[c], exact));

         /* Work in a stream recorded before the latest one: the open
          * compute stream stays open across a render that does not wait
          * for it, so the next stamp must not copy the render's. */
         struct hk_cmd_buffer *open = new_cmd(chips[c], exact);
         struct hk_cs *cs = dispatch(open);
         struct hk_cs *r1 = render(open);
         T("compute stays open across the independent render",
           open->current_cs.cs == cs);
         stamp_all(open, 0);
         T("stamp ends the render, waiting for the open compute",
           is_end(r1, 0) && r1->sync.dep[HK_SYNC_CDM].cut == cs);

         /* A barrier between them that orders the second stamp after more
          * than the first waited for. */
         struct hk_cmd_buffer *bar = new_cmd(chips[c], exact);
         struct hk_cs *r2 = render(bar);
         stamp(bar, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0);
         struct hk_cs *dd = dispatch(bar);
         stamp(bar, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);
         hk_sync_barrier(bar, HK_SYNC_GFX, HK_SYNC_ALL);
         stamp(bar, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 2);
         struct hk_cs *k = last_cs(bar);
         T("stamp ordered after more work gets a command of its own",
           is_end(r2, 0) && is_end(dd, 1) && k != dd && is_end(k, 2) &&
           k->sync.dep[HK_SYNC_VDM].cut == r2 &&
           !bar->sync.stamp_copy_count);
         T("distinct stamps resolve", submit(new_queue(exact), &bar, 1));
      }
   }
}

/* Copies launch together: one, several, and a full batch, which the next
 * carrier takes when it follows the stamps they read. */
static void
test_batched_copies(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      record_count = 0;
      struct hk_cmd_buffer *cmd = new_cmd(chips[c], false);
      render(cmd);
      stamp(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
      stamp_all(cmd, 1);
      struct hk_cs *k = last_cs(cmd);
      stamp_all(cmd, 2);
      T("one pending copy", cmd->sync.stamp_copy_count == 1 &&
                            copy_is(&cmd->sync.stamp_copies[0], 2, query(1)));
      hk_sync_flush_stamp_copies(cmd);
      T("one copy, one launch",
        record_count == 1 && records[0].count == 1 &&
        records[0].cs->sync.dep[HK_SYNC_CDM].cut == k);

      /* A full batch, then a stamp with no room. */
      record_count = 0;
      struct hk_cmd_buffer *full = new_cmd(chips[c], false);
      render(full);
      stamp(full, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);
      stamp_all(full, 1);
      struct hk_cs *k1 = last_cs(full);
      for (unsigned i = 0; i < HK_SYNC_STAMP_COPIES; ++i)
         stamp_all(full, 2 + i);
      T("a full batch is pending, nothing launched",
        full->sync.stamp_copy_count == HK_SYNC_STAMP_COPIES &&
        !record_count && last_cs(full) == k1);
      stamp_all(full, 2 + HK_SYNC_STAMP_COPIES);
      struct hk_cs *k2 = last_cs(full);
      T("the next stamp's carrier launches the batch",
        k2 != k1 && is_end(k2, 2 + HK_SYNC_STAMP_COPIES) &&
        record_count == 1 && records[0].cs == k2 &&
        records[0].count == HK_SYNC_STAMP_COPIES &&
        k2->sync.dep[HK_SYNC_CDM].cut == k1 && !full->sync.stamp_copy_count);
      bool all = true;
      for (unsigned i = 0; i < HK_SYNC_STAMP_COPIES; ++i)
         all &= copy_is(&records[0].copies[i], 2 + i, query(1));
      T("batch keeps every pair in order", all);
      T("a launch keeps the carrier a timestamp stream",
        (k2->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
      stamp_all(full, 3 + HK_SYNC_STAMP_COPIES);
      T("the run continues from the new carrier",
        full->sync.stamp_copy_count == 1 &&
        copy_is(&full->sync.stamp_copies[0], 3 + HK_SYNC_STAMP_COPIES,
                query(2 + HK_SYNC_STAMP_COPIES)));

      /* Copies of two runs, from different commands, in one launch. */
      record_count = 0;
      struct hk_cmd_buffer *two = new_cmd(chips[c], false);
      struct hk_cs *d0 = dispatch(two);
      stamp_all(two, 0);
      stamp_all(two, 1);
      struct hk_cs *d1 = dispatch(two);
      stamp_all(two, 2);
      stamp_all(two, 3);
      T("two runs pend two copies",
        two->sync.stamp_copy_count == 2 &&
        copy_is(&two->sync.stamp_copies[0], 1, d0->timestamp.end) &&
        copy_is(&two->sync.stamp_copies[1], 3, d1->timestamp.end) &&
        two->sync.stamp_copy_after[HK_SYNC_CDM] == d1);
      hk_sync_flush_stamp_copies(two);
      T("two runs, one launch after both",
        record_count == 1 && records[0].count == 2 &&
        records[0].cs->sync.dep[HK_SYNC_CDM].cut == d1);
   }
}

/* Later stamps inside one render pass instance copy the render's end stamp.
 * The copies pend with the command buffer's others and launch together in a
 * timestamp-only command after the render; a full batch launches first. */
static void
test_in_pass_copies(void)
{
   const unsigned counts[] = {1, HK_SYNC_STAMP_COPIES + 8};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
         const unsigned n = counts[ci];
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], false);
         struct hk_cs *r = begin_render(cmd);
         stamp_all(cmd, 0);
         for (unsigned i = 1; i <= n; ++i)
            stamp_all(cmd, i);
         T("first in-pass stamp ends the render", is_end(r, 0));
         T("no post-graphics stream for in-pass copies",
           !cmd->current_cs.post_gfx);

         /* A batch that filled inside the pass launched there, after the
          * render. */
         const unsigned early = n > HK_SYNC_STAMP_COPIES;
         const unsigned rest = n - early * HK_SYNC_STAMP_COPIES;
         bool full = record_count == early;
         if (early) {
            const struct hk_cs *f = records[0].cs;
            full &= records[0].count == HK_SYNC_STAMP_COPIES &&
                    f->sync.dep[HK_SYNC_VDM].cut == r &&
                    (f->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP;
            for (unsigned i = 0; full && i < HK_SYNC_STAMP_COPIES; ++i)
               full &= copy_is(&records[0].copies[i], 1 + i, query(0));
         }
         T("a full in-pass batch launches after the render", full);
         T("later in-pass stamps pend as copies of the render's",
           cmd->sync.stamp_copy_count == rest &&
           cmd->sync.stamp_copy_after[HK_SYNC_VDM] == r &&
           copy_is(&cmd->sync.stamp_copies[rest - 1], n, query(0)));

         end_render(cmd);
         T("ending the render launches nothing", record_count == early);
         hk_sync_flush_stamp_copies(cmd);
         const struct hk_cs *f = last_cs(cmd);
         bool all = record_count == early + 1 && records[early].cs == f &&
                    records[early].count == rest;
         for (unsigned i = 0; all && i < rest; ++i) {
            all &= copy_is(&records[early].copies[i],
                           1 + early * HK_SYNC_STAMP_COPIES + i, query(0));
         }
         T("the rest launch once, in a timestamp command after the render",
           all && f->sync.dep[HK_SYNC_VDM].cut == r &&
           (f->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("in-pass copies resolve", submit(new_queue(false), &cmd, 1));
      }
   }
}

/* vkCmdCopyQueryPoolResults, as hk_CmdCopyQueryPoolResults() records it:
 * the pending stamps and copies first, then a stream of every kind after
 * every earlier stream (hk_query_command_cs()). */
static struct hk_cs *
copy_query_results(struct hk_cmd_buffer *cmd)
{
   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_sync_flush_pending_timestamp(cmd);
   hk_sync_flush_stamp_copies(cmd);
   hk_sync_end_cs_if_timestamped(cmd);
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, cmd->current_cs.cs, dep);
   struct hk_cs *cs = hk_sync_get_cs_after(cmd, dep);
   cs->stats.cmds++;
   cmd->sync.kind_override = 0;
   return cs;
}

/* A render whose pass instance writes several timestamps: its end stamp and
 * copies of it. */
static struct hk_cs *
profiled_render(struct hk_cmd_buffer *cmd, uint32_t q, unsigned stamps)
{
   struct hk_cs *r = begin_render(cmd);
   for (unsigned i = 0; i < stamps; ++i)
      stamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, q + i);
   end_render(cmd);
   return r;
}

/* Timestamp copies write query memory only. A render or dispatch recorded
 * after them waits for the work its barriers name, never for the copies,
 * whatever stages the barrier names. */
static void
test_copies_order_no_application_work(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);

         /* Render, stamps inside and after it, then an unrelated render
          * behind a barrier from every graphics stage, then another behind
          * an ALL_COMMANDS barrier. */
         struct hk_cs *r0 = profiled_render(cmd, 0, 3);
         stamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
         T("stamps of a profiled render pend as copies",
           is_end(r0, 0) && cmd->sync.stamp_copy_count == 3 &&
           list_length(&cmd->control_streams) == 1 && !record_count);
         hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_ALL);
         struct hk_cs *r1 = profiled_render(cmd, 4, 2);
         T("render after a graphics barrier waits for the render alone",
           r1->sync.dep[HK_SYNC_VDM].cut == r0 &&
           !r1->sync.dep[HK_SYNC_CDM].cut &&
           !r1->sync.dep_ta[HK_SYNC_CDM].cut);
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *r2 = render(cmd);
         T("render after an ALL_COMMANDS barrier skips the copies",
           r2->sync.dep[HK_SYNC_VDM].cut == r1 &&
           !r2->sync.dep[HK_SYNC_CDM].cut);
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *d = dispatch(cmd);
         T("dispatch after an ALL_COMMANDS barrier skips the copies",
           d->sync.dep[HK_SYNC_VDM].cut == r2 &&
           !d->sync.dep[HK_SYNC_CDM].cut);
         T("only CDM work so far is application work",
           list_length(&cmd->control_streams) == 4 && !record_count &&
           cmd->sync.stamp_copy_count == 4);

         /* The end of the command buffer: one launch in a command of its
          * own, after both renders, never in the open dispatch's stream. */
         hk_sync_flush_stamp_copies(cmd);
         struct hk_cs *f = last_cs(cmd);
         T("copies launch once, in their own timestamp command",
           record_count == 1 && records[0].count == 4 && records[0].cs == f &&
           f != d && f->sync.dep[HK_SYNC_VDM].cut == r2 &&
           (f->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("profiled renders resolve", submit(new_queue(exact), &cmd, 1));

         /* An open dispatch recorded after the profiled render, which it
          * does not wait for, keeps its own requirements when the copies
          * launch. */
         record_count = 0;
         struct hk_cmd_buffer *open = new_cmd(chips[c], exact);
         struct hk_cs *pr = profiled_render(open, 0, 2);
         struct hk_cs *od = dispatch(open);
         T("the dispatch is independent of the profiled render",
           open->current_cs.cs == od && !od->sync.dep[HK_SYNC_VDM].cut);
         hk_sync_flush_stamp_copies(open);
         struct hk_cs *of = last_cs(open);
         T("copies do not ride on the open dispatch",
           record_count == 1 && records[0].cs == of && of != od &&
           !od->sync.dep[HK_SYNC_VDM].cut &&
           of->sync.dep[HK_SYNC_VDM].cut == pr &&
           (of->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("open dispatch and copies resolve",
           submit(new_queue(exact), &open, 1));
      }
   }
}

/* What does read the results waits for the copies: a query result copy, the
 * work a transfer barrier orders after that copy, and a host-visibility
 * flush after it. */
static void
test_copy_consumers_wait(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         struct hk_cs *r0 = profiled_render(cmd, 0, 3);
         struct hk_cs *qc = copy_query_results(cmd);
         T("result copy launches the pending copies first",
           record_count == 1 && records[0].count == 2 &&
           !cmd->sync.stamp_copy_count);
         struct hk_cs *f = records[0].cs;
         T("copies follow the render, the result copy follows the copies",
           f != qc && f->sync.dep[HK_SYNC_VDM].cut == r0 &&
           (f->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           qc->sync.dep[HK_SYNC_CDM].cut == f &&
           qc->sync.dep[HK_SYNC_VDM].cut == r0);

         /* TRANSFER_WRITE -> SHADER_READ: the consumer waits for the result
          * copy, and so for the copies before it. */
         hk_sync_barrier(cmd, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COPY_BIT),
                         hk_sync_kinds_dst(
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
         hk_cmd_buffer_end_compute(cmd);
         struct hk_cs *d = dispatch(cmd);
         T("shader after a transfer barrier waits for the result copy",
           d->sync.dep[HK_SYNC_CDM].cut == qc);
         hk_sync_barrier(cmd, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COPY_BIT),
                         hk_sync_kinds_dst(
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
         struct hk_cs *r1 = render(cmd);
         T("render after a transfer barrier waits for the result copy",
           r1->sync.dep[HK_SYNC_CDM].cut == d ||
           r1->sync.dep[HK_SYNC_CDM].cut == qc);

         /* TRANSFER_WRITE -> HOST_READ, as hk_CmdPipelineBarrier2() records
          * the host-visibility flush on M5 and G17P. */
         struct hk_cmd_buffer *host = new_cmd(chips[c], exact);
         profiled_render(host, 0, 2);
         struct hk_cs *hq = copy_query_results(host);
         const uint16_t src = hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COPY_BIT);
         hk_sync_barrier(host, src,
                         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_HOST_BIT));
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         hk_sync_src_dep(host, src, host->current_cs.cs, dep);
         host->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *flush = hk_sync_get_cs_after(host, dep);
         host->sync.kind_override = 0;
         T("host flush follows the result copy",
           flush && (flush == hq || flush->sync.dep[HK_SYNC_CDM].cut == hq));
         T("consumers resolve", submit(new_queue(exact), &cmd, 1) &&
                                submit(new_queue(exact), &host, 1));
      }
   }
}

/* An end timestamp attached to a render pass-merge candidate (or a covered
 * copy of it) keeps pass_merge.sync_epoch current so the next compatible
 * render pass instance can still merge into the same render stream, and a
 * merged pass that already carries an end stamp never lets an in-pass
 * TOP_OF_PIPE stamp take start on a start-stamp-ordered chip. */
static void
test_pass_merge_end_stamp(void)
{
   const enum agx_chip merge_chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C};
   for (unsigned c = 0; c < ARRAY_SIZE(merge_chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         record_count = 0;
         struct hk_cmd_buffer *cmd = new_cmd(merge_chips[c], exact);
         struct hk_cs *r = render(cmd);

         cmd->pass_merge.valid = true;
         cmd->pass_merge.cs = r;
         cmd->pass_merge.next_seq = cmd->sync.next_seq;
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
         cmd->render_pack.tail_open = true;
         cmd->render_pack.tail_stream = r;
         cmd->render_pack.tail_seq = r->sync.seq;
         cmd->render_pack.tail_next_seq = cmd->sync.next_seq;
         cmd->render_pack.tail_epoch = cmd->sync.epoch;

         stamp_all(cmd, 0);
         T("post-pass end stamp preserves pass_merge and render_pack tail epoch",
           is_end(r, 0) && list_length(&cmd->control_streams) == 1 &&
           cmd->pass_merge.sync_epoch == cmd->sync.epoch &&
           cmd->render_pack.tail_epoch == cmd->sync.epoch);

         /* A dirty tail_epoch must not be overwritten by a later end stamp. */
         struct hk_cmd_buffer *dirty = new_cmd(merge_chips[c], exact);
         struct hk_cs *dr = render(dirty);
         dirty->render_pack.tail_open = true;
         dirty->render_pack.tail_stream = dr;
         dirty->render_pack.tail_seq = dr->sync.seq;
         dirty->render_pack.tail_next_seq = dirty->sync.next_seq;
         dirty->render_pack.tail_epoch = dirty->sync.epoch;
         dirty->sync.epoch++;
         stamp_all(dirty, 0);
         T("dirty render_pack tail_epoch is not clobbered by post-pass stamp",
           is_end(dr, 0) && dirty->render_pack.tail_epoch != dirty->sync.epoch);

         stamp_all(cmd, 1);
         T("covered copy after end stamp preserves pass_merge epoch",
           list_length(&cmd->control_streams) == 1 &&
           cmd->sync.stamp_copy_count == 1 &&
           copy_is(&cmd->sync.stamp_copies[0], 1, query(0)) &&
           cmd->pass_merge.sync_epoch == cmd->sync.epoch);

         /* Merge the next pass instance onto the same render stream. */
         cmd->pass_merge.valid = false;
         cmd->current_cs.gfx = r;
         hk_sync_merge_rendering(cmd, r);
         stamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
         T("in-pass TOP_OF_PIPE on end-stamped merged pass never takes start",
           !r->timestamp.start.handle && is_end(r, 0) &&
           cmd->sync.stamp_copy_count == 2 &&
           copy_is(&cmd->sync.stamp_copies[1], 2, query(0)));
         stamp_all(cmd, 3);
         T("second pass end stamp queues as a copy of the merged end stamp",
           cmd->sync.stamp_copy_count == 3 &&
           copy_is(&cmd->sync.stamp_copies[2], 3, query(0)) &&
           list_length(&cmd->control_streams) == 1 && !record_count);
         end_render(cmd);

         hk_sync_flush_stamp_copies(cmd);
         T("all merged pass copies flush in one timestamp-only stream",
           record_count == 1 && records[0].count == 3 &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == r &&
           (records[0].cs->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);
         T("merged end-stamped pass resolves",
           submit(new_queue(exact), &cmd, 1));
      }
   }
}

/* vkCmdResetQueryPool on a timestamp pool, as hk_CmdResetQueryPool()
 * records it: one reset launch in the stream hk_query_reset_cs() returns. */
static struct hk_cs *
reset_stamps(struct hk_cmd_buffer *cmd)
{
   cmd->sync.kind_override = HK_SYNC_QRESET;
   struct hk_cs *cs = hk_query_reset_cs(cmd);
   cs->stats.cmds++;
   cmd->sync.kind_override = 0;
   hk_sync_query_reset_done(cmd, cs);
   return cs;
}

/* The barrier field a render's vertex half was given. */
static uint16_t
vertex_barrier(const struct hk_cs *r, unsigned sq)
{
   return r->sync.resolved.ta_split ? r->sync.resolved.barrier_ta[sq] : r->sync.resolved.barrier[sq];
}

/* A timestamp query reset is ordered against the timestamps and query
 * commands that use its queries, not against application work or other
 * timestamp resets. */
static void
test_timestamp_resets_order_query_work_only(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Within one command buffer. */
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         struct hk_cs *d0 = dispatch(cmd);
         struct hk_cs *z0 = reset_stamps(cmd);
         T("reset waits for earlier work",
           z0 == d0 || z0->sync.dep[HK_SYNC_CDM].cut == d0);
         T("reset is a reset stream",
           (z0->sync.kind & HK_SYNC_QRESET) &&
           cmd->sync.last[util_logbase2(HK_SYNC_QRESET)][HK_SYNC_CDM] == z0);
         hk_cmd_buffer_end_compute(cmd);
         struct hk_cs *z1 = reset_stamps(cmd);
         T("second reset does not wait for the first",
           z1 != z0 && (!z1->sync.dep[HK_SYNC_CDM].cut ||
                        z1->sync.dep[HK_SYNC_CDM].cut == d0));
         hk_cmd_buffer_end_compute(cmd);
         struct hk_cs *r = begin_render(cmd);
         T("render does not wait for the resets",
           !r->sync.dep[HK_SYNC_CDM].cut && !r->sync.dep_ta[HK_SYNC_CDM].cut);
         stamp(cmd, VK_PIPELINE_STAGE_2_NONE, 0);
         T("top-of-pipe stamp in the pass waits for the resets",
           r->sync.dep[HK_SYNC_CDM].cut == z1);
         end_render(cmd);
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, NULL, dep);
         T("query command follows the resets",
           dep[HK_SYNC_CDM].cut && dep[HK_SYNC_CDM].cut->sync.seq >= z1->sync.seq);

         /* Reset-only command buffers ahead of a stamped render, in one
          * submission. */
         struct hk_cmd_buffer *a = new_cmd(chips[c], exact);
         struct hk_cs *za = reset_stamps(a);
         struct hk_cmd_buffer *b = new_cmd(chips[c], exact);
         struct hk_cs *zb = reset_stamps(b);
         struct hk_cmd_buffer *g = new_cmd(chips[c], exact);
         hk_sync_barrier(g, HK_SYNC_ALL, HK_SYNC_ALL);
         struct hk_cs *rg = begin_render(g);
         stamp_all(g, 1);
         end_render(g);
         struct hk_cmd_buffer *all[] = {a, b, g};
         T("reset submission resolves", submit(new_queue(exact), all, 3));
         T("resets of separate command buffers do not chain",
           za->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           zb->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
         T("stamped render follows both resets",
           is_end(rg, 1) && rg->sync.resolved.barrier[HK_SYNC_CDM] == zb->sync.resolved.index &&
           zb->sync.resolved.index > za->sync.resolved.index);
         T("stamped render's vertex half does not wait for the resets",
           vertex_barrier(rg, HK_SYNC_CDM) == DRM_ASAHI_BARRIER_NONE);
      }
   }
}

/* A top-of-pipe stamp recorded before any stream of the command buffer rides
 * on the first stream's first end stamp instead of a command of its own. */
static void
test_leading_stamp_rides_first_stream(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* A barrier first, so the stamp cannot wait for submission to ride
          * on a start stamp. */
         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         stamp(cmd, VK_PIPELINE_STAGE_2_NONE, 0);
         T("leading stamp waits for a stream",
           list_is_empty(&cmd->control_streams) && cmd->sync.lead_ts.handle);
         struct hk_cs *r = begin_render(cmd);
         stamp_all(cmd, 1);
         end_render(cmd);
         T("leading stamp is the render's vertex end",
           same_req(r->timestamp.vtx_end, query(0)) && is_end(r, 1) &&
           list_is_singular(&cmd->control_streams) && !cmd->sync.lead_ts.handle);

         struct hk_cmd_buffer *k = new_cmd(chips[c], exact);
         hk_sync_barrier(k, HK_SYNC_ALL, HK_SYNC_ALL);
         stamp(k, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
         struct hk_cs *d = dispatch(k);
         struct hk_cs *kc =
            list_first_entry(&k->control_streams, struct hk_cs, node);
         T("leading stamp before a dispatch flushes into a preceding carrier",
           kc != d && is_end(kc, 0) && !d->timestamp.end.handle &&
           (kc->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           list_length(&k->control_streams) == 2 && !k->sync.lead_ts.handle);
         stamp_all(k, 1);
         T("trailing stamp after dispatch stays distinct from leading stamp",
           is_end(kc, 0) && is_end(d, 1) && !k->sync.stamp_copy_count &&
           list_length(&k->control_streams) == 2);

         struct hk_cmd_buffer *e = new_cmd(chips[c], exact);
         hk_sync_barrier(e, HK_SYNC_ALL, HK_SYNC_ALL);
         stamp(e, VK_PIPELINE_STAGE_2_NONE, 0);
         hk_sync_flush_pending_timestamp(e);
         T("leading stamp with no stream gets its own command",
           list_is_singular(&e->control_streams) && is_end(last_cs(e), 0) &&
           (last_cs(e)->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP);

         /* The vertex half waits for timestamp resets of earlier command
          * buffers. */
         struct hk_cmd_buffer *z = new_cmd(chips[c], exact);
         struct hk_cs *zr = reset_stamps(z);
         struct hk_cmd_buffer *v = new_cmd(chips[c], exact);
         hk_sync_barrier(v, HK_SYNC_ALL, HK_SYNC_ALL);
         stamp(v, VK_PIPELINE_STAGE_2_NONE, 2);
         struct hk_cs *rv = render(v);
         struct hk_cmd_buffer *both[] = {z, v};
         T("reset and leading-stamp submission resolves",
           submit(new_queue(exact), both, 2));
         T("leading stamp's render follows the reset",
           same_req(rv->timestamp.vtx_end, query(2)) &&
           vertex_barrier(rv, HK_SYNC_CDM) == zr->sync.resolved.index);

         /* A top-of-pipe stamp has an empty first scope: its render does not
          * wait for the earlier command buffer's dispatch. A transfer-only
          * barrier keeps the stamp from riding on a start stamp. */
         struct hk_cmd_buffer *w = new_cmd(chips[c], exact);
         struct hk_cs *wd = dispatch(w);
         struct hk_cmd_buffer *t = new_cmd(chips[c], exact);
         hk_sync_barrier(t, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(t, VK_PIPELINE_STAGE_2_NONE, 3);
         struct hk_cs *rt = render(t);
         struct hk_cmd_buffer *wt[] = {w, t};
         (void)wd;
         T("top-of-pipe leading stamp submission resolves",
           submit(new_queue(exact), wt, 2));
         T("top-of-pipe leading stamp adds no wait on earlier work",
           same_req(rt->timestamp.vtx_end, query(3)) &&
           vertex_barrier(rt, HK_SYNC_CDM) == DRM_ASAHI_BARRIER_NONE);

         /* An ALL_COMMANDS stamp ahead of every stream rides on the first
          * one too, which then waits for the stamp's first scope: the
          * earlier command buffer's dispatch, as a command of its own would
          * have. */
         struct hk_cmd_buffer *a = new_cmd(chips[c], exact);
         struct hk_cs *ad = dispatch(a);
         struct hk_cmd_buffer *s = new_cmd(chips[c], exact);
         hk_sync_barrier(s, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp_all(s, 4);
         T("leading ALL_COMMANDS stamp waits for a stream",
           list_is_empty(&s->control_streams) && s->sync.lead_ts.handle);
         struct hk_cs *rs = begin_render(s);
         stamp_all(s, 5);
         end_render(s);
         T("leading ALL_COMMANDS stamp is the render's vertex end",
           same_req(rs->timestamp.vtx_end, query(4)) && is_end(rs, 5) &&
           list_is_singular(&s->control_streams));
         struct hk_cmd_buffer *as[] = {a, s};
         T("leading ALL_COMMANDS stamp submission resolves",
           submit(new_queue(exact), as, 2));
         T("leading ALL_COMMANDS stamp's vertex half follows earlier work",
           vertex_barrier(rs, HK_SYNC_CDM) == ad->sync.resolved.index);

         /* On a dispatch after an earlier render, the leading ALL_COMMANDS
          * stamp flushes into a preceding carrier ordered after the render,
          * leaving the dispatch unstamped for a trailing stamp. */
         struct hk_cmd_buffer *g = new_cmd(chips[c], exact);
         struct hk_cs *gr = render(g);
         struct hk_cmd_buffer *h = new_cmd(chips[c], exact);
         stamp_all(h, 6);
         struct hk_cs *hd = dispatch(h);
         struct hk_cs *hc =
            list_first_entry(&h->control_streams, struct hk_cs, node);
         struct hk_cmd_buffer *gh[] = {g, h};
         T("leading ALL_COMMANDS stamp before a dispatch is a preceding carrier",
           hc != hd && is_end(hc, 6) && !hd->timestamp.end.handle &&
           (hc->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           list_length(&h->control_streams) == 2 &&
           submit(new_queue(exact), gh, 2));
         T("leading ALL_COMMANDS carrier follows the render",
           hc->sync.resolved.barrier[HK_SYNC_VDM] == gr->sync.resolved.index);

         /* A query command first: the stamp gets a command of its own,
          * after its first scope. */
         struct hk_cmd_buffer *m = new_cmd(chips[c], exact);
         struct hk_cs *mr = render(m);
         struct hk_cmd_buffer *n = new_cmd(chips[c], exact);
         stamp_all(n, 7);
         struct hk_cs *nq = copy_query_results(n);
         struct hk_cs *nk = list_first_entry(&n->control_streams,
                                             struct hk_cs, node);
         struct hk_cmd_buffer *mn[] = {m, n};
         T("leading ALL_COMMANDS stamp before a query command is a carrier",
           nk != nq && is_end(nk, 7) &&
           (nk->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           submit(new_queue(exact), mn, 2));
         T("leading ALL_COMMANDS carrier follows the earlier render",
           nk->sync.resolved.barrier[HK_SYNC_VDM] == mr->sync.resolved.index);

         /* A second stamp before any stream is a copy of the leading one:
          * the render carries the leading stamp after the wider of their
          * first scopes, and the copy launches after the render. */
         struct hk_cmd_buffer *p = new_cmd(chips[c], exact);
         struct hk_cs *pd = dispatch(p);
         struct hk_cmd_buffer *two = new_cmd(chips[c], exact);
         hk_sync_barrier(two, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(two, VK_PIPELINE_STAGE_2_NONE, 8);
         stamp_all(two, 9);
         T("second leading stamp is a copy of the first",
           list_is_empty(&two->control_streams) && two->sync.lead_ts.handle &&
           two->sync.stamp_copy_count == 1 &&
           copy_is(&two->sync.stamp_copies[0], 9, query(8)));
         struct hk_cs *rp = render(two);
         T("render carries the leading stamp and its copies follow it",
           same_req(rp->timestamp.vtx_end, query(8)) &&
           list_is_singular(&two->control_streams) &&
           two->sync.stamp_copy_after[HK_SYNC_VDM] == rp);
         record_count = 0;
         hk_sync_flush_stamp_copies(two);
         T("copy of the leading stamp launches after the render",
           record_count == 1 && records[0].count == 1 &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == rp);
         struct hk_cmd_buffer *ptwo[] = {p, two};
         T("two leading stamps resolve", submit(new_queue(exact), ptwo, 2));
         T("render of two leading stamps waits for the wider first scope",
           vertex_barrier(rp, HK_SYNC_CDM) == pd->sync.resolved.index);

         /* No stream at all, flushed as vkEndCommandBuffer does (copies
          * first): the leading stamp's command, then the copy after it. */
         struct hk_cmd_buffer *q2 = new_cmd(chips[c], exact);
         hk_sync_barrier(q2, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp_all(q2, 10);
         stamp_all(q2, 11);
         record_count = 0;
         hk_sync_flush_stamp_copies(q2);
         hk_sync_flush_pending_timestamp(q2);
         struct hk_cs *qk = list_first_entry(&q2->control_streams,
                                             struct hk_cs, node);
         T("leading stamps with no stream: a carrier, then the copy after it",
           list_length(&q2->control_streams) == 2 && is_end(qk, 10) &&
           record_count == 1 && records[0].cs != qk &&
           records[0].cs->sync.dep[HK_SYNC_CDM].cut == qk &&
           copy_is(&records[0].copies[0], 11, query(10)));
      }
   }
}

/* Regression test: a compute workload bracketed by leading and trailing
 * ALL_COMMANDS timestamps with interleaved graphics+compute barriers
 * (vkd3d-proton EndQuery(0) -> Dispatch -> Barrier -> Dispatch -> Barrier ->
 * EndQuery(1) -> CopyQueryPoolResults, with hoisted reset in a prior CB).
 * Both stamps must be emitted on distinct streams (start before compute, end
 * after compute), neither dropped nor collapsed to a copy. */
static void
test_leading_stamp_compute_bracket_and_barriers(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *z = new_cmd(chips[c], exact);
         struct hk_cs *zr = reset_stamps(z);

         struct hk_cmd_buffer *cmd = new_cmd(chips[c], exact);
         stamp_all(cmd, 0);
         struct hk_cs *d0 = dispatch(cmd);
         struct hk_cs *c0 =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         hk_sync_barrier(cmd, HK_SYNC_GFX | HK_SYNC_COMPUTE,
                         HK_SYNC_GFX | HK_SYNC_COMPUTE);
         struct hk_cs *d1 = dispatch(cmd);
         hk_sync_barrier(cmd, HK_SYNC_GFX | HK_SYNC_COMPUTE,
                         HK_SYNC_GFX | HK_SYNC_COMPUTE);
         stamp_all(cmd, 1);
         struct hk_cs *cq = copy_query_results(cmd);

         bool saw_q0 = false, saw_q1 = false;
         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            saw_q0 |= is_end(cs, 0);
            saw_q1 |= is_end(cs, 1);
         }
         T("bracketed compute with GFX+COMPUTE barriers emits both stamps distinctly",
           c0 != d0 && d0 == d1 && is_end(c0, 0) && is_end(d1, 1) &&
           saw_q0 && saw_q1 && c0->sync.seq < d1->sync.seq &&
           !cmd->sync.stamp_copy_count &&
           (c0->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           cq != d1 && cq->sync.dep[HK_SYNC_CDM].cut == d1);

         struct hk_cmd_buffer *pair[] = {z, cmd};
         T("bracketed compute with prior reset resolves",
           submit(new_queue(exact), pair, 2));
         T("leading compute carrier waits on prior reset and copy follows end stamp",
           c0->sync.resolved.barrier[HK_SYNC_CDM] == zr->sync.resolved.index &&
           cq->sync.resolved.barrier[HK_SYNC_CDM] == d1->sync.resolved.index);

         /* Two leading stamps before a dispatch: first flushes into a carrier
          * and the copy reads that carrier (not the dispatch), while a later
          * trailing stamp rides on the dispatch. */
         struct hk_cmd_buffer *two = new_cmd(chips[c], exact);
         hk_sync_barrier(two, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(two, VK_PIPELINE_STAGE_2_NONE, 12);
         stamp_all(two, 13);
         struct hk_cs *td = dispatch(two);
         struct hk_cs *tc =
            list_first_entry(&two->control_streams, struct hk_cs, node);
         stamp_all(two, 14);
         T("two leading stamps before dispatch attach copy to carrier, not dispatch",
           tc != td && is_end(tc, 12) && is_end(td, 14) &&
           two->sync.stamp_copy_count == 1 &&
           copy_is(&two->sync.stamp_copies[0], 13, query(12)) &&
           two->sync.stamp_copy_after[HK_SYNC_CDM] == tc);
         record_count = 0;
         hk_sync_flush_stamp_copies(two);
         T("copy of leading compute carrier launches after carrier",
           record_count == 1 && records[0].count == 1 &&
           records[0].cs->sync.dep[HK_SYNC_CDM].cut == tc &&
           submit(new_queue(exact), &two, 1));

         /* A transfer compute stream opening with lead_ts keeps the flushed
          * carrier pure HK_SYNC_STAMP without inheriting HK_SYNC_XFER. */
         struct hk_cmd_buffer *xf = new_cmd(chips[c], exact);
         stamp_all(xf, 15);
         xf->sync.xfer_depth = 1;
         struct hk_cs *xd = dispatch(xf);
         xf->sync.xfer_depth = 0;
         struct hk_cs *xc =
            list_first_entry(&xf->control_streams, struct hk_cs, node);
         T("leading stamp flushed by transfer stays HK_SYNC_STAMP",
           xc != xd && is_end(xc, 15) && !xd->timestamp.end.handle &&
           (xc->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           (xd->sync.kind & HK_SYNC_XFER) &&
           submit(new_queue(exact), &xf, 1));
      }
   }
}


/* Heavy geometry renders that open with a graphics-scoped leading timestamp
 * detach that timestamp into a preceding timestamp-only CDM carrier on render
 * close so TA (vertex) work can overlap earlier FRAG (3D) work while FRAG
 * remains ordered after the carrier. Small renders, top-of-pipe leading
 * stamps, suspended passes, and renders with pre-graphics work stay on
 * vtx_end without adding a carrier hop. */
static void
test_leading_stamp_heavy_render_ta_split(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Small render (< 32 draws) keeps lead_ts on vtx_end. */
         struct hk_cmd_buffer *p0 = new_cmd(chips[c], exact);
         struct hk_cs *pr0 = render(p0);
         struct hk_cmd_buffer *small = new_cmd(chips[c], exact);
         stamp_all(small, 0);
         struct hk_cs *rs = begin_render_draws(small, 31);
         stamp_all(small, 1);
         end_render(small);
         struct hk_cmd_buffer *pair_s[] = {p0, small};
         T("small render (<32 draws) after stamp_all keeps vtx_end",
           list_is_singular(&small->control_streams) &&
           same_req(rs->timestamp.vtx_end, query(0)) && is_end(rs, 1) &&
           submit(new_queue(exact), pair_s, 2) &&
           vertex_barrier(rs, HK_SYNC_VDM) == pr0->sync.resolved.index);

         /* Heavy render (>= 32 draws) after stamp_all + trailing stamp_all:
          * lead_ts detaches to preceding HK_SYNC_STAMP CDM carrier C_ts;
          * TA does not wait on prior render, FRAG waits on C_ts, and
          * CopyQueryPoolResults follows both. */
         struct hk_cmd_buffer *p1 = new_cmd(chips[c], exact);
         struct hk_cs *pr1 = render(p1);
         struct hk_cmd_buffer *heavy = new_cmd(chips[c], exact);
         stamp_all(heavy, 2);
         struct hk_cs *rh = begin_render_draws(heavy, 32);
         end_render(heavy);
         stamp_all(heavy, 3);
         struct hk_cs *cq = copy_query_results(heavy);
         struct hk_cs *c_ts =
            list_first_entry(&heavy->control_streams, struct hk_cs, node);
         struct hk_cmd_buffer *pair_h[] = {p1, heavy};
         T("heavy render detaches lead_ts to preceding CDM stamp carrier",
           c_ts != rh && c_ts->type == HK_CS_CDM &&
           (c_ts->sync.kind & HK_SYNC_STREAM_KINDS) == HK_SYNC_STAMP &&
           is_end(c_ts, 2) && !rh->timestamp.vtx_end.handle && is_end(rh, 3) &&
           c_ts->sync.seq < rh->sync.seq && no_query_access(c_ts) &&
           submit(new_queue(exact), pair_h, 2));
         T("detached carrier waits on prior render; heavy render TA overlaps",
           c_ts->sync.resolved.barrier[HK_SYNC_VDM] == pr1->sync.resolved.index &&
           vertex_barrier(rh, HK_SYNC_VDM) == DRM_ASAHI_BARRIER_NONE &&
           vertex_barrier(rh, HK_SYNC_CDM) == DRM_ASAHI_BARRIER_NONE &&
           rh->sync.resolved.ta_split &&
           rh->sync.resolved.barrier[HK_SYNC_CDM] == c_ts->sync.resolved.index &&
           rh->sync.resolved.barrier[HK_SYNC_VDM] == pr1->sync.resolved.index);
         T("CopyQueryPoolResults follows both heavy render and detached carrier",
           cq->sync.resolved.barrier[HK_SYNC_VDM] == rh->sync.resolved.index &&
           cq->sync.resolved.barrier[HK_SYNC_CDM] == c_ts->sync.resolved.index);

         /* Chained shadow-cascade style CBs: consecutive heavy renders with
          * leading+trailing ALL_COMMANDS stamps overlap TA with prior FRAG
          * while keeping carriers monotonic. */
         struct hk_cmd_buffer *cb1 = new_cmd(chips[c], exact);
         stamp_all(cb1, 4);
         struct hk_cs *r1 = begin_render_draws(cb1, 138);
         end_render(cb1);
         stamp_all(cb1, 5);
         struct hk_cs *c1 =
            list_first_entry(&cb1->control_streams, struct hk_cs, node);

         struct hk_cmd_buffer *cb2 = new_cmd(chips[c], exact);
         stamp_all(cb2, 6);
         struct hk_cs *r2 = begin_render_draws(cb2, 341);
         end_render(cb2);
         stamp_all(cb2, 7);
         struct hk_cs *c2 =
            list_first_entry(&cb2->control_streams, struct hk_cs, node);

         struct hk_cmd_buffer *cascades[] = {cb1, cb2};
         T("chained heavy render cascades detach and overlap TA over prior FRAG",
           c1 != r1 && c2 != r2 && is_end(c1, 4) && is_end(r1, 5) &&
           is_end(c2, 6) && is_end(r2, 7) &&
           submit(new_queue(exact), cascades, 2) &&
           c2->sync.resolved.barrier[HK_SYNC_VDM] == r1->sync.resolved.index &&
           c2->sync.resolved.barrier[HK_SYNC_CDM] == c1->sync.resolved.index &&
           vertex_barrier(r2, HK_SYNC_VDM) == DRM_ASAHI_BARRIER_NONE &&
           vertex_barrier(r2, HK_SYNC_CDM) == DRM_ASAHI_BARRIER_NONE &&
           r2->sync.resolved.barrier[HK_SYNC_CDM] == c2->sync.resolved.index);

         /* Heavy render with a genuine vertex barrier keeps that vertex wait
          * while still detaching lead_ts and avoiding unrelated VDM wait. */
         struct hk_cmd_buffer *p2 = new_cmd(chips[c], exact);
         struct hk_cs *pr2 = render(p2);
         struct hk_cs *pd2 = dispatch(p2);
         struct hk_cmd_buffer *vbar = new_cmd(chips[c], exact);
         hk_sync_barrier(vbar, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         stamp_all(vbar, 8);
         struct hk_cs *rvb = begin_render_draws(vbar, 64);
         stamp_all(vbar, 9);
         end_render(vbar);
         struct hk_cs *cvb =
            list_first_entry(&vbar->control_streams, struct hk_cs, node);
         struct hk_cmd_buffer *pair_v[] = {p2, vbar};
         T("heavy render with genuine compute->vertex barrier preserves it",
           cvb != rvb && is_end(cvb, 8) && is_end(rvb, 9) &&
           !rvb->timestamp.vtx_end.handle &&
           submit(new_queue(exact), pair_v, 2) &&
           vertex_barrier(rvb, HK_SYNC_CDM) == pd2->sync.resolved.index &&
           vertex_barrier(rvb, HK_SYNC_VDM) == DRM_ASAHI_BARRIER_NONE &&
           rvb->sync.resolved.barrier[HK_SYNC_VDM] == pr2->sync.resolved.index &&
           rvb->sync.resolved.barrier[HK_SYNC_CDM] == cvb->sync.resolved.index);

         struct hk_cmd_buffer *p2g = new_cmd(chips[c], exact);
         struct hk_cs *pr2g = begin_render(p2g);
         hk_sync_note_memory_write(p2g, pr2g);
         end_render(p2g);
         struct hk_cmd_buffer *vgbar = new_cmd(chips[c], exact);
         hk_sync_barrier(vgbar, HK_SYNC_GFX, HK_SYNC_GFX);
         stamp_all(vgbar, 10);
         struct hk_cs *rvgb = begin_render_draws(vgbar, 64);
         end_render(vgbar);
         struct hk_cs *cvgb =
            list_first_entry(&vgbar->control_streams, struct hk_cs, node);
         struct hk_cmd_buffer *pair_vg[] = {p2g, vgbar};
         T("heavy render with genuine gfx->vertex barrier preserves VDM wait",
           cvgb != rvgb && is_end(cvgb, 10) && !rvgb->timestamp.vtx_end.handle &&
           submit(new_queue(exact), pair_vg, 2) &&
           vertex_barrier(rvgb, HK_SYNC_VDM) == pr2g->sync.resolved.index);

         struct hk_cmd_buffer *p2i = new_cmd(chips[c], exact);
         struct hk_cs *pr2i = render(p2i);
         struct hk_cmd_buffer *vibar = new_cmd(chips[c], exact);
         hk_sync_barrier(vibar, HK_SYNC_GFX, HK_SYNC_GFX_IMG);
         stamp_all(vibar, 16);
         struct hk_cs *rvib = begin_render_draws(vibar, 64);
         hk_sync_vertex_images(vibar, rvib);
         end_render(vibar);
         struct hk_cs *cvib =
            list_first_entry(&vibar->control_streams, struct hk_cs, node);
         struct hk_cmd_buffer *pair_vi[] = {p2i, vibar};
         T("heavy render with vertex image read preserves genuine VDM wait",
           cvib != rvib && is_end(cvib, 16) && !rvib->timestamp.vtx_end.handle &&
           submit(new_queue(exact), pair_vi, 2) &&
           vertex_barrier(rvib, HK_SYNC_VDM) == pr2i->sync.resolved.index);

         /* Two leading stamps (stamp_copy_count == 1) before a heavy render:
          * copy ordering moves from VDM render to detached CDM carrier. */
         struct hk_cmd_buffer *p3 = new_cmd(chips[c], exact);
         struct hk_cs *pr3 = render(p3);
         struct hk_cmd_buffer *two = new_cmd(chips[c], exact);
         hk_sync_barrier(two, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(two, VK_PIPELINE_STAGE_2_NONE, 11);
         stamp_all(two, 12);
         struct hk_cs *rtwo = begin_render_draws(two, 64);
         end_render(two);
         struct hk_cs *ctwo =
            list_first_entry(&two->control_streams, struct hk_cs, node);
         T("two leading stamps before heavy render move copy_after to carrier",
           ctwo != rtwo && is_end(ctwo, 11) && !rtwo->timestamp.vtx_end.handle &&
           two->sync.stamp_copy_count == 1 &&
           copy_is(&two->sync.stamp_copies[0], 12, query(11)) &&
           two->sync.stamp_copy_after[HK_SYNC_CDM] == ctwo &&
           two->sync.stamp_copy_after[HK_SYNC_VDM] == NULL);
         record_count = 0;
         hk_sync_flush_stamp_copies(two);
         struct hk_cmd_buffer *pair_two[] = {p3, two};
         T("copy of detached leading stamp launches after carrier, not render",
           record_count == 1 && records[0].count == 1 &&
           records[0].cs->sync.dep[HK_SYNC_CDM].cut == ctwo &&
           records[0].cs->sync.dep[HK_SYNC_VDM].cut == NULL &&
           submit(new_queue(exact), pair_two, 2) &&
           ctwo->sync.resolved.barrier[HK_SYNC_VDM] == pr3->sync.resolved.index &&
           vertex_barrier(rtwo, HK_SYNC_VDM) == DRM_ASAHI_BARRIER_NONE);

         /* Top-of-pipe leading stamp before a heavy render keeps vtx_end. */
         struct hk_cmd_buffer *top = new_cmd(chips[c], exact);
         hk_sync_barrier(top, HK_SYNC_XFER, HK_SYNC_XFER);
         stamp(top, VK_PIPELINE_STAGE_2_NONE, 13);
         struct hk_cs *rtop = begin_render_draws(top, 64);
         end_render(top);
         T("top-of-pipe leading stamp on heavy render stays on vtx_end",
           list_is_singular(&top->control_streams) &&
           same_req(rtop->timestamp.vtx_end, query(13)));

         /* Suspended heavy render does not detach; folds lead_ts_dep. */
         struct hk_cmd_buffer *p4 = new_cmd(chips[c], exact);
         struct hk_cs *pr4 = render(p4);
         struct hk_cmd_buffer *susp = new_cmd(chips[c], exact);
         stamp_all(susp, 14);
         struct hk_cs *rsusp = begin_render_draws(susp, 64);
         susp->current_cs.gfx = NULL;
         hk_sync_end_rendering(susp, true);
         struct hk_cmd_buffer *pair_susp[] = {p4, susp};
         T("suspended heavy render keeps vtx_end and folds vertex wait",
           list_is_singular(&susp->control_streams) &&
           same_req(rsusp->timestamp.vtx_end, query(14)) &&
           submit(new_queue(exact), pair_susp, 2) &&
           vertex_barrier(rsusp, HK_SYNC_VDM) == pr4->sync.resolved.index);

         /* Heavy render with pre_gfx does not detach; folds lead_ts_dep. */
         struct hk_cmd_buffer *p5 = new_cmd(chips[c], exact);
         struct hk_cs *pr5 = render(p5);
         struct hk_cmd_buffer *precb = new_cmd(chips[c], exact);
         stamp_all(precb, 15);
         struct hk_cs *rpre = begin_render_draws(precb, 64);
         struct hk_cs *pre = test_alloc(sizeof(*pre));
         pre->type = HK_CS_CDM;
         list_addtail(&pre->node, &rpre->node);
         precb->current_cs.pre_gfx = pre;
         hk_sync_stream_created(precb, pre, &precb->current_cs.pre_gfx, true);
         pre->stats.cmds++;
         precb->current_cs.pre_gfx = NULL;
         end_render(precb);
         struct hk_cmd_buffer *pair_pre[] = {p5, precb};
         T("heavy render with pre_gfx keeps vtx_end and folds vertex wait",
           list_length(&precb->control_streams) == 2 &&
           same_req(rpre->timestamp.vtx_end, query(15)) &&
           submit(new_queue(exact), pair_pre, 2) &&
           vertex_barrier(rpre, HK_SYNC_VDM) == pr5->sync.resolved.index);

         /* Packable LOAD render-pack head does not detach lead_ts to a
          * preceding CDM carrier (either while head_ended is false or when
          * head_stream == cs after ending without continuation). */
         struct hk_image_view *dummy_iv = (struct hk_image_view *)(uintptr_t)0x1000;
         struct hk_cmd_buffer *p6 = new_cmd(chips[c], exact);
         struct hk_cs *pr6 = render(p6);
         struct hk_cmd_buffer *pload = new_cmd(chips[c], exact);
         stamp_all(pload, 16);
         struct hk_cs *rload = begin_render_draws(pload, 64);
         pload->render_pack.head = true;
         pload->render_pack.head_ended = false;
         pload->render_pack.head_stream = NULL;
         pload->render_pack.head_pass.color_count = 1;
         pload->render_pack.head_pass.att[0].iview = dummy_iv;
         pload->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
         end_render(pload);
         struct hk_cmd_buffer *pair_load[] = {p6, pload};
         T("packable LOAD render head keeps vtx_end and folds vertex wait",
           list_is_singular(&pload->control_streams) &&
           same_req(rload->timestamp.vtx_end, query(16)) &&
           submit(new_queue(exact), pair_load, 2) &&
           vertex_barrier(rload, HK_SYNC_VDM) == pr6->sync.resolved.index);

         struct hk_cmd_buffer *p7 = new_cmd(chips[c], exact);
         struct hk_cs *pr7 = render(p7);
         struct hk_cmd_buffer *pload2 = new_cmd(chips[c], exact);
         stamp_all(pload2, 17);
         struct hk_cs *rload2 = begin_render_draws(pload2, 64);
         pload2->render_pack.head = true;
         pload2->render_pack.head_ended = true;
         pload2->render_pack.head_stream = rload2;
         pload2->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].iview = dummy_iv;
         pload2->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].load_op =
            VK_ATTACHMENT_LOAD_OP_LOAD;
         end_render(pload2);
         struct hk_cmd_buffer *pair_load2[] = {p7, pload2};
         T("ended LOAD render head on head_stream keeps vtx_end",
           list_is_singular(&pload2->control_streams) &&
           same_req(rload2->timestamp.vtx_end, query(17)) &&
           submit(new_queue(exact), pair_load2, 2) &&
           vertex_barrier(rload2, HK_SYNC_VDM) == pr7->sync.resolved.index);

         /* Packable CLEAR-only render head still detaches lead_ts to CDM. */
         struct hk_cmd_buffer *pclear = new_cmd(chips[c], exact);
         stamp_all(pclear, 18);
         struct hk_cs *rclear = begin_render_draws(pclear, 64);
         pclear->render_pack.head = true;
         pclear->render_pack.head_ended = true;
         pclear->render_pack.head_stream = rclear;
         pclear->render_pack.head_pass.color_count = 1;
         pclear->render_pack.head_pass.att[0].iview = dummy_iv;
         pclear->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
         end_render(pclear);
         struct hk_cs *cclear =
            list_first_entry(&pclear->control_streams, struct hk_cs, node);
         T("CLEAR-only render head still detaches lead_ts to CDM carrier",
           list_length(&pclear->control_streams) == 2 &&
           cclear->type == HK_CS_CDM &&
           same_req(cclear->timestamp.end, query(18)) &&
           !rclear->timestamp.vtx_end.handle);
      }
   }
}

/* Submit-time absorption of bare CDM timestamp carriers onto immediately
 * preceding untimestamped CDM commands with exact CDM ordinal remapping. */
static void
test_absorb_bare_cdm_stamp_carriers(void)
{
   /* 1. Positive: untimestamped CDM -> bare carrier -> consumer CDM.
    *    Carrier absorbs onto CDM #0, consumer's CDM barrier remaps 2 -> 1,
    *    and queue->sync ordinals (submitted, last_absolute, retired) compact. */
   {
      struct hk_queue *q = new_queue(true);
      q->drm.timeline_value = 5;
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *d0 = dispatch(cb0);
      d0->timestamp.end.handle = 0;

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 5);
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cs *c1 = last_cs(cb1);
      T("cb1 recorded bare CDM stamp carrier",
        c1 && hk_cs_is_bare_cdm_stamp_carrier(c1));

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      (void)copy_query_results(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM]
      };
      uint32_t sq_cdm = 3;
      bool absorbed_mask[3] = {0};
      struct agx_timestamp_req absorbed_ts[3] = {0};

      struct hk_sync_queue_undo undo;
      hk_sync_queue_undo_begin(&q->sync, &undo);
      T("resolve 3-CB chain for absorption",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      T("pre-absorption consumer waits on cdm #2",
        resolved[2].barrier[HK_SYNC_CDM] == 2 &&
        q->sync.submitted[HK_SYNC_CDM] == 3);

      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts);
      hk_sync_queue_undo_end(&q->sync);

      const unsigned stamp_bit = util_logbase2(HK_SYNC_STAMP);
      const unsigned last_ret =
         (q->sync.retired_next + HK_SYNC_RETIRED_RING - 1) % HK_SYNC_RETIRED_RING;
      T("absorbed 1 bare carrier onto preceding CDM and remapped ordinals",
        absorbed == 1 && !absorbed_mask[0] && absorbed_mask[1] &&
        !absorbed_mask[2] && same_req(absorbed_ts[0], query(5)) &&
        resolved[2].barrier[HK_SYNC_CDM] == 1 && sq_cdm == 2 &&
        q->sync.submitted[HK_SYNC_CDM] == 2 &&
        q->sync.last_absolute[stamp_bit][HK_SYNC_CDM] == 1 &&
        q->sync.retired[last_ret].ord[HK_SYNC_CDM] == 2);

      /* Rollback restores pre-resolve/pre-absorption queue->sync state. */
      hk_sync_queue_undo_rollback(&q->sync, &undo);
      T("undo rollback restores submitted and retired after absorption",
        q->sync.submitted[HK_SYNC_CDM] == 0 && q->sync.retired_count == 0);
   }

   /* 2. Two consecutive bare carriers after an untimestamped CDM:
    *    only the first absorbs; the second stays emitted and waits on #1. */
   {
      struct hk_queue *q = new_queue(true);
      q->drm.timeline_value = 6;
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)dispatch(cb0);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 6);
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 7);
      hk_sync_flush_lead_timestamp(cb2);
      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17P, true);
      (void)copy_query_results(cb3);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 4;
      bool absorbed_mask[4] = {0};
      struct agx_timestamp_req absorbed_ts[4] = {0};

      T("resolve 2-carrier run",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts);
      T("only first of two consecutive bare carriers absorbs",
        absorbed == 1 && !absorbed_mask[0] && absorbed_mask[1] &&
        !absorbed_mask[2] && !absorbed_mask[3] &&
        same_req(absorbed_ts[0], query(6)) &&
        resolved[2].barrier[HK_SYNC_CDM] == 1 &&
        resolved[3].barrier[HK_SYNC_CDM] == 2 && sq_cdm == 3 &&
        q->sync.submitted[HK_SYNC_CDM] == 3);
   }

   /* 3. Negative: preceding CDM already has ts.end -> no absorption. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *d0 = dispatch(cb0);
      d0->timestamp.end = query(10);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 11);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1};
      struct hk_sync_resolved resolved[2] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[2] = {0};
      struct agx_timestamp_req absorbed_ts[2] = {0};

      T("resolve already-stamped prev CDM",
        hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm, resolved,
         2, absorbed_mask, absorbed_ts);
      T("prev CDM with ts.end rejects absorption",
        absorbed == 0 && sq_cdm == 2 && q->sync.submitted[HK_SYNC_CDM] == 2);
   }

   /* 4. Negative: carrier waits on VDM render that prev CDM did not wait on. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)dispatch(cb1); /* independent of VDM #1 */
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 12); /* waits on VDM #1 AND CDM #1 */
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct agx_timestamp_req absorbed_ts[3] = {0};

      T("resolve VDM + independent CDM + VDM-waiting carrier",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      T("independent CDM has no VDM wait while carrier waits on VDM #1",
        resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].barrier[HK_SYNC_VDM] == 1);
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts);
      T("carrier with stricter VDM dependency does not absorb",
        absorbed == 0 && sq_cdm == 2);
   }

   /* 5. Positive with VDM: prev CDM already waits on VDM #1, carrier waits on VDM #1. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);
      hk_sync_barrier(cb0, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)dispatch(cb1); /* waits on VDM #1 */
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 13); /* waits on VDM #1 */
      hk_sync_flush_lead_timestamp(cb2);
      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17P, true);
      hk_sync_barrier(cb3, HK_SYNC_ALL, HK_SYNC_GFX);
      (void)render(cb3);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[4] = {0};
      struct agx_timestamp_req absorbed_ts[4] = {0};

      T("resolve VDM + VDM-waiting CDM + carrier + trailing VDM",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts);
      T("carrier matching prev CDM VDM dep absorbs and remaps trailing VDM",
        absorbed == 1 && absorbed_mask[2] && same_req(absorbed_ts[1], query(13)) &&
        sq_cdm == 1 && resolved[3].barrier[HK_SYNC_CDM] == 1);
   }

   /* 6. Negative: event carrier and start==end aliasing rejected. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *d0 = dispatch(cb0);
      d0->timestamp.start = query(14);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 14);
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cmd_buffer *cmds[] = {cb0, cb1};
      struct hk_sync_resolved resolved[2] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[2] = {0};
      struct agx_timestamp_req absorbed_ts[2] = {0};

      T("resolve start==end alias case",
        hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm, resolved,
         2, absorbed_mask, absorbed_ts);
      T("prev ts.start aliasing carrier ts.end rejects absorption",
        absorbed == 0);

      d0->timestamp.start.handle = 0;
      last_cs(cb1)->timestamp.end.event = true;
      T("event carrier is not bare CDM stamp carrier",
        !hk_cs_is_bare_cdm_stamp_carrier(last_cs(cb1)));
   }

   /* 7. Negative: deferrable heap reset predecessor must not absorb stamp. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *hr = dispatch(cb0);
      hr->sync.heap_reset_only = true;
      hr->sync.heap_slot = 1;
      hr->stats.calls = 0;
      T("predecessor is a deferrable heap reset",
        hk_sync_cs_is_deferrable_heap_reset(q, hr));

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 15);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1};
      struct hk_sync_resolved resolved[2] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[2] = {0};
      struct agx_timestamp_req absorbed_ts[2] = {0};

      T("resolve deferrable heap reset + bare stamp carrier",
        hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers(
         &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm, resolved,
         2, absorbed_mask, absorbed_ts);
      T("deferrable heap reset refuses bare stamp absorption",
        absorbed == 0 && !absorbed_mask[1] && absorbed_ts[0].handle == 0 &&
        sq_cdm == 2);
   }
}

static bool
same_slot(struct hk_sync_absorbed_slot a, struct agx_timestamp_req b)
{
   return a.addr == b.addr && a.handle == b.handle && a.offset_B == b.offset_B;
}

static bool
same_drm_ts(struct drm_asahi_timestamp a, struct agx_timestamp_req b)
{
   return a.handle == b.handle && a.offset == b.offset_B;
}

/* Submit-time deferred lead_ts detachment (for preserve_pack_load and pre_gfx
 * heavy renders) and bare-carrier absorption onto untimestamped VDM streams. */
static void
test_deferred_lead_ts_detach_and_vdm_absorb(void)
{
   static uint8_t carrier_bytes[64];
   const uint64_t carrier_addr = UINT64_C(0x6000000);
   struct hk_image_view *dummy_iv = (struct hk_image_view *)(uintptr_t)0x2000;

   /* 1. Packable LOAD heavy render with prior 3D work: keeps vtx_end at record
    *    time (preserving cross-CB render-pack eligibility) and records
    *    lead_ts_defer so submit-time wrapper detaches carrier and decouples TA
    *    without mutating the original CB. */
   {
      struct hk_cmd_buffer *p0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *pr0 = render(p0);

      struct hk_cmd_buffer *pload = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(pload, 30);
      struct hk_cs *rload = begin_render_draws(pload, 64);
      pload->render_pack.head = true;
      pload->render_pack.head_ended = true;
      pload->render_pack.head_stream = rload;
      pload->render_pack.head_pass.color_count = 1;
      pload->render_pack.head_pass.att[0].iview = dummy_iv;
      pload->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(pload);
      stamp_all(pload, 31);
      struct hk_cs *cq_orig = copy_query_results(pload);

      T("packable LOAD heavy render records lead_ts_defer while keeping vtx_end",
        list_length(&pload->control_streams) == 2 &&
        same_req(rload->timestamp.vtx_end, query(30)) &&
        is_end(rload, 31) && rload->sync.lead_ts_defer &&
        hk_sync_find_deferred_lead_ts(pload, HK_SYNC_LEAD_TS_DETACH_DRAWS) ==
           rload &&
        rload->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] == 0 &&
        rload->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] == 0 &&
        (rload->sync.lead_ts_prior[HK_SYNC_VDM] & HK_SYNC_GFX));

      struct hk_cmd_buffer wrapper = {0};
      util_dynarray_init(&wrapper.sync_pass_records, NULL);
      struct hk_cs cs_buf[3];
      unsigned built = 0;
      T("build detached wrapper for LOAD heavy render",
        hk_sync_build_lead_ts_detached_cb(
           &wrapper, cs_buf, pload, rload, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &built) &&
        built == 3);

      /* Original CB is completely unmutated. */
      T("original LOAD CB untouched after building detached wrapper",
        list_length(&pload->control_streams) == 2 &&
        same_req(rload->timestamp.vtx_end, query(30)) &&
        rload->sync.lead_ts_defer &&
        list_last_entry(&pload->control_streams, struct hk_cs, node) == cq_orig);

      struct hk_cs *c_ts = &cs_buf[0];
      struct hk_cs *r_w = &cs_buf[1];
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *pair[] = {p0, &wrapper};
      struct hk_sync_resolved resolved[4] = {0};
      T("detached LOAD wrapper resolves cleanly",
        c_ts->type == HK_CS_CDM && same_req(c_ts->timestamp.end, query(30)) &&
        r_w->type == HK_CS_VDM && !r_w->timestamp.vtx_end.handle &&
        is_end(r_w, 31) &&
        hk_sync_resolve_submit_ex(q, pair, 2, false, false, 0, resolved, NULL));
      T("detached LOAD wrapper decouples TA(B) from 3D(A) and orders carrier/FRAG/CQ",
        resolved[1].barrier[HK_SYNC_VDM] == 1 &&
        resolved[2].ta_split &&
        resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].barrier[HK_SYNC_VDM] == 1 &&
        resolved[2].barrier[HK_SYNC_CDM] == 1 &&
        resolved[3].barrier[HK_SYNC_VDM] == 2 &&
        resolved[3].barrier[HK_SYNC_CDM] == 1 &&
        pr0->sync.resolved.index == 1);

      /* VDM bare-carrier absorption on the same submission: carrier absorbs
       * directly onto untimestamped R0 -> zero extra CDM kick and TA(B) || 3D(A)! */
      struct hk_queue *q_abs = new_queue(true);
      q_abs->drm.timeline_value = 9;
      /* Seed an unretired pre-submit CDM ordinal to verify pre_cdm preservation. */
      const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
      q_abs->sync.submitted[HK_SYNC_CDM] = 10;
      q_abs->sync.retired_ord[HK_SYNC_CDM] = 5;
      q_abs->sync.last_absolute[comp_k][HK_SYNC_CDM] = 10;
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q_abs->sync, &pre_cdm);

      struct hk_sync_resolved res_abs[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q_abs->sync.submitted[HK_SYNC_VDM], q_abs->sync.submitted[HK_SYNC_CDM],
      };
      uint32_t sq_cdm = 2;
      bool absorbed_mask[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[4] = {0};
      struct hk_sync_queue_undo undo;
      hk_sync_queue_undo_begin(&q_abs->sync, &undo);
      T("resolve LOAD wrapper before VDM absorption",
        hk_sync_resolve_submit_ex(q_abs, pair, 2, false, false, 0, res_abs, NULL));
      /* With unretired prior CDM 10 that R0 did not wait on, carrier waiting on
       * CDM 10 must NOT absorb onto R0 (soundness guard). */
      const struct hk_sync_absorb_opts abs_opts = {
         .allow_vdm_absorb = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned abs_blocked = hk_sync_absorb_bare_stamp_carriers_ex(
         &q_abs->sync, pair, 2, false, NULL, false, prior_base, &sq_cdm,
         res_abs, 4, absorbed_mask, absorbed_ts, &abs_opts);
      hk_sync_queue_undo_end(&q_abs->sync);
      T("VDM absorption rejects when carrier has stricter CDM dep than R0",
        abs_blocked == 0 && sq_cdm == 2);
      hk_sync_queue_undo_rollback(&q_abs->sync, &undo);

      /* Now with prior CDM retired (0 unretired CDM wait), carrier absorbs onto R0. */
      struct hk_queue *q_abs2 = new_queue(true);
      q_abs2->drm.timeline_value = 10;
      q_abs2->sync.submitted[HK_SYNC_CDM] = 4;
      q_abs2->sync.retired_ord[HK_SYNC_CDM] = 4;
      q_abs2->sync.last_absolute[comp_k][HK_SYNC_CDM] = 4;
      hk_sync_capture_cdm_pre_state(&q_abs2->sync, &pre_cdm);
      uint64_t prior_base2[HK_SYNC_NUM_SQ] = {
         q_abs2->sync.submitted[HK_SYNC_VDM], q_abs2->sync.submitted[HK_SYNC_CDM],
      };
      uint32_t sq_cdm2 = 2;
      struct hk_sync_queue_undo undo2;
      hk_sync_queue_undo_begin(&q_abs2->sync, &undo2);
      T("resolve LOAD wrapper with retired prior CDM",
        hk_sync_resolve_submit_ex(q_abs2, pair, 2, false, false, 0, res_abs, NULL));
      unsigned abs_ok = hk_sync_absorb_bare_stamp_carriers_ex(
         &q_abs2->sync, pair, 2, false, NULL, false, prior_base2, &sq_cdm2,
         res_abs, 4, absorbed_mask, absorbed_ts, &abs_opts);
      hk_sync_queue_undo_end(&q_abs2->sync);
      const unsigned stamp_k = util_logbase2(HK_SYNC_STAMP);
      T("carrier absorbs onto untimestamped R0 keeping TA(B) || 3D(A)",
        abs_ok == 1 && !absorbed_mask[0] && absorbed_mask[1] &&
        !absorbed_mask[2] && !absorbed_mask[3] &&
        absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(30)) && sq_cdm2 == 1 &&
        res_abs[2].ta_split &&
        res_abs[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        res_abs[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        res_abs[2].barrier[HK_SYNC_VDM] == 1 &&
        res_abs[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        res_abs[3].barrier[HK_SYNC_VDM] == 2 &&
        q_abs2->sync.submitted[HK_SYNC_CDM] == 5 &&
        q_abs2->sync.last_absolute[stamp_k][HK_SYNC_VDM] >= 1);
      hk_sync_queue_undo_rollback(&q_abs2->sync, &undo2);
      T("undo rollback restores queue after VDM bare-carrier absorption",
        q_abs2->sync.submitted[HK_SYNC_CDM] == 4 &&
        q_abs2->sync.retired_count == 0);

      /* Escape hatch: allow_vdm_absorb == false skips VDM absorption. */
      struct hk_queue *q_no = new_queue(true);
      uint64_t pb_no[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm_no = 2;
      T("resolve for allow_vdm_absorb=false check",
        hk_sync_resolve_submit_ex(q_no, pair, 2, false, false, 0, res_abs, NULL));
      const struct hk_sync_absorb_opts abs_off_opts = {
         .allow_vdm_absorb = false,
      };
      unsigned abs_off = hk_sync_absorb_bare_stamp_carriers_ex(
         &q_no->sync, pair, 2, false, NULL, false, pb_no, &sq_cdm_no,
         res_abs, 4, absorbed_mask, absorbed_ts, &abs_off_opts);
      T("allow_vdm_absorb=false disables VDM absorption",
        abs_off == 0 && sq_cdm_no == 2);

      util_dynarray_fini(&wrapper.sync_pass_records);
   }

   /* 2. Heavy render with pre_gfx: carrier is placed AFTER pre_gfx and BEFORE
    *    the render so both pre_gfx and TA(B) overlap 3D(A) while FRAG(B) waits
    *    on carrier and 3D(A). */
   {
      struct hk_cmd_buffer *p0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(p0);

      struct hk_cmd_buffer *precb = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(precb, 32);
      struct hk_cs *rpre = begin_render_draws(precb, 64);
      struct hk_cs *pre = test_alloc(sizeof(*pre));
      pre->type = HK_CS_CDM;
      list_addtail(&pre->node, &rpre->node);
      precb->current_cs.pre_gfx = pre;
      hk_sync_stream_created(precb, pre, &precb->current_cs.pre_gfx, true);
      pre->stats.cmds++;
      precb->current_cs.pre_gfx = NULL;
      end_render(precb);

      T("heavy render with pre_gfx records lead_ts_defer",
        rpre->sync.lead_ts_defer &&
        hk_sync_find_deferred_lead_ts(precb, HK_SYNC_LEAD_TS_DETACH_DRAWS) ==
           rpre);

      struct hk_cmd_buffer wrapper = {0};
      util_dynarray_init(&wrapper.sync_pass_records, NULL);
      struct hk_cs cs_buf[3];
      unsigned built = 0;
      T("build detached wrapper for pre_gfx heavy render",
        hk_sync_build_lead_ts_detached_cb(
           &wrapper, cs_buf, precb, rpre, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &built) &&
        built == 3);

      /* Order in wrapper must be [pre_gfx' (CDM #1), carrier (CDM #2), rpre']. */
      T("pre_gfx precedes carrier which precedes render in wrapper",
        cs_buf[0].type == HK_CS_CDM && cs_buf[0].stats.cmds == 1 &&
        cs_buf[1].type == HK_CS_CDM && same_req(cs_buf[1].timestamp.end, query(32)) &&
        cs_buf[2].type == HK_CS_VDM && !cs_buf[2].timestamp.vtx_end.handle &&
        cs_buf[0].sync.seq < cs_buf[1].sync.seq &&
        cs_buf[1].sync.seq < cs_buf[2].sync.seq);

      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *pair[] = {p0, &wrapper};
      struct hk_sync_resolved resolved[4] = {0};
      T("resolve detached pre_gfx wrapper",
        hk_sync_resolve_submit_ex(q, pair, 2, false, false, 0, resolved, NULL));
      T("pre_gfx and TA(B) overlap 3D(A); carrier and FRAG(B) wait on 3D(A)",
        resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].barrier[HK_SYNC_VDM] == 1 &&
        resolved[3].ta_split &&
        resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[3].barrier_ta[HK_SYNC_CDM] == 1 &&
        resolved[3].barrier[HK_SYNC_VDM] == 1 &&
        resolved[3].barrier[HK_SYNC_CDM] == 2);

      util_dynarray_fini(&wrapper.sync_pass_records);
   }

   /* 3. Genuine compute->vertex barrier is preserved when restoring dep_ta,
    *    while unrelated lead_ts VDM wait is dropped from TA. */
   {
      struct hk_cmd_buffer *p0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(p0);
      (void)dispatch(p0);

      struct hk_cmd_buffer *vbar = new_cmd(AGX_CHIP_G17P, true);
      hk_sync_barrier(vbar, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      stamp_all(vbar, 33);
      struct hk_cs *rvb = begin_render_draws(vbar, 64);
      vbar->render_pack.head = true;
      vbar->render_pack.head_ended = true;
      vbar->render_pack.head_stream = rvb;
      vbar->render_pack.head_pass.color_count = 1;
      vbar->render_pack.head_pass.att[0].iview = dummy_iv;
      vbar->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(vbar);

      struct hk_cmd_buffer wrapper = {0};
      util_dynarray_init(&wrapper.sync_pass_records, NULL);
      struct hk_cs cs_buf[2];
      unsigned built = 0;
      T("build detached wrapper with genuine compute->vertex barrier",
        hk_sync_build_lead_ts_detached_cb(
           &wrapper, cs_buf, vbar, rvb, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &built) &&
        built == 2);

      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *pair[] = {p0, &wrapper};
      struct hk_sync_resolved resolved[4] = {0};
      T("detached wrapper preserves compute->vertex barrier while dropping VDM TA wait",
        hk_sync_resolve_submit_ex(q, pair, 2, false, false, 0, resolved, NULL) &&
        resolved[3].ta_split &&
        resolved[3].barrier_ta[HK_SYNC_CDM] == 1 &&
        resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[3].barrier[HK_SYNC_VDM] == 1 &&
        resolved[3].barrier[HK_SYNC_CDM] == 2);

      util_dynarray_fini(&wrapper.sync_pass_records);
   }

   /* 4. Reopening a render stream via pass-merge clears lead_ts_defer. */
   {
      struct hk_cmd_buffer *pm = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(pm, 34);
      struct hk_cs *rpm = begin_render_draws(pm, 64);
      pm->render_pack.head = true;
      pm->render_pack.head_ended = true;
      pm->render_pack.head_stream = rpm;
      pm->render_pack.head_pass.color_count = 1;
      pm->render_pack.head_pass.att[0].iview = dummy_iv;
      pm->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(pm);
      T("lead_ts_defer set before pass-merge", rpm->sync.lead_ts_defer);
      hk_sync_merge_rendering(pm, rpm);
      T("hk_sync_merge_rendering clears lead_ts_defer", !rpm->sync.lead_ts_defer);
   }

   /* 5. VDM-absorb when new_cdm == 0 must preserve co-folded unretired prior
    *    compute waits on FRAG(B) while keeping TA(B) || 3D(A). */
   {
      struct hk_cmd_buffer *p0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(p0);

      struct hk_cmd_buffer *cb = new_cmd(AGX_CHIP_G17P, true);
      /* Graphics-scoped lead_ts (no CDM compute wait on the carrier itself) +
       * compute->fragment barrier on the render pass (e.g. merged render-pack
       * member or in-pass fragment wait on unretired prior compute X). */
      stamp(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 35);
      struct hk_cs *rb = begin_render_draws(cb, 64);
      cb->render_pack.head = true;
      cb->render_pack.head_ended = true;
      cb->render_pack.head_stream = rb;
      cb->render_pack.head_pass.color_count = 1;
      cb->render_pack.head_pass.att[0].iview = dummy_iv;
      cb->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(cb);
      rb->sync.dep[HK_SYNC_CDM].prior |= HK_SYNC_COMPUTE;

      T("graphics-scoped lead_ts + compute->frag barrier keeps lead_ts_defer",
        rb->sync.lead_ts_defer &&
        !(rb->sync.lead_ts_prior[HK_SYNC_CDM] & HK_SYNC_COMPUTE) &&
        (rb->sync.lead_ts_prior[HK_SYNC_VDM] & HK_SYNC_GFX));

      struct hk_cmd_buffer wrapper = {0};
      util_dynarray_init(&wrapper.sync_pass_records, NULL);
      struct hk_cs cs_buf[2];
      unsigned built = 0;
      T("build detached wrapper for compute->frag VDM-absorb regression",
        hk_sync_build_lead_ts_detached_cb(
           &wrapper, cs_buf, cb, rb, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &built) &&
        built == 2);

      struct hk_queue *q = new_queue(true);
      const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
      q->sync.submitted[HK_SYNC_CDM] = 10;
      q->sync.retired_ord[HK_SYNC_CDM] = 5;
      q->sync.last_absolute[comp_k][HK_SYNC_CDM] = 10;
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);

      struct hk_cmd_buffer *pair[] = {p0, &wrapper};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      uint32_t sq_cdm = 1;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      T("resolve compute->frag VDM-absorb submission",
        hk_sync_resolve_submit_ex(q, pair, 2, false, false, 0, resolved, NULL));
      /* Before absorption, FRAG(B)'s wait on prior compute 10 was co-folded
       * into barrier[CDM] == 1 (the carrier). */
      T("pre-absorb: FRAG(B) co-folded prior compute into carrier barrier",
        resolved[1].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[1].prior[HK_SYNC_CDM] == 0 &&
        resolved[2].barrier[HK_SYNC_CDM] == 1);

      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned abs_ok = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, pair, 2, false, NULL, false, prior_base, &sq_cdm,
         resolved, 3, absorbed_mask, absorbed_ts, &opts);
      T("VDM-absorb with new_cdm==0 retains prior_base[CDM] on FRAG(B) while TA(B) || 3D(A)",
        abs_ok == 1 && absorbed_mask[1] && sq_cdm == 0 &&
        absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(35)) &&
        resolved[2].ta_split &&
        resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].prior_ta[HK_SYNC_VDM] == 0 &&
        resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].prior_ta[HK_SYNC_CDM] == 0 &&
        resolved[2].barrier[HK_SYNC_VDM] == 1 &&
        resolved[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].prior[HK_SYNC_CDM] == prior_base[HK_SYNC_CDM]);

      util_dynarray_fini(&wrapper.sync_pass_records);
   }

   /* 6. Detached wrapper preserves source->sync.last entries that are not
    *    implied by stream sync.kind (e.g. vkCmdSetEvent last[STAMP][VDM]). */
   {
      struct hk_cmd_buffer *evcb = new_host_published_cmd(AGX_CHIP_G17P, true);
      stamp_all(evcb, 36);
      struct hk_cs *r1 = begin_render_draws(evcb, 64);
      evcb->render_pack.head = true;
      evcb->render_pack.head_ended = true;
      evcb->render_pack.head_stream = r1;
      evcb->render_pack.head_pass.color_count = 1;
      evcb->render_pack.head_pass.att[0].iview = dummy_iv;
      evcb->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(evcb);

      struct hk_cs *r2 = render(evcb);
      T("vkCmdSetEvent stamps VDM2 without adding HK_SYNC_STAMP to r2->sync.kind",
        hk_sync_stamp_event(evcb, query(37), HK_SYNC_GFX) &&
        !(r2->sync.kind & HK_SYNC_STAMP) &&
        evcb->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_VDM] == r2);

      struct hk_cmd_buffer wrapper = {0};
      util_dynarray_init(&wrapper.sync_pass_records, NULL);
      struct hk_cs cs_buf[3];
      unsigned built = 0;
      T("build detached wrapper for CB with trailing vkCmdSetEvent",
        hk_sync_build_lead_ts_detached_cb(
           &wrapper, cs_buf, evcb, r1, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &built) &&
        built == 3);

      const unsigned stamp_k = util_logbase2(HK_SYNC_STAMP);
      T("detached wrapper preserves last[STAMP][VDM] == mapped(VDM2) and carrier in CDM",
        wrapper.sync.last[stamp_k][HK_SYNC_VDM] == &cs_buf[2] &&
        wrapper.sync.last_any[HK_SYNC_VDM] == &cs_buf[2] &&
        wrapper.sync.last[stamp_k][HK_SYNC_CDM] == &cs_buf[0] &&
        wrapper.sync.last_any[HK_SYNC_CDM] == &cs_buf[0]);

      util_dynarray_fini(&wrapper.sync_pass_records);
   }

   /* 7. VDM absorption of a bare CDM stamp carrier C(Q0) onto untimestamped
    *    render R0 must raise a VDM barrier on R0 for any subsequent
    *    timestamped CDM stream D1(Q1) on a cdm_stamp_queue_ordered() queue
    *    even when D1 has dep_off == 0, preserving Q0 <= Q1 monotonicity. */
   {
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 40);
      hk_sync_flush_pending_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *d1 = dispatch(cb2);
      stamp(cb2, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 41);

      T("D1 carries COMPUTE_SHADER end stamp Q1 without graphics VDM dep",
        is_end(d1, 41) && d1->sync.dep[HK_SYNC_VDM].cut == NULL &&
        !(d1->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX));

      struct hk_queue *q = new_queue(true);
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      T("resolve [R0], [C(Q0)], [D1 + stamp(COMPUTE_SHADER, Q1)]",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      T("pre-absorb: D1 has dep_off == 0 on cdm_stamp_queue_ordered queue",
        resolved[1].barrier[HK_SYNC_VDM] == 1 &&
        resolved[2].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].prior[HK_SYNC_VDM] == 0 &&
        resolved[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].prior[HK_SYNC_CDM] == 0);

      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned abs_ok = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm,
         resolved, 3, absorbed_mask, absorbed_ts, &opts);
      T("VDM-absorbed C(Q0) raises VDM barrier on R0 for subsequent D1(Q1)",
        abs_ok == 1 && absorbed_mask[1] && !absorbed_mask[2] && sq_cdm == 1 &&
        absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(40)) &&
        resolved[2].index == 1 &&
        resolved[2].barrier[HK_SYNC_VDM] == 1);

      /* Single-CB detached wrapper: subsequent timestamped CDM D1(Q1) inside
       * the same CB must also depend on the inserted carrier. */
      struct hk_cmd_buffer *scb = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(scb, 42);
      struct hk_cs *sr1 = begin_render_draws(scb, 64);
      scb->render_pack.head = true;
      scb->render_pack.head_ended = true;
      scb->render_pack.head_stream = sr1;
      scb->render_pack.head_pass.color_count = 1;
      scb->render_pack.head_pass.att[0].iview = dummy_iv;
      scb->render_pack.head_pass.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      end_render(scb);
      struct hk_cs *sd1 = dispatch(scb);
      stamp(scb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 43);

      struct hk_cmd_buffer swrap = {0};
      util_dynarray_init(&swrap.sync_pass_records, NULL);
      struct hk_cs scs_buf[3];
      unsigned sbuilt = 0;
      T("single-CB detached wrapper orders later timestamped CDM after carrier",
        is_end(sd1, 43) &&
        hk_sync_build_lead_ts_detached_cb(
           &swrap, scs_buf, scb, sr1, carrier_addr, carrier_bytes,
           sizeof(carrier_bytes), &sbuilt) &&
        sbuilt == 3 &&
        scs_buf[2].sync.dep[HK_SYNC_CDM].cut == &scs_buf[0] &&
        scs_buf[2].sync.dep_ta[HK_SYNC_CDM].cut == &scs_buf[0]);
      util_dynarray_fini(&swrap.sync_pass_records);
   }

   /* 8. Compute-only bare timestamp carrier (cs_vdm_abs == 0) after an
    *    unrelated render R0 must NOT be absorbed onto R0. */
   {
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp(cb1, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 44);
      hk_sync_flush_pending_timestamp(cb1);

      struct hk_queue *q = new_queue(true);
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1};
      struct hk_sync_resolved resolved[2] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 1;
      bool absorbed_mask[2] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[2] = {0};
      T("resolve [R0], [compute-only bare carrier]",
        hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved, NULL));
      T("compute-only bare carrier has cs_vdm_abs == 0",
        resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[1].prior[HK_SYNC_VDM] == 0);

      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned abs_ok = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm,
         resolved, 2, absorbed_mask, absorbed_ts, &opts);
      T("compute-only bare carrier (cs_vdm_abs == 0) is NOT absorbed onto R0",
        abs_ok == 0 && !absorbed_mask[1] && absorbed_ts[0].count == 0 &&
        sq_cdm == 1);
   }

   /* 9. Unretired slow render R1 (VDM ordinal k-1) + independent untimestamped
    *    fast render R2 (VDM ordinal k, no VDM dep on R1) + bare CDM stamp
    *    carrier C(Q2) with cs_vdm_abs == k (and k-1): C must NOT be absorbed
    *    onto R2 while R1 is unretired and R2 does not wait on R1, and MUST be
    *    absorbed when R2 waits on R1 or when R1 is already retired. */
   {
      for (unsigned mode = 0; mode < 4; mode++) {
         /* mode 0: R1 unretired, R2 independent, C waits on k   -> NOT absorbed
          * mode 1: R1 unretired, R2 independent, C waits on k-1 -> NOT absorbed
          * mode 2: R1 unretired, R2 waits on R1, C waits on k   -> absorbed
          * mode 3: R1 retired,   R2 independent, C waits on k   -> absorbed */
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cb_r1 = new_cmd(AGX_CHIP_G17P, true);
         (void)render(cb_r1);
         struct hk_cmd_buffer *pre_cmds[] = {cb_r1};
         T("submit prior slow render R1 at VDM ordinal 1",
           submit(q, pre_cmds, 1) && q->sync.submitted[HK_SYNC_VDM] == 1);

         if (mode == 3)
            q->sync.retired_ord[HK_SYNC_VDM] = 1;

         struct hk_cmd_buffer *cb_r2 = new_cmd(AGX_CHIP_G17P, true);
         if (mode == 2)
            hk_sync_barrier(cb_r2, HK_SYNC_GFX, HK_SYNC_GFX);
         (void)render(cb_r2);

         struct hk_cmd_buffer *cb_c = new_cmd(AGX_CHIP_G17P, true);
         stamp_all(cb_c, 45 + mode);
         hk_sync_flush_lead_timestamp(cb_c);

         struct hk_sync_cdm_pre_state pre_cdm;
         hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);

         struct hk_cmd_buffer *cmds[] = {cb_r2, cb_c};
         struct hk_sync_resolved resolved[2] = {0};
         uint64_t prior_base[HK_SYNC_NUM_SQ] = {
            q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM]
         };
         uint32_t sq_cdm = 1;
         bool absorbed_mask[2] = {0};
         struct hk_sync_absorbed_ts absorbed_ts[2] = {0};
         T("resolve [R2], [C] after prior render R1",
           hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved,
                                     NULL));
         if (mode == 1) {
            /* Carrier waiting on R1 (k-1 = 1) directly. */
            resolved[1].barrier[HK_SYNC_VDM] = DRM_ASAHI_BARRIER_NONE;
            resolved[1].prior[HK_SYNC_VDM] = 1;
         }

         if (mode == 2) {
            T("R2 waits on unretired prior R1",
              resolved[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
              resolved[0].prior[HK_SYNC_VDM] == 1);
         } else {
            T("R2 is independent of prior R1",
              resolved[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
              resolved[0].prior[HK_SYNC_VDM] == 0);
         }

         const struct hk_sync_absorb_opts opts = {
            .allow_vdm_absorb = true,
            .pre_cdm = &pre_cdm,
         };
         unsigned abs_ok = hk_sync_absorb_bare_stamp_carriers_ex(
            &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm,
            resolved, 2, absorbed_mask, absorbed_ts, &opts);
         if (mode == 0 || mode == 1) {
            T("carrier is NOT absorbed onto independent fast R2 while R1 is unretired",
              abs_ok == 0 && !absorbed_mask[1] && absorbed_ts[0].count == 0 &&
              sq_cdm == 1);
         } else {
            T("carrier IS absorbed onto R2 when R2 waits on R1 or R1 is retired",
              abs_ok == 1 && absorbed_mask[1] && absorbed_ts[0].count == 1 &&
              same_slot(absorbed_ts[0].ts[0], query(45 + mode)) && sq_cdm == 0);
         }
      }
   }
}

/* Submit-time empty-CDM timestamp carrier coalescing (Rule A) and cross-CB
 * leading carrier absorption onto real compute/render work (Rule B) using
 * primary slots + kernel ts_end_copies[8]/ts_frag_end_copies[8], plus
 * monotonicity, SIMULTANEOUS_USE, skip_mask, and HK_EMPTY_CDM_COALESCE=0
 * revert guards. */
static void
test_empty_cdm_ts_coalesce(void)
{
   /* 1. Rule A: adjacent cross-CB empty CDM carriers coalesce into 1 CDM kick
    *    with ts_end_copies[0..1], remapping downstream consumer CDM barrier. */
   {
      struct hk_queue *q = new_queue(true);
      q->drm.timeline_value = 10;
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb0, 20);
      hk_sync_flush_lead_timestamp(cb0);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 21);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 22);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17P, true);
      (void)copy_query_results(cb3);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 4;
      bool absorbed_mask[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[4] = {0};
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);

      T("Rule A: resolve 3 adjacent empty CDM carriers + consumer",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts, &opts);

      struct drm_asahi_cmd_compute wire = {
         .ts.end.handle = last_cs(cb0)->timestamp.end.handle,
         .ts.end.offset = last_cs(cb0)->timestamp.end.offset_B,
      };
      hk_queue_apply_absorbed_timestamps(&absorbed_ts[0], &wire.ts.end,
                                         wire.ts_end_copies, true);

      T("Rule A: 3 adjacent empty CDM carriers coalesce into 1 CDM kick",
        absorbed == 2 && !absorbed_mask[0] && absorbed_mask[1] &&
        absorbed_mask[2] && !absorbed_mask[3] &&
        absorbed_ts[0].count == 2 &&
        same_slot(absorbed_ts[0].ts[0], query(21)) &&
        same_slot(absorbed_ts[0].ts[1], query(22)) &&
        same_drm_ts(wire.ts.end, query(20)) &&
        same_drm_ts(wire.ts_end_copies[0], query(21)) &&
        same_drm_ts(wire.ts_end_copies[1], query(22)) &&
        wire.ts_end_copies[2].handle == 0 &&
        resolved[3].barrier[HK_SYNC_CDM] == 1 && sq_cdm == 2 &&
        q->sync.submitted[HK_SYNC_CDM] == 2);
   }

   /* 2. Rule A capacity boundary: 1 carrier + 9 consecutive bare carriers
    *    absorbs 8 into ts_end_copies[0..7] and leaves the 9th emitted. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cmds[10];
      for (unsigned i = 0; i < 10; ++i) {
         cmds[i] = new_cmd(AGX_CHIP_G17P, true);
         stamp_all(cmds[i], 100 + i);
         hk_sync_flush_lead_timestamp(cmds[i]);
      }
      struct hk_sync_resolved resolved[10] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 10;
      bool absorbed_mask[10] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[10] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .compute_ts_copies = true,
      };
      T("Rule A cap: resolve 10 adjacent bare carriers",
        hk_sync_resolve_submit_ex(q, cmds, 10, false, false, 0, resolved,
                                  NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 10, false, NULL, false, prior_base, &sq_cdm, resolved,
         10, absorbed_mask, absorbed_ts, &opts);
      T("Rule A cap: exactly 8 coalesce into ts_end_copies[0..7], 9th stays",
        absorbed == 8 && !absorbed_mask[0] && absorbed_mask[8] &&
        !absorbed_mask[9] && absorbed_ts[0].count == 8 && sq_cdm == 2 &&
        resolved[9].index == 2 && resolved[9].barrier[HK_SYNC_CDM] == 1);
   }

   /* 3. Rule B (Compute): leading empty CDM carriers absorb onto preceding
    *    already-timestamped real compute stream via ts_end_copies. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *d0 = dispatch(cb0);
      d0->timestamp.end = query(30);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 31);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 32);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17P, true);
      (void)copy_query_results(cb3);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 4;
      bool absorbed_mask[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[4] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .compute_ts_copies = true,
      };
      T("Rule B compute: resolve stamped CDM + 2 carriers + consumer",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts, &opts);

      struct drm_asahi_cmd_compute wire = {
         .ts.end.handle = d0->timestamp.end.handle,
         .ts.end.offset = d0->timestamp.end.offset_B,
      };
      hk_queue_apply_absorbed_timestamps(&absorbed_ts[0], &wire.ts.end,
                                         wire.ts_end_copies, true);

      T("Rule B compute: stamped CDM absorbs both carriers into ts_end_copies",
        absorbed == 2 && !absorbed_mask[0] && absorbed_mask[1] &&
        absorbed_mask[2] && !absorbed_mask[3] &&
        absorbed_ts[0].count == 2 &&
        same_drm_ts(wire.ts.end, query(30)) &&
        same_drm_ts(wire.ts_end_copies[0], query(31)) &&
        same_drm_ts(wire.ts_end_copies[1], query(32)) &&
        resolved[3].barrier[HK_SYNC_CDM] == 1 && sq_cdm == 2);
   }

   /* 4. Rule B (Render): leading empty CDM carriers absorb onto preceding
    *    untimestamped render (ts_frag.end + ts_frag_end_copies[0]) AND onto
    *    already-timestamped render (ts_frag_end_copies[0]), remapping consumer
    *    from CDM to VDM. */
   {
      struct hk_queue *q = new_queue(true);
      q->drm.timeline_value = 12;
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 40);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 41);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17P, true);
      (void)copy_query_results(cb3);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[4] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 3;
      bool absorbed_mask[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[4] = {0};
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .pre_cdm = &pre_cdm,
      };
      T("Rule B render (untimestamped): resolve render + 2 carriers + consumer",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts, &opts);

      struct drm_asahi_cmd_render wire = {0};
      hk_queue_apply_absorbed_timestamps(&absorbed_ts[0], &wire.ts_frag.end,
                                         wire.ts_frag_end_copies, true);

      T("Rule B render (untimestamped): absorbs both into ts_frag.end + copy0",
        absorbed == 2 && !absorbed_mask[0] && absorbed_mask[1] &&
        absorbed_mask[2] && !absorbed_mask[3] &&
        absorbed_ts[0].count == 2 &&
        same_drm_ts(wire.ts_frag.end, query(40)) &&
        same_drm_ts(wire.ts_frag_end_copies[0], query(41)) &&
        wire.ts_frag_end_copies[1].handle == 0 &&
        resolved[3].barrier[HK_SYNC_VDM] == 1 &&
        resolved[3].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        sq_cdm == 1 && q->sync.submitted[HK_SYNC_CDM] == 1);
   }

   {
      struct hk_queue *q = new_queue(true);
      q->drm.timeline_value = 13;
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r0 = render(cb0);
      r0->timestamp.end = query(42);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 43);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1};
      struct hk_sync_resolved resolved[2] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 1;
      bool absorbed_mask[2] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[2] = {0};
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .pre_cdm = &pre_cdm,
      };
      T("Rule B render (stamped): resolve stamped render + bare carrier",
        hk_sync_resolve_submit_ex(q, cmds, 2, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 2, false, NULL, false, prior_base, &sq_cdm, resolved,
         2, absorbed_mask, absorbed_ts, &opts);

      struct drm_asahi_cmd_render wire = {
         .ts_frag.end.handle = r0->timestamp.end.handle,
         .ts_frag.end.offset = r0->timestamp.end.offset_B,
      };
      hk_queue_apply_absorbed_timestamps(&absorbed_ts[0], &wire.ts_frag.end,
                                         wire.ts_frag_end_copies, true);

      const unsigned stamp_bit = util_logbase2(HK_SYNC_STAMP);
      T("Rule B render (stamped): absorbs into ts_frag_end_copies[0], 0 CDM left",
        absorbed == 1 && !absorbed_mask[0] && absorbed_mask[1] &&
        absorbed_ts[0].count == 1 &&
        same_drm_ts(wire.ts_frag.end, query(42)) &&
        same_drm_ts(wire.ts_frag_end_copies[0], query(43)) &&
        sq_cdm == 0 && q->sync.submitted[HK_SYNC_CDM] == 0 &&
        q->sync.last_absolute[stamp_bit][HK_SYNC_VDM] == 1);
   }

   /* 5. Negative safety: newer CDM dep than render prev, newer VDM dep than
    *    carrier prev, and compute-only carrier after render must all refuse. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)dispatch(cb0); /* unretired CDM #1 */
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb1); /* independent VDM #1 (no CDM wait) */
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 50); /* waits on BOTH CDM #1 and VDM #1 */
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
      };
      T("Neg CDM-dep-on-render: resolve CDM + indep VDM + ALL_COMMANDS carrier",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, &opts);
      T("Neg CDM-dep-on-render: refuses absorbing carrier waiting on unwaited CDM",
        absorbed == 0 && !absorbed_mask[2] && sq_cdm == 2);
   }

   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0); /* VDM #1 */
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp(cb1, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 51); /* no VDM dep */
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 52); /* waits on VDM #1 */
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
      };
      T("Neg VDM-dep-on-carrier: resolve VDM + compute-only carrier + all carrier",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, &opts);
      T("Neg VDM-dep-on-carrier: refuses compute-only on VDM and stricter VDM on CDM",
        absorbed == 0 && !absorbed_mask[1] && !absorbed_mask[2] && sq_cdm == 2);
   }

   /* 6. Negative safety (R1/R2 render monotonicity guard): unretired slow R1 +
    *    independent fast R2 + bare carrier B must refuse; waiting R2->R1 or
    *    retired R1 must accept. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r1 = render(cb0);
      r1->timestamp.end = query(60);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb1); /* independent of R1 */
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 61);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 1;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
      };
      T("Neg R1/R2: resolve independent unretired R1 + R2 + carrier",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      T("Neg R1/R2: R2 has no VDM wait on R1",
        resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[1].prior[HK_SYNC_VDM] == 0);
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, &opts);
      T("Neg R1/R2: refuses absorbing carrier onto independent R2",
        absorbed == 0 && !absorbed_mask[2] && sq_cdm == 1);
   }

   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *r1 = render(cb0);
      r1->timestamp.end = query(62);
      hk_sync_barrier(cb0, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb1); /* waits on R1 */
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 63);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 1;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
      };
      T("Pos R1->R2: resolve ordered R1->R2 + carrier",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, &opts);
      T("Pos R1->R2: absorbs carrier onto R2 when R2 waits on R1",
        absorbed == 1 && absorbed_mask[2] && absorbed_ts[1].count == 1 &&
        same_slot(absorbed_ts[1].ts[0], query(63)) && sq_cdm == 0);
   }

   /* 7. Monotonicity on cdm_stamp_queue_ordered() queues:
    *    [R0, C(Q70), D1(COMPUTE_SHADER, Q71)] -> C absorbs onto R0 and D1's
    *    VDM barrier is raised to R0 even though stamp_wait() zeroed D1's CDM
    *    dependency. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 70);
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      (void)dispatch(cb2);
      stamp(cb2, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 71);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
      };
      T("Monotonicity: resolve R0 + C(Q70) + D1(COMPUTE_SHADER, Q71)",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      T("Monotonicity: pre-absorb D1 has no CDM/VDM barrier",
        resolved[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        resolved[2].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, &opts);
      T("Monotonicity: C absorbs onto R0 and raises D1 VDM barrier to R0",
        absorbed == 1 && absorbed_mask[1] && !absorbed_mask[2] &&
        absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(70)) &&
        resolved[2].barrier[HK_SYNC_VDM] == 1 && sq_cdm == 1);
   }

   /* 8. SIMULTANEOUS_USE CB re-submission stays 100% uncorrupted, skip_mask
    *    works with host-stripped reset, and HK_EMPTY_CDM_COALESCE=0 revert
    *    preserves #2677 single-slot VDM absorption without copies/Rule A. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb_r = new_cmd(AGX_CHIP_G17P, true);
      cb_r->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      struct hk_cs *r0 = render(cb_r);
      r0->timestamp.end = query(80);
      hk_sync_barrier(cb_r, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cmd_buffer *cb_c = new_cmd(AGX_CHIP_G17P, true);
      cb_c->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      stamp_all(cb_c, 81);
      hk_sync_flush_lead_timestamp(cb_c);
      struct hk_cs *c0 = last_cs(cb_c);

      /* Submit #1: {cb_r, cb_c, cb_r, cb_c} in one submit. */
      struct hk_cmd_buffer *cmds1[] = {cb_r, cb_c, cb_r, cb_c};
      struct hk_sync_resolved resolved1[4] = {0};
      uint64_t prior_base1[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm1 = 2;
      bool absorbed_mask1[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts1[4] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
      };
      T("SIMULTANEOUS_USE #1: resolve double occurrence",
        hk_sync_resolve_submit_ex(q, cmds1, 4, false, false, 0, resolved1,
                                  NULL));
      unsigned abs1 = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds1, 4, false, NULL, false, prior_base1, &sq_cdm1,
         resolved1, 4, absorbed_mask1, absorbed_ts1, &opts);

      /* Submit #2: re-submit {cb_r, cb_c} again. */
      struct hk_cmd_buffer *cmds2[] = {cb_r, cb_c};
      struct hk_sync_resolved resolved2[2] = {0};
      uint64_t prior_base2[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM]
      };
      uint32_t sq_cdm2 = 1;
      bool absorbed_mask2[2] = {0};
      struct hk_sync_absorbed_ts absorbed_ts2[2] = {0};
      T("SIMULTANEOUS_USE #2: resolve re-submission",
        hk_sync_resolve_submit_ex(q, cmds2, 2, false, false, 0, resolved2,
                                  NULL));
      unsigned abs2 = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds2, 2, false, NULL, false, prior_base2, &sq_cdm2,
         resolved2, 2, absorbed_mask2, absorbed_ts2, &opts);

      T("SIMULTANEOUS_USE: both submits absorb and source CBs stay untouched",
        abs1 == 2 && absorbed_mask1[1] && absorbed_mask1[3] && sq_cdm1 == 0 &&
        abs2 == 1 && absorbed_mask2[1] && sq_cdm2 == 0 &&
        list_is_singular(&cb_r->control_streams) &&
        list_is_singular(&cb_c->control_streams) &&
        same_req(r0->timestamp.end, query(80)) &&
        same_req(c0->timestamp.end, query(81)));
   }

   {
      /* skip_mask (host-stripped query reset between render and bare carrier). */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      (void)reset_stamps(cb1);
      hk_cmd_buffer_end_compute(cb1);
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 82);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      const bool strip_mask[3] = {false, true, false};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool tail_raised = false;
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);
      T("skip_mask: prepare host qcopies/qresets",
        hk_sync_prepare_host_qcopies(q, 3, sq_cdm));
      T("skip_mask: resolve with stripped reset",
        hk_sync_resolve_host_qcopies(q, cmds, 3, false, false, 0, &sq_cdm, 3,
                                     strip_mask, 1, &tail_raised));
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .skip_mask = strip_mask,
         .pre_cdm = &pre_cdm,
      };
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm,
         q->sync_resolved.data, 3, absorbed_mask, absorbed_ts, &opts);
      T("skip_mask: carrier after stripped qreset absorbs onto preceding render",
        absorbed == 1 && !absorbed_mask[0] && !absorbed_mask[1] &&
        absorbed_mask[2] && absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(82)) && sq_cdm == 0);
      util_dynarray_fini(&q->qcopy_remap);
      util_dynarray_fini(&q->sync_resolved);
   }

   {
      /* HK_EMPTY_CDM_COALESCE=0 revert:
       * - opts == NULL disables VDM absorption and copies completely.
       * - minimal opts (.allow_vdm_absorb = true, no copies) preserves #2677
       *   single-slot VDM absorption without copies or Rule A coalescing. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17P, true);
      (void)render(cb0);
      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb1, 83);
      hk_sync_flush_lead_timestamp(cb1);
      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17P, true);
      stamp_all(cb2, 84);
      hk_sync_flush_lead_timestamp(cb2);

      struct hk_cmd_buffer *cmds[] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      T("HK_EMPTY_CDM_COALESCE=0: resolve render + 2 bare carriers",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         3, absorbed_mask, absorbed_ts, NULL);
      T("HK_EMPTY_CDM_COALESCE=0: opts=NULL leaves both bare carriers intact",
        absorbed == 0 && !absorbed_mask[1] && !absorbed_mask[2] && sq_cdm == 2 &&
        q->sync.submitted[HK_SYNC_CDM] == 2);

      struct hk_queue *q2 = new_queue(true);
      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q2->sync, &pre_cdm);
      uint32_t sq_cdm2 = 2;
      T("HK_EMPTY_CDM_COALESCE=0 compat: resolve render + 2 bare carriers",
        hk_sync_resolve_submit_ex(q2, cmds, 3, false, false, 0, resolved, NULL));
      const struct hk_sync_absorb_opts compat_opts = {
         .allow_vdm_absorb = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned abs_compat = hk_sync_absorb_bare_stamp_carriers_ex(
         &q2->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm2, resolved,
         3, absorbed_mask, absorbed_ts, &compat_opts);
      T("HK_EMPTY_CDM_COALESCE=0 compat: preserves single-slot VDM absorb, leaves 2nd carrier",
        abs_compat == 1 && !absorbed_mask[0] && absorbed_mask[1] &&
        !absorbed_mask[2] && absorbed_ts[0].count == 1 &&
        same_slot(absorbed_ts[0].ts[0], query(83)) && sq_cdm2 == 1 &&
        q2->sync.submitted[HK_SYNC_CDM] == 1);
   }

   {
      /* COMPUTE_MULTI_CHANNEL:
       * 1. Rule B (CDM -> VDM): 7 chained bare carriers after a render all
       *    absorb into the render's ts_frag_end_copies[8]. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17S, true);
      (void)render(cb0);
      struct hk_cmd_buffer *cmds[8];
      cmds[0] = cb0;
      for (unsigned k = 0; k < 7; ++k) {
         cmds[k + 1] = new_cmd(AGX_CHIP_G17S, true);
         stamp_all(cmds[k + 1], 90 + k);
         hk_sync_flush_lead_timestamp(cmds[k + 1]);
      }

      struct hk_sync_cdm_pre_state pre_cdm;
      hk_sync_capture_cdm_pre_state(&q->sync, &pre_cdm);
      struct hk_sync_resolved resolved[8] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 7;
      bool absorbed_mask[8] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[8] = {0};
      T("multi_channel VDM absorb: resolve render + 7 carriers",
        hk_sync_resolve_submit_ex(q, cmds, 8, false, false, 0, resolved, NULL));
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .multi_channel_cdm = true,
         .pre_cdm = &pre_cdm,
      };
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 8, false, NULL, false, prior_base, &sq_cdm, resolved,
         8, absorbed_mask, absorbed_ts, &opts);
      bool all_matched = absorbed == 7 && !absorbed_mask[0] && sq_cdm == 0 &&
                         absorbed_ts[0].count == 7 &&
                         q->sync.submitted[HK_SYNC_CDM] == 0;
      for (unsigned k = 0; k < 7 && all_matched; ++k) {
         all_matched &= absorbed_mask[k + 1] &&
                        same_slot(absorbed_ts[0].ts[k], query(90 + k));
      }
      T("multi_channel VDM absorb: all 7 carriers absorb onto render",
        all_matched);
   }

   {
      /* COMPUTE_MULTI_CHANNEL Rule A (CDM -> CDM):
       * - Parallel C1, C2 (C2 does NOT wait on C1) + bare carrier C3 waiting
       *   on prefix 1..2: C3 MUST NOT absorb onto C2 (C1 can outlive C2).
       * - Chained C1 -> C2 (C2 waits on C1) + bare carrier C3 waiting on
       *   prefix 1..2: C3 DOES absorb onto C2. */
      struct hk_queue *q_par = new_queue(true);
      struct hk_cmd_buffer *cb_c1 = new_cmd(AGX_CHIP_G17S, true);
      (void)dispatch(cb_c1);
      struct hk_cmd_buffer *cb_c2 = new_cmd(AGX_CHIP_G17S, true);
      (void)dispatch(cb_c2);
      struct hk_cmd_buffer *cb_c3 = new_cmd(AGX_CHIP_G17S, true);
      stamp_all(cb_c3, 98);
      hk_sync_flush_lead_timestamp(cb_c3);

      struct hk_cmd_buffer *cmds_par[3] = {cb_c1, cb_c2, cb_c3};
      struct hk_sync_resolved resolved_par[3] = {0};
      uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm_par = 3;
      bool absorbed_mask[3] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[3] = {0};
      T("multi_channel parallel CDM: resolve C1, C2, C3",
        hk_sync_resolve_submit_ex(q_par, cmds_par, 3, false, false, 0,
                                  resolved_par, NULL));
      const struct hk_sync_absorb_opts mc_opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .multi_channel_cdm = true,
      };
      unsigned abs_par = hk_sync_absorb_bare_stamp_carriers_ex(
         &q_par->sync, cmds_par, 3, false, NULL, false, prior_base, &sq_cdm_par,
         resolved_par, 3, absorbed_mask, absorbed_ts, &mc_opts);
      T("multi_channel parallel CDM: C3 refuses absorb onto unchained C2",
        abs_par == 0 && !absorbed_mask[2] && sq_cdm_par == 3);

      struct hk_queue *q_seq = new_queue(true);
      struct hk_cmd_buffer *cb_seq1 = new_cmd(AGX_CHIP_G17S, true);
      (void)dispatch(cb_seq1);
      struct hk_cmd_buffer *cb_seq2 = new_cmd(AGX_CHIP_G17S, true);
      hk_sync_barrier(cb_seq2, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      (void)dispatch(cb_seq2);
      struct hk_cmd_buffer *cb_seq_st = new_cmd(AGX_CHIP_G17S, true);
      stamp_all(cb_seq_st, 99);
      hk_sync_flush_lead_timestamp(cb_seq_st);

      struct hk_cmd_buffer *cmds_seq[3] = {cb_seq1, cb_seq2, cb_seq_st};
      struct hk_sync_resolved resolved_seq[3] = {0};
      uint32_t sq_cdm_seq = 3;
      memset(absorbed_mask, 0, sizeof(absorbed_mask));
      memset(absorbed_ts, 0, sizeof(absorbed_ts));
      T("multi_channel chained CDM: resolve C1 -> C2 -> C3",
        hk_sync_resolve_submit_ex(q_seq, cmds_seq, 3, false, false, 0,
                                  resolved_seq, NULL));
      unsigned abs_seq = hk_sync_absorb_bare_stamp_carriers_ex(
         &q_seq->sync, cmds_seq, 3, false, NULL, false, prior_base, &sq_cdm_seq,
         resolved_seq, 3, absorbed_mask, absorbed_ts, &mc_opts);
      T("multi_channel chained CDM: C3 absorbs onto chained C2",
        abs_seq == 1 && absorbed_mask[2] && !absorbed_mask[1] &&
        absorbed_ts[1].count == 1 && same_slot(absorbed_ts[1].ts[0], query(99)) &&
        sq_cdm_seq == 2);
   }

   {
      /* Tail-deferred ring-heap-slot resets sit at indices
       * regular_cdm + 1 .. old_cdm_total and must NOT block bare-stamp
       * absorption on earlier renders/dispatches in the same submission. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17S, true);
      struct hk_cs *r1 = render(cb0);
      r1->timestamp.end = query(100);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17S, true);
      stamp_all(cb1, 101);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17S, true);
      stamp_all(cb2, 102);
      hk_sync_flush_lead_timestamp(cb2);

      /* Render 2 using ring heap slot 1 with a deferrable post-gfx heap reset,
       * followed by a trailing compute dispatch so hr_tail defers to tail. */
      struct hk_cmd_buffer *cb3 = new_cmd(AGX_CHIP_G17S, true);
      struct hk_cs *r2 = begin_render(cb3);
      (void)r2;
      hk_sync_heap_slot_used(cb3, 1);
      cb3->sync.heap_reset_recording = true;
      struct hk_cs *hr_tail = test_alloc(sizeof(*hr_tail));
      hr_tail->type = HK_CS_CDM;
      list_addtail(&hr_tail->node, &cb3->control_streams);
      hk_sync_stream_created(cb3, hr_tail, &cb3->current_cs.post_gfx, true);
      cb3->sync.heap_reset_recording = false;
      hr_tail->stats.cmds = 1;
      cb3->current_cs.post_gfx = NULL;
      cb3->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb3, false);

      struct hk_cs *c_tail = dispatch(cb3);
      (void)c_tail;

      struct hk_cmd_buffer *cmds[4] = {cb0, cb1, cb2, cb3};
      struct hk_sync_resolved resolved[8] = {0};
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 4;
      bool absorbed_mask[8] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[8] = {0};
      T("tail-deferred heap reset + bare stamps: resolve",
        hk_sync_resolve_submit_ex(q, cmds, 4, false, false, 0, resolved, NULL));
      /* Stream order: 0=r1, 1=st101, 2=st102, 3=r2, 4=hr_tail, 5=c_tail. */
      T("tail-deferred heap reset actually deferred past c_tail",
        resolved[4].index == 4 && resolved[5].index == 3);

      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .multi_channel_cdm = true,
      };
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 4, false, NULL, false, prior_base, &sq_cdm, resolved,
         6, absorbed_mask, absorbed_ts, &opts);
      T("tail-deferred heap reset: both bare carriers absorb onto r1",
        absorbed == 2 && !absorbed_mask[0] && absorbed_mask[1] &&
        absorbed_mask[2] && !absorbed_mask[4] && !absorbed_mask[5] &&
        absorbed_ts[0].count == 2 &&
        same_slot(absorbed_ts[0].ts[0], query(101)) &&
        same_slot(absorbed_ts[0].ts[1], query(102)));
      T("tail-deferred heap reset: ordinals and queue watermarks shift cleanly",
        sq_cdm == 2 && q->sync.submitted[HK_SYNC_CDM] == 2 &&
        resolved[5].index == 1 && resolved[4].index == 2 &&
        q->sync.last_heap_slot[1][HK_SYNC_CDM] == 2);
   }

   {
      /* Negative safety check: if a deferred heap reset is flushed mid-submit
       * because a later render reuses the same heap slot (with no later CDM
       * after that render), that later VDM depends on the flushed reset's
       * ordinal (> regular_cdm), so bare-stamp absorption must decline rather
       * than leave a dangling CDM barrier on the later render. */
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *cb0 = new_cmd(AGX_CHIP_G17S, true);
      struct hk_cs *r1 = begin_render(cb0);
      r1->timestamp.end = query(110);
      hk_sync_heap_slot_used(cb0, 1);
      cb0->sync.heap_reset_recording = true;
      struct hk_cs *hr_mid = test_alloc(sizeof(*hr_mid));
      hr_mid->type = HK_CS_CDM;
      list_addtail(&hr_mid->node, &cb0->control_streams);
      hk_sync_stream_created(cb0, hr_mid, &cb0->current_cs.post_gfx, true);
      cb0->sync.heap_reset_recording = false;
      hr_mid->stats.cmds = 1;
      cb0->current_cs.post_gfx = NULL;
      cb0->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb0, false);

      struct hk_cmd_buffer *cb1 = new_cmd(AGX_CHIP_G17S, true);
      stamp_all(cb1, 111);
      hk_sync_flush_lead_timestamp(cb1);

      struct hk_cmd_buffer *cb2 = new_cmd(AGX_CHIP_G17S, true);
      struct hk_cs *r2 = begin_render(cb2);
      (void)r2;
      hk_sync_heap_slot_used(cb2, 1);
      cb2->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb2, false);

      struct hk_cmd_buffer *cmds[3] = {cb0, cb1, cb2};
      struct hk_sync_resolved resolved[8] = {0};
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};
      uint32_t sq_cdm = 2;
      bool absorbed_mask[8] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[8] = {0};
      T("mid-submit flushed heap reset: resolve",
        hk_sync_resolve_submit_ex(q, cmds, 3, false, false, 0, resolved, NULL));
      /* Stream order: 0=r1, 1=hr_mid (idx 2), 2=st111 (idx 1), 3=r2 (waits CDM 2). */
      T("mid-submit flushed heap reset: r2 depends on hr_mid ordinal 2",
        resolved[1].index == 2 && resolved[2].index == 1 &&
        resolved[3].barrier[HK_SYNC_CDM] == 2);

      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
         .multi_channel_cdm = true,
      };
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cmds, 3, false, NULL, false, prior_base, &sq_cdm, resolved,
         4, absorbed_mask, absorbed_ts, &opts);
      T("mid-submit flushed heap reset: absorption declines safely",
        absorbed == 0 && sq_cdm == 2 && resolved[1].index == 2 &&
        resolved[3].barrier[HK_SYNC_CDM] == 2);
   }
}

int
main(void)
{
   test_context = ralloc_context(NULL);
   if (!test_context)
      return EXIT_FAILURE;

   test_carriers_order_no_application_work();
   test_query_commands_follow_carriers();
   test_consecutive_stamps_coalesce();
   test_host_published_stamps_get_carriers();
   test_native_carriers_keep_launch_unless_barrier_only();
   test_host_published_stamps_keep_pass_merge();
   test_host_published_copies_get_carriers();
   test_host_published_zone_placement();
   test_host_published_render_zones_share_a_launch();
   test_stamps_with_work_stay_distinct();
   test_batched_copies();
   test_in_pass_copies();
   test_copies_order_no_application_work();
   test_copy_consumers_wait();
   test_pass_merge_end_stamp();
   test_timestamp_resets_order_query_work_only();
   test_leading_stamp_rides_first_stream();
   test_leading_stamp_compute_bracket_and_barriers();
   test_leading_stamp_heavy_render_ta_split();
   test_absorb_bare_cdm_stamp_carriers();
   test_deferred_lead_ts_detach_and_vdm_absorb();
   test_empty_cdm_ts_coalesce();

   printf("%u tests, %u failures\n", tests, failures);
   ralloc_free(test_context);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
