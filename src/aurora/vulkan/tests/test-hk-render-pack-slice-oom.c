/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_render_pack_runs() falls back to the original command buffers
 * without modifying stream links when building a prefix, middle, inter-run
 * suffix, or trailing suffix slice fails to grow slice->sync_pass_records,
 * and where the members' timestamps land: a stamp that overflows the
 * packet's stamp slots is carried only on chips that complete a barrier-only
 * compute command, and a lone stamp always takes the packet's slot.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "util/ralloc.h"

void *__real_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void *__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void __wrap_util_flush_range_no_fence(const void *start, size_t size);
void __wrap_util_post_flush_fence(void);

static struct hk_queue *active_queue;
static bool fail_slice_record_grow;
static unsigned slice_grow_failures;

void *
__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                     unsigned growbytes)
{
   if (fail_slice_record_grow && active_queue && active_queue->rpack.slices) {
      for (unsigned i = 0; i < active_queue->rpack.slices_cap; ++i) {
         if (buf == &active_queue->rpack.slices[i].sync_pass_records) {
            slice_grow_failures++;
            return NULL;
         }
      }
   }
   return __real_util_dynarray_grow_bytes_slow(buf, growbytes);
}

void
__wrap_util_flush_range_no_fence(const void *start, size_t size)
{
   (void)start;
   (void)size;
}

void
__wrap_util_post_flush_fence(void)
{
}

static void *test_ctx;
static uint64_t next_addr = UINT64_C(0x1001000000);
static struct hk_image_view *fake_views[4];
static uint8_t fake_images[4][64];
static const uint64_t bg_usc = UINT64_C(0x1000040);
static const uint64_t eot_usc = UINT64_C(0x1000080);

static void *
talloc(size_t size)
{
   void *p = rzalloc_size(test_ctx, size);
   assert(p);
   return p;
}

static void
set_att(struct hk_render_pack_att *a, unsigned idx)
{
   a->iview = fake_views[idx];
   a->image = (const struct vk_image *)fake_images[idx];
   a->load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   a->store_op = VK_ATTACHMENT_STORE_OP_STORE;
   a->layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   a->resolve_mode = VK_RESOLVE_MODE_NONE;
   a->samples = 1;
}

static void
init_pass(struct hk_render_pack_pass *p)
{
   memset(p, 0, sizeof(*p));
   for (unsigned i = 0; i < 3; ++i)
      set_att(&p->att[i], i);
   set_att(&p->att[HK_RENDER_PACK_DEPTH], 3);
   p->att[HK_RENDER_PACK_DEPTH].layout =
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   p->area = (VkRect2D){.extent = {3024, 1964}};
   p->layer_count = 1;
   p->color_count = 3;
   p->layout_proof = true;
}

static struct hk_cs *
add_vdm(struct hk_cmd_buffer *cb, enum agx_chip chip, unsigned draws,
        uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH], bool set_term)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->cmd = cb;
   cs->type = HK_CS_VDM;
   cs->stats.cmds = draws;
   cs->stats.calls = draws;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 24;
   cs->tib.tile_size = 32 * 32;
   cs->cr.width = 3024;
   cs->cr.height = 1964;
   cs->cr.layers = 1;
   cs->cr.depth.buffer = UINT64_C(0x3000000);
   cs->cr.bg.main.usc = cs->cr.bg.partial.usc = bg_usc;
   cs->cr.eot.main.usc = cs->cr.eot.partial.usc = eot_usc;
   cs->area_x1 = 3024;
   cs->area_y1 = 1964;
   cs->tile_resources.stage = 1;

   uint8_t *bytes = talloc(64 + HK_CS_SPACE_PADDING);
   size_t t_len = 0;
   if (agx_chip_is_agx2(chip)) {
      uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
      agx_vdm_terminate(term);
      memcpy(bytes + 60, term, sizeof(term));
      t_len = sizeof(term);
   } else {
      struct agx_vdm_stream_terminate_core t;
      assert(agx_vdm_stream_terminate_core_pack(chip, &t));
      memcpy(bytes + 60, t.bytes, t.length);
      t_len = t.length;
   }
   cs->start = bytes;
   cs->current = bytes + 60 + t_len;
   cs->end = bytes + 64 + HK_CS_SPACE_PADDING;
   cs->addr = next_addr;
   next_addr += 0x10000;

   cs->sync.kind = HK_SYNC_GFX;
   cs->sync.seq = list_length(&cb->control_streams) + 1;
   list_addtail(&cs->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = cs;
   cb->sync.last_any[HK_SYNC_VDM] = cs;

   if (set_term) {
      cb->render_pack.terminate = bytes + 60;
      cb->render_pack.linked = 0;
      if (saved_term)
         memcpy(saved_term, bytes + 60, AGX_VDM_STREAM_LINK_CORE_LENGTH);
   }
   return cs;
}

static struct hk_cmd_buffer *
new_cb(struct hk_device *dev)
{
   struct hk_cmd_buffer *cb = talloc(sizeof(*cb));
   cb->vk.base.device = &dev->vk;
   cb->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cb->control_streams);
   list_inithead(&cb->vdm_allocations);
   list_inithead(&cb->uploader.main.bos);
   util_dynarray_init(&cb->sync_pass_records, test_ctx);
   return cb;
}

static struct hk_cmd_buffer *
make_single_split(struct hk_device *dev, unsigned draws,
                  uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH])
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   add_vdm(cb, dev->dev.chip, draws, saved_term, true);
   cb->render_pack.head = true;
   cb->render_pack.tail = true;
   cb->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb->render_pack.head_pass);
   init_pass(&cb->render_pack.tail_pass);
   return cb;
}

static void
add_pass_record(struct hk_cmd_buffer *cb, struct hk_cs *cs)
{
   struct hk_sync_pass_record rec = {
      .first = cs,
      .last = cs,
   };
   util_dynarray_append(&cb->sync_pass_records, rec);
}

static void
cleanup_queue_rpack_dev(struct hk_device *dev, struct hk_queue *q)
{
   if (dev && q->rpack.table_bo) {
      agx_bo_unreference(&dev->dev, q->rpack.table_bo);
      q->rpack.table_bo = NULL;
   }
   hk_queue_rpack_free_packets(q);
   util_dynarray_fini(&q->rpack.commands);
   util_dynarray_fini(&q->rpack.runs);
   util_dynarray_fini(&q->rpack.targets);
   util_dynarray_fini(&q->rpack.slice_cs);
   util_dynarray_fini(&q->rpack.aux_cs);
   util_dynarray_fini(&q->rpack.table_rebases);
   memset(&q->rpack, 0, sizeof(q->rpack));
}

static void
cleanup_queue_rpack(struct hk_queue *q)
{
   cleanup_queue_rpack_dev(NULL, q);
}

static void
init_dev(struct hk_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = chip;
}

static void
test_prefix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = new_cb(dev);
   struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
   add_vdm(cb0, dev->dev.chip, 4, term0, true);
   add_pass_record(cb0, v_pref);
   cb0->render_pack.tail = true;
   cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb0->render_pack.tail_pass);

   struct hk_cmd_buffer *cb1 = make_single_split(dev, 5, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* OOM on fresh prefix slice -> fallback with zero stream links modified. */
   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packing succeeds when slice growth succeeds. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) != 0);
   cleanup_queue_rpack(&q);

   /* Fallback when cb0 was previously linked restores terminate cleanly. */
   struct hk_queue q2 = {0};
   active_queue = &q2;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q2, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   struct agx_vdm_stream_terminate_core term_check;
   assert(agx_vdm_stream_terminate_core_pack(dev->dev.chip, &term_check));
   assert(memcmp(cb0->render_pack.terminate, term_check.bytes,
                 term_check.length) == 0);
   cleanup_queue_rpack(&q2);
   active_queue = NULL;
}

static void
test_middle_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term_mid[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb_mid = new_cb(dev);
   add_vdm(cb_mid, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_mid = add_vdm(cb_mid, dev->dev.chip, 2, NULL, false);
   add_vdm(cb_mid, dev->dev.chip, 5, term_mid, true); /* tail */
   add_pass_record(cb_mid, v_mid);
   cb_mid->render_pack.head = true;
   cb_mid->render_pack.tail = true;
   cb_mid->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb_mid->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb_mid->render_pack.head_pass);
   init_pass(&cb_mid->render_pack.tail_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb_mid->vk, &cb2->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 3,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb_mid->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb_mid->render_pack.terminate, term_mid, sizeof(term_mid)) == 0);

   /* Positive control: packs into [pktA, mid_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb_mid->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_inter_run_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term2[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 5, term2);
   struct hk_cmd_buffer *cb3 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk, &cb2->vk, &cb3->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 4,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb2->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb2->render_pack.terminate, term2, sizeof(term2)) == 0);

   /* Positive control: packs into [pktA, suffix_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb2->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_trailing_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packs into [pkt, suffix_slice]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

/* Where two packable command buffers' fragment-end stamps land when they are
 * submitted together: bit 0 is cb0's stamp (offset 0), bit 1 cb1's
 * (offset 8). */
struct stamp_landing {
   bool packed;
   unsigned packets;
   unsigned carriers;    /* compute commands on queue->ts_carrier_bo */
   unsigned carried;     /* their stamps */
   unsigned on_render;   /* the packet render's stamps */
   bool cb0_linked;
};

static struct stamp_landing
pack_stamped_pair(struct hk_device *dev, bool stamp0, bool stamp1,
                  bool have_carrier)
{
   struct hk_cmd_buffer *cb[2] = {
      make_single_split(dev, 3, NULL),
      make_single_split(dev, 4, NULL),
   };
   const bool stamp[2] = {stamp0, stamp1};
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_cs *v =
         list_last_entry(&cb[i]->control_streams, struct hk_cs, node);
      if (stamp[i])
         v->timestamp.end = (struct agx_timestamp_req){
            .addr = UINT64_C(0x5000000) + 8 * i, .handle = 7,
            .offset_B = 8 * i};
   }

   struct vk_command_buffer *cbs[] = {&cb[0]->vk, &cb[1]->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* A carrier that is already set up, so the queue maps nothing. Without
    * one, a carrier the planner did not count would dereference NULL. */
   static uint8_t carrier_map[4096];
   static struct agx_va carrier_va = {.addr = UINT64_C(0x6000000),
                                      .size_B = sizeof(carrier_map)};
   static struct agx_bo carrier = {
      .size = sizeof(carrier_map),
      .va = &carrier_va,
      ._map = carrier_map,
   };
   struct hk_queue q = {0};
   q.ts_carrier_bo = have_carrier ? &carrier : NULL;
   active_queue = &q;

   const uint64_t features = dev->dev.params.features;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct stamp_landing l = {
      .packed = hk_render_pack_runs(dev, &q, &submit, &eff),
   };
   dev->dev.params.features = features;

   if (l.packed) {
      for (unsigned i = 0; i < eff.command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(eff.command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd != cb[0] && cmd != cb[1])
            l.packets++;
         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr) {
               assert((size_t)((uint8_t *)cs->current - (uint8_t *)cs->start) ==
                      hk_ts_carrier_stream_len(dev->dev.chip));
               l.carriers++;
            }
            if (!cs->timestamp.end.handle)
               continue;
            const unsigned bit = 1u << (cs->timestamp.end.offset_B / 8);
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr) {
               assert(!(l.carried & bit));
               l.carried |= bit;
            } else if (cs->type == HK_CS_VDM) {
               assert(!(l.on_render & bit));
               l.on_render |= bit;
            }
         }
      }
   }
   l.cb0_linked = cb[0]->render_pack.linked != 0;
   cleanup_queue_rpack(&q);
   active_queue = NULL;
   return l;
}

/* Both command buffers end their render with a fragment-end stamp. The
 * packet has one fragment-end slot, so the second stamp overflows onto
 * queue->ts_carrier_bo (barrier-only on AGX_RECORD_CDM_BARRIER_ONLY_COMMAND
 * chips, 1-thread dummy launch on G16G). Elsewhere (G15S) the run stops
 * at the second command buffer, which keeps its own render and stamp. */
static void
test_overflow_stamp_carrier(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, true, true);
   if (hk_ts_carrier_supported(dev->dev.chip)) {
      assert(l.packed && l.packets == 1 && l.cb0_linked);
      assert(l.on_render == 1u && l.carried == 2u && l.carriers == 1);
   } else {
      assert(!l.cb0_linked && l.carriers == 0 && l.carried == 0);
   }
}

/* Only the first command buffer has a stamp: it takes the packet's slot on
 * every chip, with no carrier. The packet render starts as a copy of the
 * first member's stream (hk_render_pack_init()); had it kept that member's
 * stamp, adding the member would find the slot taken and also emit the stamp
 * as an overflow carrier the planner never counted: the barrier-only command
 * on G15S/G16G, and a NULL queue->ts_carrier_bo where nothing set one up. */
static void
test_first_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, false, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 1u && l.carried == 0 && l.carriers == 0);
}

/* Only the second one has a stamp: it takes the slot, with no carrier. */
static void
test_last_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, false, true, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 2u && l.carried == 0 && l.carriers == 0);
}

static void
check_cond(bool cond, const char *expr, int line)
{
   if (!cond) {
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
      exit(EXIT_FAILURE);
   }
}

#define CHECK(cond) check_cond((cond), #cond, __LINE__)

/* End-to-end submit-time lead_ts detachment across hk_render_pack_runs() and
 * hk_lead_ts_detach_submit(), including preserve_pack_load, pre_gfx ordering,
 * SIMULTANEOUS_USE immutability, and HK_LEAD_TS_DETACH=0 escape hatch. */
static void
test_lead_ts_detach_submit_and_render_pack(struct hk_device *dev)
{
   if (!agx_chip_agx3bc_path(dev->dev.chip) ||
       !hk_ts_carrier_supported(dev->dev.chip))
      return;

   static uint8_t carrier_map[4096];
   static struct agx_va carrier_va = {.addr = UINT64_C(0x6100000),
                                      .size_B = sizeof(carrier_map)};
   static struct agx_bo carrier = {
      .size = sizeof(carrier_map),
      .va = &carrier_va,
      ._map = carrier_map,
   };

   const uint64_t saved_features = dev->dev.params.features;
   const bool saved_detach = dev->lead_ts_detach_enabled;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev->lead_ts_detach_enabled = true;

   const uint16_t lead_mask = HK_SYNC_ALL | HK_SYNC_STAMP | HK_SYNC_QRESET;
   const struct agx_timestamp_req lead_req = {
      .handle = 17,
      .addr = UINT64_C(0x80000),
      .offset_B = 16,
   };
   const struct agx_timestamp_req end_req = {
      .handle = 17,
      .addr = UINT64_C(0x80000),
      .offset_B = 24,
   };

   /* 1. Two compatible heavy LOAD render CBs packed by hk_render_pack_runs():
    *    packing is preserved AND cb0's deferred lead_ts detaches onto
    *    lead_stamp_cs so TA(packed) overlaps prior 3D(A). */
   {
      struct hk_cmd_buffer *prior = new_cb(dev);
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *pr = add_vdm(prior, dev->dev.chip, 10, dummy_t, false);
      pr->sync.kind = HK_SYNC_GFX;
      pr->sync.seq = 1;
      prior->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = pr;
      prior->sync.last_any[HK_SYNC_VDM] = pr;

      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 3;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 2;
      v1->timestamp.end = end_req;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[3] = {&prior->vk, &cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(pkt_cmd != cb0 && pkt_cmd != cb1);
      CHECK(list_length(&pkt_cmd->control_streams) == 2);

      struct hk_cs *lcs =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      struct hk_cs *pcs =
         list_last_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(lcs->type == HK_CS_CDM && lcs->addr == carrier_va.addr);
      CHECK(lcs->timestamp.end.handle == lead_req.handle &&
            lcs->timestamp.end.offset_B == lead_req.offset_B);
      CHECK(pcs->type == HK_CS_VDM && !pcs->timestamp.vtx_end.handle);
      CHECK(pcs->timestamp.end.handle == end_req.handle &&
            pcs->timestamp.end.offset_B == end_req.offset_B);

      struct hk_cmd_buffer *rlist[2] = {prior, pkt_cmd};
      struct hk_sync_resolved resolved[3] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* Carrier waits on prior VDM #1; packed render TA overlaps prior VDM #1
       * while FRAG waits on prior VDM #1 and carrier CDM #1. */
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].ta_split);
      CHECK(resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].barrier[HK_SYNC_CDM] == 1);

      /* Original CBs untouched. */
      CHECK(v0->timestamp.vtx_end.handle == lead_req.handle &&
            v0->sync.lead_ts_defer);

      /* Escape hatch (HK_LEAD_TS_DETACH=0): packs without detaching lead_ts. */
      dev->lead_ts_detach_enabled = false;
      struct vk_queue_submit eff_off = {0};
      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff_off));
      CHECK(eff_off.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_off =
         container_of(eff_off.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(list_is_singular(&pkt_off->control_streams));
      struct hk_cs *pcs_off =
         list_first_entry(&pkt_off->control_streams, struct hk_cs, node);
      CHECK(pcs_off->timestamp.vtx_end.handle == lead_req.handle &&
            (pcs_off->sync.dep_ta[HK_SYNC_VDM].prior & HK_SYNC_GFX) != 0);
      dev->lead_ts_detach_enabled = true;

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   /* 1b. Two compatible LOAD CBs where cb0 also has a pre_gfx CDM stream:
    *     packed stream order is [pre_cs, lead_stamp_cs, p->cs] so pre_cs and
    *     TA(p->cs) overlap prior 3D while lead_stamp_cs and FRAG(p->cs) wait. */
   {
      struct hk_cmd_buffer *prior = new_cb(dev);
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *pr = add_vdm(prior, dev->dev.chip, 10, dummy_t, false);
      pr->sync.kind = HK_SYNC_GFX;
      pr->sync.seq = 1;
      prior->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = pr;
      prior->sync.last_any[HK_SYNC_VDM] = pr;

      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      struct hk_cs *pre0 = talloc(sizeof(*pre0));
      pre0->cmd = cb0;
      pre0->type = HK_CS_CDM;
      pre0->stats.cmds = pre0->stats.calls = 1;
      pre0->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      pre0->sync.seq = 2;
      list_addtail(&pre0->node, &cb0->control_streams);

      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 3;
      v0->sync.pre_count = 1;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].cut = pre0;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].cut = pre0;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM] = pre0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX_MEM)][HK_SYNC_CDM] = pre0;
      cb0->sync.last_any[HK_SYNC_CDM] = pre0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 2;
      v1->timestamp.end = end_req;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[3] = {&prior->vk, &cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(list_length(&pkt_cmd->control_streams) == 3);

      struct hk_cs *s0 =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      struct hk_cs *s1 = list_entry(s0->node.next, struct hk_cs, node);
      struct hk_cs *s2 =
         list_last_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(s0->type == HK_CS_CDM && s0->stats.cmds == 1);
      CHECK(s1->type == HK_CS_CDM && s1->addr == carrier_va.addr &&
            s1->timestamp.end.handle == lead_req.handle);
      CHECK(s2->type == HK_CS_VDM && !s2->timestamp.vtx_end.handle);

      struct hk_cmd_buffer *rlist[2] = {prior, pkt_cmd};
      struct hk_sync_resolved resolved[4] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* s0 (pre_cs CDM #1) overlaps prior VDM #1; s1 (carrier CDM #2) waits on
       * VDM #1; s2 TA waits only on s0 (CDM #1) while FRAG waits on VDM #1 and
       * carrier (CDM #2). */
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].ta_split);
      CHECK(resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier_ta[HK_SYNC_CDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_CDM] == 2);

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   /* 2. Unpacked standalone / SIMULTANEOUS_USE heavy CBs via
    *    hk_lead_ts_detach_submit(), submitted twice in one submit +
    *    HK_LEAD_TS_DETACH=0 escape hatch. */
   {
      struct hk_cmd_buffer *cb_sim = new_cb(dev);
      cb_sim->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *vs = add_vdm(cb_sim, dev->dev.chip, 64, dummy_t, false);
      vs->sync.kind = HK_SYNC_GFX;
      vs->sync.seq = 3;
      vs->timestamp.vtx_end = lead_req;
      vs->timestamp.end = end_req;
      vs->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      vs->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      vs->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      vs->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      vs->sync.lead_ts_defer = true;
      vs->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      vs->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      vs->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      vs->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb_sim->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = vs;
      cb_sim->sync.last_any[HK_SYNC_VDM] = vs;

      struct hk_sync_resolved orig_resolved = vs->sync.resolved;

      struct vk_command_buffer *arr[2] = {&cb_sim->vk, &cb_sim->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;

      /* Escape hatch: HK_LEAD_TS_DETACH=0 refuses detach. */
      dev->lead_ts_detach_enabled = false;
      CHECK(!hk_lead_ts_detach_submit(dev, &q, &submit, &eff));
      dev->lead_ts_detach_enabled = true;

      /* Enabled: both occurrences of SIMULTANEOUS_USE CB detach independently
       * without mutating cb_sim. */
      CHECK(hk_lead_ts_detach_submit(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *w0 =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cmd_buffer *w1 =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(w0 != cb_sim && w1 != cb_sim && w0 != w1);
      CHECK((w0->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0);
      CHECK(list_length(&w0->control_streams) == 2 &&
            list_length(&w1->control_streams) == 2);
      struct hk_cs *w0_car =
         list_first_entry(&w0->control_streams, struct hk_cs, node);
      CHECK(w0_car->type == HK_CS_CDM && w0_car->addr == carrier_va.addr &&
            (size_t)((uint8_t *)w0_car->current - (uint8_t *)w0_car->start) ==
               hk_ts_carrier_stream_len(dev->dev.chip));

      struct hk_cmd_buffer *rlist[2] = {w0, w1};
      struct hk_sync_resolved resolved[4] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* 2nd occurrence's carrier waits on 1st render (VDM #1); 2nd render's TA
       * overlaps 1st render while its FRAG waits on VDM #1 and carrier CDM #2. */
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].ta_split);
      CHECK(resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_CDM] == 2);

      /* SIMULTANEOUS_USE CB is completely unmutated! */
      CHECK(list_is_singular(&cb_sim->control_streams));
      CHECK(vs->timestamp.vtx_end.handle == lead_req.handle);
      CHECK(vs->sync.lead_ts_defer);
      CHECK(memcmp(&vs->sync.resolved, &orig_resolved, sizeof(orig_resolved)) == 0);

      hk_queue_lead_ts_detach_free(&q);
   }

   /* 3. first_multi run with deferred lead_ts on member 0 must NOT overflow
    *    member 0's vtx_end without planner reservation (no assert, no NULL
    *    ts_carrier_bo dereference). */
   {
      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
      v_pref->sync.kind = HK_SYNC_GFX;
      v_pref->sync.seq = 1;
      add_pass_record(cb0, v_pref);

      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 2;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = false;
      cb0->render_pack.tail = true;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 1;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[2] = {&cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      /* Deliberately leave q.ts_carrier_bo == NULL: planner reserves 0 overflow
       * stamps and does not detach lead_ts on first_multi, so packer must keep
       * member 0's vtx_end inline without touching ts_carrier_bo. */
      q.ts_carrier_bo = NULL;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(pkt_cmd != cb0 && pkt_cmd != cb1);
      CHECK(list_is_singular(&pkt_cmd->control_streams));
      struct hk_cs *pcs =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(pcs->type == HK_CS_VDM);
      CHECK(pcs->timestamp.vtx_end.handle == lead_req.handle &&
            pcs->timestamp.vtx_end.offset_B == lead_req.offset_B);

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   dev->dev.params.features = saved_features;
   dev->lead_ts_detach_enabled = saved_detach;
}

static struct hk_cmd_buffer *
make_ts_only_cb(struct hk_device *dev, struct agx_bo *pool_bo, void *pool_map,
                uint32_t handle, uint32_t offset_B, bool with_alias)
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   cb->render_pack.head_open = true;
   cb->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   struct hk_cs *s = talloc(sizeof(*s));
   s->cmd = cb;
   s->type = HK_CS_CDM;
   s->sync.kind = HK_SYNC_STAMP;
   s->sync.seq = 1;
   list_addtail(&s->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] = s;
   cb->sync.last_any[HK_SYNC_CDM] = s;
   s->timestamp.end = (struct agx_timestamp_req){
      .addr = UINT64_C(0x5000000) + offset_B,
      .pool_bo = pool_bo,
      .pool_map = pool_map,
      .handle = handle,
      .offset_B = offset_B,
   };
   if (with_alias) {
      const struct agx_timestamp_req al = {
         .addr = UINT64_C(0x5000000) + offset_B + 8,
         .pool_bo = pool_bo,
         .pool_map = pool_map,
         .handle = handle,
         .offset_B = offset_B + 8,
      };
      assert(hk_cs_end_alias_add(s, al));
   }
   return cb;
}

/* Intervening timestamp-only CBs (cb=3, cb=5) between compatible render CBs
 * (cb=2, cb=4, cb=6) pack into ONE render packet with 0 overflow CDM carriers
 * when ts_alias_pack_enabled is true, stay split when disabled (HK_TS_ALIAS_PACK=0),
 * and refuse when cb=3 contains a real dispatch, query access, or END barrier. */
static void
test_timestamp_only_cb_intervening_pack(struct hk_device *dev)
{
   if (!hk_ts_carrier_supported(dev->dev.chip))
      return;

   alignas(8) uint64_t ts_mem[16] = {0};
   struct agx_bo pool_bo = {.size = sizeof(ts_mem), ._map = ts_mem};

   const uint64_t saved_features = dev->dev.params.features;
   const bool saved_alias_pack = dev->ts_alias_pack_enabled;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

   /* 1. Enabled: cb2 -> ts(cb3: q1,q2) -> cb4(q3) -> ts(cb5: q4,q5) -> cb6(q6)
    *    merges into 1 render packet with end=q0 and 6 end_aliases (0 carriers). */
   dev->ts_alias_pack_enabled = true;
   {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 92, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 1 * 8, true);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 46, NULL);
      struct hk_cmd_buffer *cb5 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 4 * 8, true);
      struct hk_cmd_buffer *cb6 = make_single_split(dev, 177, NULL);

      struct hk_cs *v2 =
         list_last_entry(&cb2->control_streams, struct hk_cs, node);
      struct hk_cs *v4 =
         list_last_entry(&cb4->control_streams, struct hk_cs, node);
      struct hk_cs *v6 =
         list_last_entry(&cb6->control_streams, struct hk_cs, node);
      v2->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000), .pool_bo = &pool_bo, .pool_map = ts_mem,
         .handle = 7, .offset_B = 0};
      v4->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000) + 3 * 8, .pool_bo = &pool_bo,
         .pool_map = ts_mem, .handle = 7, .offset_B = 3 * 8};
      v6->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000) + 6 * 8, .pool_bo = &pool_bo,
         .pool_map = ts_mem, .handle = 7, .offset_B = 6 * 8};

      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk,
                                         &cb5->vk, &cb6->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 5,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(eff.command_buffer_count == 1);
      assert(cb2->render_pack.linked != 0);
      assert(cb4->render_pack.linked != 0);

      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      assert(list_length(&pkt->control_streams) == 1);
      struct hk_cs *pcs =
         list_first_entry(&pkt->control_streams, struct hk_cs, node);
      assert(pcs->type == HK_CS_VDM && pcs->stats.cmds == 92 + 46 + 177);
      assert(pcs->timestamp.end.handle == 7 && pcs->timestamp.end.offset_B == 0);
      assert(hk_cs_end_alias_count(pcs) == 6);
      for (unsigned a = 0; a < 6; ++a) {
         const struct agx_timestamp_req *r = hk_cs_end_alias_get(pcs, a);
         assert(r->handle == 7 && r->offset_B == (a + 1) * 8);
      }

      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 2. Disabled (HK_TS_ALIAS_PACK=0): cb3/cb5 are not absorbed. */
   dev->ts_alias_pack_enabled = false;
   {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 92, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 1 * 8, false);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 46, NULL);
      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 3. Enabled, but cb3 has a real compute dispatch / query copy / END barrier:
    *    must refuse packing across cb3. */
   dev->ts_alias_pack_enabled = true;
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 10, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 8, false);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 10, NULL);
      struct hk_cs *c3 =
         list_first_entry(&cb3->control_streams, struct hk_cs, node);
      if (mode == 0)
         c3->stats.cmds = 1;
      else if (mode == 1)
         c3->query_access = true;
      else
         cb3->render_pack.head_dep = HK_M5_MERGE_DEP_END;

      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 4. Absorbed timestamp-only CB carrying CDM tail barriers (COMPUTE->COMPUTE
    *    and COMPUTE->VERTEX image barrier with bloom) between members with
    *    hoisted pre_cs must resolve those CDM requirements against last_cdm so
    *    pre2 waits on pre0 and queue->sync.tail_cdm_img_bloom is preserved for
    *    later submissions. */
   dev->ts_alias_pack_enabled = true;
   {
      const uint64_t img_bloom = UINT64_C(0x10400020);
      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cs *pre0 = talloc(sizeof(*pre0));
      pre0->cmd = cb0;
      pre0->type = HK_CS_CDM;
      pre0->stats.cmds = 1;
      pre0->stats.calls = 1;
      pre0->sync.kind = HK_SYNC_COMPUTE;
      pre0->sync.seq = 1;
      list_addtail(&pre0->node, &cb0->control_streams);
      cb0->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = pre0;
      cb0->sync.last_any[HK_SYNC_CDM] = pre0;
      add_vdm(cb0, dev->dev.chip, 12, NULL, true);
      cb0->render_pack.head = true;
      cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      struct hk_cmd_buffer *cb1 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 8, false);
      cb1->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM].prior =
         HK_SYNC_COMPUTE;
      cb1->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM].prior =
         HK_SYNC_COMPUTE;
      cb1->sync.cdm_img_bloom = img_bloom;

      struct hk_cmd_buffer *cb2 = new_cb(dev);
      struct hk_cs *pre2 = talloc(sizeof(*pre2));
      pre2->cmd = cb2;
      pre2->type = HK_CS_CDM;
      pre2->stats.cmds = 1;
      pre2->stats.calls = 1;
      pre2->sync.kind = HK_SYNC_COMPUTE;
      pre2->sync.seq = 1;
      list_addtail(&pre2->node, &cb2->control_streams);
      cb2->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = pre2;
      cb2->sync.last_any[HK_SYNC_CDM] = pre2;
      add_vdm(cb2, dev->dev.chip, 15, NULL, true);
      cb2->render_pack.head = true;
      cb2->render_pack.tail = true;
      cb2->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
      cb2->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb2->render_pack.head_pass);
      init_pass(&cb2->render_pack.tail_pass);

      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk, &cb2->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(eff.command_buffer_count == 1);

      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      assert(list_length(&pkt->control_streams) == 3);
      struct hk_cs *p_streams[3];
      unsigned si = 0;
      list_for_each_entry(struct hk_cs, cs, &pkt->control_streams, node)
         p_streams[si++] = cs;
      assert(p_streams[0]->type == HK_CS_CDM);
      assert(p_streams[1]->type == HK_CS_CDM);
      assert(p_streams[2]->type == HK_CS_VDM);

      /* pre2 must wait on pre0, and pkt must carry CDM tail cuts + bloom. */
      assert(p_streams[1]->sync.dep[HK_SYNC_CDM].cut == p_streams[0]);
      assert(pkt->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM].cut ==
             p_streams[0]);
      assert(pkt->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM].cut ==
             p_streams[0]);
      assert(pkt->sync.cdm_img_bloom == img_bloom);

      /* Resolve pkt and a follow-up vertex-image render on a queue with
       * exact_prior: tail_cdm_img_bloom must stay intact and CB3's tiling
       * wait must point at pre0. */
      struct hk_queue q_sync = {0};
      q_sync.sync.exact_prior = true;
      struct hk_cmd_buffer *sub1[1] = {pkt};
      assert(hk_sync_resolve_submit(&q_sync, sub1, 1, false, false, 0, NULL));
      assert(p_streams[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);
      assert(q_sync.sync.tail[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);
      assert(q_sync.sync.tail_cdm_img_bloom == img_bloom);

      struct hk_cmd_buffer *cb3 = new_cb(dev);
      struct hk_cs *vdm3 = add_vdm(cb3, dev->dev.chip, 4, NULL, false);
      vdm3->sync.vtx_images = true;
      vdm3->sync.vtx_img_bloom = img_bloom;
      struct hk_cmd_buffer *sub2[1] = {cb3};
      assert(hk_sync_resolve_submit(&q_sync, sub2, 1, false, false, 0, NULL));
      assert(vdm3->sync.resolved.prior_ta[HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);

      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   dev->dev.params.features = saved_features;
   dev->ts_alias_pack_enabled = saved_alias_pack;
}

static struct {
   uint32_t next_handle;
   uint64_t next_va;
   bool fail_alloc;
   enum agx_bo_flags last_flags;
} tbl_mock;

static struct agx_bo *
tbl_mock_bo_alloc(struct agx_device *adev, size_t size, size_t align,
                  enum agx_bo_flags flags, struct agx_va *va)
{
   (void)align;
   tbl_mock.last_flags = flags;
   if (tbl_mock.fail_alloc)
      return NULL;

   uint32_t handle = ++tbl_mock.next_handle;
   simple_mtx_lock(&adev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(adev, handle);
   memset(bo, 0, sizeof(*bo));
   bo->dev = adev;
   bo->handle = handle;
   bo->size = size;
   bo->align = AIL_PAGESIZE;
   bo->flags = flags | AGX_BO_NO_CACHE;
   const enum agx_va_flags va_flags = (flags & AGX_BO_LOW_VA) ? AGX_VA_USC : 0;
   bo->va = va ? va : agx_va_alloc(adev, size, AIL_PAGESIZE, va_flags, 0);
   assert(bo->va != NULL);
   simple_mtx_unlock(&adev->bo_map_lock);
   return bo;
}

static void
tbl_mock_bo_mmap(struct agx_device *adev, struct agx_bo *bo, void *fixed_addr,
                 size_t length)
{
   (void)adev;
   (void)fixed_addr;
   bo->_map_size = length ? length : bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
tbl_mock_bo_munmap(struct agx_device *adev, struct agx_bo *bo)
{
   (void)adev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
tbl_mock_bo_free(struct agx_device *adev, uint32_t handle)
{
   (void)adev;
   (void)handle;
}

static void
init_mock_bo_dev(struct hk_device *dev, enum agx_chip chip)
{
   init_dev(dev, chip);
   memset(&tbl_mock, 0, sizeof(tbl_mock));
   tbl_mock.next_va = UINT64_C(0x1004000000);
   util_sparse_array_init(&dev->dev.bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x2000000000), UINT64_C(0x100000000));
   util_vma_heap_init(&dev->dev.usc_heap, UINT64_C(0x1004000000), UINT64_C(0x10000000));
   list_inithead(&dev->dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++i)
      list_inithead(&dev->dev.bo_cache.buckets[i]);
   dev->dev.ops.bo_alloc = tbl_mock_bo_alloc;
   dev->dev.ops.bo_mmap = tbl_mock_bo_mmap;
   dev->dev.ops.bo_munmap = tbl_mock_bo_munmap;
   dev->dev.ops.bo_mmap_independent = true;
   dev->dev.ops.bo_free = tbl_mock_bo_free;
}

static void
fini_mock_bo_dev(struct hk_device *dev)
{
   util_vma_heap_finish(&dev->dev.main_heap);
   util_vma_heap_finish(&dev->dev.usc_heap);
   util_sparse_array_finish(&dev->dev.bo_map);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
}

static void
fill_table_entries(struct hk_cs *cs, unsigned n_sc, uint8_t sc_tag,
                   unsigned n_db, uint8_t db_tag)
{
   util_dynarray_init(&cs->scissor, test_ctx);
   util_dynarray_init(&cs->depth_bias, test_ctx);
   util_dynarray_init(&cs->dbias_scissor_sites, test_ctx);
   if (n_sc) {
      uint8_t *p = util_dynarray_grow_bytes(&cs->scissor, n_sc,
                                            AGX_SCISSOR_LENGTH);
      for (unsigned i = 0; i < n_sc; ++i)
         memset(p + i * AGX_SCISSOR_LENGTH, (uint8_t)(sc_tag + i),
                AGX_SCISSOR_LENGTH);
   }
   if (n_db) {
      uint8_t *p = util_dynarray_grow_bytes(&cs->depth_bias, n_db,
                                            AGX_DEPTH_BIAS_LENGTH);
      for (unsigned i = 0; i < n_db; ++i)
         memset(p + i * AGX_DEPTH_BIAS_LENGTH, (uint8_t)(db_tag + i),
                AGX_DEPTH_BIAS_LENGTH);
   }
   cs->uploaded_scissor = UINT64_C(0x1002000000) + sc_tag * 0x100u;
   cs->uploaded_zbias = UINT64_C(0x1002100000) + db_tag * 0x100u;
}

static uint32_t
pack_dbs(uint16_t sc, uint16_t db)
{
   return (uint32_t)sc | ((uint32_t)db << 16);
}

static void
test_scissor_dbias_table_merge(enum agx_chip chip)
{
   struct hk_device dev;
   init_mock_bo_dev(&dev, chip);

   const bool inline_tables = hk_render_pack_inline_scissor_dbias(chip);
   struct hk_queue q = {0};

   /* 1. Differing scissor & depth-bias tables merge into one packet. */
   struct hk_cmd_buffer *cb0 = make_single_split(&dev, 4, NULL);
   struct hk_cmd_buffer *cb1 = make_single_split(&dev, 6, NULL);
   struct hk_cs *cs0 = list_first_entry(&cb0->control_streams, struct hk_cs, node);
   struct hk_cs *cs1 = list_first_entry(&cb1->control_streams, struct hk_cs, node);
   fill_table_entries(cs0, 2, 0x10, 1, 0x20);
   fill_table_entries(cs1, 1, 0x30, 2, 0x40);

   uint32_t w0 = pack_dbs(1, 0);
   uint32_t w1_a = pack_dbs(0, 0);
   uint32_t w1_b = pack_dbs(0, 1);
   hk_cs_record_dbias_scissor_site(cs0, &w0, 1, 0);
   hk_cs_record_dbias_scissor_site(cs1, &w1_a, 0, 0);
   hk_cs_record_dbias_scissor_site(cs1, &w1_b, 0, 1);

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   assert(hk_render_pack_runs(&dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 1);
   struct hk_cmd_buffer *pkt =
      container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
   struct hk_cs *pcs =
      list_first_entry(&pkt->control_streams, struct hk_cs, node);

   if (inline_tables) {
      assert(q.rpack.table_bo == NULL);
      assert(w0 == pack_dbs(1, 0));
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      assert(!cb1->render_pack.has_rebased_tables);
   } else {
      assert(q.rpack.table_bo != NULL);
      assert(((tbl_mock.last_flags & AGX_BO_LOW_VA) != 0) ==
             agx_chip_native_agx3(chip));
      const uint8_t *map = agx_bo_map(q.rpack.table_bo);
      assert(map != NULL);
      assert(pcs->uploaded_scissor == q.rpack.table_bo->va->addr);
      assert(pcs->uploaded_zbias == q.rpack.table_bo->va->addr + 64u);
      /* Scissor table: [0x10, 0x11, 0x30] */
      assert(map[0] == 0x10 && map[16] == 0x11 && map[32] == 0x30);
      /* Depth-bias table at +64: [0x20, 0x40, 0x41] */
      assert(map[64] == 0x20 && map[64 + 12] == 0x40 && map[64 + 24] == 0x41);
      /* CB0 stays at offset (0, 0); CB1 rebased by (+2, +1). */
      assert(w0 == pack_dbs(1, 0));
      assert(w1_a == pack_dbs(2, 1));
      assert(w1_b == pack_dbs(2, 2));
      assert(!cb0->render_pack.has_rebased_tables);
      assert(cb1->render_pack.has_rebased_tables);

      /* 2. Re-submitting CB1 behind a larger CB0' rebases from original
       *    indices (+3, +2), never double-adding. */
      struct hk_cmd_buffer *cb0b = make_single_split(&dev, 3, NULL);
      struct hk_cs *cs0b =
         list_first_entry(&cb0b->control_streams, struct hk_cs, node);
      fill_table_entries(cs0b, 3, 0x50, 2, 0x60);
      struct vk_command_buffer *cbs2[] = {&cb0b->vk, &cb1->vk};
      struct vk_queue_submit submit2 = {
         .command_buffers = cbs2,
         .command_buffer_count = 2,
      };
      assert(hk_render_pack_runs(&dev, &q, &submit2, &eff));
      assert(w1_a == pack_dbs(3, 2));
      assert(w1_b == pack_dbs(3, 3));
      assert(cb1->render_pack.has_rebased_tables);

      /* 3. Re-submitting CB1 alone restores original (0, 0) / (0, 1) words. */
      struct vk_command_buffer *single[] = {&cb1->vk};
      struct vk_queue_submit submit_single = {
         .command_buffers = single,
         .command_buffer_count = 1,
      };
      assert(!hk_render_pack_runs(&dev, &q, &submit_single, &eff));
      assert(w1_a == pack_dbs(0, 0));
      assert(w1_b == pack_dbs(0, 1));
      assert(!cb1->render_pack.has_rebased_tables);
      assert(cs1->rpack_scissor_off == 0 && cs1->rpack_dbias_off == 0);

      /* 4. Simultaneous-use CB1 refuses table merge without mutating words. */
      cb1->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      assert(q.rpack.table_bo == NULL);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      cb1->usage_flags &= ~VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

      /* 5. Site-array OOM latch refuses table merge safely. */
      cs1->dbias_scissor_sites_oom = true;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      assert(q.rpack.table_bo == NULL);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      cs1->dbias_scissor_sites_oom = false;

      /* 6. BO-alloc OOM falls back cleanly without mutating tails or words. */
      tbl_mock.fail_alloc = true;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      tbl_mock.fail_alloc = false;
      assert(q.rpack.table_bo == NULL);
      assert(cb0->render_pack.linked == 0);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
   }

   cleanup_queue_rpack_dev(&dev, &q);
   fini_mock_bo_dev(&dev);
}

int
main(void)
{
   test_ctx = ralloc_context(NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(fake_views); ++i)
      fake_views[i] = talloc(64);

   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct hk_device dev;
      init_dev(&dev, chips[i]);
      test_prefix_slice_oom(&dev);
      test_middle_slice_oom(&dev);
      test_inter_run_suffix_slice_oom(&dev);
      test_trailing_suffix_slice_oom(&dev);
      test_overflow_stamp_carrier(&dev);
      test_first_member_stamp_has_slot(&dev);
      test_last_member_stamp_has_slot(&dev);
      test_lead_ts_detach_submit_and_render_pack(&dev);
      test_timestamp_only_cb_intervening_pack(&dev);
      test_scissor_dbias_table_merge(chips[i]);
   }
   test_scissor_dbias_table_merge(AGX_CHIP_G13G);

   ralloc_free(test_ctx);
   puts("PASS hk_render_pack_slice_oom");
   return 0;
}
