/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host tests for launch-backed G16G queue->ts_carrier_bo and the barrier-only
 * path on G17P / M5, verifying:
 *  - chip capability matrix (hk_ts_carrier_uses_launch, hk_ts_carrier_supported,
 *    hk_ts_carrier_stream_len, hk_queue_ts_alias_pack_supported,
 *    hk_render_pack_overflow_stamps_ok);
 *  - G16G hk_queue_ensure_ts_carrier() builds a self-contained 48B launch-backed
 *    CDM stream (1-thread LIBAGX_WRITE_U32 + strong barrier + terminate +
 *    zeroed HK_CS_SPACE_PADDING + 64B-aligned Ioto program in USC window +
 *    uniform args + cache-line-isolated scratch slot) that decodes
 *    strictly with agx3_cdm_decode_one();
 *  - G16G error paths (missing precomp, BO OOM, out-of-window VA) leak zero BOs;
 *  - G17P and M5 (G17S) keep the exact 8B barrier-only BO path unchanged;
 *  - G16G hk_lead_ts_detach_submit() activates with queue->ts_carrier_bo == NULL,
 *    builds the 48B launch-backed carrier, overlaps independent TA, and preserves
 *    dependent 3D->TA barriers without weakening them.
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx3_cdm_decode_core.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_cdm_direct_launch_semantic_core.h"
#include "aurora/lib/agx_bg_eot.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_queue.h"
#include "aurora/vulkan/hk_queue_flush.h"
#include "aurora/vulkan/hk_sync.h"
#include "libagx_shaders.h"
#include "util/list.h"
#include "util/u_dynarray.h"

static void
check_cond(bool cond, const char *expr, int line)
{
   if (!cond) {
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
      exit(EXIT_FAILURE);
   }
}

#define CHECK(cond) check_cond((cond), #cond, __LINE__)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *storage;
};

static unsigned bo_create_calls;
static unsigned bo_live_count;
static enum agx_bo_flags last_create_flags;
static unsigned last_create_align;
static size_t last_create_size;
static bool force_bo_oom;
static uint64_t force_bo_va;
static uint64_t next_low_va = UINT64_C(0x10000100000);
static uint64_t next_main_va = UINT64_C(0x20000100000);

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)dev;
   (void)label;
   bo_create_calls++;
   last_create_flags = flags;
   last_create_align = align;
   last_create_size = size;
   if (force_bo_oom)
      return NULL;

   struct fake_bo *fb = calloc(1, sizeof(*fb));
   CHECK(fb != NULL);
   fb->storage = malloc(size);
   CHECK(fb->storage != NULL);
   /* Poison storage like a dirty recycled BO to verify padding clearing. */
   memset(fb->storage, 0xa5, size);

   uint64_t addr;
   if (force_bo_va) {
      addr = force_bo_va;
   } else if (flags & AGX_BO_LOW_VA) {
      addr = next_low_va;
      next_low_va += ALIGN_POT(size, AIL_PAGESIZE);
   } else {
      addr = next_main_va;
      next_main_va += ALIGN_POT(size, AIL_PAGESIZE);
   }

   fb->va.addr = addr;
   fb->va.size_B = size;
   fb->bo.size = size;
   fb->bo.align = align;
   fb->bo.flags = flags;
   fb->bo.va = &fb->va;
   fb->bo._map = fb->storage;
   fb->bo._map_size = size;
   bo_live_count++;
   return &fb->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   struct fake_bo *fb = container_of(bo, struct fake_bo, bo);
   CHECK(bo_live_count > 0);
   bo_live_count--;
   free(fb->storage);
   free(fb);
}

static void
init_test_dev(struct hk_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = chip;
   dev->bg_eot.dev = &dev->dev;
   simple_mtx_init(&dev->bg_eot.lock, mtx_plain);
   dev->dev.shader_base = UINT64_C(0x10000000000);
   dev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   dev->lead_ts_detach_enabled = true;
   dev->host_qcopy_enabled = hk_queue_host_qcopy_supported(&dev->dev);
   dev->ts_alias_pack_enabled =
      hk_queue_ts_alias_pack_supported(&dev->dev, dev->host_qcopy_enabled);
}

static void
install_fake_write_u32(struct hk_device *dev, struct agx_precompiled_shader *prog,
                       struct agx_bo *shader_bo)
{
   memset(shader_bo, 0, sizeof(*shader_bo));
   memset(prog, 0, sizeof(*prog));
   prog->bo = shader_bo;
   prog->ptr = dev->dev.shader_base + UINT64_C(0x40000);
   prog->entry_offset = 0x340;
   prog->info.main_size = 64;
   prog->info.binary_size = 64;
   prog->info.nr_gprs = 8;
   prog->info.agx3_staging_known = true;
   prog->info.agx3_staging_halfs = 8;
   prog->b.workgroup = agx_workgroup(1, 1, 1);
   dev->bg_eot.precomp[LIBAGX_WRITE_U32] = prog;
}

static void
test_chip_capability_matrix(void)
{
   static const enum agx_chip all_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D, AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(all_chips); ++i) {
      const enum agx_chip chip = all_chips[i];
      const bool barrier_only =
         agx_chip_has_record(chip, AGX_RECORD_CDM_BARRIER_ONLY_COMMAND);
      const bool expect_launch =
         !barrier_only && agx_chip_native_agx3(chip);
      const bool expect_supported = barrier_only || expect_launch;

      CHECK(hk_ts_carrier_uses_launch(chip) == expect_launch);
      CHECK(hk_ts_carrier_supported(chip) == expect_supported);
      CHECK(hk_ts_carrier_stream_len(chip) ==
            (expect_launch ? 48u : 8u));

      struct hk_device dev;
      init_test_dev(&dev, chip);

      CHECK(hk_render_pack_overflow_stamps_ok(&dev) == expect_supported);

      /* Without COMPUTE_NO_QUERY_ACCESS, both overflow stamps and ts_alias_pack
       * stay disabled on every chip (including G16G). */
      dev.dev.params.features = 0;
      CHECK(!hk_render_pack_overflow_stamps_ok(&dev));
      CHECK(!hk_queue_ts_alias_pack_supported(&dev.dev, true));

      /* With COMPUTE_NO_QUERY_ACCESS: virtio still disables overflow stamps;
       * !host_qcopy disables ts_alias_pack. */
      dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      dev.dev.is_virtio = true;
      CHECK(!hk_render_pack_overflow_stamps_ok(&dev));
      dev.dev.is_virtio = false;

      CHECK(hk_queue_ts_alias_pack_supported(&dev.dev, true) ==
            expect_supported);
      CHECK(!hk_queue_ts_alias_pack_supported(&dev.dev, false));
   }

   /* Verify realistic G16G device init enables ts_alias_pack_enabled. */
   struct hk_device g16;
   init_test_dev(&g16, AGX_CHIP_G16G);
   CHECK(g16.host_qcopy_enabled);
   CHECK(g16.ts_alias_pack_enabled);
   CHECK(hk_render_pack_overflow_stamps_ok(&g16));

   /* G15S also uses the launch-backed carrier and enables ts_alias_pack. */
   struct hk_device g15;
   init_test_dev(&g15, AGX_CHIP_G15S);
   CHECK(g15.host_qcopy_enabled);
   CHECK(g15.ts_alias_pack_enabled);
   CHECK(hk_render_pack_overflow_stamps_ok(&g15));

   struct agx_precompiled_shader g15_prog;
   struct agx_bo g15_shader_bo;
   install_fake_write_u32(&g15, &g15_prog, &g15_shader_bo);
   struct hk_queue g15_q = {0};
   bo_create_calls = 0;
   bo_live_count = 0;
   force_bo_oom = false;
   force_bo_va = 0;
   CHECK(hk_queue_ensure_ts_carrier(&g15, &g15_q) == VK_SUCCESS);
   CHECK(g15_q.ts_carrier_bo != NULL);
   CHECK(hk_ts_carrier_stream_len(AGX_CHIP_G15S) == 48u);
   agx_bo_unreference(&g15.dev, g15_q.ts_carrier_bo);
   CHECK(bo_live_count == 0);

   /* G18G has AGX_RECORD_CDM_BARRIER_ONLY_COMMAND (8B barrier-only carrier). */
   struct hk_device g18;
   init_test_dev(&g18, AGX_CHIP_G18G);
   CHECK(g18.ts_alias_pack_enabled);
   CHECK(hk_render_pack_overflow_stamps_ok(&g18));
}

static void
test_g16g_ensure_ts_carrier_launch(void)
{
   struct hk_device dev;
   init_test_dev(&dev, AGX_CHIP_G16G);

   struct agx_precompiled_shader prog;
   struct agx_bo shader_bo;
   install_fake_write_u32(&dev, &prog, &shader_bo);

   struct hk_queue q = {0};
   bo_create_calls = 0;
   bo_live_count = 0;
   force_bo_oom = false;
   force_bo_va = 0;

   CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_SUCCESS);
   CHECK(q.ts_carrier_bo != NULL);
   CHECK(bo_create_calls == 1);
   CHECK(bo_live_count == 1);
   CHECK(last_create_size == AIL_PAGESIZE);
   CHECK(last_create_align == AGX_IOTO_PROGRAM_ALIGNMENT);
   CHECK(last_create_flags == (AGX_BO_EXEC | AGX_BO_LOW_VA));

   const uint8_t *map = agx_bo_map(q.ts_carrier_bo);
   const uint64_t bo_va = q.ts_carrier_bo->va->addr;
   CHECK(map != NULL);
   CHECK(agx_va_in_usc_window(&dev.dev, bo_va + HK_TS_CARRIER_LAUNCH_IOTO_OFF));

   /* 1. Stream is NOT barrier-only: strict AGX3 CDM decoder decodes
    *    [40B 1-thread direct launch, 4B strong barrier, 4B terminate]. */
   const size_t stream_len = hk_ts_carrier_stream_len(AGX_CHIP_G16G);
   CHECK(stream_len == 48u);

   struct agx3_cdm_decoded_record rec = {0};
   size_t off = 0;
   CHECK(agx3_cdm_decode_one(AGX_CHIP_G16G, map + off, stream_len - off, &rec));
   CHECK(rec.kind == AGX3_CDM_RECORD_LAUNCH &&
         rec.length == AGX3_CDM_DIRECT_LAUNCH_SIZE);
   CHECK(rec.data.launch.pipeline == bo_va + HK_TS_CARRIER_LAUNCH_IOTO_OFF);
   CHECK(rec.data.launch.global_size[0] == 1 &&
         rec.data.launch.global_size[1] == 1 &&
         rec.data.launch.global_size[2] == 1);
   CHECK(rec.data.launch.local_size[0] == 1 &&
         rec.data.launch.local_size[1] == 1 &&
         rec.data.launch.local_size[2] == 1);
   off += rec.length;

   const uint64_t expected_ioto_va = bo_va + HK_TS_CARRIER_LAUNCH_IOTO_OFF;
   CHECK((rec.data.launch.pipeline & (AGX_IOTO_PROGRAM_ALIGNMENT - 1)) == 0);
   CHECK(rec.data.launch.word0_payload == 0);
   CHECK(rec.data.launch.opaque_word3 ==
         (UINT32_C(0x40000000) | (uint32_t)((expected_ioto_va >> 40) & 0xff)));

   /* 2. Followed by strong CDM barrier (0x60001560) + terminate. */
   CHECK(agx3_cdm_decode_one(AGX_CHIP_G16G, map + off, stream_len - off, &rec));
   CHECK(rec.kind == AGX3_CDM_RECORD_BARRIER &&
         rec.length == AGX3_CDM_BARRIER_SIZE && rec.data.barrier.flags == 0x5);
   struct agx3_cdm_barrier_info barrier = {0};
   CHECK(agx3_cdm_barrier_unpack(AGX_CHIP_G16G, map + off,
                                 AGX3_CDM_BARRIER_SIZE, &barrier));
   CHECK(barrier.flags == 0x5 && !barrier.wide_visibility &&
         !barrier.flush_memory);
   CHECK(agx3_cmdstream_load_le32(map + off) == UINT32_C(0x60001560));
   off += rec.length;

   CHECK(agx3_cdm_decode_one(AGX_CHIP_G16G, map + off, stream_len - off, &rec));
   CHECK(rec.kind == AGX3_CDM_RECORD_STREAM_TERMINATE &&
         rec.length == AGX3_CDM_STREAM_TERMINATE_SIZE);
   CHECK(agx3_cdm_stream_terminate_validate(AGX_CHIP_G16G, map + off,
                                            AGX3_CDM_STREAM_TERMINATE_SIZE));
   off += rec.length;
   CHECK(off == stream_len);

   /* 3. Zeroed HK_CS_SPACE_PADDING immediately after the 48B stream. */
   for (size_t i = stream_len; i < stream_len + HK_CS_SPACE_PADDING; ++i)
      CHECK(map[i] == 0);

   /* 5. Uniform args point to the isolated scratch slot, and scratch is 0. */
   struct libagx_write_u32_args args;
   memcpy(&args, map + HK_TS_CARRIER_LAUNCH_ARGS_OFF, sizeof(args));
   CHECK(args.address == bo_va + HK_TS_CARRIER_LAUNCH_SCRATCH_OFF);
   CHECK(args.value == 0u);
   for (size_t i = 0; i < 16; ++i)
      CHECK(map[HK_TS_CARRIER_LAUNCH_SCRATCH_OFF + i] == 0);

   /* 6. Idempotent on second call (no extra BO allocation). */
   struct agx_bo *first_bo = q.ts_carrier_bo;
   CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_SUCCESS);
   CHECK(q.ts_carrier_bo == first_bo);
   CHECK(bo_create_calls == 1 && bo_live_count == 1);

   agx_bo_unreference(&dev.dev, q.ts_carrier_bo);
   q.ts_carrier_bo = NULL;
   CHECK(bo_live_count == 0);
}

static void
test_g16g_ensure_ts_carrier_errors_no_leak(void)
{
   struct hk_device dev;
   init_test_dev(&dev, AGX_CHIP_G16G);

   /* 1. Missing LIBAGX_WRITE_U32 fails cleanly without allocating a BO. */
   struct hk_queue q = {0};
   bo_create_calls = 0;
   bo_live_count = 0;
   CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(q.ts_carrier_bo == NULL && bo_create_calls == 0 && bo_live_count == 0);

   struct agx_precompiled_shader prog;
   struct agx_bo shader_bo;
   install_fake_write_u32(&dev, &prog, &shader_bo);

   /* 2. BO OOM fails cleanly with zero leaks. */
   force_bo_oom = true;
   CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(q.ts_carrier_bo == NULL && bo_live_count == 0);
   force_bo_oom = false;

   /* 3. VA outside USC window fails cleanly and unreferences the BO. */
   force_bo_va = dev.dev.shader_base + AGX_USC_WINDOW_SIZE;
   CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(q.ts_carrier_bo == NULL && bo_live_count == 0);
   force_bo_va = 0;
}

static void
test_barrier_only_chips_unchanged(void)
{
   static const enum agx_chip barrier_chips[] = {
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(barrier_chips); ++c) {
      struct hk_device dev;
      init_test_dev(&dev, barrier_chips[c]);
      /* Deliberately leave bg_eot empty: barrier-only chips never touch it. */

      struct hk_queue q = {0};
      bo_create_calls = 0;
      bo_live_count = 0;
      CHECK(hk_queue_ensure_ts_carrier(&dev, &q) == VK_SUCCESS);
      CHECK(q.ts_carrier_bo != NULL);
      CHECK(bo_create_calls == 1 && bo_live_count == 1);
      CHECK(last_create_size == AIL_PAGESIZE);
      CHECK(last_create_align == 0);
      CHECK(last_create_flags == 0);

      const uint8_t *map = agx_bo_map(q.ts_carrier_bo);
      CHECK(map != NULL);
      struct agx3_cdm_barrier_info barrier = {0};
      CHECK(agx3_cdm_barrier_unpack(barrier_chips[c], map,
                                    AGX3_CDM_BARRIER_SIZE, &barrier));
      CHECK(barrier.flags == 0x5 && !barrier.wide_visibility &&
            !barrier.flush_memory);
      CHECK(agx3_cmdstream_load_le32(map) == UINT32_C(0x60001560));
      CHECK(agx3_cdm_stream_terminate_validate(
         barrier_chips[c], map + AGX3_CDM_BARRIER_SIZE,
         AGX3_CDM_STREAM_TERMINATE_SIZE));

      const size_t stream_len = hk_ts_carrier_stream_len(barrier_chips[c]);
      CHECK(stream_len == 8u);
      for (size_t i = stream_len; i < stream_len + HK_CS_SPACE_PADDING; ++i)
         CHECK(map[i] == 0);

      agx_bo_unreference(&dev.dev, q.ts_carrier_bo);
      q.ts_carrier_bo = NULL;
      CHECK(bo_live_count == 0);
   }
}

static void
init_render_cb(struct hk_device *dev, struct hk_cmd_buffer *cb,
               struct hk_cs *cs, uint32_t draws, bool deferred_lead,
               uint16_t saved_ta_vdm_prior)
{
   memset(cb, 0, sizeof(*cb));
   memset(cs, 0, sizeof(*cs));
   cb->vk.base.device = &dev->vk;
   cb->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cb->control_streams);
   util_dynarray_init(&cb->sync_pass_records, NULL);

   cs->type = HK_CS_VDM;
   cs->cmd = cb;
   cs->stats.cmds = draws;
   cs->sync.seq = 2;
   cs->sync.kind = HK_SYNC_GFX_FRAG;
   if (deferred_lead) {
      cs->timestamp.vtx_end = (struct agx_timestamp_req){
         .handle = 7,
         .offset_B = 8,
      };
      cs->sync.lead_ts_defer = true;
      cs->sync.lead_ts_prior[HK_SYNC_VDM] = HK_SYNC_GFX_FRAG;
      cs->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = saved_ta_vdm_prior;
      cs->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX_FRAG;
      cs->sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX_FRAG;
   }
   list_addtail(&cs->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM] = cs;
   cb->sync.last_any[HK_SYNC_VDM] = cs;
}

static void
check_launch_lead_ts_detach_for_chip(enum agx_chip chip)
{
   struct hk_device dev;
   init_test_dev(&dev, chip);

   struct agx_precompiled_shader prog;
   struct agx_bo shader_bo;
   install_fake_write_u32(&dev, &prog, &shader_bo);

   /* 1. Dependent render B (saved_dep_ta_prior[VDM] == HK_SYNC_GFX_FRAG):
    *    detaching lead_ts onto a launch-backed carrier MUST NOT weaken
    *    render B's TA wait on render A's 3D (render barrier hazard). */
   {
      struct hk_cmd_buffer cb_a, cb_b;
      struct hk_cs cs_a, cs_b;
      init_render_cb(&dev, &cb_a, &cs_a, 8, false, 0);
      init_render_cb(&dev, &cb_b, &cs_b, HK_SYNC_LEAD_TS_DETACH_DRAWS, true,
                     HK_SYNC_GFX_FRAG);

      struct vk_command_buffer *arr[2] = {&cb_a.vk, &cb_b.vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      bo_live_count = 0;

      CHECK(hk_lead_ts_detach_submit(&dev, &q, &submit, &eff));
      CHECK(q.ts_carrier_bo != NULL && bo_live_count == 1);
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *wb =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(list_length(&wb->control_streams) == 2);
      struct hk_cs *carrier =
         list_first_entry(&wb->control_streams, struct hk_cs, node);
      CHECK(carrier->type == HK_CS_CDM);
      CHECK(carrier->addr == q.ts_carrier_bo->va->addr);
      CHECK((size_t)((uint8_t *)carrier->current - (uint8_t *)carrier->start) ==
            48u);

      struct hk_cmd_buffer *rlist[2] = {&cb_a, wb};
      struct hk_sync_resolved resolved[3] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved,
                                      NULL));
      /* Carrier waits on render A (VDM #1). */
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == 1);
      /* Dependent render B's TA STILL waits on render A's 3D (VDM #1)! */
      CHECK(resolved[2].barrier_ta[HK_SYNC_VDM] == 1);
      /* Render B's FRAG waits on render A (VDM #1) and carrier (CDM #1). */
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].barrier[HK_SYNC_CDM] == 1);

      hk_queue_lead_ts_detach_free(&q);
      agx_bo_unreference(&dev.dev, q.ts_carrier_bo);
      CHECK(bo_live_count == 0);
      util_dynarray_fini(&cb_a.sync_pass_records);
      util_dynarray_fini(&cb_b.sync_pass_records);
   }

   /* 2. Independent render B (saved_dep_ta_prior[VDM] == 0): TA(B) overlaps
    *    3D(A), while FRAG(B) stays strictly ordered after the 48B carrier. */
   {
      struct hk_cmd_buffer cb_a, cb_b;
      struct hk_cs cs_a, cs_b;
      init_render_cb(&dev, &cb_a, &cs_a, 8, false, 0);
      init_render_cb(&dev, &cb_b, &cs_b, HK_SYNC_LEAD_TS_DETACH_DRAWS, true, 0);

      struct vk_command_buffer *arr[2] = {&cb_a.vk, &cb_b.vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      bo_live_count = 0;

      CHECK(hk_lead_ts_detach_submit(&dev, &q, &submit, &eff));
      CHECK(q.ts_carrier_bo != NULL && bo_live_count == 1);
      struct hk_cmd_buffer *wb =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);

      struct hk_cmd_buffer *rlist[2] = {&cb_a, wb};
      struct hk_sync_resolved resolved[3] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved,
                                      NULL));
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].ta_split);
      CHECK(resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].barrier[HK_SYNC_CDM] == 1);

      hk_queue_lead_ts_detach_free(&q);
      agx_bo_unreference(&dev.dev, q.ts_carrier_bo);
      CHECK(bo_live_count == 0);
      util_dynarray_fini(&cb_a.sync_pass_records);
      util_dynarray_fini(&cb_b.sync_pass_records);
   }
}

static void
test_g16g_lead_ts_detach_preserves_ta_3d_barriers(void)
{
   /* Both G16G (M4) and G15S (M3 Pro) use the 48B launch-backed carrier. */
   check_launch_lead_ts_detach_for_chip(AGX_CHIP_G16G);
   check_launch_lead_ts_detach_for_chip(AGX_CHIP_G15S);

   /* 3. Negative checks on chips without ts_carrier support (AGX2 G13G/G14G):
    *    lead_ts_detach stays disabled even with exact_prior and
    *    COMPUTE_NO_QUERY_ACCESS set. */
   static const enum agx_chip unsupported_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(unsupported_chips); ++i) {
      struct hk_device udev;
      init_test_dev(&udev, unsupported_chips[i]);
      struct agx_precompiled_shader prog;
      struct agx_bo shader_bo;
      install_fake_write_u32(&udev, &prog, &shader_bo);
      struct hk_cmd_buffer cb_a, cb_b;
      struct hk_cs cs_a, cs_b;
      init_render_cb(&udev, &cb_a, &cs_a, 8, false, 0);
      init_render_cb(&udev, &cb_b, &cs_b, HK_SYNC_LEAD_TS_DETACH_DRAWS, true, 0);
      struct vk_command_buffer *arr[2] = {&cb_a.vk, &cb_b.vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      CHECK(!hk_lead_ts_detach_submit(&udev, &q, &submit, &eff));
      CHECK(q.ts_carrier_bo == NULL);
      util_dynarray_fini(&cb_a.sync_pass_records);
      util_dynarray_fini(&cb_b.sync_pass_records);
   }
}

int
main(void)
{
   test_chip_capability_matrix();
   test_g16g_ensure_ts_carrier_launch();
   test_g16g_ensure_ts_carrier_errors_no_leak();
   test_barrier_only_chips_unchanged();
   test_g16g_lead_ts_detach_preserves_ta_3d_barriers();
   puts("PASS hk_g16g_ts_carrier");
   return 0;
}
