/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify VDM render command flag emission in asahi_fill_vdm_command():
 * - DRM_ASAHI_RENDER_SHADER_WRITES is gated by DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES
 *   (not agx_chip_g17_m5) and covers both m5_shader_writes_memory and HK_SYNC_GFX_MEM.
 * - DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS requires a complete, untruncated
 *   fragment attachment set (fragment_attachments.complete && count <= max_attachments).
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../hk_queue.c"

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   return -1;
}

static struct hk_device dev;
static struct hk_cmd_buffer dummy_cmd;
static struct agx_bo dummy_oq_bo;
static struct agx_va dummy_oq_va;

static void
init_dev(enum agx_chip chip, uint64_t features, uint32_t max_attachments)
{
   memset(&dev, 0, sizeof(dev));
   memset(&dummy_cmd, 0, sizeof(dummy_cmd));
   memset(&dummy_oq_bo, 0, sizeof(dummy_oq_bo));
   memset(&dummy_oq_va, 0, sizeof(dummy_oq_va));
   dummy_oq_va.addr = 0x100000ULL;
   dummy_oq_bo.va = &dummy_oq_va;

   dev.dev.chip = chip;
   dev.dev.params.features = features;
   dev.dev.params.max_attachments = max_attachments;
   dev.occlusion_queries.bo = &dummy_oq_bo;
   dummy_cmd.vk.base.device = &dev.vk;
   list_inithead(&dummy_cmd.vdm_allocations);
   list_inithead(&dummy_cmd.uploader.main.bos);
}

static void
init_whole_render_cs(struct hk_cs *cs, uint32_t att_count, bool complete)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = &dummy_cmd;
   cs->type = HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + 0x200000ULL;
   cs->area_x1 = 64;
   cs->area_y1 = 64;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 4;
   cs->tib.tile_size = 32 * 32;
   cs->cr.layers = 1;
   cs->cr.whole_attachments = true;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->m5_continued_pass = false;
   cs->sync.kind = HK_SYNC_GFX;
   cs->fragment_attachments.count = att_count;
   cs->fragment_attachments.complete = complete;
}

static void
test_chip_flags(enum agx_chip chip)
{
   const uint64_t both_feats = DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES |
                               DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS;
   struct hk_cs cs;
   struct drm_asahi_cmd_render cmd;

   /* 1. Shader writes feature present: m5_shader_writes_memory OR HK_SYNC_GFX_MEM
    *    must emit DRM_ASAHI_RENDER_SHADER_WRITES regardless of chip (HAL200 & HAL300). */
   init_dev(chip, both_feats, 16);

   init_whole_render_cs(&cs, 1, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES));
   assert(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);

   init_whole_render_cs(&cs, 1, true);
   cs.m5_shader_writes_memory = true;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES);

   init_whole_render_cs(&cs, 1, true);
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES);

   /* 2. Feature absent: never emit DRM_ASAHI_RENDER_SHADER_WRITES. */
   init_dev(chip, DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS, 16);
   init_whole_render_cs(&cs, 1, true);
   cs.m5_shader_writes_memory = true;
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES));

   /* 3. DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS requires fragment_attachments.complete
    *    and count <= max_attachments. */
   init_dev(chip, both_feats, 16);

   /* Incomplete attachment set must clear WHOLE_ATTACHMENTS. */
   init_whole_render_cs(&cs, 1, false);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Exact limit is accepted. */
   init_whole_render_cs(&cs, 16, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);

   /* Exceeding max_attachments (truncated on submit) must clear WHOLE_ATTACHMENTS. */
   init_whole_render_cs(&cs, 17, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* max_attachments == 0 with non-zero attachments must clear WHOLE_ATTACHMENTS. */
   init_dev(chip, both_feats, 0);
   init_whole_render_cs(&cs, 1, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));
}

int
main(void)
{
   test_chip_flags(AGX_CHIP_G17P); /* HAL200 (M4 Max) */
   test_chip_flags(AGX_CHIP_G17S); /* HAL300 (M5) */
   test_chip_flags(AGX_CHIP_G18G); /* HAL300 (G18G) */
   puts("hk_render_flags: ok");
   return 0;
}
