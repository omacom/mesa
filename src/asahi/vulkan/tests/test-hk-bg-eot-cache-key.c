/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

int
main(void)
{
   static struct hk_device dev;
   static struct hk_cmd_buffer cmd;
   dev.dev.chip = AGX_CHIP_G16G;
   cmd.vk.base.device = &dev.vk;
   VkRenderingAttachmentInfo att[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      att[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   }
   VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                           .pColorAttachments = att};
   const unsigned empty_size = hk_g17p_bg_eot_cache_get(&cmd, &info, false)->key_size;
   info.colorAttachmentCount = 1;
   struct hk_g17p_bg_eot_cache_entry *one =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   const unsigned slot_size = one->key_size - empty_size;
   assert(slot_size > 0);
   att[1].clearValue.color.uint32[0] = 1;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == one);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, true) != one);

   info.colorAttachmentCount = HK_MAX_RTS;
   struct hk_g17p_bg_eot_cache_entry *all =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   assert(all->key_size == empty_size + HK_MAX_RTS * slot_size);
   att[HK_MAX_RTS - 1].clearValue.color.uint32[3]++;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != all);
   /* Slot 0 is unused. Changing only the resolve target or only the
    * resolve mode of the live attachment in slot 1 needs a different key.
    */
   struct hk_image_view color = {0}, resolve_a = {0}, resolve_b = {0};
   color.vk.base.type = resolve_a.vk.base.type = resolve_b.vk.base.type =
      VK_OBJECT_TYPE_IMAGE_VIEW;
   info.colorAttachmentCount = 2;
   att[1].imageView = hk_image_view_to_handle(&color);
   att[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   att[1].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   struct hk_g17p_bg_eot_cache_entry *resolve =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);

   att[1].resolveImageView = hk_image_view_to_handle(&resolve_b);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == resolve);
   att[1].resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);

   /* AGX2 (M1/M2) participates in the BG/EOT cache and keys on
    * agx2_resolve_mask so hardware vs fallback resolves stay distinct. */
   const enum agx_chip agx2_chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      dev.dev.chip = agx2_chips[i];
      cmd.state.gfx.render.agx2_resolve_mask = 0;
      struct hk_g17p_bg_eot_cache_entry *e0 =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(e0 != NULL);
      assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == e0);
      cmd.state.gfx.render.agx2_resolve_mask = BITFIELD_BIT(1);
      struct hk_g17p_bg_eot_cache_entry *e1 =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(e1 != NULL && e1 != e0);
      assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == e1);
   }

   /* G18G participates in both the per-command-buffer and device-lifetime
    * BG/EOT caches, following HAL300's single-RT non-resolving device-cache
    * admission gate. */
   {
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      cmd.state.gfx.render.agx2_resolve_mask = 0;
      cmd.state.gfx.render.cr.layers = 1;
      dev.dev.chip = AGX_CHIP_G18G;
      hk_g17p_bg_eot_dev_cache_init(&dev);
      assert(dev.g17p_bg_eot_dev_cache != NULL);

      /* Single-RT non-resolving pass gets a device-lifetime entry that a fresh
       * command buffer reuses. */
      struct hk_image img = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
         },
      };
      struct hk_image_view single_view = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &img.vk,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
         },
      };
      VkRenderingAttachmentInfo single_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&single_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo single_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachments = &single_att,
      };
      cmd.state.gfx.render.color_att[0].iview = &single_view;
      cmd.state.gfx.render.tilebuffer = agx_build_tilebuffer_layout_resident(
         (enum pipe_format[]){PIPE_FORMAT_R8G8B8A8_UNORM}, 1, 1, false,
         AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);

      struct hk_g17p_bg_eot_cache_entry *g0 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g0 != NULL && g0->dev_entry != NULL);
      struct hk_g17p_bg_eot_dev_entry *g0_dev = g0->dev_entry;
      assert(hk_g17p_bg_eot_cache_get(&cmd, &single_info, false) == g0);

      /* Resetting per-cmdbuf cache still hits the same device-lifetime entry. */
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g1 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g1 != NULL && g1->dev_entry == g0_dev);

      /* G18G does not use raw32 background loads, so the device-cache key must
       * hash the typed background descriptor rather than background_raw32_desc. */
      single_view.planes[0].background_raw32 = true;
      single_view.planes[0].background_raw32_desc.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_raw32 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_raw32 != NULL && g_raw32->dev_entry == g0_dev);

      single_view.planes[0].background.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_bg =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_bg != NULL && g_bg->dev_entry != NULL &&
             g_bg->dev_entry != g0_dev);

      /* Resolving pass stays per-cmdbuf only (no device-lifetime entry),
       * matching M5's HAL300 gate. */
      single_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      single_att.resolveImageView = hk_image_view_to_handle(&resolve_a);
      struct hk_g17p_bg_eot_cache_entry *g_res =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_res != NULL && g_res->dev_entry == NULL);

      /* Multi-RT pass stays per-cmdbuf only (no device-lifetime entry). */
      struct hk_g17p_bg_eot_cache_entry *g_mrt =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(g_mrt != NULL && g_mrt->dev_entry == NULL);

      hk_g17p_bg_eot_dev_cache_finish(&dev);
      assert(dev.g17p_bg_eot_dev_cache == NULL);
   }
   return 0;
}
