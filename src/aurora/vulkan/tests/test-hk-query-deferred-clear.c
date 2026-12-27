/* SPDX-License-Identifier: MIT */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"

#undef NDEBUG
#include <assert.h>

/* Record the clear's launch on a CPU-backed stream. The driver still drops
 * the retained render, recycles it, selects the fill program and ends the
 * compute stream before acquiring the query stream.
 */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, enum libagx_program idx,
                                void *data, size_t data_size);

static struct hk_cs *last_fill_cs;

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(idx == LIBAGX_FILL_UINT4);
   assert(!cmd->state.query_reset_recording);
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
   assert(cs);
   assert(!(cs->sync.kind & HK_SYNC_STAMP));
   cs->stats.cmds++;
   last_fill_cs = cs;
}

static struct hk_cs *
record_render(struct hk_cmd_buffer *cmd)
{
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *cs = hk_cs_create(cmd, false);
   assert(cs);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cs->cr.process_empty_tiles = true;
   cs->current = hk_cmd_buffer_emit_vdm_terminate(cmd, cs->current);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static void
test_query_after_clear(bool preceding_render, bool reset)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 3 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_cs *render = preceding_render ? record_render(&cmd) : NULL;
   struct hk_cs *retained = record_render(&cmd);

   /* Two single-sample color attachments share the clear-only render. Each
    * becomes a compute fill, so the final CDM and VDM indices differ even
    * when there is a preceding render.
    */
   struct hk_device_memory local_mem = {0};
   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *img = &images[i];
      img->vk.image_type = VK_IMAGE_TYPE_2D;
      img->vk.extent = (VkExtent3D){4, 4, 1};
      img->vk.array_layers = img->vk.mip_levels = 1;
      img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img->plane_count = 1;
      img->planes[0].mem = &local_mem;
      img->planes[0].addr = 0x10000000ULL + (uint64_t)i * 0x10000ULL;
      img->planes[0].layout = (struct ail_layout){
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .layer_stride_B = 64,
         .size_B = 64,
         .level_offsets_B = {0, 64},
      };
      cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
         (struct hk_deferred_clear){.image = img,
                                    .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
                                    .from_gfx = true,
                                    .vdm_cs = retained};
   }

   if (reset) {
      cmd.sync.kind_override = HK_SYNC_QRESET;
      cmd.state.query_reset_recording = true;
   }
   struct hk_cs *query =
      reset ? hk_query_reset_cs(&cmd) : hk_query_command_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   if (reset) {
      assert(cmd.state.query_reset_recording);
      assert(query->sync.kind == HK_SYNC_QRESET);
   }
   query->stats.cmds++;
   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   const unsigned expected_clear_cdms = 1u;
   assert(queue.sync.submitted[HK_SYNC_VDM] == (unsigned)preceding_render);
   assert(queue.sync.submitted[HK_SYNC_CDM] == expected_clear_cdms + 1);
   assert(query->sync.resolved.barrier[HK_SYNC_VDM] ==
          (render ? render->sync.resolved.index : DRM_ASAHI_BARRIER_NONE));
   assert(query->sync.dep[HK_SYNC_VDM].cut == render);
   assert(query->sync.resolved.barrier[HK_SYNC_CDM] == expected_clear_cdms);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_pending_timestamp_before_query_reset(bool stamp_copy)
{
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G17S;
   dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct hk_cmd_pool pool = {0};
   list_inithead(&pool.free_cs);
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 5 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct agx_timestamp_req req = {
      .addr = 0x1000,
      .handle = 1,
      .offset_B = 0,
   };
   if (stamp_copy) {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req);
      struct agx_timestamp_req req2 = {
         .addr = 0x1008,
         .handle = 1,
         .offset_B = 8,
      };
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req2);
      assert(cmd.sync.lead_ts.handle == req.handle);
      assert(cmd.sync.stamp_copy_count == 1);
   } else {
      hk_sync_write_timestamp(&cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, req);
   }

   struct hk_image img = {0};
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.extent = (VkExtent3D){4, 4, 1};
   img.vk.array_layers = img.vk.mip_levels = 1;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.plane_count = 1;
   img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64,
      .level_offsets_B = {0, 64},
   };
   cmd.state.deferred_clear[cmd.state.deferred_clear_count++] =
      (struct hk_deferred_clear){.image = &img,
                                 .aspects = VK_IMAGE_ASPECT_COLOR_BIT};

   last_fill_cs = NULL;
   cmd.sync.kind_override = HK_SYNC_QRESET;
   cmd.state.query_reset_recording = true;
   struct hk_cs *query = hk_query_reset_cs(&cmd);
   assert(query && !vk_command_buffer_has_error(&cmd.vk));
   assert(cmd.state.deferred_clear_count == 0);
   assert(cmd.state.query_reset_recording);
   assert(query->sync.kind == HK_SYNC_QRESET);
   assert(last_fill_cs && (last_fill_cs->sync.kind & HK_SYNC_XFER) &&
          !(last_fill_cs->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)));
   query->stats.cmds++;
   cmd.sync.kind_override = 0;
   cmd.state.query_reset_recording = false;

   hk_sync_barrier(&cmd, HK_SYNC_XFER, HK_SYNC_GFX);
   struct hk_cs *render = record_render(&cmd);

   struct hk_queue queue = {0};
   queue.sync.exact_prior = true;
   struct hk_cmd_buffer *cmds[] = {&cmd};
   assert(hk_sync_resolve_submit(&queue, cmds, 1, false, false, 0, NULL));

   assert(render->sync.resolved.barrier[HK_SYNC_CDM] ==
          last_fill_cs->sync.resolved.index);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   assert(list_is_empty(&pool.free_cs));
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_g18g_deferred_clear_and_empty_render(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G18G;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   uint8_t roots[2 * HK_G17P_VDM_ROOT_SIZE + 2 * HK_M5_CDM_ROOT_SIZE];
   cmd.uploader.main.map = roots;
   cmd.uploader.main.capacity = sizeof(roots);
   cmd.uploader.streams.map = roots;
   cmd.uploader.streams.capacity = sizeof(roots);

   struct hk_image color_img = {0};
   color_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   color_img.vk.image_type = VK_IMAGE_TYPE_2D;
   color_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_img.vk.extent = (VkExtent3D){64, 64, 1};
   color_img.vk.array_layers = color_img.vk.mip_levels = 1;
   color_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   color_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   color_img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   color_img.plane_count = 1;
   color_img.planes[0].layout = (struct ail_layout){
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .layer_stride_B = 64 * 64 * 4,
      .level_offsets_B = {0, 64 * 64 * 4},
   };

   struct hk_image_view color_view = {0};
   color_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   color_view.vk.image = &color_img.vk;
   color_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   color_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   color_view.vk.base_mip_level = 0;
   color_view.vk.level_count = 1;
   color_view.vk.base_array_layer = 0;
   color_view.vk.layer_count = 1;

   const VkImageSubresourceRange color_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   const VkClearValue color_val = {
      .color = {.float32 = {0.25f, 0.5f, 0.75f, 1.0f}},
   };

   /* 1. AGX2 (G13G) stays off; M5 (G17G/G17S) and G18G defer whole-image clears. */
   dev.dev.chip = AGX_CHIP_G13G;
   assert(!hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                          &color_val, 1, &color_range));
   assert(cmd.state.deferred_clear_count == 0);

   static const enum agx_chip m5_chips[] = { AGX_CHIP_G17G, AGX_CHIP_G17S };
   for (unsigned i = 0; i < ARRAY_SIZE(m5_chips); ++i) {
      dev.dev.chip = m5_chips[i];
      assert(hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                            &color_val, 1, &color_range));
      assert(cmd.state.deferred_clear_count == 1);
      cmd.state.deferred_clear_count = 0;
   }

   dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_defer_clear(&cmd, &color_img, VK_IMAGE_ASPECT_COLOR_BIT,
                         &color_val, 1, &color_range));
   assert(cmd.state.deferred_clear_count == 1);

   /* 2. Next rendering pass in COLOR_ATTACHMENT_OPTIMAL absorbs it into
    * LOAD_OP_CLEAR and consumes the deferred entry. */
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&color_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken = hk_take_deferred_clears(
      &cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.25f);
   assert(taken->pColorAttachments[0].clearValue.color.float32[2] == 0.75f);
   assert(cmd.state.deferred_clear_count == 0);

   /* 3. Empty clear-only VDM render pass on G18G defers with keep_vdm=true,
    * then drops the retained VDM stream when the next render absorbs it. */
   struct hk_cs *empty_cs = record_render(&cmd);
   empty_cs->g17p_pass_ends = true;
   empty_cs->cr.width = 64;
   empty_cs->cr.height = 64;
   empty_cs->tib.nr_samples = 1;
   cmd.current_cs.gfx = empty_cs;
   cmd.sync.pass_vdm = empty_cs;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &color_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          color_val.color.uint32, sizeof(color_val.color.uint32));

   /* Returns false because keep_vdm keeps the finalized VDM stream alive. */
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == empty_cs);
   assert(!list_is_empty(&cmd.control_streams));

   /* Absorbing the deferred clear drops and recycles empty_cs. */
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 4. M5 (G17G) empty clear-only VDM render pass remains eligible as well. */
   dev.dev.chip = AGX_CHIP_G17G;
   struct hk_cs *m5_cs = record_render(&cmd);
   m5_cs->g17p_pass_ends = true;
   m5_cs->cr.width = 64;
   m5_cs->cr.height = 64;
   m5_cs->tib.nr_samples = 1;
   cmd.current_cs.gfx = m5_cs;
   cmd.sync.pass_vdm = m5_cs;
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == m5_cs);
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static struct hk_image
make_clear_test_image(struct hk_device_memory *mem, uint64_t addr,
                      uint64_t size_B, uint32_t width, uint32_t height,
                      VkFormat format, VkImageAspectFlags aspects,
                      VkImageUsageFlags usage, VkImageCreateFlags flags,
                      uint32_t mip_levels, uint32_t array_layers)
{
   struct hk_image img = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.image_type = VK_IMAGE_TYPE_2D;
   img.vk.format = format;
   img.vk.extent = (VkExtent3D){width, height, 1};
   img.vk.mip_levels = mip_levels;
   img.vk.array_layers = array_layers;
   img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img.vk.aspects = aspects;
   img.vk.usage = usage;
   img.vk.create_flags = flags;
   img.plane_count =
      (aspects == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ? 2
                                                                             : 1;
   for (unsigned p = 0; p < img.plane_count; ++p) {
      img.planes[p].mem = mem;
      img.planes[p].addr = addr ? addr + (uint64_t)p * size_B : 0;
      img.planes[p].layout = (struct ail_layout){
         .format = p == 1 ? PIPE_FORMAT_S8_UINT
                          : (aspects & VK_IMAGE_ASPECT_DEPTH_BIT
                                ? PIPE_FORMAT_Z32_FLOAT
                                : PIPE_FORMAT_R16G16B16A16_FLOAT),
         .tiling = AIL_TILING_TWIDDLED,
         .sample_count_sa = 1,
         .size_B = size_B,
         .layer_stride_B = size_B / MAX2(array_layers, 1),
         .level_offsets_B = {0, size_B},
      };
   }
   return img;
}

static struct hk_image_view
make_clear_test_view(struct hk_image *img, VkImageViewType view_type,
                     VkFormat format, VkImageAspectFlags aspects,
                     uint32_t base_mip, uint32_t base_layer)
{
   struct hk_image_view view = {0};
   view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view.vk.image = &img->vk;
   view.vk.view_type = view_type;
   view.vk.format = format;
   view.vk.aspects = aspects;
   view.vk.base_mip_level = base_mip;
   view.vk.level_count = 1;
   view.vk.base_array_layer = base_layer;
   view.vk.layer_count = 1;
   return view;
}

static void
test_rphead_large_undef_alias_batch(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);
   cmd.render_pack.head_open = true;

   struct hk_device_memory local_mem = {0};
   struct hk_image att_img = make_clear_test_image(
      &local_mem, 0x1000000, 0x100000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);

   struct hk_render_pack_pass pass = {0};
   pass.color_count = 1;
   pass.att[0].image = &att_img.vk;

   /* 75 distinct non-overlapping ALIAS_BIT UNDEFINED transitions in one barrier
    * (mimicking vkd3d-proton UE5 RDG batches > HK_RENDER_PACK_TRANSITIONS=32). */
   struct hk_image batch[75];
   VkImageMemoryBarrier2 barriers[75];
   for (unsigned i = 0; i < ARRAY_SIZE(batch); ++i) {
      batch[i] = make_clear_test_image(
         &local_mem, 0x2000000 + (uint64_t)i * 0x40000, 0x20000, 256, 256,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      barriers[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&batch[i]),
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = ARRAY_SIZE(barriers),
      .pImageMemoryBarriers = barriers,
   };
   hk_render_pack_note_barrier(&cmd, &dep);

   /* Must NOT falsely overflow into head_undef_alias_overflow. */
   assert(cmd.render_pack.transitions_overflow);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(cmd.render_pack.head_dep != HK_M5_MERGE_DEP_END);
   assert(!hk_render_pack_pass_aliases_va_ranges(
      &pass, &cmd.render_pack_undef_alias_va,
      cmd.render_pack.head_undef_alias_overflow));

   /* A 76th overlapping ALIAS_BIT UNDEFINED barrier MUST strictly refuse. */
   struct hk_image overlap_img = make_clear_test_image(
      &local_mem, 0x1080000, 0x40000, 256, 256, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   VkImageMemoryBarrier2 overlap_b = barriers[0];
   overlap_b.image = hk_image_to_handle(&overlap_img);
   const VkDependencyInfo overlap_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &overlap_b,
   };
   hk_render_pack_note_barrier(&cmd, &overlap_dep);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(hk_render_pack_pass_aliases_va_ranges(
      &pass, &cmd.render_pack_undef_alias_va,
      cmd.render_pack.head_undef_alias_overflow));

   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
   util_dynarray_fini(&cmd.sync_pass_records);
}

static void
test_empty_clear_pass_folding(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);

   struct hk_device_memory local_mem = {0};
   struct hk_device_memory import_mem = {0};
   import_mem.alias_import = true;

   /* Placed UE5 RDG 3216x2080 RGBA16F texture (ALIAS_BIT set by vkd3d-proton). */
   struct hk_image rdg_color = make_clear_test_image(
      &local_mem, 0x10000000, 0x4000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view rdg_view = make_clear_test_view(
      &rdg_color, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* Disjoint ALIAS_BIT image & overlapping ALIAS_BIT image for barrier/alias checks. */
   struct hk_image disjoint_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x1000000, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view disjoint_view = make_clear_test_view(
      &disjoint_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image alias_img = make_clear_test_image(
      &local_mem, 0x10000000, 0x1000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view alias_view = make_clear_test_view(
      &alias_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   const VkClearValue clear_val = {
      .color = {.float32 = {0.1f, 0.2f, 0.3f, 1.0f}},
   };

   /* 1. Empty draws=0 LOAD_OP_CLEAR on ALIAS_BIT placed RDG texture defers with
    * keep_vdm=true, survives attachment-only and disjoint-image barriers, and
    * folds cleanly into the immediately following LOAD_OP_LOAD pass. */
   struct hk_cs *cs1 = record_render(&cmd);
   cs1->g17p_pass_ends = true;
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs1;
   cmd.sync.pass_vdm = cs1;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &rdg_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          clear_val.color.uint32, sizeof(clear_val.color.uint32));

   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].vdm_cs == cs1);

   /* Safe barriers: attachment-only on rdg_color + SRV transition on disjoint_img. */
   const VkImageMemoryBarrier2 safe_barriers[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&rdg_color),
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&disjoint_img),
      },
   };
   const VkDependencyInfo safe_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = ARRAY_SIZE(safe_barriers),
      .pImageMemoryBarriers = safe_barriers,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &safe_dep));

   /* Negative barrier controls: global SHADER_READ, same-image SHADER_READ,
    * and overlapping-alias UNDEFINED barrier MUST all flush. */
   const VkMemoryBarrier2 mem_read = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo mem_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_read,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &mem_read_dep));

   VkImageMemoryBarrier2 same_shader_read = safe_barriers[0];
   same_shader_read.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   same_shader_read.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   const VkDependencyInfo same_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &same_shader_read,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &same_read_dep));

   VkImageMemoryBarrier2 alias_undef = safe_barriers[1];
   alias_undef.image = hk_image_to_handle(&alias_img);
   const VkDependencyInfo alias_undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &alias_undef,
   };
   assert(hk_deferred_clear_barrier_flushes(&cmd, &alias_undef_dep));

   /* Negative control: Pass 2 in GENERAL layout keeps deferred entry for fill. */
   VkRenderingAttachmentInfo att_load = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&rdg_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att_load,
   };
   VkRenderingInfo copy;
   VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
   const VkRenderingInfo *taken =
      hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 1);
   assert(!list_is_empty(&cmd.control_streams));

   /* Negative control: Pass 2 binding another attachment aliasing rdg_color
    * MUST keep deferred entry for fill. */
   VkRenderingAttachmentInfo att_pair[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&rdg_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&alias_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   VkRenderingInfo pair_info = info;
   pair_info.colorAttachmentCount = 2;
   pair_info.pColorAttachments = att_pair;
   taken = hk_take_deferred_clears(&cmd, &pair_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(cmd.state.deferred_clear_count == 1);
   assert(!list_is_empty(&cmd.control_streams));

   /* Negative control: different attachment in Pass 2 does NOT absorb. */
   VkRenderingAttachmentInfo other_att = att_pair[0];
   other_att.imageView = hk_image_view_to_handle(&disjoint_view);
   VkRenderingInfo other_info = info;
   other_info.renderArea.extent = (VkExtent2D){512, 512};
   other_info.pColorAttachments = &other_att;
   taken = hk_take_deferred_clears(&cmd, &other_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &other_info);
   assert(cmd.state.deferred_clear_count == 1);

   /* Positive fold: Pass 2 in COLOR_ATTACHMENT_OPTIMAL absorbs clear and drops
    * the empty VDM stream completely. */
   att_load.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   taken = hk_take_deferred_clears(&cmd, &info, &copy, copy_col, &copy_z, &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pColorAttachments[0].clearValue.color.float32[0] == 0.1f);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Multi-mip, multi-layer 2D_ARRAY, format-reinterpreted SRGB view folds
    * cleanly when Pass 2 matches exact (mip, layer, format) and rejects mismatch. */
   struct hk_image mip_img = make_clear_test_image(
      &local_mem, 0x30000000, 0x400000, 256, 128, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 4, 4);
   struct hk_image_view mip_view_srgb = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 2);
   struct hk_image_view mip_view_unorm = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 2);
   struct hk_image_view mip_view_other_layer = make_clear_test_view(
      &mip_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
      VK_IMAGE_ASPECT_COLOR_BIT, 1, 3);

   struct hk_cs *cs2 = record_render(&cmd);
   cs2->g17p_pass_ends = true;
   cs2->cr.width = 128;
   cs2->cr.height = 64;
   cs2->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs2;
   cmd.sync.pass_vdm = cs2;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &mip_view_srgb,
         .vk_format = VK_FORMAT_R8G8B8A8_SRGB,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
          clear_val.color.uint32, sizeof(clear_val.color.uint32));
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);

   /* Mismatched format or layer must NOT absorb. */
   VkRenderingAttachmentInfo mip_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&mip_view_unorm),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo mip_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {128, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &mip_att,
   };
   assert(hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &mip_info);
   mip_att.imageView = hk_image_view_to_handle(&mip_view_other_layer);
   assert(hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &mip_info);

   /* Exact match absorbs and drops cs2. */
   mip_att.imageView = hk_image_view_to_handle(&mip_view_srgb);
   taken = hk_take_deferred_clears(&cmd, &mip_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 3. Depth-only clear on combined D32_SFLOAT_S8_UINT folds into depth while
    * preserving stencil LOAD_OP_LOAD; stencil-only clear does not fold into
    * depth-only pass. */
   struct hk_image ds_img = make_clear_test_image(
      &local_mem, 0x40000000, 0x100000, 128, 128, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1,
      1);
   struct hk_image_view ds_view = make_clear_test_view(
      &ds_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

   struct hk_cs *cs3 = record_render(&cmd);
   cs3->g17p_pass_ends = true;
   cs3->cr.width = 128;
   cs3->cr.height = 128;
   cs3->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs3;
   cmd.sync.pass_vdm = cs3;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 128}},
      .layer_count = 1,
      .depth_att = {
         .iview = &ds_view,
         .vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {fui(0.5f), 0, 0, 0},
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].aspects == VK_IMAGE_ASPECT_DEPTH_BIT);

   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ds_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo s_att = z_att;
   VkRenderingInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {128, 128}},
      .layerCount = 1,
      .pDepthAttachment = &z_att,
      .pStencilAttachment = &s_att,
   };
   taken = hk_take_deferred_clears(&cmd, &ds_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pDepthAttachment->clearValue.depthStencil.depth == 0.5f);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* Stencil-only clear MUST NOT fold into a depth-only pass. */
   struct hk_cs *cs3b = record_render(&cmd);
   cs3b->g17p_pass_ends = true;
   cs3b->cr.width = 128;
   cs3b->cr.height = 128;
   cs3b->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs3b;
   cmd.sync.pass_vdm = cs3b;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {128, 128}},
      .layer_count = 1,
      .stencil_att = {
         .iview = &ds_view,
         .vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .clear_colour = {0, 0x5a, 0, 0},
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].aspects == VK_IMAGE_ASPECT_STENCIL_BIT);
   VkRenderingInfo z_only_info = ds_info;
   z_only_info.pStencilAttachment = NULL;
   assert(hk_take_deferred_clears(&cmd, &z_only_info, &copy, copy_col, &copy_z,
                                  &copy_s) == &z_only_info);
   assert(cmd.state.deferred_clear_count == 1);
   /* Clean up cs3b by absorbing it with stencil attachment. */
   taken = hk_take_deferred_clears(&cmd, &ds_info, &copy, copy_col, &copy_z,
                                   &copy_s);
   assert(taken == &copy);
   assert(taken->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
   assert(taken->pStencilAttachment->clearValue.depthStencil.stencil == 0x5a);
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 4. Negative controls: Pass 1 with resolve, external/imported ALIAS_BIT
    * image, or SPARSE_BINDING_BIT image MUST NOT defer. */
   struct hk_image ext_alias = make_clear_test_image(
      &import_mem, 0x50000000, 0x100000, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view ext_view = make_clear_test_view(
      &ext_alias, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_cs *cs4 = record_render(&cmd);
   cs4->g17p_pass_ends = true;
   cs4->cr.width = 64;
   cs4->cr.height = 64;
   cs4->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs4;
   cmd.sync.pass_vdm = cs4;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &ext_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   /* Sparse image must NOT defer. */
   struct hk_image sparse_img = make_clear_test_image(
      &local_mem, 0x60000000, 0x100000, 64, 64, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT, 1, 1);
   struct hk_image_view sparse_view = make_clear_test_view(
      &sparse_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_cs *cs4b = record_render(&cmd);
   cs4b->g17p_pass_ends = true;
   cs4b->cr.width = 64;
   cs4b->cr.height = 64;
   cs4b->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs4b;
   cmd.sync.pass_vdm = cs4b;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {64, 64}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &sparse_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   /* Resolve on Pass 1 must NOT defer. */
   struct hk_cs *cs5 = record_render(&cmd);
   cs5->g17p_pass_ends = true;
   cs5->cr.width = 3216;
   cs5->cr.height = 2080;
   cs5->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs5;
   cmd.sync.pass_vdm = cs5;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &rdg_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .resolve_mode = VK_RESOLVE_MODE_AVERAGE_BIT,
      },
   };
   cmd.sync.in_pass = true;
   assert(hk_optimize_empty_vdm(&cmd));
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_pass_merge_clear_only_vdm_integration(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_device_memory import_mem = {0};
   import_mem.alias_import = true;

   struct hk_image att_img = make_clear_test_image(
      &local_mem, 0x10000000, 0x100000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view att_view = make_clear_test_view(
      &att_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image unrelated_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x100000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image alias_img = make_clear_test_image(
      &local_mem, 0x10080000, 0x080000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image ext_img = make_clear_test_image(
      &import_mem, 0x30000000, 0x100000, 1024, 1024, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1, 1);

   /* 1. Intra-CB hk_m5_pass_merge_barrier: unrelated local image barrier keeps
    * att_available=false while still setting ordered=true; overlapping alias,
    * external image, and global memory barrier set att_available=true. */
   VkImageMemoryBarrier2 img_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&unrelated_img),
   };
   VkDependencyInfo dep_img = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_bar,
   };

   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .render = {
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .color_att[0] = {
            .iview = &att_view,
            .layout = VK_IMAGE_LAYOUT_GENERAL,
         },
      },
   };
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);

   /* Overlapping ALIAS_BIT image barrier MUST set att_available=true. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&alias_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* External image barrier (even without ALIAS_BIT) MUST fail closed. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&ext_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* Global VkMemoryBarrier2 alongside unrelated image barrier MUST set att_available=true. */
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   img_bar.image = hk_image_to_handle(&unrelated_img);
   VkMemoryBarrier2 gmem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   VkDependencyInfo dep_mixed = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_bar,
   };
   hk_m5_pass_merge_barrier(&cmd, &dep_mixed);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          cmd.pass_merge.att_available);

   /* 2. Cross-CB hk_render_pack_note_barrier on tail & head edges. */
   hk_render_pack_reset(&cmd.render_pack);
   cmd.render_pack.tail_open = true;
   cmd.render_pack.tail_pass.color_count = 1;
   cmd.render_pack.tail_pass.att[0].image = &att_img.vk;
   cmd.render_pack.tail_pass.att[0].samples = 1;
   hk_render_pack_note_barrier(&cmd, &dep_img);
   assert(cmd.render_pack.tail_open);
   assert(cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
   assert(!cmd.render_pack.tail_att_available);
   assert(cmd.render_pack.tail_att_not_visible);

   /* Global memory barrier on tail edge MUST set tail_att_available=true. */
   hk_render_pack_note_barrier(&cmd, &dep_mixed);
   assert(cmd.render_pack.tail_att_available);
   assert(!cmd.render_pack.tail_att_not_visible);

   /* Head edge tracks unrelated image barrier in head_att_avail_images without
    * setting head_att_avail_global, while global barrier sets head_att_avail_global. */
   hk_render_pack_reset(&cmd.render_pack);
   util_dynarray_clear(&cmd.render_pack_undef_alias_va);
   util_dynarray_clear(&cmd.render_pack_undef_alias_images);
   cmd.render_pack.head_open = true;
   img_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   img_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.image = hk_image_to_handle(&att_img);
   hk_render_pack_note_barrier(&cmd, &dep_img);
   assert(!cmd.render_pack.head_att_avail_global);
   assert(cmd.render_pack.head_att_avail_count == 1);
   assert(cmd.render_pack.head_att_avail_images[0] == &att_img.vk);
   assert(!cmd.render_pack.head_undef_alias_overflow);
   assert(!cmd.render_pack.head_undef_alias_images_overflow);
   assert(util_dynarray_num_elements(&cmd.render_pack_undef_alias_images,
                                     const struct vk_image *) == 1);

   /* Verify Part D via real hk_render_pack_note_barrier state: own whole CLEAR
    * passes while LOAD rejects. */
   struct hk_render_pack_pass hp = {0};
   hp.color_count = 1;
   hp.att[0].image = &att_img.vk;
   hp.att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   hp.att[0].whole_attachment = true;
   assert(!hk_render_pack_pass_aliases_va_ranges_ex(
      &hp, &cmd.render_pack_undef_alias_va,
      &cmd.render_pack_undef_alias_images,
      cmd.render_pack.head_undef_alias_overflow,
      cmd.render_pack.head_undef_alias_images_overflow));
   hp.att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   assert(hk_render_pack_pass_aliases_va_ranges_ex(
      &hp, &cmd.render_pack_undef_alias_va,
      &cmd.render_pack_undef_alias_images,
      cmd.render_pack.head_undef_alias_overflow,
      cmd.render_pack.head_undef_alias_images_overflow));

   /* 3. Descriptor bind / push during ordered continuation respects
    * m5_ordered_needs_att_split (no spurious split when !att_available). */
   struct hk_cs *cont_cs = record_render(&cmd);
   cont_cs->m5_ordered = true;
   cont_cs->m5_att_available = false;
   cont_cs->m5_layout_proof = false;
   cont_cs->m5_ordered_needs_att_split = false;
   cmd.current_cs.gfx = cont_cs;
   cmd.state.gfx.render = cmd.pass_merge.render;
   cmd.state.m5_ordered_split = false;
   hk_m5_pass_merge_note_set_bind(&cmd);
   hk_m5_pass_merge_note_push(&cmd, &att_view);
   assert(!cmd.state.m5_ordered_split);

   cont_cs->m5_ordered_needs_att_split = true;
   hk_m5_pass_merge_note_set_bind(&cmd);
   assert(cmd.state.m5_ordered_split);
   cmd.state.m5_ordered_split = false;
   hk_m5_pass_merge_note_push(&cmd, &att_view);
   assert(cmd.state.m5_ordered_split);

   /* 4. End-to-end Part A + Part C through hk_CmdBeginRendering: a kept
    * clear-only empty VDM (deferred_clear[0].vdm_cs == cont_cs) followed by an
    * unrelated local image barrier and a GENERAL + descriptor_buffer LOAD_OP_LOAD
    * pass reopens cont_cs directly, consumes deferred_clear_count=0, and sets
    * m5_ordered=true / m5_att_available=false / m5_ordered_needs_att_split=false. */
   cmd.current_cs.gfx = NULL;
   cont_cs->m5_continued_pass = false;
   cont_cs->m5_ordered = false;
   cont_cs->m5_att_available = false;
   cont_cs->m5_ordered_needs_att_split = false;
   cont_cs->stats.cmds = 0;
   cont_cs->cr.width = 3216;
   cont_cs->cr.height = 2080;
   cont_cs->cr.process_empty_tiles = true;
   cont_cs->tib.nr_samples = 1;
   cmd.state.gfx.descriptors.buffer_active = 1;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &att_img,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .vdm_cs = cont_cs,
   };
   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cont_cs,
      .resume_current = cont_cs->current,
      .after_current = cont_cs->current,
      .end = cont_cs->end,
      .next_seq = cmd.sync.next_seq,
      .sync_epoch = cmd.sync.epoch,
      .render = {
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = &att_view,
            .layout = VK_IMAGE_LAYOUT_GENERAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      },
   };
   img_bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   img_bar.image = hk_image_to_handle(&unrelated_img);
   hk_m5_pass_merge_barrier(&cmd, &dep_img);
   assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
          !cmd.pass_merge.att_available);

   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&att_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };
   cmd.render_pack.head_open = false;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
   assert(cmd.current_cs.gfx == cont_cs);
   assert(cmd.state.deferred_clear_count == 0);
   assert(cont_cs->m5_continued_pass);
   assert(cont_cs->m5_ordered);
   assert(!cont_cs->m5_att_available);
   assert(!cont_cs->m5_ordered_needs_att_split);
   cmd.sync.in_pass = false;
   cmd.state.gfx.descriptors.buffer_active = 0;

   /* 5. Continued empty pass (m5_continued_pass=true, cmds=0) stays intact in
    * hk_optimize_empty_vdm() rather than running clear_attachment_as_image(). */
   cont_cs->stats.cmds = 0;
   cmd.sync.pass_vdm = cont_cs;
   assert(!hk_optimize_empty_vdm(&cmd));
   assert(!list_is_empty(&cmd.control_streams));
   cmd.current_cs.gfx = NULL;

   /* 6. hk_render_pack_end_cmd replaces stale "deferred clear" tail_why with
    * "later stream" when trailing compute ended the CB and deferred_clear_count==0. */
   struct hk_cs *cdm_cs = calloc(1, sizeof(*cdm_cs));
   assert(cdm_cs != NULL);
   cdm_cs->type = HK_CS_CDM;
   cdm_cs->cmd = &cmd;
   list_addtail(&cdm_cs->node, &cmd.control_streams);
   struct hk_cs *cdm_cs2 = calloc(1, sizeof(*cdm_cs2));
   assert(cdm_cs2 != NULL);
   cdm_cs2->type = HK_CS_CDM;
   cdm_cs2->cmd = &cmd;
   list_addtail(&cdm_cs2->node, &cmd.control_streams);
   cmd.render_pack.tail_open = false;
   cmd.render_pack.tail_why = "deferred clear";
   cmd.state.deferred_clear_count = 0;
   hk_render_pack_end_cmd(&cmd);
   assert(!cmd.render_pack.tail);
   assert(cmd.render_pack.tail_why &&
          !strcmp(cmd.render_pack.tail_why, "later stream"));

   /* 7. End-to-end Blocker 1 check via hk_CmdBeginRendering:
    * Pass 0 (cs0, imgA) -> Pass 1 (cs1, imgB) -> unrelated ALIAS_BIT
    * VkImageMemoryBarrier2 on imgA -> merged Pass 2 (imgB) must clamp
    * dep[VDM].cut (FS) and dep_ta[VDM].cut (VS bloom) to cs0! */
   {
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.current_cs.gfx = NULL;
      cmd.state.deferred_clear_count = 0;

      hk_sync_begin_rendering(&cmd, false);
      struct hk_cs *cs0 = record_render(&cmd);
      cs0->sync.att_bloom = hk_image_att_bloom(&unrelated_img.vk);
      hk_sync_end_rendering(&cmd, false);

      hk_sync_begin_rendering(&cmd, false);
      struct hk_cs *cs1 = record_render(&cmd);
      cs1->sync.att_bloom = hk_image_att_bloom(&att_img.vk);
      cs1->stats.cmds = 0;
      cs1->cr.width = 3216;
      cs1->cr.height = 2080;
      cs1->cr.process_empty_tiles = true;
      cs1->tib.nr_samples = 1;
      hk_sync_end_rendering(&cmd, false);
      assert(cs1->sync.dep[HK_SYNC_VDM].cut == NULL);

      cmd.state.gfx.descriptors.buffer_active = 1;
      cmd.state.deferred_clear_count = 1;
      cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
         .image = &att_img,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .vdm_cs = cs1,
      };
      cmd.pass_merge = (struct hk_pass_merge_candidate){
         .valid = true,
         .cs = cs1,
         .resume_current = cs1->current,
         .after_current = cs1->current,
         .end = cs1->end,
         .next_seq = cmd.sync.next_seq,
         .sync_epoch = cmd.sync.epoch,
         .render = {
            .area = {.offset = {0, 0}, .extent = {3216, 2080}},
            .layer_count = 1,
            .color_att_count = 1,
            .tilebuffer = {.nr_samples = 1},
            .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
            .zls_precise = true,
            .color_att[0] = {
               .iview = &att_view,
               .layout = VK_IMAGE_LAYOUT_GENERAL,
               .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            },
         },
      };

      VkImageMemoryBarrier2 bar_a = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&unrelated_img),
      };
      VkDependencyInfo dep_a = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a,
      };
      hk_sync_pipeline_barrier_info(&cmd, &dep_a, true);
      hk_m5_pass_merge_barrier(&cmd, &dep_a);
      cmd.pass_merge.sync_epoch = cmd.sync.epoch;
      assert(cmd.pass_merge.valid && cmd.pass_merge.ordered &&
             !cmd.pass_merge.att_available);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             cs1);
      assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut ==
             cs1);

      cmd.render_pack.head_open = false;
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
      assert(cmd.current_cs.gfx == cs1);
      assert(cs1->sync.dep[HK_SYNC_VDM].cut == cs0);
      hk_sync_vertex_images_bloom(&cmd, cs1,
                                  hk_image_att_bloom(&unrelated_img.vk));
      assert(cs1->sync.dep_ta[HK_SYNC_VDM].cut == cs0);
      cmd.sync.in_pass = false;
      cmd.current_cs.gfx = NULL;
      cmd.state.gfx.descriptors.buffer_active = 0;
   }

   /* 8. hk_render_pack_att_whole_level() tightening via hk_render_pack_begin():
    * mip_levels > 1, partial array_layers, and single-aspect D32S8 must set
    * whole_attachment = false, while full single-mip/all-layers and paired
    * D32S8 depth+stencil set whole_attachment = true. */
   {
      struct hk_image mip_img = make_clear_test_image(
         &local_mem, 0x40000000, 0x100000, 512, 512,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 2, 1);
      struct hk_image_view mip_view = make_clear_test_view(
         &mip_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

      struct hk_image arr_img = make_clear_test_image(
         &local_mem, 0x41000000, 0x100000, 512, 512,
         VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 2);
      struct hk_image_view arr_view = make_clear_test_view(
         &arr_img, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
      arr_view.vk.layer_count = 2;

      struct hk_image ds_img = make_clear_test_image(
         &local_mem, 0x42000000, 0x100000, 512, 512,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      struct hk_image_view ds_view = make_clear_test_view(
         &ds_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0);

      VkRenderingAttachmentInfo col = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&mip_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &col,
      };
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[0].whole_attachment);

      col.imageView = hk_image_view_to_handle(&arr_view);
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[0].whole_attachment);

      rp.layerCount = 2;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(cmd.render_pack.head_pass.att[0].whole_attachment);

      VkRenderingAttachmentInfo d_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&ds_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      rp.layerCount = 1;
      rp.colorAttachmentCount = 0;
      rp.pColorAttachments = NULL;
      rp.pDepthAttachment = &d_att;
      rp.pStencilAttachment = NULL;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(!cmd.render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].whole_attachment);

      rp.pStencilAttachment = &d_att;
      hk_render_pack_reset(&cmd.render_pack);
      cmd.render_pack.head_open = true;
      hk_render_pack_begin(&cmd, &rp);
      assert(cmd.render_pack.head);
      assert(cmd.render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].whole_attachment);
      assert(cmd.render_pack.head_pass.att[HK_RENDER_PACK_STENCIL].whole_attachment);
   }

   if (cmd.m5_pushed_images)
      _mesa_set_destroy(cmd.m5_pushed_images, NULL);
   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

static void
test_local_att_narrowing_and_chaining(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};
   struct hk_image placed_rt = make_clear_test_image(
      &local_mem, 0x10000000, 0x4000000, 3216, 2080,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view placed_view = make_clear_test_view(
      &placed_rt, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image shadow_img = make_clear_test_image(
      &local_mem, 0x20000000, 0x1000000, 1024, 1024,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);

   /* 1. Intra-CB: vkd3d-proton tiler_renderpass_barriers (COLOR_OUT[COL_W] ->
    * COLOR_OUT[COL_R|COL_W]) + unrelated ShadowMap SRV barrier on an ALIAS_BIT
    * placed RT merges cleanly (att_available stays false, local stages tracked). */
   const VkMemoryBarrier2 tiler_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo tiler_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &tiler_bar,
   };
   const VkImageMemoryBarrier2 shadow_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&shadow_img),
   };
   const VkDependencyInfo shadow_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &shadow_bar,
   };

   struct hk_cs *cs1 = record_render(&cmd);
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cmd.state.gfx.descriptors.buffer_active = 1;
   cmd.pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cs1,
      .resume_current = cs1->current,
      .after_current = cs1->current,
      .end = cs1->end,
      .next_seq = cmd.sync.next_seq,
      .sync_epoch = cmd.sync.epoch,
      .render = {
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 3216, .height = 2080, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = &placed_view,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      },
   };

   hk_m5_pass_merge_barrier(&cmd, &tiler_dep);
   assert(cmd.pass_merge.valid);
   assert(!cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);
   assert(cmd.pass_merge.att_local_avail_stages != 0);

   hk_m5_pass_merge_barrier(&cmd, &shadow_dep);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(!cmd.pass_merge.att_available);
   assert((cmd.pass_merge.att_local_avail_stages &
           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0);

   /* Pass 2 merges cleanly into cs1 despite ALIAS_BIT on placed_rt! */
   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&placed_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };
   cmd.render_pack.head_open = false;
   hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd), &next_rp);
   assert(cmd.current_cs.gfx == cs1);
   assert(cs1->m5_continued_pass);
   assert(cs1->m5_ordered);
   assert(!cs1->m5_att_available);
   assert(cs1->m5_att_local_avail_stages != 0);
   cmd.sync.in_pass = false;
   cmd.current_cs.gfx = NULL;

   /* 2. Chaining invariant across merged passes: cs1 carries
    * m5_att_local_avail_stages; a subsequent global COLOR_OUT[0] ->
    * FRAGMENT_SHADER[SHADER_READ] barrier MUST promote att_available=true and
    * cause Pass 3 on the ALIAS_BIT RT to refuse merge! */
   cmd.pass_merge.valid = true;
   cmd.pass_merge.cs = cs1;
   cmd.pass_merge.resume_current = cs1->current;
   cmd.pass_merge.after_current = cs1->current;
   cmd.pass_merge.end = cs1->end;
   cmd.pass_merge.next_seq = cmd.sync.next_seq;
   cmd.pass_merge.sync_epoch = cmd.sync.epoch;
   cmd.pass_merge.ordered = false;
   cmd.pass_merge.att_available = false;
   cmd.pass_merge.att_local_avail_stages = cs1->m5_att_local_avail_stages;

   const VkMemoryBarrier2 chain_vis = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo chain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &chain_vis,
   };
   hk_m5_pass_merge_barrier(&cmd, &chain_dep);
   assert(cmd.pass_merge.valid);
   assert(cmd.pass_merge.ordered);
   assert(cmd.pass_merge.att_available);

   /* 3. Cross-CB render pack tail/head chaining:
    * CB A tail has tiler_dep (local-only) -> tail_att_available == false,
    * tail_att_local_avail_stages != 0.
    * CB B head has only shadow_dep (unrelated local image) -> resolves edge to
    * promotes == false (keeping its execution-chain edge) -> boundary accepts
    * ALIAS_BIT RT.
    * CB C head has global chain_dep (COLOR_OUT[0] -> FS[SHADER_READ]) ->
    * promotes att_available -> boundary refuses "ordered with an aliasable image". */
   struct hk_cmd_buffer cmd_a = {0}, cmd_b = {0}, cmd_c = {0};
   cmd_a.vk.base.device = cmd_b.vk.base.device = cmd_c.vk.base.device = &dev.vk;
   cmd_a.vk.pool = cmd_b.vk.pool = cmd_c.vk.pool = &pool.vk;
   cmd_a.vk.level = cmd_b.vk.level = cmd_c.vk.level =
      VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd_a.control_streams);
   list_inithead(&cmd_b.control_streams);
   list_inithead(&cmd_c.control_streams);
   cmd_a.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_a.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   cmd_b.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_b.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   cmd_c.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd_c.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd_a.render_pack);
   hk_render_pack_reset(&cmd_b.render_pack);
   hk_render_pack_reset(&cmd_c.render_pack);

   cmd_a.render_pack.tail_open = true;
   cmd_a.render_pack.tail_pass.color_count = 1;
   cmd_a.render_pack.tail_pass.area = (VkRect2D){{0, 0}, {3216, 2080}};
   cmd_a.render_pack.tail_pass.layer_count = 1;
   cmd_a.render_pack.tail_pass.layout_proof = true;
   cmd_a.render_pack.tail_pass.att[0] = (struct hk_render_pack_att){
      .iview = &placed_view,
      .image = &placed_rt.vk,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .samples = 1,
      .aliasable = true,
   };
   hk_render_pack_note_barrier(&cmd_a, &tiler_dep);
   assert(!cmd_a.render_pack.tail_att_available);
   assert(cmd_a.render_pack.tail_att_local_avail_stages != 0);
   cmd_a.render_pack.tail = true;
   static uint8_t fake_term[16];
   cmd_a.render_pack.terminate = fake_term;

   cmd_b.render_pack.head_open = true;
   hk_render_pack_note_barrier(&cmd_b, &shadow_dep);
   hk_render_pack_begin(&cmd_b, &next_rp);
   assert(cmd_b.render_pack.head);
   assert(!cmd_b.render_pack.head_att_available);
   assert(cmd_b.render_pack.head_chain_count == 1);
   assert(!cmd_b.render_pack.head_chain[0].promotes);

   cmd_c.render_pack.head_open = true;
   hk_render_pack_note_barrier(&cmd_c, &chain_dep);
   hk_render_pack_begin(&cmd_c, &next_rp);
   assert(cmd_c.render_pack.head);
   assert(cmd_c.render_pack.head_chain_count == 1);
   assert(cmd_c.render_pack.head_chain[0].promotes);
   assert(cmd_c.render_pack.head_chain[0].src ==
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);

   static uint8_t streams_a[256 * 1024], streams_b[256 * 1024],
      streams_c[256 * 1024];
   cmd_a.uploader.streams.map = streams_a;
   cmd_a.uploader.streams.capacity = sizeof(streams_a);
   cmd_b.uploader.streams.map = streams_b;
   cmd_b.uploader.streams.capacity = sizeof(streams_b);
   cmd_c.uploader.streams.map = streams_c;
   cmd_c.uploader.streams.capacity = sizeof(streams_c);
   struct hk_cs *cs_a = record_render(&cmd_a);
   struct hk_cs *cs_b = record_render(&cmd_b);
   struct hk_cs *cs_c = record_render(&cmd_c);
   cs_a->tib.nr_samples = cs_b->tib.nr_samples = cs_c->tib.nr_samples = 1;
   cs_a->cr.width = cs_b->cr.width = cs_c->cr.width = 3216;
   cs_a->cr.height = cs_b->cr.height = cs_c->cr.height = 2080;

   struct hk_render_pack_run_state run;
   hk_render_pack_run_start(&run, &cmd_a, cs_a);
   /* CB A (tiler local barrier) + CB B (unrelated shadow barrier) -> ALLOWED! */
   assert(hk_render_pack_boundary(&run, &cmd_a, &cmd_b, cs_b, cs_a) == NULL);
   /* CB A (tiler local barrier) + CB C (global COLOR_OUT->FS chain) -> REFUSED! */
   const char *why_c = hk_render_pack_boundary(&run, &cmd_a, &cmd_c, cs_c, cs_a);
   assert(why_c && !strcmp(why_c, "ordered with an aliasable image"));

   /* 5. Blocker 1 reproducer: 2-CB run where CB A tail sets local-avail and
    * CB B (no head barrier) merges Render1 -> intra-CB COLOR_OUT[0] ->
    * FRAGMENT_SHADER[SHADER_READ] -> Render2 into cs_b (m5_ordered=true,
    * m5_att_available=false). Packing A+B MUST promote att_available and refuse
    * both ALIAS_BIT and GENERAL-layout passes! */
   {
      struct hk_cmd_buffer cmd_b_intra = {0};
      cmd_b_intra.vk.base.device = &dev.vk;
      cmd_b_intra.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cmd_b_intra.vk.pool = &pool.vk;
      cmd_b_intra.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd_b_intra.control_streams);
      cmd_b_intra.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      cmd_b_intra.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      hk_render_pack_reset(&cmd_b_intra.render_pack);
      static uint8_t streams_bi[256 * 1024];
      cmd_b_intra.uploader.streams.map = streams_bi;
      cmd_b_intra.uploader.streams.capacity = sizeof(streams_bi);

      /* Record CB B head with NO head barrier. */
      cmd_b_intra.render_pack.head_open = true;
      hk_render_pack_begin(&cmd_b_intra, &next_rp);
      assert(cmd_b_intra.render_pack.head);
      assert(cmd_b_intra.render_pack.head_chain_count == 0);

      /* Pass 1 -> intra-CB COLOR_OUT[0] -> FS[SHADER_READ] -> Pass 2 merged
       * into cs_bi. Inside CB B alone, att_local_avail_stages == 0 so
       * m5_att_available == false, while m5_chain records the promoting edge. */
      struct hk_cs *cs_bi = record_render(&cmd_b_intra);
      cs_bi->tib.nr_samples = 1;
      cs_bi->cr.width = 3216;
      cs_bi->cr.height = 2080;
      cmd_b_intra.pass_merge = (struct hk_pass_merge_candidate){
         .valid = true,
         .cs = cs_bi,
         .resume_current = cs_bi->current,
         .after_current = cs_bi->current,
         .end = cs_bi->end,
         .next_seq = cmd_b_intra.sync.next_seq,
         .sync_epoch = cmd_b_intra.sync.epoch,
         .render = cmd.pass_merge.render,
      };
      hk_m5_pass_merge_barrier(&cmd_b_intra, &chain_dep);
      assert(cmd_b_intra.pass_merge.ordered);
      assert(!cmd_b_intra.pass_merge.att_available);
      assert(cmd_b_intra.pass_merge.chain.count == 1);
      hk_CmdBeginRendering(hk_cmd_buffer_to_handle(&cmd_b_intra), &next_rp);
      assert(cmd_b_intra.current_cs.gfx == cs_bi);
      assert(cs_bi->m5_ordered && !cs_bi->m5_att_available);
      assert(cs_bi->m5_chain.count == 1);
      cmd_b_intra.sync.in_pass = false;
      cmd_b_intra.current_cs.gfx = NULL;

      /* A (tail local-avail) + B (intra-CB COLOR_OUT->FS) MUST refuse! */
      struct hk_render_pack_run_state run_bi;
      hk_render_pack_run_start(&run_bi, &cmd_a, cs_a);
      const char *why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      /* Same refusal for GENERAL layout (non-ALIAS_BIT, layout_proof=false). */
      cmd_a.render_pack.tail_pass.att[0].aliasable = false;
      cmd_a.render_pack.tail_pass.att[0].layout = VK_IMAGE_LAYOUT_GENERAL;
      cmd_a.render_pack.tail_pass.layout_proof = false;
      cmd_b_intra.render_pack.head_pass.att[0].aliasable = false;
      cmd_b_intra.render_pack.head_pass.att[0].layout = VK_IMAGE_LAYOUT_GENERAL;
      cmd_b_intra.render_pack.head_pass.layout_proof = false;
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi &&
             !strcmp(why_bi, "ordered without attachment-only layouts"));

      /* Restore cmd_a to ALIAS_BIT + COLOR_ATTACHMENT_OPTIMAL. */
      cmd_a.render_pack.tail_pass.att[0].aliasable = true;
      cmd_a.render_pack.tail_pass.att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      cmd_a.render_pack.tail_pass.layout_proof = true;

      /* Fail-closed fallback: synthetic m5_ordered=true with empty m5_chain
       * MUST still promote when prev_local != 0. */
      cmd_b_intra.render_pack.head_pass.att[0].aliasable = true;
      cmd_b_intra.render_pack.head_pass.att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      cmd_b_intra.render_pack.head_pass.layout_proof = true;
      hk_pass_merge_chain_reset(&cs_bi->m5_chain);
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      /* Multi-hop head + intra-CB inside CB B:
       * head COLOR_OUT[0] -> EARLY_Z[0] + intra-CB EARLY_Z[0] -> FS[SHADER_READ]
       * MUST replay head_chain BEFORE bs->m5_chain and refuse! */
      const VkMemoryBarrier2 col_to_ez = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = 0,
      };
      const VkDependencyInfo col_to_ez_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &col_to_ez,
      };
      list_del(&cs_bi->node);
      hk_sync_reset(&cmd_b_intra);
      hk_render_pack_reset(&cmd_b_intra.render_pack);
      cmd_b_intra.render_pack.head_open = true;
      hk_render_pack_note_barrier(&cmd_b_intra, &col_to_ez_dep);
      hk_render_pack_begin(&cmd_b_intra, &next_rp);
      assert(cmd_b_intra.render_pack.head);
      list_addtail(&cs_bi->node, &cmd_b_intra.control_streams);
      hk_pass_merge_chain_reset(&cs_bi->m5_chain);
      hk_pass_merge_chain_add(&cs_bi->m5_chain,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      why_bi =
         hk_render_pack_boundary(&run_bi, &cmd_a, &cmd_b_intra, cs_bi, cs_a);
      assert(why_bi && !strcmp(why_bi, "ordered with an aliasable image"));

      list_for_each_entry_safe(struct hk_cs, cs, &cmd_b_intra.control_streams,
                               node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cmd_b_intra.sync_pass_records);
      util_dynarray_fini(&cmd_b_intra.render_pack_undef_alias_va);
      util_dynarray_fini(&cmd_b_intra.render_pack_undef_alias_images);
   }

   /* 6. Blocker 2 reproducers: 3-CB execution-dependency chaining across
    * srcAccessMask == 0 local_only and unrelated local image barriers in:
    *   (a) CB B head (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (b) timestamp-only middle CB (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (c) CB B head unrelated local image (COLOR_OUT[0] -> COMPUTE_SHADER[0]),
    *   (d) timestamp-only middle CB unrelated local image (COLOR_OUT[0] -> COMPUTE_SHADER[0]),
    *   (e) CB B tail (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (f) CB B intra-CB merged stream (COLOR_OUT[0] -> EARLY_Z[0]),
    *   (g) CB B tail visibility barrier (COLOR_OUT[0] -> FS[SHADER_READ]) -> CB C (no barrier). */
   {
      const VkMemoryBarrier2 col_to_ez = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .dstAccessMask = 0,
      };
      const VkDependencyInfo col_to_ez_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &col_to_ez,
      };
      const VkMemoryBarrier2 ez_to_fs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo ez_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &ez_to_fs,
      };
      const VkImageMemoryBarrier2 unrelated_to_cs = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = 0,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&shadow_img),
      };
      const VkDependencyInfo unrelated_to_cs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &unrelated_to_cs,
      };
      const VkMemoryBarrier2 cs_vs_to_fs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo cs_vs_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_vs_to_fs,
      };

      struct hk_cmd_buffer mid = {0}, tail_c = {0}, ts_cb = {0};
      mid.vk.base.device = tail_c.vk.base.device = ts_cb.vk.base.device =
         &dev.vk;
      mid.vk.base.type = tail_c.vk.base.type = ts_cb.vk.base.type =
         VK_OBJECT_TYPE_COMMAND_BUFFER;
      mid.vk.pool = tail_c.vk.pool = ts_cb.vk.pool = &pool.vk;
      mid.vk.level = tail_c.vk.level = ts_cb.vk.level =
         VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&mid.control_streams);
      list_inithead(&tail_c.control_streams);
      list_inithead(&ts_cb.control_streams);
      mid.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      mid.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      tail_c.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      tail_c.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      ts_cb.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
      ts_cb.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
      static uint8_t streams_mid[256 * 1024], streams_tc[256 * 1024],
         streams_ts[64 * 1024];
      mid.uploader.streams.map = streams_mid;
      mid.uploader.streams.capacity = sizeof(streams_mid);
      tail_c.uploader.streams.map = streams_tc;
      tail_c.uploader.streams.capacity = sizeof(streams_tc);
      ts_cb.uploader.streams.map = streams_ts;
      ts_cb.uploader.streams.capacity = sizeof(streams_ts);

      struct hk_cs *cs_mid = record_render(&mid);
      struct hk_cs *cs_tc = record_render(&tail_c);
      cs_mid->tib.nr_samples = cs_tc->tib.nr_samples = 1;
      cs_mid->cr.width = cs_tc->cr.width = 3216;
      cs_mid->cr.height = cs_tc->cr.height = 2080;
      /* Detach streams and reset sync so hk_render_pack_begin() sees a clean
       * head for each sub-case below; destroy cs_mid/cs_tc explicitly at end. */
      list_del(&cs_mid->node);
      list_del(&cs_tc->node);
      hk_sync_reset(&mid);
      hk_sync_reset(&tail_c);

      /* Bare CDM timestamp carrier for timestamp-only middle CB. */
      struct hk_cs *cs_ts = hk_cmd_buffer_get_cs(&ts_cb, true /* compute */);
      assert(cs_ts);
      cs_ts->timestamp.end.handle = 1;
      cs_ts->sync.kind = HK_SYNC_STAMP;
      ts_cb.current_cs.cs = NULL;

      /* (a) 3-CB head COLOR_OUT[0] -> EARLY_Z[0] -> CB C EARLY_Z[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_note_barrier(&mid, &col_to_ez_dep);
      hk_render_pack_begin(&mid, &next_rp);
      assert(mid.render_pack.head);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &ez_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);
      assert(tail_c.render_pack.head);

      struct hk_render_pack_run_state r;
      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      const char *why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (b) Timestamp-only middle CB COLOR_OUT[0] -> EARLY_Z[0] -> CB C EARLY_Z[0] -> FS */
      hk_render_pack_reset(&ts_cb.render_pack);
      ts_cb.render_pack.head_open = true;
      hk_render_pack_note_barrier(&ts_cb, &col_to_ez_dep);
      assert(hk_render_pack_is_timestamp_only_cb(&ts_cb, NULL));

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      hk_render_pack_run_note_tail(&r, &cmd_a);
      assert(hk_render_pack_ts_cb_compatible(&ts_cb,
                                             &tail_c.render_pack.head_pass, &r));
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      why = hk_render_pack_boundary(&r, &cmd_a, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (c) 3-CB head unrelated local image COLOR_OUT[0] -> COMPUTE[0] ->
       * CB C (COMPUTE | VERTEX)[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_note_barrier(&mid, &unrelated_to_cs_dep);
      hk_render_pack_begin(&mid, &next_rp);
      assert(mid.render_pack.head);
      assert(mid.render_pack.head_chain_count == 1);
      assert(!mid.render_pack.head_chain[0].promotes);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &cs_vs_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (d) Timestamp-only middle CB unrelated local image COLOR_OUT[0] ->
       * COMPUTE[0] -> CB C (COMPUTE | VERTEX)[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&ts_cb.render_pack);
      ts_cb.render_pack.head_open = true;
      hk_render_pack_note_barrier(&ts_cb, &unrelated_to_cs_dep);
      assert(hk_render_pack_is_timestamp_only_cb(&ts_cb, NULL));

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      hk_render_pack_run_note_tail(&r, &cmd_a);
      assert(hk_render_pack_ts_cb_compatible(&ts_cb,
                                             &tail_c.render_pack.head_pass, &r));
      assert(!r.att_available);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0);
      why = hk_render_pack_boundary(&r, &cmd_a, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (e) 3-CB Dj tail local bridge: CB B tail COLOR_OUT[0] -> EARLY_Z[0]
       * (with B.tail_att_local_avail_stages == 0) -> CB C EARLY_Z[0] -> FS */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail_open = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      hk_render_pack_note_barrier(&mid, &col_to_ez_dep);
      assert(mid.render_pack.tail_att_local_avail_stages == 0);
      assert(mid.render_pack.tail_chain.count == 1);
      mid.render_pack.tail = true;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_note_barrier(&tail_c, &ez_to_fs_dep);
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      /* (f) 3-CB Dj intra-CB local bridge: CB B intra-CB COLOR_OUT[0] ->
       * EARLY_Z[0] (with cs_mid->m5_att_local_avail_stages == 0) -> CB C
       * EARLY_Z[0] -> FS[SHADER_READ] */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      mid.render_pack.terminate = fake_term;
      hk_pass_merge_chain_reset(&cs_mid->m5_chain);
      cs_mid->m5_att_local_avail_stages = 0;
      hk_pass_merge_chain_add(&cs_mid->m5_chain,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                              false);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      assert((r.att_local_avail_stages &
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));
      hk_pass_merge_chain_reset(&cs_mid->m5_chain);

      /* (g) 3-CB tail vis-chain bridge: CB B tail COLOR_OUT[0] ->
       * FS[SHADER_READ] -> CB C (no head barrier) MUST promote and refuse! */
      hk_render_pack_reset(&mid.render_pack);
      mid.render_pack.head_open = true;
      hk_render_pack_begin(&mid, &next_rp);
      mid.render_pack.tail_open = true;
      mid.render_pack.tail_pass = cmd_a.render_pack.tail_pass;
      hk_render_pack_note_barrier(&mid, &chain_dep);
      assert(mid.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(!mid.render_pack.tail_att_available);
      assert(mid.render_pack.tail_att_not_visible);
      mid.render_pack.tail = true;
      mid.render_pack.terminate = fake_term;

      hk_render_pack_reset(&tail_c.render_pack);
      tail_c.render_pack.head_open = true;
      hk_render_pack_begin(&tail_c, &next_rp);

      hk_render_pack_run_start(&r, &cmd_a, cs_a);
      assert(hk_render_pack_boundary(&r, &cmd_a, &mid, cs_mid, cs_a) == NULL);
      hk_render_pack_run_join(&r, &cmd_a, &mid, cs_mid);
      why = hk_render_pack_boundary(&r, &mid, &tail_c, cs_tc, cs_a);
      assert(why && !strcmp(why, "ordered with an aliasable image"));

      hk_cs_destroy(cs_mid);
      hk_cs_destroy(cs_tc);
      struct hk_cmd_buffer *extra_cbs[] = {&mid, &tail_c, &ts_cb};
      for (unsigned i = 0; i < ARRAY_SIZE(extra_cbs); ++i) {
         list_for_each_entry_safe(struct hk_cs, cs,
                                  &extra_cbs[i]->control_streams, node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&extra_cbs[i]->sync_pass_records);
         util_dynarray_fini(&extra_cbs[i]->render_pack_undef_alias_va);
         util_dynarray_fini(&extra_cbs[i]->render_pack_undef_alias_images);
      }
   }

   struct hk_cmd_buffer *cbs[] = {&cmd, &cmd_a, &cmd_b, &cmd_c};
   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i) {
      if (cbs[i]->m5_pushed_images)
         _mesa_set_destroy(cbs[i]->m5_pushed_images, NULL);
      list_for_each_entry_safe(struct hk_cs, cs, &cbs[i]->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cbs[i]->sync_pass_records);
      util_dynarray_fini(&cbs[i]->render_pack_undef_alias_va);
      util_dynarray_fini(&cbs[i]->render_pack_undef_alias_images);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
}

static void
test_disjoint_multi_clear_accumulation(void)
{
   struct hk_physical_device pdev = {0};
   pdev.queue_family_count = 1;
   pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;

   struct hk_device dev = {0};
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17P;
   struct agx_precompiled_shader dummy_fill = {0};
   dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &dummy_fill;

   struct hk_cmd_pool pool = {0};
   pool.vk.queue_family_index = 0;
   list_inithead(&pool.free_cs);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &dev.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.pool = &pool.vk;
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd.control_streams);
   static uint8_t main_buf[256 * 1024];
   static uint8_t stream_buf[1024 * 1024];
   cmd.uploader.main.map = main_buf;
   cmd.uploader.main.capacity = sizeof(main_buf);
   cmd.uploader.streams.map = stream_buf;
   cmd.uploader.streams.capacity = sizeof(stream_buf);
   cmd.render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd.render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd.render_pack);

   struct hk_device_memory local_mem = {0};

   /* 5 disjoint 3216x2080 placed ALIAS_BIT GBuffer RTs (SceneColor + GBufferA..D). */
   struct hk_image gbuf[5];
   struct hk_image_view gbuf_views[5];
   VkClearValue clear_vals[5];
   for (unsigned i = 0; i < 5; ++i) {
      gbuf[i] = make_clear_test_image(
         &local_mem, 0x10000000ULL + (uint64_t)i * 0x4000000ULL, 0x3000000ULL,
         3216, 2080, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
      gbuf_views[i] = make_clear_test_view(
         &gbuf[i], VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
      clear_vals[i] = (VkClearValue){
         .color = {.float32 = {0.1f * (float)(i + 1), 0.2f, 0.3f, 1.0f}},
      };
   }

   const VkMemoryBarrier2 tiler_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo tiler_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &tiler_bar,
   };

   /* 1. Five consecutive disjoint ClearRTV passes accumulate into
    * deferred_clear[0..4] across hk_flush_deferred_clears_for_render and
    * intervening tiler_renderpass_barriers, then ALL 5 absorb directly into
    * BasePass's LOAD_OP_CLEAR with 0 remaining standalone clear streams! */
   struct hk_cs *clear_cs[5];
   for (unsigned i = 0; i < 5; ++i) {
      VkRenderingAttachmentInfo clear_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&gbuf_views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = clear_vals[i],
      };
      VkRenderingInfo clear_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &clear_att,
      };
      VkRenderingInfo copy;
      VkRenderingAttachmentInfo copy_col[HK_MAX_RTS], copy_z, copy_s;
      const VkRenderingInfo *taken = hk_take_deferred_clears(
         &cmd, &clear_rp, &copy, copy_col, &copy_z, &copy_s);
      assert(taken == &clear_rp);
      hk_flush_deferred_clears_for_render(&cmd, taken);
      assert(cmd.state.deferred_clear_count == i);

      clear_cs[i] = record_render(&cmd);
      clear_cs[i]->g17p_pass_ends = true;
      clear_cs[i]->cr.width = 3216;
      clear_cs[i]->cr.height = 2080;
      clear_cs[i]->tib.nr_samples = 1;
      if (i > 0)
         clear_cs[i]->sync.dep[HK_SYNC_VDM].cut = clear_cs[i - 1];
      cmd.current_cs.gfx = clear_cs[i];
      cmd.sync.pass_vdm = clear_cs[i];
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {3216, 2080}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &gbuf_views[i],
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      memcpy(cmd.state.gfx.render.color_att[0].clear_colour,
             clear_vals[i].color.uint32, sizeof(clear_vals[i].color.uint32));

      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == i + 1);
      assert(cmd.state.deferred_clear[i].vdm_cs == clear_cs[i]);

      assert(!hk_deferred_clear_barrier_flushes(&cmd, &tiler_dep));
      hk_deferred_clear_note_barrier(&cmd, &tiler_dep);
      assert(!cmd.state.deferred_clear[i].non_att_visible);
   }

   /* Verify BasePass (5 RTs LOAD_OP_LOAD) absorbs ALL 5 clears and drops all 5
    * empty VDM streams cleanly! */
   VkRenderingAttachmentInfo base_atts[5];
   for (unsigned i = 0; i < 5; ++i) {
      base_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&gbuf_views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo base_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layerCount = 1,
      .colorAttachmentCount = 5,
      .pColorAttachments = base_atts,
   };
   VkRenderingInfo base_copy;
   VkRenderingAttachmentInfo base_copy_col[HK_MAX_RTS], base_copy_z, base_copy_s;
   const VkRenderingInfo *taken = hk_take_deferred_clears(
      &cmd, &base_rp, &base_copy, base_copy_col, &base_copy_z, &base_copy_s);
   assert(taken == &base_copy);
   for (unsigned i = 0; i < 5; ++i) {
      assert(taken->pColorAttachments[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
      assert(taken->pColorAttachments[i].clearValue.color.float32[0] ==
             clear_vals[i].color.float32[0]);
   }
   assert(cmd.state.deferred_clear_count == 0);
   assert(list_is_empty(&cmd.control_streams));

   /* 2. Dropping an earlier deferred VDM (cs0) while cs1 remains deferred with
    * gfx_dep[VDM].cut == cs0 MUST update cs1's gfx_dep[VDM].cut cleanly (no
    * dangling pointer to recycled cs0). */
   struct hk_cs *cs0 = record_render(&cmd);
   cs0->g17p_pass_ends = true;
   cs0->cr.width = 3216;
   cs0->cr.height = 2080;
   cs0->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs0;
   cmd.sync.pass_vdm = cs0;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &gbuf_views[0],
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;

   struct hk_cs *cs1 = record_render(&cmd);
   cs1->g17p_pass_ends = true;
   cs1->cr.width = 3216;
   cs1->cr.height = 2080;
   cs1->tib.nr_samples = 1;
   cs1->sync.dep[HK_SYNC_VDM].cut = cs0;
   cmd.current_cs.gfx = cs1;
   cmd.sync.pass_vdm = cs1;
   cmd.state.gfx.render.color_att[0].iview = &gbuf_views[1];
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 2);
   assert(cmd.state.deferred_clear[1].gfx_dep[HK_SYNC_VDM].cut == cs0);

   /* Absorb only gbuf[0] -> drops cs0 and clears dangling cut on gbuf[1]. */
   VkRenderingInfo only0_rp = base_rp;
   only0_rp.colorAttachmentCount = 1;
   only0_rp.pColorAttachments = &base_atts[0];
   taken = hk_take_deferred_clears(&cmd, &only0_rp, &base_copy, base_copy_col,
                                   &base_copy_z, &base_copy_s);
   assert(taken == &base_copy);
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &gbuf[1]);
   assert(cmd.state.deferred_clear[0].gfx_dep[HK_SYNC_VDM].cut == NULL);

   /* 3. Mid-pass flush invariant: while sync.in_pass == true, flushing
    * deferred clears keeps vdm_cs in control_streams (zero CDM fills mid-pass). */
   cmd.sync.in_pass = true;
   hk_flush_deferred_clears(&cmd);
   cmd.sync.in_pass = false;
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs1);
   list_del(&cs1->node);
   hk_cs_destroy(cs1);
   hk_sync_reset(&cmd);

   /* 4. Disjoint ClearRTV(A) -> VkImageMemoryBarrier2(A: COLOR_W -> FS/SHADER_READ)
    * -> Render(B): MUST flush A BEFORE Render(B) (both ALIAS_BIT and non-ALIAS_BIT,
    * plus WAW barrier with dstAccessMask == 0)! */
   struct hk_image non_alias_a = make_clear_test_image(
      &local_mem, 0x50000000, 0x1000000, 512, 512,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1, 1);
   struct hk_image_view non_alias_a_view = make_clear_test_view(
      &non_alias_a, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* 4a: Non-ALIAS_BIT RAW barrier marks non_att_visible -> flushes on Render(B). */
   struct hk_cs *cs_a = record_render(&cmd);
   cs_a->g17p_pass_ends = true;
   cs_a->cr.width = 512;
   cs_a->cr.height = 512;
   cs_a->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_a;
   cmd.sync.pass_vdm = cs_a;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {512, 512}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &non_alias_a_view,
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkImageMemoryBarrier2 read_a_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&non_alias_a),
   };
   const VkDependencyInfo read_a_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &read_a_bar,
   };
   assert(!hk_deferred_clear_barrier_flushes(&cmd, &read_a_dep));
   hk_deferred_clear_note_barrier(&cmd, &read_a_dep);
   assert(cmd.state.deferred_clear[0].non_att_visible);

   VkRenderingInfo render_b_rp = base_rp;
   render_b_rp.colorAttachmentCount = 1;
   render_b_rp.pColorAttachments = &base_atts[1];
   hk_flush_deferred_clears_for_render(&cmd, &render_b_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_a);
   list_del(&cs_a->node);
   hk_cs_destroy(cs_a);
   hk_sync_reset(&cmd);

   /* 4b: ALIAS_BIT WAW barrier (dstStage=FS, dstAccess=0) marks non_att_visible
    * and flushes BEFORE disjoint Render(B). */
   struct hk_cs *cs_waw = record_render(&cmd);
   cs_waw->g17p_pass_ends = true;
   cs_waw->cr.width = 3216;
   cs_waw->cr.height = 2080;
   cs_waw->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_waw;
   cmd.sync.pass_vdm = cs_waw;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {3216, 2080}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &gbuf_views[0],
         .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;

   VkImageMemoryBarrier2 waw_bar = read_a_bar;
   waw_bar.image = hk_image_to_handle(&gbuf[0]);
   waw_bar.dstAccessMask = 0;
   waw_bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   waw_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
   const VkDependencyInfo waw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &waw_bar,
   };
   hk_deferred_clear_note_barrier(&cmd, &waw_dep);
   assert(cmd.state.deferred_clear[0].non_att_visible);
   hk_flush_deferred_clears_for_render(&cmd, &render_b_rp);
   assert(cmd.state.deferred_clear_count == 0);
   list_del(&cs_waw->node);
   hk_cs_destroy(cs_waw);
   hk_sync_reset(&cmd);

   /* 5. Overlapping VA alias between ClearRTV(A) and Render(B) MUST flush A
    * BEFORE Render(B) (zero alias race)! */
   struct hk_image alias_of_0 = make_clear_test_image(
      &local_mem, 0x11000000ULL, 0x1000000ULL, 1024, 1024,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_CREATE_ALIAS_BIT, 1, 1);
   struct hk_image_view alias_of_0_view = make_clear_test_view(
      &alias_of_0, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   struct hk_cs *cs_alias = record_render(&cmd);
   cs_alias->g17p_pass_ends = true;
   cs_alias->cr.width = 3216;
   cs_alias->cr.height = 2080;
   cs_alias->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_alias;
   cmd.sync.pass_vdm = cs_alias;
   cmd.state.gfx.render.color_att[0].iview = &gbuf_views[0];
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkRenderingAttachmentInfo alias_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&alias_of_0_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo alias_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {1024, 1024}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &alias_att,
   };
   hk_flush_deferred_clears_for_render(&cmd, &alias_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_alias);
   list_del(&cs_alias->node);
   hk_cs_destroy(cs_alias);
   hk_sync_reset(&cmd);

   /* 6. Two images X and Z sharing overlapping VkDeviceMemory WITHOUT
    * VK_IMAGE_CREATE_ALIAS_BIT (legal transient render-graph aliasing):
    *   Case A: ClearRTV(X) -> Render(Z) MUST flush X BEFORE Render(Z) (never
    *     reordered after Z), and a barrier on Z marks X non_att_visible.
    *   Case B: ClearRTV(X) -> ClearRTV(Z) MUST NOT overlap in one
    *     AGX_BARRIER_OVERLAP CDM stream without a barrier. */
   struct hk_image non_alias_x = make_clear_test_image(
      &local_mem, 0x60000000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image_view non_alias_x_view = make_clear_test_view(
      &non_alias_x, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
   struct hk_image non_alias_z = make_clear_test_image(
      &local_mem, 0x60800000ULL, 0x1000000ULL, 512, 512,
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, 1,
      1);
   struct hk_image_view non_alias_z_view = make_clear_test_view(
      &non_alias_z, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);

   /* Case A: ClearRTV(X) -> Render(Z) flushes X before Render(Z). */
   struct hk_cs *cs_x = record_render(&cmd);
   cs_x->g17p_pass_ends = true;
   cs_x->cr.width = 512;
   cs_x->cr.height = 512;
   cs_x->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_x;
   cmd.sync.pass_vdm = cs_x;
   cmd.state.gfx.render = (struct hk_rendering_state){
      .area = {.offset = {0, 0}, .extent = {512, 512}},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {
         .iview = &non_alias_x_view,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .clear = true,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      },
   };
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   /* Barrier on non-ALIAS overlapping Z must mark X non_att_visible. */
   VkImageMemoryBarrier2 bar_z = read_a_bar;
   bar_z.image = hk_image_to_handle(&non_alias_z);
   const VkDependencyInfo dep_z = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar_z,
   };
   assert(hk_deferred_clear_note_barrier(&cmd, &dep_z));
   assert(cmd.state.deferred_clear[0].non_att_visible);
   cmd.state.deferred_clear[0].non_att_visible = false;

   /* Even without a barrier, Render(Z) must detect VA overlap and flush X! */
   VkRenderingAttachmentInfo z_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&non_alias_z_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo z_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &z_att,
   };
   hk_flush_deferred_clears_for_render(&cmd, &z_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_x);
   list_del(&cs_x->node);
   hk_cs_destroy(cs_x);
   hk_sync_reset(&cmd);

   /* Case B1: ClearRTV(X) -> ClearRTV(Z) via render pass flushes X before Z. */
   struct hk_cs *cs_x2 = record_render(&cmd);
   cs_x2->g17p_pass_ends = true;
   cs_x2->cr.width = 512;
   cs_x2->cr.height = 512;
   cs_x2->tib.nr_samples = 1;
   cmd.current_cs.gfx = cs_x2;
   cmd.sync.pass_vdm = cs_x2;
   cmd.state.gfx.render.color_att[0].iview = &non_alias_x_view;
   assert(!hk_optimize_empty_vdm(&cmd));
   cmd.current_cs.gfx = NULL;
   assert(cmd.state.deferred_clear_count == 1);

   VkRenderingAttachmentInfo clear_z_att = z_att;
   clear_z_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   VkRenderingInfo clear_z_rp = z_rp;
   clear_z_rp.pColorAttachments = &clear_z_att;
   hk_flush_deferred_clears_for_render(&cmd, &clear_z_rp);
   assert(cmd.state.deferred_clear_count == 0);
   assert(!list_is_empty(&cmd.control_streams));
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == cs_x2);
   list_del(&cs_x2->node);
   hk_cs_destroy(cs_x2);
   hk_sync_reset(&cmd);

   /* Case B2: Defense-in-depth CDM batch overlap check: flushing two from_gfx
    * deferred clears on non-ALIAS overlapping X and Z MUST split into 2
    * separate CDM streams (never batched into one AGX_BARRIER_OVERLAP CDM). */
   cmd.state.deferred_clear[0] = (struct hk_deferred_clear){
      .image = &non_alias_x,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .from_gfx = true,
   };
   cmd.state.deferred_clear[1] = (struct hk_deferred_clear){
      .image = &non_alias_z,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .from_gfx = true,
   };
   cmd.state.deferred_clear_count = 2;
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);
   unsigned cdm_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd.control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         assert(cs->stats.cmds == 1);
         cdm_count++;
      }
   }
   assert(cdm_count == 2);

   /* Case B3: hk_defer_clear(X) -> hk_defer_clear(Z) (non-ALIAS overlapping)
    * flushes X before deferring Z. */
   const VkImageSubresourceRange full_color_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   assert(hk_defer_clear(&cmd, &non_alias_x, VK_IMAGE_ASPECT_COLOR_BIT,
                         &clear_vals[0], 1, &full_color_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(hk_defer_clear(&cmd, &non_alias_z, VK_IMAGE_ASPECT_COLOR_BIT,
                         &clear_vals[1], 1, &full_color_range));
   assert(cmd.state.deferred_clear_count == 1);
   assert(cmd.state.deferred_clear[0].image == &non_alias_z);
   hk_flush_deferred_clears(&cmd);
   assert(cmd.state.deferred_clear_count == 0);

   /* 8. Blocker 3a: Deferred clear on non-ALIAS_BIT image marked
    * non_att_visible (e.g. via VkMemoryBarrier2 COLOR_OUT[COL_W] ->
    * VERTEX_SHADER[SHADER_READ]) followed by a pass binding that image in
    * COLOR_ATTACHMENT_OPTIMAL (LOAD_OP_LOAD or LOAD_OP_CLEAR) MUST NOT drop
    * the kept VDM clear before DRAM (an aliasing VkBuffer on the same
    * VkDeviceMemory may read it in the next pass). */
   {
      list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_sync_reset(&cmd);

      struct hk_cs *cs_nv = record_render(&cmd);
      cs_nv->g17p_pass_ends = true;
      cs_nv->cr.width = 512;
      cs_nv->cr.height = 512;
      cs_nv->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs_nv;
      cmd.sync.pass_vdm = cs_nv;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {512, 512}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &non_alias_a_view,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);

      const VkMemoryBarrier2 vs_read_bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo vs_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &vs_read_bar,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &vs_read_dep));
      assert(hk_deferred_clear_note_barrier(&cmd, &vs_read_dep));
      assert(cmd.state.deferred_clear[0].non_att_visible);

      /* Next pass binds non_alias_a in COLOR_ATTACHMENT_OPTIMAL with
       * LOAD_OP_LOAD: hk_take_deferred_clears MUST require fill (keep entry &
       * vdm_cs in control_streams), and hk_flush_deferred_clears_for_render
       * commits cs_nv to DRAM before the pass. */
      VkRenderingAttachmentInfo na_load_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&non_alias_a_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo na_load_rp = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {.offset = {0, 0}, .extent = {512, 512}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &na_load_att,
      };
      VkRenderingInfo nv_copy;
      VkRenderingAttachmentInfo nv_col[HK_MAX_RTS], nv_z, nv_s;
      const VkRenderingInfo *nv_taken = hk_take_deferred_clears(
         &cmd, &na_load_rp, &nv_copy, nv_col, &nv_z, &nv_s);
      assert(nv_taken == &nv_copy);
      assert(nv_taken->pColorAttachments[0].loadOp ==
             VK_ATTACHMENT_LOAD_OP_CLEAR);
      /* Entry MUST remain pending (fill=true) and cs_nv MUST NOT be dropped! */
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);
      assert(!list_is_empty(&cmd.control_streams));
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
             cs_nv);

      /* Same with LOAD_OP_CLEAR: MUST NOT overwrite/drop the visible clear! */
      VkRenderingAttachmentInfo na_clr_att = na_load_att;
      na_clr_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo na_clr_rp = na_load_rp;
      na_clr_rp.pColorAttachments = &na_clr_att;
      assert(hk_take_deferred_clears(&cmd, &na_clr_rp, &nv_copy, nv_col, &nv_z,
                                     &nv_s) == &na_clr_rp);
      assert(cmd.state.deferred_clear_count == 1);
      assert(cmd.state.deferred_clear[0].vdm_cs == cs_nv);

      /* Also verify the clear-only VDM pass-merge gate refuses an exposed
       * (non_att_visible) clear so hk_CmdBeginRendering() cannot bypass it. */
      assert(hk_deferred_clears_owned_by_vdm(&cmd, cs_nv));
      assert(!hk_deferred_clears_owned_by_vdm_unexposed(&cmd, cs_nv));

      hk_flush_deferred_clears_for_render(&cmd, &na_load_rp);
      assert(cmd.state.deferred_clear_count == 0);
      assert(!list_is_empty(&cmd.control_streams));
      assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) ==
             cs_nv);
      list_del(&cs_nv->node);
      hk_cs_destroy(cs_nv);
      hk_sync_reset(&cmd);
   }

   /* 9. Blocker 3b: VkBufferMemoryBarrier2 uses exact buffer-to-image VA
    * overlap (without requiring VK_IMAGE_CREATE_ALIAS_BIT), failing closed on
    * sparse/unbound buffers, while a non-overlapping buffer on the same
    * VkDeviceMemory does NOT falsely flush or mark non_att_visible. */
   {
      struct hk_cs *cs_buf = record_render(&cmd);
      cs_buf->g17p_pass_ends = true;
      cs_buf->cr.width = 512;
      cs_buf->cr.height = 512;
      cs_buf->tib.nr_samples = 1;
      cmd.current_cs.gfx = cs_buf;
      cmd.sync.pass_vdm = cs_buf;
      cmd.state.gfx.render = (struct hk_rendering_state){
         .area = {.offset = {0, 0}, .extent = {512, 512}},
         .layer_count = 1,
         .color_att_count = 1,
         .color_att[0] = {
            .iview = &non_alias_a_view,
            .vk_format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .clear = true,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      assert(!hk_optimize_empty_vdm(&cmd));
      cmd.current_cs.gfx = NULL;
      assert(cmd.state.deferred_clear_count == 1);

      /* non_alias_a occupies [0x50000000, 0x51000000). */
      struct hk_buffer buf_disjoint = {0};
      buf_disjoint.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_disjoint.vk.device_address = 0x51000000ULL;
      buf_disjoint.vk.size = 0x100000ULL;

      struct hk_buffer buf_overlap = {0};
      buf_overlap.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_overlap.vk.device_address = 0x50800000ULL;
      buf_overlap.vk.size = 0x100000ULL;

      struct hk_buffer buf_unbound = {0};
      buf_unbound.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf_unbound.vk.device_address = 0;
      buf_unbound.vk.size = 0x100000ULL;

      /* Non-overlapping buffer on same memory: MUST NOT flush or mark! */
      VkBufferMemoryBarrier2 b_disj = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = hk_buffer_to_handle(&buf_disjoint),
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
      const VkDependencyInfo dep_disj = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_disj,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &dep_disj));
      assert(!hk_deferred_clear_note_barrier(&cmd, &dep_disj));
      assert(!cmd.state.deferred_clear[0].non_att_visible);

      /* Overlapping buffer on non-ALIAS_BIT image: MUST flush AND mark! */
      VkBufferMemoryBarrier2 b_ov = b_disj;
      b_ov.buffer = hk_buffer_to_handle(&buf_overlap);
      const VkDependencyInfo dep_ov = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_ov,
      };
      assert(hk_deferred_clear_barrier_flushes(&cmd, &dep_ov));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_ov));
      assert(cmd.state.deferred_clear[0].non_att_visible);
      cmd.state.deferred_clear[0].non_att_visible = false;

      /* Overlapping buffer WAW barrier (dstAccessMask == 0): doesn't immediate-
       * flush, DOES mark non_att_visible so next pass commits to DRAM! */
      VkBufferMemoryBarrier2 b_ov_waw = b_ov;
      b_ov_waw.dstAccessMask = 0;
      const VkDependencyInfo dep_ov_waw = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_ov_waw,
      };
      assert(!hk_deferred_clear_barrier_flushes(&cmd, &dep_ov_waw));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_ov_waw));
      assert(cmd.state.deferred_clear[0].non_att_visible);
      cmd.state.deferred_clear[0].non_att_visible = false;

      /* Unbound buffer (device_address == 0): MUST fail closed! */
      VkBufferMemoryBarrier2 b_unk = b_disj;
      b_unk.buffer = hk_buffer_to_handle(&buf_unbound);
      const VkDependencyInfo dep_unk = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &b_unk,
      };
      assert(hk_deferred_clear_barrier_flushes(&cmd, &dep_unk));
      assert(hk_deferred_clear_note_barrier(&cmd, &dep_unk));

      cmd.state.deferred_clear_count = 0;
      list_del(&cs_buf->node);
      hk_cs_destroy(cs_buf);
      hk_sync_reset(&cmd);
   }

   list_for_each_entry_safe(struct hk_cs, cs, &cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&cmd.sync_pass_records);
   util_dynarray_fini(&cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&cmd.render_pack_undef_alias_images);
}

int
main(void)
{
   test_query_after_clear(false, false);
   test_query_after_clear(true, false);
   test_query_after_clear(false, true);
   test_pending_timestamp_before_query_reset(false);
   test_pending_timestamp_before_query_reset(true);
   test_g18g_deferred_clear_and_empty_render();
   test_rphead_large_undef_alias_batch();
   test_empty_clear_pass_folding();
   test_pass_merge_clear_only_vdm_integration();
   test_local_att_narrowing_and_chaining();
   test_disjoint_multi_clear_accumulation();
   return 0;
}
