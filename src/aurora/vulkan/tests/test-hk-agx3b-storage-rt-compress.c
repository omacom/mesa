/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_pbe_agx3_core.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"

struct mock_device {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device *dev;
   uint8_t sampled_heap[64 * 32];
};

static void
mock_device_init(struct mock_device *m, enum agx_chip chip)
{
   memset(m, 0, sizeof(*m));
   m->dev = calloc(1, sizeof(*m->dev));
   assert(m->dev);

   vk_object_base_init(NULL, &m->instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   m->instance.vk.base.client_visible = true;
   list_inithead(&m->instance.vk.debug_utils.callbacks);
   list_inithead(&m->instance.vk.debug_report.callbacks);

   m->pdev.vk.instance = &m->instance.vk;
   m->pdev.dev.chip = chip;

   m->dev->vk.physical = &m->pdev.vk;
   m->dev->vk.alloc = *vk_default_allocator();
   m->dev->dev.chip = chip;
   vk_object_base_init(&m->dev->vk, &m->dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   hk_g17p_storage_decomp_device_init(m->dev, chip);

   /* Minimal in-memory sampled_images descriptor table for hk_CreateImageView. */
   const uint32_t heap_entries = 64;
   simple_mtx_init(&m->dev->sampled_images.mutex, mtx_plain);
   m->dev->sampled_images.desc_size = 32;
   m->dev->sampled_images.alloc = heap_entries;
   m->dev->sampled_images.max_alloc = heap_entries;
   m->dev->sampled_images.next_desc = 1;
   m->dev->sampled_images.map = m->sampled_heap;
   m->dev->sampled_images.available.word_count =
      DIV_ROUND_UP(heap_entries, 64u);
   m->dev->sampled_images.available.words =
      calloc(m->dev->sampled_images.available.word_count,
             sizeof(*m->dev->sampled_images.available.words));
   assert(m->dev->sampled_images.available.words);
}

static void
mock_device_finish(struct mock_device *m)
{
   free(m->dev->sampled_images.available.words);
   free(m->dev->sampled_images.replay.words);
   simple_mtx_destroy(&m->dev->sampled_images.mutex);

   hk_g17p_storage_decomp_device_finish(m->dev);
   vk_object_base_finish(&m->dev->vk.base);
   vk_object_base_finish(&m->instance.vk.base);
   free(m->dev);
}

static VkImageCreateInfo
base_storage_rt_info(VkFormat format)
{
   return (VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { 256, 256, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
}

static void
test_admission_rules(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   /* Core 1-8 BPP colour formats admitted with COLOR_ATTACHMENT | STORAGE. */
   const VkFormat admitted_fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16G16B16A16_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R16G16_SFLOAT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R32_UINT,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_UINT,
      VK_FORMAT_R8_SRGB,
      VK_FORMAT_B8G8R8A8_UINT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(admitted_fmts); ++i) {
      VkImageCreateInfo ci = base_storage_rt_info(admitted_fmts[i]);
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      assert(hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G16G, 0, &ci));
      /* Pure non-storage policy remains untouched. */
      assert(!hk_hal200_compression_eligible(AGX_CHIP_G17P, 0, 0, &ci, 0));
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17S, 0, &ci));
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G14G, 0, &ci));

      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);
      assert(!img->planes[0].layout.writeable_image);
      hk_DestroyImage(device, img_h, NULL);
   }
   assert(m.dev->g17p_storage_decomp.stats.admitted ==
          ARRAY_SIZE(admitted_fmts));

   /* 2D array + mip chain + EXTENDED_USAGE_BIT + cube-compatible admitted. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.flags =
         VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      ci.mipLevels = 4;
      ci.arrayLayers = 6;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);
      assert(img->planes[0].layout.page_aligned_layers);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Compatible mutable format list admitted; incompatible list rejected. */
   {
      const VkFormat compat_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_SRGB,
      };
      VkImageFormatListCreateInfo fl = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = ARRAY_SIZE(compat_views),
         .pViewFormats = compat_views,
      };
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      ci.flags =
         VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
      ci.pNext = &fl;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);

      const VkFormat incompat_views[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R32_UINT,
      };
      fl.viewFormatCount = ARRAY_SIZE(incompat_views);
      fl.pViewFormats = incompat_views;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Rejected cases: RGB9E5 (store class mismatch), depth, storage-only (even
    * with TRANSFER_DST), sparse, external, MSAA, 3D, feedback loop, host
    * transfer, disjoint, small. */
   const VkImageCreateInfo rejected[] = {
      /* RGB9E5 excluded (EOT stores through R32_UINT class). */
      base_storage_rt_info(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32),
      /* Depth format excluded. */
      base_storage_rt_info(VK_FORMAT_D32_SFLOAT),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rejected); ++i) {
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0,
                                                      &rejected[i]));
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &rejected[i], NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Storage-only with TRANSFER_DST must NOT be falsely admitted even though
    * hk_image_init internally adds COLOR_ATTACHMENT_BIT for transfer dst. */
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }

   /* Flags / usage / shape exclusions (including VK_IMAGE_CREATE_ALIAS_BIT). */
   for (unsigned k = 0; k < 10; ++k) {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
      VkExternalMemoryImageCreateInfo ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      switch (k) {
      case 0: ci.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT; break;
      case 1: ci.flags |= VK_IMAGE_CREATE_DISJOINT_BIT; break;
      case 2: ci.pNext = &ext; break;
      case 3: ci.samples = VK_SAMPLE_COUNT_4_BIT; break;
      case 4: ci.imageType = VK_IMAGE_TYPE_3D; ci.extent.depth = 4; break;
      case 5: ci.usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT; break;
      case 6: ci.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT; break;
      case 7: ci.extent.width = 8; ci.extent.height = 8; break;
      case 8: ci.tiling = VK_IMAGE_TILING_LINEAR; break;
      case 9: ci.flags |= VK_IMAGE_CREATE_ALIAS_BIT; break;
      }
      assert(!hk_g17p_storage_rt_compression_eligible(AGX_CHIP_G17P, 0, &ci));
      if (k != 0) { /* skip sparse VMA alloc on mock device */
         VkImage img_h = VK_NULL_HANDLE;
         assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
         assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
         assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
         hk_DestroyImage(device, img_h, NULL);
      }
   }

   /* AGX_DBG_NOCOMPRESS disables admission. */
   m.dev->dev.debug |= AGX_DBG_NOCOMPRESS;
   {
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      assert(!hk_image_from_handle(img_h)->g17p_storage_decomp);
      assert(!hk_image_from_handle(img_h)->planes[0].layout.compressed);
      hk_DestroyImage(device, img_h, NULL);
   }
   m.dev->dev.debug &= ~AGX_DBG_NOCOMPRESS;

   mock_device_finish(&m);
}

static void
test_descriptor_packing(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   const VkFormat fmts[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R32_UINT,
   };

   for (unsigned f = 0; f < ARRAY_SIZE(fmts); ++f) {
      VkImageCreateInfo ci = base_storage_rt_info(fmts[f]);
      ci.usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(img->g17p_storage_decomp);
      assert(img->planes[0].layout.compressed);

      const uint64_t base_addr = UINT64_C(0x4000100000);
      img->planes[0].addr = base_addr;
      const uint64_t meta_addr =
         base_addr + img->planes[0].layout.metadata_offset_B;

      /* Application view: storage descriptors MUST be uncompressed (with valid
       * atomic_sw sideband), while SAMPLED / INPUT / BG / EOT stay compressed. */
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmts[f],
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
      };
      VkImageView view_h = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
      struct hk_image_view *view = hk_image_view_from_handle(view_h);

      agx_unpack(NULL, &view->planes[0].sampled, TEXTURE_GEN9, sampled_tex);
      assert(sampled_tex.compressed);
      assert(sampled_tex.extended);
      assert(sampled_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].background, TEXTURE_GEN9, bg_tex);
      assert(bg_tex.compressed);
      assert(bg_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].ia, TEXTURE_GEN9, ia_tex);
      assert(ia_tex.compressed);
      assert(ia_tex.acceleration_buffer == meta_addr);

      agx_unpack(NULL, &view->planes[0].ro_storage, TEXTURE_GEN9, ro_tex);
      assert(!ro_tex.compressed);
      assert(!ro_tex.extended);

      assert(view->planes[0].eot_pbe_valid);
      struct agx_pbe_agx3_2d_fields pbe_fields;
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].eot.opaque,
                                    sizeof(view->planes[0].eot.opaque),
                                    &pbe_fields));
      assert(pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == meta_addr);

      assert(view->planes[0].storage_pbe_valid);
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].storage.opaque,
                                    sizeof(view->planes[0].storage.opaque),
                                    &pbe_fields));
      assert(!pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == 0);
      assert(view->planes[0].storage_atomic_sw != 0);

      hk_DestroyImageView(device, view_h, NULL);

      /* Driver-internal storage view (block upload / block mip blit) MUST keep
       * compressed PBE so internal compressed tile writes remain valid. */
      VkImageViewUsageCreateInfo internal_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      };
      vi.flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA;
      vi.pNext = &internal_usage;
      assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
      view = hk_image_view_from_handle(view_h);
      assert(view->planes[0].storage_pbe_valid);
      assert(agx_pbe_agx3_2d_unpack(9, view->planes[0].storage.opaque,
                                    sizeof(view->planes[0].storage.opaque),
                                    &pbe_fields));
      assert(pbe_fields.compressed);
      assert(pbe_fields.acceleration_buffer == meta_addr);
      hk_DestroyImageView(device, view_h, NULL);

      hk_DestroyImage(device, img_h, NULL);
   }

   mock_device_finish(&m);
}

static VkImageMemoryBarrier2
make_img_barrier(VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                 VkAccessFlags2 dst_access)
{
   return (VkImageMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = dst_access,
      .oldLayout = old_l,
      .newLayout = new_l,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
}

static void
test_barriers_dirty_alias_and_cross_cb(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   struct hk_device_memory mem_tex = {0};
   struct hk_device_memory mem_mixed = {0};
   p_atomic_set(&mem_mixed.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.mipLevels = 4;
   ci.arrayLayers = 2;

   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x5000000000);
   imgA->planes[0].mem = &mem_tex;
   imgB->planes[0].addr = UINT64_C(0x5000000000); /* aliases imgA */
   imgB->planes[0].mem = &mem_tex;
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1. Dirty/clean tracking + partial mip trim. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 3, 0, 2);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));

   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 1, 0, 2);
   assert(hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 1, 2, 0, 2));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *rem = cmd.g17p_storage.dirty.data;
      assert(rem->base_mip == 1 && rem->mip_count == 2);
   }

   /* Re-dirtying mip 0 invalidates clean status and coalesces back to [0..3). */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 2);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, imgA, 0, 1, 0, 2));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *merged = cmd.g17p_storage.dirty.data;
      assert(merged->base_mip == 0 && merged->mip_count == 3);
   }

   /* 2. Barrier classification: RTV->SRV = NONE, unified RTV->SRV = NONE,
    *    RTV->UAV = DECOMPRESS, UAV->UAV (clean) = NONE, UNDEFINED/ZERO = RESET. */
   bool acquire = false;
   VkImageMemoryBarrier2 b_srv = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_srv, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   VkImageMemoryBarrier2 b_unified_srv = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_unified_srv, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   VkDependencyInfo srv_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_unified_srv,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &srv_dep);
   assert(m.dev->g17p_storage_decomp.stats.skipped_srv == 1);

   VkImageMemoryBarrier2 b_uav_explicit = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_2_SHADER_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_explicit, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   VkImageMemoryBarrier2 b_uav_unified = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_unified, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_undef, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_RESET);

   VkImageMemoryBarrier2 b_zero = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_zero, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_RESET);

   /* Queue-family ownership transfer: release = NONE, acquire = DECOMPRESS. */
   VkImageMemoryBarrier2 b_qf = b_uav_unified;
   b_qf.srcQueueFamilyIndex = 0;
   b_qf.dstQueueFamilyIndex = 1;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_qf, 0,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_qf, 1,
                                           &acquire) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);
   assert(acquire);

   /* Once clean, repeated UAV->UAV barrier needs 0 decompresses. */
   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 4, 0, 2);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA,
                                           &b_uav_unified, 0, &acquire) ==
          HK_G17P_STORAGE_BAR_NONE);

   /* 3. ALIAS_BIT VA eviction & buffer-alias flush checks. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 4, 0, 2);

   VkMemoryBarrier2 gmem_write = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo gmem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem_write,
   };
   /* Pure-texture memory heap: no eager buffer-alias flush! */
   assert(!hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));
   /* Mixed buffer+image heap: must flush before buffer write! */
   imgA->planes[0].mem = &mem_mixed;
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));
   imgA->planes[0].mem = &mem_tex;

   /* Transitioning overlapping ALIAS_BIT imgB from UNDEFINED evicts imgA. */
   VkImageMemoryBarrier2 b_alias_undef = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo alias_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_alias_undef,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &alias_dep);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(m.dev->g17p_storage_decomp.stats.alias_evicts == 1);
   assert(cmd.g17p_storage.evict_vas_before_storage.size != 0);

   /* 4. Cross-CB device-level state machine + vkDestroyImage / memory cleanup. */
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* CB1: renders to imgA -> leaves imgA dirty on device. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);

   /* CB2: samples imgA via SRV (no storage shader) -> 0 prep, still dirty. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   /* CB3: storage shader with no explicit image barrier -> prep pops imgA! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   /* CB4 renders to imgA, CB5 has ImageMemoryBarrier2 before storage -> 0 prep. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_clean(&cmd, imgA, 0, 1, 0, 1);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   /* Mixed buffer+image heap: CB6 renders imgA, CB7 writes buffer -> prep pops. */
   imgA->planes[0].mem = &mem_mixed;
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Cross-CB ALIAS VA eviction: CB8 renders imgA, CB9 transitions imgB from
    * UNDEFINED before storage -> imgA evicted, 0 prep! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_note_barrier(&cmd, &alias_dep);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   /* hk_FreeMemory cleanup removes bound dirty images immediately. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_forget_memory(m.dev, &mem_mixed);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   /* vkDestroyImage cleanup removes dirty entries immediately (zero dangling). */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_DestroyImage(device, imgA_h, NULL);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

/* Regression test for the bare-metal J616C r32f hang: every AGX3B precompiled
 * libagx_agx3_decompress variant must guard its conditional packed_r11
 * rendezvous barrier (f29=1) block with a bn (jmp_exec_none) after cndef so
 * non-R11 formats (e.g. r32f, rgba16f) never execute rendezvous barriers with
 * EXEC == 0. */
static void
test_decompress_kernel_skips_empty_exec_rendezvous_barriers(void)
{
   for (unsigned s = 0; s < 3; ++s) {
      for (unsigned l = 0; l < 2; ++l) {
         const struct agx_precompiled_kernel_info *info =
            (const void *)libagx_g17p[LIBAGX_AGX3_DECOMPRESS(s, l)];
         assert(info && info->main_size > 0);
         const uint8_t *base = (const uint8_t *)(info + 1);
         const uint8_t *code = base + info->main_offset;
         const size_t len = info->main_size;
         size_t off = 0;
         bool prev_was_cndef = false;
         unsigned guarded_bn = 0;
         unsigned unskipped_f29_bar = 0;

         while (off < len) {
            const char *disp = NULL;
            const signed ilen = agx3b_instr_length(code + off, len - off, &disp);
            assert(ilen > 0);
            const bool is_cndef =
               ilen == 4 && code[off] == 0x0f && code[off + 1] == 0x04;
            const bool is_bn =
               ilen == 10 && code[off] == 0x0f && code[off + 1] == 0x01;

            if (prev_was_cndef) {
               if (is_bn) {
                  guarded_bn++;
               } else {
                  size_t p = off;
                  while (p < len) {
                     const char *d2 = NULL;
                     const signed l2 = agx3b_instr_length(code + p, len - p, &d2);
                     assert(l2 > 0);
                     if (l2 == 6 && code[p] == 0x0f && code[p + 1] == 0x06)
                        break; /* cndend */
                     if (l2 == 6 && code[p] == 0x07 && (code[p + 3] & 0x20)) {
                        unskipped_f29_bar++;
                        break;
                     }
                     p += (size_t)l2;
                  }
               }
            }
            prev_was_cndef = is_cndef;
            off += (size_t)ilen;
         }

         assert(guarded_bn > 0);
         assert(unskipped_f29_bar == 0);
      }
   }
}

static void
test_cross_queue_isolation_post_prep_and_failed_submit_restore(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q1 = {0}, q2 = {0}, q_kick = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_init(m.dev, &q_kick, true);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x6000000000);
   imgB->planes[0].addr = UINT64_C(0x6010000000);
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Q1 produces imgA -> tagged with producer_queue == &q1. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->producer_queue ==
          &q1);

   /* Foreign queue Q2 running a storage shader must NEVER head-prep Q1's entry. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q2, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);

   /* Same queue Q1 (e.g. intra-submit CB1) DOES head-prep Q1's own entry. */
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Post-prep drain on Q1 drains only Q1's entries and leaves Q2's intact. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q1, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgB, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, &q2, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);

   hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q1, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(p_atomic_read(&imgB->g17p_storage_dev_dirty) == 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   /* Failed submit restores popped dirty entry into dev_st->dirty. */
   struct hk_g17p_storage_dirty_entry popped_A =
      *(struct hk_g17p_storage_dirty_entry *)prep.data;
   util_dynarray_clear(&prep);

   struct hk_g17p_storage_submit_ctx ctx = {0};
   ctx.used_slots = UTIL_DYNARRAY_INIT;
   ctx.inflight_slots = UTIL_DYNARRAY_INIT;
   ctx.prepped_dirty = UTIL_DYNARRAY_INIT;
   const struct hk_g17p_storage_inflight inf1 = {
      .id = ++dev_st->next_inflight_id,
      .image = imgA,
      .mem = NULL,
      .queue = &q1,
      .point = UINT64_MAX,
      .forgotten = false,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf1);
   p_atomic_set(&dev_st->inflight_count, 1);
   util_dynarray_append_typed(&ctx.inflight_slots,
                              struct hk_g17p_storage_inflight, inf1);
   util_dynarray_append_typed(&ctx.prepped_dirty,
                              struct hk_g17p_storage_dirty_entry, popped_A);
   ctx.active = true;

   hk_g17p_storage_submit_retire(m.dev, &q1, &ctx, VK_ERROR_OUT_OF_HOST_MEMORY, 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* Failed submit must NOT restore an entry already marked forgotten. */
   hk_g17p_storage_dev_drain_queue_dirty(dev_st, &q1, &prep);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   memset(&ctx, 0, sizeof(ctx));
   ctx.used_slots = UTIL_DYNARRAY_INIT;
   ctx.inflight_slots = UTIL_DYNARRAY_INIT;
   ctx.prepped_dirty = UTIL_DYNARRAY_INIT;
   const struct hk_g17p_storage_inflight inf2 = {
      .id = ++dev_st->next_inflight_id,
      .image = imgA,
      .mem = NULL,
      .queue = &q1,
      .point = UINT64_MAX,
      .forgotten = true,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf2);
   p_atomic_set(&dev_st->inflight_count, 1);
   util_dynarray_append_typed(&ctx.inflight_slots,
                              struct hk_g17p_storage_inflight, inf2);
   util_dynarray_append_typed(&ctx.prepped_dirty,
                              struct hk_g17p_storage_dirty_entry, popped_A);
   ctx.active = true;

   hk_g17p_storage_submit_retire(m.dev, &q1, &ctx, VK_ERROR_OUT_OF_HOST_MEMORY, 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1); /* only imgB */
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* Lost device: wait_and_prune_inflight prunes immediately without hanging. */
   const struct hk_g17p_storage_inflight inf_lost = {
      .id = ++dev_st->next_inflight_id,
      .image = imgB,
      .mem = NULL,
      .queue = &q2,
      .point = 999,
      .forgotten = false,
   };
   util_dynarray_append_typed(&dev_st->inflight, struct hk_g17p_storage_inflight,
                              inf_lost);
   p_atomic_set(&dev_st->inflight_count, 1);
   p_atomic_set(&m.dev->vk._lost.lost, 1);
   hk_g17p_storage_dev_forget_image(m.dev, imgB);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   p_atomic_set(&m.dev->vk._lost.lost, 0);

   hk_g17p_storage_queue_finish(m.dev, &q_kick);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   assert(p_atomic_read(&dev_st->created_queue_count) == 0);

   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_pass_merge_and_render_pack_refusal(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);

   struct hk_image_view iview = {0};
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   struct hk_cs cs = {0};
   cs.stats.cmds = 1;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.sync.pass_vdm = &cs;
   cmd.state.gfx.render.layer_count = 1;
   cmd.state.gfx.render.tilebuffer.nr_samples = 1;
   cmd.state.gfx.render.color_att_count = 1;
   cmd.state.gfx.render.color_att[0].iview = &iview;
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* Non-suspending, non-resuming compressed g17p_storage_decomp renders
    * (both dormant and active) are eligible for intra-CB pass_merge and
    * cross-CB render_pack; soundness is enforced by STORE-preservation,
    * draw-time storage-shader splitting, and render_pack boundary guards. */
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);

   /* Dormant suspending/resuming passes still refuse suspend-resume. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   const char *why_dorm_rpack =
      hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_dorm_rpack && strcmp(why_dorm_rpack, "g17p storage decomp") == 0);
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cmd.state.gfx.render.flags = VK_RENDERING_RESUMING_BIT;
   why_dorm_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_dorm_rpack && strcmp(why_dorm_rpack, "g17p storage decomp") == 0);
   cmd.state.gfx.render.flags = 0;

   /* Once an app STORAGE_BIT view is created, non-suspending/non-resuming
    * intra-CB pass_merge and cross-CB render_pack remain eligible. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);

   /* Demoted attachment using uncompressed EOT -> pass_merge, render_pack,
    * and suspend-resume are all allowed. */
   cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = true;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true) == NULL);
   cmd.state.gfx.render.flags = 0;
   cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = false;

   /* Suspending/resuming active pass still marks dirty -> refused for
    * render_pack and intra-CB pass_merge. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = VK_RENDERING_SUSPENDING_BIT;
   const char *why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);
   const char *why_merge = hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false);
   assert(why_merge && strcmp(why_merge, "rendering flags") == 0);

   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cmd.state.gfx.render.flags = VK_RENDERING_RESUMING_BIT;
   why_rpack = hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_rpack && strcmp(why_rpack, "g17p storage decomp") == 0);

   /* Non-suspending DONT_CARE does not mark dirty -> pass_merge allowed. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   cmd.state.gfx.render.flags = 0;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);

   /* Non-storage compressed RT with STORE -> pass_merge allowed. */
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   img->g17p_storage_decomp = false;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);

   /* Leading TOP_OF_PIPE start timestamp on the first pass stays eligible for
    * intra-CB pass merging while still refused for cross-CB render packing. */
   cs.timestamp.start.handle = 1;
   assert(hk_m5_pass_merge_refusal_ex(&cmd, &cs, false, false) == NULL);
   const char *why_ts_rpack =
      hk_m5_pass_merge_refusal_ex(&cmd, &cs, true, true);
   assert(why_ts_rpack && strcmp(why_ts_rpack, "start timestamp") == 0);
   cs.timestamp.start.handle = 0;

   img->g17p_storage_decomp = true;

   hk_DestroyImage(device, img_h, NULL);
   mock_device_finish(&m);
}

static void
setup_g17p_merge_candidate(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           struct hk_image_view *iview, bool uncompressed_eot,
                           bool ordered)
{
   cmd->current_cs.gfx = NULL;
   cmd->sync.in_pass = false;
   cmd->state.m5_g17p_storage_merged = false;
   cmd->state.m5_ordered_split = false;
   cs->m5_continued_pass = false;
   cs->m5_ordered = false;
   cs->m5_non_local_src = false;
   cs->m5_att_available = false;
   cs->m5_ordered_needs_att_split = false;
   cs->stats.cmds = 1;
   cs->cr.width = 256;
   cs->cr.height = 256;
   cs->tib.nr_samples = 1;
   cmd->pass_merge = (struct hk_pass_merge_candidate){
      .valid = true,
      .cs = cs,
      .resume_current = cs->current,
      .after_current = cs->current,
      .end = cs->end,
      .next_seq = cmd->sync.next_seq,
      .sync_epoch = cmd->sync.epoch,
      .ordered = ordered,
      .render = {
         .area = {.offset = {0, 0}, .extent = {256, 256}},
         .layer_count = 1,
         .color_att_count = 1,
         .tilebuffer = {.nr_samples = 1},
         .cr = {.width = 256, .height = 256, .whole_attachments = true},
         .zls_precise = true,
         .color_att[0] = {
            .iview = iview,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .store_op = VK_ATTACHMENT_STORE_OP_STORE,
            .g17p_uncompressed_eot = uncompressed_eot,
         },
      },
   };
}

static void
test_pass_merge_and_render_pack_g17p_storage_guards(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);

   struct hk_image_view iview = {0};
   vk_object_base_init(&m.dev->vk, &iview.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.level_count = 1;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   uint8_t cs_buf[256] = {0};
   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.current = cs_buf;
   cs.end = cs_buf + sizeof(cs_buf);
   cs.uploaded_scissor = 1;
   cs.uploaded_zbias = 1;
   cs.sync.seq = 2;
   cs.sync.kind = HK_SYNC_GFX;

   struct hk_cmd_buffer cmd = {0};
   vk_object_base_init(&m.dev->vk, &cmd.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd.used_gfx = true;
   cmd.sync.next_seq = 3;
   list_inithead(&cmd.control_streams);
   list_addtail(&cs.node, &cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   VkRenderingAttachmentInfo next_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&iview),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo next_rp = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.offset = {0, 0}, .extent = {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &next_att,
   };

   /* (i) Dormant compressed RT: intra-CB pass_merge ALLOWED when Pass 2 keeps
    * STORE (or STORE_OP_NONE), and sets m5_g17p_storage_merged. */
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == &cs);
   assert(cs.m5_continued_pass);
   assert(cmd.state.m5_g17p_storage_merged);

   /* Non-storage draw does NOT split the merged stream. */
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(!hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == &cs);
   assert(cmd.state.m5_g17p_storage_merged);

   /* (ii-a) Draw 0 with a storage shader splits cleanly BEFORE pre_gfx and
    * orders subsequent streams strictly after Pass 1's VDM stream. */
   cmd.state.gfx.shaders_use_storage_images = true;
   assert(hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dormant_dirty.size != 0);

   /* Verify hk_sync_pre_gfx_wait_all() waits on the split stream `cs`. */
   struct hk_cs pre_gfx = {0};
   pre_gfx.type = HK_CS_CDM;
   pre_gfx.sync.seq = 4;
   pre_gfx.sync.kind = HK_SYNC_GFX;
   list_addtail(&pre_gfx.node, &cmd.control_streams);
   hk_sync_pre_gfx_wait_all(&cmd, &pre_gfx);
   assert(pre_gfx.sync.dep[HK_SYNC_VDM].cut == &cs);
   list_del(&pre_gfx.node);

   /* (i-b) Active compressed RT (STORAGE_BIT view created): intra-CB merge
    * ALLOWED for STORE and STORE_OP_NONE; Draw 1 after a non-storage draw
    * still splits cleanly before storage shader pre_gfx. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   memset(cmd.sync.req, 0, sizeof(cmd.sync.req));
   cs.current = cs_buf;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == &cs);
   assert(cmd.state.m5_g17p_storage_merged);
   assert(cmd.state.gfx.render.color_att[0].store_op ==
          VK_ATTACHMENT_STORE_OP_STORE);
   /* Simulate a non-storage draw (Draw 0) in Pass 2 before switching to a
    * storage shader on Draw 1. */
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(!hk_m5_g17p_storage_split_before_draw(&cmd));
   cs.stats.cmds++;
   cmd.state.gfx.shaders_use_storage_images = true;
   assert(hk_m5_g17p_storage_split_before_draw(&cmd));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dirty.size != 0);

   /* (ii-b) Ordered continuation: hk_m5_ordered_draw_hazard() flags read-only
    * storage shaders (writes_external_memory == false) and
    * hk_m5_pass_merge_end_ordered() splits and orders after `cs`. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   memset(cmd.sync.req, 0, sizeof(cmd.sync.req));
   cs.current = cs_buf;
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, true);
   assert(hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cs.m5_ordered);
   assert(cmd.state.m5_g17p_storage_merged);
   cmd.state.gfx.shaders_use_storage_images = false;
   assert(hk_m5_ordered_draw_hazard(&cmd) == NULL);
   cmd.state.gfx.shaders_use_storage_images = true;
   const char *ord_why = hk_m5_ordered_draw_hazard(&cmd);
   assert(ord_why && strcmp(ord_why, "g17p storage shader") == 0);
   hk_m5_pass_merge_end_ordered(&cmd, ord_why);
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);
   assert(cmd.sync.req[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM].cut == &cs);
   assert(cmd.g17p_storage.dirty.size != 0);

   /* (iii) Guard (a): STORE -> DONT_CARE refuses intra-CB pass_merge on
    * compressed g17p_storage_decomp RT, leaving pass_merge closed. */
   cs.current = cs_buf;
   setup_g17p_merge_candidate(&cmd, &cs, &iview, false, false);
   next_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   assert(!hk_m5_pass_merge_begin_ex(&cmd, &next_rp, false));
   assert(cmd.current_cs.gfx == NULL);
   assert(!cmd.state.m5_g17p_storage_merged);

   /* (iv) Cross-CB render_pack guards: allowed when CB2 has no storage shader
    * and no pre_gfx; refused on uses_storage_shader, head_has_pregfx,
    * STORE -> DONT_CARE, uncompressed-EOT mismatch, and SUSPENDING/RESUMING. */
   struct hk_cmd_buffer cb1 = {0}, cb2 = {0}, cb3 = {0};
   struct hk_cs cs1 = {0}, cs2 = {0}, cs3 = {0};
   uint8_t link_buf1[64] = {0}, link_buf2[64] = {0};
   cs1.type = cs2.type = cs3.type = HK_CS_VDM;
   cs1.stats.cmds = cs2.stats.cmds = cs3.stats.cmds = 1;
   cs1.cr.width = cs2.cr.width = cs3.cr.width = 256;
   cs1.cr.height = cs2.cr.height = cs3.cr.height = 256;
   cs1.cr.whole_attachments = cs2.cr.whole_attachments =
      cs3.cr.whole_attachments = true;
   cs1.tib.nr_samples = cs2.tib.nr_samples = cs3.tib.nr_samples = 1;

   struct hk_render_pack_pass base_pass = {
      .area = {.offset = {0, 0}, .extent = {256, 256}},
      .layer_count = 1,
      .color_count = 1,
      .layout_proof = true,
      .att[0] = {
         .iview = &iview,
         .image = &img->vk,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .samples = 1,
         .whole_attachment = true,
         .g17p_storage_decomp = true,
         .g17p_uncompressed_eot = false,
      },
   };

   cb1.vk.base.device = cb2.vk.base.device = cb3.vk.base.device = &m.dev->vk;
   cb1.render_pack.tail = true;
   cb1.render_pack.tail_has_g17p_storage_dirty = true;
   cb1.render_pack.terminate = link_buf1;
   cb1.render_pack.tail_pass = base_pass;

   cb2.render_pack.head = true;
   cb2.render_pack.tail = true;
   cb2.render_pack.tail_has_g17p_storage_dirty = true;
   cb2.render_pack.terminate = link_buf2;
   cb2.render_pack.head_pass = base_pass;
   cb2.render_pack.tail_pass = base_pass;

   cb3.render_pack.head = true;
   cb3.render_pack.head_pass = base_pass;

   struct hk_render_pack_run_state run;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(run.has_g17p_storage_dirty);

   /* Clean CB2 (no storage shader, no pre_gfx, keeps compressed STORE): ALLOWED. */
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);

   /* CB2 uses a storage shader: REFUSED. */
   cb2.g17p_storage.uses_storage_shader = true;
   const char *rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage shader") == 0);
   cb2.g17p_storage.uses_storage_shader = false;

   /* CB2 has pre_gfx / leading compute: REFUSED at boundary AND pre_cs check. */
   cb2.render_pack.head_has_pregfx = true;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage pre-graphics") == 0);
   cb2.render_pack.head_has_pregfx = false;
   struct hk_cs bs_pre = { .type = HK_CS_CDM };
   uint16_t dummy_req[HK_SYNC_NUM_KINDS] = {0};
   rp_why = hk_render_pack_pre_cs_refusal(&run, &bs_pre, 0, 0, true,
                                          HK_SYNC_GFX, dummy_req, NULL);
   assert(rp_why && strcmp(rp_why, "g17p storage pre-graphics") == 0);

   /* CB2 drops STORE -> DONT_CARE on compressed g17p_storage_decomp RT: REFUSED. */
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage store drop") == 0);
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* CB2 switches to uncompressed EOT while CB1 wrote compressed: REFUSED. */
   cb2.render_pack.head_pass.att[0].g17p_uncompressed_eot = true;
   rp_why = hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage uncompressed eot") == 0);

   /* Demoted CB1 + demoted CB2 allows STORE -> DONT_CARE. */
   cb1.render_pack.tail_has_g17p_storage_dirty = false;
   cb1.render_pack.tail_pass.att[0].g17p_uncompressed_eot = true;
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   struct hk_render_pack_run_state demoted_run;
   hk_render_pack_run_start(&demoted_run, &cb1, &cs1);
   assert(!demoted_run.has_g17p_storage_dirty);
   assert(hk_render_pack_boundary(&demoted_run, &cb1, &cb2, &cs2, &cs1) == NULL);

   /* Demoted CB1 + compressed CB2: REFUSED (EOT compression mismatch). */
   cb2.render_pack.head_pass.att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   cb2.render_pack.head_pass.att[0].g17p_uncompressed_eot = false;
   rp_why = hk_render_pack_boundary(&demoted_run, &cb1, &cb2, &cs2, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage eot mismatch") == 0);

   /* Restore compressed CB1 + CB2, join into 3-CB chain, verify CB3 guards. */
   cb1.render_pack.tail_has_g17p_storage_dirty = true;
   cb1.render_pack.tail_pass.att[0].g17p_uncompressed_eot = false;
   hk_render_pack_run_start(&run, &cb1, &cs1);
   assert(hk_render_pack_boundary(&run, &cb1, &cb2, &cs2, &cs1) == NULL);
   hk_render_pack_run_join(&run, &cb1, &cb2, &cs2);
   assert(run.has_g17p_storage_dirty);
   assert(hk_render_pack_boundary(&run, &cb2, &cb3, &cs3, &cs1) == NULL);
   cb3.g17p_storage.uses_storage_shader = true;
   rp_why = hk_render_pack_boundary(&run, &cb2, &cb3, &cs3, &cs1);
   assert(rp_why && strcmp(rp_why, "g17p storage shader") == 0);
   cb3.g17p_storage.uses_storage_shader = false;

   /* (v) SUSPENDING/RESUMING stays refused in hk_render_pack_continues(). */
   struct hk_render_pack_pass susp_a = base_pass, res_b = base_pass;
   susp_a.flags = VK_RENDERING_SUSPENDING_BIT;
   res_b.flags = VK_RENDERING_RESUMING_BIT;
   rp_why = hk_render_pack_continues(&susp_a, &res_b, false, false, false);
   assert(rp_why && strcmp(rp_why, "g17p storage suspend/resume") == 0);
   struct hk_render_pack_pass norm_a = base_pass, susp_b = base_pass;
   susp_b.flags = VK_RENDERING_SUSPENDING_BIT;
   rp_why = hk_render_pack_continues(&norm_a, &susp_b, false, false, false);
   assert(rp_why && strcmp(rp_why, "g17p storage suspend/resume") == 0);

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   hk_DestroyImage(device, img_h, NULL);
   mock_device_finish(&m);
}

static void
test_non_alias_va_eviction_and_buffer_alias(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_device_memory mem_mixed = {0};
   p_atomic_set(&mem_mixed.has_buffer_binding, 1);

   /* Create two overlapping images WITHOUT VK_IMAGE_CREATE_ALIAS_BIT. */
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci.flags = 0;
   ci.mipLevels = 3;
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x7000000000);
   imgA->planes[0].mem = &mem_mixed;
   imgB->planes[0].addr = UINT64_C(0x7000000000);
   imgB->planes[0].mem = &mem_mixed;
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Buffer-alias detection works without ALIAS_BIT. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   VkMemoryBarrier2 gmem_write = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo gmem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &gmem_write,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &gmem_dep));

   /* Transitioning overlapping non-ALIAS_BIT imgB from UNDEFINED evicts imgA. */
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(m.dev->g17p_storage_decomp.stats.alias_evicts == 1);

   /* Same-image partial-mip preservation: transitioning imgA mip 1 from
    * UNDEFINED must NOT evict imgA mip 0 from device dirty state! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_A_mip1 = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_A_mip1.subresourceRange.baseMipLevel = 1;
   b_undef_A_mip1.subresourceRange.levelCount = 1;
   VkDependencyInfo dep_A_mip1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_A_mip1,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_A_mip1);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->base_mip == 0);
   util_dynarray_clear(&prep);

   /* Cross-CB non-ALIAS_BIT buffer write flushes imgA on mixed heap. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   util_dynarray_clear(&prep);

   /* Cross-CB non-ALIAS_BIT imgB UNDEFINED transition evicts imgA. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);

   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_failed_decompress_preserves_dirty_and_sets_error(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   /* samplers.table.bo is NULL -> hk_agx3_decompress_layout_level returns false. */
   assert(m.dev->samplers.table.bo == NULL);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R32_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x8000000000);
   hk_g17p_storage_note_storage_view(m.dev, img);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);

   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   assert(!hk_g17p_storage_emit_image_range(&cmd, img, &range, false,
                                            AGX_BARRIER_ALL));
   assert(vk_command_buffer_has_error(&cmd.vk));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img, 0, 1, 0, 1));
   assert(cmd.g17p_storage.dirty.size != 0);

   /* Lazy gfx flush failure also preserves dirty state and records CB error. */
   cmd.vk.record_result = VK_SUCCESS;
   hk_g17p_storage_flush_dirty_gfx(&cmd);
   assert(vk_command_buffer_has_error(&cmd.vk));
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img, 0, 1, 0, 1));
   assert(cmd.g17p_storage.dirty.size != 0);

   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_strict_g17p_isolation_and_deferred_clear_guard(void)
{
   /* 1. Non-G17P chips (M5, AGX2): enabled == false, zero tracking/submit work. */
   static const enum agx_chip non_g17p_chips[] = { AGX_CHIP_G17S, AGX_CHIP_G14G };
   for (unsigned i = 0; i < ARRAY_SIZE(non_g17p_chips); ++i) {
      struct mock_device m;
      mock_device_init(&m, non_g17p_chips[i]);
      assert(!m.dev->g17p_storage_decomp.enabled);

      VkDevice device = hk_device_to_handle(m.dev);
      VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
      VkImage img_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(img_h);
      assert(!img->g17p_storage_decomp);
      img->planes[0].addr = UINT64_C(0x9000000000);

      struct hk_cmd_buffer cmd = {0};
      cmd.vk.base.device = &m.dev->vk;
      hk_g17p_storage_cmd_init(&cmd.g17p_storage);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_note_barrier(&cmd, &dep);
      assert(cmd.g17p_storage.evict_vas_after.size == 0);

      hk_g17p_storage_flush_dirty_compute(&cmd);
      hk_g17p_storage_flush_dirty_gfx(&cmd);
      assert(!cmd.g17p_storage.uses_storage_shader);

      struct vk_command_buffer *cbs[1] = { &cmd.vk };
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };
      struct hk_queue q = {0};
      struct hk_g17p_storage_submit_ctx ctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q, &submit, &ctx, &eff) ==
             VK_SUCCESS);
      assert(eff == &submit);
      assert(!ctx.active);
      assert(m.dev->g17p_storage_decomp.stats.submits == 0);

      hk_DestroyImage(device, img_h, NULL);
      hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
      mock_device_finish(&m);
   }

   /* 2. G17P with empty dirty set must NOT flush unrelated deferred clears. */
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   assert(m.dev->g17p_storage_decomp.enabled);

   struct hk_image unrelated = {0};
   unrelated.g17p_storage_decomp = false;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = &unrelated;
   cmd.state.deferred_clear_count = 1;

   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.g17p_storage.uses_storage_shader);
   assert(cmd.state.deferred_clear_count == 1);

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_mid_pass_end_graphics_marks_dirty(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   assert(img->g17p_storage_decomp);
   hk_g17p_storage_note_storage_view(m.dev, img);

   struct hk_image_view iview = {0};
   iview.vk.image = &img->vk;
   iview.vk.base_mip_level = 0;
   iview.vk.base_array_layer = 0;
   iview.vk.layer_count = 1;

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   cmd.state.gfx.render.layer_count = 1;
   cmd.state.gfx.render.color_att_count = 1;
   cmd.state.gfx.render.color_att[0].iview = &iview;
   cmd.state.gfx.render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;

   /* Final render end with DONT_CARE does not mark dirty. */
   hk_g17p_storage_mark_render_dirty(&cmd, &cmd.state.gfx.render, false);
   assert(cmd.g17p_storage.dirty.size == 0);

   /* Mid-pass physical render split (e.g. intra-pass BY_REGION barrier) stores
    * via partial EOT regardless of store_op -> must mark dirty immediately! */
   hk_g17p_storage_mark_render_dirty(&cmd, &cmd.state.gfx.render, true);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)cmd.g17p_storage.dirty.data)->image ==
          img);

   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_gen9_decompress_channel_matched_swizzles(void)
{
   /* Regression test for Gen9 compressed 1-/2-/3-channel decompression
    * (e.g. R32_SFLOAT): hk_agx3_decompress_texture_format(9, ...) must emit
    * channel-matched swizzles rather than swizzling absent G/B/A channels. */
   static const struct {
      enum agx_channels channels;
      enum agx_texture_type type;
      enum agx_channel swizzle[4];
   } cases[] = {
      {AGX_CHANNELS_R8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R8G8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R16G16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R32G32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R5G6B5, AGX_TEXTURE_TYPE_UNORM,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R8G8B8A8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
      {AGX_CHANNELS_R16G16B16A16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
      {AGX_CHANNELS_R32G32B32A32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct AGX_TEXTURE cfg = {
         AGX_TEXTURE_header,
         .dimension = AGX_TEXTURE_DIMENSION_2D,
         .layout = AGX_LAYOUT_GPU,
         .channels = cases[i].channels,
         .address = 0x5ffda60000ull,
         .compressed = true,
         .extended = true,
         .acceleration_buffer = 0x5ffdab0000ull,
      };
      cfg.width = 300;
      cfg.height = 200;
      cfg.depth = 1;
      hk_agx3_decompress_texture_format(9, cases[i].channels, &cfg);
      assert(cfg.type == cases[i].type);
      assert(cfg.swizzle_r == cases[i].swizzle[0]);
      assert(cfg.swizzle_g == cases[i].swizzle[1]);
      assert(cfg.swizzle_b == cases[i].swizzle[2]);
      assert(cfg.swizzle_a == cases[i].swizzle[3]);

      struct hk_native_texture_descriptor packed;
      assert(hk_pack_native_texture(9, &packed, &cfg));
      struct AGX_TEXTURE_GEN9 hw;
      assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)&packed, &hw));
      assert(hw.swizzle_r == cases[i].swizzle[0]);
      assert(hw.swizzle_g == cases[i].swizzle[1]);
      assert(hw.swizzle_b == cases[i].swizzle[2]);
      assert(hw.swizzle_a == cases[i].swizzle[3]);
      if (cases[i].channels == AGX_CHANNELS_R32) {
         uint32_t w0 = 0;
         memcpy(&w0, packed.opaque, sizeof(w0));
         assert(w0 == 0xb9684862u);
      }
   }
}

static void
test_storage_view_gating_and_late_promotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE,
           imgC_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgC_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   struct hk_image *imgC = hk_image_from_handle(imgC_h);
   imgA->planes[0].addr = UINT64_C(0x9100000000);
   imgB->planes[0].addr = UINT64_C(0x9100000000); /* overlaps imgA */
   imgC->planes[0].addr = UINT64_C(0x9200000000);

   /* 1. Creating RTV-only, SRV-only, and driver-internal storage views must
    * NOT latch storage_view_created! */
   const VkImageUsageFlags non_storage_usages[] = {
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_storage_usages); ++i) {
      VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = non_storage_usages[i],
      };
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &usage,
         .image = imgA_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ci.format,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      assert(p_atomic_read(&imgA->g17p_storage_view_created) == 0);
      assert(p_atomic_read(&dev_st->stats.storage_views) == 0);
      hk_DestroyImageView(device, vh, NULL);
   }
   {
      VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
      };
      VkImageViewCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .pNext = &usage,
         .image = imgA_h,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = ci.format,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView vh = VK_NULL_HANDLE;
      assert(hk_CreateImageView(device, &vi, NULL, &vh) == VK_SUCCESS);
      assert(p_atomic_read(&imgA->g17p_storage_view_created) == 0);
      assert(p_atomic_read(&dev_st->stats.storage_views) == 0);
      hk_DestroyImageView(device, vh, NULL);
   }

   /* 2. Dormant barriers: UNDEFINED->COLOR_ATTACHMENT and COLOR_ATTACHMENT->
    * GENERAL emit 0 resets and 0 decompresses; ZERO_INITIALIZED still resets. */
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   bool acq = false;
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_gen = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_gen, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_zero = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, imgA, &b_zero, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);

   /* 3. Dormant render stays out of cmd.dirty / dev_st->dirty and increments
    * zero_overhead_renders; VA eviction from imgB clears imgA's dormant record
    * so late STORAGE view creation on imgA does NOT corrupt live imgB. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(cmd.g17p_storage.dormant_dirty.size != 0);
   assert(!hk_g17p_storage_cmd_has_pending_dirty(&cmd));
   assert(p_atomic_read(&dev_st->stats.zero_overhead_renders) == 1);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 0);
   assert(dev_st->dormant.size != 0);

   /* Overlapping imgB UNDEFINED transition evicts imgA from dev_st->dormant! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&imgA->g17p_storage_ever_compressed) == 0);

   /* 4. Re-render imgA dormant, submit, then call hk_CreateImageView with
    * STORAGE_BIT -> immediately promoted to dev_st->dirty before return! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   VkImageViewUsageCreateInfo uav_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImageViewCreateInfo uav_vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &uav_usage,
      .image = imgA_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView uav_vh = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &uav_vi, NULL, &uav_vh) == VK_SUCCESS);
   assert(p_atomic_read(&imgA->g17p_storage_view_created) == 2);
   assert(p_atomic_read(&dev_st->stats.storage_views) == 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&imgA->g17p_storage_dev_dirty) == 1);
   assert(!((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->reset_only);

   /* Subsequent storage shader pops promoted imgA cleanly. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 5. Dormant UNDEFINED->GENERAL (no render) + late default VkImageView (no
    * VkImageViewUsageCreateInfo -> inherits image->vk.usage STORAGE_BIT) ->
    * promoted with reset_only == true AND mid-CB storage_view_gen promotion! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_C = make_img_barrier(
      imgC_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_C = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_C,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_C);
   assert(!hk_g17p_storage_cmd_has_pending_dirty(&cmd));

   VkImageViewCreateInfo def_vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = imgC_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView def_vh = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &def_vi, NULL, &def_vh) == VK_SUCCESS);
   assert(p_atomic_read(&imgC->g17p_storage_view_created) == 2);
   /* Mid-CB promotion sees storage_view_gen change and promotes reset_only! */
   assert(hk_g17p_storage_cmd_has_pending_dirty(&cmd));
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)cmd.g17p_storage.dirty.data)
             ->reset_only);

   hk_DestroyImageView(device, uav_vh, NULL);
   hk_DestroyImageView(device, def_vh, NULL);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_DestroyImage(device, imgC_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

struct dekker_ctx {
   struct mock_device *m;
   struct hk_image *img;
   struct hk_queue *queue;
   struct hk_cmd_buffer *cmd;
   pthread_barrier_t start;
   pthread_barrier_t end;
   unsigned iters;
};

static void *
dekker_view_thread(void *arg)
{
   struct dekker_ctx *c = arg;
   for (unsigned i = 0; i < c->iters; ++i) {
      pthread_barrier_wait(&c->start);
      hk_g17p_storage_note_storage_view(c->m->dev, c->img);
      pthread_barrier_wait(&c->end);
   }
   return NULL;
}

static void
test_dekker_concurrent_submit_and_view_create(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9300000000);

   struct hk_queue q = {0};
   hk_g17p_storage_queue_init(m.dev, &q, false);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct dekker_ctx ctx = {
      .m = &m,
      .img = img,
      .queue = &q,
      .cmd = &cmd,
      .iters = 2000,
   };
   assert(pthread_barrier_init(&ctx.start, NULL, 2) == 0);
   assert(pthread_barrier_init(&ctx.end, NULL, 2) == 0);

   pthread_t tid;
   assert(pthread_create(&tid, NULL, dekker_view_thread, &ctx) == 0);

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < ctx.iters; ++i) {
      /* Reset image + dev_st + cmd to clean dormant state before racing. */
      simple_mtx_lock(&dev_st->lock);
      util_dynarray_clear(&dev_st->dirty);
      util_dynarray_clear(&dev_st->dormant);
      p_atomic_set(&dev_st->dirty_count, 0);
      p_atomic_set(&img->g17p_storage_dev_dirty, 0);
      __atomic_store_n(&img->g17p_storage_view_created, 0u, __ATOMIC_SEQ_CST);
      __atomic_store_n(&img->g17p_storage_ever_compressed, 0u, __ATOMIC_SEQ_CST);
      simple_mtx_unlock(&dev_st->lock);

      hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);
      assert(cmd.g17p_storage.dormant_dirty.size != 0);

      pthread_barrier_wait(&ctx.start);
      /* Thread A: submit dormant render while Thread B creates STORAGE view! */
      simple_mtx_lock(&dev_st->lock);
      util_dynarray_clear(&prep);
      hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q, i + 1, NULL,
                                               &cmd.g17p_storage, &prep, NULL);
      simple_mtx_unlock(&dev_st->lock);
      pthread_barrier_wait(&ctx.end);

      /* Invariant: regardless of thread interleaving, img MUST be dirty! */
      assert(p_atomic_read(&img->g17p_storage_view_created) == 2);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      assert(p_atomic_read(&img->g17p_storage_dev_dirty) == 1);
      assert(dev_st->dormant.size == 0);
   }

   assert(pthread_join(tid, NULL) == 0);
   pthread_barrier_destroy(&ctx.start);
   pthread_barrier_destroy(&ctx.end);

   hk_g17p_storage_queue_finish(m.dev, &q);
   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_adaptive_uav_hot_demotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   assert(dev_st->demote_threshold == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE, img_alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *img_alias = hk_image_from_handle(img_alias_h);
   img->planes[0].addr = UINT64_C(0x9400000000);
   img_alias->planes[0].addr = UINT64_C(0x9410000000);

   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img_h,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ci.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView view_h = VK_NULL_HANDLE;
   assert(hk_CreateImageView(device, &vi, NULL, &view_h) == VK_SUCCESS);
   struct hk_image_view *view = hk_image_view_from_handle(view_h);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1st decompress: count=1 < threshold=2 -> NOT demoted yet. */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 0);
   assert(!hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

   /* 2nd decompress: count=2 >= threshold=2 -> permanently DEMOTED! */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 2);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(p_atomic_read(&dev_st->stats.demoted) == 1);
   assert(hk_g17p_storage_should_write_uncompressed(&cmd, img, 0, 1, 0, 1));

   /* Uncompressed EOT PBE packs cleanly with compressed=false, accel=0! */
   struct hk_native_pbe_descriptor uncomp_eot;
   assert(hk_image_view_pack_uncompressed_eot_pbe(m.dev, view, 0, false,
                                                  &uncomp_eot));
   struct agx_pbe_agx3_2d_fields pbe_fields;
   assert(agx_pbe_agx3_2d_unpack(9, uncomp_eot.opaque, sizeof(uncomp_eot.opaque),
                                 &pbe_fields));
   assert(!pbe_fields.compressed);
   assert(pbe_fields.acceleration_buffer == 0);

   /* Demoted non-aliased image: UNDEFINED->COLOR_ATTACHMENT emits 0 resets,
    * COLOR_ATTACHMENT->GENERAL emits 0 decompresses! */
   bool acq = false;
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   VkImageMemoryBarrier2 b_uav = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_uav, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);

   /* Demoted image with VA alias overlap: UNDEFINED still emits BAR_RESET
    * to guard against compressed metadata from overlapping alias! */
   struct hk_device_memory mem_shared = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img_alias, 0, 4096);
   assert(p_atomic_read(&img->g17p_storage_has_va_alias) == 1);
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_RESET);

   /* Threshold == 0 disables demotion completely. */
   dev_st->demote_threshold = 0;
   hk_g17p_storage_note_storage_view(m.dev, img_alias);
   for (unsigned k = 0; k < 5; ++k)
      hk_g17p_storage_note_decompress(m.dev, img_alias, 0, 1, 0, 1);
   assert(p_atomic_read(&img_alias->g17p_storage_demoted) == 0);

   hk_g17p_storage_dev_forget_memory(m.dev, &mem_shared);
   hk_DestroyImageView(device, view_h, NULL);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, img_alias_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_buf_alias_flush_and_single_queue_signal_fast_path(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_device_memory mem_tex = {0};
   struct hk_device_memory mem_buf = {0};
   p_atomic_set(&mem_buf.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_tex_h = VK_NULL_HANDLE, img_buf_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_tex_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_buf_h) == VK_SUCCESS);
   struct hk_image *img_tex = hk_image_from_handle(img_tex_h);
   struct hk_image *img_buf = hk_image_from_handle(img_buf_h);
   img_tex->planes[0].addr = UINT64_C(0x9500000000);
   img_tex->planes[0].mem = &mem_tex;
   img_buf->planes[0].addr = UINT64_C(0x9510000000);
   img_buf->planes[0].mem = &mem_buf;
   hk_g17p_storage_note_storage_view(m.dev, img_tex);
   hk_g17p_storage_note_storage_view(m.dev, img_buf);

   /* 1. AS write, XFB write, XFB counter write all flush buf-alias. */
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);

   const VkAccessFlags2 r1_bits[] = {
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(r1_bits); ++i) {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = r1_bits[i],
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep));
   }

   /* 2. Single-queue timeline signal fast path + selective buffer-alias drain. */
   struct hk_queue q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);

   /* Single-queue submit on q1: renders img_tex and signals a non-external
    * timeline semaphore -> created_queue_count==1 -> ZERO trailing drain! */
   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   const struct vk_sync_type mock_external_type = {0};
   struct vk_sync internal_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync unrelated_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync internal_bin = {
      .type = &mock_syncobj_type,
      .flags = 0,
   };
   struct vk_sync shareable_tl = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE,
   };
   struct vk_sync shared_bin = {
      .type = &mock_syncobj_type,
      .flags = VK_SYNC_IS_SHARED,
   };
   struct vk_sync non_syncobj = {
      .type = &mock_external_type,
      .flags = 0,
   };
   struct vk_sync_signal sig_tl = {
      .sync = &internal_tl,
      .signal_value = 7,
   };
   {
      struct vk_sync_signal s_bin = { .sync = &internal_bin };
      struct vk_sync_signal s_shareable = { .sync = &shareable_tl, .signal_value = 1 };
      struct vk_sync_signal s_shared = { .sync = &shared_bin };
      struct vk_sync_signal s_non = { .sync = &non_syncobj };
      struct vk_queue_submit q_tl = { .signal_count = 1, .signals = &sig_tl };
      struct vk_queue_submit q_bin = { .signal_count = 1, .signals = &s_bin };
      struct vk_queue_submit q_shareable = { .signal_count = 1, .signals = &s_shareable };
      struct vk_queue_submit q_shared = { .signal_count = 1, .signals = &s_shared };
      struct vk_queue_submit q_non = { .signal_count = 1, .signals = &s_non };
      assert(!hk_g17p_storage_submit_has_external_signal(&q_tl));
      assert(!hk_g17p_storage_submit_has_external_signal(&q_bin));
      assert(hk_g17p_storage_submit_has_external_signal(&q_shareable));
      assert(hk_g17p_storage_submit_has_external_signal(&q_shared));
      assert(hk_g17p_storage_submit_has_external_signal(&q_non));
   }
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_tex, 0, 1, 0, 1);
   struct vk_command_buffer *cbs[1] = { &cmd.vk };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig_tl,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   assert(eff == &sub1);
   assert(!sctx.active);
   assert(sctx.stamp_submit_id != 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&dev_st->stats.submit_prepends) == 0);
   /* Retire q1 at timeline 10 (GPU not yet signalled: signalled_value == 5). */
   p_atomic_set(&q1.drm.signalled_value, 5);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 10);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)
             ->producer_point == 10);

   /* buf_alias_only drain pops ONLY img_buf, leaving img_tex dirty. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 99, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(p_atomic_read(&dev_st->dirty_count) == 2);
   hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q1, true, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_buf);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&img_tex->g17p_storage_dev_dirty) == 1);
   util_dynarray_clear(&prep);

   /* 3. Queue 1 -> Queue 2 handoff soundness:
    * Create q2 -> created_queue_count becomes 2 immediately.
    * img_tex is dirty on q1 at producer_point=10 (signalled=5, still in-flight),
    * and q1 recorded internal_tl@7 at queue_point=10.
    * - Unsynchronized q2 (no waits) MUST NOT pop img_tex.
    * - q2 waiting on an UNRELATED semaphore MUST NOT pop img_tex.
    * - q2 waiting on internal_tl@6 (< 7) MUST NOT pop img_tex.
    * - q2 waiting on internal_tl@7 (>= 7) provably covers q1@10 -> DOES pop!
    * - Retired q1 (signalled >= 10) lets host-synced q2 (no waits) pop! */
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 100, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_unrelated = {
      .sync = &unrelated_tl,
      .wait_value = 99,
   };
   struct vk_queue_submit sub_unrelated = {
      .wait_count = 1,
      .waits = &w_unrelated,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 101,
                                            &sub_unrelated, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_too_low = {
      .sync = &internal_tl,
      .wait_value = 6,
   };
   struct vk_queue_submit sub_too_low = {
      .wait_count = 1,
      .waits = &w_too_low,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 102,
                                            &sub_too_low, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_matching = {
      .sync = &internal_tl,
      .wait_value = 7,
   };
   struct vk_queue_submit sub_matching = {
      .wait_count = 1,
      .waits = &w_matching,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 103,
                                            &sub_matching, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_tex);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* Restore img_tex on q1 at point 10, then retire q1 (signalled=10) ->
    * host-synced q2 (no waits) safely head-preps img_tex! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_tex, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 104, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   ((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->producer_point =
      10;
   p_atomic_set(&q1.drm.signalled_value, 10);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 105, NULL,
                                            &cmd.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_tex);
   util_dynarray_clear(&prep);

   /* 4. Multi-queue dormant render + late STORAGE view + matching wait:
    * With created_queue_count==2, dormant render on q1 with signal_count==1
    * incurs ZERO trailing drain, records the signal, and after late
    * STORAGE_BIT view promotion only a matching wait (not unrelated wait) on q2
    * preps it! */
   VkImage img_dorm_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   img_dorm->planes[0].addr = UINT64_C(0x9520000000);
   img_dorm->planes[0].mem = &mem_tex;

   struct vk_sync_signal sig_dorm = {
      .sync = &internal_tl,
      .signal_value = 20,
   };
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_dorm, 0, 1, 0, 1);
   struct vk_queue_submit sub_dorm = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
      .signal_count = 1,
      .signals = &sig_dorm,
   };
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_dorm, &sctx, &eff) ==
          VK_SUCCESS);
   assert(eff == &sub_dorm);
   assert(!sctx.active);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);
   assert(p_atomic_read(&dev_st->stats.submit_prepends) == 0);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);
   p_atomic_set(&q1.drm.signalled_value, 15); /* still in-flight */

   hk_g17p_storage_note_storage_view(m.dev, img_dorm);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 106,
                                            &sub_unrelated, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);

   struct vk_sync_wait w_dorm = {
      .sync = &internal_tl,
      .wait_value = 20,
   };
   struct vk_queue_submit sub_wait_dorm = {
      .wait_count = 1,
      .waits = &w_dorm,
   };
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 107,
                                            &sub_wait_dorm, &cmd.g17p_storage,
                                            &prep, NULL);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_dorm);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_DestroyImage(device, img_tex_h, NULL);
   hk_DestroyImage(device, img_buf_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_intra_cb_dormant_uab_promotion(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgX_h = VK_NULL_HANDLE, imgY_h = VK_NULL_HANDLE,
           imgZ_h = VK_NULL_HANDLE, imgW_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgX_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgY_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgZ_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgW_h) == VK_SUCCESS);
   struct hk_image *imgX = hk_image_from_handle(imgX_h);
   struct hk_image *imgY = hk_image_from_handle(imgY_h);
   struct hk_image *imgZ = hk_image_from_handle(imgZ_h);
   struct hk_image *imgW = hk_image_from_handle(imgW_h);
   imgX->planes[0].addr = UINT64_C(0x9600000000);
   imgY->planes[0].addr = UINT64_C(0x9610000000);
   imgZ->planes[0].addr = UINT64_C(0x9620000000);
   imgW->planes[0].addr = UINT64_C(0x9630000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_cs cs_render = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_storage = { .type = HK_CS_CDM, .cmd = &cmd };
   list_addtail(&cs_render.node, &cmd.control_streams);

   /* 1. Record dormant render to imgX in cs_render, then storage compute
    * shader before cs_storage while imgX has NO STORAGE_BIT view yet. */
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgX, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dormant_untracked);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.g17p_storage.dormant_untracked);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_intra_cb,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic =
         cmd.g17p_storage.dormant_intra_cb.data;
      assert(ic->entry.image == imgX);
      assert(ic->after_cs == &cs_render);
      assert(!ic->entry.reset_only);
   }
   list_addtail(&cs_storage.node, &cmd.control_streams);

   /* While still dormant at submit: ZERO pre-CB prep, ZERO intra-CB splice! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(intra.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   /* Clear device state, create STORAGE_BIT view on imgX AFTER recording and
    * BEFORE submitting the exact same CB (update-after-bind / descriptor
    * buffer pattern). */
   util_dynarray_clear(&dev_st->dormant);
   p_atomic_set(&dev_st->dormant_count, 0);
   __atomic_store_n(&imgX->g17p_storage_ever_compressed, 0u, __ATOMIC_SEQ_CST);
   hk_g17p_storage_note_storage_view(m.dev, imgX);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 2, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic = intra.data;
      assert(ic->entry.image == imgX);
      assert(ic->after_cs == &cs_render);
   }
   /* imgX was decompressed intra-CB and not re-dirtied after cs_storage. */
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&intra);

   /* 2. Dormant render -> storage shader -> SECOND dormant render in same CB:
    * late STORAGE view must emit BOTH the intra-CB splice after cs_render AND
    * leave imgY dirty at end-of-CB for subsequent CBs! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   struct hk_cs cs_r1 = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_s1 = { .type = HK_CS_CDM, .cmd = &cmd };
   struct hk_cs cs_r2 = { .type = HK_CS_VDM, .cmd = &cmd };
   list_addtail(&cs_r1.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgY, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   list_addtail(&cs_s1.node, &cmd.control_streams);
   list_addtail(&cs_r2.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgY, 0, 1, 0, 1);
   assert(cmd.g17p_storage.dormant_untracked);

   hk_g17p_storage_note_storage_view(m.dev, imgY);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 3, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &cs_r1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)dev_st->dirty.data)->image ==
          imgY);
   util_dynarray_clear(&intra);
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);

   /* 3. Dormant UNDEFINED barrier before any stream (after_cs == NULL) +
    * storage shader -> late STORAGE view emits pre-CB reset_only in prep! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   VkImageMemoryBarrier2 b_undef_Z = make_img_barrier(
      imgZ_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep_Z = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_Z,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_Z);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   hk_g17p_storage_note_storage_view(m.dev, imgZ);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 4, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(intra.size == 0);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgZ);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->reset_only);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 4. Graphics storage shader in a subsequent render pass records after_cs
    * pointing strictly before the storage-using render pass VDM stream. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   list_inithead(&cmd.control_streams);
   struct hk_cs cs_w0 = { .type = HK_CS_VDM, .cmd = &cmd };
   struct hk_cs cs_w1 = { .type = HK_CS_VDM, .cmd = &cmd };
   list_addtail(&cs_w0.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgW, 0, 1, 0, 1);
   list_addtail(&cs_w1.node, &cmd.control_streams);
   cmd.current_cs.gfx = &cs_w1;
   hk_g17p_storage_flush_dirty_gfx(&cmd);
   cmd.current_cs.gfx = NULL;
   hk_g17p_storage_note_storage_view(m.dev, imgW);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 5, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &cs_w0);
   util_dynarray_clear(&intra);

   hk_DestroyImage(device, imgX_h, NULL);
   hk_DestroyImage(device, imgY_h, NULL);
   hk_DestroyImage(device, imgZ_h, NULL);
   hk_DestroyImage(device, imgW_h, NULL);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_demoted_uncomp_write_vs_stale_compressed_cb(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9700000000);
   hk_g17p_storage_note_storage_view(m.dev, img);

   struct hk_cmd_buffer cbA = {0}, cbB = {0}, cbC = {0}, cbD = {0};
   cbA.vk.base.device = &m.dev->vk;
   cbB.vk.base.device = &m.dev->vk;
   cbC.vk.base.device = &m.dev->vk;
   cbD.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cbA.g17p_storage);
   hk_g17p_storage_cmd_init(&cbB.g17p_storage);
   hk_g17p_storage_cmd_init(&cbC.g17p_storage);
   hk_g17p_storage_cmd_init(&cbD.g17p_storage);

   /* CB A recorded BEFORE demotion: writes compressed and leaves img dirty. */
   assert(!hk_g17p_storage_should_write_uncompressed(&cbA, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_mark_dirty(&cbA, img, 0, 1, 0, 1);

   /* Demote img via 2 real decompresses. */
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);

   /* CB B recorded AFTER demotion: chooses uncompressed EOT and records an
    * uncomp_writes guard (no storage shader in CB B). */
   assert(hk_g17p_storage_should_write_uncompressed(&cbB, img, 0, 1, 0, 1));
   assert(!cbB.g17p_storage.uses_storage_shader);
   assert(util_dynarray_num_elements(&cbB.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   /* 1. Submit pre-demotion CB A, then demoted CB B -> prep MUST decompress
    * img before CB B runs so uncompressed tiles never overwrite compressed
    * metadata, and dev_st->dirty is cleared! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&img->g17p_storage_dev_dirty) == 0);
   util_dynarray_clear(&prep);

   /* 2. Steady-state re-submit of CB B -> ZERO prep! */
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);

   /* 3. SIMULTANEOUS_USE re-submit of CB A -> CB B -> prep decompresses again! */
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbB.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 4. Intra-CB safety: if CB C already wrote compressed to img, switching to
    * uncompressed mid-CB MUST be refused even if uncomp_mips was concurrently
    * set on another thread. */
   hk_g17p_storage_cmd_mark_dirty(&cbC, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(!hk_g17p_storage_should_write_uncompressed(&cbC, img, 0, 1, 0, 1));

   /* 5. A barrier cleaning img AFTER an uncompressed write in CB D must NOT go
    * into clean_before_storage and suppress CB D's pre-CB flush of CB A. */
   assert(hk_g17p_storage_should_write_uncompressed(&cbD, img, 0, 1, 0, 1));
   hk_g17p_storage_cmd_mark_clean(&cbD, img, 0, 1, 0, 1);
   assert(cbD.g17p_storage.clean_before_storage.size == 0);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbA.g17p_storage, &prep);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cbD.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep, struct hk_g17p_storage_dirty_entry) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cbA.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbB.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbC.g17p_storage);
   hk_g17p_storage_cmd_fini(&cbD.g17p_storage);
   mock_device_finish(&m);
}

static void
test_intra_cb_dormant_cdm_no_merge_and_forget_cs(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9700000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Dormant clear on CDM S1 -> storage dispatch on CDM S2 ->
    * hk_cmd_buffer_merge_control_streams() -> vkCreateImageView(STORAGE_BIT) ->
    * submit -> S1 and S2 MUST NOT merge and decompress runs strictly between
    * S1 and S2! */
   struct hk_cs s1 = { .type = HK_CS_CDM, .cmd = &cmd };
   struct hk_cs s2 = { .type = HK_CS_CDM, .cmd = &cmd };
   list_addtail(&s1.node, &cmd.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cmd);
   list_addtail(&s2.node, &cmd.control_streams);

   assert(s1.g17p_storage_no_merge);
   hk_cmd_buffer_merge_control_streams(&cmd);

   /* Verify S1 and S2 were NOT merged. */
   unsigned cs_count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd.control_streams, node)
      ++cs_count;
   assert(cs_count == 2);
   assert(list_first_entry(&cmd.control_streams, struct hk_cs, node) == &s1);
   assert(list_last_entry(&cmd.control_streams, struct hk_cs, node) == &s2);

   hk_g17p_storage_note_storage_view(m.dev, img);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   assert(((struct hk_g17p_storage_intra_cb_entry *)intra.data)->after_cs ==
          &s1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&intra);

   /* Forgetting S1 drops the dormant_intra_cb checkpoint so Step 6 cleanly
    * promotes the entry to dev_st->dirty instead of dangling or pre-CB prep. */
   hk_g17p_storage_cmd_forget_cs(&cmd.g17p_storage, &s1);
   assert(cmd.g17p_storage.dormant_intra_cb.size == 0);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 2, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(intra.size == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);

   /* Internal host-AS queue excluded from created_queue_count. */
   struct hk_queue q_app = {0}, q_host_as = {0};
   hk_g17p_storage_queue_init(m.dev, &q_app, false);
   hk_g17p_storage_queue_init(m.dev, &q_host_as, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);
   hk_g17p_storage_queue_mark_internal(m.dev, &q_host_as);
   assert(p_atomic_read(&dev_st->created_queue_count) == 1);
   hk_g17p_storage_queue_finish(m.dev, &q_host_as);
   hk_g17p_storage_queue_finish(m.dev, &q_app);
   assert(p_atomic_read(&dev_st->created_queue_count) == 0);

   hk_DestroyImage(device, img_h, NULL);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_disjoint_multiplanar_mem_binds_refcount(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* Create a 2-plane DISJOINT image Y (not admitted to g17p_storage_decomp). */
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_DISJOINT_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .extent = { 256, 256, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage imgY_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgY_h) == VK_SUCCESS);
   struct hk_image *imgY = hk_image_from_handle(imgY_h);
   assert(!imgY->g17p_storage_decomp);
   assert(imgY->plane_count == 2);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 0);

   struct hk_device_memory mem0 = {0}, mem1 = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem0, imgY, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem1, imgY, 0, 4096);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 2);
   assert(util_dynarray_num_elements(&dev_st->mem_binds,
                                     struct hk_g17p_storage_mem_bind) == 2);

   /* Free mem0 before destroying Y: count decrements to 1 (NOT 0), and
    * {mem1, Y} stays tracked so hk_DestroyImage(Y) still calls forget_image! */
   hk_g17p_storage_dev_forget_memory(m.dev, &mem0);
   assert(p_atomic_read(&imgY->g17p_storage_mem_bind_count) == 1);
   assert(util_dynarray_num_elements(&dev_st->mem_binds,
                                     struct hk_g17p_storage_mem_bind) == 1);

   /* Destroy Y: must purge {mem1, Y} so mem_binds has zero dangling pointers. */
   hk_DestroyImage(device, imgY_h, NULL);
   assert(dev_st->mem_binds.size == 0);

   /* Freeing mem1 afterwards must not touch freed Y. */
   hk_g17p_storage_dev_forget_memory(m.dev, &mem1);
   assert(dev_st->mem_binds.size == 0);

   mock_device_finish(&m);
}

static void
test_deferred_clear_dormant_and_demoted_unclean(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_dorm_h = VK_NULL_HANDLE, img_dem_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_dem_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   struct hk_image *img_dem = hk_image_from_handle(img_dem_h);
   img_dorm->planes[0].addr = UINT64_C(0x9800000000);
   img_dem->planes[0].addr = UINT64_C(0x9810000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* 1. Dormant image (view_created == 0) with pending deferred clear:
    * hk_g17p_storage_flush_dirty_compute() MUST invoke hk_flush_deferred_clears
    * (observable via deferred_clear_hold being cleared on entry even when
    * deferred_clear_flushing short-circuits GPU emission in this mock). */
   cmd.state.deferred_clear[0].image = img_dorm;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   /* 2. Demoted image with uncomp_mips == 0 (unclean metadata):
    * hk_g17p_storage_flush_dirty_compute() MUST also flush deferred clears! */
   hk_g17p_storage_note_storage_view(m.dev, img_dem);
   hk_g17p_storage_note_decompress(m.dev, img_dem, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img_dem, 0, 1, 0, 1);
   assert(p_atomic_read(&img_dem->g17p_storage_demoted) == 1);
   __atomic_store_n(&img_dem->g17p_storage_uncomp_mips, 0u, __ATOMIC_RELEASE);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = img_dem;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   /* 3. Demoted image with uncomp_mips != 0 still flushes deferred clears
    * unconditionally to close any concurrent uncomp_mips clear TOCTOU, while
    * a non-g17p_storage_decomp image still skips the early flush. */
   __atomic_store_n(&img_dem->g17p_storage_uncomp_mips, 1u, __ATOMIC_RELEASE);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = img_dem;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(!cmd.state.deferred_clear_hold);

   struct hk_image img_plain = {0};
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.state.deferred_clear[0].image = &img_plain;
   cmd.state.deferred_clear_count = 1;
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_count = 0;
   cmd.state.deferred_clear_flushing = false;
   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_DestroyImage(device, img_dem_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_aborted_cb_no_record_time_mutation_and_submit_uncomp_verify(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE, img_alias_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_alias_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   struct hk_image *img_alias = hk_image_from_handle(img_alias_h);
   img->planes[0].addr = UINT64_C(0x9900000000);
   img_alias->planes[0].addr = UINT64_C(0x9910000000);
   hk_g17p_storage_note_storage_view(m.dev, img);

   /* 1. Record CB_abort with UNDEFINED clean + 2 recorded decompresses, then
    * reset/destroy it WITHOUT submitting. Neither uncomp_mips nor
    * decompress_count/demoted may be mutated at record time! */
   struct hk_cmd_buffer cb_abort = {0}, cb_real = {0};
   cb_abort.vk.base.device = &m.dev->vk;
   cb_real.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_abort.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_real.g17p_storage);

   hk_g17p_storage_cmd_mark_clean(&cb_abort, img, 0, 1, 0, 1);
   struct hk_g17p_storage_dirty_entry dec_rec = {
      .image = img,
      .base_mip = 0,
      .mip_count = 1,
      .base_layer = 0,
      .layer_count = 1,
   };
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);

   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 0);

   /* Abort CB_abort without submitting. */
   hk_g17p_storage_cmd_reset(&cb_abort.g17p_storage);

   /* CB_real's UNDEFINED -> COLOR_ATTACHMENT MUST still require BAR_RESET! */
   bool acq = false;
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   assert(hk_g17p_storage_classify_barrier(&cb_real.g17p_storage, img, &b_undef,
                                           0, &acq) ==
          HK_G17P_STORAGE_BAR_RESET);

   /* 2. Now actually SUBMIT a CB with 2 recorded decompresses: submit-time
    * updates uncomp_mips AND latches demoted == 1! */
   hk_g17p_storage_cmd_mark_clean(&cb_abort, img, 0, 1, 0, 1);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   util_dynarray_append_typed(&cb_abort.g17p_storage.decompresses,
                              struct hk_g17p_storage_dirty_entry, dec_rec);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_abort.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   assert(p_atomic_read(&img->g17p_storage_decompress_count) == 2);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);

   /* 3. Record CB_real while demoted & uncomp_mips == 1 (uncompressed write),
    * then invalidate uncomp_mips before submit via an overlapping alias bind
    * while dev_st->dirty and dev_st->dormant are empty. Submit-time MUST emit
    * reset_only prep before CB_real executes! */
   assert(hk_g17p_storage_should_write_uncompressed(&cb_real, img, 0, 1, 0, 1));
   assert(util_dynarray_num_elements(&cb_real.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   struct hk_device_memory mem_shared = {0};
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img, 0, 4096);
   hk_g17p_storage_note_image_bind(m.dev, &mem_shared, img_alias, 0, 4096);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb_real.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == img);
      assert(pe->reset_only);
   }
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   util_dynarray_clear(&prep);

   hk_g17p_storage_dev_forget_memory(m.dev, &mem_shared);
   hk_DestroyImage(device, img_h, NULL);
   hk_DestroyImage(device, img_alias_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cb_abort.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_real.g17p_storage);
   mock_device_finish(&m);
}

static void
test_multiqueue_earlier_wait_transitive_and_many_signals(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0}, q1 = {0}, q2 = {0}, q_unsync = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   hk_g17p_storage_queue_init(m.dev, &q_unsync, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 4);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync s1 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s2 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s_tl = { .type = &mock_syncobj_type,
                           .flags = VK_SYNC_IS_TIMELINE };
   struct vk_sync s_extra[24];
   for (unsigned i = 0; i < ARRAY_SIZE(s_extra); ++i)
      s_extra[i] = (struct vk_sync){ .type = &mock_syncobj_type, .flags = 0 };

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   struct hk_cmd_buffer cb_render = {0}, cb_noop = {0}, cb_storage = {0};
   cb_render.vk.base.device = &m.dev->vk;
   cb_noop.vk.base.device = &m.dev->vk;
   cb_storage.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_render.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_noop.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_storage.g17p_storage);
   cb_storage.g17p_storage.uses_storage_shader = true;

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;

   /* Case A: Earlier wait on same queue (Q0:CB1(S1) -> view -> Q1:CB2(wait S1,
    * non-storage) -> Q1:CB3(no waits, storage)). */
   {
      VkImage imgA_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
      struct hk_image *imgA = hk_image_from_handle(imgA_h);
      imgA->planes[0].addr = UINT64_C(0x9a00000000);

      hk_g17p_storage_cmd_reset(&cb_render.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb_render, imgA, 0, 1, 0, 1);
      struct vk_command_buffer *cbs_r[1] = { &cb_render.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_r,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      assert(eff == &sub1);
      p_atomic_set(&q0.drm.signalled_value, 5);
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 10);

      /* Q1 submits non-storage CB2 waiting on S1 BEFORE storage view creation
       * (verifies submit_prepare fast-path still tracks waits on dormant!). */
      struct vk_command_buffer *cbs_n[1] = { &cb_noop.vk };
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_queue_submit sub2 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_n,
         .wait_count = 1,
         .waits = &wait1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub2, &sctx, &eff) ==
             VK_SUCCESS);
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 1);

      /* Promote imgA to dev_st->dirty (Q0 still in-flight at 5 < 10). */
      hk_g17p_storage_note_storage_view(m.dev, imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Unsynchronized q_unsync MUST NOT pop imgA. */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q_unsync, 500, NULL, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Q1 submits CB3 with wait_count == 0 and storage shader: MUST pop imgA
       * because Q1 already observed Q0 >= 10 in CB2! */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q1, 501, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgA_h, NULL);
   }

   /* Case B: Transitive 3-queue chain (Q0:CB1(S1) -> Q1:CB2(wait S1, sig S2)
    * -> Q2:CB3(wait S2, storage)) AND >16 intervening signals on Q0! */
   {
      VkImage imgB_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
      struct hk_image *imgB = hk_image_from_handle(imgB_h);
      imgB->planes[0].addr = UINT64_C(0x9a10000000);

      hk_g17p_storage_cmd_reset(&cb_render.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb_render, imgB, 0, 1, 0, 1);
      struct vk_command_buffer *cbs_r[1] = { &cb_render.vk };
      struct vk_sync_signal sig_tl = { .sync = &s_tl, .signal_value = 30 };
      struct vk_queue_submit sub_q0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs_r,
         .signal_count = 1,
         .signals = &sig_tl,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub_q0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 15); /* still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 30);

      /* 24 intervening signalling submits on Q0 (exceeds old 16-entry ring!). */
      for (unsigned k = 0; k < ARRAY_SIZE(s_extra); ++k) {
         struct vk_sync_signal se = { .sync = &s_extra[k] };
         struct vk_queue_submit sub_e = {
            .signal_count = 1,
            .signals = &se,
         };
         assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub_e, &sctx,
                                               &eff) == VK_SUCCESS);
         hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 31 + k);
      }

      /* Q1 relays s_tl@30 -> s2 with a 0-CB submit! */
      struct vk_sync_wait wait_tl = { .sync = &s_tl, .wait_value = 30 };
      struct vk_sync_signal sig2 = { .sync = &s2 };
      struct vk_queue_submit sub_q1 = {
         .wait_count = 1,
         .waits = &wait_tl,
         .signal_count = 1,
         .signals = &sig2,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_q1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 1); /* Q1 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);

      /* Promote imgB to dirty while Q0 and Q1 are both still in-flight. */
      hk_g17p_storage_note_storage_view(m.dev, imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      /* Q2 waiting on S2 transitively observes Q0 >= 30 and MUST pop imgB! */
      struct vk_sync_wait wait2 = { .sync = &s2 };
      struct vk_queue_submit sub_q2 = {
         .wait_count = 1,
         .waits = &wait2,
      };
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q2, 600, &sub_q2, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgB_h, NULL);
   }

   hk_g17p_storage_queue_finish(m.dev, &q_unsync);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_g17p_storage_queue_finish(m.dev, &q0);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cb_render.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_noop.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_storage.g17p_storage);
   mock_device_finish(&m);
}

static void
test_dormant_reset_subset_split_and_buf_alias_eviction(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   /* 1. 2-mip dormant image: UNDEFINED on mips 0..1 + render mip 0 MUST split
    * reset_only to mip 1 only (zero overlap with mip 0 full decompress!). */
   VkImageCreateInfo ci2 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci2.mipLevels = 2;
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci2, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci2, NULL, &imgB_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   imgA->planes[0].addr = UINT64_C(0x9b00000000);
   imgB->planes[0].addr = UINT64_C(0x9b10000000);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   VkImageMemoryBarrier2 b_undef_A = make_img_barrier(
      imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_A.subresourceRange.levelCount = 2;
   VkDependencyInfo dep_A = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_A,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_A);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgA, 0, 1, 0, 1);

   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_dirty,
                                     struct hk_g17p_storage_dirty_entry) == 2);
   bool saw_mip0_full = false, saw_mip1_reset = false;
   util_dynarray_foreach(&cmd.g17p_storage.dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->base_mip == 0 && e->mip_count == 1 && !e->reset_only)
         saw_mip0_full = true;
      if (e->base_mip == 1 && e->mip_count == 1 && e->reset_only)
         saw_mip1_reset = true;
   }
   assert(saw_mip0_full && saw_mip1_reset);

   /* 2. Companion bug: UNDEFINED on mips 0..1 while dormant, then mid-CB
    * STORAGE_BIT view creation, then render mip 0 MUST preserve mip 1's
    * reset_only instead of dropping the whole superset! */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   VkImageMemoryBarrier2 b_undef_B = make_img_barrier(
      imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   b_undef_B.subresourceRange.levelCount = 2;
   VkDependencyInfo dep_B = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &b_undef_B,
   };
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep_B);
   hk_g17p_storage_note_storage_view(m.dev, imgB);
   hk_g17p_storage_cmd_mark_dirty(&cmd, imgB, 0, 1, 0, 1);

   assert(util_dynarray_num_elements(&cmd.g17p_storage.dirty,
                                     struct hk_g17p_storage_dirty_entry) == 2);
   saw_mip0_full = false;
   saw_mip1_reset = false;
   util_dynarray_foreach(&cmd.g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->base_mip == 0 && e->mip_count == 1 && !e->reset_only)
         saw_mip0_full = true;
      if (e->base_mip == 1 && e->mip_count == 1 && e->reset_only)
         saw_mip1_reset = true;
   }
   assert(saw_mip0_full && saw_mip1_reset);

   /* 3. Dormant buffer-aliased image: writes_buffer_mem CB flushes dormant
    * buffer-aliased image BEFORE buffer write so late STORAGE view + unrelated
    * storage shader never decompresses over live buffer data! */
   struct hk_device_memory mem_buf = {0};
   p_atomic_set(&mem_buf.has_buffer_binding, 1);
   VkImageCreateInfo ci1 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_buf_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci1, NULL, &img_buf_h) == VK_SUCCESS);
   struct hk_image *img_buf = hk_image_from_handle(img_buf_h);
   img_buf->planes[0].addr = UINT64_C(0x9b20000000);
   img_buf->planes[0].mem = &mem_buf;

   /* Intra-CB check: dep_needs_buf_alias_flush returns true even while dormant. */
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_buf, 0, 1, 0, 1);
   {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      VkDependencyInfo dep_buf = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_buf));
   }

   /* Cross-CB check: CB1 renders dormant img_buf -> CB2 writes buffer memory ->
    * img_buf is flushed BEFORE CB2 and removed from dev_st->dormant. */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.writes_buffer_mem = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == img_buf);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);
   assert(p_atomic_read(&img_buf->g17p_storage_ever_compressed) == 0);
   util_dynarray_clear(&prep);

   /* Late STORAGE_BIT view + unrelated storage shader: ZERO decompress over B! */
   hk_g17p_storage_note_storage_view(m.dev, img_buf);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   hk_g17p_storage_cmd_reset(&cmd.g17p_storage);
   cmd.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cmd.g17p_storage, &prep);
   assert(prep.size == 0);

   hk_DestroyImage(device, img_buf_h, NULL);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_barrier_classify_cache_prevents_toctou(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_dorm_h = VK_NULL_HANDLE, img_act_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_dorm_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &img_act_h) == VK_SUCCESS);
   struct hk_image *img_dorm = hk_image_from_handle(img_dorm_h);
   struct hk_image *img_act = hk_image_from_handle(img_act_h);
   img_dorm->planes[0].addr = UINT64_C(0x9c00000000);
   /* img_act addr left 0 so emit_image_range fails without touching GPU CS,
    * while img_dorm has non-zero addr. */
   hk_g17p_storage_note_storage_view(m.dev, img_act);

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cmd, img_dorm, 0, 1, 0, 1);

   VkImageMemoryBarrier2 bars[2] = {
      make_img_barrier(img_dorm_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
      make_img_barrier(img_act_h, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = bars,
   };

   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep, 0, &dst_kinds));
   assert(cmd.g17p_storage.barrier_ops.size == 2);
   assert(((uint8_t *)cmd.g17p_storage.barrier_ops.data)[0] ==
          HK_G17P_STORAGE_BAR_NONE);
   assert(((uint8_t *)cmd.g17p_storage.barrier_ops.data)[1] ==
          HK_G17P_STORAGE_BAR_RESET);

   /* Concurrent STORAGE_BIT view creation between prepare() and record():
    * re-classifying now would return BAR_DECOMPRESS, but record() MUST use
    * the cached BAR_NONE for img_dorm so no unsynchronized decompress runs! */
   hk_g17p_storage_note_storage_view(m.dev, img_dorm);
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img_dorm,
                                           &bars[0], 0, &acq) ==
          HK_G17P_STORAGE_BAR_DECOMPRESS);

   brl_discard_init_record(&cmd, &dep, dst_kinds);
   assert(cmd.g17p_storage.barrier_ops.size == 0);
   assert(!hk_g17p_storage_cmd_is_clean(&cmd.g17p_storage, img_dorm, 0, 1, 0, 1));
   assert(cmd.g17p_storage.decompresses.size == 0);
   /* img_dorm remains tracked and promotes cleanly on next storage-shader check. */
   assert(hk_g17p_storage_cmd_has_pending_dirty(&cmd));

   hk_DestroyImage(device, img_dorm_h, NULL);
   hk_DestroyImage(device, img_act_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_cross_queue_stale_producer_supersede_and_live_foreign_guard(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0}, q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);

   const struct vk_sync_type mock_syncobj_type = {
      .finish = vk_drm_syncobj_finish,
   };
   struct vk_sync s1 = { .type = &mock_syncobj_type, .flags = 0 };
   struct vk_sync s2 = { .type = &mock_syncobj_type, .flags = 0 };

   VkImageCreateInfo ci2 = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   ci2.mipLevels = 2;

   struct hk_cmd_buffer cb0 = {0}, cb1 = {0}, cb_storage = {0};
   cb0.vk.base.device = &m.dev->vk;
   cb1.vk.base.device = &m.dev->vk;
   cb_storage.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb0.g17p_storage);
   hk_g17p_storage_cmd_init(&cb1.g17p_storage);
   hk_g17p_storage_cmd_init(&cb_storage.g17p_storage);
   cb_storage.g17p_storage.uses_storage_shader = true;

   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray post_prep = UTIL_DYNARRAY_INIT;

   /* Case A: Q0 submits E0 = {A, mips 0..1, reset_only=true, Q0, P0} (sig S1);
    * Q1 waits on S1 and submits compressed render E1 = {A, mip 0, Q1, P1}.
    * Step 6 MUST supersede mip 0 of E0 via 2D subtraction (keeping mip 1).
    * After STORAGE_BIT view promotion, Q0 running an unrelated storage shader
    * while Q1 is still executing E1 MUST only reset mip 1 and NEVER touch mip 0! */
   {
      VkImage imgA_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgA_h) == VK_SUCCESS);
      struct hk_image *imgA = hk_image_from_handle(imgA_h);
      imgA->planes[0].addr = UINT64_C(0x9d00000000);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         imgA_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      b_undef.subresourceRange.levelCount = 2;
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb0, &dep);

      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 5); /* Q0 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 10);

      hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb1, imgA, 0, 1, 0, 1);
      struct vk_command_buffer *cbs1[1] = { &cb1.vk };
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs1,
         .wait_count = 1,
         .waits = &wait1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 1); /* Q1 still in-flight */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 20);

      /* E0 must have been split to {mip 1, reset_only=true, Q0} alongside
       * E1 = {mip 0, reset_only=false, Q1}. */
      assert(p_atomic_read(&dev_st->dormant_count) == 2);
      bool saw_q0_mip1 = false, saw_q1_mip0 = false;
      util_dynarray_foreach(&dev_st->dormant,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->producer_queue == &q0 && e->base_mip == 1 &&
             e->mip_count == 1 && e->reset_only)
            saw_q0_mip1 = true;
         if (e->producer_queue == &q1 && e->base_mip == 0 &&
             e->mip_count == 1 && !e->reset_only)
            saw_q1_mip0 = true;
      }
      assert(saw_q0_mip1 && saw_q1_mip0);

      /* Promote both to dev_st->dirty, then run unrelated storage shader on Q0
       * while Q1 is still executing E1. */
      hk_g17p_storage_note_storage_view(m.dev, imgA);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 700, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == imgA);
         assert(pe->base_mip == 1 && pe->mip_count == 1 && pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 1);
      util_dynarray_clear(&prep);

      /* Once Q1 retires, Q0 can flush E1 (mip 0 full decompress). */
      p_atomic_set(&q1.drm.signalled_value, 20);
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 701, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             1);
      {
         struct hk_g17p_storage_dirty_entry *pe = prep.data;
         assert(pe->image == imgA);
         assert(pe->base_mip == 0 && pe->mip_count == 1 && !pe->reset_only);
      }
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgA_h, NULL);
   }

   /* Case B: Unsynchronized overlapping foreign live entry in dev_st->dirty:
    * Step 3 AND trailing drain on Q0 MUST NOT pop E0 while live foreign E1 on
    * Q1 overlaps E0. */
   {
      VkImage imgB_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgB_h) == VK_SUCCESS);
      struct hk_image *imgB = hk_image_from_handle(imgB_h);
      imgB->planes[0].addr = UINT64_C(0x9d10000000);

      /* Reset Q1 observed clock so Q1 does not observe Q0. */
      util_dynarray_clear(&q1.g17p_storage.observed);

      VkImageMemoryBarrier2 b_undef = make_img_barrier(
         imgB_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
      b_undef.subresourceRange.levelCount = 2;
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &b_undef,
      };
      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_note_barrier(&cb0, &dep);

      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 10); /* in-flight < 15 */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 15);

      hk_g17p_storage_cmd_reset(&cb1.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb1, imgB, 0, 1, 0, 1);
      struct vk_command_buffer *cbs1[1] = { &cb1.vk };
      struct vk_queue_submit sub1 = {
         .command_buffer_count = 1,
         .command_buffers = cbs1,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q1.drm.signalled_value, 20); /* in-flight < 30 */
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 30);

      hk_g17p_storage_note_storage_view(m.dev, imgB);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* Unrelated storage shader on Q0 MUST NOT flush E0 over live Q1! */
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 710, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* Trailing drain on Q0 MUST ALSO refuse to flush E0 over live Q1! */
      hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, &q0, false, &post_prep);
      assert(post_prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 2);

      /* After Q1 retires, Q0 can safely flush both. */
      p_atomic_set(&q1.drm.signalled_value, 30);
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q0, 711, NULL, &cb_storage.g17p_storage, &prep, NULL);
      assert(util_dynarray_num_elements(&prep,
                                        struct hk_g17p_storage_dirty_entry) ==
             2);
      assert(p_atomic_read(&dev_st->dirty_count) == 0);
      util_dynarray_clear(&prep);
      hk_DestroyImage(device, imgB_h, NULL);
   }

   /* Case C: Failed submit with untouched=true drops failed sync_signals entry
    * (including copied transitive clocks) AND rolls back queue->observed! */
   {
      VkImage imgC_h = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ci2, NULL, &imgC_h) == VK_SUCCESS);
      struct hk_image *imgC = hk_image_from_handle(imgC_h);
      imgC->planes[0].addr = UINT64_C(0x9d20000000);

      util_dynarray_clear(&q1.g17p_storage.observed);
      util_dynarray_clear(&q2.g17p_storage.observed);

      hk_g17p_storage_cmd_reset(&cb0.g17p_storage);
      hk_g17p_storage_cmd_mark_dirty(&cb0, imgC, 0, 1, 0, 1);
      struct vk_command_buffer *cbs0[1] = { &cb0.vk };
      struct vk_sync_signal sig1 = { .sync = &s1 };
      struct vk_queue_submit sub0 = {
         .command_buffer_count = 1,
         .command_buffers = cbs0,
         .signal_count = 1,
         .signals = &sig1,
      };
      struct hk_g17p_storage_submit_ctx sctx;
      struct vk_queue_submit *eff = NULL;
      assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub0, &sctx, &eff) ==
             VK_SUCCESS);
      p_atomic_set(&q0.drm.signalled_value, 15); /* in-flight < 25 */
      hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 25);

      /* Q1 attempts relay wait(S1) -> signal(S2), then queue_submit FAILS! */
      struct vk_sync_wait wait1 = { .sync = &s1 };
      struct vk_sync_signal sig2 = { .sync = &s2 };
      struct vk_queue_submit sub_fail = {
         .wait_count = 1,
         .waits = &wait1,
         .signal_count = 1,
         .signals = &sig2,
      };
      assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub_fail, &sctx,
                                            &eff) == VK_SUCCESS);
      hk_g17p_storage_submit_retire(m.dev, &q1, &sctx,
                                    VK_ERROR_OUT_OF_HOST_MEMORY, 0);

      /* Q1's observed vector clock MUST be rolled back, and S2 MUST NOT exist
       * in sync_signals with Q0's copied transitive clock! */
      assert(q1.g17p_storage.observed.size == 0);
      bool found_s2 = false;
      util_dynarray_foreach(&dev_st->sync_signals,
                            struct hk_g17p_storage_sync_signal, sig) {
         if (sig->sync == &s2)
            found_s2 = true;
      }
      assert(!found_s2);

      /* Promote imgC: Q2 waiting on failed S2 MUST NOT falsely observe Q0! */
      hk_g17p_storage_note_storage_view(m.dev, imgC);
      struct vk_sync_wait wait2 = { .sync = &s2 };
      struct vk_queue_submit sub_q2 = {
         .wait_count = 1,
         .waits = &wait2,
      };
      hk_g17p_storage_dev_apply_cmd_state_full(
         m.dev, dev_st, &q2, 720, &sub_q2, &cb_storage.g17p_storage, &prep,
         NULL);
      assert(prep.size == 0);
      assert(p_atomic_read(&dev_st->dirty_count) == 1);

      hk_DestroyImage(device, imgC_h, NULL);
   }

   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_g17p_storage_queue_finish(m.dev, &q0);
   util_dynarray_fini(&prep);
   util_dynarray_fini(&post_prep);
   hk_g17p_storage_cmd_fini(&cb0.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_storage.g17p_storage);
   mock_device_finish(&m);
}

static void
test_buf_alias_deferred_clear_flushes_at_barrier(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);

   struct hk_device_memory mem_shared = {0};
   p_atomic_set(&mem_shared.has_buffer_binding, 1);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   /* No VK_IMAGE_CREATE_ALIAS_BIT: single-queue disjoint-lifetime buffer alias. */
   assert(!(ci.flags & VK_IMAGE_CREATE_ALIAS_BIT));
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9e00000000);
   img->planes[0].mem = &mem_shared;

   struct hk_buffer buf_alias = {0}, buf_disjoint = {0};
   vk_object_base_init(&m.dev->vk, &buf_alias.vk.base, VK_OBJECT_TYPE_BUFFER);
   vk_object_base_init(&m.dev->vk, &buf_disjoint.vk.base,
                       VK_OBJECT_TYPE_BUFFER);
   buf_alias.vk.device_address = UINT64_C(0x9e00000000);
   buf_alias.vk.size = 4096;
   buf_disjoint.vk.device_address = UINT64_C(0x9f00000000);
   buf_disjoint.vk.size = 4096;

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   cmd.vk.pool = &pool;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Pending deferred clear on buffer-aliased image A; dirty and dormant_dirty
    * are BOTH empty! */
   cmd.state.deferred_clear[0].image = img;
   cmd.state.deferred_clear[0].base_mip_level = 0;
   cmd.state.deferred_clear[0].base_array_layer = 0;
   cmd.state.deferred_clear_count = 1;
   assert(cmd.g17p_storage.dirty.size == 0);
   assert(cmd.g17p_storage.dormant_dirty.size == 0);

   VkBufferMemoryBarrier2 bb_alias = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .buffer = hk_buffer_to_handle(&buf_alias),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   VkDependencyInfo dep_buf = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb_alias,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_buf));

   VkBufferMemoryBarrier2 bb_disjoint = bb_alias;
   bb_disjoint.buffer = hk_buffer_to_handle(&buf_disjoint);
   VkDependencyInfo dep_disjoint = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bb_disjoint,
   };
   assert(!hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_disjoint));

   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   VkDependencyInfo dep_mem = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   assert(hk_g17p_storage_dep_needs_buf_alias_flush(&cmd, &dep_mem));

   /* brl_discard_init_prepare() MUST return true, set barrier_buf_alias_flush,
    * request HK_SYNC_ALL, and invoke hk_flush_deferred_clears() (clearing
    * deferred_clear_hold) BEFORE brl_discard_init_record() decompresses A! */
   cmd.state.deferred_clear_flushing = true;
   cmd.state.deferred_clear_hold = true;
   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&cmd, &dep_buf, 0, &dst_kinds));
   assert(cmd.g17p_storage.barrier_buf_alias_flush);
   assert(dst_kinds == HK_SYNC_ALL);
   assert(!cmd.state.deferred_clear_hold);

   cmd.state.deferred_clear_count = 0;
   cmd.state.deferred_clear_flushing = false;
   vk_object_base_finish(&buf_disjoint.vk.base);
   vk_object_base_finish(&buf_alias.vk.base);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_reusable_cb_demoted_late_buffer_bind_meta_uncomp_safe(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;

   struct hk_queue q0 = {0};
   hk_g17p_storage_queue_init(m.dev, &q0, false);

   struct hk_device_memory mem = {0};
   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9f10000000);
   img->planes[0].mem = &mem;

   /* Demote img with proven tile_uncompressed metadata (uncomp_mips == 1) and
    * no buffer binding yet. */
   hk_g17p_storage_note_storage_view(m.dev, img);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   hk_g17p_storage_note_decompress(m.dev, img, 0, 1, 0, 1);
   assert(p_atomic_read(&img->g17p_storage_demoted) == 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);

   /* Record reusable CB with skipped UNDEFINED -> COLOR_ATTACHMENT barrier
    * (stored in uncomp_writes; all other cmd arrays empty). */
   struct hk_cmd_buffer cb = {0};
   cb.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb.g17p_storage);
   VkImageMemoryBarrier2 b_undef = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cb.g17p_storage, img, &b_undef, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   hk_g17p_storage_cmd_note_skipped_undef(&cb, img, &b_undef.subresourceRange);
   assert(util_dynarray_num_elements(&cb.g17p_storage.uncomp_writes,
                                     struct hk_g17p_storage_dirty_entry) == 1);

   /* Before any buffer binds to mem: submit_prepare takes the zero-overhead
    * fast path (does NOT increment stats.submits) and Step 3a emits 0 prep. */
   struct vk_command_buffer *cbs[1] = { &cb.vk };
   struct vk_queue_submit sub = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub, &sctx, &eff) ==
          VK_SUCCESS);
   assert(eff == &sub);
   assert(p_atomic_read(&dev_st->stats.submits) == 0);
   hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 1);

   /* Late VkBuffer B binds to mem (setting has_buffer_binding = 1 WITHOUT
    * clearing img->g17p_storage_uncomp_mips, matching hk_BindBufferMemory2). */
   p_atomic_set(&mem.has_buffer_binding, 1);
   assert(__atomic_load_n(&img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          1);

   /* 1. Step 3a MUST use image_range_meta_uncomp_safe() and emit reset_only
    * prep before re-submitting reusable CB! */
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state(dev_st, &cb.g17p_storage, &prep);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   {
      struct hk_g17p_storage_dirty_entry *pe = prep.data;
      assert(pe->image == img);
      assert(pe->reset_only);
   }
   util_dynarray_fini(&prep);

   /* 2. cmd_has_g17p_storage_state() in submit_prepare MUST ALSO use
    * image_range_meta_uncomp_safe() and enter the submit path (not early-out)
    * even when dev_st->dirty and dev_st->dormant are empty! */
   img->planes[0].addr = 0; /* skip GPU CS emission in mock submit_prepare */
   assert(hk_g17p_storage_submit_prepare(m.dev, &q0, &sub, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->stats.submits) == 1);
   hk_g17p_storage_submit_retire(m.dev, &q0, &sctx, VK_SUCCESS, 2);

   hk_g17p_storage_queue_finish(m.dev, &q0);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cb.g17p_storage);
   mock_device_finish(&m);
}

static struct hk_image *mock_pool_check_img;
static uint32_t mock_pool_observed_uncomp_mips;
static uint32_t mock_pool_calls;

static VKAPI_ATTR VkResult VKAPI_CALL
mock_fail_create_command_pool(VkDevice _device,
                              const VkCommandPoolCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkCommandPool *pCommandPool)
{
   (void)_device;
   (void)pCreateInfo;
   (void)pAllocator;
   (void)pCommandPool;
   mock_pool_calls++;
   if (mock_pool_check_img) {
      mock_pool_observed_uncomp_mips = __atomic_load_n(
         &mock_pool_check_img->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE);
   }
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void
test_dormant_undef_barrier_records_open_cs(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R8G8B8A8_UNORM);
   VkImage img_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &img_h) == VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(img_h);
   img->planes[0].addr = UINT64_C(0x9f20000000);
   assert(p_atomic_read(&img->g17p_storage_view_created) == 0);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   list_inithead(&cmd.control_streams);
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   /* Earlier compute dispatch left CDM stream cs1 open. */
   struct hk_cs cs1 = { .type = HK_CS_CDM, .cmd = &cmd };
   cs1.stats.cmds = 1;
   list_addtail(&cs1.node, &cmd.control_streams);
   cmd.current_cs.cs = &cs1;

   /* Dormant UNDEFINED -> GENERAL barrier must record dormant_open_cs = cs1. */
   VkImageMemoryBarrier2 bar = make_img_barrier(
      img_h, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };
   bool acq = false;
   assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, img, &bar, 0,
                                           &acq) == HK_G17P_STORAGE_BAR_NONE);
   hk_g17p_storage_cmd_note_barrier(&cmd, &dep);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_dirty,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(cmd.g17p_storage.dormant_open_cs == &cs1);

   /* Subsequent storage dispatch in the same CB must close cs1 and place the
    * reset_only checkpoint strictly AFTER cs1 (never prepended before cs1). */
   hk_g17p_storage_flush_dirty_compute(&cmd);
   assert(cmd.current_cs.cs == NULL);
   assert(cmd.g17p_storage.dormant_open_cs == NULL);
   assert(cs1.g17p_storage_no_merge);
   assert(util_dynarray_num_elements(&cmd.g17p_storage.dormant_intra_cb,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic =
         cmd.g17p_storage.dormant_intra_cb.data;
      assert(ic->entry.image == img);
      assert(ic->entry.reset_only);
      assert(ic->after_cs == &cs1);
   }

   /* After late STORAGE_BIT view creation, Step 3b emits intra-CB reset after
    * cs1 (prep_out stays empty, so nothing runs before cs1). */
   hk_g17p_storage_note_storage_view(m.dev, img);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, NULL, 1, NULL,
                                            &cmd.g17p_storage, &prep, &intra);
   assert(prep.size == 0);
   assert(util_dynarray_num_elements(&intra,
                                     struct hk_g17p_storage_intra_cb_entry) ==
          1);
   {
      struct hk_g17p_storage_intra_cb_entry *ic = intra.data;
      assert(ic->entry.image == img);
      assert(ic->entry.reset_only);
      assert(ic->after_cs == &cs1);
   }

   util_dynarray_fini(&prep);
   util_dynarray_fini(&intra);
   hk_DestroyImage(device, img_h, NULL);
   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   mock_device_finish(&m);
}

static void
test_failed_submit_drain_uncomp_mips_and_cb_intra_cleanup(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G17P);
   VkDevice device = hk_device_to_handle(m.dev);
   struct hk_g17p_storage_dev_state *dev_st = &m.dev->g17p_storage_decomp;
   m.dev->vk.dispatch_table.CreateCommandPool = mock_fail_create_command_pool;

   struct hk_queue q1 = {0}, q2 = {0};
   hk_g17p_storage_queue_init(m.dev, &q1, false);
   hk_g17p_storage_queue_init(m.dev, &q2, false);
   assert(p_atomic_read(&dev_st->created_queue_count) == 2);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage imgA_h = VK_NULL_HANDLE, imgB_h = VK_NULL_HANDLE,
           imgC_h = VK_NULL_HANDLE, imgD_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &imgA_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgB_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgC_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &imgD_h) == VK_SUCCESS);
   struct hk_image *imgA = hk_image_from_handle(imgA_h);
   struct hk_image *imgB = hk_image_from_handle(imgB_h);
   struct hk_image *imgC = hk_image_from_handle(imgC_h);
   struct hk_image *imgD = hk_image_from_handle(imgD_h);
   imgA->planes[0].addr = UINT64_C(0x9f30000000);
   imgB->planes[0].addr = UINT64_C(0x9f31000000);
   imgC->planes[0].addr = UINT64_C(0x9f32000000);
   imgD->planes[0].addr = UINT64_C(0x9f33000000);
   hk_g17p_storage_note_storage_view(m.dev, imgA);
   hk_g17p_storage_note_storage_view(m.dev, imgB);

   /* 1. Failed submit with trailing post-prep drain (multi-queue signal empties
    * dev_st->dirty and dev_st->dormant): must track stamp_submit_id, stamp
    * restored entries after restoration, and leave ZERO producer_point ==
    * UINT64_MAX entries in dev_st->dirty so other queues are never blocked. */
   struct hk_cmd_buffer cb1 = {0};
   cb1.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb1.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb1, imgA, 0, 1, 0, 1);

   struct vk_sync fake_sync = {0};
   struct vk_sync_signal sig = { .sync = &fake_sync };
   struct vk_command_buffer *cbs1[1] = { &cb1.vk };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = cbs1,
      .signal_count = 1,
      .signals = &sig,
   };
   struct hk_g17p_storage_submit_ctx sctx;
   struct vk_queue_submit *eff = NULL;
   mock_pool_check_img = NULL;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub1, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   {
      const struct hk_g17p_storage_dirty_entry *de = dev_st->dirty.data;
      assert(de->image == imgA);
      assert(de->producer_point != UINT64_MAX);
      assert(de->producer_point == 0);
   }
   assert(__atomic_load_n(&imgA->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&imgA->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&imgA->g17p_storage_demoted) == 0);

   /* Foreign queue q2 is NOT blocked by a stranded UINT64_MAX entry. */
   struct hk_cmd_buffer cb_q2 = {0};
   cb_q2.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_q2.g17p_storage);
   cb_q2.g17p_storage.uses_storage_shader = true;
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q2, 99, NULL,
                                            &cb_q2.g17p_storage, &prep, NULL);
   assert(util_dynarray_num_elements(&prep,
                                     struct hk_g17p_storage_dirty_entry) == 1);
   assert(((struct hk_g17p_storage_dirty_entry *)prep.data)->image == imgA);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   util_dynarray_clear(&prep);

   /* 2. append_prep_items() must NOT clobber g17p_storage_uncomp_mips back to
    * 1 after Steps 5/6 already cleared it for a trailing compressed render. */
   struct hk_cmd_buffer cb_seed = {0};
   cb_seed.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_seed.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb_seed, imgB, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 100, NULL,
                                            &cb_seed.g17p_storage, &prep, NULL);
   hk_g17p_storage_stamp_submit_points(dev_st, &q1, 100, 1);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   assert(__atomic_load_n(&imgB->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);

   /* cb2 runs a storage shader (Step 3 pops imgB -> sets uncomp_mips=1) and
    * then renders compressed to imgB (Step 5 clears uncomp_mips=0). Inside
    * CreateCommandPool (after append_prep_items, before submit_retire),
    * imgB->g17p_storage_uncomp_mips MUST remain 0! */
   struct hk_cmd_buffer cb2 = {0};
   cb2.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb2.g17p_storage);
   cb2.g17p_storage.uses_storage_shader = true;
   hk_g17p_storage_cmd_mark_dirty(&cb2, imgB, 0, 1, 0, 1);
   struct vk_command_buffer *cbs2[1] = { &cb2.vk };
   struct vk_queue_submit sub2 = {
      .command_buffer_count = 1,
      .command_buffers = cbs2,
   };
   mock_pool_check_img = imgB;
   mock_pool_observed_uncomp_mips = 0xdeadbeefu;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub2, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(mock_pool_observed_uncomp_mips == 0);
   assert(__atomic_load_n(&imgB->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);
   util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         de) {
      assert(de->producer_point != UINT64_MAX);
   }
   util_dynarray_clear(&dev_st->dirty);
   p_atomic_set(&dev_st->dirty_count, 0);
   p_atomic_set(&imgB->g17p_storage_dev_dirty, 0);

   /* 3. Failed cb_intra submit (restore_on_fail == false) MUST still clear
    * g17p_storage_uncomp_mips back to 0 and must NOT demote or leak dirty. */
   struct hk_cmd_buffer cb3 = {0};
   cb3.vk.base.device = &m.dev->vk;
   list_inithead(&cb3.control_streams);
   hk_g17p_storage_cmd_init(&cb3.g17p_storage);
   struct hk_cs s1 = { .type = HK_CS_CDM, .cmd = &cb3 };
   struct hk_cs s2 = { .type = HK_CS_CDM, .cmd = &cb3 };
   s1.stats.cmds = 1;
   s2.stats.cmds = 1;
   list_addtail(&s1.node, &cb3.control_streams);
   hk_g17p_storage_cmd_mark_dirty(&cb3, imgC, 0, 1, 0, 1);
   hk_g17p_storage_flush_dirty_compute(&cb3);
   list_addtail(&s2.node, &cb3.control_streams);
   hk_g17p_storage_note_storage_view(m.dev, imgC);

   struct vk_command_buffer *cbs3[1] = { &cb3.vk };
   struct vk_queue_submit sub3 = {
      .command_buffer_count = 1,
      .command_buffers = cbs3,
   };
   mock_pool_check_img = imgC;
   mock_pool_observed_uncomp_mips = 0;
   mock_pool_calls = 0;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub3, &sctx, &eff) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(mock_pool_calls == 1);
   assert(mock_pool_observed_uncomp_mips == 1);
   assert(__atomic_load_n(&imgC->g17p_storage_uncomp_mips, __ATOMIC_ACQUIRE) ==
          0);
   assert(p_atomic_read(&imgC->g17p_storage_decompress_count) == 0);
   assert(p_atomic_read(&imgC->g17p_storage_demoted) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 0);
   assert(p_atomic_read(&dev_st->inflight_count) == 0);

   /* 4. promoted_unmatched path syncs dev_st->dormant_count alongside
    * dev_st->dirty_count after dev_supersede_overlapping(..., true). */
   struct hk_cmd_buffer cb_dorm = {0};
   cb_dorm.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cb_dorm.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&cb_dorm, imgD, 0, 1, 0, 1);
   hk_g17p_storage_dev_apply_cmd_state_full(m.dev, dev_st, &q1, 101, NULL,
                                            &cb_dorm.g17p_storage, &prep, NULL);
   hk_g17p_storage_stamp_submit_points(dev_st, &q1, 101, 2);
   assert(p_atomic_read(&dev_st->dormant_count) == 1);

   struct hk_cmd_buffer cb4 = {0};
   cb4.vk.base.device = &m.dev->vk;
   list_inithead(&cb4.control_streams);
   hk_g17p_storage_cmd_init(&cb4.g17p_storage);
   struct hk_cs orphan_cs = { .type = HK_CS_CDM, .cmd = &cb4 };
   struct hk_g17p_storage_dirty_entry de_d = {
      .image = imgD,
      .base_mip = 0,
      .mip_count = 1,
      .base_layer = 0,
      .layer_count = 1,
   };
   util_dynarray_append_typed(&cb4.g17p_storage.dormant_intra_cb,
                              struct hk_g17p_storage_intra_cb_entry,
                              ((struct hk_g17p_storage_intra_cb_entry){
                                 .entry = de_d,
                                 .after_cs = &orphan_cs,
                              }));
   __atomic_store_n(&imgD->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);
   struct vk_command_buffer *cbs4[1] = { &cb4.vk };
   struct vk_queue_submit sub4 = {
      .command_buffer_count = 1,
      .command_buffers = cbs4,
   };
   mock_pool_check_img = NULL;
   assert(hk_g17p_storage_submit_prepare(m.dev, &q1, &sub4, &sctx, &eff) ==
          VK_SUCCESS);
   assert(p_atomic_read(&dev_st->dormant_count) == 0);
   assert(p_atomic_read(&dev_st->dirty_count) == 1);
   hk_g17p_storage_submit_retire(m.dev, &q1, &sctx, VK_SUCCESS, 3);

   util_dynarray_fini(&prep);
   hk_g17p_storage_queue_finish(m.dev, &q2);
   hk_g17p_storage_queue_finish(m.dev, &q1);
   hk_DestroyImage(device, imgA_h, NULL);
   hk_DestroyImage(device, imgB_h, NULL);
   hk_DestroyImage(device, imgC_h, NULL);
   hk_DestroyImage(device, imgD_h, NULL);
   hk_g17p_storage_cmd_fini(&cb1.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_q2.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_seed.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb2.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb3.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb_dorm.g17p_storage);
   hk_g17p_storage_cmd_fini(&cb4.g17p_storage);
   mock_device_finish(&m);
}

static void
test_multipass_hdr_retention_and_non_storage_general_barriers(void)
{
   struct mock_device m;
   mock_device_init(&m, AGX_CHIP_G15S);
   VkDevice device = hk_device_to_handle(m.dev);

   VkImageCreateInfo ci = base_storage_rt_info(VK_FORMAT_R16G16B16A16_SFLOAT);
   VkImage hdr_h = VK_NULL_HANDLE, uav_h = VK_NULL_HANDLE, dormant_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &ci, NULL, &hdr_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &uav_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &ci, NULL, &dormant_h) == VK_SUCCESS);
   struct hk_image *hdr = hk_image_from_handle(hdr_h);
   struct hk_image *uav = hk_image_from_handle(uav_h);
   struct hk_image *dormant = hk_image_from_handle(dormant_h);
   hdr->planes[0].addr = UINT64_C(0x9500000000);
   uav->planes[0].addr = UINT64_C(0x9510000000);
   dormant->planes[0].addr = UINT64_C(0x9520000000);
   assert(hdr->g17p_storage_decomp && uav->g17p_storage_decomp &&
          dormant->g17p_storage_decomp);

   hk_g17p_storage_note_storage_view(m.dev, hdr);
   hk_g17p_storage_note_storage_view(m.dev, uav);

   struct hk_cmd_buffer cmd = {0};
   cmd.vk.base.device = &m.dev->vk;
   hk_g17p_storage_cmd_init(&cmd.g17p_storage);

   struct hk_image_view hdr_view = {0};
   hdr_view.vk.image = &hdr->vk;
   hdr_view.vk.base_mip_level = 0;
   hdr_view.vk.level_count = 1;
   hdr_view.vk.base_array_layer = 0;
   hdr_view.vk.layer_count = 1;

   struct hk_rendering_state render = {0};
   render.layer_count = 1;
   render.color_att_count = 1;
   render.color_att[0].iview = &hdr_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   render.color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

   /* 1. Multi-pass HDR scene color target (5 LS:LS passes + 1 decompress per
    *    frame across 5 frames -> 50 sweeps vs 5 decompresses = 10 sweeps/decomp):
    *    must NOT demote to uncompressed EOT! */
   for (unsigned frame = 0; frame < 5; ++frame) {
      for (unsigned pass = 0; pass < 5; ++pass)
         hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
      hk_g17p_storage_note_decompress(m.dev, hdr, 0, 1, 0, 1);
      assert(p_atomic_read(&hdr->g17p_storage_demoted) == 0);
      assert(!hk_g17p_storage_should_write_uncompressed(&cmd, hdr, 0, 1, 0, 1));
   }
   assert(__atomic_load_n(&hdr->g17p_storage_render_sweeps, __ATOMIC_RELAXED) == 50);
   assert(p_atomic_read(&hdr->g17p_storage_decompress_count) == 5);

   /* 2. Single-pass UAV-hot ping-pong target (1 CLEAR->STORE pass + 1 decompress
    *    per frame -> 1 sweep/decomp < 4): still demotes at threshold=2. */
   struct hk_image_view uav_view = hdr_view;
   uav_view.vk.image = &uav->vk;
   render.color_att[0].iview = &uav_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, uav, 0, 1, 0, 1);
   assert(p_atomic_read(&uav->g17p_storage_demoted) == 0);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, uav, 0, 1, 0, 1);
   assert(p_atomic_read(&uav->g17p_storage_demoted) == 1);

   /* 3. Pre-storage-view dormant renders must not inflate render_sweeps so a
    *    later UAV-hot image still demotes cleanly on its 2nd decompress. */
   struct hk_image_view dorm_view = hdr_view;
   dorm_view.vk.image = &dormant->vk;
   render.color_att[0].iview = &dorm_view;
   render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   for (unsigned k = 0; k < 10; ++k)
      hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   assert(__atomic_load_n(&dormant->g17p_storage_render_sweeps, __ATOMIC_RELAXED) == 0);
   hk_g17p_storage_note_storage_view(m.dev, dormant);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, dormant, 0, 1, 0, 1);
   hk_g17p_storage_mark_render_dirty(&cmd, &render, false);
   hk_g17p_storage_note_decompress(m.dev, dormant, 0, 1, 0, 1);
   assert(p_atomic_read(&dormant->g17p_storage_demoted) == 1);

   /* 4. Explicit COLOR_ATTACHMENT_OPTIMAL -> GENERAL barriers with pure
    *    non-storage access masks stay compressed (BAR_NONE), while empty mask,
    *    legacy SHADER_READ_BIT, HOST_READ_BIT, and STORAGE_WRITE_BIT still
    *    decompress (BAR_DECOMPRESS). */
   bool acq = false;
   const VkAccessFlags2 stay_comp_masks[] = {
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      VK_ACCESS_2_TRANSFER_READ_BIT,
      VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stay_comp_masks); ++i) {
      VkImageMemoryBarrier2 bar = make_img_barrier(
         hdr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, stay_comp_masks[i]);
      assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, hdr, &bar, 0,
                                              &acq) ==
             HK_G17P_STORAGE_BAR_NONE);
   }

   const VkAccessFlags2 must_decomp_masks[] = {
      0,
      VK_ACCESS_2_SHADER_READ_BIT,
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      VK_ACCESS_2_HOST_READ_BIT,
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(must_decomp_masks); ++i) {
      VkImageMemoryBarrier2 bar = make_img_barrier(
         hdr_h, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_GENERAL, must_decomp_masks[i]);
      assert(hk_g17p_storage_classify_barrier(&cmd.g17p_storage, hdr, &bar, 0,
                                              &acq) ==
             HK_G17P_STORAGE_BAR_DECOMPRESS);
   }

   hk_g17p_storage_cmd_fini(&cmd.g17p_storage);
   hk_DestroyImage(device, hdr_h, NULL);
   hk_DestroyImage(device, uav_h, NULL);
   hk_DestroyImage(device, dormant_h, NULL);
   mock_device_finish(&m);
}

int
main(void)
{
   test_admission_rules();
   test_descriptor_packing();
   test_barriers_dirty_alias_and_cross_cb();
   test_decompress_kernel_skips_empty_exec_rendezvous_barriers();
   test_cross_queue_isolation_post_prep_and_failed_submit_restore();
   test_pass_merge_and_render_pack_refusal();
   test_pass_merge_and_render_pack_g17p_storage_guards();
   test_non_alias_va_eviction_and_buffer_alias();
   test_failed_decompress_preserves_dirty_and_sets_error();
   test_strict_g17p_isolation_and_deferred_clear_guard();
   test_mid_pass_end_graphics_marks_dirty();
   test_gen9_decompress_channel_matched_swizzles();
   test_storage_view_gating_and_late_promotion();
   test_dekker_concurrent_submit_and_view_create();
   test_adaptive_uav_hot_demotion();
   test_buf_alias_flush_and_single_queue_signal_fast_path();
   test_intra_cb_dormant_uab_promotion();
   test_demoted_uncomp_write_vs_stale_compressed_cb();
   test_intra_cb_dormant_cdm_no_merge_and_forget_cs();
   test_disjoint_multiplanar_mem_binds_refcount();
   test_deferred_clear_dormant_and_demoted_unclean();
   test_aborted_cb_no_record_time_mutation_and_submit_uncomp_verify();
   test_multiqueue_earlier_wait_transitive_and_many_signals();
   test_dormant_reset_subset_split_and_buf_alias_eviction();
   test_barrier_classify_cache_prevents_toctou();
   test_cross_queue_stale_producer_supersede_and_live_foreign_guard();
   test_buf_alias_deferred_clear_flushes_at_barrier();
   test_reusable_cb_demoted_late_buffer_bind_meta_uncomp_safe();
   test_dormant_undef_barrier_records_open_cs();
   test_failed_submit_drain_uncomp_mips_and_cb_intra_cleanup();
   test_multipass_hdr_retention_and_non_storage_general_barriers();
   return 0;
}
