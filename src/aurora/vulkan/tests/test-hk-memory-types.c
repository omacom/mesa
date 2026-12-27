/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"

/* Keep one reference so the real unreference path needs no DRM device. */
static struct agx_bo shared_bo = {
   .flags = AGX_BO_SHARED | AGX_BO_SHAREABLE,
   .refcnt = 1,
};

__typeof__(agx_bo_import) __wrap_agx_bo_import;

struct agx_bo *
__wrap_agx_bo_import(struct agx_device *dev, int fd)
{
   agx_bo_reference(&shared_bo);
   return &shared_bo;
}

/* expect_force_vendor is 0 when no force_vk_vendor override applies. */
static void
test_memory_types(const char *app, const char *engine, bool expect_dev_local,
                  uint32_t expect_force_vendor, uint32_t expect_vendor_id)
{
   struct hk_instance instance = {0};
   struct hk_physical_device pdev = {0};
   struct hk_device dev = {0};
   pdev.vk.instance = &instance.vk;
   pdev.dev.chip = AGX_CHIP_G13G;
   strcpy(pdev.dev.name, "test");
   dev.vk.physical = &pdev.vk;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const driConfigFileParseParams params = {
      .driverName = "hk",
      .applicationName = app,
      .engineName = engine,
   };
   hk_parse_dri_options(&instance.drirc, &params);
   assert(instance.drirc.debug.force_vk_vendor == expect_force_vendor);

   hk_init_memory_types(&pdev, 0);
   assert(pdev.mem_type_count == (expect_dev_local ? 3 : 2));
   const VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   assert(pdev.mem_types[0].propertyFlags ==
          (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
   assert(pdev.mem_types[1].propertyFlags == uma);
   if (expect_dev_local)
      assert(pdev.mem_types[2].propertyFlags ==
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   for (unsigned i = 0; i < pdev.mem_type_count; i++)
      assert(pdev.mem_types[i].heapIndex == 0);

   struct vk_features features = {0};
   struct vk_properties dev_props = {0};
   hk_get_device_properties(&pdev.dev, &instance, &features, &dev_props);
   assert(dev_props.vendorID == expect_vendor_id);
   assert(dev_props.identicalMemoryTypeRequirements == !expect_dev_local);

   if (expect_dev_local) {
      VkImageStencilUsageCreateInfo stencil_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
      };
      VkImageCreateInfo ds_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &stencil_usage,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkDeviceImageMemoryRequirements req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ds_ici,
      };
      VkMemoryRequirements2 req = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x3u);
   }

   VkMemoryFdPropertiesKHR props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };
   assert(hk_GetMemoryFdPropertiesKHR(
             hk_device_to_handle(&dev),
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 42,
             &props) == VK_SUCCESS);
   assert(props.memoryTypeBits == BITFIELD_MASK(pdev.mem_type_count));
   assert(shared_bo.refcnt == 1);

   driDestroyOptionCache(&instance.drirc.options);
   driDestroyOptionInfo(&instance.drirc.available_options);
   vk_object_base_finish(&dev.vk.base);
}

int
main(void)
{
   /* Verify an RDR2.exe executable override selects no per-app rule;
    * Apple's PCI vendor ID (0x106b) is the default. Run in a fresh process
    * before xmlconfig caches execname for the parent test binary. */
   pid_t pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("MESA_DRICONF_EXECUTABLE_OVERRIDE", "RDR2.exe", 1) == 0);
      test_memory_types(NULL, NULL, false, 0, 0x106b);
      test_memory_types("RDR2.exe", "vkd3d", false, 0, 0x106b);
      test_memory_types("Red Dead Redemption 2", "SGA", true, 0, 0x106b);
      _exit(0);
   }
   int status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   /* Verify force_vk_vendor still overrides the default Apple PCI vendor ID,
    * including restoring VK_VENDOR_ID_MESA (0x10005 = 65541). */
   pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("force_vk_vendor", "4098", 1) == 0);
      test_memory_types("Other game", "vkd3d-proton", false, 0x1002, 0x1002);
      _exit(0);
   }
   status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      assert(setenv("force_vk_vendor", "65541", 1) == 0);
      test_memory_types("Other game", "vkd3d-proton", false,
                        VK_VENDOR_ID_MESA, VK_VENDOR_ID_MESA);
      _exit(0);
   }
   status = 0;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   /* Verify ggml-vulkan keeps hk_report_honeykrisp_driver_id while inheriting
    * the default Apple PCI vendor ID. */
   {
      struct hk_instance instance = {0};
      struct hk_physical_device pdev = {0};
      pdev.vk.instance = &instance.vk;
      pdev.dev.chip = AGX_CHIP_G13G;
      strcpy(pdev.dev.name, "test");

      const driConfigFileParseParams params = {
         .driverName = "hk",
         .applicationName = "ggml-vulkan",
      };
      hk_parse_dri_options(&instance.drirc, &params);
      assert(instance.drirc.debug.force_vk_vendor == 0);
      assert(instance.drirc.misc.report_honeykrisp_driver_id);

      struct vk_features features = {0};
      struct vk_properties dev_props = {0};
      hk_get_device_properties(&pdev.dev, &instance, &features, &dev_props);
      assert(dev_props.vendorID == 0x106b);
      assert(dev_props.driverID == VK_DRIVER_ID_MESA_HONEYKRISP);

      driDestroyOptionCache(&instance.drirc.options);
      driDestroyOptionInfo(&instance.drirc.available_options);
   }

   test_memory_types("Other game", "vkd3d-proton", false, 0, 0x106b);
   test_memory_types("Test Red Dead Redemption 2", "SGA", false, 0, 0x106b);
   test_memory_types("Red Dead Redemption 2 Demo", "SGA", false, 0, 0x106b);
   test_memory_types("Red Dead Redemption 2", "SGA", true, 0, 0x106b);

   /* On drm/aurora (aurora_v2 != NULL), pure DEVICE_LOCAL is always exposed at
    * index 0 in strict-subset order, and external dma-buf/HOST_TRANSFER
    * queries exclude index 0 so GPU-cached private memory is never shared or
    * CPU-mapped. */
   {
      struct hk_instance instance = {0};
      struct hk_physical_device pdev = {0};
      struct hk_device dev = {0};
      struct agx_aurora_v2_state v2 = {0};
      pdev.vk.instance = &instance.vk;
      pdev.dev.chip = AGX_CHIP_G17G;
      strcpy(pdev.dev.name, "test");
      pdev.dev.aurora_v2 = &v2;
      dev.vk.physical = &pdev.vk;
      dev.dev.aurora_v2 = &v2;
      vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

      const driConfigFileParseParams params = {
         .driverName = "hk",
         .applicationName = "Other game",
         .engineName = "vkd3d-proton",
      };
      hk_parse_dri_options(&instance.drirc, &params);

      hk_init_memory_types(&pdev, 0);
      assert(pdev.mem_type_count == 3);
      const VkMemoryPropertyFlags uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      assert(pdev.mem_types[0].propertyFlags ==
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      assert(pdev.mem_types[1].propertyFlags == uma);
      assert(pdev.mem_types[2].propertyFlags ==
             (uma | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));

      struct vk_features features = {0};
      struct vk_properties dev_props = {0};
      hk_get_device_properties(&pdev.dev, &instance, &features, &dev_props);
      assert(dev_props.vendorID == 0x106b);
      assert(!dev_props.identicalMemoryTypeRequirements);

      VkMemoryFdPropertiesKHR props = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
      };
      assert(hk_GetMemoryFdPropertiesKHR(
                hk_device_to_handle(&dev),
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 42,
                &props) == VK_SUCCESS);
      assert(props.memoryTypeBits == 0x6u);
      assert(shared_bo.refcnt == 1);

      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkDeviceImageMemoryRequirements req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ici,
      };
      VkMemoryRequirements2 req = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x7u);

      ici.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      /* Separate stencil HOST_TRANSFER_BIT must also exclude non-HOST_VISIBLE
       * memory types even when depth usage lacks HOST_TRANSFER_BIT. */
      VkImageStencilUsageCreateInfo stencil_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkImageCreateInfo ds_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &stencil_usage,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      };
      VkDeviceImageMemoryRequirements ds_req_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
         .pCreateInfo = &ds_ici,
      };
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &ds_req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x7u);

      stencil_usage.stencilUsage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &ds_req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      /* Small SAMPLED | TRANSFER_DST textures must NOT prefer dedicated
       * allocations even though hk_image_init() adds COLOR_ATTACHMENT_BIT
       * internally for meta clears/blits. Genuine attachments and >= 4 MiB
       * images still prefer dedicated allocations. */
      {
         VkMemoryDedicatedRequirements ded = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
         };
         VkMemoryRequirements2 ded_req = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &ded,
         };
         VkImageCreateInfo tex_ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {256, 256, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         };
         VkDeviceImageMemoryRequirements tex_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
            .pCreateInfo = &tex_ici,
         };
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded_req.memoryRequirements.size < (4ull << 20));
         assert(!ded.prefersDedicatedAllocation);
         assert(!ded.requiresDedicatedAllocation);

         /* Large (>= 4 MiB) sampled texture still prefers dedicated. */
         tex_ici.extent.width = 2048;
         tex_ici.extent.height = 2048;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded_req.memoryRequirements.size >= (4ull << 20));
         assert(ded.prefersDedicatedAllocation);
         assert(!ded.requiresDedicatedAllocation);

         /* Small genuine color attachment still prefers dedicated. */
         tex_ici.extent.width = 256;
         tex_ici.extent.height = 256;
         tex_ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);

         /* Small genuine depth/stencil attachment still prefers dedicated. */
         tex_ici.format = VK_FORMAT_D32_SFLOAT;
         tex_ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);

         /* Separate stencil-only attachment usage also prefers dedicated. */
         VkImageStencilUsageCreateInfo st_att = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
            .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         };
         tex_ici.pNext = &st_att;
         tex_ici.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
         tex_ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT;
         hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                             &tex_info, &ded_req);
         assert(ded.prefersDedicatedAllocation);
      }

      ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      VkExternalMemoryImageCreateInfo ext_ici = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      ici.pNext = &ext_ici;
      hk_GetDeviceImageMemoryRequirements(hk_device_to_handle(&dev),
                                          &req_info, &req);
      assert(req.memoryRequirements.memoryTypeBits == 0x6u);

      driDestroyOptionCache(&instance.drirc.options);
      driDestroyOptionInfo(&instance.drirc.available_options);
      vk_object_base_finish(&dev.vk.base);
   }
   return 0;
}
