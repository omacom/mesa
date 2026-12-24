/* SPDX-License-Identifier: MIT
 *
 * With a separate display device, zink scans out of a buffer the display
 * device allocates and exports as a dma-buf. That buffer stays allocated for
 * as long as any fd to it is open, so zink must close every fd it is given.
 *
 * A pipe stands in for the dma-buf: its read end reports a hangup once every
 * fd to the write end is closed.
 */
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "util/ralloc.h"
#include "util/u_transfer_helper.h"

#include "zink_bo.h"
#include "zink_instance.h"
#include "zink_resource.h"
#include "zink_screen.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH 256
#define HEIGHT 64
#define STRIDE (WIDTH * 4)

static struct renderonly_scanout scanout;
static int buffer_watch = -1;
static int imported_fd = -1;
static bool fail_image, fail_memory, fail_bind;

static struct renderonly_scanout *
create_scanout(struct pipe_resource *rsc, struct renderonly *ro,
               struct winsys_handle *out_handle)
{
   int fds[2];
   CHECK(pipe(fds) == 0);
   buffer_watch = fds[0];

   memset(out_handle, 0, sizeof(*out_handle));
   out_handle->type = WINSYS_HANDLE_TYPE_FD;
   out_handle->handle = fds[1];
   out_handle->stride = STRIDE;

   scanout = (struct renderonly_scanout){.handle = 1, .stride = STRIDE, .refcnt = 1};
   return &scanout;
}

static bool
buffer_is_free(void)
{
   struct pollfd p = {.fd = buffer_watch, .events = POLLIN};
   CHECK(poll(&p, 1, 0) >= 0);
   return p.revents & POLLHUP;
}

static VKAPI_ATTR VkResult VKAPI_CALL
image_format_properties(VkPhysicalDevice pdev, const VkPhysicalDeviceImageFormatInfo2 *info,
                        VkImageFormatProperties2 *props)
{
   props->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {16384, 16384, 1},
      .maxMipLevels = 1,
      .maxArrayLayers = 1,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = UINT32_MAX,
   };
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_image(VkDevice dev, const VkImageCreateInfo *info,
             const VkAllocationCallbacks *alloc, VkImage *image)
{
   if (fail_image)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   *image = (VkImage)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
destroy_image(VkDevice dev, VkImage image, const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
destroy_image_view(VkDevice dev, VkImageView view, const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
image_modifier(VkDevice dev, VkImage image, VkImageDrmFormatModifierPropertiesEXT *props)
{
   props->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
image_memory_requirements(VkDevice dev, VkImage image, VkMemoryRequirements *reqs)
{
   *reqs = (VkMemoryRequirements){
      .size = STRIDE * HEIGHT,
      .alignment = 4096,
      .memoryTypeBits = 1,
   };
}

/* A successful import takes the fd over until the memory is freed. */
static VKAPI_ATTR VkResult VKAPI_CALL
allocate_memory(VkDevice dev, const VkMemoryAllocateInfo *info,
                const VkAllocationCallbacks *alloc, VkDeviceMemory *mem)
{
   if (fail_memory)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(info->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   CHECK(import && import->fd >= 0);
   CHECK(imported_fd == -1);
   imported_fd = import->fd;
   *mem = (VkDeviceMemory)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
free_memory(VkDevice dev, VkDeviceMemory mem, const VkAllocationCallbacks *alloc)
{
   if (mem == VK_NULL_HANDLE)
      return;
   CHECK(imported_fd >= 0);
   close(imported_fd);
   imported_fd = -1;
}

static VKAPI_ATTR VkResult VKAPI_CALL
bind_image_memory(VkDevice dev, VkImage image, VkDeviceMemory mem, VkDeviceSize offset)
{
   return fail_bind ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}

static unsigned
modifier_planes(struct pipe_screen *pscreen, uint64_t modifier, enum pipe_format format)
{
   return 1;
}

static struct pipe_resource *
create_resource(struct pipe_screen *pscreen, bool with_modifiers)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_B8G8R8A8_UNORM,
      .width0 = WIDTH,
      .height0 = HEIGHT,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED,
   };
   const uint64_t linear = DRM_FORMAT_MOD_LINEAR;

   return with_modifiers ?
      pscreen->resource_create_with_modifiers(pscreen, &templ, &linear, 1) :
      pscreen->resource_create(pscreen, &templ);
}

static void
check_buffer_released(void)
{
   CHECK(imported_fd == -1);
   CHECK(scanout.refcnt == 0);
   CHECK(buffer_is_free());
   close(buffer_watch);
   buffer_watch = -1;
}

static void
test_destroy(struct pipe_screen *pscreen, bool with_modifiers)
{
   struct pipe_resource *pres = create_resource(pscreen, with_modifiers);
   CHECK(pres);
   CHECK(zink_resource(pres)->ro_scanout == &scanout);
   CHECK(zink_resource(pres)->dmabuf);
   CHECK(imported_fd >= 0);
   CHECK(!buffer_is_free());

   pipe_resource_reference(&pres, NULL);
   check_buffer_released();
}

static void
test_failure(struct pipe_screen *pscreen, bool with_modifiers, bool *fail)
{
   *fail = true;
   CHECK(!create_resource(pscreen, with_modifiers));
   *fail = false;
   check_buffer_released();
}

int
main(void)
{
   static const struct zink_instance_info instance_info;
   struct renderonly ro = {
      .create_for_resource = create_scanout,
      .kms_fd = -1,
      .gpu_fd = -1,
   };
   simple_mtx_init(&ro.bo_map_lock, mtx_plain);

   struct zink_screen *screen = rzalloc(NULL, struct zink_screen);
   struct pipe_screen *pscreen = &screen->base;
   const enum pipe_format format = PIPE_FORMAT_B8G8R8A8_UNORM;
   VkDrmFormatModifierPropertiesEXT linear = {
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
      .drmFormatModifierPlaneCount = 1,
      .drmFormatModifierTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                         VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                         VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
   };

   screen->ro = &ro;
   screen->drm_fd = -1;
   screen->instance_info = &instance_info;
   screen->resizable_bar = true;
   screen->info.have_EXT_image_drm_format_modifier = true;
   screen->info.have_EXT_external_memory_dma_buf = true;
   screen->info.mem_props.memoryTypeCount = 1;
   screen->info.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   screen->info.mem_props.memoryHeapCount = 1;
   screen->info.mem_props.memoryHeaps[0].size = UINT32_MAX;
   screen->heap_count[ZINK_HEAP_DEVICE_LOCAL] = 1;
   screen->format_props_init[format] = true;
   screen->format_props[format].linearTilingFeatures = linear.drmFormatModifierTilingFeatures;
   screen->modifier_props[format].drmFormatModifierCount = 1;
   screen->modifier_props[format].pDrmFormatModifierProperties = &linear;

   screen->vk.GetPhysicalDeviceImageFormatProperties2 = image_format_properties;
   screen->vk.CreateImage = create_image;
   screen->vk.DestroyImage = destroy_image;
   screen->vk.DestroyImageView = destroy_image_view;
   screen->vk.GetImageDrmFormatModifierPropertiesEXT = image_modifier;
   screen->vk.GetImageMemoryRequirements = image_memory_requirements;
   screen->vk.AllocateMemory = allocate_memory;
   screen->vk.FreeMemory = free_memory;
   screen->vk.BindImageMemory = bind_image_memory;

   zink_resource_struct_pools_init(screen);
   CHECK(zink_bo_init(screen));
   CHECK(zink_screen_resource_init(pscreen));
   pscreen->get_dmabuf_modifier_planes = modifier_planes;

   for (unsigned i = 0; i < 2; i++) {
      test_destroy(pscreen, i);
      test_failure(pscreen, i, &fail_image);
      test_failure(pscreen, i, &fail_memory);
      test_failure(pscreen, i, &fail_bind);
   }

   u_transfer_helper_destroy(pscreen->transfer_helper);
   zink_bo_deinit(screen);
   zink_resource_struct_pools_deinit(screen);
   simple_mtx_destroy(&ro.bo_map_lock);
   ralloc_free(screen);
   return 0;
}
