/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_memory_budget.h"
#include "hk_wsi.h"
#include "vk_alloc.h"
#include "wsi_common_private.h"
#include "wsi_common_entrypoints.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/os_misc.h"
#include "util/os_time.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <sys/mman.h>
#include <unistd.h>

#define MIB (UINT64_C(1024) * 1024)
static const uint64_t limit = 2048 * MIB, host = 384 * MIB;
static uint64_t pinned, cached, peak, sibling_snapshot;
static unsigned bo_calls, bind_calls, kernel_oom_attempts, trims, budget_queries;
static unsigned passing, host_live;
static bool bind_fails, bo_fails, image_bind_fails, export_fails, limited = true;
static unsigned images_live, successes, exported_count;
static int exported_fds[4];
static struct agx_bo *live_bos[16];
static uint64_t bo_sizes[16];

__typeof__(agx_bo_bind) __wrap_agx_bo_bind;
__typeof__(agx_bo_cache_evict_all) __wrap_agx_bo_cache_evict_all;
__typeof__(agx_bo_cache_evict_all) __real_agx_bo_cache_evict_all;
__typeof__(agx_bo_export) __wrap_agx_bo_export;
__typeof__(agx_bo_import) __wrap_agx_bo_import;
__typeof__(agx_bo_import_host_ptr) __wrap_agx_bo_import_host_ptr;
__typeof__(hk_get_cgroup_memory_available) __wrap_hk_get_cgroup_memory_available;
__typeof__(hk_get_free_swap_memory) __wrap_hk_get_free_swap_memory;
__typeof__(__vk_errorf) __wrap___vk_errorf;
__typeof__(os_get_available_system_memory) __wrap_os_get_available_system_memory;
__typeof__(os_get_total_physical_memory) __wrap_os_get_total_physical_memory;
__typeof__(os_time_get_nano) __wrap_os_time_get_nano;

/* The reserve check reads real RAM in production. Fixed values keep this test
 * independent of the machine it runs on. */
static uint64_t fake_available = UINT64_C(64) * 1024 * MIB;
static uint64_t fake_total = UINT64_C(32) * 1024 * MIB;
static uint64_t fake_swap_free;
static int64_t fake_now_ns = INT64_C(1000000000);
static bool meminfo_readable = true;
static bool swap_readable = true;
/* hk_AllocateMemory() reads /proc/meminfo only when the BO cache misses, and
 * never below 1 MiB. Count the reads to check that. */
static unsigned meminfo_reads;
/* Freeing a BO returns its pages to the system. */
static bool free_returns_available;

int64_t
__wrap_os_time_get_nano(void)
{
   return fake_now_ns;
}

static void
set_fake_available(uint64_t available)
{
   fake_available = available;
   /* Advance past the 10 ms /proc/meminfo headroom cache TTL. */
   fake_now_ns += INT64_C(11) * 1000 * 1000;
}

bool
__wrap_os_get_available_system_memory(uint64_t *size)
{
   ++meminfo_reads;
   *size = fake_available;
   return meminfo_readable;
}

bool
__wrap_os_get_total_physical_memory(uint64_t *size)
{
   *size = fake_total;
   return true;
}

bool
__wrap_hk_get_free_swap_memory(uint64_t *swap_free)
{
   if (!swap_readable)
      return false;
   *swap_free = fake_swap_free;
   return true;
}

/* Mock only backend allocation/close and VM_BIND. BO cache insertion, fetch,
 * reference counting, VA release and WSI object cleanup use production code. */
static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   ++bo_calls;
   /* bo_alloc takes over a caller's VA and frees it when it fails. */
   if ((limited && size > limit - host - pinned - cached) || bo_fails) {
      if (limited && size > limit - host - pinned - cached)
         ++kernel_oom_attempts;
      if (va)
         agx_va_free(dev, va, false);
      return NULL;
   }
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   unsigned handle;
   for (handle = 1; handle < ARRAY_SIZE(live_bos); ++handle)
      if (!live_bos[handle]) break;
   assert(handle < ARRAY_SIZE(live_bos));
   live_bos[handle] = bo;
   bo_sizes[handle] = size;
   bo->dev = dev;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->va = va ?: agx_va_alloc(dev, size, align, 0, 0);
   assert(bo->va);
   pinned += size;
   if (pinned > peak)
      peak = pinned;
   return bo;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   assert(handle && handle < ARRAY_SIZE(live_bos) && live_bos[handle]);
   assert(pinned >= bo_sizes[handle]);
   pinned -= bo_sizes[handle];
   if (free_returns_available)
      fake_available += bo_sizes[handle];
   free(live_bos[handle]);
   live_bos[handle] = NULL;
}

static void
mock_bo_mmap_fail(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                  size_t length)
{
   (void)dev;
   (void)fixed_addr;
   (void)length;
   bo->_map = NULL;
   bo->_map_size = 0;
}

static uint32_t bind_log_flags[8];
static uint64_t bind_log_addrs[8];
static unsigned bind_log_count;

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t address,
                   size_t size, uint64_t offset, uint32_t flags)
{
   ++bind_calls;
   if (bind_log_count < ARRAY_SIZE(bind_log_flags)) {
      bind_log_flags[bind_log_count] = flags;
      bind_log_addrs[bind_log_count] = address;
      bind_log_count++;
   }
   return bind_fails ? -1 : 0;
}

void
__wrap_agx_bo_cache_evict_all(struct agx_device *dev)
{
   ++trims;
   cached = 0;
   __real_agx_bo_cache_evict_all(dev);
}

int
__wrap_agx_bo_export(struct agx_device *dev, struct agx_bo *bo)
{
   return -1;
}

/* An imported object of import_size bytes. */
static uint64_t import_size;

struct agx_bo *
__wrap_agx_bo_import(struct agx_device *dev, int fd)
{
   struct agx_bo *bo = mock_bo_alloc(dev, import_size, AIL_PAGESIZE,
                                     AGX_BO_SHARED | AGX_BO_SHAREABLE, NULL);
   if (bo)
      p_atomic_set(&bo->refcnt, 1);
   return bo;
}

/* Last alignment requested from agx_bo_import_host_ptr(). */
static unsigned last_host_import_align;

struct agx_bo *
__wrap_agx_bo_import_host_ptr(struct agx_device *dev, void *ptr, size_t size,
                              unsigned align, enum agx_host_ptr_access access)
{
   last_host_import_align = align;
   enum agx_bo_flags flags = AGX_BO_HOST_PTR | AGX_BO_WRITEBACK | AGX_BO_NO_CACHE;
   if (access == AGX_HOST_PTR_READ_ONLY)
      flags |= AGX_BO_READONLY;
   struct agx_bo *bo =
      mock_bo_alloc(dev, size, MAX2(align, AIL_PAGESIZE), flags, NULL);
   if (bo) {
      bo->_map = ptr;
      bo->_map_size = size;
      p_atomic_set(&bo->refcnt, 1);
   }
   return bo;
}

bool
__wrap_hk_get_cgroup_memory_available(const char *cgroup, const char *mountinfo,
                                     uint64_t *available)
{
   ++budget_queries;
   uint64_t used = host + pinned + cached + sibling_snapshot;
   *available = used < limit ? limit - used : 0;
   return limited;
}

VkResult
__wrap___vk_errorf(const void *object, VkResult result,
                   const char *file, int line, const char *format, ...)
{
   return result;
}

static void * VKAPI_PTR
allocate(void *data, size_t size, size_t alignment, VkSystemAllocationScope scope)
{
   if (!passing)
      return NULL;
   --passing;
   void *ptr = vk_default_allocator()->pfnAllocation(NULL, size, alignment, scope);
   if (ptr)
      ++host_live;
   return ptr;
}

static void VKAPI_PTR
release(void *data, void *ptr)
{
   if (ptr) {
      assert(host_live);
      --host_live;
      vk_default_allocator()->pfnFree(NULL, ptr);
   }
}

static VkAllocationCallbacks allocator;

struct test_image {
   uint64_t size;
};

static VkResult VKAPI_PTR
create_image(VkDevice device, const VkImageCreateInfo *info,
             const VkAllocationCallbacks *callbacks, VkImage *image)
{
   struct test_image *test = vk_alloc(callbacks, sizeof(*test), 8,
                                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!test)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   test->size = (uint64_t)info->extent.width * info->extent.height * 4;
   *image = (VkImage)(uintptr_t)test;
   ++images_live;
   return VK_SUCCESS;
}

static void VKAPI_PTR
destroy_image(VkDevice device, VkImage image,
              const VkAllocationCallbacks *callbacks)
{
   if (image) {
      assert(images_live);
      --images_live;
      vk_free(callbacks, (void *)(uintptr_t)image);
   }
}

static void VKAPI_PTR
image_requirements(VkDevice device, VkImage image, VkMemoryRequirements *req)
{
   const struct test_image *test = (void *)(uintptr_t)image;
   *req = (VkMemoryRequirements){
      .size = test->size, .alignment = 16384, .memoryTypeBits = 1,
   };
}

static VkResult VKAPI_PTR
bind_image(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset)
{
   return image_bind_fails ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}

static VkResult VKAPI_PTR
memory_fd(VkDevice device, const VkMemoryGetFdInfoKHR *info, int *fd)
{
   *fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(*fd >= 0);
   assert(exported_count < 4);
   exported_fds[exported_count++] = *fd;
   return export_fails ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}

static void VKAPI_PTR
format_properties(VkPhysicalDevice physical, VkFormat format, VkFormatProperties2 *props)
{
   VkDrmFormatModifierPropertiesListEXT *list = props->pNext;
   list->drmFormatModifierCount = 1;
   if (list->pDrmFormatModifierProperties) {
      list->pDrmFormatModifierProperties[0] = (VkDrmFormatModifierPropertiesEXT){
         .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
         .drmFormatModifierPlaneCount = 1,
      };
   }
}

static VkResult VKAPI_PTR
image_format_properties(VkPhysicalDevice physical,
                        const VkPhysicalDeviceImageFormatInfo2 *info,
                        VkImageFormatProperties2 *props)
{
   props->imageFormatProperties.maxExtent = (VkExtent3D){16384, 16384, 1};
   return VK_SUCCESS;
}

static VkResult VKAPI_PTR
image_modifier(VkDevice device, VkImage image, VkImageDrmFormatModifierPropertiesEXT *props)
{
   props->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   return VK_SUCCESS;
}

static void VKAPI_PTR
image_layout(VkDevice device, VkImage image, const VkImageSubresource *subresource,
             VkSubresourceLayout *layout)
{
   const struct test_image *test = (void *)(uintptr_t)image;
   *layout = (VkSubresourceLayout){.size = test->size};
}

#define NULL_DESTROY(name, type) \
static void VKAPI_PTR name(VkDevice device, type handle, \
                           const VkAllocationCallbacks *callbacks) \
{ assert(handle == VK_NULL_HANDLE); }
NULL_DESTROY(destroy_query, VkQueryPool)
NULL_DESTROY(destroy_buffer, VkBuffer)
NULL_DESTROY(destroy_semaphore, VkSemaphore)
NULL_DESTROY(destroy_fence, VkFence)

static void
init_wsi(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct wsi_device *wsi = &pdev->wsi_device;
   pdev->vk.wsi_device = wsi;
   *wsi = (struct wsi_device){
      .pdevice = hk_physical_device_to_handle(pdev),
      .supports_modifiers = true,
      .override_present_mode = VK_PRESENT_MODE_MAX_ENUM_KHR,
      .CreateImage = create_image, .DestroyImage = destroy_image,
      .GetImageMemoryRequirements = image_requirements,
      .AllocateMemory = hk_wsi_allocate_memory, .FreeMemory = hk_FreeMemory,
      .BindImageMemory = bind_image, .GetMemoryFdKHR = memory_fd,
      .GetPhysicalDeviceFormatProperties2 = format_properties,
      .GetPhysicalDeviceImageFormatProperties2 = image_format_properties,
      .GetImageDrmFormatModifierPropertiesEXT = image_modifier,
      .GetImageSubresourceLayout = image_layout,
      .DestroyQueryPool = destroy_query, .DestroyBuffer = destroy_buffer,
      .DestroySemaphore = destroy_semaphore, .DestroyFence = destroy_fence,
   };
   wsi->memory_props.memoryTypeCount = 1;
   wsi->memory_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   assert(wsi_headless_init_wsi(wsi, vk_default_allocator(), wsi->pdevice) == VK_SUCCESS);
}

static VkResult
alloc_type(struct hk_device *dev, uint64_t size, uint32_t memory_type_index,
           VkDeviceMemory *memory)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
      .memoryTypeIndex = memory_type_index,
   };
   return hk_AllocateMemory(hk_device_to_handle(dev), &info, &allocator, memory);
}

static VkResult
alloc(struct hk_device *dev, uint64_t size, VkDeviceMemory *memory)
{
   return alloc_type(dev, size, 0, memory);
}

static VkResult
alloc_capture_replay(struct hk_device *dev, uint64_t size,
                     VkDeviceMemory *memory)
{
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
               VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = size,
   };
   return hk_AllocateMemory(hk_device_to_handle(dev), &info, &allocator, memory);
}

static VkResult
alloc_host(struct hk_device *dev, void *ptr, uint64_t size,
           VkDeviceMemory *memory)
{
   const VkImportMemoryHostPointerInfoEXT host_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
      .pHostPointer = ptr,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &host_info,
      .allocationSize = size,
      .memoryTypeIndex = 0,
   };
   return hk_AllocateMemory(hk_device_to_handle(dev), &info, &allocator, memory);
}

static void
swapchain_attempt(struct hk_device *dev, uint64_t image_size)
{
   exported_count = 0;
   VkIcdSurfaceHeadless surface = {.base.platform = VK_ICD_WSI_PLATFORM_HEADLESS};
   const VkSwapchainCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = (VkSurfaceKHR)(uintptr_t)&surface,
      .minImageCount = 4,
      .imageFormat = VK_FORMAT_R8G8B8A8_UNORM,
      .imageExtent = {image_size == 1024 * MIB ? 16384 : 8192,
                     image_size == 1024 * MIB ? 16384 : 8192},
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
   };
   VkSwapchainKHR swapchain = VK_NULL_HANDLE;
   VkResult result = wsi_CreateSwapchainKHR(hk_device_to_handle(dev), &info,
                                            &allocator, &swapchain);
   if (image_size == 1024 * MIB)
      assert(result != VK_SUCCESS);
   assert(result == VK_SUCCESS || result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
          result == VK_ERROR_OUT_OF_HOST_MEMORY);
   if (result == VK_SUCCESS) {
      ++successes;
      wsi_DestroySwapchainKHR(hk_device_to_handle(dev), swapchain, &allocator);
   }
   assert(!pinned && !host_live && !images_live);
   assert(!dev->dev.bo_cache.size);
   for (unsigned i = 0; i < exported_count; ++i)
      assert(fcntl(exported_fds[i], F_GETFD) == -1 && errno == EBADF);
   assert(!*hk_device_physical(dev)->mem_heaps[0].used);
   assert(!kernel_oom_attempts);
}

/* Validate budget and usage independently, including over-budget cases. */
static uint64_t
heap_budget(struct hk_physical_device *pdev)
{
   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget,
   };
   hk_GetPhysicalDeviceMemoryProperties2(hk_physical_device_to_handle(pdev),
                                         &props);
   assert(budget.heapBudget[0] > 0);
   assert(budget.heapBudget[0] <= props.memoryProperties.memoryHeaps[0].size);
   assert(budget.heapUsage[0] == *pdev->mem_heaps[0].used);
   return budget.heapBudget[0];
}

static uint64_t
budget_headroom(struct hk_physical_device *pdev)
{
   const uint64_t budget = heap_budget(pdev);
   const uint64_t used = *pdev->mem_heaps[0].used;
   assert(budget >= used);
   return budget - used;
}

/* The budget must not promise memory vkAllocateMemory refuses, so a fresh
 * allocation of the whole headroom passes. It must not hide memory either,
 * so the headroom is exactly what is expected. */
static void
check_budget(struct hk_device *dev, const char *what, uint64_t expected)
{
   uint64_t headroom = budget_headroom(hk_device_physical(dev));
   printf("%s: %" PRIu64 " MiB free, %" PRIu64 " MiB cached, budget headroom "
          "%" PRIu64 " MiB (expected %" PRIu64 " MiB)\n", what,
          fake_available / MIB, (uint64_t)dev->dev.bo_cache.size / MIB,
          headroom / MIB, expected / MIB);
   if (headroom >= MIB) {
      VkDeviceMemory memory;
      VkResult result = alloc(dev, headroom, &memory);
      printf("  vkAllocateMemory(%" PRIu64 " MiB): %s\n", headroom / MIB,
             result == VK_SUCCESS ? "admitted" : "refused");
      assert(result == VK_SUCCESS);
      hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   }
   assert(headroom == expected);
}

/* Leave an idle BO of the given size in the BO cache. */
static void
cache_bo(struct hk_device *dev, uint64_t size)
{
   VkDeviceMemory memory;
   set_fake_available(UINT64_C(64) * 1024 * MIB);
   agx_bo_cache_evict_all(&dev->dev);
   assert(alloc(dev, size, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(dev->dev.bo_cache.size == size);
}

/* VK_EXT_memory_budget against vkAllocateMemory's free-memory reserve,
 * max(1 GiB, 2% of RAM). A fresh allocation of 1 MiB or more is refused when
 * it would leave less than the reserve free, after freeing idle cached BOs. */
static void
test_budget_admission(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_memory_heap *heap = &pdev->mem_heaps[0];
   const uint64_t gib = 1024 * MIB;
   VkDeviceMemory memory, held, small;

   passing = 1024;
   limited = false;
   free_returns_available = true;
   agx_bo_cache_evict_all(&dev->dev);
   dev->dev.bo_cache.size_counter = heap->cached;
   pdev->mem_heap_count = 1;

   /* 8 GiB of RAM: 2% is below 1 GiB, so the reserve is 1 GiB. The kernel
    * admits 3.65 GiB per client and 4.89 GiB per device. */
   fake_total = 8 * gib;
   heap->size = hk_resolve_uma_sysmem_heap(fake_total,
                                           OS_GPU_HEAP_SIZE_HEURISTIC, true,
                                           5007 * MIB, 3738 * MIB);
   heap->capacity = heap->allocation_limit = heap->size;
   const float pct = 0.9f;
   uint64_t reserve = gib;

   /* 1 GiB free, no reusable BO: a 16 MiB request is refused, so the budget
    * promises nothing (heapBudget is 1, the smallest the spec allows). */
   set_fake_available(reserve);
   uint64_t headroom = budget_headroom(pdev);
   VkResult result = alloc(dev, 16 * MIB, &memory);
   printf("8 GiB RAM, 1 GiB free: budget headroom %" PRIu64 " MiB, "
          "vkAllocateMemory(16 MiB) %s\n", headroom / MIB,
          result == VK_SUCCESS ? "admitted" : "refused");
   assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   check_budget(dev, "8 GiB RAM, at the reserve", 1);

   /* Free memory above the reserve counts at 90%, bounded by the heap. */
   set_fake_available(reserve + 64 * MIB);
   check_budget(dev, "8 GiB RAM, 64 MiB above the reserve",
                vk_physical_device_heap_budget(64 * MIB, pct, heap->size, 0));

   /* Reusable BOs count in full: a matching request takes one without
    * allocating, any other request frees them before admission. */
   cache_bo(dev, 64 * MIB);
   set_fake_available(reserve);
   check_budget(dev, "8 GiB RAM, at the reserve, 64 MiB cached", 64 * MIB);
   cache_bo(dev, 64 * MIB);
   set_fake_available(reserve + 64 * MIB);
   check_budget(dev, "8 GiB RAM, 64 MiB above the reserve, 64 MiB cached",
                64 * MIB + vk_physical_device_heap_budget(64 * MIB, pct,
                                                          heap->size, 0));

   /* Below the reserve, freeing the cache first makes up the shortfall.
    * Exactly the rest is admitted. */
   cache_bo(dev, 64 * MIB);
   set_fake_available(reserve - 48 * MIB);
   check_budget(dev, "8 GiB RAM, 48 MiB below the reserve, 64 MiB cached",
                16 * MIB);
   cache_bo(dev, 64 * MIB);
   set_fake_available(reserve - 48 * MIB);
   assert(alloc(dev, 17 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   agx_bo_cache_evict_all(&dev->dev);

   /* BRL_SYSMEM caps a single allocation and the budget. Two allocations
    * can exceed it together, subject to the live reserve and hard limit.
    */
   const struct hk_memory_heap original = *heap;
   hk_init_sysmem_heap(pdev, heap, true, 256 * MIB);
   assert(heap->size == 256 * MIB && heap->allocation_limit == 4 * gib);
   set_fake_available(4 * gib);
   unsigned before = bo_calls;
   assert(alloc(dev, heap->size + 1, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == before);
   assert(alloc(dev, heap->size, &held) == VK_SUCCESS);
   assert(alloc(dev, heap->size, &memory) == VK_SUCCESS);
   assert(*heap->used == 2 * heap->size);
   assert(heap_budget(pdev) == heap->size);
   set_fake_available(reserve);
   assert(alloc(dev, MIB, &small) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   hk_FreeMemory(hk_device_to_handle(dev), held, &allocator);
   agx_bo_cache_evict_all(&dev->dev);
   *heap = original;
   pdev->budget_sample.when_ns = 0;

   /* Usage above the reserve stays in the budget, counted once. */
   set_fake_available(UINT64_C(64) * 1024 * MIB);
   assert(alloc(dev, 2 * gib, &held) == VK_SUCCESS);
   set_fake_available(reserve + 512 * MIB);
   check_budget(dev, "8 GiB RAM, 2 GiB in use, 512 MiB above the reserve",
                vk_physical_device_heap_budget(512 * MIB, pct, heap->size,
                                               2 * gib) - 2 * gib);
   agx_bo_cache_evict_all(&dev->dev);
   set_fake_available(512 * MIB);
   assert(heap_budget(pdev) == 2 * gib - 512 * MIB);

   /* Sub-MiB allocations can still succeed when over budget. */
   assert(alloc(dev, 64 * 1024, &small) == VK_SUCCESS);
   assert(heap_budget(pdev) == 2 * gib + 64 * 1024 - 512 * MIB);
   hk_FreeMemory(hk_device_to_handle(dev), small, &allocator);
   hk_FreeMemory(hk_device_to_handle(dev), held, &allocator);
   agx_bo_cache_evict_all(&dev->dev);

   /* 128 GiB of RAM: 2% is above 1 GiB and is the reserve. */
   fake_total = 128 * gib;
   heap->size = hk_resolve_uma_sysmem_heap(fake_total,
                                           OS_GPU_HEAP_SIZE_HEURISTIC, false,
                                           0, 0);
   heap->capacity = heap->size;
   heap->allocation_limit = heap->size / 2;
   reserve = fake_total / 50;
   set_fake_available(2 * gib);
   check_budget(dev, "128 GiB RAM, 2 GiB free", 1);
   set_fake_available(reserve + gib);
   check_budget(dev, "128 GiB RAM, 1 GiB above the reserve",
                vk_physical_device_heap_budget(gib, 0.9f, heap->size, 0));
   agx_bo_cache_evict_all(&dev->dev);

   dev->dev.bo_cache.size_counter = NULL;
   pdev->mem_heap_count = 0;
   heap->capacity = heap->size = heap->allocation_limit = 8 * gib;
   free_returns_available = false;
   fake_total = UINT64_C(32) * 1024 * MIB;
   set_fake_available(UINT64_C(64) * 1024 * MIB);
   limited = true;
}

static void
test_cgroup_memory_budget(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_memory_heap *heap = &pdev->mem_heaps[0];
   const uint64_t gib = 1024 * MIB;
   const float pct = 0.9f;
   VkDeviceMemory held;

   passing = 1024;
   agx_bo_cache_evict_all(&dev->dev);
   dev->dev.bo_cache.size_counter = heap->cached;
   pdev->mem_heap_count = 1;
   fake_total = 32 * gib;
   set_fake_available(64 * gib);
   heap->capacity = heap->size = heap->allocation_limit = 8 * gib;
   sibling_snapshot = 0;
   limited = true;

   /* 1. Inside a 2 GiB cgroup (limit 2048 MiB, host 384 MiB -> 1664 MiB free)
    * with abundant host RAM, budget is clamped to the cgroup headroom rather
    * than the 8 GiB heap. */
   pdev->budget_sample.when_ns = 0;
   uint64_t expected =
      vk_physical_device_heap_budget(limit - host, pct, heap->size, 0);
   assert(budget_headroom(pdev) == expected);

   /* 2. Tighter cgroup headroom (128 MiB free via sibling usage) lowers the
    * budget accordingly and prevents stale cache reuse. */
   sibling_snapshot = limit - host - 128 * MIB;
   pdev->budget_sample.when_ns = 0;
   expected = vk_physical_device_heap_budget(128 * MIB, pct, heap->size, 0);
   assert(budget_headroom(pdev) == expected);

   /* 3. Exhausted cgroup (0 bytes free) keeps heapBudget >= 1 when empty and
    * heapBudget >= heapUsage when allocations are live, while counting idle
    * cached BOs that freeing/reusing can reclaim inside the cgroup. */
   sibling_snapshot = limit;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == 1);

   sibling_snapshot = 0;
   assert(alloc(dev, 256 * MIB, &held) == VK_SUCCESS);
   sibling_snapshot = limit;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == 0);
   hk_FreeMemory(hk_device_to_handle(dev), held, &allocator);
   agx_bo_cache_evict_all(&dev->dev);

   sibling_snapshot = 0;
   cache_bo(dev, 64 * MIB);
   sibling_snapshot = limit;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == 64 * MIB);
   agx_bo_cache_evict_all(&dev->dev);

   /* 4. On a 128 GiB host (reserve 2.56 GiB > 2 GiB cgroup limit), the host
    * reserve is not double-subtracted from the cgroup's remaining 512 MiB. */
   fake_total = 128 * gib;
   set_fake_available(100 * gib);
   sibling_snapshot = limit - host - 512 * MIB;
   pdev->budget_sample.when_ns = 0;
   expected = vk_physical_device_heap_budget(512 * MIB, pct, heap->size, 0);
   assert(budget_headroom(pdev) == expected);

   /* 5. When host RAM itself is below the host reserve, the host reserve still
    * governs even if the cgroup has headroom left. */
   fake_total = 32 * gib;
   set_fake_available(gib - 64 * MIB);
   sibling_snapshot = 0;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == 1);

   /* 6. Virtio ignores guest cgroup limits for host GPU memory. */
   set_fake_available(64 * gib);
   sibling_snapshot = limit;
   pdev->dev.is_virtio = true;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == heap->size);
   pdev->dev.is_virtio = false;

   /* 7. Unlimited cgroup is a no-op. */
   limited = false;
   pdev->budget_sample.when_ns = 0;
   assert(budget_headroom(pdev) == heap->size);

   sibling_snapshot = 0;
   dev->dev.bo_cache.size_counter = NULL;
   pdev->mem_heap_count = 0;
   pdev->budget_sample.when_ns = 0;
   fake_total = 32 * gib;
   set_fake_available(64 * gib);
   limited = true;
}


/* When Linux swap/zram is active, hk_init_sysmem_heap() advertises full UMA
 * capacity rather than half RAM. Admission (hk_system_memory_fits) and
 * VK_EXT_memory_budget must both credit conservative SwapFree headroom so
 * MemAvailable dipping below the 1 GiB reserve under default
 * vm.watermark_scale_factor does not cause premature OOM while preserving the
 * physical RAM floor, heap limits, and cgroup v2 caps. */
static void
test_swap_zram_budget_admission(struct hk_device *dev)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_memory_heap *heap = &pdev->mem_heaps[0];
   const uint64_t gib = 1024 * MIB;
   VkDeviceMemory mem_a, mem_b;

   passing = 1024;
   limited = false;
   free_returns_available = false;
   agx_bo_cache_evict_all(&dev->dev);
   dev->dev.bo_cache.size_counter = heap->cached;
   pdev->mem_heap_count = 1;
   fake_total = 16 * gib;
   heap->capacity = heap->size = heap->allocation_limit = 13 * gib;
   pdev->budget_sample.when_ns = 0;

   /* 1. Swapless baseline: MemAvailable = 768 MiB (< 1 GiB reserve) refuses
    * 64 MiB and reports zero headroom. */
   fake_swap_free = 0;
   swap_readable = true;
   set_fake_available(768 * MIB);
   assert(alloc(dev, 64 * MIB, &mem_a) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(budget_headroom(pdev) == 1);

   /* 2. With 8 GiB swap/zram free (4 GiB conservative credit -> 4.75 GiB
    * effective -> 3.75 GiB above reserve), 64 MiB is admitted and budget
    * reports positive headroom. */
   fake_swap_free = 8 * gib;
   pdev->budget_sample.when_ns = 0;
   const uint64_t expected_headroom =
      vk_physical_device_heap_budget(3 * gib + 768 * MIB, 0.9f, heap->size, 0);
   assert(budget_headroom(pdev) == expected_headroom);
   meminfo_reads = 0;
   assert(alloc(dev, 64 * MIB, &mem_a) == VK_SUCCESS);
   assert(meminfo_reads == 1);

   /* 3. Swap-backed admissions must NOT populate the 10 ms meminfo cache:
    * dropping MemAvailable below the 128 MiB physical floor without advancing
    * fake_now_ns must immediately refuse the next allocation and report
    * over-budget (heapBudget < heapUsage). */
   fake_available = 128 * MIB - 1;
   assert(alloc(dev, 64 * MIB, &mem_b) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(meminfo_reads == 2);
   pdev->budget_sample.when_ns = 0;
   assert(heap_budget(pdev) < *heap->used);
   assert(heap_budget(pdev) == 1);

   /* 4. Unreadable swap falls back cleanly to physical RAM only. */
   set_fake_available(768 * MIB);
   swap_readable = false;
   assert(alloc(dev, 64 * MIB, &mem_b) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   swap_readable = true;

   /* 5. A single allocation larger than effective_avail - reserve (3.75 GiB)
    * is still refused even when swap is active, without entering the kernel BO
    * allocator. Check a < 4 GiB size first so 32-bit hosts exercise the swap
    * admission path, then check >= 4 GiB sizes so 32-bit hosts cannot truncate
    * aligned_size modulo 2^32 into 0 or a small BO. */
   set_fake_available(768 * MIB);
   fake_swap_free = 8 * gib;
   bo_calls = 0;
   meminfo_reads = 0;
   assert(alloc(dev, 3 * gib + 896 * MIB, &mem_b) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(meminfo_reads == 1);
   assert(bo_calls == 0);
   assert(alloc(dev, 4 * gib, &mem_b) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == 0);

   if ((uint64_t)SIZE_MAX < 4 * gib) {
      /* Even with abundant RAM, requests whose page-aligned size exceeds
       * SIZE_MAX must fail before reaching size_t-taking BO helpers. */
      set_fake_available(12 * gib);
      bo_calls = 0;
      meminfo_reads = 0;
      assert(alloc(dev, (uint64_t)SIZE_MAX - 16384 + 2, &mem_b) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(alloc(dev, 4 * gib, &mem_b) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(alloc(dev, 4 * gib + 64 * MIB, &mem_b) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(bo_calls == 0 && meminfo_reads == 0);
      set_fake_available(768 * MIB);
   }

   /* 6. Cgroup v2 hard memory.max still clamps VK_EXT_memory_budget even when
    * host swap is abundant. */
   limited = true;
   sibling_snapshot = limit - host - pinned - 128 * MIB;
   pdev->budget_sample.when_ns = 0;
   const uint64_t cgroup_headroom =
      vk_physical_device_heap_budget(128 * MIB, 0.9f, heap->size, 0);
   assert(budget_headroom(pdev) == cgroup_headroom);
   limited = false;
   sibling_snapshot = 0;

   hk_FreeMemory(hk_device_to_handle(dev), mem_a, &allocator);
   agx_bo_cache_evict_all(&dev->dev);
   dev->dev.bo_cache.size_counter = NULL;
   pdev->mem_heap_count = 0;
   pdev->budget_sample.when_ns = 0;
   heap->capacity = heap->size = heap->allocation_limit = 8 * gib;
   fake_swap_free = 0;
   swap_readable = true;
   fake_total = 32 * gib;
   set_fake_available(64 * gib);
   limited = true;
}

int
main(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   assert(instance && dev && pdev);
   pdev->vk.instance = &instance->vk;
   dev->vk.alloc = *vk_default_allocator();
   allocator = dev->vk.alloc;
   allocator.pfnAllocation = allocate;
   allocator.pfnFree = release;
   dev->vk.physical = &pdev->vk;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->dev.chip = AGX_CHIP_G17P;
   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   static struct hk_heap_usage heap_usage;
   pdev->heap_usage = &heap_usage;
   pdev->mem_types[0].heapIndex = 0;
   pdev->mem_heaps[0].size = 8 * 1024 * MIB;
   pdev->mem_heaps[0].allocation_limit = pdev->mem_heaps[0].size;
   pdev->mem_heaps[0].capacity = pdev->mem_heaps[0].size;
   pdev->mem_heaps[0].used = &heap_usage.used[0];
   pdev->mem_heaps[0].cached = &heap_usage.cached[0];
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   list_inithead(&dev->dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++i)
      list_inithead(&dev->dev.bo_cache.buckets[i]);
   util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x1000000000), UINT64_C(1) << 40);
   dev->dev.ops.bo_alloc = mock_bo_alloc;
   dev->dev.ops.bo_free = mock_bo_free;
   dev->dev.ops.bo_mmap = mock_bo_mmap_fail;
   init_wsi(dev);

   /* The CTS tries callback limits 0..1024, including an extent requiring
    * four 1 GiB images. No attempt may enter the kernel above the hard limit,
    * and every completed image must be freed on the next image's failure. */
   for (unsigned count = 0; count <= 1024; ++count) {
      passing = count;
      swapchain_attempt(dev, 1024 * MIB);
      passing = count;
      swapchain_attempt(dev, 256 * MIB);
   }
   assert(peak == 1024 * MIB);
   assert(trims && bo_calls && successes);

   /* Preserve the current error paths after backing was allocated. Ordinary
    * VkDeviceMemory allocations do not bind a sparse read-only shadow, so
    * bind_fails does not fail swapchain allocation. */
   passing = 1024;
   bind_fails = true;
   unsigned before = bo_calls;
   unsigned binds_before_swap = bind_calls;
   swapchain_attempt(dev, 256 * MIB);
   assert(bo_calls == before + 4 && bind_calls == binds_before_swap);
   bind_fails = false;
   bo_fails = true;
   passing = 1024;
   before = bo_calls;
   swapchain_attempt(dev, 256 * MIB);
   assert(bo_calls == before + 2);
   bo_fails = false;
   passing = 1024;
   image_bind_fails = true;
   swapchain_attempt(dev, 256 * MIB);
   assert(exported_count == 1);
   image_bind_fails = false;
   passing = 1024;
   export_fails = true;
   swapchain_attempt(dev, 256 * MIB);
   assert(exported_count == 1);
   export_fails = false;

   /* Application allocations are admitted by the allocator/kernel, even when
    * a WSI budget snapshot would refuse them. No cgroup query or trim occurs. */
   sibling_snapshot = 1536 * MIB;
   limited = true;
   passing = 4;
   VkDeviceMemory memory = 0;
   before = budget_queries;
   unsigned old_trims = trims;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   assert(budget_queries == before && trims == old_trims);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   sibling_snapshot = 0;
   assert(!pinned && !host_live);


   passing = 4;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   VkMemoryGetFdInfoKHR get_fd = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = memory,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   int fd = 88;
   assert(hk_GetMemoryFdKHR(hk_device_to_handle(dev), &get_fd, &fd) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(fd == -1);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!pinned && !host_live);

   /* The real headless path first probes dma-buf sync-file support with a
    * small export allocation lacking WSI_MEMORY_ALLOCATE_INFO_MESA. Its
    * failed export must release backing too, with no cache growth. */
   const VkExportMemoryAllocateInfo export_info = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   const VkMemoryAllocateInfo probe_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &export_info,
      .allocationSize = 4096,
   };
   passing = 4;
   assert(hk_wsi_allocate_memory(hk_device_to_handle(dev), &probe_info,
                                &allocator, &memory) == VK_SUCCESS);
   assert(hk_device_memory_from_handle(memory)->bo->flags & AGX_BO_SHAREABLE);
   get_fd.memory = memory;
   assert(hk_GetMemoryFdKHR(hk_device_to_handle(dev), &get_fd, &fd) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   /* Verify export error handling holds on non-G17P chips and virtio too. */
   dev->dev.chip = AGX_CHIP_G17C;
   assert(hk_GetMemoryFdKHR(hk_device_to_handle(dev), &get_fd, &fd) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   dev->dev.chip = AGX_CHIP_G13G;
   assert(hk_GetMemoryFdKHR(hk_device_to_handle(dev), &get_fd, &fd) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   dev->dev.is_virtio = true;
   assert(hk_GetMemoryFdKHR(hk_device_to_handle(dev), &get_fd, &fd) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   dev->dev.is_virtio = false;
   dev->dev.chip = AGX_CHIP_G17P;
   /* Reserve-unmap with a NULL BO map must succeed without calling MAP_FIXED. */
   const VkMemoryUnmapInfoKHR reserve_unmap = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR,
      .memory = memory,
      .flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT,
   };
   assert(hk_UnmapMemory2KHR(hk_device_to_handle(dev), &reserve_unmap) ==
          VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!pinned && !host_live && !dev->dev.bo_cache.size);

   /* The advertised heap can exceed the capacity for fresh allocations. */
   pdev->mem_heaps[0].allocation_limit = 512 * MIB;
   before = bo_calls;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(alloc(dev, UINT64_MAX, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   heap_usage.used[0] = 511 * MIB;
   assert(alloc(dev, 2 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(heap_usage.used[0] == 511 * MIB);
   heap_usage.used[0] = 0;
   assert(bo_calls == before);
   pdev->mem_heaps[0].allocation_limit = 8 * 1024 * MIB;

   /* With a full-size app limit, live driver BOs consume heap capacity.
    * Reject before allocating a BO, including when usage exceeds size.
    */
   pdev->mem_heaps[0].internal = &heap_usage.internal[0];
   heap_usage.used[0] = 8 * 1024 * MIB - 2 * MIB;
   p_atomic_set(&heap_usage.internal[0].value, MIB);
   assert(alloc(dev, 2 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   heap_usage.used[0] = 0;
   p_atomic_set(&heap_usage.internal[0].value, 9 * 1024 * MIB);
   assert(alloc(dev, MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == before);
   p_atomic_set(&heap_usage.internal[0].value, 0);

   /* Missing/unlimited cgroups keep normal allocation behavior. */
   limited = false;
   passing = 4;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!pinned && !host_live && !kernel_oom_attempts);

   passing = 1024;
   /* The free-memory reserve is max(1 GiB, 2% of RAM), 1 GiB for 32 GiB of
    * RAM. One byte short of size plus reserve is refused before any BO is
    * allocated. Exactly enough passes. */
   set_fake_available(2048 * MIB - 1);
   before = bo_calls;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == before);
   set_fake_available(2048 * MIB);
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);

   /* Above 50 GiB of RAM the reserve is 2% of RAM. */
   fake_total = UINT64_C(128) * 1024 * MIB;
   set_fake_available(1024 * MIB + fake_total / 50 - 1);
   assert(alloc(dev, 1024 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   set_fake_available(1024 * MIB + fake_total / 50);
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   fake_total = UINT64_C(32) * 1024 * MIB;

   /* Allocations below 1 MiB are never refused, 1 MiB is. Below 1 MiB
    * /proc/meminfo is not read. */
   set_fake_available(0);
   meminfo_reads = 0;
   assert(alloc(dev, MIB / 2, &memory) == VK_SUCCESS);
   assert(!meminfo_reads);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   /* The freed 512 KiB BO is still cached, so the refusal evicts it and
    * reads /proc/meminfo once more. */
   assert(alloc(dev, MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(meminfo_reads == 2);
   assert(!dev->dev.bo_cache.size);

   /* An unreadable /proc/meminfo leaves only the heap limit. */
   meminfo_readable = false;
   assert(alloc(dev, 1024 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   meminfo_readable = true;

   /* A BO served from the BO cache allocates nothing and issues zero VM_BIND
    * calls (ordinary VkDeviceMemory does not bind a sparse read-only shadow),
    * so it passes at the reserve. A different size that misses the cache is
    * refused. */
   set_fake_available(64 * 1024 * MIB);
   unsigned binds_before = bind_calls;
   assert(alloc(dev, 64 * MIB, &memory) == VK_SUCCESS);
   assert(bind_calls == binds_before);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   set_fake_available(1024 * MIB);
   before = bo_calls;
   /* A cache hit does not read /proc/meminfo; a miss reads it once. */
   meminfo_reads = 0;
   binds_before = bind_calls;
   assert(alloc(dev, 64 * MIB, &memory) == VK_SUCCESS);
   assert(bo_calls == before && bind_calls == binds_before);
   assert(!meminfo_reads);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   /* A miss that does not fit evicts the cache, then asks once more. Freeing
    * the cached BO does not raise fake_available here, so it is refused. */
   assert(alloc(dev, 512 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == before && bind_calls == binds_before);
   assert(meminfo_reads == 2);
   assert(!pinned && !dev->dev.bo_cache.size);
   agx_bo_cache_evict_all(&dev->dev);

   /* When freeing the idle cached BOs gives back enough memory, the retry
    * after eviction admits the allocation instead of failing it. */
   set_fake_available(64 * 1024 * MIB);
   assert(alloc(dev, 64 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(dev->dev.bo_cache.size == 64 * MIB);
   set_fake_available(512 * MIB + 1024 * MIB - 1);
   free_returns_available = true;
   meminfo_reads = 0;
   before = bo_calls;
   assert(alloc(dev, 512 * MIB, &memory) == VK_SUCCESS);
   assert(meminfo_reads == 2);
   assert(bo_calls == before + 1);
   assert(!dev->dev.bo_cache.size && pinned == 512 * MIB);
   free_returns_available = false;
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   agx_bo_cache_evict_all(&dev->dev);

   /* Burst allocations within the 10 ms TTL share one /proc/meminfo read and
    * decrement cached headroom; requests exceeding half of cached available,
    * exhausting decremented headroom, or arriving after TTL expiry re-read. */
   set_fake_available(1024 * MIB + 6 * MIB);
   meminfo_reads = 0;
   VkDeviceMemory burst[4];
   for (unsigned i = 0; i < 3; ++i)
      assert(alloc(dev, 2 * MIB, &burst[i]) == VK_SUCCESS);
   assert(meminfo_reads == 1);
   /* Decremented headroom is now 0 above the 1 GiB reserve; next 2 MiB must
    * re-read /proc/meminfo even within the 10 ms TTL. Lower fake_available
    * without advancing the clock to confirm the fresh read rejects it. */
   fake_available = 1024 * MIB;
   assert(alloc(dev, 2 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(meminfo_reads == 2); /* BO cache is empty, so no eviction retry */
   for (unsigned i = 0; i < 3; ++i)
      hk_FreeMemory(hk_device_to_handle(dev), burst[i], &allocator);
   agx_bo_cache_evict_all(&dev->dev);

   set_fake_available(2048 * MIB);
   meminfo_reads = 0;
   assert(alloc(dev, 2 * MIB, &burst[0]) == VK_SUCCESS);
   assert(meminfo_reads == 1);
   /* > half of cached available bypasses cache even within TTL. */
   assert(alloc(dev, 1024 * MIB, &burst[1]) == VK_SUCCESS);
   assert(meminfo_reads == 2);
   /* After TTL expires, even a small allocation re-reads /proc/meminfo. */
   fake_now_ns += INT64_C(11) * 1000 * 1000;
   assert(alloc(dev, 2 * MIB, &burst[2]) == VK_SUCCESS);
   assert(meminfo_reads == 3);
   for (unsigned i = 0; i < 3; ++i)
      hk_FreeMemory(hk_device_to_handle(dev), burst[i], &allocator);
   agx_bo_cache_evict_all(&dev->dev);

   /* The same low MemAvailable is admitted by a reclaim-capable kernel. */
   dev->dev.params.features |= DRM_ASAHI_FEATURE_IDLE_VM_RECLAIM;
   set_fake_available(0);
   meminfo_reads = 0;
   /* Only the kernel refuses memory (limit - host = 1664 MiB here). When it
    * refuses while idle BOs sit in the BO cache, the allocation evicts the
    * cache and tries once more. The mock kernel counts cached BOs as
    * pinned. */
   passing = 1024;
   limited = true;
   VkDeviceMemory cached_chunks[4];
   for (unsigned i = 0; i < 4; ++i)
      assert(alloc(dev, 64 * MIB, &cached_chunks[i]) == VK_SUCCESS);
   for (unsigned i = 0; i < 4; ++i)
      hk_FreeMemory(hk_device_to_handle(dev), cached_chunks[i], &allocator);
   assert(dev->dev.bo_cache.size == 256 * MIB);
   before = bo_calls;
   kernel_oom_attempts = 0;
   assert(alloc(dev, 1536 * MIB, &memory) == VK_SUCCESS);
   assert(bo_calls == before + 2 && kernel_oom_attempts == 1);
   assert(!dev->dev.bo_cache.size && pinned == 1536 * MIB);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!dev->dev.bo_cache.size && !pinned);
   /* With nothing to evict, a kernel refusal fails the allocation. */
   assert(alloc(dev, 2048 * MIB, &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(!pinned);
   /* Capture/replay memory is left to the kernel as well, and a refusal
    * evicts the BO cache and tries once more. */
   for (unsigned i = 0; i < 4; ++i)
      assert(alloc(dev, 64 * MIB, &cached_chunks[i]) == VK_SUCCESS);
   for (unsigned i = 0; i < 4; ++i)
      hk_FreeMemory(hk_device_to_handle(dev), cached_chunks[i], &allocator);
   assert(dev->dev.bo_cache.size == 256 * MIB);
   before = bo_calls;
   kernel_oom_attempts = 0;
   assert(alloc_capture_replay(dev, 1536 * MIB, &memory) == VK_SUCCESS);
   assert(bo_calls == before + 2 && kernel_oom_attempts == 1);
   assert(!dev->dev.bo_cache.size && pinned == 1536 * MIB);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!pinned);
   kernel_oom_attempts = 0;
   limited = false;

   assert(!meminfo_reads);
   dev->dev.params.features &= ~DRM_ASAHI_FEATURE_IDLE_VM_RECLAIM;
   set_fake_available(64 * 1024 * MIB);
   /* Capture/replay memory never comes from the cache and never goes back
    * to it, but a refusal still evicts the cache and asks once more. */
   set_fake_available(64 * 1024 * MIB);
   assert(alloc(dev, 64 * MIB, &memory) == VK_SUCCESS);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(dev->dev.bo_cache.size == 64 * MIB);
   set_fake_available(512 * MIB + 1024 * MIB - 1);
   free_returns_available = true;
   meminfo_reads = 0;
   before = bo_calls;
   assert(alloc_capture_replay(dev, 512 * MIB, &memory) == VK_SUCCESS);
   assert(meminfo_reads == 2 && bo_calls == before + 1);
   assert(!dev->dev.bo_cache.size && pinned == 512 * MIB);
   free_returns_available = false;
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(!dev->dev.bo_cache.size && !pinned);
   /* Without anything to evict, it is refused. */
   set_fake_available(1024 * MIB);
   assert(alloc_capture_replay(dev, 512 * MIB, &memory) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);

   /* Warm BO-cache reuse across 4 KiB..64 MiB must issue zero VM_BINDs
    * (ordinary VkDeviceMemory does not bind a sparse read-only shadow),
    * isolate memory types by BO flags, and reset cleanly on cache eviction. */
   set_fake_available(64 * 1024 * MIB);
   pdev->mem_types[1].heapIndex = 0;
   pdev->mem_types[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   static const uint64_t reuse_sizes[] = {
      4096, 65536, MIB, 16 * MIB, 64 * MIB,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(reuse_sizes); ++i) {
      before = bo_calls;
      binds_before = bind_calls;
      assert(alloc(dev, reuse_sizes[i], &memory) == VK_SUCCESS);
      assert(bo_calls == before + 1 && bind_calls == binds_before);
      struct agx_bo *first_bo = hk_device_memory_from_handle(memory)->bo;
      assert(!first_bo->ro_shadow_bound);
      hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);

      for (unsigned iter = 0; iter < 3; ++iter) {
         assert(alloc(dev, reuse_sizes[i], &memory) == VK_SUCCESS);
         assert(hk_device_memory_from_handle(memory)->bo == first_bo);
         assert(bo_calls == before + 1 && bind_calls == binds_before);
         hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
      }
   }

   /* HOST_CACHED (AGX_BO_WRITEBACK) must not reuse an uncached BO. */
   before = bo_calls;
   binds_before = bind_calls;
   assert(alloc_type(dev, 16 * MIB, 1, &memory) == VK_SUCCESS);
   assert(bo_calls == before + 1 && bind_calls == binds_before);
   struct agx_bo *wb_bo = hk_device_memory_from_handle(memory)->bo;
   assert(wb_bo->flags & AGX_BO_WRITEBACK);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(alloc_type(dev, 16 * MIB, 1, &memory) == VK_SUCCESS);
   assert(hk_device_memory_from_handle(memory)->bo == wb_bo);
   assert(bo_calls == before + 1 && bind_calls == binds_before);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);

   /* Ordinary vkAllocateMemory does not issue an eager RO shadow VM_BIND, so
    * bind_fails does not disturb it. */
   bind_fails = true;
   binds_before = bind_calls;
   assert(alloc(dev, 2 * MIB, &memory) == VK_SUCCESS);
   assert(bind_calls == binds_before);
   assert(!hk_device_memory_from_handle(memory)->bo->ro_shadow_bound);
   bind_fails = false;
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);

   /* Evicting the cache closes every handle; a fresh allocation creates a new
    * BO without an eager RO shadow bind. */
   agx_bo_cache_evict_all(&dev->dev);
   assert(!pinned && !dev->dev.bo_cache.size);
   before = bo_calls;
   binds_before = bind_calls;
   assert(alloc(dev, 64 * MIB, &memory) == VK_SUCCESS);
   assert(bo_calls == before + 1 && bind_calls == binds_before);
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   agx_bo_cache_evict_all(&dev->dev);
   assert(!pinned && !dev->dev.bo_cache.size);

   /* An fd import whose object is smaller than allocationSize is refused,
    * releases the object and leaves the fd with the caller. One at least as
    * large is taken and consumes the fd. */
   VkImportMemoryFdInfoKHR import_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = open("/dev/null", O_RDONLY | O_CLOEXEC),
   };
   assert(import_info.fd >= 0);
   const VkMemoryAllocateInfo import_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import_info,
      .allocationSize = MIB,
   };
   import_size = 16384;
   before = bo_calls;
   assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc, &allocator,
                            &memory) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   assert(bo_calls == before + 1 && !pinned && !host_live);
   assert(!*hk_device_physical(dev)->mem_heaps[0].used);
   assert(fcntl(import_info.fd, F_GETFD) != -1);
   import_size = MIB - 16384;
   assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc, &allocator,
                            &memory) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   assert(!pinned && fcntl(import_info.fd, F_GETFD) != -1);

   /* The requested 1 MiB fits, but the actual imported BO does not.
    * Roll back its charge and leave the fd with the caller.
    */
   import_size = 4 * MIB;
   before = bo_calls;
   p_atomic_set(&heap_usage.internal[0].value, pdev->mem_heaps[0].size - 2 * MIB);
   assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc, &allocator,
                            &memory) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(bo_calls == before + 1 && !pinned && !host_live);
   assert(!heap_usage.used[0] && fcntl(import_info.fd, F_GETFD) != -1);
   p_atomic_set(&heap_usage.internal[0].value, 0);

   for (unsigned i = 0; i < 2; ++i) {
      import_size = i ? 4 * MIB : MIB;
      const int fd = import_info.fd;
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc,
                               &allocator, &memory) == VK_SUCCESS);
      assert(hk_device_memory_from_handle(memory)->bo->size == import_size);
      assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
      hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
      import_info.fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      assert(import_info.fd >= 0);
   }
   close(import_info.fd);

   /* Map-OOM in hk_CreateDescriptorPool must release its BO and host object. */
   const VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 16,
   };
   const VkDescriptorPoolCreateInfo dp_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 4,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   passing = 16;
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &dp_info,
                                  &allocator, &dpool) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(dpool == VK_NULL_HANDLE);
   agx_bo_cache_evict_all(&dev->dev);
   assert(!pinned && !host_live && !dev->dev.bo_cache.size);

   /* Map-OOM in hk_pool_alloc_from_slow large-BO path must not leak or append. */
   struct hk_cmd_pool cmd_pool = {0};
   cmd_pool.vk.base.device = &dev->vk;
   struct hk_cmd_buffer cmd = {0};
   vk_object_base_init(&dev->vk, &cmd.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd.vk.pool = &cmd_pool.vk;
   util_dynarray_init(&cmd.large_bos, NULL);
   struct agx_ptr slow = hk_pool_alloc_from_slow(
      &cmd, &cmd.uploader.main, HK_CMD_BO_SIZE + 4096, 16, HK_CMD_BO_MAIN);
   assert(slow.cpu == NULL && slow.gpu == 0);
   assert(cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(util_dynarray_num_elements(&cmd.large_bos, struct agx_bo *) == 0);
   util_dynarray_fini(&cmd.large_bos);
   agx_bo_cache_evict_all(&dev->dev);
   assert(!pinned && !dev->dev.bo_cache.size);

   /* Empty-region hk_CmdCopyBuffer2 and nested empty xfer ranges must not wrap
    * or widen an active transfer range to 0. */
   const VkCopyBufferInfo2 empty_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .regionCount = 0,
   };
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&cmd), &empty_copy);
   assert(!cmd.sync.xfer_depth && !cmd.sync.xfer_dst.valid);
   hk_sync_xfer_begin_dst(&cmd, 0, 0, false);
   assert(cmd.sync.xfer_depth == 1 && !cmd.sync.xfer_dst.valid);
   hk_sync_xfer_end(&cmd);
   assert(cmd.sync.xfer_depth == 0);
   hk_sync_xfer_begin_dst(&cmd, 0x20000, 0x21000, false);
   hk_sync_xfer_begin_dst(&cmd, 0, 0, true);
   assert(cmd.sync.xfer_depth == 2 && cmd.sync.xfer_dst.valid);
   assert(cmd.sync.xfer_dst.lo == 0x20000 && cmd.sync.xfer_dst.hi == 0x21000);
   assert(!cmd.sync.xfer_dst.device_address);
   hk_sync_xfer_end(&cmd);
   hk_sync_xfer_end(&cmd);
   vk_object_base_finish(&cmd.vk.base);

   /* Host-pointer imports track aliasing per import via /proc/self/maps and
    * range overlap on every chip but M5 under its static rule, while
    * keeping va_alias_resources == 0 for disjoint private anonymous mappings. */
   const size_t host_sz = 65536;
   void *priv_a = mmap(NULL, host_sz * 2, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   void *shared_a = mmap(NULL, host_sz, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS, -1, 0);
   assert(priv_a != MAP_FAILED && shared_a != MAP_FAILED);

   /* Without VA-tagged caches (G13G): disjoint private-anonymous imports do
    * not raise va_alias_resources, overlapping or shared-mapping imports do,
    * and freeing restores 0. Barriers never take memory scope there. */
   dev->dev.chip = AGX_CHIP_G13G;
   dev->host_alias.dynamic = false;
   dev->may_alias_memory = false;
   assert(!dev->va_alias_resources && !dev->alias_live &&
          !hk_cdm_alias_scope(dev));

   VkDeviceMemory hm0 = 0, hm1 = 0, hm_ov = 0, hm_sh = 0;
   passing = 32;
   assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
   assert(dev->va_alias_resources == 0);
   assert(alloc_host(dev, (char *)priv_a + host_sz, host_sz, &hm1) == VK_SUCCESS);
   assert(dev->va_alias_resources == 0);
   assert(alloc_host(dev, priv_a, host_sz, &hm_ov) == VK_SUCCESS);
   assert(dev->va_alias_resources == 2 && !hk_cdm_alias_scope(dev));
   hk_FreeMemory(hk_device_to_handle(dev), hm_ov, &allocator);
   assert(dev->va_alias_resources == 0);
   assert(alloc_host(dev, shared_a, host_sz, &hm_sh) == VK_SUCCESS);
   assert(dev->va_alias_resources == 1 && !hk_cdm_alias_scope(dev));
   hk_FreeMemory(hk_device_to_handle(dev), hm_sh, &allocator);
   assert(dev->va_alias_resources == 0);
   hk_FreeMemory(hk_device_to_handle(dev), hm1, &allocator);
   hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
   assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
          !pinned && !host_live);

   /* Host-pointer imports align their GPU VA to 64 KiB even when the VMA heap
    * has a 16 KiB-aligned boundary available (D3D12 heap alignment promise). */
   struct agx_va *va_spacer =
      agx_va_alloc(&dev->dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(va_spacer != NULL);
   last_host_import_align = 0;
   passing = 16;
   assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
   assert(last_host_import_align == 64 * 1024);
   assert((hk_device_memory_addr(hk_device_memory_from_handle(hm0)) &
           (64 * 1024 - 1)) == 0);
   hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
   agx_va_free(&dev->dev, va_spacer, false);
   assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
          !pinned && !host_live);

   /* G17P and M5 (G17C) with host_alias.dynamic: va_alias_resources and
    * alias_live stay 0 for disjoint private-anonymous imports and track
    * overlaps/shared maps together; barrier scope follows alias_live. */
   static const enum agx_chip tagged[] = {AGX_CHIP_G17P, AGX_CHIP_G17C};
   for (unsigned i = 0; i < ARRAY_SIZE(tagged); ++i) {
      dev->dev.chip = tagged[i];
      dev->host_alias.dynamic = true;
      dev->may_alias_memory = false;
      passing = 32;
      assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
      assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
             !hk_cdm_alias_scope(dev));
      assert(alloc_host(dev, priv_a, host_sz, &hm_ov) == VK_SUCCESS);
      assert(dev->va_alias_resources == 2 && dev->alias_live == 2 &&
             hk_cdm_alias_scope(dev));
      hk_FreeMemory(hk_device_to_handle(dev), hm_ov, &allocator);
      assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
             !hk_cdm_alias_scope(dev));
      assert(alloc_host(dev, shared_a, host_sz, &hm_sh) == VK_SUCCESS);
      assert(dev->va_alias_resources == 1 && dev->alias_live == 1 &&
             hk_cdm_alias_scope(dev));
      hk_FreeMemory(hk_device_to_handle(dev), hm_sh, &allocator);
      hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
      assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
             !pinned && !host_live);
   }

   /* M5 static per-device fallback: writable host imports still count
    * unconditionally in va_alias_resources. */
   dev->host_alias.dynamic = false;
   dev->may_alias_memory = true;
   passing = 16;
   assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
   assert(dev->va_alias_resources == 1 && hk_cdm_alias_scope(dev));
   hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
   assert(dev->va_alias_resources == 0 && !pinned && !host_live);

   /* G17P with host_alias.dynamic + HK_SCOPED_ALIAS_FD=0 (scoped_fd=false):
    * fd imports promote alias_live unconditionally. */
   dev->dev.chip = AGX_CHIP_G17P;
   dev->host_alias.dynamic = true;
   dev->host_alias.scoped_fd = false;
   dev->may_alias_memory = false;
   import_info.fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(import_info.fd >= 0);
   import_size = MIB;
   passing = 16;
   assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc, &allocator,
                            &memory) == VK_SUCCESS);
   assert(dev->va_alias_resources == 1 && dev->alias_live == 1 &&
          hk_cdm_alias_scope(dev));
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
          !hk_cdm_alias_scope(dev));

   /* G17P with host_alias.dynamic + scoped_fd=true (default):
    * (a) Non-BDA fd/dma-buf import stays scoped (alias_live == 0,
    *     scoped_fd_live == 1) while va_alias_resources still counts it. */
   dev->host_alias.scoped_fd = true;
   import_info.fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(import_info.fd >= 0);
   passing = 16;
   assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc, &allocator,
                            &memory) == VK_SUCCESS);
   {
      VK_FROM_HANDLE(hk_device_memory, fd_mem, memory);
      assert(fd_mem->alias_fd && fd_mem->alias_fd_scoped &&
             !p_atomic_read(&fd_mem->alias_fd_global));
      assert(dev->va_alias_resources == 1 && dev->alias_live == 0 &&
             dev->host_alias.scoped_fd_live == 1 && !hk_cdm_alias_scope(dev));

      /* (b) Binding a normal SSBO keeps alias_live == 0 and marks buf->alias_fd. */
      struct hk_buffer normal_buf = {0};
      vk_object_base_init(&dev->vk, &normal_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
      normal_buf.vk.size = 4096;
      normal_buf.vk.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      const VkBindBufferMemoryInfo bind_normal = {
         .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
         .buffer = hk_buffer_to_handle(&normal_buf),
         .memory = memory,
      };
      assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind_normal) ==
             VK_SUCCESS);
      assert(normal_buf.alias_fd && normal_buf.alias_fd_mem == fd_mem);
      assert(dev->alias_live == 0 && !hk_cdm_alias_scope(dev));

      /* (c) Writing normal_buf into a non-UAB descriptor set sets has_alias_fd
       *     without promoting device-wide; writing into a UAB set promotes! */
      uint8_t desc_storage[64] = {0};
      struct {
         struct hk_descriptor_set_layout base;
         struct hk_descriptor_set_binding_layout b0;
      } layout_non_uab = {0}, layout_uab = {0};
      layout_non_uab.base.binding_count = 1;
      layout_non_uab.base.binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      layout_non_uab.base.binding[0].array_size = 1;
      layout_non_uab.base.binding[0].stride =
         sizeof(struct hk_storage_buffer_address);
      layout_uab = layout_non_uab;
      layout_uab.base.has_update_after_bind = true;

      struct hk_descriptor_set set_non_uab = {0}, set_uab = {0};
      vk_object_base_init(&dev->vk, &set_non_uab.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      set_non_uab.layout = &layout_non_uab.base;
      set_non_uab.mapped_ptr = desc_storage;
      set_non_uab.size = sizeof(desc_storage);

      vk_object_base_init(&dev->vk, &set_uab.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      set_uab.layout = &layout_uab.base;
      set_uab.mapped_ptr = desc_storage;
      set_uab.size = sizeof(desc_storage);

      const VkDescriptorBufferInfo buf_info = {
         .buffer = hk_buffer_to_handle(&normal_buf),
         .offset = 0,
         .range = 4096,
      };
      VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_non_uab),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &buf_info,
      };
      hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &write, 0, NULL);
      assert(set_non_uab.has_alias_fd);
      assert(dev->alias_live == 0 && !hk_cdm_alias_scope(dev));

      write.dstSet = hk_descriptor_set_to_handle(&set_uab);
      hk_UpdateDescriptorSets(hk_device_to_handle(dev), 1, &write, 0, NULL);
      assert(set_uab.has_alias_fd);
      assert(dev->alias_live == 1 && hk_cdm_alias_scope(dev));

      vk_object_base_finish(&set_uab.base);
      vk_object_base_finish(&set_non_uab.base);
      vk_object_base_finish(&normal_buf.vk.base);
   }
   hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
   assert(dev->va_alias_resources == 0 && dev->alias_live == 0 &&
          dev->host_alias.scoped_fd_live == 0 && !hk_cdm_alias_scope(dev));

   /* (d) BDA fd/dma-buf allocation promotes device-wide immediately. */
   {
      VkMemoryAllocateFlagsInfo bda_flags = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
         .pNext = &import_info,
      };
      VkMemoryAllocateInfo bda_alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &bda_flags,
         .allocationSize = MIB,
      };
      import_info.fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      assert(import_info.fd >= 0);
      passing = 16;
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &bda_alloc, &allocator,
                               &memory) == VK_SUCCESS);
      assert(dev->alias_live == 1 && dev->host_alias.scoped_fd_live == 0 &&
             hk_cdm_alias_scope(dev));
      hk_FreeMemory(hk_device_to_handle(dev), memory, &allocator);
      assert(dev->alias_live == 0 && !hk_cdm_alias_scope(dev));
   }

   /* (e) Coexistence with a host-pointer import promotes in both orders and
    *     drops cleanly when either side is freed. */
   {
      VkDeviceMemory fd_mem_h = VK_NULL_HANDLE;
      passing = 32;
      assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
      assert(dev->alias_live == 0 && !hk_cdm_alias_scope(dev));

      import_info.fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
      assert(import_info.fd >= 0);
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &import_alloc,
                               &allocator, &fd_mem_h) == VK_SUCCESS);
      assert(dev->host_alias.scoped_fd_live == 1 &&
             dev->host_alias.fd_host_promoted && dev->alias_live == 1 &&
             hk_cdm_alias_scope(dev));

      hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
      assert(dev->host_alias.scoped_fd_live == 1 &&
             !dev->host_alias.fd_host_promoted && dev->alias_live == 0 &&
             !hk_cdm_alias_scope(dev));

      assert(alloc_host(dev, priv_a, host_sz, &hm0) == VK_SUCCESS);
      assert(dev->host_alias.fd_host_promoted && dev->alias_live == 1 &&
             hk_cdm_alias_scope(dev));

      hk_FreeMemory(hk_device_to_handle(dev), fd_mem_h, &allocator);
      assert(dev->host_alias.scoped_fd_live == 0 &&
             !dev->host_alias.fd_host_promoted && dev->alias_live == 0 &&
             !hk_cdm_alias_scope(dev));

      hk_FreeMemory(hk_device_to_handle(dev), hm0, &allocator);
      assert(dev->alias_live == 0 && dev->va_alias_resources == 0);
   }
   dev->host_alias.scoped_fd = false;
   dev->host_alias.dynamic = false;

   munmap(shared_a, host_sz);
   munmap(priv_a, host_sz * 2);

   /* Verify pure DEVICE_LOCAL GPU-cached allocation flags, BO-cache
    * isolation, ZERO_INITIALIZE fresh-BO allocation, and CPU-map refusal on
    * drm/aurora. */
   {
      struct agx_aurora_v2_state v2 = { .private_cached = true };
      dev->dev.aurora_v2 = &v2;
      pdev->dev.aurora_v2 = &v2;
      const uint8_t saved_count = pdev->mem_type_count;
      const VkMemoryType saved_types[3] = {
         pdev->mem_types[0], pdev->mem_types[1], pdev->mem_types[2],
      };
      pdev->mem_types[0] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = 0,
      };
      pdev->mem_types[1] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = 0,
      };
      pdev->mem_type_count = 2;
      set_fake_available(64 * 1024 * MIB);
      passing = 32;

      VkDeviceMemory priv_mem = VK_NULL_HANDLE;
      VkDeviceMemory vis_mem = VK_NULL_HANDLE;
      VkDeviceMemory exp_mem = VK_NULL_HANDLE;
      VkDeviceMemory wsi_mem = VK_NULL_HANDLE;
      VkDeviceMemory zero_mem = VK_NULL_HANDLE;

      assert(alloc_type(dev, MIB, 0, &priv_mem) == VK_SUCCESS);
      struct hk_device_memory *priv = hk_device_memory_from_handle(priv_mem);
      assert((priv->bo->flags & AGX_BO_GPU_CACHED) != 0);
      assert(hk_device_memory_copy_map(priv) == NULL);

      /* hk_BindBufferMemory2 marks non-sparse buffers bound to GPU-cached BOs
       * on drm/aurora, and leaves uncached/overridden/drm-asahi buffers clear. */
      {
         struct hk_buffer b_cached = {0};
         vk_object_base_init(&dev->vk, &b_cached.vk.base, VK_OBJECT_TYPE_BUFFER);
         b_cached.vk.size = MIB;
         const VkBindBufferMemoryInfo bi_cached = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&b_cached),
            .memory = priv_mem,
         };
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi_cached) ==
                VK_SUCCESS);
         assert(b_cached.gpu_cached);

         /* AURORA_GPU_CACHED=0 / AURORA_GPU_UNCACHED=1 disables caching. */
         v2.private_cached = false;
         struct hk_buffer b_override = {0};
         vk_object_base_init(&dev->vk, &b_override.vk.base,
                             VK_OBJECT_TYPE_BUFFER);
         b_override.vk.size = MIB;
         const VkBindBufferMemoryInfo bi_override = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&b_override),
            .memory = priv_mem,
         };
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1,
                                     &bi_override) == VK_SUCCESS);
         assert(!b_override.gpu_cached);

         /* drm/asahi (aurora_v2 == NULL) never marks buffers GPU-cached. */
         dev->dev.aurora_v2 = NULL;
         struct hk_buffer b_asahi = {0};
         vk_object_base_init(&dev->vk, &b_asahi.vk.base, VK_OBJECT_TYPE_BUFFER);
         b_asahi.vk.size = MIB;
         const VkBindBufferMemoryInfo bi_asahi = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&b_asahi),
            .memory = priv_mem,
         };
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi_asahi) ==
                VK_SUCCESS);
         assert(!b_asahi.gpu_cached);

         dev->dev.aurora_v2 = &v2;
         v2.private_cached = true;
      }

      void *mapped = (void *)0x1;
      VkMemoryMapInfoKHR map_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
         .memory = priv_mem,
         .size = VK_WHOLE_SIZE,
      };
      assert(hk_MapMemory2KHR(hk_device_to_handle(dev), &map_info, &mapped) ==
             VK_ERROR_MEMORY_MAP_FAILED);
      assert(mapped == NULL);

      /* Free into cache: HOST_VISIBLE must not reuse GPU-cached BO;
       * ZERO_INITIALIZE must allocate a fresh BO without CPU memset. */
      struct agx_bo *priv_bo = priv->bo;
      hk_FreeMemory(hk_device_to_handle(dev), priv_mem, &allocator);

      const unsigned calls_before_vis = bo_calls;
      assert(alloc_type(dev, MIB, 1, &vis_mem) == VK_SUCCESS);
      assert(bo_calls == calls_before_vis + 1);
      assert((hk_device_memory_from_handle(vis_mem)->bo->flags &
              AGX_BO_GPU_CACHED) == 0);
      {
         struct hk_buffer b_vis = {0};
         vk_object_base_init(&dev->vk, &b_vis.vk.base, VK_OBJECT_TYPE_BUFFER);
         b_vis.vk.size = MIB;
         const VkBindBufferMemoryInfo bi_vis = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&b_vis),
            .memory = vis_mem,
         };
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi_vis) ==
                VK_SUCCESS);
         assert(!b_vis.gpu_cached);
      }
      hk_FreeMemory(hk_device_to_handle(dev), vis_mem, &allocator);

      const unsigned calls_before_zero = bo_calls;
      const VkMemoryAllocateFlagsInfo zero_flags = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT,
      };
      const VkMemoryAllocateInfo zero_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &zero_flags,
         .allocationSize = MIB,
         .memoryTypeIndex = 0,
      };
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &zero_ai,
                               &allocator, &zero_mem) == VK_SUCCESS);
      assert(bo_calls == calls_before_zero + 1);
      assert(hk_device_memory_from_handle(zero_mem)->bo != priv_bo);
      assert((hk_device_memory_from_handle(zero_mem)->bo->flags &
              AGX_BO_GPU_CACHED) != 0);
      hk_FreeMemory(hk_device_to_handle(dev), zero_mem, &allocator);

      /* Ordinary pure DEVICE_LOCAL allocation reuses from GPU-cached bucket. */
      const unsigned calls_before_reuse = bo_calls;
      assert(alloc_type(dev, MIB, 0, &priv_mem) == VK_SUCCESS);
      assert(bo_calls == calls_before_reuse);
      assert((hk_device_memory_from_handle(priv_mem)->bo->flags &
              AGX_BO_GPU_CACHED) != 0);

      /* Capture/replay BDA buffer binds must propagate AGX_BIND_CACHED to both
       * RW and RO mappings for AGX_BO_GPU_CACHED memory and omit it otherwise. */
      {
         const uint64_t saved_ro_offset = dev->dev.sparse_ro_offset;
         dev->dev.sparse_ro_offset = UINT64_C(0x8000000000);
         struct agx_va fake_va = {
            .addr = UINT64_C(0x1000000000),
            .size_B = 2 * AIL_PAGESIZE,
         };
         struct hk_buffer bda_buf = {0};
         vk_object_base_init(&dev->vk, &bda_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
         bda_buf.va = &fake_va;
         bda_buf.vk.device_address = fake_va.addr;
         bda_buf.vk.size = AIL_PAGESIZE;
         const VkBindBufferMemoryInfo bda_bind = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&bda_buf),
            .memory = priv_mem,
         };
         bind_log_count = 0;
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bda_bind) ==
                VK_SUCCESS);
         assert(bind_log_count == 2);
         assert(bind_log_addrs[0] == fake_va.addr);
         assert(bind_log_flags[0] ==
                (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED));
         assert(bind_log_addrs[1] == fake_va.addr + dev->dev.sparse_ro_offset);
         assert(bind_log_flags[1] == (DRM_ASAHI_BIND_READ | AGX_BIND_CACHED));

         /* With private_cached disabled (AURORA_GPU_CACHED=0), omit AGX_BIND_CACHED. */
         v2.private_cached = false;
         bind_log_count = 0;
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bda_bind) ==
                VK_SUCCESS);
         assert(bind_log_count == 2);
         assert(bind_log_flags[0] ==
                (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE));
         assert(bind_log_flags[1] == DRM_ASAHI_BIND_READ);
         v2.private_cached = true;

         /* Uncached HOST_VISIBLE memory must also omit AGX_BIND_CACHED. */
         assert(alloc_type(dev, MIB, 1, &vis_mem) == VK_SUCCESS);
         const VkBindBufferMemoryInfo vis_bind = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&bda_buf),
            .memory = vis_mem,
         };
         bind_log_count = 0;
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &vis_bind) ==
                VK_SUCCESS);
         assert(bind_log_count == 2);
         assert(bind_log_flags[0] ==
                (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE));
         assert(bind_log_flags[1] == DRM_ASAHI_BIND_READ);
         hk_FreeMemory(hk_device_to_handle(dev), vis_mem, &allocator);
         vk_object_base_finish(&bda_buf.vk.base);
         dev->dev.sparse_ro_offset = saved_ro_offset;
      }

      hk_FreeMemory(hk_device_to_handle(dev), priv_mem, &allocator);

      /* Exportable and WSI allocations on type 0 must NOT set AGX_BO_GPU_CACHED. */
      const VkExportMemoryAllocateInfo exp_info = {
         .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      const VkMemoryAllocateInfo exp_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &exp_info,
         .allocationSize = MIB,
         .memoryTypeIndex = 0,
      };
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &exp_ai,
                               &allocator, &exp_mem) == VK_SUCCESS);
      assert((hk_device_memory_from_handle(exp_mem)->bo->flags &
              AGX_BO_GPU_CACHED) == 0);
      {
         v2.gpu_cached = true;
         struct hk_buffer b_exp = {0};
         vk_object_base_init(&dev->vk, &b_exp.vk.base, VK_OBJECT_TYPE_BUFFER);
         b_exp.vk.size = MIB;
         const VkBindBufferMemoryInfo bi_exp = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .buffer = hk_buffer_to_handle(&b_exp),
            .memory = exp_mem,
         };
         assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi_exp) ==
                VK_SUCCESS);
         assert(!b_exp.gpu_cached);
         v2.gpu_cached = false;
      }
      hk_FreeMemory(hk_device_to_handle(dev), exp_mem, &allocator);

      const struct wsi_memory_allocate_info wsi_info = {
         .sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA,
      };
      const VkMemoryAllocateInfo wsi_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &wsi_info,
         .allocationSize = MIB,
         .memoryTypeIndex = 0,
      };
      assert(hk_AllocateMemory(hk_device_to_handle(dev), &wsi_ai,
                               &allocator, &wsi_mem) == VK_SUCCESS);
      assert((hk_device_memory_from_handle(wsi_mem)->bo->flags &
              AGX_BO_GPU_CACHED) == 0);
      hk_FreeMemory(hk_device_to_handle(dev), wsi_mem, &allocator);

      agx_bo_cache_evict_all(&dev->dev);
      dev->dev.aurora_v2 = NULL;
      pdev->dev.aurora_v2 = NULL;
      pdev->mem_types[0] = saved_types[0];
      pdev->mem_types[1] = saved_types[1];
      pdev->mem_types[2] = saved_types[2];
      pdev->mem_type_count = saved_count;
   }

   test_budget_admission(dev);
   test_cgroup_memory_budget(dev);
   test_swap_zram_budget_admission(dev);

   assert(!pinned && !host_live && !kernel_oom_attempts);
   wsi_headless_finish_wsi(&pdev->wsi_device, vk_default_allocator());
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   hk_host_imports_fini(&dev->host_alias.imports);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->host_alias.lock);
   util_vma_heap_finish(&dev->dev.main_heap);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
   free(dev);
   free(pdev);
   free(instance);
   puts("PASS: 2050 swapchain allocation attempts, sync-file probe and fd imports, no kernel OOM entry or retained backing");
   return 0;
}
