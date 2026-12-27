/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression for the Borealis large-mapping defect documented in
 * kurai021/lookatmyquant (VULKAN_DEVELOPMENT.md, "historical T0 finding"):
 * "the Borealis driver segfaults on vkUnmapMemory for mapped 5 GiB
 * allocations", observed on an Apple M2 Pro (G14S) with 16 GiB RAM.
 *
 * The defect family that produced that report was fixed in the
 * app-mapping-ownership and placed-map series (each VkDeviceMemory owns its
 * mapping length via bo->_map_size, map failure returns
 * VK_ERROR_MEMORY_MAP_FAILED instead of asserting out / returning success
 * with a NULL pointer). This test pins the contract so the defect cannot
 * return:
 *
 *  - vkAllocateMemory/vkMapMemory/vkUnmapMemory/vkFreeMemory round-trip at
 *    >1 MiB and multi-GiB sizes. The kernel mmap is a tmpfile-backed mock,
 *    so "5 GiB" costs a sparse file, not real pages.
 *  - A placed map covers the *allocation* size, not the backing BO: the BO
 *    cache may hand back a BO up to twice the requested size, and a
 *    whole-BO map/unmap clobbers whatever the application put next to its
 *    reservation.
 *  - A second vkMapMemory of an already-mapped object returns
 *    VK_ERROR_MEMORY_MAP_FAILED (VUID-vkMapMemory-memory-00678).
 *  - A failed backend map returns VK_ERROR_MEMORY_MAP_FAILED and clears
 *    *ppData -- never VK_SUCCESS with a NULL mapping.
 *  - vkFreeMemory of a still-mapped object tears the mapping down.
 *
 * Drives the real vk entrypoints on a fabricated device, in the style of
 * test-hk-memory-oom.c: only kernel-facing seams are mocked
 * (ops.bo_alloc/bo_free/bo_mmap and the agx_bo_bind/ioctl wrappers);
 * BO cache, refcounting, VA heaps and the hk_device_memory code are
 * production.
 */

#undef NDEBUG
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_memory_budget.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"
#include "util/os_misc.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MIB (UINT64_C(1024) * 1024)
#define GIB (UINT64_C(1024) * 1024 * 1024)

__typeof__(agx_bo_bind) __wrap_agx_bo_bind;
__typeof__(agx_bo_bind) __real_agx_bo_bind;
__typeof__(__vk_errorf) __wrap___vk_errorf;
__typeof__(os_get_available_system_memory) __wrap_os_get_available_system_memory;
__typeof__(os_get_total_physical_memory) __wrap_os_get_total_physical_memory;
__typeof__(hk_get_free_swap_memory) __wrap_hk_get_free_swap_memory;

static uint64_t fake_available = UINT64_C(64) * 1024 * MIB;
static uint64_t fake_total = UINT64_C(32) * 1024 * MIB;

bool
__wrap_os_get_available_system_memory(uint64_t *size)
{
   *size = fake_available;
   return true;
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
   *swap_free = 0;
   return true;
}

VkResult
__wrap___vk_errorf(const void *object, VkResult result,
                   const char *file, int line, const char *format, ...)
{
   (void)object; (void)file; (void)line; (void)format;
   return result;
}

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t address,
                   size_t size, uint64_t offset, uint32_t flags)
{
   (void)dev; (void)bo; (void)address; (void)size; (void)offset; (void)flags;
   return 0;
}

/* -------- kernel-facing mocks ----------------------------------------- */

#define MAX_BOS 16
static struct agx_bo *live_bos[MAX_BOS];
static int backing_fd[MAX_BOS];
static uint64_t pinned;
static bool bo_mmap_fails;
/* Oversize factor applied to the next bo_alloc, modelling a cached BO that
 * is larger than the VkDeviceMemory it backs. */
static unsigned next_alloc_oversize = 1;

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   unsigned handle;
   for (handle = 1; handle < MAX_BOS; ++handle)
      if (!live_bos[handle]) break;
   assert(handle < MAX_BOS);
   live_bos[handle] = bo;

   int fd = -1;
   char path[] = "/tmp/hk-large-map-XXXXXX";
   fd = mkstemp(path);
   assert(fd >= 0);
   unlink(path);
   assert(ftruncate(fd, (off_t)size * next_alloc_oversize) == 0);
   backing_fd[handle] = fd;

   bo->dev = dev;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->size = size * next_alloc_oversize;
   bo->align = align;
   bo->flags = flags;
   bo->va = va ?: agx_va_alloc(dev, bo->size, align, 0, 0);
   assert(bo->va);
   pinned += size;
   return bo;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   assert(handle && handle < MAX_BOS && live_bos[handle]);
   if (backing_fd[handle] >= 0) {
      close(backing_fd[handle]);
      backing_fd[handle] = -1;
   }
   free(live_bos[handle]);
   live_bos[handle] = NULL;
}

/* The mock kernel map: MAP_SHARED on the tmpfile, honouring `length` the
 * way agx_bo_mmap honours it. Two mappings of one BO share the file like
 * two CPU mappings of one GEM object. */
static void
mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   (void)dev;
   if (bo_mmap_fails) {
      bo->_map = NULL;
      bo->_map_size = 0;
      return;
   }
   int flags = MAP_SHARED | (fixed_addr ? MAP_FIXED : 0);
   bo->_map_size = length ?: bo->size;
   void *p = mmap(fixed_addr, bo->_map_size, PROT_READ | PROT_WRITE, flags,
                  backing_fd[bo->handle], 0);
   if (p == MAP_FAILED) {
      bo->_map = NULL;
      bo->_map_size = 0;
      return;
   }
   bo->_map = p;
}

static void
mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (bo->_map) {
      munmap(bo->_map, bo->_map_size ?: bo->size);
      bo->_map = NULL;
      bo->_map_size = 0;
   }
}

/* -------- helpers ------------------------------------------------------ */

static VkDeviceMemory
alloc_mem(struct hk_device *dev, uint64_t size)
{
   VkDeviceMemory memory = 0;
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
      .memoryTypeIndex = 0,
   };
   VkResult r = hk_AllocateMemory(hk_device_to_handle(dev), &info, NULL,
                                  &memory);
   assert(r == VK_SUCCESS && memory);
   return memory;
}

static struct hk_device_memory *
mem_obj(VkDeviceMemory memory)
{
   return hk_device_memory_from_handle(memory);
}

static void
map_mem(struct hk_device *dev, VkDeviceMemory memory, VkDeviceSize offset,
        VkDeviceSize size, void **pp)
{
   VkMemoryMapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .memory = memory, .offset = offset, .size = size,
   };
   VkResult r = hk_MapMemory2KHR(hk_device_to_handle(dev), &info, pp);
   assert(r == VK_SUCCESS && *pp);
}

static void
unmap_mem(struct hk_device *dev, VkDeviceMemory memory, VkFlags flags)
{
   VkMemoryUnmapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR,
      .memory = memory, .flags = flags,
   };
   VkResult r = hk_UnmapMemory2KHR(hk_device_to_handle(dev), &info);
   assert(r == VK_SUCCESS);
}

/* 1. The audited scenario: alloc -> map whole -> touch -> unmap -> free at
 *    >1 MiB and multi-GiB sizes. */
static void
large_map_unmap_cycle(struct hk_device *dev)
{
   static const uint64_t sizes[] = { 1 * MIB, 16 * MIB, 256 * MIB,
                                     1 * GIB, 5 * GIB };
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      /* A whole mapping has to fit in the process address space. */
      if (sizes[i] > SIZE_MAX)
         continue;

      VkDeviceMemory m = alloc_mem(dev, sizes[i]);
      void *p;
      map_mem(dev, m, 0, VK_WHOLE_SIZE, &p);
      memset(p, 0x41, 4096);
      memset((char *)p + sizes[i] - 4096, 0x42, 4096);
      unmap_mem(dev, m, 0);
      hk_FreeMemory(hk_device_to_handle(dev), m, NULL);
   }
}

/* 2. A placed map is bounded by the VkDeviceMemory's size, not the BO's.
 *    An over-sized BO under a whole-BO map would let unmap (or the RESERVE
 *    PROT_NONE) clobber the application's own mappings next door. */
static void
placed_map_bounded_by_allocation(struct hk_device *dev)
{
   const uint64_t alloc_size = 4 * MIB;
   next_alloc_oversize = 2;
   VkDeviceMemory m = alloc_mem(dev, alloc_size);
   next_alloc_oversize = 1;
   assert(mem_obj(m)->bo->size == 2 * alloc_size);

   /* Reserve the full backing-BO span plus a tail page in one PROT_NONE
    * window and put the live neighbour exactly at the allocation
    * boundary: any whole-BO map or over-long unmap then lands inside the
    * reservation and clobbers the sentinel, and a MAP_FIXED map outside
    * it cannot replace an unrelated mapping. */
   uint64_t rsv = mem_obj(m)->bo->size + 4096;
   void *base = mmap(NULL, rsv, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS,
                     -1, 0);
   assert(base != MAP_FAILED);
   char *live = mmap((char *)base + alloc_size, 4096, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
   assert(live != MAP_FAILED);
   *live = 0x5a;

   void *p = NULL;
   VkMemoryMapPlacedInfoEXT placed = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
      .pPlacedAddress = base,
   };
   VkMemoryMapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .pNext = &placed,
      .memory = m, .offset = 0, .size = VK_WHOLE_SIZE,
      .flags = VK_MEMORY_MAP_PLACED_BIT_EXT,
   };
   VkResult r = hk_MapMemory2KHR(hk_device_to_handle(dev), &info, &p);
   assert(r == VK_SUCCESS && p == base);
   /* The map must cover the allocation, not the oversized BO. */
   assert(mem_obj(m)->bo->_map_size == alloc_size ||
          mem_obj(m)->map_size == alloc_size);

   memset(p, 0x43, MIB);
   unmap_mem(dev, m, VK_MEMORY_UNMAP_RESERVE_BIT_EXT);
   assert(*live == 0x5a && "reserve-unmap clobbered a neighbour mapping");

   munmap(base, rsv);
   hk_FreeMemory(hk_device_to_handle(dev), m, NULL);
}

/* 3. One live mapping per VkDeviceMemory is spec, not a workaround target:
 *    VUID-vkMapMemory-memory-00678 requires the object not be host mapped. */
static void
double_map_refused(struct hk_device *dev)
{
   VkDeviceMemory m = alloc_mem(dev, 1 * MIB);
   void *p;
   map_mem(dev, m, 0, VK_WHOLE_SIZE, &p);
   void *p2 = (void *)0xdead;
   VkMemoryMapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .memory = m, .offset = 0, .size = MIB,
   };
   VkResult r = hk_MapMemory2KHR(hk_device_to_handle(dev), &info, &p2);
   assert(r == VK_ERROR_MEMORY_MAP_FAILED);
   unmap_mem(dev, m, 0);
   hk_FreeMemory(hk_device_to_handle(dev), m, NULL);
}

/* 4. A failed backend map returns MAP_FAILED, never success + NULL. */
static void
map_failure_returns_error(struct hk_device *dev)
{
   VkDeviceMemory m = alloc_mem(dev, 8 * MIB);
   void *p = (void *)0xdead;
   VkMemoryMapInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
      .memory = m, .offset = 0, .size = VK_WHOLE_SIZE,
   };
   bo_mmap_fails = true;
   VkResult r = hk_MapMemory2KHR(hk_device_to_handle(dev), &info, &p);
   bo_mmap_fails = false;
   assert(r == VK_ERROR_MEMORY_MAP_FAILED && p == NULL);
   hk_FreeMemory(hk_device_to_handle(dev), m, NULL);
}

/* 5. vkFreeMemory on a still-mapped object must not crash. The memory
 *    object is destroyed and its BO returns to the cache; an ordinary
 *    cached BO can keep its mapping until eviction, so the backing's
 *    release is proven by the evict-all + live_bos check in main. */
static void
free_while_mapped(struct hk_device *dev)
{
   VkDeviceMemory m = alloc_mem(dev, 1 * MIB);
   void *p;
   map_mem(dev, m, 0, VK_WHOLE_SIZE, &p);
   hk_FreeMemory(hk_device_to_handle(dev), m, NULL);
   /* Reaching here unharmed is the test. */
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
   pdev->mem_types[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdev->mem_heaps[0].size = 8 * 1024 * MIB;
   pdev->mem_heaps[0].allocation_limit = pdev->mem_heaps[0].size;
   pdev->mem_heaps[0].capacity = pdev->mem_heaps[0].size;
   pdev->mem_type_count = 1;
   pdev->mem_heap_count = 1;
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
   util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x1000000000),
                      UINT64_C(1) << 40);
   for (unsigned i = 0; i < MAX_BOS; ++i)
      backing_fd[i] = -1;
   dev->dev.ops.bo_alloc = mock_bo_alloc;
   dev->dev.ops.bo_free = mock_bo_free;
   dev->dev.ops.bo_mmap = mock_bo_mmap;
   dev->dev.ops.bo_munmap = mock_bo_munmap;
   dev->dev.ops.bo_mmap_independent = true;

   large_map_unmap_cycle(dev);
   placed_map_bounded_by_allocation(dev);
   double_map_refused(dev);
   map_failure_returns_error(dev);
   free_while_mapped(dev);
   /* Unreferenced BOs may linger in the BO cache; evict before the leak
    * check. */
   agx_bo_cache_evict_all(&dev->dev);
   for (unsigned i = 0; i < MAX_BOS; ++i)
      assert(!live_bos[i] && "BO leak");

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
   printf("test-hk-large-map: all cases passed\n");
   return 0;
}
