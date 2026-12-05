/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * heapBudget under a kernel-reported per-client cap: the budget is the
 * smaller of the per-client remainder and the system-derived budget, so a
 * low MemAvailable advertises less than the cap rather than a budget
 * vkAllocateMemory would then refuse. A hand-set HK_SYSMEM keeps the
 * single-term budget it had. os_get_available_system_memory is wrapped to
 * drive MemAvailable.
 */
#undef NDEBUG
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "util/os_misc.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fake_available;

__typeof__(os_get_available_system_memory) __wrap_os_get_available_system_memory;

bool
__wrap_os_get_available_system_memory(uint64_t *size)
{
   *size = fake_available;
   return true;
}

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
   return budget.heapBudget[0];
}

static uint64_t
round_mib(uint64_t bytes)
{
   return bytes & ~((UINT64_C(1) << 20) - 1);
}

int
main(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   assert(instance && pdev);
   vk_object_base_instance_init(&instance->vk, &instance->vk.base,
                                VK_OBJECT_TYPE_INSTANCE);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance->vk;
   instance->drirc.misc.heap_memory_percent = 0.5f;

   static struct hk_heap_usage heap_usage;
   const uint64_t cap = UINT64_C(16) << 30;
   pdev->heap_usage = &heap_usage;
   pdev->sysmem = cap;
   pdev->sysmem_kernel = true;
   pdev->mem_heaps[0].size = cap;
   pdev->mem_heaps[0].used = &heap_usage.used[0];
   pdev->mem_heaps[0].cached = &heap_usage.cached[0];
   pdev->mem_heap_count = 1;

   /* Plenty of free RAM: the kernel cap alone bounds the budget. */
   fake_available = UINT64_C(1) << 40;
   assert(heap_budget(pdev) == round_mib((uint64_t)(cap * 0.9f)));

   /* Low MemAvailable: the system-derived budget wins under the cap. */
   fake_available = UINT64_C(1) << 30;
   uint64_t system_budget =
      round_mib(MIN2(cap, (uint64_t)(fake_available * 0.9f * 0.5f)));
   assert(heap_budget(pdev) == system_budget);
   assert(system_budget < round_mib((uint64_t)(cap * 0.9f)));

   /* A hand-set HK_SYSMEM keeps the single-term budget it always had. */
   pdev->sysmem_kernel = false;
   assert(heap_budget(pdev) == round_mib((uint64_t)(cap * 0.9f)));

   return 0;
}
