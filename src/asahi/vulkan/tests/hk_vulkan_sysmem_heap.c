/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The sysmem heap a physical device advertises under the kernel's
 * per-client memory cap. ASAHI_SHIM_CLIENT_MEMORY_LIMIT feeds the
 * drm-shim's GET_PARAMS reply; this test enumerates a real physical
 * device through the shim and checks memoryHeaps[0].size, so the heap
 * code is covered through physical-device creation, not a hand-built
 * physical device.
 *
 * usage: hk-vulkan-sysmem-heap expect <bytes>
 *        hk-vulkan-sysmem-heap expect-heuristic
 */
#undef NDEBUG /* keep the checks alive in release builds, like the other tests here */
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

/* hk_drirc defaults heap_memory_percent to 0.5, so the fallback the driver
 * reaches is checked exactly rather than as "not the limit". */
static uint64_t
fallback_heap(void)
{
   const long phys_pages = sysconf(_SC_PHYS_PAGES);
   const long page_size = sysconf(_SC_PAGESIZE);
   assert(phys_pages > 0 && page_size > 0);
   uint64_t memory = (uint64_t)phys_pages * (uint64_t)page_size;
   return ((uint64_t)(memory * 0.5)) & ~((UINT64_C(1) << 20) - 1);
}

int
main(int argc, char **argv)
{
   assert(argc >= 2);
   const bool expect_heuristic = !strcmp(argv[1], "expect-heuristic");
   if (!expect_heuristic)
      assert(argc == 3 && !strcmp(argv[1], "expect"));

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));

   VkPhysicalDevice pdev;
   uint32_t count = 1;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, &pdev));
   assert(count == 1);

   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget,
   };
   vkGetPhysicalDeviceMemoryProperties2(pdev, &props);

   assert(props.memoryProperties.memoryHeapCount >= 1);
   uint64_t heap = props.memoryProperties.memoryHeaps[0].size;
   printf("heap0 %" PRIu64 "\n", heap);
   fflush(stdout);

   if (expect_heuristic) {
      assert(heap == fallback_heap());
   } else {
      uint64_t expected = strtoull(argv[2], NULL, 0);
      assert(heap == expected);
   }

   /* The spec requires a nonzero budget for every advertised heap. */
   assert(budget.heapBudget[0] != 0);

   vkDestroyInstance(instance, NULL);
   return 0;
}
