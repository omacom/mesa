/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG

#include "aurora/lib/agx_device_aurora.h"
#include "util/os_time.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_memory_budget.h"
#include "hk_physical_device.h"

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MIB(x) ((uint64_t)(x) * 1024ull * 1024ull)
#define GIB(x) ((uint64_t)(x) * 1024ull * 1024ull * 1024ull)

extern const agx_device_ops_t agx_device_drm_ops;

__typeof__(drmIoctl) __wrap_drmIoctl;
__typeof__(os_time_get_nano) __wrap_os_time_get_nano;
__typeof__(os_get_available_system_memory) __wrap_os_get_available_system_memory;
__typeof__(os_get_total_physical_memory) __wrap_os_get_total_physical_memory;
__typeof__(hk_get_cgroup_memory_available) __wrap_hk_get_cgroup_memory_available;
__typeof__(hk_get_free_swap_memory) __wrap_hk_get_free_swap_memory;

bool
__wrap_hk_get_cgroup_memory_available(const char *proc_cgroup,
                                      const char *proc_mountinfo,
                                      uint64_t *available)
{
   return false;
}

static uint64_t fake_total_ram_B = MIB(63742);
static uint64_t fake_avail_ram_B = MIB(48000);
static uint64_t fake_swap_free_B;
static bool fake_meminfo_ok = true;

static size_t fake_kernel_params_bytes = sizeof(struct drm_asahi_params_global);
static struct drm_asahi_params_global fake_kernel_params;

bool
__wrap_os_get_total_physical_memory(uint64_t *size)
{
   if (!fake_meminfo_ok)
      return false;
   *size = fake_total_ram_B;
   return true;
}

static int64_t sample_time;
static unsigned mem_reads;

int64_t
__wrap_os_time_get_nano(void)
{
   return sample_time;
}

bool
__wrap_os_get_available_system_memory(uint64_t *size)
{
   mem_reads++;
   if (!fake_meminfo_ok)
      return false;
   *size = fake_avail_ram_B;
   return true;
}

bool
__wrap_hk_get_free_swap_memory(uint64_t *swap_free)
{
   *swap_free = fake_swap_free_B;
   return true;
}

int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   (void)fd;
   assert(request == DRM_IOCTL_ASAHI_GET_PARAMS);

   /* Mirror Linux File::get_params on _IOW DRM_IOCTL_ASAHI_GET_PARAMS: write
    * min(kernel struct size, user size) to pointer and leave gp->size
    * untouched.
    */
   struct drm_asahi_get_params *gp = arg;
   assert(gp->param_group == 0);
   size_t copy_bytes = MIN2((size_t)gp->size, fake_kernel_params_bytes);
   memcpy((void *)(uintptr_t)gp->pointer, &fake_kernel_params, copy_bytes);
   return 0;
}

/* Match drivers/gpu/drm/asahi/memacct.rs::pct_of(). */
static uint64_t
kernel_pct_of(uint64_t total, uint32_t pct)
{
   if (pct == 0 || pct >= 100)
      return 0;
   return (total / 100) * pct + ((total % 100) * pct) / 100;
}

static void
test_get_params_tail_detection(void)
{
   struct agx_device dev = {
      .fd = 42,
      .ops = agx_device_drm_ops,
   };
   const size_t full_size =
      offsetof(struct drm_asahi_params_global, client_memory_limit) +
      sizeof(dev.params.client_memory_limit);
   const size_t legacy_size =
      offsetof(struct drm_asahi_params_global, memory_limit);

   /* Legacy 600-byte kernel leaves the tail untouched and does not rewrite
    * get_param.size; agx_get_params must zero the tail and report 600 bytes.
    */
   memset(&fake_kernel_params, 0, sizeof(fake_kernel_params));
   fake_kernel_params.gpu_generation = 16;
   fake_kernel_params_bytes = legacy_size;
   ssize_t got = dev.ops.get_params(&dev, &dev.params, sizeof(dev.params));
   assert((size_t)got == legacy_size);
   assert(dev.params.memory_limit == 0);
   assert(dev.params.client_memory_limit == 0);
   assert(!(!dev.is_virtio && (size_t)got >= full_size));

   /* Current 616-byte Aurora kernel with driver limits disabled writes (0, 0)
    * over the capacity tail; agx_get_params must report all 616 bytes.
    */
   fake_kernel_params_bytes = full_size;
   fake_kernel_params.memory_limit = 0;
   fake_kernel_params.client_memory_limit = 0;
   got = dev.ops.get_params(&dev, &dev.params, sizeof(dev.params));
   /* The kernel does not write back the size: the request's comes back. */
   assert((size_t)got == sizeof(dev.params));
   assert(dev.params.memory_limit == 0);
   assert(dev.params.client_memory_limit == 0);
   assert(!dev.is_virtio && (size_t)got >= full_size);
   /* Fields past the kernel's reply stay zero. */
   assert(dev.params.max_mesh_workgroups == 0);

   /* Current 616-byte Aurora kernel with active device and client limits. */
   fake_kernel_params.memory_limit = kernel_pct_of(MIB(63742), 67);
   fake_kernel_params.client_memory_limit = kernel_pct_of(MIB(63742), 50);
   got = dev.ops.get_params(&dev, &dev.params, sizeof(dev.params));
   assert((size_t)got == sizeof(dev.params));
   assert(dev.params.memory_limit == fake_kernel_params.memory_limit);
   assert(dev.params.client_memory_limit ==
          fake_kernel_params.client_memory_limit);
}

static void
test_resolve_uma_sysmem_heap(void)
{
   /* Zero RAM fails cleanly. */
   assert(hk_resolve_uma_sysmem_heap(0, 0.0f, true, GIB(4), GIB(4)) == 0);

   /* Legacy kernel / virtio (has_memory_limits = false) reports all of RAM
    * across UMA tiers even if struct fields are non-zero.
    */
   const uint64_t tiers[] = {
      MIB(7400), GIB(8), MIB(15800), MIB(31800), MIB(63742), GIB(128),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tiers); i++) {
      uint64_t ram = tiers[i];
      uint64_t heap = hk_resolve_uma_sysmem_heap(ram, 0.0f, false, 0, 0);
      assert(heap == ROUND_DOWN_TO(ram, MIB(1)));
   }
   assert(hk_resolve_uma_sysmem_heap(GIB(64), 0.0f, false, GIB(48), GIB(48)) ==
          GIB(64));

   /* Fixed pin limits (mem_limit_pct = 67, client_mem_limit_pct = 50)
    * sizes the heap to the 50% per-client admission limit.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(tiers); i++) {
      uint64_t ram = tiers[i];
      uint64_t dev_lim = kernel_pct_of(ram, 67);
      uint64_t cli_lim = kernel_pct_of(ram, 50);
      uint64_t heap =
         hk_resolve_uma_sysmem_heap(ram, 0.0f, true, dev_lim, cli_lim);
      assert(heap == ROUND_DOWN_TO(cli_lim, MIB(1)));
      assert(heap <= cli_lim && heap <= dev_lim);
   }

   /* Raised compute limits on 16 GB, 32 GB, and 64 GB UMA Macs
    * (mem_limit_pct = 85, client_mem_limit_pct = 82 -> 82%).
    */
   const uint64_t compute_tiers[] = {MIB(15800), MIB(31800), MIB(63742)};
   for (unsigned i = 0; i < ARRAY_SIZE(compute_tiers); i++) {
      uint64_t ram = compute_tiers[i];
      uint64_t dev_lim = kernel_pct_of(ram, 85);
      uint64_t cli_lim = kernel_pct_of(ram, 82);
      uint64_t heap =
         hk_resolve_uma_sysmem_heap(ram, 0.0f, true, dev_lim, cli_lim);
      assert(heap == ROUND_DOWN_TO(cli_lim, MIB(1)));
      assert(heap <= cli_lim && heap <= dev_lim);
   }

   /* Single-sided limits: client_memory_limit = 0 with memory_limit = 80%,
    * memory_limit = 0 with client_memory_limit = 82%, and client > device
    * clamped to device (90% vs 67% -> 67%).
    */
   {
      const uint64_t ram = MIB(63742);
      uint64_t lim80 = kernel_pct_of(ram, 80);
      uint64_t heap =
         hk_resolve_uma_sysmem_heap(ram, 0.0f, true, lim80, 0);
      assert(heap == ROUND_DOWN_TO(lim80, MIB(1)));

      uint64_t lim82 = kernel_pct_of(ram, 82);
      heap = hk_resolve_uma_sysmem_heap(ram, 0.0f, true, 0, lim82);
      assert(heap == ROUND_DOWN_TO(lim82, MIB(1)));

      uint64_t lim67 = kernel_pct_of(ram, 67);
      uint64_t lim90 = kernel_pct_of(ram, 90);
      heap = hk_resolve_uma_sysmem_heap(ram, 0.0f, true, lim67, lim90);
      assert(heap == ROUND_DOWN_TO(lim67, MIB(1)));
   }

   /* Disabled driver limits on a 616-byte Aurora kernel (has_memory_limits =
    * true, limits = 0, 0) report all of RAM; heapBudget is the live signal.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(tiers); i++) {
      uint64_t ram = tiers[i];
      uint64_t heap = hk_resolve_uma_sysmem_heap(ram, 0.0f, true, 0, 0);
      assert(heap == ROUND_DOWN_TO(ram, MIB(1)));
   }

   /* Explicit driconf heap_memory_percent overrides:
    * - Lower than kernel limit (0.25 with 50% kernel limit) -> 25%.
    * - Higher than kernel limit (0.80 / 0.90 with 67% / 50% kernel limits) ->
    *   clamped to 50% so VkMemoryHeap::size never exceeds kernel admission.
    * - Overrides with disabled driver limits (0, 0) set the heap to that
    *   share of RAM (80%, 90%, 100%).
    */
   {
      const uint64_t ram = GIB(64);
      const uint64_t dev_lim = kernel_pct_of(ram, 67);
      const uint64_t cli_lim = kernel_pct_of(ram, 50);

      uint64_t heap_low =
         hk_resolve_uma_sysmem_heap(ram, 0.25f, true, dev_lim, cli_lim);
      assert(heap_low == GIB(16));

      uint64_t heap_clamped_80 =
         hk_resolve_uma_sysmem_heap(ram, 0.80f, true, dev_lim, cli_lim);
      assert(heap_clamped_80 == GIB(32));

      uint64_t heap_clamped_90 =
         hk_resolve_uma_sysmem_heap(ram, 0.90f, true, dev_lim, cli_lim);
      assert(heap_clamped_90 == GIB(32));

      uint64_t heap_unlim_80 =
         hk_resolve_uma_sysmem_heap(ram, 0.80f, true, 0, 0);
      assert(heap_unlim_80 ==
             ROUND_DOWN_TO((uint64_t)((double)ram * 0.80f), MIB(1)));

      uint64_t heap_unlim_90 =
         hk_resolve_uma_sysmem_heap(ram, 0.90f, true, 0, 0);
      assert(heap_unlim_90 ==
             ROUND_DOWN_TO((uint64_t)((double)ram * 0.90f), MIB(1)));

      uint64_t heap_unlim_100 =
         hk_resolve_uma_sysmem_heap(ram, 1.0f, true, 0, 0);
      assert(heap_unlim_100 == ROUND_DOWN_TO(ram, MIB(1)));
   }
}

static void
init_mock_pdev(struct hk_physical_device *pdev, struct hk_instance *instance,
               struct hk_heap_usage *usage)
{
   memset(pdev, 0, sizeof(*pdev));
   memset(usage, 0, sizeof(*usage));
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance->vk;
   pdev->heap_usage = usage;
   pdev->mem_heap_count = 1;
   pdev->mem_heaps[0] = (struct hk_memory_heap){
      .used = &usage->used[0],
      .internal = &usage->internal[0],
      .cached = &usage->cached[0],
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };
}

static void
test_memory_budget_multi_pdev(void)
{
   struct hk_instance instance = {0};
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   vk_instance_to_handle(&instance.vk);
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   instance.drirc.misc.heap_memory_percent = OS_GPU_HEAP_SIZE_HEURISTIC;

   fake_total_ram_B = GIB(64);
   fake_avail_ram_B = GIB(48);
   fake_meminfo_ok = true;

   /* Two physical devices under one VkInstance: pdev_a has 82% kernel limits,
    * pdev_b is a legacy/virtio device without memory limits (all of RAM).
    * Resolving pdev_a must not mutate instance.drirc.misc.heap_memory_percent
    * or corrupt pdev_b, and VK_EXT_memory_budget must report non-zero scaled
    * budgets <= heap.size on both devices.
    */
   struct hk_physical_device pdev_a, pdev_b;
   struct hk_heap_usage usage_a, usage_b;
   init_mock_pdev(&pdev_a, &instance, &usage_a);
   init_mock_pdev(&pdev_b, &instance, &usage_b);

   simple_mtx_init(&pdev_a.budget_sample.lock, mtx_plain);
   simple_mtx_init(&pdev_b.budget_sample.lock, mtx_plain);
   sample_time = 1;
   pdev_a.dev.has_memory_limits = true;
   pdev_a.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 85);
   pdev_a.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 82);

   pdev_b.dev.has_memory_limits = false;

   hk_init_sysmem_heap(&pdev_a, &pdev_a.mem_heaps[0], false, 0);
   assert(instance.drirc.misc.heap_memory_percent ==
          OS_GPU_HEAP_SIZE_HEURISTIC);
   hk_init_sysmem_heap(&pdev_b, &pdev_b.mem_heaps[0], false, 0);
   assert(instance.drirc.misc.heap_memory_percent ==
          OS_GPU_HEAP_SIZE_HEURISTIC);

   assert(pdev_a.mem_heaps[0].size ==
          ROUND_DOWN_TO(pdev_a.dev.params.client_memory_limit, MIB(1)));
   assert(pdev_b.mem_heaps[0].size == GIB(64));
   assert(pdev_a.mem_heaps[0].allocation_limit == pdev_a.mem_heaps[0].size);
   assert(pdev_b.mem_heaps[0].allocation_limit == GIB(32));
   pdev_b.dev.has_memory_limits = true;
   pdev_b.dev.params.memory_limit = pdev_b.dev.params.client_memory_limit = 0;
   hk_init_sysmem_heap(&pdev_b, &pdev_b.mem_heaps[0], false, 0);
   assert(pdev_b.mem_heaps[0].size == GIB(64));
   assert(pdev_b.mem_heaps[0].allocation_limit == GIB(32));

   usage_a.used[0] = GIB(2);
   usage_b.used[0] = GIB(1);
   /* The budget leaves out the free memory vkAllocateMemory keeps,
    * max(1 GiB, 2% of RAM). */
   const uint64_t free_B = fake_avail_ram_B - fake_total_ram_B / 50;

   for (unsigned iter = 0; iter < 2; iter++) {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_a = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
      };
      VkPhysicalDeviceMemoryProperties2 props_a = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
         .pNext = &budget_a,
      };
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_a), &props_a);

      assert(budget_a.heapUsage[0] == GIB(2));
      assert(budget_a.heapBudget[0] > 0);
      assert(budget_a.heapBudget[0] <= props_a.memoryProperties.memoryHeaps[0].size);
      uint64_t expected_a = vk_physical_device_heap_budget(
         free_B, 0.9f, pdev_a.mem_heaps[0].size, usage_a.used[0]);
      assert(budget_a.heapBudget[0] == expected_a);

      VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_b = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
      };
      VkPhysicalDeviceMemoryProperties2 props_b = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
         .pNext = &budget_b,
      };
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_b), &props_b);

      assert(budget_b.heapUsage[0] == GIB(1));
      assert(budget_b.heapBudget[0] > 0);
      assert(budget_b.heapBudget[0] <= props_b.memoryProperties.memoryHeaps[0].size);
      uint64_t expected_b = vk_physical_device_heap_budget(
         free_B, 0.9f * 1.0f, pdev_b.mem_heaps[0].size,
         usage_b.used[0]);
      assert(budget_b.heapBudget[0] == MIN2(expected_b, GIB(32)));
   }

   /* BRL_SYSMEM caps reporting without replacing the legacy app limit. */
   hk_init_sysmem_heap(&pdev_b, &pdev_b.mem_heaps[0], false, GIB(8));
   assert(pdev_b.mem_heaps[0].allocation_limit == GIB(32));
   assert(pdev_b.mem_heaps[0].size == GIB(8));
   usage_b.used[0] = GIB(8);
   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_sysmem = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props_sysmem = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget_sysmem,
   };
   hk_GetPhysicalDeviceMemoryProperties2(
      hk_physical_device_to_handle(&pdev_b), &props_sysmem);
   assert(budget_sysmem.heapBudget[0] == GIB(8));

   /* Give the two devices independent samples even at the same time. */
   unsigned reads = mem_reads;
   sample_time += 499999;
   usage_b.used[0] = MIB(2);
   hk_GetPhysicalDeviceMemoryProperties2(
      hk_physical_device_to_handle(&pdev_b), &props_sysmem);
   assert(mem_reads == reads);
   assert(budget_sysmem.heapUsage[0] == MIB(2));
   sample_time++;
   fake_avail_ram_B = GIB(2);
   hk_GetPhysicalDeviceMemoryProperties2(
      hk_physical_device_to_handle(&pdev_b), &props_sysmem);
   reads++;
   assert(mem_reads == reads);
   /* Low headroom forces a fresh query even within the sample period. */
   fake_meminfo_ok = false;
   usage_b.used[0] = MIB(2);
   hk_GetPhysicalDeviceMemoryProperties2(
      hk_physical_device_to_handle(&pdev_b), &props_sysmem);
   assert(budget_sysmem.heapBudget[0] == MIB(2));
   assert(mem_reads == reads + 1);

   fake_meminfo_ok = true;
   fake_avail_ram_B = 1;
   usage_b.used[0] = 0;
   hk_GetPhysicalDeviceMemoryProperties2(
      hk_physical_device_to_handle(&pdev_b), &props_sysmem);
   assert(budget_sysmem.heapBudget[0] == 1);
   for (unsigned i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
      assert(budget_sysmem.heapBudget[i] == 0);

   /* Driver-internal live BOs count in heapUsage alongside VkDeviceMemory
    * allocations, while idle BO-cache entries only reduce heapBudget. */
   fake_meminfo_ok = true;
   fake_total_ram_B = GIB(64);
   fake_avail_ram_B = GIB(48);
   usage_a.used[0] = GIB(2);
   p_atomic_set(&usage_a.internal[0].value, MIB(512));
   p_atomic_set(&usage_a.cached[0].value, MIB(256));
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_int = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
      };
      VkPhysicalDeviceMemoryProperties2 props_int = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
         .pNext = &budget_int,
      };
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_a), &props_int);
      assert(budget_int.heapUsage[0] == GIB(2) + MIB(512));
      assert(budget_int.heapBudget[0] >= budget_int.heapUsage[0]);

      /* Imported / re-imported app memory adds to used without disturbing
       * internal bytes. */
      usage_a.used[0] = GIB(3);
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_a), &props_int);
      assert(budget_int.heapUsage[0] == GIB(3) + MIB(512));

      /* Freeing the internal BOs drops heapUsage back to app allocations. */
      p_atomic_set(&usage_a.internal[0].value, 0);
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_a), &props_int);
      assert(budget_int.heapUsage[0] == GIB(3));

      /* The legacy limit applies to the app alone. Internal allocations
       * must leave the same headroom when the app limit binds.
       */
      pdev_a.mem_heaps[0].allocation_limit = GIB(4);
      for (unsigned i = 0; i < 2; i++) {
         uint64_t internal = i * MIB(512);
         p_atomic_set(&usage_a.internal[0].value, internal);
         for (unsigned app = 3; app <= 4; app++) {
            usage_a.used[0] = GIB(app);
            hk_GetPhysicalDeviceMemoryProperties2(
               hk_physical_device_to_handle(&pdev_a), &props_int);
            assert(budget_int.heapUsage[0] == GIB(app) + internal);
            assert(budget_int.heapBudget[0] == GIB(4) + internal);
            assert(budget_int.heapBudget[0] - budget_int.heapUsage[0] ==
                   GIB(4 - app));
         }
      }

      /* The advertised heap size remains an absolute budget ceiling. */
      pdev_a.mem_heaps[0].size = GIB(4);
      hk_GetPhysicalDeviceMemoryProperties2(
         hk_physical_device_to_handle(&pdev_a), &props_int);
      assert(budget_int.heapBudget[0] == GIB(4));
   }

   simple_mtx_destroy(&pdev_a.budget_sample.lock);
   simple_mtx_destroy(&pdev_b.budget_sample.lock);
   vk_object_base_finish(&pdev_b.vk.base);
   vk_object_base_finish(&pdev_a.vk.base);
   vk_object_base_finish(&instance.vk.base);
}

static VkPhysicalDeviceMemoryBudgetPropertiesEXT
query_budget(struct hk_physical_device *pdev)
{
   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget,
   };
   /* Advance past the 500 us budget sample cache so every query reads fresh
    * fake_avail_ram_B.
    */
   sample_time += 1000 * 1000;
   hk_GetPhysicalDeviceMemoryProperties2(hk_physical_device_to_handle(pdev),
                                         &props);
   return budget;
}

static void
test_swapless_uma(void)
{
   struct hk_instance instance = {0};
   struct hk_physical_device pdev;
   struct hk_heap_usage usage;
   struct agx_aurora_v2_state aurora = {0};
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   vk_instance_to_handle(&instance.vk);
   init_mock_pdev(&pdev, &instance, &usage);
   simple_mtx_init(&pdev.budget_sample.lock, mtx_plain);
   struct hk_memory_heap *heap = &pdev.mem_heaps[0];

   /* drm/aurora GET_INFO on a 24 GB Mac with a reclaimable private heap
    * reserves 1/8 of RAM for the OS and another 1/32 for other clients.
    */
   fake_total_ram_B = MIB(23644);
   fake_avail_ram_B = MIB(20172);
   fake_meminfo_ok = true;
   pdev.dev.aurora_v2 = &aurora;
   pdev.dev.has_memory_limits = true;
   pdev.dev.params.memory_limit = fake_total_ram_B - fake_total_ram_B / 8;
   pdev.dev.params.client_memory_limit =
      pdev.dev.params.memory_limit - fake_total_ram_B / 32;
   hk_init_sysmem_heap(&pdev, heap, false, 0);
   assert(heap->size == MIB(19949));
   hk_init_sysmem_heap(&pdev, heap, true, 0);
   assert(heap->size == MIB(11822));
   assert(heap->capacity == MIB(19949));
   assert(heap->allocation_limit == MIB(19949));
   assert(hk_heap_app_limit(heap, GIB(1)) == MIB(19949) - GIB(1));
   assert(query_budget(&pdev).heapBudget[0] == heap->size);

   /* A reserve deficit consumes cached BOs before live allocations. */
   usage.used[0] = GIB(9);
   p_atomic_set(&usage.internal[0].value, MIB(512));
   p_atomic_set(&usage.cached[0].value, MIB(128));
   fake_avail_ram_B = MIB(512);
   VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
   assert(b.heapUsage[0] == GIB(9) + MIB(512));
   assert(b.heapBudget[0] == b.heapUsage[0] - MIB(384));
   fake_meminfo_ok = false;
   assert(query_budget(&pdev).heapBudget[0] == b.heapUsage[0]);
   fake_meminfo_ok = true;
   fake_avail_ram_B = GIB(1);
   p_atomic_set(&usage.cached[0].value, 0);
   usage.used[0] += 65536;
   b = query_budget(&pdev);
   assert(b.heapBudget[0] == b.heapUsage[0]);
   p_atomic_set(&usage.cached[0].value, MIB(128));
   fake_avail_ram_B = MIB(20172);
   usage.used[0] = GIB(12);
   b = query_budget(&pdev);
   assert(b.heapUsage[0] == GIB(12) + MIB(512));
   assert(b.heapBudget[0] == heap->size);

   /* Explicit settings may raise the advertised share up to admission. */
   hk_init_sysmem_heap(&pdev, heap, true, GIB(8));
   assert(heap->size == GIB(8) && heap->allocation_limit == MIB(19949));
   assert(query_budget(&pdev).heapBudget[0] == GIB(8));
   usage.used[0] = GIB(3);
   fake_avail_ram_B = 0;
   assert(query_budget(&pdev).heapBudget[0] == GIB(2) + MIB(640));
   hk_init_sysmem_heap(&pdev, heap, true, GIB(32));
   assert(heap->size == MIB(19949));
   instance.drirc.misc.heap_memory_percent = 0.75f;
   hk_init_sysmem_heap(&pdev, heap, true, 0);
   assert(heap->size == MIB(17733) && heap->allocation_limit == heap->size);

   /* Preserve configured drm/asahi limits and ignore guest swap state. */
   instance.drirc.misc.heap_memory_percent = OS_GPU_HEAP_SIZE_HEURISTIC;
   pdev.dev.aurora_v2 = NULL;
   pdev.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 85);
   pdev.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 82);
   hk_init_sysmem_heap(&pdev, heap, true, 0);
   assert(heap->size ==
          ROUND_DOWN_TO(pdev.dev.params.client_memory_limit, MIB(1)));
   pdev.dev.has_memory_limits = false;
   hk_init_sysmem_heap(&pdev, heap, true, 0);
   assert(heap->size == MIB(11822) && heap->capacity == fake_total_ram_B);
   assert(hk_heap_app_limit(heap, GIB(1)) == MIB(11822));
   pdev.dev.is_virtio = true;
   hk_init_sysmem_heap(&pdev, heap, true, 0);
   assert(heap->size == fake_total_ram_B);

   simple_mtx_destroy(&pdev.budget_sample.lock);
   vk_object_base_finish(&pdev.vk.base);
   vk_object_base_finish(&instance.vk.base);
}

static void
test_memory_budget_no_double_scaling(void)
{
   struct hk_instance instance = {0};
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   vk_instance_to_handle(&instance.vk);
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   instance.drirc.misc.heap_memory_percent = OS_GPU_HEAP_SIZE_HEURISTIC;

   struct hk_physical_device pdev;
   struct hk_heap_usage usage;
   init_mock_pdev(&pdev, &instance, &usage);
   simple_mtx_init(&pdev.budget_sample.lock, mtx_plain);
   sample_time = 1;
   fake_meminfo_ok = true;

   /* 1. 24 GB Mac (~23.09 GiB usable RAM) with fixed 67%/50% kernel
    * limits (heap.size = 11822 MiB ~= 11.54 GiB, reserve = 1 GiB) and ~19.7 GiB
    * free at idle. The budget must not double-scale free RAM by the 50% heap
    * fraction (which depressed startup budget to ~8.41 GiB and caused budget
    * to rise paradoxically as the application allocated).
    */
   fake_total_ram_B = MIB(23644);
   pdev.dev.has_memory_limits = true;
   pdev.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 67);
   pdev.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 50);
   hk_init_sysmem_heap(&pdev, &pdev.mem_heaps[0], false, 0);
   assert(pdev.mem_heaps[0].size == MIB(11822));
   assert(pdev.mem_heaps[0].allocation_limit == MIB(11822));

   const uint64_t idle_avail_B = MIB(20172); /* ~19.70 GiB */
   const uint64_t reserve_24g_B = GIB(1);
   uint64_t prev_headroom = UINT64_MAX;
   for (unsigned step = 0; step <= 5; step++) {
      const uint64_t used_B = GIB(2 * step);
      usage.used[0] = used_B;
      fake_avail_ram_B = idle_avail_B - used_B;
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      assert(b.heapUsage[0] == used_B);
      assert(b.heapBudget[0] == pdev.mem_heaps[0].size);
      const uint64_t headroom = b.heapBudget[0] - b.heapUsage[0];
      assert(headroom < prev_headroom);
      prev_headroom = headroom;
   }

   /* Under tighter RAM (8 GiB free) where 90% of free RAM above the 1 GiB
    * reserve is below heap.size: budget matches 0.9 * (avail - reserve) + used,
    * stays bounded by (avail_0 - reserve), and remaining headroom strictly
    * decreases as usage grows.
    */
   const uint64_t tight_avail_B = GIB(8);
   prev_headroom = UINT64_MAX;
   for (unsigned step = 0; step <= 3; step++) {
      const uint64_t used_B = GIB(2 * step);
      usage.used[0] = used_B;
      fake_avail_ram_B = tight_avail_B - used_B;
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      uint64_t expected = vk_physical_device_heap_budget(
         fake_avail_ram_B - reserve_24g_B, 0.9f, pdev.mem_heaps[0].size, used_B);
      assert(b.heapBudget[0] == expected);
      assert(b.heapBudget[0] <= tight_avail_B - reserve_24g_B);
      const uint64_t headroom = b.heapBudget[0] - b.heapUsage[0];
      assert(headroom < prev_headroom);
      prev_headroom = headroom;
   }

   /* 2. Low-available-RAM safety on 16 GiB and 8 GiB Macs: budget must stay
    * within 90% of (available - reserve), preserving the reserve margin.
    */
   fake_total_ram_B = GIB(16);
   pdev.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 67);
   pdev.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 50);
   hk_init_sysmem_heap(&pdev, &pdev.mem_heaps[0], false, 0);
   assert(pdev.mem_heaps[0].size == GIB(8));
   usage.used[0] = 0;

   fake_avail_ram_B = GIB(2);
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      uint64_t expected =
         vk_physical_device_heap_budget(GIB(1), 0.9f, GIB(8), 0);
      assert(b.heapBudget[0] == expected);
      assert(fake_avail_ram_B - b.heapBudget[0] > GIB(1));
   }

   fake_avail_ram_B = GIB(1);
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      assert(b.heapBudget[0] == 1);
   }

   fake_total_ram_B = GIB(8);
   pdev.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 67);
   pdev.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 50);
   hk_init_sysmem_heap(&pdev, &pdev.mem_heaps[0], false, 0);
   assert(pdev.mem_heaps[0].size == GIB(4));
   fake_avail_ram_B = GIB(4);
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      uint64_t expected =
         vk_physical_device_heap_budget(GIB(3), 0.9f, GIB(4), 0);
      assert(b.heapBudget[0] == expected);
      assert(b.heapBudget[0] < GIB(4));
      assert(fake_avail_ram_B - b.heapBudget[0] > GIB(1));
   }

   /* 3. Explicit driconf heap_memory_percent = 0.25 override: heap->size
    * strictly caps heapBudget at 25% of RAM when plenty of RAM is free, while
    * low available RAM still bounds the budget below that cap.
    */
   instance.drirc.misc.heap_memory_percent = 0.25f;
   fake_total_ram_B = GIB(24);
   pdev.dev.params.memory_limit = kernel_pct_of(fake_total_ram_B, 67);
   pdev.dev.params.client_memory_limit = kernel_pct_of(fake_total_ram_B, 50);
   hk_init_sysmem_heap(&pdev, &pdev.mem_heaps[0], false, 0);
   assert(pdev.mem_heaps[0].size == GIB(6));

   fake_avail_ram_B = GIB(20);
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      assert(b.heapBudget[0] == GIB(6));
   }

   fake_avail_ram_B = GIB(3);
   {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
      uint64_t expected =
         vk_physical_device_heap_budget(GIB(2), 0.9f, GIB(6), 0);
      assert(b.heapBudget[0] == expected);
      assert(b.heapBudget[0] < GIB(6));
   }

   simple_mtx_destroy(&pdev.budget_sample.lock);
   vk_object_base_finish(&pdev.vk.base);
   vk_object_base_finish(&instance.vk.base);
}


static void
test_swap_uma_budget(void)
{
   struct hk_instance instance = {0};
   struct hk_physical_device pdev;
   struct hk_heap_usage usage;
   struct agx_aurora_v2_state aurora = {0};
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   vk_instance_to_handle(&instance.vk);
   init_mock_pdev(&pdev, &instance, &usage);
   simple_mtx_init(&pdev.budget_sample.lock, mtx_plain);
   struct hk_memory_heap *heap = &pdev.mem_heaps[0];

   /* Swap-enabled 16 GiB drm/aurora host advertises full capacity (~13.5 GiB). */
   fake_total_ram_B = GIB(16);
   fake_meminfo_ok = true;
   pdev.dev.aurora_v2 = &aurora;
   pdev.dev.has_memory_limits = true;
   pdev.dev.params.memory_limit = fake_total_ram_B - fake_total_ram_B / 8;
   pdev.dev.params.client_memory_limit =
      pdev.dev.params.memory_limit - fake_total_ram_B / 32;
   hk_init_sysmem_heap(&pdev, heap, false, 0);
   assert(heap->size == heap->capacity);

   /* With 8 GiB used and MemAvailable = 512 MiB (< 1 GiB reserve), swapless
    * budget drops below usage, while 8 GiB free swap/zram provides conservative
    * headroom (512 MiB + 4 GiB - 1 GiB = 3.5 GiB -> 90%). */
   usage.used[0] = GIB(8);
   fake_avail_ram_B = MIB(512);
   fake_swap_free_B = 0;
   VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(&pdev);
   assert(b.heapUsage[0] == GIB(8));
   assert(b.heapBudget[0] == GIB(8) - MIB(512));

   fake_swap_free_B = GIB(8);
   b = query_budget(&pdev);
   const uint64_t expected_headroom =
      vk_physical_device_heap_budget(GIB(3) + MIB(512), 0.9f, heap->size, 0);
   assert(b.heapBudget[0] == GIB(8) + expected_headroom);

   /* Physical RAM pressure (avail_ram / 2 <= reserve) must NOT reuse a cached
    * budget sample within the 500 us window even when swap credit is large. */
   unsigned reads_before = mem_reads;
   VkPhysicalDeviceMemoryBudgetPropertiesEXT live = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &live,
   };
   sample_time += 1000; /* Well within 500 us TTL. */
   fake_avail_ram_B = MIB(128) - 1;
   hk_GetPhysicalDeviceMemoryProperties2(hk_physical_device_to_handle(&pdev),
                                         &props);
   assert(mem_reads == reads_before + 1);
   /* Below the 128 MiB physical floor, swap credit is withheld immediately. */
   assert(live.heapBudget[0] < live.heapUsage[0]);

   fake_swap_free_B = 0;
   simple_mtx_destroy(&pdev.budget_sample.lock);
   vk_object_base_finish(&pdev.vk.base);
   vk_object_base_finish(&instance.vk.base);
}

int
main(void)
{
   test_get_params_tail_detection();
   test_resolve_uma_sysmem_heap();
   test_memory_budget_multi_pdev();
   test_swapless_uma();
   test_swap_uma_budget();
   test_memory_budget_no_double_scaling();

   puts("uma heap sizing: ok");
   return 0;
}
