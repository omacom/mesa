/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The flush in front of compute streams (run under the no-op DRM shim, one
 * run per chip).
 *
 * A submission sees what the host wrote before it, also while earlier work
 * that has read the same cache lines still runs. Compute streams are recorded
 * behind a flush, and a submission starts them there only when work it does
 * not know to be complete could matter to the chip
 * (agx_chip_host_write_flush()). Submit with this queue, another queue or
 * neither in flight, and look at where the kernel is told to start. A stream
 * that opens with that flush by itself never gets a second one.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_queue.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static const char *context = "setup";
static VkDevice device;
static struct hk_device *dev;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

/* The compute commands sent since sent_count was reset. */
static struct {
   uint64_t base;
   uint16_t cdm_barrier;
   /* Waits for compute work of earlier ioctls. */
   bool waits_earlier;
   /* The number of the first command of the same ioctl, which barriers count
    * from. They cover everything in earlier ioctls. */
   unsigned first;
} sent[16];
static unsigned sent_count;

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);

static int
watch_submit(struct agx_device *agx, struct drm_asahi_submit *submit,
             struct agx_submit_virt *virt)
{
   const uint8_t *p = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   const uint8_t *end = p + submit->cmdbuf_size;
   const unsigned first = sent_count;
   while (p < end) {
      struct drm_asahi_cmd_header header;
      memcpy(&header, p, sizeof(header));
      p += sizeof(header);
      if (header.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         struct drm_asahi_cmd_compute cmd;
         memcpy(&cmd, p, sizeof(cmd));
         struct drm_asahi_cmd_compute_with_prior prior = {0};
         memcpy(&prior, p, MIN2(header.size, sizeof(prior)));
         CHECK(sent_count < ARRAY_SIZE(sent));
         CHECK(cmd.cdm_ctrl_stream_end > cmd.cdm_ctrl_stream_base);
         sent[sent_count].base = cmd.cdm_ctrl_stream_base;
         sent[sent_count].first = first;
         sent[sent_count].waits_earlier =
            header.cdm_barrier == 0 || prior.prior_cdm;
         sent[sent_count++].cdm_barrier = header.cdm_barrier;
      }
      p += header.size;
   }
   return real_submit(agx, submit, virt);
}

static struct hk_cs *
stream(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(list_is_singular(&cmd->control_streams));
   return list_first_entry(&cmd->control_streams, struct hk_cs, node);
}

/* What a stream opens with, before its first launch. */
enum opening { OPEN_NONE, OPEN_FLUSH, OPEN_FLUSH_MEMORY };

static VkCommandBuffer
record(VkCommandPool pool, VkBuffer buffer, VkQueryPool stamps, bool wait,
       enum opening opening)
{
   VkCommandBuffer cb;
   VK(PROC(AllocateCommandBuffers)(
      device,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .commandBufferCount = 1,
      },
      &cb));
   VK(PROC(BeginCommandBuffer)(
      cb, &(VkCommandBufferBeginInfo){
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
             .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
          }));
   if (wait) {
      PROC(CmdPipelineBarrier)(
         cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
         1,
         &(VkMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         },
         0, NULL, 0, NULL);
   }
   if (opening != OPEN_NONE) {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      hk_cdm_visibility_flush(dev, hk_cmd_buffer_get_cs(cmd, true),
                              opening == OPEN_FLUSH_MEMORY);
   }
   PROC(CmdFillBuffer)(cb, buffer, 0, VK_WHOLE_SIZE, wait);
   /* Keeps the next command buffer's stream apart. */
   if (!wait)
      PROC(CmdWriteTimestamp)(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 0);
   VK(PROC(EndCommandBuffer)(cb));
   return cb;
}

/* Whether the stream at `addr` opens with the flush by itself. */
static bool
opens_with_flush(uint64_t addr, unsigned n, const VkCommandBuffer *cbs)
{
   for (unsigned i = 0; i < n; ++i) {
      const struct hk_cs *cs = stream(cbs[i]);
      if (cs->addr == addr)
         return *(const uint32_t *)cs->start == dev->cdm_host_write_flush;
   }
   return false;
}

/* Submit with the queues in flight or not as told. Every compute command has
 * to start at its flush, or open with one, or wait for one that does, if
 * `flush`, and none may start at it otherwise. */
static void
check(const char *name, VkQueue queue, VkQueue other, bool own_busy,
      bool other_busy, bool flush, unsigned n, const VkCommandBuffer *cbs)
{
   context = name;
   struct hk_queue *own_q = container_of(vk_queue_from_handle(queue), struct hk_queue, vk);
   struct hk_queue *other_q = container_of(vk_queue_from_handle(other), struct hk_queue, vk);
   VK(PROC(DeviceWaitIdle)(device));
   own_q->drm.signalled_value = own_q->drm.timeline_value - own_busy;
   other_q->drm.signalled_value = other_q->drm.timeline_value - other_busy;

   sent_count = 0;
   VK(PROC(QueueSubmit)(queue, 1,
                        &(VkSubmitInfo){
                           .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                           .commandBufferCount = n,
                           .pCommandBuffers = cbs,
                        },
                        VK_NULL_HANDLE));
   CHECK(sent_count >= 1 && sent_count <= n);

   unsigned first = UINT32_MAX;
   for (unsigned i = 0; i < sent_count; ++i) {
      /* Streams start at 1024 bytes, their flush included. */
      const unsigned at = sent[i].base & 1023;
      const bool flushed = dev->cdm_host_write_flush && at == 0;
      CHECK(at == (dev->cdm_host_write_flush && !flushed
                      ? HK_HOST_WRITE_FLUSH_SIZE : 0));
      const bool waits = first != UINT32_MAX &&
                         sent[i].cdm_barrier != DRM_ASAHI_BARRIER_NONE &&
                         sent[i].first + sent[i].cdm_barrier > first;
      const bool opens = opens_with_flush(sent[i].base, n, cbs);
      CHECK(flushed == (flush && !waits && !opens));
      if (flush && (flushed || opens) && first == UINT32_MAX)
         first = i;
   }
   printf("ok   %s: %u of %u\n", name, first != UINT32_MAX, sent_count);
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   VkInstance instance;
   VK(create_instance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));
#define IPROC(name)                                                            \
   ((PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= 0);
   /* Not every shim profile advertises a second queue. One of another
    * priority gets a kernel queue of its own everywhere. */
   struct hk_physical_device *hk_pdev = hk_physical_device_from_handle(pdev);
   hk_pdev->queue_families[0].queue_count =
      MAX2(hk_pdev->queue_families[0].queue_count, 2);

   VK(IPROC(CreateDevice)(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 2,
               .pQueuePriorities = (float[]){1.0f, 0.0f},
            },
      },
      NULL, &device));
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   real_submit = dev->dev.ops.submit;
   dev->dev.ops.submit = watch_submit;

   VkQueue queues[2];
   for (unsigned i = 0; i < 2; ++i)
      PROC(GetDeviceQueue)(device, 0, i, &queues[i]);
   CHECK(!vk_queue_is_emulated(vk_queue_from_handle(queues[1])));

   VkBuffer buffer;
   VK(PROC(CreateBuffer)(device,
                         &(VkBufferCreateInfo){
                            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                            .size = 65536,
                            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         },
                         NULL, &buffer));
   VkMemoryRequirements reqs;
   PROC(GetBufferMemoryRequirements)(device, buffer, &reqs);
   VkDeviceMemory memory;
   VK(PROC(AllocateMemory)(
      device,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = reqs.size,
         .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
      },
      NULL, &memory));
   VK(PROC(BindBufferMemory)(device, buffer, memory, 0));
   VkCommandPool pool;
   VK(PROC(CreateCommandPool)(
      device,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      },
      NULL, &pool));
   VkQueryPool stamps;
   VK(PROC(CreateQueryPool)(
      device,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = 1,
      },
      NULL, &stamps));
   const VkCommandBuffer cbs[] = {
      record(pool, buffer, stamps, false, OPEN_NONE),
      record(pool, buffer, stamps, true, OPEN_NONE),
      record(pool, buffer, stamps, false, OPEN_NONE),
   };

   const enum agx_host_write_flush rule =
      agx_chip_host_write_flush(dev->dev.chip);
   printf("%s: 0x%08x\n", agx_chip_name(dev->dev.chip),
          dev->cdm_host_write_flush);
   CHECK((dev->cdm_host_write_flush != 0) == (rule != AGX_HOST_WRITE_FLUSH_NONE));
   for (unsigned i = 0; i < ARRAY_SIZE(cbs); ++i) {
      const struct hk_cs *cs = stream(cbs[i]);
      CHECK(cs->host_write_flush == (rule != AGX_HOST_WRITE_FLUSH_NONE));
      if (cs->host_write_flush)
         CHECK(((const uint32_t *)cs->start)[-1] == dev->cdm_host_write_flush);
   }

   const bool any = rule == AGX_HOST_WRITE_FLUSH_ANY_QUEUE;
   const bool some = rule != AGX_HOST_WRITE_FLUSH_NONE;
   VkQueue a = queues[0], b = queues[1];
   /* So that both have a submission that could be in flight. */
   check("first of a queue", a, b, false, false, false, 1, cbs);
   check("first of the other", b, a, false, false, false, 1, cbs);
   check("nothing runs", a, b, false, false, false, 1, cbs);
   check("this queue runs", a, b, true, false, any, 1, cbs);
   check("the other runs", a, b, false, true, some, 1, cbs);
   check("both run", a, b, true, true, some, 1, cbs);
   check("nothing runs, three streams", a, b, false, false, false, 3, cbs);
   check("this queue runs, three streams", a, b, true, false, any, 3, cbs);
   CHECK(sent_count >= 2);
   check("the other runs, three streams", a, b, false, true, some, 3, cbs);
   /* A barrier that names only earlier submissions is no flush. */
   check("nothing runs, a barrier", a, b, false, false, false, 1, cbs + 1);
   check("this queue runs, a barrier", a, b, true, false, any, 1, cbs + 1);
   CHECK(sent[0].waits_earlier);
   check("the other runs, a barrier", a, b, false, true, some, 1, cbs + 1);
   /* The same recording again, which kept nothing of the flush. */
   check("nothing runs again", a, b, false, false, false, 1, cbs);

   /* A stream that opens with the same flush starts there and covers those
    * that wait for it. One that opens with a lighter one does not. */
   if (some) {
      const VkCommandBuffer open[] = {
         record(pool, buffer, stamps, false, OPEN_FLUSH_MEMORY),
         cbs[1],
      };
      const VkCommandBuffer light =
         record(pool, buffer, stamps, false, OPEN_FLUSH);
      const struct hk_cs *cs = stream(light);
      context = "streams that open with a flush";
      CHECK(*(uint32_t *)cs->start >> 29 == AGX_CDM_BLOCK_TYPE_BARRIER);
      const bool same = opens_with_flush(cs->addr, 1, &light);
      CHECK(opens_with_flush(stream(open[0])->addr, 1, open));
      check("nothing runs, opens with it", a, b, false, false, false, 1, open);
      check("work runs, opens with it", a, b, any, !any, true, 1, open);
      CHECK((sent[0].base & 1023) == HK_HOST_WRITE_FLUSH_SIZE);
      check("work runs, one waits for it", a, b, any, !any, true, 2, open);
      if (any) {
         CHECK(sent_count == 2 && sent[1].cdm_barrier == 1);
         CHECK((sent[1].base & 1023) == HK_HOST_WRITE_FLUSH_SIZE);
      }
      check(same ? "work runs, opens with it too"
                 : "work runs, opens with a lighter one",
            a, b, any, !any, true, 1, &light);
      CHECK((sent[0].base & 1023) == (same ? HK_HOST_WRITE_FLUSH_SIZE : 0));
   }

   /* A fence the application waited for says that the queue is done, where it
    * covers the queue's earlier work. */
   context = "after a fence";
   VkFence fence;
   VK(PROC(CreateFence)(
      device,
      &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL,
      &fence));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = cbs,
   };
   VK(PROC(DeviceWaitIdle)(device));
   VK(PROC(QueueSubmit)(a, 1, &submit, fence));
   VK(PROC(WaitForFences)(device, 1, &fence, true, UINT64_MAX));
   sent_count = 0;
   VK(PROC(QueueSubmit)(a, 1, &submit, VK_NULL_HANDLE));
   CHECK(sent_count == 1);
   if (hk_queue_uses_cumulative_signals(&dev->dev))
      CHECK((sent[0].base & 1023) == (some ? HK_HOST_WRITE_FLUSH_SIZE : 0));
   printf("ok   %s\n", context);

   VK(PROC(DeviceWaitIdle)(device));
   PROC(DestroyFence)(device, fence, NULL);
   PROC(DestroyQueryPool)(device, stamps, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   PROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
