/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that empty submissions (queue_submit_empty()) isolate external waits
 * on a dedicated queue->drm.empty_wait_syncobj timeline instead of chaining
 * them onto queue->drm.syncobj, while preserving Vulkan ordering for
 * subsequent recording submits, empty wait+signal batches, and QueueWaitIdle.
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_drm_syncobj.h"
#include "vk_queue.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned alignment,
                                    enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle);
int __wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                    uint64_t *points, uint32_t handle_count);
int __wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int __wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                              uint32_t src_handle, uint64_t src_point,
                              uint32_t flags);
int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t handle_count);
int __wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                            uint32_t handle_count, uint32_t flags);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                          int64_t timeout_nsec, unsigned flags,
                          uint32_t *first_signaled);

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[16];
static unsigned num_fake_bos;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   (void)alignment;
   (void)label;
   CHECK(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(MAX2(size, 4096), 4096);
   void *map = NULL;
   CHECK(posix_memalign(&map, 4096, size) == 0);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)(i + 1) * UINT64_C(0x100000),
      .size_B = size,
   };
   fake_bos[i].bo = (struct agx_bo){
      .dev = dev,
      .va = &fake_bos[i].va,
      .size = size,
      ._map = map,
      .flags = flags,
      .refcnt = 1,
   };
   return &fake_bos[i].bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   CHECK(bo->dev == dev && bo->refcnt > 0);
   if (--bo->refcnt == 0) {
      free(bo->_map);
      bo->_map = NULL;
   }
}

static uint32_t next_syncobj = 1000;
static unsigned syncobj_creates;
static unsigned syncobj_destroys;
static unsigned fail_syncobj_create_at;
static uint32_t destroyed_syncobjs[16];
static unsigned destroyed_syncobj_count;

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   (void)flags;
   syncobj_creates++;
   if (fail_syncobj_create_at && syncobj_creates == fail_syncobj_create_at) {
      errno = ENOMEM;
      return -1;
   }
   *handle = next_syncobj++;
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   syncobj_destroys++;
   if (destroyed_syncobj_count < ARRAY_SIZE(destroyed_syncobjs))
      destroyed_syncobjs[destroyed_syncobj_count++] = handle;
   return 0;
}

int
__wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                uint64_t *points, uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   (void)points;
   (void)handle_count;
   return 0;
}

struct recorded_wait {
   uint32_t handle;
   uint64_t point;
};
static struct recorded_wait recorded_waits[16];
static unsigned recorded_wait_count;
static uint32_t fail_wait_handle;

int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   for (unsigned i = 0; i < num_handles; i++) {
      CHECK(recorded_wait_count < ARRAY_SIZE(recorded_waits));
      recorded_waits[recorded_wait_count++] = (struct recorded_wait){
         .handle = handles[i],
         .point = points[i],
      };
      if (fail_wait_handle && handles[i] == fail_wait_handle) {
         errno = EIO;
         return -1;
      }
   }
   return 0;
}

struct recorded_transfer {
   uint32_t dst_handle;
   uint64_t dst_point;
   uint32_t src_handle;
   uint64_t src_point;
};
static struct recorded_transfer recorded_transfers[32];
static unsigned recorded_transfer_count;

int
__wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                          uint32_t src_handle, uint64_t src_point,
                          uint32_t flags)
{
   (void)fd;
   (void)flags;
   CHECK(recorded_transfer_count < ARRAY_SIZE(recorded_transfers));
   recorded_transfers[recorded_transfer_count++] = (struct recorded_transfer){
      .dst_handle = dst_handle,
      .dst_point = dst_point,
      .src_handle = src_handle,
      .src_point = src_point,
   };
   return 0;
}

static uint32_t mock_query_handle;
static uint64_t mock_query_value;
static int mock_query_ret;
static unsigned mock_query_calls;

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   mock_query_calls++;
   if (mock_query_ret)
      return mock_query_ret;
   for (uint32_t i = 0; i < handle_count; i++)
      points[i] = (handles[i] == mock_query_handle) ? mock_query_value : 0;
   return 0;
}

int
__wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                        uint32_t handle_count, uint32_t flags)
{
   (void)fd;
   (void)handles;
   (void)flags;
   for (uint32_t i = 0; i < handle_count; i++)
      points[i] = 0;
   return 0;
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   return -ETIME;
}

static void *VKAPI_CALL
test_vk_alloc(void *user_data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return malloc(size);
}

static void *VKAPI_CALL
test_vk_realloc(void *user_data, void *original, size_t size, size_t alignment,
                VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return realloc(original, size);
}

static void VKAPI_CALL
test_vk_free(void *user_data, void *memory)
{
   (void)user_data;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_vk_alloc,
   .pfnReallocation = test_vk_realloc,
   .pfnFree = test_vk_free,
};

struct recorded_submit {
   uint32_t queue_id;
   uint32_t in_sync_count;
   uint32_t out_sync_count;
   unsigned cdm_count;
   uint64_t cdm_base; /* of the last compute command */
   unsigned vdm_count;
   struct drm_asahi_sync syncs[40];
};
static struct recorded_submit recorded[16];
static unsigned recorded_count;
static uint32_t next_queue_id = 50;

static int
mock_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   (void)dev;
   const unsigned nr = _IOC_NR(request);
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_CREATE) {
      struct drm_asahi_queue_create *qc = arg;
      qc->queue_id = next_queue_id++;
      return 0;
   }
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_DESTROY)
      return 0;
   fprintf(stderr, "unexpected ioctl 0x%x\n", request);
   abort();
}

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   (void)dev;
   (void)virt;
   CHECK(recorded_count < ARRAY_SIZE(recorded));
   struct recorded_submit *r = &recorded[recorded_count++];
   memset(r, 0, sizeof(*r));
   r->queue_id = submit->queue_id;
   r->in_sync_count = submit->in_sync_count;
   r->out_sync_count = submit->out_sync_count;
   const unsigned total = submit->in_sync_count + submit->out_sync_count;
   CHECK(total <= ARRAY_SIZE(r->syncs));
   memcpy(r->syncs, (const void *)(uintptr_t)submit->syncs,
          total * sizeof(struct drm_asahi_sync));

   const uint8_t *cmdbuf = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   for (uint32_t off = 0; off < submit->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *hdr = (const void *)(cmdbuf + off);
      if (hdr->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         r->cdm_count++;
         r->cdm_base = ((const struct drm_asahi_cmd_compute *)(hdr + 1))
                          ->cdm_ctrl_stream_base;
      }
      else if (hdr->cmd_type == DRM_ASAHI_CMD_RENDER)
         r->vdm_count++;
      off += sizeof(*hdr) + hdr->size;
   }
   return 0;
}

static const struct vk_sync_type fake_timeline_type = {
   .size = sizeof(struct vk_drm_syncobj),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_WAIT_ANY,
   .finish = vk_drm_syncobj_finish,
};

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo oq_bo;
   struct agx_va oq_va;
   struct hk_queue *queue;
};

static void
reset_mocks(void)
{
   num_fake_bos = 0;
   recorded_count = 0;
   recorded_transfer_count = 0;
   recorded_wait_count = 0;
   fail_wait_handle = 0;
   mock_query_handle = 0;
   mock_query_value = 0;
   mock_query_ret = 0;
   mock_query_calls = 0;
   next_queue_id = 50;
   next_syncobj = 1000;
   syncobj_creates = 0;
   syncobj_destroys = 0;
   fail_syncobj_create_at = 0;
   destroyed_syncobj_count = 0;
}

static void
fixture_init_device(struct test_fixture *f, enum agx_chip chip,
                    uint64_t features)
{
   memset(f, 0, sizeof(*f));
   reset_mocks();

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.alloc = test_allocator;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.base.client_visible = true;
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.queue_family_count = 1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.base.client_visible = true;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = test_allocator;
   f->dev.vk.submit_mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = UINT64_C(0x10000000);
   f->oq_va = (struct agx_va){.addr = UINT64_C(0x40000000), .size_B = 4096};
   f->oq_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->oq_va, .size = 4096, .refcnt = 1,
   };
   f->dev.occlusion_queries.bo = &f->oq_bo;
   f->dev.gen1_rq_ift = &f->oq_bo;
   f->dev.dev.params.features = features;
   f->dev.dev.params.max_commands_per_submission = 64;
   f->dev.dev.params.max_attachments = 16;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.num_cores_per_cluster = 10;
   f->dev.dev.ops.simple_ioctl = mock_ioctl;
   f->dev.dev.ops.submit = mock_submit;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);
}

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint64_t features)
{
   fixture_init_device(f, chip, features);
   float prio = 0.5f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f->dev, &qi, 0) == VK_SUCCESS);
   f->queue = container_of(
      list_first_entry(&f->dev.vk.queues, struct vk_queue, link),
      struct hk_queue, vk);
   CHECK(f->queue->drm.syncobj != 0);
   CHECK(f->queue->drm.empty_wait_syncobj != 0);
   CHECK(f->queue->drm.empty_wait_syncobj != f->queue->drm.syncobj);
   f->queue->drm.id = 7;
   f->queue->drm.timeline_value = 10;
   f->queue->drm.signalled_value = 10;
}

static void
fixture_finish_device(struct test_fixture *f)
{
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.cmd_pending_lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
}

static void
fixture_finish(struct test_fixture *f)
{
   hk_queue_finish(&f->dev, f->queue);
   fixture_finish_device(f);
}

static void
init_timeline_sync(struct vk_drm_syncobj *s, uint32_t handle)
{
   memset(s, 0, sizeof(*s));
   s->base.type = &fake_timeline_type;
   s->base.flags = VK_SYNC_IS_TIMELINE;
   s->syncobj = handle;
}

static void
init_vdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
             struct hk_cmd_buffer *cmd, struct hk_cs *cs, bool frag_rq,
             bool unordered_start_ts)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(cs, 0, sizeof(*cs));
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->sync.has_unordered_start_ts = unordered_start_ts;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->alias_link);
   list_inithead(&cmd->uploader.main.bos);
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000);
   cs->stats.cmds = 1;
   cs->gen1_native_fragment_rq = frag_rq;
   cs->sync.kind = HK_SYNC_GFX;
   if (unordered_start_ts) {
      cs->unordered_start_ts = true;
      cs->timestamp.start.handle = 99;
   }
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
test_queue_init_cleans_up_on_empty_wait_create_failure(void)
{
   struct test_fixture f;
   fixture_init_device(&f, AGX_CHIP_G17C,
                       DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   fail_syncobj_create_at = 2;

   float prio = 0.5f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f.dev, &qi, 0) == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(syncobj_creates == 2);
   /* Only the first syncobj (queue->drm.syncobj) was created and destroyed. */
   CHECK(syncobj_destroys == 1);
   CHECK(destroyed_syncobjs[0] == 1000);

   fixture_finish_device(&f);
   printf("empty_wait_syncobj init failure cleanup: PASS\n");
}

static void
test_pure_empty_wait_signaled_before_recording(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17C,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS);

   struct vk_drm_syncobj ext;
   init_timeline_sync(&ext, 200);
   struct vk_sync_wait wait = {
      .sync = &ext.base,
      .wait_value = 42,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_queue_submit empty = {
      .wait_count = 1,
      .waits = &wait,
   };

   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty) == VK_SUCCESS);

   /* Transferred to empty_wait_syncobj, NOT queue->drm.syncobj. */
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded_transfers[0].dst_point == 1);
   CHECK(recorded_transfers[0].src_handle == 200);
   CHECK(recorded_transfers[0].src_point == 42);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(f.queue->drm.empty_wait_value == 1);
   CHECK(f.queue->drm.empty_wait_point == 1);
   CHECK(f.queue->drm.empty_wait_folded_point == 0);

   /* Next recording submit observes empty_wait_syncobj already at 1:
    * zero in_syncs, empty_wait_point cleared, no ts_carrier prepended. */
   mock_query_handle = f.queue->drm.empty_wait_syncobj;
   mock_query_value = 1;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cmd, &cs, false, true);
   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit rec = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
   };

   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &rec) == VK_SUCCESS);
   CHECK(f.queue->drm.empty_wait_point == 0);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].in_sync_count == 0);
   CHECK(recorded[0].out_sync_count == 1);
   CHECK(recorded[0].cdm_count == 0);
   CHECK(recorded[0].vdm_count == 1);
   CHECK(f.queue->drm.timeline_value == 11);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("pure empty wait already signaled: PASS\n");
}

static void
test_pending_empty_wait_and_coexistence_with_own_wait(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS);
   f.dev.gen1_native_fragment_rq = true;

   struct vk_drm_syncobj ext;
   init_timeline_sync(&ext, 200);
   struct vk_sync_wait ewait = {
      .sync = &ext.base,
      .wait_value = 7,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_queue_submit empty = {
      .wait_count = 1,
      .waits = &ewait,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty) == VK_SUCCESS);
   CHECK(f.queue->drm.empty_wait_point == 1);
   CHECK(f.queue->drm.timeline_value == 10);

   /* empty_wait_syncobj is still pending (query returns 0). Submit a render
    * that triggers kernel-queue replacement (own_wait on queue->drm.syncobj)
    * AND has 29 app waits AND an unordered start timestamp (ts_carrier). */
   mock_query_handle = f.queue->drm.empty_wait_syncobj;
   mock_query_value = 0;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cmd, &cs, true, true);

   enum { WAIT_COUNT = 29 };
   struct vk_drm_syncobj app_syncs[WAIT_COUNT];
   struct vk_sync_wait app_waits[WAIT_COUNT];
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      init_timeline_sync(&app_syncs[i], 300 + i);
      app_waits[i] = (struct vk_sync_wait){
         .sync = &app_syncs[i].base,
         .wait_value = 1,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }
   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit rec = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
      .wait_count = WAIT_COUNT,
      .waits = app_waits,
   };

   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &rec) == VK_SUCCESS);
   CHECK(recorded_count == 1);
   /* own_wait (syncobj@10) + empty_wait (empty_wait_syncobj@1) + 29 app waits. */
   CHECK(recorded[0].in_sync_count == WAIT_COUNT + 2);
   CHECK(recorded[0].syncs[0].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[0].timeline_value == 10);
   CHECK(recorded[0].syncs[1].handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded[0].syncs[1].timeline_value == 1);
   /* Leading timestamp took the ordered CDM carrier while empty wait pending. */
   CHECK(recorded[0].cdm_count == 1);
   CHECK(recorded[0].vdm_count == 1);
   /* empty_wait_point remains armed until observed complete. */
   CHECK(f.queue->drm.empty_wait_point == 1);

   /* A second recording submit while still pending also carries empty_wait. */
   struct vk_queue_submit rec2 = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &rec2) == VK_SUCCESS);
   CHECK(recorded_count == 2);
   CHECK(recorded[1].in_sync_count == 1);
   CHECK(recorded[1].syncs[0].handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded[1].syncs[0].timeline_value == 1);

   /* Once observed complete, a third recording submit clears it and drops the wait. */
   mock_query_value = 1;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &rec2) == VK_SUCCESS);
   CHECK(recorded_count == 3);
   CHECK(recorded[2].in_sync_count == 0);
   CHECK(f.queue->drm.empty_wait_point == 0);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("pending empty wait + own_wait coexistence: PASS\n");
}

static void
test_empty_wait_and_signal_folding(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17C,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS);

   struct vk_drm_syncobj ext1, ext2, out1, out2;
   init_timeline_sync(&ext1, 201);
   init_timeline_sync(&ext2, 202);
   init_timeline_sync(&out1, 401);
   init_timeline_sync(&out2, 402);

   /* 1. Pure empty wait on pending ext1 -> point 1 on empty_wait_syncobj. */
   mock_query_handle = f.queue->drm.empty_wait_syncobj;
   mock_query_value = 0;

   struct vk_sync_wait w1 = {.sync = &ext1.base, .wait_value = 5};
   struct vk_queue_submit s1 = {.wait_count = 1, .waits = &w1};
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &s1) == VK_SUCCESS);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(f.queue->drm.empty_wait_point == 1);
   CHECK(f.queue->drm.empty_wait_folded_point == 0);

   /* 2. Empty signal (no new waits) while point 1 is still pending:
    * must fold empty_wait_syncobj@1 into queue->drm.syncobj@11 before
    * transferring queue->drm.syncobj@11 to out1@9, and keep empty_wait_point=1. */
   recorded_transfer_count = 0;
   struct vk_sync_signal sig1 = {.sync = &out1.base, .signal_value = 9};
   struct vk_queue_submit s2 = {.signal_count = 1, .signals = &sig1};
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &s2) == VK_SUCCESS);
   CHECK(recorded_transfer_count == 2);
   CHECK(recorded_transfers[0].dst_handle == f.queue->drm.syncobj);
   CHECK(recorded_transfers[0].dst_point == 11);
   CHECK(recorded_transfers[0].src_handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded_transfers[0].src_point == 1);
   CHECK(recorded_transfers[1].dst_handle == 401);
   CHECK(recorded_transfers[1].dst_point == 9);
   CHECK(recorded_transfers[1].src_handle == f.queue->drm.syncobj);
   CHECK(recorded_transfers[1].src_point == 11);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(f.queue->drm.empty_wait_point == 1);
   CHECK(f.queue->drm.empty_wait_folded_point == 1);

   /* 3. Another empty signal with no new waits does NOT fold point 1 again. */
   recorded_transfer_count = 0;
   struct vk_sync_signal sig2 = {.sync = &out2.base, .signal_value = 10};
   struct vk_queue_submit s3 = {.signal_count = 1, .signals = &sig2};
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &s3) == VK_SUCCESS);
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == 402);
   CHECK(recorded_transfers[0].dst_point == 10);
   CHECK(recorded_transfers[0].src_handle == f.queue->drm.syncobj);
   CHECK(recorded_transfers[0].src_point == 11);
   CHECK(f.queue->drm.timeline_value == 11);

   /* 4. A recording submit still carries empty_wait_syncobj@1 while pending. */
   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cmd, &cs, false, false);
   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit rec = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &rec) == VK_SUCCESS);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].in_sync_count == 1);
   CHECK(recorded[0].syncs[0].handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded[0].syncs[0].timeline_value == 1);
   CHECK(f.queue->drm.timeline_value == 12);

   /* 5. Empty wait+signal where the new wait (point 2) is ALREADY signaled:
    * clears empty_wait_point and does NOT fold into queue->drm.syncobj. */
   mock_query_value = 2;
   recorded_transfer_count = 0;
   struct vk_sync_wait w2 = {.sync = &ext2.base, .wait_value = 8};
   struct vk_sync_signal sig3 = {.sync = &out2.base, .signal_value = 11};
   struct vk_queue_submit s4 = {
      .wait_count = 1,
      .waits = &w2,
      .signal_count = 1,
      .signals = &sig3,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &s4) == VK_SUCCESS);
   CHECK(recorded_transfer_count == 2);
   CHECK(recorded_transfers[0].dst_handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded_transfers[0].dst_point == 2);
   CHECK(recorded_transfers[1].dst_handle == 402);
   CHECK(recorded_transfers[1].dst_point == 11);
   CHECK(recorded_transfers[1].src_handle == f.queue->drm.syncobj);
   CHECK(recorded_transfers[1].src_point == 12);
   CHECK(f.queue->drm.timeline_value == 12);
   CHECK(f.queue->drm.empty_wait_point == 0);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("empty wait+signal folding: PASS\n");
}

static void
test_queue_wait_idle_waits_on_empty_wait_syncobj(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17C,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);

   /* Pure empty wait leaves timeline_value == signalled_value == 10,
    * empty_wait_point == 1. */
   struct vk_drm_syncobj ext;
   init_timeline_sync(&ext, 200);
   struct vk_sync_wait w = {.sync = &ext.base, .wait_value = 3};
   struct vk_queue_submit empty = {.wait_count = 1, .waits = &w};
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty) == VK_SUCCESS);
   CHECK(f.queue->drm.empty_wait_point == 1);

   /* hk_QueueWaitIdle must wait on empty_wait_syncobj@1 and clear it. */
   CHECK(hk_QueueWaitIdle(vk_queue_to_handle(&f.queue->vk)) == VK_SUCCESS);
   CHECK(recorded_wait_count == 1);
   CHECK(recorded_waits[0].handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded_waits[0].point == 1);
   CHECK(f.queue->drm.empty_wait_point == 0);

   /* Subsequent hk_QueueWaitIdle takes zero wait ioctls. */
   CHECK(hk_QueueWaitIdle(vk_queue_to_handle(&f.queue->vk)) == VK_SUCCESS);
   CHECK(recorded_wait_count == 1);

   /* When both queue work and an empty wait are pending, waits on both. */
   f.queue->drm.timeline_value = 12;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty) == VK_SUCCESS);
   CHECK(f.queue->drm.empty_wait_point == 2);
   CHECK(hk_QueueWaitIdle(vk_queue_to_handle(&f.queue->vk)) == VK_SUCCESS);
   CHECK(recorded_wait_count == 3);
   CHECK(recorded_waits[1].handle == f.queue->drm.syncobj);
   CHECK(recorded_waits[1].point == 12);
   CHECK(recorded_waits[2].handle == f.queue->drm.empty_wait_syncobj);
   CHECK(recorded_waits[2].point == 2);
   CHECK(f.queue->drm.empty_wait_point == 0);

   /* Wait failure on empty_wait_syncobj loses the device. */
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty) == VK_SUCCESS);
   fail_wait_handle = f.queue->drm.empty_wait_syncobj;
   CHECK(hk_QueueWaitIdle(vk_queue_to_handle(&f.queue->vk)) ==
         VK_ERROR_DEVICE_LOST);
   CHECK(vk_device_is_lost(&f.dev.vk));

   fixture_finish(&f);
   printf("QueueWaitIdle empty_wait_syncobj: PASS\n");
}

static void
test_agx2_aurora_v2_queue_sync_flags(void)
{
   const uint64_t sib_features =
      DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
      DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
      DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
      DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
      DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;
   const enum agx_chip agx2_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      struct test_fixture f;
      struct agx_aurora_v2_state v2 = {0};
      fixture_init_device(&f, agx2_chips[i], sib_features);
      f.dev.dev.aurora_v2 = &v2;

      float prio = 0.5f;
      VkDeviceQueueCreateInfo qi = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0,
         .queueCount = 1,
         .pQueuePriorities = &prio,
      };
      CHECK(hk_queue_init(&f.dev, &qi, 0) == VK_SUCCESS);
      f.queue = container_of(
         list_first_entry(&f.dev.vk.queues, struct vk_queue, link),
         struct hk_queue, vk);
      CHECK(!f.queue->sync.serialize);
      CHECK(f.queue->sync.exact_prior);
      CHECK(!f.queue->sync.stage_overlap);
      CHECK(f.queue->sib.count == 3); /* HK_G17P_SIBLING_QUEUES */
      fixture_finish(&f);

      /* Legacy drm/asahi (aurora_v2 == NULL) keeps AGX2 serialized. */
      fixture_init(&f, agx2_chips[i], sib_features);
      CHECK(f.queue->sync.serialize);
      CHECK(!f.queue->sync.exact_prior);
      CHECK(f.queue->sync.stage_overlap);
      CHECK(f.queue->sib.count == 1);
      fixture_finish(&f);
   }

   printf("AGX2 aurora_v2 queue sync flags: PASS\n");
}

/* One independent dispatch behind the flush for the host's writes. */
static void
init_cdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
             struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t words[16],
             uint64_t threads)
{
   init_vdm_cmd(dev, pool, cmd, cs, false, false);
   words[0] = dev->cdm_host_write_flush;
   cs->type = HK_CS_CDM;
   cs->start = &words[1];
   cs->current = cs->end = &words[16];
   cs->addr = UINT64_C(0x20000400) + HK_HOST_WRITE_FLUSH_SIZE;
   cs->host_write_flush = true;
   cs->sib_threads = threads;
   cs->sync.kind = HK_SYNC_COMPUTE;
}

/* Submits it with everything up to `done` complete. Whether it started at the
 * flush, and on which kernel queue. */
static bool
submit_flushes(struct test_fixture *f, struct hk_cmd_buffer *cmd, uint64_t done,
               uint32_t *kernel_queue)
{
   struct vk_command_buffer *cmds[1] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
   };
   mock_query_handle = f->queue->drm.syncobj;
   mock_query_value = done;
   if (f->queue->drm.signalled_value < done)
      f->queue->drm.signalled_value = done;
   const unsigned n = recorded_count;
   CHECK(f->queue->vk.driver_submit(&f->queue->vk, &submit) == VK_SUCCESS);
   CHECK(recorded_count == n + 1 && recorded[n].cdm_count == 1);
   *kernel_queue = recorded[n].queue_id;
   const uint64_t at = recorded[n].cdm_base - UINT64_C(0x20000400);
   CHECK(at == 0 || at == HK_HOST_WRITE_FLUSH_SIZE);
   return at == 0;
}

/* On AGX2 only work of another kernel queue can hide what the host wrote, and
 * on drm/aurora one API queue uses three. */
static void
test_agx2_sibling_host_write_flush(void)
{
   const uint64_t features = DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                             DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                             DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                             DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                             DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;
   struct test_fixture f;
   struct agx_aurora_v2_state v2 = {0};
   fixture_init_device(&f, AGX_CHIP_G13G, features);
   f.dev.dev.aurora_v2 = &v2;
   f.dev.cdm_host_write_flush = 0x600001ffu;
   float prio = 0.5f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f.dev, &qi, 0) == VK_SUCCESS);
   f.queue = container_of(
      list_first_entry(&f.dev.vk.queues, struct vk_queue, link),
      struct hk_queue, vk);
   CHECK(f.queue->sib.count == 3);
   f.queue->drm.id = 7;
   f.queue->drm.timeline_value = f.queue->drm.signalled_value = 10;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer big, small;
   struct hk_cs big_cs, small_cs;
   uint32_t big_words[16] = {0}, small_words[16] = {0};
   init_cdm_cmd(&f.dev, &pool, &big, &big_cs, big_words, 262144);
   init_cdm_cmd(&f.dev, &pool, &small, &small_cs, small_words, 64);

   const struct {
      struct hk_cmd_buffer *cmd;
      uint64_t done;
      bool primary, flush;
   } steps[] = {
      {&big, 10, true, false},    /* 11: nothing runs */
      {&big, 10, true, false},    /* 12: behind 11 */
      {&big, 10, true, false},    /* 13: the first in turn is the primary */
      {&big, 10, false, true},    /* 14: beside 11 to 13, new sibling */
      {&big, 10, false, true},    /* 15: beside them and 14 */
      {&big, 10, true, true},     /* 16: the primary, beside 14 and 15 */
      {&small, 10, true, true},   /* 17: the same without a choice */
      {&small, 14, true, true},   /* 18: 15 still runs */
      {&small, 15, true, false},  /* 19: only the primary runs */
      {&big, 15, false, true},    /* 20: a sibling again */
      {&big, 20, true, false},    /* 21: nothing runs */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      uint32_t id;
      const bool flush = submit_flushes(&f, steps[i].cmd, steps[i].done, &id);
      if ((id == 7) != steps[i].primary || flush != steps[i].flush) {
         fprintf(stderr, "point %u: kernel queue %u, flush %u\n", 11 + i, id,
                 flush);
         abort();
      }
   }

   vk_object_base_finish(&big.vk.base);
   vk_object_base_finish(&small.vk.base);
   fixture_finish(&f);
   printf("AGX2 sibling host write flush: PASS\n");
}

/* A queue nobody has waited for is complete where the progress page says so,
 * and no ioctl is made to learn it. */
static void
test_host_write_flush_reads_progress(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G16G, DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   struct drm_aurora_queue_progress page = {.completed_timeline = 10};
   struct agx_aurora_v2_state v2 = {
      .info.feat_compat = DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE,
      .queues[0] = {.active = true, .queue_id = 7, .progress = &page},
   };
   f.dev.dev.aurora_v2 = &v2;
   f.dev.cdm_host_write_flush = 0x600215feu;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint32_t words[16] = {0}, id;
   init_cdm_cmd(&f.dev, &pool, &cmd, &cs, words, 64);

   CHECK(!submit_flushes(&f, &cmd, 10, &id)); /* 11 */
   CHECK(submit_flushes(&f, &cmd, 10, &id));  /* 12: 11 runs */
   page.completed_timeline = 11;
   CHECK(submit_flushes(&f, &cmd, 10, &id));  /* 13: 12 runs */
   page.completed_timeline = 13;
   CHECK(!submit_flushes(&f, &cmd, 10, &id)); /* 14: all done */
   CHECK(f.queue->drm.signalled_value == 13);
   CHECK(mock_query_calls == 0);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("host write flush reads progress: PASS\n");
}

/* A reset of the geometry heap that waits for its place in the submission takes
 * another path to the kernel. A stream without a launch needs nothing. */
static void
test_host_write_flush_streams(enum agx_chip chip)
{
   struct test_fixture f;
   fixture_init(&f, chip, DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   struct agx_aurora_v2_state v2 = {0};
   f.dev.dev.aurora_v2 = &v2;
   f.queue->sync.serialize = false;
   f.dev.cdm_host_write_flush = 0x600215feu;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint32_t words[16] = {0}, id;
   init_cdm_cmd(&f.dev, &pool, &cmd, &cs, words, 64);

   cs.sync.heap_reset_only = true;
   cs.sync.heap_slot = 1;
   CHECK(hk_sync_cs_is_deferrable_heap_reset(f.queue, &cs));
   CHECK(!submit_flushes(&f, &cmd, 10, &id)); /* 11: nothing runs */
   CHECK(submit_flushes(&f, &cmd, 10, &id));  /* 12: 11 runs */
   cs.sync.heap_reset_only = false;
   cs.sync.heap_slot = 0;

   CHECK(submit_flushes(&f, &cmd, 10, &id)); /* 13: 11 and 12 run */
   cs.stats.cmds = 0;
   cs.stats.flushes = 1;
   CHECK(!submit_flushes(&f, &cmd, 10, &id));

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("%s host write flush of heap resets and empty streams: PASS\n",
          agx_chip_name(chip));
}

int
main(void)
{
   test_queue_init_cleans_up_on_empty_wait_create_failure();
   test_pure_empty_wait_signaled_before_recording();
   test_pending_empty_wait_and_coexistence_with_own_wait();
   test_empty_wait_and_signal_folding();
   test_queue_wait_idle_waits_on_empty_wait_syncobj();
   test_agx2_aurora_v2_queue_sync_flags();
   test_agx2_sibling_host_write_flush();
   test_host_write_flush_reads_progress();
   test_host_write_flush_streams(AGX_CHIP_G16G);
   test_host_write_flush_streams(AGX_CHIP_G17P);
   printf("test-hk-empty-wait-syncobj: ALL PASS\n");
   return 0;
}
