/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_sync.h"
#include "aurora/libagx/query.h"
#include "util/u_debug.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <xf86drm.h>

#define MOCK_SYNCOBJ_MAX 128u
#define MOCK_SYNCOBJ_DYN_BASE 64u
static uint64_t mock_syncobj_points[MOCK_SYNCOBJ_MAX];
static bool mock_syncobj_binary_signalled[MOCK_SYNCOBJ_MAX];
static bool mock_syncobj_has_fence[MOCK_SYNCOBJ_MAX];
static uint32_t mock_syncobj_alias[MOCK_SYNCOBJ_MAX];
static bool mock_syncobj_dyn_used[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_calls[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_total_calls;
static int mock_dup_fail_next;

struct mock_syncobj_fd_entry {
   int fd;
   uint32_t obj;
};
static struct mock_syncobj_fd_entry mock_syncobj_fds[32];

static pthread_mutex_t mock_syncobj_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mock_syncobj_cond;
static pthread_once_t mock_syncobj_cond_once = PTHREAD_ONCE_INIT;

static void
mock_syncobj_cond_init(void)
{
   pthread_condattr_t attr;
   pthread_condattr_init(&attr);
   pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
   pthread_cond_init(&mock_syncobj_cond, &attr);
   pthread_condattr_destroy(&attr);
}

static inline void
mock_syncobj_lock(void)
{
   pthread_once(&mock_syncobj_cond_once, mock_syncobj_cond_init);
   pthread_mutex_lock(&mock_syncobj_mtx);
}

static inline void
mock_syncobj_unlock(void)
{
   pthread_mutex_unlock(&mock_syncobj_mtx);
}

static inline uint32_t
mock_syncobj_resolve_locked(uint32_t handle)
{
   if (handle == 0 || handle >= MOCK_SYNCOBJ_MAX)
      return 0;
   return mock_syncobj_alias[handle] ? mock_syncobj_alias[handle] : handle;
}

static uint32_t
mock_syncobj_alloc_handle_locked(uint32_t target_obj)
{
   for (uint32_t h = MOCK_SYNCOBJ_DYN_BASE; h < MOCK_SYNCOBJ_MAX; ++h) {
      if (!mock_syncobj_dyn_used[h]) {
         mock_syncobj_dyn_used[h] = true;
         mock_syncobj_alias[h] = target_obj ? target_obj : h;
         if (!target_obj) {
            mock_syncobj_points[h] = 0;
            mock_syncobj_binary_signalled[h] = false;
            mock_syncobj_has_fence[h] = false;
         }
         return h;
      }
   }
   return 0;
}

struct mock_syncobj_transfer {
   uint32_t dst_handle;
   uint64_t dst_point;
   uint32_t src_handle;
   uint64_t src_point;
};
static struct mock_syncobj_transfer mock_transfers[32];
static unsigned mock_transfer_count;

int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   if (!handle)
      return -EINVAL;
   mock_syncobj_lock();
   uint32_t h = mock_syncobj_alloc_handle_locked(0);
   if (!h) {
      mock_syncobj_unlock();
      return -ENOMEM;
   }
   if (flags & DRM_SYNCOBJ_CREATE_SIGNALED) {
      mock_syncobj_binary_signalled[h] = true;
      mock_syncobj_has_fence[h] = true;
   }
   *handle = h;
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   mock_syncobj_lock();
   if (handle >= MOCK_SYNCOBJ_DYN_BASE && handle < MOCK_SYNCOBJ_MAX) {
      mock_syncobj_dyn_used[handle] = false;
      mock_syncobj_alias[handle] = 0;
   }
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjHandleToFD(int fd, uint32_t handle, int *obj_fd)
{
   (void)fd;
   if (!obj_fd)
      return -EINVAL;
   mock_syncobj_lock();
   if (mock_dup_fail_next > 0) {
      mock_dup_fail_next--;
      mock_syncobj_unlock();
      errno = ENOMEM;
      return -ENOMEM;
   }
   uint32_t obj = mock_syncobj_resolve_locked(handle);
   if (!obj) {
      mock_syncobj_unlock();
      errno = EINVAL;
      return -EINVAL;
   }
   int slot = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(mock_syncobj_fds); ++i) {
      if (mock_syncobj_fds[i].fd == 0) {
         slot = (int)i;
         break;
      }
   }
   if (slot < 0) {
      mock_syncobj_unlock();
      errno = EMFILE;
      return -EMFILE;
   }
   int tmp_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   if (tmp_fd < 0) {
      mock_syncobj_unlock();
      return -errno;
   }
   mock_syncobj_fds[slot] = (struct mock_syncobj_fd_entry){
      .fd = tmp_fd,
      .obj = obj,
   };
   *obj_fd = tmp_fd;
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
   (void)fd;
   if (!handle)
      return -EINVAL;
   mock_syncobj_lock();
   uint32_t obj = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(mock_syncobj_fds); ++i) {
      if (mock_syncobj_fds[i].fd == obj_fd) {
         obj = mock_syncobj_fds[i].obj;
         mock_syncobj_fds[i] = (struct mock_syncobj_fd_entry){0};
         break;
      }
   }
   if (!obj) {
      mock_syncobj_unlock();
      errno = EINVAL;
      return -EINVAL;
   }
   uint32_t dup_h = mock_syncobj_alloc_handle_locked(obj);
   if (!dup_h) {
      mock_syncobj_unlock();
      errno = ENOMEM;
      return -ENOMEM;
   }
   *handle = dup_h;
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t handle_count)
{
   (void)fd;
   mock_syncobj_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_syncobj_resolve_locked(handles[i]);
      if (!obj) {
         mock_syncobj_unlock();
         return -EINVAL;
      }
      mock_syncobj_binary_signalled[obj] = true;
      mock_syncobj_has_fence[obj] = true;
   }
   pthread_cond_broadcast(&mock_syncobj_cond);
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
   (void)fd;
   mock_syncobj_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_syncobj_resolve_locked(handles[i]);
      if (!obj) {
         mock_syncobj_unlock();
         return -EINVAL;
      }
      mock_syncobj_binary_signalled[obj] = false;
      mock_syncobj_has_fence[obj] = false;
      mock_syncobj_points[obj] = 0;
   }
   pthread_cond_broadcast(&mock_syncobj_cond);
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points,
                         uint32_t handle_count)
{
   (void)fd;
   mock_syncobj_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      uint32_t obj = mock_syncobj_resolve_locked(handles[i]);
      if (!obj) {
         mock_syncobj_unlock();
         return -EINVAL;
      }
      if (points[i] > mock_syncobj_points[obj])
         mock_syncobj_points[obj] = points[i];
      mock_syncobj_has_fence[obj] = true;
   }
   pthread_cond_broadcast(&mock_syncobj_cond);
   mock_syncobj_unlock();
   return 0;
}

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   (void)fd;
   mock_syncobj_lock();
   for (uint32_t i = 0; i < handle_count; ++i) {
      mock_syncobj_total_calls++;
      uint32_t obj = mock_syncobj_resolve_locked(handles[i]);
      if (!obj) {
         mock_syncobj_unlock();
         return -1;
      }
      mock_syncobj_calls[obj]++;
      points[i] = mock_syncobj_points[obj];
   }
   mock_syncobj_unlock();
   return 0;
}

static bool
mock_syncobj_entry_ready_locked(uint32_t obj, uint64_t point, unsigned flags)
{
   const bool avail_only = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0;
   if (point > 0)
      return mock_syncobj_points[obj] >= point;
   if (avail_only)
      return mock_syncobj_has_fence[obj] || mock_syncobj_binary_signalled[obj];
   return mock_syncobj_binary_signalled[obj];
}

int
drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                       unsigned num_handles, int64_t timeout_nsec,
                       unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   if (!num_handles)
      return 0;

   const bool wait_all = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
   mock_syncobj_lock();
   for (;;) {
      unsigned ready_count = 0;
      uint32_t first = 0;
      for (unsigned i = 0; i < num_handles; ++i) {
         uint32_t obj = mock_syncobj_resolve_locked(handles[i]);
         if (!obj) {
            mock_syncobj_unlock();
            return -EINVAL;
         }
         const uint64_t pt = points ? points[i] : 0;
         if (mock_syncobj_entry_ready_locked(obj, pt, flags)) {
            if (!ready_count)
               first = i;
            ready_count++;
         }
      }
      if ((wait_all && ready_count == num_handles) ||
          (!wait_all && ready_count > 0)) {
         if (first_signaled)
            *first_signaled = first;
         mock_syncobj_unlock();
         return 0;
      }
      if (timeout_nsec <= 0) {
         mock_syncobj_unlock();
         errno = ETIME;
         return -ETIME;
      }
      struct timespec ts = {
         .tv_sec = (time_t)(timeout_nsec / 1000000000LL),
         .tv_nsec = (long)(timeout_nsec % 1000000000LL),
      };
      int rc = pthread_cond_timedwait(&mock_syncobj_cond, &mock_syncobj_mtx,
                                      &ts);
      if (rc == ETIMEDOUT) {
         mock_syncobj_unlock();
         errno = ETIME;
         return -ETIME;
      }
   }
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
               int64_t timeout_nsec, unsigned flags,
               uint32_t *first_signaled)
{
   return drmSyncobjTimelineWait(fd, handles, NULL, num_handles, timeout_nsec,
                                 flags, first_signaled);
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   (void)fd;
   (void)flags;
   mock_syncobj_lock();
   if (mock_transfer_count < ARRAY_SIZE(mock_transfers)) {
      mock_transfers[mock_transfer_count++] = (struct mock_syncobj_transfer){
         .dst_handle = dst_handle,
         .dst_point = dst_point,
         .src_handle = src_handle,
         .src_point = src_point,
      };
   }
   mock_syncobj_unlock();
   return 0;
}

static void
mock_syncobj_set_point(uint32_t handle, uint64_t point)
{
   mock_syncobj_lock();
   uint32_t obj = mock_syncobj_resolve_locked(handle);
   assert(obj != 0);
   mock_syncobj_points[obj] = point;
   mock_syncobj_has_fence[obj] = true;
   pthread_cond_broadcast(&mock_syncobj_cond);
   mock_syncobj_unlock();
}

static void
mock_syncobj_set_materialized_unsignaled(uint32_t handle)
{
   mock_syncobj_lock();
   uint32_t obj = mock_syncobj_resolve_locked(handle);
   assert(obj != 0);
   mock_syncobj_binary_signalled[obj] = false;
   mock_syncobj_has_fence[obj] = true;
   pthread_cond_broadcast(&mock_syncobj_cond);
   mock_syncobj_unlock();
}

static void
reset_mock_syncobj(void)
{
   mock_syncobj_lock();
   memset(mock_syncobj_points, 0, sizeof(mock_syncobj_points));
   memset(mock_syncobj_binary_signalled, 0,
          sizeof(mock_syncobj_binary_signalled));
   memset(mock_syncobj_has_fence, 0, sizeof(mock_syncobj_has_fence));
   memset(mock_syncobj_alias, 0, sizeof(mock_syncobj_alias));
   memset(mock_syncobj_dyn_used, 0, sizeof(mock_syncobj_dyn_used));
   memset(mock_syncobj_calls, 0, sizeof(mock_syncobj_calls));
   memset(mock_syncobj_fds, 0, sizeof(mock_syncobj_fds));
   mock_syncobj_total_calls = 0;
   mock_transfer_count = 0;
   mock_dup_fail_next = 0;
   mock_syncobj_unlock();
}

static void
init_fake_queue(struct hk_queue *queue, uint32_t syncobj, uint64_t signalled)
{
   memset(queue, 0, sizeof(*queue));
   queue->drm.syncobj = syncobj;
   queue->drm.signalled_value = signalled;
}

static void
init_cdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_CDM;
}

static void
init_vdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_VDM;
}

struct query_test_env {
   struct vk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
};

static void
query_test_env_init(struct query_test_env *env, enum agx_chip chip)
{
   memset(env, 0, sizeof(*env));
   env->inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   env->inst.base.client_visible = true;
   list_inithead(&env->inst.debug_utils.callbacks);
   mtx_init(&env->inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&env->inst.debug_report.callbacks);
   mtx_init(&env->inst.debug_report.callbacks_mutex, mtx_plain);
   env->pdev.vk.instance = &env->inst;
   env->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env->dev.vk.base.device = &env->dev.vk;
   env->dev.vk.physical = &env->pdev.vk;
   env->dev.vk.alloc = *vk_default_allocator();
   list_inithead(&env->dev.vk.queues);
   env->dev.dev.fd = -1;
   env->dev.dev.chip = chip;
   env->dev.host_qreset_enabled = true;
}

static void
query_test_env_fini(struct query_test_env *env)
{
   mtx_destroy(&env->inst.debug_report.callbacks_mutex);
   mtx_destroy(&env->inst.debug_utils.callbacks_mutex);
}

static void
check_results_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query XFB pool (2 u64 reports per query): 8B avail + 32B reports = 40B. */
   alignas(8) uint8_t pool_mem[64];
   memset(pool_mem, 0, sizeof(pool_mem));
   uint32_t *avail = (uint32_t *)pool_mem;
   avail[0] = 1;
   avail[1] = 1;
   uint64_t *reports = (uint64_t *)(pool_mem + 8);
   reports[0] = 11;
   reports[1] = 22;
   reports[2] = 33;
   reports[3] = 44;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   pool.vk.query_count = 2;
   pool.query_start = 8;
   pool.query_stride = 16;
   pool.bo_map = pool_mem;

   /* Valid read of both queries succeeds and returns expected values. */
   uint64_t ok_out[4] = {0};
   assert(hk_GetQueryPoolResults(
             hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
             0, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT) ==
          VK_SUCCESS);
   assert(ok_out[0] == 11 && ok_out[1] == 22 &&
          ok_out[2] == 33 && ok_out[3] == 44);

   /* Undersized dataSize (< 16-byte tuple) must fail without overwriting tail. */
   uint8_t small_out[32];
   memset(small_out, 0xaa, sizeof(small_out));
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 8, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xaa);

   /* Stride pushing second query past dataSize (and 64-bit stride wraparound). */
   memset(small_out, 0xbb, sizeof(small_out));
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, 24, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xbb);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, sizeof(small_out), small_out, (UINT64_MAX / 2) + 8,
      VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Out-of-bounds query range and 32-bit firstQuery + queryCount wraparound. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      2, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      UINT32_MAX, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* NULL pData with nonzero queryCount must fail cleanly instead of crashing. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 16, NULL, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Unmapped pool (bo_map == NULL) must fail cleanly instead of deref NULL. */
   pool.bo_map = NULL;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   query_test_env_fini(&env);
}

static void
check_reset_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query timestamp pool: 16B reports followed by 16B canary. */
   alignas(8) uint8_t pool_mem[32];
   memset(pool_mem, 0xcc, sizeof(pool_mem));

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = pool_mem;

   /* Out-of-bounds and wrapping resets must be rejected without touching canaries. */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 2, 1);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 1, 2);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), UINT32_MAX, 2);
   for (unsigned i = 0; i < sizeof(pool_mem); ++i)
      assert(pool_mem[i] == 0xcc);

   /* Valid reset updates only [0, 16) and preserves canary [16, 32). */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 0, 2);
   for (unsigned i = 0; i < 16; ++i)
      assert(pool_mem[i] == 0xff);
   for (unsigned i = 16; i < 32; ++i)
      assert(pool_mem[i] == 0xcc);

   query_test_env_fini(&env);
}

static void
check_begin_indexed_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   struct agx_va fake_va = {.addr = 0x100000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool xfb_pool;
   memset(&xfb_pool, 0, sizeof(xfb_pool));
   xfb_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   xfb_pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   xfb_pool.vk.query_count = 2;
   xfb_pool.query_start = 8;
   xfb_pool.query_stride = 16;
   xfb_pool.bo = &fake_bo;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   const uint64_t canary = UINT64_C(0xdeadbeefcafebabe);
   cmd->state.gfx.prims_generated_query[0] = canary;

   /* Stream index 4 is out of bounds for xfb_query[4] and would overwrite
    * prims_generated_query[0] immediately after it in hk_graphics_state. */
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 0, 0, 4);
   assert(cmd->state.gfx.prims_generated_query[0] == canary);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query index must also fail cleanly with command buffer error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 2, 0, 0);
   assert(cmd->state.gfx.xfb_query[0] == 0);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_copy_agx2_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* Unsupported queryType at creation must return an error, not UNREACHABLE(). */
   VkQueryPool bad_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo bad_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = (VkQueryType)999,
      .queryCount = 1,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&env.dev), &bad_ci, NULL,
                             &bad_pool) == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(bad_pool == VK_NULL_HANDLE);

   struct agx_va fake_va = {.addr = 0x200000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo = &fake_bo;

   struct hk_buffer dst_buf;
   memset(&dst_buf, 0, sizeof(dst_buf));
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 16;
   dst_buf.vk.device_address = 0x300000;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;

   /* Destination span (dstOffset=8 + 2*8 = 24 > 16) on AGX2 must set cmd error
    * before touching any control stream. */
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 0, 2,
                              hk_buffer_to_handle(&dst_buf), 8, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query range on AGX2 copy must set cmd error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 2, 1,
                              hk_buffer_to_handle(&dst_buf), 0, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds AGX2 GPU reset must set cmd error before acquiring a CS. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdResetQueryPool(hk_cmd_buffer_to_handle(cmd),
                        hk_query_pool_to_handle(&pool), 2, 1);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_victim_not_ready_for_chip(enum agx_chip chip)
{
   struct query_test_env env;
   query_test_env_init(&env, chip);

   uint64_t slot = LIBAGX_QUERY_UNAVAILABLE;
   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 1;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = &slot;

   /* On HAL300 (M5 and G18G) with all queues idle, an unavailable query fails
    * as a recovery victim (*never = true). Without VK_QUERY_RESULT_PARTIAL_BIT,
    * vkGetQueryPoolResults must return VK_NOT_READY, not VK_SUCCESS. */
   uint64_t out[2] = {0x5555555555555555ull, 0x5555555555555555ull};
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out[0] == 0 && out[1] == 0);

   /* With VK_QUERY_RESULT_PARTIAL_BIT explicitly requested, VK_SUCCESS is kept. */
   out[0] = out[1] = 0x5555555555555555ull;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_PARTIAL_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_SUCCESS);
   assert(out[0] == 0 && out[1] == 0);

   /* Multi-query range: query 0 is a recovery victim (status = VK_NOT_READY),
    * followed by query 1 which waits via oq_submit / wait_for_available and
    * becomes ready (available = true). Loop-accumulated VK_NOT_READY must not
    * be overwritten by VK_SUCCESS from query 1's wait path. */
   uint64_t slots[2] = {LIBAGX_QUERY_UNAVAILABLE, 0x1234ull};
   struct hk_oq_submit oq_sub[2] = {0};
   struct hk_query_pool pool2;
   memset(&pool2, 0, sizeof(pool2));
   pool2.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool2.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool2.vk.query_count = 2;
   pool2.query_start = 0;
   pool2.query_stride = 8;
   pool2.bo_map = slots;
   pool2.oq_submit = oq_sub;

   uint64_t out2[4] = {0x55, 0x55, 0x55, 0x55};
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool2), 0, 2,
      sizeof(out2), out2, sizeof(uint64_t) * 2,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out2[0] == 0 && out2[1] == 0);
   assert(out2[2] == 0x1234ull && out2[3] == 1);

   query_test_env_fini(&env);
}

static void
check_victim_not_ready(void)
{
   check_victim_not_ready_for_chip(AGX_CHIP_G17S);
   check_victim_not_ready_for_chip(AGX_CHIP_G18G);
}

static void
init_pure_ts_qreset_cmd(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_device *dev, struct hk_query_pool *pool,
                        uint32_t first_query, uint32_t query_count)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);

   init_cdm_cs(cs);
   cs->cmd = cmd;
   cs->sync.kind = HK_SYNC_QRESET;
   cs->query_access = true;
   cs->stats.cmds = 1;
   cs->stats.calls = 0;
   cs->stats.query_reset_dispatches = 1;
   cs->stats.query_reset_queries = query_count;
   list_addtail(&cs->node, &cmd->control_streams);

   cmd->sync.has_gpu_query_reset = true;
   cmd->ts_qreset_inline[0] = (struct hk_ts_query_reset){
      .pool = pool,
      .first_query = first_query,
      .query_count = query_count,
   };
   cmd->ts_qreset_inline_count = 1;
}

static VkResult
mock_sync_init(struct vk_device *vk, struct vk_sync *sync,
               uint64_t initial_value)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      mock_syncobj_points[so->syncobj] = initial_value;
   else
      mock_syncobj_binary_signalled[so->syncobj] = initial_value != 0;
   return VK_SUCCESS;
}

static VkResult
mock_sync_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      mock_syncobj_points[so->syncobj] = value;
   else
      mock_syncobj_binary_signalled[so->syncobj] = true;
   return VK_SUCCESS;
}

static VkResult
mock_sync_reset(struct vk_device *vk, struct vk_sync *sync)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   mock_syncobj_binary_signalled[so->syncobj] = false;
   return VK_SUCCESS;
}

static void
check_host_qreset_elision(void)
{
   static const struct vk_sync_type base_sync_type = {
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_WAIT_ANY,
      .init = mock_sync_init,
      .finish = vk_drm_syncobj_finish,
      .signal = mock_sync_signal,
      .reset = mock_sync_reset,
   };

   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17S);
   env.dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.pdev.syncobj_base_type = base_sync_type;
   env.pdev.syncobj_sync_type = base_sync_type;
   hk_gpu_waits_wrap_type(&env.pdev.syncobj_sync_type,
                          &env.pdev.syncobj_base_type);
   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);

   reset_mock_syncobj();
   struct hk_queue q1, q2;
   init_fake_queue(&q1, 1, 10);
   q1.drm.timeline_value = 15;
   q1.drm.empty_wait_syncobj = 3;
   init_fake_queue(&q2, 2, 20);
   q2.drm.timeline_value = 25;
   q2.drm.empty_wait_syncobj = 4;
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;

   alignas(8) uint64_t ts_slots[4] = {0x1111, 0x2222, 0x3333, 0x4444};
   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = 4;
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 42;
   ts_pool.bo_map = ts_slots;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   struct hk_cs cs;
   init_pure_ts_qreset_cmd(cmd, &cs, &env.dev, &ts_pool, 1, 2);
   assert(hk_cmd_is_pure_ts_qreset(cmd));

   /* 1. Idle pool, no waits -> host-zeroes [1..3) and elides GPU kick. */
   struct vk_command_buffer *cbs[1] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   unsigned elided = 0;
   bool untouched = true;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1 && !untouched);
   assert(ts_slots[0] == 0x1111);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[3] == 0x4444);

   /* 2. Pending GPU timestamp write on same range -> falls back to GPU (WAW). */
   ts_slots[1] = 0xaaaa;
   ts_slots[2] = 0xbbbb;
   struct hk_cs stamp_prod;
   init_cdm_cs(&stamp_prod);
   stamp_prod.timestamp.end = (struct agx_timestamp_req){
      .handle = 42,
      .offset_B = 2 * sizeof(uint64_t),
   };
   hk_query_stamps_note_cs(&env.dev, &q2, 22, &stamp_prod);

   enum hk_host_qreset_conflict reason = HK_HOST_QRESET_OK;
   assert(hk_query_stamps_host_reset_conflict(
      &env.dev, cmd->ts_qreset_inline, 1, &reason));
   assert(reason == HK_HOST_QRESET_CONFLICT_STAMP);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xaaaa && ts_slots[2] == 0xbbbb);

   /* Disjoint timestamp reset [0..1) on same pool still elides cleanly. */
   struct hk_cmd_buffer *cmd0 = calloc(1, sizeof(*cmd0));
   assert(cmd0);
   struct hk_cs cs0;
   init_pure_ts_qreset_cmd(cmd0, &cs0, &env.dev, &ts_pool, 0, 1);
   struct vk_command_buffer *cbs0[1] = {&cmd0->vk};
   struct vk_queue_submit submit0 = {
      .command_buffer_count = 1,
      .command_buffers = cbs0,
   };
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[1] == 0xaaaa && ts_slots[2] == 0xbbbb);

   /* Once q2 retires point 22 (via drmSyncobjQuery), [1..3) elides again. */
   mock_syncobj_points[2] = 22;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* 3. Pending GPU copy reading same range -> falls back to GPU (WAR). */
   ts_slots[1] = 0xcccc;
   ts_slots[2] = 0xdddd;
   struct hk_cs copy_cs;
   init_cdm_cs(&copy_cs);
   copy_cs.query_access = true;
   hk_cs_note_query_range(&copy_cs, 42, 1 * sizeof(uint64_t), sizeof(uint64_t));
   hk_query_stamps_note_cs(&env.dev, &q1, 14, &copy_cs);
   util_dynarray_fini(&copy_cs.query_access_ranges);

   reason = HK_HOST_QRESET_OK;
   assert(hk_query_stamps_host_reset_conflict(
      &env.dev, cmd->ts_qreset_inline, 1, &reason));
   assert(reason == HK_HOST_QRESET_CONFLICT_GPU_ACCESS);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q2, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcccc && ts_slots[2] == 0xdddd);

   /* Disjoint range [3..4) is not blocked by GPU copy of [1..2). */
   struct hk_cs cs3;
   init_pure_ts_qreset_cmd(cmd0, &cs3, &env.dev, &ts_pool, 3, 1);
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q2, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[3] == LIBAGX_QUERY_UNAVAILABLE);

   /* Untracked GPU query access fails closed until its queue point retires. */
   mock_syncobj_points[1] = 14;
   struct hk_cs untracked_cs;
   init_cdm_cs(&untracked_cs);
   untracked_cs.query_access = true;
   untracked_cs.query_access_untracked = true;
   hk_query_stamps_note_cs(&env.dev, &q1, 15, &untracked_cs);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcccc);

   mock_syncobj_points[1] = 15;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* 4. Pending wait semaphores -> falls back to GPU reset. */
   struct vk_drm_syncobj bin_wait = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 50,
   };
   struct vk_drm_syncobj tl_wait = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 51,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &bin_wait.base, 0) ==
          VK_SUCCESS);
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &tl_wait.base, 0) ==
          VK_SUCCESS);
   struct vk_sync_wait waits[2] = {
      {.sync = &bin_wait.base, .wait_value = 0},
      {.sync = &tl_wait.base, .wait_value = 7},
   };
   submit.wait_count = 1;
   submit.waits = &waits[0];
   ts_slots[1] = 0x5555;
   mock_syncobj_binary_signalled[50] = false;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);

   /* Timeline wait below wait_value (never GPU-submitted) -> falls back. */
   submit.waits = &waits[1];
   mock_syncobj_points[51] = 6;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);

   /* Earlier empty_wait_external_point pending on queue -> falls back. */
   submit.wait_count = 0;
   submit.waits = NULL;
   q1.drm.empty_wait_point = 3;
   q1.drm.empty_wait_external_point = 3;
   mock_syncobj_points[3] = 2;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);
   mock_syncobj_points[3] = 3;

   /* Earlier external_wait_point pending on queue -> falls back until retired. */
   q1.drm.external_wait_point = 16;
   mock_syncobj_points[1] = 15;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);
   mock_syncobj_points[1] = 16;

   /* Both waits already signalled on host -> elides cleanly. */
   mock_syncobj_binary_signalled[50] = true;
   mock_syncobj_points[51] = 7;
   submit.wait_count = 2;
   submit.waits = waits;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE);
   /* Drain mock empty_wait_point created by queue_submit_empty(). */
   mock_syncobj_points[3] = q1.drm.empty_wait_point;
   submit.wait_count = 0;
   submit.waits = NULL;

   /* 5. Non-timestamp query pools (occlusion, pipeline-stats) & mixed CBs ->
    * fall back to GPU reset. */
   struct hk_query_pool oq_pool = ts_pool;
   oq_pool.vk.query_type = VK_QUERY_TYPE_OCCLUSION;
   struct hk_cs oq_cs;
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &oq_pool, 0, 1);
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);

   struct hk_query_pool ps_pool = ts_pool;
   ps_pool.vk.query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS;
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &ps_pool, 0, 1);
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));

   /* Mixed CBs (attached timestamp, barrier tail, events, user dispatch). */
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &ts_pool, 0, 1);
   cmd0->sync.att_barrier_vdm = &oq_cs;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   cmd0->sync.att_barrier_vdm = NULL;
   oq_cs.timestamp.end.handle = 42;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   oq_cs.timestamp.end.handle = 0;
   cmd0->sync.req[0][HK_SYNC_CDM].prior = HK_SYNC_COMPUTE;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   cmd0->sync.req[0][HK_SYNC_CDM].prior = 0;
   cmd0->state.uses_events = true;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   cmd0->state.uses_events = false;
   oq_cs.stats.calls = 1;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));

   /* 6. Submit with signal semaphore and VkFence (binary + timeline) ->
    * host-zeroes and forwards queue->drm.syncobj@timeline_value to both. */
   struct vk_drm_syncobj sig_fence = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 60,
   };
   struct vk_drm_syncobj sig_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 61,
   };
   struct vk_sync_signal signals[2] = {
      {.sync = &sig_fence.base, .signal_value = 0},
      {.sync = &sig_tl.base, .signal_value = 99},
   };
   submit.signal_count = 2;
   submit.signals = signals;
   ts_slots[1] = 0x7777;
   ts_slots[2] = 0x8888;
   mock_transfer_count = 0;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   assert(mock_transfer_count == 2);
   assert(mock_transfers[0].dst_handle == 60 &&
          mock_transfers[0].dst_point == 0 &&
          mock_transfers[0].src_handle == q1.drm.syncobj &&
          mock_transfers[0].src_point == q1.drm.timeline_value);
   assert(mock_transfers[1].dst_handle == 61 &&
          mock_transfers[1].dst_point == 99 &&
          mock_transfers[1].src_handle == q1.drm.syncobj &&
          mock_transfers[1].src_point == q1.drm.timeline_value);

   /* 7. Leading-prefix elision in a multi-CB submission: [reset, compute]
    * elides prefix=1 (host-zeroes without signalling prematurely so remaining
    * compute CB still runs and carries signals), while [compute, reset] never
    * elides the trailing reset ahead of the compute CB. */
   struct hk_cmd_buffer *comp_cmd = calloc(1, sizeof(*comp_cmd));
   assert(comp_cmd);
   struct hk_cs comp_cs;
   init_pure_ts_qreset_cmd(comp_cmd, &comp_cs, &env.dev, &ts_pool, 0, 1);
   comp_cs.sync.kind = HK_SYNC_COMPUTE;
   comp_cs.stats.calls = 1;
   comp_cmd->ts_qreset_inline_count = 0;
   assert(!hk_cmd_is_pure_ts_qreset(comp_cmd));

   struct vk_command_buffer *prefix_cbs[2] = {&cmd->vk, &comp_cmd->vk};
   struct vk_queue_submit prefix_submit = {
      .command_buffer_count = 2,
      .command_buffers = prefix_cbs,
      .signal_count = 2,
      .signals = signals,
   };
   ts_slots[1] = 0x9999;
   ts_slots[2] = 0x8888;
   mock_transfer_count = 0;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   /* Signals must NOT be forwarded when trailing CBs remain for GPU submit. */
   assert(mock_transfer_count == 0);

   struct vk_command_buffer *trailing_cbs[2] = {&comp_cmd->vk, &cmd->vk};
   struct vk_queue_submit trailing_submit = {
      .command_buffer_count = 2,
      .command_buffers = trailing_cbs,
   };
   ts_slots[1] = 0x1234;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &trailing_submit,
                                         &elided, &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x1234);

   /* 8. Pending GPU-submitted device-internal timeline wait (same-queue AND
    * cross-queue) elides on an idle range while still blocking on WAW/WAR
    * conflicts, host signals, tainted signals, shared syncs, and uses_events. */
   struct vk_drm_syncobj gpu_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 70,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &gpu_tl.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_points[70] = 0;

   /* Pure GPU submit on q1 signals (gpu_tl, 10). */
   struct vk_sync_signal gpu_tl_sig = {.sync = &gpu_tl.base, .signal_value = 10};
   uint64_t tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           17);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 10));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 11));

   /* Second queue q2 also signals (gpu_tl, 12): single-queue ordinal lowering
    * disqualifies it (foreign), yet multi-queue GPU provenance stays valid. */
   gpu_tl_sig.signal_value = 12;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q2, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_PURE_GPU_INTERNAL, 26);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 12));

   /* Leading-prefix [reset, compute] waiting on pending (gpu_tl, 12) elides! */
   struct vk_sync_wait gpu_tl_wait = {.sync = &gpu_tl.base, .wait_value = 12};
   prefix_submit.wait_count = 1;
   prefix_submit.waits = &gpu_tl_wait;
   ts_slots[1] = 0xfeed;
   ts_slots[2] = 0xbeef;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* Same pending (gpu_tl, 12) wait when q2 has an in-flight stamp write on
    * [1..3) MUST still fall back (WAW safe!). */
   ts_slots[1] = 0xcafe;
   ts_slots[2] = 0xbabe;
   hk_query_stamps_note_cs(&env.dev, &q2, 26, &stamp_prod);
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe && ts_slots[2] == 0xbabe);
   mock_syncobj_points[2] = 26;

   /* In-flight uses_events untracked access blocks host-zero until retired. */
   hk_query_stamps_note_untracked_access(&env.dev, &q2, 27);
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe);
   mock_syncobj_points[2] = 27;

   /* Host vkSignalSemaphore clears prior gpu_only_value (unsignalled 14 fails),
    * while a later pure GPU signal of 15 recovers cleanly on the same timeline
    * (and unsignalled 16 still fails). */
   assert(env.pdev.syncobj_sync_type.signal(&env.dev.vk, &gpu_tl.base, 13) ==
          VK_SUCCESS);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 12));
   gpu_tl_wait.wait_value = 14;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe);

   gpu_tl_sig.signal_value = 15;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           18);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 15));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 16));
   gpu_tl_wait.wait_value = 15;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* Transient taint via hk_gpu_waits_taint_signals (external wait in causal
    * cone at point 5) blocks both 5 and a later pure GPU signal 6 while
    * point 5 is still pending, then recovers once point 5 retires on host. */
   struct vk_drm_syncobj tainted_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 71,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &tainted_tl.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_points[71] = 0;
   struct vk_sync_signal tainted_sig = {
      .sync = &tainted_tl.base,
      .signal_value = 5,
   };
   hk_gpu_waits_taint_signals(&env.dev, 1, &tainted_sig);
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &tainted_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &tainted_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 19);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 5));

   tainted_sig.signal_value = 6;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &tainted_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &tainted_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           20);
   /* Still blocked while external-wait point 5 hasn't retired on host. */
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 6));
   /* Once point 5 reaches host, pure GPU signal 6 is cleanly accepted! */
   mock_syncobj_points[71] = 5;
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 6));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 7));

   /* Shared timeline never counts as device-internal GPU-submitted. */
   struct vk_drm_syncobj shared_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHARED},
      .syncobj = 72,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &shared_tl.base, 0) ==
          VK_SUCCESS);
   struct vk_sync_signal shared_sig = {
      .sync = &shared_tl.base,
      .signal_value = 5,
   };
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &shared_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &shared_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           20);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &shared_tl.base, 5));

   /* Pure GPU-submitted binary semaphore wait also elides on idle pool. */
   struct vk_drm_syncobj gpu_bin = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 73,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &gpu_bin.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_binary_signalled[73] = false;
   struct vk_sync_signal gpu_bin_sig = {.sync = &gpu_bin.base, .signal_value = 0};
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_bin_sig);
   hk_gpu_waits_end_submit(&env.dev, &q2, tok, 1, &gpu_bin_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           28);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_bin.base, 0));
   struct vk_sync_wait gpu_bin_wait = {.sync = &gpu_bin.base, .wait_value = 0};
   prefix_submit.waits = &gpu_bin_wait;
   ts_slots[1] = 0x4242;
   ts_slots[2] = 0x4343;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   free(comp_cmd);
   free(cmd0);
   free(cmd);
   hk_gpu_waits_finish(&env.dev);
   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

static struct hk_cmd_buffer *
alloc_test_cmdbuf(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   return cmd;
}

static void
check_pre_gfx_no_forward_wait(void)
{
   struct hk_device dev = {0};

   /* 1. No prior render: kept in-pass barrier leaves gfx in pass_req, and
    *    pre_gfx (seq = gfx - 1) must not record a forward wait on gfx. */
   {
      struct hk_cmd_buffer *cb_pre = alloc_test_cmdbuf(&dev);
      cb_pre->sync.next_seq = 4;
      hk_sync_begin_rendering(cb_pre, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb_pre;
      list_addtail(&gfx_cs.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb_pre, &gfx_cs, &cb_pre->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);
      assert(!gfx_cs.m5_ordered);

      /* Kept in-pass barrier puts gfx (seq 6) into pass_req[HK_SYNC_GFX]. */
      hk_sync_pass_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      /* Subsequent draw opens pre_gfx (seq = gfx->sync.seq - 1 = 5). */
      struct hk_cs pre_cs;
      init_cdm_cs(&pre_cs);
      pre_cs.cmd = cb_pre;
      list_addtail(&pre_cs.node, &gfx_cs.node);
      cb_pre->current_cs.pre_gfx = &pre_cs;
      hk_sync_stream_created(cb_pre, &pre_cs, &cb_pre->current_cs.pre_gfx,
                             true);
      assert(pre_cs.sync.seq == 5);
      /* pre_gfx (seq 5) must not wait on gfx (seq 6). */
      assert(pre_cs.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre_cs.sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      /* gfx (seq 6) waits on pre_gfx (seq 5). */
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre_cs);
      free(cb_pre);
   }

   /* 2. Prior render before this pass: clamping drops only the impossible
    *    forward wait on gfx (seq 6) and preserves the dependency on the
    *    latest VDM stream strictly before pre_gfx (prev_gfx, seq 2). */
   {
      struct hk_cmd_buffer *cb_pre = alloc_test_cmdbuf(&dev);
      hk_sync_begin_rendering(cb_pre, false);

      struct hk_cs prev_gfx;
      init_vdm_cs(&prev_gfx);
      prev_gfx.cmd = cb_pre;
      list_addtail(&prev_gfx.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &prev_gfx;
      hk_sync_stream_created(cb_pre, &prev_gfx, &cb_pre->current_cs.gfx,
                             false);
      assert(prev_gfx.sync.seq == 2);
      cb_pre->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb_pre, false);

      hk_sync_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      hk_sync_begin_rendering(cb_pre, false);
      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb_pre;
      list_addtail(&gfx_cs.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb_pre, &gfx_cs, &cb_pre->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 4);
      assert(!gfx_cs.m5_ordered);

      hk_sync_pass_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cs pre_cs;
      init_cdm_cs(&pre_cs);
      pre_cs.cmd = cb_pre;
      list_addtail(&pre_cs.node, &gfx_cs.node);
      cb_pre->current_cs.pre_gfx = &pre_cs;
      hk_sync_stream_created(cb_pre, &pre_cs, &cb_pre->current_cs.pre_gfx,
                             true);
      assert(pre_cs.sync.seq == 3);
      assert(pre_cs.sync.dep[HK_SYNC_VDM].cut == &prev_gfx);
      assert(pre_cs.sync.dep_ta[HK_SYNC_VDM].cut == &prev_gfx);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre_cs);
      free(cb_pre);
   }
}

static void
check_pre_gfx_rotated_order(void)
{
   struct hk_device dev = {0};

   /* 1. Rotated pre_gfx streams for the same non-m5_ordered render share
    *    sync.seq and are ordered by sync.pre_seq. A dependency recorded on
    *    pre1 via hk_sync_after_stream() must be retained by pre2 while still
    *    clamping the forward wait on gfx. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);
      cb->sync.next_seq = 4;
      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);
      assert(!gfx_cs.m5_ordered);

      hk_sync_pass_barrier(cb, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 5 && pre1.sync.pre_seq == 1);
      assert(pre1.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre1);

      hk_sync_after_stream(cb, &pre1, HK_SYNC_GFX);

      /* Rotate pre_gfx (e.g. g18_dispatch_sealed) for the same render. */
      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 5 && pre2.sync.pre_seq == 2);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep_ta[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre2.sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre2);
      free(cb);
   }

   /* 2. latest_before() and st->internal clamping compare (sync.seq, pre_seq):
    *    clamping a later CDM cut falls back to the latest earlier pre_gfx
    *    (pre2, not pre1 or an earlier CDM stream), and an st->internal cut on
    *    an earlier pre_gfx is preserved without mutating st->internal. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);

      struct hk_cs early_cdm;
      init_cdm_cs(&early_cdm);
      early_cdm.cmd = cb;
      list_addtail(&early_cdm.node, &cb->control_streams);
      cb->current_cs.cs = &early_cdm;
      hk_sync_stream_created(cb, &early_cdm, &cb->current_cs.cs, true);
      assert(early_cdm.sync.seq == 1);
      cb->current_cs.cs = NULL;

      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 3);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 2 && pre1.sync.pre_seq == 1);

      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 2 && pre2.sync.pre_seq == 2);

      struct hk_cs post_cs;
      init_cdm_cs(&post_cs);
      post_cs.cmd = cb;
      list_addtail(&post_cs.node, &cb->control_streams);
      cb->current_cs.post_gfx = &post_cs;
      hk_sync_stream_created(cb, &post_cs, &cb->current_cs.post_gfx, true);
      assert(post_cs.sync.seq == 4);

      cb->sync.internal_active = true;
      cb->sync.internal[HK_SYNC_VDM].cut = &gfx_cs;
      cb->sync.internal[HK_SYNC_CDM].cut = &post_cs;

      struct hk_cs pre3;
      init_cdm_cs(&pre3);
      pre3.cmd = cb;
      list_addtail(&pre3.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre3;
      hk_sync_stream_created(cb, &pre3, &cb->current_cs.pre_gfx, true);
      assert(pre3.sync.seq == 2 && pre3.sync.pre_seq == 3);
      assert(pre3.sync.dep[HK_SYNC_CDM].cut == &pre2);
      assert(pre3.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(cb->sync.internal[HK_SYNC_CDM].cut == &post_cs);
      assert(cb->sync.internal[HK_SYNC_VDM].cut == &gfx_cs);

      cb->sync.internal[HK_SYNC_CDM].cut = &pre2;

      struct hk_cs pre4;
      init_cdm_cs(&pre4);
      pre4.cmd = cb;
      list_addtail(&pre4.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre4;
      hk_sync_stream_created(cb, &pre4, &cb->current_cs.pre_gfx, true);
      assert(pre4.sync.seq == 2 && pre4.sync.pre_seq == 4);
      assert(pre4.sync.dep[HK_SYNC_CDM].cut == &pre2);
      assert(pre4.sync.dep[HK_SYNC_VDM].cut == NULL);
      free(cb);
   }

   /* 3. hk_sync_order_xfer() compares (sync.seq, pre_seq): an earlier pre_gfx
    *    orders a later pre_gfx on the same render, while a later pre_gfx does
    *    not create a forward wait on an earlier one. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);
      cb->sync.next_seq = 4;
      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 5 && pre1.sync.pre_seq == 1);

      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 5 && pre2.sync.pre_seq == 2);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == NULL);

      hk_sync_order_xfer(cb, &pre1);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep_ta[HK_SYNC_CDM].cut == &pre1);

      cb->current_cs.pre_gfx = &pre1;
      hk_sync_order_xfer(cb, &pre2);
      assert(pre1.sync.dep[HK_SYNC_CDM].cut == NULL);
      assert(pre1.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      free(cb);
   }
}

static void
init_qcopy_test_cs(struct hk_cs *cs, struct hk_cmd_buffer *cmd,
                   uint32_t pool_handle, uint32_t start_B, uint32_t size_B,
                   uint64_t dst_va, uint64_t dst_size, bool dst_gpu_readable)
{
   init_cdm_cs(cs);
   hk_drm_attachment_set_init(&cs->compute_attachments);
   cs->cmd = cmd;
   cs->sync.kind = HK_SYNC_ALL;
   cs->stats.cmds = 1;
   cs->stats.query_copy_dispatches = 1;
   cs->query_access = true;
   cs->query_copy_dst_gpu_readable = dst_gpu_readable;
   if (pool_handle)
      hk_cs_note_query_range(cs, pool_handle, start_B, size_B);
   if (dst_size)
      hk_drm_attachment_set_add(&cs->compute_attachments, dst_va, dst_size);
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
init_host_qcopy_test_cs(struct hk_cs *cs, struct hk_cmd_buffer *cmd,
                        const struct hk_host_qcopy_op *op, uint32_t alias_gen,
                        bool dst_gpu_readable)
{
   init_qcopy_test_cs(cs, cmd, op->pool_handle, (uint32_t)op->pool_offset,
                      (uint32_t)(op->query_count * op->pool_stride), op->dst_va,
                      op->dst_size, dst_gpu_readable);
   cs->query_copy_alias_gen_valid = !dst_gpu_readable;
   cs->query_copy_alias_gen = alias_gen;
   cs->host_qcopies = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&cs->host_qcopies, *op);
}

/* Fail each scratch allocation in turn, without affecting worker threads. */
static _Thread_local unsigned fail_realloc;
void *__real_realloc(void *ptr, size_t size);
void *__wrap_realloc(void *ptr, size_t size);

void *
__wrap_realloc(void *ptr, size_t size)
{
   if (fail_realloc && --fail_realloc == 0)
      return NULL;
   return __real_realloc(ptr, size);
}

static void
check_large_host_qcopy(struct hk_device *dev, const struct hk_host_qcopy_op *op)
{
   enum { count = 130, copy = 127 };
   struct hk_cmd_buffer *cmd = alloc_test_cmdbuf(dev);
   struct hk_cs *cs = calloc(count, sizeof(*cs));
   assert(cs);
   for (unsigned i = 0; i < count; ++i) {
      if (i == copy) {
         init_host_qcopy_test_cs(&cs[i], cmd, op, 5, false);
      } else {
         init_cdm_cs(&cs[i]);
         list_addtail(&cs[i].node, &cmd->control_streams);
      }
      cmd->sync.kind_override = i == copy ? HK_SYNC_ALL : HK_SYNC_COMPUTE;
      hk_sync_stream_created(cmd, &cs[i], &cmd->current_cs.cs, true);
      if (i)
         cs[i].sync.dep[HK_SYNC_CDM].cut = &cs[i - 1];
   }

   struct hk_queue q = {0};
   q.sync.exact_prior = true;
   fail_realloc = 1;
   assert(!hk_sync_prepare_host_qcopies(&q, count, count));
   assert(!fail_realloc && !q.qcopy_remap.data && !q.sync_resolved.data);
   fail_realloc = 2;
   assert(!hk_sync_prepare_host_qcopies(&q, count, count));
   assert(!fail_realloc && q.qcopy_remap.data && !q.sync_resolved.data);
   assert(!q.sync.submitted[HK_SYNC_CDM]);

   /* Failed preflight leaves the full GPU path usable, with the copy in
    * the prefix. A later successful submit must remove exactly one slot. */
   assert(hk_sync_resolve_submit(&q, &cmd, 1, false, false, 0, NULL));
   assert(q.sync.submitted[HK_SYNC_CDM] == count);
   assert(cs[copy + 1].sync.resolved.barrier[HK_SYNC_CDM] == copy + 1);
   assert(cs[count - 1].sync.resolved.barrier[HK_SYNC_CDM] == count - 1);

   assert(hk_sync_prepare_host_qcopies(&q, count, count));
   bool mask[count], raised;
   unsigned ops;
   const unsigned stripped =
      hk_host_qcopy_select_streams(&cmd, 1, 5, mask, count, &ops);
   assert(stripped == 1 && mask[copy] && ops == 1);
   uint32_t cdm = count;
   assert(hk_sync_resolve_host_qcopies(&q, &cmd, 1, false, false, 0, &cdm,
                                       count, mask, stripped, &raised));
   const struct hk_sync_resolved *res = q.sync_resolved.data;
   assert(cdm == count - stripped);
   assert(q.sync.submitted[HK_SYNC_CDM] == count + cdm);
   assert(!res[copy].index && res[count - 1].index == cdm);
   assert(res[copy + 1].barrier[HK_SYNC_CDM] == copy);
   assert(res[count - 1].barrier[HK_SYNC_CDM] == cdm - 1);
   util_dynarray_fini(&q.sync_resolved);
   util_dynarray_fini(&q.qcopy_remap);
   util_dynarray_fini(&cs[copy].query_access_ranges);
   util_dynarray_fini(&cs[copy].host_qcopies);
   util_dynarray_fini(&cs[copy].qcopy_dst_writes);
   free(cs);
   free(cmd);
}

static void
check_host_qcopy(void)
{
   /* 1. Device/env eligibility: works on native AGX3 (G15/G16/G17P) and M5
    * (G17G/S/C/D) regardless of COMPUTE_MULTI_CHANNEL; respects
    * HK_HOST_QCOPY=0, AGX_DBG_SYNC, is_virtio, and excludes AGX2 (G13/G14)
    * and HAL300 (G18G). */
   struct agx_device adev = {
      .chip = AGX_CHIP_G17P,
      .params.features = UINT64_C(0x3597a6809dc07),
      .params.max_commands_per_submission = 64,
   };
   assert(!(adev.params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL));
   assert(hk_queue_host_qcopy_supported(&adev));

   adev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   assert(hk_queue_host_qcopy_supported(&adev));

   adev.chip = AGX_CHIP_G16G;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G15S;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G17G;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G17S;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   assert(hk_queue_ts_alias_pack_supported(&adev, true));
   assert(!hk_queue_ts_alias_pack_supported(&adev, false));
   adev.chip = AGX_CHIP_G17C;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G17D;
   assert(hk_queue_host_qcopy_supported(&adev));

   adev.is_virtio = true;
   assert(!hk_queue_host_qcopy_supported(&adev));
   adev.is_virtio = false;

   adev.debug = AGX_DBG_SYNC;
   assert(!hk_queue_host_qcopy_supported(&adev));
   adev.debug = 0;

   adev.chip = AGX_CHIP_G13G;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G14G;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G18G;
   assert(hk_queue_host_qcopy_supported(&adev));
   adev.chip = AGX_CHIP_G17P;

   /* M5 precompiled query-copy dispatches populate cs->compute_resources; a
    * pure query-copy CDM stream must still qualify for host_qcopy offload. */
   {
      struct hk_cs m5_cs;
      memset(&m5_cs, 0, sizeof(m5_cs));
      m5_cs.type = HK_CS_CDM;
      m5_cs.query_access = true;
      m5_cs.stats.cmds = 1;
      m5_cs.stats.query_copy_dispatches = 1;
      m5_cs.query_copy_alias_gen_valid = true;
      m5_cs.query_copy_alias_gen = 1;
      m5_cs.host_qcopies = UTIL_DYNARRAY_INIT;
      m5_cs.compute_resources = UTIL_DYNARRAY_INIT;
      struct hk_host_qcopy_op dummy_op = {0};
      util_dynarray_append(&m5_cs.host_qcopies, dummy_op);
      struct drm_asahi_compute_program dummy_prog = {.threads = 32};
      util_dynarray_append(&m5_cs.compute_resources, dummy_prog);
      assert(hk_cs_has_only_host_qcopies(&m5_cs));
      assert(hk_cs_is_pure_host_qcopy(&m5_cs, 1));
      util_dynarray_fini(&m5_cs.host_qcopies);
      util_dynarray_fini(&m5_cs.compute_resources);
   }

   /* 2. Exact CPU formatting for 32-bit, 64-bit, WITH_AVAILABILITY_BIT,
    * unavailable slots (with/without PARTIAL_BIT), and custom strides. */
   alignas(8) uint64_t ts_pool[6] = {
      UINT64_C(0x1122334455667788),
      UINT64_C(0x99aabbccddeeff01),
      LIBAGX_QUERY_UNAVAILABLE,
      UINT64_C(0x00000001deadbeef),
      UINT64_C(0x00000002cafebabe),
      UINT64_C(0x0000000301020304),
   };

   /* 2a. 64-bit with custom stride (24 bytes): canary bytes in padding stay intact. */
   {
      alignas(8) uint8_t dst[24 * 3];
      memset(dst, 0xaa, sizeof(dst));
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 0,
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 0,
         .query_count = 3,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
         .dst_map = dst,
         .dst_stride = 24,
         .dst_va = 0x50000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1, NULL);

      uint64_t q0_val, q0_avail, q1_val, q1_avail, q2_val, q2_avail;
      memcpy(&q0_val, dst + 0, 8);
      memcpy(&q0_avail, dst + 8, 8);
      memcpy(&q1_val, dst + 24, 8);
      memcpy(&q1_avail, dst + 32, 8);
      memcpy(&q2_val, dst + 48, 8);
      memcpy(&q2_avail, dst + 56, 8);
      assert(q0_val == ts_pool[0] && q0_avail == 1);
      assert(q1_val == ts_pool[1] && q1_avail == 1);
      assert(q2_val == UINT64_C(0xaaaaaaaaaaaaaaaa) && q2_avail == 0);
      for (unsigned g = 0; g < 3; ++g) {
         for (unsigned b = 16; b < 24; ++b)
            assert(dst[g * 24 + b] == 0xaa);
      }
   }

   /* 2b. 32-bit with availability + custom 16-byte stride + PARTIAL_BIT. */
   {
      alignas(8) uint8_t dst[16 * 3];
      memset(dst, 0x55, sizeof(dst));
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 2 * sizeof(uint64_t),
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 2,
         .query_count = 3,
         .flags = VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                  VK_QUERY_RESULT_PARTIAL_BIT,
         .dst_map = dst,
         .dst_stride = 16,
         .dst_va = 0x51000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1, NULL);

      uint32_t v0, a0, v1, a1, v2, a2;
      memcpy(&v0, dst + 0, 4);
      memcpy(&a0, dst + 4, 4);
      memcpy(&v1, dst + 16, 4);
      memcpy(&a1, dst + 20, 4);
      memcpy(&v2, dst + 32, 4);
      memcpy(&a2, dst + 36, 4);
      assert(v0 == (uint32_t)LIBAGX_QUERY_UNAVAILABLE && a0 == 0);
      assert(v1 == 0xdeadbeefu && a1 == 1);
      assert(v2 == 0xcafebabeu && a2 == 1);
      for (unsigned g = 0; g < 3; ++g) {
         for (unsigned b = 8; b < 16; ++b)
            assert(dst[g * 16 + b] == 0x55);
      }
   }

   /* 2c. Plain 32-bit without availability (compact 4-byte stride). */
   {
      uint32_t dst[3] = {0, 0, 0};
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 3 * sizeof(uint64_t),
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 3,
         .query_count = 3,
         .flags = 0,
         .dst_map = dst,
         .dst_stride = sizeof(uint32_t),
         .dst_va = 0x52000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1, NULL);
      assert(dst[0] == 0xdeadbeefu && dst[1] == 0xcafebabeu &&
             dst[2] == 0x01020304u);
   }

   /* 3. Stream eligibility & same-submit hazard selection. */
   struct hk_device dev = {0};
   dev.dev = adev;
   dev.dev.fd = -1;
   dev.host_qcopy_enabled = true;

   alignas(8) uint64_t dummy_dst[8] = {0};
   struct hk_host_qcopy_op base_op = {
      .pool_map = ts_pool,
      .pool_offset = 16,
      .pool_stride = 8,
      .pool_handle = 7,
      .first_query = 2,
      .query_count = 2,
      .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
      .dst_map = dummy_dst,
      .dst_stride = 8,
      .dst_va = 0x60000,
      .dst_size = 16,
   };

   check_large_host_qcopy(&dev, &base_op);

   struct hk_cmd_buffer *cb_work = alloc_test_cmdbuf(&dev);
   struct hk_cs work_cs;
   init_cdm_cs(&work_cs);
   work_cs.cmd = cb_work;
   work_cs.sync.kind = HK_SYNC_COMPUTE;
   work_cs.stats.cmds = 1;
   work_cs.stats.calls = 1;
   work_cs.timestamp.end.handle = 7;
   work_cs.timestamp.end.offset_B = 16;
   list_addtail(&work_cs.node, &cb_work->control_streams);

   struct hk_cmd_buffer *cb_hcopy = alloc_test_cmdbuf(&dev);
   struct hk_cs hcopy_cs;
   init_host_qcopy_test_cs(&hcopy_cs, cb_hcopy, &base_op, 5, false);

   assert(hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 6));
   hcopy_cs.query_copy_dst_gpu_readable = true;
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   hcopy_cs.query_copy_dst_gpu_readable = false;
   hcopy_cs.stats.cmds = 2;
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   hcopy_cs.stats.cmds = 1;

   struct hk_cmd_buffer *cb_non_ts = alloc_test_cmdbuf(&dev);
   struct hk_cs non_ts_cs;
   init_qcopy_test_cs(&non_ts_cs, cb_non_ts, 0, 0, 0, 0x61000, 16, false);
   non_ts_cs.query_copy_alias_gen_valid = true;
   non_ts_cs.query_copy_alias_gen = 5;
   assert(!hk_cs_is_pure_host_qcopy(&non_ts_cs, 5));

   bool strip_mask[8];
   unsigned op_cnt = 0;
   struct hk_cmd_buffer *sub_tail[] = {cb_work, cb_hcopy};
   assert(hk_host_qcopy_select_streams(sub_tail, 2, 5, strip_mask, 2, &op_cnt) ==
          1);
   assert(!strip_mask[0] && strip_mask[1] && op_cnt == 1);

   struct hk_cmd_buffer *cb_after = alloc_test_cmdbuf(&dev);
   struct hk_cs after_cs;
   init_cdm_cs(&after_cs);
   after_cs.cmd = cb_after;
   after_cs.sync.kind = HK_SYNC_COMPUTE;
   after_cs.stats.cmds = 1;
   after_cs.stats.calls = 1;
   list_addtail(&after_cs.node, &cb_after->control_streams);

   struct hk_cmd_buffer *sub_mid[] = {cb_work, cb_hcopy, cb_after};
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   assert(!strip_mask[0] && strip_mask[1] && !strip_mask[2] && op_cnt == 1);

   uint8_t fb_reasons[8];
   after_cs.query_access = true;
   hk_cs_note_query_range(&after_cs, 7, 24, 8);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(!strip_mask[1] && op_cnt == 0 &&
          fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAR);
   util_dynarray_clear(&after_cs.query_access_ranges);
   hk_cs_note_query_range(&after_cs, 7, 32, 16);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 1);
   assert(strip_mask[1] && op_cnt == 1 &&
          fb_reasons[1] == HK_HOST_QCOPY_FB_NONE);
   util_dynarray_fini(&after_cs.query_access_ranges);
   after_cs.query_access = false;

   /* WAW / RAW dst range hazards (including raw-address wrapper reads). */
   after_cs.sync.kind = HK_SYNC_XFER;
   hk_drm_attachment_set_init(&after_cs.compute_attachments);
   after_cs.compute_attachments.complete = false;
   after_cs.compute_attachments.count = 0;
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 1);
   assert(strip_mask[1] && op_cnt == 1);

   hk_cs_note_qcopy_dst_write(&after_cs, 0x60008, 16);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   hk_cs_note_qcopy_dst_write(&after_cs, 0x70000, 16);
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   after_cs.qcopy_dst_write_untracked = true;
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   after_cs.qcopy_dst_write_untracked = false;

   after_cs.imm_writes = UTIL_DYNARRAY_INIT;
   struct libagx_imm_write imm_hit = {.address = 0x60004, .value = 1};
   util_dynarray_append(&after_cs.imm_writes, imm_hit);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   util_dynarray_clear(&after_cs.imm_writes);
   struct libagx_imm_write imm_miss = {.address = 0x70004, .value = 1};
   util_dynarray_append(&after_cs.imm_writes, imm_miss);
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   util_dynarray_fini(&after_cs.imm_writes);
   after_cs.sync.kind = HK_SYNC_COMPUTE;

   /* A graphics fallback for a raw-address upload reads the same VA as
    * the host copy writes. Exercise both selection and the conflict mask
    * used when waiting for a previously submitted copy. */
   {
      struct hk_cmd_buffer *upload = alloc_test_cmdbuf(&dev);
      struct hk_cmd_buffer *batch[] = {cb_hcopy, upload};
      struct hk_qcopy_dst_capture cap =
         hk_qcopy_dst_capture_begin(upload, true);
      struct hk_cs gfx;
      init_vdm_cs(&gfx);
      list_addtail(&gfx.node, &upload->control_streams);
      upload->current_cs.gfx = &gfx;
      upload->sync.kind_override = HK_SYNC_XFER;
      hk_sync_stream_created(upload, &gfx, &upload->current_cs.gfx, false);
      gfx.stats.cmds++;
      hk_qcopy_dst_capture_note(upload, &cap, base_op.dst_va + 8, 8, false);
      assert(hk_host_qcopy_select_streams_ex(
                batch, 2, 5, strip_mask, fb_reasons, 2, &op_cnt) == 0);
      assert(!strip_mask[0] && fb_reasons[0] == HK_HOST_QCOPY_FB_SAME_WAW);
      assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, &upload, 1,
                                             NULL, 0) ==
             HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE);

      util_dynarray_clear(&gfx.qcopy_dst_writes);
      cap = hk_qcopy_dst_capture_begin(upload, true);
      hk_qcopy_dst_capture_note(upload, &cap, base_op.dst_va, 8, false);
      assert(!gfx.qcopy_dst_writes.size);
      gfx.stats.cmds++;
      hk_qcopy_dst_capture_note(upload, &cap, base_op.dst_va + 16, 8, false);
      assert(!hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, &upload, 1));
      hk_qcopy_dst_capture_note(upload, &cap, base_op.dst_va, 8, false);
      assert(hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, &upload, 1));
      util_dynarray_fini(&gfx.qcopy_dst_writes);
      free(upload);
   }

   struct hk_cmd_buffer *cb_hcopy2 = alloc_test_cmdbuf(&dev);
   struct hk_cs hcopy2_cs;
   init_host_qcopy_test_cs(&hcopy2_cs, cb_hcopy2, &base_op, 5, false);
   hk_cs_note_qcopy_dst_write(&hcopy2_cs, base_op.dst_va, base_op.dst_size);
   struct hk_cmd_buffer *sub_two[] = {cb_work, cb_hcopy, cb_hcopy2};
   assert(hk_host_qcopy_select_streams(sub_two, 3, 5, strip_mask, 3, &op_cnt) ==
          2);
   assert(!strip_mask[0] && strip_mask[1] && strip_mask[2] && op_cnt == 2);

   cb_after->state.uses_events = true;
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          0);
   cb_after->state.uses_events = false;

   /* 4. Cross-submit conflict tracking (including raw-address read ranges). */
   struct hk_cmd_buffer *next_arr[] = {cb_after};
   assert(!hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, next_arr, 1));
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 6, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_ALIAS);
   cb_after->state.uses_events = true;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_EVENTS);
   cb_after->state.uses_events = false;
   after_cs.timestamp.start.handle = 7;
   after_cs.timestamp.start.offset_B = 16;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_WAR_TS);
   after_cs.timestamp.start.offset_B = 32;
   assert(!hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, next_arr, 1));
   after_cs.timestamp.start.handle = 0;
   after_cs.query_access = true;
   hk_cs_note_query_range(&after_cs, 7, 24, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_WAR_QA);
   util_dynarray_fini(&after_cs.query_access_ranges);
   after_cs.query_access = false;
   after_cs.sync.kind = HK_SYNC_XFER;
   hk_drm_attachment_set_init(&after_cs.compute_attachments);
   after_cs.compute_attachments.complete = false;
   after_cs.compute_attachments.count = 0;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == 0);
   hk_cs_note_qcopy_dst_write(&after_cs, 0x60000, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   hk_cs_note_qcopy_dst_write(&after_cs, 0x80000, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == 0);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   after_cs.qcopy_dst_write_untracked = true;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED);
   after_cs.qcopy_dst_write_untracked = false;
   after_cs.imm_writes = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&after_cs.imm_writes, imm_hit);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM);
   util_dynarray_fini(&after_cs.imm_writes);
   util_dynarray_fini(&after_cs.qcopy_dst_writes);
   after_cs.sync.kind = HK_SYNC_COMPUTE;

   struct hk_cmd_buffer *fifo_arr[] = {cb_hcopy2};
   const bool fifo_skip[1] = {true};
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, fifo_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, fifo_arr, 1,
                                          fifo_skip, 1) == 0);

   /* 4b. Coalescing + buffer alias checks (including raw_addr_wrapper). */
   {
      struct hk_cs coal_cs;
      init_cdm_cs(&coal_cs);
      for (unsigned k = 0; k < 200; ++k) {
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x100000 + (uint64_t)k * 8, 8);
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x200000 + (uint64_t)k * 8, 8);
      }
      assert(!coal_cs.qcopy_dst_write_untracked);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 2);
      util_dynarray_clear(&coal_cs.qcopy_dst_writes);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300000, 16);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300020, 16);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 2);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300010, 16);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 1);
      const struct hk_qcopy_dst_write *w0 = util_dynarray_element(
         &coal_cs.qcopy_dst_writes, struct hk_qcopy_dst_write, 0);
      assert(w0->lo == 0x300000 && w0->hi == 0x300030);
      util_dynarray_clear(&coal_cs.qcopy_dst_writes);
      for (unsigned k = 0; k <= HK_QCOPY_DST_WRITES_MAX; ++k)
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x400000 + (uint64_t)k * 64, 8);
      assert(coal_cs.qcopy_dst_write_untracked);
      util_dynarray_fini(&coal_cs.qcopy_dst_writes);

      struct hk_device_memory mem = {0};
      struct hk_buffer buf = {
         .qcopy_dst_mem = &mem,
         .qcopy_dst_mem_safe = true,
      };
      assert(!hk_buffer_may_alias_qcopy_dst(&buf));
      mem.has_qcopy_dst_binding = true;
      assert(hk_buffer_may_alias_qcopy_dst(&buf));
      assert(hk_buffer_qcopy_dst_mem_is_safe(&buf));
      mem.has_gpu_readable_binding = true;
      assert(!hk_buffer_qcopy_dst_mem_is_safe(&buf));
      struct hk_buffer raw_buf = {.raw_addr_wrapper = true};
      assert(hk_buffer_may_alias_qcopy_dst(&raw_buf));
   }

   /* 4c. Exact CopyImageToBuffer2 / CopyMemoryToImageKHR per-region byte size. */
   {
      struct hk_image img = {0};
      uint64_t sz = 0;

      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img.vk.array_layers = 4;
      VkBufferImageCopy2 r = {
         .bufferOffset = 0,
         .bufferRowLength = 0,
         .bufferImageHeight = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {16, 8, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 512);
      r.bufferRowLength = 32;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 960);
      r.bufferImageHeight = 16;
      r.imageSubresource.layerCount = 3;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 5056);

      img.vk.image_type = VK_IMAGE_TYPE_3D;
      img.vk.format = VK_FORMAT_R32_SFLOAT;
      img.vk.array_layers = 1;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {4, 4, 3},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 192);

      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_BC7_UNORM_BLOCK;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {6, 6, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 64);

      img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
         .imageExtent = {8, 4, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 128);
      r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 32);

      img.vk.image_type = VK_IMAGE_TYPE_1D;
      img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img.vk.array_layers = 4;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 4},
         .imageExtent = {16, 1, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 256);

      img.vk.image_type = VK_IMAGE_TYPE_3D;
      img.vk.format = VK_FORMAT_R32G32B32A32_UINT;
      img.vk.array_layers = 1;
      r = (VkBufferImageCopy2){
         .bufferRowLength = UINT32_MAX,
         .bufferImageHeight = UINT32_MAX,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {UINT32_MAX, UINT32_MAX, UINT32_MAX},
      };
      assert(!hk_copy_image_to_buffer_region_size(&img, &r, &sz));
   }

   /* 5. hk_sync_strip_host_qcopies ordinal remapping & transitive VDM dep. */
   {
      struct hk_sync_queue sq = {0};
      sq.exact_prior = true;
      sq.submitted[HK_SYNC_VDM] = 10 + 1;
      sq.submitted[HK_SYNC_CDM] = 20 + 2;
      sq.last_absolute[0][HK_SYNC_CDM] = 21;
      sq.last_absolute[0][HK_SYNC_VDM] = 0;

      struct hk_cmd_buffer *cb_seq = alloc_test_cmdbuf(&dev);
      struct hk_cs s_vdm, s_cdm1, s_cdm2;
      init_vdm_cs(&s_vdm);
      init_cdm_cs(&s_cdm1);
      init_cdm_cs(&s_cdm2);
      list_addtail(&s_vdm.node, &cb_seq->control_streams);
      list_addtail(&s_cdm1.node, &cb_seq->control_streams);
      list_addtail(&s_cdm2.node, &cb_seq->control_streams);

      struct hk_sync_resolved res[3] = {
         [0] = {
            .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
         },
         [1] = {
            .barrier = {1, DRM_ASAHI_BARRIER_NONE},
            .prior = {0, 4},
         },
         [2] = {
            .barrier = {DRM_ASAHI_BARRIER_NONE, 1},
            .prior = {0, 0},
         },
      };
      bool s_mask[3] = {false, true, false};
      const uint64_t base[HK_SYNC_NUM_SQ] = {10, 20};
      uint32_t cdm_cnt = 2;
      struct hk_cmd_buffer *seq_cmds[] = {cb_seq};

      struct hk_sync_cdm_remap map[3];
      assert(hk_sync_strip_host_qcopies(&sq, seq_cmds, 1, false, base, &cdm_cnt,
                                        res, 3, s_mask, map) == 1);
      assert(cdm_cnt == 1);
      assert(sq.submitted[HK_SYNC_CDM] == 21);
      assert(res[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      assert(res[2].prior[HK_SYNC_CDM] == 4);
      assert(res[2].barrier[HK_SYNC_VDM] == 1);
      assert(sq.last_absolute[0][HK_SYNC_CDM] == 4);
      assert(sq.last_absolute[0][HK_SYNC_VDM] == 11);
      free(cb_seq);
   }

   util_dynarray_fini(&hcopy_cs.query_access_ranges);
   util_dynarray_fini(&hcopy_cs.host_qcopies);
   util_dynarray_fini(&hcopy_cs.qcopy_dst_writes);
   util_dynarray_fini(&hcopy2_cs.query_access_ranges);
   util_dynarray_fini(&hcopy2_cs.host_qcopies);
   util_dynarray_fini(&hcopy2_cs.qcopy_dst_writes);
   util_dynarray_fini(&non_ts_cs.query_access_ranges);
   util_dynarray_fini(&non_ts_cs.qcopy_dst_writes);
   free(cb_work);
   free(cb_hcopy);
   free(cb_hcopy2);
   free(cb_non_ts);
   free(cb_after);
}

static const struct vk_sync_type host_qcopy_test_sync_type = {
   .size = sizeof(struct vk_drm_syncobj),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_WAIT_ANY,
   .init = mock_sync_init,
   .finish = vk_drm_syncobj_finish,
   .signal = mock_sync_signal,
   .reset = mock_sync_reset,
};

static void
init_worker_test_queue(struct query_test_env *env, struct hk_queue *q,
                       uint32_t gpu_syncobj, uint32_t empty_syncobj,
                       uint64_t initial_pt)
{
   memset(q, 0, sizeof(*q));
   q->vk.base.type = VK_OBJECT_TYPE_QUEUE;
   q->vk.base.device = &env->dev.vk;
   q->drm.syncobj = gpu_syncobj;
   q->drm.empty_wait_syncobj = empty_syncobj;
   q->drm.timeline_value = initial_pt;
   q->drm.signalled_value = initial_pt;
   mock_syncobj_set_point(gpu_syncobj, initial_pt);
   list_addtail(&q->vk.link, &env->dev.vk.queues);
   hk_host_qcopy_worker_init(&env->dev, q);
}

static void
check_host_qcopy_worker_lifecycle_and_nonblocking(void)
{
   reset_mock_syncobj();

   /* Disabled device (non-native-AGX3 or HK_HOST_QCOPY=0) creates no timeline
    * syncobj or worker mutexes. */
   struct query_test_env env_off;
   query_test_env_init(&env_off, AGX_CHIP_G13G);
   env_off.dev.host_qcopy_enabled = false;
   struct hk_queue q_off;
   init_worker_test_queue(&env_off, &q_off, 1, 2, 1);
   assert(!q_off.host_qcopy.lock_init);
   assert(q_off.host_qcopy.timeline_syncobj == 0);
   assert(q_off.host_qcopy.disabled);
   hk_host_qcopy_worker_finish(&env_off.dev, &q_off);
   query_test_env_fini(&env_off);

   /* Enabled native AGX3 device: full worker lifecycle + non-blocking poll. */
   reset_mock_syncobj();
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.host_qcopy_enabled = true;

   struct hk_queue q1;
   init_worker_test_queue(&env, &q1, 1, 2, 4);
   assert(q1.host_qcopy.lock_init);
   assert(q1.host_qcopy.timeline_syncobj != 0);
   assert(q1.host_qcopy.next_point == 1 && q1.host_qcopy.completed_point == 1);

   alignas(8) uint64_t ts_slots[2] = {UINT64_C(0x1111222233334444),
                                      UINT64_C(0x5555666677778888)};
   alignas(8) uint64_t dst_slots[2] = {UINT64_C(0xaaaaaaaaaaaaaaaa),
                                       UINT64_C(0xaaaaaaaaaaaaaaaa)};
   struct agx_bo pool_bo = {0}, dst_bo = {0};
   p_atomic_set(&pool_bo.refcnt, 10);
   p_atomic_set(&dst_bo.refcnt, 10);

   struct hk_host_qcopy_op op = {
      .pool_bo = &pool_bo,
      .pool_map = ts_slots,
      .pool_offset = 0,
      .pool_stride = sizeof(uint64_t),
      .pool_handle = 17,
      .first_query = 0,
      .query_count = 2,
      .flags = VK_QUERY_RESULT_64_BIT,
      .dst_bo = &dst_bo,
      .dst_map = dst_slots,
      .dst_stride = sizeof(uint64_t),
      .dst_va = 0x90000,
      .dst_size = sizeof(dst_slots),
   };

   struct vk_drm_syncobj fence_bin = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 10,
   };
   struct vk_drm_syncobj fence_ready = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 11,
   };
   struct vk_drm_syncobj sem_tl = {
      .base = {.type = &host_qcopy_test_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 12,
   };
   struct vk_drm_syncobj sem_shared = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = VK_SYNC_IS_SHARED},
      .syncobj = 13,
   };
   assert(drmSyncobjSignal(-1, &fence_ready.syncobj, 1) == 0);

   struct vk_sync_signal sigs[3] = {
      {.sync = &fence_bin.base, .signal_value = 0},
      {.sync = &sem_tl.base, .signal_value = 10},
      {.sync = &sem_shared.base, .signal_value = 0},
   };

   /* Enqueue job waiting for GPU point 5 (currently 4). */
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 5, 0, &op, 1, 1, 3,
                                       sigs) == VK_SUCCESS);
   assert(p_atomic_read(&q1.host_qcopy.inflight) == 1);
   assert(p_atomic_read(&env.dev.host_qcopy_inflight) == 1);

   /* Non-blocking polls (timeout=0), WAIT_ANY, timeline query, and shared
    * payload check must all return immediately without blocking while pending. */
   assert(drmSyncobjWait(-1, &fence_bin.syncobj, 1, 0, 0, NULL) == -ETIME);
   assert(drmSyncobjWait(-1, &sem_shared.syncobj, 1, 0, 0, NULL) == -ETIME);
   uint64_t tl_val = 999;
   assert(drmSyncobjQuery(-1, &sem_tl.syncobj, &tl_val, 1) == 0 && tl_val == 0);
   uint32_t any_handles[2] = {fence_bin.syncobj, fence_ready.syncobj};
   uint32_t first_sig = 99;
   assert(drmSyncobjWait(-1, any_handles, 2, 0, 0, &first_sig) == 0 &&
          first_sig == 1);
   assert(dst_slots[0] == UINT64_C(0xaaaaaaaaaaaaaaaa));

   /* Advance GPU point to 5 -> worker runs copy and signals all outputs +
    * queue's host timeline syncobj at point 2. */
   mock_syncobj_set_point(q1.drm.syncobj, 5);
   int64_t dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
   uint64_t tl_target = 10;
   uint64_t host_target = 2;
   assert(drmSyncobjWait(-1, &fence_bin.syncobj, 1, dl, 0, NULL) == 0);
   assert(drmSyncobjWait(-1, &sem_shared.syncobj, 1, dl, 0, NULL) == 0);
   assert(drmSyncobjTimelineWait(-1, &sem_tl.syncobj, &tl_target, 1, dl,
                                 DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                                 NULL) == 0);
   assert(drmSyncobjTimelineWait(-1, &q1.host_qcopy.timeline_syncobj,
                                 &host_target, 1, dl,
                                 DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                                 NULL) == 0);
   assert(dst_slots[0] == ts_slots[0] && dst_slots[1] == ts_slots[1]);

   hk_host_qcopy_worker_wait_idle(&env.dev, &q1);
   assert(p_atomic_read(&pool_bo.refcnt) == 10);
   assert(p_atomic_read(&dst_bo.refcnt) == 10);

   /* Pre-signaled binary semaphore reused in same submit (wait=S & signal=S):
    * must be reset before arming so poll returns -ETIME until new job runs. */
   struct vk_drm_syncobj sem_reuse = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 14,
   };
   assert(drmSyncobjSignal(-1, &sem_reuse.syncobj, 1) == 0);
   assert(drmSyncobjWait(-1, &sem_reuse.syncobj, 1, 0, 0, NULL) == 0);
   ts_slots[0] = UINT64_C(0xfeedfacecafebeef);
   struct vk_sync_signal reuse_sig = {.sync = &sem_reuse.base, .signal_value = 0};
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 6, 0, &op, 1, 1, 1,
                                       &reuse_sig) == VK_SUCCESS);
   assert(drmSyncobjWait(-1, &sem_reuse.syncobj, 1, 0, 0, NULL) == -ETIME);
   mock_syncobj_set_point(q1.drm.syncobj, 6);
   dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
   assert(drmSyncobjWait(-1, &sem_reuse.syncobj, 1, dl, 0, NULL) == 0);
   assert(dst_slots[0] == UINT64_C(0xfeedfacecafebeef));
   hk_host_qcopy_worker_wait_idle(&env.dev, &q1);

   /* Duplication failure returns VK_ERROR_OUT_OF_HOST_MEMORY cleanly without
    * mutating outputs or leaving jobs in flight. */
   struct vk_drm_syncobj fence_fail = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 15,
   };
   struct vk_sync_signal fail_sig = {.sync = &fence_fail.base, .signal_value = 0};
   mock_dup_fail_next = 1;
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 7, 0, &op, 1, 1, 1,
                                       &fail_sig) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(p_atomic_read(&q1.host_qcopy.inflight) == 0);
   assert(p_atomic_read(&pool_bo.refcnt) == 10);
   assert(drmSyncobjWait(-1, &fence_fail.syncobj, 1, 0, 0, NULL) == -ETIME);

   hk_host_qcopy_worker_finish(&env.dev, &q1);
   query_test_env_fini(&env);
}

struct delayed_ts_writer_arg {
   uint64_t *slot;
   uint64_t value;
   unsigned delay_ms;
};

static int
delayed_ts_writer_thread(void *data)
{
   struct delayed_ts_writer_arg *a = data;
   struct timespec ts = {0, (long)a->delay_ms * 1000000L};
   nanosleep(&ts, NULL);
   __atomic_store_n(a->slot, a->value, __ATOMIC_RELEASE);
   return 0;
}

struct delayed_loss_arg {
   struct hk_device *dev;
   unsigned delay_ms;
};

static int
delayed_loss_thread(void *data)
{
   struct delayed_loss_arg *a = data;
   struct timespec ts = {0, (long)a->delay_ms * 1000000L};
   nanosleep(&ts, NULL);
   p_atomic_set(&a->dev->vk._lost.lost, 1);
   return 0;
}

static void
check_host_qcopy_wait_bit_and_loss(void)
{
   reset_mock_syncobj();
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.host_qcopy_enabled = true;

   struct hk_queue q1;
   init_worker_test_queue(&env, &q1, 1, 2, 5);

   /* Part A: WAIT_BIT waits until background writer publishes timestamp (0 -> 1). */
   alignas(8) uint64_t ts_slot = LIBAGX_QUERY_UNAVAILABLE;
   alignas(8) uint64_t dst_slot = UINT64_C(0xbbbbbbbbbbbbbbbb);
   struct agx_bo pool_bo = {0}, dst_bo = {0};
   p_atomic_set(&pool_bo.refcnt, 10);
   p_atomic_set(&dst_bo.refcnt, 10);

   struct hk_host_qcopy_op op = {
      .pool_bo = &pool_bo,
      .pool_map = &ts_slot,
      .pool_offset = 0,
      .pool_stride = sizeof(uint64_t),
      .pool_handle = 21,
      .first_query = 0,
      .query_count = 1,
      .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
      .dst_bo = &dst_bo,
      .dst_map = &dst_slot,
      .dst_stride = sizeof(uint64_t),
      .dst_va = 0xa0000,
      .dst_size = sizeof(dst_slot),
   };
   struct vk_drm_syncobj fence_wait = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 20,
   };
   struct vk_sync_signal sig = {.sync = &fence_wait.base, .signal_value = 0};
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 5, 0, &op, 1, 1, 1,
                                       &sig) == VK_SUCCESS);

   /* Must remain unsignaled while slot is unavailable (even though GPU is idle). */
   struct timespec brief = {0, 20000000L}; /* 20 ms */
   nanosleep(&brief, NULL);
   assert(drmSyncobjWait(-1, &fence_wait.syncobj, 1, 0, 0, NULL) == -ETIME);
   assert(dst_slot == UINT64_C(0xbbbbbbbbbbbbbbbb));

   struct delayed_ts_writer_arg writer_arg = {
      .slot = &ts_slot,
      .value = UINT64_C(0x123456789abcdef0),
      .delay_ms = 50,
   };
   thrd_t writer_thr;
   assert(thrd_create(&writer_thr, delayed_ts_writer_thread, &writer_arg) ==
          thrd_success);

   int64_t dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
   assert(drmSyncobjWait(-1, &fence_wait.syncobj, 1, dl, 0, NULL) == 0);
   assert(dst_slot == UINT64_C(0x123456789abcdef0));
   thrd_join(writer_thr, NULL);
   hk_host_qcopy_worker_wait_idle(&env.dev, &q1);

   /* Part B: WAIT_BIT aborts promptly on device loss and still signals outputs. */
   ts_slot = LIBAGX_QUERY_UNAVAILABLE;
   dst_slot = UINT64_C(0xcccccccccccccccc);
   struct vk_drm_syncobj fence_loss = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 21,
   };
   struct vk_sync_signal loss_sig = {.sync = &fence_loss.base, .signal_value = 0};
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 5, 0, &op, 1, 1, 1,
                                       &loss_sig) == VK_SUCCESS);

   struct delayed_loss_arg loss_arg = {.dev = &env.dev, .delay_ms = 40};
   thrd_t loss_thr;
   assert(thrd_create(&loss_thr, delayed_loss_thread, &loss_arg) ==
          thrd_success);

   const uint64_t t0 = os_time_get_nano();
   dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
   assert(drmSyncobjWait(-1, &fence_loss.syncobj, 1, dl, 0, NULL) == 0);
   const uint64_t elapsed_ms = (os_time_get_nano() - t0) / 1000000ull;
   assert(elapsed_ms < 1000);
   assert(dst_slot == UINT64_C(0xcccccccccccccccc));
   thrd_join(loss_thr, NULL);

   hk_host_qcopy_worker_finish(&env.dev, &q1);
   query_test_env_fini(&env);
}

static void
check_host_qcopy_hung_gpu_shutdown(void)
{
   reset_mock_syncobj();
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.host_qcopy_enabled = true;

   struct hk_queue q1;
   init_worker_test_queue(&env, &q1, 1, 2, 1);

   alignas(8) uint64_t ts_slot = UINT64_C(0xdeadbeef);
   alignas(8) uint64_t dst_slot = UINT64_C(0xdddddddddddddddd);
   struct agx_bo pool_bo = {0}, dst_bo = {0};
   p_atomic_set(&pool_bo.refcnt, 10);
   p_atomic_set(&dst_bo.refcnt, 10);

   struct hk_host_qcopy_op op = {
      .pool_bo = &pool_bo,
      .pool_map = &ts_slot,
      .pool_offset = 0,
      .pool_stride = sizeof(uint64_t),
      .pool_handle = 31,
      .first_query = 0,
      .query_count = 1,
      .flags = VK_QUERY_RESULT_64_BIT,
      .dst_bo = &dst_bo,
      .dst_map = &dst_slot,
      .dst_stride = sizeof(uint64_t),
      .dst_va = 0xb0000,
      .dst_size = sizeof(dst_slot),
   };
   struct vk_drm_syncobj fence_hung = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 30,
   };
   struct vk_sync_signal sig = {.sync = &fence_hung.base, .signal_value = 0};

   /* GPU point 999 never signals and device is NOT marked lost. */
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 999, 0, &op, 1, 1, 1,
                                       &sig) == VK_SUCCESS);
   struct timespec brief = {0, 20000000L};
   nanosleep(&brief, NULL);
   assert(drmSyncobjWait(-1, &fence_hung.syncobj, 1, 0, 0, NULL) == -ETIME);

   const uint64_t t0 = os_time_get_nano();
   hk_host_qcopy_worker_finish(&env.dev, &q1);
   const uint64_t elapsed_ms = (os_time_get_nano() - t0) / 1000000ull;
   assert(elapsed_ms < 500);
   /* Pending signal must have been signaled on shutdown so syncobj does not leak. */
   assert(drmSyncobjWait(-1, &fence_hung.syncobj, 1, 0, 0, NULL) == 0);
   assert(p_atomic_read(&pool_bo.refcnt) == 10);
   assert(p_atomic_read(&dst_bo.refcnt) == 10);
   assert(p_atomic_read(&env.dev.host_qcopy_inflight) == 0);
   query_test_env_fini(&env);
}

struct waiter_thread_arg {
   struct hk_device *dev;
   struct hk_query_pool *pool;
   uint32_t first_query;
   uint32_t query_count;
   const struct agx_bo *bo;
   const struct vk_queue_submit *submit;
   int mode; /* 0 = hk_ResetQueryPool, 1 = dst_bo wait, 2 = cross-queue wait_pending_inputs */
   int32_t done;
   VkResult res;
};

static int
host_qcopy_waiter_thread(void *data)
{
   struct waiter_thread_arg *a = data;
   if (a->mode == 0) {
      hk_ResetQueryPool(hk_device_to_handle(a->dev),
                        hk_query_pool_to_handle(a->pool), a->first_query,
                        a->query_count);
      a->res = VK_SUCCESS;
   } else if (a->mode == 1) {
      hk_device_wait_host_qcopy_dst_bo(a->dev, a->bo);
      a->res = VK_SUCCESS;
   } else {
      a->res = hk_host_qcopy_wait_pending_inputs(a->dev, a->submit);
   }
   p_atomic_set(&a->done, 1);
   return 0;
}

static void
check_host_qcopy_range_bo_and_cross_queue(void)
{
   reset_mock_syncobj();
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.dev.host_qcopy_enabled = true;
   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);

   struct hk_queue q1;
   init_worker_test_queue(&env, &q1, 1, 2, 1);

   alignas(8) uint64_t ts_slots[4] = {
      UINT64_C(0x1010101010101010),
      UINT64_C(0x2020202020202020),
      UINT64_C(0x3030303030303030),
      UINT64_C(0x4040404040404040),
   };
   alignas(8) uint64_t dst_slots[2] = {0, 0};
   struct agx_bo pool_bo = {0}, dst_bo = {0}, other_bo = {0};
   p_atomic_set(&pool_bo.refcnt, 10);
   p_atomic_set(&dst_bo.refcnt, 10);

   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = 4;
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 77;
   ts_pool.bo_map = ts_slots;

   alignas(8) uint64_t oq_mem[4] = {0};
   struct hk_query_pool oq_pool;
   memset(&oq_pool, 0, sizeof(oq_pool));
   oq_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   oq_pool.vk.query_type = VK_QUERY_TYPE_OCCLUSION;
   oq_pool.vk.query_count = 2;
   oq_pool.query_start = 8;
   oq_pool.query_stride = sizeof(uint64_t);
   oq_pool.handle = 77;
   oq_pool.bo_map = oq_mem;

   /* Enqueue host-qcopy reading ts_pool [2..4) -> dst_bo, signaling sem_cross,
    * blocked on GPU point 10. */
   struct hk_host_qcopy_op op = {
      .pool_bo = &pool_bo,
      .pool_map = ts_slots,
      .pool_offset = 2 * sizeof(uint64_t),
      .pool_stride = sizeof(uint64_t),
      .pool_handle = 77,
      .first_query = 2,
      .query_count = 2,
      .flags = VK_QUERY_RESULT_64_BIT,
      .dst_bo = &dst_bo,
      .dst_map = dst_slots,
      .dst_stride = sizeof(uint64_t),
      .dst_va = 0xc0000,
      .dst_size = sizeof(dst_slots),
   };
   struct vk_drm_syncobj sem_cross = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 40,
   };
   struct vk_sync_signal sig_cross = {.sync = &sem_cross.base, .signal_value = 0};
   assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 10, 0, &op, 1, 1, 1,
                                       &sig_cross) == VK_SUCCESS);

   /* Non-overlapping ranges, different pools, occlusion pool, and unrelated BO
    * must return immediately without stalling on q1's blocked worker. */
   uint64_t t0 = os_time_get_nano();
   hk_device_wait_host_qcopy_range(&env.dev, 77, 0, 2 * sizeof(uint64_t));
   hk_device_wait_host_qcopy_range(&env.dev, 88, 0, UINT64_MAX);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&ts_pool), 0, 2);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&oq_pool), 0, 2);
   hk_device_wait_host_qcopy_dst_bo(&env.dev, &other_bo);
   assert((os_time_get_nano() - t0) / 1000000ull < 100);
   assert(ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[2] == UINT64_C(0x3030303030303030));

   /* Host reset elision overlap helper matches exact byte span. */
   struct hk_ts_query_reset reset_hit = {
      .pool = &ts_pool,
      .first_query = 2,
      .query_count = 1,
   };
   struct hk_ts_query_reset reset_miss = {
      .pool = &ts_pool,
      .first_query = 0,
      .query_count = 2,
   };
   assert(hk_device_host_qcopy_overlaps_resets(&env.dev, &reset_hit, 1));
   assert(!hk_device_host_qcopy_overlaps_resets(&env.dev, &reset_miss, 1));

   /* Disjoint pure-reset submit while q1's host-qcopy is in flight enters
    * queue_submit_empty(): dup failure must fail cleanly with OOM without
    * publishing the trailing fence; succeeding submit routes the trailing
    * fence behind q1's FIFO worker so it stays unsignaled until copy completes. */
   struct hk_cmd_buffer *cb_disjoint_reset = calloc(1, sizeof(*cb_disjoint_reset));
   assert(cb_disjoint_reset);
   struct hk_cs cs_disjoint_reset;
   init_pure_ts_qreset_cmd(cb_disjoint_reset, &cs_disjoint_reset, &env.dev,
                           &ts_pool, 0, 2);
   struct vk_command_buffer *disjoint_cbs[1] = {&cb_disjoint_reset->vk};
   struct vk_drm_syncobj fence_trailing = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 42,
   };
   struct vk_sync_signal sig_trailing = {
      .sync = &fence_trailing.base,
      .signal_value = 0,
   };
   struct vk_queue_submit sub_trailing = {
      .command_buffer_count = 1,
      .command_buffers = disjoint_cbs,
      .signal_count = 1,
      .signals = &sig_trailing,
   };
   unsigned elided = 0;
   bool untouched = true;
   mock_dup_fail_next = 1;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &sub_trailing, &elided,
                                         &untouched) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(drmSyncobjWait(-1, &fence_trailing.syncobj, 1, 0, 0, NULL) == -ETIME);

   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &sub_trailing, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   /* Trailing fence must remain unsignaled while q1's earlier copy is blocked! */
   assert(drmSyncobjWait(-1, &fence_trailing.syncobj, 1, 0, 0, NULL) == -ETIME);
   free(cb_disjoint_reset);

   /* Already-materialized (but still unsignaled) GPU fence must NOT stall
    * hk_host_qcopy_wait_pending_inputs(). */
   struct vk_drm_syncobj sem_gpu_pending = {
      .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
      .syncobj = 41,
   };
   mock_syncobj_set_materialized_unsignaled(sem_gpu_pending.syncobj);
   struct vk_sync_wait gpu_wait = {.sync = &sem_gpu_pending.base, .wait_value = 0};
   struct vk_queue_submit sub_gpu = {.wait_count = 1, .waits = &gpu_wait};
   t0 = os_time_get_nano();
   assert(hk_host_qcopy_wait_pending_inputs(&env.dev, &sub_gpu) == VK_SUCCESS);
   assert((os_time_get_nano() - t0) / 1000000ull < 100);

   /* Overlapping hk_ResetQueryPool, vkFreeMemory BO wait, and cross-queue
    * wait on sem_cross must all block until q1's copy completes. */
   struct vk_sync_wait cross_wait = {.sync = &sem_cross.base, .wait_value = 0};
   struct vk_queue_submit sub_b = {.wait_count = 1, .waits = &cross_wait};

   struct waiter_thread_arg w_reset = {
      .dev = &env.dev,
      .pool = &ts_pool,
      .first_query = 2,
      .query_count = 2,
      .mode = 0,
   };
   struct waiter_thread_arg w_bo = {
      .dev = &env.dev,
      .bo = &dst_bo,
      .mode = 1,
   };
   struct waiter_thread_arg w_cross = {
      .dev = &env.dev,
      .submit = &sub_b,
      .mode = 2,
   };
   thrd_t thr_reset, thr_bo, thr_cross;
   assert(thrd_create(&thr_reset, host_qcopy_waiter_thread, &w_reset) ==
          thrd_success);
   assert(thrd_create(&thr_bo, host_qcopy_waiter_thread, &w_bo) == thrd_success);
   assert(thrd_create(&thr_cross, host_qcopy_waiter_thread, &w_cross) ==
          thrd_success);

   struct timespec wait_ms = {0, 40000000L}; /* 40 ms */
   nanosleep(&wait_ms, NULL);
   assert(!p_atomic_read(&w_reset.done));
   assert(!p_atomic_read(&w_bo.done));
   assert(!p_atomic_read(&w_cross.done));

   /* Unblock q1's GPU point -> copy finishes -> all 3 waiters complete cleanly. */
   mock_syncobj_set_point(q1.drm.syncobj, 10);
   thrd_join(thr_reset, NULL);
   thrd_join(thr_bo, NULL);
   thrd_join(thr_cross, NULL);

   assert(w_reset.res == VK_SUCCESS && w_bo.res == VK_SUCCESS &&
          w_cross.res == VK_SUCCESS);
   /* Host copy captured pre-reset values BEFORE hk_ResetQueryPool zeroed them! */
   assert(dst_slots[0] == UINT64_C(0x3030303030303030));
   assert(dst_slots[1] == UINT64_C(0x4040404040404040));
   assert(ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[3] == LIBAGX_QUERY_UNAVAILABLE);
   assert(drmSyncobjWait(-1, &sem_cross.syncobj, 1, 0, 0, NULL) == 0);
   int64_t dl_trail = (int64_t)os_time_get_absolute_timeout(2000000000ull);
   assert(drmSyncobjWait(-1, &fence_trailing.syncobj, 1, dl_trail, 0, NULL) ==
          0);

   hk_host_qcopy_worker_finish(&env.dev, &q1);
   hk_gpu_waits_finish(&env.dev);
   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

/* Regression test for dEQP-VK.pipeline.monolithic.timestamp.misc_tests.reset_query_before_copy:
 * vkCmdResetQueryPool -> vkCmdWriteTimestamp(TOP_OF_PIPE) -> vkCmdResetQueryPool
 * -> vkCmdCopyQueryPoolResults(64_BIT | WITH_AVAILABILITY_BIT).
 *
 * When a timestamp rides on a pure HK_SYNC_QRESET stream, that stream must be
 * promoted with HK_SYNC_STAMP so a subsequent timestamp query reset
 * (HK_SYNC_QRESET_SCOPE) keeps a CDM barrier/prior on it even when the
 * following host-qcopy splits into its own stripped stream. Covers:
 *  1. Same command buffer (reset -> writeTimestamp -> reset -> host_qcopy).
 *  2. Separate command buffers in one submit and across two submits.
 *  3. Pending start timestamp riding on a pure HK_SYNC_QRESET stream.
 *  4. Host vkResetQueryPool / hk_host_reset_timestamp_queries -> host_qcopy. */
static void
check_host_qcopy_reset_before_copy(void)
{
   reset_mock_syncobj();

   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.dev.params.features =
      DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
      DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.dev.host_qcopy_enabled = true;
   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);

   struct hk_queue q1;
   init_worker_test_queue(&env, &q1, 1, 2, 1);
   q1.sync.exact_prior = true;

   alignas(8) uint64_t ts_slots[2] = {LIBAGX_QUERY_UNAVAILABLE,
                                      LIBAGX_QUERY_UNAVAILABLE};
   alignas(8) uint64_t dst_slots[2] = {UINT64_C(0xdeadbeefcafebabe),
                                       UINT64_C(0x9999999999999999)};
   struct agx_bo pool_bo = {0}, dst_bo = {0};
   p_atomic_set(&pool_bo.refcnt, 16);
   p_atomic_set(&dst_bo.refcnt, 16);

   const struct hk_host_qcopy_op copy_op = {
      .pool_bo = &pool_bo,
      .pool_map = ts_slots,
      .pool_offset = 0,
      .pool_stride = sizeof(uint64_t),
      .pool_handle = 7,
      .first_query = 0,
      .query_count = 1,
      .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
      .dst_bo = &dst_bo,
      .dst_map = dst_slots,
      .dst_stride = 16,
      .dst_va = 0x60000,
      .dst_size = sizeof(dst_slots),
   };

   const struct agx_timestamp_req ts_req = {
      .addr = 0x40000,
      .handle = 7,
      .offset_B = 0,
   };

   /* 1. Same command buffer: reset -> writeTimestamp(TOP_OF_PIPE) -> reset -> host_qcopy. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&env.dev);
      uint32_t cs0_buf[16] = {0}, cs1_buf[16] = {0};
      struct hk_cs cs0, cs1, cs2;

      /* First vkCmdResetQueryPool (HK_SYNC_QRESET). */
      init_cdm_cs(&cs0);
      cs0.cmd = cb;
      cs0.start = cs0.current = cs0_buf;
      cs0.end = cs0_buf + ARRAY_SIZE(cs0_buf);
      list_addtail(&cs0.node, &cb->control_streams);
      cb->current_cs.cs = &cs0;
      cb->sync.kind_override = HK_SYNC_QRESET;
      hk_sync_stream_created(cb, &cs0, &cb->current_cs.cs, true);
      cb->sync.kind_override = 0;
      cs0.stats.cmds = 1;
      cs0.stats.query_reset_dispatches = 1;
      cs0.query_access = true;
      hk_cs_note_query_range(&cs0, 7, 0, sizeof(uint64_t));
      hk_sync_query_reset_done(cb, &cs0);
      assert(cs0.sync.kind == HK_SYNC_QRESET);

      /* vkCmdWriteTimestamp(TOP_OF_PIPE_BIT) rides on cs0->timestamp.end and
       * must promote cs0 with HK_SYNC_STAMP so later resets order after it. */
      hk_sync_write_timestamp(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts_req);
      assert(cs0.timestamp.end.handle == 7 && cs0.timestamp.end.offset_B == 0);
      assert((cs0.sync.kind & (HK_SYNC_QRESET | HK_SYNC_STAMP)) ==
             (HK_SYNC_QRESET | HK_SYNC_STAMP));
      assert(cb->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] == &cs0);
      assert(cb->current_cs.cs == NULL);

      /* Second vkCmdResetQueryPool (HK_SYNC_QRESET_SCOPE) must depend on cs0. */
      struct hk_sync_dep dep1[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cb, HK_SYNC_QRESET_SCOPE, cb->current_cs.cs, dep1);
      assert(dep1[HK_SYNC_CDM].cut == &cs0);

      init_cdm_cs(&cs1);
      cs1.cmd = cb;
      cs1.start = cs1.current = cs1_buf;
      cs1.end = cs1_buf + ARRAY_SIZE(cs1_buf);
      list_addtail(&cs1.node, &cb->control_streams);
      cb->current_cs.cs = &cs1;
      cb->sync.kind_override = HK_SYNC_QRESET;
      hk_sync_stream_created(cb, &cs1, &cb->current_cs.cs, true);
      cb->sync.kind_override = 0;
      hk_sync_apply_dep(cb, &cs1, dep1);
      cs1.stats.cmds = 1;
      cs1.stats.query_reset_dispatches = 1;
      cs1.query_access = true;
      hk_cs_note_query_range(&cs1, 7, 0, sizeof(uint64_t));
      hk_sync_query_reset_done(cb, &cs1);
      assert(cs1.sync.dep[HK_SYNC_CDM].cut == &cs0);

      /* Host-qcopy splits cs1 before opening pure host_qcopy stream cs2. */
      cb->current_cs.cs = NULL;
      struct hk_sync_dep dep2[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cb, HK_SYNC_QUERY_SCOPE, cb->current_cs.cs, dep2);
      assert(dep2[HK_SYNC_CDM].cut == &cs1);

      init_host_qcopy_test_cs(&cs2, cb, &copy_op, 1, false);
      cb->current_cs.cs = &cs2;
      cb->sync.kind_override = HK_SYNC_ALL;
      hk_sync_stream_created(cb, &cs2, &cb->current_cs.cs, true);
      cb->sync.kind_override = 0;
      hk_sync_apply_dep(cb, &cs2, dep2);
      cb->current_cs.cs = NULL;

      /* Submit selection strips ONLY cs2, keeping cs0 and cs1 on GPU. */
      struct hk_cmd_buffer *cmds[] = {cb};
      bool strip_mask[3] = {false};
      unsigned op_cnt = 0;
      assert(hk_host_qcopy_select_streams(cmds, 1, 1, strip_mask, 3, &op_cnt) ==
             1);
      assert(!strip_mask[0] && !strip_mask[1] && strip_mask[2] && op_cnt == 1);

      /* Resolve & strip: cs1 MUST retain barrier[CDM] == 1 onto cs0! */
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q1.sync.submitted[HK_SYNC_VDM], q1.sync.submitted[HK_SYNC_CDM],
      };
      struct hk_sync_resolved resolved[3] = {0};
      assert(hk_sync_resolve_submit_ex(&q1, cmds, 1, false, false, 0, resolved,
                                       NULL));
      uint32_t cdm_cnt = 3;
      struct hk_sync_cdm_remap map[4];
      assert(hk_sync_strip_host_qcopies(
                &q1.sync, cmds, 1, false, prior_base, &cdm_cnt, resolved, 3,
                strip_mask, map) == 1);
      assert(cdm_cnt == 2);
      assert(resolved[1].barrier[HK_SYNC_CDM] == 1);

      /* Kernel query-access check: cs1 conflicts with cs0's pending timestamp,
       * so cs1 omits DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS and waits for cs0's
       * host timestamp publication before zeroing slot 0. */
      hk_query_stamps_note_cs(&env.dev, &q1, 2, &cs0);
      assert(hk_query_stamps_conflict(&env.dev, &q1, 2, &cs1));
      hk_query_stamps_note_cs(&env.dev, &q1, 2, &cs1);

      /* Execute host-qcopy worker waiting on GPU timeline point 2. */
      struct vk_drm_syncobj fence = {
         .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
         .syncobj = 20,
      };
      struct vk_sync_signal sig = {.sync = &fence.base, .signal_value = 0};
      assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 2, 0, &copy_op, 1, 1,
                                          1, &sig) == VK_SUCCESS);

      /* Simulate ordered execution guaranteed by barrier[CDM]==1 + query_access:
       * cs0 retires and publishes its timestamp, then cs1 resets it to
       * LIBAGX_QUERY_UNAVAILABLE, then GPU signals point 2. */
      __atomic_store_n(&ts_slots[0], UINT64_C(0x123456789abcdef0),
                       __ATOMIC_RELEASE);
      __atomic_store_n(&ts_slots[0], LIBAGX_QUERY_UNAVAILABLE,
                       __ATOMIC_RELEASE);
      mock_syncobj_set_point(q1.drm.syncobj, 2);

      int64_t dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
      assert(drmSyncobjWait(-1, &fence.syncobj, 1, dl, 0, NULL) == 0);
      assert(dst_slots[0] == UINT64_C(0xdeadbeefcafebabe));
      assert(dst_slots[1] == 0);

      util_dynarray_fini(&cs0.query_access_ranges);
      util_dynarray_fini(&cs1.query_access_ranges);
      util_dynarray_fini(&cs2.query_access_ranges);
      util_dynarray_fini(&cs2.host_qcopies);
      util_dynarray_fini(&cs2.qcopy_dst_writes);
      free(cb);
   }

   /* 2. Separate command buffers: both same-submit [cb1, cb2, cb3] and
    * separate-submit (Submit 1: [cb1], Submit 2: [cb2, cb3]). */
   {
      struct hk_cmd_buffer *cb1 = alloc_test_cmdbuf(&env.dev);
      struct hk_cmd_buffer *cb2 = alloc_test_cmdbuf(&env.dev);
      struct hk_cmd_buffer *cb3 = alloc_test_cmdbuf(&env.dev);
      uint32_t cs0_buf[16] = {0}, cs1_buf[16] = {0};
      struct hk_cs cs0, cs1, cs2;

      /* cb1: reset + writeTimestamp(TOP_OF_PIPE). */
      init_cdm_cs(&cs0);
      cs0.cmd = cb1;
      cs0.start = cs0.current = cs0_buf;
      cs0.end = cs0_buf + ARRAY_SIZE(cs0_buf);
      list_addtail(&cs0.node, &cb1->control_streams);
      cb1->current_cs.cs = &cs0;
      cb1->sync.kind_override = HK_SYNC_QRESET;
      hk_sync_stream_created(cb1, &cs0, &cb1->current_cs.cs, true);
      cb1->sync.kind_override = 0;
      cs0.stats.cmds = 1;
      cs0.stats.query_reset_dispatches = 1;
      cs0.query_access = true;
      hk_cs_note_query_range(&cs0, 7, 0, sizeof(uint64_t));
      hk_sync_query_reset_done(cb1, &cs0);
      hk_sync_write_timestamp(cb1, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts_req);
      assert((cs0.sync.kind & HK_SYNC_STAMP) != 0);

      /* cb2: standalone reset (HK_SYNC_QRESET_SCOPE). */
      struct hk_sync_dep dep2[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cb2, HK_SYNC_QRESET_SCOPE, NULL, dep2);
      init_cdm_cs(&cs1);
      cs1.cmd = cb2;
      cs1.start = cs1.current = cs1_buf;
      cs1.end = cs1_buf + ARRAY_SIZE(cs1_buf);
      list_addtail(&cs1.node, &cb2->control_streams);
      cb2->current_cs.cs = &cs1;
      cb2->sync.kind_override = HK_SYNC_QRESET;
      hk_sync_stream_created(cb2, &cs1, &cb2->current_cs.cs, true);
      cb2->sync.kind_override = 0;
      hk_sync_apply_dep(cb2, &cs1, dep2);
      cs1.stats.cmds = 1;
      cs1.stats.query_reset_dispatches = 1;
      cs1.query_access = true;
      hk_cs_note_query_range(&cs1, 7, 0, sizeof(uint64_t));
      hk_sync_query_reset_done(cb2, &cs1);
      cb2->current_cs.cs = NULL;

      /* cb3: pure host_qcopy. */
      struct hk_sync_dep dep3[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cb3, HK_SYNC_QUERY_SCOPE, NULL, dep3);
      init_host_qcopy_test_cs(&cs2, cb3, &copy_op, 1, false);
      cb3->current_cs.cs = &cs2;
      cb3->sync.kind_override = HK_SYNC_ALL;
      hk_sync_stream_created(cb3, &cs2, &cb3->current_cs.cs, true);
      cb3->sync.kind_override = 0;
      hk_sync_apply_dep(cb3, &cs2, dep3);
      cb3->current_cs.cs = NULL;

      /* 2a. Same submit [cb1, cb2, cb3] on fresh exact_prior queue. */
      struct hk_queue q_same = {0};
      q_same.sync.exact_prior = true;
      struct hk_cmd_buffer *all[] = {cb1, cb2, cb3};
      bool strip_mask[3] = {false};
      unsigned op_cnt = 0;
      assert(hk_host_qcopy_select_streams(all, 3, 1, strip_mask, 3, &op_cnt) ==
             1);
      assert(!strip_mask[0] && !strip_mask[1] && strip_mask[2] && op_cnt == 1);
      const uint64_t base_same[HK_SYNC_NUM_SQ] = {0, 0};
      struct hk_sync_resolved res_same[3] = {0};
      assert(hk_sync_resolve_submit_ex(&q_same, all, 3, false, false, 0,
                                       res_same, NULL));
      uint32_t cdm_same = 3;
      struct hk_sync_cdm_remap map[4];
      assert(hk_sync_strip_host_qcopies(
                &q_same.sync, all, 3, false, base_same, &cdm_same, res_same, 3,
                strip_mask, map) == 1);
      assert(cdm_same == 2);
      assert(res_same[1].barrier[HK_SYNC_CDM] == 1);

      /* 2b. Separate submits: Submit 1 = [cb1], Submit 2 = [cb2, cb3]. */
      struct hk_queue q_sep = {0};
      q_sep.sync.exact_prior = true;
      struct hk_cmd_buffer *sub1[] = {cb1};
      struct hk_sync_resolved res1[1] = {0};
      assert(hk_sync_resolve_submit_ex(&q_sep, sub1, 1, false, false, 0, res1,
                                       NULL));
      assert(q_sep.sync.last_absolute[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] ==
             1);

      struct hk_cmd_buffer *sub2[] = {cb2, cb3};
      bool strip2[2] = {false};
      assert(hk_host_qcopy_select_streams(sub2, 2, 1, strip2, 2, &op_cnt) == 1);
      assert(!strip2[0] && strip2[1] && op_cnt == 1);
      const uint64_t base_sep[HK_SYNC_NUM_SQ] = {
         q_sep.sync.submitted[HK_SYNC_VDM], q_sep.sync.submitted[HK_SYNC_CDM],
      };
      struct hk_sync_resolved res2[2] = {0};
      assert(hk_sync_resolve_submit_ex(&q_sep, sub2, 2, false, false, 0, res2,
                                       NULL));
      uint32_t cdm_sep = 2;
      assert(hk_sync_strip_host_qcopies(&q_sep.sync, sub2, 2, false, base_sep,
                                        &cdm_sep, res2, 2, strip2, map) == 1);
      assert(cdm_sep == 1);
      assert(res2[0].prior[HK_SYNC_CDM] == 1);

      util_dynarray_fini(&cs0.query_access_ranges);
      util_dynarray_fini(&cs1.query_access_ranges);
      util_dynarray_fini(&cs2.query_access_ranges);
      util_dynarray_fini(&cs2.host_qcopies);
      util_dynarray_fini(&cs2.qcopy_dst_writes);
      free(cb1);
      free(cb2);
      free(cb3);
   }

   /* 3. Pending start timestamp riding on a pure HK_SYNC_QRESET stream also
    * promotes HK_SYNC_STAMP so a subsequent reset orders after it. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&env.dev);
      struct hk_cs cs0;
      init_cdm_cs(&cs0);
      cs0.cmd = cb;
      list_addtail(&cs0.node, &cb->control_streams);
      cb->current_cs.cs = &cs0;
      cb->sync.pending_start_ts = ts_req;
      cb->sync.kind_override = HK_SYNC_QRESET;
      hk_sync_stream_created(cb, &cs0, &cb->current_cs.cs, true);
      cb->sync.kind_override = 0;
      assert(cs0.timestamp.start.handle == 7);
      assert((cs0.sync.kind & (HK_SYNC_QRESET | HK_SYNC_STAMP)) ==
             (HK_SYNC_QRESET | HK_SYNC_STAMP));
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cb, HK_SYNC_QRESET_SCOPE, NULL, dep);
      assert(dep[HK_SYNC_CDM].cut == &cs0);
      free(cb);
   }

   /* 4. Host reset (vkResetQueryPool) -> host_qcopy with AVAILABILITY_BIT:
    * after a timestamp was written and reset on host, the host-qcopy worker
    * must see LIBAGX_QUERY_UNAVAILABLE and write availability == 0. */
   {
      struct hk_query_pool pool;
      memset(&pool, 0, sizeof(pool));
      pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
      pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
      pool.vk.query_count = 2;
      pool.query_start = 0;
      pool.query_stride = sizeof(uint64_t);
      pool.handle = 7;
      pool.bo_map = ts_slots;

      ts_slots[0] = UINT64_C(0xfeedfacecafebeef);
      hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                        hk_query_pool_to_handle(&pool), 0, 1);
      assert(ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE);

      dst_slots[0] = UINT64_C(0x1111222233334444);
      dst_slots[1] = UINT64_C(0x7777777777777777);
      struct vk_drm_syncobj fence = {
         .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
         .syncobj = 21,
      };
      struct vk_sync_signal sig = {.sync = &fence.base, .signal_value = 0};
      assert(hk_host_qcopy_enqueue_direct(&env.dev, &q1, 2, 0, &copy_op, 1, 1,
                                          1, &sig) == VK_SUCCESS);

      int64_t dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
      assert(drmSyncobjWait(-1, &fence.syncobj, 1, dl, 0, NULL) == 0);
      assert(dst_slots[0] == UINT64_C(0x1111222233334444));
      assert(dst_slots[1] == 0);
   }

   hk_host_qcopy_worker_finish(&env.dev, &q1);
   hk_gpu_waits_finish(&env.dev);
   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

static void
check_host_qcopy_heap_reset_and_monotonic(void)
{
   struct hk_device dev = {
      .dev.chip = AGX_CHIP_G17P,
      .dev.params.features = UINT64_C(0x3597a6809dc07),
      .host_qcopy_enabled = true,
   };

   const struct hk_host_qcopy_op base_op = {
      .pool_handle = 42,
      .pool_offset = 0,
      .pool_stride = 8,
      .query_count = 1,
      .flags = VK_QUERY_RESULT_64_BIT,
      .dst_va = 0x90000,
      .dst_size = 64,
   };

   /* 1. heap_reset_only CDM stream rejects host-qcopy selection (same-CB and
    * cross-CB) and bails out of hk_sync_strip_host_qcopies() with zero
    * partial mutation. */
   {
      struct hk_cmd_buffer *cb1 = alloc_test_cmdbuf(&dev);
      struct hk_cmd_buffer *cb2 = alloc_test_cmdbuf(&dev);
      struct hk_cs cs_hq, cs_hr;

      init_host_qcopy_test_cs(&cs_hq, cb1, &base_op, 5, false);
      cs_hq.sync.seq = ++cb1->sync.next_seq;

      init_cdm_cs(&cs_hr);
      cs_hr.cmd = cb2;
      cs_hr.sync.heap_reset_only = true;
      cs_hr.sync.heap_slot = 1;
      cs_hr.sync.kind = 0;
      cs_hr.sync.seq = ++cb2->sync.next_seq;
      list_addtail(&cs_hr.node, &cb2->control_streams);

      struct hk_cmd_buffer *cmds[] = {cb1, cb2};
      bool mask[2] = {true, true};
      unsigned op_cnt = 99;
      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, mask, NULL, 2,
                                             &op_cnt) == 0);
      assert(!mask[0] && !mask[1] && op_cnt == 0);

      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.sync.submitted[HK_SYNC_CDM] = 10;
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 10};
      struct hk_sync_resolved resolved[2] = {0};
      assert(hk_sync_resolve_submit_ex(&q, cmds, 2, false, false, 0, resolved,
                                       NULL));
      struct hk_sync_queue q_snap = q.sync;
      struct hk_sync_resolved res_snap[2];
      memcpy(res_snap, resolved, sizeof(res_snap));
      uint32_t cdm_cnt = 2;
      bool force_mask[2] = {true, false};
      struct hk_sync_cdm_remap map[4] = {0};
      assert(hk_sync_strip_host_qcopies(&q.sync, cmds, 2, false, prior_base,
                                        &cdm_cnt, resolved, 2, force_mask,
                                        map) == 0);
      assert(cdm_cnt == 2);
      assert(memcmp(&q.sync, &q_snap, sizeof(q_snap)) == 0);
      assert(memcmp(resolved, res_snap, sizeof(res_snap)) == 0);

      util_dynarray_fini(&cs_hq.query_access_ranges);
      util_dynarray_fini(&cs_hq.host_qcopies);
      util_dynarray_fini(&cs_hq.qcopy_dst_writes);
      free(cb1);
      free(cb2);
   }

   /* 2. Stripping a leading host-qcopy CDM preserves pre-existing unretired
    * last_absolute[XFER][CDM] and tail[COMPUTE][CDM] ordinals monotonically. */
   {
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.sync.submitted[HK_SYNC_CDM] = 1;
      q.sync.last_absolute[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = 1;
      q.sync.tail[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = 1;

      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);
      struct hk_cs cs_hq;
      init_host_qcopy_test_cs(&cs_hq, cb, &base_op, 1, false);
      cs_hq.sync.kind = HK_SYNC_XFER;
      cs_hq.sync.seq = ++cb->sync.next_seq;
      cb->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = &cs_hq;
      hk_sync_barrier(cb, HK_SYNC_XFER, HK_SYNC_COMPUTE);

      assert(hk_sync_prepare_host_qcopies(&q, 1, 1));
      uint32_t cdm_cnt = 1;
      bool strip_mask[1] = {true};
      bool tail_raised = false;
      assert(hk_sync_resolve_host_qcopies(&q, &cb, 1, false, false, 0, &cdm_cnt,
                                          1, strip_mask, 1, &tail_raised));
      assert(cdm_cnt == 0);
      assert(q.sync.submitted[HK_SYNC_CDM] == 1);
      assert(q.sync.last_absolute[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] ==
             1);
      assert(q.sync.tail[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] == 1);

      util_dynarray_fini(&q.qcopy_remap);
      util_dynarray_fini(&q.sync_resolved);
      util_dynarray_fini(&cs_hq.query_access_ranges);
      util_dynarray_fini(&cs_hq.host_qcopies);
      util_dynarray_fini(&cs_hq.qcopy_dst_writes);
      free(cb);
   }
}

#define T(name, cond)                                                          \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, name,  \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static void
init_stream_ts_qreset_cs(struct hk_cs *cs, struct hk_cmd_buffer *cmd,
                         struct hk_query_pool *pool, uint32_t first_query,
                         uint32_t query_count)
{
   init_cdm_cs(cs);
   cs->cmd = cmd;
   cs->sync.kind = HK_SYNC_QRESET;
   cs->query_access = true;
   cs->stats.cmds = 1;
   cs->stats.calls = 0;
   cs->stats.query_reset_dispatches = 1;
   cs->stats.query_reset_queries = query_count;
   cs->ts_qresets = UTIL_DYNARRAY_INIT;
   struct hk_ts_query_reset rec = {
      .pool = pool,
      .first_query = first_query,
      .query_count = query_count,
   };
   util_dynarray_append(&cs->ts_qresets, rec);
   hk_cs_note_query_range(cs, pool->handle,
                          pool->query_start +
                             (uint64_t)first_query * pool->query_stride,
                          (uint64_t)query_count * pool->query_stride);
}

static void
check_host_qreset_stream_and_index(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.dev.host_qreset_enabled =
      hk_queue_host_qreset_supported(&env.dev.dev);
   T("host_qreset supported on G17P NO_QUERY_ACCESS",
     env.dev.host_qreset_enabled);

   struct agx_device virt_dev = env.dev.dev;
   virt_dev.is_virtio = true;
   T("host_qreset disabled on virtio",
     !hk_queue_host_qreset_supported(&virt_dev));

   struct agx_device no_nqa_dev = env.dev.dev;
   no_nqa_dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   T("host_qreset disabled without NO_QUERY_ACCESS",
     !hk_queue_host_qreset_supported(&no_nqa_dev));

   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);
   static const struct vk_sync_type base_sync_type = {
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_WAIT_ANY,
      .init = mock_sync_init,
      .finish = vk_drm_syncobj_finish,
      .signal = mock_sync_signal,
      .reset = mock_sync_reset,
   };
   env.pdev.syncobj_base_type = base_sync_type;
   env.pdev.syncobj_sync_type = base_sync_type;
   hk_gpu_waits_wrap_type(&env.pdev.syncobj_sync_type,
                          &env.pdev.syncobj_base_type);
   reset_mock_syncobj();

   struct hk_queue q1, q2;
   init_fake_queue(&q1, 1, 10);
   q1.drm.timeline_value = 15;
   q1.drm.empty_wait_syncobj = 3;
   q1.drm.ext_wait_syncobj = 6;
   q1.sync.exact_prior = true;
   init_fake_queue(&q2, 2, 20);
   q2.drm.timeline_value = 25;
   q2.drm.empty_wait_syncobj = 4;
   q2.drm.ext_wait_syncobj = 7;
   q2.sync.exact_prior = true;
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;
   mock_syncobj_points[6] = 0;

   alignas(8) uint64_t ts_slots[64];
   for (unsigned i = 0; i < ARRAY_SIZE(ts_slots); ++i)
      ts_slots[i] = 0x10000ull + i;
   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = ARRAY_SIZE(ts_slots);
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 77;
   ts_pool.bo_map = ts_slots;

   /* 1. Mixed CB: [Reset(Q0..Q3), Render(WriteTimestamp Q0..Q3)] ->
    *    stream-level stripping drops the CDM reset stream to 0 CDM kicks,
    *    remaps the render's CDM dep cleanly, and host-zeroes Q0..Q3. */
   {
      struct hk_cmd_buffer *cb = calloc(1, sizeof(*cb));
      T("alloc mixed cb", cb != NULL);
      cb->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cb->vk.base.device = &env.dev.vk;
      list_inithead(&cb->control_streams);

      struct hk_cs cs_reset, cs_render;
      init_stream_ts_qreset_cs(&cs_reset, cb, &ts_pool, 0, 4);
      cs_reset.sync.seq = 1;
      list_addtail(&cs_reset.node, &cb->control_streams);

      memset(&cs_render, 0, sizeof(cs_render));
      cs_render.cmd = cb;
      cs_render.type = HK_CS_VDM;
      cs_render.sync.seq = 2;
      cs_render.sync.kind = HK_SYNC_GFX | HK_SYNC_STAMP;
      cs_render.sync.dep[HK_SYNC_CDM].cut = &cs_reset;
      cs_render.timestamp.end = (struct agx_timestamp_req){
         .handle = ts_pool.handle,
         .offset_B = 0,
      };
      list_addtail(&cs_render.node, &cb->control_streams);

      T("pure ts_qreset cs recognized", hk_cs_is_pure_ts_qreset(&cs_reset));
      T("render cs not pure ts_qreset", !hk_cs_is_pure_ts_qreset(&cs_render));

      /* M5/Gen1 precompiled query-reset dispatches populate cs->compute_resources;
       * a pure timestamp-reset CDM stream must still qualify for host_qreset
       * elision (the GPU stream and its resource list are never submitted). */
      cs_reset.compute_resources = UTIL_DYNARRAY_INIT;
      struct drm_asahi_compute_program dummy_prog = {.threads = 32};
      util_dynarray_append(&cs_reset.compute_resources, dummy_prog);
      T("pure ts_qreset cs with compute_resources recognized",
        hk_cs_is_pure_ts_qreset(&cs_reset));
      util_dynarray_fini(&cs_reset.compute_resources);

      bool strip_mask[2] = {false, false};
      unsigned reset_cnt = 0, fb_cnt = 0;
      struct hk_cmd_buffer *cmds[1] = {cb};
      unsigned stripped = hk_host_qreset_select_streams(
         cmds, 1, strip_mask, 2, &reset_cnt, &fb_cnt);
      T("mixed CB strips reset stream", stripped == 1 && reset_cnt == 1 &&
                                           fb_cnt == 0 && strip_mask[0] &&
                                           !strip_mask[1]);

      struct hk_queue q_sync = {0};
      q_sync.sync.exact_prior = true;
      T("prepare host_qcopy/qreset buffers",
        hk_sync_prepare_host_qcopies(&q_sync, 2, 1));
      uint32_t cdm_cnt = 1;
      bool tail_raised = false;
      bool res_ok = hk_sync_resolve_host_qcopies(
         &q_sync, cmds, 1, false, false, 0, &cdm_cnt, 2, strip_mask, 1,
         &tail_raised);
      T("sync strip drops CDM count to 0", res_ok && cdm_cnt == 0);
      const struct hk_sync_resolved *res = q_sync.sync_resolved.data;
      T("stripped reset index is 0", res[0].index == 0);
      T("render CDM dep remapped to NONE",
        res[1].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           res[1].prior[HK_SYNC_CDM] == 0);

      hk_host_reset_timestamp_queries(cs_reset.ts_qresets.data, 1);
      T("Q0..Q3 zeroed to UNAVAILABLE",
        ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE &&
           ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
           ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE &&
           ts_slots[3] == LIBAGX_QUERY_UNAVAILABLE &&
           ts_slots[4] == 0x10004ull);

      util_dynarray_fini(&q_sync.sync_resolved);
      util_dynarray_fini(&q_sync.qcopy_remap);
      util_dynarray_fini(&cs_reset.ts_qresets);
      util_dynarray_fini(&cs_reset.query_access_ranges);
      free(cb);
   }

   /* 2. Same-submit [Write(Q0), Reset(Q0), Write(Q0)] -> falls back safely. */
   {
      struct hk_cmd_buffer *cb = calloc(1, sizeof(*cb));
      T("alloc WAW cb", cb != NULL);
      cb->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cb->vk.base.device = &env.dev.vk;
      list_inithead(&cb->control_streams);

      struct hk_cs cs_w0, cs_rst, cs_w1;
      init_cdm_cs(&cs_w0);
      cs_w0.cmd = cb;
      cs_w0.sync.seq = 1;
      cs_w0.sync.kind = HK_SYNC_STAMP;
      cs_w0.timestamp.end = (struct agx_timestamp_req){
         .handle = ts_pool.handle,
         .offset_B = 0,
      };
      list_addtail(&cs_w0.node, &cb->control_streams);

      init_stream_ts_qreset_cs(&cs_rst, cb, &ts_pool, 0, 1);
      cs_rst.sync.seq = 2;
      list_addtail(&cs_rst.node, &cb->control_streams);

      init_cdm_cs(&cs_w1);
      cs_w1.cmd = cb;
      cs_w1.sync.seq = 3;
      cs_w1.sync.kind = HK_SYNC_STAMP;
      cs_w1.timestamp.end = (struct agx_timestamp_req){
         .handle = ts_pool.handle,
         .offset_B = 0,
      };
      list_addtail(&cs_w1.node, &cb->control_streams);

      bool strip_mask[3] = {true, true, true};
      unsigned reset_cnt = 0, fb_cnt = 0;
      struct hk_cmd_buffer *cmds[1] = {cb};
      unsigned stripped = hk_host_qreset_select_streams(
         cmds, 1, strip_mask, 3, &reset_cnt, &fb_cnt);
      T("same-submit [Write(Q0), Reset(Q0), Write(Q0)] falls back",
        stripped == 0 && reset_cnt == 0 && fb_cnt == 1 && !strip_mask[1]);

      /* 2b. Same-submit [Copy(Q0), Reset(Q0)] -> falls back safely (WAR). */
      cs_w0.timestamp.end = (struct agx_timestamp_req){0};
      cs_w0.query_access = true;
      hk_cs_note_query_range(&cs_w0, ts_pool.handle, 0, sizeof(uint64_t));
      stripped = hk_host_qreset_select_streams(cmds, 1, strip_mask, 3,
                                               &reset_cnt, &fb_cnt);
      T("same-submit [Copy(Q0), Reset(Q0)] falls back (WAR)",
        stripped == 0 && reset_cnt == 0 && fb_cnt == 1 && !strip_mask[1]);

      /* 2c. Same-submit [Write(Q0), Reset(Q1), Write(Q1)] (disjoint!) ->
       *     strips Reset(Q1) cleanly and preserves VDM transitive dep. */
      util_dynarray_clear(&cs_w0.query_access_ranges);
      cs_w0.query_access = false;
      cs_w0.type = HK_CS_VDM;
      cs_w0.sync.kind = HK_SYNC_GFX | HK_SYNC_STAMP;
      cs_w0.timestamp.end = (struct agx_timestamp_req){
         .handle = ts_pool.handle,
         .offset_B = 0,
      };
      util_dynarray_clear(&cs_rst.ts_qresets);
      util_dynarray_clear(&cs_rst.query_access_ranges);
      struct hk_ts_query_reset r1 = {
         .pool = &ts_pool,
         .first_query = 1,
         .query_count = 1,
      };
      util_dynarray_append(&cs_rst.ts_qresets, r1);
      hk_cs_note_query_range(&cs_rst, ts_pool.handle, sizeof(uint64_t),
                             sizeof(uint64_t));
      cs_rst.sync.dep[HK_SYNC_VDM].cut = &cs_w0;
      cs_w1.sync.dep[HK_SYNC_CDM].cut = &cs_rst;
      cs_w1.timestamp.end.offset_B = sizeof(uint64_t);

      stripped = hk_host_qreset_select_streams(cmds, 1, strip_mask, 3,
                                               &reset_cnt, &fb_cnt);
      T("disjoint [Write(Q0), Reset(Q1), Write(Q1)] strips Reset(Q1)",
        stripped == 1 && reset_cnt == 1 && fb_cnt == 0 && !strip_mask[0] &&
           strip_mask[1] && !strip_mask[2]);

      struct hk_queue q_disj = {0};
      q_disj.sync.exact_prior = true;
      T("prepare disjoint sync buffers",
        hk_sync_prepare_host_qcopies(&q_disj, 3, 2));
      uint32_t cdm_cnt = 2;
      bool tail_raised = false;
      T("disjoint sync strip succeeds",
        hk_sync_resolve_host_qcopies(&q_disj, cmds, 1, false, false, 0,
                                     &cdm_cnt, 3, strip_mask, 1, &tail_raised));
      T("disjoint CDM count drops from 2 to 1", cdm_cnt == 1);
      const struct hk_sync_resolved *res = q_disj.sync_resolved.data;
      T("transitive VDM dep preserved onto Write(Q1)",
        res[2].barrier[HK_SYNC_VDM] == 1);

      util_dynarray_fini(&q_disj.sync_resolved);
      util_dynarray_fini(&q_disj.qcopy_remap);
      util_dynarray_fini(&cs_w0.query_access_ranges);
      util_dynarray_fini(&cs_rst.ts_qresets);
      util_dynarray_fini(&cs_rst.query_access_ranges);
      free(cb);
   }

   /* 3. SIMULTANEOUS_USE CB re-submitted twice without mutating recorded CB
    *    + HK_HOST_QRESET=0 escape hatch + >16 resets per CB (no overflow!). */
   {
      struct hk_cmd_buffer *cb = calloc(1, sizeof(*cb));
      T("alloc simultaneous cb", cb != NULL);
      cb->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cb->vk.base.device = &env.dev.vk;
      cb->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      list_inithead(&cb->control_streams);

      struct hk_cs cs;
      init_cdm_cs(&cs);
      cs.cmd = cb;
      cs.sync.kind = HK_SYNC_QRESET;
      cs.query_access = true;
      cs.ts_qresets = UTIL_DYNARRAY_INIT;
      const unsigned n_resets = 20;
      for (unsigned r = 0; r < n_resets; ++r) {
         struct hk_ts_query_reset rec = {
            .pool = &ts_pool,
            .first_query = r * 2,
            .query_count = 2,
         };
         util_dynarray_append(&cs.ts_qresets, rec);
         hk_cs_note_query_range(&cs, ts_pool.handle,
                                (uint64_t)(r * 2) * sizeof(uint64_t),
                                2 * sizeof(uint64_t));
         if (r < HK_CMD_TS_QRESET_INLINE)
            cb->ts_qreset_inline[cb->ts_qreset_inline_count++] = rec;
      }
      cs.stats.cmds = n_resets;
      cs.stats.query_reset_dispatches = n_resets;
      cs.stats.query_reset_queries = n_resets * 2;
      list_addtail(&cs.node, &cb->control_streams);

      T("20-reset CB accepted without overflow", hk_cmd_is_pure_ts_qreset(cb));

      struct vk_command_buffer *cbs[1] = {&cb->vk};
      struct vk_queue_submit submit = {
         .command_buffer_count = 1,
         .command_buffers = cbs,
      };

      /* HK_HOST_QRESET=0 escape hatch retains GPU reset stream. */
      ts_slots[0] = 0xaaaa;
      ts_slots[39] = 0xbbbb;
      env.dev.host_qreset_enabled = false;
      unsigned elided = 99;
      bool untouched = true;
      VkResult vr = hk_queue_try_host_reset_submit(&env.dev, &q1, &submit,
                                                   &elided, &untouched);
      T("HK_HOST_QRESET=0 retains GPU reset",
        vr == VK_SUCCESS && elided == 0 && ts_slots[0] == 0xaaaa &&
           ts_slots[39] == 0xbbbb);

      /* Enable again and submit the same SIMULTANEOUS_USE CB twice. */
      env.dev.host_qreset_enabled = true;
      for (unsigned iter = 0; iter < 2; ++iter) {
         for (unsigned s = 0; s < 40; ++s)
            ts_slots[s] = 0x20000ull + iter * 100 + s;
         elided = 0;
         untouched = true;
         vr = hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                             &untouched);
         T("SIMULTANEOUS_USE elision succeeds",
           vr == VK_SUCCESS && elided == 1 && !untouched);
         T("all 40 slots zeroed across 20 resets",
           ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE &&
              ts_slots[19] == LIBAGX_QUERY_UNAVAILABLE &&
              ts_slots[39] == LIBAGX_QUERY_UNAVAILABLE &&
              ts_slots[40] == 0x10028ull);
         T("recorded CB immutable across re-submits",
           hk_cmd_is_pure_ts_qreset(cb) && cs.stats.cmds == n_resets &&
              util_dynarray_num_elements(&cs.ts_qresets,
                                         struct hk_ts_query_reset) == n_resets);
      }

      /* 4. Non-timestamp pool (OCCLUSION) is never stripped. */
      struct hk_query_pool oq_pool = ts_pool;
      oq_pool.vk.query_type = VK_QUERY_TYPE_OCCLUSION;
      struct hk_cmd_buffer *oq_cb = calloc(1, sizeof(*oq_cb));
      T("alloc oq cb", oq_cb != NULL);
      oq_cb->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      oq_cb->vk.base.device = &env.dev.vk;
      list_inithead(&oq_cb->control_streams);
      struct hk_cs oq_cs;
      init_stream_ts_qreset_cs(&oq_cs, oq_cb, &oq_pool, 0, 2);
      list_addtail(&oq_cs.node, &oq_cb->control_streams);
      T("occlusion pool never pure ts_qreset cs",
        !hk_cs_is_pure_ts_qreset(&oq_cs));
      T("occlusion pool never pure ts_qreset cmd",
        !hk_cmd_is_pure_ts_qreset(oq_cb));
      bool oq_mask[1] = {true};
      struct hk_cmd_buffer *oq_cmds[1] = {oq_cb};
      T("occlusion pool never selected for host_qreset",
        hk_host_qreset_select_streams(oq_cmds, 1, oq_mask, 1, NULL, NULL) == 0);
      util_dynarray_fini(&oq_cs.ts_qresets);
      util_dynarray_fini(&oq_cs.query_access_ranges);
      free(oq_cb);

      /* 5. Wait-only ext_wait_syncobj:
       *    (a) HK_HOST_QRESET=0 must NOT transfer onto ext_wait_syncobj and
       *        must still set external_wait_point cleanly.
       *    (b) HK_HOST_QRESET=1 transfers materialized waits onto
       *        ext_wait_syncobj, sets BOTH external_wait_point (preserving
       *        upstream hk_queue_has_pending_external_wait() /
       *        HK_GPU_WAITS_PURE_GPU_INTERNAL semantics) and
       *        ext_wait_pending_point, blocks host_qreset while unsignalled,
       *        and unblocks host_qreset immediately once ext_wait_syncobj
       *        signals even while GPU frame on q1.drm.syncobj (10 < 15) is
       *        still in flight. */
      struct vk_drm_syncobj ext_bin_wait = {
         .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
         .syncobj = 55,
      };
      T("init ext_bin_wait",
        env.pdev.syncobj_sync_type.init(&env.dev.vk, &ext_bin_wait.base, 0) ==
           VK_SUCCESS);
      mock_syncobj_binary_signalled[55] = false;
      struct vk_sync_wait ext_wait = {
         .sync = &ext_bin_wait.base,
         .wait_value = 0,
      };
      struct vk_queue_submit ext_submit = {
         .wait_count = 1,
         .waits = &ext_wait,
      };

      /* (a) HK_HOST_QRESET=0: no drmSyncobjTransfer, external_wait_point set. */
      env.dev.host_qreset_enabled = false;
      mock_transfer_count = 0;
      uint64_t ext_pt = 99;
      bool tracked =
         hk_queue_track_external_waits(&env.dev, &q1, &ext_submit, &ext_pt);
      T("HK_HOST_QRESET=0 skips ext_wait transfer",
        !tracked && ext_pt == 0 && mock_transfer_count == 0);
      hk_queue_note_external_wait_submit(&q1, tracked, ext_pt);
      T("HK_HOST_QRESET=0 still sets external_wait_point cleanly",
        q1.drm.external_wait_point == q1.drm.timeline_value &&
           q1.drm.ext_wait_pending_point == 0 &&
           q1.drm.ext_wait_covered_point == 0);
      T("HK_HOST_QRESET=0 blocks both external_wait helpers until GPU retires",
        hk_queue_has_pending_external_wait(&env.dev, &q1) &&
           hk_queue_has_pending_external_wait_for_qreset(&env.dev, &q1));
      /* Retire point 15 and advance timeline for next submit. */
      mock_syncobj_points[1] = q1.drm.timeline_value;
      T("retiring GPU clears external_wait_point",
        !hk_queue_has_pending_external_wait(&env.dev, &q1) &&
           q1.drm.external_wait_point == 0);

      /* (b) HK_HOST_QRESET=1: tracks materialized wait while preserving
       *     external_wait_point for hk_queue_has_pending_external_wait(). */
      env.dev.host_qreset_enabled = true;
      q1.drm.timeline_value = 16;
      mock_syncobj_points[1] = 15;
      mock_syncobj_points[6] = 0;
      mock_transfer_count = 0;
      ext_pt = 0;
      tracked =
         hk_queue_track_external_waits(&env.dev, &q1, &ext_submit, &ext_pt);
      T("HK_HOST_QRESET=1 transfers materialized external wait",
        tracked && ext_pt == 1 && mock_transfer_count == 1 &&
           mock_transfers[0].dst_handle == q1.drm.ext_wait_syncobj &&
           mock_transfers[0].dst_point == 1 &&
           mock_transfers[0].src_handle == 55);
      hk_queue_note_external_wait_submit(&q1, tracked, ext_pt);
      T("tracked wait sets both external_wait_point and ext_wait_pending_point",
        q1.drm.external_wait_point == 16 &&
           q1.drm.ext_wait_pending_point == 1 &&
           q1.drm.ext_wait_covered_point == 16);

      ts_slots[0] = 0xdddd;
      elided = 99;
      vr = hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                          &untouched);
      T("unsignalled ext_wait_syncobj blocks host_qreset",
        vr == VK_SUCCESS && elided == 0 && ts_slots[0] == 0xdddd);

      mock_syncobj_points[6] = 1;
      elided = 0;
      vr = hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                          &untouched);
      T("signalled ext_wait_syncobj unblocks host_qreset despite GPU in-flight",
        vr == VK_SUCCESS && elided == 1 &&
           ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE &&
           q1.drm.ext_wait_pending_point == 0);
      T("upstream hk_queue_has_pending_external_wait() stays true until GPU retires",
        hk_queue_has_pending_external_wait(&env.dev, &q1) &&
           q1.drm.external_wait_point == 16);
      mock_syncobj_points[1] = 16;
      T("upstream hk_queue_has_pending_external_wait() clears once GPU retires",
        !hk_queue_has_pending_external_wait(&env.dev, &q1) &&
           q1.drm.external_wait_point == 0 &&
           q1.drm.ext_wait_covered_point == 0);

      util_dynarray_fini(&cs.ts_qresets);
      util_dynarray_fini(&cs.query_access_ranges);
      free(cb);
   }

   /* 6. O(1) hash lookup with > 4096 unrelated live pending stamps:
    *    5000 live timestamps on slots [100..5099] on q2 must NOT cause a false
    *    HK_HOST_QRESET_CONFLICT_BUDGET when resetting [0..4), while an
    *    overlapping reset of [2500..2502) MUST detect HK_HOST_QRESET_CONFLICT_STAMP. */
   {
      alignas(8) uint64_t *big_slots = calloc(5200, sizeof(uint64_t));
      T("alloc big_slots", big_slots != NULL);
      struct hk_query_pool big_pool;
      memset(&big_pool, 0, sizeof(big_pool));
      big_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
      big_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
      big_pool.vk.query_count = 5200;
      big_pool.query_start = 0;
      big_pool.query_stride = sizeof(uint64_t);
      big_pool.handle = 99;
      big_pool.bo_map = big_slots;

      for (uint32_t s = 100; s < 5100; ++s) {
         hk_query_stamps_note_req(&env.dev, &q2, 24, big_pool.handle,
                                  s * sizeof(uint64_t));
      }

      const struct hk_ts_query_reset disjoint_resets[2] = {
         {.pool = &big_pool, .first_query = 0, .query_count = 2},
         {.pool = &big_pool, .first_query = 2, .query_count = 2},
      };
      enum hk_host_qreset_conflict reason = HK_HOST_QRESET_CONFLICT_UNAVAILABLE;
      bool conflict = hk_query_stamps_host_reset_conflict(
         &env.dev, disjoint_resets, 2, &reason);
      T("5000 unrelated pending stamps do NOT hit budget conflict",
        !conflict && reason == HK_HOST_QRESET_OK);

      const struct hk_ts_query_reset overlap_reset = {
         .pool = &big_pool,
         .first_query = 2500,
         .query_count = 2,
      };
      reason = HK_HOST_QRESET_OK;
      conflict = hk_query_stamps_host_reset_conflict(&env.dev, &overlap_reset,
                                                     1, &reason);
      T("overlapping slot 2500 detects STAMP conflict in O(1)",
        conflict && reason == HK_HOST_QRESET_CONFLICT_STAMP);

      /* Retiring q2 clears conflict cleanly. */
      mock_syncobj_points[2] = 24;
      reason = HK_HOST_QRESET_CONFLICT_UNAVAILABLE;
      conflict = hk_query_stamps_host_reset_conflict(&env.dev, &overlap_reset,
                                                     1, &reason);
      T("retiring q2 clears overlapping STAMP conflict",
        !conflict && reason == HK_HOST_QRESET_OK);

      free(big_slots);
   }

   /* 9. Single-CB GPU->HOST visibility flush after disjoint ts_qreset:
    *    dispatch (cs0) -> write_ts(Q0) -> reset(Q1) (cs1, open) ->
    *    barrier(COMPUTE_WRITE -> HOST_READ).
    *    hk_sync_host_flush() MUST NOT absorb the flush into elision-eligible
    *    cs1; it must defer to cmd->sync.host_flush_kinds so stripping cs1
    *    never drops the GPU->HOST flush. Also verify belt-and-suspenders
    *    cs->has_host_flush rejection in hk_cs_is_pure_ts_qreset(). */
   {
      struct hk_cmd_buffer *cb = calloc(1, sizeof(*cb));
      T("alloc single-CB host_flush cb", cb != NULL);
      cb->vk.base.device = &env.dev.vk;
      list_inithead(&cb->control_streams);

      struct hk_cs cs0, cs1;
      init_cdm_cs(&cs0);
      cs0.cmd = cb;
      cs0.sync.kind = HK_SYNC_COMPUTE;
      cs0.sync.seq = ++cb->sync.next_seq;
      cs0.stats.cmds = 1;
      cs0.timestamp.end.handle = ts_pool.handle;
      cs0.timestamp.end.offset_B = 0; /* Q0 */
      cb->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = &cs0;
      cb->sync.last_any[HK_SYNC_CDM] = &cs0;
      list_addtail(&cs0.node, &cb->control_streams);

      init_stream_ts_qreset_cs(&cs1, cb, &ts_pool, 1, 1); /* disjoint Q1 */
      cs1.sync.seq = ++cb->sync.next_seq;
      cb->sync.last[util_logbase2(HK_SYNC_QRESET)][HK_SYNC_CDM] = &cs1;
      cb->sync.last_any[HK_SYNC_CDM] = &cs1;
      list_addtail(&cs1.node, &cb->control_streams);
      cb->current_cs.cs = &cs1;

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };

      struct hk_cs *absorbed = hk_sync_host_flush(cb, &dep);
      T("single-CB host flush not absorbed into ts_qreset stream",
        absorbed == NULL);
      T("single-CB host flush deferred in host_flush_kinds",
        (cb->sync.host_flush_kinds & HK_SYNC_COMPUTE) != 0);
      T("cs1 remains unflagged for has_host_flush", !cs1.has_host_flush);

      /* Disjoint Q1 reset stream is still strippable while host_flush_kinds
       * guarantees the GPU->HOST flush executes at submit end. */
      bool mask[2] = {false, false};
      unsigned reset_cnt = 0;
      T("disjoint cs1 strippable with deferred host flush preserved",
        hk_host_qreset_select_streams(&cb, 1, mask, 2, &reset_cnt, NULL) == 1 &&
           !mask[0] && mask[1] && reset_cnt == 1);

      /* Belt-and-suspenders: if a stream carries has_host_flush, never treat
       * it as a pure ts_qreset stream or strip it. */
      cs1.has_host_flush = true;
      T("has_host_flush disqualifies hk_cs_is_pure_ts_qreset",
        !hk_cs_is_pure_ts_qreset(&cs1));
      T("has_host_flush blocks hk_host_qreset_select_streams",
        hk_host_qreset_select_streams(&cb, 1, mask, 2, &reset_cnt, NULL) == 0 &&
           !mask[1]);

      util_dynarray_fini(&cs1.ts_qresets);
      util_dynarray_fini(&cs1.query_access_ranges);
      free(cb);
   }

   /* 10. Cross-CB GPU->HOST visibility flush after pure ts_qreset:
    *     CB1 = [reset(Q0), barrier(COMPUTE_WRITE -> HOST_READ)].
    *     hk_sync_host_flush() must defer into CB1->sync.host_flush_kinds so
    *     hk_cmd_is_pure_ts_qreset(CB1) returns false and the whole-CB
    *     empty-submit fast path never elides the host flush. */
   {
      struct hk_cmd_buffer *cb1 = calloc(1, sizeof(*cb1));
      T("alloc cross-CB host_flush cb1", cb1 != NULL);
      cb1->vk.base.device = &env.dev.vk;
      list_inithead(&cb1->control_streams);

      struct hk_cs cs_r;
      init_stream_ts_qreset_cs(&cs_r, cb1, &ts_pool, 0, 1);
      cs_r.sync.seq = ++cb1->sync.next_seq;
      cb1->sync.last[util_logbase2(HK_SYNC_QRESET)][HK_SYNC_CDM] = &cs_r;
      cb1->sync.last_any[HK_SYNC_CDM] = &cs_r;
      list_addtail(&cs_r.node, &cb1->control_streams);
      cb1->current_cs.cs = &cs_r;

      T("cross-CB pure reset before host barrier",
        hk_cmd_is_pure_ts_qreset(cb1));

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };

      struct hk_cs *absorbed = hk_sync_host_flush(cb1, &dep);
      T("cross-CB host flush not absorbed into sole ts_qreset stream",
        absorbed == NULL);
      T("cross-CB host flush recorded in host_flush_kinds",
        (cb1->sync.host_flush_kinds & HK_SYNC_COMPUTE) != 0);
      T("cross-CB with deferred host flush is NOT pure ts_qreset",
        !hk_cmd_is_pure_ts_qreset(cb1));

      /* Belt-and-suspenders: even if host_flush_kinds were 0, has_host_flush
       * on the sole stream blocks hk_cmd_is_pure_ts_qreset(). */
      cb1->sync.host_flush_kinds = 0;
      cs_r.has_host_flush = true;
      T("cross-CB sole stream with has_host_flush is NOT pure ts_qreset",
        !hk_cmd_is_pure_ts_qreset(cb1));

      util_dynarray_fini(&cs_r.ts_qresets);
      util_dynarray_fini(&cs_r.query_access_ranges);
      free(cb1);
   }

   /* 11. Host flush must also refuse absorption into an open host_qcopy
    *     stream, and has_host_flush must disqualify hk_cs_is_pure_host_qcopy(). */
   {
      struct hk_cmd_buffer *cb = calloc(1, sizeof(*cb));
      T("alloc host_qcopy host_flush cb", cb != NULL);
      cb->vk.base.device = &env.dev.vk;
      list_inithead(&cb->control_streams);

      struct hk_cs cs_hq;
      init_cdm_cs(&cs_hq);
      cs_hq.cmd = cb;
      cs_hq.sync.kind = HK_SYNC_XFER;
      cs_hq.sync.seq = ++cb->sync.next_seq;
      cs_hq.query_access = true;
      cs_hq.stats.cmds = 1;
      cs_hq.stats.query_copy_dispatches = 1;
      cs_hq.query_copy_alias_gen_valid = true;
      cs_hq.query_copy_alias_gen = 7;
      cs_hq.host_qcopies = UTIL_DYNARRAY_INIT;
      struct hk_host_qcopy_op op = {
         .pool_handle = ts_pool.handle,
         .pool_offset = 0,
         .pool_stride = 8,
         .query_count = 1,
      };
      util_dynarray_append(&cs_hq.host_qcopies, op);
      list_addtail(&cs_hq.node, &cb->control_streams);
      cb->current_cs.cs = &cs_hq;

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };

      struct hk_cs *absorbed = hk_sync_host_flush(cb, &dep);
      T("host flush not absorbed into host_qcopy stream", absorbed == NULL);
      T("host flush deferred when open stream has host_qcopies",
        (cb->sync.host_flush_kinds & HK_SYNC_COMPUTE) != 0);
      T("pure host_qcopy before has_host_flush",
        hk_cs_is_pure_host_qcopy(&cs_hq, 7));
      cs_hq.has_host_flush = true;
      T("has_host_flush disqualifies hk_cs_is_pure_host_qcopy",
        !hk_cs_is_pure_host_qcopy(&cs_hq, 7));

      util_dynarray_fini(&cs_hq.host_qcopies);
      free(cb);
   }

   hk_gpu_waits_finish(&env.dev);
   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

struct host_qreset_tsan_ctx {
   struct hk_query_pool *pool;
   uint64_t *slots;
   uint32_t count;
   uint32_t iterations;
   uint32_t done;
};

static void *
host_qreset_tsan_writer(void *arg)
{
   struct host_qreset_tsan_ctx *ctx = arg;
   const struct hk_ts_query_reset reset = {
      .pool = ctx->pool,
      .first_query = 0,
      .query_count = ctx->count,
   };

   for (uint32_t iter = 0; iter < ctx->iterations; ++iter) {
      for (uint32_t q = 0; q < ctx->count; ++q) {
         const uint64_t val = 0x100000ull + (uint64_t)iter * ctx->count + q;
         __atomic_store_n(&ctx->slots[q], val, __ATOMIC_RELEASE);
      }
      hk_host_reset_timestamp_queries(&reset, 1);
   }

   __atomic_store_n(&ctx->done, 1, __ATOMIC_RELEASE);
   return NULL;
}

static void
check_host_qreset_concurrent_get_results(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);

   alignas(8) uint64_t ts_slots[16];
   for (unsigned i = 0; i < ARRAY_SIZE(ts_slots); ++i)
      ts_slots[i] = LIBAGX_QUERY_UNAVAILABLE;

   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.base.device = &env.dev.vk;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = ARRAY_SIZE(ts_slots);
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 88;
   ts_pool.bo_map = ts_slots;

   struct host_qreset_tsan_ctx ctx = {
      .pool = &ts_pool,
      .slots = ts_slots,
      .count = ARRAY_SIZE(ts_slots),
      .iterations = 10000,
      .done = 0,
   };

   pthread_t writer;
   T("spawn host_qreset TSan writer",
     pthread_create(&writer, NULL, host_qreset_tsan_writer, &ctx) == 0);

   uint64_t out[16][2];
   unsigned polls = 0;
   while (!__atomic_load_n(&ctx.done, __ATOMIC_ACQUIRE) || polls < 64) {
      const VkQueryResultFlags flags =
         (polls & 1)
            ? (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
            : (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_PARTIAL_BIT |
               VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
      VkResult vr = hk_GetQueryPoolResults(
         hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&ts_pool), 0,
         ARRAY_SIZE(ts_slots), sizeof(out), out, sizeof(out[0]), flags);
      T("concurrent hk_GetQueryPoolResults status ok",
        vr == VK_SUCCESS || vr == VK_NOT_READY);
      for (unsigned q = 0; q < ARRAY_SIZE(ts_slots); ++q) {
         if (out[q][1] != 0) {
            T("available timestamp result is never LIBAGX_QUERY_UNAVAILABLE",
              out[q][0] != LIBAGX_QUERY_UNAVAILABLE);
         }
      }
      polls++;
   }

   T("join host_qreset TSan writer", pthread_join(writer, NULL) == 0);
   query_test_env_fini(&env);
}
#undef T

static void
check_host_qcopy_robust_index_unshatter(void)
{
   struct hk_device dev = {
      .dev.chip = AGX_CHIP_G17P,
      .dev.params.features = UINT64_C(0x3597a6809dc07),
      .host_qcopy_enabled = true,
   };

   const struct hk_host_qcopy_op base_op = {
      .pool_handle = 42,
      .pool_offset = 0,
      .pool_stride = 8,
      .query_count = 1,
      .flags = VK_QUERY_RESULT_64_BIT,
      .dst_va = 0x90000,
      .dst_size = 64,
   };

   /* 1. Inline robust-index pre_gfx + VDM (no uses_heap, no heap_reset_only)
    *    followed by a pure host_qcopy CB: selects and strips host_qcopy cleanly
    *    with exact CDM ordinals. */
   {
      struct hk_cmd_buffer *cb1 = alloc_test_cmdbuf(&dev);
      struct hk_cmd_buffer *cb2 = alloc_test_cmdbuf(&dev);
      struct hk_cs cs_pre, cs_vdm, cs_hq;

      init_cdm_cs(&cs_pre);
      cs_pre.cmd = cb1;
      cs_pre.stats.cmds = 1;
      cs_pre.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      cs_pre.sync.seq = ++cb1->sync.next_seq;
      list_addtail(&cs_pre.node, &cb1->control_streams);

      init_vdm_cs(&cs_vdm);
      cs_vdm.cmd = cb1;
      cs_vdm.stats.cmds = 1;
      cs_vdm.sync.kind = HK_SYNC_GFX;
      cs_vdm.sync.seq = ++cb1->sync.next_seq;
      cs_vdm.sync.dep[HK_SYNC_CDM].cut = &cs_pre;
      cs_vdm.sync.dep_ta[HK_SYNC_CDM].cut = &cs_pre;
      list_addtail(&cs_vdm.node, &cb1->control_streams);

      init_host_qcopy_test_cs(&cs_hq, cb2, &base_op, 5, false);
      cs_hq.sync.kind = HK_SYNC_XFER;
      cs_hq.sync.seq = ++cb2->sync.next_seq;

      struct hk_cmd_buffer *cmds[] = {cb1, cb2};
      bool strip_mask[3] = {0};
      unsigned op_cnt = 0;
      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, strip_mask, NULL, 3,
                                             &op_cnt) == 1);
      assert(!strip_mask[0] && !strip_mask[1] && strip_mask[2] && op_cnt == 1);

      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      assert(hk_sync_prepare_host_qcopies(&q, 3, 2));
      uint32_t cdm_cnt = 2;
      bool tail_raised = false;
      assert(hk_sync_resolve_host_qcopies(&q, cmds, 2, false, false, 0, &cdm_cnt,
                                          3, strip_mask, 1, &tail_raised));
      assert(cdm_cnt == 1);
      assert(q.sync.submitted[HK_SYNC_CDM] == 1);
      assert(q.sync.submitted[HK_SYNC_VDM] == 1);

      util_dynarray_fini(&q.qcopy_remap);
      util_dynarray_fini(&q.sync_resolved);
      util_dynarray_fini(&cs_hq.query_access_ranges);
      util_dynarray_fini(&cs_hq.host_qcopies);
      util_dynarray_fini(&cs_hq.qcopy_dst_writes);
      free(cb1);
      free(cb2);
   }

   /* 2. Non-deferrable heap CB (uses_heap=true, promoted post_gfx with
    *    heap_reset_only=false and non-overlapping LIBAGX_IMM_WRITE_HEAP_RESET)
    *    allows host_qcopy, still rejects when heap_reset_only=true (#2212
    *    invariant!), and still catches WAW dst overlap on
    *    LIBAGX_IMM_WRITE_HEAP_RESET. */
   {
      struct hk_cmd_buffer *cb1 = alloc_test_cmdbuf(&dev);
      struct hk_cmd_buffer *cb2 = alloc_test_cmdbuf(&dev);
      struct hk_cs cs_hq, cs_pre, cs_vdm, cs_post;

      init_host_qcopy_test_cs(&cs_hq, cb1, &base_op, 5, false);
      cs_hq.sync.kind = HK_SYNC_XFER;
      cs_hq.sync.seq = ++cb1->sync.next_seq;

      cb2->uses_heap = true;
      init_cdm_cs(&cs_pre);
      cs_pre.cmd = cb2;
      cs_pre.stats.cmds = 1;
      cs_pre.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      cs_pre.sync.seq = ++cb2->sync.next_seq;
      list_addtail(&cs_pre.node, &cb2->control_streams);

      init_vdm_cs(&cs_vdm);
      cs_vdm.cmd = cb2;
      cs_vdm.stats.cmds = 1;
      cs_vdm.sync.kind = HK_SYNC_GFX;
      cs_vdm.sync.seq = ++cb2->sync.next_seq;
      list_addtail(&cs_vdm.node, &cb2->control_streams);

      init_cdm_cs(&cs_post);
      cs_post.cmd = cb2;
      cs_post.stats.cmds = 1;
      cs_post.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      cs_post.sync.heap_reset_only = false;
      cs_post.sync.seq = ++cb2->sync.next_seq;
      const struct libagx_imm_write heap_imm = {
         .address = 0x400000,
         .value = 64,
         .kind = LIBAGX_IMM_WRITE_HEAP_RESET,
      };
      util_dynarray_append(&cs_post.imm_writes, heap_imm);
      list_addtail(&cs_post.node, &cb2->control_streams);

      struct hk_cmd_buffer *cmds[] = {cb1, cb2};
      bool strip_mask[4] = {0};
      uint8_t fb_reasons[4] = {0};
      unsigned op_cnt = 0;
      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, strip_mask, fb_reasons,
                                             4, &op_cnt) == 1);
      assert(strip_mask[0] && !strip_mask[1] && !strip_mask[2] &&
             !strip_mask[3] && op_cnt == 1);

      /* Flipping heap_reset_only=true must strictly reject (#2212 invariant). */
      cs_post.sync.heap_reset_only = true;
      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, strip_mask, fb_reasons,
                                             4, &op_cnt) == 0);
      assert(!strip_mask[0] && op_cnt == 0);
      cs_post.sync.heap_reset_only = false;

      /* Overlapping LIBAGX_IMM_WRITE_HEAP_RESET address must be caught as WAW. */
      struct libagx_imm_write *imm_ptr = cs_post.imm_writes.data;
      imm_ptr->address = base_op.dst_va;
      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, strip_mask, fb_reasons,
                                             4, &op_cnt) == 0);
      assert(!strip_mask[0] && fb_reasons[0] == HK_HOST_QCOPY_FB_SAME_WAW);
      imm_ptr->address = 0x400000;

      assert(hk_host_qcopy_select_streams_ex(cmds, 2, 5, strip_mask, fb_reasons,
                                             4, &op_cnt) == 1);

      util_dynarray_fini(&cs_post.imm_writes);
      util_dynarray_fini(&cs_hq.query_access_ranges);
      util_dynarray_fini(&cs_hq.host_qcopies);
      util_dynarray_fini(&cs_hq.qcopy_dst_writes);
      free(cb1);
      free(cb2);
   }
}

struct ts_alias_pub_arg {
   const struct hk_host_ts_alias_op *ops;
   unsigned count;
   int32_t start;
};

static int
ts_alias_pub_thread(void *data)
{
   struct ts_alias_pub_arg *arg = data;
   while (!p_atomic_read(&arg->start))
      thrd_yield();
   hk_host_ts_alias_execute(arg->ops, arg->count);
   return 0;
}

static void
check_host_ts_alias_and_hazards(void)
{
   reset_mock_syncobj();
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17P);
   env.dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.dev.host_qcopy_enabled = true;
   env.dev.ts_alias_pack_enabled = true;
   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);

   alignas(8) uint64_t ts_mem[16];
   for (unsigned i = 0; i < ARRAY_SIZE(ts_mem); ++i)
      ts_mem[i] = LIBAGX_QUERY_UNAVAILABLE;

   struct agx_va pool_va = {.addr = UINT64_C(0x4000000),
                            .size_B = sizeof(ts_mem)};
   struct agx_bo pool_bo = {
      .size = sizeof(ts_mem),
      .va = &pool_va,
      ._map = ts_mem,
   };
   p_atomic_set(&pool_bo.refcnt, 10);

   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = ARRAY_SIZE(ts_mem);
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 91;
   ts_pool.bo = &pool_bo;
   ts_pool.bo_map = ts_mem;

   /* 1. Chain of 10 consecutive host-published timestamps after a closed render
    *    stream collapses to 0 extra empty CDM kicks (8 inline + 1 dynarray
    *    overflow alias on the render stream) and fans out the exact 64-bit
    *    completion timestamp to all 10 slots. */
   {
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(cmd);
      cmd->vk.base.device = &env.dev.vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd->control_streams);
      hk_sync_reset(cmd);

      struct hk_cs *vdm = calloc(1, sizeof(*vdm));
      assert(vdm);
      vdm->type = HK_CS_VDM;
      vdm->cmd = cmd;
      vdm->stats.cmds = 4;
      vdm->sync.kind = HK_SYNC_GFX;
      list_addtail(&vdm->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, vdm, &vdm, false);

      /* Keep render_pack tail open to confirm aliasing preserves it. */
      cmd->render_pack.tail_open = true;
      cmd->render_pack.tail_stream = vdm;
      cmd->render_pack.tail_seq = vdm->sync.seq;
      cmd->render_pack.tail_next_seq = cmd->sync.next_seq;
      cmd->render_pack.tail_epoch = cmd->sync.epoch;

      for (unsigned q = 0; q < 10; ++q) {
         const VkPipelineStageFlags2 stage =
            (q == 9) ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
                     : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
         const struct agx_timestamp_req req = {
            .addr = pool_va.addr + q * sizeof(uint64_t),
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = q * (uint32_t)sizeof(uint64_t),
         };
         hk_sync_write_timestamp(cmd, stage, req);
      }

      /* 0 extra CDM carriers: still 1 stream with 9 aliases (8 inline + 1 ov). */
      assert(list_length(&cmd->control_streams) == 1);
      assert(vdm->timestamp.end.handle == ts_pool.handle &&
             vdm->timestamp.end.offset_B == 0);
      assert(vdm->timestamp.end_alias_inline_count ==
             HK_CS_TS_END_ALIASES_INLINE);
      assert(hk_cs_end_alias_count(vdm) == 9);
      assert(cmd->sync.has_end_aliases);
      assert(cmd->render_pack.tail_epoch == cmd->sync.epoch);

      /* Duplicate write to same aliased slot is idempotent (no duplicate). */
      const struct agx_timestamp_req dup_req = {
         .addr = pool_va.addr + 3 * sizeof(uint64_t),
         .pool_bo = &pool_bo,
         .pool_map = ts_mem,
         .handle = ts_pool.handle,
         .offset_B = 3 * (uint32_t)sizeof(uint64_t),
      };
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              dup_req);
      assert(list_length(&cmd->control_streams) == 1);
      assert(hk_cs_end_alias_count(vdm) == 9);

      /* Simulate kernel host publication of q0, then run host alias fanout. */
      const uint64_t stamp_val = UINT64_C(0x0000123456789abc);
      ts_mem[0] = stamp_val;
      struct hk_host_ts_alias_op ops[9];
      for (unsigned a = 0; a < 9; ++a) {
         const struct agx_timestamp_req *dst = hk_cs_end_alias_get(vdm, a);
         ops[a] = (struct hk_host_ts_alias_op){
            .src_bo = &pool_bo,
            .src_map = ts_mem,
            .src_handle = ts_pool.handle,
            .src_offset_B = 0,
            .dst_bo = dst->pool_bo,
            .dst_map = dst->pool_map,
            .dst_handle = dst->handle,
            .dst_offset_B = dst->offset_B,
         };
      }
      hk_host_ts_alias_execute(ops, 9);
      for (unsigned q = 0; q < 10; ++q)
         assert(ts_mem[q] == stamp_val);

      /* Victim/unwritten src leaves aliased dst unavailable. */
      ts_mem[0] = LIBAGX_QUERY_UNAVAILABLE;
      ts_mem[1] = LIBAGX_QUERY_UNAVAILABLE;
      hk_host_ts_alias_execute(&ops[0], 1);
      assert(ts_mem[1] == LIBAGX_QUERY_UNAVAILABLE);

      /* Concurrent host alias publication vs hk_GetQueryPoolResults polling
       * (exercises atomic acquire/release publication under TSan). */
      ts_mem[0] = stamp_val;
      for (unsigned q = 1; q < 10; ++q)
         __atomic_store_n(&ts_mem[q], LIBAGX_QUERY_UNAVAILABLE, __ATOMIC_RELEASE);
      struct ts_alias_pub_arg pub_arg = {
         .ops = ops,
         .count = 9,
         .start = 0,
      };
      thrd_t pub_thr;
      assert(thrd_create(&pub_thr, ts_alias_pub_thread, &pub_arg) ==
             thrd_success);
      p_atomic_set(&pub_arg.start, 1);
      uint64_t poll_out[9][2];
      for (;;) {
         memset(poll_out, 0, sizeof(poll_out));
         VkResult r = hk_GetQueryPoolResults(
            hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&ts_pool),
            1, 9, sizeof(poll_out), poll_out, sizeof(poll_out[0]),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
               VK_QUERY_RESULT_PARTIAL_BIT);
         assert(r == VK_SUCCESS || r == VK_NOT_READY);
         bool all_ready = true;
         for (unsigned q = 0; q < 9; ++q) {
            if (poll_out[q][1])
               assert(poll_out[q][0] == stamp_val);
            else
               all_ready = false;
         }
         if (all_ready)
            break;
         thrd_yield();
      }
      int pub_ret = 0;
      assert(thrd_join(pub_thr, &pub_ret) == thrd_success && pub_ret == 0);

      /* Verify hk_query_stamps_note_cs tracks every aliased slot too. */
      struct hk_queue q_note = {0};
      q_note.drm.syncobj = 1;
      p_atomic_set(&q_note.drm.signalled_value, 10);
      mock_syncobj_points[1] = 10;
      hk_query_stamps_note_cs(&env.dev, &q_note, 11, vdm);

      struct hk_ts_query_reset reset_alias = {
         .pool = &ts_pool,
         .first_query = 9,
         .query_count = 1,
      };
      enum hk_host_qreset_conflict reason = HK_HOST_QRESET_OK;
      assert(hk_query_stamps_host_reset_conflict(&env.dev, &reset_alias, 1,
                                                 &reason));
      assert(reason == HK_HOST_QRESET_CONFLICT_STAMP);

      /* hk_cs_destroy frees overflow dynarray cleanly. */
      list_del(&vdm->node);
      hk_cs_destroy(vdm);
      util_dynarray_fini(&cmd->sync_pass_records);
      free(cmd);
      hk_query_stamps_unbind(&env.dev, ts_pool.handle);
   }

   /* 2. Submit-time materialization regression tests:
    *    (a) SIMULTANEOUS_USE assigns sequential sync.submit_slot (0..N-1) to
    *        every copied stream and emitted carrier, resizes fb_reasons even
    *        when stripped_qcopy == 0, and hk_sync_resolve_submit() resolves
    *        all waits cleanly;
    *    (b) Repeated materialization (host-qcopy fallback re-entry) re-runs
    *        cleanly from the original unmodified submit without mutating it;
    *    (c) [Render1(T0 + alias T1), Render2(T2), GPU Copy(T0..T2)] orders
    *        T1's carrier right after Render1 and BEFORE Render2's T2, and
    *        makes both Render2 and GPU Copy wait on T1's carrier. */
   {
      static alignas(64) uint8_t carrier_buf[256];
      struct agx_va carrier_va = {
         .addr = UINT64_C(0x6000000),
         .size_B = sizeof(carrier_buf),
      };
      struct agx_bo carrier_bo = {
         .va = &carrier_va,
         ._map = carrier_buf,
         .size = sizeof(carrier_buf),
      };
      struct hk_queue q = {0};
      q.ts_carrier_bo = &carrier_bo;
      q.sync.exact_prior = true;

      /* (a) SIMULTANEOUS_USE + fb_reasons resize with stripped_qcopy == 0 */
      {
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(cmd);
         cmd->vk.base.device = &env.dev.vk;
         cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         cmd->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
         list_inithead(&cmd->control_streams);
         hk_sync_reset(cmd);

         struct hk_cs *r1 = calloc(1, sizeof(*r1));
         assert(r1);
         r1->type = HK_CS_VDM;
         r1->cmd = cmd;
         r1->stats.cmds = 1;
         r1->sync.kind = HK_SYNC_GFX;
         list_addtail(&r1->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r1, &r1, false);
         for (unsigned qi = 0; qi < 3; ++qi) {
            const struct agx_timestamp_req req = {
               .addr = pool_va.addr + qi * sizeof(uint64_t),
               .pool_bo = &pool_bo,
               .pool_map = ts_mem,
               .handle = ts_pool.handle,
               .offset_B = qi * (uint32_t)sizeof(uint64_t),
            };
            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                    req);
         }
         assert(hk_cs_end_alias_count(r1) == 2);

         struct hk_cs *r2 = calloc(1, sizeof(*r2));
         assert(r2);
         r2->type = HK_CS_VDM;
         r2->cmd = cmd;
         r2->stats.cmds = 1;
         r2->sync.kind = HK_SYNC_GFX;
         list_addtail(&r2->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r2, &r2, false);
         const struct agx_timestamp_req req3 = {
            .addr = pool_va.addr + 3 * sizeof(uint64_t),
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = 3 * (uint32_t)sizeof(uint64_t),
         };
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 req3);
         hk_sync_assign_submit_slots(cmd);
         hk_cmd_buffer_finalize_submit_flags(cmd);
         assert((cmd->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID) != 0);
         assert(cmd->submit_summary.last_mask[HK_SYNC_CDM] == 0);

         struct vk_command_buffer *in_cmds[1] = {&cmd->vk};
         struct vk_queue_submit src_sub = {
            .command_buffers = in_cmds,
            .command_buffer_count = 1,
         };
         struct vk_queue_submit dst_sub = {0};
         bool mat_mask[2] = {true, false};
         bool strip_stack[2] = {false, false};
         uint8_t fb_stack[2] = {0, 1};
         bool *strip_mask = strip_stack;
         bool *strip_heap = NULL;
         uint8_t *fb_reasons = fb_stack;
         uint64_t rec_sq[HK_SYNC_NUM_SQ] = {2, 0};
         uint32_t sq_cnt[HK_SYNC_NUM_SQ] = {2, 0};
         unsigned stream_count = 2;
         size_t est_bytes = 0;
         struct hk_cs *uts_cs = NULL;

         VkResult res = hk_queue_materialize_ts_aliases(
            &env.dev, &q, &src_sub, &dst_sub, mat_mask, 2, &strip_mask,
            &strip_heap, &fb_reasons, 0, rec_sq, sq_cnt, &stream_count,
            &est_bytes, &uts_cs, 64);
         assert(res == VK_SUCCESS);
         assert(stream_count == 4 && sq_cnt[HK_SYNC_VDM] == 2 &&
                sq_cnt[HK_SYNC_CDM] == 2);
         /* fb_reasons resized for 4 streams: orig[0]=0, carriers=0, orig[1]=1. */
         assert(strip_heap != NULL && fb_reasons != fb_stack);
         assert(fb_reasons[0] == 0 && fb_reasons[1] == 0 &&
                fb_reasons[2] == 0 && fb_reasons[3] == 1);

         struct hk_cmd_buffer *mat_cb =
            (struct hk_cmd_buffer *)dst_sub.command_buffers[0];
         assert((mat_cb->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID) == 0);
         assert(list_length(&mat_cb->control_streams) == 4);
         struct hk_cs *ms[4];
         unsigned idx = 0;
         list_for_each_entry(struct hk_cs, cs, &mat_cb->control_streams, node) {
            assert(cs->sync.submit_slot == idx);
            assert(cs->sync.seq == idx + 1);
            ms[idx++] = cs;
         }
         assert(ms[0]->type == HK_CS_VDM && ms[0]->timestamp.end.offset_B == 0);
         assert(ms[1]->type == HK_CS_CDM && ms[1]->timestamp.end.offset_B == 8);
         assert(ms[2]->type == HK_CS_CDM && ms[2]->timestamp.end.offset_B == 16);
         assert(ms[3]->type == HK_CS_VDM && ms[3]->timestamp.end.offset_B == 24);

         struct hk_cmd_buffer *res_cmds[1] = {mat_cb};
         struct hk_sync_resolved resolved[4] = {0};
         assert(hk_sync_resolve_submit(&q, res_cmds, 1, false, false, 0,
                                       resolved));
         /* Carrier 1 waits on Render1 (VDM 1); Carrier 2 waits on Render1 and
          * Carrier 1 (CDM 1); Render2 waits on Render1 (VDM 1) and Carrier 2
          * (CDM 2). */
         assert(resolved[0].index == 1);
         assert(resolved[1].index == 1 &&
                resolved[1].barrier[HK_SYNC_VDM] == 1);
         assert(resolved[2].index == 2 &&
                resolved[2].barrier[HK_SYNC_VDM] == 1 &&
                resolved[2].barrier[HK_SYNC_CDM] == 1);
         assert(resolved[3].index == 2 &&
                resolved[3].barrier[HK_SYNC_VDM] == 1 &&
                resolved[3].barrier[HK_SYNC_CDM] == 2);
         assert(q.sync.last_absolute[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] == 2);

         free(strip_heap);
         list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cmd->sync_pass_records);
         free(cmd);
      }

      /* (b) Repeated materialization from unmodified orig_submit (re-entry
       *     after host-qcopy fallback). */
      {
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(cmd);
         cmd->vk.base.device = &env.dev.vk;
         cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         list_inithead(&cmd->control_streams);
         hk_sync_reset(cmd);

         for (unsigned r = 0; r < 2; ++r) {
            struct hk_cs *vdm = calloc(1, sizeof(*vdm));
            assert(vdm);
            vdm->type = HK_CS_VDM;
            vdm->cmd = cmd;
            vdm->stats.cmds = 1;
            vdm->sync.kind = HK_SYNC_GFX;
            list_addtail(&vdm->node, &cmd->control_streams);
            hk_sync_stream_created(cmd, vdm, &vdm, false);
            for (unsigned k = 0; k < 2; ++k) {
               const unsigned qi = r * 2 + k;
               const struct agx_timestamp_req req = {
                  .addr = pool_va.addr + qi * sizeof(uint64_t),
                  .pool_bo = &pool_bo,
                  .pool_map = ts_mem,
                  .handle = ts_pool.handle,
                  .offset_B = qi * (uint32_t)sizeof(uint64_t),
               };
               hk_sync_write_timestamp(
                  cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, req);
            }
            assert(hk_cs_end_alias_count(vdm) == 1);
         }

         struct vk_command_buffer *in_cmds[1] = {&cmd->vk};
         struct vk_queue_submit orig_sub = {
            .command_buffers = in_cmds,
            .command_buffer_count = 1,
         };
         struct vk_queue_submit mat_sub = {0};

         /* First pass: materialize only stream 0. */
         bool mask1[2] = {true, false};
         bool strip_stack[2] = {false, false};
         bool *strip_mask = strip_stack;
         bool *strip_heap = NULL;
         uint8_t *fb_reasons = NULL;
         uint64_t rec_sq[HK_SYNC_NUM_SQ] = {2, 0};
         uint32_t sq_cnt[HK_SYNC_NUM_SQ] = {2, 0};
         unsigned stream_count = 2;
         size_t est_bytes = 0;
         struct hk_cs *uts_cs = NULL;
         assert(hk_queue_materialize_ts_aliases(
                   &env.dev, &q, &orig_sub, &mat_sub, mask1, 2, &strip_mask,
                   &strip_heap, &fb_reasons, 0, rec_sq, sq_cnt, &stream_count,
                   &est_bytes, &uts_cs, 64) == VK_SUCCESS);
         assert(stream_count == 3);
         assert(list_length(&cmd->control_streams) == 2);

         /* Re-entry pass: reset to orig_sub and materialize BOTH streams. */
         bool mask2[2] = {true, true};
         rec_sq[HK_SYNC_VDM] = 2;
         rec_sq[HK_SYNC_CDM] = 0;
         sq_cnt[HK_SYNC_VDM] = 2;
         sq_cnt[HK_SYNC_CDM] = 0;
         stream_count = 2;
         est_bytes = 0;
         uts_cs = NULL;
         assert(hk_queue_materialize_ts_aliases(
                   &env.dev, &q, &orig_sub, &mat_sub, mask2, 2, &strip_mask,
                   &strip_heap, &fb_reasons, 0, rec_sq, sq_cnt, &stream_count,
                   &est_bytes, &uts_cs, 64) == VK_SUCCESS);
         assert(stream_count == 4 && sq_cnt[HK_SYNC_VDM] == 2 &&
                sq_cnt[HK_SYNC_CDM] == 2);
         struct hk_cmd_buffer *mat_cb =
            (struct hk_cmd_buffer *)mat_sub.command_buffers[0];
         struct hk_cs *ms[4];
         unsigned idx = 0;
         list_for_each_entry(struct hk_cs, cs, &mat_cb->control_streams, node) {
            assert(cs->sync.submit_slot == idx && cs->sync.seq == idx + 1);
            ms[idx++] = cs;
         }
         /* Second carrier chains after first carrier on CDM and after Render2
          * on VDM; original CB remains untouched. */
         assert(ms[1]->type == HK_CS_CDM && ms[1]->timestamp.end.offset_B == 8);
         assert(ms[3]->type == HK_CS_CDM && ms[3]->timestamp.end.offset_B == 24);
         assert(ms[3]->sync.dep[HK_SYNC_VDM].cut == ms[2]);
         assert(ms[3]->sync.dep[HK_SYNC_CDM].cut == ms[1]);
         assert(list_length(&cmd->control_streams) == 2);

         free(strip_heap);
         list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cmd->sync_pass_records);
         free(cmd);
      }

      /* (c) [Render1(T0 + alias T1), Render2(T2), GPU Copy(T0..T2)] orders
       *     T1's carrier right after Render1 and BEFORE Render2(T2), and makes
       *     both Render2 and GPU Copy wait on T1's carrier even though GPU Copy
       *     only directly depended on Render2. */
      {
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(cmd);
         cmd->vk.base.device = &env.dev.vk;
         cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         list_inithead(&cmd->control_streams);
         hk_sync_reset(cmd);

         struct hk_cs *r1 = calloc(1, sizeof(*r1));
         assert(r1);
         r1->type = HK_CS_VDM;
         r1->cmd = cmd;
         r1->stats.cmds = 1;
         r1->sync.kind = HK_SYNC_GFX;
         list_addtail(&r1->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r1, &r1, false);
         for (unsigned qi = 0; qi < 2; ++qi) {
            const struct agx_timestamp_req req = {
               .addr = pool_va.addr + qi * sizeof(uint64_t),
               .pool_bo = &pool_bo,
               .pool_map = ts_mem,
               .handle = ts_pool.handle,
               .offset_B = qi * (uint32_t)sizeof(uint64_t),
            };
            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                    req);
         }
         assert(hk_cs_end_alias_count(r1) == 1);

         struct hk_cs *r2 = calloc(1, sizeof(*r2));
         assert(r2);
         r2->type = HK_CS_VDM;
         r2->cmd = cmd;
         r2->stats.cmds = 1;
         r2->sync.kind = HK_SYNC_GFX;
         list_addtail(&r2->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, r2, &r2, false);
         const struct agx_timestamp_req req2 = {
            .addr = pool_va.addr + 2 * sizeof(uint64_t),
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = 2 * (uint32_t)sizeof(uint64_t),
         };
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 req2);

         struct hk_cs *copy = calloc(1, sizeof(*copy));
         assert(copy);
         copy->type = HK_CS_CDM;
         copy->cmd = cmd;
         copy->stats.cmds = 1;
         copy->query_access = true;
         copy->sync.kind = HK_SYNC_COMPUTE;
         /* Directly depends only on Render2 (VDM), not Render1. */
         copy->sync.dep[HK_SYNC_VDM].cut = r2;
         copy->sync.dep_ta[HK_SYNC_VDM].cut = r2;
         list_addtail(&copy->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, copy, &copy, false);

         struct vk_command_buffer *in_cmds[1] = {&cmd->vk};
         struct vk_queue_submit src_sub = {
            .command_buffers = in_cmds,
            .command_buffer_count = 1,
         };
         struct vk_queue_submit dst_sub = {0};
         bool mat_mask[3] = {true, false, false};
         bool strip_stack[3] = {false, false, false};
         bool *strip_mask = strip_stack;
         bool *strip_heap = NULL;
         uint8_t *fb_reasons = NULL;
         uint64_t rec_sq[HK_SYNC_NUM_SQ] = {2, 1};
         uint32_t sq_cnt[HK_SYNC_NUM_SQ] = {2, 1};
         unsigned stream_count = 3;
         size_t est_bytes = 0;
         struct hk_cs *uts_cs = NULL;

         assert(hk_queue_materialize_ts_aliases(
                   &env.dev, &q, &src_sub, &dst_sub, mat_mask, 3, &strip_mask,
                   &strip_heap, &fb_reasons, 0, rec_sq, sq_cnt, &stream_count,
                   &est_bytes, &uts_cs, 64) == VK_SUCCESS);
         assert(stream_count == 4);

         struct hk_cmd_buffer *mat_cb =
            (struct hk_cmd_buffer *)dst_sub.command_buffers[0];
         struct hk_cs *ms[4];
         unsigned idx = 0;
         list_for_each_entry(struct hk_cs, cs, &mat_cb->control_streams, node)
            ms[idx++] = cs;
         assert(idx == 4);
         /* Order: [Render1(T0), Carrier(T1), Render2(T2), GPU Copy(T0..T2)] */
         assert(ms[0]->type == HK_CS_VDM && ms[0]->timestamp.end.offset_B == 0);
         assert(ms[1]->type == HK_CS_CDM && ms[1]->timestamp.end.offset_B == 8);
         assert(ms[2]->type == HK_CS_VDM && ms[2]->timestamp.end.offset_B == 16);
         assert(ms[3]->type == HK_CS_CDM && ms[3]->query_access);
         /* Carrier(T1) waits on Render1; Render2(T2) waits on Carrier(T1);
          * GPU Copy waits on Render2 AND transitively on Carrier(T1). */
         assert(ms[1]->sync.dep[HK_SYNC_VDM].cut == ms[0]);
         assert(ms[2]->sync.dep[HK_SYNC_CDM].cut == ms[1]);
         assert(ms[3]->sync.dep[HK_SYNC_VDM].cut == ms[2]);
         assert(ms[3]->sync.dep[HK_SYNC_CDM].cut == ms[1]);

         struct hk_cmd_buffer *res_cmds[1] = {mat_cb};
         assert(hk_sync_resolve_submit(&q, res_cmds, 1, false, false, 0, NULL));
         assert(ms[2]->sync.resolved.barrier[HK_SYNC_CDM] ==
                ms[1]->sync.resolved.index);
         assert(ms[3]->sync.resolved.barrier[HK_SYNC_VDM] ==
                ms[2]->sync.resolved.index);
         assert(ms[3]->sync.resolved.barrier[HK_SYNC_CDM] ==
                ms[1]->sync.resolved.index);

         free(strip_heap);
         list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cmd->sync_pass_records);
         free(cmd);
      }

      /* (d) CB0 with VDM s0 (end + 3 aliases) + CDM s1 (compute) + trailing
       *     ALL_COMMANDS -> ALL_COMMANDS barrier must remap req[k][CDM].cut to
       *     new_s1 (seq 5), NOT overwrite it with car3 (seq 4) by comparing
       *     new carrier seq against unmapped old s1->sync.seq (2). */
      {
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(cmd);
         cmd->vk.base.device = &env.dev.vk;
         cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         list_inithead(&cmd->control_streams);
         hk_sync_reset(cmd);

         struct hk_cs *s0 = calloc(1, sizeof(*s0));
         assert(s0);
         s0->type = HK_CS_VDM;
         s0->cmd = cmd;
         s0->stats.cmds = 1;
         s0->sync.kind = HK_SYNC_GFX;
         list_addtail(&s0->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, s0, &s0, false);
         for (unsigned qi = 0; qi < 4; ++qi) {
            const struct agx_timestamp_req req = {
               .addr = pool_va.addr + qi * sizeof(uint64_t),
               .pool_bo = &pool_bo,
               .pool_map = ts_mem,
               .handle = ts_pool.handle,
               .offset_B = qi * (uint32_t)sizeof(uint64_t),
            };
            hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                    req);
         }
         assert(hk_cs_end_alias_count(s0) == 3);

         struct hk_cs *s1 = calloc(1, sizeof(*s1));
         assert(s1);
         s1->type = HK_CS_CDM;
         s1->cmd = cmd;
         s1->stats.cmds = 1;
         s1->query_access = true;
         s1->sync.kind = HK_SYNC_COMPUTE;
         list_addtail(&s1->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, s1, &s1, true);
         assert(s0->sync.seq < s1->sync.seq && s1->sync.seq < 4);

         /* Trailing ALL_COMMANDS -> ALL_COMMANDS barrier sets both VDM and CDM
          * tail cuts on cmd->sync.req. */
         for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
            cmd->sync.req[k][HK_SYNC_VDM].cut = s0;
            cmd->sync.req[k][HK_SYNC_CDM].cut = s1;
         }

         struct hk_cmd_buffer *cb1 = calloc(1, sizeof(*cb1));
         assert(cb1);
         cb1->vk.base.device = &env.dev.vk;
         cb1->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         list_inithead(&cb1->control_streams);
         hk_sync_reset(cb1);
         struct hk_cs *c_cons = calloc(1, sizeof(*c_cons));
         assert(c_cons);
         c_cons->type = HK_CS_CDM;
         c_cons->cmd = cb1;
         c_cons->stats.cmds = 1;
         c_cons->sync.kind = HK_SYNC_COMPUTE;
         list_addtail(&c_cons->node, &cb1->control_streams);
         hk_sync_stream_created(cb1, c_cons, &c_cons, true);

         struct vk_command_buffer *in_cmds[2] = {&cmd->vk, &cb1->vk};
         struct vk_queue_submit src_sub = {
            .command_buffers = in_cmds,
            .command_buffer_count = 2,
         };
         struct vk_queue_submit dst_sub = {0};
         bool mat_mask[3] = {true, false, false};
         bool strip_stack[3] = {false, false, false};
         bool *strip_mask = strip_stack;
         bool *strip_heap = NULL;
         uint8_t *fb_reasons = NULL;
         uint64_t rec_sq[HK_SYNC_NUM_SQ] = {1, 2};
         uint32_t sq_cnt[HK_SYNC_NUM_SQ] = {1, 2};
         unsigned stream_count = 3;
         size_t est_bytes = 0;
         struct hk_cs *uts_cs = NULL;

         assert(hk_queue_materialize_ts_aliases(
                   &env.dev, &q, &src_sub, &dst_sub, mat_mask, 3, &strip_mask,
                   &strip_heap, &fb_reasons, 0, rec_sq, sq_cnt, &stream_count,
                   &est_bytes, &uts_cs, 64) == VK_SUCCESS);
         assert(stream_count == 6);

         struct hk_cmd_buffer *mat_cb =
            (struct hk_cmd_buffer *)dst_sub.command_buffers[0];
         struct hk_cs *ms[5];
         unsigned idx = 0;
         list_for_each_entry(struct hk_cs, cs, &mat_cb->control_streams, node)
            ms[idx++] = cs;
         assert(idx == 5);
         /* Order: [new_s0(seq 1), car1(2), car2(3), car3(4), new_s1(seq 5)]. */
         assert(ms[0]->type == HK_CS_VDM && ms[0]->sync.seq == 1);
         assert(ms[1]->type == HK_CS_CDM && ms[1]->sync.seq == 2);
         assert(ms[2]->type == HK_CS_CDM && ms[2]->sync.seq == 3);
         assert(ms[3]->type == HK_CS_CDM && ms[3]->sync.seq == 4);
         assert(ms[4]->type == HK_CS_CDM && ms[4]->sync.seq == 5 &&
                ms[4]->query_access);
         for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
            assert(mat_cb->sync.req[k][HK_SYNC_VDM].cut == ms[0]);
            assert(mat_cb->sync.req[k][HK_SYNC_CDM].cut == ms[4]);
         }

         struct hk_queue q_res = {0};
         q_res.sync.exact_prior = true;
         struct hk_cmd_buffer *res_cmds[2] = {mat_cb, cb1};
         assert(hk_sync_resolve_submit(&q_res, res_cmds, 2, false, false, 0,
                                       NULL));
         assert(ms[4]->sync.resolved.index == 4);
         assert(c_cons->sync.resolved.barrier[HK_SYNC_CDM] ==
                ms[4]->sync.resolved.index);

         free(strip_heap);
         list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cmd->sync_pass_records);
         free(cmd);
         list_for_each_entry_safe(struct hk_cs, cs, &cb1->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cb1->sync_pass_records);
         free(cb1);
      }

      /* (e) When stamp_copy_count > 0 on an open tail with a host-aliasable
       *     end stamp, a later host-aliasable timestamp must not bypass the
       *     queued stamp copies by attaching directly to end_aliases. */
      {
         struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
         assert(cmd);
         cmd->vk.base.device = &env.dev.vk;
         cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         list_inithead(&cmd->control_streams);
         hk_sync_reset(cmd);

         struct hk_cs *vdm = calloc(1, sizeof(*vdm));
         assert(vdm);
         vdm->type = HK_CS_VDM;
         vdm->cmd = cmd;
         vdm->stats.cmds = 1;
         vdm->sync.kind = HK_SYNC_GFX;
         list_addtail(&vdm->node, &cmd->control_streams);
         hk_sync_stream_created(cmd, vdm, &vdm, false);

         const struct agx_timestamp_req req0 = {
            .addr = pool_va.addr,
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = 0,
         };
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 req0);
         assert(vdm->timestamp.end.handle == ts_pool.handle);

         /* Simulate an earlier non-host-aliasable timestamp queued in
          * stamp_copies on an open pass_merge_tail. */
         cmd->pass_merge.valid = true;
         cmd->pass_merge.cs = vdm;
         cmd->pass_merge.next_seq = cmd->sync.next_seq;
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
         cmd->sync.stamp_copy_count = 1;
         cmd->sync.stamp_copies[0] = (struct hk_stamp_copy){
            .src = req0,
            .dst = {.addr = pool_va.addr + 8, .handle = 0, .offset_B = 8},
         };

         const struct agx_timestamp_req req2 = {
            .addr = pool_va.addr + 16,
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = 16,
         };
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 req2);
         assert(hk_cs_end_alias_count(vdm) == 0);
         assert(cmd->sync.stamp_copy_count == 2);

         list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams,
                                  node) {
            list_del(&cs->node);
            hk_cs_destroy(cs);
         }
         util_dynarray_fini(&cmd->sync_pass_records);
         free(cmd);
      }

      util_dynarray_fini(&q.ts_mat.commands);
      util_dynarray_fini(&q.ts_mat.cbs);
      util_dynarray_fini(&q.ts_mat.cs_buf);
      util_dynarray_fini(&q.ts_mat.pass_recs);
   }

   /* 3. Leading chain of 6 BOTTOM_OF_PIPE timestamps before any stream
    *    collapses into 1 bare CDM carrier + 5 end_aliases on flush (and drops
    *    back to 6 separate carriers when ts_alias_pack_enabled = false). */
   for (unsigned enabled = 0; enabled < 2; ++enabled) {
      static alignas(1024) uint8_t upload_buf2[1024 * 1024];
      env.dev.ts_alias_pack_enabled = enabled != 0;
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      assert(cmd);
      cmd->vk.base.device = &env.dev.vk;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      list_inithead(&cmd->control_streams);
      cmd->uploader.streams.map = upload_buf2;
      cmd->uploader.streams.base = UINT64_C(0x9000000);
      cmd->uploader.streams.offset = 0;
      cmd->uploader.streams.capacity = sizeof(upload_buf2);
      hk_sync_reset(cmd);

      for (unsigned q = 0; q < 6; ++q) {
         const struct agx_timestamp_req req = {
            .addr = pool_va.addr + q * sizeof(uint64_t),
            .pool_bo = &pool_bo,
            .pool_map = ts_mem,
            .handle = ts_pool.handle,
            .offset_B = q * (uint32_t)sizeof(uint64_t),
         };
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 req);
      }
      hk_sync_flush_stamp_copies(cmd);
      hk_sync_flush_pending_timestamp(cmd);

      if (enabled) {
         assert(list_length(&cmd->control_streams) == 1);
         struct hk_cs *c0 =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         assert(c0->type == HK_CS_CDM && c0->timestamp.end.offset_B == 0 &&
                hk_cs_end_alias_count(c0) == 5);
      } else {
         assert(list_length(&cmd->control_streams) == 6);
      }

      list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      util_dynarray_fini(&cmd->sync_pass_records);
      free(cmd);
   }

   /* 4. Pure ts_alias jobs leave signal_barrier_inflight == 0 and
    *    host_qcopy_signal_inflight == 0 (no signal hijacking or cross-queue
    *    WAIT_AVAILABLE stall), while keeping inflight > 0 for query/reset
    *    conflicts and non-blocking ready-alias flush in hk_GetQueryPoolResults.
    *    Real host_qcopy ops with signal_count == 0 still raise
    *    signal_barrier_inflight so later signals on the same queue FIFO-defer
    *    behind VkBuffer writes. */
   {
      reset_mock_syncobj();
      struct query_test_env env_sig;
      query_test_env_init(&env_sig, AGX_CHIP_G17S);
      env_sig.dev.dev.params.features =
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      env_sig.dev.host_qcopy_enabled = true;
      env_sig.dev.ts_alias_pack_enabled = true;

      struct hk_queue q_sig;
      init_worker_test_queue(&env_sig, &q_sig, 1, 2, 10);

      alignas(8) uint64_t alias_slots[4] = {
         LIBAGX_QUERY_UNAVAILABLE, LIBAGX_QUERY_UNAVAILABLE,
         LIBAGX_QUERY_UNAVAILABLE, LIBAGX_QUERY_UNAVAILABLE,
      };
      alignas(8) uint64_t copy_dst[2] = {0, 0};
      struct agx_va alias_va = {.addr = UINT64_C(0x7000000),
                                .size_B = sizeof(alias_slots)};
      struct agx_bo alias_bo = {
         .size = sizeof(alias_slots),
         .va = &alias_va,
         ._map = alias_slots,
      };
      struct agx_bo dst_bo = {.size = sizeof(copy_dst), ._map = copy_dst};
      p_atomic_set(&alias_bo.refcnt, 10);
      p_atomic_set(&dst_bo.refcnt, 10);

      struct hk_query_pool alias_pool;
      memset(&alias_pool, 0, sizeof(alias_pool));
      alias_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
      alias_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
      alias_pool.vk.query_count = ARRAY_SIZE(alias_slots);
      alias_pool.query_start = 0;
      alias_pool.query_stride = sizeof(uint64_t);
      alias_pool.handle = 99;
      alias_pool.bo = &alias_bo;
      alias_pool.bo_map = alias_slots;

      /* 4a. Enqueue a pure ts_alias job (signal_count == 0) waiting on GPU
       *     point 11 (currently 10). */
      const struct hk_host_ts_alias_op alias_op = {
         .src_bo = &alias_bo,
         .src_map = alias_slots,
         .src_handle = alias_pool.handle,
         .src_offset_B = 0,
         .dst_bo = &alias_bo,
         .dst_map = alias_slots,
         .dst_handle = alias_pool.handle,
         .dst_offset_B = sizeof(uint64_t),
      };
      assert(hk_host_qcopy_enqueue_ts_alias_direct(
                &env_sig.dev, &q_sig, 11, 0, &alias_op, 1, 0, NULL) ==
             VK_SUCCESS);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 1);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 1);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      /* Unsignalled input wait must NOT stall in wait_pending_inputs because
       * host_qcopy_signal_inflight == 0. */
      struct vk_drm_syncobj pending_wait_sobj = {
         .base = {.type = &host_qcopy_test_sync_type,
                  .flags = VK_SYNC_IS_TIMELINE},
         .syncobj = 20,
      };
      struct vk_sync_wait pending_wait = {
         .sync = &pending_wait_sobj.base,
         .wait_value = 99,
      };
      struct vk_queue_submit wait_sub = {
         .wait_count = 1,
         .waits = &pending_wait,
      };
      assert(hk_host_qcopy_wait_pending_inputs(&env_sig.dev, &wait_sub) ==
             VK_SUCCESS);

      /* Non-blocking hk_GetQueryPoolResults while GPU point 11 is still
       * pending returns VK_NOT_READY immediately without blocking. */
      uint64_t out_ts = 0;
      assert(hk_GetQueryPoolResults(
                hk_device_to_handle(&env_sig.dev),
                hk_query_pool_to_handle(&alias_pool), 1, 1, sizeof(out_ts),
                &out_ts, sizeof(out_ts), VK_QUERY_RESULT_64_BIT) ==
             VK_NOT_READY);

      /* Complete GPU point 11 with primary timestamp published: non-blocking
       * hk_GetQueryPoolResults flushes the ready ts_alias job and returns
       * VK_SUCCESS with the exact aliased timestamp. */
      const uint64_t gpu_stamp = UINT64_C(0x0000cafe12345678);
      __atomic_store_n(&alias_slots[0], gpu_stamp, __ATOMIC_RELEASE);
      uint64_t pt11 = 11;
      assert(drmSyncobjTimelineSignal(-1, &q_sig.drm.syncobj, &pt11, 1) == 0);
      assert(hk_GetQueryPoolResults(
                hk_device_to_handle(&env_sig.dev),
                hk_query_pool_to_handle(&alias_pool), 1, 1, sizeof(out_ts),
                &out_ts, sizeof(out_ts), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS);
      assert(out_ts == gpu_stamp);

      hk_host_qcopy_worker_wait_idle(&env_sig.dev, &q_sig);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      /* 4b. Real host_qcopy job (op_count == 1, signal_count == 0): must raise
       *     signal_barrier_inflight so later signals on q_sig FIFO-defer behind
       *     the VkBuffer write, while keeping host_qcopy_signal_inflight == 0. */
      const struct hk_host_qcopy_op copy_op = {
         .pool_bo = &alias_bo,
         .pool_map = alias_slots,
         .pool_offset = 0,
         .pool_stride = sizeof(uint64_t),
         .pool_handle = alias_pool.handle,
         .first_query = 0,
         .query_count = 1,
         .flags = VK_QUERY_RESULT_64_BIT,
         .dst_bo = &dst_bo,
         .dst_map = copy_dst,
         .dst_stride = sizeof(uint64_t),
         .dst_va = 0x80000,
         .dst_size = sizeof(uint64_t),
      };
      assert(hk_host_qcopy_enqueue_direct(
                &env_sig.dev, &q_sig, 12, 0, &copy_op, 1, 1, 0, NULL) ==
             VK_SUCCESS);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 1);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 1);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 1);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      /* 4c. Signal-bearing job raises both signal_barrier_inflight and
       *     host_qcopy_signal_inflight, and both return to 0 on completion. */
      struct vk_drm_syncobj sig_sobj = {
         .base = {.type = &host_qcopy_test_sync_type,
                  .flags = VK_SYNC_IS_TIMELINE},
         .syncobj = 21,
      };
      struct vk_sync_signal sig_desc = {
         .sync = &sig_sobj.base,
         .signal_value = 5,
      };
      assert(hk_host_qcopy_enqueue_ts_alias_direct(
                &env_sig.dev, &q_sig, 12, 0, &alias_op, 1, 1, &sig_desc) ==
             VK_SUCCESS);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 2);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 2);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 2);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 1);

      uint64_t pt12 = 12;
      assert(drmSyncobjTimelineSignal(-1, &q_sig.drm.syncobj, &pt12, 1) == 0);
      hk_host_qcopy_worker_wait_idle(&env_sig.dev, &q_sig);
      assert(copy_dst[0] == gpu_stamp);
      assert(mock_syncobj_points[sig_sobj.syncobj] == 5);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      /* 4d. Ring-buffered multi-frame ts_alias partial readiness:
       *     Job 1 (wait_point=13 -> slot 1) + Job 2 (wait_point=14 -> slot 3)
       *     in the same query pool. Once point 13 signals while point 14 is
       *     still pending, a non-blocking hk_GetQueryPoolResults() over [0..4)
       *     must flush Job 1 (publishing slot 1) without blocking on Job 2. */
      for (unsigned s = 0; s < ARRAY_SIZE(alias_slots); ++s)
         __atomic_store_n(&alias_slots[s], LIBAGX_QUERY_UNAVAILABLE,
                          __ATOMIC_RELEASE);
      const struct hk_host_ts_alias_op alias_op_f0 = {
         .src_bo = &alias_bo,
         .src_map = alias_slots,
         .src_handle = alias_pool.handle,
         .src_offset_B = 0,
         .dst_bo = &alias_bo,
         .dst_map = alias_slots,
         .dst_handle = alias_pool.handle,
         .dst_offset_B = sizeof(uint64_t),
      };
      const struct hk_host_ts_alias_op alias_op_f1 = {
         .src_bo = &alias_bo,
         .src_map = alias_slots,
         .src_handle = alias_pool.handle,
         .src_offset_B = 2 * sizeof(uint64_t),
         .dst_bo = &alias_bo,
         .dst_map = alias_slots,
         .dst_handle = alias_pool.handle,
         .dst_offset_B = 3 * sizeof(uint64_t),
      };
      q_sig.drm.timeline_value = 14;
      assert(hk_host_qcopy_enqueue_ts_alias_direct(
                &env_sig.dev, &q_sig, 13, 0, &alias_op_f0, 1, 0, NULL) ==
             VK_SUCCESS);
      assert(hk_host_qcopy_enqueue_ts_alias_direct(
                &env_sig.dev, &q_sig, 14, 0, &alias_op_f1, 1, 0, NULL) ==
             VK_SUCCESS);
      const uint64_t stamp_f0 = UINT64_C(0x00001111aaaa0001);
      const uint64_t stamp_f1 = UINT64_C(0x00002222bbbb0002);
      __atomic_store_n(&alias_slots[0], stamp_f0, __ATOMIC_RELEASE);
      uint64_t pt13 = 13;
      assert(drmSyncobjTimelineSignal(-1, &q_sig.drm.syncobj, &pt13, 1) == 0);

      uint64_t ring_out[4][2];
      memset(ring_out, 0, sizeof(ring_out));
      VkResult ring_res = hk_GetQueryPoolResults(
         hk_device_to_handle(&env_sig.dev),
         hk_query_pool_to_handle(&alias_pool), 0, 4, sizeof(ring_out), ring_out,
         sizeof(ring_out[0]),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
      assert(ring_res == VK_NOT_READY);
      assert(ring_out[0][1] == 1 && ring_out[0][0] == stamp_f0);
      assert(ring_out[1][1] == 1 && ring_out[1][0] == stamp_f0);
      assert(ring_out[2][1] == 0 && ring_out[3][1] == 0);
      /* If the background worker popped f0 before hk_GetQueryPoolResults()
       * flushed it inline, f0's output is already visible while the worker's
       * post-op inflight decrement may still be completing. Wait briefly for
       * inflight to settle to 1 (f1 remains blocked on pt 14). */
      const int64_t settle_dl = os_time_get_nano() + INT64_C(2000000000);
      while (p_atomic_read(&q_sig.host_qcopy.inflight) > 1 &&
             os_time_get_nano() < settle_dl) {
         thrd_yield();
      }
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 1);

      __atomic_store_n(&alias_slots[2], stamp_f1, __ATOMIC_RELEASE);
      uint64_t pt14 = 14;
      assert(drmSyncobjTimelineSignal(-1, &q_sig.drm.syncobj, &pt14, 1) == 0);
      memset(ring_out, 0, sizeof(ring_out));
      ring_res = hk_GetQueryPoolResults(
         hk_device_to_handle(&env_sig.dev),
         hk_query_pool_to_handle(&alias_pool), 0, 4, sizeof(ring_out), ring_out,
         sizeof(ring_out[0]),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
      assert(ring_res == VK_SUCCESS);
      assert(ring_out[1][1] == 1 && ring_out[1][0] == stamp_f0);
      assert(ring_out[3][1] == 1 && ring_out[3][0] == stamp_f1);
      hk_host_qcopy_worker_wait_idle(&env_sig.dev, &q_sig);

      /* 4e. M5 survivable GPU recovery victim with VK_QUERY_RESULT_WAIT_BIT:
       *     all queues idle while slot stays LIBAGX_QUERY_UNAVAILABLE and
       *     device stays intact must escape the WAIT_BIT loop, write {0, 0},
       *     and signal output syncobjs rather than deadlocking forever. */
      __atomic_store_n(&alias_slots[0], LIBAGX_QUERY_UNAVAILABLE,
                       __ATOMIC_RELEASE);
      uint64_t victim_dst[2] = {UINT64_C(0xdeadbeefdeadbeef),
                                UINT64_C(0xdeadbeefdeadbeef)};
      struct agx_bo victim_dst_bo = {.size = sizeof(victim_dst),
                                     ._map = victim_dst};
      p_atomic_set(&victim_dst_bo.refcnt, 10);
      const struct hk_host_qcopy_op victim_op = {
         .pool_bo = &alias_bo,
         .pool_map = alias_slots,
         .pool_offset = 0,
         .pool_stride = sizeof(uint64_t),
         .pool_handle = alias_pool.handle,
         .first_query = 0,
         .query_count = 1,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
         .dst_bo = &victim_dst_bo,
         .dst_map = victim_dst,
         .dst_stride = sizeof(victim_dst),
         .dst_va = 0x90000,
         .dst_size = sizeof(victim_dst),
      };
      struct vk_drm_syncobj victim_fence = {
         .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
         .syncobj = 22,
      };
      struct vk_sync_signal victim_sig = {
         .sync = &victim_fence.base,
         .signal_value = 0,
      };
      assert(hk_host_qcopy_enqueue_direct(&env_sig.dev, &q_sig, 14, 0,
                                          &victim_op, 1, 1, 1,
                                          &victim_sig) == VK_SUCCESS);
      int64_t victim_dl =
         (int64_t)os_time_get_absolute_timeout(2000000000ull);
      assert(drmSyncobjWait(-1, &victim_fence.syncobj, 1, victim_dl, 0, NULL) ==
             0);
      hk_host_qcopy_worker_wait_idle(&env_sig.dev, &q_sig);
      assert(victim_dst[0] == 0 && victim_dst[1] == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      /* 4f. Same survivable GPU recovery victim path on G18G (HAL300). */
      env_sig.dev.dev.chip = AGX_CHIP_G18G;
      victim_dst[0] = UINT64_C(0xdeadbeefdeadbeef);
      victim_dst[1] = UINT64_C(0xdeadbeefdeadbeef);
      struct vk_drm_syncobj g18_victim_fence = {
         .base = {.type = &host_qcopy_test_sync_type, .flags = 0},
         .syncobj = 23,
      };
      struct vk_sync_signal g18_victim_sig = {
         .sync = &g18_victim_fence.base,
         .signal_value = 0,
      };
      assert(hk_host_qcopy_enqueue_direct(&env_sig.dev, &q_sig, 14, 0,
                                          &victim_op, 1, 1, 1,
                                          &g18_victim_sig) == VK_SUCCESS);
      victim_dl = (int64_t)os_time_get_absolute_timeout(2000000000ull);
      assert(drmSyncobjWait(-1, &g18_victim_fence.syncobj, 1, victim_dl, 0,
                            NULL) == 0);
      hk_host_qcopy_worker_wait_idle(&env_sig.dev, &q_sig);
      assert(victim_dst[0] == 0 && victim_dst[1] == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.inflight) == 0);
      assert(p_atomic_read(&q_sig.host_qcopy.signal_barrier_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_inflight) == 0);
      assert(p_atomic_read(&env_sig.dev.host_qcopy_signal_inflight) == 0);

      hk_host_qcopy_worker_finish(&env_sig.dev, &q_sig);
      list_del(&q_sig.vk.link);
      query_test_env_fini(&env_sig);
   }

   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-results-bounds") == 0) {
         check_results_bounds();
      } else if (strcmp(argv[1], "--check-reset-oob") == 0) {
         check_reset_oob();
      } else if (strcmp(argv[1], "--check-begin-indexed-oob") == 0) {
         check_begin_indexed_oob();
      } else if (strcmp(argv[1], "--check-copy-agx2-bounds") == 0) {
         check_copy_agx2_bounds();
      } else if (strcmp(argv[1], "--check-victim-not-ready") == 0) {
         check_victim_not_ready();
      } else if (strcmp(argv[1], "--check-host-qreset-elision") == 0) {
         check_host_qreset_elision();
         check_host_qreset_stream_and_index();
         check_host_qreset_concurrent_get_results();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      return 0;
   }
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.dev.fd = -1;
   dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   hk_query_stamps_init(&dev);

   struct hk_queue q1, q2;
   reset_mock_syncobj();
   init_fake_queue(&q1, 1, 10);
   init_fake_queue(&q2, 2, 20);
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;

   /* Feature-gated off: note_cs is a no-op and conflict fails closed. */
   struct hk_device dev_off;
   memset(&dev_off, 0, sizeof(dev_off));
   dev_off.dev.fd = -1;
   hk_query_stamps_init(&dev_off);
   struct hk_cs prod_off;
   init_cdm_cs(&prod_off);
   prod_off.timestamp.end = (struct agx_timestamp_req){ .handle = 7, .offset_B = 16 };
   hk_query_stamps_note_cs(&dev_off, &q1, 11, &prod_off);
   assert(dev_off.query_stamps.pending.size == 0);
   struct hk_cs cons_off;
   init_cdm_cs(&cons_off);
   assert(hk_query_stamps_conflict(&dev_off, &q1, 12, &cons_off));
   hk_query_stamps_finish(&dev_off);

   /* Pending CDM end timestamp on handle 7, offset 16 (bytes [16, 24)), point 11. */
   struct hk_cs prod_cdm;
   init_cdm_cs(&prod_cdm);
   prod_cdm.timestamp.end = (struct agx_timestamp_req){
      .handle = 7,
      .offset_B = 16,
   };
   hk_query_stamps_note_cs(&dev, &q1, 11, &prod_cdm);

   /* Pending VDM oq_stamp on handle 8, offset 32 (bytes [32, 40)), point 21. */
   struct hk_cs prod_vdm;
   init_vdm_cs(&prod_vdm);
   prod_vdm.oq_stamp[2] = (struct agx_timestamp_req){
      .handle = 8,
      .offset_B = 32,
   };
   hk_query_stamps_note_cs(&dev, &q2, 21, &prod_vdm);

   /* Disjoint range on same handle -> no conflict. */
   struct hk_cs cons;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 0, 16);
   hk_cs_note_query_range(&cons, 7, 24, 16);
   /* Recorded words decide the flag only: query_access stays "copy or
    * reset" for its other users (sibling kicks, packing). */
   assert(!cons.query_access);
   assert(!cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* A copy of an unbound pool (handle 0) records no word: no conflict. */
   init_cdm_cs(&cons);
   cons.query_access = true;
   hk_cs_note_query_range(&cons, 0, 0, 0);
   assert(!cons.query_access_ranges.size && !cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping range on handle 7 -> conflict while point 11 > signalled 10.
    * Checking from the same in-progress submission (point 11) must return
    * conflict without issuing any drmSyncobjQuery ioctl. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 8, 16);
   mock_syncobj_total_calls = 0;
   assert(hk_query_stamps_conflict(&dev, &q1, 11, &cons));
   assert(mock_syncobj_total_calls == 0);
   assert(hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   assert(mock_syncobj_calls[1] == 1);

   /* Once q1 advances past point 11, the pending entry retires and clears. */
   p_atomic_set(&q1.drm.signalled_value, 11);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping VDM oq_stamp on handle 8 -> conflict until unbound or cleared. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 8, 32, 8);
   assert(hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Unbinding handle 8 removes its pending entries. */
   hk_query_stamps_unbind(&dev, 8);
   assert(!hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Re-add handle 8 on q2 and clear q2. */
   hk_query_stamps_note_cs(&dev, &q2, 22, &prod_vdm);
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   hk_query_stamps_clear_queue(&dev, &q2);
   assert(!hk_query_stamps_conflict(&dev, &q2, 23, &cons));

   /* Untracked access always fails closed. */
   cons.query_access_untracked = true;
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Merging CDM streams preserves query_access_ranges and untracked flag. */
   struct hk_cs a, b;
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   uint8_t dummy_a[4096] = {0}, dummy_b[64] = {0};
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   hk_query_stamps_note_cs(&dev, &q2, 23, &prod_vdm);
   hk_cs_note_query_range(&b, 8, 32, 8);
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(!a.query_access);
   assert(!a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Merging an untracked CDM stream propagates query_access_untracked. */
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   b.query_access = true;
   b.query_access_untracked = true;
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(a.query_access);
   assert(a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Fallback bound occlusion store (imm_write_query_ranges without oq_stamps)
    * records its range even with 64-bit offsets above 4 GiB. */
   init_cdm_cs(&cons);
   hk_cs_note_imm_write_query_range(&cons, 8, 32, 8);
   hk_cs_note_imm_write_query_range(&cons, 9, UINT64_C(0x100000020), 8);
   util_dynarray_foreach(&cons.imm_write_query_ranges,
                         struct hk_query_access_range, r) {
      hk_cs_note_query_range(&cons, r->handle, r->start_B, r->end_B - r->start_B);
   }
   assert(!cons.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &cons));
   util_dynarray_fini(&cons.imm_write_query_ranges);
   util_dynarray_fini(&cons.query_access_ranges);

   /* Large burst of distinct pending stamps grows the hash index cleanly,
    * deduplicates repeat updates in place, and shrinks cleanly on unbind. */
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 100, &p);
   }
   const size_t after_burst = dev.query_stamps.pending.size;
   assert(dev.query_stamps.slot_cap >= 4096);
   assert(dev.query_stamps.prune_threshold >= 2048);
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 101, &p);
   }
   assert(dev.query_stamps.pending.size == after_burst);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 100, 2047 * 8, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 100);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 101);
   assert(!hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 100);

   /* More than 32 distinct queues exercise heap growth in the per-call
    * queried-queue cache: retire 2 overlapping stamps per queue across 40
    * queues via drmSyncobjQuery and verify exactly 1 ioctl per queue. */
   reset_mock_syncobj();
   static struct hk_queue many_queues[40];
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      init_fake_queue(&many_queues[q], handle, 5);
      mock_syncobj_points[handle] = 5;
      for (unsigned k = 0; k < 2; ++k) {
         struct hk_cs p;
         init_cdm_cs(&p);
         p.timestamp.end = (struct agx_timestamp_req){
            .handle = 200,
            .offset_B = (q * 2 + k) * 8,
         };
         hk_query_stamps_note_cs(&dev, &many_queues[q], 6, &p);
      }
   }
   /* Now advance the mock kernel timeline on all 40 queues without updating
    * cached signalled_value, so the conflict check must query all 40 queues,
    * growing hk_query_queue_set past its 32-queue inline buffer. */
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      mock_syncobj_points[handle] = 6;
      mock_syncobj_calls[handle] = 0;
   }
   mock_syncobj_total_calls = 0;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 200, 0, ARRAY_SIZE(many_queues) * 16);
   assert(!hk_query_stamps_conflict(&dev, &many_queues[0], 7, &cons));
   assert(mock_syncobj_total_calls == ARRAY_SIZE(many_queues));
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      assert(mock_syncobj_calls[10u + q] == 1);
   util_dynarray_fini(&cons.query_access_ranges);
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      hk_query_stamps_clear_queue(&dev, &many_queues[q]);

   /* Hash-indexed conflict lookup vs linear scan budget: with > 4096 live
    * stamps, small aligned ranges resolve via slot_index in O(words * queues)
    * without hitting the linear scan budget or mutating pending[]/slot_index[],
    * disjoint pools reject in O(1) via pending_handle_mask, while a large
    * range (> 256 words) falls back to the budgeted linear scan and fails
    * closed in O(1) bounded time without retiring or rebuilding. Keep point
    * 199 unsignalled while inserting all stamps so insertion-time pruning
    * cannot remove it before the checks. */
   p_atomic_set(&q1.drm.signalled_value, 198);
   mock_syncobj_points[1] = 198;
   const size_t base_budget_size = dev.query_stamps.pending.size;
   {
      struct hk_cs retired;
      init_cdm_cs(&retired);
      retired.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = 0,
      };
      hk_query_stamps_note_cs(&dev, &q1, 199, &retired);
   }
   const size_t entry_size = dev.query_stamps.pending.size - base_budget_size;
   assert(entry_size > 0);
   for (unsigned k = 1; k <= 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 200, &p);
   }
   const size_t before_budget_check = dev.query_stamps.pending.size;
   assert(before_budget_check == base_budget_size + 4201 * entry_size);
   p_atomic_set(&q1.drm.signalled_value, 199);
   mock_syncobj_points[1] = 199;
   uint32_t *const slot_index_before = dev.query_stamps.slot_index;
   /* Retired slot [0, 8) resolves cleanly via O(1) hash probe (no false budget fail). */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 300, 0, 8);
   assert(!hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   /* Live slot [8, 16) still reports conflict via hash probe (both other submit and same submit). */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 300, 8, 16);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(hk_query_stamps_conflict(&dev, &q1, 200, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   /* Disjoint pool rejects in O(1) via pending_handle_mask without touching pending[]. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 301, 0, 8);
   assert(!hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   /* Large non-overlapping range (> 256 words) on same handle falls back to
    * the linear scan and fails closed on HK_QUERY_STAMPS_CONFLICT_BUDGET
    * without mutating pending[] or slot_index[]. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 300, 5000 * 8, 5300 * 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 300);

   /* Fixed-size query pool reuse: once a startup burst populates > 4096 slots
    * and those stamps retire, reusing existing slots (in-place updates with no
    * new insertions) must amortize-prune the retired entries so subsequent
    * disjoint conflict checks do not stay wedged above the 4096 scan budget. */
   p_atomic_set(&q1.drm.signalled_value, 209);
   mock_syncobj_points[1] = 209;
   for (unsigned k = 0; k < 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 210, &p);
   }
   assert(dev.query_stamps.pending_count >= 4200);
   p_atomic_set(&q1.drm.signalled_value, 210);
   mock_syncobj_points[1] = 210;
   for (unsigned k = 0; k < 512; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = (k % 32) * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 211, &p);
   }
   assert(dev.query_stamps.pending_count <= 32 + 16);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 302, 40 * 8, 8);
   assert(!hk_query_stamps_conflict(&dev, &q1, 212, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 302);

   /* Capped prune_threshold: after a 2500-stamp burst, prune_threshold stays
    * bounded (count + 512) instead of doubling to 5000, so retired entries
    * prune well before accumulating past HK_QUERY_STAMPS_CONFLICT_BUDGET. */
   p_atomic_set(&q1.drm.signalled_value, 219);
   mock_syncobj_points[1] = 219;
   for (unsigned k = 0; k < 2500; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 220, &p);
   }
   assert(dev.query_stamps.prune_threshold <= 3100);
   p_atomic_set(&q1.drm.signalled_value, 220);
   mock_syncobj_points[1] = 220;
   for (unsigned k = 2500; k < 3100; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 221, &p);
   }
   assert(dev.query_stamps.pending_count <= 600 + 16);
   hk_query_stamps_unbind(&dev, 303);

   /* Oversized timestamp pool (> 4 GiB) is rejected at creation time rather
    * than failing recording with VK_ERROR_FEATURE_NOT_PRESENT. */
   struct vk_instance dummy_inst;
   struct vk_physical_device dummy_phys;
   memset(&dummy_inst, 0, sizeof(dummy_inst));
   memset(&dummy_phys, 0, sizeof(dummy_phys));
   dummy_inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   dummy_inst.base.client_visible = true;
   list_inithead(&dummy_inst.debug_utils.callbacks);
   mtx_init(&dummy_inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&dummy_inst.debug_report.callbacks);
   mtx_init(&dummy_inst.debug_report.callbacks_mutex, mtx_plain);
   dummy_phys.instance = &dummy_inst;
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.vk.base.device = &dev.vk;
   dev.vk.physical = &dummy_phys;
   dev.vk.alloc = *vk_default_allocator();
   VkQueryPool huge_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo huge_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 0x30000000u,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&dev), &huge_ci, NULL,
                             &huge_pool) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(huge_pool == VK_NULL_HANDLE);
   mtx_destroy(&dummy_inst.debug_report.callbacks_mutex);
   mtx_destroy(&dummy_inst.debug_utils.callbacks_mutex);

   /* Dispatched immediate writes must drain imm_write_query_ranges and
    * imm_write_query_untracked after promoting them into query_access_*,
    * so a later non-query immediate write that rotates to another stream
    * does not inherit stale already-dispatched query ranges or untracked state. */
   {
      struct hk_cmd_buffer *imm_cmd = calloc(1, sizeof(*imm_cmd));
      assert(imm_cmd);
      imm_cmd->vk.base.device = &dev.vk;

      struct hk_cs imm_a, imm_b, imm_c;
      init_cdm_cs(&imm_a);
      init_cdm_cs(&imm_b);
      init_cdm_cs(&imm_c);
      imm_a.sync.seq = 1;
      imm_b.sync.seq = 2;
      imm_c.sync.seq = 3;
      hk_drm_attachment_set_init(&imm_a.compute_attachments);
      hk_drm_attachment_set_init(&imm_b.compute_attachments);
      hk_drm_attachment_set_init(&imm_c.compute_attachments);

      struct util_dynarray writes = UTIL_DYNARRAY_INIT;
      struct libagx_imm_write w = {
         .address = 0x100000,
         .value = 1,
      };
      util_dynarray_append(&writes, w);

      /* Same-stream dispatch promotes the query range and clears pending
       * imm_write_query_ranges so a later rotation stays query-free. */
      hk_cs_note_imm_write_query_range(&imm_a, 8, 32, 8);
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_a, &writes);
      assert(imm_a.query_access_ranges.size > 0);
      assert(hk_query_stamps_conflict(&dev, &q2, 24, &imm_a));
      assert(imm_a.imm_write_query_ranges.size == 0);
      assert(!imm_a.imm_write_query_untracked);

      /* Later non-query write rotating imm_a -> imm_b must not copy imm_a's
       * already-dispatched query range onto imm_b. */
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(imm_b.query_access_ranges.size == 0);
      assert(!imm_b.query_access_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_b));
      assert(imm_b.imm_write_query_ranges.size == 0);
      assert(!imm_b.imm_write_query_untracked);

      /* Untracked imm_write_query_untracked dispatched across a rotation
       * imm_a -> imm_b must drain on imm_b too so a further rotation to imm_c
       * does not mark imm_c untracked. */
      imm_a.imm_write_query_untracked = true;
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(!imm_a.imm_write_query_untracked);
      assert(imm_b.query_access_untracked);
      assert(!imm_b.imm_write_query_untracked);

      hk_finish_dispatched_imm_writes(imm_cmd, &imm_b, &imm_c, &writes);
      assert(!imm_c.query_access_untracked);
      assert(!imm_c.imm_write_query_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_c));

      util_dynarray_fini(&writes);
      util_dynarray_fini(&imm_a.query_access_ranges);
      util_dynarray_fini(&imm_a.imm_write_query_ranges);
      util_dynarray_fini(&imm_b.query_access_ranges);
      util_dynarray_fini(&imm_b.imm_write_query_ranges);
      util_dynarray_fini(&imm_c.query_access_ranges);
      util_dynarray_fini(&imm_c.imm_write_query_ranges);
      free(imm_cmd);
   }

   /* Query-access CDM stream isolation helpers: user compute dispatches must
    * not piggyback onto a query-access CDM stream, and bound query meta
    * operations must close a query-free user compute stream while keeping
    * back-to-back query meta commands coalesced. */
   {
      struct hk_cmd_buffer *qcmd = calloc(1, sizeof(*qcmd));
      assert(qcmd);
      qcmd->vk.base.device = &dev.vk;
      list_inithead(&qcmd->control_streams);

      uint32_t qcs_buf[64];
      struct hk_cs qcs;
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      qcmd->current_cs.cs = &qcs;

      assert(!hk_cs_has_query_access(NULL));
      assert(!hk_cs_has_query_access(&qcs));

      /* Query-free stream is left open by hk_cmd_split_query_access_cs(). */
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);

      /* Bound query meta splits a query-free user compute stream when
       * NO_QUERY_ACCESS is supported, unless pool_handle == 0 or pin_cs. */
      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 0);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->sync.pin_cs = true;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      qcs.stats.calls = 0;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcs.stats.calls = 1;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == NULL);

      /* Already query-access stream stays coalesced across back-to-back query
       * meta commands, and is split when a user compute dispatch arrives. */
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      hk_cs_note_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;

      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->in_meta = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->in_meta = false;

      qcmd->sync.pin_cs = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      /* Untracked and pending imm_write query access also trigger splitting. */
      util_dynarray_fini(&qcs.query_access_ranges);
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.query_access_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      hk_cs_note_imm_write_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);
      util_dynarray_fini(&qcs.imm_write_query_ranges);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.imm_write_query_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      free(qcmd);
   }

   hk_query_stamps_finish(&dev);
   check_results_bounds();
   check_reset_oob();
   check_begin_indexed_oob();
   check_copy_agx2_bounds();
   check_victim_not_ready();
   check_host_qreset_elision();
   check_host_qreset_stream_and_index();
   check_host_qreset_concurrent_get_results();
   check_pre_gfx_no_forward_wait();
   check_pre_gfx_rotated_order();
   check_host_qcopy();
   check_host_qcopy_worker_lifecycle_and_nonblocking();
   check_host_qcopy_wait_bit_and_loss();
   check_host_qcopy_hung_gpu_shutdown();
   check_host_qcopy_range_bo_and_cross_queue();
   check_host_qcopy_reset_before_copy();
   check_host_qcopy_heap_reset_and_monotonic();
   check_host_qcopy_robust_index_unshatter();
   check_host_ts_alias_and_hazards();
   /* Verify 2-way gpu_access_hint deduplicates across >64 distinct entries
    * and remains sound across prune/reuse without growing unboundedly. */
   {
      struct hk_device hdev;
      memset(&hdev, 0, sizeof(hdev));
      hdev.dev.fd = -1;
      hdev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_query_stamps_init(&hdev);

      struct hk_queue hq;
      memset(&hq, 0, sizeof(hq));
      p_atomic_set(&hq.drm.signalled_value, 0);

      for (uint32_t i = 0; i < 80; ++i) {
         struct hk_cs cs;
         init_cdm_cs(&cs);
         hk_cs_note_query_range(&cs, 100u + i, 0, 8);
         hk_query_stamps_note_cs(&hdev, &hq, 10, &cs);
         util_dynarray_fini(&cs.query_access_ranges);
      }
      assert(hdev.query_stamps.gpu_access_count == 80);

      /* Pick an entry strictly past the old 64-entry scan window (idx < 16)
       * that remains resident in the 2-way hint table regardless of stack ASLR
       * on &hq, and verify O(1) in-place deduplication. */
      uint32_t probe_idx = UINT32_MAX;
      for (size_t s = 0; s < ARRAY_SIZE(hdev.query_stamps.gpu_access_hint); ++s) {
         const uint32_t raw = hdev.query_stamps.gpu_access_hint[s];
         if (raw >= 1u && raw <= 16u) {
            probe_idx = raw - 1u;
            break;
         }
      }
      assert(probe_idx < 16u);
      const uint32_t probe_handle = 100u + probe_idx;
      const uint32_t other_handle = 100u + (probe_idx == 0u ? 1u : 0u);

      struct hk_cs dup_cs;
      init_cdm_cs(&dup_cs);
      hk_cs_note_query_range(&dup_cs, probe_handle, 0, 8);
      hk_query_stamps_note_cs(&hdev, &hq, 25, &dup_cs);
      util_dynarray_fini(&dup_cs.query_access_ranges);
      assert(hdev.query_stamps.gpu_access_count == 80);

      /* Advance signalled_value past point 10 and trigger prune: the re-noted
       * entry (point 25) survives while stale hint indices remain safe. */
      p_atomic_set(&hq.drm.signalled_value, 15);
      hdev.query_stamps.gpu_access_prune_threshold = 1;
      struct hk_cs post_cs;
      init_cdm_cs(&post_cs);
      hk_cs_note_query_range(&post_cs, 999u, 0, 8);
      hk_query_stamps_note_cs(&hdev, &hq, 30, &post_cs);
      util_dynarray_fini(&post_cs.query_access_ranges);
      assert(hdev.query_stamps.gpu_access_count == 2);

      /* Re-noted entry (point 25) still conflicts with host reset while pruned
       * peer entry (point 10) does not. */
      struct hk_query_pool p_live = {
         .vk = {.query_type = VK_QUERY_TYPE_TIMESTAMP, .query_count = 4},
         .handle = probe_handle,
         .query_stride = sizeof(uint64_t),
      };
      struct hk_query_pool p_pruned = {
         .vk = {.query_type = VK_QUERY_TYPE_TIMESTAMP, .query_count = 4},
         .handle = other_handle,
         .query_stride = sizeof(uint64_t),
      };
      struct hk_ts_query_reset r_live = {.pool = &p_live, .first_query = 0, .query_count = 1};
      struct hk_ts_query_reset r_pruned = {.pool = &p_pruned, .first_query = 0, .query_count = 1};
      assert(hk_query_stamps_host_reset_conflict(&hdev, &r_live, 1, NULL));
      assert(!hk_query_stamps_host_reset_conflict(&hdev, &r_pruned, 1, NULL));

      hk_query_stamps_finish(&hdev);
   }

   puts("hk_query_stamps: ok");
   return 0;
}
