/*
 * Copyright 2010 Christoph Bumiller
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include "nouveau_screen.h"
#include "nouveau_context.h"
#include "nouveau_winsys.h"
#include "nouveau_fence.h"
#include "util/os_time.h"
#include "util/u_debug.h"

#if DETECT_OS_POSIX
#include <sched.h>
#endif

static bool
_nouveau_fence_wait(struct nouveau_fence *fence, struct util_debug_callback *debug);

/* Default time a fence wait polls the sequence the GPU writes before it
 * blocks in the kernel.  Waking up from the fence interrupt costs tens of
 * microseconds, which is a large part of the frame time for light
 * workloads, in particular on GPUs behind Thunderbolt/USB4.  The waiting
 * thread stays busy while it polls; NOUVEAU_FENCE_SPIN_US=0 disables it.
 */
#define NOUVEAU_FENCE_SPIN_US_DEFAULT 100
/* Waits that block right away after a poll timed out. */
#define NOUVEAU_FENCE_SPIN_BACKOFF 64

void
nouveau_fence_list_init(struct nouveau_fence_list *fence_list)
{
   simple_mtx_init(&fence_list->lock, mtx_plain);
   simple_mtx_init(&fence_list->bo_cache_lock, mtx_plain);
   fence_list->bo_cache_count = 0;
   fence_list->spin_ns = (uint64_t)debug_get_num_option(
      "NOUVEAU_FENCE_SPIN_US", NOUVEAU_FENCE_SPIN_US_DEFAULT) * 1000;
   fence_list->spin_skip = 0;
}

void
nouveau_fence_list_destroy(struct nouveau_fence_list *fence_list)
{
   for (unsigned i = 0; i < fence_list->bo_cache_count; i++)
      nouveau_bo_ref(NULL, &fence_list->bo_cache[i]);
   fence_list->bo_cache_count = 0;

   simple_mtx_destroy(&fence_list->bo_cache_lock);
   simple_mtx_destroy(&fence_list->lock);
}

static struct nouveau_bo *
nouveau_fence_bo_get(struct nouveau_fence_list *fence_list)
{
   struct nouveau_bo *bo = NULL;

   simple_mtx_lock(&fence_list->bo_cache_lock);
   if (fence_list->bo_cache_count)
      bo = fence_list->bo_cache[--fence_list->bo_cache_count];
   simple_mtx_unlock(&fence_list->bo_cache_lock);

   return bo;
}

/* Takes over the caller's reference to bo. */
static void
nouveau_fence_bo_put(struct nouveau_fence_list *fence_list,
                     struct nouveau_bo *bo)
{
   simple_mtx_lock(&fence_list->bo_cache_lock);
   if (fence_list->bo_cache_count < NOUVEAU_FENCE_BO_CACHE_SIZE) {
      fence_list->bo_cache[fence_list->bo_cache_count++] = bo;
      bo = NULL;
   }
   simple_mtx_unlock(&fence_list->bo_cache_lock);

   nouveau_bo_ref(NULL, &bo);
}

bool
nouveau_fence_new(struct nouveau_context *nv, struct nouveau_fence **fence)
{
   struct nouveau_fence *new_fence = CALLOC_STRUCT(nouveau_fence);
   if (!new_fence)
      return false;

   /* The fence BO is only used to wait for the submission that emitted the
    * fence (the kernel attaches the submission's fence to every BO it
    * references).  A BO whose fence has signalled is idle, so it can be
    * reused instead of allocating a new GEM object for every fence.
    */
   new_fence->bo = nouveau_fence_bo_get(&nv->screen->fence);
   if (!new_fence->bo) {
      int ret = nouveau_bo_new(nv->screen->device, NOUVEAU_BO_GART, 0x1000,
                               0x1000, NULL, &new_fence->bo);
      if (ret) {
         FREE(new_fence);
         return false;
      }
   }

   new_fence->screen = nv->screen;
   new_fence->context = nv;
   new_fence->ref = 1;
   list_inithead(&new_fence->work);

   *fence = new_fence;
   return true;
}

static void
nouveau_fence_trigger_work(struct nouveau_fence *fence)
{
   simple_mtx_assert_locked(&fence->screen->fence.lock);

   struct nouveau_fence_work *work, *tmp;

   LIST_FOR_EACH_ENTRY_SAFE(work, tmp, &fence->work, list) {
      work->func(work->data);
      list_del(&work->list);
      FREE(work);
   }
}

static void
_nouveau_fence_emit(struct nouveau_fence *fence)
{
   struct nouveau_screen *screen = fence->screen;
   struct nouveau_fence_list *fence_list = &screen->fence;

   simple_mtx_assert_locked(&fence_list->lock);

   assert(fence->state != NOUVEAU_FENCE_STATE_EMITTING);
   if (fence->state >= NOUVEAU_FENCE_STATE_EMITTED)
      return;

   /* set this now, so that if fence.emit triggers a flush we don't recurse */
   fence->state = NOUVEAU_FENCE_STATE_EMITTING;

   p_atomic_inc(&fence->ref);

   if (fence_list->tail)
      fence_list->tail->next = fence;
   else
      fence_list->head = fence;

   fence_list->tail = fence;

   fence_list->emit(&fence->context->pipe, &fence->sequence, fence->bo);

   assert(fence->state == NOUVEAU_FENCE_STATE_EMITTING);
   fence->state = NOUVEAU_FENCE_STATE_EMITTED;
}

static void
nouveau_fence_del(struct nouveau_fence *fence)
{
   struct nouveau_fence *it;
   struct nouveau_fence_list *fence_list = &fence->screen->fence;

   simple_mtx_assert_locked(&fence_list->lock);

   if (fence->state == NOUVEAU_FENCE_STATE_EMITTED ||
       fence->state == NOUVEAU_FENCE_STATE_FLUSHED) {
      if (fence == fence_list->head) {
         fence_list->head = fence->next;
         if (!fence_list->head)
            fence_list->tail = NULL;
      } else {
         for (it = fence_list->head; it && it->next != fence; it = it->next);
         if (it) {
            it->next = fence->next;
            if (fence_list->tail == fence)
               fence_list->tail = it;
         }
      }
   }

   if (!list_is_empty(&fence->work)) {
      debug_printf("WARNING: deleting fence with work still pending !\n");
      nouveau_fence_trigger_work(fence);
   }

   /* Only recycle BOs that are known to be idle: the fence never reached a
    * pushbuf, or the submission that referenced it has completed.
    */
   if (fence->state == NOUVEAU_FENCE_STATE_AVAILABLE ||
       fence->state == NOUVEAU_FENCE_STATE_SIGNALLED) {
      nouveau_fence_bo_put(fence_list, fence->bo);
      fence->bo = NULL;
   } else {
      nouveau_bo_ref(NULL, &fence->bo);
   }
   FREE(fence);
}

void
nouveau_fence_cleanup(struct nouveau_context *nv)
{
   if (nv->fence) {
      struct nouveau_fence_list *fence_list = &nv->screen->fence;
      struct nouveau_fence *current = NULL;

      /* nouveau_fence_wait will create a new current fence, so wait on the
       * _current_ one, and remove both.
       */
      simple_mtx_lock(&fence_list->lock);
      if (!nouveau_screen_is_device_lost(nv->screen)) {
         _nouveau_fence_ref(nv->fence, &current);
         _nouveau_fence_wait(current, NULL);
         _nouveau_fence_ref(NULL, &current);
      }
      _nouveau_fence_ref(NULL, &nv->fence);
      simple_mtx_unlock(&fence_list->lock);
   }
}

void
_nouveau_fence_update(struct nouveau_screen *screen, bool flushed)
{
   struct nouveau_fence *fence;
   struct nouveau_fence *next = NULL;
   struct nouveau_fence_list *fence_list = &screen->fence;
   u32 sequence = fence_list->update(&screen->base);

   simple_mtx_assert_locked(&fence_list->lock);

   /* If running under drm-shim, let all fences be signalled so things run to
    * completion (avoids a hang at the end of shader-db).
    */
   if (unlikely(screen->disable_fences))
      sequence = screen->fence.sequence;

   if (fence_list->sequence_ack == sequence)
      return;
   fence_list->sequence_ack = sequence;

   for (fence = fence_list->head; fence; fence = next) {
      next = fence->next;
      sequence = fence->sequence;

      fence->state = NOUVEAU_FENCE_STATE_SIGNALLED;

      nouveau_fence_trigger_work(fence);
      _nouveau_fence_ref(NULL, &fence);

      if (sequence == fence_list->sequence_ack)
         break;
   }
   fence_list->head = next;
   if (!next)
      fence_list->tail = NULL;

   if (flushed) {
      for (fence = next; fence; fence = fence->next)
         if (fence->state == NOUVEAU_FENCE_STATE_EMITTED)
            fence->state = NOUVEAU_FENCE_STATE_FLUSHED;
   }
}

#define NOUVEAU_FENCE_MAX_SPINS (1 << 31)

static bool
_nouveau_fence_signalled(struct nouveau_fence *fence)
{
   struct nouveau_screen *screen = fence->screen;

   simple_mtx_assert_locked(&screen->fence.lock);

   if (fence->state == NOUVEAU_FENCE_STATE_SIGNALLED)
      return true;

   if (fence->state >= NOUVEAU_FENCE_STATE_EMITTED)
      _nouveau_fence_update(screen, false);

   return fence->state == NOUVEAU_FENCE_STATE_SIGNALLED;
}

static bool
nouveau_fence_kick(struct nouveau_fence *fence)
{
   struct nouveau_context *context = fence->context;
   struct nouveau_screen *screen = fence->screen;
   struct nouveau_fence_list *fence_list = &screen->fence;
   bool current = !fence->sequence;

   simple_mtx_assert_locked(&fence_list->lock);

   /* wtf, someone is waiting on a fence in flush_notify handler? */
   assert(fence->state != NOUVEAU_FENCE_STATE_EMITTING);

   if (_nouveau_fence_signalled(fence))
      return true;

   if (unlikely(nouveau_screen_is_device_lost(screen)))
      return false;

   if (fence->state < NOUVEAU_FENCE_STATE_EMITTED) {
      if (PUSH_AVAIL(context->pushbuf) < 16) {
         if (nouveau_pushbuf_space(context->pushbuf, 16, 0, 0))
            return false;
      }
      _nouveau_fence_emit(fence);
   }

   if (fence->state < NOUVEAU_FENCE_STATE_FLUSHED) {
      if (nouveau_pushbuf_kick(context->pushbuf))
         return false;
   }

   if (current) {
      if (!_nouveau_fence_next(fence->context))
         return false;
   }

   _nouveau_fence_update(screen, false);

   return true;
}

/* Poll the fence for up to spin_ns.  If the GPU work outlasts that, stop
 * polling for the next NOUVEAU_FENCE_SPIN_BACKOFF waits, so GPU-bound
 * workloads don't burn CPU time on polls that cannot succeed.
 */
static bool
nouveau_fence_spin(struct nouveau_fence *fence)
{
   struct nouveau_fence_list *fence_list = &fence->screen->fence;

   simple_mtx_assert_locked(&fence_list->lock);

   if (!fence_list->spin_ns)
      return false;

   if (fence_list->spin_skip) {
      fence_list->spin_skip--;
      return false;
   }

   const int64_t end = os_time_get_nano() + fence_list->spin_ns;
   do {
      if (_nouveau_fence_signalled(fence))
         return true;
   } while (os_time_get_nano() < end);

   fence_list->spin_skip = NOUVEAU_FENCE_SPIN_BACKOFF;
   return false;
}

static bool
_nouveau_fence_wait(struct nouveau_fence *fence, struct util_debug_callback *debug)
{
   struct nouveau_screen *screen = fence->screen;
   struct nouveau_fence_list *fence_list = &screen->fence;
   int64_t start = 0;

   simple_mtx_assert_locked(&fence_list->lock);

   if (_nouveau_fence_signalled(fence))
      return true;

   if (debug && debug->debug_message)
      start = os_time_get_nano();

   if (!nouveau_fence_kick(fence))
      return false;

   if (fence->state < NOUVEAU_FENCE_STATE_SIGNALLED &&
       !nouveau_fence_spin(fence)) {
      NOUVEAU_DRV_STAT(screen, any_non_kernel_fence_sync_count, 1);
      int ret = nouveau_bo_wait(fence->bo, NOUVEAU_BO_RDWR, screen->client);
      if (ret) {
         debug_printf("Wait on fence %u (ack = %u, next = %u) errored with %s !\n",
                      fence->sequence,
                      fence_list->sequence_ack, fence_list->sequence, strerror(ret));
         return false;
      }

      _nouveau_fence_update(screen, false);
      if (fence->state != NOUVEAU_FENCE_STATE_SIGNALLED)
         return false;

      if (debug && debug->debug_message)
         util_debug_message(debug, PERF_INFO,
                            "stalled %.3f ms waiting for fence",
                            (os_time_get_nano() - start) / 1000000.f);
   }

   return true;
}

bool
_nouveau_fence_next(struct nouveau_context *nv)
{
   struct nouveau_fence_list *fence_list = &nv->screen->fence;

   simple_mtx_assert_locked(&fence_list->lock);

   if (nv->fence) {
      if (nv->fence->state < NOUVEAU_FENCE_STATE_EMITTING) {
         if (p_atomic_read(&nv->fence->ref) > 1)
            _nouveau_fence_emit(nv->fence);
         else
            return true;
      }

      _nouveau_fence_ref(NULL, &nv->fence);
   }

   if (unlikely(nouveau_screen_is_device_lost(nv->screen)))
      return false;

   return nouveau_fence_new(nv, &nv->fence);
}

void
nouveau_fence_unref_bo(void *data)
{
   struct nouveau_bo *bo = data;

   nouveau_bo_ref(NULL, &bo);
}

bool
nouveau_fence_work(struct nouveau_fence *fence,
                   void (*func)(void *), void *data)
{
   struct nouveau_fence_work *work;
   struct nouveau_screen *screen;

   if (!fence || fence->state == NOUVEAU_FENCE_STATE_SIGNALLED) {
      func(data);
      return true;
   }

   work = CALLOC_STRUCT(nouveau_fence_work);
   if (!work)
      return false;
   work->func = func;
   work->data = data;

   /* the fence might get deleted by fence_kick */
   screen = fence->screen;

   simple_mtx_lock(&screen->fence.lock);
   list_add(&work->list, &fence->work);
   if (++fence->work_count > 64)
      nouveau_fence_kick(fence);
   simple_mtx_unlock(&screen->fence.lock);
   return true;
}

void
_nouveau_fence_ref(struct nouveau_fence *fence, struct nouveau_fence **ref)
{
   if (fence)
      p_atomic_inc(&fence->ref);

   if (*ref) {
      simple_mtx_assert_locked(&(*ref)->screen->fence.lock);
      if (p_atomic_dec_zero(&(*ref)->ref))
         nouveau_fence_del(*ref);
   }

   *ref = fence;
}

void
nouveau_fence_ref(struct nouveau_fence *fence, struct nouveau_fence **ref,
                  struct nouveau_screen *screen)
{
   struct nouveau_fence_list *fence_list = &screen->fence;

   simple_mtx_lock(&fence_list->lock);
   _nouveau_fence_ref(fence, ref);
   simple_mtx_unlock(&fence_list->lock);
}

bool
nouveau_fence_wait(struct nouveau_fence *fence, struct util_debug_callback *debug)
{
   struct nouveau_fence_list *fence_list = &fence->screen->fence;
   simple_mtx_lock(&fence_list->lock);
   bool res = _nouveau_fence_wait(fence, debug);
   simple_mtx_unlock(&fence_list->lock);
   return res;
}

bool
nouveau_fence_next_if_current(struct nouveau_context *nv, struct nouveau_fence *fence)
{
   bool result = true;
   if (!fence)
      return false;
   simple_mtx_lock(&fence->screen->fence.lock);
   if (nv->fence == fence)
      result = _nouveau_fence_next(nv);
   simple_mtx_unlock(&fence->screen->fence.lock);
   if (unlikely(!result && nouveau_screen_is_device_lost(nv->screen)))
      nouveau_context_mark_device_lost(nv);
   return result;
}

bool
nouveau_fence_signalled(struct nouveau_fence *fence)
{
   simple_mtx_lock(&fence->screen->fence.lock);
   bool ret = _nouveau_fence_signalled(fence);
   simple_mtx_unlock(&fence->screen->fence.lock);
   return ret;
}
