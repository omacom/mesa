/* SPDX-License-Identifier: MIT */

/* Host-visible submit sequences (vk_device::host_seq_passed): host waits and
 * value queries on timeline syncobjs must use a recorded sequence when it
 * proves the wait complete, and fall back to the kernel otherwise.  The
 * kernel is a mock that counts calls; the test plays the GPU's sequence.
 */

#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "util/os_time.h"
#include "util/u_sync_provider.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

struct test_provider {
   struct util_sync_provider base;
   unsigned kernel_waits;
   uint64_t kernel_value;
};

/* The "GPU": sequence written so far, and how many host_seq_passed calls
 * it takes for it to advance to gpu_seq_next (0 = never).
 */
static uint32_t gpu_seq;
static uint32_t gpu_seq_next;
static unsigned gpu_seq_advance_after;
static unsigned passed_calls;
static const void *passed_src;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      exit(EXIT_FAILURE);
   }
}

static int
create(struct util_sync_provider *p, uint32_t flags, uint32_t *handle)
{
   *handle = 1;
   return 0;
}

static int
destroy(struct util_sync_provider *p, uint32_t handle)
{
   return 0;
}

static int
fd_to_handle(struct util_sync_provider *p, int fd, uint32_t *handle)
{
   *handle = 2;
   return 0;
}

static int
binary_wait(struct util_sync_provider *base, uint32_t *handles,
            unsigned count, int64_t timeout, unsigned flags, uint32_t *first)
{
   struct test_provider *p = (struct test_provider *)base;
   p->kernel_waits++;
   return 0;
}

static int
timeline_wait(struct util_sync_provider *base, uint32_t *handles,
              uint64_t *points, unsigned count, int64_t timeout,
              unsigned flags, uint32_t *first)
{
   struct test_provider *p = (struct test_provider *)base;
   p->kernel_waits++;
   return 0;
}

static int
query(struct util_sync_provider *base, uint32_t *handles, uint64_t *points,
      uint32_t count, uint32_t flags)
{
   struct test_provider *p = (struct test_provider *)base;
   points[0] = p->kernel_value;
   return 0;
}

static bool
host_seq_passed(struct vk_device *device, const void *src, uint32_t seq)
{
   passed_calls++;
   passed_src = src;
   if (gpu_seq_advance_after && passed_calls >= gpu_seq_advance_after)
      gpu_seq = gpu_seq_next;
   return (int32_t)(gpu_seq - seq) >= 0;
}

struct fixture {
   struct vk_device device;
   struct test_provider provider;
   struct vk_sync_type type;
   struct vk_drm_syncobj timeline;
   struct vk_drm_syncobj binary;
};

static int queue_a, queue_b;

static void
fixture_init(struct fixture *f, uint32_t spin_us)
{
   memset(f, 0, sizeof(*f));
   f->device._lost.reported = true;
   f->device.host_seq_passed = host_seq_passed;
   f->device.host_seq_spin_us = spin_us;
   simple_mtx_init(&f->device.host_seq_mtx, mtx_plain);
   f->provider.base = (struct util_sync_provider) {
      .create = create,
      .destroy = destroy,
      .fd_to_handle = fd_to_handle,
      .wait = binary_wait,
      .timeline_wait = timeline_wait,
      .query = query,
   };
   f->device.sync = &f->provider.base;
   f->type = vk_drm_syncobj_get_type_from_provider(&f->provider.base);
   require(f->type.wait_many && f->type.get_value, "mock type lacks waits");
   /* Building the type probes the kernel wait once */
   f->provider.kernel_waits = 0;

   f->timeline.base.type = &f->type;
   f->timeline.base.flags = VK_SYNC_IS_TIMELINE;
   require(f->type.init(&f->device, &f->timeline.base, 0) == VK_SUCCESS,
           "timeline init");
   f->binary.base.type = &f->type;
   require(f->type.init(&f->device, &f->binary.base, 0) == VK_SUCCESS,
           "binary init");

   gpu_seq = 0;
   gpu_seq_next = 0;
   gpu_seq_advance_after = 0;
   passed_calls = 0;
   passed_src = NULL;
}

static VkResult
wait_one_timeout(struct fixture *f, struct vk_drm_syncobj *sobj,
                 uint64_t value, enum vk_sync_wait_flags flags,
                 uint64_t abs_timeout_ns)
{
   const struct vk_sync_wait wait = {
      .sync = &sobj->base,
      .stage_mask = ~0,
      .wait_value = value,
   };
   return f->type.wait_many(&f->device, 1, &wait, flags, abs_timeout_ns);
}

static VkResult
wait_one(struct fixture *f, struct vk_drm_syncobj *sobj, uint64_t value,
         enum vk_sync_wait_flags flags)
{
   return wait_one_timeout(f, sobj, value, flags, INT64_MAX);
}

static void
test_passed_sequence_skips_kernel(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 7, 5);
   gpu_seq = 7;

   require(wait_one(&f, &f.timeline, 5, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 0, "passed sequence reached the kernel");
   require(passed_src == &queue_a, "wrong sequence source");
   require(wait_one(&f, &f.timeline, 3, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0, "earlier point reached the kernel");
   printf("passed sequence skips the kernel: PASS\n");
}

static void
test_spin_sees_sequence_land(void)
{
   struct fixture f;
   fixture_init(&f, 1000000 /* 1 s budget, ends as soon as it lands */);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 9, 2);
   gpu_seq = 8;
   gpu_seq_next = 9;
   gpu_seq_advance_after = 50;

   require(wait_one(&f, &f.timeline, 2, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 0, "spin fell back to the kernel");
   require(passed_calls >= 50, "spin did not poll");
   printf("spin sees the sequence land: PASS\n");
}

static void
test_spin_miss_falls_back_and_backs_off(void)
{
   struct fixture f;
   fixture_init(&f, 200);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 4, 1);
   gpu_seq = 3;

   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 1, "miss did not fall back");
   require(p_atomic_read(&f.device.host_seq_spin_skip) == 0,
           "a single miss started the back-off");

   /* Polls and short timeouts are not misses */
   passed_calls = 0;
   require(wait_one_timeout(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE, 0) ==
           VK_SUCCESS && passed_calls == 1, "poll spun");
   require(wait_one_timeout(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE,
                            os_time_get_nano() + 20000) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 3 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 1,
           "caller-bounded waits counted as misses");

   /* A second consecutive miss starts it */
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 4, "second miss did not fall back");
   require(p_atomic_read(&f.device.host_seq_spin_skip) == 2,
           "second miss did not start the back-off");

   /* During the back-off the sequence is still checked once, no spin */
   passed_calls = 0;
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(passed_calls == 1, "backed-off wait spun");
   require(f.provider.kernel_waits == 5, "backed-off wait skipped the kernel");

   gpu_seq = 4;
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 5,
           "backed-off wait ignored a passed sequence");

   /* A spin that sees the sequence resets the back-off */
   p_atomic_set(&f.device.host_seq_spin_skip, 0);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 5, 2);
   gpu_seq_next = 5;
   gpu_seq_advance_after = passed_calls + 3;
   require(wait_one(&f, &f.timeline, 2, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 5, "spin hit fell back");
   require(p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "spin hit kept the miss count");
   printf("spin miss falls back and backs off: PASS\n");
}

static void
test_uncovered_waits_use_kernel(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 4, 6);
   gpu_seq = 4;

   /* A later point than the record covers */
   require(wait_one(&f, &f.timeline, 7, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1, "uncovered point skipped the kernel");

   /* Binary syncs are never recorded */
   vk_drm_syncobj_set_host_seq(&f.device, &f.binary.base, &queue_a, 4, 1);
   require(f.binary.host_seq_src == NULL, "binary sync got a record");
   require(wait_one(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 2, "binary wait skipped the kernel");

   /* Wait-any and wait-pending keep their kernel semantics */
   require(wait_one(&f, &f.timeline, 6, VK_SYNC_WAIT_ANY) == VK_SUCCESS &&
           f.provider.kernel_waits == 3, "wait-any skipped the kernel");
   require(wait_one(&f, &f.timeline, 6, VK_SYNC_WAIT_PENDING) == VK_SUCCESS &&
           f.provider.kernel_waits == 4, "wait-pending skipped the kernel");

   /* An older signal never lowers the record */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_b, 9, 2);
   require(f.timeline.host_seq_value == 6 && f.timeline.host_seq_src == &queue_a,
           "older signal replaced the record");
   printf("uncovered waits use the kernel: PASS\n");
}

static void
test_get_value_reports_passed_sequence(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   f.provider.kernel_value = 3;
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 12, 5);

   uint64_t value = 0;
   gpu_seq = 11;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 3, "unpassed sequence changed the value");
   gpu_seq = 12;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 5, "passed sequence not reported");
   f.provider.kernel_value = 8;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 8, "record lowered the kernel value");

   /* A newer record whose sequence has not passed must not take back a
    * point already reported while the kernel still lags.
    */
   f.provider.kernel_value = 3;
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 14, 9);
   gpu_seq = 13;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 5, "newer record lowered a reported value");

   /* Same for a point a fast wait returned on */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 15, 10);
   gpu_seq = 15;
   require(wait_one(&f, &f.timeline, 7, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0, "wait reached the kernel");
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 16, 11);
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value >= 7, "value below a completed wait");
   printf("get_value reports the passed sequence: PASS\n");
}

static void
test_import_clears_record(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 2, 4);
   gpu_seq = 2;

   require(f.type.import_opaque_fd(&f.device, &f.timeline.base, 42) ==
           VK_SUCCESS, "import");
   require(f.timeline.host_seq_src == NULL, "import kept the record");
   require(wait_one(&f, &f.timeline, 4, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1, "imported payload used a stale record");
   printf("import clears the record: PASS\n");
}

int
main(void)
{
   test_passed_sequence_skips_kernel();
   test_spin_sees_sequence_land();
   test_spin_miss_falls_back_and_backs_off();
   test_uncovered_waits_use_kernel();
   test_get_value_reports_passed_sequence();
   test_import_clears_record();
   return EXIT_SUCCESS;
}
