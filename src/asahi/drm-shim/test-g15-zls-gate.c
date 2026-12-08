/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify the G15/M3 legacy ZLS compression submit gate across G15G, G15S, and
 * G15C in both legacy and 27.2 (COMPUTE_TI_SPILL_LAUNCH) modes, checking the
 * kernel ioctl errno (ENOTSUPP=524 on G15G, EOPNOTSUPP on G15S/G15C). */
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/asahi_drm.h"

#define SHIM_KERNEL_ENOTSUPP 524
#define ZLS_CTRL_Z_COMPRESS  ((UINT64_C(1) << 2) | (UINT64_C(1) << 6))
#define ZLS_CTRL_S_COMPRESS  ((UINT64_C(1) << 4) | (UINT64_C(1) << 8))

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s (errno=%d)\n", __FILE__, __LINE__, #x,     \
                 errno);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct render_pkt {
   struct drm_asahi_cmd_header header;
   struct drm_asahi_cmd_render render;
};

static int
submit_render(int fd, uint32_t queue_id, const struct drm_asahi_cmd_render *r)
{
   struct render_pkt pkt = {
      .header = {
         .cmd_type = DRM_ASAHI_CMD_RENDER,
         .size = sizeof(pkt.render),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      },
      .render = *r,
   };
   struct drm_asahi_submit submit = {
      .queue_id = queue_id,
      .cmdbuf = (uintptr_t)&pkt,
      .cmdbuf_size = sizeof(pkt),
   };
   errno = 0;
   return drmIoctl(fd, DRM_IOCTL_ASAHI_SUBMIT, &submit);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   struct drm_asahi_params_global params = {0};
   struct drm_asahi_get_params get = {
      .pointer = (uintptr_t)&params,
      .size = sizeof(params),
   };
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_GET_PARAMS, &get));
   CHECK(params.gpu_generation == 15);

   const bool full_zls =
      (params.features & DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH) != 0;
   const char *expect_env = getenv("ASAHI_TEST_EXPECT_FULL_ZLS");
   if (expect_env)
      CHECK(full_zls == (strcmp(expect_env, "0") != 0));
   const int expect_err =
      params.gpu_variant == 'G' ? SHIM_KERNEL_ENOTSUPP : EOPNOTSUPP;

   struct drm_asahi_vm_create vm = {0};
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_VM_CREATE, &vm));

   struct drm_asahi_gem_create bo = {.size = 0x20000};
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, &bo));

   struct drm_asahi_gem_mmap_offset mmap_off = {.handle = bo.handle};
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &mmap_off));
   uint32_t *map =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mmap_off.offset);
   CHECK(map != MAP_FAILED);
   map[0] = 0x21000960u; /* valid legacy G15S VDM root */

   const uint64_t va = UINT64_C(0x2000000000);
   struct drm_asahi_gem_bind_op op = {
      .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
      .handle = bo.handle,
      .addr = va,
      .range = bo.size,
   };
   struct drm_asahi_vm_bind bind = {
      .vm_id = vm.vm_id,
      .num_binds = 1,
      .stride = sizeof(op),
      .userptr = (uintptr_t)&op,
   };
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_VM_BIND, &bind));

   struct drm_asahi_queue_create queue = {
      .vm_id = vm.vm_id,
      .usc_exec_base = va,
   };
   CHECK(!drmIoctl(fd, DRM_IOCTL_ASAHI_QUEUE_CREATE, &queue));

   const struct drm_asahi_cmd_render base = {
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .samples = 1,
      .utile_width_px = 16,
      .utile_height_px = 16,
      .sample_size_B = 8,
      .vdm_ctrl_stream_base = va,
      .isp_scissor_base = va + 0x100,
   };

   /* 1. Single-sample, single-layer compressed depth is always admitted. */
   struct drm_asahi_cmd_render r = base;
   r.zls_ctrl = ZLS_CTRL_Z_COMPRESS;
   r.depth.base = va + 0x1000;
   r.depth.comp_base = va + 0x18000;
   CHECK(submit_render(fd, queue.queue_id, &r) == 0);

   /* 2. Compressed stencil is rejected on legacy G15, admitted on 27.2. */
   r = base;
   r.zls_ctrl = ZLS_CTRL_S_COMPRESS;
   r.stencil.base = va + 0x1000;
   r.stencil.comp_base = va + 0x18000;
   if (full_zls) {
      CHECK(submit_render(fd, queue.queue_id, &r) == 0);
   } else {
      CHECK(submit_render(fd, queue.queue_id, &r) == -1 && errno == expect_err);
   }

   /* 3. Nonzero stencil comp_stride is rejected on legacy G15. */
   r = base;
   r.zls_ctrl = ZLS_CTRL_S_COMPRESS;
   r.stencil.base = va + 0x1000;
   r.stencil.comp_base = va + 0x18000;
   r.stencil.comp_stride = 0x4000;
   if (full_zls) {
      CHECK(submit_render(fd, queue.queue_id, &r) == 0);
   } else {
      CHECK(submit_render(fd, queue.queue_id, &r) == -1 && errno == expect_err);
      r.zls_ctrl = 0;
      r.stencil.comp_base = 0;
      CHECK(submit_render(fd, queue.queue_id, &r) == -1 && errno == expect_err);
   }

   /* 4. Multisampled compressed depth is rejected on legacy G15, admitted on 27.2. */
   r = base;
   r.samples = 4;
   r.zls_ctrl = ZLS_CTRL_Z_COMPRESS;
   r.depth.base = va + 0x1000;
   r.depth.comp_base = va + 0x18000;
   if (full_zls) {
      CHECK(submit_render(fd, queue.queue_id, &r) == 0);
   } else {
      CHECK(submit_render(fd, queue.queue_id, &r) == -1 && errno == expect_err);
   }

   /* 5. Layered compressed depth is rejected on legacy G15, admitted on 27.2. */
   r = base;
   r.layers = 2;
   r.zls_ctrl = ZLS_CTRL_Z_COMPRESS;
   r.depth.base = va + 0x1000;
   r.depth.stride = 1;
   r.depth.comp_base = va + 0x18000;
   if (full_zls) {
      CHECK(submit_render(fd, queue.queue_id, &r) == 0);
   } else {
      CHECK(submit_render(fd, queue.queue_id, &r) == -1 && errno == expect_err);
   }

   munmap(map, bo.size);
   close(fd);
   printf("PASS G15%c ZLS gate (full_zls=%d, expect_err=%d)\n",
          (char)params.gpu_variant, (int)full_zls, expect_err);
   return 0;
}
