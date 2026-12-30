/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX_DRM_NAME_H
#define AGX_DRM_NAME_H

#include <stdbool.h>
#include <string.h>

/* The kernel DRM driver name as reported by DRM_IOCTL_VERSION. The
 * Aurora kernel line renamed the driver from "asahi" (7.1 and older)
 * to "aurora" (7.3+); a userspace driver that admits only one name
 * enumerates zero devices on the other kernel. "virtio_gpu" is the
 * paravirtual AGX device.
 */

static inline bool
agx_drm_name_is_native(const char *name)
{
   return !strcmp(name, "asahi") || !strcmp(name, "aurora");
}

static inline bool
agx_drm_name_is_virtio(const char *name)
{
   return !strcmp(name, "virtio_gpu");
}

static inline bool
agx_drm_name_is_supported(const char *name)
{
   return agx_drm_name_is_native(name) || agx_drm_name_is_virtio(name);
}

#endif
