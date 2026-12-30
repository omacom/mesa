/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_drm_name.h"

#include <gtest/gtest.h>

/* The Aurora 7.3 kernel reports the DRM driver name "aurora" where 7.1
 * and older report "asahi". Both node filters (agx_open_device and
 * hk_create_drm_physical_device) go through these predicates, so the
 * names admitted here are exactly the names the ICD admits.
 */

TEST(drm_name, accepts_asahi_and_aurora_kernel_names)
{
   EXPECT_TRUE(agx_drm_name_is_native("asahi"));
   EXPECT_TRUE(agx_drm_name_is_native("aurora"));
   EXPECT_TRUE(agx_drm_name_is_supported("asahi"));
   EXPECT_TRUE(agx_drm_name_is_supported("aurora"));
}

TEST(drm_name, accepts_virtio_gpu_as_paravirtual)
{
   EXPECT_TRUE(agx_drm_name_is_virtio("virtio_gpu"));
   EXPECT_FALSE(agx_drm_name_is_native("virtio_gpu"));
   EXPECT_TRUE(agx_drm_name_is_supported("virtio_gpu"));
}

TEST(drm_name, rejects_other_drivers_and_misspellings)
{
   const char *rejected[] = {
      "", "as", "i915", "anv", "msm", "panfrost", "panthor", "nvidia",
      "asahi ", " asahi", "ASAHI", "Aurora", "aurora ", "virtio",
   };

   for (const char *name : rejected) {
      EXPECT_FALSE(agx_drm_name_is_native(name)) << name;
      EXPECT_FALSE(agx_drm_name_is_virtio(name)) << name;
      EXPECT_FALSE(agx_drm_name_is_supported(name)) << name;
   }
}
