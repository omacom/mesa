/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/lib/agx_device_aurora.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* pipelineCacheUUID and the disk cache are keyed on everything that changes
 * generated code, including the kernel's feature bits; the opaque image
 * layout UUID is keyed on the generation contract only. */
#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         return 1;                                                             \
      }                                                                        \
   } while (0)

struct id {
   uint8_t uuid[VK_UUID_SIZE];
   uint64_t disk;
};

static uint8_t sha[32];
static uint64_t flags = 0x1234, env = 0xfeedface;

static struct id
identity(const struct agx_device *dev)
{
   struct id id;
   memset(&id, 0xa5, sizeof(id));
   hk_cache_identity(sha, dev, flags, env, id.uuid, &id.disk);
   return id;
}

static bool
same(struct id a, struct id b)
{
   return !memcmp(a.uuid, b.uuid, sizeof(a.uuid)) && a.disk == b.disk;
}

/* Both halves move: a stale disk cache is as wrong as a stale UUID. */
static bool
both_differ(struct id a, struct id b)
{
   return memcmp(a.uuid, b.uuid, sizeof(a.uuid)) && a.disk != b.disk;
}

static bool
layout_same(const struct agx_device *a, const struct agx_device *b)
{
   uint8_t ua[VK_UUID_SIZE], ub[VK_UUID_SIZE];
   hk_layout_identity(a, ua);
   hk_layout_identity(b, ub);
   return !memcmp(ua, ub, sizeof(ua));
}

int
main(void)
{
   for (unsigned i = 0; i < sizeof(sha); ++i)
      sha[i] = i * 7 + 1;

   struct agx_device dev = {.chip = AGX_CHIP_G13G};
   dev.params.gpu_generation = 13;
   dev.params.num_clusters_total = 1;
   dev.params.gpu_variant = 'G';
   dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;

   const struct id base = identity(&dev);
   CHECK(same(base, identity(&dev)));

   /* The disk cache uses the same identity as pipelineCacheUUID. */
   CHECK(!memcmp(&base.disk, base.uuid, sizeof(base.disk)));

   /* Every kernel feature bit, all 64, is part of the identity, and none of
    * them moves the image layout (on G13G no feature changes it). */
   for (unsigned bit = 0; bit < 64; ++bit) {
      struct agx_device other = dev;
      other.params.features ^= UINT64_C(1) << bit;
      CHECK(both_differ(base, identity(&other)));
      CHECK(layout_same(&dev, &other));
   }

   struct agx_device multi = dev;
   multi.params.num_clusters_total = 2;
   CHECK(both_differ(base, identity(&multi)));
   CHECK(layout_same(&dev, &multi));

   /* The compiler ABI, flags, environment and generation contract also
    * partition the cache. Only the generation contract moves the layout. */
   sha[31] ^= 1;
   CHECK(both_differ(base, identity(&dev)));
   sha[31] ^= 1;
   flags ^= 1;
   CHECK(both_differ(base, identity(&dev)));
   flags ^= 1;
   env ^= UINT64_C(1) << 63;
   CHECK(both_differ(base, identity(&dev)));
   env ^= UINT64_C(1) << 63;
   CHECK(same(base, identity(&dev)));

   struct agx_device rev = dev;
   rev.params.gpu_revision = 1;
   CHECK(both_differ(base, identity(&rev)));
   CHECK(!layout_same(&dev, &rev));

   struct agx_device chip = dev;
   chip.chip = AGX_CHIP_G14G;
   chip.params.gpu_generation = 14;
   CHECK(both_differ(base, identity(&chip)));
   CHECK(!layout_same(&dev, &chip));

   /* AURORA_* and BRL_* codegen-affecting env vars must perturb the cache key,
    * while runtime-only BRL_FRAME_ANATOMY must not. */
   unsetenv("AURORA_MESA_DEBUG");
   unsetenv("BRL_PERFTEST");
   unsetenv("BRL_FRAME_ANATOMY");
   unsetenv("BRL_FRAME_ANATOMY_DUMP");
   unsetenv("BRL_PRELINK");
   unsetenv("BRL_PRELINK_EXTRA");
   const uint64_t env_base = hk_codegen_env_hash();

   setenv("AURORA_MESA_DEBUG", "nocompress", 1);
   CHECK(hk_codegen_env_hash() != env_base);
   unsetenv("AURORA_MESA_DEBUG");
   CHECK(hk_codegen_env_hash() == env_base);

   /* Replay and draw must agree on the cache identity. Only the exact
    * prelink option is runtime-only, including in combination with a
    * code-generating option.
    */
   setenv("BRL_PRELINK", "fragment,unusedr8", 1);
   CHECK(hk_codegen_env_hash() == env_base);
   setenv("BRL_PRELINK_EXTRA", "1", 1);
   CHECK(hk_codegen_env_hash() != env_base);
   unsetenv("BRL_PRELINK_EXTRA");
   setenv("BRL_PERFTEST", "noborder", 1);
   const uint64_t with_prelink = hk_codegen_env_hash();
   CHECK(with_prelink != env_base);
   unsetenv("BRL_PRELINK");
   CHECK(hk_codegen_env_hash() == with_prelink);
   unsetenv("BRL_PERFTEST");

   setenv("BRL_PERFTEST", "noborder", 1);
   CHECK(hk_codegen_env_hash() != env_base);
   unsetenv("BRL_PERFTEST");
   CHECK(hk_codegen_env_hash() == env_base);

   setenv("BRL_FRAME_ANATOMY", "/tmp/fa.log", 1);
   CHECK(hk_codegen_env_hash() == env_base);
   unsetenv("BRL_FRAME_ANATOMY");

   setenv("BRL_FRAME_ANATOMY_DUMP", "/tmp/fa-dump", 1);
   CHECK(hk_codegen_env_hash() != env_base);
   unsetenv("BRL_FRAME_ANATOMY_DUMP");
   CHECK(hk_codegen_env_hash() == env_base);

   /* M5 (G17C) cache identity tracks compute resources and drm/aurora
    * COMPUTE_RAY_QUERY (hk_m5_rt_supported) without perturbing the opaque
    * image layout UUID. */
   struct agx_device m5 = {.chip = AGX_CHIP_G17C};
   m5.params.gpu_generation = 17;
   m5.params.gpu_variant = 'C';
   m5.params.features = DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   const struct id m5_rt_id = identity(&m5);
   struct agx_device m5_no_rt = m5;
   m5_no_rt.params.features = 0;
   CHECK(both_differ(m5_rt_id, identity(&m5_no_rt)));
   CHECK(layout_same(&m5, &m5_no_rt));

   struct agx_aurora_v2_state aurora_rt = {
      .info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RAY_QUERY,
   };
   struct agx_aurora_v2_state aurora_no_rt = {0};
   struct agx_device m5_aurora_on = m5, m5_aurora_off = m5;
   m5_aurora_on.aurora_v2 = &aurora_rt;
   m5_aurora_off.aurora_v2 = &aurora_no_rt;
   CHECK(both_differ(identity(&m5_aurora_on), identity(&m5_aurora_off)));
   CHECK(layout_same(&m5_aurora_on, &m5_aurora_off));

   /* driconf's hk_d3d_nearest_mip changes the code emitted for LOD queries,
    * and applications with and without it share the disk cache. */
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   pdev.vk.instance = &instance.vk;
   /* With every dev.debug bit set, the option must still add a bit of its
    * own: it cannot overlap dev.debug or hk_fs_structure_key_bits(). */
   pdev.dev.debug = UINT32_MAX;
   const uint64_t vulkan_mip = hk_physical_device_compiler_flags(&pdev);
   instance.drirc.misc.d3d_nearest_mip = true;
   const uint64_t d3d_mip = hk_physical_device_compiler_flags(&pdev);
   CHECK((d3d_mip & vulkan_mip) == vulkan_mip);
   CHECK(d3d_mip & ~vulkan_mip);
   /* The bit sits above 32, so the identity must hash all 64 bits. */
   CHECK((uint32_t)d3d_mip == (uint32_t)vulkan_mip);
   flags = vulkan_mip;
   const struct id vulkan_id = identity(&dev);
   flags = d3d_mip;
   CHECK(both_differ(vulkan_id, identity(&dev)));
   instance.drirc.misc.d3d_nearest_mip = false;
   CHECK(hk_physical_device_compiler_flags(&pdev) == vulkan_mip);

   instance.drirc.misc.clamp_unorm16_unit_z_sqrt = true;
   const uint64_t clamp_z = hk_physical_device_compiler_flags(&pdev);
   CHECK((clamp_z & vulkan_mip) == vulkan_mip);
   CHECK(clamp_z & ~vulkan_mip);
   CHECK(clamp_z != d3d_mip);
   CHECK((uint32_t)clamp_z == (uint32_t)vulkan_mip);
   flags = clamp_z;
   const struct id clamp_z_id = identity(&dev);
   CHECK(both_differ(vulkan_id, clamp_z_id));

   instance.drirc.misc.d3d_nearest_mip = true;
   const uint64_t both_opts = hk_physical_device_compiler_flags(&pdev);
   CHECK(both_opts == (d3d_mip | clamp_z));
   CHECK(both_opts != d3d_mip && both_opts != clamp_z);
   flags = both_opts;
   CHECK(both_differ(clamp_z_id, identity(&dev)));

   instance.drirc.misc.d3d_nearest_mip = false;
   instance.drirc.misc.clamp_unorm16_unit_z_sqrt = false;
   CHECK(hk_physical_device_compiler_flags(&pdev) == vulkan_mip);

   instance.drirc.misc.d3d_clamp_float_rt = true;
   const uint64_t clamp_rt = hk_physical_device_compiler_flags(&pdev);
   CHECK((clamp_rt & vulkan_mip) == vulkan_mip);
   CHECK(clamp_rt & ~vulkan_mip);
   CHECK(clamp_rt != d3d_mip && clamp_rt != clamp_z);
   CHECK((uint32_t)clamp_rt == (uint32_t)vulkan_mip);
   flags = clamp_rt;
   const struct id clamp_rt_id = identity(&dev);
   CHECK(both_differ(vulkan_id, clamp_rt_id));
   CHECK(both_differ(clamp_z_id, clamp_rt_id));

   instance.drirc.misc.d3d_nearest_mip = true;
   instance.drirc.misc.clamp_unorm16_unit_z_sqrt = true;
   const uint64_t all_opts = hk_physical_device_compiler_flags(&pdev);
   CHECK(all_opts == (d3d_mip | clamp_z | clamp_rt));
   flags = all_opts;
   CHECK(both_differ(clamp_rt_id, identity(&dev)));

   instance.drirc.misc.d3d_nearest_mip = false;
   instance.drirc.misc.clamp_unorm16_unit_z_sqrt = false;
   instance.drirc.misc.d3d_clamp_float_rt = false;
   CHECK(hk_physical_device_compiler_flags(&pdev) == vulkan_mip);

   printf("hk_cache_identity: OK\n");
   return 0;
}
