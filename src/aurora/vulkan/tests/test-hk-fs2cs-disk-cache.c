/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Compile real synthetic shaders and use Mesa's disk cache. Only the GPU
 * allocations are simulated. Keep one reference per BO to check teardown.
 */
#include <string.h>
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "util/disk_cache.h"
#include "hk-fs2cs-test.h"

static struct {
   struct agx_bo bo;
   struct agx_va va;
} storage[96];
static unsigned num_bos, fail_allocations, compiles, lookups, stores;
static cache_key last_key;

static struct agx_bo *
alloc_bo(struct agx_device *dev, size_t size)
{
   if (fail_allocations) {
      --fail_allocations;
      return NULL;
   }
   CHECK(num_bos < ARRAY_SIZE(storage));
   struct agx_bo *bo = &storage[num_bos].bo;
   bo->va = &storage[num_bos++].va;
   bo->dev = dev;
   bo->size = ALIGN_POT(MAX2(size, 1), 4096);
   bo->va->addr = dev->shader_base + num_bos * 0x100000ull;
   bo->va->size_B = bo->size;
   bo->_map = calloc(1, bo->size);
   CHECK(bo->_map);
   p_atomic_set(&bo->refcnt, 2);
   return bo;
}

__typeof__(hk_code_alloc) __wrap_hk_code_alloc;
struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset)
{
   *offset = 0;
   return alloc_bo(&dev->dev, size);
}

__typeof__(agx_bo_create) __wrap_agx_bo_create;
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_bo(dev, size);
}

__typeof__(hk_device_ensure_geometry_heap) __wrap_hk_device_ensure_geometry_heap;
VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

/* Expected errors during fault injection have no Vulkan debug messenger. */
__typeof__(__vk_errorf) __wrap___vk_errorf;
VkResult
__wrap___vk_errorf(const void *obj, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   return result;
}

__typeof__(agx_preprocess_nir_native) __real_agx_preprocess_nir_native,
                                     __wrap_agx_preprocess_nir_native;
void
__wrap_agx_preprocess_nir_native(nir_shader *nir, enum agx_chip chip)
{
   ++compiles;
   __real_agx_preprocess_nir_native(nir, chip);
}

static enum {
   NORMAL,
   SHORT_RECORD,
   BIT_FLIP,
   WRONG_KEY,
   WRONG_SET,
   WRONG_STAGE,
   BAD_EXTENT,
   SHORT_PAYLOAD,
   EXTRA_BYTE,
} fault;

__typeof__(disk_cache_get) __real_disk_cache_get, __wrap_disk_cache_get;
void *
__wrap_disk_cache_get(struct disk_cache *cache, const cache_key key, size_t *size)
{
   ++lookups;
   memcpy(last_key, key, sizeof(last_key));
   uint8_t *data = __real_disk_cache_get(cache, key, size);
   if (fault == NORMAL)
      return data;

   CHECK(data && *size > sizeof(struct hk_shader_info) + sizeof(blake3_hash));
   if (fault == SHORT_RECORD) {
      *size = 2;
      return data;
   }
   if (fault == BIT_FLIP) {
      data[0] ^= 1;
      return data;
   }

   /* Recompute the digest for structural errors to exercise the reader
    * independently of the checksum.
    */
   cache_key digest_key;
   memcpy(digest_key, key, sizeof(digest_key));
   if (fault == WRONG_KEY) {
      digest_key[0] ^= 1;
   } else if (fault == WRONG_SET) {
      data[offsetof(struct hk_shader_info, set_count)]++;
   } else if (fault == WRONG_STAGE) {
      struct hk_shader_info info;
      memcpy(&info, data, sizeof(info));
      info.stage = MESA_SHADER_FRAGMENT;
      memcpy(data, &info, sizeof(info));
   } else if (fault == BAD_EXTENT) {
      const size_t offset = ALIGN_POT(sizeof(struct hk_shader_info), 4) + 4;
      struct agx_shader_info info;
      CHECK(*size >= offset + sizeof(info) + sizeof(blake3_hash));
      memcpy(&info, data + offset, sizeof(info));
      info.main_size = UINT32_MAX;
      memcpy(data + offset, &info, sizeof(info));
   } else if (fault == SHORT_PAYLOAD) {
      --*size;
   } else if (fault == EXTRA_BYTE) {
      ++*size;
      data = realloc(data, *size);
      CHECK(data);
   }
   const size_t payload = *size - sizeof(blake3_hash);
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, digest_key, sizeof(digest_key));
   _mesa_blake3_update(&ctx, data, payload);
   _mesa_blake3_final(&ctx, data + payload);
   return data;
}

__typeof__(disk_cache_put) __real_disk_cache_put, __wrap_disk_cache_put;
void
__wrap_disk_cache_put(struct disk_cache *cache, const cache_key key,
                      const void *data, size_t size, struct cache_item_metadata *meta)
{
   ++stores;
   CHECK(!memcmp(last_key, key, sizeof(last_key)));
   __real_disk_cache_put(cache, key, data, size, meta);
   disk_cache_wait_for_idle(cache);
}

static struct hk_fs2cs_key
test_key(unsigned id)
{
   return (struct hk_fs2cs_key){
      .vs_id = 1 + id,
      .fs_id = 2 + id,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 2,
      .rts = {make_rt_key(HK_FS2CS_RT_UINT, 0)},
   };
}

enum outcome { HIT, MISS, DISABLED, FAILED };

static struct hk_shader *
build(struct hk_device *dev, struct hk_fs2cs_key key, unsigned sets,
      enum test_fs_mode mode, enum outcome expected)
{
   nir_shader *vs = make_fullscreen_vs(), *fs = make_test_fs(mode);
   nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key,
                                      (struct agx_robustness){0}, NULL);
   CHECK(cs);
   ralloc_free(vs);
   ralloc_free(fs);

   const unsigned before = compiles, reads = lookups, writes = stores;
   struct hk_shader *shader = hk_fs2cs_compile_shader(dev, cs, sets);
   CHECK(compiles == before + (expected != HIT));
   CHECK(lookups == reads + (expected != DISABLED));
   CHECK(stores == writes + (expected == MISS));
   if (expected == FAILED) {
      CHECK(!shader);
      return NULL;
   }
   CHECK(shader && shader->compiled && shader->only_linked &&
         shader->only_linked->b.bo && shader->info.set_count == sets);
   CHECK(shader->info.stage == MESA_SHADER_COMPUTE &&
         shader->b.info.stage == MESA_SHADER_COMPUTE);
   return shader;
}

static void
same_program(const struct hk_shader *a, const struct hk_shader *b)
{
   CHECK(a != b && a->only_linked != b->only_linked);
   CHECK(a->only_linked->b.bo != b->only_linked->b.bo);
   CHECK(a->code_size && a->code_size == b->code_size);
   CHECK(!memcmp(a->code_ptr, b->code_ptr, a->code_size));
   CHECK(a->data_size == b->data_size);
   if (a->data_size)
      CHECK(!memcmp(a->data_ptr, b->data_ptr, a->data_size));
   CHECK(a->b.info.main_offset == b->b.info.main_offset);
   CHECK(a->b.info.main_size == b->b.info.main_size);
   CHECK(a->b.info.push_count == b->b.info.push_count);
   CHECK(a->root_descriptor_size == b->root_descriptor_size);
}

static void
check_lifecycle(struct hk_device *dev)
{
   hk_fs2cs_cache_init(dev);
   nir_shader *v = make_fullscreen_vs(), *f = make_test_fs(TEST_FS_UINT_SOLID);
   struct hk_shader vs = {0}, fs = {0};
   CHECK(hk_serialize_nested_nir(v, &vs.fs2cs_nir, &vs.fs2cs_nir_size));
   CHECK(hk_serialize_nested_nir(f, &fs.fs2cs_nir, &fs.fs2cs_nir_size));
   ralloc_free(v);
   ralloc_free(f);

   struct hk_fs2cs_key key = test_key(20);
   bool txd;
   struct hk_shader *a = hk_fs2cs_get_or_compile(dev, &vs, &fs, &key, &txd);
   CHECK(a && !txd);
   const unsigned reads = lookups, before = compiles;
   CHECK(a == hk_fs2cs_get_or_compile(dev, &vs, &fs, &key, &txd) && !txd);
   CHECK(reads == lookups);
   hk_fs2cs_cache_evict_shader(dev, key.vs_id);
   key = test_key(40);
   CHECK(hk_fs2cs_get_or_compile(dev, &vs, &fs, &key, &txd) && !txd);
   CHECK(reads + 1 == lookups && before == compiles);
   hk_fs2cs_cache_finish(dev);
   free(vs.fs2cs_nir);
   free(fs.fs2cs_nir);
}

static nir_shader *
make_mrt_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fs2cs_mrt_vs");
   nir_io_semantics pos_in = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1};
   nir_def *pos = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                                 .io_semantics = pos_in,
                                 .dest_type = nir_type_float32);
   nir_io_semantics pos_out = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .io_semantics = pos_out,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   for (unsigned i = 0; i < 8; ++i) {
      nir_io_semantics in_sem = {
         .location = VERT_ATTRIB_GENERIC1 + i,
         .num_slots = 1,
      };
      nir_def *c = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 1 + i,
                                  .io_semantics = in_sem,
                                  .dest_type = nir_type_float32);
      nir_io_semantics out_sem = {
         .location = VARYING_SLOT_VAR0 + i,
         .num_slots = 1,
      };
      nir_store_output(&b, c, nir_imm_int(&b, 0), .base = i,
                       .io_semantics = out_sem, .write_mask = 0xf,
                       .src_type = nir_type_float32);
   }
   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_mrt_vs");
   return b.shader;
}

static nir_shader *
make_mrt_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs_mrt_fs");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *v[8];
   for (unsigned i = 0; i < 8; ++i) {
      nir_io_semantics in_sem = {
         .location = VARYING_SLOT_VAR0 + i,
         .num_slots = 1,
      };
      v[i] = nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0),
                                         .base = i, .io_semantics = in_sem,
                                         .dest_type = nir_type_float32);
   }
   nir_def *acc = v[0];
   for (unsigned i = 1; i < 8; ++i)
      acc = nir_fadd(&b, acc, v[i]);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *c = nir_ffma(&b, acc, v[i], v[i + 4]);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0 + i,
         .num_slots = 1,
      };
      nir_store_output(&b, c, nir_imm_int(&b, 0), .base = i,
                       .io_semantics = out_sem, .write_mask = 0xf,
                       .src_type = nir_type_float32);
   }
   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_mrt_fs");
   return b.shader;
}

static void
check_g18g_mrt_scratch(struct hk_device *dev)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_features = dev->dev.params.features;
   struct disk_cache *saved_cache = dev->vk.physical->disk_cache;

   dev->vk.physical->disk_cache = NULL;
   dev->dev.chip = AGX_CHIP_G18G;

   struct hk_fs2cs_key key = {
      .vs_id = 900,
      .fs_id = 901,
      .num_verts = 6,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 4,
      .pbe_set = 2,
      .attribs_read = 0x1ff,
      .rts = {
         make_rt_key(HK_FS2CS_RT_FLOAT, 0),
         make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         make_rt_key(HK_FS2CS_RT_FLOAT, 2),
         make_rt_key(HK_FS2CS_RT_FLOAT, 3),
      },
      .dynamic_strides = 1,
      .attribs = {
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT},
      },
   };

   nir_shader *vs = make_mrt_vs(), *fs = make_mrt_fs();

   /* With G18 compute scratch enabled, the 3-MRT fused shader spills cleanly
    * instead of refusing RA and falling back to VDM. */
   dev->dev.params.features = saved_features | DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   nir_shader *cs_ok =
      hk_nir_build_fs2cs(vs, fs, &key, (struct agx_robustness){0}, NULL);
   CHECK(cs_ok);
   struct hk_shader *shader = hk_fs2cs_compile_shader(dev, cs_ok, 3);
   CHECK(shader && shader->compiled && shader->only_linked &&
         shader->only_linked->b.bo && shader->b.info.scratch_size > 0);
   hk_fs2cs_destroy_shader(dev, shader);

   /* Without G18 compute scratch support, has_scratch stays false and the
    * over-budget shader refuses cleanly rather than emitting unlaunchable spills. */
   dev->dev.params.features = saved_features & ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   nir_shader *cs_no =
      hk_nir_build_fs2cs(vs, fs, &key, (struct agx_robustness){0}, NULL);
   CHECK(cs_no);
   CHECK(!hk_fs2cs_compile_shader(dev, cs_no, 3));

   ralloc_free(vs);
   ralloc_free(fs);
   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_features;
   dev->vk.physical->disk_cache = saved_cache;
}

static void
check_controls(struct hk_device *dev, const struct hk_shader *original)
{
   struct disk_cache *cache = dev->vk.physical->disk_cache;
   dev->vk.physical->disk_cache = NULL;
   struct hk_fs2cs_key key = test_key(0);
   struct hk_shader *b = build(dev, key, 3, TEST_FS_UINT_SOLID, DISABLED);
   same_program(original, b);
   hk_fs2cs_destroy_shader(dev, b);
   dev->vk.physical->disk_cache = cache;

   b = build(dev, key, 4, TEST_FS_UINT_SOLID, MISS);
   hk_fs2cs_destroy_shader(dev, b);
   dev->dev.compute_placement = !dev->dev.compute_placement;
   b = build(dev, key, 3, TEST_FS_UINT_SOLID, MISS);
   hk_fs2cs_destroy_shader(dev, b);
   dev->dev.compute_placement = !dev->dev.compute_placement;

   dev->dev.params.features ^= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   b = build(dev, key, 3, TEST_FS_UINT_SOLID, MISS);
   hk_fs2cs_destroy_shader(dev, b);
   dev->dev.params.features ^= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;

   /* Output suppression must not reuse the program that writes RT0. */
   struct hk_fs2cs_key other = key;
   other.rts[0].write_mask = 0;
   b = build(dev, other, 3, TEST_FS_UINT_SOLID, MISS);
   hk_fs2cs_destroy_shader(dev, b);

   /* A failed compile must not create a persistent entry. */
   other.rts[0] = make_rt_key(HK_FS2CS_RT_FLOAT, 0);
   fail_allocations = 1;
   build(dev, other, 3, TEST_FS_AFFINE_DDX_DDY, FAILED);
   CHECK(!fail_allocations);
   b = build(dev, other, 3, TEST_FS_AFFINE_DDX_DDY, MISS);
   hk_fs2cs_destroy_shader(dev, b);

   /* Failure to allocate the cached BO must leave the NIR available. */
   fail_allocations = 1;
   b = build(dev, key, 3, TEST_FS_UINT_SOLID, MISS);
   CHECK(!fail_allocations);
   same_program(original, b);
   hk_fs2cs_destroy_shader(dev, b);

   for (fault = SHORT_RECORD; fault <= EXTRA_BYTE; ++fault) {
      b = build(dev, key, 3, TEST_FS_UINT_SOLID, MISS);
      same_program(original, b);
      hk_fs2cs_destroy_shader(dev, b);
   }
   fault = NORMAL;
   check_g18g_mrt_scratch(dev);
   check_lifecycle(dev);
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   glsl_type_singleton_init_or_ref();
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17S;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = UINT64_C(0x3d3e7cfe7c07);
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   pdev->vk.disk_cache = disk_cache_create("HK_FS2CS", "fs2cs-test", 33);
   CHECK(pdev->vk.disk_cache);
   const bool cold = !strcmp(argv[1], "cold");
   const bool disabled = !strcmp(argv[1], "disabled");
   /* Populate from replay, then require a cross-process cache hit on the
    * minimal device. Neither the outer key nor tier-1 may leak these bits.
    */
   if (cold) {
      dev->vk.enabled_features.customBorderColors = true;
      dev->vk.enabled_features.depthClipControl = true;
      dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
      dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind = true;
      dev->vk.enabled_features.rayQuery = true;
      dev->vk.enabled_features.nullDescriptor = true;
      dev->vk.enabled_features.robustBufferAccess2 = true;
      dev->m5_rt.enabled = true;
   }
   struct hk_shader *a = build(dev, test_key(cold ? 1 : 10), 3,
                               TEST_FS_UINT_SOLID,
                               disabled ? DISABLED : cold ? MISS : HIT);
   struct hk_fs2cs_key key = test_key(100);
   key.rts[0]._pad0 = 0x7;
   key.rts[0]._pad1 = 0xff;
   struct hk_shader *b = build(dev, key, 3, TEST_FS_UINT_SOLID,
                               disabled ? DISABLED : HIT);
   same_program(a, b);
   hk_fs2cs_destroy_shader(dev, b);
   if (!strcmp(argv[1], "controls"))
      check_controls(dev, a);

   hk_fs2cs_destroy_shader(dev, a);
   disk_cache_destroy(pdev->vk.disk_cache);
   for (unsigned i = 0; i < num_bos; ++i) {
      CHECK(p_atomic_read(&storage[i].bo.refcnt) == 1);
      free(storage[i].bo._map);
   }
   free(dev);
   free(pdev);
   free(instance);
   glsl_type_singleton_decref();
   return 0;
}
