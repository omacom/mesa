/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/lib/agx_device.h"
#include <sys/types.h>
#include "hk_private.h"
#include "util/os_misc.h"
#include "vk_physical_device.h"
#include "vk_sync.h"
#include "wsi_common.h"

/*
 * User-visible driver identity, reported in VkPhysicalDeviceDriverProperties
 * by every physical device this driver opens.  It does not depend on the chip,
 * so a newly enabled GPU reports it with no further change.  The driverID is
 * VK_DRIVER_ID_AURORA_BOREALIS, registered by Khronos for Aurora Silicon.
 */
#define HK_DRIVER_NAME "Borealis"
#define HK_DRIVER_INFO_SUFFIX ", Borealis"

struct hk_instance;
struct hk_physical_device;

struct hk_queue_family {
   VkQueueFlags queue_flags;
   uint32_t queue_count;
};

/* VK_EXT_memory_budget: "A heap's usage is an estimate of how much memory
 * the process is currently using in that heap." Every VkInstance enumerates
 * its own hk_physical_device, so the counters live in one record per render
 * node, shared by every physical device of that node in the process.
 */
struct hk_heap_usage {
   struct hk_heap_usage *next;
   dev_t render_dev;
   unsigned refcount;
   uint64_t used[3];
   p_atomic_uint64_t internal[3];
   p_atomic_uint64_t cached[3];
};

struct hk_memory_heap {
   uint64_t size;             /* VkMemoryHeap and single-allocation ceiling */
   uint64_t allocation_limit; /* Cumulative application allocations */
   uint64_t capacity;         /* Shared by applications and live driver BOs */
   /* Point into the physical device's hk_heap_usage. */
   uint64_t *used;
   p_atomic_uint64_t *internal;
   p_atomic_uint64_t *cached;
   VkMemoryHeapFlags flags;
};

static inline uint64_t
hk_heap_internal(const struct hk_memory_heap *heap)
{
   return heap->internal ? p_atomic_read(&heap->internal->value) : 0;
}

/* The legacy app limit can be smaller than the advertised heap. Only the
 * physical heap capacity is shared with driver allocations.
 */
static inline uint64_t
hk_heap_app_limit(const struct hk_memory_heap *heap, uint64_t internal)
{
   const uint64_t remaining = heap->capacity - MIN2(heap->capacity, internal);
   return MIN2(heap->allocation_limit, remaining);
}

struct hk_physical_device {
   struct vk_physical_device vk;
   dev_t render_dev;
   int master_fd;

   /* Only used for VK_EXT_memory_budget */
   struct agx_device dev;

   struct wsi_device wsi_device;

   uint8_t device_uuid[VK_UUID_SIZE];

   // TODO: add mapable VRAM heap if possible
   struct hk_heap_usage *heap_usage;
   struct hk_memory_heap mem_heaps[3];
   VkMemoryType mem_types[3];
   uint8_t mem_heap_count;
   uint8_t mem_type_count;

   struct {
      simple_mtx_t lock;
      int64_t when_ns;
      uint64_t available;
   } budget_sample;

   struct hk_queue_family queue_families[3];
   uint8_t queue_family_count;

   /* Kernel queue limits with DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES, zero
    * when the kernel does not report them. */
   struct drm_asahi_queue_limits queue_limits;

   struct vk_sync_type syncobj_sync_type;
   /* syncobj_sync_type's original operations, see hk_gpu_waits.h. */
   struct vk_sync_type syncobj_base_type;
   const struct vk_sync_type *sync_types[2];

   simple_mtx_t debug_compile_lock;

   /* Lazily initialized NIR library for software FP64 lowering. */
   struct nir_shader *float64_shader;
   simple_mtx_t float64_lock;

   /* Whether any [SU]SCALED format has sampled-image (or input-attachment)
    * features. Only then can a valid application descriptor carry a nonzero
    * hk_sampled_image_descriptor_sw::scaled_conversion kind. */
   bool scaled_sampling;
   bool scaled_storage;

   /* Set once a device of this GPU creates a sampler whose border colour G17P
    * shaders must emulate (hk_CreateSampler). Shaders compiled before then
    * leave the emulation out and are replaced by emulating twins when bound
    * (hk_border_twin); hk_deserialize_api_shader_impl() eagerly promotes
    * deferred-twin entries (reusing promoted twins from disk_cache) and rejects
    * demotions while shaders without border-eligible sampling stay cached. */
   uint32_t border_emulation;

   /* Set once a device of this GPU creates an RGBA4 UNORM image view
    * (hk_image_view_init) or a G17P CLAMP_TO_BORDER FLOAT_OPAQUE_BLACK
    * sampler (hk_CreateSampler). Native AGX3 only enables custom-border
    * emulation for FLOAT_OPAQUE_BLACK when both exist. */
   uint32_t has_rgba4_image;
   uint32_t has_rgba4_border_sampler;

   /* Bitmask of HK_MIN_LOD_CLASS_BIT(dim, type) classes for which a device of
    * this GPU has created an image view with a non-zero relative minLod
    * (hk_image_view_init). Shaders compiled before a matching class bit is set
    * leave emulation for that class out and switch to an emulating twin when
    * bound (hk_min_lod_twin); hk_deserialize_api_shader_impl() eagerly
    * promotes deferred-twin entries for active matching classes and refuses
    * demotions while shaders without matching sampling stay cached. */
   uint32_t min_lod_emulation_mask;

   /* Set once a device of this GPU creates a sparse-residency buffer
    * (hk_CreateBuffer). M5 shaders compiled before then leave sparse-buffer
    * guards out and are replaced by guarded twins when bound or
    * dispatched/drawn (hk_sparse_bda_twin); the shader cache key carries it. */
   uint32_t sparse_bda_residency;

   /* Set once a device of this GPU creates a non-point MIN/MAX sampler on a
    * Gen4/Gen4_HAL200 chip without native hardware sampler reduction
    * (hk_CreateSampler). Acts as a fast-path guard: when zero, no draw or
    * dispatch can bind an emulated MIN/MAX sampler; once set, draws and
    * dispatches promote to hk_minmax_twin() only when a bound descriptor set
    * intersecting the shader's minmax_set_mask carries a MIN/MAX sampler.
    * Gen5 chips (M5/M6) keep native hardware minmax and never set this flag. */
   uint32_t minmax_emulation;

   /* Set atomically once an emulated MIN/MAX sampler is serialized into a
    * VK_EXT_descriptor_buffer via vkGetDescriptorEXT() or a non-embedded
    * descriptor-buffer set layout's immutable sampler. Draws/dispatches with
    * non-embedded descriptor-buffer sets overlapping minmax_set_mask then
    * promote to hk_minmax_twin(). */
   uint32_t minmax_desc_buffer_used;

   /* Monotonic generation bumped whenever any pool descriptor set first gains
    * a MIN/MAX sampler or minmax_desc_buffer_used flips to 1, so repeated
    * submits can skip rescanning lazy-twin sites in O(1) when unchanged. */
   uint32_t minmax_desc_update_gen;

   /* Bitmask of active lazy LOD-bias emulation classes (hk_CreateSampler):
    * - HK_LOD_BIAS_EMU_ALL: any non-zero mipLodBias on Gen4, or any non-zero
    *   sampler bias on AGX3 hardware-bias parts that is not a d3d_nearest_mip
    *   no-op at explicit level 0.
    * - HK_LOD_BIAS_EMU_NONZERO_ONLY: a d3d_nearest_mip sampler whose +1/64
    *   adjustment is a no-op at explicit level 0 on AGX3 hardware-bias parts;
    *   shaders whose only eligible ops are txl(0.0) stay bias-free until
    *   HK_LOD_BIAS_EMU_ALL is set.
    * Shaders compiled before their trigger bit is set switch to a biased twin
    * when bound or drawn/dispatched (hk_lod_bias_twin). */
#define HK_LOD_BIAS_EMU_ALL          (1u << 0)
#define HK_LOD_BIAS_EMU_NONZERO_ONLY (1u << 1)
#define HK_LOD_BIAS_EMU_MASK    (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY)
   uint32_t lod_bias_emulation;

   /* Set once a device of this GPU creates a texel buffer view past 2^28
    * elements (hk_CreateBufferView or hk_texel_buffer_descriptor when
    * raw_kind != 0). AGX3 shaders compiled before then omit the raw-memory
    * fallback for integer texel buffers and switch to a long-texel twin when
    * bound or drawn/dispatched (hk_long_texel_twin);
    * hk_deserialize_api_shader_impl() eagerly promotes deferred-twin entries
    * (reusing promoted twins from disk_cache) and refuses demotions while
    * shaders without integer texel-buffer ops stay cached. */
   uint32_t long_texel_buffer;
};

VK_DEFINE_HANDLE_CASTS(hk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct hk_instance *
hk_physical_device_instance(struct hk_physical_device *pdev)
{
   return (struct hk_instance *)pdev->vk.instance;
}

VkResult hk_create_drm_physical_device(struct vk_instance *vk_instance,
                                       struct _drmDevice *drm_device,
                                       struct vk_physical_device **pdev_out);

void hk_physical_device_destroy(struct vk_physical_device *vk_device);

uint64_t hk_codegen_env_hash(void);

/* optimalTilingLayoutUUID: the device's generation contract only. */
void hk_layout_identity(const struct agx_device *dev,
                        uint8_t uuid[VK_UUID_SIZE]);

/* pipelineCacheUUID (and shaderBinaryUUID) and the disk cache's driver flags:
 * the compiler ABI, the generation contract, the compiler flags, the codegen
 * environment and the kernel's feature bits. */
void hk_cache_identity(const uint8_t compiler_id[32],
                       const struct agx_device *dev, uint64_t compiler_flags,
                       uint64_t env_hash, uint8_t uuid[VK_UUID_SIZE],
                       uint64_t *disk_cache_id);

static inline uint32_t
hk_physical_device_min_lod_mask(const struct hk_physical_device *pdev)
{
   return __atomic_load_n(&pdev->min_lod_emulation_mask, __ATOMIC_ACQUIRE);
}

void hk_border_emulation_recall(struct hk_physical_device *pdev);
void hk_border_emulation_remember(struct hk_physical_device *pdev);
void hk_min_lod_emulation_recall(struct hk_physical_device *pdev);
struct hk_instance;
bool hk_image_view_min_lod_supported(const struct hk_instance *instance,
                                     enum agx_chip chip);
void hk_min_lod_emulation_remember(struct hk_physical_device *pdev);
void hk_sparse_bda_residency_recall(struct hk_physical_device *pdev);
void hk_sparse_bda_residency_remember(struct hk_physical_device *pdev);
void hk_lod_bias_emulation_recall(struct hk_physical_device *pdev);
void hk_lod_bias_emulation_remember(struct hk_physical_device *pdev);
void hk_long_texel_buffer_recall(struct hk_physical_device *pdev);
void hk_long_texel_buffer_remember(struct hk_physical_device *pdev);

void hk_get_device_properties(const struct agx_device *dev,
                              const struct hk_instance *instance,
                              const struct vk_features *features,
                              struct vk_properties *properties);

void hk_init_memory_types(struct hk_physical_device *pdev,
                          uint32_t sysmem_heap_idx);

void hk_init_sysmem_heap(struct hk_physical_device *pdev,
                         struct hk_memory_heap *heap, bool swapless,
                         uint64_t sysmem_override);

/* Resolve the shared capacity before applying any reporting policy. A zero
 * kernel limit means unlimited. Explicit driconf shares cannot exceed either
 * kernel limit or physical RAM.
 */
static inline uint64_t
hk_resolve_uma_sysmem_heap(uint64_t total_ram_B, float driconf_pct,
                           bool has_memory_limits, uint64_t memory_limit_B,
                           uint64_t client_memory_limit_B)
{
   if (total_ram_B == 0)
      return 0;

   uint64_t kernel_limit_B = 0;
   if (has_memory_limits) {
      if (client_memory_limit_B > 0 && memory_limit_B > 0)
         kernel_limit_B = MIN2(client_memory_limit_B, memory_limit_B);
      else
         kernel_limit_B = client_memory_limit_B ? client_memory_limit_B
                                                : memory_limit_B;
   }

   const uint64_t total_aligned_B = ROUND_DOWN_TO(total_ram_B, 1ull << 20);
   uint64_t heap_B;

   if (driconf_pct > OS_GPU_HEAP_SIZE_HEURISTIC) {
      double scaled = (double)total_ram_B * (double)driconf_pct;
      uint64_t requested_B = scaled >= (double)total_aligned_B
                                ? total_aligned_B
                                : ROUND_DOWN_TO((uint64_t)scaled, 1ull << 20);
      heap_B = MIN2(requested_B, total_aligned_B);
      if (kernel_limit_B > 0)
         heap_B = MIN2(heap_B, ROUND_DOWN_TO(kernel_limit_B, 1ull << 20));
   } else if (kernel_limit_B > 0) {
      heap_B = ROUND_DOWN_TO(MIN2(kernel_limit_B, total_ram_B), 1ull << 20);
   } else {
      heap_B = total_aligned_B;
   }

   return heap_B;
}

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) ||                                    \
   defined(VK_USE_PLATFORM_XCB_KHR) || defined(VK_USE_PLATFORM_XLIB_KHR) ||    \
   defined(VK_USE_PLATFORM_DISPLAY_KHR)
#define HK_USE_WSI_PLATFORM
#endif
