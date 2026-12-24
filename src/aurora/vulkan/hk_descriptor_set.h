/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "hk_device.h"
#include "hk_native_descriptor_pack.h"
#include "vk_descriptor_update_template.h"
#include "vk_object.h"

#include "util/list.h"
#include "util/u_atomic.h"
#include "util/vma.h"

struct hk_descriptor_set_layout;

/* Software tail following a generation-sized native texture descriptor. */
struct hk_sampled_image_descriptor_sw {
   union {
      struct agx_sampler_packed sampler;
      /* G17P uses heap samplers, leaving the embedded AGX2 word available. */
      struct {
         uint16_t unbiased_sampler_index;
         uint16_t unbiased_clamp_0_sampler_index;
         float lod_bias;
      } g17p;
   };
   /* Raw native heap index on G17P; AGX2-biased index on other chips. */
   uint16_t sampler_index;

   /* Negative if there is no border colour, else the clamp=0 sampler index used
    * for custom border colour emulation. Bit 14 marks an integer-typed
    * border (VkBorderColor INT variants); bit 13 marks a deferred G17P
    * FLOAT_OPAQUE_BLACK standalone sampler whose clamp=1 (OPAQUE_WHITE) heap
    * index is stored in lod_bias_fp16 (and unbiased in min_lod_fp16); indices
    * stay below bit 12.
    */
   int16_t clamp_0_sampler_index_or_negative;
#define HK_BORDER_IS_INT_BIT      (1 << 14)
#define HK_BORDER_CLAMP_1_ALT_BIT (1 << 13)
#define HK_BORDER_INDEX_MASK      ((1 << 13) - 1)

   /* We want LOD bias and min LOD together as fp16 in this order and 32-bit
    * aligned. This lets us keep everything vectorized on the shader side, since
    * this matches the AGX2 lod_bias + min_lod descriptor.
    */
   uint16_t lod_bias_fp16;
   uint16_t min_lod_fp16;

   /* This is only used for txf, it can be separate from the other stuff */
   uint16_t min_lod_uint16;
   /* Low two bits: 0 = none, 1 = SINT, 2 = UINT, 3 = normalized USCALED.
    * For kind 3, bit 2 selects 16 rather than 8 bits, and bits 3..6 mark
    * swizzled output channels to rescale (constant zero/one stay unchanged).
    * Bit 7 selects packed 10:10:10:2; bits 8..11 mark its swizzled 2-bit
    * channels. Bits 12..13 carry the emulated sampler reduction mode for
    * Gen4/Gen4_HAL200 (0 = weighted average, 1 = min, 2 = max). */
   uint16_t scaled_conversion;
#define HK_SAMPLER_REDUCTION_MODE_SHIFT 12
#define HK_SAMPLER_REDUCTION_MODE_MASK  (3u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
#define HK_SAMPLER_REDUCTION_MODE_MIN   (1u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
#define HK_SAMPLER_REDUCTION_MODE_MAX   (2u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
   /* TODO: This should probably be a heap! */
   uint32_t border[4];
   /* Native G17P global texture index; the descriptor's size is unchanged. */
   uint32_t sampled_heap_index;
};
static_assert(offsetof(struct hk_sampled_image_descriptor_sw, sampled_heap_index) == 36,
              "native texture heap index keeps the reserved software tail ABI");
static_assert(sizeof(struct hk_sampled_image_descriptor_sw) ==
                 HK_SAMPLED_IMAGE_SW_SIZE,
              "hk_sampled_image_descriptor_sw has no holes");

struct hk_sampled_image_descriptor {
   struct hk_native_texture_descriptor tex;
   struct hk_sampled_image_descriptor_sw sw;
};
static_assert(sizeof(struct hk_sampled_image_descriptor) == 72,
              "maximum sampled descriptor has no holes");

struct hk_storage_image_descriptor {
   struct hk_native_texture_descriptor tex;
   struct hk_native_pbe_descriptor pbe;
   uint32_t texture_heap_index;
   uint32_t pad;
   uint64_t atomic_sw;
};
static_assert(sizeof(struct hk_storage_image_descriptor) == 80,
              "maximum storage descriptor has no holes");
/* The G17P state-0 read/write pair takes the PBE as record 1 after the
 * texture: hk_g17p_storage_image_pointers() and
 * agx_nir_lower_g17p_storage_image() derive one offset from the other. */
static_assert(offsetof(struct hk_storage_image_descriptor, pbe) -
                    offsetof(struct hk_storage_image_descriptor, tex) ==
                 32,
              "G17P storage descriptor records are 32 bytes apart");

/* This has to match nir_address_format_64bit_bounded_global */
struct hk_buffer_address {
   uint64_t base_addr;
   uint32_t size;
   /*
    * G17P sparse-buffer descriptors store the page number of the residency
    * map here. Descriptor lowering consumes it and restores the address
    * format's required zero byte offset before explicit-I/O lowering.
    */
   uint32_t sparse_map_page;
};

struct hk_storage_buffer_address {
   struct hk_buffer_address base;
   uint64_t size64;
   uint64_t _pad;
};
static_assert(sizeof(struct hk_storage_buffer_address) == 32,
              "32-byte storage buffer descriptor");
static_assert(offsetof(struct hk_storage_buffer_address, base) == 0,
              "32-bit paths load hk_buffer_address at offset 0");
static_assert(offsetof(struct hk_storage_buffer_address, size64) == 16,
              "64-bit indexing loads size64 at offset 16");

struct hk_descriptor_pool {
   struct vk_object_base base;

   struct list_head sets;
   /* Recycled zero-dynamic-descriptor set objects, returned on free/reset. */
   struct list_head free_sets;

   struct agx_bo *bo;
   uint8_t *mapped_ptr;
   struct util_vma_heap heap;

   /* Pools without VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT allocate
    * monotonically from linear_offset and reset to 0 on vkResetDescriptorPool. */
   bool linear;
   uint64_t linear_offset;

   /* True on pools created by hk_CreateDescriptorPool() whose free_sets list is
    * initialized and drained on destruction. */
   bool recycle_sets;

   /* The pool BO is CPU-cached: every CPU write is cleaned to the point of
    * coherency as it is made, and queue submission fences those cleans. */
   bool cpu_cached;

   /* True if created with VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT. */
   bool update_after_bind;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct hk_storage_backing {
   uint64_t address;
   uint64_t offset;
   uint32_t size;
   uint32_t handle;
};

/* Packed atomic state for vertex-visible ALIAS_BIT image generation tracking:
 * 0 = no ALIAS_BIT image recorded; UINT64_MAX = mixed/unsafe; otherwise
 * (alias_gen + 1) for alias_gen in [0, UINT64_MAX - 2]. */
#define HK_VS_IMG_ALIAS_NONE   0ULL
#define HK_VS_IMG_ALIAS_UNSAFE UINT64_MAX

struct hk_descriptor_set {
   struct vk_object_base base;

   /* Link in hk_descriptor_pool::sets */
   struct list_head link;

   struct hk_descriptor_set_layout *layout;
   void *mapped_ptr;
   uint64_t addr;
   uint32_t size;
   /* Monotonic atomic update counter incremented on every descriptor write or
    * copy into this set, so command-buffer root retention detects in-place
    * descriptor updates. */
   uint32_t update_seq;
   /* mapped_ptr is in a CPU-cached pool BO (hk_descriptor_pool::cpu_cached). */
   bool cpu_cached;

   /* Exact-image bloom filters for vertex-visible and graphics-visible image
    * descriptors written into this set (monotonic OR of
    * hk_sync_image_bloom(plane->addr)).
    * vs_img_alias_state atomically packs (used, image_va_alias_gen) using
    * HK_VS_IMG_ALIAS_NONE / (gen + 1) / HK_VS_IMG_ALIAS_UNSAFE.
    * The *_unsafe flag is set if any such descriptor is a texel buffer or an
    * image that may alias, is linear/external/sparse, or uses swapchain
    * memory; graphics-visible ALIAS_BIT images always set gfx_img_unsafe. */
   uint64_t vs_img_bloom;
   uint64_t gfx_img_bloom;
   uint64_t vs_img_alias_state;
   bool vs_img_unsafe;
   bool gfx_img_unsafe;
   /* True if the pool or layout permits update-after-bind / update-while-pending. */
   bool update_after_bind;
   /* Atomic monotonic flag: true if any fd/dma-buf imported resource has been
    * written or copied into this set. */
   bool has_alias_fd;
   /* Atomic monotonic flag: true if any sampler requiring software MIN/MAX
    * emulation (sampler->minmax_flags != 0) has been written, initialized, or
    * copied into this set. */
   bool has_minmax_sampler;

   /* Optional CPU provenance, for ordinary single-element storage bindings. */
   struct hk_storage_backing *storage_backings;

   uint64_t *dynamic_buffer_sizes;

   struct hk_buffer_address dynamic_buffers[];
};

bool hk_descriptor_set_storage_backing(const struct hk_descriptor_set *set,
                                       uint32_t binding, struct hk_storage_backing *backing);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline uint64_t
hk_descriptor_set_addr(const struct hk_descriptor_set *set)
{
   return set->addr;
}

struct hk_push_descriptor_set {
   blake3_hash layout_hash;
   VkDescriptorSetLayoutCreateFlags layout_flags;
   /* Bytes of data the last update's layout uses */
   uint32_t size;
   /* High-water mark of bytes written into data[] since allocation/reset,
    * so pool recycling only zeroes the touched prefix instead of all 16 KiB. */
   uint32_t dirty_size;
   /* Snapshot of the last pool upload for this push set in this command
    * buffer; populated only when backed by CPU-cached (AGX_BO_WRITEBACK)
    * command memory so a subsequent flush can compare bytes without reading
    * write-combined mappings. */
   uint64_t last_gpu_addr;
   const void *last_cpu_ptr;
   uint32_t last_size;
   /* True whenever push_set->data or layout size changed since last upload. */
   bool data_dirty;
   uint64_t vs_img_bloom;
   uint64_t gfx_img_bloom;
   uint64_t vs_img_alias_state;
   bool vs_img_unsafe;
   bool gfx_img_unsafe;
   bool has_alias_fd;
   bool has_minmax_sampler;
   uint8_t data[HK_PUSH_DESCRIPTOR_SET_SIZE];
};

static inline void
hk_push_descriptor_set_reset_upload(struct hk_push_descriptor_set *push_set)
{
   push_set->last_gpu_addr = 0;
   push_set->last_cpu_ptr = NULL;
   push_set->last_size = 0;
   push_set->data_dirty = true;
}

bool hk_push_descriptor_set_update(struct hk_push_descriptor_set *push_set,
                                   struct hk_descriptor_set_layout *layout,
                                   uint32_t write_count,
                                   const VkWriteDescriptorSet *writes);

bool hk_push_descriptor_set_update_template(
   struct hk_push_descriptor_set *push_set,
   struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data);

void hk_get_descriptor(struct hk_device *dev,
                       const VkDescriptorGetInfoEXT *pDescriptorInfo,
                       size_t dataSize, void *pDescriptor,
                       bool track_desc_buffer_minmax);
