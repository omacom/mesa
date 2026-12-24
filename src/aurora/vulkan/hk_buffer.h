/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_private.h"

#include "agx_abi.h"
#include "vk_buffer.h"

struct hk_device_memory;
struct hk_physical_device;

struct hk_buffer {
   struct vk_buffer vk;

   uint32_t storage_backing_handle;
   uint64_t storage_backing_offset;

   /* Backing device memory for private, non-sparse, non-capture-replay,
    * writable, host-visible, host-coherent buffers (NULL otherwise). Used by
    * host-CPU async query copy to obtain an independent CPU mapping via
    * hk_device_memory_copy_map() without touching vkMapMemory state. */
   struct hk_device_memory *qcopy_dst_mem;

   /* True if this TRANSFER_DST-only private buffer was bound to memory with
    * no GPU-readable buffer or image bindings at bind time. */
   bool qcopy_dst_mem_safe;

   /* True for synthetic raw-address wrapper buffers created by
    * hk_address_range_buffer() (VK_KHR_device_address_commands). */
   bool raw_addr_wrapper;

   /* True when this odd-U16-sized ((vk.size & 3) == 2) index buffer is backed
    * by a private, non-sparse, non-external, non-host-visible, non-BDA
    * dedicated VkDeviceMemory allocation at offset 0 whose two padding bytes
    * at [vk.size, vk.size + 2) are mapped and zeroed for the buffer's lifetime. */
   bool odd_u16_tail_zero;

   /* True when bound to an fd/dma-buf imported VkDeviceMemory (alias_fd_mem). */
   bool alias_fd;

   /* True when bound to a non-sparse backing BO mapped with
    * DRM_AURORA_VM_PROT_CACHED (GPU L2 + SLC write-back) on drm/aurora. */
   bool gpu_cached;

   struct hk_device_memory *alias_fd_mem;

   /** Reserved VA for sparse buffers, NULL otherwise. */
   struct agx_va *va;

   /** Capture/replay address the application asked for, 0 for none. */
   uint64_t opaque_capture_address;

   /** Bytes of that VA counted in hk_device::sparse_scratch_B. */
   uint64_t sparse_scratch_B;

   /** One residency bit per sparse-buffer page on Gen9/Gen10 AGX3. */
   struct agx_bo *sparse_map;
   /** Capture/replay VA bound to sparse_map, NULL when not capture/replay. */
   struct agx_va *sparse_map_va;
   uint32_t sparse_map_entries;
   /** Link in hk_device::sparse_buffers while sparse_map is set. */
   struct list_head sparse_link;
   /** True when tracked per-page in dev->sparse_alias instead of raising
    * HK_ALIAS_CAUSE_SPARSE unconditionally at creation. */
   bool sparse_alias_tracked;
   struct hk_sparse_va_table sparse_va_table;

   /* Live non-sparse buffer VA interval tracking on va_bind_mem->buffer_va_binds
    * for exact ALIAS_BIT image att_bloom (hk_sync.c). List linkage and
    * va_bind_mem are protected by hk_device::image_va_binds_lock. */
   struct list_head va_bind_link;
   uint64_t va_bind_lo;
   uint64_t va_bind_hi;
   struct hk_device_memory *va_bind_mem;
   bool va_bind_tracked;
   struct hk_fa_cover_reject *cover_reject;
};

/* Tracked direct bindings keep their memory link until destruction/free.
 * An untracked or alternate VA poisons the entire allocation at bind time. */
static inline void
hk_cover_buffer_write_range(const struct hk_buffer *buffer, uint64_t offset,
                            uint64_t size, enum hk_cover_write_cause cause)
{
   if (!buffer || !buffer->va_bind_mem)
      return;
   struct hk_device_memory *mem = buffer->va_bind_mem;
   if (offset >= buffer->vk.size || offset > UINT64_MAX - buffer->va_bind_lo) {
      hk_cover_note_write(mem, cause);
      return;
   }
   if (size == VK_WHOLE_SIZE)
      size = buffer->vk.size - offset;
   hk_cover_note_range(mem, buffer->va_bind_lo + offset, size, cause);
}

static inline void
hk_cover_buffer_write(const struct hk_buffer *buffer, enum hk_cover_write_cause cause)
{
   hk_cover_buffer_write_range(buffer, 0, VK_WHOLE_SIZE, cause);
}

static inline bool
hk_buffer_qcopy_dst_mem_is_safe(const struct hk_buffer *buf)
{
   return buf && buf->qcopy_dst_mem_safe && buf->qcopy_dst_mem != NULL &&
          !p_atomic_read(&buf->qcopy_dst_mem->has_gpu_readable_binding) &&
          !p_atomic_read(&buf->qcopy_dst_mem->has_image_binding);
}

static inline bool
hk_buffer_may_alias_qcopy_dst(const struct hk_buffer *buf)
{
   return buf &&
          (buf->raw_addr_wrapper ||
           (buf->qcopy_dst_mem != NULL &&
            p_atomic_read(&buf->qcopy_dst_mem->has_qcopy_dst_binding)));
}

/* Sparse/capture-replay buffers (buf->va != NULL) may be bound via
 * vkQueueBindSparse after command-buffer recording, and raw-address wrappers
 * (VK_KHR_device_address_commands) can reference any device memory backing an
 * image. Widen transfer xfer_img_bloom to UINT64_MAX so in-CB CDM->VDM image
 * barriers are never dropped at record time. */
static inline uint64_t
hk_buffer_xfer_img_bloom(const struct hk_buffer *buf)
{
   return (buf && (buf->va != NULL || buf->raw_addr_wrapper)) ? UINT64_MAX : 0;
}

static inline uint64_t
hk_buffer_sparse_map_addr(const struct hk_buffer *buffer)
{
   if (buffer->sparse_map_va)
      return buffer->sparse_map_va->addr;
   return buffer->sparse_map ? buffer->sparse_map->va->addr : 0;
}

/* VK_EXT_descriptor_buffer capture/replay data of a buffer */
struct hk_buffer_capture {
   uint64_t va;
   uint64_t sparse_map_va;
};

struct hk_sparse_buffer_map_header {
   uint64_t resource_base;
   uint32_t page_count;
   uint32_t reserved;
};

static_assert(sizeof(struct hk_sparse_buffer_map_header) == 16,
              "sparse buffer map header must be 16 bytes");
static_assert(offsetof(struct hk_sparse_buffer_map_header, resource_base) ==
                 AGX_SPARSE_BUFFER_MAP_RESOURCE_BASE_OFFSET,
              "sparse buffer map ABI");
static_assert(offsetof(struct hk_sparse_buffer_map_header, page_count) ==
                 AGX_SPARSE_BUFFER_MAP_PAGE_COUNT_OFFSET,
              "sparse buffer map ABI");
static_assert(sizeof(struct hk_sparse_buffer_map_header) ==
                 AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET,
              "sparse buffer map ABI");

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)

uint64_t hk_buffer_address_sparse_ro(const struct hk_buffer *buffer,
                                     uint64_t offset);

/* Called for every vertex, index and descriptor buffer binding. Only sparse
 * resident buffers (buffer->va != NULL) read through the read-only shadow
 * mapping; keep the common case inline. */
static inline uint64_t
hk_buffer_address(const struct hk_buffer *buffer, uint64_t offset,
                  bool read_only)
{
   if (read_only && buffer->va)
      return hk_buffer_address_sparse_ro(buffer, offset);

   return vk_buffer_address(&buffer->vk, offset);
}

static inline uint64_t
hk_buffer_address_rw(const struct hk_buffer *buffer, uint64_t offset)
{
   return hk_buffer_address(buffer, offset, false);
}

static inline uint64_t
hk_buffer_address_ro(const struct hk_buffer *buffer, uint64_t offset)
{
   return hk_buffer_address(buffer, offset, true);
}

static inline struct hk_addr_range
hk_buffer_addr_range(const struct hk_buffer *buffer, uint64_t offset,
                     uint64_t range, bool read_only)
{
   /* If range == 0, return a pointer to the zero page. That allows
    * eliding robustness2 bounds checks for index = 0, even without soft fault.
    */
   if (buffer == NULL || range == 0) {
      return (struct hk_addr_range){.addr = AGX_ZERO_PAGE_ADDRESS, .range = 0};
   }

   return (struct hk_addr_range){
      .addr = hk_buffer_address(buffer, offset, read_only),
      .range = vk_buffer_range(&buffer->vk, offset, range),
   };
}

VkResult hk_reserve_sparse_scratch(struct hk_device *dev, uint64_t size_B);
void hk_release_sparse_scratch(struct hk_device *dev, uint64_t size_B);

/* Where soft faults allow it (agx_sparse_unmapped_alias()), the writable
 * alias of an unbound sparse buffer page is left unmapped: soft faults read it
 * as zero and drop stores. The shared scratch page would instead return
 * whatever any other unbound page received. The read-only alias still maps
 * the zero page. */
static inline bool
hk_sparse_buffer_unmapped(const struct agx_device *dev)
{
   return agx_sparse_unmapped_alias(dev);
}

/* Chips that lazily specialize sparse-buffer shader guards until the first
 * VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT buffer is created on the device.
 * M5 (AGX3C) defers physical BDA loads, SSBO store/atomic guards, and
 * texel-buffer residency checks; G17P and AGX3D (G18G) defer SSBO store/atomic
 * guards (when soft faults leave unbound pages unmapped) and texel-buffer
 * residency checks; Classic AGX3B chips (G15G/S/C, G16G) defer texel-buffer
 * residency checks (leaving unmapped-VA SSBO guards and physical_sparse_map
 * off, matching the Classic kernel contract). */
static inline bool
hk_chip_lazy_sparse_bda(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip);
}

/* hk_chip_lazy_sparse_bda() for a device: a chip that takes the sparse-map
 * scheme through soft faults (agx_sparse_map_scheme(), e.g. G15S on
 * drm/aurora) defers the same guards. */
static inline bool
hk_device_lazy_sparse_bda(const struct agx_device *dev)
{
   return hk_chip_lazy_sparse_bda(dev->chip) || agx_sparse_map_scheme(dev);
}

/* Binding-only sparse buffers on soft-fault chips (G17P / M5) leave unbound
 * primary pages unmapped (hardware zero-read / dropped-write) and have no
 * residency bitmap or capture/replay alias, so reads and writes can both use
 * the single primary VA without introducing an internal RW/RO VA alias. */
static inline bool
hk_buffer_single_va_sparse(const struct hk_device *dev,
                           const struct hk_buffer *buffer)
{
   return hk_sparse_buffer_unmapped(&dev->dev) && buffer->va != NULL &&
          (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) &&
          !(buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) &&
          !(buffer->vk.create_flags &
            (VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT |
             VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT));
}

/* G13 and G14 build a texel buffer as a plain linear texture, which has no
 * residency to report, so a sparse texel fetch reads the device-wide map of
 * non-resident pages (hk_device::physical_sparse_map) instead. */
static inline bool
hk_sparse_texel_residency_from_map(const struct agx_device *dev)
{
   return agx_chip_command_stream_generation(dev->chip) ==
          AGX_CS_GENERATION_AGX2;
}

/* Whether the buffer's unbound pages are published to the device-wide map. */
static inline bool
hk_buffer_in_physical_sparse_map(const struct hk_device *dev,
                                 const struct hk_buffer *buffer)
{
   return dev->physical_sparse_map && buffer->va &&
          (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT);
}

VkResult hk_bind_scratch(struct hk_device *dev, struct agx_va *va,
                         unsigned offs_B, size_t size_B);
VkResult hk_bind_unbound_sparse_buffer(struct hk_device *dev,
                                       struct agx_va *va, size_t size_B);

/* The AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET word of a texel view of buffer
 * with blocksize_B-byte texels, and of a view at address. */
uint32_t hk_buffer_sparse_texel_word(const struct hk_buffer *buffer,
                                     unsigned blocksize_B);
uint32_t hk_sparse_texel_word_at(struct hk_device *dev, uint64_t address,
                                 unsigned blocksize_B);
/* The residency map page of the sparse buffer holding address, as
 * hk_buffer_address::sparse_map_page carries it, 0 for none. */
uint32_t hk_sparse_map_page_at(struct hk_device *dev, uint64_t address);
bool hk_sparse_address_is_sparse(struct hk_device *dev, uint64_t address);
/* Whether [address, address + size) reaches a sparse residency buffer, whose
 * unbound pages may be unmapped (hk_sparse_buffer_unmapped()). */
bool hk_sparse_residency_overlaps(struct hk_device *dev, uint64_t address,
                                  uint64_t size);

/* VK_KHR_device_address_commands names memory by address. The sparse buffer
 * holding address (sparse resident or not), or NULL. A buffer an application
 * can name an address of is in the list until vkDestroyBuffer(), and it
 * outlives every command recorded with that address. */
const struct hk_buffer *hk_sparse_buffer_at(struct hk_device *dev,
                                            uint64_t address);

/* The buffer, if any, that a command given an address range must treat as
 * the range's buffer: only a range the application does not promise to be
 * fully bound can lie in a sparse buffer. *offset_B receives the address's
 * offset in it. */
static inline const struct hk_buffer *
hk_address_command_buffer(struct hk_device *dev, uint64_t address,
                          VkAddressCommandFlagsKHR flags, uint64_t *offset_B)
{
   if (!address || (flags & VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR))
      return NULL;

   const struct hk_buffer *buffer = hk_sparse_buffer_at(dev, address);
   if (buffer)
      *offset_B = address - vk_buffer_address(&buffer->vk, 0);
   return buffer;
}

/* The address the buffer commands would use for this range: a read of a
 * sparse resident buffer goes through its read-only shadow, as
 * hk_buffer_address() does for a buffer. */
static inline uint64_t
hk_address_command_addr(struct hk_device *dev, uint64_t address,
                        VkAddressCommandFlagsKHR flags, bool read_only)
{
   uint64_t offset_B = 0;
   const struct hk_buffer *buffer =
      read_only ? hk_address_command_buffer(dev, address, flags, &offset_B)
                : NULL;
   return buffer ? hk_buffer_address(buffer, offset_B, true) : address;
}

static inline struct hk_addr_range
hk_address_command_range(struct hk_device *dev,
                         const VkDeviceAddressRangeKHR *range,
                         VkAddressCommandFlagsKHR flags, bool read_only)
{
   /* As hk_buffer_addr_range(): an empty range binds the zero page. */
   if (!range->address || range->size == 0)
      return (struct hk_addr_range){.addr = AGX_ZERO_PAGE_ADDRESS, .range = 0};

   return (struct hk_addr_range){
      .addr = hk_address_command_addr(dev, range->address, flags, read_only),
      .range = range->size,
   };
}

/* Publish a bound/unbound sparse buffer range to physical pointer reads. */
VkResult hk_update_physical_sparse_map(struct hk_device *dev, uint64_t address,
                                       uint64_t size, bool nonresident);
