/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_device.h"
#include "hk_private.h"

#include "aurora/lib/agx_bo.h"
#include "vk_device_memory.h"

#include "util/list.h"
#include "util/simple_mtx.h"

struct hk_device;
struct hk_image_plane;

/* What a shader can write in a memory object through a binding it is given:
 * the BO byte ranges of the buffers and storage images bound there. A range
 * is never taken out again, and ranges that touch are kept as one. Guarded
 * by this memory object's lock (hk_device_memory_note_binding()). */
#define HK_MEMORY_SHADER_RANGES 16

struct hk_memory_shader_reach {
   simple_mtx_t lock;
   /* More ranges than are kept: the whole memory. */
   bool all;
   /* A binding maps the memory at a GPU address that is not the memory's
    * own. */
   bool other_address;
   uint8_t count;
   struct {
      uint64_t lo, hi;
   } ranges[HK_MEMORY_SHADER_RANGES];
};

enum hk_cover_write_cause {
   HK_COVER_WRITE_USAGE = 1,
   HK_COVER_WRITE_BIND,
   HK_COVER_WRITE_SPARSE,
   HK_COVER_WRITE_COPY,
   HK_COVER_WRITE_FILL,
   HK_COVER_WRITE_UPDATE,
   HK_COVER_WRITE_MARKER,
   HK_COVER_WRITE_QUERY,
   HK_COVER_WRITE_STORAGE,
   HK_COVER_WRITE_XFB,
   HK_COVER_WRITE_BDA,
   HK_COVER_WRITE_OOM,
   HK_COVER_WRITE_IMAGE,
};

/* Immutable upload snapshots and write-only markers owned by the allocation.
 * A submit holds a temporary reference because the application can free
 * the memory as soon as the kernel signals completion. */
#define HK_COVER_COPY_MAX (256 * 1024)
#define HK_COVER_DEVICE_BUDGET (2 * 1024 * 1024)
#define HK_COVER_SHADOW_BUDGET (256 * 1024)
struct hk_cover_shadow {
   struct hk_cover_shadow *next, *submit_next;
   struct hk_device *dev;
   const struct hk_queue *writer; /* Under shader_reach.lock. */
   uint64_t offset;
   uint32_t size, refs;
   bool claimed, ready, transient;
   bool marker; /* Ordered transfer with no known bytes. */
   bool rewritten; /* Only the writing queue may consume a replacement. */
   bool invalid; /* Sticky under shader_reach.lock, even before publication. */
   uint32_t cmd_index, copy_index; /* Only read on the preparing queue. */
   uint8_t data[];
};

static inline void
hk_cover_shadow_unref(struct hk_cover_shadow *shadow)
{
   if (p_atomic_dec_zero(&shadow->refs)) {
      p_atomic_add(&shadow->dev->cover_shadow_bytes,
                   -(int)(sizeof(*shadow) + (shadow->marker ? 0 : shadow->size)));
      free(shadow);
   }
}

struct hk_device_memory {
   struct vk_device_memory vk;

   struct agx_bo *bo;

   void *map;

   /* map is this object's own mapping of map_size bytes rather than the
    * BO's shared one: the BO may be aliased by other memory objects. */
   size_t map_size;
   bool map_owned;

   /* The mapping host image copies go through (hk_device_memory_copy_map()),
    * NULL until the first copy. It covers the whole BO and lives until
    * vkFreeMemory. */
   void *copy_map;

   /* Residency preference the kernel accepted (memory priority 1.0). */
   bool keep_resident;

   /* An untracked import the GPU may write that another import can map at a
    * second address too (fd/dma-buf, or a writable host import under the
    * static M5 rule): counted in hk_device::va_alias_resources while it lives. */
   bool alias_import;

   /* A host import tracked in hk_device::host_alias.imports; counts in
    * hk_device::va_alias_resources (and hk_device::alias_live with
    * host_alias.dynamic) only while it may alias. */
   bool host_alias_tracked;
   /* An fd or dma-buf import. Under host_alias.scoped_fd, non-BDA imports
    * stay scoped (alias_fd_scoped, counted in host_alias.scoped_fd_live) and
    * promote atomically to alias_fd_global (holding one ref in alias_live) if
    * bound to BDA/descriptor-buffer/sparse/AS or written into a UAB set. */
   bool alias_fd;
   bool alias_fd_scoped;
   uint32_t alias_fd_global;

   /* Protected by dev->sparse_alias.lock: true once this memory's non-sparse
    * binding has been counted in its BO's direct_bind_count. */
   bool sparse_direct_bind_counted;

   /* Dedicated buffer handle from VkMemoryDedicatedAllocateInfo, if any.
    * Per VUID-vkBindBufferMemory-memory-01508, no other buffer or image may
    * be bound to this memory object. */
   VkBuffer dedicated_buffer;

   struct rb_node cover_node;
   uint64_t cover_size;
   /* Sticky across all buffer lifetimes on this allocation. */
   uint8_t cover_gpu_written; /* enum hk_cover_write_cause, or 0 */
   bool cover_notes;
   /* Sorted, disjoint byte intervals under shader_reach.lock. */
   struct util_dynarray cover_writes;
   struct hk_cover_shadow *cover_shadows; /* Same lock, append only. */
   bool cover_transient; /* Atomic. Host-visible copy destinations in this BO. */
   bool cover_private; /* Only a shadow can supply bytes, never a CPU map. */
   const char *cover_reject; /* Immutable after insertion in cover_inputs. */
   bool cover_bda;
   bool cover_image_ranges; /* Atomic. Direct image planes recorded by range. */
   bool cover_mapped; /* Atomic. The application mapping itself can move. */

   /* Atomic flags tracking whether an image or buffer has ever been bound to
    * this memory object. has_buffer_binding covers all direct buffer bindings
    * (including TRANSFER_DST-only clear buffers) for sparse VA-alias tracking;
    * has_non_clear_buffer_binding excludes pure VK_BUFFER_USAGE_TRANSFER_DST_BIT
    * buffers, which cannot be read by shaders or transfer sources. */
   bool has_image_binding;
   bool has_buffer_binding;
   bool has_non_clear_buffer_binding;

   /* Atomic flags tracking whether any GPU-readable buffer (usage outside
    * VK_BUFFER_USAGE_TRANSFER_DST_BIT) or any TRANSFER_DST-only query-copy
    * destination buffer has been bound to this memory object. Only updated
    * when hk_device::host_qcopy_enabled is true. */
   bool has_gpu_readable_binding;
   bool has_qcopy_dst_binding;

   /* Live non-disjoint optimal images and non-sparse buffers bound to this
    * memory object, linked via hk_image::va_bind_link and
    * hk_buffer::va_bind_link and guarded by hk_device::image_va_binds_lock.
    * has_image_va_binds / has_buffer_va_binds are set atomically on first
    * tracked bind so untracked memory objects skip the lock in hk_FreeMemory(). */
   struct list_head image_va_binds;
   struct list_head buffer_va_binds;
   bool has_image_va_binds;
   bool has_buffer_va_binds;
   bool image_va_binds_all_aliased;

   struct hk_memory_shader_reach shader_reach;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

/* Promotes an individual fd/dma-buf memory allocation from scoped tracking to
 * device-wide alias_live (idempotent, thread-safe). */
static inline void
hk_device_memory_promote_alias_fd(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem || !mem->alias_fd || !dev->host_alias.dynamic)
      return;
   if (__atomic_load_n(&mem->alias_fd_global, __ATOMIC_ACQUIRE))
      return;
   bool first = false;
   simple_mtx_lock(&dev->host_alias.lock);
   if (!__atomic_load_n(&mem->alias_fd_global, __ATOMIC_RELAXED)) {
      first = hk_device_alias_add(dev, 1);
      __atomic_store_n(&mem->alias_fd_global, 1, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->host_alias.lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
}

/* The device address of the start of the memory object */
static inline uint64_t
hk_device_memory_addr(const struct hk_device_memory *mem)
{
   return mem->bo->va->addr;
}

/* Only the WC and CPU-writeback memory types are coherent. GPU_CACHED
 * denotes the private, non-host-visible PTE mode (hk_MapMemory2KHR). */
static inline const char *
hk_cover_memory_reject(const struct hk_device_memory *mem,
                       VkMemoryPropertyFlags flags)
{
   const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   const bool private_bo = flags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT &&
                           (mem->bo->flags & AGX_BO_GPU_CACHED);
   if (!private_bo && (flags & coherent) != coherent)
      return "not_host_coherent";
   if (mem->vk.alloc_flags & ~(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                               VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT))
      return "alloc_flags";
   if (mem->vk.import_handle_type || mem->vk.export_handle_types ||
       mem->vk.host_ptr || mem->alias_fd || mem->alias_import ||
       mem->host_alias_tracked)
      return "external";
   if (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR |
                         AGX_BO_READONLY))
      return "bo_flags";
   if (!private_bo && (mem->bo->flags & AGX_BO_GPU_CACHED))
      return "bo_flags";
   return NULL;
}

struct hk_cover_copy_note {
   uint64_t size, src_copy_size;
   uintptr_t owner; /* Diagnostic identity only, never dereferenced. */
   const char *reason, *src_reason;
};
struct hk_cover_copy_note hk_cover_copy_detail(struct hk_device_memory *mem,
                                                uint64_t offset, uint64_t size);
void hk_cover_note_range_ex(struct hk_device_memory *mem, uint64_t offset,
                            uint64_t size, enum hk_cover_write_cause cause,
                            struct hk_cover_copy_note copy);
void hk_cover_note_range(struct hk_device_memory *mem, uint64_t offset,
                         uint64_t size, enum hk_cover_write_cause cause);
const char *hk_cover_range_miss(struct hk_device_memory *mem, uint64_t offset,
                                uint64_t size);
void hk_cover_address_write(struct hk_device *dev, uint64_t addr, uint64_t size);

static inline void
hk_cover_note_write(struct hk_device_memory *mem, enum hk_cover_write_cause cause)
{
   if (mem && !p_atomic_read(&mem->cover_gpu_written))
      p_atomic_cmpxchg(&mem->cover_gpu_written, 0, cause);
}

static inline int
hk_cover_input_compare(const struct rb_node *node, const void *key)
{
   const struct hk_device_memory *mem =
      rb_node_data(struct hk_device_memory, node, cover_node);
   const uint64_t addr = *(const uint64_t *)key;
   const uint64_t base = hk_device_memory_addr(mem);
   return addr < base ? -1 : (addr - base >= mem->cover_size);
}

static inline int
hk_cover_input_order(const struct rb_node *a, const struct rb_node *b)
{
   const uint64_t addr = hk_device_memory_addr(
      rb_node_data(struct hk_device_memory, b, cover_node));
   return hk_cover_input_compare(a, &addr);
}

void *hk_device_memory_copy_map(struct hk_device_memory *mem);

void hk_device_memory_note_binding(struct hk_device_memory *mem, uint64_t lo,
                                   uint64_t hi, bool other_address);
bool hk_device_memory_writes_are_recorded(struct hk_device_memory *mem,
                                          uint64_t lo, uint64_t hi,
                                          bool shaders);
bool hk_zclear_device_enabled(const struct hk_device *dev);

/* The free system memory vkAllocateMemory keeps, max(1 GiB, 2% of RAM). */
uint64_t hk_memory_reserve(void);

extern const VkExternalMemoryProperties hk_opaque_fd_mem_props;
extern const VkExternalMemoryProperties hk_dma_buf_mem_props;
extern const VkExternalMemoryProperties hk_host_ptr_mem_props;
