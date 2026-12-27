/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <strings.h>

#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_queue.h"

#include "aurora/compiler/agx_debug.h"
#include "aurora/lib/agx_device.h"
#include "util/rwlock.h"
#include "util/rb_tree.h"

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "agx_bg_eot.h"
#include "agx_pack.h"
#include "agx_scratch.h"
#include "decode.h"
#include "vk_cmd_queue.h"
#include "vk_dispatch_table.h"
#include "vk_instance.h"

#include "hk_fs2cs.h"
#include "hk_private.h"

#include "hk_descriptor_table.h"
#include "hk_gpu_waits.h"
#include "hk_host_alias.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_sparse_alias.h"
#include "hk_native_sampler.h"
#include "hk_queue.h"
#include "hk_agx3c_rt.h"
#include "vk_device.h"
#include "vk_acceleration_structure.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct hk_physical_device;
struct hk_shader_binary_cache_entry;
struct vk_command_buffer;
struct vk_pipeline_cache;

#define HK_SHADER_BINARY_CACHE_MAX 256
#define HK_SHADER_BINARY_CACHE_BUCKETS 512
#define HK_CMD_SYNCOBJ_POOL 64

typedef void (*hk_internal_builder_t)(struct nir_builder *b, const void *key);

struct hk_internal_key {
   hk_internal_builder_t builder;
   size_t key_size;

   /* A compilation input that changes the emitted binary but is not part of
    * the caller's key bytes, so it has to be hashed alongside them: `stop`
    * decides whether the part ends the shader or falls through to a footer
    * the fast linker appends.
    *
    * internal_key_hash() hashes sizeof(struct hk_internal_key) + key_size
    * bytes, which is wider than builder + key_size + the key data once a
    * member sits between key_size and key[]. Every producer of this struct
    * therefore zeroes the whole allocation, not just the header, so that no
    * padding byte reaches the hash uninitialized.
    */
   bool stop;

   uint8_t key[];
};

struct hk_internal_shaders {
   simple_mtx_t lock;
   struct hash_table *ht;
};

struct hk_rc_sampler {
   struct agx_sampler_packed key;

   /* Reference count for this hardware sampler, protected by the heap mutex */
   uint16_t refcount;

   /* Index of this hardware sampler in the hardware sampler heap */
   uint16_t index;

   /* A VK_EXT_descriptor_buffer capture/replay sampler uses it: the index
    * goes back to the replay pool (hk_descriptor_table_remove_replay()). */
   bool replay;
};

struct hk_sampler_heap {
   simple_mtx_t lock;

   struct hk_descriptor_table table;

   /* Map of agx_sampler_packed to hk_rc_sampler */
   struct hash_table *ht;
};

/* Executable memory for shader binaries and launch setups, bump-allocated
 * from progressively grown chunks. A chunk lives while anything allocated
 * from it does. */
struct hk_code_heap {
   simple_mtx_t lock;
   struct agx_bo *chunk;
   uint32_t offset;
   uint32_t next_chunk_size;
   uint32_t max_chunk_size;
};

struct hk_gen1_sparse_table {
   struct agx_va *va;
   struct util_dynarray pages;
   uint32_t entry_bytes;
   enum agx_bo_flags bo_flags;
   uint32_t bind_flags;
   const char *label;
};

/* G17P AS IDs index this registry directly, with a free list in vacant slots.
 * base is the traversal base published in the AS table: the structure's own
 * address when that is 16 KiB-aligned, otherwise base page window_base of
 * window `window` (UINT32_MAX for none). */
struct hk_gen1_as_slot {
   struct vk_acceleration_structure *as;
   uint32_t next_free;
   uint32_t window;
   uint32_t window_base;
   uint64_t base;
};

/* 256 consecutive 16 KiB base pages; see hk_gen1_as_window_assign(). */
struct hk_gen1_as_window {
   struct agx_va *va;
   struct agx_bo *trampolines;
   uint32_t used[8];
   uint32_t live;
};
struct hk_frame_anatomy;
struct hk_compute_kick;

/* Initial size of a geometry heap slot (hk_cmd_draw.c). A pass that needs
 * more grows the slots of a single-backing-queue device; see
 * hk_device_grow_geometry_heap(). */
#define HK_GEOMETRY_HEAP_SIZE_B (128ull * 1024 * 1024)

/* Largest slot: poly_heap::size is a 32-bit byte count. */
#define HK_GEOMETRY_HEAP_MAX_SIZE_B (2048ull * 1024 * 1024)

struct hk_device {
   struct vk_device vk;
   struct agx_device dev;
   /* Same-queue binary semaphore waits ordered on the GPU. */
   struct hk_gpu_waits gpu_waits;
   /* Scratch-filled sparse VA (M5: bounded by sparseAddressSpaceSize). */
   uint64_t sparse_scratch_B;
   /* Live resources through which memory has or may have a second GPU virtual
    * address, on every chip: buffers and image planes with an address of
    * their own (hk_device_va_alias_get()), fd/dma-buf imports, and host
    * imports that may alias (hk_host_import_track()). Atomic. Read by the
    * compute paths that take disjoint addresses for disjoint memory; barrier
    * scope follows alias_live instead (hk_cdm_alias_scope()). */
   uint32_t va_alias_resources;
   /* Whether anything this device enabled can map memory at a second GPU
    * virtual address at any time, decided at creation
    * (hk_device_may_alias_memory()). Left false with host_alias.dynamic,
    * see hk_cdm_alias_scope(). */
   bool may_alias_memory;
   /* The kernel runs a render's fragment work after the previous render's
    * on a queue, partial renders included
    * (DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS): a render that only loads
    * whole tiles an earlier render stores waits for it in its fragment half
    * alone (hk_sync.h, tile hazards). */
   bool load_hazard_frag;
   /* With host_alias.dynamic: live resources through which memory has or
    * may have a second GPU address (hk_device_alias_get()), atomic: buffers
    * and image planes with an address of their own, fd and dma-buf imports,
    * and host imports that may alias. hk_cdm_alias_scope() asks for memory
    * scope while it is not 0. */
   uint32_t alias_live;

   /* Monotonic counter incremented atomically whenever a buffer is first bound
    * to an hk_device_memory that already has an image binding. Checked at
    * submit time so command buffers recorded before a post-record buffer bind
    * conservatively upgrade their aliased attachment renders to
    * HK_SYNC_GFX_MEM. */
   uint32_t buffer_alias_mem_gen;

   /* Protects per-memory live image and buffer VA interval lists
    * (hk_device_memory::image_va_binds and buffer_va_binds) across
    * hk_BindImageMemory2(), hk_DestroyImage(), hk_BindBufferMemory2(),
    * hk_DestroyBuffer(), sparse binds, and hk_FreeMemory(). */
   simple_mtx_t image_va_binds_lock;
   /* Direct allocations by VA, including descriptor targets.
    * Protected by image_va_binds_lock. */
   struct rb_tree cover_inputs;
   /* Sticky across queues and recordings, including cached shaders. */
   uint32_t cover_shadow_bytes; /* Atomic, including pending copies. */
   bool cover_physical_writes;
   bool cover_notes; /* Explicit frame anatomy notes only. */
   /* Monotonic atomic counter incremented whenever a tracked image transitions
    * has_va_alias 0 -> 1 (overlapping image/buffer bind, untracked/sparse bind
    * on a memory with tracked images) or a tracked ALIAS_BIT image is destroyed
    * or unlinked on memory free. Checked at submit time so CBs that relied on
    * exact ALIAS_BIT image blooms conservatively degrade to UINT64_MAX on late
    * aliasing. */
   uint64_t image_va_alias_gen;

   /* Atomic 0->1 sticky flag set once the device creates any linear shader
    * image (VK_IMAGE_TILING_LINEAR or DRM_FORMAT_MOD_LINEAR with SAMPLED or
    * STORAGE usage). While 0, optimal 1D/2D/3D/Cube texture reads cannot
    * legally observe bytes written via a VkBuffer SSBO store. */
   uint32_t had_linear_shader_image;

   /* Monotonic counter incremented atomically whenever a GPU-readable buffer
    * or an image aliases an hk_device_memory that also backs a
    * TRANSFER_DST-only buffer. Checked by host-CPU async query copy so late
    * aliasing conservatively marks the destination GPU-readable. */
   uint32_t qcopy_alias_gen;

   /* Host-CPU async query copy controls and fast-path atomic counters.
    * host_qcopy_enabled is computed once at device creation from HK_HOST_QCOPY
    * and hk_queue_host_qcopy_supported() so non-AGX3-path chips pay zero
    * tracking overhead. When host_qcopy_inflight == 0, submits and teardown
    * skip all host-qcopy worker locks. host_qcopy_signal_inflight counts only
    * jobs that own deferred user output signals (excluding pure ts_alias jobs
    * whose signals stayed on the kernel submit). */
   bool host_qcopy_enabled;
   bool host_qcopy_stats;
   /* Submit-time detachment of deferred graphics-scoped leading timestamps
    * onto barrier-only CDM carriers (or preceding untimestamped streams) so
    * TA(B) can overlap 3D(A). Controlled by HK_LEAD_TS_DETACH (default on). */
   bool lead_ts_detach_enabled;
   bool ts_alias_pack_enabled;
   bool empty_cdm_coalesce_enabled;
   int32_t host_qcopy_inflight;
   int32_t host_qcopy_signal_inflight;
   /* Monotonic count of queues that have ever submitted VkEvent work and may
    * still have an unresolved vkCmdWaitEvents pending. */
   uint32_t host_qcopy_event_submits;

   /* Host-CPU timestamp query reset elision controls (HK_HOST_QRESET=0
    * disables both leading-prefix CB elision and mid-submit stream stripping).
    * Atomic diagnostic counters are updated only when host_qreset_stats is
    * true. */
   bool host_qreset_enabled;
   bool host_qreset_stats;
   struct {
      uint64_t elided_cbs;
      uint64_t elided_streams;
      uint64_t elided_resets;
      uint64_t elided_queries;
      uint64_t fb_ext_wait;
      uint64_t fb_wait_pending;
      uint64_t fb_stamp;
      uint64_t fb_gpu_access;
      uint64_t fb_budget;
      uint64_t fb_unavailable;
      uint64_t fb_host_qcopy;
      uint64_t fb_same_submit;
   } host_qreset_counters;
   struct {
      /* VA-tagged caches (hk_va_tagged_caches()): the device enabled a
       * feature through which memory can get a second address, so the scope
       * follows alias_live instead of may_alias_memory, which was left false
       * (hk_device_may_alias_memory()). */
      bool dynamic;
      /* ASAHI_MESA_DEBUG=hktrace. */
      bool trace;
      /* The memory-scoped strong flush, written over every patch site
       * (struct hk_alias_site). */
      uint32_t flush_word;
      /* Per-resource / per-CB scoping of HK_ALIAS_CAUSE_FD
       * (HK_SCOPED_ALIAS_FD, default on when host_alias.dynamic is active). */
      bool scoped_fd;
      /* Live fd/dma-buf imports not promoted globally at alloc time. Updated
       * and read under host_alias.lock. */
      uint32_t scoped_fd_live;
      /* True while scoped_fd_live > 0 coexists with any live host import
       * (imports.count > 0), holding one ref in alias_live. Protected by lock. */
      bool fd_host_promoted;
      /* True when an unattributed UAB descriptor copy promoted all live scoped
       * fd imports, holding one ref in alias_live until scoped_fd_live drops
       * to 0. Protected by lock. */
      bool fd_promoted_all;
      /* The device's live host imports. */
      simple_mtx_t lock;
      struct hk_host_imports imports;
      /* Executable command buffers with unwritten patch sites
       * (hk_cmd_buffer::alias_link), patched when alias_live leaves 0. */
      simple_mtx_t cmd_lock;
      struct list_head cmd_buffers;
      /* Submit packing copies the streams of the command buffers it
       * submits, holding this shared (queue_submit()), and the first
       * write of a command buffer's sites that a submission could see takes
       * it exclusively (taken after cmd_lock). */
      struct u_rwlock patch_lock;
   } host_alias;
   /* Escape hatch HK_LATE_DESC_LAZY_TWINS=0: keep eager border/minLod
    * emulation on layouts with late-updated sampled descriptors. */
   bool disable_late_desc_lazy_twins;
   bool disable_lazy_lod_bias;
   bool disable_lazy_long_texel;
   /* Serializes submit-time lazy-twin patching of recorded command buffers
    * without holding host_alias.patch_lock during shader compilation. */
   simple_mtx_t lazy_twin_patch_lock;
   /* Exact per-page sparse-buffer VA-alias tracker for single-VA binding-only
    * sparse buffers on soft-fault VA-tagged chips. */
   struct hk_sparse_alias sparse_alias;
   /* Monotonic generation counter bumped on vkEndCommandBuffer and when a
    * command buffer's alias/sparse patch sites are rewritten; validates
    * per-queue cached packed compute submissions by (pointer, pack_gen). */
   uint64_t next_pack_gen;
   /* One bit per main-heap page: only unbound sparse buffer pages are set. */
   struct agx_bo *physical_sparse_map;
   /* The buffers with a residency map (hk_buffer::sparse_map), for texel
    * buffer descriptors that name only an address (VK_EXT_descriptor_buffer,
    * hk_sparse_texel_word_at()). */
   struct {
      struct u_rwlock lock;
      struct list_head list;
      /* Entries in list, read without the lock */
      uint32_t count;
      /* Entries in list with a non-NULL sparse_map, plus monotonic VA bounds
       * covering all such entries so vkGetDescriptorEXT skips locking for
       * non-sparse or binding-only buffers. */
      uint32_t map_count;
      bool map_bounds_valid;
      uint64_t map_min_va;
      uint64_t map_max_end;
   } sparse_buffers;
   /* The zeroed page every unbound sparse page maps, read-write (the
    * read-only shadow maps the zero page). It is no write sink of the
    * driver's, unlike the scratch page, so it stays zero for strict
    * residency. shortcut: an application store to an unbound page lands
    * here and later reads of unbound pages see it; guard stores with the
    * residency map if that ever matters. */
   struct agx_bo *sparse_fill;
   /* Zero-initialized 16 KiB (AIL_PAGESIZE, 4096 32-bit slots) spinlock page
    * for 64-bit global atomics and 32 KiB overflow 64-bit shared atomics. */
   struct agx_bo *shared_atomic64_locks;
   struct agxdecode_ctx *decode_ctx;
   /* Opt-in frame anatomy profiler (hk_frame_anatomy.h); NULL unless the
    * HK_FRAME_ANATOMY environment variable is set. */
   struct hk_frame_anatomy *frame_anatomy;
   /* Compute kick (hk_compute_kick.h); NULL unless G17C with
    * hk_compute_kick_ms set. compute_kick_queues counts priority classes whose
    * kick queue has been activated (0 while dormant). */
   struct hk_compute_kick *compute_kick;
   uint32_t compute_kick_queues;

   /* Background Tier 1 re-optimization queue for shaders initially compiled
    * in Tier 0 fast-compile mode (HK_TIER0_REOPT). */
   struct {
      struct util_queue queue;
      bool initialized;
      bool enabled;
      uint32_t stopping;
      uint32_t pending_jobs;
      uint64_t pending_bytes;
      mtx_t pause_mtx;
      cnd_t pause_cnd;
      uint32_t pause_count;
   } reopt;

   struct hk_descriptor_table occlusion_queries;
   struct hk_sampler_heap samplers;

   /* Native sampled-image indices are stable for an image-view lifetime.
    * G17P shaders dereference this table on the GPU, including descriptors
    * updated after command recording. Other generations keep inline state.
    */
   struct hk_descriptor_table sampled_images;

   /* VK_EXT_descriptor_buffer texel-buffer textures (hk_buffer_view.c),
    * NULL unless the device enables descriptorBuffer. */
   struct hk_texel_windows *texel_windows;

   struct vk_meta_device meta;
   /* G17P PBE buffer fills recorded so far, atomic. Their sweep direction
    * alternates, see hk_g17p_fill_buffer_pbe(). */
   uint32_t g17p_fills;
   /* G17P PBE buffer copies recorded so far, atomic. Their sweep direction
    * alternates, see hk_g17p_copy_buffer_pbe(). */
   uint32_t g17p_copies;

   /* Parameters for Mesa's common acceleration-structure builder. */
   struct vk_acceleration_structure_build_args accel_struct_args;
   bool g17p_native_as;
   /* GEN1 triangle leaves put their records before their quantized blocks
    * (G15, hk_agx3_gen1_records_first()). */
   bool gen1_records_first;
   bool gen1_native_rq;
   bool gen1_native_fragment_rq;
   bool gen1_native_graphics_rq;
   bool gen1_rq_instances, gen1_rq_candidates, gen1_as_lock_ready;
   simple_mtx_t gen1_as_lock;
   struct util_dynarray gen1_ases; /* struct hk_gen1_as_slot */
   uint32_t gen1_as_free_head;
   struct hash_table *gen1_as_ids;
   struct hk_gen1_sparse_table gen1_as_table_pages;
   struct hk_gen1_sparse_table gen1_as_metadata_pages;
   struct hk_gen1_sparse_table gen1_as_address_pages;
   struct hk_gen1_sparse_table gen1_vertex_directory_pages;
   struct agx_bo *gen1_as_metadata;
   struct agx_bo *gen1_as_addresses;
   struct agx_bo *gen1_as_window_roots;
   struct util_dynarray gen1_as_windows; /* struct hk_gen1_as_window */
   uint32_t gen1_as_window_hint;
   struct agx_bo *gen1_rq_code, *gen1_rq_ift;
   /* Immutable generated user images, shared by candidate (304 B/thread) and
    * compact (88 B/thread) query launches. */
   struct agx_bo *gen1_rq_state;
   struct agx_bo *gen1_rq_compact_state;
   struct agx_va *gen1_rq_code_alias;
   struct agx_bo *gen1_vertex_directory;
   uint64_t *gen1_rq_maps;
   unsigned gen1_rq_bound_maps;
   uint8_t *gen1_rq_user_image;
   uint8_t gen1_rq_uniforms[320];
   struct {
      simple_mtx_t lock;
      bool lock_ready;
      struct hk_queue *queue;
      VkCommandPool pool;
   } host_as;
   bool m5_native_as;
   /* Hardware intersector back end of ray queries (hk_m5_rt.c). */
   struct hk_m5_rt m5_rt;
   simple_mtx_t m5_as_lock;
   struct util_dynarray m5_ases;
   /* Stable native AS-ID -> address table. VA is reserved once; backing
    * pages are added as IDs are allocated, so recorded/pending commands
    * also see acceleration structures created after recording. */
   struct agx_va *m5_as_table_va;
   struct util_dynarray m5_as_table_pages;
   /* Only AS objects created before their ordinary storage buffer is bound.
    * Binding publishes their final addresses without a submit-time walk. */
   struct util_dynarray m5_pending_as_ids;
   uint32_t m5_pending_as_count;
   struct agx_bg_eot_cache bg_eot;
   /* frg-codegen v4 BG/EOT device cache (hk_cmd_draw.c). */
   struct hk_g17p_bg_eot_dev_cache *g17p_bg_eot_dev_cache;
   /* General 1-draw depthless render-pass-to-compute lowering cache (hk_fs2cs.c). */
   struct hk_fs2cs_cache fs2cs;

   /* VK_KHR_ray_tracing_pipeline shader group handles.  A handle is one
    * device-unique index, so a handle captured from a pipeline library keeps
    * naming the same group in every pipeline that imports the library.  It
    * starts at one: zero is the value an unwritten shader binding table
    * record has, and no group may collide with it. */
   uint32_t rt_group_handle_alloc;

   /* Own group handles of each RT pipeline library content key created on
    * this device, so a library loaded from a pipeline cache takes the handles
    * an identical library got here rather than ones from another device.
    * Created on first use (hk_ray_tracing_pipeline.c). */
   struct {
      simple_mtx_t lock;
      struct hash_table *table;
   } rt_library_handles;

   /* Device-lifetime templates for precompiled G17P meta compute programs.
    * The libagx programs and their executable BOs have the same lifetime. */
   struct {
      void *templates[LIBAGX_NUM_PROGRAMS];
   } g17p_compute_program_cache;

   struct hk_code_heap code_heap;

   /* Kernel-maintained copy of this VM's sticky status
    * (DRM_ASAHI_FEATURE_VM_STATUS_MIRROR). NULL: query per check instead. */
   struct {
      struct agx_bo *bo;
      int32_t *word;
   } vm_status_mirror;

   /* virtio: dev->dev.async_errors when the device was created. */
   uint32_t async_errors_base;

   struct {
      /* Immutable for the device's lifetime: the native texel-fetch sampler
       * table. Its address is published to the GPU as a sampler table base by
       * every G17P background reload program, so nothing that any subsystem
       * writes at draw time may share this buffer object. */
      struct agx_bo *bo;
      /* G17P mesh launch indices {0..HK_MESH_LAUNCHES_MAX-1} inside rodata.bo,
       * bound as a 2-half uniform range so multi-launch mesh draws never dirty
       * or re-upload the root descriptor table. */
      uint64_t mesh_launch_indices;

      /* G17P texture and sampler heaps are allocated at full capacity during
       * device creation, so their VAs never move.  Keep the pair in immutable
       * device-owned storage: uploading it per draw makes its address part of
       * every indexed-texture Ioto key and defeats program reuse. */
      struct agx_bo *indexed_heap_pointers_bo;
      uint64_t indexed_heap_pointers;

      /* The geometry/tessellation heap descriptor. hk_init_heap() writes it
       * from the CPU on the first tessellated or geometry-shaded draw, and the
       * libagx bump allocator then atomically updates poly_heap::bottom from
       * the GPU on every such draw. Kept in its own buffer object so that
       * mutation cannot reach the sampler table above. */
      struct agx_bo *heap_bo;
      uint64_t heap;
      /* After the heap descriptors, one word per slot: raised by the GPU to
       * the slot's size in MiB when a pass ran past it
       * (hk_queue_reset_heap()), read by hk_check_status(). */
      uint64_t heap_overflow_addr;
      uint32_t *heap_overflow;
   } rodata;

   struct hk_internal_shaders prolog_epilog;

   /* Inline-blend fragment programs a draw needs but no cache holds are
    * compiled here, off the recording thread (hk_fs_mono_queue_compile()).
    * Not ok when the queue could not be created: those draws compile the
    * program themselves, as before. */
   struct util_queue fs_mono_queue;
   bool fs_mono_queue_ok;

   /* Shared by simultaneous pipeline builds. Only used for independent
    * backends within one multi-raygen pipeline. */
   struct util_queue rt_compile_queue;
   bool rt_compile_queue_ok;
   struct hk_internal_shaders kernels;
   struct hk_api_shader *null_fs;

   /* A small device-owned cache of authenticated immutable shader payloads.
    * Every API create still gets a distinct vk_shader wrapper and distinct
    * mutable link caches. */
   struct {
      struct u_rwlock lock;
      uint32_t count;
      uint32_t clock_hand;
      struct hk_shader_binary_cache_entry
         *entries[HK_SHADER_BINARY_CACHE_MAX];
      struct hk_shader_binary_cache_entry
         *buckets[HK_SHADER_BINARY_CACHE_BUCKETS];
   } shader_binary_cache;

   /* Device-wide command memory. Command buffers from different pools
    * suballocate immutable spans: compact VDM backing from the same finite
    * G17P aperture, and the first span of each uploader. A slab that refused
    * an allocation waits on full until one of its spans is freed. */
   struct {
      simple_mtx_t lock;
      struct list_head slabs[HK_CMD_SLAB_COUNT];
      struct list_head full[HK_CMD_SLAB_COUNT];
      /* The next slab's size: a process that records little pins little. */
      uint32_t next_size[HK_CMD_SLAB_COUNT];
   } vdm;

   /* Active VkCommandPool count (atomic), used to bound per-pool idle caches
    * when an application keeps many command pools alive at once. */
   uint32_t num_cmd_pools;

   /* Bounded device-wide cache of warm standalone hk_cmd_bo objects (mapped,
    * zero-faulted, and retaining any VDM alias). Pools above their scaled
    * local cache cap hand idle BOs here so multi-pool workloads reuse warm
    * command memory without hoarding it per pool. */
   struct {
      bool ready;
      simple_mtx_t lock;
      struct list_head free_bos[HK_CMD_BO_TYPE_COUNT];
      uint32_t num_free_bos[HK_CMD_BO_TYPE_COUNT];
   } cmd_bos;

   bool cmd_pending_ready;
   /* Number of queues currently linked into cmd_pending_queues. */
   int cmd_pending_active;
   simple_mtx_t cmd_pending_lock;
   /* Queues with pending submissions (hk_queue::cmd_link). */
   struct list_head cmd_pending_queues;
   /* Submissions that completed with an error: kept until destruction. */
   struct list_head cmd_pending_failed;
   /* Recycled single-chunk hk_cmd_pending records (protected by cmd_pending_lock). */
   struct list_head cmd_pending_free;
   unsigned cmd_pending_free_count;
   /* Recording memory quarantined after device loss. */
   struct list_head cmd_lost_bos;
   struct list_head cmd_lost_spans;
   struct list_head cmd_lost_large_bos;
   /* Completion syncobjs of retired submissions, for reuse. */
   uint32_t cmd_syncobjs[HK_CMD_SYNCOBJ_POOL];
   unsigned cmd_syncobj_count;

   /* Private binary completion fences for asynchronous submissions
    * (DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT). A late post-publication refusal
    * sets the fence error without necessarily poisoning vm_status_mirror, so
    * hk_check_status() drains and inspects each queue's ring until retired. */
   struct {
      simple_mtx_t lock;
      struct list_head queues;
      int32_t pending_count;
   } async_fences;

   /* Device-owned queue completion slots referenced by vk_drm_syncobj host_seq
    * handles (encoding slot + generation).  Keeping these slots on hk_device
    * guarantees zero use-after-free even if a queue is destroyed while a
    * VkFence or VkSemaphore still references its sequence. */
   struct {
      simple_mtx_t lock;
      struct hk_host_seq_slot slots[HK_HOST_SEQ_MAX_SLOTS];
   } host_seq;

   /* In-flight kernel host writes to bound timestamp buffers (timestamp
    * queries and stamped occlusion availability slots), used to emit
    * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS on compute commands whose query
    * accesses are disjoint from every pending host write, plus in-flight GPU
    * query memory accesses (copies, resets, timestamp copies, events) used to
    * guard host-side elision of standalone timestamp query resets against both
    * WAW and WAR hazards. */
   struct {
      bool ready;
      bool oom;
      bool gpu_access_oom;
      /* Set if any noted stamp had an offset not aligned to sizeof(uint64_t),
       * disabling direct O(1) per-query hash lookups in host-reset checks. */
      bool has_unaligned_stamp;
      /* Small set of queues that currently have entries in pending[], used by
       * hk_query_stamps_host_reset_conflict() to probe slot_index in O(1) per
       * reset query instead of linearly scanning thousands of pending stamps. */
      bool stamp_queues_overflow;
      uint32_t stamp_queue_count;
      struct hk_queue *stamp_queues[16];
      /* Atomic mirrors of pending / gpu_access element counts for lock-free
       * empty checks. */
      uint32_t pending_count;
      uint32_t gpu_access_count;
      /* 64-bit bloom mask of handles currently present in pending[] (under lock),
       * for O(1) rejection of disjoint pools in hk_query_stamps_conflict(). */
      uint64_t pending_handle_mask;
      simple_mtx_t lock;
      struct util_dynarray pending;
      /* Open-addressed index into pending[] keyed on (handle, offset_B, queue):
       * 0 is empty, value is pending index + 1. Power-of-two size when non-empty. */
      uint32_t *slot_index;
      size_t slot_cap;
      size_t prune_threshold;
      size_t updates_since_prune;
      struct util_dynarray gpu_access;
      size_t gpu_access_prune_threshold;
      size_t gpu_access_updates_since_prune;
      /* 2-way direct-mapped hint table into gpu_access[] (0 = empty, else
       * index + 1) keyed on (handle, queue, start_B, end_B). Every probe
       * validates index < count and exact key match, so prune/collapse need
       * no rebuild. */
      uint32_t gpu_access_hint[512];
   } query_stamps;

   /* Device-wide slab allocator for VkEvent status words, bound once per slab
    * as a kernel timestamp buffer on HAL200/M5 so vkCmdSetEvent2 can ride on
    * the producing stream's retirement timestamp without a CDM store. */
   struct {
      bool ready;
      simple_mtx_t lock;
      struct list_head slabs;
   } events;

   /* Native G17P indirect compute grid helper.  A compact indirect helper
    * record carries no dimensions and no resource table, so the only way a
    * runtime grid can reach the main record is for this program to publish
    * the six-u32 geometry block.  Compiled once, from NIR, through the same
    * path as any other Borealis compute shader, so it uses the driver's own
    * proven root/uniform ABI rather than a replayed one.  NULL on chips
    * without native indirect compute; on those that have it, device creation
    * fails if it does not compile. */
   struct hk_api_shader *g17p_grid_helper;

   /* The same contract again, for an indirect-global grid whose arguments
    * live in a sparse residency buffer: identical except that it consults the
    * buffer's residency bitmap and publishes a zero grid for arguments in a
    * non-resident page.  Kept as its own program so the ordinary indirect
    * dispatch path records exactly the code it recorded before. */
   struct hk_api_shader *g17p_grid_helper_sparse;

   /* Indirected for common secondary emulation */
   struct vk_device_dispatch_table cmd_dispatch;

   /* Heaps used for GPU-side memory allocation for geometry/tessellation and
    * software index robustness. Each ring slot is a full 128 MiB buffer, so
    * per-pass capacity is never reduced while distinct slots execute without
    * global serialization. On a single backing graphics queue, slots are
    * leased to command buffers and idle slots other than 0 can be trimmed.
    * Multiple backing graphics queues retain the round-robin ring.
    */
   bool heap_slot_reuse_enabled;
   /* Allocation, cursor updates, and lease bookkeeping use heap_lock. */
   struct agx_bo *heap_slots[HK_HEAP_SLOTS];
   uint32_t heap_next_slot;
   /* Live command buffers holding each slot. */
   uint32_t heap_leases[HK_HEAP_SLOTS];
   /* When each slot's last lease ended. */
   int64_t heap_idle_ns[HK_HEAP_SLOTS];
   /* Allocated slots other than 0 that no command buffer holds; read without
    * the lock to skip trimming on command buffer reset. */
   uint32_t heap_idle_extra;
   /* Size of slots allocated from now on: HK_GEOMETRY_HEAP_SIZE_B at first,
    * doubled up to heap_slot_max_B each time a pass overflows a slot of the
    * current size (hk_device_grow_geometry_heap()). Idle smaller slots are
    * replaced when next leased. Under heap_lock. */
   uint32_t heap_slot_size_B;
   uint32_t heap_slot_max_B;
   /* Size of each allocated slot as its descriptor holds it (the BO may be
    * larger: the BO cache hands out up to twice the request). Under
    * heap_lock; stable while the slot is leased. */
   uint32_t heap_slot_bytes[HK_HEAP_SLOTS];
   /* Submissions of command buffers that lease each slot (hk_queue_submit(),
    * atomic). */
   uint32_t heap_slot_submits[HK_HEAP_SLOTS];
   /* For a leased slot smaller than heap_slot_size_B that reported an
    * overflow: 1 + heap_slot_submits[] when it first did, else 0. Cleared
    * when its last lease ends. Under heap_lock. */
   uint32_t heap_slot_stale_submits[HK_HEAP_SLOTS];
   simple_mtx_t heap_lock;

   struct {
      struct agx_scratch vs, fs, cs;
      simple_mtx_t lock;
   } scratch;

   /* Set once the device creates a sparse buffer or image; the CDM barrier
    * then keeps the full word (hk_cdm_cache_flush). */
   uint32_t sparse_used;

   uint32_t perftest;
   /* drirc hk_submit_batch_size: at most this many commands per kernel
    * submission (0: the kernel and batching limits alone). */
   unsigned submit_batch_size;
   /* The AGX2 CDM_BARRIER flag word emitted at a tracked dependency on
    * this chip (agx2_cdm_barrier_default_word()): the reduced word on the
    * dies it was measured on, the full word elsewhere. */
   uint32_t cdm_barrier_default_mask;
   /* The flush in front of every compute stream (hk_cs::host_write_flush), or
    * 0 where the chip needs none (agx_chip_host_write_flush()). */
   uint32_t cdm_host_write_flush;

   struct {
      struct u_rwlock lock;
      struct util_dynarray list;
      struct util_dynarray counts;
   } external_bos;

   /* Gen9/G17P lazy-decompressed COLOR_ATTACHMENT | STORAGE tracking. */
   struct hk_g17p_storage_dev_state g17p_storage_decomp;
};

VkResult hk_init_internal_shaders(struct hk_internal_shaders *s);
void hk_destroy_internal_shaders(struct hk_device *dev,
                                 struct hk_internal_shaders *s, bool part);

void hk_g17p_compute_program_cache_finish(struct hk_device *dev);
bool hk_g17p_compute_program_cache_prewarm(struct hk_device *dev,
                                           enum libagx_program program,
                                           size_t data_size);

VK_DEFINE_HANDLE_CASTS(hk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

enum hk_perftest {
   HK_PERF_NOTESS = BITFIELD_BIT(0),
   HK_PERF_NOBORDER = BITFIELD_BIT(1),
   HK_PERF_NOBARRIER = BITFIELD_BIT(2),
   HK_PERF_NOBATCH = BITFIELD_BIT(3),
   HK_PERF_NOROBUST = BITFIELD_BIT(4),
   /* Keep only the preceding launch's weak ordering barrier at pure
    * compute/transfer pipeline barriers in the same CDM stream instead of
    * upgrading it to a strong cache flush, when memory is unaliased and no
    * host or pending graphics transfer dependency is involved. */
   HK_PERF_WEAKBARRIER = BITFIELD_BIT(5),
   /* Force the full CDM barrier word on every chip (perftest only). */
   HK_PERF_FULLCDMBARRIER = BITFIELD_BIT(11),
   /* Precompile additional fragment links during offline pipeline replay. */
   HK_PERF_PRELINKFS = BITFIELD_BIT(12),
   HK_PERF_PRELINKR8 = BITFIELD_BIT(13),
};

#define HK_PERF(dev, flag) unlikely((dev)->perftest &HK_PERF_##flag)

/* Whether the GPU caches are tagged by virtual address (G16G, G17P and M5): a
 * plain strong CDM flush (0x60001560) then makes a write visible only to reads
 * through the same mapping, and a read through a second address of the same
 * memory needs the memory-scope flush (hk_cdm_alias_scope()). */
static inline bool
hk_va_tagged_caches(enum agx_chip chip)
{
   return agx_chip_has_va_tagged_caches(chip);
}

/* With VA-tagged caches, when memory may be mapped at more than one GPU VA an
 * application compute/transfer barrier needs the memory-scoped strong flush
 * (hk_cdm_visibility_flush()).
 *
 * Devices whose barriers always take memory scope
 * (agx_cdm_ordering_memory_scope(), multi-die M5) take it on every barrier
 * and in every launch's ordering record. Other devices that enable
 * aliasing-capable features (sparse, VK_EXT_buffer_device_address
 * capture/replay, fd/dma-buf, writable host imports) track live aliasing
 * resources in alias_live under host_alias.dynamic (or force memory scope via
 * may_alias_memory / on M5 ASAHI_M5_HOST_ALIAS_STATIC=1). Barriers recorded
 * while alias_live == 0 record patch sites (struct hk_alias_site): the 4-byte
 * barrier record, upgraded in place when alias_live leaves 0 or at
 * submission. A command buffer that waits for an event the host may set keeps
 * memory scope throughout while dynamic mode is active.
 *
 * M5 compute streams end with the memory-scoped flush while dynamic mode is
 * active. G17P streams end without it: the end of a G17P command already
 * publishes its writes to every address.
 *
 * Not covered: graphics-only sources writing through a sparse image read via
 * a plain alias receive only the ordinary post-graphics strong flush
 * (untested).
 */
static inline bool
hk_cdm_alias_scope(const struct hk_device *dev)
{
   return hk_va_tagged_caches(dev->dev.chip) &&
          (agx_cdm_ordering_memory_scope(&dev->dev) ||
           dev->may_alias_memory || p_atomic_read(&dev->alias_live));
}

/* Whether the CDM strong flush has a memory-scoped form, which memory
 * reached through a second address needs (hk_cdm_alias_scope()). Keyed on
 * AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY (G17P and M5, 0x6000157c) and on G16G
 * the grounded AGX_RECORD_CDM_BARRIER_WIDE_VISIBILITY record (0x600215fe).
 * G17A's caches are not known (hk_cdm_caches_pending()). */
static inline bool
hk_cdm_memory_scope_form(const struct hk_device *dev)
{
   return agx_chip_has_record(dev->dev.chip,
                              AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY) ||
          agx_chip_cdm_memory_scope_wide_vis(dev->dev.chip);
}

/* Whether host-availability dependencies require a memory-scoped CDM flush
 * (either appended to an open compute stream or deferred to a standalone
 * host-flush compute command at the end of the submission,
 * hk_sync_host_flush() / hk_sync_defer_host_flush()).
 *
 * Needed on G17P, M5, and G18G (AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY), where
 * command completion alone does not reliably write GPU caches back for the
 * host when render and compute share a queue.
 *
 * Off on G16G: G16G command completion already publishes writes to host
 * memory (only intra-stream VA-aliased accesses need 0x600215fe via
 * hk_cdm_alias_scope()), and submitting a standalone shader-less flush
 * stream ([barrier, terminate], no compute launch) hangs G16G compute
 * pipe 0 (no completion-stamp progress -> G16 fail-stop ETIMEDOUT). */
static inline bool
hk_cdm_host_flush_needed(const struct hk_device *dev)
{
   return agx_chip_has_record(dev->dev.chip,
                              AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY) &&
          agx_chip_has_record(dev->dev.chip,
                              AGX_RECORD_CDM_BARRIER_ONLY_COMMAND);
}

/* Whether hk_cdm_flush_impl() records a flush for a dependency. Chips without
 * AGX_RECORD_CDM_STANDALONE_FLUSH leave their stream as is. */
static inline bool
hk_cdm_flush_recorded(const struct hk_device *dev)
{
   return agx_chip_command_stream_generation(dev->dev.chip) ==
             AGX_CS_GENERATION_AGX2 ||
          agx_chip_has_record(dev->dev.chip, AGX_RECORD_CDM_STANDALONE_FLUSH);
}

/* Whether that flush is known to make a dispatch's image writes visible to
 * texture reads in the next dispatch or render pass, so that a shader need
 * not end with a fence of its own (hk_nir_opt_dead_tex_fences()).
 *
 * It is not where no flush is recorded, nor on AGX2 with more than one
 * cluster: on G13S the flush after the last dispatch did not order its PBE
 * stores before the next render pass (libagx_decompress()), and no other
 * multi-cluster AGX2 result says that it does. */
static inline bool
hk_cdm_flush_orders_image_writes(const struct hk_device *dev)
{
   if (!hk_cdm_flush_recorded(dev))
      return false;

   return agx_chip_command_stream_generation(dev->dev.chip) !=
             AGX_CS_GENERATION_AGX2 ||
          dev->dev.params.num_clusters_total == 1;
}

/* Whether a compute command whose stream ends with the strong memory-scoped
 * flush says so (DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION), so the kernel can
 * let another queue's kick wait for its completion in firmware. */
static inline bool
hk_cdm_visible_completion(const struct hk_device *dev)
{
   return (agx_chip_g17_m5(dev->dev.chip) ||
           agx_chip_is_agx3d(dev->dev.chip)) &&
          (dev->dev.params.features &
           DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION);
}

/* Whether it is still unknown if the GPU's caches are tagged by virtual
 * address, as on G16G, G17P and M5, so that a plain strong flush may not make
 * memory visible through a second address. G17A sits between those two and
 * its caches have not been checked: it is pending until they are. */
static inline bool
hk_cdm_caches_pending(const struct hk_device *dev)
{
   return agx_chip_cdm_caches_pending(dev->dev.chip);
}

/* Writes the patch sites of every executable command buffer that has
 * unwritten ones (host_alias.cmd_buffers), when the first resource that may
 * alias appears. Returns how many command buffers it wrote. */
unsigned hk_device_patch_alias_sites(struct hk_device *dev);

/* Writes the patch sites only of executable command buffers that deferred an
 * SSBO visibility flush across a read-only optimal texture dispatch
 * (linear_img_deferred_ro_tex), leaving pure-SSBO recordings untouched. */
unsigned hk_device_patch_linear_image_sites(struct hk_device *dev);

/* What made alias_live leave 0 (ASAHI_MESA_DEBUG=hktrace). */
enum hk_alias_cause {
   HK_ALIAS_CAUSE_IMPORT,
   HK_ALIAS_CAUSE_SPARSE,
   HK_ALIAS_CAUSE_CAPTURE_REPLAY,
   HK_ALIAS_CAUSE_FD,
};

/* alias_live left 0: patch every live command buffer
 * (hk_device_patch_alias_sites()). */
void hk_device_alias_began(struct hk_device *dev, enum hk_alias_cause cause);

/* M5 with host_alias.dynamic: n more live resources through which memory
 * has or may have a second GPU address (alias_live). Returns whether this
 * call took the count from 0; the caller then runs hk_device_alias_began()
 * before the call that creates the resources returns, and without holding
 * host_alias.lock.
 *
 * The count never wraps, so exactly the add that takes it from 0 sees n:
 * every resource's hk_device_alias_put() follows its own add (a resource is
 * destroyed only after the call that created it returned), and host
 * imports add and subtract under host_alias.lock together with the set
 * that says how many of them alias (hk_host_import_track()). A subtraction
 * that ran ahead of its add could cancel another resource's add back to 0
 * and skip both its patch and the scope. A caller that adds to a count
 * another caller is still patching for is covered by the check at
 * submission (hk_queue_submit()). */
static inline bool
hk_device_alias_add(struct hk_device *dev, uint32_t n)
{
   if (!dev->host_alias.dynamic || n == 0)
      return false;
   return p_atomic_add_return(&dev->alias_live, n) == n;
}

/* hk_device_alias_add() and, when the count left 0, the patch of every live
 * command buffer (hk_device_alias_began()), before the call that creates
 * the resources returns. For callers that hold no lock. */
static inline void
hk_device_alias_get(struct hk_device *dev, uint32_t n,
                    enum hk_alias_cause cause)
{
   if (hk_device_alias_add(dev, n))
      hk_device_alias_began(dev, cause);
}

/* Undoes the add of n resources, after it (hk_device_alias_add()). */
static inline void
hk_device_alias_put(struct hk_device *dev, uint32_t n)
{
   if (dev->host_alias.dynamic && n)
      p_atomic_add(&dev->alias_live, -(int32_t)n);
}

/* A buffer or image plane that maps memory at a GPU address of its own
 * (va_alias_resources), from its creation to its destruction. */
static inline void
hk_device_va_alias_get(struct hk_device *dev, enum hk_alias_cause cause)
{
   p_atomic_inc(&dev->va_alias_resources);
   hk_device_alias_get(dev, 1, cause);
}

static inline void
hk_device_va_alias_put(struct hk_device *dev)
{
   p_atomic_dec(&dev->va_alias_resources);
   hk_device_alias_put(dev, 1);
}

/* Promotes all currently live scoped fd/dma-buf imports to device-wide
 * alias_live scope until scoped_fd_live returns to 0. Used when a descriptor
 * copy from a set carrying an alias_fd resource lands in an update-after-bind
 * set without direct memory provenance. */
static inline void
hk_device_promote_scoped_alias_fd(struct hk_device *dev)
{
   if (!dev || !dev->host_alias.dynamic)
      return;
   bool first = false;
   simple_mtx_lock(&dev->host_alias.lock);
   if (p_atomic_read(&dev->host_alias.scoped_fd_live) > 0 &&
       !dev->host_alias.fd_promoted_all) {
      dev->host_alias.fd_promoted_all = true;
      first = hk_device_alias_add(dev, 1);
   }
   simple_mtx_unlock(&dev->host_alias.lock);
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
}

/* At submission, while an import may alias: writes the patch sites of the
 * submitted command buffers, before submit packing copies their streams. */
void hk_submit_patch_alias_sites(struct hk_device *dev,
                                 struct vk_command_buffer *const *cmds,
                                 unsigned count);
VkResult hk_submit_patch_lazy_twin_sites(struct hk_device *dev,
                                         struct vk_command_buffer *const *cmds,
                                         unsigned count, bool force_full);
void hk_submit_patch_linear_image_sites(struct hk_device *dev,
                                        struct vk_command_buffer *const *cmds,
                                        unsigned count);

static inline struct hk_physical_device *
hk_device_physical(struct hk_device *dev)
{
   return (struct hk_physical_device *)dev->vk.physical;
}

VkResult hk_device_init_meta(struct hk_device *dev);
void hk_device_finish_meta(struct hk_device *dev);

/* Force the geometry/tessellation heap to exist now rather than inside the
 * first draw that needs it.  Idempotent and safe to call from any thread. */
VkResult hk_device_ensure_geometry_heap(struct hk_device *dev);

struct hk_cmd_buffer;
/* Whether all application graphics queues share a single backing queue. */
bool hk_device_has_single_heap_queue(struct hk_device *dev);
bool hk_cmd_ensure_geometry_heap(struct hk_cmd_buffer *cmd);
/* Return the geometry heap ring slots a command buffer leases. Called when it
 * is reset or freed, so no submission of it is pending. */
void hk_cmd_release_heap_slots(struct hk_cmd_buffer *cmd);
VkResult hk_upload_rodata(struct hk_device *dev);
bool hk_device_grow_geometry_heap(struct hk_device *dev);
void hk_submit_count_heap_slots(struct hk_device *dev,
                                struct vk_command_buffer *const *cmds,
                                uint32_t count);
uint32_t hk_geometry_heap_max_size_B(uint64_t sysmem_B);

VkResult hk_sampler_heap_add(struct hk_device *dev,
                             const struct hk_native_sampler_descriptor *desc,
                             struct hk_rc_sampler **out);

VkResult
hk_sampler_heap_add_capture(struct hk_device *dev,
                            const struct hk_native_sampler_descriptor *desc,
                            struct hk_rc_sampler **out);
VkResult hk_sampler_heap_add_at(struct hk_device *dev,
                                const struct hk_native_sampler_descriptor *desc,
                                uint32_t index, struct hk_rc_sampler **out);
void hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc);

static inline struct agx_scratch *
hk_device_scratch_locked(struct hk_device *dev, mesa_shader_stage stage)
{
   simple_mtx_assert_locked(&dev->scratch.lock);

   switch (stage) {
   case MESA_SHADER_FRAGMENT:
      return &dev->scratch.fs;
   case MESA_SHADER_VERTEX:
      return &dev->scratch.vs;
   default:
      return &dev->scratch.cs;
   }
}

static inline bool
hk_device_alloc_scratch(struct hk_device *dev, mesa_shader_stage stage,
                        unsigned size)
{
   simple_mtx_lock(&dev->scratch.lock);
   bool ok = agx_scratch_alloc(hk_device_scratch_locked(dev, stage), size, 0);
   simple_mtx_unlock(&dev->scratch.lock);
   return ok;
}

static inline bool
hk_device_ensure_scratch_stages(struct hk_device *dev, bool vs, bool fs,
                                bool cs)
{
   if (!vs && !fs && !cs)
      return true;

   const int64_t now_ns = os_time_get_nano();
   bool ok = true;
   simple_mtx_lock(&dev->scratch.lock);
   if (vs && !agx_scratch_ensure(&dev->scratch.vs, now_ns))
      ok = false;
   if (ok && fs && !agx_scratch_ensure(&dev->scratch.fs, now_ns))
      ok = false;
   if (ok && cs && !agx_scratch_ensure(&dev->scratch.cs, now_ns))
      ok = false;
   simple_mtx_unlock(&dev->scratch.lock);
   return ok;
}

static inline bool
hk_device_acquire_scratch_va(struct hk_device *dev, mesa_shader_stage stage,
                             uint64_t *va_out)
{
   simple_mtx_lock(&dev->scratch.lock);
   struct agx_scratch *scratch = hk_device_scratch_locked(dev, stage);
   bool ok = agx_scratch_ensure(scratch, os_time_get_nano());
   if (ok)
      *va_out = scratch->buf->va->addr;
   simple_mtx_unlock(&dev->scratch.lock);
   return ok;
}

/* Reap retired AGX2 scratch BOs and release idle stage scratch buffers once
 * all device queues are confirmed idle (e.g. vkDeviceWaitIdle). */
size_t hk_device_trim_scratch_idle(struct hk_device *dev, int64_t now_ns,
                                   int64_t idle_ns);

/* frg-codegen v4: device-lifetime cache of single-attachment G17P BG/EOT
 * launch programs (hk_cmd_draw.c). */
void hk_g17p_bg_eot_dev_cache_init(struct hk_device *dev);
void hk_g17p_bg_eot_dev_cache_finish(struct hk_device *dev);

static inline bool
hk_device_lost_or_vm_error(struct hk_device *dev)
{
   if (unlikely(vk_device_is_lost_no_report(&dev->vk)))
      return true;

   return unlikely(dev->vm_status_mirror.word &&
                   __atomic_load_n(dev->vm_status_mirror.word,
                                   __ATOMIC_ACQUIRE) != 0);
}

VkResult hk_device_check_async_fences(struct hk_device *dev);
VkResult hk_queue_async_fence_begin(struct hk_device *dev,
                                    struct hk_queue *queue,
                                    uint32_t *handle_out, uint64_t *seq_out);
void hk_queue_async_fence_end(struct hk_device *dev, struct hk_queue *queue,
                              uint64_t seq, bool succeeded);

/* Progressive code-heap chunk cap for a given UMA system memory size. */
uint32_t hk_code_heap_max_chunk_size(uint64_t sysmem_B);
void hk_code_heap_init(struct hk_code_heap *heap, uint64_t sysmem_B);
void hk_code_heap_finish(struct hk_device *dev);

static inline bool
hk_is_fossilize_name(const char *name)
{
   return name && (!strcasecmp(name, "Fossilize") ||
                   !strcasecmp(name, "fossilize_replay") ||
                   !strcasecmp(name, "fossilize-replay"));
}

static inline bool
hk_device_tier0_reopt_requested(const struct vk_app_info *app,
                                const char *process)
{
   /* Replay can retain the game's application info. Compile Tier 1 up front
    * so the pipeline cache gets the optimized binary even if teardown cancels
    * queued work. An explicit HK_TIER0_REOPT still takes precedence.
    */
   const bool replay = hk_is_fossilize_name(process) ||
                       hk_is_fossilize_name(app->app_name) ||
                       hk_is_fossilize_name(app->engine_name);
   return debug_get_bool_option("HK_TIER0_REOPT", !replay);
}

/* Whether a device may use Tier 0 fast-compile mode and background Tier 1
 * re-optimization (HK_TIER0_REOPT). Both agx_shader_key::fast_compile and the
 * background reopt queue/binary cache are chip-agnostic across all admitted
 * chips (AGX2, AGX3B, AGX3C, AGX3D). */
static inline bool
hk_device_tier0_reopt_supported(enum agx_chip chip, bool env_enabled,
                                uint64_t compiler_debug)
{
   return agx_chip_is_admitted(chip) && env_enabled &&
          !(compiler_debug &
            (AGX_DBG_SHADERDB | AGX_DBG_SHADERS | AGX_DBG_NOOPT));
}

/* Allocate size bytes of executable memory. Returns a reference to the chunk
 * BO holding it, with the allocation at *offset; release it with
 * agx_bo_unreference(). */
struct agx_bo *hk_code_alloc(struct hk_device *dev, size_t size,
                             uint32_t *offset);
