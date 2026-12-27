/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Recorded-dependency tracking for Honeykrisp control streams.
 *
 * A command buffer is a list of control streams, each submitted as one
 * render (VDM) or compute (CDM) command. The kernel orders commands through
 * two per-command fields, vdm_barrier and cdm_barrier, each naming a prefix
 * of the respective subqueue that must complete before the command runs
 * (include/drm-uapi/asahi_drm.h, drm_asahi_cmd_header). The value NONE means
 * the command waits on nothing on that subqueue, not even earlier submits.
 *
 * Vulkan orders work through explicit dependencies: pipeline barriers,
 * events, subpass dependencies (which the common render-pass code lowers to
 * pipeline barriers) and semaphores. Every one of them is prefix-shaped: the
 * first synchronization scope of vkCmdPipelineBarrier2 is "all commands
 * earlier in submission order" restricted to the source stages, and the
 * second is "all commands later in submission order" restricted to the
 * destination stages (Vulkan 1.3, 7.6 "Pipeline Barriers"). The kernel's
 * prefix encoding therefore loses nothing against the barrier model on one
 * queue; what it cannot express is stage granularity (a barrier from vertex
 * work into fragment work still waits on and gates whole commands), and it
 * cannot distinguish two commands in the same prefix. Both would need UAPI
 * extensions.
 *
 * This module records, per stream, the latest earlier stream on each
 * subqueue that a recorded dependency orders it after ("cut"), plus which
 * kinds of pre-command-buffer work it must wait on ("prior"). Kinds
 * approximate the Vulkan stage classes at the granularity the hardware has:
 * graphics, compute and transfer. Streams the driver adds on its own
 * (queries, timestamps, events, heap management) carry the implicit orderings
 * Vulkan requires of them; a stream a meta operation records inherits the
 * application dependency it stands in for because it is created under the
 * same recorded state.
 *
 * At submission the cuts become exact prefix indices, cross-command-buffer
 * dependencies are resolved against the other command buffers in the same
 * submission. With EXACT_PRIOR_BARRIERS, dependencies reaching before this
 * submission name exact queue-local hardware ordinals; destination requirements
 * persist across submissions. Older kernels retain the "all earlier submits"
 * representation and existing per-submit requirement lifetime.
 */
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "vulkan/vulkan_core.h"

struct hk_buffer;
struct hk_cmd_buffer;
struct vk_image;
struct list_head;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_queue;

/* Which class of Vulkan pipeline stages a stream's work belongs to. Streams
 * the driver adds for its own bookkeeping are HK_SYNC_ALL: every source scope
 * covers them and they wait as their own semantics require. Streams that only
 * write timestamps are HK_SYNC_STAMP instead.
 */
enum hk_sync_kind {
   HK_SYNC_GFX = 1 << 0,
   HK_SYNC_COMPUTE = 1 << 1,
   HK_SYNC_XFER = 1 << 2,
   HK_SYNC_ALL = HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_XFER,

   /* Destination scopes only, never a stream's kind: graphics work in the
    * fragment and attachment stages alone. A render's fragment half waits on
    * requirements of both graphics classes, its vertex (tiling) half only on
    * HK_SYNC_GFX ones. Every other graphics destination, and every stream
    * kind, counts as HK_SYNC_GFX. */
   HK_SYNC_GFX_FRAG = 1 << 3,

   /* Destination scopes only: pre-rasterization shaders that read images.
    * An image barrier can only order the image's own accesses, and a
    * pre-rasterization stage accesses an image only through a shader that
    * reads one. On G17P and M5, image barriers therefore name this class
    * (and the fragment class) where other dependencies name HK_SYNC_GFX: a
    * render's fragment half always waits on it, its vertex half only once it
    * draws with a pre-rasterization shader that reads images
    * (hk_sync_vertex_images). Other chips never record it. */
   HK_SYNC_GFX_IMG = 1 << 4,

   /* Stream kinds only, never a destination scope: work that can write
    * memory a later pre-rasterization stage reads other than through an
    * image. Graphics work writes such memory only from shaders (storage,
    * atomics), through transform feedback, through attachments that can
    * alias other resources, and in its pre- and post-graphics streams; a
    * render without any of those writes only its attachments, which a later
    * pre-rasterization stage can read only through an image (HK_SYNC_GFX_IMG).
    * Every stream of another kind is counted too. On M5 and G17P a
    * dependency from graphics work to pre-rasterization stages orders a
    * render's vertex half only after the latest such stream on the render
    * subqueue (hk_sync_barrier()). */
   HK_SYNC_GFX_MEM = 1 << 5,

   /* Stream kinds and first scopes only, never named by an application
    * dependency: a command the driver records to carry a timestamp alone, to
    * copy timestamps (hk_sync_write_timestamp()), or to publish post-graphics
    * query availability (hk_flush_oq_pending(),
    * hk_queue_query_available_write()). It writes nothing but query memory,
    * which only query commands, events, and later timestamps observe, so only
    * their first scopes name it (HK_SYNC_QUERY_SCOPE, hk_sync_stamp_scope());
    * a pipeline barrier, even an ALL_COMMANDS one, does not order later work
    * after it. It waits like work of every class (hk_sync_full_kinds()). */
   HK_SYNC_STAMP = 1 << 6,

   /* Stream kinds and first scopes only, never named by an application
    * dependency: a command that resets timestamp queries
    * (hk_CmdResetQueryPool()). Like HK_SYNC_STAMP it writes nothing but
    * query memory, and only later query commands and timestamps are in its
    * second scope (Vulkan 1.4, 17.2: the reset is ordered against the
    * commands that reference the same queries). Unlike a timestamp write it
    * is not in the first scope of another reset: two resets write the same
    * values, so their order does not matter. It waits like work of every
    * class. */
   HK_SYNC_QRESET = 1 << 7,

   /* Stream kinds only, never a destination scope: a VDM transfer render
    * (HK_SYNC_XFER) that also writes memory other than its attachments
    * (HK_SYNC_GFX_MEM). On native AGX3 and M5, narrowing a transfer-source
    * dependency for pre-rasterization work maps HK_SYNC_XFER to this class
    * instead of HK_SYNC_GFX_MEM so a pure COPY -> VERTEX barrier does not
    * wait on unrelated memory-writing graphics renders. */
   HK_SYNC_XFER_MEM = 1 << 8,

   /* Destination scopes only, never a stream's kind: pre-rasterization
    * shaders that read or write external memory (SSBOs, BDA/global memory,
    * texel buffers, images, ray queries, or external writes/XFB). On native
    * AGX3 and M5, a memory or buffer barrier whose destination stages are
    * pre-raster shader stages and whose destination accesses cover only
    * shader memory/image accesses (SHADER_READ / SHADER_STORAGE_READ /
    * SHADER_SAMPLED_READ / SHADER_WRITE / SHADER_STORAGE_WRITE, plus
    * non-pre-raster accesses) names this class (alongside HK_SYNC_GFX_FRAG
    * and HK_SYNC_GFX_IMG) instead of unconditional HK_SYNC_GFX: a render's
    * fragment half always waits on it, while its vertex half waits only once
    * it draws with a pre-rasterization stage that may read/write external
    * memory (hk_sync_vertex_mem()). VBO/IBO/UBO/indirect/execution-only
    * barriers keep unconditional HK_SYNC_GFX. */
   HK_SYNC_GFX_VTX_MEM = 1 << 9,

   /* Destination scopes only, never a stream's kind: pre-rasterization vertex
    * attribute or index buffer reads (VERTEX_ATTRIBUTE_READ / INDEX_READ on
    * VERTEX_INPUT / VERTEX_ATTRIBUTE_INPUT / INDEX_INPUT / ALL_GRAPHICS).
    * A render's vertex half joins this class only once it records an indexed
    * draw, a vertex shader with attribs_read != 0, or a complex/software
    * pre-raster stage (hk_sync_vertex_vb()). */
   HK_SYNC_GFX_VTX_VB = 1 << 10,

   /* Destination scopes only, never a stream's kind: pre-rasterization uniform
    * buffer reads (UNIFORM_READ). A render's vertex half joins this class only
    * once it draws with a pre-rasterization shader that may read a UBO
    * (hk_sync_vertex_ubo()). */
   HK_SYNC_GFX_VTX_UBO = 1 << 11,
};

#define HK_SYNC_NUM_KINDS 12

static inline uint16_t
hk_sync_with_xfer_mem(uint16_t kind, bool is_vdm)
{
   if (is_vdm && (kind & (HK_SYNC_XFER | HK_SYNC_GFX_MEM)) ==
                    (HK_SYNC_XFER | HK_SYNC_GFX_MEM))
      return kind | HK_SYNC_XFER_MEM;
   return kind & ~HK_SYNC_XFER_MEM;
}

/* Every kind a stream can be of: a first scope naming all of them is every
 * earlier stream on a subqueue. */
#define HK_SYNC_STREAM_KINDS (HK_SYNC_ALL | HK_SYNC_STAMP | HK_SYNC_QRESET)

/* The first scope of a query command (reset, result copy, property write):
 * every earlier stream, timestamp carriers included. */
#define HK_SYNC_QUERY_SCOPE HK_SYNC_STREAM_KINDS

/* The first scope of a timestamp query reset: every earlier stream but other
 * timestamp query resets. */
#define HK_SYNC_QRESET_SCOPE (HK_SYNC_STREAM_KINDS & ~HK_SYNC_QRESET)

/* The first scope of a timestamp or event of the given source kinds: an
 * earlier timestamp write is in it unless it is empty (TOP_OF_PIPE). */
static inline uint16_t
hk_sync_stamp_scope(uint16_t src_kinds)
{
   return src_kinds ? src_kinds | HK_SYNC_STAMP : 0;
}

/* The destination classes a stream of the given kinds belongs to: graphics
 * work is in every graphics class (HK_SYNC_GFX_FRAG, HK_SYNC_GFX_IMG,
 * HK_SYNC_GFX_VTX_MEM), and a timestamp stream in every class. A stream waits
 * for the requirements carried in for each of them. */
static inline uint16_t
hk_sync_full_kinds(uint16_t kinds)
{
   if (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      kinds |= HK_SYNC_ALL;
   return kinds & HK_SYNC_GFX
             ? kinds | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG |
                  HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                  HK_SYNC_GFX_VTX_UBO
             : kinds;
}

/* Subqueue index: 0 render (VDM), 1 compute (CDM). */
enum hk_sync_sq {
   HK_SYNC_VDM = 0,
   HK_SYNC_CDM = 1,
};

#define HK_SYNC_NUM_SQ 2

static inline bool
hk_sync_submit_stream_count_fits(const uint64_t sq_count[HK_SYNC_NUM_SQ])
{
   /* Leave room for a leading carrier and a trailing host flush, and for
    * up to two positions per command in submission bookkeeping. */
   const uint64_t max_streams = UINT32_MAX / 2 - 2;
   return sq_count[HK_SYNC_VDM] <= max_streams &&
          sq_count[HK_SYNC_CDM] <= max_streams - sq_count[HK_SYNC_VDM];
}

/* A requirement on one subqueue: the latest stream recorded in this command
 * buffer that must complete first (NULL: none in this command buffer), and
 * the kinds of streams recorded before this command buffer that must
 * complete first.
 */
struct hk_sync_dep {
   struct hk_cs *cut;
   uint16_t prior;
   /* Image bloom for attachment-only VDM->CDM/FRG barriers (0 or UINT64_MAX = all). */
   uint64_t rpack_vdm_img_bloom;
};

static inline void
hk_sync_dep_merge_prior(struct hk_sync_dep *dst, uint16_t prior, uint64_t bloom)
{
   if (prior & HK_SYNC_GFX) {
      if ((dst->prior & HK_SYNC_GFX) && !dst->rpack_vdm_img_bloom)
         dst->rpack_vdm_img_bloom = UINT64_MAX;
      dst->rpack_vdm_img_bloom |= bloom ?: UINT64_MAX;
   }
   dst->prior |= prior;
}

/*
 * Represents a firmware timestamp request.  Handle is a kernel timestamp object
 * handle, not a GEM handle.
 *
 * The kernel/firmware uses the handle/offset_B to write. We use the address to
 * read the results back. We could deduplicate this, but this is convenient.
 */
struct agx_bo;

struct agx_timestamp_req {
   uint64_t addr;
   /* Host-mapped backing BO and base CPU pointer of the timestamp query pool
    * (offset 0 of pool->bo), populated when the slot is 8-byte aligned and
    * in-bounds for host-published timestamp aliasing. Never reference-counted
    * across command buffer lifetime (submit pins pool_bo while in flight). */
   struct agx_bo *pool_bo;
   void *pool_map;
   uint32_t handle;
   uint32_t offset_B;
   /* A VkEvent status word set by the retirement timestamp
    * (hk_sync_stamp_event()), not a timestamp query: it has no address to
    * read, and a reset of the event can clear it before a copy would read it,
    * so it is never the source of a timestamp copy. */
   bool event;
};

/* A timestamp write satisfied by copying an earlier stamp: the query it
 * writes and the stamp it reads. */
struct hk_stamp_copy {
   struct agx_timestamp_req dst;
   struct agx_timestamp_req src;
};

/* Copies one recording waits with before it records them in one launch. */
#define HK_SYNC_STAMP_COPIES 64

/* Back-to-back stamps that get timestamp-only carriers of their own where
 * stamps are host-published, before the rest of the run copies the stamp of
 * the last carrier. Each carrier is one more command for the queue (and the
 * kernel's per-submission command limit); each launch of a batch of copies
 * (HK_SYNC_STAMP_COPIES) may instead wait for its source stamp to be
 * published, so a long run costs one potential hold per copy batch. A small
 * bound that keeps a run's carriers well inside one submission. */
#define HK_SYNC_STAMP_CARRIER_RUN 8

/*
 * Tile hazards. A render pass instance's load, store and resolve operations
 * only affect pixels inside its render area (Vulkan 1.4, "Render Pass Load
 * Operations" / "Render Pass Store Operations"), so two instances that write
 * pixel-disjoint parts of one attachment need no application barrier. The
 * hardware loads and stores whole tiles, however: a tile the render area only
 * partly covers is reloaded from memory and stored back whole. Two instances
 * that share such a tile race when they run concurrently -- the later one can
 * reload the tile before the earlier one stored it and then write the stale
 * pixels back -- and with per-command barriers nothing else orders them.
 *
 * Sparse multiview masks have the same hazard in the layer dimension: BG/EOT
 * reloads and stores every layer below the highest enabled view, preserving
 * inactive layers. A full X/Y area does not make those writes independent.
 * Record every attachment footprint, including complete writes that a later
 * pass may preserve. Order overlapping footprints when either pass preserves
 * pixels or layers. Complete independent writes retain no extra dependency:
 * the kernel runs the fragment work of this queue's renders in order, so the
 * later of two complete writes lands last.
 *
 * That holds between renders only. An empty clear-only instance can be done
 * as a compute fill instead (hk_optimize_empty_vdm()), and nothing orders a
 * compute job against a render but a wait. Such an instance is ordered
 * against every instance it shares a tile with, complete writes included:
 * the footprints of the layers it fills are recorded as preserving
 * (hk_sync_pass_fill()).
 * Footprints use 32x32-pixel cells, the largest tile (agx_select_tile_size); smaller tiles
 * nest inside them, so the test is conservative for every layout.
 *
 * The rule applies within a command buffer at recording, across the command
 * buffers of one submission and against this queue's earlier, possibly still
 * running submissions at submit time. Other queues and other processes are
 * not covered (see the g1fix notes).
 */
#define HK_SYNC_TILE_CELL_LOG2 5
#define HK_SYNC_MAX_PASS_FOOTPRINTS 20
#define HK_SYNC_RECENT_FOOTPRINTS 512

struct hk_sync_footprint {
   /* The hardware preserves pixels or inactive layers outside the API writes,
    * or the write is not a render (a clear done as a compute fill): either
    * way the instance needs an order against every other writer of a tile. */
   bool preserve;
   /* It does so for the area or the layers: a partly covered tile, or layers
    * a sparse view mask skips. A footprint that preserves only because it
    * loads its attachment covers whole tiles of every layer it names. */
   bool partial;
   /* True when [va_start, va_end) covers this attachment plane's complete GPU
    * VA span (data and metadata) with no sparse/external/swapchain/linear/3D
    * aliasing outside it, allowing exact overlap checks for attachment-only
    * barriers. */
   bool va_exact;
   /* True when this attachment has shader-read usage (or ALIAS_BIT), so a
    * narrowed attachment barrier (including a depth/stencil image barrier
    * batched with a pure COLOR_ATTACHMENT_OUTPUT memory barrier) must check
    * earlier renders' read_img_bloom for WAR ordering. */
   bool war_eligible;
   /* True when this attachment's VkImageLayout permits shader image reads
    * (e.g. GENERAL, FEEDBACK_LOOP, LOCAL_READ) without an intervening layout
    * transition, so narrowed COLOR_ATTACHMENT_OUTPUT barriers must check
    * earlier renders' read_img_bloom for WAR ordering. Attachment-optimal
    * layouts (COLOR_ATTACHMENT_OPTIMAL, etc.) cannot legally be sampled
    * without an explicit VkImageMemoryBarrier2 transition. */
   bool shader_read_layout;
   /* Identity of the written image; compared, never dereferenced. */
   const void *image;
   uint32_t level;
   /* Layers [layer0, layer1). */
   uint32_t layer0, layer1;
   /* Inclusive 32x32 cell bounds. */
   int32_t cx0, cx1, cy0, cy1;
   /* Complete attachment plane GPU VA span [va_start, va_end) when va_exact.
    * va_start is always plane->addr so hk_sync_image_bloom(va_start) matches
    * descriptor/barrier blooms. */
   uint64_t va_start, va_end;
   /* Optional exact subresource byte spans (data, and compression metadata
    * when split) from hk_attachment_plane_spans() for same-image overlap
    * checks. When sub_va_end > sub_va_start, footprints_overlap_att() checks
    * exact byte-span intersection instead of level/layer alone. */
   uint64_t sub_va_start, sub_va_end;
   uint64_t meta_va_start, meta_va_end;
};

/* A pass footprint and its first and last attachment-producing streams. */
struct hk_sync_pass_record {
   struct hk_sync_footprint fp;
   struct hk_cs *first, *last;
   /* Precomputed tile_bloom_mask(&fp) for O(1) rejection in
    * hk_sync_pass_footprints_done(). */
   uint64_t tile_bloom;
};

/* A footprint of an earlier submission on this queue and the queue timeline
 * point that submission signals. */
struct hk_sync_recent {
   struct hk_sync_footprint fp;
   uint64_t point;
   enum hk_sync_sq sq;
};

/*
 * G17P transfer writes that nothing orders before graphics work yet.
 *
 * Vulkan does not order a transfer before a later render pass without a
 * dependency, and G17P overlaps the two when there is none. Some
 * applications (and the CTS ray_query null_as cases) clear a resource, name
 * only a non-graphics stage in the following barrier, then use the resource
 * in a draw. Be stricter there, but only where the pass can actually access
 * what the transfer wrote: each transfer recorded outside a pass notes its
 * destination VA range and compute stream, a dependency from the transfer
 * stage into graphics drops the notes, and a render pass begin (attachments)
 * or draw (descriptors, vertex, index and indirect buffers) that may access a
 * noted range orders that stream's prefix before its graphics work. Work that
 * does not touch a noted range keeps the full overlap.
 *
 * Shaders can reach a buffer through its device address, and a transfer
 * whose destination is unknown may write anything: such notes, and writes
 * that no longer fit in the set, match every pass (xfer_any). Only one
 * command buffer is tracked, and aliasing between different resources is
 * covered only where their VA ranges overlap.
 */
#define HK_SYNC_XFER_WRITES 8

struct hk_sync_xfer_write {
   /* GPU VA range [lo, hi) the stream writes. */
   uint64_t lo, hi;
   struct hk_cs *cs;
};

/* The destination of the transfer command being recorded. */
struct hk_sync_xfer_dst {
   uint64_t lo, hi;
   uint64_t img_bloom;
   bool valid;
   bool device_address;
   bool img_bloom_known;
};

#define HK_SYNC_RECENT_VDM_ATT 64

/*
 * Exact attachment lists for renders whose pre-rasterization shaders read
 * images through descriptors the driver cannot enumerate (descriptor buffers,
 * update-after-bind, potentially aliased images: vtx_img_unsafe).
 *
 * A render records every image subresource it can write (written_atts; only
 * meaningful while atts_exact holds and the render writes no other memory,
 * the same completeness att_bloom has), and every subresource it binds as an
 * attachment in an attachment-only layout (excl_atts,
 * hk_pass_merge_layout_excludes_descriptors()). No descriptor may name such a
 * subresource while the render runs, so its pre-rasterization shaders cannot
 * read it. A read-only vertex half (no memory writes, no transform feedback,
 * no software pre-rasterization stage) therefore needs no wait on an earlier
 * render whose written subresources all lie in its excl_atts
 * (hk_sync_atts_covered_by()). Its fragment half keeps every wait, and so do
 * memory, compute and write-after-read dependencies.
 *
 * Images are compared by identity, never dereferenced, as tile-hazard
 * footprints are. Sparse, external, swapchain, AX03, non-OPTIMAL (linear or
 * modifier), multi-planar color and 3D images, as well as resolve targets, never
 * enter excl_atts. Images created with VK_IMAGE_CREATE_ALIAS_BIT enter only
 * when the pass effectively clears or stores the attachment (after masking
 * loadOp under VK_RENDERING_RESUMING_BIT and storeOp under
 * VK_RENDERING_SUSPENDING_BIT). Attachments whose effective loadOp and
 * storeOp are both NONE and sparse multiview passes also never enter
 * excl_atts.
 */
#define HK_SYNC_MAX_ATT_REFS 12

#define HK_SYNC_ATT_COLOR   (1u << 0)
#define HK_SYNC_ATT_DEPTH   (1u << 1)
#define HK_SYNC_ATT_STENCIL (1u << 2)

struct hk_sync_att_ref {
   /* Identity of the image; compared, never dereferenced. */
   const void *image;
   uint16_t level;
   /* Layers [layer0, layer1). */
   uint16_t layer0, layer1;
   uint8_t aspects;
};

struct hk_sync_att_list {
   uint8_t count;
   struct hk_sync_att_ref refs[HK_SYNC_MAX_ATT_REFS];
};

/* Adds a subresource range to list. False if it does not fit: a written list
 * is then inexact, an exclusion list merely loses the entry. */
static inline bool
hk_sync_att_list_add(struct hk_sync_att_list *list, const void *image,
                     uint32_t level, uint32_t layer0, uint32_t layer1,
                     uint8_t aspects)
{
   if (!image || !aspects || layer1 <= layer0 || level > UINT16_MAX ||
       layer1 > UINT16_MAX)
      return false;
   for (uint8_t i = 0; i < list->count; ++i) {
      struct hk_sync_att_ref *r = &list->refs[i];
      if (r->image == image && r->level == level && r->layer0 == layer0 &&
          r->layer1 == layer1) {
         r->aspects |= aspects;
         return true;
      }
   }
   if (list->count >= HK_SYNC_MAX_ATT_REFS)
      return false;
   list->refs[list->count++] = (struct hk_sync_att_ref){
      .image = image,
      .level = (uint16_t)level,
      .layer0 = (uint16_t)layer0,
      .layer1 = (uint16_t)layer1,
      .aspects = aspects,
   };
   return true;
}

static inline bool
hk_sync_att_list_union(struct hk_sync_att_list *dst,
                       const struct hk_sync_att_list *src)
{
   for (uint8_t i = 0; i < src->count; ++i) {
      const struct hk_sync_att_ref *r = &src->refs[i];
      if (!hk_sync_att_list_add(dst, r->image, r->level, r->layer0, r->layer1,
                                r->aspects))
         return false;
   }
   return true;
}

/* Whether every aspect of every layer of ref lies in one entry of list. */
static inline bool
hk_sync_att_ref_covered(const struct hk_sync_att_ref *ref,
                        const struct hk_sync_att_list *list)
{
   uint8_t rem = ref->aspects;
   for (uint8_t j = 0; j < list->count && rem; ++j) {
      const struct hk_sync_att_ref *e = &list->refs[j];
      if (e->image == ref->image && e->level == ref->level &&
          e->layer0 <= ref->layer0 && e->layer1 >= ref->layer1)
         rem &= ~e->aspects;
   }
   return rem == 0;
}

/* Keeps in dst only the entries src covers whole (a subset of the true
 * intersection). Returns whether dst changed. */
static inline bool
hk_sync_att_list_intersect(struct hk_sync_att_list *dst,
                           const struct hk_sync_att_list *src)
{
   uint8_t out = 0;
   for (uint8_t i = 0; i < dst->count; ++i) {
      if (hk_sync_att_ref_covered(&dst->refs[i], src))
         dst->refs[out++] = dst->refs[i];
   }
   const bool changed = out != dst->count;
   dst->count = out;
   return changed;
}

/* Whether excl covers every written subresource. An empty excl covers
 * nothing; an empty written list (a render that writes no attachment) is
 * covered by any non-empty excl. */
static inline bool
hk_sync_atts_covered_by(const struct hk_sync_att_list *written,
                        const struct hk_sync_att_list *excl)
{
   if (!excl->count)
      return false;
   for (uint8_t i = 0; i < written->count; ++i) {
      if (!hk_sync_att_ref_covered(&written->refs[i], excl))
         return false;
   }
   return true;
}

static inline uint64_t
hk_sync_image_bloom(uint64_t key)
{
   if (!key)
      return 0;
   uint64_t h = key;
   h ^= h >> 33;
   h *= UINT64_C(0xff51afd7ed558ccd);
   h ^= h >> 33;
   return UINT64_C(1) << (h & 63);
}

struct hk_sync_vdm_att {
   uint64_t ordinal;
   uint64_t att_bloom;
   /* The render's written_atts are complete (atts_exact, no memory writes). */
   bool atts_exact;
   struct hk_sync_att_list written_atts;
};

/* The resolved fields of one occurrence of a stream in a submission. */
struct hk_sync_resolved {
   uint32_t index;
   uint16_t barrier[HK_SYNC_NUM_SQ];
   uint16_t barrier_ta[HK_SYNC_NUM_SQ];
   uint64_t prior[HK_SYNC_NUM_SQ];
   uint64_t prior_ta[HK_SYNC_NUM_SQ];
   bool ta_split;
};

/* Per-stream state, embedded in hk_cs. */
struct hk_sync_stream {
   /* Recording order. Equal to list order for every pair the tracking
    * compares: a pre-graphics stream takes the number reserved just below
    * its render so it sorts before it, where the list places it. Multiple
    * pre-graphics streams ahead of the same render break ties by pre_seq. */
   uint32_t seq;
   uint32_t pre_seq;
   uint32_t pre_count;

   /* The latest HK_SYNC_GFX_MEM stream on this stream's subqueue recorded
    * before it. */
   struct hk_cs *prev_mem;

   /* Position in the finalized recording's stream list, for simultaneous use. */
   uint32_t submit_slot;

   /* Single-use submission scratch. Simultaneous use keeps this on the queue. */
   struct hk_sync_resolved resolved;

   uint16_t kind;
   /* Render stream had an optimal VK_IMAGE_CREATE_ALIAS_BIT attachment whose
    * memory had no buffer binding at record time. Upgraded to HK_SYNC_GFX_MEM
    * at submit if hk_device::buffer_alias_mem_gen advanced since recording. */
   bool alias_image_render;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];

   /* For a render: what its vertex (tiling) half needs, a subset of dep
    * without the fragment-only requirements (HK_SYNC_GFX_FRAG). Tile
    * hazards stay in it: starting tiling ahead of them corrupts the shared
    * tile. Resolved like dep into barrier_ta/prior_ta; ta_split when they
    * differ from barrier/prior. */
   struct hk_sync_dep dep_ta[HK_SYNC_NUM_SQ];

   /* For a render: it draws with a pre-rasterization shader that reads
    * images, so its vertex half also waits on HK_SYNC_GFX_IMG, as of the
    * dependency epoch vtx_images_epoch. When !vtx_img_unsafe, vtx_img_bloom
    * holds the bloom filter of image plane GPU VAs read by vertex shaders
    * so VDM waits only on renders whose att_bloom intersects it. */
   bool vtx_images;
   bool vtx_img_unsafe;
   /* Pre-rasterization work writes external memory or transform feedback: its
    * vertex half requires full execution ordering against all earlier graphics
    * barriers (HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG), including buffer-only
    * barriers that may protect a write-after-read hazard. */
   bool vtx_exec;
   /* For a render: it draws with a pre-rasterization stage that may read or
    * write external memory (SSBO/BDA/texel-buffer/image/XFB/SW stage), vertex
    * or index buffers (attribs_read != 0 or indexed draw), or UBOs
    * (reads_ubo), so its vertex half joins the corresponding HK_SYNC_GFX_VTX_*
    * classes as of their recorded epochs. */
   bool vtx_mem;
   bool vtx_vb;
   bool vtx_ubo;
   uint16_t dep_ta_img_prior;
   uint16_t dep_ta_cdm_img_prior;
   uint32_t vtx_images_epoch;
   uint32_t vtx_mem_epoch;
   uint32_t vtx_vb_epoch;
   uint32_t vtx_ubo_epoch;
   uint64_t att_bloom;
   uint64_t vtx_img_bloom;
   uint64_t xfer_img_bloom;
   /* For a render: its vertex half takes every HK_SYNC_GFX_IMG wait, never
    * narrowed by excl_atts: set by hk_sync_vertex_images() and
    * hk_sync_vertex_exec() (memory writes, transform feedback, software
    * pre-rasterization stages, or a full wait for another reason). */
   bool vtx_img_full;
   /* Exact attachment lists (see struct hk_sync_att_list): written_atts is
    * complete when atts_exact holds and the stream is no memory writer;
    * excl_atts are the subresources every pass instance of the stream binds
    * in an attachment-only layout. */
   bool atts_exact;
   struct hk_sync_att_list written_atts;
   struct hk_sync_att_list excl_atts;
   /* Bloom of images read by graphics shaders in this render stream (or
    * UINT64_MAX when descriptor buffers, update-after-bind images, or
    * potentially aliased/unsafe images are read), used to preserve WAR
    * execution ordering across narrowed COLOR_ATTACHMENT_OUTPUT barriers. */
   uint64_t read_img_bloom;
   /* Memoized descriptor generation (desc->non_dynbuf_generation + 1, or 0
    * when not yet scanned) whose non-push/non-dynbuf sets have already been
    * folded into read_img_bloom on this render stream, plus the deferred
    * image-barrier generation (cmd->sync.def_img_barrier_gen + 1) already
    * checked against read_img_bloom for fragment-stage draws. */
   uint64_t read_img_desc_gen;
   uint32_t read_img_def_gen;

   /* A layout transition the driver records as work
    * (brl_sync_transition_begin()), or a stream one was merged into: a
    * submission adds to its requirement the requirements earlier command
    * buffers carry into brl_carry, the classes of the transition's first
    * scope (barrier chains), instead of those of the stream's own classes.
    * Its transfer class orders it after earlier transfer work, not after
    * what earlier dependencies ask of later transfer work. */
   bool brl_transition;
   uint16_t brl_carry;
   /* Pre-rasterization helpers in a depth-only render do not access
    * spilled color attachments on behalf of the fragment stages. */
   bool depth_only_pre_gfx;
   /* Pure robust-index repair pre-graphics stream: reads only draw-indirect
    * and index buffers and writes only driver-owned VDM / scratch / heap
    * memory, never attachments or images. Fragment-only (HK_SYNC_GFX_FRAG)
    * and image-only (HK_SYNC_GFX_IMG) dependencies stay on the render itself
    * unless non-robust-index pre-graphics work later enters this stream. */
   bool robust_index_pre_gfx;
   /* Pure GPU indirect-VDM build pre-graphics stream: reads only draw-indirect
    * and count buffers and writes driver-owned VDM / Ioto memory, never
    * attachments or images. Fragment-only (HK_SYNC_GFX_FRAG) and image-only
    * (HK_SYNC_GFX_IMG) dependencies stay on the render itself unless other
    * pre-graphics work later enters this stream. */
   bool indirect_vdm_pre_gfx;
   /* Pre-graphics CDM stream created while no active pre-rasterization stage
    * reads images or writes external memory and the tilebuffer does not spill:
    * HK_SYNC_GFX_IMG is omitted from its carried requirements unless upgraded
    * by hk_sync_vertex_images() / hk_sync_vertex_exec(). */
   bool pre_gfx_no_img_sync;
   /* 1..HK_HEAP_SLOTS when this stream belongs to a geometry-heap slot pass. */
   uint8_t heap_slot;
   /* Pure ring-heap-slot reset post-graphics stream: carries no application
    * work, queries, markers, or timestamps, so barriers do not wait on it and
    * submission can defer it behind disjoint-slot CDM work. */
   bool heap_reset_only;
   /* Render stream whose attachment footprints have exact VA coverage and no
    * non-attachment writes, queries, or events, so a pure
    * COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT memory barrier only
    * orders later renders whose attachments overlap its attachments or read
    * images. */
   bool att_exact;
   /* Watermark deferred from pure color-attachment-only barriers when this
    * render started, applied retroactively if an in-pass query/timestamp
    * requires execution ordering. */
   struct hk_cs *att_barrier_fallback;
   /* Render-start USC cache invalidate bit was cleared in place because an
    * ordered earlier render in this command buffer already invalidated USC
    * with no intervening memory writes or compute streams. */
   bool usc_inval_elided;
   /* Latest intra-CB CDM cut, GFX_MEM VDM cut, prior wait masks, and submit
    * carry-kind masks provably ordered before this VDM stream's fragment (3D)
    * completion, and before its tiling (TA) start (where bit 3 USC invalidate
    * executes). */
   struct hk_cs *frag_cdm_covered;
   struct hk_cs *ta_cdm_covered;
   struct hk_cs *frag_vdm_mem_covered;
   uint16_t frag_prior_covered[HK_SYNC_NUM_SQ];
   uint16_t ta_prior_covered[HK_SYNC_NUM_SQ];
   uint16_t frag_carry_covered;
   uint16_t ta_carry_covered;
   /* A render packet can use several disjoint slots in one VDM stream. */
   uint8_t packed_heap_slots;
   /* Deferred graphics-scoped leading timestamp metadata: recorded when
    * hk_sync_resolve_lead_ts() kept lead_ts on vtx_end (e.g. to preserve
    * cross-CB render-pack eligibility on a LOAD pass or when pre_gfx streams
    * precede the render). Submit-time detachment uses this immutable snapshot
    * to emit a preceding barrier-only CDM carrier and restore dep_ta without
    * mutating the recorded command buffer. Cleared by any later dep_ta edit. */
   bool lead_ts_defer;
   uint16_t lead_ts_prior[HK_SYNC_NUM_SQ];
   uint16_t lead_ts_saved_dep_ta_prior[HK_SYNC_NUM_SQ];
   uint64_t lead_ts_saved_dep_ta_bloom[HK_SYNC_NUM_SQ];
};

/* Heavy geometry render threshold for detaching a graphics-scoped leading
 * timestamp onto a preceding compute carrier so TA can overlap earlier FRAG.
 * Keeps 0-draw clears and small/fullscreen passes on vtx_end without adding a
 * VDM->CDM->VDM hop. */
#define HK_SYNC_LEAD_TS_DETACH_DRAWS 32u

static inline uint16_t
hk_sync_stream_vtx_gates(const struct hk_sync_stream *stream)
{
   return (stream->vtx_mem ? HK_SYNC_GFX_VTX_MEM : 0) |
          (stream->vtx_vb ? HK_SYNC_GFX_VTX_VB : 0) |
          (stream->vtx_ubo ? HK_SYNC_GFX_VTX_UBO : 0);
}

static inline uint16_t
hk_sync_stream_carry(const struct hk_sync_stream *stream, uint16_t kind)
{
   if (stream->brl_transition)
      return stream->brl_carry;

   uint16_t carry = hk_sync_full_kinds(kind);
   if (stream->depth_only_pre_gfx)
      carry &= ~HK_SYNC_GFX_FRAG;
   if (stream->robust_index_pre_gfx || stream->indirect_vdm_pre_gfx)
      carry &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   if (stream->pre_gfx_no_img_sync)
      carry &= ~HK_SYNC_GFX_IMG;
   return carry;
}

#define HK_HEAP_SLOTS 8u

static inline uint8_t
hk_sync_heap_slots(const struct hk_sync_stream *sync)
{
   return sync->packed_heap_slots |
          (sync->heap_slot ? (1u << (sync->heap_slot - 1)) : 0);
}

#define HK_SYNC_FRAG_IMG_BARRIERS 16

struct hk_sync_frag_img_barrier {
   struct hk_cs *vdm_cut;
   uint64_t img_bloom;
   bool vtx_img;
};

#define HK_SYNC_CDM_RO_IMG_BARRIERS 16

#define HK_SYNC_CDM_RO_STAGE_FRAG (1u << 0)
#define HK_SYNC_CDM_RO_STAGE_VTX  (1u << 1)
#define HK_SYNC_CDM_RO_STAGE_ALL  (HK_SYNC_CDM_RO_STAGE_FRAG | HK_SYNC_CDM_RO_STAGE_VTX)

struct hk_sync_cdm_ro_img_barrier {
   struct hk_cs *cdm_cut;
   uint64_t img_bloom;
   /* Exact non-aliased single-plane GPU VA when this slot tracks one image,
    * or 0 when multiple images collided/coalesced into this slot. */
   uint64_t img_va;
   uint16_t cdm_prior;
   uint8_t pending_stages;
};

/* Per-command-buffer state. */
struct hk_sync_state {
   uint32_t next_seq;

   /* Latest stream of each kind on each subqueue, and the latest stream of
    * any kind. */
   struct hk_cs *last[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   struct hk_cs *last_any[HK_SYNC_NUM_SQ];

   /* What the next stream of each kind must wait on. Monotonic: a barrier's
    * second scope covers every later command. This is also the command
    * buffer's tail requirement, applied to later command buffers of the same
    * submission at queue submit. */
   struct hk_sync_dep req[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];

   /* A self-dependency has both scopes inside the current pass instance.
    * Software graphics stages execute on CDM, so it must order those streams
    * too, without becoming a requirement on work after the pass.
    * pass_req_mask tracks which kinds in pass_req[] are non-zero. */
   struct hk_sync_dep pass_req[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   uint16_t pass_req_mask;
   uint32_t pass_start_seq;

   /* Union of image-barrier blooms that raised req[HK_SYNC_GFX_IMG][CDM] (and
    * pass_req[HK_SYNC_GFX_IMG][CDM]). Zero if none, UINT64_MAX if unclassified
    * or unsafe. Used by hk_sync_vertex_images_bloom() to avoid stalling TA on
    * compute/transfer image barriers targeting disjoint images. */
   uint64_t cdm_img_bloom;
   uint64_t pass_cdm_img_bloom;

   /* Dependencies added to every stream created while set. Used for the
    * driver's own passes that continue a render (resolves). */
   struct hk_sync_dep internal[HK_SYNC_NUM_SQ];
   bool internal_active;

   /* Render pass instance bookkeeping. */
   bool in_pass;
   bool resume_pending;
   bool heap_pass;
   struct hk_cs *pass_vdm;
   struct hk_cs *in_pass_marker_cs;

   /* The open general compute stream must be re-validated against the
    * requirements before it receives more work. */
   bool cs_check_pending;

   /* Incremented by every operation that changes recorded dependencies or
    * stream bookkeeping. A reader that cached a decision about the tracked
    * state compares it to know whether anything happened since. */
   uint32_t epoch;

   /* A meta helper selected an exact stream; do not replace it. */
   bool pin_cs;

   /* Kind for streams created now. 0 infers from the recording context. */
   uint16_t kind_override;
   bool oq_single_render_post_gfx;
   bool heap_reset_recording;

   /* Depth of transfer entry points on the stack. */
   uint16_t xfer_depth;

   /* G17P transfer writes not yet ordered before graphics (see
    * hk_sync_xfer_write): the destination of the transfer being recorded,
    * the count of noted writes (stored in xfer_writes[] at the tail), and the
    * latest stream with a write any graphics work may access. xfer_version
    * changes whenever the notes do. */
   struct hk_sync_xfer_dst xfer_dst;
   uint8_t xfer_write_count;
   struct hk_cs *xfer_any;
   /* Bounding VA range [xfer_min_lo, xfer_max_hi) across xfer_writes[] (0..0
    * when xfer_write_count == 0) and the latest stream across all pending
    * transfer writes (both xfer_writes[] and xfer_any). */
   uint64_t xfer_min_lo;
   uint64_t xfer_max_hi;
   struct hk_cs *xfer_latest_cs;
   uint32_t xfer_version;

   /* Draw-state slices the last draw-time check found no noted write in:
    * each slice stays valid independently while xfer_version and that
    * slice's resource identity are unchanged (hk_cmd_draw.c). */
   struct {
      uint32_t desc_version;
      uint32_t vb_version;
      uint32_t index_version;
      bool desc_valid;
      bool vb_valid;
      bool index_valid;
      uint64_t descriptors;
      uint64_t vertex_buffers;
      uint64_t index_addr;
      uint64_t index_range;
   } xfer_clean;

   /* A top-of-pipe timestamp waiting for the next stream to carry it as its
    * start timestamp. pending_start_ts_unordered marks a leading stamp on a
    * chip whose start stamps latch before barriers resolve (G17P, M5):
    * queue submission keeps it on the command's start when nothing precedes
    * it, and otherwise moves it to an ordered end-stamp carrier. */
   struct agx_timestamp_req pending_start_ts;
   bool pending_start_ts_unordered;

   /* On chips whose start stamps latch before barriers resolve: a
    * timestamp recorded before any stream of the command buffer, waiting for
    * a first render stream to carry it on its vertex end stamp (vtx_end),
    * which is latched after the render's barriers and remains distinct from
    * fragment end (end). That render waits for lead_scope, the kinds of the
    * stamp's first scope as hk_sync_src_dep() takes them: the resets of
    * timestamp queries alone for a top-of-pipe stamp, whose first scope is
    * empty; the earlier work of its stages and the earlier timestamps for
    * any other. A compute stream has no separate start-side end stamp, so
    * opening one first flushes lead_ts into a preceding timestamp-only
    * carrier (hk_sync_flush_lead_timestamp()). */
   struct agx_timestamp_req lead_ts;
   uint16_t lead_scope;
   /* A first render stream that took a graphics-scoped leading timestamp
    * (lead_scope & HK_SYNC_GFX): its vertex-half wait is deferred until the
    * render closes (hk_sync_resolve_lead_ts()), when a heavy geometry render
    * detaches lead_ts onto a preceding timestamp-only compute carrier so TA
    * can overlap earlier fragment work while FRAG remains ordered after it. */
   struct hk_cs *lead_ts_vdm;
   struct hk_sync_dep lead_ts_dep[HK_SYNC_NUM_SQ];
   bool has_unordered_start_ts;
   bool has_gpu_query_reset;

   /* Recording the commands of an acceleration-structure build
    * (hk_sync_barrier()). */
   bool as_build;
   /* The compute stream the latest acceleration-structure build ended in,
    * and its launch count then (hk_sync_note_as_build_end()). */
   struct hk_cs *as_build_end_cs;
   uint32_t as_build_end_cmds;

   /* Timestamps written as copies of an earlier end stamp
    * (hk_sync_write_timestamp()), and the latest stream on each subqueue
    * whose stamp they read. Entries live in stamp_copies[] at the tail,
    * bounded by stamp_copy_count. */
   uint8_t stamp_copy_count;
   /* A later timestamp was placed on a stream without flushing the pending
    * copies first (for example inside a render pass, or on a pass-merge
    * candidate). Converting those pending copies into post-stream carriers
    * could then latch them after that later timestamp, so they must stay
    * value copies of their sources. */
   bool stamp_copy_must_copy;
   /* True if any control stream in this command buffer carries host-published
    * end-timestamp aliases (hk_cs::timestamp.end_aliases_inline /
    * timestamp_end_aliases). Fast guard for reset/copy/event hazard checks. */
   bool has_end_aliases;
   struct hk_cs *stamp_copy_after[HK_SYNC_NUM_SQ];

   /* Source kinds of the host-availability dependencies recorded and not yet
    * flushed (hk_sync_defer_host_flush()). Submission flushes them once,
    * after this submission's work (hk_sync_host_flush_prefix()). */
   uint16_t host_flush_kinds;

   /* Tile hazards: attachment footprints of the open pass instance (stored in
    * pass_fp[] at the tail, bounded by pass_fp_count) and the latest earlier
    * render stream it shares a tile with. The command buffer keeps the
    * recorded instances (hk_cmd_buffer::sync_pass_records). */
   uint8_t pass_fp_count;
   bool pass_fp_exact;
   struct hk_cs *pass_tile_wait[HK_SYNC_NUM_SQ];
   /* The latest earlier render that only the fragment half waits for: it
    * shares only whole tiles with the instance, which loads them
    * (hk_sync_queue::load_hazard_frag). */
   struct hk_cs *pass_tile_wait_frag;
   /* Latest earlier VDM render whose attachment overlaps this pass instance
    * across a deferred COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT
    * memory barrier. */
   struct hk_cs *pass_att_wait;
   /* Latest intra-CB VDM render covered only by attachment-only memory or
    * image barriers (COLOR_ATTACHMENT_OUTPUT / EARLY_FRAGMENT_TESTS /
    * LATE_FRAGMENT_TESTS), resolved against exact attachment overlap on later
    * renders and folded into req[HK_SYNC_GFX_FRAG][VDM] on non-attachment
    * barriers, timestamps, events, and command buffer end. */
   struct hk_cs *att_barrier_vdm;
   /* Bounded deferred table for non-aliasing attachment -> shader-read
    * (FRAGMENT_SHADER, optionally also pre-rasterization HK_SYNC_GFX_IMG)
    * image barriers. Entries stay deferred until a draw's read_img_bloom or
    * vertex image bloom matches (hk_sync_frag_images() /
    * hk_sync_vertex_images*()), a meta/out-of-pass render runs, the table
    * overflows, or hk_sync_fold_att_barrier() folds them. att_barrier_vdm
    * always dominates frag_img_barrier_max_vdm and
    * frag_img_barrier_vtx_max_vdm. */
   uint8_t frag_img_barrier_count;
   uint64_t frag_img_barrier_bloom;
   struct hk_cs *frag_img_barrier_max_vdm;
   struct hk_cs *frag_img_barrier_vtx_max_vdm;
   /* Monotonic generation incremented whenever frag_img_barriers[] or
    * cdm_ro_img_barriers[] changes, for O(1) draw-time memoization. */
   uint32_t def_img_barrier_gen;
   /* Bounded deferred table for compute-write -> read-only layout transitions
    * whose dstStageMask omits graphics stages. Entries stay deferred until a
    * draw's read_img_bloom or vertex image bloom matches
    * (hk_sync_frag_images() / hk_sync_vertex_images*()), a meta/out-of-pass
    * render runs, a later barrier covers their pending stages or transitions
    * the image out of read-only layout, the table overflows, or
    * hk_sync_fold_cdm_ro_img_barriers() folds them at command-buffer end. */
   uint8_t cdm_ro_img_barrier_count;
   uint8_t cdm_ro_img_barrier_frag_count;
   uint8_t cdm_ro_img_barrier_vtx_count;
   uint16_t cdm_ro_img_barrier_prior;
   uint16_t cdm_ro_img_barrier_frag_prior;
   uint16_t cdm_ro_img_barrier_vtx_prior;
   uint64_t cdm_ro_img_barrier_bloom;
   uint64_t cdm_ro_img_barrier_frag_bloom;
   uint64_t cdm_ro_img_barrier_vtx_bloom;
   struct hk_cs *cdm_ro_img_barrier_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_frag_max_cdm;
   struct hk_cs *cdm_ro_img_barrier_vtx_max_cdm;
   /* Bloom of images transitioned via a VkImageMemoryBarrier2 whose own
    * stages did not force an unnarrowed GFX -> GFX_FRAG VDM wait (e.g.,
    * srcStageMask = NONE or attachment-only paired with a color-attachment
    * memory barrier), so narrowed attachment barriers still check WAR
    * against read_img_bloom for those images even in attachment-optimal
    * layouts. */
   uint64_t att_transition_bloom;
   /* Latest VDM stream present when att_transition_bloom was last populated.
    * Layout transitions only order WAR against renders at or before this
    * watermark (rec->last->sync.seq <= att_transition_vdm->sync.seq); renders
    * recorded after the transition cannot be ordered before it. */
   struct hk_cs *att_transition_vdm;
   /* Watermark of the latest graphics VDM stream whose writes or footprints
    * are not att_exact (HK_SYNC_GFX_MEM, inexact footprint, out-of-pass VDM,
    * in-pass query, or folded resolve), for O(1) must_vdm resolution. */
   struct hk_cs *last_non_exact_gfx_vdm;
   /* Latest intra-CB VDM render that executed a render-start USC cache
    * invalidate with no intervening compute stream, HK_SYNC_GFX_MEM write,
    * host-source barrier, or event since. */
   struct hk_cs *usc_inval_vdm;
   /* True if any VDM render in this command buffer elided its render-start
    * USC cache invalidate. */
   bool has_usc_inval_elided;
   /* Attachment producers, including a compute replacement of a clear. */
   struct hk_cs *pass_tile_first, *pass_tile_last;
   /* The last attachment producer of a suspended pass instance, which the
    * resuming instance continues from. */
   struct hk_cs *suspended_last;

   /* Layout transitions the driver performs as work (brl_sync_transition_*):
    * the requirement of the transition being recorded, whether its streams
    * are being recorded, next_seq when they started, and the latest stream
    * of any such transition on each subqueue. brl_transition_carry is
    * hk_sync_stream::brl_carry for its streams. */
   struct hk_sync_dep brl_transition_dep[HK_SYNC_NUM_SQ];
   uint16_t brl_transition_carry;
   bool brl_transition_active;
   uint32_t brl_transition_seq;
   struct hk_cs *brl_transition_last[HK_SYNC_NUM_SQ];

   /* The event wait being recorded (brl_sync_event_poll()): its latest poll
    * stream. */
   struct hk_cs *brl_event_poll;
   /* Per-slot geometry heap tracking (1..HK_HEAP_SLOTS, 0 = none). */
   uint8_t pass_heap_slot;
   struct hk_cs *pass_heap_last[HK_SYNC_NUM_SQ];
   struct hk_cs *last_heap_slot[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];

   /* Snapshot of hk_device::buffer_alias_mem_gen taken before the first
    * alias-image-only render in this command buffer was exempted from
    * HK_SYNC_GFX_MEM. */
   bool has_alias_image_render;
   uint32_t buffer_alias_mem_gen;

   /* Snapshot of hk_device::image_va_alias_gen taken before the first
    * non-overlapping ALIAS_BIT image got an exact att_bloom / vtx_img_bloom
    * in this command buffer. If image_va_alias_gen advances before submit,
    * submit-time resolution degrades all bloom narrowing in this CB to
    * UINT64_MAX. */
   bool used_alias_att_bloom;
   uint64_t alias_att_bloom_gen;

   /* Count-guarded tail arrays skipped by hk_sync_reset(): every entry is
    * overwritten via a full struct assignment before its count advances, and
    * every reader stays below *_count. */
   struct hk_stamp_copy stamp_copies[HK_SYNC_STAMP_COPIES];
   struct hk_sync_footprint pass_fp[HK_SYNC_MAX_PASS_FOOTPRINTS];
   struct hk_sync_xfer_write xfer_writes[HK_SYNC_XFER_WRITES];
   struct hk_sync_frag_img_barrier frag_img_barriers[HK_SYNC_FRAG_IMG_BARRIERS];
   struct hk_sync_cdm_ro_img_barrier
      cdm_ro_img_barriers[HK_SYNC_CDM_RO_IMG_BARRIERS];
};

#define HK_SYNC_RETIRED_RING 64

struct hk_sync_retired {
   uint64_t point;
   uint64_t ord[HK_SYNC_NUM_SQ];
};

struct hk_sync_queue_undo;

/* Per-queue state: kinds of streams ever submitted on each subqueue. A
 * dependency on earlier submits of a kind that never ran is no dependency.
 *
 * All scalar fields precede `undo` so submission rollback snapshots only the
 * compact scalar prefix and logs individual writes to the three tail ring
 * buffers instead of copying the entire ~19 KiB struct on every submit. */
struct hk_sync_queue {
   uint16_t ever[HK_SYNC_NUM_SQ];
   uint8_t heap_slot_ever[HK_SYNC_NUM_SQ];
   bool exact_prior;
   /* G13/G14 retain upstream's order after both preceding engine prefixes. */
   bool serialize;
   /* Serialized queue that still records dependencies so a render whose
    * vertex half depends on no earlier render can order only its fragment
    * half after the serialized prefix. */
   bool stage_overlap;
   /* Union of image-barrier blooms carried by tail[HK_SYNC_GFX_IMG][CDM];
    * cleared when that tail retires. */
   uint64_t tail_cdm_img_bloom;
   bool recent_non_monotonic;
   /* Complete writes need no preservation query against other complete
    * writes, including entries evicted from the bounded ring: only a
    * preserving footprint shares a tile (footprints_share_tile()). Retain
    * all writes for a future partial-tile or sparse-layer pass. Always set
    * by hk_queue_create(); tests clear it to cover the conservative path.
    */
   bool precise_tile_evictions;
   /* A single command buffer already owns the complete footprint list. */
   bool direct_single_footprints;
   /* The kernel runs a render's fragment work after the previous render's on
    * this queue, partial renders included, so a render that only loads whole
    * tiles an earlier render stores waits for it in its fragment half alone
    * (hk_sync.h, tile hazards). */
   bool load_hazard_frag;

   uint32_t recent_next, recent_count;
   uint32_t recent_vdm_att_next, recent_vdm_att_count;
   uint32_t retired_next, retired_count;

   uint64_t submitted[HK_SYNC_NUM_SQ];
   /* Exact priors: every command of the submission being resolved waits
    * through these ordinals (same-queue semaphore waits, hk_gpu_waits.h).
    * Set by the submitter around hk_sync_resolve_submit_ex() and
    * hk_sync_host_flush_prefix(), zero otherwise. */
   uint64_t wait_floor[HK_SYNC_NUM_SQ];
   uint64_t last_absolute[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   uint64_t tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   uint64_t last_heap_slot[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];
   /* G17P: the largest whole render prefix of a render submitted without
    * DRM_ASAHI_RENDER_FRAGMENT_BARRIERS (hk_drm_g17p_tiling_ordered()). */
   uint64_t ta_cover;
   uint64_t recent_max, evicted;
   /* The latest points of dropped render-subqueue footprints, of dropped
    * partial-tile ones among them, and of dropped compute-subqueue ones
    * (recent_conflict()). evicted is the largest of evicted_vdm and
    * evicted_cdm. */
   uint64_t evicted_vdm, evicted_vdm_partial, evicted_cdm;
   uint64_t recent_last_point;
   uint64_t last_preserve, evicted_preserve;
   uint64_t recent_vdm_att_evicted;
   uint64_t retired_ord[HK_SYNC_NUM_SQ];
   uint64_t retired_checked_completed;

   /* Active per-submit undo log while hk_sync_resolve_submit_ex() mutates
    * the tail rings below; NULL at all other times. */
   struct hk_sync_queue_undo *undo;

   /* Tile hazards across submissions: a ring of the footprints recently
    * submitted on this queue. An entry is live until the queue timeline
    * reaches its point. `evicted` is the latest point of an entry the ring
    * dropped, which keeps the check conservative while that point is live. */
   struct hk_sync_recent recent[HK_SYNC_RECENT_FOOTPRINTS];
   /* Recent VDM renders' attachment blooms for exact-image HK_SYNC_GFX_IMG
    * narrowing across submissions. */
   struct hk_sync_vdm_att recent_vdm_att[HK_SYNC_RECENT_VDM_ATT];
   /* Retired-ordinal map for exact priors: each entry pairs a queue timeline
    * point with the submitted VDM/CDM ordinals through that submission. Once
    * `completed >= point`, every ordinal up to `ord[sq]` has retired and can
    * be pruned to 0. */
   struct hk_sync_retired retired[HK_SYNC_RETIRED_RING];
};

static_assert(
   offsetof(struct hk_sync_queue, undo) +
         sizeof(((struct hk_sync_queue *)0)->undo) ==
      offsetof(struct hk_sync_queue, recent) &&
   offsetof(struct hk_sync_queue, recent) +
         sizeof(((struct hk_sync_queue *)0)->recent) ==
      offsetof(struct hk_sync_queue, recent_vdm_att) &&
   offsetof(struct hk_sync_queue, recent_vdm_att) +
         sizeof(((struct hk_sync_queue *)0)->recent_vdm_att) ==
      offsetof(struct hk_sync_queue, retired) &&
   offsetof(struct hk_sync_queue, retired) +
         sizeof(((struct hk_sync_queue *)0)->retired) ==
      sizeof(struct hk_sync_queue),
   "hk_sync_queue tail must contain only the logged ring buffers");

#define HK_SYNC_UNDO_RECENT_INLINE 32
#define HK_SYNC_UNDO_VDM_ATT_INLINE 32
#define HK_SYNC_UNDO_RETIRED_INLINE 4

struct hk_sync_undo_recent {
   uint16_t idx;
   struct hk_sync_recent val;
};

struct hk_sync_undo_vdm_att {
   uint8_t idx;
   struct hk_sync_vdm_att val;
};

struct hk_sync_undo_retired {
   uint8_t idx;
   struct hk_sync_retired val;
};

/* Per-queue rollback record for submissions the kernel may refuse without
 * touching outputs (DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED). Common
 * submissions snapshot only the scalar prefix and log the few ring slots
 * mutated during hk_sync_resolve_submit_ex(); giant submissions lazily
 * reconstruct a full-ring backup in the embedded fallback buffers without
 * allocating. */
struct hk_sync_queue_undo {
   /* Rounded up to whole uint64_t slots so ABIs where alignof(uint64_t) == 4
    * (e.g. 32-bit x86 FEX guest builds) still cover the entire scalar prefix
    * when offsetof(struct hk_sync_queue, undo) is 4 mod 8. */
   uint64_t scalars[(offsetof(struct hk_sync_queue, undo) +
                     sizeof(uint64_t) - 1) /
                    sizeof(uint64_t)];

   uint8_t recent_count;
   uint8_t vdm_att_count;
   uint8_t retired_count;
   bool recent_full_saved;
   bool vdm_att_full_saved;
   bool retired_full_saved;

   struct hk_sync_undo_recent recent_saved[HK_SYNC_UNDO_RECENT_INLINE];
   struct hk_sync_undo_vdm_att vdm_att_saved[HK_SYNC_UNDO_VDM_ATT_INLINE];
   struct hk_sync_undo_retired retired_saved[HK_SYNC_UNDO_RETIRED_INLINE];

   struct hk_sync_recent recent_full[HK_SYNC_RECENT_FOOTPRINTS];
   struct hk_sync_vdm_att vdm_att_full[HK_SYNC_RECENT_VDM_ATT];
   struct hk_sync_retired retired_full[HK_SYNC_RETIRED_RING];
};

static_assert(sizeof(((struct hk_sync_queue_undo *)0)->scalars) >=
                 offsetof(struct hk_sync_queue, undo),
              "hk_sync_queue_undo scalar buffer must cover the scalar prefix");

static inline void
hk_sync_queue_undo_begin(struct hk_sync_queue *q, struct hk_sync_queue_undo *u)
{
   assert(!q->undo);
   memcpy(u->scalars, q, offsetof(struct hk_sync_queue, undo));
   u->recent_count = 0;
   u->vdm_att_count = 0;
   u->retired_count = 0;
   u->recent_full_saved = false;
   u->vdm_att_full_saved = false;
   u->retired_full_saved = false;
   q->undo = u;
}

static inline void
hk_sync_queue_undo_end(struct hk_sync_queue *q)
{
   q->undo = NULL;
}

void hk_sync_queue_undo_rollback(struct hk_sync_queue *q,
                                 const struct hk_sync_queue_undo *u);

void hk_sync_reset(struct hk_cmd_buffer *cmd);

/* Stage masks to stream kinds, for a first synchronization scope. */
uint16_t hk_sync_kinds_src(VkPipelineStageFlags2 stages);
/* And for a second synchronization scope. */
uint16_t hk_sync_kinds_dst(VkPipelineStageFlags2 stages);

/* Adds the scopes of one image barrier to src and dst, as
 * hk_sync_dependency_kinds() counts them. */
void brl_sync_image_barrier_kinds(const VkImageMemoryBarrier2 *barrier,
                                  bool image_class, uint16_t *src,
                                  uint16_t *dst);

/*
 * Layout transitions the driver performs as work. Vulkan orders an image
 * layout transition after the first synchronization scope of its barrier and
 * before the second (Vulkan 1.4, 7.7.4 "Image Layout Transitions"), and in
 * submission order with every other layout transition on the queue. A
 * transition the driver records as streams (brl_discard_init_record()) follows
 * exactly that:
 *
 *    brl_sync_transition_kinds()   for each image barrier it performs
 *    brl_sync_transition_prepare() before the dependency's hk_sync_barrier(),
 *                                  so other barriers of the dependency do not
 *                                  widen the first scope
 *    brl_sync_transition_begin()   streams created from here on wait on that
 *                                  requirement alone, not on what the recorded
 *                                  dependencies ask of transfer-class work,
 *                                  in this command buffer or, at submission,
 *                                  in earlier ones (hk_sync_stream::brl_carry)
 *    brl_sync_transition_end()     later work of the second scope waits on the
 *                                  transition's streams, nothing else does
 *
 * The streams are of the transfer class, so a later first scope naming the
 * transfer stages also covers them.
 */

/* Adds the scopes one image barrier gives the transition it performs. A queue
 * family acquire ignores its source stages unless the dependency has
 * VK_DEPENDENCY_QUEUE_FAMILY_OWNERSHIP_TRANSFER_USE_ALL_STAGES_BIT_KHR: the
 * release and the semaphore between them order it. An automatic layout
 * transition of a render pass (render_pass: the common runtime's
 * runtime_rp_barrier) is ordered by the subpass dependencies, which arrive as
 * the dependency's memory barriers while the image barrier names no source
 * stage; their scopes are added too. */
void brl_sync_transition_kinds(const VkDependencyInfo *info,
                               const VkImageMemoryBarrier2 *barrier,
                               bool image_class, bool acquire,
                               bool render_pass, uint16_t *src, uint16_t *dst);

/* The event wait being recorded: transitions it performs also follow its poll
 * stream cs (G17P, hk_event_wait_polls()). brl_sync_event_done() ends the
 * wait. */
void brl_sync_event_poll(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void brl_sync_event_done(struct hk_cmd_buffer *cmd);

void brl_sync_transition_prepare(struct hk_cmd_buffer *cmd, uint16_t src_kinds);
void brl_sync_transition_begin(struct hk_cmd_buffer *cmd);
void brl_sync_transition_end(struct hk_cmd_buffer *cmd, uint16_t dst_kinds);

/* Union of the scopes of every barrier in a dependency. With image_class,
 * an image barrier whose second scope names graphics work names
 * HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG instead of HK_SYNC_GFX. */
void hk_sync_dependency_kinds(const VkDependencyInfo *info, bool image_class,
                              uint16_t *src, uint16_t *dst);

/* Whether a dependency performs a device-to-host memory domain operation: a
 * barrier names a host access, or MEMORY_READ or MEMORY_WRITE with the host
 * stage in its destination scope. */
bool hk_sync_dependency_has_host_access(const VkDependencyInfo *info);

/* The first synchronization scopes, as kinds, of the barriers of a dependency
 * that perform a device-to-host domain operation. Zero when none does, or
 * when their first scopes hold no device work. */
uint16_t hk_sync_host_flush_kinds(const VkDependencyInfo *info);

/* Defer the host availability a dependency asks for to the submission:
 * nothing is recorded, so a barrier-only command buffer stays without
 * streams. */
void hk_sync_defer_host_flush(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info);

/* The host availability a pipeline barrier asks for: the open compute stream
 * to record the memory-scoped flush in, when that stream holds work and
 * already follows the dependency's first scope (it then also waits for what
 * that scope names), or NULL, with the flush deferred to the submission
 * (hk_sync_defer_host_flush()) or none needed. */
struct hk_cs *hk_sync_host_flush(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info);

/* Take the deferred host-availability kinds, for an operation the host can
 * observe before the submission completes (an event write). */
uint16_t hk_sync_take_host_flush(struct hk_cmd_buffer *cmd);

/* Record an execution dependency: all earlier streams of the source kinds
 * complete before any later stream of the destination kinds starts. */
void hk_sync_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                     uint16_t dst_kinds);
void hk_sync_note_buffer_bind(struct hk_device *dev,
                              struct hk_device_memory *mem,
                              VkBufferUsageFlags2 usage);
void hk_sync_note_buffer_va_bind(struct hk_device *dev,
                                 struct hk_buffer *buffer,
                                 struct hk_device_memory *mem,
                                 uint64_t offset);
void hk_sync_note_buffer_destroy(struct hk_device *dev,
                                 struct hk_buffer *buffer);
void hk_sync_note_memory_va_alias_all(struct hk_device *dev,
                                      struct hk_device_memory *mem);
void hk_sync_note_image_bind(struct hk_device *dev, struct hk_image *image,
                             struct hk_device_memory *mem);
void hk_sync_note_image_destroy(struct hk_device *dev, struct hk_image *image);
void hk_sync_note_memory_free(struct hk_device *dev,
                              struct hk_device_memory *mem);
bool hk_image_attachment_reaches_memory(const struct hk_image *image,
                                        bool *alias_image_out);
uint64_t hk_image_att_bloom(const struct vk_image *image);
uint64_t hk_image_att_bloom_cmd(struct hk_cmd_buffer *cmd,
                                const struct vk_image *image);
void hk_sync_note_alias_att_bloom(struct hk_cmd_buffer *cmd,
                                  uint64_t alias_gen);
void hk_sync_pipeline_barrier_info(struct hk_cmd_buffer *cmd,
                                   const VkDependencyInfo *info,
                                   bool image_class);
void hk_sync_pass_pipeline_barrier(struct hk_cmd_buffer *cmd,
                                   const VkDependencyInfo *info,
                                   bool image_class);
void hk_sync_pass_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                          uint16_t dst_kinds);

/* The requirement that "all earlier streams of these kinds complete", for
 * the stream self when it is one the requirement will be applied to (it is
 * then every stream before self), or for a stream still to be created. */
void hk_sync_src_dep(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                     struct hk_cs *self, struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

/* A compute stream for a query command, ordered after earlier query work. */
struct hk_cs *hk_query_command_cs(struct hk_cmd_buffer *cmd);

/* The render stream draws with a pre-rasterization shader that reads images:
 * its vertex half joins the image-barrier requirements (HK_SYNC_GFX_IMG). */
void hk_sync_vertex_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_exec(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_images_bloom(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint64_t bloom);
/* The render stream draws with a hardware vertex shader that reads images
 * through descriptors the driver cannot enumerate and writes no memory: like
 * hk_sync_vertex_images(), except that the vertex half skips earlier renders
 * whose written attachments cs binds in attachment-only layouts
 * (struct hk_sync_att_list). Falls back to hk_sync_vertex_images() when that
 * proof is unavailable. */
void hk_sync_vertex_images_readonly(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs);
void hk_sync_atts_from_info(const VkRenderingInfo *info, uint32_t layers,
                            struct hk_sync_att_list *written,
                            struct hk_sync_att_list *excl, bool *exact);
/* The render stream draws with a pre-rasterization stage that may read or
 * write external memory, read vertex/index buffers, or read UBOs: its vertex
 * half joins the corresponding HK_SYNC_GFX_VTX_* class. */
void hk_sync_vertex_mem(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_vb(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_vertex_ubo(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_note_memory_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_restore_usc_inval(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_invalidate_usc_anchor(struct hk_cmd_buffer *cmd);
bool hk_sync_post_gfx_precedes_src(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *post_gfx, uint16_t scope);
void hk_sync_note_marker_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                uint16_t src_kinds);
struct hk_cs *hk_sync_get_marker_cs(struct hk_cmd_buffer *cmd,
                                    uint16_t src_kinds);
void hk_sync_inherit_stream(struct hk_cmd_buffer *cmd, struct hk_cs *dst,
                            struct hk_cs *src);

/* Every later stream of the given kinds waits on cs. */
void hk_sync_after_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          uint16_t dst_kinds);

/* Make an already-created pre-graphics stream wait on all prior requirements
 * strictly before it (used when lazy storage decompression appends to an
 * existing pre_gfx stream). */
void hk_sync_pre_gfx_wait_all(struct hk_cmd_buffer *cmd, struct hk_cs *pre_gfx);

/* Hooks from the control-stream machinery. */
void hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_cs **slot, bool compute);
void hk_sync_check_cs(struct hk_cmd_buffer *cmd);

/* Stage class of work entering the open general compute stream. Keep this
 * equivalent to stream_kind() for &cmd->current_cs.cs. */
#define hk_sync_general_cs_kind(cmd)                                           \
   ((cmd)->sync.kind_override ? (cmd)->sync.kind_override                      \
    : ((cmd)->sync.xfer_depth || (cmd)->sync.brl_transition_active)            \
       ? HK_SYNC_XFER                                                          \
       : HK_SYNC_COMPUTE)
void hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_merge(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                   struct hk_cs *from);

/* M5: merging compute stream from into the adjacent stream into would make
 * the work into already holds wait for a render it does not wait for. */
bool hk_sync_merge_delays(struct hk_cmd_buffer *cmd, const struct hk_cs *into,
                          const struct hk_cs *from);

/* Obtain the general compute stream, ended and recreated if it is not
 * positioned after dep. The returned stream carries dep. */
struct hk_cs *hk_sync_get_cs_after(struct hk_cmd_buffer *cmd,
                                   const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

/* End the general compute stream if it carries an end timestamp, so a query
 * command that follows cannot run before the stamp is taken. */
void hk_sync_end_cs_if_timestamped(struct hk_cmd_buffer *cmd);
void hk_sync_end_cs_if_gfx_waits(struct hk_cmd_buffer *cmd);
void hk_sync_note_as_build_end(struct hk_cmd_buffer *cmd);

/* Timestamps. */
void hk_sync_write_timestamp(struct hk_cmd_buffer *cmd,
                             VkPipelineStageFlags2 stage,
                             struct agx_timestamp_req req);
bool hk_sync_stamp_event(struct hk_cmd_buffer *cmd,
                         struct agx_timestamp_req req, uint16_t src_kinds);
void hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd);
void hk_sync_flush_pending_timestamp(struct hk_cmd_buffer *cmd);

/* Record the pending timestamp copies (hk_sync_state::stamp_copies) in a
 * timestamp-only compute stream positioned after the streams they read, and
 * end it. Every later first scope that names HK_SYNC_STAMP orders after
 * them; no application dependency does. */
void hk_sync_flush_stamp_copies(struct hk_cmd_buffer *cmd);

/* When pending timestamp copies are eligible to become timestamp-only carriers
 * of their own, emit those carriers before later work opens so each stamp stays
 * at its recorded position. Copies that must keep a value-copy launch stay
 * pending. */
void hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd);

/* The compute stream a timestamp query reset records into: after every
 * earlier stream but other such resets (HK_SYNC_QRESET_SCOPE). Record with
 * hk_sync_state::kind_override set to HK_SYNC_QRESET, then call
 * hk_sync_query_reset_done() with the stream that holds the reset. */
struct hk_cs *hk_query_reset_cs(struct hk_cmd_buffer *cmd);
void hk_sync_query_reset_done(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* G17P transfer writes (see hk_sync_xfer_write). Note that the transfer
 * being recorded writes into cs. */
void hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

static inline bool
hk_sync_xfer_pending(const struct hk_sync_state *st)
{
   return st->xfer_write_count || st->xfer_any;
}

/* Out-of-line scan of xfer_writes[]; callers use inline hk_sync_xfer_match()
 * and hk_sync_xfer_match_all() in hk_cmd_buffer.h. */
struct hk_cs *hk_sync_xfer_match_slow(const struct hk_cmd_buffer *cmd,
                                      uint64_t lo, uint64_t hi,
                                      struct hk_cs *best);

/* Order the prefix of the compute subqueue up to cs before every graphics
 * stream from now on, including the open render and its pre-graphics stream.
 * The caller has made the prefix's writes visible and closed cs to further
 * work. Drops the notes the prefix covers. */
void hk_sync_order_xfer(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Render pass instance boundaries. */
void hk_sync_begin_rendering(struct hk_cmd_buffer *cmd, bool resuming);
void hk_sync_first_render_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_end_rendering(struct hk_cmd_buffer *cmd, bool suspending);

/* A new render pass instance continues in cs, the render stream of the
 * instance that just ended, instead of a stream of its own: the stream takes
 * on the requirements a render stream created now would, and the pass
 * bookkeeping starts as if cs had just been created for the instance. The
 * caller guarantees cs is the latest stream of the command buffer. */
void hk_sync_merge_rendering(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_heap_used(struct hk_cmd_buffer *cmd);
void hk_sync_heap_slot_used(struct hk_cmd_buffer *cmd, uint8_t slot);
void hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_sync_promote_robust_index_pre_gfx(struct hk_cmd_buffer *cmd,
                                          struct hk_cs *cs);
bool hk_sync_cs_is_deferrable_heap_reset(const struct hk_queue *queue,
                                         const struct hk_cs *cs);

/* Tile hazards: a written attachment of the pass instance being begun, then
 * the end of the list, before the instance creates its first stream. */
void hk_sync_pass_footprint(struct hk_cmd_buffer *cmd, const void *image,
                            uint32_t level, uint32_t layer0, uint32_t layer1,
                            uint32_t level_width, uint32_t level_height,
                            VkRect2D area, bool preserve_layers,
                            bool preserve_load);
void hk_sync_pass_footprint_va_spans(struct hk_cmd_buffer *cmd,
                                     const void *image, uint32_t level,
                                     uint32_t layer0, uint32_t layer1,
                                     uint32_t level_width,
                                     uint32_t level_height, VkRect2D area,
                                     bool preserve_layers, bool preserve_load,
                                     bool va_exact, bool war_eligible,
                                     bool shader_read_layout, uint64_t va_start,
                                     uint64_t va_end, uint64_t sub_va_start,
                                     uint64_t sub_va_end,
                                     uint64_t meta_va_start,
                                     uint64_t meta_va_end);
void hk_sync_pass_footprint_va_layout(struct hk_cmd_buffer *cmd,
                                      const void *image, uint32_t level,
                                      uint32_t layer0, uint32_t layer1,
                                      uint32_t level_width,
                                      uint32_t level_height, VkRect2D area,
                                      bool preserve_layers, bool preserve_load,
                                      bool va_exact, bool war_eligible,
                                      bool shader_read_layout,
                                      uint64_t va_start, uint64_t va_end);
void hk_sync_pass_footprint_va(struct hk_cmd_buffer *cmd, const void *image,
                               uint32_t level, uint32_t layer0, uint32_t layer1,
                               uint32_t level_width, uint32_t level_height,
                               VkRect2D area, bool preserve_layers,
                               bool preserve_load, bool va_exact,
                               uint64_t va_start, uint64_t va_end);
void hk_sync_pass_footprint_inexact(struct hk_cmd_buffer *cmd);
void hk_sync_fold_att_barrier(struct hk_cmd_buffer *cmd);
void hk_sync_fold_cdm_ro_img_barriers(struct hk_cmd_buffer *cmd);
void hk_sync_frag_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         uint64_t read_bloom);
void hk_sync_note_pass_query(struct hk_cmd_buffer *cmd);
void hk_sync_pass_footprints_done(struct hk_cmd_buffer *cmd);
/* The open pass instance's clear of the layers [layer0, layer1) of this
 * attachment level is done as a compute fill, before
 * hk_sync_replace_render(). */
void hk_sync_pass_fill(struct hk_cmd_buffer *cmd, const void *image,
                       uint32_t level, uint32_t layer0, uint32_t layer1);

/* hk_device::load_hazard_frag, false without a device (unit fixtures). */
bool hk_sync_load_hazard_frag(const struct hk_device *dev);
/* An empty render `from` of the open pass instance is replaced by the compute
 * fills recorded after the position `after` of the control stream list: they
 * take over its waits and its place in the instance's footprints. */
void hk_sync_replace_render(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                            const struct list_head *after);
bool hk_sync_can_reuse_fs2cs_cs_ex(const struct hk_cmd_buffer *cmd,
                                   const struct hk_cs *from,
                                   const struct hk_cs *cs,
                                   bool *overlaps_cs_out);
static inline bool
hk_sync_can_reuse_fs2cs_cs(const struct hk_cmd_buffer *cmd,
                           const struct hk_cs *from, const struct hk_cs *cs)
{
   return hk_sync_can_reuse_fs2cs_cs_ex(cmd, from, cs, NULL);
}
bool hk_sync_dependency_is_disjoint_att_only(struct hk_cmd_buffer *cmd,
                                             const VkDependencyInfo *info,
                                             uint64_t dirty_bloom);
void hk_sync_replace_render_into_cs(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *from, struct hk_cs *cs,
                                    uint16_t stream_kinds);
/* The compute fills recorded after the position `after` of the control
 * stream list write the whole of a single-level, single-layer image for a
 * clear-only pass instance that has ended (a deferred clear recorded as a
 * fill). Orders them against the other writers of the image's tiles. */
void hk_sync_flushed_fill_subresource(struct hk_cmd_buffer *cmd,
                                      const struct list_head *after,
                                      const void *image, uint32_t level,
                                      uint32_t layer, uint32_t width,
                                      uint32_t height);
void hk_sync_flushed_fill(struct hk_cmd_buffer *cmd,
                          const struct list_head *after, const void *image,
                          uint32_t width, uint32_t height);
void hk_sync_apply_dep(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                       const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);
/* Whether a submission records tile-hazard footprints, and whether the
 * queue may still be running one, so the caller fetches the completed
 * timeline point only when it can matter. */
bool hk_sync_submit_needs_completed(const struct hk_queue *queue,
                                    struct hk_cmd_buffer *const *cmdbufs,
                                    unsigned count);
bool hk_sync_submit_has_unretired_priors(const struct hk_queue *queue);
bool hk_sync_submit_needs_prior_prune(const struct hk_queue *queue,
                                      struct hk_cmd_buffer *const *cmdbufs,
                                      unsigned count,
                                      const uint64_t wait_floor[HK_SYNC_NUM_SQ],
                                      bool host_flush);

/* The driver's own resolve pass after a render: waits on the render. */
void hk_sync_resolve_begin(struct hk_cmd_buffer *cmd);
void hk_sync_resolve_end(struct hk_cmd_buffer *cmd);

struct hk_image;
/* Fold a trailing vkCmdResolveImage2 into cs's end-of-tile store_and_resolve:
 * applies pending transfer waits to cs's fragment half, records dst_image's
 * tile footprint and attachment bloom, and marks cs as transfer work for
 * subsequent dependencies. */
void hk_sync_fold_resolve(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          const struct hk_image *dst_image, uint32_t level,
                          uint32_t layer, uint32_t width, uint32_t height);

/* Transfer entry points bracket their recording so the streams they create
 * belong to the transfer stage class. Defined in hk_cmd_buffer.h. */

/* Submission: resolve every stream's barrier fields for one ioctl payload.
 * cmdbufs are the command buffers in submission order; first_cdm_is_flush
 * says the payload opens with a driver-added compute command that every
 * command must run after; chain_first says the commands must transitively
 * follow the first hardware command (the kernel attaches the ioctl's input
 * syncs only to it).
 *
 * A command buffer may occur more than once in cmdbufs, and its streams then
 * resolve differently at each occurrence. Unless out is NULL, it receives
 * one entry per stream occurrence in submission order. Simultaneous-use
 * command buffers require out and keep their recorded streams immutable.
 * *tail_raised_out says whether the queue tail rose where it orders a later
 * submission's leading top-of-pipe timestamp (hk_queue::drm.last_tail_point).
 */
bool hk_sync_resolve_submit_ex(struct hk_queue *queue,
                               struct hk_cmd_buffer *const *cmdbufs,
                               unsigned count, bool first_cdm_is_flush,
                               bool chain_first, uint64_t completed,
                               struct hk_sync_resolved *out,
                               bool *tail_raised_out);
bool hk_sync_resolve_submit(struct hk_queue *queue,
                            struct hk_cmd_buffer *const *cmdbufs,
                            unsigned count, bool first_cdm_is_flush,
                            bool chain_first, uint64_t completed,
                            struct hk_sync_resolved *out);

/* The kinds whose priors on subqueue `sq` hk_sync_resolve_submit() resolves
 * to a wait, at the first command buffer of the next submission on `q`: a
 * prior of any other kind is no wait. Each command buffer adds
 * hk_sync_cmd_kinds() for those after it in the submission. A driver-added
 * flush opening the payload (first_cdm_is_flush) is not counted. */
uint16_t hk_sync_queue_kinds(const struct hk_sync_queue *q, unsigned sq);

/* The barrier fields of the compute command that ends a submission with the
 * host flush its command buffers deferred (hk_sync_defer_host_flush()),
 * called after hk_sync_resolve_submit(). With exact priors it follows the
 * latest command of each of `kinds` and every requirement still carried, on
 * both subqueues and earlier submissions included, and the submission's last
 * command on each subqueue it has commands on, as legacy prefixes do; with
 * none there, legacy prefixes follow every earlier command. A flush that
 * trails render-dependent compute work then names a render too, so the
 * kernel takes it behind a render dependency like that work instead of as a
 * command with no dependency. base holds the
 * ordinals before the submission, count its commands on each subqueue. With
 * exact priors it also takes the flush's ordinal; false if that overflows.
 * The flush is no later command's source: no kind names it. */
bool hk_sync_host_flush_prefix(struct hk_sync_queue *q, uint16_t kinds,
                               const uint64_t base[HK_SYNC_NUM_SQ],
                               const uint32_t count[HK_SYNC_NUM_SQ],
                               uint16_t barrier[HK_SYNC_NUM_SQ],
                               uint64_t prior[HK_SYNC_NUM_SQ]);
uint16_t hk_sync_cmd_kinds(const struct hk_cmd_buffer *cmd, unsigned sq);
void hk_sync_assign_submit_slots(struct hk_cmd_buffer *cmd);

bool hk_sync_can_defer_unordered_start_ts(struct hk_cmd_buffer *cmd);

/* For each old CDM prefix, the surviving prefix length and the absolute
 * CDM and VDM dependencies inherited from removed copies. */
struct hk_sync_cdm_remap {
   uint32_t index;
   uint64_t prior;
   uint64_t vdm;
};

bool hk_sync_prepare_host_qcopies(struct hk_queue *queue, unsigned stream_count,
                                  uint32_t cdm_count);

bool hk_sync_resolve_host_qcopies(
   struct hk_queue *queue, struct hk_cmd_buffer *const *cmdbufs, unsigned count,
   bool first_cdm_is_flush, bool chain_first, uint64_t completed,
   uint32_t *sq_cdm_count, unsigned stream_count, const bool *strip_mask,
   unsigned stripped_count, bool *tail_raised_out);

/* Strip CDM streams marked in strip_mask[] (host-CPU async query copies) from
 * an exact-prior submission after hk_sync_resolve_submit_ex(). Remaps
 * remaining CDM barriers/priors, propagates transitive VDM and earlier-submit
 * CDM dependencies from stripped streams, and updates queue->sync ordinals and
 * *sq_cdm_count. The caller supplies *sq_cdm_count + 1 map entries.
 * Returns the number of stripped CDM streams. */
unsigned hk_sync_strip_host_qcopies(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush,
   const uint64_t prior_base[HK_SYNC_NUM_SQ], uint32_t *sq_cdm_count,
   struct hk_sync_resolved *resolved, unsigned stream_count,
   const bool *strip_mask, struct hk_sync_cdm_remap *map);

/* Per-stream absorbed end timestamps attached at submit time: up to 1 primary
 * end-timestamp slot (ts.end / ts_frag.end) plus 8 kernel end-timestamp copy
 * slots (ts_end_copies[8] / ts_frag_end_copies[8]). */
#define HK_SYNC_ABSORB_MAX_TS 9u

struct hk_sync_absorbed_slot {
   uint64_t addr;
   uint32_t handle;
   uint32_t offset_B;
};

struct hk_sync_absorbed_ts {
   uint8_t count;
   struct hk_sync_absorbed_slot ts[HK_SYNC_ABSORB_MAX_TS];
};

/* Snapshot of pre-resolve queue CDM ordinals so absorbing a leading CDM
 * carrier (mapped prefix 0) onto a preceding VDM stream never drops unretired
 * pre-submit CDM ordinals. */
struct hk_sync_cdm_pre_state {
   uint64_t last_abs[HK_SYNC_NUM_KINDS];
   uint64_t tail[HK_SYNC_NUM_KINDS];
   uint64_t heap_slot[HK_HEAP_SLOTS];
};

static inline void
hk_sync_capture_cdm_pre_state(const struct hk_sync_queue *q,
                              struct hk_sync_cdm_pre_state *out)
{
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      out->last_abs[k] = q->last_absolute[k][HK_SYNC_CDM];
      out->tail[k] = q->tail[k][HK_SYNC_CDM];
   }
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      out->heap_slot[hs] = q->last_heap_slot[hs][HK_SYNC_CDM];
}

/* Find the leading VDM stream in `cmd` eligible for submit-time leading
 * timestamp detachment (at least `min_draws` draws), or NULL. */
const struct hk_cs *hk_sync_find_deferred_lead_ts(
   const struct hk_cmd_buffer *cmd, unsigned min_draws);

/* Build an ephemeral submission-owned wrapper command buffer copying `source`
 * without mutating it, detaching `target_cs`'s deferred leading timestamp onto
 * a barrier-only CDM carrier inserted immediately before `target_cs` (after
 * any pre-graphics CDM streams of `target_cs`) and restoring `target_cs`'s
 * pre-fold vertex-half (TA) dependencies. `cs_storage` must hold at least
 * `list_length(&source->control_streams) + 1` entries. */
bool hk_sync_build_lead_ts_detached_cb(
   struct hk_cmd_buffer *wrapper, struct hk_cs *cs_storage,
   const struct hk_cmd_buffer *source, const struct hk_cs *target_cs,
   uint64_t carrier_addr, void *carrier_cpu, size_t carrier_len,
   unsigned *count_out);

struct hk_sync_absorb_opts {
   /* Allow absorbing bare CDM timestamp carriers onto immediately preceding
    * VDM renders (ts_frag.end and/or ts_frag_end_copies[8]) with strict
    * cross-engine and render monotonicity guards. */
   bool allow_vdm_absorb;
   /* Kernel advertises DRM_ASAHI_FEATURE_RENDER_TIMESTAMP_COPIES (8 copy slots
    * in drm_asahi_cmd_render::ts_frag_end_copies). */
   bool render_ts_copies;
   /* Kernel advertises DRM_ASAHI_FEATURE_COMPUTE_TIMESTAMP_COPIES (8 copy slots
    * in drm_asahi_cmd_compute::ts_end_copies). */
   bool compute_ts_copies;
   /* Caller has already scheduled host-published alias fanout for streams with
    * timestamp_end_aliases, so bare carriers carrying aliases may absorb too. */
   bool allow_aliased_carriers;
   /* Kernel advertises DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL, so independent
    * compute commands may run concurrently across firmware compute channels. */
   bool multi_channel_cdm;
   /* Optional per-stream mask of streams already stripped before this pass
    * (e.g. host query copies / host query resets). */
   const bool *skip_mask;
   /* Optional pre-submit CDM ordinal state for unretired prior preservation. */
   const struct hk_sync_cdm_pre_state *pre_cdm;
};

/* Absorb bare CDM timestamp carriers into the immediately preceding CDM or VDM
 * command in the same submission when that command has free primary or kernel
 * end-timestamp copy capacity and already satisfies the carrier's dependencies
 * and monotonicity invariants. Must run immediately after
 * hk_sync_resolve_submit_ex() / hk_sync_resolve_host_qcopies() (while
 * queue->sync.undo is active) and before hk_sync_host_flush_prefix(). Updates
 * resolved[], queue->sync ordinals, and *sq_cdm_count without mutating any
 * recorded hk_cmd_buffer or hk_cs. Returns the number of absorbed CDM
 * commands. */
unsigned hk_sync_absorb_bare_stamp_carriers_ex(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct hk_sync_absorbed_ts *absorbed_ts,
   const struct hk_sync_absorb_opts *opts);

/* Compatibility wrapper performing single-slot untimestamped-CDM absorption. */
unsigned hk_sync_absorb_bare_stamp_carriers(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct agx_timestamp_req *absorbed_ts);

/* Test helper: verify recent_conflict() bloom/indexed fast path matches the
 * unindexed linear reference scan on `q` for footprint `fp` at `completed`. */
bool hk_sync_test_recent_conflict_parity(const struct hk_sync_queue *q,
                                         const struct hk_sync_footprint *fp,
                                         uint64_t completed,
                                         uint8_t *engines_out,
                                         uint8_t *frag_only_out);
