/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"
#include "hk_pass_merge.h"
#include "hk_sync.h"

struct hk_cmd_buffer;
struct hk_cs;
struct hk_image_view;
struct vk_image;

/*
 * Submit-time render packing: consecutive command buffers of one submission
 * that each hold a single render stream, where every stream continues the
 * render pass instance the one before it ended, run as one tile pass.
 *
 * Engines that record one render pass in several command buffers (vkd3d's
 * command lists, GTA V's G-buffer pass recorded as ~21 of them) otherwise pay
 * a store and a reload of every attachment at each command buffer boundary.
 * hk_m5_pass_merge_begin() already continues an instance in the stream of the
 * one before it inside a command buffer; this is the same continuation across
 * command buffers, decided when both are known, at queue submission:
 *
 *  - Recording notes how each command buffer begins and ends
 *    (struct hk_render_pack_edges): whether its first render pass instance
 *    began before anything but pipeline barriers was recorded (the head), and
 *    whether nothing but pipeline barriers followed its last one, which is
 *    still a continuation candidate (the tail, cmd->pass_merge at
 *    vkEndCommandBuffer). The barriers are classified exactly as the in-buffer
 *    continuation classifies them (hk_m5_pass_merge_dependency()).
 *
 *  - At submission, adjacent members A and B pack when B's head continues A's
 *    tail as hk_m5_pass_merge_begin() requires of two instances in one
 *    command buffer (hk_render_pack_continues()): the same attachment views,
 *    B loads every attachment and stores it as A does, no resolves or
 *    feedback loops, the same render area, layers and samples. Their streams
 *    must also describe the same tile pass (hk_render_pack_streams_match()):
 *    identical render registers, which include the background and end-of-tile
 *    programs and the depth/stencil buffers, the same tilebuffer layout,
 *    sample positions and attachment set, and scissor and depth-bias arrays
 *    one of which is a prefix of the other, so the longer one serves the
 *    draws of both. A dependency that is ordered (not framebuffer-local)
 *    additionally needs the memory-equivalence proof of hk_m5_ordered_refusal()
 *    over both whole streams.
 *
 *  - A packed run is submitted as one render command: a submission-owned
 *    command buffer (the packet) whose stream starts at the first member's
 *    and whose synchronization folds the members' (hk_render_pack_add()),
 *    so the resolver gives it the waits of every member and later work waits
 *    for it where it waited for any member. The members' streams are chained
 *    by writing a stream link over each terminate record but the last
 *    (hk_render_pack_write_tail()).
 *
 * A recorded stream is never edited but for that one record, and only for
 * the submission that packs it: every submission writes each member's tail
 * afresh, as a link to the next member or as the terminate record it was
 * recorded with, before the kernel sees it. That is safe because a command
 * buffer recorded without SIMULTANEOUS_USE cannot be pending in two
 * submissions (VUID-vkQueueSubmit2-commandBuffer-03874), so no GPU reads the
 * record while it changes; a simultaneous-use command buffer is only ever
 * the last member, whose stream is not written.
 */

/* Colour attachments, then depth and stencil. */
#define HK_RENDER_PACK_COLORS     8
#define HK_RENDER_PACK_DEPTH      (HK_RENDER_PACK_COLORS)
#define HK_RENDER_PACK_STENCIL    (HK_RENDER_PACK_COLORS + 1)
#define HK_RENDER_PACK_SLOTS      (HK_RENDER_PACK_COLORS + 2)

/* Layout transitions of images that may or may not be attachments of the
 * first instance a head remembers until that instance begins. */
#define HK_RENDER_PACK_TRANSITIONS 32

/* Ordered execution/visibility chain edges remembered on a command buffer head
 * (or timestamp-only CB) until the target pass's attachments are known. */
#define HK_RENDER_PACK_HEAD_CHAIN_MAX 32u

struct hk_render_pack_head_chain_edge {
   VkPipelineStageFlags2 src;
   VkPipelineStageFlags2 dst_reach;
   /* NULL when global/buffer/external/local_only or resolved against head_pass;
    * non-NULL for a local image barrier whose attachment relatedness is checked
    * once the target pass is known. */
   const struct vk_image *image;
   bool promotes;
};

/* One attachment slot of a render pass instance, as it began (head) or as it
 * ended (tail). */
struct hk_render_pack_att {
   const struct hk_image_view *iview;
   const struct vk_image *image;
   const struct vk_image *resolve_image;
   uint32_t load_op, store_op, layout, resolve_mode, flags;
   uint8_t samples;
   /* VkAttachmentFeedbackLoopInfoEXT::feedbackLoopEnable (head only). */
   bool feedback_loop;
   /* The image may hold its contents through another resource
    * (VK_IMAGE_CREATE_ALIAS_BIT, sparse binding). */
   bool aliasable;
   /* True when the pass covers the full 2D mip level of this attachment with
    * no multiview viewMask (required to treat LOAD_OP_CLEAR/DONT_CARE as a
    * complete overwrite of the attachment view). */
   bool whole_attachment;
   /* True when this colour attachment uses Gen9 lazy-decompressed storage-RT
    * compression (img->g17p_storage_decomp). */
   bool g17p_storage_decomp;
   /* True when this colour attachment writes uncompressed EOT tiles
    * (att->g17p_uncompressed_eot). */
   bool g17p_uncompressed_eot;
};

struct hk_render_pack_pass {
   struct hk_render_pack_att att[HK_RENDER_PACK_SLOTS];
   VkRect2D area;
   uint32_t layer_count, view_mask, flags;
   uint8_t color_count;
   /* Every attachment is in an attachment-only layout, which no descriptor
    * may name (hk_m5_attachments_exclude_descriptors()). */
   bool layout_proof;
};

/* Per command buffer (hk_cmd_buffer::render_pack). */
struct hk_render_pack_edges {
   /* Head, while recording: nothing but pipeline barriers since
    * vkBeginCommandBuffer, as of sync epoch head_epoch, and their class
    * (enum hk_m5_merge_dep). Their layout transitions are remembered until
    * the first instance's attachments are known (transitions[] at the tail,
    * bounded by transition_count), and so is whether one would end a
    * multisampled instance (head_msaa_end). */
   bool head_open;
   bool head_msaa_end;
   bool head_non_local_src;
   bool head_att_available;
   bool head_att_not_visible;
   bool head_att_avail_global;
   bool head_chain_overflow;
   bool head_chain_overflow_promotes;
   bool transitions_overflow;
   bool head_undef_alias_overflow;
   bool head_undef_alias_images_overflow;
   uint8_t head_dep;
   uint8_t transition_count;
   uint8_t head_att_avail_count;
   uint8_t head_chain_count;
   uint32_t head_undef_alias_mask;
   uint32_t head_epoch;
   VkPipelineStageFlags2 head_att_local_avail_stages;

   /* The first render pass instance began the first stream with nothing but
    * those barriers before it: head_pass is how it began, head_dep their
    * class against its attachments. */
   bool head;
   /* The stream that instance left when it ended, and its recording number
    * (streams are recycled, so an address alone could be a later one). */
   bool head_ended;
   /* The head render pass has a pre-graphics or leading compute CDM stream. */
   bool head_has_pregfx;
   const struct hk_cs *head_stream;
   uint32_t head_seq;

   /* Tail, while recording: the last render pass instance ended as a
    * continuation candidate (hk_m5_pass_merge_candidate()) in tail_stream,
    * which then ended at tail_current in the chunk ending at tail_end, and
    * nothing but pipeline barriers of class tail_dep followed, as of
    * tail_next_seq and sync epoch tail_epoch. */
   bool tail_open;
   bool tail_msaa;
   bool tail_has_g17p_storage_dirty;
   bool tail_non_local_src;
   bool tail_att_available;
   bool tail_att_not_visible;
   uint8_t tail_dep;
   uint32_t tail_epoch, tail_next_seq, tail_seq;
   VkPipelineStageFlags2 tail_att_local_avail_stages;
   const struct hk_cs *tail_stream;
   const void *tail_current, *tail_end;

   /* The last instance ended the only stream with nothing but those
    * barriers after it: tail_pass is how it ended. */
   bool tail;

   /* Empty suspend/resume fixup command buffer: no control streams, barriers,
    * events, timestamps, or queries, holding only an empty RESUMING (closing)
    * or empty SUSPENDING (opening) render pass. */
   bool empty_resume;
   bool empty_suspend;

   /* Frame anatomy only: why the command buffer has no head or tail, and,
    * as of its latest submission with frame anatomy on, why its tail did
    * not pack with the next command buffer's head (next_who: 0 the boundary,
    * 1 this command buffer is no member, 2 the next one is not). */
   const char *head_why, *tail_why, *next_why;
   uint8_t next_who;

   /* The terminate record of the command buffer's only render stream, and
    * the stream address a submission wrote a link to over it (0: the
    * terminate is in place). */
   uint8_t *terminate;
   uint64_t linked;
   /* True while any VDM control stream in this command buffer carries non-zero
    * submit-time render-pack scissor/depth-bias index rebasing that must be
    * restored on an unpacked submission. */
   bool has_rebased_tables;

   /* Guarded tail payloads skipped by hk_render_pack_reset(): read only when
    * head / tail / empty_resume / empty_suspend / transition_count are set,
    * and fully initialized before their guard becomes true. */
   struct hk_render_pack_pass head_pass;
   struct hk_render_pack_pass tail_pass;
   struct hk_render_pack_pass empty_pass;
   struct hk_pass_merge_chain tail_chain;
   const struct vk_image *transitions[HK_RENDER_PACK_TRANSITIONS];
   const struct vk_image *head_att_avail_images[HK_RENDER_PACK_TRANSITIONS];
   struct hk_render_pack_head_chain_edge
      head_chain[HK_RENDER_PACK_HEAD_CHAIN_MAX];
};

/* Record a transitioned image in a bounded head tracking list without
 * duplicating repeated subresource barriers on the same VkImage. When an
 * already-tracked image receives a later UNDEFINED transition on an ALIAS_BIT
 * image, record its slot in `undef_alias_mask`. */
static inline void
hk_render_pack_note_image_unique(const struct vk_image **list, uint8_t *count,
                                 unsigned cap, bool *overflow,
                                 uint32_t *undef_alias_mask,
                                 bool *undef_alias_overflow, bool undef_alias,
                                 const struct vk_image *image)
{
   if (!list || !count || !overflow || !undef_alias_mask ||
       !undef_alias_overflow)
      return;

   const unsigned effective_cap = cap < UINT8_MAX ? cap : UINT8_MAX;
   if (*count > effective_cap) {
      *count = (uint8_t)effective_cap;
      *overflow = true;
      if (undef_alias)
         *undef_alias_overflow = true;
   }

   for (unsigned i = 0; i < *count; ++i) {
      if (list[i] == image) {
         if (undef_alias) {
            if (i < 32)
               *undef_alias_mask |= BITFIELD_BIT(i);
            else
               *undef_alias_overflow = true;
         }
         return;
      }
   }
   if (*count < effective_cap) {
      const unsigned slot = *count;
      if (undef_alias) {
         if (slot < 32)
            *undef_alias_mask |= BITFIELD_BIT(slot);
         else
            *undef_alias_overflow = true;
      }
      list[(*count)++] = image;
   } else {
      *overflow = true;
      if (undef_alias)
         *undef_alias_overflow = true;
   }
}

static inline void
hk_render_pack_reset(struct hk_render_pack_edges *e)
{
   if (!e)
      return;
   static_assert(offsetof(struct hk_render_pack_edges, head) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, tail) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, empty_resume) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, empty_suspend) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, transition_count) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, head_att_avail_count) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, head_chain_count) <
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, head_chain_overflow) <
                    offsetof(struct hk_render_pack_edges, head_pass),
                 "guards must precede guarded render-pack payloads");
   static_assert(offsetof(struct hk_render_pack_edges, tail_pass) >
                    offsetof(struct hk_render_pack_edges, head_pass) &&
                 offsetof(struct hk_render_pack_edges, empty_pass) >
                    offsetof(struct hk_render_pack_edges, tail_pass) &&
                 offsetof(struct hk_render_pack_edges, tail_chain) >
                    offsetof(struct hk_render_pack_edges, empty_pass) &&
                 offsetof(struct hk_render_pack_edges, transitions) >
                    offsetof(struct hk_render_pack_edges, tail_chain) &&
                 offsetof(struct hk_render_pack_edges, head_att_avail_images) >
                    offsetof(struct hk_render_pack_edges, transitions) &&
                 offsetof(struct hk_render_pack_edges, head_chain) >
                    offsetof(struct hk_render_pack_edges, head_att_avail_images),
                 "guarded render-pack payloads must stay at the tail");
   memset(e, 0, offsetof(struct hk_render_pack_edges, head_pass));
   hk_pass_merge_chain_reset(&e->tail_chain);
}

static inline void
hk_render_pack_head_chain_add(struct hk_render_pack_edges *e,
                              VkPipelineStageFlags2 src,
                              VkPipelineStageFlags2 dst,
                              const struct vk_image *image, bool promotes)
{
   if (!e || !src)
      return;
   const VkPipelineStageFlags2 dst_reach = hk_pass_merge_stage_after_mask(dst);
   if (!promotes && !dst_reach)
      return;

   if (e->head_chain_overflow) {
      if (promotes)
         e->head_chain_overflow_promotes = true;
      return;
   }

   if (e->head_chain_count > 0) {
      struct hk_render_pack_head_chain_edge *last =
         &e->head_chain[e->head_chain_count - 1];
      if (promotes && last->promotes && !image && !last->image) {
         last->src |= src;
         last->dst_reach |= dst_reach;
         return;
      }
      if (last->promotes == promotes && last->image == image &&
          last->src == src && last->dst_reach == dst_reach)
         return;
   }

   if (e->head_chain_count < HK_RENDER_PACK_HEAD_CHAIN_MAX) {
      e->head_chain[e->head_chain_count++] =
         (struct hk_render_pack_head_chain_edge){
            .src = src,
            .dst_reach = dst_reach,
            .image = image,
            .promotes = promotes,
         };
   } else {
      e->head_chain_overflow = true;
      if (promotes)
         e->head_chain_overflow_promotes = true;
   }
}

/* Whether `b`, beginning, continues `a` as it ended, as two instances of one
 * command buffer continue (hk_m5_pass_merge_begin()). `ordered`: a recorded
 * dependency between them orders beyond attachment operations.
 * `non_local_src`: a recorded barrier between them (or inside an earlier
 * member of the run) has a graphics first scope outside the attachment stages
 * (hk_m5_pass_merge_non_local_src()), forbidding a final-pass resolve.
 * Returns NULL or why not. */
const char *hk_render_pack_continues(const struct hk_render_pack_pass *a,
                                     const struct hk_render_pack_pass *b,
                                     bool ordered, bool non_local_src,
                                     bool att_visible);

/* What the members a packed run holds so far bring to its next boundary. In
 * one tile pass every member's vertex work may run ahead of every earlier
 * member's fragment work, so an ordered dependency anywhere in the run needs
 * the memory-equivalence proof over all of them, as the merged stream of an
 * in-buffer continuation carries it (hk_m5_pass_merge_begin()). */
struct hk_render_pack_run_state {
   /* An ordered dependency inside the run, between members or inside one. */
   bool ordered;
   /* A barrier inside the run (between members or inside one) has a graphics
    * first scope outside the attachment stages, forbidding a final resolve. */
   bool non_local_src;
   /* A barrier in the run made attachment writes available; any ordered
    * barrier after it (even with srcAccessMask == 0) chains visibility. */
   bool att_available;
   /* Attachment-local availability stages reachable by a subsequent barrier's
    * srcStageMask without non-local visibility having occurred yet. */
   VkPipelineStageFlags2 att_local_avail_stages;
   /* An ordered dependency in the run makes attachment writes visible to
    * later shaders (requires attachment-only layouts and non-aliasable images). */
   bool att_visible;
   /* A member's shaders write memory other than its attachments. */
   bool writes_memory;
   /* A member draws with a stage that runs ahead of the tile pass
    * (hk_cs::render_pack_unsafe). */
   bool unsafe;
   /* A member pushed one of its attachments as a descriptor. */
   bool pushed_attachment;
   /* True after hk_render_pack_run_note_tail() applied the preceding CB's tail
    * barriers ahead of intervening timestamp-only CBs. */
   bool tail_applied;
   /* An earlier member stored a compressed g17p_storage_decomp colour
    * attachment (forbids packing with a later storage shader or pre_gfx). */
   bool has_g17p_storage_dirty;
};

/* The run of one member, `cmd` (stream `cs`). */
void hk_render_pack_run_start(struct hk_render_pack_run_state *run,
                              const struct hk_cmd_buffer *cmd,
                              const struct hk_cs *cs);

/* Apply `a`'s tail barrier state to `run` ahead of intervening timestamp-only
 * command buffers so hk_render_pack_ts_cb_compatible() observes `a`'s tail
 * attachment-local availability and execution-chain edges in recorded order. */
void hk_render_pack_run_note_tail(struct hk_render_pack_run_state *run,
                                  const struct hk_cmd_buffer *a);

/* Whether member `b` (stream `bs`) may follow member `a` at the end of
 * `run`, whose first member's stream is `first`: their edges continue
 * (hk_render_pack_continues()), an ordered dependency in the run has the
 * memory-equivalence proof over every member, and `bs` programs the tile pass
 * `first` does (hk_render_pack_streams_match()). Returns NULL or why not. */
const char *hk_render_pack_boundary(const struct hk_render_pack_run_state *run,
                                    const struct hk_cmd_buffer *a,
                                    const struct hk_cmd_buffer *b,
                                    const struct hk_cs *bs,
                                    const struct hk_cs *first);

/* Whether `post` is a pure driver geometry heap-slot reset stream (no API
 * compute, no query/timestamp/OQ work, and bound to a non-zero heap slot). */
bool hk_render_pack_post_is_heap_reset(const struct hk_cs *post);

/* Whether render stream `cs` survived hk_cmd_buffer_end_graphics() as a
 * render-pack tail candidate: either it is still the last stream in
 * `cmd->control_streams`, or it is immediately followed only by its own
 * pure post-graphics geometry-heap reset stream. */
bool hk_render_pack_tail_cs_alive(const struct hk_cmd_buffer *cmd,
                                  const struct hk_cs *cs);

/* Whether a later member's leading CDM stream `bs_pre` may be hoisted ahead of
 * earlier members already in `state`. Returns NULL if safe, or a refusal reason. */
const char *hk_render_pack_pre_cs_refusal(
   const struct hk_render_pack_run_state *state, const struct hk_cs *bs_pre,
   unsigned run_post, uint8_t post_heap_slots, bool post_heap_only,
   uint16_t run_vdm_kinds, const uint16_t run_vdm_tail_req[HK_SYNC_NUM_KINDS],
   const uint16_t run_post_tail_req[HK_SYNC_NUM_KINDS]);

/* `b` (stream `bs`) joins `run` after `a`, its boundary accepted. */
void hk_render_pack_run_join(struct hk_render_pack_run_state *run,
                             const struct hk_cmd_buffer *a,
                             const struct hk_cmd_buffer *b,
                             const struct hk_cs *bs);

/* Whether two render streams program the same tile pass, so `b`'s draws may
 * follow `a`'s in one render command. Returns NULL or why not. */
const char *hk_render_pack_streams_match(const struct hk_cs *a,
                                         const struct hk_cs *b);

/* Whether packed member streams may carry scissor or depth-bias arrays that
 * are not prefixes of each other. They may when every draw points at its own
 * records (agx_chip_inline_vp_state_pointers(), the same test that makes
 * hk_flush_vp_state() take the HAL300 emitter), so nothing reads the render
 * pass's isp_scissor_base / isp_dbias_base tables. */
static inline bool
hk_render_pack_inline_scissor_dbias(enum agx_chip chip)
{
   return agx_chip_inline_vp_state_pointers(chip);
}

/* Whether one of two staged arrays (scissor or depth bias) is a prefix of the
 * other, so the longer serves the draws of both. *longer gets that one. */
bool hk_render_pack_array_prefix(const struct util_dynarray *a,
                                 const struct util_dynarray *b,
                                 const struct util_dynarray **longer);

/* Locates the unique VDM stream of `cmd`, optionally bracketed by a single
 * pre-graphics CDM stream before it and/or a single post-graphics CDM stream
 * after it. Does not inspect sync/query validity; used by packet init and
 * end-of-recording edge setup. */
const struct hk_cs *hk_render_pack_find_vdm(const struct hk_cmd_buffer *cmd,
                                            const struct hk_cs **pre_out,
                                            const struct hk_cs **post_out);

/* Locates the opening VDM stream of `cmd` (optionally preceded by a single
 * leading CDM stream). `*multi_out` is set true when `cmd` contains additional
 * streams after that opening VDM stream. */
const struct hk_cs *hk_render_pack_find_head_vdm(
   const struct hk_cmd_buffer *cmd, const struct hk_cs **pre_out,
   bool *multi_out);

/* Locates the closing VDM stream of `cmd` (optionally followed by a single
 * trailing CDM stream). `*multi_out` is set true when `cmd` contains earlier
 * streams before that closing VDM stream. */
const struct hk_cs *hk_render_pack_find_tail_vdm(
   const struct hk_cmd_buffer *cmd, const struct hk_cs **post_out,
   bool *multi_out);

/* Like hk_render_pack_member(), also returning optional pre/post CDM streams
 * belonging to the same pass. When `first` is true, `cmd` starts a packed run
 * so its leading pre-render CDM stream stays in submission order and may carry
 * meta/transfer work; later members (`first == false`) must hoist their
 * pre-render compute ahead of earlier render passes. */
const struct hk_cs *hk_render_pack_member_streams(
   const struct hk_cmd_buffer *cmd, bool first, const struct hk_cs **pre_out,
   const struct hk_cs **post_out);

/* Like hk_render_pack_member_streams(), but also accepts multi-stream command
 * buffers at the start (`is_tail_edge == true`, packing the closing VDM stream
 * and optional trailing CDM) or end (`is_tail_edge == false`, packing the
 * opening VDM stream and optional leading CDM) of a packed run. When accepted
 * as a multi-stream edge, `*multi_out` is set true and the caller emits the
 * remaining streams of `cmd` via hk_render_pack_build_slice(). */
const struct hk_cs *hk_render_pack_edge_streams(
   const struct hk_cmd_buffer *cmd, bool is_tail_edge,
   const struct hk_cs **pre_out, const struct hk_cs **post_out,
   bool *multi_out);

/* Why `cmd` is neither a single-VDM member nor a valid multi-stream edge for
 * `is_tail_edge`, or NULL. */
const char *hk_render_pack_edge_refusal(const struct hk_cmd_buffer *cmd,
                                        bool is_tail_edge);

/* Builds a submission-owned synthetic command buffer slice containing a
 * contiguous subrange of `source->control_streams` copied into `cs_storage`
 * (which must hold at least the number of streams in `[first_orig, last_orig]`
 * inclusive). In-slice cuts are remapped to their copies; cuts referencing
 * earlier streams outside the slice become `prior` kind waits; matching
 * `sync_pass_records` are copied with remapped pointers.
 *
 * `carry_tail_req`: true for a suffix slice (owns `source->sync.req` at the
 * end of `source`). `carry_in_slice_req`: true for a prefix/middle slice whose
 * `source->sync.req` cuts pointing into this slice must carry out before the
 * trailing packed run. `head_vdm`/`head_pre` name streams already emitted in a
 * preceding packet (if `source` also donated its head edge) so cuts to them
 * turn into `prior` kind waits. Returns false without modifying `slice` or
 * `cs_storage` on invalid arguments or allocation failure; otherwise writes
 * the stream count to `*count_out` (if non-NULL) and returns true. */
bool hk_render_pack_build_slice(
   struct hk_cmd_buffer *slice, struct hk_cs *cs_storage,
   const struct hk_cmd_buffer *source, const struct hk_cs *first_orig,
   const struct hk_cs *last_orig, bool carry_tail_req,
   bool carry_in_slice_req, const struct hk_cs *head_vdm,
   const struct hk_cs *head_pre, unsigned *count_out);

/* The only stream of `cmd` if it may be a member of a packed run (a render
 * stream with draws and no query, start timestamp, event or in-buffer
 * cut), or NULL. */
const struct hk_cs *hk_render_pack_member(const struct hk_cmd_buffer *cmd);

/* The merged render's timestamps a member's take (bit 0 vertex end, bit 1
 * fragment end): a run holds at most one member timestamp of each. */
unsigned hk_render_pack_stamp_slots(const struct hk_cs *cs);

/* Whether appending a member carrying `next_stamps` (from
 * hk_render_pack_stamp_slots()) to a packed run already carrying `run_stamps`
 * fits without slot collision and preserves timestamp monotonicity: a
 * fragment-end stamp (bit 1) on an earlier member must not precede a
 * vertex-end stamp (bit 0) on a later member, since the merged render latches
 * vertex-end before fragment-end. */
static inline bool
hk_render_pack_stamps_compatible(unsigned run_stamps, unsigned next_stamps)
{
   return !(run_stamps & next_stamps) && !((run_stamps & 2u) && next_stamps);
}

/* Why `cmd` is no member (hk_render_pack_member()), or NULL. */
const char *hk_render_pack_member_refusal(const struct hk_cmd_buffer *cmd);
const char *hk_render_pack_member_refusal_for(const struct hk_cmd_buffer *cmd,
                                              bool first);

/* Whether `cmd` is an empty suspend/resume fixup command buffer with no
 * streams or side effects. */
bool hk_render_pack_is_empty_fixup(const struct hk_cmd_buffer *cmd,
                                   bool *is_resume, bool *is_suspend);

/* Whether `cmd` is a streamless primary command buffer (zero control streams,
 * only classified barriers or empty, zero events/heap/queries/host flushes/
 * deferred clears/fixup passes) that may be bridged between compatible render
 * passes. */
bool hk_render_pack_is_empty_bridge(const struct hk_cmd_buffer *cmd);

/* Whether `cmd` is a pure timestamp-only primary command buffer (only bare
 * CDM timestamp carriers and classified barriers, zero draws/dispatches/
 * queries/events/heap) that may be absorbed between compatible render passes. */
bool hk_render_pack_is_timestamp_only_cb(const struct hk_cmd_buffer *cmd,
                                         unsigned *stamp_count_out);

/* Whether an intervening timestamp-only or empty-bridge command buffer `tcmd`
 * is compatible with continuing into `next_pass`, updating `state` with any
 * barrier dependencies recorded inside `tcmd`. */
bool hk_render_pack_ts_cb_compatible(const struct hk_cmd_buffer *tcmd,
                                     const struct hk_render_pack_pass *next_pass,
                                     struct hk_render_pack_run_state *state);

/* Fold an absorbed intervening timestamp-only command buffer's stream
 * dependencies and tail requirements into `packet`/`cs`. */
void hk_render_pack_add_ts_cb(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                              const struct hk_cmd_buffer *source,
                              uint16_t *preceding_kinds);

/* Fold an absorbed intervening streamless bridge command buffer's barrier
 * requirements into `packet`/`cs` without marking the packet as a stamp. */
void hk_render_pack_add_empty_bridge(struct hk_cmd_buffer *packet,
                                     struct hk_cs *cs,
                                     const struct hk_cmd_buffer *source,
                                     uint16_t *preceding_kinds);

/* Whether an empty suspend/resume fixup pass matches `other`'s attachments
 * and geometry. */
bool hk_render_pack_fixup_matches(const struct hk_render_pack_pass *fixup,
                                  const struct hk_render_pack_pass *other);

/* Whether `cmd`'s tail may be written: recorded without SIMULTANEOUS_USE,
 * with room for a stream link at its terminate record. */
bool hk_render_pack_tail_writable(const struct hk_cmd_buffer *cmd);

/* Writes the tail of `e`: a stream link to `target` (the next member's
 * stream, as its VDM link names it) or, with target 0, the terminate record.
 * Returns whether anything changed. */
bool hk_render_pack_write_tail(enum agx_chip chip,
                               struct hk_render_pack_edges *e,
                               uint64_t target);

/* Packet assembly for the `count` members `members`: `cs` becomes a copy of
 * the first member's stream owned by `packet` (the packet only reads what the
 * copy shares with the member), of every member's synchronization kinds and
 * vertex-half image reads, and with the synchronization of nothing yet; the
 * members are then added in order and the packet finished. The packet keeps
 * its render resource list and tile footprints across submissions. */
void hk_render_pack_init(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                         struct hk_cmd_buffer *const *members,
                         unsigned count);

/* Adds member `item` (the stream of `source`): its draws, flags and
 * resources, its synchronization (as hk_pack_fold_member() folds a compute
 * member's) and its tile footprints. When `drop_lead_ts` is true and `item`
 * carries a deferred graphics-scoped leading timestamp (`item->sync.lead_ts_defer`),
 * omit `item->timestamp.vtx_end` from the merged render and fold `item`'s
 * pre-fold vertex-half dependencies into `cs->sync.dep_ta`. */
bool hk_render_pack_add_ex(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                           const struct hk_cmd_buffer *source,
                           const struct hk_cs *item, bool first, bool last,
                           uint16_t *preceding_kinds, bool drop_lead_ts);

bool hk_render_pack_add(struct hk_cmd_buffer *packet, struct hk_cs *cs,
                        const struct hk_cmd_buffer *source,
                        const struct hk_cs *item, bool first, bool last,
                        uint16_t *preceding_kinds);

/* The exact CDM cut for a hoisted pre stream, including carried tail cuts.
 * A cut on a post stream prevents hoisting. */
struct hk_cs *hk_render_pack_pre_cdm_cut(
   const struct hk_cmd_buffer *packet, const struct hk_cs *pre,
   struct hk_cs *const last[HK_SYNC_NUM_KINDS]);

/* Map this member's CDM tail cuts using the packed streams' relative order
 * and the latest packed CDM stream of each kind from earlier members. */
void hk_render_pack_add_cdm_tail(
   struct hk_cmd_buffer *packet, const struct hk_cmd_buffer *source,
   const struct hk_cs *pre, const struct hk_cs *post,
   struct hk_cs *packed_pre, struct hk_cs *packed_post,
   struct hk_cs *last[HK_SYNC_NUM_KINDS]);

/* Bind a packed post-graphics CDM stream's in-buffer cuts onto the merged
 * render stream and, when hoisted pre-graphics CDM streams exist, the final
 * hoisted pre-graphics stream. */
void hk_render_pack_bind_post_cuts(struct hk_cs *post, struct hk_cs *render,
                                   struct hk_cs *pre_cs, unsigned n_pre);

/* The packet's stream is its command buffer's latest of every kind it is. */
void hk_render_pack_finish(struct hk_cmd_buffer *packet, struct hk_cs *cs);

/* Submit-time coalescing of contiguous hoisted robust-index pre_cs CDM streams
 * inside a render packet into one CDM command. */
struct hk_device;
struct hk_rpack_pre_group {
   unsigned first;
   unsigned count;
   /* Of the stream, behind the flush in front of it (hk_cs::host_write_flush). */
   size_t offset;
   size_t bytes;
};

bool hk_render_pack_pre_cs_coalesce_eligible(const struct hk_device *dev,
                                             const struct hk_cs *cs,
                                             const uint8_t *terminate,
                                             size_t terminate_size,
                                             bool alias_scope);

size_t hk_render_pack_pre_cs_plan(const struct hk_device *dev,
                                  const struct hk_cs *pre_cs, unsigned n_pre,
                                  const uint8_t *terminate,
                                  size_t terminate_size, bool alias_scope,
                                  size_t base_offset,
                                  struct hk_rpack_pre_group *groups,
                                  unsigned *group_count_out);

unsigned hk_render_pack_pre_cs_coalesce(
   const struct hk_device *dev, struct hk_cmd_buffer *pkt_cmd,
   struct hk_cs *render_cs, struct hk_cs *pre_cs, unsigned n_pre,
   struct hk_cs *post_cs, unsigned n_post,
   const struct hk_rpack_pre_group *groups, unsigned group_count,
   uint8_t *buf_cpu, uint64_t buf_gpu, const uint8_t *terminate,
   size_t terminate_size);

/* Half-open GPU VA interval [lo, hi) (lo < hi) of an ALIAS_BIT image
 * transitioned from UNDEFINED before the command buffer's head render pass. */
struct hk_render_pack_va_range {
   uint64_t lo;
   uint64_t hi;
};

/* Exact per-plane GPU VA overlap check between two images (covering every
 * plane's full layout.size_B including compression metadata). Fails closed
 * (returns true) on NULL, identity, sparse, AX03 shadow, external/imported/
 * exported backing, zero planes, unbound planes, or address overflow. */
struct hk_image;
bool hk_image_va_unknown_or_external(const struct hk_image *image);
bool hk_images_va_overlap_exact(const struct hk_image *a,
                                const struct hk_image *b);

/* Record all GPU VA plane intervals of an UNDEFINED-transitioned ALIAS_BIT
 * image into a sorted, disjoint, coalesced dynarray of
 * `struct hk_render_pack_va_range`. Fails closed by setting `*overflow = true`
 * if `image` has unknown/external/sparse/unbound/wrapping VA or on OOM. */
void hk_render_pack_note_undef_alias_image(struct util_dynarray *ranges,
                                           bool *overflow,
                                           const struct vk_image *image);

/* Whether any attachment (or resolve attachment) of `pass` may alias any of
 * the recorded `undef_alias` VA ranges. Fails closed when `overflow` is set or
 * when any attachment has unknown/external/sparse/unbound/wrapping VA while
 * at least one range is recorded. */
bool hk_render_pack_pass_aliases_va_ranges(
   const struct hk_render_pack_pass *pass, const struct util_dynarray *ranges,
   bool overflow);

/* Record a unique transitioned ALIAS_BIT image pointer alongside its coalesced
 * VA intervals so head-pass checks can distinguish an attachment's own
 * UNDEFINED transition from a distinct overlapping aliased image. Fails closed
 * by setting `*overflow = true` on NULL or allocation failure. */
void hk_render_pack_note_undef_alias_image_ptr(struct util_dynarray *images,
                                               bool *overflow,
                                               const struct vk_image *image);

/* Like hk_render_pack_pass_aliases_va_ranges(), but permits an UNDEFINED
 * ALIAS_BIT transition of the head pass's own whole-attachment CLEAR/DONT_CARE
 * attachment in a non-resuming pass provided no distinct aliased image in
 * `undef_images` overlaps it and no LOAD/NONE/partial/resolve attachment
 * overlaps any range. Fails closed on overflow, missing image tracking,
 * RESUMING passes, or unknown/external VA. */
bool hk_render_pack_pass_aliases_va_ranges_ex(
   const struct hk_render_pack_pass *pass, const struct util_dynarray *ranges,
   const struct util_dynarray *undef_images, bool overflow,
   bool images_overflow);

/* Whether `image` may alias any attachment (or resolve attachment) of `pass`
 * via overlapping GPU VA ranges. Fails closed when VA-aware alias checking is
 * disabled or when any attachment/target image has unknown/external/sparse VA. */
bool hk_render_pack_pass_aliases_image(const struct hk_render_pack_pass *pass,
                                       const struct vk_image *image);
