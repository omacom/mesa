/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include "util/half_float.h"
#include <fenv.h>
#include <float.h>
#include <math.h>

/* This reference is valid for the lifetime of a submitted draw, just like
 * its GPU address. Do not sample application bytes during recording. */
static inline const char *
hk_cover_input_miss(struct hk_cover_input input)
{
   struct hk_device_memory *mem = input.mem;
   const char *miss = hk_cover_range_miss(mem, input.offset, input.size);
   if (miss)
      return miss;
   if (p_atomic_read(&mem->has_image_binding) &&
       !p_atomic_read(&mem->cover_image_ranges))
      return "image_alias";
   if (p_atomic_read(&mem->cover_bda)) {
      const struct hk_device *dev = (const struct hk_device *)mem->vk.base.device;
      if (!dev || p_atomic_read(&dev->cover_physical_writes))
         return unlikely(mem->cover_notes) ? "gpu_written(bda)" : "bda";
   }
   return NULL;
}

/* A pending snapshot is visible only to the queue preparing it, and
 * only for operations following that copy in the original submission. */
struct hk_cover_order {
   const struct hk_cover_shadow *pending;
   const struct hk_queue *queue;
   uint32_t cmd_index, copy_count;
   struct hk_cover_detail *detail;
};

static inline bool
hk_cover_visible(const struct hk_cover_shadow *s, struct hk_cover_order order)
{
   if (s->rewritten && s->writer != order.queue)
      return false;
   for (const struct hk_cover_shadow *p = order.pending; p; p = p->submit_next) {
      if (p == s)
         return p->cmd_index < order.cmd_index ||
                (p->cmd_index == order.cmd_index && p->copy_index < order.copy_count);
   }
   return !s->transient && p_atomic_read(&s->ready);
}

/* A host-visible intermediate can be overwritten by the host after this
 * submission. Use only its ordered pending bytes, never publish them or
 * fall through to a stale CPU map for any part of a GPU destination. */
static inline const uint8_t *
hk_cover_resolve(struct hk_cover_input input, uint32_t *available,
                 struct hk_cover_order order, const char **miss, bool copying)
{
   struct hk_device_memory *mem = input.mem;
   *available = input.size;
   if (!mem)
      return NULL;

   if (mem->cover_private || unlikely(p_atomic_read(&mem->cover_transient))) {
      const uint8_t *map = NULL;
      bool gpu = mem->cover_private;
      simple_mtx_lock(&mem->shader_reach.lock);
      for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
         if (input.offset >= s->offset + s->size ||
             s->offset >= input.offset + input.size)
            continue;
         gpu = true;
         uint64_t off = input.offset - s->offset;
         if (off < s->size && !s->invalid && hk_cover_visible(s, order)) {
            *available = MIN2(input.size, s->size - off);
            map = s->data + off;
            break;
         }
      }
      if (gpu && miss && (!map || *available != input.size))
         *miss = mem->cover_shadows ? "private src_snap_miss=1"
                                     : "private src_has_snap=0";
      simple_mtx_unlock(&mem->shader_reach.lock);
      if (gpu)
         return map;
   }
   if (!copying && !p_atomic_read(&mem->cover_mapped))
      return NULL;
   /* The application may move its mapping. Use only the independent
    * whole-BO mapping retained until FreeMemory. */
   const uint8_t *map = hk_device_memory_copy_map(mem);
   if (!map && miss)
      *miss = "map";
   return map ? map + input.offset : NULL;
}

static inline const uint8_t *
hk_cover_map(struct hk_cover_input input, uint32_t *available,
             struct hk_cover_order order)
{
   return hk_cover_resolve(input, available, order, NULL, false);
}

struct hk_cover_copy {
   struct hk_cover_input src, dst; /* NULL src.mem for inline updates. */
   struct hk_cover_shadow *shadow;
   bool staging;
};

/* Preserve the destination veto in two-hop frame anatomy notes. */
static inline const char *
hk_cover_destination_miss(struct hk_cover_input input)
{
   const char *miss = hk_cover_input_miss(input);
   if (!miss)
      return NULL;
   if (unlikely(input.mem->cover_notes)) {
      if (!strcmp(miss, "image_alias"))
         return "dst_image_alias";
      if (!strcmp(miss, "gpu_written(bda)"))
         return "dst_bda";
      if (!strcmp(miss, "gpu_written(storage)"))
         return "dst_storage";
   }
   return "dst_written";
}

/* Keep ordered transfers separate from sticky allocation hazards. A marker
 * records an unknown transfer without ever supplying bytes. A later small
 * staging upload may replace it in submission order, never recording order. */
static inline const char *
hk_cover_reserve_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                      const struct hk_buffer *dst, const VkBufferCopy2 *r,
                      const void *inline_data)
{
   struct hk_device_memory *mem = dst->va_bind_mem;
   const bool marker = !src && !inline_data;
   const bool staging = dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
   if (!mem || (marker && !staging) ||
       (!mem->cover_private && (!staging || (!marker && r->size > 256) ||
                                !mem->cover_size || mem->cover_reject)))
      return "dst_not_private";
   if (!r->size || r->size > HK_COVER_COPY_MAX)
      return "size";
   if (r->dstOffset > dst->vk.size || r->size > dst->vk.size - r->dstOffset ||
       !dst->va_bind_tracked)
      return "dst_range";
   if (!(dst->vk.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)))
      return "dst_usage";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return "reusable";
   struct hk_cover_input from = {0};
   if (!inline_data && !marker) {
      if (!src->va_bind_mem || !src->va_bind_mem->cover_size ||
          !src->va_bind_tracked)
         return "untracked";
      if (src->va_bind_mem->cover_reject)
         return src->va_bind_mem->cover_reject;
      if (r->srcOffset > src->vk.size || r->size > src->vk.size - r->srcOffset)
         return "src_range";
      from = (struct hk_cover_input){
         src->va_bind_mem, src->va_bind_lo + r->srcOffset, r->size,
      };
      const char *miss = hk_cover_input_miss(from);
      if (miss)
         return miss;
   }
   struct hk_cover_input to = {mem, dst->va_bind_lo + r->dstOffset, r->size};
   const char *miss = hk_cover_destination_miss(to);
   if (miss)
      return miss;

   simple_mtx_lock(&mem->shader_reach.lock);
   /* Preserve space for small forwarding copies even after a full pool
    * upload. All snapshots still count against the global device cap. */
   const unsigned max_bytes =
      HK_COVER_SHADOW_BUDGET + (to.size <= 256 ? 16384 : 0);
   const unsigned max_count = to.size <= 256 ? 128 : 64;
   const unsigned payload = marker ? 0 : to.size;
   unsigned n = 0, bytes = payload;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      bytes += s->marker ? 0 : s->size;
      if (++n >= max_count || bytes > max_bytes ||
          ((!staging || (!marker && to.size > 256)) &&
           to.offset < s->offset + s->size && s->offset < to.offset + to.size)) {
         simple_mtx_unlock(&mem->shader_reach.lock);
         return n >= max_count || bytes > max_bytes ? "budget" : "overlap";
      }
   }
   /* Charge before allocating, across all memory objects. Leave room for
    * small second hops even when the staging pools fill the budget. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t charge = sizeof(struct hk_cover_shadow) + payload;
   const uint32_t limit = HK_COVER_DEVICE_BUDGET - (to.size > 4096 ? 65536 : 0);
   uint32_t used;
   do {
      used = p_atomic_read(&dev->cover_shadow_bytes);
      if (used > limit - charge) {
         simple_mtx_unlock(&mem->shader_reach.lock);
         return "device_budget";
      }
   } while (p_atomic_cmpxchg(&dev->cover_shadow_bytes, used, used + charge) != used);

   struct hk_cover_shadow *shadow = calloc(1, charge);
   struct hk_cover_copy *copy = shadow ?
      util_dynarray_grow(&cmd->cover_copies, struct hk_cover_copy, 1) : NULL;
   if (!copy) {
      p_atomic_add(&dev->cover_shadow_bytes, -(int)charge);
      free(shadow);
      simple_mtx_unlock(&mem->shader_reach.lock);
      return "oom";
   }
   /* pData expires on return from CmdUpdateBuffer. Keep the bytes private
    * until this command reaches its ordinal in a successful submission. */
   if (inline_data)
      memcpy(shadow->data, inline_data, to.size);
   shadow->marker = marker;
   shadow->invalid = marker;
   shadow->transient = !mem->cover_private;
   if (shadow->transient)
      p_atomic_set(&mem->cover_transient, true);
   shadow->dev = dev;
   shadow->refs = 1;
   shadow->offset = to.offset;
   shadow->size = to.size;
   shadow->next = mem->cover_shadows;
   mem->cover_shadows = shadow;
   *copy = (struct hk_cover_copy){from, to, shadow, staging};
   simple_mtx_unlock(&mem->shader_reach.lock);
   return NULL;
}

/* Record the immediate producer while its allocation is still live. */
static inline struct hk_cover_copy_note
hk_cover_copy_failure(struct hk_cmd_buffer *cmd, uint64_t size, const char *why,
                      struct hk_device_memory *src, uint64_t offset)
{
   struct hk_cover_copy_note note = {
      .size = size, .owner = (uintptr_t)cmd, .reason = why,
   };
   if (src && src->cover_notes && !strcmp(why, "gpu_written(copy)")) {
      struct hk_cover_copy_note prev = hk_cover_copy_detail(src, offset, size);
      note.src_copy_size = prev.size;
      note.src_reason = prev.src_reason ? prev.src_reason : prev.reason;
   }
   return note;
}

static inline void
hk_cover_note_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                   const struct hk_buffer *dst, const VkBufferCopy2 *r)
{
   const char *why = hk_cover_reserve_copy(cmd, src, dst, r, NULL);
   if (!why)
      return;
   if ((dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
       !hk_cover_reserve_copy(cmd, NULL, dst, r, NULL))
      return;
   if (dst->va_bind_mem && dst->va_bind_mem->cover_notes &&
       dst->va_bind_tracked && r->dstOffset < dst->vk.size) {
      struct hk_cover_copy_note note = hk_cover_copy_failure(
         cmd, r->size, why, src ? src->va_bind_mem : NULL,
         src ? src->va_bind_lo + r->srcOffset : 0);
      hk_cover_note_range_ex(dst->va_bind_mem, dst->va_bind_lo + r->dstOffset,
                             r->size, HK_COVER_WRITE_COPY, note);
   } else {
      hk_cover_buffer_write_range(dst, r->dstOffset, r->size, HK_COVER_WRITE_COPY);
   }
}

static inline void
hk_cover_note_update(struct hk_cmd_buffer *cmd, const struct hk_buffer *dst,
                     uint64_t offset, uint64_t size, const void *data)
{
   const VkBufferCopy2 r = {.dstOffset = offset, .size = size};
   if (hk_cover_reserve_copy(cmd, NULL, dst, &r, data) &&
       hk_cover_reserve_copy(cmd, NULL, dst, &r, NULL))
      hk_cover_buffer_write_range(dst, offset, size, HK_COVER_WRITE_UPDATE);
}

static inline void
hk_cover_note_fill(struct hk_cmd_buffer *cmd, const struct hk_buffer *dst,
                   uint64_t offset, uint64_t size)
{
   const VkBufferCopy2 r = {.dstOffset = offset, .size = size};
   if (hk_cover_reserve_copy(cmd, NULL, dst, &r, NULL))
      hk_cover_buffer_write_range(dst, offset, size, HK_COVER_WRITE_FILL);
}

/* Retire older versions before resolving subsequent readers. Invalidate
 * the entire old upload even on a partial overwrite. Earlier draws in the
 * same submit may lose a proof but cannot see the later version. A replay
 * or unordered writer permanently disqualifies the affected range. */
static inline const char *
hk_cover_claim_copy(struct hk_cover_copy *copy, const struct hk_queue *queue)
{
   struct hk_device_memory *mem = copy->dst.mem;
   struct hk_cover_shadow *s = copy->shadow;
   const char *why = NULL;
   simple_mtx_lock(&mem->shader_reach.lock);
   if (s->claimed) {
      why = "replay";
   } else {
      s->claimed = true;
      s->writer = queue;
      for (struct hk_cover_shadow *old = mem->cover_shadows; old; old = old->next) {
         if (old == s || !old->claimed || s->offset >= old->offset + old->size ||
             old->offset >= s->offset + s->size)
            continue;
         old->invalid = true;
         s->rewritten = true;
         if (old->writer != queue)
            why = "cross_queue";
      }
   }
   simple_mtx_unlock(&mem->shader_reach.lock);
   return why;
}

/* The source need only live until submission completes. Never look it up
 * through an old command buffer after the kernel can signal completion. */
static inline void
hk_cover_prepare_copies(struct hk_cmd_buffer *cmd, unsigned cmd_index, bool inputs_ready,
                        struct hk_cover_shadow **pending, const struct hk_queue *queue)
{
   unsigned ordinal = 0;
   util_dynarray_foreach(&cmd->cover_copies, struct hk_cover_copy, copy) {
      struct hk_cover_shadow *s = copy->shadow;
      unsigned index = ordinal++;
      const char *why = hk_cover_claim_copy(copy, queue);
      const bool ordered_staging = !why && copy->staging;
      if (!why && s->marker)
         continue;
      if (!why)
         why = !inputs_ready ? "dependency"
               : copy->src.mem ? hk_cover_input_miss(copy->src) : NULL;
      if (!why)
         why = hk_cover_destination_miss(copy->dst);
      if (!why && copy->src.mem) {
         /* Only earlier ordinals are visible. Unlike a draw binding, the
          * source must supply all bytes from one immutable upload. */
         struct hk_cover_order order = {
            .pending = *pending, .queue = queue,
            .cmd_index = cmd_index, .copy_count = index,
         };
         uint32_t available;
         const uint8_t *map = hk_cover_resolve(copy->src, &available, order,
                                               &why, true);
         if (!why)
            memcpy(s->data, map, s->size);
      }
      if (why) {
         /* An ordered staging write with unavailable bytes has already
          * retired older versions. Leave this one unpublished, like a
          * marker. Replays and unordered writers still poison the range. */
         if (ordered_staging)
            continue;
         struct hk_cover_copy_note note = hk_cover_copy_failure(
            cmd, s->size, why, copy->src.mem, copy->src.offset);
         hk_cover_note_range_ex(copy->dst.mem, s->offset, s->size,
                                HK_COVER_WRITE_COPY, note);
         continue;
      }
      s->cmd_index = cmd_index;
      s->copy_index = index;
      p_atomic_inc(&s->refs);
      s->submit_next = *pending;
      *pending = s;
   }
}

static inline void
hk_cover_finish_copies(struct hk_cover_shadow *pending, bool success)
{
   /* Publish globally only on success. Never dereference a submitted CB
    * or allocation after the kernel can signal completion. */
   while (pending) {
      struct hk_cover_shadow *s = pending;
      pending = s->submit_next;
      if (success && !s->transient)
         p_atomic_set(&s->ready, true);
      hk_cover_shadow_unref(s);
   }
}

/* For a dynamic descriptor, require the original address and the entire
 * offset-adjusted range to lie in the same live binding. A neighbouring
 * buffer in the same slab must never extend the descriptor's bounds. */
static inline const char *
hk_cover_bind(struct hk_device *dev, struct hk_cover_input *input,
              struct hk_addr_range range, uint32_t usage, uint64_t original)
{
   if (!range.range || range.range > INT32_MAX || original > range.addr ||
       range.addr > UINT64_MAX - range.range)
      return "bounds";

   const char *miss = "memory";
   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node = rb_tree_search(&dev->cover_inputs, &original,
                                         hk_cover_input_compare);
   bool rejected = !node;
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      const uint64_t base = hk_device_memory_addr(mem);
      const uint64_t offset = range.addr - base;
      rejected = mem->cover_reject != NULL;
      if (!rejected) {
         miss = "bounds";
         list_for_each_entry(struct hk_buffer, buf, &mem->buffer_va_binds,
                             va_bind_link) {
            if (original - base < buf->va_bind_lo ||
                offset >= buf->va_bind_hi ||
                range.range > buf->va_bind_hi - offset)
               continue;
            if (!(buf->vk.usage & usage)) {
               miss = "usage";
               continue;
            }
            *input = (struct hk_cover_input){mem, offset, range.range};
            miss = hk_cover_input_miss(*input);
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   if (unlikely(rejected && dev->frame_anatomy))
      hk_frame_anatomy_cover_miss(dev, original, usage);
   return miss;
}

/* A push layout need not survive recording. Keep the offset the shader
 * was compiled to read (+1, reserving zero for an unknown binding). */
static inline uint16_t
hk_cover_push_ubo(const struct hk_descriptor_set_layout *layout, unsigned binding)
{
   if (!(layout->vk.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) ||
       binding >= layout->binding_count)
      return 0;
   const struct hk_descriptor_set_binding_layout *b = &layout->binding[binding];
   if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b->array_size != 1 ||
       b->flags || b->stride != sizeof(struct hk_buffer_address) ||
       b->offset >= UINT16_MAX)
      return 0;
   return b->offset + 1;
}

static inline const char *
hk_cover_bind_ubo(struct hk_device *dev, struct hk_cover_input *input,
                  const struct hk_descriptor_state *desc,
                  const struct hk_vs_position *position, unsigned ubo,
                  uint32_t first_instance)
{
   const struct hk_position_ubo p = position->ubos[ubo];
   if (first_instance && p.instance_stride &&
       (first_instance > UINT16_MAX || p.instance_stride == UINT32_MAX))
      return "first_instance";
   const uint64_t offset = p.offset + (uint64_t)first_instance * p.instance_stride;
   if (p.set >= HK_MAX_SETS)
      return "ubo_type";
   const uint32_t bit = BITFIELD_BIT(p.set);
   if ((desc->buffer_active | desc->uab_sets_mask) & bit)
      return "ubo_mutable";

   struct hk_buffer_address addr;
   uint64_t original;
   if (desc->push_active & bit) {
      const struct hk_push_descriptor_set *push = desc->push[p.set];
      if (!push || !p.push_ubo || push->size > sizeof(push->data))
         return "ubo_type";
      const uint32_t off = p.push_ubo - 1;
      if (off > push->size || sizeof(addr) > push->size - off)
         return "bounds";
      memcpy(&addr, push->data + off, sizeof(addr));
      original = addr.base_addr;
   } else {
      const struct hk_descriptor_set *set = desc->sets[p.set];
      if (!set || set->update_after_bind || !set->layout ||
          set->layout->has_update_after_bind ||
          p.binding >= set->layout->binding_count)
         return "ubo_type";
      const struct hk_descriptor_set_binding_layout *b =
         &set->layout->binding[p.binding];
      if (b->array_size != 1 || b->flags)
         return "ubo_type";
      if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
         /* hk_bind_descriptor_sets already added the dynamic offset, on
          * both the full bind and the offset-only fast path. */
         const unsigned j = b->dynamic_buffer_index;
         const unsigned slot = desc->root.set_dynamic_buffer_start[p.set] + j;
         if (!(desc->dynbuf_valid_mask & bit) ||
             j >= set->layout->vk.dynamic_descriptor_count ||
             slot >= HK_MAX_DYNAMIC_BUFFERS || slot >= desc->dynamic_buffer_end)
            return "bounds";
         addr = desc->root.dynamic_buffers[slot];
         original = set->dynamic_buffers[j].base_addr;
         if (addr.base_addr < original || addr.base_addr - original > UINT32_MAX ||
             addr.size != set->dynamic_buffers[j].size)
            return "bounds";
      } else {
         if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || !set->mapped_ptr ||
             b->stride != sizeof(addr) || b->offset > set->size ||
             sizeof(addr) > set->size - b->offset)
            return "ubo_type";
         memcpy(&addr, (const uint8_t *)set->mapped_ptr + b->offset, sizeof(addr));
         original = addr.base_addr;
      }
   }
   uint32_t bytes = 0;
   u_foreach_bit64(i, position->program.loads[ubo]) {
      uint32_t offset = position->program.word[i];
      if (offset > UINT32_MAX - 4 || (offset & 3))
         return "bounds";
      bytes = MAX2(bytes, offset + 4);
   }
   if (addr.sparse_map_page || offset > addr.size ||
       addr.size - offset < bytes || ((addr.base_addr | offset) & 3))
      return "bounds";
   const char *miss =
      hk_cover_bind(dev, input, (struct hk_addr_range){addr.base_addr, addr.size},
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, original);
   if (!miss) {
      input->offset += offset;
      input->size = bytes;
   }
   return miss;
}

/* Shader binaries contain the program, so check every index before using
 * it. In particular, a source may only refer to an earlier instruction. */
static inline bool
hk_cover_register(const struct hk_position_program *p, unsigned reg,
                  unsigned count, unsigned components)
{
   return reg < components || (reg >= 4 && reg < 4 + p->words) ||
          (reg >= HK_POS_FIRST_OP && reg < HK_POS_FIRST_OP + count);
}

static inline bool
hk_cover_program_valid(const struct hk_position_program *p, unsigned components)
{
   if (p->count > HK_POS_OPS || p->words > HK_POS_WORDS ||
       (p->loads[0] & p->loads[1]) ||
       ((p->loads[0] | p->loads[1]) >> p->words))
      return false;
   for (unsigned i = 0; i < p->count; ++i) {
      struct hk_position_instr op = p->ops[i];
      if (!hk_cover_register(p, op.a, i, components) ||
          !hk_cover_register(p, op.b, i, components) ||
          !hk_cover_register(p, op.c, i, components))
         return false;
   }
   for (unsigned i = 0; i < 4; ++i) {
      if (!hk_cover_register(p, p->output[i], p->count, components))
         return false;
   }
   return true;
}

static inline const char *
hk_cover_record(struct hk_cmd_buffer *cmd, struct hk_cover_draw *out,
                const struct hk_vs_position *p, struct agx_draw draw,
                enum hk_vs_cover_shape shape, enum hk_vs_cover_winding required)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   if (agx_is_indirect(draw.b) || draw.b.count[1] != 1 ||
       draw.restart || p->components < 2 || p->components > 4 ||
       !hk_cover_program_valid(&p->program, p->components) ||
       draw.b.count[0] != (shape == HK_VS_COVER_TRI3 ? 3 :
                           shape == HK_VS_COVER_QUAD6_LIST ? 6 : 4) ||
       !vi || p->attrib >= 32 || !(vi->attributes_valid & BITFIELD_BIT(p->attrib)))
      return "vertex";

   struct vk_vertex_attribute_state a = vi->attributes[p->attrib];
   if (a.binding >= AGX_MAX_VBUFS || !(vi->bindings_valid & BITFIELD_BIT(a.binding)) ||
       vi->bindings[a.binding].input_rate != VK_VERTEX_INPUT_RATE_VERTEX)
      return "vertex";
   unsigned n, elem = 4;
   switch (a.format) {
   case VK_FORMAT_R32G32_SFLOAT: n = 2; break;
   case VK_FORMAT_R32G32B32_SFLOAT: n = 3; break;
   case VK_FORMAT_R32G32B32A32_SFLOAT: n = 4; break;
   case VK_FORMAT_R16G16_SFLOAT: n = 2; elem = 2; break;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SNORM: n = 4; elem = 2; break;
   default: return "attr_fmt";
   }
   uint32_t stride = dyn->vi_binding_strides[a.binding];
   struct hk_addr_range vb = gfx->vb[a.binding];
   if (((vb.addr | a.offset | stride) & (elem - 1)) ||
       a.offset > stride || stride - a.offset < elem * n || a.offset >= vb.range)
      return "vertex";

   struct hk_cover_draw d = {
      .shape = shape, .required = required, .stride = stride, .offset = a.offset,
      .format = a.format, .width = elem * n, .components = MIN2(n, p->components),
      .first_instance = draw.start_instance, .program = p->program,
      .negative_one_to_one = dyn->vp.depth_clip_negative_one_to_one,
      .depth_clip_disabled = !vk_rasterization_state_depth_clip_enable(&dyn->rs),
      .copy_count = util_dynarray_num_elements(&cmd->cover_copies, struct hk_cover_copy),
      .count = draw.b.count[0], .first = draw.start,
   };
   const char *miss = hk_cover_bind(dev, &d.vertex, vb,
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb.addr);
   if (miss)
      goto done;
   if (draw.indexed) {
      if (dyn->ia.primitive_restart_enable ||
          (draw.index_size != AGX_INDEX_SIZE_U16 &&
           draw.index_size != AGX_INDEX_SIZE_U32))
         return "vertex";
      d.index_size = agx_index_size_to_B(draw.index_size);
      d.bias = (int32_t)draw.index_bias;
      if ((draw.index_buffer & (d.index_size - 1)) ||
          ((uint64_t)d.first + d.count) * d.index_size > draw.index_buffer_range_B)
         return "bounds";
      miss = hk_cover_bind(dev, &d.index,
                           (struct hk_addr_range){draw.index_buffer,
                                                  draw.index_buffer_range_B},
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT, draw.index_buffer);
      if (miss)
         goto done;
   }
   for (unsigned j = 0; j < HK_POS_UBOS && !miss; ++j) {
      if (p->program.loads[j])
         miss = hk_cover_bind_ubo(dev, &d.ubos[j], &gfx->descriptors, p, j,
                                  draw.start_instance);
   }
done:
   /* Retain the failed input range only for copy diagnostics. */
   if (miss && !(dev->cover_notes && !strcmp(miss, "gpu_written(copy)")))
      return miss;
   *out = d;
   return miss;
}

static inline bool
hk_cover_float(float x)
{
   uint32_t bits = fui(x) & 0x7fffffff;
   return !bits || (bits >= fui(FLT_MIN) && bits <= fui(FLT_MAX));
}

/* If the smallest nonzero bit of any term is 2^k, every partial sum
 * with magnitude at most 2^(k+24) fits in binary32. Track that limit
 * alongside the sum of absolute values, including across cancellation.
 * This allows a model-space translation in pixels well outside clip space. */
struct hk_cover_sum {
   float magnitude, limit;
   /* Preserve both factors of a rounded product through zero terms. */
   float a, b;
   bool multiple;
};

static inline struct hk_cover_sum
hk_cover_term(float x)
{
   if (x == 0)
      return (struct hk_cover_sum){.limit = FLT_MAX};
   uint32_t bits = fui(fabsf(x));
   unsigned exp = (bits >> 23) + ffs((bits & 0x7fffff) | 0x800000);
   return (struct hk_cover_sum){
      .magnitude = fabsf(x), .limit = uif(MIN2(exp, 254) << 23),
   };
}

/* Only a terminal Z can vary without changing any of the perimeter,
 * shared-edge, W or winding tests. The other coordinates must still
 * have one proven value, including through shared subexpressions. */
static inline bool
hk_cover_depth_only(const struct hk_position_program *p, unsigned i)
{
   unsigned reg = HK_POS_FIRST_OP + i;
   if (p->output[2] != reg || p->output[0] == reg || p->output[1] == reg ||
       p->output[3] == reg)
      return false;
   for (unsigned j = i + 1; j < p->count; ++j) {
      const struct hk_position_instr op = p->ops[j];
      if (op.a == reg || op.b == reg || op.c == reg)
         return false;
   }
   return true;
}

/* A double holds the exact product of two floats. Keep the grid proof for
 * long sums. For just two nonzero terms we can instead check both possible
 * contractions explicitly. Never infer coverage from a tolerance. */
static inline const char *
hk_cover_transform(float dst[4], float *reg, const struct hk_cover_draw *d,
                   unsigned *instruction)
{
   const struct hk_position_program *p = &d->program;
   float z_min = 0, z_max = 0;
   struct hk_cover_sum sums[HK_POS_FIRST_OP + HK_POS_OPS];
   for (unsigned i = 0; i < p->count; ++i) {
      *instruction = i;
      const struct hk_position_instr op = p->ops[i];
      const float a = reg[op.a], b = reg[op.b], c = reg[op.c];
      double value;
      struct hk_cover_sum sum = {0};
      switch (op.op) {
      case HK_POS_NEG:
         value = -a;
         if (op.a >= HK_POS_FIRST_OP) {
            sum = sums[op.a];
            sum.a = -sum.a;
         }
         break;
      case HK_POS_ABS:
         value = fabsf(a);
         /* A rounded product can still fuse as |a| * |b| + c. */
         if (op.a >= HK_POS_FIRST_OP && sums[op.a].a) {
            sum = sums[op.a];
            sum.a = fabsf(sum.a);
            sum.b = fabsf(sum.b);
         }
         break;
      case HK_POS_SAT: value = CLAMP(a, 0.0f, 1.0f); break;
      case HK_POS_MIN: value = MIN2(a, b); break;
      case HK_POS_MAX: value = MAX2(a, b); break;
      case HK_POS_DIV:
      case HK_POS_RCP: {
         float divisor = op.op == HK_POS_DIV ? b : a;
         if (divisor == 0 || (fui(divisor) & 0x7fffff) || fabsf(divisor) > 0x1p126f)
            return "divisor";
         value = (op.op == HK_POS_DIV ? (double)a : 1.0) / divisor;
         break;
      }
      case HK_POS_MUL:
      case HK_POS_FMA:
      case HK_POS_ADD:
      case HK_POS_SUB: {
         const bool mul = op.op == HK_POS_MUL || op.op == HK_POS_FMA;
         const double product = mul ? (double)a * b : a;
         if (fabs(product) > FLT_MAX || (product && fabs(product) < FLT_MIN))
            return "product_range";
         float x = product;
         struct hk_cover_sum left = mul || op.a < HK_POS_FIRST_OP
                                      ? hk_cover_term(x) : sums[op.a];
         if (product != x) {
            if (fegetround() != FE_TONEAREST)
               return "rounding_mode";
            left.a = a;
            left.b = b;
         }
         if (op.op == HK_POS_MUL) {
            sum = left;
            value = x;
            break;
         }
         const float y = mul ? c : op.op == HK_POS_SUB ? -b : b;
         const unsigned r = mul ? op.c : op.b;
         struct hk_cover_sum right = r < HK_POS_FIRST_OP ? hk_cover_term(y) : sums[r];
         if (op.op == HK_POS_SUB)
            right.a = -right.a;
         value = (double)x + y;
         if (left.magnitude == 0 || right.magnitude == 0) {
            sum = left.magnitude == 0 ? right : left;
            break;
         }
         sum.multiple = true;
         if (left.a || right.a) {
            /* Three or more terms could be reassociated. */
            if (left.multiple || right.multiple || fabs(value) > FLT_MAX)
               return "rounded_chain";
            const float rounded = value;
            /* Even when a*b is exact, c can itself be a rounded
             * product. Either product could fuse with the other term. */
            const float l = left.a ? fmaf(left.a, left.b, y) : rounded;
            const float r = right.a ? fmaf(right.a, right.b, x) : rounded;
            if (l != rounded || r != rounded) {
               if (!hk_cover_depth_only(p, i) || !hk_cover_float(l) ||
                   !hk_cover_float(r))
                  return "contraction";
               z_min = MIN3(rounded, l, r);
               z_max = MAX3(rounded, l, r);
            }
            value = rounded;
            sum.magnitude = FLT_MAX;
            sum.limit = FLT_MIN; /* Reject another nonzero addend. */
            break;
         }
         sum.limit = MIN2(left.limit, right.limit);
         double magnitude = (double)left.magnitude + right.magnitude;
         if (sum.limit < FLT_MIN * 0x1p24f || magnitude > sum.limit)
            return "sum_grid";
         sum.magnitude = magnitude;
         break;
      }
      default: return "opcode";
      }
      if (fabs(value) > FLT_MAX || (double)(float)value != value ||
          !hk_cover_float((float)value))
         return "result_range";
      reg[HK_POS_FIRST_OP + i] = value;
      sums[HK_POS_FIRST_OP + i] = sum.limit ? sum : hk_cover_term(value);
   }
   for (unsigned i = 0; i < 4; ++i)
      dst[i] = reg[p->output[i]];
   if (!(dst[3] > 0))
      return "w<=0";
   /* Pass the offending endpoint through to the usual Z clip test
    * and its diagnostic. Zero is inside both clip conventions. */
   if (!d->depth_clip_disabled) {
      if (z_min < (d->negative_one_to_one ? -dst[3] : 0))
         dst[2] = z_min;
      else if (z_max > dst[3])
         dst[2] = z_max;
   }
   return NULL;
}

static inline const char *
hk_cover_evaluate_ordered(const struct hk_cover_draw *d, struct hk_cover_order order)
{
   order.copy_count = d->copy_count;
   const char *miss = hk_cover_input_miss(d->vertex);
   if (!miss && d->index.mem)
      miss = hk_cover_input_miss(d->index);
   if (miss)
      return miss;
   uint32_t vb_size, ib_size;
   const uint8_t *vb = hk_cover_map(d->vertex, &vb_size, order);
   const uint8_t *ib = hk_cover_map(d->index, &ib_size, order);
   if (!vb || (d->index_size && !ib))
      return (!vb && d->vertex.mem->cover_private) ||
             (!ib && d->index.mem && d->index.mem->cover_private)
                ? "no_static_copy" : "unmapped";
   if (d->count != (d->shape == HK_VS_COVER_TRI3 ? 3 :
                    d->shape == HK_VS_COVER_QUAD6_LIST ? 6 : 4) ||
       (ib && ((uint64_t)d->first + d->count) * d->index_size > ib_size))
      return "bounds";

   /* Fetch each referenced word once, even across shared subexpressions. */
   const struct hk_position_program *p = &d->program;
   float reg[HK_POS_FIRST_OP + HK_POS_OPS];
   for (unsigned j = 0; j < HK_POS_UBOS; ++j) {
      if (!p->loads[j])
         continue;
      struct hk_cover_input input = d->ubos[j];
      miss = hk_cover_input_miss(input);
      if (miss)
         return miss;
      uint32_t size;
      const uint8_t *ub = hk_cover_map(input, &size, order);
      if (!ub)
         return input.mem->cover_private ? "no_static_copy" : "unmapped";
      if (size < input.size)
         return "bounds";
      u_foreach_bit64(i, p->loads[j])
         memcpy(&reg[4 + i], ub + p->word[i], 4);
   }
   for (unsigned i = 0; i < p->words; ++i) {
      if (!((p->loads[0] | p->loads[1]) & BITFIELD64_BIT(i)))
         reg[4 + i] = uif(p->word[i]);
      if (!hk_cover_float(reg[4 + i])) {
         if (order.detail) {
            int slot = p->loads[0] & BITFIELD64_BIT(i) ? 0 :
                       p->loads[1] & BITFIELD64_BIT(i) ? 1 : -1;
            snprintf(order.detail->text, sizeof(order.detail->text),
                     "non_finite_or_denorm word=%u ubo=%d off=%" PRIu64 " bits=%08x",
                     i, slot, slot < 0 ? 0 : d->ubos[slot].offset + p->word[i],
                     fui(reg[4 + i]));
         }
         return "transform";
      }
   }

   float pos[6][4];
   for (unsigned i = 0; i < d->count; ++i) {
      int64_t index = (int64_t)d->first + i;
      if (ib) {
         uint32_t raw = 0;
         memcpy(&raw, ib + index * d->index_size, d->index_size);
         index = (int64_t)raw + d->bias;
      }
      if (index < 0 || index > INT32_MAX)
         return "bounds";
      uint64_t off = d->offset + (uint64_t)index * d->stride;
      if (off > vb_size || d->width > vb_size - off)
         return "bounds";

      /* Vulkan fills absent Z/W with 0/1, including vec4 shader inputs
       * backed by two-component formats. Only admit exact SNORM endpoints. */
      reg[2] = 0;
      reg[3] = 1;
      if (d->format == VK_FORMAT_R16G16_SFLOAT ||
          d->format == VK_FORMAT_R16G16B16A16_SFLOAT ||
          d->format == VK_FORMAT_R16G16B16A16_SNORM) {
         for (unsigned j = 0; j < d->components; ++j) {
            uint16_t bits;
            memcpy(&bits, vb + off + 2 * j, 2);
            if (d->format == VK_FORMAT_R16G16B16A16_SNORM) {
               int16_t v = bits;
               if (v && v > -32767 && v < 32767)
                  return "attr_snorm";
               reg[j] = v < 0 ? -1 : v > 0;
            } else {
               if ((bits & 0x7fff) && (bits & 0x7fff) < 0x400)
                  return "attr_denorm";
               reg[j] = _mesa_half_to_float(bits);
            }
         }
      } else {
         memcpy(reg, vb + off, 4 * d->components);
      }
      for (unsigned j = 0; j < d->components; ++j) {
         if (!hk_cover_float(reg[j])) {
            if (order.detail)
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "non_finite_or_denorm v=%u channel=%u bits=%08x",
                        i, j, fui(reg[j]));
            return "transform";
         }
      }
      unsigned instruction = 0;
      miss = hk_cover_transform(pos[i], reg, d, &instruction);
      if (miss) {
         if (order.detail) {
            if (!strcmp(miss, "w<=0")) {
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "%s v=%u xyzw=[%.9g,%.9g,%.9g,%.9g]", miss, i,
                        pos[i][0], pos[i][1], pos[i][2], pos[i][3]);
            } else {
               struct hk_position_instr op = p->ops[instruction];
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "%s v=%u op=%u:%u a=%.9g b=%.9g c=%.9g", miss, i,
                        instruction, op.op, reg[op.a], reg[op.b], reg[op.c]);
            }
         }
         return "transform";
      }
      /* Only XYW enters the perimeter test. Normalize the accepted depth
       * interval to the standard clip convention for that helper. */
      if (d->depth_clip_disabled ||
          (d->negative_one_to_one && pos[i][2] >= -pos[i][3] && pos[i][2] < 0))
         pos[i][2] = 0;
   }

   enum hk_vs_cover_winding winding;
   if (!hk_vs_buffer_coverage(pos, d->shape, &winding)) {
      if (order.detail) {
         float x0 = FLT_MAX, x1 = -FLT_MAX, y0 = FLT_MAX, y1 = -FLT_MAX;
         for (unsigned i = 0; i < d->count; ++i) {
            float w = pos[i][3], z = pos[i][2];
            if (z < 0 || z > w) {
               snprintf(order.detail->text, sizeof(order.detail->text),
                        "z_clip v=%u z=%.9g w=%.9g", i, z, w);
               return "coverage";
            }
            float x = pos[i][0] / w, y = pos[i][1] / w;
            x0 = MIN2(x0, x);
            x1 = MAX2(x1, x);
            y0 = MIN2(y0, y);
            y1 = MAX2(y1, y);
         }
         snprintf(order.detail->text, sizeof(order.detail->text),
                  "ndc_bbox=[%.9g,%.9g,%.9g,%.9g] w0=%.9g", x0, x1, y0, y1, pos[0][3]);
      }
      return "coverage";
   }
   return d->required && d->required != winding ? "winding" : NULL;
}

static inline const char *
hk_cover_evaluate(const struct hk_cover_draw *d)
{
   return hk_cover_evaluate_ordered(d, (struct hk_cover_order){0});
}

static inline const struct hk_bg_eot *
hk_cover_background_ordered(const struct hk_cs *cs, bool inputs_ready,
                            struct hk_cover_order order, const char **miss)
{
   const struct hk_cover_draw *d = &cs->cover_draw;
   if (unlikely(d->bg.usc)) {
      *miss = !inputs_ready ? "dependency"
              : cs->m5_continued_pass ? "continued"
                                      : hk_cover_evaluate_ordered(d, order);
      if (!*miss)
         return &d->bg;
   }
   return &cs->cr.bg.main;
}

static inline const struct hk_bg_eot *
hk_cover_background(const struct hk_cs *cs, bool inputs_ready, const char **miss)
{
   return hk_cover_background_ordered(cs, inputs_ready, (struct hk_cover_order){0}, miss);
}
