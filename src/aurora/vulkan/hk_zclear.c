/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "aurora/lib/agx_chip.h"
#include "util/os_misc.h"
#include "util/set.h"
#include "util/u_atomic.h"

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

static once_flag hk_zclear_env_once = ONCE_FLAG_INIT;
static const char *hk_zclear_stats_path;
static uint32_t hk_zclear_stats_every;

/* HK_ZCLEAR_STATS=<file>: append the counters to the file every
 * HK_ZCLEAR_STATS_EVERY submissions (1024 unless given). */
static void
hk_zclear_env_init(void)
{
   const char *every = os_get_option("HK_ZCLEAR_STATS_EVERY");
   hk_zclear_stats_every = every ? MAX2(atoi(every), 1) : 1024;
   hk_zclear_stats_path = os_get_option("HK_ZCLEAR_STATS");
   hk_zclear_stats_enabled = hk_zclear_stats_path != NULL;
}

static void
hk_zclear_init_stats_once(void)
{
   call_once(&hk_zclear_env_once, hk_zclear_env_init);
}

/* Depth layers that hold one value (struct hk_zclear_state). Gated by
 * AGX_CAP_ZCLEAR_DEPTH_LOAD so only hardware-verified chips with the
 * render-resource draw-write invalidation hook opt in. */
bool
hk_zclear_device_enabled(const struct hk_device *dev)
{
   hk_zclear_init_stats_once();
   return agx_chip_zclear_depth_load(dev->dev.chip);
}

static inline bool
hk_zclear_overlaps(const struct hk_zclear_range *r, uint64_t lo, uint64_t hi)
{
   return r->lo < hi && lo < r->hi;
}

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled || lo >= hi)
      return;

   unsigned kept = 0;
   for (unsigned i = 0; i < z->layer_count; ++i) {
      if (hk_zclear_overlaps(&z->layers[i].data, lo, hi) ||
          hk_zclear_overlaps(&z->layers[i].meta, lo, hi))
         continue;
      if (kept != i)
         z->layers[kept] = z->layers[i];
      kept++;
   }
   z->layer_count = kept;

   if (z->wrote_unknown)
      return;
   for (unsigned i = 0; i < z->range_count; ++i) {
      if (z->ranges[i].lo <= lo && hi <= z->ranges[i].hi)
         return;
   }
   if (z->range_count == HK_ZCLEAR_RANGES) {
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_ALL_RANGES);
      z->wrote_unknown = true;
      return;
   }
   z->ranges[z->range_count++] = (struct hk_zclear_range){lo, hi};
}

void
hk_zclear_write_image(struct hk_cmd_buffer *cmd, const struct hk_image *image)
{
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_zclear_write(cmd, lo, hi);
}

/* The texel and metadata ranges of `count` layers of a plane. */
static void
hk_zclear_layer_ranges(const struct hk_image *image, unsigned plane,
                       unsigned first, unsigned count,
                       struct hk_zclear_range *data,
                       struct hk_zclear_range *meta)
{
   const struct ail_layout *layout = &image->planes[plane].layout;
   const uint64_t base = hk_image_base_address(image, plane);

   *meta = (struct hk_zclear_range){0, 0};
   /* A single layer has no layer stride: the whole plane, texels and
    * metadata, as one range. */
   if (layout->depth_px == 1) {
      data->lo = base;
      data->hi = base + layout->size_B;
      return;
   }

   data->lo = base + (uint64_t)first * layout->layer_stride_B;
   data->hi = data->lo + (uint64_t)count * layout->layer_stride_B;
   if (layout->compressed) {
      meta->lo = base + layout->metadata_offset_B +
                 (uint64_t)first * layout->compression_layer_stride_B;
      meta->hi =
         meta->lo + (uint64_t)count * layout->compression_layer_stride_B;
   }
}

void
hk_zclear_write_layers(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                       unsigned plane, unsigned first, unsigned count)
{
   if (!cmd->zclear.enabled || plane >= image->plane_count)
      return;

   const struct hk_image_plane *p = &image->planes[plane];
   if (!p->addr)
      return;

   /* Only a plain two-dimensional array is laid out layer by layer the way
    * hk_zclear_layer_ranges() assumes; anything else is written whole. */
   if (image->vk.image_type != VK_IMAGE_TYPE_2D ||
       p->layout.depth_px != image->vk.array_layers ||
       p->layout.sparse_residency || !count ||
       first > image->vk.array_layers ||
       count > image->vk.array_layers - first) {
      hk_zclear_write(cmd, p->addr, p->addr + p->layout.size_B);
      return;
   }

   struct hk_zclear_range data, meta;
   hk_zclear_layer_ranges(image, plane, first, count, &data, &meta);
   hk_zclear_write(cmd, data.lo, data.hi);
   hk_zclear_write(cmd, meta.lo, meta.hi);
}

static void
hk_zclear_write_view(struct hk_cmd_buffer *cmd, VkImageView _view)
{
   VK_FROM_HANDLE(hk_image_view, view, _view);
   if (!view)
      return;

   const struct hk_image *image =
      container_of(view->vk.image, struct hk_image, vk);
   for (unsigned p = 0; p < image->plane_count; ++p) {
      hk_zclear_write_layers(cmd, image, p, view->vk.base_array_layer,
                             view->vk.layer_count);
   }
}

/* Whether a layer of the image can be tracked: one single-sample depth plane
 * without mip levels, bound to a memory object and not sparse. */
static bool
hk_zclear_image_ok(const struct hk_image *image)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   return image->vk.image_type == VK_IMAGE_TYPE_2D &&
          image->plane_count == 1 && image->vk.mip_levels == 1 &&
          image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          !(image->vk.create_flags &
            (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
             VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
             VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) &&
          image->planes[0].addr && image->planes[0].mem &&
          !image->planes[0].va && layout->compressed &&
          layout->depth_px == image->vk.array_layers &&
          !layout->sparse_residency &&
          layout->sample_count_sa == 1 &&
          (layout->format == PIPE_FORMAT_Z16_UNORM ||
           layout->format == PIPE_FORMAT_Z32_FLOAT);
}

static void
hk_zclear_describe(const struct hk_image *image, unsigned layer,
                   struct hk_zclear_layer *out)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   *out = (struct hk_zclear_layer){
      .width_px = layout->width_px,
      .height_px = layout->height_px,
      .format = layout->format,
      .mem = image->planes[0].mem,
   };
   hk_zclear_layer_ranges(image, 0, layer, 1, &out->data, &out->meta);
}

/* Whether the layer's value can be relied on when its work is submitted:
 * every GPU write its bytes can get was one a recording noted
 * (hk_device_memory_writes_are_recorded()). */
static bool
hk_zclear_layer_intact(const struct hk_zclear_layer *layer, bool exposed)
{
   const uint64_t base = hk_device_memory_addr(layer->mem);
   if (layer->data.lo < base)
      return false;

   bool intact = hk_device_memory_writes_are_recorded(
      layer->mem, layer->data.lo - base, layer->data.hi - base, exposed);
   if (intact && layer->meta.lo < layer->meta.hi) {
      intact = layer->meta.lo >= base &&
               hk_device_memory_writes_are_recorded(
                  layer->mem, layer->meta.lo - base, layer->meta.hi - base,
                  exposed);
   }
   if (!intact)
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_SUBMIT_REACHED);
   return intact;
}

static bool
hk_zclear_same_layer(const struct hk_zclear_layer *a,
                     const struct hk_zclear_layer *b)
{
   return a->data.lo == b->data.lo && a->data.hi == b->data.hi &&
          a->meta.lo == b->meta.lo && a->meta.hi == b->meta.hi &&
          a->width_px == b->width_px && a->height_px == b->height_px &&
          a->format == b->format;
}

static void
hk_zclear_add(struct hk_zclear_layer *layers, uint8_t *count,
              const struct hk_zclear_layer *layer)
{
   for (unsigned i = 0; i < *count; ++i) {
      if (hk_zclear_same_layer(&layers[i], layer)) {
         layers[i] = *layer;
         return;
      }
   }
   if (*count == HK_ZCLEAR_LAYERS) {
      memmove(&layers[0], &layers[1],
              (HK_ZCLEAR_LAYERS - 1) * sizeof(layers[0]));
      (*count)--;
   }
   layers[(*count)++] = *layer;
}

void
hk_zclear_set(struct hk_cmd_buffer *cmd, const struct hk_image *image,
              unsigned plane, unsigned first, unsigned count, uint32_t value)
{
   struct hk_zclear_state *z = &cmd->zclear;

   /* Only a clear recorded on its own (or flushed at vkEndCommandBuffer(),
    * where no later command in this buffer can overwrite it): one that runs
    * inside other work (a deferred clear flushed by work that follows it, a
    * clear a meta operation makes on the way, or a layout-transition metadata
    * init) may be followed by writes that were noted before it. */
   if (!z->enabled || z->internal_depth != 1 || cmd->sync.xfer_depth > 1 ||
       (cmd->state.deferred_clear_flushing &&
        !cmd->state.deferred_clear_flushing_at_end) ||
       cmd->in_meta || cmd->sync.brl_transition_active)
      return;
   /* Nor a clear recorded while a pass is open (the load-op clears of a
    * stream that ended empty in the middle of its pass, hk_optimize_empty_vdm()):
    * the draws that follow in the pass write the layer, and the pass was
    * noted when it began. A pass that ends empty has no such draws. */
   if (z->pass_depth)
      return;
   /* Nor one recorded under conditional rendering, whatever the kind of
    * clear: the state must not depend on which work the condition skips. */
   if (cmd->state.conditional.active)
      return;
   /* Nor while a write queued earlier is still to be emitted
    * (hk_dispatch_imm_writes()): it may land after the fill. */
   const struct hk_cs *open[] = {cmd->current_cs.cs, cmd->current_cs.pre_gfx,
                                 cmd->current_cs.post_gfx};
   for (unsigned i = 0; i < ARRAY_SIZE(open); ++i) {
      if (open[i] && open[i]->imm_writes.size)
         return;
   }
   if (plane != 0 || !hk_zclear_image_ok(image) || !count ||
       count > HK_ZCLEAR_LAYERS || first > image->vk.array_layers ||
       count > image->vk.array_layers - first)
      return;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_zclear_layer layer;
      hk_zclear_describe(image, first + i, &layer);
      layer.value = value;
      hk_zclear_add(z->layers, &z->layer_count, &layer);
   }
   hk_zclear_stat_inc(HK_ZCLEAR_STAT_SET);
}

/* A pass begins: decide whether its depth tiles may start from a value its
 * layer holds, then note what its attachments write. */
void
hk_zclear_begin_rendering(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled)
      return;
   z->pending = (struct hk_zclear_pass){0};
   if (z->pass_depth != UINT8_MAX)
      z->pass_depth++;

   const VkRenderingAttachmentInfo *depth = info->pDepthAttachment;
   const VkRenderingAttachmentInfo *stencil = info->pStencilAttachment;

   /* A whole pass of its own that draws depth only, to one whole layer it
    * loads and stores. */
   if (!cmd->in_meta && !cmd->sync.xfer_depth && !z->internal_depth &&
       !info->flags && !info->viewMask && info->layerCount == 1 &&
       info->colorAttachmentCount == 0 &&
       (!stencil || stencil->imageView == VK_NULL_HANDLE) && depth &&
       depth->imageView != VK_NULL_HANDLE &&
       depth->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
       depth->storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
       depth->resolveMode == VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(hk_image_view, view, depth->imageView);
      const struct hk_image *image =
         container_of(view->vk.image, struct hk_image, vk);

      if (hk_zclear_image_ok(image) && view->vk.layer_count == 1 &&
          view->vk.base_mip_level == 0 &&
          view->vk.base_array_layer < image->vk.array_layers &&
          view->vk.format == image->vk.format &&
          info->renderArea.offset.x == 0 && info->renderArea.offset.y == 0 &&
          info->renderArea.extent.width == image->vk.extent.width &&
          info->renderArea.extent.height == image->vk.extent.height) {
         struct hk_zclear_layer want;
         hk_zclear_describe(image, view->vk.base_array_layer, &want);

         for (unsigned i = 0; i < z->layer_count; ++i) {
            if (hk_zclear_same_layer(&z->layers[i], &want)) {
               z->pending.use = HK_ZCLEAR_USE_LOCAL;
               z->pending.layer = z->layers[i];
               break;
            }
         }

         if (!z->pending.use && !z->wrote_unknown) {
            bool written = false;
            for (unsigned i = 0; i < z->range_count && !written; ++i) {
               written =
                  hk_zclear_overlaps(&want.data, z->ranges[i].lo,
                                     z->ranges[i].hi) ||
                  hk_zclear_overlaps(&want.meta, z->ranges[i].lo,
                                     z->ranges[i].hi);
            }
            if (!written) {
               z->pending.use = HK_ZCLEAR_USE_ENTRY;
               z->pending.layer = want;
               z->pending.layer.exposed = z->wrote_shader;
            }
         }

         hk_zclear_stat_inc(
            z->pending.use == HK_ZCLEAR_USE_LOCAL   ? HK_ZCLEAR_STAT_PASS_LOCAL
            : z->pending.use == HK_ZCLEAR_USE_ENTRY ? HK_ZCLEAR_STAT_PASS_ENTRY
                                                    : HK_ZCLEAR_STAT_PASS_NONE);
      }
   }

   for (unsigned i = 0; i < info->colorAttachmentCount; ++i) {
      hk_zclear_write_view(cmd, info->pColorAttachments[i].imageView);
      if (info->pColorAttachments[i].resolveMode != VK_RESOLVE_MODE_NONE) {
         hk_zclear_write_view(cmd,
                              info->pColorAttachments[i].resolveImageView);
      }
   }
   if (depth) {
      hk_zclear_write_view(cmd, depth->imageView);
      if (depth->resolveMode != VK_RESOLVE_MODE_NONE)
         hk_zclear_write_view(cmd, depth->resolveImageView);
   }
   if (stencil) {
      hk_zclear_write_view(cmd, stencil->imageView);
      if (stencil->resolveMode != VK_RESOLVE_MODE_NONE)
         hk_zclear_write_view(cmd, stencil->resolveImageView);
   }
}

/* Decides, for one submission, which passes start their depth tiles from a
 * value: the layers a command buffer leaves filled reach the passes of the
 * command buffers after it that nothing wrote in between. Every noted
 * stream gets a decision each time, so one from an earlier submission of the
 * same command buffer is never reused. */
void
hk_zclear_resolve_mode(struct hk_device *dev,
                       struct vk_command_buffer *const *cmds, unsigned count,
                       bool enabled)
{
   if (!agx_chip_zclear_depth_load(dev->dev.chip))
      return;

   /* A sparse binding can map the same memory at another address. */
   const bool allowed = enabled && p_atomic_read(&dev->sparse_used) == 0;
   struct hk_zclear_layer live[HK_ZCLEAR_LAYERS];
   uint8_t live_count = 0;

   /* For large submissions, detect duplicate command buffers in O(n) via
    * pointer sets instead of an O(n^2) scan; typical batches (<= 16) stay
    * allocation-free on the stack. */
   struct set *seen = NULL;
   struct set *dups = NULL;
   if (unlikely(allowed && count > 16)) {
      seen = _mesa_pointer_set_create(NULL);
      dups = _mesa_pointer_set_create(NULL);
      if (seen && dups) {
         for (unsigned c = 0; c < count; ++c) {
            if (_mesa_set_search(seen, cmds[c]))
               _mesa_set_add(dups, cmds[c]);
            else
               _mesa_set_add(seen, cmds[c]);
         }
      }
   }

   for (unsigned c = 0; c < count; ++c) {
      struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)cmds[c];
      struct hk_zclear_state *z = &cmd->zclear;

      /* Events can synchronize with the host inside a submission. */
      if (cmd->state.uses_events)
         live_count = 0;

      if (z->has_passes) {
         /* One decision per stream: a command buffer submitted twice at
          * once gets none. */
         bool once = allowed && z->enabled && !cmd->state.uses_events;
         if (once && count > 1) {
            if (unlikely(count > 16)) {
               once = (seen && dups) ? !_mesa_set_search(dups, cmds[c]) : false;
            } else {
               for (unsigned o = 0; o < count && once; ++o)
                  once = o == c || cmds[o] != cmds[c];
            }
         }

         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type != HK_CS_VDM || !cs->zclear.use)
               continue;

            cs->zclear.start_from_value = false;
            if (!once)
               continue;
            bool filled = false, exposed = cs->zclear.layer.exposed;
            if (cs->zclear.use == HK_ZCLEAR_USE_LOCAL) {
               filled = true;
               cs->zclear.value = cs->zclear.layer.value;
            } else {
               for (unsigned i = 0; i < live_count; ++i) {
                  if (hk_zclear_same_layer(&live[i], &cs->zclear.layer)) {
                     filled = true;
                     exposed |= live[i].exposed;
                     cs->zclear.value = live[i].value;
                     break;
                  }
               }
            }
            cs->zclear.start_from_value =
               filled && hk_zclear_layer_intact(&cs->zclear.layer, exposed);
            hk_zclear_stat_inc(cs->zclear.start_from_value
                                  ? HK_ZCLEAR_STAT_SUBMIT_VALUE
                                  : HK_ZCLEAR_STAT_SUBMIT_LOAD);
         }
      }

      if (!z->enabled || z->wrote_unknown || cmd->state.uses_events) {
         live_count = 0;
      } else {
         unsigned kept = 0;
         for (unsigned i = 0; i < live_count; ++i) {
            bool written = false;
            for (unsigned r = 0; r < z->range_count && !written; ++r) {
               written = hk_zclear_overlaps(&live[i].data, z->ranges[r].lo,
                                            z->ranges[r].hi) ||
                         hk_zclear_overlaps(&live[i].meta, z->ranges[r].lo,
                                            z->ranges[r].hi);
            }
            if (written)
               continue;
            if (kept != i)
               live[kept] = live[i];
            /* Wherever in the command buffer its dispatches are. */
            live[kept].exposed |= z->wrote_shader;
            kept++;
         }
         live_count = kept;
      }

      if (z->enabled && !cmd->state.uses_events) {
         for (unsigned i = 0; i < z->layer_count; ++i)
            hk_zclear_add(live, &live_count, &z->layers[i]);
      }
   }

   if (seen)
      _mesa_set_destroy(seen, NULL);
   if (dups)
      _mesa_set_destroy(dups, NULL);

   call_once(&hk_zclear_env_once, hk_zclear_env_init);
   if (unlikely(hk_zclear_stats_path)) {
      static uint32_t calls;
      if ((p_atomic_inc_return(&calls) % hk_zclear_stats_every) == 0) {
         FILE *f = fopen(hk_zclear_stats_path, "a");
         if (f) {
            static const char *const names[HK_ZCLEAR_STAT_COUNT] = {
               "set", "pass_local", "pass_entry", "pass_none", "submit_value",
               "submit_load", "all_compute", "all_pre_gfx", "all_post_gfx",
               "all_shader", "all_secondary", "all_ranges", "shader",
               "submit_reached",
            };
            for (unsigned i = 0; i < HK_ZCLEAR_STAT_COUNT; ++i) {
               fprintf(f, "%s=%u%c", names[i],
                       p_atomic_read(&hk_zclear_stats[i]),
                       i + 1 == HK_ZCLEAR_STAT_COUNT ? '\n' : ' ');
            }
            fclose(f);
         }
      }
   }
}

void
hk_zclear_resolve(struct hk_device *dev, struct vk_command_buffer *const *cmds,
                  unsigned count)
{
   hk_zclear_init_stats_once();
   hk_zclear_resolve_mode(dev, cmds, count, true);
}
