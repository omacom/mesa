/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Runtime cache, deferred draw admission, and M5 CDM dispatch for HK_FS2CS.
 */

#include "hk_fs2cs.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "hk_agx3b_compression.h"
#include "hk_agx3b_decompress.h"
#include "hk_agx3b_meta_copy_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "hk_sync.h"
#include "util/format/u_format.h"
#include "util/os_misc.h"
#include "util/u_math.h"
#include "vk_format.h"

static int hk_fs2cs_stats_env_cache = -1;
static int hk_fs2cs_stats_file_init = 0;
static const char *hk_fs2cs_stats_file_cache = NULL;
static uint64_t hk_fs2cs_stats_ticks = 0;

static const char *
hk_fs2cs_stats_file(void)
{
   if (unlikely(!p_atomic_read_relaxed(&hk_fs2cs_stats_file_init))) {
      const char *path = getenv("HK_FS2CS_STATS_FILE");
      hk_fs2cs_stats_file_cache = (path && path[0]) ? path : NULL;
      p_atomic_set(&hk_fs2cs_stats_file_init, 1);
   }
   return hk_fs2cs_stats_file_cache;
}

static void
hk_fs2cs_dump_stats(const struct hk_fs2cs_stats *st, const char *tag)
{
   static const char *const names[HK_FS2CS_REFUSE_COUNT] = {
      [HK_FS2CS_REFUSE_DISABLED] = "disabled",
      [HK_FS2CS_REFUSE_NOT_FIRST_DRAW] = "not_first_draw",
      [HK_FS2CS_REFUSE_PASS_SHAPE] = "pass_shape",
      [HK_FS2CS_REFUSE_RT_COUNT] = "rt_count",
      [HK_FS2CS_REFUSE_DEPTH_STENCIL] = "depth_stencil",
      [HK_FS2CS_REFUSE_ATTACHMENT] = "attachment",
      [HK_FS2CS_REFUSE_DRAW_SHAPE] = "draw_shape",
      [HK_FS2CS_REFUSE_MAX_PIXELS] = "max_pixels",
      [HK_FS2CS_REFUSE_DYNAMIC_STATE] = "dynamic_state",
      [HK_FS2CS_REFUSE_BLEND] = "blend",
      [HK_FS2CS_REFUSE_WRITEMASK] = "writemask",
      [HK_FS2CS_REFUSE_SHADERS] = "shaders",
      [HK_FS2CS_REFUSE_VBO] = "vbo",
      [HK_FS2CS_REFUSE_PBE] = "pbe",
      [HK_FS2CS_REFUSE_COMPILE] = "compile",
      [HK_FS2CS_REFUSE_TXD] = "txd",
      [HK_FS2CS_REFUSE_DISPATCH] = "dispatch",
      [HK_FS2CS_REFUSE_FLUSHED_MIDPASS] = "flushed_midpass",
   };
   const char *path = hk_fs2cs_stats_file();
   FILE *fp = NULL;
   if (path)
      fp = fopen(path, "a");
   FILE *out = fp ? fp : stderr;
   fprintf(out,
           "[HK_FS2CS%s] hits=%" PRIu64 " coalesced=%" PRIu64
           " compiled=%" PRIu64 " cache_hits=%" PRIu64,
           tag, st->hits, st->coalesced, st->compiled, st->cache_hits);
   for (unsigned i = 0; i < HK_FS2CS_REFUSE_COUNT; ++i) {
      if (st->refusals[i])
         fprintf(out, " %s=%" PRIu64, names[i], st->refusals[i]);
   }
   fprintf(out, "\n");
   fflush(out);
   if (fp)
      fclose(fp);
}

static inline void
fs2cs_maybe_periodic_dump(struct hk_device *dev)
{
   if (unlikely(hk_fs2cs_stats_enabled()) && hk_fs2cs_stats_file()) {
      uint64_t t = p_atomic_inc_return(&hk_fs2cs_stats_ticks);
      if ((t & 16383u) == 0)
         hk_fs2cs_dump_stats(&dev->fs2cs.stats, " periodic");
   }
}

bool
hk_fs2cs_stats_enabled(void)
{
   int v = p_atomic_read_relaxed(&hk_fs2cs_stats_env_cache);
   if (unlikely(v < 0)) {
      v = debug_get_bool_option("HK_FS2CS_STATS", false) ? 1 : 0;
      p_atomic_set(&hk_fs2cs_stats_env_cache, v);
   }
   return v != 0;
}

static inline void
fs2cs_stat_refuse(struct hk_device *dev, enum hk_fs2cs_refusal r)
{
   if (unlikely(hk_fs2cs_stats_enabled()))
      p_atomic_inc(&dev->fs2cs.stats.refusals[r]);
}

struct hk_fs2cs_entry {
   struct hk_fs2cs_key key;
   struct hk_shader *cs;
   bool failed;
   bool uses_txd;
};

static uint32_t
fs2cs_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct hk_fs2cs_key));
}

static bool
fs2cs_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct hk_fs2cs_key)) == 0;
}

void
hk_fs2cs_cache_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->fs2cs.lock, mtx_plain);
   dev->fs2cs.ht = _mesa_hash_table_create(NULL, fs2cs_key_hash, fs2cs_key_equal);
   p_atomic_set(&dev->fs2cs.next_shader_id, 0);
   memset(&dev->fs2cs.stats, 0, sizeof(dev->fs2cs.stats));
}

void
hk_fs2cs_cache_finish(struct hk_device *dev)
{
   if (hk_fs2cs_stats_enabled())
      hk_fs2cs_dump_stats(&dev->fs2cs.stats, "");

   simple_mtx_lock(&dev->fs2cs.lock);
   if (dev->fs2cs.ht) {
      hash_table_foreach(dev->fs2cs.ht, he) {
         struct hk_fs2cs_entry *e = he->data;
         if (e->cs) {
            hk_fs2cs_destroy_shader(dev, e->cs);
         }
         free(e);
      }
      _mesa_hash_table_destroy(dev->fs2cs.ht, NULL);
      dev->fs2cs.ht = NULL;
   }
   simple_mtx_unlock(&dev->fs2cs.lock);
   simple_mtx_destroy(&dev->fs2cs.lock);
}

void
hk_fs2cs_cache_evict_shader(struct hk_device *dev, uint64_t shader_id)
{
   if (!shader_id || !dev->fs2cs.ht)
      return;

   simple_mtx_lock(&dev->fs2cs.lock);
   if (dev->fs2cs.ht) {
      hash_table_foreach(dev->fs2cs.ht, he) {
         struct hk_fs2cs_entry *e = he->data;
         if (e->key.vs_id == shader_id || e->key.fs_id == shader_id) {
            _mesa_hash_table_remove(dev->fs2cs.ht, he);
            if (e->cs) {
               hk_fs2cs_destroy_shader(dev, e->cs);
            }
            free(e);
         }
      }
   }
   simple_mtx_unlock(&dev->fs2cs.lock);
}

struct hk_shader *
hk_fs2cs_get_or_compile(struct hk_device *dev, const struct hk_shader *vs,
                        const struct hk_shader *fs,
                        const struct hk_fs2cs_key *key, bool *uses_txd_out)
{
   if (uses_txd_out)
      *uses_txd_out = false;
   if (!dev->fs2cs.ht)
      return NULL;

   uint32_t hash = fs2cs_key_hash(key);
   simple_mtx_lock(&dev->fs2cs.lock);
   struct hash_entry *he =
      _mesa_hash_table_search_pre_hashed(dev->fs2cs.ht, hash, key);
   if (he) {
      struct hk_fs2cs_entry *e = he->data;
      struct hk_shader *cs = e->failed ? NULL : e->cs;
      if (uses_txd_out)
         *uses_txd_out = e->uses_txd;
      simple_mtx_unlock(&dev->fs2cs.lock);
      if (cs && unlikely(hk_fs2cs_stats_enabled()))
         p_atomic_inc(&dev->fs2cs.stats.cache_hits);
      return cs;
   }
   simple_mtx_unlock(&dev->fs2cs.lock);

   /* Deserialize VS and FS NIR outside the lock. */
   nir_shader *vs_nir = hk_deserialize_nested_nir(
      NULL, vs->fs2cs_nir, vs->fs2cs_nir_size, MESA_SHADER_VERTEX);
   nir_shader *fs_nir = hk_deserialize_nested_nir(
      NULL, fs->fs2cs_nir, fs->fs2cs_nir_size, MESA_SHADER_FRAGMENT);

   struct hk_shader *compiled = NULL;
   bool uses_txd = false;
   if (vs_nir && fs_nir) {
      struct agx_robustness vbo_rs = {
         .soft_fault = agx_has_soft_fault(&dev->dev),
         .level = vs->info.vs.has_vertex_robustness
                     ? (enum agx_robustness_level)vs->info.vs.vertex_robustness
                     : AGX_ROBUSTNESS_DISABLED,
      };
      nir_shader *cs_nir =
         hk_nir_build_fs2cs(vs_nir, fs_nir, key, vbo_rs, &uses_txd);
      if (cs_nir) {
         compiled = hk_fs2cs_compile_shader(dev, cs_nir, key->pbe_set + 1);
      }
   }
   ralloc_free(vs_nir);
   ralloc_free(fs_nir);

   struct hk_fs2cs_entry *entry = calloc(1, sizeof(*entry));
   if (!entry) {
      if (compiled) {
         hk_fs2cs_destroy_shader(dev, compiled);
      }
      return NULL;
   }
   entry->key = *key;
   entry->cs = compiled;
   entry->failed = compiled == NULL;
   entry->uses_txd = uses_txd;

   simple_mtx_lock(&dev->fs2cs.lock);
   he = _mesa_hash_table_search_pre_hashed(dev->fs2cs.ht, hash, key);
   if (he) {
      /* Another thread raced and inserted first. */
      struct hk_fs2cs_entry *existing = he->data;
      struct hk_shader *res = existing->failed ? NULL : existing->cs;
      if (uses_txd_out)
         *uses_txd_out = existing->uses_txd;
      simple_mtx_unlock(&dev->fs2cs.lock);
      if (compiled) {
         hk_fs2cs_destroy_shader(dev, compiled);
      }
      free(entry);
      return res;
   }
   _mesa_hash_table_insert_pre_hashed(dev->fs2cs.ht, hash, &entry->key, entry);
   simple_mtx_unlock(&dev->fs2cs.lock);

   if (uses_txd_out)
      *uses_txd_out = uses_txd;
   if (compiled && unlikely(hk_fs2cs_stats_enabled()))
      p_atomic_inc(&dev->fs2cs.stats.compiled);

   return compiled;
}

static inline enum hk_fs2cs_rt_clamp
format_clamp_mode(enum pipe_format fmt)
{
   if (util_format_is_unorm(fmt) || util_format_is_srgb(fmt))
      return HK_FS2CS_CLAMP_UNORM;
   if (util_format_is_snorm(fmt))
      return HK_FS2CS_CLAMP_SNORM;
   return HK_FS2CS_CLAMP_NONE;
}

static inline enum hk_fs2cs_float_rtz
format_float_rtz_mode(enum pipe_format fmt, bool d3d_clamp_float_rt)
{
   if (!d3d_clamp_float_rt)
      return HK_FS2CS_FLOAT_RTZ_NONE;
   switch (fmt) {
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
      return HK_FS2CS_FLOAT_RTZ_F16;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      return HK_FS2CS_FLOAT_RTZ_R11G11B10F;
   default:
      return HK_FS2CS_FLOAT_RTZ_NONE;
   }
}

static inline bool
fs2cs_blend_state_ok(const struct vk_color_blend_attachment_state *cb,
                     enum pipe_format rt_fmt)
{
   if (!cb->blend_enable)
      return true;
   if (util_format_is_pure_integer(rt_fmt))
      return false;
   if (cb->color_blend_op > VK_BLEND_OP_MAX ||
       cb->alpha_blend_op > VK_BLEND_OP_MAX)
      return false;
   if (cb->src_color_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->dst_color_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->src_alpha_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE ||
       cb->dst_alpha_blend_factor > VK_BLEND_FACTOR_SRC_ALPHA_SATURATE)
      return false;
   return true;
}

static inline uint8_t
format_channel_mask(enum pipe_format fmt)
{
   const struct util_format_description *desc = util_format_description(fmt);
   uint8_t mask = 0;
   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] <= PIPE_SWIZZLE_W)
         mask |= BITFIELD_BIT(c);
   }
   return mask;
}

bool
hk_fs2cs_attachment_layout_ok(VkImageLayout layout,
                              VkImageUsageFlags image_usage,
                              bool att_feedback_loop,
                              VkImageAspectFlags feedback_loops)
{
   if (layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return false;
   if (layout == VK_IMAGE_LAYOUT_GENERAL &&
       (feedback_loops & VK_IMAGE_ASPECT_COLOR_BIT) &&
       (att_feedback_loop ||
        (image_usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)))
      return false;
   return true;
}

void
hk_fs2cs_normalize_clear_color(enum pipe_format fmt, const uint32_t in[4],
                               uint32_t out[4])
{
   const struct util_format_description *desc = util_format_description(fmt);
   const bool pure_int = util_format_is_pure_integer(fmt);
   const uint32_t one = pure_int ? 1u : fui(1.0f);
   const bool unorm_or_srgb =
      util_format_is_unorm(fmt) || util_format_is_srgb(fmt);
   const bool snorm = util_format_is_snorm(fmt);
   const bool ufloat =
      fmt == PIPE_FORMAT_R11G11B10_FLOAT || fmt == PIPE_FORMAT_R9G9B9E5_FLOAT;

   for (unsigned c = 0; c < 4; ++c) {
      if (desc->swizzle[c] == PIPE_SWIZZLE_0) {
         out[c] = 0u;
      } else if (desc->swizzle[c] == PIPE_SWIZZLE_1) {
         out[c] = one;
      } else if (pure_int) {
         out[c] = in[c];
      } else {
         float f = uif(in[c]);
         if (unorm_or_srgb) {
            f = isnan(f) ? 0.0f : CLAMP(f, 0.0f, 1.0f);
         } else if (snorm) {
            f = isnan(f) ? 0.0f : CLAMP(f, -1.0f, 1.0f);
         } else if (ufloat) {
            if (isnan(f) || f < 0.0f)
               f = 0.0f;
         }
         out[c] = fui(f);
      }
   }
}

static bool
fs2cs_topology_and_count_ok(VkPrimitiveTopology topo, uint32_t count,
                            uint8_t *topo_out)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      if (count != 3 && count != 6)
         return false;
      *topo_out = HK_FS2CS_TOPO_TRI_LIST;
      return true;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      if (count != 3 && count != 4)
         return false;
      *topo_out = HK_FS2CS_TOPO_TRI_STRIP;
      return true;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      if (count != 3 && count != 4)
         return false;
      *topo_out = HK_FS2CS_TOPO_TRI_FAN;
      return true;
   default:
      return false;
   }
}

static inline bool
fs2cs_shader_has_late_lazy_source(const struct hk_api_shader *api)
{
   return api && api->late_desc_lazy_twin &&
          (api->border_source || api->minmax_source || api->min_lod_source ||
           api->lod_bias_source || api->long_texel_source);
}

unsigned
hk_fs2cs_pbe_set(const struct hk_shader *vs, const struct hk_shader *fs)
{
   /* hk_compile_nir() resets fs->info.set_count to 0 after
    * agx_nir_lower_g17p_combined_sampler() collapses a single set-0 sampler,
    * but fs->fs2cs_nir was serialized before that lowering and still reads
    * descriptor set 0. Keep pbe_set past set 0 so root_copy.sets[pbe_set]
    * never clobbers the application's sampled texture set. */
   const unsigned fs_sets =
      MAX2((unsigned)fs->info.set_count,
           fs->info.agx3_combined_sampler_valid ? 1u : 0u);
   return MAX2((unsigned)vs->info.set_count, fs_sets);
}

static bool
hk_fs2cs_resolve_bound_shaders(struct hk_cmd_buffer *cmd,
                               struct hk_api_shader **vs_api_out,
                               struct hk_api_shader **fs_api_out,
                               struct hk_shader **vs_out,
                               struct hk_shader **fs_out)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_api_shader *vs_api = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *fs_api = gfx->shaders[MESA_SHADER_FRAGMENT];
   if (!vs_api || !fs_api)
      return false;
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TASK] || gfx->shaders[MESA_SHADER_MESH])
      return false;

   /* If an emulation flag activated after vkCmdBindPipeline(), promote the
    * bound VS/FS twin directly here (matching hk_flush_gfx_state()) instead of
    * refusing FS2CS. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const uint32_t vs_fs_mask =
      BITFIELD_BIT(MESA_SHADER_VERTEX) | BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   struct hk_api_shader *vs_orig =
      vs_api->tier0_origin ? vs_api->tier0_origin : vs_api;
   struct hk_api_shader *fs_orig =
      fs_api->tier0_origin ? fs_api->tier0_origin : fs_api;
   const uint16_t minmax_sets =
      (unlikely(gfx->minmax_free_stages & vs_fs_mask) &&
       p_atomic_read_relaxed(&pdev->minmax_emulation))
         ? hk_descriptor_state_minmax_mask(pdev, &gfx->descriptors)
         : 0;
   const bool vs_need_minmax =
      vs_orig->minmax_source != NULL &&
      (vs_orig->minmax_set_mask & minmax_sets) != 0;
   const bool fs_need_minmax =
      fs_orig->minmax_source != NULL &&
      (fs_orig->minmax_set_mask & minmax_sets) != 0;
   bool needs_promote =
      (unlikely(gfx->sparse_bda_free_stages & vs_fs_mask) &&
       p_atomic_read_relaxed(&pdev->sparse_bda_residency)) ||
      (unlikely(gfx->lod_bias_free_stages & vs_fs_mask) &&
       (hk_physical_device_lod_bias_mask_relaxed(pdev) &
        gfx->lod_bias_trigger_mask) &&
       (hk_api_shader_needs_lod_bias_twin_relaxed(pdev, vs_api) ||
        hk_api_shader_needs_lod_bias_twin_relaxed(pdev, fs_api))) ||
      (unlikely(gfx->long_texel_free_stages & vs_fs_mask) &&
       p_atomic_read_relaxed(&pdev->long_texel_buffer)) ||
      vs_need_minmax || fs_need_minmax ||
      (unlikely(gfx->border_free_stages & vs_fs_mask) &&
       p_atomic_read_relaxed(&pdev->border_emulation));
   if (!needs_promote && unlikely(gfx->min_lod_free_stages & vs_fs_mask) &&
       (hk_physical_device_min_lod_mask_relaxed(pdev) &
        gfx->min_lod_unemulated_mask)) {
      needs_promote =
         hk_api_shader_needs_min_lod_twin_relaxed(pdev, vs_api) ||
         hk_api_shader_needs_min_lod_twin_relaxed(pdev, fs_api);
   }
   if (unlikely(needs_promote)) {
      struct hk_api_shader *vs_twin =
         hk_resolve_emulation_twin_ex(dev, vs_orig, false, vs_need_minmax);
      struct hk_api_shader *fs_twin =
         vs_twin ? hk_resolve_emulation_twin_ex(dev, fs_orig, false,
                                                fs_need_minmax)
                 : NULL;
      if (!vs_twin || !fs_twin)
         return false;
      if (!cmd->state.fs2cs.pending) {
         if (vs_twin != vs_api)
            hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs_twin);
         if (fs_twin != fs_api)
            hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_twin);
         vs_api = gfx->shaders[MESA_SHADER_VERTEX];
         fs_api = gfx->shaders[MESA_SHADER_FRAGMENT];
      } else {
         vs_api = vs_twin;
         fs_api = fs_twin;
      }
   }

   /* Late-descriptor lazy-twin VS/FS shaders with unpromoted emulation sources
    * are admitted and recorded as HK_LAZY_TWIN_SITE_FS2CS sites in
    * hk_fs2cs_execute_pending() so submit-time patching upgrades the fused
    * CDM dispatch if emulation activates after vkEndCommandBuffer(). */
   if (unlikely((fs2cs_shader_has_late_lazy_source(vs_api) &&
                 !vs_api->lazy_twin_ref) ||
                (fs2cs_shader_has_late_lazy_source(fs_api) &&
                 !fs_api->lazy_twin_ref)))
      return false;

   struct hk_shader *vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   if (!vs || !fs || !vs->fs2cs_nir || !fs->fs2cs_nir)
      return false;

   /* AGX3B lazy storage-image decompression runs in hk_cmd_draw.c via
    * hk_g17p_storage_flush_dirty_gfx(), which hk_fs2cs_try_defer_draw()
    * bypasses. Refuse FS2CS when either shader uses storage images so the
    * draw takes the normal graphics path and flushes any dirty compressed
    * COLOR_ATTACHMENT | STORAGE targets before imageLoad. */
   if (dev->g17p_storage_decomp.enabled &&
       (hk_shader_uses_storage_images(vs) || hk_shader_uses_storage_images(fs)))
      return false;

   unsigned pbe_set = hk_fs2cs_pbe_set(vs, fs);
   if (pbe_set >= HK_MAX_SETS)
      return false;

   if (vs_api_out)
      *vs_api_out = vs_api;
   if (fs_api_out)
      *fs_api_out = fs_api;
   *vs_out = vs;
   *fs_out = fs;
   return true;
}

bool
hk_fs2cs_get_bound_shaders(struct hk_cmd_buffer *cmd, struct hk_shader **vs_out,
                           struct hk_shader **fs_out)
{
   return hk_fs2cs_resolve_bound_shaders(cmd, NULL, NULL, vs_out, fs_out);
}

bool
hk_fs2cs_try_defer_draw(struct hk_cmd_buffer *cmd, bool indexed, uint32_t count,
                        uint32_t instance_count, uint32_t first,
                        int32_t vertex_offset, uint32_t first_instance)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_fs2cs_supported_chip(dev->dev.chip))
      return false;

   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (cmd->state.fs2cs.pending)
      return false;

   /* Only primary, non-meta, first physical stream with zero prior draws. */
   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   if (!cmd->sync.in_pass || cmd->in_meta ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY || !vdm_cs ||
       vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       !vdm_cs->g17p_pass_begins || vdm_cs->m5_continued_pass ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_NOT_FIRST_DRAW);
      return false;
   }

   /* Refuse when queries, end/vertex timestamps, markers, or conditional
    * rendering are active. A TOP_OF_PIPE start timestamp on vdm_cs is
    * transferred onto the replacement CDM stream in hk_sync_replace_render(). */
   if (cmd->state.oq_pending_render ||
       gfx->occlusion.mode != AGX_VISIBILITY_MODE_NONE ||
       gfx->occlusion.active_count != 0 ||
       gfx->descriptors.root.draw.pipeline_stats_flags != 0 ||
       cmd->state.conditional.active ||
       cmd->sync.in_pass_marker_cs ||
       cmd->sync.pending_start_ts.handle ||
       vdm_cs->timestamp.end.handle ||
       vdm_cs->timestamp.vtx_end.handle) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   const struct hk_rendering_state *render = &gfx->render;
   if ((render->flags & (VK_RENDERING_SUSPENDING_BIT |
                         VK_RENDERING_RESUMING_BIT |
                         VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)) ||
       render->view_mask != 0 || render->layer_count != 1 ||
       render->no_attachments || render->tilebuffer.nr_samples != 1) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }
   if (hk_render_has_active_depth(render) ||
       hk_render_has_active_stencil(render)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DEPTH_STENCIL);
      return false;
   }
   if (render->color_att_count < 1 || render->color_att_count > HK_FS2CS_MAX_RTS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_RT_COUNT);
      return false;
   }

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (dyn->rs.rasterizer_discard_enable ||
       dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL ||
       dyn->rs.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT ||
       dyn->vp.viewport_count != 1 || dyn->vp.scissor_count != 1 ||
       dyn->cb.logic_op_enable ||
       dyn->ms.alpha_to_coverage_enable || dyn->ms.alpha_to_one_enable ||
       dyn->ms.rasterization_samples != VK_SAMPLE_COUNT_1_BIT ||
       (dyn->ms.sample_mask & 1) == 0) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
      return false;
   }

   bool any_load_clear = false;
   bool any_block_store = false;
   uint32_t rt_w = UINT32_MAX, rt_h = UINT32_MAX;
   enum pipe_format rt_fmts[HK_FS2CS_MAX_RTS] = {PIPE_FORMAT_NONE};
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (!(dyn->cb.color_write_enables & BITFIELD_BIT(i))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_WRITEMASK);
         return false;
      }
      if (dyn->cal.color_map[i] >= HK_FS2CS_MAX_RTS) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
         return false;
      }

      const struct hk_attachment *att = &render->color_att[i];
      if (!att->iview || att->resolve_mode != VK_RESOLVE_MODE_NONE ||
          att->store_op != VK_ATTACHMENT_STORE_OP_STORE ||
          !hk_fs2cs_attachment_layout_ok(att->layout,
                                         att->iview->vk.image->usage,
                                         att->feedback_loop,
                                         dyn->feedback_loops) ||
          (att->load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
           att->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
           att->load_op != VK_ATTACHMENT_LOAD_OP_LOAD)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
         any_load_clear = true;

      const struct hk_image_view *iview = att->iview;
      for (unsigned j = 0; j < i; ++j) {
         const struct hk_image_view *prev = render->color_att[j].iview;
         if (iview->vk.image == prev->vk.image &&
             iview->vk.base_mip_level == prev->vk.base_mip_level &&
             iview->vk.base_array_layer == prev->vk.base_array_layer) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
            return false;
         }
      }
      const struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.samples != 1 ||
          image->plane_count != 1 || iview->plane_count != 1 ||
          (image->vk.create_flags &
           (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }

      rt_w = MIN2(rt_w, u_minify(image->vk.extent.width, iview->vk.base_mip_level));
      rt_h = MIN2(rt_h, u_minify(image->vk.extent.height, iview->vk.base_mip_level));

      const enum pipe_format rt_fmt = vk_format_to_pipe_format(iview->vk.format);
      if (rt_fmt == PIPE_FORMAT_NONE) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      if (agx_chip_native_agx3(dev->dev.chip)) {
         const struct ail_layout *layout = &image->planes[0].layout;
         if (layout->compressed && !att->g17p_uncompressed_eot) {
            if (render->color_att_count != 1 ||
                !iview->planes[0].eot_pbe_valid ||
                layout->tiling != AIL_TILING_GPU ||
                layout->policy == AIL_LAYOUT_POLICY_M5 ||
                hk_fs2cs_block_fmt_for_pipe(rt_fmt) == HK_FS2CS_BLOCK_NONE) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               return false;
            }
            any_block_store = true;
         }
      }
      rt_fmts[i] = rt_fmt;
   }

   /* Draw shape: 1 instance, 1 or 2 triangles. */
   uint8_t topo = 0;
   if (instance_count != 1 ||
       !fs2cs_topology_and_count_ok(dyn->ia.primitive_topology, count, &topo) ||
       (indexed && dyn->ia.primitive_restart_enable)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }

   struct hk_shader *vs = NULL, *fs = NULL;
   if (!hk_fs2cs_get_bound_shaders(cmd, &vs, &fs)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
      return false;
   }
   if (any_block_store && !hk_fs2cs_block_store_fs_ok(fs->b.info.nr_gprs)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
      return false;
   }

   /* Evaluate per-RT blend and write-mask state against the bound FS outputs.
    * Attachments whose mapped output location is not written by the FS must
    * stay untouched (or take LOAD_OP_CLEAR only), so treat them as write_mask 0
    * with no blending or dst RMW. For blended/partial-mask RMW passes, restrict
    * deferral to non-indexed 3-vertex fullscreen triangles so there is zero
    * primitive self-overlap within the draw. */
   bool any_rmw = false;
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const bool rt_written =
         hk_fs2cs_rt_written(&fs->info.fs.epilog_key, dyn->cal.color_map[i]);
      const struct vk_color_blend_attachment_state *cb = &dyn->cb.attachments[i];
      if (rt_written && !fs2cs_blend_state_ok(cb, rt_fmts[i])) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_BLEND);
         return false;
      }
      const uint8_t req_mask = format_channel_mask(rt_fmts[i]);
      const uint8_t eff_mask = rt_written ? (cb->write_mask & req_mask) : 0;
      const bool partial_mask = eff_mask != req_mask;
      if (eff_mask != 0 && (cb->blend_enable || partial_mask))
         any_rmw = true;
   }
   if (any_rmw && (indexed || count != 3)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }

   /* Early pixel-budget check before copying saved_dyn so oversized passes
    * fall straight through to the normal VDM path without mid-pass flush cost. */
   const int32_t ra_x0 = CLAMP(render->area.offset.x, 0, (int32_t)rt_w);
   const int32_t ra_y0 = CLAMP(render->area.offset.y, 0, (int32_t)rt_h);
   const int32_t ra_x1 =
      CLAMP((int64_t)render->area.offset.x + render->area.extent.width,
            ra_x0, (int64_t)rt_w);
   const int32_t ra_y1 =
      CLAMP((int64_t)render->area.offset.y + render->area.extent.height,
            ra_y0, (int64_t)rt_h);
   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   if (any_load_clear) {
      disp_x0 = ra_x0;
      disp_y0 = ra_y0;
      disp_x1 = ra_x1;
      disp_y1 = ra_y1;
   } else {
      const VkRect2D sc = dyn->vp.scissors[0];
      const int32_t sc_x0 = CLAMP(sc.offset.x, ra_x0, ra_x1);
      const int32_t sc_y0 = CLAMP(sc.offset.y, ra_y0, ra_y1);
      const int32_t sc_x1 =
         CLAMP((int64_t)sc.offset.x + sc.extent.width, sc_x0, (int64_t)ra_x1);
      const int32_t sc_y1 =
         CLAMP((int64_t)sc.offset.y + sc.extent.height, sc_y0, (int64_t)ra_y1);
      const VkViewport vp = dyn->vp.viewports[0];
      const int32_t vpx0 = (int32_t)floorf(MIN2(vp.x, vp.x + vp.width));
      const int32_t vpy0 = (int32_t)floorf(MIN2(vp.y, vp.y + vp.height));
      const int32_t vpx1 = (int32_t)ceilf(MAX2(vp.x, vp.x + vp.width));
      const int32_t vpy1 = (int32_t)ceilf(MAX2(vp.y, vp.y + vp.height));
      disp_x0 = CLAMP(vpx0, sc_x0, sc_x1);
      disp_y0 = CLAMP(vpy0, sc_y0, sc_y1);
      disp_x1 = CLAMP(vpx1, disp_x0, sc_x1);
      disp_y1 = CLAMP(vpy1, disp_y0, sc_y1);
   }
   const uint32_t disp_w = (uint32_t)MAX2(disp_x1 - disp_x0, 0);
   const uint32_t disp_h = (uint32_t)MAX2(disp_y1 - disp_y0, 0);
   if (disp_w == 0 || disp_h == 0) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }
   if ((uint64_t)disp_w * (uint64_t)disp_h > HK_FS2CS_MAX_PIXELS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
      return false;
   }

   /* Snapshot dynamic graphics state and defer draw until EndRendering. */
   cmd->state.fs2cs.pending = true;
   cmd->state.fs2cs.indexed = indexed;
   cmd->state.fs2cs.count = count;
   cmd->state.fs2cs.first = first;
   cmd->state.fs2cs.vertex_offset = vertex_offset;
   cmd->state.fs2cs.first_instance = first_instance;
   cmd->state.fs2cs.saved_dyn_gen = dyn->generation;
   cmd->state.fs2cs.saved_dyn = *dyn;
   if (dyn->vi) {
      cmd->state.fs2cs.saved_vi = *dyn->vi;
      cmd->state.fs2cs.saved_dyn.vi = &cmd->state.fs2cs.saved_vi;
      cmd->state.fs2cs.has_saved_vi = true;
   } else {
      cmd->state.fs2cs.has_saved_vi = false;
   }

   return true;
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!cmd->state.fs2cs.pending)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_FLUSHED_MIDPASS);

   /* Take local copies before clearing pending so replaying cannot recurse. */
   const bool indexed = cmd->state.fs2cs.indexed;
   const uint32_t count = cmd->state.fs2cs.count;
   const uint32_t first = cmd->state.fs2cs.first;
   const int32_t vertex_offset = cmd->state.fs2cs.vertex_offset;
   const uint32_t first_instance = cmd->state.fs2cs.first_instance;
   const uint64_t saved_gen = cmd->state.fs2cs.saved_dyn_gen;
   cmd->state.fs2cs.pending = false;

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const bool dyn_changed = dyn->generation != saved_gen;
   struct vk_dynamic_graphics_state cur_dyn;
   struct vk_vertex_input_state cur_vi;
   bool cur_has_vi = false;

   if (unlikely(dyn_changed)) {
      cur_dyn = *dyn;
      if (dyn->vi) {
         cur_vi = *dyn->vi;
         cur_has_vi = true;
      }
      *dyn = cmd->state.fs2cs.saved_dyn;
      if (cmd->state.fs2cs.has_saved_vi) {
         gfx->_dynamic_vi = cmd->state.fs2cs.saved_vi;
         dyn->vi = &gfx->_dynamic_vi;
      }
      vk_dynamic_graphics_state_dirty_all(dyn);
      dyn->generation++;
   }

   hk_fs2cs_replay_draw(cmd, indexed, count, first, vertex_offset,
                        first_instance);

   if (unlikely(dyn_changed)) {
      *dyn = cur_dyn;
      if (cur_has_vi) {
         gfx->_dynamic_vi = cur_vi;
         dyn->vi = &gfx->_dynamic_vi;
      }
      vk_dynamic_graphics_state_dirty_all(dyn);
      dyn->generation++;
   }
}

static bool
fs2cs_build_vbo_key(const struct hk_graphics_state *gfx,
                    const struct hk_shader *vs,
                    const struct vk_dynamic_graphics_state *dyn,
                    struct hk_fs2cs_key *key)
{
   key->attribs_read = vs->info.vs.attribs_read;
   if (!key->attribs_read) {
      key->dynamic_strides = 0;
      return true;
   }

   if (!dyn->vi)
      return false;

   bool any_unaligned = false;
   unsigned slot = 0;
   u_foreach_bit(a, key->attribs_read) {
      if (slot >= AGX_MAX_ATTRIBS)
         return false;
      if (!(dyn->vi->attributes_valid & BITFIELD_BIT(a)))
         return false;

      const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
      const enum pipe_format fmt = hk_format_to_pipe_format(attr.format);
      if (fmt == PIPE_FORMAT_NONE || !agx_vbo_supports_format(fmt))
         return false;

      const enum pipe_format ifmt = agx_vbo_internal_format(fmt);
      if (ifmt == PIPE_FORMAT_NONE)
         return false;

      const unsigned ialign = util_format_get_blocksize(ifmt);
      const uint32_t stride = dyn->vi_binding_strides[attr.binding];
      const struct hk_addr_range vb = gfx->vb[attr.binding];
      const bool unaligned =
         (stride % ialign) != 0 || ((vb.addr + attr.offset) % ialign) != 0;
      if (unaligned) {
         if (stride > UINT16_MAX)
            return false;
         any_unaligned = true;
      }

      const struct vk_vertex_binding_state bstate =
         dyn->vi->bindings[attr.binding];
      key->attribs[slot] = (struct agx_velem_key){
         .format = fmt,
         .instanced = bstate.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
         .divisor = bstate.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE
                       ? bstate.divisor
                       : 0,
         .unaligned = unaligned,
         .has_binding = false,
         .binding = 0,
         .stride = 0,
      };
      ++slot;
   }

   /* Either all attributes use dynamic strides (normal aligned case -> shared
    * across all strides), or all attributes bake their static strides when any
    * attribute is unaligned (agx_nir_lower_vbo requirement). */
   if (any_unaligned) {
      key->dynamic_strides = 0;
      slot = 0;
      u_foreach_bit(a, key->attribs_read) {
         const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         const uint32_t stride = dyn->vi_binding_strides[attr.binding];
         if (stride > UINT16_MAX)
            return false;
         key->attribs[slot].stride = (uint16_t)stride;
         ++slot;
      }
   } else {
      key->dynamic_strides = 1;
   }

   return true;
}

static bool
hk_fs2cs_reset_agx2_compressed_meta(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                    const struct hk_rendering_state *render,
                                    const bool rt_agx2_compressed[HK_FS2CS_MAX_RTS],
                                    unsigned rt_count)
{
   for (unsigned i = 0; i < rt_count; ++i) {
      if (!rt_agx2_compressed[i])
         continue;

      const struct hk_image_view *iview = render->color_att[i].iview;
      struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      struct ail_layout *layout = &image->planes[0].layout;
      const unsigned level = iview->vk.base_mip_level;
      const unsigned layer = iview->vk.base_array_layer;
      const uint16_t width_tl = ail_metadata_width_tl(layout, level);
      const uint16_t height_tl = ail_metadata_height_tl(layout, level);
      const uint64_t metadata =
         hk_image_base_address(image, 0) + layout->metadata_offset_B +
         layout->level_offsets_compressed_B[level] +
         ((uint64_t)layer * layout->compression_layer_stride_B);
      const struct libagx_reset_compression_metadata_args args = {
         .metadata = metadata,
         .tile_uncompressed = ail_tile_mode_uncompressed(layout->format),
         .metadata_layer_stride_tl = layout->compression_layer_stride_B / 8,
         .metadata_width_tl = width_tl,
         .metadata_height_tl = height_tl,
      };
      if (!hk_fs2cs_dispatch_precomp_agx2(
             cmd, cs, width_tl, height_tl, 1,
             LIBAGX_RESET_COMPRESSION_METADATA(
                hk_compression_metadata_is_dense(width_tl, height_tl)),
             &args, sizeof(args)))
         return false;
   }
   return true;
}

bool
hk_fs2cs_execute_pending(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!cmd->state.fs2cs.pending)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cs *vdm_cs = cmd->current_cs.gfx;
   const struct hk_rendering_state *render = &gfx->render;
   const unsigned rt_count = render->color_att_count;
   if (!vdm_cs || vdm_cs != cmd->sync.pass_vdm || vdm_cs->stats.cmds != 0 ||
       vdm_cs->m5_continued_pass ||
       cmd->current_cs.pre_gfx || cmd->current_cs.post_gfx ||
       rt_count < 1 || rt_count > HK_FS2CS_MAX_RTS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
      return false;
   }

   struct hk_api_shader *vs_api = NULL, *fs_api = NULL;
   struct hk_shader *vs = NULL, *fs = NULL;
   if (!hk_fs2cs_resolve_bound_shaders(cmd, &vs_api, &fs_api, &vs, &fs)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
      return false;
   }

   const struct vk_dynamic_graphics_state *dyn = &cmd->state.fs2cs.saved_dyn;

   uint8_t topo = 0;
   if (!fs2cs_topology_and_count_ok(dyn->ia.primitive_topology,
                                    cmd->state.fs2cs.count, &topo)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }

   /* Build per-RT compile keys and pack Gen10 2D PBE (and dst texture) descriptors. */
   struct hk_fs2cs_key key = {0};
   key.vs_id = vs->fs2cs_id;
   key.fs_id = fs->fs2cs_id;
   key.num_verts = (uint8_t)cmd->state.fs2cs.count;
   key.topology = topo;
   key.indexed = cmd->state.fs2cs.indexed ? 1 : 0;
   key.rt_count = (uint8_t)rt_count;
   key.pbe_set = (uint8_t)hk_fs2cs_pbe_set(vs, fs);

   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   const bool d3d_clamp_float_rt =
      hk_physical_device_instance(hk_device_physical(dev))
         ->drirc.misc.d3d_clamp_float_rt;
   const bool supports_compressed_pbe =
      hk_chip_supports_compressed_storage_pbe(dev->dev.chip);
   uint32_t mip_w = UINT32_MAX, mip_h = UINT32_MAX;
   uint32_t load_clear_mask = 0;
   bool any_dst_read = false;
   bool any_agx2_compressed = false;
   bool rt_needs_dst[HK_FS2CS_MAX_RTS] = {false};
   bool rt_agx2_compressed[HK_FS2CS_MAX_RTS] = {false};
   enum pipe_format rt_fmts[HK_FS2CS_MAX_RTS] = {PIPE_FORMAT_NONE};
   bool use_block_store = false;

   for (unsigned i = 0; i < rt_count; ++i) {
      if (dyn->cal.color_map[i] >= HK_FS2CS_MAX_RTS) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DYNAMIC_STATE);
         return false;
      }
      const struct hk_attachment *att = &render->color_att[i];
      if (!att->iview) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      const struct hk_image_view *iview = att->iview;
      const struct hk_image *image =
         container_of(iview->vk.image, struct hk_image, vk);
      const enum pipe_format rt_fmt = vk_format_to_pipe_format(iview->vk.format);
      if (rt_fmt == PIPE_FORMAT_NONE) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
         return false;
      }
      const struct ail_layout *layout = &image->planes[0].layout;
      if (agx_chip_native_agx3(dev->dev.chip)) {
         if (layout->compressed && !att->g17p_uncompressed_eot) {
            if (rt_count != 1 || !iview->planes[0].eot_pbe_valid ||
                layout->tiling != AIL_TILING_GPU ||
                layout->policy == AIL_LAYOUT_POLICY_M5) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               return false;
            }
            const enum hk_fs2cs_block_fmt bfmt =
               hk_fs2cs_block_fmt_for_pipe(rt_fmt);
            if (bfmt == HK_FS2CS_BLOCK_NONE) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
               return false;
            }
            if (!hk_fs2cs_block_store_fs_ok(fs->b.info.nr_gprs)) {
               fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
               return false;
            }
            use_block_store = true;
            key.block_fmt = (uint8_t)bfmt;
         }
      } else if (!supports_compressed_pbe &&
                 ail_is_level_logically_compressed(layout,
                                                   iview->vk.base_mip_level)) {
         /* Non-Gen10 PBE per-pixel image_write cannot safely merge into
          * compressed tiles or initialize arbitrary/zeroed compression
          * metadata. Only admit full-level discarding passes (CLEAR /
          * DONT_CARE) where we reset metadata to uncompressed and write
          * through an uncompressed PBE descriptor. */
         if (att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
             layout->tiling != AIL_TILING_GPU ||
             !hk_image_base_address(image, 0)) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_ATTACHMENT);
            return false;
         }
         rt_agx2_compressed[i] = true;
         any_agx2_compressed = true;
      }
      rt_fmts[i] = rt_fmt;
      const uint8_t req_mask = format_channel_mask(rt_fmt);
      const struct vk_color_blend_attachment_state cb = dyn->cb.attachments[i];

      mip_w = MIN2(mip_w, u_minify(image->vk.extent.width, iview->vk.base_mip_level));
      mip_h = MIN2(mip_h, u_minify(image->vk.extent.height, iview->vk.base_mip_level));
      if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
         load_clear_mask |= BITFIELD_BIT(i);

      const bool rt_written =
         hk_fs2cs_rt_written(&fs->info.fs.epilog_key, dyn->cal.color_map[i]);
      const uint8_t eff_mask = rt_written ? (cb.write_mask & req_mask) : 0;
      const bool partial_mask = eff_mask != req_mask;
      const bool rt_blend = rt_written && cb.blend_enable && eff_mask != 0;
      rt_needs_dst[i] = eff_mask != 0 && (rt_blend || partial_mask);
      if (rt_needs_dst[i])
         any_dst_read = true;

      key.rts[i] = (struct hk_fs2cs_rt_key){
         .base_type = util_format_is_pure_uint(rt_fmt)   ? HK_FS2CS_RT_UINT
                      : util_format_is_pure_sint(rt_fmt) ? HK_FS2CS_RT_SINT
                                                         : HK_FS2CS_RT_FLOAT,
         .clamp_mode = (uint8_t)format_clamp_mode(rt_fmt),
         .write_mask = eff_mask == req_mask ? 0xf : eff_mask,
         .fs_loc = (uint8_t)dyn->cal.color_map[i],
         .blend_enable = rt_blend ? 1 : 0,
         .float_rtz = (uint8_t)format_float_rtz_mode(rt_fmt, d3d_clamp_float_rt),
         .color_op = rt_blend ? (uint8_t)cb.color_blend_op : 0,
         .alpha_op = rt_blend ? (uint8_t)cb.alpha_blend_op : 0,
         .src_color = rt_blend ? (uint8_t)cb.src_color_blend_factor : 0,
         .dst_color = rt_blend ? (uint8_t)cb.dst_color_blend_factor : 0,
         .src_alpha = rt_blend ? (uint8_t)cb.src_alpha_blend_factor : 0,
         .dst_alpha = rt_blend ? (uint8_t)cb.dst_alpha_blend_factor : 0,
      };
   }
   /* Compute render area, scissor, viewport, and dispatch grid BEFORE packing
    * descriptors or compiling so oversized passes skip all work and AGX3B
    * compressed block-store knows whether 32x32 tiles straddle renderArea. */
   const int32_t ra_x0 = CLAMP(render->area.offset.x, 0, (int32_t)mip_w);
   const int32_t ra_y0 = CLAMP(render->area.offset.y, 0, (int32_t)mip_h);
   const int32_t ra_x1 =
      CLAMP((int64_t)render->area.offset.x + render->area.extent.width, ra_x0,
            (int64_t)mip_w);
   const int32_t ra_y1 =
      CLAMP((int64_t)render->area.offset.y + render->area.extent.height, ra_y0,
            (int64_t)mip_h);

   if (any_agx2_compressed) {
      for (unsigned i = 0; i < rt_count; ++i) {
         if (!rt_agx2_compressed[i])
            continue;
         const struct hk_image_view *iv = render->color_att[i].iview;
         const struct hk_image *img =
            container_of(iv->vk.image, struct hk_image, vk);
         const int32_t rt_w =
            (int32_t)u_minify(img->vk.extent.width, iv->vk.base_mip_level);
         const int32_t rt_h =
            (int32_t)u_minify(img->vk.extent.height, iv->vk.base_mip_level);
         if (ra_x0 != 0 || ra_y0 != 0 || ra_x1 != rt_w || ra_y1 != rt_h) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PASS_SHAPE);
            return false;
         }
      }
   }

   const VkRect2D sc = dyn->vp.scissors[0];
   const int32_t sc_x0 = CLAMP(sc.offset.x, ra_x0, ra_x1);
   const int32_t sc_y0 = CLAMP(sc.offset.y, ra_y0, ra_y1);
   const int32_t sc_x1 =
      CLAMP((int64_t)sc.offset.x + sc.extent.width, sc_x0, (int64_t)ra_x1);
   const int32_t sc_y1 =
      CLAMP((int64_t)sc.offset.y + sc.extent.height, sc_y0, (int64_t)ra_y1);

   const VkViewport vp = dyn->vp.viewports[0];
   const float vp_min_x = MIN2(vp.x, vp.x + vp.width);
   const float vp_max_x = MAX2(vp.x, vp.x + vp.width);
   const float vp_min_y = MIN2(vp.y, vp.y + vp.height);
   const float vp_max_y = MAX2(vp.y, vp.y + vp.height);

   const bool load_clear = load_clear_mask != 0;
   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   if (load_clear) {
      disp_x0 = ra_x0;
      disp_y0 = ra_y0;
      disp_x1 = ra_x1;
      disp_y1 = ra_y1;
   } else {
      const int32_t vpx0 = (int32_t)floorf(vp_min_x);
      const int32_t vpy0 = (int32_t)floorf(vp_min_y);
      const int32_t vpx1 = (int32_t)ceilf(vp_max_x);
      const int32_t vpy1 = (int32_t)ceilf(vp_max_y);
      disp_x0 = CLAMP(vpx0, sc_x0, sc_x1);
      disp_y0 = CLAMP(vpy0, sc_y0, sc_y1);
      disp_x1 = CLAMP(vpx1, disp_x0, sc_x1);
      disp_y1 = CLAMP(vpy1, disp_y0, sc_y1);
   }

   const uint32_t disp_w = (uint32_t)MAX2(disp_x1 - disp_x0, 0);
   const uint32_t disp_h = (uint32_t)MAX2(disp_y1 - disp_y0, 0);
   if (disp_w == 0 || disp_h == 0) {
      /* Completely clipped/empty pass: fall back to normal path cleanly. */
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DRAW_SHAPE);
      return false;
   }
   const uint64_t disp_px = (uint64_t)disp_w * (uint64_t)disp_h;
   if (disp_px > HK_FS2CS_MAX_PIXELS) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_MAX_PIXELS);
      return false;
   }

   /* For AGX3B compressed block-store, each 16x16 WG writes a full 32x32 tile
    * through IMGWBLK (clipped at mip_w/mip_h by PBE). Preserve untouched
    * pixels via dst texture reads whenever loadOp == LOAD or renderArea does
    * not align to 32x32 tiles. */
   if (use_block_store) {
      const bool ra_aligned = hk_g17p_block_upload_region_aligned(
         mip_w, mip_h, ra_x0, ra_y0, (uint32_t)(ra_x1 - ra_x0),
         (uint32_t)(ra_y1 - ra_y0));
      if (render->color_att[0].load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
          !ra_aligned) {
         rt_needs_dst[0] = true;
         any_dst_read = true;
      }
   }
   key.needs_dst_read = any_dst_read ? 1 : 0;
   key.raw_tex_desc = (agx2 && any_dst_read) ? 1 : 0;
   key.legacy_vbo = !hk_chip_raw_vbo_fetch(dev->dev.chip) ? 1 : 0;
   key.no_tex_extent_spare =
      !agx_chip_texture_descriptor_spare_word(dev->dev.chip) ? 1 : 0;

   /* Pack PBE descriptors into descs.pbe[0..rt_count-1]. For RTs that read
    * dst, pack raw texture descriptors into descs.tex[i] on AGX2, or populate
    * sampled_images heap indices into descs.tex_heap[i].index (read at
    * HK_FS2CS_TEX_DESC_OFF(i) + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET by
    * indexed sampler/read lowering). */
   struct hk_fs2cs_desc_table descs = {0};
   for (unsigned i = 0; i < rt_count; ++i) {
      if (use_block_store) {
         descs.pbe[i] = render->color_att[i].iview->planes[0].eot;
      } else {
         const bool force_uncomp =
            !supports_compressed_pbe &&
            (agx2 || render->color_att[i].g17p_uncompressed_eot);
         if (!hk_image_view_pack_fs2cs_pbe_ex(
                dev, render->color_att[i].iview, force_uncomp, &descs.pbe[i])) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
            return false;
         }
      }
      if (rt_needs_dst[i]) {
         const bool tex_ok = agx2
            ? hk_image_view_pack_fs2cs_tex(dev, render->color_att[i].iview,
                                           &descs.tex[i])
            : hk_image_view_get_fs2cs_tex_heap_index(
                 dev, render->color_att[i].iview, &descs.tex_heap[i].index);
         if (!tex_ok) {
            fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_PBE);
            return false;
         }
      }
   }

   if (!fs2cs_build_vbo_key(gfx, vs, dyn, &key)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_VBO);
      return false;
   }

   bool uses_txd = false;
   struct hk_shader *fs2cs_cs =
      hk_fs2cs_get_or_compile(dev, vs, fs, &key, &uses_txd);
   if (!fs2cs_cs || !fs2cs_cs->only_linked || fs2cs_cs->data_size != 0 ||
       (!agx2 && any_dst_read && !fs2cs_cs->info.agx3_indexed_sampler_valid) ||
       (use_block_store &&
        !hk_fs2cs_block_store_cs_ok(fs2cs_cs->b.info.nr_gprs,
                                    fs2cs_cs->b.info.scratch_size,
                                    fs2cs_cs->b.info.stats.spills,
                                    fs2cs_cs->b.info.stats.fills))) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_COMPILE);
      return false;
   }
   /* Shaders whose fast branch fell back to 1/4-rate txd/quad-shuffle only beat
    * hardware 3D on small targets (<= 256x256); refuse them on large targets. */
   if (uses_txd && disp_px > 65536u) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_TXD);
      return false;
   }

   const uint32_t wg_sz = (use_block_store || any_dst_read) ? 16u : 8u;
   const uint32_t tile_px = use_block_store ? 32u : wg_sz;
   const int32_t orig_x = use_block_store ? (disp_x0 & ~31)
                        : any_dst_read    ? (disp_x0 & ~15)
                                          : disp_x0;
   const int32_t orig_y = use_block_store ? (disp_y0 & ~31)
                        : any_dst_read    ? (disp_y0 & ~15)
                                          : disp_y0;
   const uint32_t tiles_x = DIV_ROUND_UP((uint32_t)(disp_x1 - orig_x), tile_px);
   const uint32_t tiles_y = DIV_ROUND_UP((uint32_t)(disp_y1 - orig_y), tile_px);

   /* Flush graphics push descriptors, VBO root entries, and VS/FS constants. */
   if (gfx->descriptors.push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, &gfx->descriptors);
   if (vs->info.vs.attribs_read)
      hk_fs2cs_refresh_vbo_root(cmd, vs, dyn);

   const uint64_t vs_const =
      vs->data_size ? hk_cmd_upload_constants(cmd, vs, MESA_SHADER_VERTEX) : 0;
   const uint64_t fs_const =
      fs->data_size ? hk_cmd_upload_constants(cmd, fs, MESA_SHADER_FRAGMENT) : 0;
   if ((vs->data_size && !vs_const) || (fs->data_size && !fs_const)) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      return false;
   }

   const bool z_neg1_to_1 = dyn->vp.depth_clip_negative_one_to_one;
   const float vp_scale_x = vp.width * 0.5f;
   const float vp_scale_y = vp.height * 0.5f;
   const float vp_trans_x = vp.x + vp_scale_x;
   const float vp_trans_y = vp.y + vp_scale_y;
   const float vp_z_scale =
      z_neg1_to_1 ? 0.5f * (vp.maxDepth - vp.minDepth)
                  : (vp.maxDepth - vp.minDepth);
   const float vp_z_bias =
      z_neg1_to_1 ? 0.5f * (vp.maxDepth + vp.minDepth) : vp.minDepth;
   const float vp_min_z = MIN2(vp.minDepth, vp.maxDepth);
   const float vp_max_z = MAX2(vp.minDepth, vp.maxDepth);

   uint32_t pflags = 0;
   if (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT)
      pflags |= HK_FS2CS_FLAG_CULL_FRONT;
   if (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT)
      pflags |= HK_FS2CS_FLAG_CULL_BACK;
   if (dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE)
      pflags |= HK_FS2CS_FLAG_FRONT_CCW;
   if (dyn->rs.depth_clamp_enable)
      pflags |= HK_FS2CS_FLAG_DEPTH_CLAMP;
   if (!vk_rasterization_state_depth_clip_enable(&dyn->rs))
      pflags |= HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE;
   if (z_neg1_to_1)
      pflags |= HK_FS2CS_FLAG_Z_NEG1_TO_1;
   if (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
      pflags |= HK_FS2CS_FLAG_PROVOKING_LAST;

   uint64_t ib_addr = 0;
   uint32_t ib_range = 0;
   uint32_t ib_size_B = 4;
   if (cmd->state.fs2cs.indexed) {
      ib_size_B = agx_index_size_to_B(gfx->index.size);
      ib_addr = gfx->index.buffer.addr;
      ib_range = (uint32_t)MIN2(gfx->index.buffer.range, (uint64_t)UINT32_MAX);
   }

   struct hk_fs2cs_params params = {
      .vp_scale_x = vp_scale_x,
      .vp_scale_y = vp_scale_y,
      .vp_trans_x = vp_trans_x,
      .vp_trans_y = vp_trans_y,
      .vp_z_scale = vp_z_scale,
      .vp_z_bias = vp_z_bias,
      .vp_min_z = vp_min_z,
      .vp_max_z = vp_max_z,
      .vp_min_x = vp_min_x,
      .vp_max_x = vp_max_x,
      .vp_min_y = vp_min_y,
      .vp_max_y = vp_max_y,
      .origin_x = orig_x,
      .origin_y = orig_y,
      .disp_x0 = disp_x0,
      .disp_y0 = disp_y0,
      .disp_x1 = disp_x1,
      .disp_y1 = disp_y1,
      .ra_x0 = ra_x0,
      .ra_y0 = ra_y0,
      .ra_x1 = ra_x1,
      .ra_y1 = ra_y1,
      .sc_x0 = sc_x0,
      .sc_y0 = sc_y0,
      .sc_x1 = sc_x1,
      .sc_y1 = sc_y1,
      .blend_constants = {
         dyn->cb.blend_constants[0],
         dyn->cb.blend_constants[1],
         dyn->cb.blend_constants[2],
         dyn->cb.blend_constants[3],
      },
      .first_vertex = cmd->state.fs2cs.first,
      .vertex_offset = cmd->state.fs2cs.vertex_offset,
      .first_instance = cmd->state.fs2cs.first_instance,
      .flags = pflags,
      .load_clear_mask = load_clear_mask,
      .index_buffer_addr = ib_addr,
      .index_buffer_range_B = ib_range,
      .index_size_B = ib_size_B,
      .mip_w = (int32_t)mip_w,
      .mip_h = (int32_t)mip_h,
   };
   for (unsigned i = 0; i < rt_count; ++i) {
      hk_fs2cs_normalize_clear_color(rt_fmts[i],
                                     render->color_att[i].clear_colour,
                                     params.clear_color[i]);
   }

   const size_t pbe_upload_B =
      !any_dst_read ? rt_count * sizeof(descs.pbe[0])
      : agx2        ? offsetof(struct hk_fs2cs_desc_table, tex[rt_count])
                    : offsetof(struct hk_fs2cs_desc_table, tex_heap[rt_count]);
   uint64_t pbe_gpu = hk_pool_upload(cmd, &descs, pbe_upload_B, 32);
   uint64_t params_gpu = hk_pool_upload(cmd, &params, sizeof(params), 16);
   if (!pbe_gpu || !params_gpu) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      return false;
   }

   /* Upload an immutable graphics root snapshot augmented with pbe_set and
    * geometry_params without mutating cmd->state.gfx.descriptors.root. When
    * either bound shader carries an unpromoted late-descriptor lazy-twin
    * source, snapshot the full root table so submit-time patching can rebuild
    * constants and uniform DMA ranges for the promoted twin. */
   const bool needs_lazy_site =
      fs2cs_shader_has_late_lazy_source(vs_api) ||
      fs2cs_shader_has_late_lazy_source(fs_api);
   struct hk_lazy_twin_ref *vs_ref = NULL, *fs_ref = NULL;
   if (unlikely(needs_lazy_site)) {
      if (agx2 || agx_chip_is_agx3d(dev->dev.chip)) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
         return false;
      }
      vs_ref = hk_api_shader_get_lazy_twin_ref(vs_api);
      fs_ref = hk_api_shader_get_lazy_twin_ref(fs_api);
      if (!vs_ref || !fs_ref) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_SHADERS);
         return false;
      }
   }

   const size_t root_size =
      unlikely(needs_lazy_site) ? sizeof(struct hk_root_descriptor_table)
                                : hk_shader_root_size(fs2cs_cs);
   struct agx_ptr root_alloc = hk_pool_alloc(cmd, root_size, 64);
   if (!root_alloc.gpu) {
      fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
      return false;
   }

   struct hk_root_descriptor_table root_copy = gfx->descriptors.root;
   root_copy.root_desc_addr = root_alloc.gpu;
   root_copy.sets[key.pbe_set] = pbe_gpu;
   root_copy.draw.geometry_params = params_gpu;
   root_copy.draw.vs_constant_data_addr = vs_const;
   root_copy.draw.fs_constant_data_addr = fs_const;
   root_copy.printf_buffer_address = dev->dev.printf_buffer_address;
   root_copy.sampler_heap_address =
      dev->samplers.table.bo && dev->samplers.table.bo->va
         ? dev->samplers.table.bo->va->addr
         : 0;
   root_copy.physical_sparse_map =
      dev->physical_sparse_map ? dev->physical_sparse_map->va->addr : 0;
   root_copy.physical_sparse_base = dev->dev.main_heap_base;
   root_copy.physical_sparse_size = dev->dev.main_heap_size;
   root_copy.shared_atomic64_locks =
      dev->shared_atomic64_locks ? dev->shared_atomic64_locks->va->addr : 0;
   memcpy(root_alloc.cpu, &root_copy, root_size);

   /* Determine whether we can coalesce into the open FS2CS CDM stream or must
    * open a fresh CDM stream for this render pass replacement. */
   const bool needs_gfx_mem = render->m5_attachments_reach_memory;
   const uint16_t stream_kinds =
      HK_SYNC_GFX | (needs_gfx_mem ? HK_SYNC_GFX_MEM : 0);

   struct hk_cs *open_cs = cmd->current_cs.cs;
   bool overlaps_open_cs = false;
   const bool can_coalesce =
      hk_fs2cs_cs_coalesceable(open_cs) &&
      hk_sync_can_reuse_fs2cs_cs_ex(cmd, vdm_cs, open_cs, &overlaps_open_cs);
   struct hk_cs *target_cs = NULL;
   void *dispatch_record = NULL;

   if (can_coalesce) {
      /* hk_CmdPipelineBarrier2() already emitted the required CDM visibility
       * flush for any RAW/WAW barrier on open_cs (and kept the weak ordering
       * barrier for pure WAR/execution-only or disjoint attachment-only
       * barriers), while hk_agx3_prepare_cdm_dispatch_ex() materializes any
       * deferred SSBO/transfer flush. Only emit a visibility flush here when
       * this pass overlaps an attachment already written by open_cs, or when
       * an internal hk_sync_barrier() cut on open_cs bypassed
       * hk_CmdPipelineBarrier2() (leaving app_dispatch_end armed). */
      const bool unbarriered_dep =
         (vdm_cs->sync.dep[HK_SYNC_CDM].cut == open_cs ||
          vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut == open_cs) &&
         open_cs->app_dispatch_end == open_cs->current;
      if (overlaps_open_cs || unbarriered_dep) {
         if (unlikely(open_cs->pending_indirect.size))
            hk_flush_pending_indirect(cmd, open_cs);
         const bool alias_scope = hk_cmd_alias_scope(cmd);
         if (hk_cdm_visibility_flush_needed(dev, open_cs, alias_scope)) {
            hk_ensure_cs_has_space(cmd, open_cs,
                                   agx2 ? AGX_CDM_BARRIER_LENGTH
                                        : AGX3_CDM_BARRIER_SIZE);
            hk_cdm_visibility_flush(dev, open_cs, alias_scope);
         } else {
            open_cs->app_dispatch_end = NULL;
            open_cs->overlap_precomp_end = NULL;
         }
         if (!agx2 && !alias_scope)
            hk_cdm_note_alias_site(cmd, open_cs);
      }

      bool reset_ok = true;
      if (agx2 && any_agx2_compressed && fs2cs_cs->info.set_count + 1 <= 16)
         reset_ok = hk_fs2cs_reset_agx2_compressed_meta(
            cmd, open_cs, render, rt_agx2_compressed, rt_count);

      const bool dispatched =
         reset_ok &&
         (agx2 ? hk_fs2cs_dispatch_agx2(cmd, open_cs, fs2cs_cs, root_alloc.gpu,
                                        tiles_x, tiles_y, wg_sz)
          : agx_chip_hal300_path(dev->dev.chip)
             ? hk_fs2cs_dispatch_m5(cmd, open_cs, fs2cs_cs, &root_copy,
                                    root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                    &dispatch_record)
             : hk_fs2cs_dispatch_g17p(cmd, open_cs, fs2cs_cs, &root_copy,
                                      root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                      &dispatch_record));
      if (!dispatched) {
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
         return false;
      }

      target_cs = open_cs;
      open_cs->compute_attachments.complete = false;
      if (vdm_cs->sync.alias_image_render)
         open_cs->sync.alias_image_render = true;
      for (unsigned i = 0; i < rt_count; ++i) {
         const struct hk_image_view *iv = render->color_att[i].iview;
         const uint32_t l0 = iv->vk.base_array_layer;
         hk_sync_pass_fill(cmd, iv->vk.image, iv->vk.base_mip_level, l0, l0 + 1);
         open_cs->fs2cs_dirty_att_bloom |=
            hk_image_att_bloom_cmd(cmd, iv->vk.image);
      }
      hk_sync_replace_render_into_cs(cmd, vdm_cs, open_cs, stream_kinds);
      if (unlikely(hk_fs2cs_stats_enabled()))
         p_atomic_inc(&dev->fs2cs.stats.coalesced);
   } else {
      hk_cmd_buffer_end_compute(cmd);
      const struct list_head *before_fills = cmd->control_streams.prev;
      cmd->sync.kind_override = stream_kinds;

      struct hk_cs *cdm_cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
      bool reset_ok = true;
      if (cdm_cs && agx2 && any_agx2_compressed &&
          fs2cs_cs->info.set_count + 1 <= 16)
         reset_ok = hk_fs2cs_reset_agx2_compressed_meta(
            cmd, cdm_cs, render, rt_agx2_compressed, rt_count);
      const bool dispatched =
         cdm_cs && reset_ok &&
         (agx2 ? hk_fs2cs_dispatch_agx2(cmd, cdm_cs, fs2cs_cs, root_alloc.gpu,
                                        tiles_x, tiles_y, wg_sz)
          : agx_chip_hal300_path(dev->dev.chip)
             ? hk_fs2cs_dispatch_m5(cmd, cdm_cs, fs2cs_cs, &root_copy,
                                    root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                    &dispatch_record)
             : hk_fs2cs_dispatch_g17p(cmd, cdm_cs, fs2cs_cs, &root_copy,
                                      root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                      &dispatch_record));
      if (!dispatched) {
         cmd->sync.kind_override = 0;
         if (cdm_cs && cdm_cs->stats.cmds == 0) {
            hk_sync_forget_stream(cmd, cdm_cs);
            list_del(&cdm_cs->node);
            hk_cs_recycle_for_cmd(cmd, cdm_cs);
            cmd->current_cs.cs = NULL;
         } else {
            hk_cmd_buffer_end_compute(cmd);
         }
         fs2cs_stat_refuse(dev, HK_FS2CS_REFUSE_DISPATCH);
         return false;
      }

      target_cs = cdm_cs;
      cdm_cs->compute_attachments.complete = false;
      cmd->sync.kind_override = 0;
      if (vdm_cs->sync.alias_image_render)
         cdm_cs->sync.alias_image_render = true;
      for (unsigned i = 0; i < rt_count; ++i) {
         const struct hk_image_view *iv = render->color_att[i].iview;
         const uint32_t l0 = iv->vk.base_array_layer;
         hk_sync_pass_fill(cmd, iv->vk.image, iv->vk.base_mip_level, l0, l0 + 1);
         cdm_cs->fs2cs_dirty_att_bloom |=
            hk_image_att_bloom_cmd(cmd, iv->vk.image);
      }
      hk_sync_replace_render(cmd, vdm_cs, before_fills);
   }

   if (unlikely(needs_lazy_site && dispatch_record)) {
      const uint32_t vs_min_lod =
         (vs_api->late_desc_lazy_twin && vs_api->min_lod_source)
            ? (vs_api->min_lod_candidate_mask & ~vs_api->min_lod_emulated_mask)
            : 0;
      const uint32_t fs_min_lod =
         (fs_api->late_desc_lazy_twin && fs_api->min_lod_source)
            ? (fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask)
            : 0;
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_FS2CS,
         .cs = target_cs,
         .record = dispatch_record,
         .needs_border =
            (vs_api->late_desc_lazy_twin && vs_api->border_source != NULL) ||
            (fs_api->late_desc_lazy_twin && fs_api->border_source != NULL),
         .needs_minmax =
            (vs_api->late_desc_lazy_twin && vs_api->minmax_source != NULL) ||
            (fs_api->late_desc_lazy_twin && fs_api->minmax_source != NULL),
         .lod_bias_trigger_mask =
            ((vs_api->late_desc_lazy_twin && vs_api->lod_bias_source)
                ? vs_api->lod_bias_trigger_mask : 0) |
            ((fs_api->late_desc_lazy_twin && fs_api->lod_bias_source)
                ? fs_api->lod_bias_trigger_mask : 0),
         .needs_long_texel =
            (vs_api->late_desc_lazy_twin && vs_api->long_texel_source != NULL) ||
            (fs_api->late_desc_lazy_twin && fs_api->long_texel_source != NULL),
         .min_lod_unemulated_mask = vs_min_lod | fs_min_lod,
         .root_gpu = root_alloc.gpu,
         .root_cpu = root_alloc.cpu,
         .root_size = (uint32_t)root_size,
         .fs2cs = {
            .vs_ref = vs_ref,
            .fs_ref = fs_ref,
            .key = key,
            .global_size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
            .local_size = {(uint16_t)wg_sz, (uint16_t)wg_sz, 1u},
         },
      };
      const uint16_t fs2cs_minmax_mask =
         (vs_api->late_desc_lazy_twin && vs_api->minmax_source
             ? vs_api->minmax_set_mask
             : 0) |
         (fs_api->late_desc_lazy_twin && fs_api->minmax_source
             ? fs_api->minmax_set_mask
             : 0);
      hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &gfx->descriptors,
                                        fs2cs_minmax_mask);
      hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
   }

   /* Retire the unused VDM stream; leave cmd->current_cs.cs open so the next
    * consecutive FS2CS pass can coalesce into it across an in-stream barrier. */
   hk_sync_forget_stream(cmd, vdm_cs);
   list_del(&vdm_cs->node);
   hk_cs_recycle_for_cmd(cmd, vdm_cs);
   cmd->current_cs.gfx = NULL;
   cmd->state.fs2cs.pending = false;

   if (unlikely(hk_fs2cs_stats_enabled())) {
      p_atomic_inc(&dev->fs2cs.stats.hits);
      fs2cs_maybe_periodic_dump(dev);
   }

   return true;
}
