/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * General 1-draw depthless fullscreen render-pass-to-compute lowering (FS2CS).
 *
 * On M5, dependent render passes must serialize TA after the previous render's
 * 3D work. Single-draw depthless render passes (bloom, blur, downsample,
 * upsample, tone-map, post-process, composite) pay ~17-50 us of TA/3D kick and
 * handoff overhead per pass. Lowering eligible 1-draw passes into native CDM
 * compute dispatches that evaluate the vertex shader, perform exact homogeneous
 * rasterization with 2x2 quad derivatives, run the fragment shader, and store
 * through hardware PBE eliminates the TA/3D handoff and lets consecutive passes
 * coalesce into one CDM stream separated by hardware cache-flush barriers.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "agx_chip.h"
#include "agx_linker.h"
#include "agx_nir.h"
#include "agx_nir_lower_vbo.h"
#include "hk_native_descriptor_pack.h"
#include "nir.h"
#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "vk_graphics_state.h"
#include "vulkan/vulkan_core.h"

struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_image_view;
struct hk_shader;
struct hk_root_descriptor_table;

enum hk_fs2cs_topology {
   HK_FS2CS_TOPO_TRI_LIST = 0,
   HK_FS2CS_TOPO_TRI_STRIP = 1,
   HK_FS2CS_TOPO_TRI_FAN = 2,
};

#define HK_FS2CS_MAX_COALESCED_BATCH 512u
#define HK_FS2CS_MAX_PIXELS 600000u

#define HK_FS2CS_MAX_RTS 4

enum hk_fs2cs_rt_base_type {
   HK_FS2CS_RT_FLOAT = 0,
   HK_FS2CS_RT_UINT = 1,
   HK_FS2CS_RT_SINT = 2,
};

enum hk_fs2cs_rt_clamp {
   HK_FS2CS_CLAMP_NONE = 0,
   HK_FS2CS_CLAMP_UNORM = 1,
   HK_FS2CS_CLAMP_SNORM = 2,
};

enum hk_fs2cs_float_rtz {
   HK_FS2CS_FLOAT_RTZ_NONE = 0,
   HK_FS2CS_FLOAT_RTZ_F16 = 1,
   HK_FS2CS_FLOAT_RTZ_R11G11B10F = 2,
};

enum hk_fs2cs_param_flags {
   HK_FS2CS_FLAG_CULL_FRONT = BITFIELD_BIT(0),
   HK_FS2CS_FLAG_CULL_BACK = BITFIELD_BIT(1),
   HK_FS2CS_FLAG_FRONT_CCW = BITFIELD_BIT(2),
   HK_FS2CS_FLAG_DEPTH_CLAMP = BITFIELD_BIT(3),
   HK_FS2CS_FLAG_Z_NEG1_TO_1 = BITFIELD_BIT(4),
   HK_FS2CS_FLAG_PROVOKING_LAST = BITFIELD_BIT(5),
   HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE = BITFIELD_BIT(6),
};

/* Per-dispatch uniform parameter block passed via root.draw.geometry_params. */
struct hk_fs2cs_params {
   float vp_scale_x, vp_scale_y, vp_trans_x, vp_trans_y;
   float vp_z_scale, vp_z_bias;
   float vp_min_z, vp_max_z;
   float vp_min_x, vp_max_x;
   float vp_min_y, vp_max_y;

   int32_t origin_x, origin_y;
   int32_t disp_x0, disp_y0, disp_x1, disp_y1;
   int32_t ra_x0, ra_y0, ra_x1, ra_y1;
   int32_t sc_x0, sc_y0, sc_x1, sc_y1;

   uint32_t clear_color[HK_FS2CS_MAX_RTS][4];
   float blend_constants[4];

   uint32_t first_vertex;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint32_t flags;
   uint32_t load_clear_mask;
   uint32_t _pad_p;

   uint64_t index_buffer_addr;
   uint32_t index_buffer_range_B;
   uint32_t index_size_B;
   int32_t mip_w, mip_h;
};

/* AGX3B compressed 32x32 compute imageblock + block-store (IMGWBLK) mode.
 * HK_FS2CS_BLOCK_NONE uses scalar bindless_image_store (M5 Gen10 compressed
 * storage PBE, or uncompressed targets on AGX3B). */
enum hk_fs2cs_block_fmt {
   HK_FS2CS_BLOCK_NONE = 0,
   HK_FS2CS_BLOCK_U8NORM_4,
   HK_FS2CS_BLOCK_S8NORM_4,
   HK_FS2CS_BLOCK_SRGBA8_4,
   HK_FS2CS_BLOCK_U8NORM_1,
   HK_FS2CS_BLOCK_S8NORM_1,
   HK_FS2CS_BLOCK_SRGBA8_1,
   HK_FS2CS_BLOCK_I8_4,
   HK_FS2CS_BLOCK_I8_1,
   HK_FS2CS_BLOCK_RGB10A2,
   HK_FS2CS_BLOCK_RG11B10F,
   HK_FS2CS_BLOCK_F16_1,
   HK_FS2CS_BLOCK_F16_2,
   HK_FS2CS_BLOCK_F16_4,
   HK_FS2CS_BLOCK_I16_1,
   HK_FS2CS_BLOCK_I16_2,
   HK_FS2CS_BLOCK_I16_4,
   HK_FS2CS_BLOCK_I32_1,
   HK_FS2CS_BLOCK_I32_2,
   HK_FS2CS_BLOCK_I32_4,
};

struct hk_fs2cs_rt_key {
   uint8_t base_type : 2;    /* enum hk_fs2cs_rt_base_type */
   uint8_t clamp_mode : 2;   /* enum hk_fs2cs_rt_clamp */
   uint8_t write_mask : 4;   /* 4-bit mask (0xf when all format channels written) */
   uint8_t fs_loc : 2;       /* mapped FS output location (0..HK_FS2CS_MAX_RTS-1) */
   uint8_t blend_enable : 1;
   uint8_t float_rtz : 2;    /* enum hk_fs2cs_float_rtz */
   uint8_t _pad0 : 3;
   uint8_t color_op : 4;     /* VkBlendOp (0..4) */
   uint8_t alpha_op : 4;     /* VkBlendOp (0..4) */
   uint8_t _pad1;
   uint8_t src_color;        /* VkBlendFactor (0..14) */
   uint8_t dst_color;        /* VkBlendFactor (0..14) */
   uint8_t src_alpha;        /* VkBlendFactor (0..14) */
   uint8_t dst_alpha;        /* VkBlendFactor (0..14) */
};

/* Compile-time cache key for a fused VS+FS->CS compute kernel. */
struct hk_fs2cs_key {
   uint64_t vs_id;
   uint64_t fs_id;
   uint32_t attribs_read;
   struct agx_velem_key attribs[AGX_MAX_ATTRIBS];
   uint8_t num_verts;           /* 3, 4, or 6 */
   uint8_t topology;            /* enum hk_fs2cs_topology */
   uint8_t indexed : 1;         /* 0 or 1 */
   uint8_t needs_dst_read : 1;  /* 0 or 1 -> 16x16 tile-aligned WG + barrier */
   uint8_t dynamic_strides : 1; /* 0 or 1 */
   uint8_t raw_tex_desc : 1;    /* 0 = AGX3 heap index, 1 = AGX2 raw tex desc */
   uint8_t legacy_vbo : 1;      /* 0 = agx_nir_lower_vbo_raw (AGX3), 1 = agx_nir_lower_vbo (AGX2) */
   uint8_t no_tex_extent_spare : 1; /* 1 when !agx_chip_texture_descriptor_spare_word() */
   uint8_t _flags_pad : 2;
   uint8_t rt_count;            /* 1..HK_FS2CS_MAX_RTS */
   uint8_t pbe_set;             /* descriptor set slot carrying RT PBEs (+ texs) */
   uint8_t block_fmt;           /* enum hk_fs2cs_block_fmt (0 = scalar PBE) */
   struct hk_fs2cs_rt_key rts[HK_FS2CS_MAX_RTS];
};

enum hk_fs2cs_refusal {
   HK_FS2CS_REFUSE_DISABLED = 0,
   HK_FS2CS_REFUSE_NOT_FIRST_DRAW,
   HK_FS2CS_REFUSE_PASS_SHAPE,
   HK_FS2CS_REFUSE_RT_COUNT,
   HK_FS2CS_REFUSE_DEPTH_STENCIL,
   HK_FS2CS_REFUSE_ATTACHMENT,
   HK_FS2CS_REFUSE_DRAW_SHAPE,
   HK_FS2CS_REFUSE_MAX_PIXELS,
   HK_FS2CS_REFUSE_DYNAMIC_STATE,
   HK_FS2CS_REFUSE_BLEND,
   HK_FS2CS_REFUSE_WRITEMASK,
   HK_FS2CS_REFUSE_SHADERS,
   HK_FS2CS_REFUSE_VBO,
   HK_FS2CS_REFUSE_PBE,
   HK_FS2CS_REFUSE_COMPILE,
   HK_FS2CS_REFUSE_TXD,
   HK_FS2CS_REFUSE_DISPATCH,
   HK_FS2CS_REFUSE_FLUSHED_MIDPASS,
   HK_FS2CS_REFUSE_COUNT,
};

struct hk_fs2cs_stats {
   uint64_t hits;
   uint64_t coalesced;
   uint64_t compiled;
   uint64_t cache_hits;
   uint64_t refusals[HK_FS2CS_REFUSE_COUNT];
};

struct hk_fs2cs_cache {
   simple_mtx_t lock;
   struct hash_table *ht;
   uint64_t next_shader_id;
   struct hk_fs2cs_stats stats;
};

/* Deferred 1st draw state embedded in struct hk_graphics_state. */
struct hk_fs2cs_pending {
   bool pending;
   bool indexed;
   uint32_t count;
   uint32_t first;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint64_t saved_dyn_gen;
   struct vk_dynamic_graphics_state saved_dyn;
   struct vk_vertex_input_state saved_vi;
   bool has_saved_vi;
};

/* Chips supported by HK_FS2CS: AGX2 (M1/M2), AGX3B (Gen9), and HAL300 (M5/G18G). */
static inline bool
hk_fs2cs_supported_chip(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip) || agx_chip_is_agx2(chip);
}

/* First descriptor-set slot past all sets referenced by VS/FS fs2cs_nir. */
unsigned hk_fs2cs_pbe_set(const struct hk_shader *vs,
                          const struct hk_shader *fs);

/* Diagnostic stats reporting (HK_FS2CS_STATS / HK_FS2CS_STATS_FILE). */
bool hk_fs2cs_stats_enabled(void);

/* AGX3B compressed block-store format mapping helpers. */
enum hk_fs2cs_block_fmt hk_fs2cs_block_fmt_for_pipe(enum pipe_format fmt);
unsigned hk_fs2cs_block_fmt_stride_B(enum hk_fs2cs_block_fmt fmt);

/* AGX3B 32x32 block-store FS2CS evaluates four 16x16 quadrants per thread
 * with all four outputs live across a barrier before IMGWBLK. Heavy fragment
 * shaders lose occupancy or spill in that wrapper and run faster on the native
 * hardware 3D tile path. */
#define HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS 48u
#define HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS 104u

static inline bool
hk_fs2cs_block_store_fs_ok(unsigned nr_gprs)
{
   return nr_gprs <= HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS;
}

static inline bool
hk_fs2cs_block_store_cs_ok(unsigned nr_gprs, unsigned scratch_size,
                           unsigned spills, unsigned fills)
{
   return nr_gprs <= HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS &&
          scratch_size == 0 && spills == 0 && fills == 0;
}

/* Device cache lifecycle. */
void hk_fs2cs_cache_init(struct hk_device *dev);
void hk_fs2cs_cache_finish(struct hk_device *dev);
void hk_fs2cs_cache_evict_shader(struct hk_device *dev, uint64_t shader_id);

/* NIR eligibility and fused compute shader builder (hk_nir_fs2cs.c). */
bool hk_fs2cs_vs_eligible(const nir_shader *vs);
bool hk_fs2cs_fs_eligible(const nir_shader *fs, const struct hk_shader *shader);
nir_shader *hk_nir_build_fs2cs(const nir_shader *vs_src,
                               const nir_shader *fs_src,
                               const struct hk_fs2cs_key *key,
                               struct agx_robustness vbo_rs,
                               bool *out_uses_txd);

/* Descriptor table uploaded into root.sets[key.pbe_set].
 *
 * Hardware PBE stores read raw 32-byte descriptors at pbe[rt] (offset rt * 32).
 * On HAL300 (raw_tex_desc == 0), agx_nir_lower_g17g_indexed_reads() rewrites
 * bindless_image_load(off) to load a 32-bit dev->sampled_images heap index
 * from set + off + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET (+64 B) and requires
 * 8-byte alignment on off. Placing each RT's heap index at tex_heap[rt].index
 * (offset 128 + rt * 8) yields off = 64 + rt * 8 (8-byte aligned).
 * On AGX2 (raw_tex_desc == 1), bindless_image_load(off) reads a raw texture
 * descriptor directly from set + off, placed at tex[rt] (offset 128 + rt * 32). */
struct hk_fs2cs_desc_table {
   struct hk_native_pbe_descriptor pbe[HK_FS2CS_MAX_RTS];
   union {
      struct {
         uint32_t index;
         uint32_t _pad;
      } tex_heap[HK_FS2CS_MAX_RTS];
      struct hk_native_texture_descriptor tex[HK_FS2CS_MAX_RTS];
   };
};

#define HK_FS2CS_TEX_DESC_OFF(rt)                                              \
   ((uint32_t)(offsetof(struct hk_fs2cs_desc_table, tex_heap) +                \
               (rt) * sizeof(((struct hk_fs2cs_desc_table *)0)->tex_heap[0]) - \
               AGX_G17P_STORAGE_HEAP_INDEX_OFFSET))

/* PBE and texture descriptor packing / heap lookup for single-sample 2D RTs. */
bool hk_image_view_pack_fs2cs_pbe_ex(struct hk_device *dev,
                                     const struct hk_image_view *view,
                                     bool force_uncompressed,
                                     struct hk_native_pbe_descriptor *out);
bool hk_image_view_pack_fs2cs_pbe(struct hk_device *dev,
                                  const struct hk_image_view *view,
                                  struct hk_native_pbe_descriptor *out);
bool hk_image_view_pack_fs2cs_tex(struct hk_device *dev,
                                  const struct hk_image_view *view,
                                  struct hk_native_texture_descriptor *out);
bool hk_image_view_get_fs2cs_tex_heap_index(struct hk_device *dev,
                                            struct hk_image_view *view,
                                            uint32_t *index_out);

/* Normalize clear color channels absent from `fmt` to match texture fetch
 * swizzles (0 for missing RGB, 1.0f / 1u for missing alpha). */
void hk_fs2cs_normalize_clear_color(enum pipe_format fmt, const uint32_t in[4],
                                    uint32_t out[4]);

/* Check whether an attachment's layout, image usage, per-attachment
 * VkAttachmentFeedbackLoopInfoEXT, and active pipeline/dynamic feedback-loop
 * mask permit FS2CS without a color feedback-loop hazard. */
bool hk_fs2cs_attachment_layout_ok(VkImageLayout layout,
                                   VkImageUsageFlags image_usage,
                                   bool att_feedback_loop,
                                   VkImageAspectFlags feedback_loops);

/* Whether the fragment shader writes the output mapped to an attachment's
 * fs_loc (either directly via loc_written or via gl_FragColor broadcast_rt0). */
static inline bool
hk_fs2cs_rt_written(const struct agx_fs_epilog_link_info *link, uint8_t fs_loc)
{
   const unsigned src = link->broadcast_rt0 ? 0 : fs_loc;
   return (link->loc_written & BITFIELD_BIT(src)) != 0;
}

/* Deferred draw hooks called from hk_cmd_draw.c / hk_cmd_buffer.c. */
bool hk_fs2cs_get_bound_shaders(struct hk_cmd_buffer *cmd,
                                struct hk_shader **vs_out,
                                struct hk_shader **fs_out);
bool hk_fs2cs_try_defer_draw(struct hk_cmd_buffer *cmd, bool indexed,
                             uint32_t count, uint32_t instance_count,
                             uint32_t first, int32_t vertex_offset,
                             uint32_t first_instance);
void hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd);
bool hk_fs2cs_execute_pending(struct hk_cmd_buffer *cmd);

/* Implemented in hk_cmd_draw.c for fallback replay and VBO root refresh. */
void hk_fs2cs_replay_draw(struct hk_cmd_buffer *cmd, bool indexed,
                          uint32_t count, uint32_t first, int32_t vertex_offset,
                          uint32_t first_instance);
void hk_fs2cs_refresh_vbo_root(struct hk_cmd_buffer *cmd,
                               const struct hk_shader *vs,
                               const struct vk_dynamic_graphics_state *dyn);

/* Implemented in hk_cmd_dispatch.c: native CDM launches with graphics root. */
bool hk_fs2cs_dispatch_m5(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                          struct hk_shader *s,
                          const struct hk_root_descriptor_table *root_copy,
                          uint64_t root_gpu, uint32_t tiles_x,
                          uint32_t tiles_y, uint32_t wg_sz, void **record_out);
bool hk_fs2cs_dispatch_g17p(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s,
                            const struct hk_root_descriptor_table *root_copy,
                            uint64_t root_gpu, uint32_t tiles_x,
                            uint32_t tiles_y, uint32_t wg_sz,
                            void **record_out);
bool hk_fs2cs_dispatch_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, uint64_t root_gpu,
                            uint32_t tiles_x, uint32_t tiles_y, uint32_t wg_sz);
bool hk_fs2cs_dispatch_precomp_agx2(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs, uint32_t grid_x,
                                    uint32_t grid_y, uint32_t grid_z,
                                    unsigned idx, const void *data,
                                    size_t data_size);

/* Lookup or compile a fused FS2CS compute shader for (vs, fs, key). */
struct hk_shader *hk_fs2cs_get_or_compile(struct hk_device *dev,
                                          const struct hk_shader *vs,
                                          const struct hk_shader *fs,
                                          const struct hk_fs2cs_key *key,
                                          bool *uses_txd_out);

/* Implemented in hk_shader.c: compile fused CS NIR into an hk_shader. */
struct hk_shader *hk_fs2cs_compile_shader(struct hk_device *dev,
                                          nir_shader *cs_nir,
                                          unsigned set_count);
void hk_fs2cs_destroy_shader(struct hk_device *dev, struct hk_shader *cs);
