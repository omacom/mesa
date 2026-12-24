/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "util/macros.h"
#include "util/u_atomic.h"

#include "util/list.h"
#include "agx_abi.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_tilebuffer.h"
#include "agx_uvs.h"
#include "libagx_dgc.h"
#include "pool.h"
#include "shader_enums.h"

#include "aurora/compiler/agx3_ioto_uniform_program.h"
#include "aurora/compiler/agx_mesh_abi.h"
#include "hk_agx3_ioto_program_core.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_ppp_viewport_payload_core.h"
#include "aurora/lib/agx_vdm_hal200_bind_tail_core.h"
#include "aurora/lib/agx_vdm_mesh_core.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "aurora/libagx/query.h"
#include "hk_query_oq.h"
#include "hk_query_pool.h"

#include "hk_private.h"
#include "hk_descriptor_set_layout.h"
#include "hk_barrier.h"
#include "hk_conditional_render_core.h"
#include "hk_early_reject.h"
#include "hk_fs2cs.h"
#include "hk_fragment_main_tests.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_shader.h"
#include "hk_compute_pair.h"
#include "hk_sync.h"
#include "hk_render_pack.h"
#include "hk_tess_batch.h"

#include "hk_cmd_pool.h"
#include "hk_cs_root_size.h"
#include "hk_descriptor_set.h"
#include "hk_drm_render_core.h"
#include "hk_attachment_footprint.h"
#include "hk_agx3b_patch.h"
#include "hk_ioto_arena_core.h"
#include "hk_nir_root_size.h"
#include "hk_pipeline_statistics_core.h"

#include "aurora/lib/agx_nir_lower_vbo.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "vk_command_buffer.h"

#include <stdio.h>

/* Largest per-thread scratch frame of a kernel that may overlap the
 * application dispatches around it. 64 unordered dispatches of 4096 threads
 * take as long as ordered ones with 512 bytes per thread and five times as
 * long with 1 KB. */
#define HK_M5_OVERLAP_MAX_SCRATCH_B 512

void *hk_cmd_buffer_emit_cdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);
void *hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);

struct set;
struct hk_buffer;
struct hk_cmd_bo;
struct hk_cmd_pool;
struct hk_image_view;
struct hk_push_descriptor_set;
struct hk_ray_tracing_pipeline;
struct hk_api_shader;
struct hk_shader;
struct hk_linked_shader;
struct hk_rt_stack_replay;
struct agx_usc_builder;
struct vk_shader;

/* Dynamic graphics state subset consumed by hk_g17p_build_native_bind_tail().
 * Kept separate from dyn->generation so unrelated dynamic state changes
 * (blend constants, vertex input, color write masks, etc.) never thrash the
 * HAL200 bind tail or its memo. */
struct hk_g17p_bind_tail_dyn_state {
   VkViewport viewports[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS];
   VkRect2D scissors[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS];
   struct vk_stencil_test_face_state stencil_front;
   struct vk_stencil_test_face_state stencil_back;
   uint32_t rasterization_stream;
   uint32_t line_width_raw;
   uint32_t depth_bias_constant_raw;
   uint32_t depth_bias_clamp_raw;
   uint32_t depth_bias_slope_raw;
   VkDepthClampRangeEXT depth_clamp_range;
   VkDepthClampModeEXT depth_clamp_mode;
   uint8_t depth_bias_representation;
   uint8_t viewport_count;
   uint8_t scissor_count;
   uint8_t depth_clip_enable;
   uint8_t polygon_mode;
   uint8_t cull_mode;
   uint8_t front_face;
   uint8_t line_mode;
   uint8_t depth_compare_op;
   uint8_t domain_origin;
   uint8_t rasterization_samples;
   bool line_stipple_enable;
   bool depth_clip_negative_one_to_one;
   bool rasterizer_discard_enable;
   bool depth_clamp_enable;
   bool depth_bias_enable;
   bool depth_bias_exact;
   bool depth_test_enable;
   bool depth_write_enable;
   bool depth_bounds_test_enable;
   bool stencil_test_enable;
};

/* A complete but unpublished HAL200 state update.  The referenced VDM state
 * is command-buffer-owned.  The scissor/depth records stay inline until the
 * draw chooses its live stream, so preparation cannot perturb stream-local
 * indices or make firmware-visible bytes reachable early. */
struct hk_g17p_prepared_bind_tail {
   /* Hot per-draw validation fields grouped at the front so
    * hk_g17p_flush_dynamic_state_fast() and hk_g17p_emit_native_bind_tail()
    * stay in adjacent hot fields on the steady-state draw path. */
   uint64_t dynamic_generation;
   uint64_t descriptor_generation;
   uint64_t non_push_descriptor_generation;
   uint64_t non_dynbuf_descriptor_generation;
   uint64_t vertex_buffer_generation;
   uint64_t root;
   /* The fragment shader variant the tail launches, its published stage
    * program address, and the uniform-DMA set base its program was built
    * with (hk_g17p_dma_set_base()). */
   const struct hk_shader *fragment_shader;
   uint64_t fragment_program;
   uint64_t fragment_dma_set_base;
   struct hk_linked_shader *linked_vs;
   struct hk_linked_shader *linked_fs;
   uint32_t cull_word;
   uint32_t render_view_mask;
   uint32_t stencil_masks;
   uint16_t stencil_ref;
   uint8_t render_color_count;
   uint8_t render_active_color_mask;
   uint8_t render_samples;
   uint8_t viewport_count;
   /* Cached set index returned by hk_g17p_dma_set_index(fragment_shader), or
    * -1 when the fragment shader has no set-sourced uniform DMA span. */
   int8_t fragment_dma_set_index;
   bool depth_bias_enable;
   bool in_meta;
   /* Metadata fields above (including fragment_program and cull_word) match
    * the active state. */
   bool valid;
   /* prepared->tail's embedded FS and CULL records still match
    * fragment_program and cull_word (false after an incremental standalone
    * PPP update until a full bind tail is rebuilt). */
   bool fs_record_in_tail_valid;

   /* Cold state compared only on full bind-tail checks or rebuilds. */
   struct hk_image_view *render_color0;
   struct hk_image_view *render_depth;
   struct hk_image_view *render_stencil;
   VkRect2D render_area;
   VkFormat render_depth_format;
   VkFormat render_stencil_format;
   uint32_t render_width;
   uint32_t render_height;
   uint32_t render_layer_count;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   uint64_t varyings;
   uint32_t varying_counts_32;
   uint32_t varying_counts_16;
   uint32_t occlusion_index;
   uint8_t topology;
   uint8_t object_type;
   uint8_t provoking;
   uint8_t occlusion_mode;
   uint8_t effective_fragment_pass_type;
   bool generate_primitive_id;
   bool force_never_in_shader;
   bool rasterizer_discard;
   /* Control stream for which a late-desc lazy-twin FS site was recorded on
    * this prepared bind tail, so cross-CS reuse does not miss cs->scratch. */
   struct hk_cs *lazy_twin_cs;
   struct agx_vdm_hal200_bind_tail tail;
   uint8_t scissors[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS]
                   [AGX_SCISSOR_LENGTH];
   uint8_t depth_bias[AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS]
                    [AGX_DEPTH_BIAS_LENGTH];
};

/** Root descriptor table. */
struct hk_root_descriptor_table {
   /* Address of this descriptor itself. Must be first for reflection. */
   uint64_t root_desc_addr;

   /* Descriptor set base addresses. Must follow root_desc_addr to match our
    * push layout.
    */
   uint64_t sets[HK_MAX_SETS];

   union {
      struct {
         uint32_t view_index;
         uint32_t ppp_multisamplectl;

         /* Vertex input state, indexed by compacted attribute slot. The
          * bases live at the end of this arm (attrib_base below): the clamp
          * and stride tables at 32 entries exactly fill the 256 bytes the
          * three 16-entry tables used to, which keeps every later field --
          * notably the pinned pipeline_stats offsets -- where it was.
          */
         uint32_t attrib_clamps[AGX_MAX_VBUFS];
         uint32_t attrib_strides[AGX_MAX_VBUFS];

         /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
         uint64_t vertex_outputs;

         /* Address of vertex param buffer if geom/tess is used, else 0 */
         uint64_t vertex_params;

         /* Address of tessellation param buffer if tessellation used, else 0 */
         uint64_t tess_params;

         /* Address of geometry param buffer if GS is used, else 0 */
         uint64_t geometry_params;

         /* Pipeline statistics queries. This is a base address with flags. */
         uint64_t pipeline_stats;
         VkQueryPipelineStatisticFlags pipeline_stats_flags;

         float blend_constant[4];
         uint16_t no_epilog_discard;
         uint16_t _pad1;
         uint16_t api_sample_mask;
         uint16_t _pad2;
         uint16_t force_never_in_shader;
         uint16_t _pad3;
         uint16_t provoking;
         uint16_t _pad4;

         /* True if there is an API geometry shader. If false, there may still
          * be a geometry shader in use (notably for transform feedback) but it
          * should not contribute to pipeline statistics.
          */
         uint16_t api_gs;
         uint16_t _pad5;

         uint16_t rasterization_stream;
         uint16_t _pad6;

         /* Alpha-to-coverage enable for fragment shaders that write the
          * sample mask; they apply it before their own coverage update.
          * Sysval fields must sit at 4-byte offsets (root table loads). */
         uint16_t alpha_to_coverage;

         /* The pass has no attachments, so no storage backs its layers: the
          * hardware sees layer zero, while a fragment shader reading the layer
          * still gets what the vertex stage wrote. */
         uint16_t no_attachments;

         /* Mapping from varying slots written by the last vertex stage to UVS
          * indices. This mapping must be compatible with the fragment shader.
          */
         uint8_t uvs_index[VARYING_SLOT_MAX];

         /* GPU addresses of the immutable NIR constant-data blobs of the
          * bound vertex and fragment shaders, or zero if they have none. */
         uint64_t vs_constant_data_addr;
         uint64_t fs_constant_data_addr;

         /* Stippled Bresenham line setup table and stipple state. Sits outside
          * HK_ROOT_FRAGMENT_HIDDEN_SPANS so fragment-root caching observes it. */
         uint64_t line_stipple_buf;
         uint32_t line_stipple_params; /* [15:0]=pattern, [23:16]=factor-1 */
         uint32_t line_stipple_recip;  /* factor==1 ? 0 : ceil(2^32 / factor) */
         /* Viewport transform and flags for native mesh OutputLinesEXT stipple. */
         float line_stipple_vp[4];     /* scale_x, scale_y, trans_x, trans_y */
         uint32_t line_stipple_flags;  /* bit 0: depth_clip, 1: neg1_to_1, 2: even_width */
         uint32_t _pad_line_stipple;

         /* Secondary poly_vertex_params pointer for chained conservative
          * rasterization (user GS rast_sw or compute mesh -> conservative GS). */
         uint64_t conservative_vp;

         /* Vertex attribute base addresses, indexed by compacted slot. */
         uint64_t attrib_base[AGX_MAX_VBUFS];
      } draw;
      struct {
         /* GPU address of the immutable NIR constant-data blob for the
          * currently bound compute shader. */
         uint64_t constant_data_addr;
         uint64_t group_count_addr;
         uint32_t base_group[3];

         /* Native G17P indirect dispatch only.  The grid helper reads the
          * threadgroup counts at group_count_addr, multiplies them by
          * grid_helper_local_size, and publishes the six-u32 launch geometry
          * at grid_helper_geometry_addr for the main record to consume.  For
          * an indirect-local grid, group_count_addr instead holds a launch
          * geometry, which the geometry copy helper publishes as it is.  Both
          * are zero for every direct dispatch and for every other chip. */
         uint64_t grid_helper_geometry_addr;

         /* Native G17P indirect dispatch whose argument buffer is a sparse
          * residency buffer: the base of that buffer's residency bitmap (a
          * struct hk_sparse_buffer_map_header followed by one bit per page),
          * and zero otherwise.  When it is set, group_count_addr names the
          * PRIMARY mapping rather than the read-only shadow, and the grid
          * helper reads the bitmap to decide whether the arguments are
          * resident, publishing a zero grid when they are not.  See
          * hk_CmdDispatchIndirect() for why the shadow cannot be read
          * directly here. */
         uint64_t grid_helper_sparse_map_addr;

         uint32_t grid_helper_local_size[3];
         uint32_t _pad_grid_helper;

         /* VK_KHR_ray_tracing_pipeline: device address of the
          * VkTraceRaysIndirectCommand2KHR record the megakernel reads its
          * shader binding tables and launch size from.  Zero for every
          * ordinary compute dispatch; the ray-tracing megakernel is the only
          * shader that loads it. */
         uint64_t trace_rays_addr;

         /* Device address of the per-thread global RT stack BO when a G18G
          * ray-tracing pipeline's call stack exceeds the compute TPS budget. */
         uint64_t rt_stack_addr;
      } cs;
   };

   /* Client push constants */
   uint8_t push[HK_MAX_PUSH_SIZE];

   /* Dynamic buffer bindings */
   struct hk_buffer_address dynamic_buffers[HK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[HK_MAX_SETS];

   /* Process-local on G17P; loaded through the root instead of cached code. */
   uint64_t printf_buffer_address;
   uint32_t mesh_draw_id;
   uint64_t mesh_grid_addr;
   uint64_t mesh_prims_query;
   uint64_t sampler_heap_address;
   uint64_t physical_sparse_map;
   uint64_t physical_sparse_base;
   uint64_t physical_sparse_size;

   /* Upper four sample positions on M5. It follows every agx3b root field,
    * so the draw arm, and with it every field after the union, keeps the
    * agx3b layout. */
   uint32_t ppp_multisamplectl_hi;

   /* M5 task draws whose grid, count or predicate live in GPU memory:
    * address of the word libagx_m5_task_dispatch writes (nonzero = execute);
    * zero for every other draw. Appended after every agx3b field. */
   uint64_t mesh_task_flag;

   /* VK_EXT_depth_clip_control: 1/2 maps clip z from [-w, w] to [0, w] in the
    * last pre-rasterization stage, 0 leaves it (agx_nir_lower_clip_m1_1). */
   float clip_z_coeff;

   /* Reserved slot (formerly G17P mesh_launch, now read from dev->rodata);
    * kept in place so AGX2 root offsets for following fields stay unchanged. */
   uint32_t _mesh_launch_reserved;

   /* G17P and M5 mesh lines: 1/64 pixel along +y in NDC for viewport 0,
    * signed by its y direction (agx_nir_lower_gen1_mesh, m5_mesh_line_bias). */
   float line_y_bias;

   /* G17P mesh-only draw: nonzero when the draw's grid is known at recording
    * and fits one launch as it is (hk_mesh_launch_whole()), so the mesh
    * workgroup IDs are the API's without reading the grid. */
   uint32_t mesh_whole;

   /* [min, max] for a depth value the fragment shader writes
    * (hk_nir_clamp_frag_depth). The viewport z bounds clamp only the
    * interpolated depth, so with depth clamp on this is the API clamp range
    * (hk_depth_clamp_bounds, the union over all viewports when there are
    * several), and [0, 1] with it off. */
   float fs_depth_clamp[2];

   /* G17P and M5 mesh draws whose shader spills its outputs
    * (hk_mesh_info::spill_B): the command buffer's slot pool. */
   struct agx_mesh_spill_root mesh_spill;

   /* Device-private 256 KiB (65536 32-bit slots) spinlock table for 64-bit
    * global atomics and 32 KiB overflow 64-bit shared atomics. */
   uint64_t shared_atomic64_locks;

   /* Full 64-bit byte ranges matching dynamic_buffers[] for
    * VK_EXT_shader_64bit_indexing (kept in the root tail to avoid moving
    * push/dynamic_buffers offsets). */
   uint64_t dynamic_buffer_sizes[HK_MAX_DYNAMIC_BUFFERS];

   /* Host-evaluated fragment uniforms (hk_linked_shader::g16_host),
    * published to uniform halves [0, 2 * n_out). Must stay the last field
    * (asserted below), so no earlier offset depends on it. */
   uint32_t g16_host_unif[HK_G16_HOST_MAX_OUT];
};

/* The graphics arm is the larger of the two, so everything after the union --
 * push constants, dynamic buffers, the printf address -- keeps its offset when
 * a compute field is added. Growing the compute arm past it would move all of
 * them at once, which no single change should do silently. */
static_assert(sizeof(((struct hk_root_descriptor_table *)0)->cs) <=
                 sizeof(((struct hk_root_descriptor_table *)0)->draw),
              "compute root fields must not grow the root descriptor table");

/* helper macro for computing root descriptor byte offsets */
#define hk_root_descriptor_offset(member)                                      \
   offsetof(struct hk_root_descriptor_table, member)

/* g16_host_unif follows every other field, so the push constants, dynamic
 * buffers, printf address and the rest of the shared tail keep the offsets
 * they have without it, on every chip; only the size of the table grows. */
static_assert(hk_root_descriptor_offset(g16_host_unif) ==
                 hk_root_descriptor_offset(dynamic_buffer_sizes) +
                    sizeof(((struct hk_root_descriptor_table *)0)->dynamic_buffer_sizes),
              "g16_host_unif must directly follow the last shared root field");
static_assert(sizeof(struct hk_root_descriptor_table) <
                 hk_root_descriptor_offset(g16_host_unif) +
                    sizeof(((struct hk_root_descriptor_table *)0)->g16_host_unif) +
                    8,
              "g16_host_unif must be the last root field");

/* Counts only these CPU upload paths, enabled by ASAHI_MESA_DEBUG=perf. */
struct hk_upload_stats {
   uint64_t draws, descriptor_binds, descriptor_noops;
   uint64_t root_uploads, root_bytes, root_reuses;
   uint64_t draw_param_uploads, draw_param_bytes, draw_param_reuses;
   uint64_t draw_id_uploads, draw_id_bytes, draw_id_reuses;
   uint64_t constant_uploads, constant_bytes, constant_reuses;
   uint64_t xfer_desc_walks;
};

#define hk_upload_stat(cmd, field, value)                                      \
   do {                                                                       \
      if (unlikely(hk_cmd_buffer_device(cmd)->dev.debug & AGX_DBG_PERF))         \
         (cmd)->state.upload_stats.field += (value);                            \
   } while (0)

/* Root bytes the fragment stage reads only through these classes of access,
 * recorded per shader in hk_shader_info::agx3_root_reads. */
enum hk_root_reads {
   /* The root's own address: the shader can then reach any root byte. */
   HK_ROOT_READS_ADDRESS = BITFIELD_BIT(0),
   /* Vertex attribute bases, clamps and strides, and the vertex shader's
    * constant data. */
   HK_ROOT_READS_VERTEX_INPUT = BITFIELD_BIT(1),
   HK_ROOT_READS_DYNAMIC_BUFFERS = BITFIELD_BIT(2),
   /* Push constants: vertex-only push updates leave fragment-visible root
    * bytes unchanged unless the fragment shader reads push constants. */
   HK_ROOT_READS_PUSH = BITFIELD_BIT(3),
   /* Compute-only positive proof (inverted polarity so older cached binaries
    * default to 0 = conservative): API workgroup has <= 256 invocations (a
    * multiple of 32), depends only on global invocation ID / zero base_group
    * (no shared/tile/scratch/ray/matrix/barrier/subgroup/local/workgroup
    * builtins, and never observes group_count_addr), so direct zero-base
    * dispatches may launch in coalesced hardware workgroups up to 256/512
    * threads that evenly divide the thread grid. */
   HK_ROOT_PROVEN_WG_COALESCE_SAFE = BITFIELD_BIT(4),
   /* Compute-only positive proof (inverted polarity so older cached binaries
    * default to 0 = conservative): no root load can reach cs.group_count_addr
    * (and HK_ROOT_READS_ADDRESS is clear), so direct zero-base dispatches need
    * not upload or dirty cs.group_count_addr when the grid changes. */
   HK_ROOT_PROVEN_CS_NO_GROUP_COUNT = BITFIELD_BIT(5),
};

/* Every root byte a draw may republish without the fragment stage observing
 * it unless the fragment shader reads that class (hk_agx3_fragment_root()), as
 * X(from, to, class) spans in ascending order. The vertex-input spans hold
 * just their fields: the clamp and stride tables are adjacent and followed by
 * vertex_outputs, and attrib_base ends the graphics arm. */
#define HK_ROOT_FRAGMENT_HIDDEN_SPANS(X)                                       \
   X(root_desc_addr, sets, HK_ROOT_READS_ADDRESS)                              \
   X(draw.attrib_clamps, draw.vertex_outputs, HK_ROOT_READS_VERTEX_INPUT)      \
   X(draw.vs_constant_data_addr, draw.fs_constant_data_addr,                   \
     HK_ROOT_READS_VERTEX_INPUT)                                               \
   X(draw.attrib_base, push, HK_ROOT_READS_VERTEX_INPUT)                       \
   X(push, dynamic_buffers, HK_ROOT_READS_PUSH)                                \
   X(dynamic_buffers, set_dynamic_buffer_start, HK_ROOT_READS_DYNAMIC_BUFFERS) \
   X(dynamic_buffer_sizes, g16_host_unif, HK_ROOT_READS_DYNAMIC_BUFFERS)

/* The HK_ROOT_READS_* classes a read of root bytes [start_B, end_B) falls
 * in. */
static inline uint8_t
hk_root_reads_of(uint64_t start_B, uint64_t end_B)
{
   uint8_t reads = 0;
#define HK_ROOT_CLASSIFY(from, to, class)                                      \
   if (start_B < hk_root_descriptor_offset(to) &&                              \
       end_B > hk_root_descriptor_offset(from))                                \
      reads |= (class);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_CLASSIFY)
#undef HK_ROOT_CLASSIFY
   return reads;
}

/* Compare root bytes [start, end) without reading past either published size;
 * bytes beyond a trimmed HAL200 root's size are treated as zero. */
static inline bool
hk_root_span_matches(const uint8_t *a, size_t a_size, const uint8_t *b,
                     size_t b_size, size_t start, size_t end)
{
   const size_t a_end = start < a_size ? MIN2(end, a_size) : start;
   const size_t b_end = start < b_size ? MIN2(end, b_size) : start;
   const size_t common = MIN2(a_end, b_end);
   if (common > start && memcmp(a + start, b + start, common - start))
      return false;
   for (size_t i = common; i < a_end; ++i) {
      if (a[i] != 0)
         return false;
   }
   for (size_t i = common; i < b_end; ++i) {
      if (b[i] != 0)
         return false;
   }
   return true;
}

/* Whether two roots agree on every byte outside the hidden spans. */
static inline bool
hk_root_matches_for_fragment(const struct hk_root_descriptor_table *a,
                             size_t a_size,
                             const struct hk_root_descriptor_table *b,
                             size_t b_size)
{
   const uint8_t *ab = (const uint8_t *)a;
   const uint8_t *bb = (const uint8_t *)b;
   const size_t a_lim = MIN2(a_size, sizeof(*a));
   const size_t b_lim = MIN2(b_size, sizeof(*b));
   size_t at = 0;
#define HK_ROOT_COMPARE_BEFORE(from, to, class)                                \
   if (!hk_root_span_matches(ab, a_lim, bb, b_lim, at,                         \
                             hk_root_descriptor_offset(from)))                 \
      return false;                                                            \
   at = hk_root_descriptor_offset(to);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_COMPARE_BEFORE)
#undef HK_ROOT_COMPARE_BEFORE
   return hk_root_span_matches(ab, a_lim, bb, b_lim, at, sizeof(*a));
}

/* Per-line stipple setup writes one uint2 (8-byte) record per primitive.
 * Pool allocations and GPU heap reservations are bounded by 32-bit byte
 * counts, so draws with 2^29 or more lines cannot be represented. */
#define HK_LINE_STIPPLE_RECORD_SIZE_B 8u

static inline bool
hk_line_stipple_table_size_B(uint32_t prims_per_inst, uint32_t inst_count,
                             uint32_t *size_B_out)
{
   const uint64_t total_prims = (uint64_t)prims_per_inst * inst_count;
   if (total_prims > UINT32_MAX / HK_LINE_STIPPLE_RECORD_SIZE_B)
      return false;

   *size_B_out = (uint32_t)(total_prims * HK_LINE_STIPPLE_RECORD_SIZE_B);
   return true;
}

/* Direct geometry-shader and tessellation draws allocate the software VS
 * output buffer on the CPU via hk_pool_alloc() (32-bit byte size). Reject
 * draws whose total VS output bytes exceed UINT32_MAX instead of wrapping. */
static inline bool
hk_direct_vs_output_size_B(uint32_t vertex_count, uint32_t instance_count,
                           uint64_t outputs_mask, uint32_t *size_B_out)
{
   const uint32_t nr_outputs = util_bitcount64(outputs_mask);
   if (!nr_outputs || !vertex_count || !instance_count) {
      *size_B_out = 0;
      return true;
   }

   const uint64_t total_verts = (uint64_t)vertex_count * instance_count;
   const uint64_t stride_B = (uint64_t)nr_outputs * 16u;
   if (total_verts > UINT32_MAX / stride_B)
      return false;

   *size_B_out = (uint32_t)(total_verts * stride_B);
   return true;
}

/* Direct geometry-shader draws size the per-primitive count buffer and dynamic
 * output index buffer on the CPU and store 32-bit counts in poly_geometry_params
 * and hk_pool_alloc(). Validate all products in 64 bits so overflowing draws
 * are rejected cleanly instead of wrapping to a tiny or zero allocation. */
static inline bool
hk_direct_gs_draw_sizes(enum poly_gs_shape shape, uint32_t max_indices,
                        uint32_t prim_per_instance, uint32_t instance_count,
                        bool prefix_sum, uint32_t count_buffer_stride,
                        uint32_t *count_size_B_out,
                        uint32_t *index_size_B_out)
{
   const uint64_t input_primitives =
      (uint64_t)prim_per_instance * instance_count;
   if (input_primitives > UINT32_MAX)
      return false;

   uint32_t count_size_B = 0;
   if (prefix_sum && count_buffer_stride) {
      const uint64_t count_bytes = input_primitives * count_buffer_stride;
      if (count_bytes > UINT32_MAX)
         return false;
      count_size_B = (uint32_t)count_bytes;
   }

   uint32_t index_size_B = 0;
   if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      const uint64_t index_count = (uint64_t)max_indices * input_primitives;
      if (index_count > UINT32_MAX / 4u)
         return false;
      index_size_B = (uint32_t)(index_count * 4u);
   } else if (shape == POLY_GS_SHAPE_STATIC_PER_INSTANCE && instance_count) {
      if ((uint64_t)max_indices * prim_per_instance > UINT32_MAX)
         return false;
   }

   *count_size_B_out = count_size_B;
   *index_size_B_out = index_size_B;
   return true;
}

#define HK_TESS_OUT_DRAW_STRIDE_B (5u * sizeof(uint32_t))

struct hk_direct_tess_blob_layout {
   uint32_t in_patches;
   uint32_t unrolled_patches;
   uint32_t tcs_out_offs;
   uint32_t patch_coord_offs;
   uint32_t count_offs;
   uint32_t draw_offs;
   uint32_t total_B;
};

/* Direct tessellated draws without primitive restart reserve the TCS output,
 * patch coordinate table, count table and output draw record in one 32-bit
 * hk_pool_alloc() block. Validate the patch count and total byte size in 64
 * bits so overflowing draws are rejected cleanly instead of wrapping. */
static inline bool
hk_direct_tess_blob_layout(uint32_t vertex_count, uint32_t instance_count,
                           uint32_t input_patch_size,
                           uint32_t output_patch_size, uint32_t tcs_stride_el,
                           struct hk_direct_tess_blob_layout *out)
{
   if (!input_patch_size)
      return false;

   const uint32_t in_patches = vertex_count / input_patch_size;
   if (instance_count &&
       (uint64_t)in_patches * output_patch_size > UINT32_MAX)
      return false;

   const uint64_t unrolled_patches = (uint64_t)in_patches * instance_count;
   const uint64_t per_patch_B =
      (uint64_t)tcs_stride_el * sizeof(uint32_t) + 2u * sizeof(uint32_t);
   if (unrolled_patches >
       (UINT32_MAX - HK_TESS_OUT_DRAW_STRIDE_B) / per_patch_B)
      return false;

   const uint32_t nr_patches = (uint32_t)unrolled_patches;
   const uint32_t tcs_bytes =
      (uint32_t)(unrolled_patches * tcs_stride_el * sizeof(uint32_t));
   const uint32_t patch_u32_bytes =
      (uint32_t)(unrolled_patches * sizeof(uint32_t));
   const uint32_t patch_coord_offs = tcs_bytes;
   const uint32_t count_offs = patch_coord_offs + patch_u32_bytes;
   const uint32_t draw_offs = count_offs + patch_u32_bytes;
   const uint32_t total_B = draw_offs + HK_TESS_OUT_DRAW_STRIDE_B;

   *out = (struct hk_direct_tess_blob_layout){
      .in_patches = in_patches,
      .unrolled_patches = nr_patches,
      .tcs_out_offs = 0,
      .patch_coord_offs = patch_coord_offs,
      .count_offs = count_offs,
      .draw_offs = draw_offs,
      .total_B = total_B,
   };
   return true;
}

/* Direct adjacency draws without a geometry shader compute the remapped vertex
 * count on the CPU and, on AGX3, materialize a u32 index buffer via
 * hk_pool_alloc(). Validate both the remapped count and the index-buffer byte
 * size in 64 bits so overflowing draws are rejected instead of wrapping. */
static inline bool
hk_direct_adj_remap(uint32_t vertex_count, enum mesa_prim prim,
                    bool materialize_ib, uint32_t *count_out,
                    uint32_t *ib_size_B_out)
{
   uint64_t count;
   if (prim == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) {
      const uint64_t c4 = vertex_count >= 4u ? vertex_count - 4u : 0u;
      count = 3u * (c4 / 2u);
   } else if (prim == MESA_PRIM_LINE_STRIP_ADJACENCY) {
      count = 2u * (uint64_t)(vertex_count >= 3u ? vertex_count - 3u : 0u);
   } else {
      count = vertex_count / 2u;
   }

   if (count > UINT32_MAX)
      return false;

   uint32_t ib_size_B = 0;
   if (materialize_ib && count > 0) {
      if (count > UINT32_MAX / sizeof(uint32_t))
         return false;
      ib_size_B = (uint32_t)(count * sizeof(uint32_t));
   }

   *count_out = (uint32_t)count;
   *ib_size_B_out = ib_size_B;
   return true;
}

/* Whether two roots agree on their push-constant bytes. */
static inline bool
hk_root_matches_push(const struct hk_root_descriptor_table *a, size_t a_size,
                     const struct hk_root_descriptor_table *b, size_t b_size)
{
   return hk_root_span_matches((const uint8_t *)a, MIN2(a_size, sizeof(*a)),
                               (const uint8_t *)b, MIN2(b_size, sizeof(*b)),
                               hk_root_descriptor_offset(push),
                               hk_root_descriptor_offset(dynamic_buffers));
}

/* Whether two roots agree on every dynamic_buffers[] slot named in mask. */
static inline bool
hk_root_matches_dynbuf_mask(const struct hk_root_descriptor_table *a,
                            size_t a_size,
                            const struct hk_root_descriptor_table *b,
                            size_t b_size, uint64_t mask)
{
   const uint8_t *ab = (const uint8_t *)a;
   const uint8_t *bb = (const uint8_t *)b;
   const size_t a_lim = MIN2(a_size, sizeof(*a));
   const size_t b_lim = MIN2(b_size, sizeof(*b));
   const size_t base = hk_root_descriptor_offset(dynamic_buffers);
   const size_t stride = sizeof(a->dynamic_buffers[0]);
   u_foreach_bit64(slot, mask) {
      const size_t start = base + slot * stride;
      if (!hk_root_span_matches(ab, a_lim, bb, b_lim, start, start + stride))
         return false;
   }
   return true;
}

/* Build the same visible-byte sequence as hk_root_matches_for_fragment().
 * Keeping this derived from the shared span list includes future root fields
 * and padding without duplicating the root ABI. Push constants sit alongside
 * bytes so shaders without HK_ROOT_READS_PUSH skip them while push-reading
 * shaders still reuse roots across vertex-input and dynamic-buffer updates. */
#define HK_ROOT_FRAGMENT_SUBTRACT(from, to, class)                             \
   -(hk_root_descriptor_offset(to) - hk_root_descriptor_offset(from))
enum {
   HK_ROOT_FRAGMENT_VISIBLE_SIZE = sizeof(struct hk_root_descriptor_table)
      HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_FRAGMENT_SUBTRACT),
};
#undef HK_ROOT_FRAGMENT_SUBTRACT

struct hk_root_fragment_snapshot {
   uint8_t bytes[HK_ROOT_FRAGMENT_VISIBLE_SIZE];
   uint8_t push[HK_MAX_PUSH_SIZE];
};

static inline void
hk_root_fragment_snapshot_store(struct hk_root_fragment_snapshot *snapshot,
                                const struct hk_root_descriptor_table *root,
                                uint32_t root_size)
{
   const size_t limit = MIN2((size_t)root_size, sizeof(*root));
   size_t at = 0, out = 0;
#define HK_ROOT_FRAGMENT_COPY(from, to, class)                                 \
   do {                                                                        \
      const size_t end = hk_root_descriptor_offset(from);                      \
      const size_t size = end - at;                                            \
      const size_t copy = at < limit ? MIN2(end, limit) - at : 0;              \
      if (copy)                                                                \
         memcpy(snapshot->bytes + out, (const uint8_t *)root + at, copy);      \
      if (copy < size)                                                         \
         memset(snapshot->bytes + out + copy, 0, size - copy);                 \
      out += size;                                                             \
      at = hk_root_descriptor_offset(to);                                      \
   } while (0);
   HK_ROOT_FRAGMENT_HIDDEN_SPANS(HK_ROOT_FRAGMENT_COPY)
#undef HK_ROOT_FRAGMENT_COPY
   const size_t tail_size = sizeof(*root) - at;
   const size_t tail_copy = at < limit ? limit - at : 0;
   if (tail_copy)
      memcpy(snapshot->bytes + out, (const uint8_t *)root + at, tail_copy);
   if (tail_copy < tail_size)
      memset(snapshot->bytes + out + tail_copy, 0, tail_size - tail_copy);
   assert(out + tail_size == sizeof(snapshot->bytes));

   const size_t push_off = hk_root_descriptor_offset(push);
   const size_t push_copy =
      push_off < limit ? MIN2(sizeof(snapshot->push), limit - push_off) : 0;
   if (push_copy)
      memcpy(snapshot->push, (const uint8_t *)root + push_off, push_copy);
   if (push_copy < sizeof(snapshot->push))
      memset(snapshot->push + push_copy, 0, sizeof(snapshot->push) - push_copy);
}

static_assert(hk_root_descriptor_offset(draw.attrib_strides) ==
                    hk_root_descriptor_offset(draw.attrib_clamps) +
                       sizeof(((struct hk_root_descriptor_table *)0)
                                 ->draw.attrib_clamps) &&
                 hk_root_descriptor_offset(draw.vertex_outputs) ==
                    hk_root_descriptor_offset(draw.attrib_strides) +
                       sizeof(((struct hk_root_descriptor_table *)0)
                                 ->draw.attrib_strides),
              "only the clamp and stride tables precede vertex_outputs");
static_assert(hk_root_descriptor_offset(draw.fs_constant_data_addr) ==
                 hk_root_descriptor_offset(draw.vs_constant_data_addr) +
                    sizeof(uint64_t),
              "the fragment constant data follows the vertex constant data");
static_assert(hk_root_descriptor_offset(push) ==
                 hk_root_descriptor_offset(draw.attrib_base) +
                    sizeof(((struct hk_root_descriptor_table *)0)
                              ->draw.attrib_base),
              "attrib_base ends the graphics arm");
static_assert(hk_root_descriptor_offset(dynamic_buffers) ==
                 hk_root_descriptor_offset(push) +
                    sizeof(((struct hk_root_descriptor_table *)0)->push),
              "push constants are followed by dynamic buffers");
static_assert(hk_root_descriptor_offset(set_dynamic_buffer_start) ==
                 hk_root_descriptor_offset(dynamic_buffers) +
                    sizeof(((struct hk_root_descriptor_table *)0)
                              ->dynamic_buffers),
              "the dynamic buffer table is followed by its set starts");

/* Categories of root-table mutations since the last hk_cmd_buffer_upload_root().
 * When only PUSH, DYNBUF (within dynbuf_dirty_mask), and/or VB_{BASE,CLAMP}
 * changed and neither the fragment shader nor a general root load in the
 * vertex shader observes those bytes, the vertex launch can upload only the
 * narrow dirty slices (or patch dynamic-buffer VAs directly in Ioto) and keep
 * gfx->root and the HAL200 bind tail intact. */
enum hk_root_dirty_bits {
   HK_ROOT_DIRTY_PUSH = BITFIELD_BIT(0),
   HK_ROOT_DIRTY_DYNBUF = BITFIELD_BIT(1),
   HK_ROOT_DIRTY_VB_BASE = BITFIELD_BIT(2),
   HK_ROOT_DIRTY_VB_CLAMP = BITFIELD_BIT(3),
   HK_ROOT_DIRTY_OTHER = BITFIELD_BIT(4),
   HK_ROOT_DIRTY_BLEND_CONST = BITFIELD_BIT(5),
};

struct hk_descriptor_state {
   /* How root differs from the last uploaded root: read and written only
    * through hk_root_dirty() and the other hk_root_*() helpers below. */
   struct {
      uint8_t dirty_mask;
      bool bypass_launched;
      bool blend_const_launched;
      bool desc_rebind_launched;
      bool other_non_sets_dirty;
      uint64_t dynbuf_dirty_mask;
      uint64_t push_dirty_dwords;
   } root_change;
   uint64_t generation;
   /* Advances on every descriptor state change except hk_push_constants()
    * (set binds, dynamic offsets, push descriptors, descriptor buffers, meta
    * restores), so push-only launches and xfer_clean can track descriptor
    * resource mutations in O(1). */
   uint64_t non_push_generation;
   /* Advances on every descriptor state change except hk_push_constants() and
    * pure dynamic-offset updates (unchanged sets, layout offsets, buffer end,
    * and set contents), so root-bypass launches can prove in O(1) that no
    * non-dynbuf descriptor state visible to the fragment stage moved. */
   uint64_t non_dynbuf_generation;
   uint64_t identity_copy4_push_mask;
   struct hk_root_descriptor_table root;
   /* Immutable command-buffer storage; reset with descriptor state. Only the
    * uploaded head and tail are compared, excluding unused dynamic slots. */
   struct agx_ptr uploaded_root;
   uint32_t uploaded_root_size;
   uint64_t uploaded_root_generation;
   uint8_t uploaded_dynamic_buffer_end;
   bool uploaded_root_cpu_cached;

   /* One past the highest root.dynamic_buffers entry any bind wrote. Later
    * entries are unread by every bound layout and stay out of uploads. */
   uint8_t dynamic_buffer_end;

   uint32_t set_sizes[HK_MAX_SETS];
   struct hk_descriptor_set *sets[HK_MAX_SETS];
   uint32_t set_update_seq[HK_MAX_SETS];
   uint32_t sets_dirty;
   uint16_t fast_sets_dirty;

   /* Bitmasks of currently bound descriptor sets (sets[s] != NULL), those
    * whose layout allows update-after-bind, and those whose dynamic buffer
    * descriptors are current in root.dynamic_buffers[]. */
   uint16_t bound_sets_mask;
   uint16_t uab_sets_mask;
   uint16_t dynbuf_valid_mask;
   /* Bitmask of sets currently known at bind/push/embed time to contain a
    * sampler requiring software MIN/MAX emulation, and sets in buffer_active
    * bound via vkCmdBindDescriptorBufferEmbeddedSamplers2EXT(). */
   uint16_t minmax_sets_mask;
   uint16_t embedded_samplers_mask;

   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   uint32_t push_dirty;
   uint32_t push_active;

   /* Sets bound from a descriptor buffer (or embedded immutable samplers):
    * root.sets[] holds their address, and their contents may change until
    * the commands execute, so recording never reads them. */
   uint32_t buffer_active;

   /* Bitmask of 32-bit push-constant DWORDs written in this command buffer. */
   uint64_t push_written_dwords;
};

static inline uint16_t
hk_descriptor_state_minmax_mask_raw(const uint32_t *minmax_emulation,
                                    const uint32_t *minmax_desc_buffer_used,
                                    const struct hk_descriptor_state *desc)
{
   if (likely(__atomic_load_n(minmax_emulation, __ATOMIC_RELAXED) == 0))
      return 0;

   uint16_t mask = desc->minmax_sets_mask;
   const uint16_t non_embedded_buf =
      (uint16_t)desc->buffer_active & (uint16_t)~desc->embedded_samplers_mask;
   if (unlikely(non_embedded_buf &&
                __atomic_load_n(minmax_desc_buffer_used, __ATOMIC_RELAXED) != 0))
      mask |= non_embedded_buf;

   const uint16_t unchecked_uab = desc->uab_sets_mask & (uint16_t)~mask;
   if (unlikely(unchecked_uab)) {
      u_foreach_bit(s, unchecked_uab) {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (set && unlikely(__atomic_load_n(&set->has_minmax_sampler,
                                             __ATOMIC_ACQUIRE)))
            mask |= (uint16_t)BITFIELD_BIT(s);
      }
   }

   return mask;
}

#define hk_descriptor_state_minmax_mask(pdev, desc)                            \
   hk_descriptor_state_minmax_mask_raw(&(pdev)->minmax_emulation,              \
                                       &(pdev)->minmax_desc_buffer_used,       \
                                       (desc))

static inline bool
hk_descriptor_state_may_need_late_minmax(const struct hk_descriptor_state *desc,
                                         uint16_t minmax_set_mask)
{
   if (!minmax_set_mask)
      return false;
   const uint16_t late_sets =
      desc->uab_sets_mask |
      ((uint16_t)desc->buffer_active & (uint16_t)~desc->embedded_samplers_mask);
   return (late_sets & minmax_set_mask) != 0;
}

/* Snapshot a descriptor-table byte slice for G18G compute texture/sampler
 * table materialization (agx3_g18_tables). Supports ordinary bound sets
 * (excluding update-after-bind) and inline push descriptor sets; refuses
 * descriptor-buffer sets whose memory may change after recording. */
bool hk_g18g_descriptor_set_slice(enum agx_chip chip,
                                  const struct hk_descriptor_state *descriptors,
                                  unsigned set_idx, uint32_t offset_B,
                                  uint32_t size_B, const uint8_t **out_ptr,
                                  bool *out_native_sampler_indices);

/* Reset a descriptor state whose unwritten regions are still zero:
 * - root.dynamic_buffers[dynamic_buffer_end..] (dynamic_buffer_end is monotonic)
 * - root.push[] when push_written_dwords == 0
 * - the root.draw union tail past root.cs for compute / ray-tracing bind points. */
static inline void
hk_descriptor_state_reset(struct hk_descriptor_state *desc, bool compute_only)
{
   static_assert(sizeof(desc->root.push) == 64 * sizeof(uint32_t),
                 "push_written_dwords must cover every dword of root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.cs) +
                    sizeof(desc->root.cs) <=
                 offsetof(struct hk_descriptor_state, root.push),
                 "root.cs must precede root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.push) +
                    sizeof(desc->root.push) ==
                 offsetof(struct hk_descriptor_state, root.dynamic_buffers),
                 "root.dynamic_buffers must immediately follow root.push");
   static_assert(offsetof(struct hk_descriptor_state, root.dynamic_buffers) +
                    sizeof(desc->root.dynamic_buffers) ==
                 offsetof(struct hk_descriptor_state,
                          root.set_dynamic_buffer_start),
                 "root.set_dynamic_buffer_start must follow root.dynamic_buffers");

   const bool has_push = desc->push_written_dwords != 0;
   const size_t dyn_bytes =
      (size_t)desc->dynamic_buffer_end * sizeof(desc->root.dynamic_buffers[0]);
   const size_t tail_off =
      offsetof(struct hk_descriptor_state, root.set_dynamic_buffer_start);

   if (compute_only) {
      const size_t cs_end =
         offsetof(struct hk_descriptor_state, root.cs) + sizeof(desc->root.cs);
      memset(desc, 0, cs_end);
      if (has_push)
         memset(desc->root.push, 0, sizeof(desc->root.push));
      if (dyn_bytes)
         memset(desc->root.dynamic_buffers, 0, dyn_bytes);
   } else {
      const size_t head_end =
         has_push
            ? offsetof(struct hk_descriptor_state, root.dynamic_buffers) +
                 dyn_bytes
            : offsetof(struct hk_descriptor_state, root.push);
      memset(desc, 0, head_end);
      if (!has_push && dyn_bytes)
         memset(desc->root.dynamic_buffers, 0, dyn_bytes);
   }
   memset((char *)desc + tail_off, 0, sizeof(*desc) - tail_off);
}

/* Whether root differs from the last uploaded root. */
static inline bool
hk_root_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask != 0;
}

/* Whether root differs from the last uploaded root in push constants alone. */
static inline bool
hk_root_push_only_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH;
}

/* Whether root differs from the last uploaded root only in bypassable
 * categories (push constants, dynamic buffer offsets, and/or VB attrib
 * bases/clamps). */
static inline bool
hk_root_bypass_dirty(const struct hk_descriptor_state *desc)
{
   const uint8_t dm = desc->root_change.dirty_mask;
   return dm != 0 && !(dm & (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST));
}

/* Whether root differs from the last uploaded root in blend constants alone. */
static inline bool
hk_root_blend_const_only_dirty(const struct hk_descriptor_state *desc)
{
   return desc->root_change.dirty_mask == HK_ROOT_DIRTY_BLEND_CONST;
}

/* Whether the vertex launch last published reads every root byte a draw
 * needs: the root is as uploaded, or only bypassable categories changed since
 * and that launch reads them directly without a root upload
 * (hk_root_mark_bypass_launched()). bypass_launch_fits says whether the draw
 * could take such a launch (hk_agx3_try_push_only_vs_program()). The root
 * itself stays dirty either way, so every path that reads it from the uploaded
 * copy uploads it first. */
static inline bool
hk_root_launch_current(const struct hk_descriptor_state *desc,
                       bool bypass_launch_fits)
{
   return !desc->root_change.dirty_mask ||
          (bypass_launch_fits && desc->root_change.bypass_launched);
}

/* Root changed in anything outside the bypassable categories, or in unknown
 * bytes. */
static inline void
hk_root_mark_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_OTHER;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
   desc->root_change.other_non_sets_dirty = true;
}

/* Root changed only in descriptor set pointers/tables (root.sets[],
 * root.dynamic_buffers[], and/or root.set_dynamic_buffer_start[]), leaving
 * push constants, vertex attributes, and blend constants untouched. */
static inline void
hk_root_mark_sets_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_OTHER;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed only in draw.blend_constant[4]. */
static inline void
hk_root_mark_blend_const_dirty(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_BLEND_CONST;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Keep the changed push dwords alongside changes from earlier pushes. */
static inline void
hk_root_mark_push_dirty_mask(struct hk_descriptor_state *desc, uint64_t mask)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_PUSH;
   desc->root_change.push_dirty_dwords |= mask;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed in its push constants at [offset, offset + size). */
static inline void
hk_root_mark_push_dirty_range(struct hk_descriptor_state *desc, uint32_t offset,
                              uint32_t size)
{
   const uint32_t first_dw = MIN2(offset >> 2, 64);
   const uint32_t end_dw = MIN2(DIV_ROUND_UP(offset + size, 4), 64);
   hk_root_mark_push_dirty_mask(
      desc, size > 0 ? BITFIELD64_RANGE(first_dw, end_dw - first_dw) : UINT64_MAX);
}

/* Root changed in its push constants (unknown range). */
static inline void
hk_root_mark_push_dirty(struct hk_descriptor_state *desc)
{
   hk_root_mark_push_dirty_mask(desc, UINT64_MAX);
}

/* Root changed only in the dynamic_buffers[] slots named by slot_mask. */
static inline void
hk_root_mark_dynbuf_dirty(struct hk_descriptor_state *desc, uint64_t slot_mask)
{
   desc->root_change.dirty_mask |= HK_ROOT_DIRTY_DYNBUF;
   desc->root_change.dynbuf_dirty_mask |= slot_mask;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* Root changed only in draw.attrib_base[] and/or draw.attrib_clamps[]
 * (with draw.attrib_strides[] unchanged). */
static inline void
hk_root_mark_vb_dirty(struct hk_descriptor_state *desc, bool base_changed,
                      bool clamp_changed)
{
   if (base_changed)
      desc->root_change.dirty_mask |= HK_ROOT_DIRTY_VB_BASE;
   if (clamp_changed)
      desc->root_change.dirty_mask |= HK_ROOT_DIRTY_VB_CLAMP;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
}

/* The vertex program was launched bypassing a root upload, and the uploaded
 * root, which still holds older values for the dirty categories, was kept. */
static inline void
hk_root_mark_bypass_launched(struct hk_descriptor_state *desc)
{
   assert(hk_root_bypass_dirty(desc));
   desc->root_change.bypass_launched = true;
}

static inline void
hk_root_mark_push_launched(struct hk_descriptor_state *desc)
{
   assert(hk_root_push_only_dirty(desc));
   hk_root_mark_bypass_launched(desc);
}

/* Root was uploaded as it is. */
static inline void
hk_root_mark_clean(struct hk_descriptor_state *desc)
{
   desc->root_change.dirty_mask = 0;
   desc->root_change.bypass_launched = false;
   desc->root_change.blend_const_launched = false;
   desc->root_change.desc_rebind_launched = false;
   desc->root_change.other_non_sets_dirty = false;
   desc->root_change.dynbuf_dirty_mask = 0;
   desc->root_change.push_dirty_dwords = 0;
}

/* Whether a root byte span [start, end) overlaps any of the four regions that
 * may be dirty while hk_root_bypass_dirty() holds (push constants, dynamic
 * buffers, or vertex attribute bases/clamps). Any other root field (such as
 * draw.attrib_strides[]) marks HK_ROOT_DIRTY_OTHER when mutated, so a disjoint
 * span stays current in gfx->root across root-bypass launches. */
static inline bool
hk_root_span_overlaps_bypassable(uint64_t start, uint64_t end)
{
   if (end <= start)
      return false;
   const uint64_t push_lo = hk_root_descriptor_offset(push);
   const uint64_t push_hi = push_lo + HK_MAX_PUSH_SIZE;
   const uint64_t dyn_lo = hk_root_descriptor_offset(dynamic_buffers);
   const uint64_t dyn_hi =
      dyn_lo + sizeof(((struct hk_root_descriptor_table *)0)->dynamic_buffers);
   const uint64_t vb_base_lo = hk_root_descriptor_offset(draw.attrib_base);
   const uint64_t vb_base_hi =
      vb_base_lo +
      sizeof(((struct hk_root_descriptor_table *)0)->draw.attrib_base);
   const uint64_t vb_clamp_lo = hk_root_descriptor_offset(draw.attrib_clamps);
   const uint64_t vb_clamp_hi =
      vb_clamp_lo +
      sizeof(((struct hk_root_descriptor_table *)0)->draw.attrib_clamps);
   return (start < push_hi && end > push_lo) ||
          (start < dyn_hi && end > dyn_lo) ||
          (start < vb_base_hi && end > vb_base_lo) ||
          (start < vb_clamp_hi && end > vb_clamp_lo);
}

/* Whether a shader reading root_reads / dynbuf_reads / push_reads cannot
 * observe any of the root bytes currently dirty in desc. */
static inline bool
hk_root_reads_ignore_dirty(uint8_t root_reads, uint64_t dynbuf_reads,
                           uint64_t push_reads,
                           const struct hk_descriptor_state *desc)
{
   const uint8_t dm = desc->root_change.dirty_mask;
   if (!dm)
      return true;
   if (dm & (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST))
      return false;
   if (root_reads & HK_ROOT_READS_ADDRESS)
      return false;
   if ((dm & HK_ROOT_DIRTY_PUSH) && (root_reads & HK_ROOT_READS_PUSH) &&
       (!push_reads || (push_reads & desc->root_change.push_dirty_dwords)))
      return false;
   if ((dm & (HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP)) &&
       (root_reads & HK_ROOT_READS_VERTEX_INPUT))
      return false;
   if ((dm & HK_ROOT_DIRTY_DYNBUF) &&
       ((root_reads & HK_ROOT_READS_DYNAMIC_BUFFERS) ||
        (dynbuf_reads & desc->root_change.dynbuf_dirty_mask)))
      return false;
   return true;
}

struct hk_attachment {
   VkRenderingAttachmentFlagBitsKHR flags;

   VkFormat vk_format;
   struct hk_image_view *iview;

   /* The API load and store operations and the layout the pass was begun
    * with. */
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkImageLayout layout;

   VkResolveModeFlagBits resolve_mode;
   struct hk_image_view *resolve_iview;

   bool clear;
   bool feedback_loop;
   bool g17p_uncompressed_eot;
   bool g17p_uncompressed_resolve_eot;
   uint32_t clear_colour[4];
};

struct hk_bg_eot {
   uint64_t usc;
   uint32_t primary_storage_B;
   uint32_t staging_storage_B;
   uint16_t nr_gprs;
   union {
      struct agx_counts_packed counts;
      uint64_t rsrc_spec;
   };
   /* Frame anatomy profiler (hk_frame_anatomy.h): per-RT op summary of the
    * program. Written only while HK_FRAME_ANATOMY is set; otherwise zero and
    * never read. Not part of any hardware or kernel structure. */
   uint8_t anatomy_ops[HK_MAX_RTS];
};

/* BG/EOT programs are self-addressed and may reference command-buffer pool
 * uploads, so reuse them only inside the command buffer which owns both. One
 * exact render-pass key owns its main/partial BG/EOT variants; hash collisions
 * remain harmless misses. */
#define HK_G17P_BG_EOT_CACHE_ENTRIES 16
#define HK_G17P_BG_EOT_CACHE_KEY_MAX 768
struct hk_g17p_bg_eot_dev_entry;

struct hk_g17p_bg_eot_cache_entry {
   uint8_t key[HK_G17P_BG_EOT_CACHE_KEY_MAX];
   struct hk_bg_eot program[4];
   /* frg-codegen v4: the device-lifetime entry this pass fills or reuses,
    * or NULL. */
   struct hk_g17p_bg_eot_dev_entry *dev_entry;
   uint64_t hash;
   uint16_t key_size;
   uint8_t valid_variants;
   uint8_t direct_color_resolve_variants;
   bool valid;
};

struct hk_g17p_bg_eot_cache_entry *
hk_g17p_bg_eot_cache_get(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                         bool incomplete_render_area);

struct hk_render_depth_state {
   uint32_t dimensions;
   uint64_t buffer, meta;
   uint32_t stride, meta_stride;
};

struct hk_render_stencil_state {
   uint64_t buffer, meta;
   uint32_t stride, meta_stride;
};

struct hk_render_registers {
   uint32_t width, height, layers;
   uint32_t zls_width, zls_height;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   struct agx_zls_control_packed zls_control, zls_control_partial;
   uint32_t depth_dimensions;
   bool process_empty_tiles;
   /* The render area is every attachment's full extent: the tile stores
    * write no pixel outside it. */
   bool whole_attachments;
   enum u_tristate dbias_is_int;

   struct hk_render_depth_state depth;
   struct hk_render_stencil_state stencil;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } bg;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } eot;

   /* Frame anatomy profiler only: bit i set when colour attachment i's image
    * layout is compressed. Zero unless HK_FRAME_ANATOMY is set. */
   uint8_t color_compressed_mask;
};

struct hk_rendering_state {
   VkRenderingFlagBits flags;

   /* Reopened in-CB from a suspended instance (hk_agx3_resume_suspended_pass).
    * Begin-time direct-resolve setup was skipped while suspended, so late EOT
    * rebuilds must not switch into g17p_direct_color_resolve. */
   bool resumed_in_cb;

   /* May have written storage memory/XFB anywhere in this API pass, including
    * before a physical render split. Used only for conservative barriers. */
   bool barrier_shader_writes;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   /* Attachmentless rendering pass with no multiview. */
   bool no_attachments;

   /* The main G17P EOT writes the single-sample resolve target directly. */
   bool g17p_direct_color_resolve;
   uint8_t agx2_resolve_mask;

   /* Exact admission result for the current physical tilebuffer layout.
    * The layout is immutable after BeginRendering except for the one
    * attachmentless late-sample transition, which refreshes this value. */
   bool g17p_rt0_layout_supported;

   uint32_t color_att_count;
   /* Active attachment subset for the current API render pass instance.
    * Normally equals all bound resident attachments; during an intra-CB
    * subset continuation (hk_m5_pass_merge_begin()), inactive resident
    * attachments remain in tile memory for EOT/ZLS while draws, clears, and
    * depth/stencil tests treat them as unbound. */
   uint8_t active_color_mask;
   bool active_depth;
   bool active_stencil;
   struct hk_attachment depth_att;
   struct hk_attachment stencil_att;

   struct agx_tilebuffer_layout tilebuffer;
   struct hk_render_registers cr;

   /* AGX3 precise depth/stencil store: the ZLS words for the stream that ends
    * the pass, when it is also the first stream (only) or a later one (last).
    * Both depth and stencil honour storeOp/resolveMode there. zls_first_cs is
    * the stream BeginRendering created. */
   bool zls_precise;
   struct agx_zls_control_packed zls_control_only, zls_control_last;
   const void *zls_first_cs;
   /* A resumed pass has no zls_first_cs: the first stream its draws opened in
    * this command buffer. Depth/stencil elision rewrites the streams from
    * zls_first_cs, or from here. */
   const void *zls_resume_cs;

   /* Track depth and stencil independently: an untouched aspect can be
    * removed from every stream even when the other aspect is cleared or
    * used. NONE/NONE aspects must retain their memory contents; eliding
    * untouched LOAD/STORE and CLEAR/DONT_CARE aspects also avoids redundant
    * traffic and drops unused stencil buffers so depth-only ZLS can engage.
    * Store-only elision (touched but unwritten) stays restricted to non-CLEAR
    * aspects in g17p_zls_elide_store_mask so split passes preserve clears.
    */
   VkImageAspectFlags g17p_zls_elide_mask;
   VkImageAspectFlags g17p_zls_elide_store_mask;
   VkImageAspectFlags g17p_zls_touched;

   /* Of the touched aspects, those a draw or clear may have changed. A pass
    * that only tests an elidable aspect leaves its memory contents as they
    * were, so it keeps the load and drops the store
    * (hk_g17p_zls_elide_store()).
    */
   VkImageAspectFlags g17p_zls_written;

   /* M5: an attachment of the pass can alias a buffer or external/linear
    * resource, so its stores count as memory writes for dependency tracking
    * (HK_SYNC_GFX_MEM). */
   bool m5_attachments_reach_memory;
   /* Bloom filter of plane GPU VAs of all pass/resolve attachments. */
   uint64_t att_bloom;
   /* The subresources this pass instance can write (complete while
    * sync_atts_exact holds) and those it binds in attachment-only layouts
    * (struct hk_sync_att_list, hk_render_sync_atts()). */
   bool sync_atts_exact;
   struct hk_sync_att_list sync_written_atts;
   struct hk_sync_att_list sync_excl_atts;
   /* M5: an optimal VK_IMAGE_CREATE_ALIAS_BIT attachment was exempted from
    * m5_attachments_reach_memory because its memory had no buffer binding at
    * record time; checked against hk_device::buffer_alias_mem_gen at submit. */
   bool m5_attachments_alias_image;

   /* AGX3 dead depth/stencil store: aspects stored in this single-stream pass
    * that may become dead if overwritten before read (hk_take_pending_z_store),
    * plus empty-tile attribution split across color/resolve vs Z vs S clears. */
   VkImageAspectFlags pending_zs_store_mask;
   bool empty_tiles_other;
   bool empty_tiles_z;
   bool empty_tiles_s;

   /* G17P: colour attachments a draw or clear of the pass may write, and
    * whether a fragment shader reads the tilebuffer. See
    * hk_g17p_elide_untouched_color(). */
   uint8_t color_written;
   bool color_read;

   /* G17P: the pass's first draw was seen, and the colour/depth attachments it
    * overwrote at every sample before anything could read them. See
    * hk_g17p_note_first_draw(). */
   /* Non-empty first stream, even if a barrier closed it before EndRendering. */
   struct hk_cs *cover_stream;
   bool first_draw_seen;
   uint8_t color_covered;
   bool depth_covered;

   /* An in-pass BY_REGION barrier with INPUT_ATTACHMENT_READ_BIT was kept in
    * this physical stream assuming tile-memory reads. Any subsequent draw that
    * falls back to texture-backed input attachment reads must split first. */
   bool kept_local_read_barrier;

   /* Partial-MRT HSR background liveness for the first stream of the pass:
    * bg_live_mask marks bound colour attachments whose initial BG contents
    * must be preserved (LOAD_OP_LOAD or LOAD_OP_CLEAR), and bg_clear_fill_rt
    * encodes 2-bit agx_epilog_clear_fill codes for LOAD_OP_CLEAR attachments
    * whose clear value can be materialized directly in the fragment epilog. */
   uint8_t bg_live_mask;
   uint16_t bg_clear_fill_rt;

   /* Keep color_att last so hk_CmdBeginRendering() can zero only the prefix
    * before color_att and initialize color_att[0..color_att_count-1] via
    * hk_attachment_init(). Readers must never access color_att[i] for
    * i >= color_att_count. */
   struct hk_attachment color_att[HK_MAX_RTS];
};

static inline bool
hk_render_has_active_depth(const struct hk_rendering_state *render)
{
   return render->active_depth &&
          render->depth_att.vk_format != VK_FORMAT_UNDEFINED;
}

static inline bool
hk_render_has_active_stencil(const struct hk_rendering_state *render)
{
   return render->active_stencil &&
          render->stencil_att.vk_format != VK_FORMAT_UNDEFINED;
}

struct hk_render_pass_template_sig {
   struct agx_tilebuffer_layout tilebuffer;
   VkFormat color_formats[HK_MAX_RTS];
   VkFormat depth_format;
   VkFormat stencil_format;
   VkImageLayout depth_layout;
   VkImageLayout stencil_layout;
   uint32_t color_att_count;
   uint32_t view_mask;
   uint8_t active_color_mask;
   bool active_depth;
   bool active_stencil;
   bool no_attachments;
   bool valid;
};

static inline void
hk_render_pass_template_build(const struct hk_rendering_state *render,
                              struct hk_render_pass_template_sig *sig)
{
   memset(sig, 0, sizeof(*sig));
   sig->tilebuffer = render->tilebuffer;
   sig->color_att_count = render->color_att_count;
   sig->active_color_mask = render->active_color_mask;
   sig->view_mask = render->view_mask;
   sig->active_depth = render->active_depth;
   sig->active_stencil = render->active_stencil;
   sig->no_attachments = render->no_attachments;
   if (render->active_depth) {
      sig->depth_format = render->depth_att.vk_format;
      sig->depth_layout = render->depth_att.layout;
   }
   if (render->active_stencil) {
      sig->stencil_format = render->stencil_att.vk_format;
      sig->stencil_layout = render->stencil_att.layout;
   }
   u_foreach_bit(i, render->active_color_mask)
      sig->color_formats[i] = render->color_att[i].vk_format;
   sig->valid = true;
}

static inline bool
hk_render_pass_template_matches(const struct hk_render_pass_template_sig *a,
                                const struct hk_render_pass_template_sig *b)
{
   return a->valid && b->valid &&
          a->color_att_count == b->color_att_count &&
          a->active_color_mask == b->active_color_mask &&
          a->view_mask == b->view_mask &&
          a->active_depth == b->active_depth &&
          a->active_stencil == b->active_stencil &&
          a->no_attachments == b->no_attachments &&
          a->depth_format == b->depth_format &&
          a->stencil_format == b->stencil_format &&
          a->depth_layout == b->depth_layout &&
          a->stencil_layout == b->stencil_layout &&
          memcmp(a->color_formats, b->color_formats,
                 sizeof(a->color_formats)) == 0 &&
          memcmp(&a->tilebuffer, &b->tilebuffer, sizeof(a->tilebuffer)) == 0;
}

struct hk_index_buffer_state {
   struct hk_addr_range buffer;
   enum agx_index_size size;
   /* True when the bound range is an odd-U16 ((range & 3) == 2, (addr & 3) == 0)
    * suffix of a dedicated non-host-visible buffer whose two trailing padding
    * bytes at [addr + range, addr + range + 2) are mapped and permanently zero. */
   bool odd_u16_tail_zero;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum hk_dirty {
   HK_DIRTY_VB = BITFIELD_BIT(0),
   HK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
   HK_DIRTY_PROVOKING = BITFIELD_BIT(2),
   HK_DIRTY_VARYINGS = BITFIELD_BIT(3),
   HK_DIRTY_MESH_LAUNCH = BITFIELD_BIT(4),
};

/* Where a G17P graphics uniform range's source address comes from. */
enum hk_g17p_range_source {
   /* Fixed for the shader and device (heap pointers, promoted constants). */
   HK_G17P_RANGE_SOURCE_CONSTANT = 0,
   /* The graphics root plus a fixed offset. */
   HK_G17P_RANGE_SOURCE_ROOT = 1,
   HK_G17P_RANGE_SOURCE_DRAW_PARAMS = 2,
   HK_G17P_RANGE_SOURCE_DRAW_ID = 3,
   /* A bound descriptor set's address plus a fixed offset, or the zero page
    * when the set is not bound (uniform DMA spans). */
   HK_G17P_RANGE_SOURCE_SET = 4,
   /* A whole uniform DMA buffer span: the buffer whose descriptor the root
    * (dynamic buffers) or a static descriptor set holds at a fixed byte, plus
    * a fixed offset, while that buffer covers the span. */
   HK_G17P_RANGE_SOURCE_BUFFER = 5,
   /* Hoisted AGX3 vertex preamble output buffer (computed once in PREGFX). */
   HK_G17P_RANGE_SOURCE_PREAMBLE_OUT = 6,
   /* Push-constant slice inside the graphics root (uniform DMA span inside
    * root.push[]). Replays from root + offset in full-root mode, or from a
    * narrow uploaded push slice when root-bypass is active. */
   HK_G17P_RANGE_SOURCE_PUSH = 7,
   /* Vertex attribute bases (root.draw.attrib_base[]) and clamps
    * (root.draw.attrib_clamps[]). Replay from root + offset when clean, or
    * from narrow uploaded slices when only VB state moved. */
   HK_G17P_RANGE_SOURCE_ATTRIB_BASE = 8,
   HK_G17P_RANGE_SOURCE_ATTRIB_CLAMP = 9,
   /* Fragment blend constants (root.draw.blend_constant[4]). Replays from
    * root + offset in full-root mode, or from a narrow 16-byte upload when
    * only blend constants changed. */
   HK_G17P_RANGE_SOURCE_BLEND_CONST = 10,
   /* A split DMA's prefix guards the following constant zero-page tail.
    * A wholly out-of-bounds span has no prefix to perform that check. */
   HK_G17P_RANGE_SOURCE_BUFFER_PREFIX,
   HK_G17P_RANGE_SOURCE_BUFFER_ZERO,
   HK_G17P_RANGE_SOURCE_COMBINED_SAMPLER,
   HK_G17P_RANGE_SOURCE_SPILLED_RTS,
   /* No replay recipe for this upload. */
   HK_G17P_RANGE_SOURCE_UPLOADED,
};

struct hk_g17p_gfx_loader;
struct hk_g17p_inline_push_loader;

/* How a stage's uniform ranges derive from the draw state, recorded from a
 * collection by hk_g17p_graphics_uniform_ranges(), and the loader they were
 * published with. A draw with the same shader, linked executable, imageblock,
 * range-selecting state (hk_g17p_launch_flags()) and, for a fragment shader,
 * admission inputs derives its ranges from it. Every BO the loader names was
 * retained when it was recorded. */
#define HK_G17P_LAUNCH_SLOTS 64
#define HK_G17P_LAUNCH_ROOT_SET 0xff

static inline unsigned
hk_g17p_launch_slot_index(const struct hk_linked_shader *linked,
                          const struct hk_shader *hw_vs)
{
   static_assert((HK_G17P_LAUNCH_SLOTS & (HK_G17P_LAUNCH_SLOTS - 1)) == 0,
                 "HK_G17P_LAUNCH_SLOTS must be a power of two");
   uint64_t h =
      ((uint64_t)(uintptr_t)linked * UINT64_C(0x9e3779b97f4a7c15)) ^
      ((uint64_t)(uintptr_t)hw_vs * UINT64_C(0xbf58476d1ce4e5b9));
   h ^= h >> 29;
   h *= UINT64_C(0x94d049bb133111eb);
   return (unsigned)(h >> 58) & (HK_G17P_LAUNCH_SLOTS - 1);
}

struct hk_g17p_launch {
   const struct hk_shader *s;
   const struct hk_linked_shader *linked;
   const struct hk_g17p_gfx_loader *loader;
   /* Cached loader whose patch plan separates narrow bypass uploads (push or
    * VB slices) from gfx->root so steady-state bypass draws patch in O(1). */
   const struct hk_g17p_gfx_loader *bypass_loader;
   /* Cached inline-immediate vertex loader when every uniform range is a push
    * constant slice totaling 1..AGX3_INLINE_IMM_MAX_DWORDS dwords. */
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   const struct hk_shader *hw_vs;
   uint16_t tile_size_px;
   uint8_t sample_size_B;
   uint8_t nr_samples;
   uint8_t topology;
   uint8_t provoking;
   uint8_t flags;
   uint8_t count;
   /* Vertex launch eligible for root-upload bypass (push constants, dynamic
    * buffer offsets, and/or VB attrib bases/clamps). */
   bool root_bypass_ok;
   /* True when the launch carries an opaque HK_G17P_RANGE_SOURCE_ROOT range
    * (gated by s->info.agx3_root_reads / agx3_dynbuf_reads on bypass). */
   bool has_general_root;
   /* Bitmask of hk_root_dirty_bits that invalidate a root-backed range in this
    * launch (0 when every range comes from sets/buffers/constants rather than
    * gfx->root), bitmask of descriptor sets referenced by the launch, and
    * whether any buffer span reads root.dynamic_buffers[]. */
   uint16_t set_mask;
   uint8_t root_dirty_deps;
   /* Non-zero (8 * (1 + set_count)) when the launch's only ROOT range is the
    * offset-0 [root_desc_addr, sets[]] header and neither the shader, its
    * preamble, nor its prolog reads root_desc_addr; then a narrow sets-only
    * slice can feed that range without republishing gfx->root. */
   uint8_t root_sets_only_bytes;
   bool reads_dynbuf;
   bool root_sets_only;
   /* Fragment launch eligible for narrow 16-byte blend-constant upload bypass. */
   bool blend_const_bypass_ok;
   bool simple_sources;
   /* These ranges must be checked even when the root is clean. */
   bool recheck_ranges;
   uint32_t root_src_mask;
   uint16_t push_min_B;
   uint16_t push_size_B;
   /* Immutable combined-sampler upload in offset[], keyed by set 0 and
    * the device sampler heap used to construct the pointer pair. */
   const struct hk_descriptor_set *sampler_set;
   uint64_t sampler_set_addr;
   uint64_t sampler_heap_addr;
   uint32_t sampler_update_seq;
   uint32_t sampler_count;
   uint8_t source[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Descriptor set of a SET or BUFFER range; HK_G17P_LAUNCH_ROOT_SET for a
    * BUFFER range whose descriptor is in the root. */
   uint8_t set[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t start_halfs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t size_halfs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Byte of a BUFFER range's descriptor in its root or set. */
   uint16_t descriptor_B[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   /* Root/set/buffer offset, or the address of an immutable range. */
   uint64_t offset[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
};

#define HK_G17P_IOTO_HISTORY_SLOTS 3u

struct hk_g17p_ioto_history_entry {
   const struct hk_g17p_gfx_loader *loader;
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   const struct hk_linked_shader *loader_linked;
   uint64_t loader_program;
   uint8_t range_count;
   uint8_t push_count;
   bool has_draw_params;
   struct agx3_ioto_uniform_range
      loader_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint32_t inline_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t inline_draw_params[2];
};

struct hk_g17p_graphics_ioto_cache_entry {
   /* The loader of the last draw (MRU slot), the program published from it and
    * the range addresses written into it (hk_g17p_publish_gfx_loader()). */
   const struct hk_g17p_gfx_loader *loader;
   const struct hk_g17p_gfx_loader *arm_loader;
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   const struct hk_linked_shader *loader_linked;
   uint64_t loader_program;
   uint8_t loader_range_count;
   uint8_t inline_push_count;
   bool inline_has_draw_params;
   uint8_t history_count;
   struct agx3_ioto_uniform_range
      loader_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint32_t inline_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t inline_draw_params[2];

   /* 3-entry LRU history of recently emitted programs (4 entries total with
    * the MRU primary fields above) so alternating draws reuse programs already
    * in cmd->ioto without re-emitting or re-patching. */
   struct hk_g17p_ioto_history_entry history[HK_G17P_IOTO_HISTORY_SLOTS];

   /* Inputs of the last admitted program (hk_upload_usc_words_internal()). */
   struct {
      const struct hk_shader *s;
      const struct hk_linked_shader *linked;
      const struct hk_shader *hw_vs;
      bool spills;
      uint8_t topology;
      uint8_t provoking;
   } admit;
};

/* The inputs of a G17P VertexProgramVariant state update other than the
 * pipeline address (hk_agx3_publish_vertex_state()). */
struct hk_g17p_vdm_update_key {
   const struct hk_shader *hw_vs;
   uint32_t selector;
   uint8_t draw_path;
   uint8_t provoking;
   bool rasterization_enabled;
   bool primitive_id;
   bool ordinary;
   bool selector_valid;
   bool hoisted_preamble;
};

/* A push-constant relocation in a pre-baked AGX3 vertex-stage Ioto template
 * (hk_agx3_direct_draw_fast). Every static relocation is already applied to
 * the template bytes; each push-dirty draw patches these LDIMM pairs. */
struct hk_agx3_push_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t short_mask;
};

struct hk_agx3_push_range_sync {
   uint8_t range;
   uint16_t rel_offset;
};

/* A root dynamic-buffer relocation in a pre-baked AGX3 vertex-stage Ioto
 * template (hk_agx3_direct_draw_fast). Patches an LDIMM pair from
 * dynbuf_ranges[dynbuf_idx] when HK_ROOT_DIRTY_DYNBUF is set. */
struct hk_agx3_dynbuf_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t dynbuf_idx;
   uint8_t short_mask;
};

struct hk_agx3_dynbuf_range_sync {
   uint64_t offset;
   uint16_t descriptor_B;
   uint16_t size_halfs;
   uint8_t range;
};

/* Cached steady-state direct-draw emitter for native AGX3 and M5. It checks
 * command-buffer generations in O(1) on each hk_CmdDraw() / hk_CmdDrawIndexed()
 * call so consecutive draws with
 * unchanged non-bypass state skip state-flush bookkeeping and emit identical
 * push slices, patched Ioto loaders (push constants and/or dynamic UBO
 * offsets), VDM state updates, and draw packets directly into the open
 * control stream. */
struct hk_agx3_vb_slot {
   uint32_t offset;
   uint32_t subtracted_B;
   uint16_t stride;
   uint8_t binding;
   int8_t stride_shift;
   bool valid;
};

struct hk_agx3_direct_draw_fast {
   struct hk_cs *cs;
   uint64_t cs_chunk_gpu;
   uint64_t dyn_generation;
   uint64_t non_dynbuf_generation;
   uint64_t vertex_buffer_generation;
   uint64_t root;
   uint32_t sync_epoch;
   uint32_t border_free_stages;
   uint32_t minmax_free_stages;
   uint32_t min_lod_free_stages;
   uint32_t min_lod_unemulated_mask;
   uint32_t sparse_bda_free_stages;
   uint32_t lod_bias_free_stages;
   uint8_t lod_bias_trigger_mask;
   uint32_t long_texel_free_stages;
   uint32_t bind_tail_compact;
   uint32_t draw_state_offset;
   const struct hk_g17p_gfx_loader *loader;
   const struct hk_g17p_gfx_loader *arm_loader;
   const struct hk_g17p_inline_push_loader *inline_push_loader;
   struct hk_shader *hw_vs;
   struct hk_shader *fs;
   struct hk_linked_shader *linked_vs;
   struct hk_linked_shader *linked_fs;
   uint64_t last_vs_program;

   /* Fragment and vertex general-root read masks snapshotted at arm time so
    * bypass draws re-verify hk_root_reads_ignore_dirty() in O(1). */
   uint64_t fs_dynbuf_reads;
   uint64_t fs_push_read_dwords;
   uint64_t vs_dynbuf_reads;
   uint64_t vs_push_read_dwords;
   uint8_t fs_root_reads;
   uint8_t vs_root_reads;

   /* The linked vertex program whose bound shaders can never take this path
    * (hk_agx3_direct_draw_fast_shaders_supported()), so draws with it skip
    * re-arming. The verdict depends only on the bound shaders and this linked
    * program: cleared when a shader is bound and by hk_cmd_buffer_dirty_all(). */
   const struct hk_linked_shader *unsupported_linked_vs;

   /* Pre-packed 28-byte AGX3 VDM State Update and its pipeline template word
    * (raw_state_load_count_18 << 3). */
   uint32_t vdm_words[7];
   uint32_t vdm_raw_template;

   /* Pre-packed HAL200 direct draw header word (or indexed base header word). */
   uint32_t draw_header_word;

   /* Indexed draw keys (active when indexed == true). */
   struct hk_addr_range index_buffer;
   enum agx_index_size index_size;
   uint32_t restart_index;
   uint32_t vb_attribs_read;
   uint32_t vb_unaligned_slots;
   uint32_t last_base_vertex;
   uint32_t last_base_instance;
   uint16_t ioto_length;
   uint16_t push_min_B;
   uint16_t push_size_B;
   uint16_t vb_base_size_B;
   uint16_t vb_clamp_size_B;
   uint8_t push_reloc_count;
   uint8_t push_range_count;
   uint8_t push_inline_count;
   uint8_t loader_range_count;
   uint8_t draw_params_reloc_count;
   uint8_t draw_params_range;
   uint8_t dynbuf_reloc_count;
   uint8_t dynbuf_range_count;
   uint8_t vb_base_reloc_count;
   uint8_t vb_clamp_reloc_count;
   uint8_t vb_base_range;
   uint8_t vb_clamp_range;
   uint8_t vb_slot_count;
   uint8_t topology;

   /* Arming feedback (hk_agx3_direct_draw_fast_should_arm()): what became of
    * the last arm, and how many arms in a row served no fast draw. */
   uint8_t arm_state;
   uint8_t wasted_arms;
   uint8_t arm_backoff;
   bool valid;
   bool indexed;
   bool restart_enable;
   bool emit_restart_record;
   bool is_native_agx3;
   bool is_agx3d;
   bool desc_rebind_ready;
   bool vs_template_stale;
   bool needs_bind_tail_on_vdm_update;
   bool cached_cmd_mem;
   bool vs_has_general_root;
   bool push_bypass_ready;
   bool push_inline_imm;
   bool draw_params_inline_imm;
   bool draw_params_ready;
   bool uses_base_param;
   bool dynbuf_bypass_ready;
   bool vb_has_base_source;
   bool vb_has_clamp_source;
   bool vb_base_bypass_ready;
   bool vb_clamp_bypass_ready;
   bool vb_needs_unaligned_check;
   bool root_growth_ok;
   bool uses_blend_constant;

   /* Cold template and relocation tables placed after hot scalar guards. */
   struct hk_agx3_push_ioto_reloc push_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_push_range_sync push_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint64_t push_inline_dest[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint16_t push_inline_offset[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint16_t push_inline_byte_off[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint32_t inline_push_values[AGX3_INLINE_IMM_MAX_PUSH_DWORDS];
   uint64_t draw_params_inline_dest[2];
   uint16_t draw_params_inline_offset[2];
   struct hk_agx3_push_ioto_reloc draw_params_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_dynbuf_ioto_reloc dynbuf_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_dynbuf_range_sync dynbuf_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   struct hk_agx3_push_ioto_reloc vb_base_relocs[4];
   struct hk_agx3_push_ioto_reloc vb_clamp_relocs[4];
   struct hk_agx3_vb_slot vb_slots[AGX_MAX_VBUFS];
   /* Pre-baked vertex-stage Ioto program with all static relocations applied. */
   uint8_t ioto_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
};
/* shortcut: more active occlusion queries fail the command buffer; grow the
 * set if a workload nests deeper. */
#define HK_MAX_ACTIVE_OCCLUSION_QUERIES 16

#define HK_FAST_LINK_RECENT_MAX 4
struct hk_fast_link_recent_entry {
   struct hk_shader *shader;
   struct hk_linked_shader *linked;
};

struct hk_graphics_state {
   /* The slot pool of mesh shaders that spill their outputs, as the root
    * gives it to them (hk_cmd_bind_mesh_spill()); zero until one is bound. */
   struct agx_mesh_spill_root mesh_spill;

   /* A bound graphics program writes external memory. */
   bool shaders_write_memory;
   /* A bound graphics program reads or writes a storage image. */
   bool shaders_use_storage_images;
   /* Per-stage bitmasks backing shaders_write_memory / shaders_use_storage_images
    * so hk_cmd_bind_graphics_shader() updates them in O(1). */
   uint32_t shaders_write_memory_mask;
   uint32_t shaders_use_storage_images_mask;

   struct hk_rendering_state render;
   struct hk_descriptor_state descriptors;

   enum hk_dirty dirty;
   /* CmdBindVertexBuffers is not vk_dynamic_graphics_state and therefore does
    * not advance its generation.  Prepared G17P roots snapshot this separate
    * identity so a post-BeginRendering bind cannot publish stale attrib VAs. */
   uint64_t vertex_buffer_generation;
   /* The vertex_buffer_generation that descriptors.root.draw.attrib_* were
    * last derived from (hk_flush_dynamic_state_slow()'s vertex-buffer
    * block).  A prepared bind tail records this, not the live generation:
    * a tail rebuilt outside a full flush (vkCmdBindIndexBuffer) must not
    * vouch for a root whose attrib VAs predate the latest vertex binding. */
   uint64_t root_vertex_buffer_generation;

   uint64_t root;
   /* CPU copy and published byte size of the root uploaded at root
    * (hk_cmd_buffer_upload_root()). */
   const struct hk_root_descriptor_table *root_cpu;
   uint32_t root_size;
   /* The root the fragment program was last published with, its CPU copy,
    * and its published byte size (hk_agx3_fragment_root()). */
   uint64_t fs_root;
   const struct hk_root_descriptor_table *fs_root_cpu;
   uint32_t fs_root_size;

   /* A successful equality check between the immutable root snapshots at
    * fs_root and this address. Cleared whenever fs_root is replaced.
    * fs_root_checked_push_match is true only when push[] was also proven
    * equal for this root pair. */
   uint64_t fs_root_checked_root;
   bool fs_root_checked_push_match;

   /* Last render-pass template signature for consecutive-pass dirty-state
    * elision (cleared automatically by hk_cmd_invalidate_graphics_state()). */
   struct hk_render_pass_template_sig prev_rp_sig;

   /* CPU-cached copies of the fragment-visible published bytes live in the
    * skipped cache region below; these pointer keys guard them and stay in the
    * zeroed prefix. */
   const struct hk_root_descriptor_table *root_fragment_snapshot_cpu;
   const struct hk_root_descriptor_table *fs_root_fragment_snapshot_cpu;
   /* Whether root_cpu / fs_root_cpu point into CPU write-back (AGX_BO_WRITEBACK)
    * command-pool BOs that can be compared directly without shadow snapshots. */
   bool root_cpu_cached;
   bool fs_root_cpu_cached;

   uint64_t draw_params;
   uint64_t draw_id_ptr;
   /* Hoisted AGX3 vertex preamble output VA active for the current multi-draw
    * batch, and whether the current multi-draw requested hoisting. */
   uint64_t g17p_hoisted_preamble_va;
   bool g17p_hoist_preamble_requested;
   uint32_t g17p_draw_params_value[2];
   uint32_t g17p_draw_id_value;
   bool g17p_draw_params_host_valid;
   bool g17p_draw_id_host_valid;

#define HK_NON_VS_FS_GFX_STAGE_MASK                                            \
   (BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |                                      \
    BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |                                      \
    BITFIELD_BIT(MESA_SHADER_GEOMETRY) |                                       \
    BITFIELD_BIT(MESA_SHADER_TASK) |                                           \
    BITFIELD_BIT(MESA_SHADER_MESH))

   uint32_t shaders_dirty;
   /* Bitmask of bound non-VS/FS graphics stages (TCS, TES, GS, TASK, MESH),
    * maintained by hk_cmd_bind_graphics_shader() so draw-time checks test
    * a single mask instead of probing 5-8 separate shader pointers. */
   uint8_t non_vs_fs_stage_mask;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];

   /* True when the currently bound API geometry stage is a folded 1:1
    * passthrough GS (its logic now lives in shaders[MESA_SHADER_VERTEX], and
    * shaders[MESA_SHADER_GEOMETRY] stays NULL unless an internal passthrough
    * GS is needed for line stipple or vertex scratch). */
   bool folded_gs;

   /* Stages bound to a shader compiled without custom-border emulation that
    * has an emulating twin to switch to once the device needs it. */
   uint32_t border_free_stages;
   uint32_t minmax_free_stages;

   /* Stages bound to a shader with un-emulated image-view minLod candidate
    * classes that has an emulating twin to switch to once a matching view
    * appears, and the union of those un-emulated class bits across stages. */
   uint32_t min_lod_free_stages;
   uint32_t min_lod_unemulated_mask;

   /* Stages bound to an M5 shader compiled without sparse-buffer guards
    * that has a guarded twin to switch to once a sparse buffer exists. */
   uint32_t sparse_bda_free_stages;

   /* Stages bound to a shader compiled without software LOD-bias lowering
    * that has a biased twin to switch to once a matching biased sampler
    * exists, and the union of those trigger bits across bound stages. */
   uint32_t lod_bias_free_stages;
   uint8_t lod_bias_trigger_mask;

   /* Stages bound to an AGX3 shader compiled without long-texel-buffer
    * lowering that has a long-texel twin to switch to once a > 2^28-element
    * texel buffer view exists. */
   uint32_t long_texel_free_stages;

   /* G17P: the twin of the bound fragment shader that reads its per-primitive
    * inputs from the bound mesh shader's records (hk_mesh_fs_twin()), or
    * NULL to draw with the bound fragment shader itself. */
   struct hk_api_shader *mesh_fs;

   /* The bound mesh and geometry shaders as bound, while their per-vertex
    * twins may stand in for them (hk_select_per_vertex()). */
   struct hk_api_shader *mesh_base, *gs_base;

   /* The zs_self_dep twin of the bound fragment shader while a dynamic
    * depth/stencil feedback loop is enabled (hk_fbl_twin()), or NULL. */
   struct hk_api_shader *fbl_fs;

   /* Vertex buffers */
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   /* Bitmask of vb[] slots with a non-zero range currently bound. */
   uint32_t bound_vb_mask;

   /* Transform feedback buffers */
   struct hk_addr_range xfb[4];

   /* Is transform feedback enabled? */
   bool xfb_enabled;

   /* Internal transform feedback offset vec4.
    *
    * TODO: Strictly could be global.
    */
   uint64_t xfb_offsets;

   /* Pointer to the GPU memory backing active transform feedback queries,
    * per-stream. Zero if no query is bound.
    */
   uint64_t xfb_query[4];
   /* Active VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT reports, per stream. */
   uint64_t prims_generated_query[4];

   struct hk_index_buffer_state index;
   enum agx_primitive topology;
   enum agx_object_type object_type;

   /* Provoking vertex 0, 1, or 2. Usually 0 or 2 for FIRST/LAST. 1 can only be
    * set for tri fans.
    */
   uint8_t provoking;

   /* The draw's provoking selector is 1 (first-provoking triangle fan): bind
    * the fragment main's first_fan_variant (hk_bound_fs()). Set before the
    * shaders are flushed, from the topology that later sets provoking. */
   bool first_fan;

   struct {
      enum agx_visibility_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware contraint).
       */
      uint16_t index;

      /* On M5, an empty query needs only its logical availability word.
       * Assign its physical counter when the first draw needs it. */
      struct hk_query_pool *pending_pool;
      uint32_t pending_query;

      /* Recording order (hk_sync_stream::seq) of the render the active query
       * began in, 0 if none: only a query that also ends there may become
       * available with that render's retirement. */
      uint32_t begin_render_seq;

      /* D3D12 lets occlusion queries overlap and a draw counts into one
       * index, so overlapping queries share a segment counter that is added
       * to each of them once the set of active queries changes. */
      struct {
         /* The counter is assigned lazily, as for pending_pool. */
         struct hk_query_pool *pool;
         uint32_t query;
         bool precise;
         bool overlapped;
      } active[HK_MAX_ACTIVE_OCCLUSION_QUERIES];
      uint8_t active_count;
      bool in_segment;
      uint16_t segment;
   } occlusion;

   /* Fast linked shader data structures */
   uint64_t varyings;
   struct agx_varyings_vs linked_varyings;
   /* Inputs that hk_flush_shaders() last passed to agx_assign_uvs() to build
    * linked_varyings and root.draw.uvs_index[]; NULL until populated. */
   const struct hk_shader *linked_varyings_vs;
   uint64_t linked_varyings_flat;
   uint64_t linked_varyings_linear;

   uint32_t linked_dirty;
   struct hk_linked_shader *linked[MESA_SHADER_STAGES];

   /* Effective AGX_PASS_TYPE_* selected for the active draw (hk_partial_mrt_hsr). */
   uint8_t effective_fragment_pass_type;

   /* Keep these guarded graphics caches contiguous (g17p_ioto through
    * g17p_spilled_rt_descs): hk_reset_cmd_buffer_quiesced() skips zeroing the
    * entire block and clears only the validity/identity tags of populated
    * entries (vb_format_memo is a pure function of VkFormat and stays warm).
    *
    * Exact last VS/mesh, FS, and native mesh object loader identities. These
    * are recording-only selectors; the published programs and every referenced
    * BO remain command-buffer-owned. Submission never mutates or consults this
    * cache. */
   struct hk_g17p_graphics_ioto_cache_entry g17p_ioto[3];
   uint64_t g17p_launch_valid_mask[2];
   uint32_t g17p_combined_sampler_valid_mask;
   uint16_t g17p_smooth_memo_valid_mask;
   struct hk_g17p_launch g17p_launch[2][HK_G17P_LAUNCH_SLOTS];
#define HK_G17P_SMOOTH_MEMO_SLOTS 16u
   /* 16-entry direct-mapped cache of hk_g17p_smooth_varyings_supported()
    * results, keyed by (linked FS, hardware VS, FS interp masks, topology,
    * provoking, mesh) so pipeline switches reuse prior checks without
    * re-walking cf->bindings[]. Guarded by g17p_smooth_memo_valid_mask. */
   struct {
      const void *linked;
      const void *vs;
      uint64_t fs_flat;
      uint64_t fs_linear;
      uint8_t topology;
      uint8_t provoking;
      bool mesh;
      bool result;
   } g17p_smooth_memo[HK_G17P_SMOOTH_MEMO_SLOTS];
   /* Exact command-buffer-owned uploads for combined texture/sampler pointer
    * pairs.  Shader/material switches may revisit the same pair thousands of
    * times; a fresh upload address would otherwise force a fresh Ioto program
    * even though the GPU-visible values are identical. */
   struct {
      /* Key: descriptor-set texture word address and sampler state address. */
      uint64_t pointers[2];
      /* The uploaded pair; its texture pointer is 32-byte aligned
       * (hk_g17p_texture_state_pointer). */
      uint64_t published[2];
      uint64_t address;
      /* A misaligned texture is copied (hk_g17p_texture_state_copy_B() bytes
       * of the record), so its bytes can change even when both GPU addresses
       * stay the same. The bytes the copy was made from; 0 if not copied. */
      uint32_t source_B;
      uint8_t source[sizeof(struct hk_sampled_image_descriptor)];
   } g17p_combined_sampler_pointers[32];

   /* Dynamic graphics state snapshot for g17p_bind_tail (kept out of
    * struct hk_g17p_prepared_bind_tail so hot graphics fields stay dense).
    * Read only when g17p_bind_tail.valid or g17p_bind_tail_memo.valid /
    * viewport_valid is true. */
   struct hk_g17p_bind_tail_dyn_state g17p_bind_tail_dyn;

   /* CPU-cached copies of exactly the fragment-visible published bytes. Guarded
    * by root_fragment_snapshot_cpu / fs_root_fragment_snapshot_cpu above. */
   struct hk_root_fragment_snapshot root_fragment_snapshot;
   struct hk_root_fragment_snapshot fs_root_fragment_snapshot;

   struct hk_g17p_prepared_bind_tail g17p_bind_tail;
   /* The last complete build of g17p_bind_tail, whose other fields still
    * describe its inputs. A rebuild whose only changed inputs are the root,
    * descriptor or vertex-buffer identity (a descriptor push or vertex-buffer
    * bind) reads exactly the same state for every record except the fragment
    * record's stage program, which is recomputed from fs_fields; see
    * hk_g17p_build_native_bind_tail(). */
   struct {
      struct agx_ppp_hal200_fragment_fields fs_fields;
      /* Cached 28-byte HAL200 FS PPP record from the last build; words [4..5]
       * hold the stage_program pair and are patched inline on FS-only updates. */
      uint32_t fs_record_words[7];
      /* The state block of the last build or memo rebuild: CPU copy, its
       * compact address and size. */
      const uint8_t *state_cpu;
      uint32_t state_compact;
      uint32_t state_size;
      uint32_t primary_face_words[6];
      uint32_t cull_word;
      uint32_t raster_fragment_control;
      uint32_t stencil_masks;
      uint16_t stencil_ref;
      uint16_t viewport_length;
      const struct hk_shader *fs;
      const struct hk_shader *hw_vs;
      bool depth_bias_enable;
      bool valid;
      /* Cached viewport payload (at state_cpu + AGX_G17P_BIND_GROUP_BYTES),
       * raster_fragment_control, and prepared->scissors/depth_bias are valid
       * for reuse across material switches when viewport/scissor/depth-bias
       * state is unchanged. */
      bool viewport_valid;
   } g17p_bind_tail_memo;

   /* Per vertex-attribute slot: the last API format seen and the pipe format
    * and interchange block size hk_flush_dynamic_state_slow() derives from
    * it, which are pure functions of the format. Initialized once by vk_zalloc
    * and retained warm across command-buffer resets. */
   struct {
      VkFormat vk_format;
      enum pipe_format format;
      unsigned interchange_align;
      uint8_t interchange_shift;
   } vb_format_memo[AGX_MAX_VBUFS];

   /* The last VertexProgramVariant state update this command buffer encoded,
    * keyed by every encoder input except the pipeline address; see
    * hk_agx3_publish_vertex_state(). */
   struct {
      struct hk_g17p_vdm_update_key key;
      struct agx_vdm_state_update encoded;
      uint64_t pipeline_program;
      bool valid;
   } g17p_vdm_update_memo;

   /* Last complete fast-link selection and 4-entry MRU for this command
    * buffer. The shader identity is part of the cache key: identical bytes
    * owned by a different shader may have a different lifetime. Guarded by
    * .valid / .recent_count (cleared on reset). */
   struct {
      struct hk_shader *shader;
      struct hk_fast_link_key_vs key;
      struct hk_fast_link_recent_entry recent[HK_FAST_LINK_RECENT_MAX];
      uint8_t recent_count;
      bool valid;
   } fast_link_vs;
   struct {
      struct hk_shader *shader;
      struct hk_fast_link_key_fs key;
      struct hk_fast_link_recent_entry recent[HK_FAST_LINK_RECENT_MAX];
      uint64_t desc_gen;
      uint8_t recent_count;
      bool valid;
      /* Colour attachments the linked fragment program writes (including any
       * epilog clear-fill targets), those written by the application shader
       * itself, the stream clear-fill code snapshot used to build `key`, and
       * whether the linked program reads the tilebuffer. */
      uint8_t color_written;
      uint8_t app_color_written;
      uint16_t bg_clear_fill_rt;
      bool reads_tib;
   } fast_link_fs;

   /* Exact immutable eMRT descriptor-table upload used by every fragment
    * program in one spilled render configuration. */
   struct {
      uint8_t entries[HK_MAX_RTS][AGX_G17P_EMRT_DESCRIPTOR_SIZE];
      uint64_t address;
      uint64_t pointer;
      uint8_t color_att_count;
      bool valid;
   } g17p_spilled_rt_descs;

   /* Narrow root-bypass slices from the last hk_agx3_try_push_only_vs_program()
    * or hk_agx3_try_blend_const_only_fs_program() call, captured by late-desc
    * lazy-twin patch sites so root bypass stays active on the fast path. */
   struct {
      const void *vb_base_cpu;
      const void *vb_clamp_cpu;
      const void *push_cpu;
      uint16_t vb_base_B;
      uint16_t vb_clamp_B;
      uint16_t push_min_B;
      uint16_t push_size_B;
      bool active;
   } lazy_vs_bypass;
   const void *lazy_fs_blend_cpu;
   uint64_t lazy_fs_root_gpu;
   const struct hk_root_descriptor_table *lazy_fs_root_cpu;
   uint32_t lazy_fs_root_size;

   bool generate_primitive_id;

   /* Chained conservative overestimate passthrough GS for user triangle GS
    * (and compute mesh shaders). When non-NULL, hk_bound_hw_vs() returns its
    * rasterization variant and pre-graphics feeds it via conservative_stage2_*. */
   struct hk_api_shader *conservative_gs;
   uint64_t conservative_stage1_vp;
   uint64_t conservative_stage1_gp;
   struct agx_ptr conservative_stage2_vp;
   struct agx_ptr conservative_stage2_gp;

   /* Tessellation state */
   struct {
      uint64_t out_draws;
      uint64_t grids;
      /* Direct thread count bounding the TES-before-GS kernel of this draw,
       * or 0 to use the indirect grid (hk_tes_direct_query_threads()). */
      uint32_t tes_direct_threads;
      struct hk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Native mesh draw state (VK_EXT_mesh_shader, native TA path). */
   struct {
      struct agx_ptr params;
      uint64_t grid, object_program, object_params;
      /* G17P multi-launch mesh draw index (0..HK_MESH_LAUNCHES_MAX-1). */
      uint32_t launch;
      /* Last uploaded G17P predicated object parameter block and the 8-byte
       * uniform0 pointer slot referencing object_params/grid. Cleared with
       * gfx->mesh on command-buffer and graphics-state resets. */
      struct {
         uint64_t grid, count, predicate;
         uint32_t draw_id, inverted, launch;
         uint64_t va;
      } last_g17p_params;
      uint64_t last_object_ptr_src;
      uint64_t last_object_ptr_va;
      /* Direct-draw API task grid, used for the object dispatch when an
       * task shader is bound. */
      uint32_t task_grid[3];
   } mesh;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;

   /* Last: its ~7 KiB Ioto template would otherwise push every hot graphics
    * field above it out of the cache lines and load offsets it had. */
   struct hk_agx3_direct_draw_fast direct_draw_fast;
};

static inline bool
hk_g17p_launch_slot_valid(const struct hk_graphics_state *gfx, unsigned stage,
                          unsigned slot)
{
   static_assert(HK_G17P_LAUNCH_SLOTS <= 64,
                 "g17p_launch_valid_mask requires <= 64 slots");
   return (gfx->g17p_launch_valid_mask[stage] & BITFIELD64_BIT(slot)) != 0;
}

static inline void
hk_g17p_launch_slot_set_valid(struct hk_graphics_state *gfx, unsigned stage,
                              unsigned slot, bool valid)
{
   if (valid)
      gfx->g17p_launch_valid_mask[stage] |= BITFIELD64_BIT(slot);
   else
      gfx->g17p_launch_valid_mask[stage] &= ~BITFIELD64_BIT(slot);
}

static inline bool
hk_g17p_combined_sampler_valid(const struct hk_graphics_state *gfx,
                               unsigned slot)
{
   return (gfx->g17p_combined_sampler_valid_mask & BITFIELD_BIT(slot)) != 0;
}

static inline void
hk_g17p_combined_sampler_set_valid(struct hk_graphics_state *gfx, unsigned slot,
                                   bool valid)
{
   if (valid)
      gfx->g17p_combined_sampler_valid_mask |= BITFIELD_BIT(slot);
   else
      gfx->g17p_combined_sampler_valid_mask &= ~BITFIELD_BIT(slot);
}

/* The CPU source is mutable. Snapshot its visible bytes at publication,
 * before copying into the immutable GPU-mapped root. */
static inline void
hk_root_fragment_snapshot_publish(struct hk_graphics_state *gfx,
                                  const struct hk_root_descriptor_table *cpu,
                                  const struct hk_root_descriptor_table *source,
                                  uint32_t root_size)
{
   hk_root_fragment_snapshot_store(&gfx->root_fragment_snapshot, source,
                                   root_size);
   gfx->root_fragment_snapshot_cpu = cpu;
}

/* Select the same immutable root as the fresh byte comparison. Hidden reads
 * always use the current root; snapshots and the positive identity memo only
 * accelerate the equality check for shaders that cannot observe those bytes.
 *
 * dynbuf_reads names the dynamic_buffers[] slots the shader reads at constant
 * offsets (hk_shader_info::agx3_dynbuf_reads). Those slots are compared
 * directly in the CPU mappings, so that only happens when the caller compares
 * roots there (!use_shadow, CPU-cached roots): the snapshots leave the
 * dynamic buffers out, and there such a shader keeps following the current
 * root. The slots are checked on every call, ahead of the identity memo,
 * because the memo does not cover them. */
static inline uint64_t
hk_agx3_fragment_root_select(struct hk_graphics_state *gfx, uint8_t root_reads,
                             uint64_t dynbuf_reads, uint32_t required_size,
                             bool use_memo, bool use_shadow)
{
   const uint8_t hidden = HK_ROOT_READS_ADDRESS | HK_ROOT_READS_VERTEX_INPUT |
                          HK_ROOT_READS_DYNAMIC_BUFFERS;
   const bool reads_push = (root_reads & HK_ROOT_READS_PUSH) != 0;
   const uint32_t full = sizeof(struct hk_root_descriptor_table);
   const uint32_t req = required_size ? MIN2(required_size, full) : full;
   const uint32_t cur_size = gfx->root_size ? MIN2(gfx->root_size, full) : full;
   const uint32_t prev_size =
      gfx->fs_root_size ? MIN2(gfx->fs_root_size, full) : full;

   const bool shadow = use_shadow &&
                       gfx->root_fragment_snapshot_cpu == gfx->root_cpu &&
                       gfx->fs_root_fragment_snapshot_cpu == gfx->fs_root_cpu;

   if (gfx->fs_root && gfx->fs_root != gfx->root && gfx->root_cpu &&
       prev_size >= req && !(root_reads & hidden) &&
       (!dynbuf_reads ||
        (!use_shadow &&
         hk_root_matches_dynbuf_mask(gfx->fs_root_cpu, prev_size,
                                     gfx->root_cpu, cur_size,
                                     dynbuf_reads)))) {
      const bool memo_bytes = use_memo && gfx->fs_root_checked_root &&
                              gfx->fs_root_checked_root == gfx->root;
      if (memo_bytes && (!reads_push || gfx->fs_root_checked_push_match))
         return gfx->fs_root;

      const bool bytes_match =
         memo_bytes ||
         (shadow
             ? !memcmp(gfx->fs_root_fragment_snapshot.bytes,
                       gfx->root_fragment_snapshot.bytes,
                       sizeof(gfx->root_fragment_snapshot.bytes))
             : hk_root_matches_for_fragment(gfx->fs_root_cpu, prev_size,
                                            gfx->root_cpu, cur_size));
      if (bytes_match) {
         const bool push_match =
            !reads_push ||
            (shadow
                ? !memcmp(gfx->fs_root_fragment_snapshot.push,
                          gfx->root_fragment_snapshot.push,
                          sizeof(gfx->root_fragment_snapshot.push))
                : hk_root_matches_push(gfx->fs_root_cpu, prev_size,
                                       gfx->root_cpu, cur_size));
         if (push_match) {
            if (use_memo) {
               if (gfx->fs_root_checked_root != gfx->root)
                  gfx->fs_root_checked_push_match = false;
               gfx->fs_root_checked_root = gfx->root;
               if (reads_push)
                  gfx->fs_root_checked_push_match = true;
            }
            return gfx->fs_root;
         }
      }
   }

   if (use_shadow && gfx->root_cpu &&
       gfx->root_fragment_snapshot_cpu == gfx->root_cpu) {
      gfx->fs_root_fragment_snapshot = gfx->root_fragment_snapshot;
      gfx->fs_root_fragment_snapshot_cpu = gfx->root_cpu;
   } else {
      gfx->fs_root_fragment_snapshot_cpu = NULL;
   }

   gfx->fs_root_checked_root = 0;
   gfx->fs_root_checked_push_match = false;
   gfx->fs_root = gfx->root;
   gfx->fs_root_cpu = gfx->root_cpu;
   gfx->fs_root_size = gfx->root_size;
   gfx->fs_root_cpu_cached = gfx->root_cpu_cached;
   return gfx->root;
}

static inline void
hk_gfx_note_lazy_fs_root(struct hk_graphics_state *gfx, bool used_fs_root)
{
   if (used_fs_root && gfx->fs_root) {
      gfx->lazy_fs_root_gpu = gfx->fs_root;
      gfx->lazy_fs_root_cpu = gfx->fs_root_cpu;
      gfx->lazy_fs_root_size = gfx->fs_root_size;
   } else {
      gfx->lazy_fs_root_gpu = gfx->root;
      gfx->lazy_fs_root_cpu = gfx->root_cpu;
      gfx->lazy_fs_root_size = gfx->root_size;
   }
}

static inline void
hk_gfx_invalidate_fs_root(struct hk_graphics_state *gfx)
{
   gfx->fs_root = 0;
   gfx->fs_root_cpu = NULL;
   gfx->fs_root_size = 0;
   gfx->fs_root_checked_root = 0;
   gfx->fs_root_checked_push_match = false;
   gfx->fs_root_fragment_snapshot_cpu = NULL;
   gfx->fs_root_cpu_cached = false;
}

struct hk_compute_state {
   struct hk_descriptor_state descriptors;
   struct hk_api_shader *shader;
   /* vkCmdPipelineBarrier2 dependency not yet consumed by a CDM launch.
    * Lives on the command buffer so it survives CS splits and
    * merge_control_streams. */
   bool cdm_barrier_pending;
   /* True when the pending barrier requires the full default CDM barrier word
    * (0x1ff, with USC/PBE/texture maintenance) rather than the pure compute
    * SSBO word (0x170). */
   bool cdm_barrier_full_needed;
   /* True when every pending AGX2 barrier since the last launch is pure WAR /
    * execution-only (zero write availability, zero read visibility), so even
    * image-using compute launches need only the 0x170 execution drain without
    * overwriting any already-emitted 0x1ff flush or clearing
    * cdm_stream_has_images. */
   bool cdm_barrier_war_only;
   /* True if any launch in the open CDM stream used images, textures, or
    * samplers (including bindless), so Vulkan 1.0 SHADER_READ/WRITE barriers
    * keep the default word. */
   bool cdm_stream_has_images;
   /* True if any acceleration-structure build/update dispatch ran in the open
    * CDM stream since the last strong visibility flush, so a subsequent
    * ray-traversal dispatch must materialize the deferred visibility flush for
    * the hardware ray-tracing unit. */
   bool cdm_stream_has_as_build;
   /* Unsplit workgroup size and reshaping flags for the active dispatch in
    * dispatch_grid_shader_impl(), consumed by lazy-twin site recording. */
   uint16_t lazy_unsplit_local[3];
   bool lazy_coalesced_local;
   bool lazy_split_local;
   bool lazy_in_threads;
};

/*
 * VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR state.  Descriptor sets and push
 * constants bound to the ray-tracing bind point are separate from the compute
 * ones, even though the pipeline executes as a compute shader: an application
 * may bind a compute pipeline's sets between vkCmdBindPipeline and
 * vkCmdTraceRaysKHR and neither may disturb the other.
 */
struct hk_ray_tracing_state {
   struct hk_descriptor_state descriptors;
   struct hk_ray_tracing_pipeline *pipeline;
};

#define HK_RT_SHADER_STAGES                                                    \
   (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |         \
    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |       \
    VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)

struct hk_cmd_push {
   void *map;
   uint64_t addr;
   uint32_t range;
   bool no_prefetch;
};

struct hk_scratch_req {
   bool main;
   bool preamble;
};

/* struct agx_timestamp_req lives in hk_sync.h. */

/*
 * hk_cs represents a single control stream, to be enqueued either to the
 * CDM or VDM for compute/3D respectively.
 */
enum hk_cs_type {
   HK_CS_CDM,
   HK_CS_VDM,
};

/* Fragment programs a control stream records for the frame anatomy
 * profiler (hk_frame_anatomy.h). */
#define HK_FA_FS_MAX 4

struct hk_compute_pair_dispatch;


/*
 * Depth layers that hold one value.
 *
 * A whole-layer clear of a depth image, as an image clear or as the load-op
 * clear of a pass that ends without a draw, leaves every texel of the layer
 * at one value. A pass that then loads the layer gets that value back
 * through a full depth load, which costs fragment time in proportion to the
 * area the pass draws to. While nothing has written the layer in between,
 * the tiles can start from the value instead: when the pass's first stream
 * is submitted its hardware depth load is turned off and the background
 * depth is set to the value. In every other respect the pass stays recorded
 * as one that loads, so it waits for the clear and for everything else a
 * loading pass waits for.
 *
 * "Nothing has written the layer" is tracked in recording order, per command
 * buffer and by GPU address, so an alias of the memory counts:
 *  - a clear notes the layers it filled (hk_zclear_set());
 *  - every recorded write either names its address range, which drops the
 *    layers the range overlaps (hk_zclear_write()), or drops them all
 *    (hk_zclear_write_all()). Render passes name their attachments, and a
 *    draw whose shaders can write memory drops everything. Compute streams
 *    are refused by default: obtaining one drops everything, unless the work
 *    is a transfer with a known destination, the caller declared that it
 *    writes driver memory only (hk_zclear_internal_begin()), or it is a
 *    dispatch of an application's compute shader (below);
 *  - a qualifying pass takes the layer's value and, as a writer of its
 *    attachment, drops the layer.
 * A dispatch of an application's compute shader writes through the buffers
 * and storage images it is given, and which those are is not known when it
 * is recorded. It marks the filled layers as exposed
 * (hk_zclear_write_shader()), and an exposed layer keeps its value only if,
 * when the work is submitted, no buffer and no storage image is bound over
 * the layer's bytes of its memory object (struct hk_memory_shader_reach).
 * Whatever the dispatch wrote through was bound by then. Independently, no
 * layer is used whose memory is mapped at a second GPU address or shared
 * outside the device, where a write by address would not be seen.
 *
 * Work the driver emits later than it was recorded is noted when it is
 * recorded (deferred clears, a folded resolve) and, for queued immediate
 * writes other than heap resets, again where it is emitted; and no layer is
 * set as filled inside an open pass, under conditional rendering, by a clear
 * that runs inside other work or while an immediate write is still queued.
 *
 * A command buffer keeps the ranges it wrote and the layers it leaves
 * filled, so one submission can carry a layer from the command buffer that
 * cleared it to the passes of the command buffers after it
 * (hk_zclear_resolve()). Nothing is carried between submissions, so work on
 * another queue or the host cannot come in between unseen.
 */
struct hk_device_memory;

#define HK_ZCLEAR_LAYERS 8
#define HK_ZCLEAR_RANGES 24

struct hk_zclear_range {
   uint64_t lo, hi;
};

struct hk_zclear_layer {
   /* The layer's texels and its compression metadata. */
   struct hk_zclear_range data, meta;
   /* The background depth word that equals what every texel holds. */
   uint32_t value;
   uint32_t width_px, height_px;
   enum pipe_format format;
   /* The memory object the layer is bound to. */
   struct hk_device_memory *mem;
   /* A shader whose bindings are not known ran since the fill; for a pass
    * that takes the layer from an earlier command buffer, since its own
    * command buffer began. */
   bool exposed;
};

enum hk_zclear_use {
   HK_ZCLEAR_USE_NONE = 0,
   /* The layer was filled earlier in the same command buffer. */
   HK_ZCLEAR_USE_LOCAL,
   /* The command buffer has not written the layer before the pass: the pass
    * can start from the value when the layer is filled where the command
    * buffer starts in its submission. */
   HK_ZCLEAR_USE_ENTRY,
};

/* On the first stream of a pass that loads a layer (hk_cs::zclear). */
struct hk_zclear_pass {
   uint8_t use;
   /* The decision for the submission being built (hk_zclear_resolve()). */
   bool start_from_value;
   uint32_t value;
   struct hk_zclear_layer layer;
};

struct hk_zclear_state {
   bool enabled;
   /* Some recorded work may have written anything. */
   bool wrote_unknown;
   /* An application's compute shader was dispatched. */
   bool wrote_shader;
   bool has_passes;
   uint8_t internal_depth;
   /* Inside a dispatch of an application's compute shader. */
   uint8_t shader_depth;
   /* Passes begun and not ended: no layer is set as filled meanwhile. */
   uint8_t pass_depth;
   uint8_t range_count, layer_count;
   /* What the command buffer wrote, while !wrote_unknown. */
   struct hk_zclear_range ranges[HK_ZCLEAR_RANGES];
   /* The layers that are filled at this point of the recording. */
   struct hk_zclear_layer layers[HK_ZCLEAR_LAYERS];
   /* For the first stream of the pass being begun. */
   struct hk_zclear_pass pending;
};

enum hk_zclear_stat {
   HK_ZCLEAR_STAT_SET,
   HK_ZCLEAR_STAT_PASS_LOCAL,
   HK_ZCLEAR_STAT_PASS_ENTRY,
   HK_ZCLEAR_STAT_PASS_NONE,
   HK_ZCLEAR_STAT_SUBMIT_VALUE,
   HK_ZCLEAR_STAT_SUBMIT_LOAD,
   HK_ZCLEAR_STAT_ALL_COMPUTE,
   HK_ZCLEAR_STAT_ALL_PRE_GFX,
   HK_ZCLEAR_STAT_ALL_POST_GFX,
   HK_ZCLEAR_STAT_ALL_SHADER,
   HK_ZCLEAR_STAT_ALL_SECONDARY,
   HK_ZCLEAR_STAT_ALL_RANGES,
   HK_ZCLEAR_STAT_SHADER,
   HK_ZCLEAR_STAT_SUBMIT_REACHED,
   HK_ZCLEAR_STAT_COUNT,
};
extern uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
extern bool hk_zclear_stats_enabled;

static inline void
hk_zclear_stat_inc(enum hk_zclear_stat stat)
{
   if (unlikely(hk_zclear_stats_enabled))
      p_atomic_inc(&hk_zclear_stats[stat]);
}

enum hk_robust_index_reason {
   HK_ROBUST_IDX_REASON_U8 = 0,
   HK_ROBUST_IDX_REASON_RANGE_GT_4G,
   HK_ROBUST_IDX_REASON_ADDR_UNALIGNED,
   HK_ROBUST_IDX_REASON_RANGE_UNALIGNED,
   HK_ROBUST_IDX_REASON_DIRECT_OVERREAD,
   HK_ROBUST_IDX_REASON_VA_LIMIT,
   HK_ROBUST_IDX_REASON_COUNT,
};

struct hk_dbias_scissor_site {
   uint32_t *word;
   uint16_t scissor;
   uint16_t depth_bias;
};

struct hk_cover_input {
   struct hk_device_memory *mem;
   uint64_t offset;
   uint32_t size;
};

struct hk_cover_draw {
   struct hk_position_program program;
   struct hk_cover_input vertex, index, ubos[HK_POS_UBOS];
   uint32_t first, stride, offset, copy_count, first_instance;
   VkFormat format;
   bool negative_one_to_one, depth_clip_disabled;
   int32_t bias;
   uint8_t shape, required, count, index_size, width, components;
   uint8_t mask;
   struct hk_bg_eot bg;
};

struct hk_cs {
   struct list_head node;

   struct hk_compute_pair_dispatch *compute_pair;

   /* Parent command buffer. Convenience. */
   struct hk_cmd_buffer *cmd;

   /* The command buffer whose recording holds the control stream at addr,
    * when that is not cmd: a submission's render packet runs the first
    * member's stream (hk_render_pack_init()). */
   struct hk_cmd_buffer *stream_owner;

   /* Data master */
   enum hk_cs_type type;

   /* Address of the root control stream for the job */
   uint64_t addr;

   /* Fat pointer to the start of the current chunk of the control stream */
   struct agx_ptr chunk;

   /* Start pointer of the root control stream */
   void *start;

   /* Size of the root control stream allocation */
   uint32_t root_size;

   /* Current pointer within the control stream */
   void *current;

   /* End pointer of the current chunk of the control stream */
   void *end;

   /* AGX3 CDM: the value of current just after a strong cache flush, so a
    * flush requested with nothing recorded since it can be elided. */
   void *strong_flush_end;

   /* AGX2 CDM (AGX_CAP_CDM_DEFER_FLUSH): post-launch flush deferred. */
   bool cdm_flush_pending;

   /* Likewise for the weak ordering barrier attached to a native launch. A
    * later cache-flush request upgrades this record in place instead of
    * emitting two adjacent barriers. */
   void *weak_barrier_end;

   /* AGX3 CDM: weak_barrier_end kept in place for a pure compute SSBO barrier.
    * Upgraded in place to a strong flush if the immediately following launch
    * accesses images, textures, samplers, indirect args, or meta shaders. */
   void *pending_ssbo_barrier_end;

   /* AGX2/AGX3 CDM: sticky deferred visibility obligation from a narrowed pure
    * SSBO barrier. Retained across unrelated SSBO-only dispatches so a later
    * storage-texel/image, indirect, ray-traversal, or meta consumer in the
    * same stream (or stream close) still emits a full/strong flush. */
   bool pending_ssbo_image_flush;

   /* Per-stream flag set when a transfer write is recorded into this CDM stream
    * (hk_sync_note_xfer_write()) and cleared when a strong CDM flush executes
    * on this stream. Keeps earlier retired or other-stream transfers from
    * poisoning subsequent pure-SSBO compute barriers. */
   bool has_unflushed_xfer_write;

   /* AGX3 CDM: sticky deferred visibility obligation from a TRANSFER_WRITE ->
    * non-TRANSFER barrier recorded while this stream holds transfer writes.
    * Skipped by subsequent independent CopyBufferToImage uploads and flushed
    * before the first non-upload dispatch or at stream close. */
   bool pending_xfer_visibility_flush;

   /* Pure robust-index repair pre-graphics CDM stream (hk_queue_robust_index()
    * / hk_flush_robust_index_batch()). Writes only driver-owned VDM slots and
    * inline scratch / geometry heap memory, never user or host-aliased memory,
    * so consecutive batches overlap via AGX_BARRIER_OVERLAP and hoisted
    * render-pack pre_cs streams coalesce at submit time without alias patch
    * sites. Cleared if non-robust-index work later enters pre_gfx. */
   bool robust_index_only;
   /* Deferred device-scoped strong CDM visibility flush after an overlapping
    * robust-index repair launch; materialized before any non-robust-index
    * dispatch on pre_gfx or at stream close. */
   bool pending_robust_index_flush;
   /* Deferred device-scoped strong CDM visibility flush after an overlapping
    * indirect VDM build launch; materialized before any non-indirect-VDM
    * dispatch on pre_gfx or at stream close. */
   bool pending_indirect_vdm_flush;
   /* AGX3 CDM: set alongside pending_xfer_visibility_flush when a transfer
    * barrier carried TRANSFER/ALL_COMMANDS/MEMORY_RW accesses (keeping the
    * weak 0x60000160 ordering barrier without overlap). Only coherent
    * global-store transfers (xfer_global_store_recording) may proceed before
    * materializing the strong flush; PBE transfers, texture consumers, app
    * compute dispatches, and stream close flush immediately. */
   bool pending_xfer_requires_global_store;

   /* AGX3 CDM: the value of current just after a strong flush that also has
    * memory scope (AGX3_CDM_BARRIER_FLUSH_MEMORY): on G17P and M5 the
    * flushes hk_cdm_visibility_flush() asks for, and on M5 also the driver's
    * own (hk_cdm_cache_flush()). A patch site written later
    * (struct hk_alias_site) does not move it. */
   void *memory_flush_end;

   /* The vertex stages read the hoisted preamble after this stream. */
   bool pre_gfx_writes_preamble;

   /* Patch sites recorded in this stream (hk_cmd_buffer::alias_sites),
    * which a merge moves with its bytes. */
   uint32_t alias_sites;

   /* current just after a barrier record that is a patch site: a later
    * launch must not drop it (hk_tess_batch_stage()). */
   void *alias_pin;
   /* AGX2: sparse patch sites recorded in this stream
    * (hk_cmd_buffer::sparse_sites), which a merge moves with its bytes. */
   uint32_t sparse_sites;

   /* Late-descriptor lazy-twin CDM patch sites recorded in this stream
    * (hk_cmd_buffer::lazy_twin_sites), which a merge moves with its bytes. */
   uint32_t lazy_twin_sites;
   /* Pointer to the most recently emitted AGX2 CDM launch record in this CS. */
   void *last_agx2_cdm_launch;

   /* AGX3 CDM: the value of current just after a standalone barrier that is
    * the stream's *first* record. Apple's emitter only opens a stream with a
    * barrier (the strong flush that makes a preceding render visible), so a
    * stream is canonical on its own; but concatenating it after a stream that
    * already ends in a barrier leaves two adjacent barriers with no launch
    * between them, which Apple never emits. hk_cs_merge_cdm() uses this to
    * fold the leading record into the destination's trailing one, and
    * hk_queue_flush_host_writes() to put no flush in front of the same one. */
   void *leading_barrier_end;

   /* AGX3 CDM: weak_barrier_end when that barrier ends an application
    * dispatch. Where agx_chip_elide_app_dispatch_barrier() holds, a following
    * application dispatch overwrites it, so consecutive application dispatches
    * carry no barrier between them; any other record still follows it. */
   void *app_dispatch_end;
   /* AGX3 CDM: weak_barrier_end when that barrier ends a disjoint
    * AGX_BARRIER_OVERLAP precompiled launch, allowing consecutive disjoint
    * launches (such as batched query resets) to overlap. */
   void *overlap_precomp_end;

   /* The word in front of start is a flush (hk_device::cdm_host_write_flush).
    * A submission that may need it starts the stream there instead of at addr
    * (hk_queue_flush_host_writes()); nothing else sees it. */
   bool host_write_flush;
   /* Whether there is more than just the root chunk */
   bool stream_linked;
   /* Whether stream_linked came exclusively from hk_ensure_cs_has_space()
    * continuation chunks whose finished predecessors were already cache-cleaned
    * on jump; cleared if any external jump links this stream. */
   bool chunk_only_linked;
   /* Bloom of color attachments written by FS2CS dispatches in this CDM stream
    * since the last strong visibility flush (cleared on strong flush). */
   uint64_t fs2cs_dirty_att_bloom;

   /* Active-context selector consumed by AGX3 VertexProgramVariant. */
   bool agx3_active_context_selector_valid;
   uint32_t agx3_raw_active_context_selector;
   /* Render-start AGX3 VDM barrier word in the mapped control stream BO when
    * AGX_VDM_BARRIER_CORE_USC_INVAL was emitted on an eligible AGX3 chip. */
   uint32_t *agx3_vdm_barrier_ptr;
   /* G18G: a terminated M5 dispatch owns this stream; no record may follow
    * it, and the submission carries the stream's compute resources. */
   bool g18_dispatch_sealed;
   /* Mandatory CDM stream boundary from a HOST-access barrier or
    * FULLCDMBARRIER; do not merge a following CDM stream into this one at
    * EndCommandBuffer or pack across it at submit time. */
   bool cdm_barrier_split;
   /* Mandatory CDM stream boundary for a dormant-to-storage intra-CB splice
    * checkpoint; do not merge this stream with neighbors at EndCommandBuffer. */
   bool g17p_storage_no_merge;
   struct drm_asahi_g18_compute_resources g18_compute_resources;
   /* Non-owning pointer to this stream's G18G oversized RT global stack BO
    * (owned by cmd's retained BO set, cleared when the stream is recycled). */
   struct agx_bo *rt_global_stack_bo;
   /* Simultaneous-use G18G oversized RT launch replay metadata, materialized
    * with a fresh submission-owned stack BO on every vkQueueSubmit(). */
   struct hk_rt_stack_replay *rt_stack_replay;

   /* Whether the sampler heap is required. Although we always must maintain the
    * heap for correctness, it's often not necessary since we can push lots of
    * samplers (especially for GL/DX11-era engines).
    */
   bool uses_sampler_heap;
   bool gen1_native_rq;
   bool gen1_native_rq_compact;
   bool gen1_native_fragment_rq;
   bool gen1_native_vertex_rq;
   /* A dispatch drives the M5 intersector (hk_m5_rt). */
   bool m5_native_rq;
   bool m5_matrix_ops;
   /* Threads of the largest workgroup an M5 launch of this stream runs
    * (hk_m5_compute_resources()). With m5_native_rq it stays within the SCS
    * window (hk_m5_rt_window_holds()). */
   uint32_t m5_max_workgroup_threads;

   /* Threads of the application's direct dispatches in this stream, and
    * whether it holds an indirect one (hk_queue::sib only takes streams with
    * enough work to overlap). */
   uint64_t sib_threads;
   bool sib_indirect;
   uint16_t placement_ops; /* Only for a single direct dispatch. */

   /* Submit packing (hk_pack_runs()): how many of the stream's launches are
    * direct application dispatches, their threads, and the sum over them of
    * threads times static native instructions. These bound the work one
    * packed command may hold. The sums saturate at UINT64_MAX. */
   uint32_t pack_dispatches;
   uint64_t pack_threads;
   uint64_t pack_static_work;
   /* A dispatch in this stream runs a program with global atomics. */
   bool uses_global_atomics;
   /* A dispatch in this stream runs a program with a loop: pack_static_work
    * does not bound its run time. */
   bool pack_loops;
   /* The stream calls another stream through a link with return; its bytes
    * must stay where they were recorded. */
   bool calls_stream;

   /* At least one AS-build dispatch or compute transfer is in this stream. */
   bool as_build;
   /* M5: a pre-rasterization program recorded in this CS keeps state in
    * thread-private storage (a spill frame or constant-program inputs), so
    * its tiling must not overlap earlier renders' fragment work
    * (hk_sync_resolve_submit()). */
   bool m5_vertex_tps;

   /* M5: a later render pass instance continues in this stream
    * (hk_m5_pass_merge_begin()); its draws may not share the stream's
    * committed sample locations (hk_flush_gfx_state()). */
   bool m5_continued_pass;

   /* Keep allocation spans intact for pass packing. */
   uint64_t target_start, target_size;

   /* A graphics program recorded in this stream writes external memory. */
   bool m5_shader_writes_memory;
   /* A fragment shader recorded in this stream reads textures, images, input
    * attachments, or external memory. */
   bool fs_reads_images;

   /* M5: the continued instance was ordered after this stream's earlier work
    * by a dependency that is not framebuffer-local (hk_m5_pass_merge_begin()).
    * While this is the open render stream, every draw recorded into it must
    * leave the merge memory-equivalent to the two separate instances, or the
    * stream ends first (hk_m5_ordered_draw_hazard()). */
   bool m5_ordered;

   /* M5: an earlier continuation of this stream crossed a barrier whose first
    * scope covers graphics work outside the attachment stages
    * (hk_m5_pass_merge_non_local_src()). A later instance may not terminate
    * this stream with a final-pass resolve, since earlier fragment shaders in
    * the stream may have read or written the resolve target. */
   bool m5_non_local_src;

   /* M5: an earlier continuation of this stream crossed a barrier that made
    * attachment writes available (hk_m5_barrier_makes_att_visible()). A later
    * ordered barrier with srcAccessMask == 0 chains visibility onto it. */
   bool m5_att_available;

   /* M5: attachment-local availability stages reachable by a subsequent
    * barrier's srcStageMask (hk_pass_merge_note_att_avail()). */
   VkPipelineStageFlags2 m5_att_local_avail_stages;

   /* M5: every attachment of the continued instances is in an
    * attachment-only layout, so no descriptor can access one of them and
    * descriptor sets bound for graphics need not end an ordered continuation
    * (hk_m5_attachments_exclude_descriptors()). */
   bool m5_layout_proof;

   /* Whether descriptor set/buffer binds or attachment push descriptors while
    * this ordered continuation is open must split the stream (true when
    * attachment writes were made available by a barrier, or conservatively
    * when HK_PASS_MERGE_UNIFIED_EXT=0). */
   bool m5_ordered_needs_att_split;

   /* A draw recorded into this stream could break the memory equivalence of
    * an ordered continuation (hk_m5_ordered_draw_hazard()): transform
    * feedback, conditional rendering, software or mesh stages, or adjacency.
    * Submit-time render packing (hk_render_pack.h) continues across an
    * ordered dependency only into and out of streams without one. */
   bool render_pack_unsafe;

   /* A submit-time render packet: how many command buffers it runs. */
   uint16_t render_pack_members;

   /* Colour attachments whose load and store hk_g17p_elide_untouched_color()
    * dropped from this stream's tile programs. Two streams' programs are the
    * same programs, recorded in two command buffers, when their passes have
    * the same attachments and operations and this mask is the same
    * (hk_render_pack_streams_match()). */
   uint8_t render_pack_elided;

   /* Full (unelided) tile programs saved before hk_g17p_elide_untouched_color()
    * rewrites cr.{bg,eot}, so submit-time render packing can combine members
    * whose untouched-attachment elision masks differ (stored in the guarded
    * tail section below). */
   bool render_pack_has_full_programs;

   /* Depth/stencil aspects whose store hk_g17p_zls_elide_store() dropped from
    * cr.zls_control, so render packing can union z_store/s_store across members. */
   uint8_t render_pack_zls_elided_store;
   /* Depth/stencil aspects whose initial DRAM load was dropped by a proven
    * fullscreen first-draw overwrite (depth_covered), so render packing can
    * keep an earlier member's load when packing a later covered member. */
   uint8_t render_pack_zls_elided_load;

   /* Depth/stencil aspects whose plane hk_g17p_zls_elide() dropped from
    * cr.{zls_control,depth,stencil}; guards render_pack_full_zls_* below. */
   uint8_t render_pack_zls_elided_aspects;

   /* CDM stream: set if a meta or non-pre/post-graphics internal helper
    * dispatch ran in this stream. */
   bool render_pack_compute_internal;

   /* Scratch requirements */
   struct {
      union {
         struct hk_scratch_req vs;
         struct hk_scratch_req cs;
      };

      struct hk_scratch_req fs;
   } scratch;

   /* True if any queued entry in imm_writes requires a preceding CDM cache
    * flush for system-wide visibility (e.g. query availability writes). */
   bool imm_writes_need_flush;
   /* True if queued imm_writes must execute in strict submission order
    * (e.g. VK_AMD_buffer_marker writes across distinct addresses). */
   bool imm_writes_ordered;
   bool imm_write_query_untracked;

   /* Guards for the latched PPP / VDM / render-resource / OQ-pending caches
    * stored in the unzeroed guarded tail section below. */
   bool m5_ppp_emitted_valid;
   uint8_t agx3_vdm_vs_emitted_len;
   bool agx3_vdm_vs_emitted_valid;
   bool agx2_vdm_vs_emitted_valid;
   size_t m5_render_resources_last_size;
   bool oq_avail_deferred;
   uint8_t oq_pending_count;

   /* Number of successfully emitted draws whose last raster producer is
    * positively known to target only hardware Layer=0, without multiview.
    * Compare with stats.cmds: untracked emitters conservatively disqualify.
    * The wider proof count does not wrap with stats.cmds.
    */
   uint64_t layer_zero_draws;
   bool layer_zero_unknown;

   /* Number of successfully emitted draws whose active hardware viewport and
    * scissor bounds were recorded into attachmentless_max_{x,y}. Compare with
    * stats.cmds: untracked emitters conservatively fall back to cs->cr size.
    */
   uint64_t attachmentless_bounded_draws;
   uint32_t attachmentless_max_x;
   uint32_t attachmentless_max_y;

   /* An upper bound of the primitives every draw recorded into this G17P
    * render stream submits (hk_draw_primitive_bound()), saturating at
    * UINT64_MAX, which also stands for "not bounded when recorded". Secondary
    * command buffers replay into the primary's stream and add to it there. */
   uint64_t g17p_primitive_bound;

   /* This stream begins (vkCmdBeginRendering without RESUMING) and ends
    * (vkCmdEndRendering without SUSPENDING) its render pass: it is the whole
    * pass, not a part split off or continued. */
   bool g17p_pass_begins, g17p_pass_ends;

   /* Partial-MRT HSR per-stream tracking:
    * - bg_live_mask: bound colour attachments whose stream BG shader (bg.main
    *   or bg.partial) holds live contents that ISP HSR must not skip.
    * - bg_clear_fill_rt: 2-bit agx_epilog_clear_fill codes for LOAD_OP_CLEAR
    *   attachments on the first stream of a non-resuming pass (0 on later
    *   streams where bg.main reloads partial results).
    * - user_color_written_mask: colour attachments written by application
    *   draws or mid-pass vkCmdClearAttachments in this stream.
    * - opaque_color_written: colour attachments written by pending
    *   opaque/punch-through draws in the current HSR batch. */
   uint8_t bg_live_mask;
   uint16_t bg_clear_fill_rt;
   uint8_t user_color_written_mask;
   uint8_t opaque_color_written;

   /* A G17P mesh launch is recorded into this render stream. The A18 Pro
    * loses the vertex output of the mesh workgroup in flight whenever the
    * tiler heap runs out mid-draw, so the submission asks the kernel to size
    * the heap for mesh output first (DRM_ASAHI_RENDER_MESH_OUTPUT). */
   bool g17p_mesh_output;

   /* Consecutive GPU query resets share one strong flush, at the first
    * consumer or the end of the stream. G13 never sets this. */
   bool query_reset_pending;

   /* Pre-graphics stream: robust-index repairs of consecutive indirect draws
    * that are recorded and not launched yet (hk_emit_robust_index()). One
    * launch repairs them all, before any other work enters the stream and
    * before the stream ends (hk_flush_robust_index_pending()), so the stream
    * holds the same work in the same order as with a launch per draw. The
    * records share the restart state, topology and index size. */
   struct {
      struct agx_ptr jobs;
      uint64_t heap;
      uint32_t count;
      uint32_t capacity;
      uint32_t restart_index;
      uint16_t restart;
      uint8_t topology;
      uint8_t index_size;
   } robust_index_pending;

   /* Pre-graphics stream: G17P indirect mesh tail-skip patch jobs queued
    * across consecutive indirect mesh draws (hk_draw_mesh_g17p()). One
    * libagx_g17p_patch_mesh_skip launch patches them all before any other
    * pre-graphics work or stream end. */
   struct {
      struct agx_ptr jobs;
      uint32_t count;
      uint32_t capacity;
   } g17p_mesh_skip_pending;

   /* A query copy or reset was recorded into this stream. */
   bool query_access;

   /* Host-qcopy metadata: whether any vkCmdCopyQueryPoolResults in this stream
    * wrote to a GPU-readable or potentially memory-aliased destination buffer,
    * and the device qcopy_alias_gen snapshot when not. */
   bool query_copy_dst_gpu_readable;
   bool query_copy_alias_gen_valid;
   uint32_t query_copy_alias_gen;

   /* Host-qcopy WAW/RAW tracking: true if this stream recorded a transfer/query
    * access to a potential host-qcopy destination whose exact VA range could
    * not be recorded in qcopy_dst_writes. */
   bool qcopy_dst_write_untracked;

   /* Set if appending to ts_qresets hit OOM, disqualifying stream-level host
    * timestamp reset elision for this control stream. */
   bool ts_qreset_overflow;

   /* Set if hk_sync_host_flush() absorbed a GPU->HOST visibility flush into
    * this control stream, disqualifying host-side stream stripping/elision. */
   bool has_host_flush;

   /* Query words in kernel-bound timestamp buffers this stream reads or
    * writes (struct hk_query_access_range, stored in query_access_ranges at
    * the tail): copies, resets, availability stores, acceleration-structure
    * properties and timestamp copies. These decide
    * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS (hk_query_stamps_conflict());
    * query_access above does not. untracked: a word could not be recorded,
    * so the flag is omitted. */
   bool query_access_untracked;

   /* The stream ends with a strong, memory-scoped flush
    * (DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION).
    */
   bool visible_completion;

   /* Statistics */
   struct {
      uint32_t calls, cmds, flushes, merged;
      uint64_t query_copy_dispatches, query_copy_queries, query_copy_counters;
      uint64_t query_reset_dispatches, query_reset_queries, query_reset_flushes;
      uint32_t robust_index_draws, robust_index_dispatches,
         robust_index_batches;
   } stats;

   /* Frame anatomy profiler only: the first fragment programs this stream
    * draws with and their draw counts; later programs are only counted.
    * Zero unless HK_FRAME_ANATOMY is set. */
   struct {
      const struct hk_shader *fs;
      uint32_t draws;
      /* Compute streams: total threads and workgroups of the direct
       * dispatches, and how many were indirect. */
      uint64_t threads, groups;
      uint32_t indirect;
   } anatomy_fs[HK_FA_FS_MAX];
   uint32_t anatomy_fs_other;

   /* Likewise for the hardware vertex programs. */
   struct {
      const struct hk_shader *vs;
      uint32_t draws;
   } anatomy_vs[HK_FA_FS_MAX];
   uint32_t anatomy_vs_other;

   /* Frame anatomy profiler only: driver-internal (precompiled) kernels this
    * stream dispatches, with counts and total threads (UINT64_MAX once any
    * dispatch is indirect). */
   struct {
      uint16_t program;
      uint16_t dispatches;
      uint64_t threads;
   } anatomy_precomp[HK_FA_FS_MAX];
   uint32_t anatomy_precomp_other;

   /* Frame anatomy profiler only: the API pipeline barriers recorded between
    * the previous stream's creation and this one's (count, and the union of
    * their source and destination stage masks). */
   uint32_t anatomy_api_barriers;
   uint16_t anatomy_api_mem, anatomy_api_buf, anatomy_api_img;
   /* Frame anatomy profiler only: draws that republished render state,
    * vertex-program state updates and how many named a program other than
    * the stream's previous one, and PPP state records emitted. */
   uint32_t anatomy_republish, anatomy_vdm, anatomy_vdm_new, anatomy_ppp;
   /* Frame anatomy profiler only: remaining robust-index software rewrite
    * triggers by reason (enum hk_robust_index_reason). */
   uint32_t anatomy_ridx[HK_ROBUST_IDX_REASON_COUNT];
   /* Colour attachments whose load the first draw made unnecessary. */
   uint8_t anatomy_covered;
   /* Optional alternative to cr.bg.main, selected separately on each submit. */
   struct hk_cover_draw cover_draw;
   const char *anatomy_cover_miss;
   /* Frame anatomy profiler only, M5: draws by the latched fragment pass type
    * (opaque, translucent, punch-through, translucent punch-through), and
    * draws with triangle merging disabled, with depth writes, and with a
    * depth mode other than UNCHANGED (shader depth or side effects). */
   uint32_t anatomy_pass[4], anatomy_nomerge, anatomy_zwrite, anatomy_late_z;
   /* Frame anatomy profiler only: the render area of a pass that does not
    * cover its whole framebuffer (zero extent otherwise). */
   VkRect2D anatomy_area;
   uint64_t anatomy_last_program;
   uint64_t anatomy_api_src, anatomy_api_dst;
   uint64_t anatomy_api_src_access, anatomy_api_dst_access;

   /* Frame anatomy profiler only, M5 RT phase counts: TraceRays launches
    * (excluding template captures), inline M5 ray-query compute dispatches,
    * and M5 AS build / update dispatches. */
   uint32_t anatomy_m5_rt_trace_rays;
   uint32_t anatomy_m5_rt_inline_rq;
   uint32_t anatomy_m5_as_build;
   uint32_t anatomy_m5_as_update;

   /* Timestamp writes: the start of the command (compute start, render
    * vertex start) and its end (compute end, render fragment end). The
    * kernel writes both from the firmware's native pass record.
    *
    * vtx_end, render only: the vertex end, for a command buffer's leading
    * top-of-pipe timestamp (hk_sync_write_timestamp()). Like every end stamp
    * it is latched after the command's barriers resolve, here those of the
    * vertex half.
    */
   struct {
      struct agx_timestamp_req start;
      struct agx_timestamp_req end;
      struct agx_timestamp_req vtx_end;
      /* Host-published end-timestamp aliases: additional timestamp queries
       * sharing this stream's end completion timestamp without emitting extra
       * empty CDM carriers. Overflow beyond inline storage lives in
       * timestamp_end_aliases below. */
#define HK_CS_TS_END_ALIASES_INLINE 8u
      struct agx_timestamp_req end_aliases_inline[HK_CS_TS_END_ALIASES_INLINE];
      uint8_t end_alias_inline_count;
   } timestamp;

   /* G17P and M5: timestamp.start came from a leading TOP_OF_PIPE write on a
    * chip whose start stamps latch before barriers resolve. Submission either
    * keeps it on this command or moves it to a preceding end-stamp carrier. */
   bool unordered_start_ts;

   /* Render only: occlusion availability slots written by the kernel at
    * retirement, indexed vertex start, vertex end, fragment start, fragment
    * end. Slots 0, 1 and 3 are only used when timestamp.start, vtx_end and
    * end are not. */
   struct agx_timestamp_req oq_stamp[4];

   /* G17P query commands observe timestamp writes from earlier streams.
    * Firmware start timestamps reach query memory only at retirement, so a
    * producer cannot be merged across this consumer boundary.
    */
   bool g17p_timestamp_query;

   /* Recorded dependencies, see hk_sync.h. */
   struct hk_sync_stream sync;

   /* ---- Section 2: graphics-only state, zeroed only for VDM streams ---- */
   struct agx_tilebuffer_layout tib;
   struct drm_asahi_render_program tile_resources;
   struct drm_asahi_g18_render_resources g18_render_resources;
   /* This stream begins a pass that loads a depth layer which may hold one
    * value (struct hk_zclear_pass). Render streams only. */
   struct hk_zclear_pass zclear;

   /* Per-render-stream memo of hoisted AGX3 vertex preamble outputs already
    * computed by a PREGFX dispatch for a given (vertex shader, root VA). */
   struct {
      const struct hk_shader *vs;
      uint64_t root;
      uint64_t out_va;
   } preamble_hoist[4];
   uint8_t preamble_hoist_next;

   /* Bottom-right corner of the render area, or 0 where it is not known (a
    * secondary command buffer continuing a render pass). Tiles past it hold
    * nothing the render may change, so the render need not visit them. */
   uint32_t area_x1, area_y1;

   uint64_t uploaded_scissor, uploaded_zbias;
   uint32_t uploaded_scissor_size, uploaded_zbias_size;

   /* Classic/HAL200 submit-time render-pack scissor/depth-bias table rebase
    * currently written into dbias_scissor_sites, and host-OOM latch. */
   uint16_t rpack_scissor_off, rpack_dbias_off;
   bool dbias_scissor_sites_oom;

   /* G17P: the last uploaded draw-state selector record and the scissor /
    * depth-bias array sizes and viewport count it selects for. */
   struct {
      uint32_t offset;
      uint32_t scissor_size, depth_bias_size;
      uint8_t viewport_count;
   } g17p_draw_state;

   /* Native AGX3: the last complete bind tail published into this VDM stream.
    * On HAL200 every record in that tail latches independently in PPP state,
    * so a subsequent draw whose only changed tail inputs are the fragment
    * program and/or cull/front-face mode can elide the tail (0 bytes) or emit
    * standalone 8-byte PPP_STATE_UPDATE records for the 28-byte FS and/or
    * 8-byte CULL records. */
   struct {
      uint64_t fs_program;
      uint32_t state_compact;
      uint32_t cull_word;
      uint32_t scissor_size, depth_bias_size;
      uint32_t stencil_masks;
      uint16_t stencil_ref;
      uint8_t viewport_count;
      bool depth_bias_enable;
      bool valid;
   } g17p_bind_tail;

   /* We can only set ppp_multisamplectl once per batch. has_sample_locations
    * tracks if we've committed to a set of sample locations yet. vk_meta
    * operations do not set has_sample_locations since they don't care and it
    * would interfere with the app-provided samples.
    *
    */
   bool has_sample_locations;
   uint64_t ppp_multisamplectl;

   struct hk_render_registers cr;

   /* The restart index last emitted to this stream, valid once
    * restart_index_set. VK_EXT_primitive_restart_index makes every value,
    * zero included, a legal custom index, so no value can mean "unset".
    * This is used in place of dirty tracking, because dirty tracking
    * restart indices is complicated and just checking the saved value is cheap.
    */
   uint32_t restart_index;
   bool restart_index_set;

   /* M5: ordered execution-chaining and visibility-promoting barrier edges
    * recorded between passes merged into this render stream. */
   struct hk_pass_merge_chain m5_chain;

   /* ---- Section 3: guarded tail payloads, never bulk-zeroed on create ---- */
   /* Fields of the M5 HAL300 graphics core this stream last emitted, and the
    * records they packed to. Guarded by m5_ppp_emitted_valid above. */
   struct agx_ppp_hal300_graphics_fields m5_ppp_emitted;
   struct agx_ppp_hal300_graphics_core m5_ppp_emitted_state;

   /* The last render resource key or full mesh record, guarded by
    * m5_render_resources_last_size above. */
   uint8_t m5_render_resources_last[3 * sizeof(struct drm_asahi_render_program_v2)];

   /* Full (unelided) tile programs saved before hk_g17p_elide_untouched_color();
    * guarded by render_pack_has_full_programs above. */
   struct hk_bg_eot render_pack_full_bg_main;
   struct hk_bg_eot render_pack_full_eot_main;
   struct hk_bg_eot render_pack_full_eot_partial;

   /* Full (unelided) ZLS control and depth/stencil descriptors saved before
    * hk_g17p_zls_elide() zeroes untouched planes; guarded by
    * render_pack_zls_elided_aspects above. */
   struct agx_zls_control_packed render_pack_full_zls_control;
   struct hk_render_depth_state render_pack_full_depth;
   struct hk_render_stencil_state render_pack_full_stencil;

   /* Native AGX3 inline occlusion availability records; guarded by
    * oq_pending_count above. */
   struct hk_oq_pending {
      uint64_t avail_addr;
      uint32_t handle;
      uint32_t offset_B;
      uint8_t avail_size;
   } oq_pending[3];

   /* Last VDM vertex-state or mesh-state record emitted into this VDM stream;
    * guarded by agx3_vdm_vs_emitted_valid / agx2_vdm_vs_emitted_valid above. */
   uint8_t agx3_vdm_vs_emitted[MAX2(AGX_VDM_STATE_UPDATE_LENGTH,
                                    AGX_VDM_MESH_STATE_LENGTH)];
   uint32_t agx2_vdm_vs_emitted[6];

   /* Snapshot of the writable image ranges for this exact VDM command. Render
    * state may change before queue submission, so the synthetic fragment
    * attachment command must travel with the control stream it describes. */
   struct hk_drm_attachment_set fragment_attachments;

   /* Writable destinations known while recording meta compute dispatches. */
   struct hk_drm_attachment_set compute_attachments;

   /* ---- Section 4: recycled dynarrays, preserved across pool reuse ---- */
   /* Native private-memory profiles for every dispatch in this stream. */
   struct util_dynarray compute_resources;
   struct util_dynarray render_resources;
   /* Immediate writes, type libagx_imm_write. Implies CDM. */
   struct util_dynarray imm_writes;
   /* Bound query-pool byte ranges written by imm_writes above. */
   struct util_dynarray imm_write_query_ranges;
   /* Native AGX3 deferred occlusion availability stamps. Implies CDM. */
   struct util_dynarray oq_stamps;
   /* Overflow inline occlusion availability records beyond oq_pending[3]. */
   struct util_dynarray oq_pending_extra;
   /* Query words in kernel-bound timestamp buffers this stream accesses. */
   struct util_dynarray query_access_ranges;
   /* Host-CPU async query copy descriptors (struct hk_host_qcopy_op) recorded
    * for eligible TIMESTAMP copies into private host-coherent TRANSFER_DST
    * buffers. */
   struct util_dynarray host_qcopies;
   /* Host-CPU timestamp query reset descriptors (struct hk_ts_query_reset)
    * recorded for VK_QUERY_TYPE_TIMESTAMP vkCmdResetQueryPool calls in this
    * CDM stream (unlimited count; zero allocation on non-reset streams). */
   struct util_dynarray ts_qresets;
   /* Overflow host-published end-timestamp aliases (struct agx_timestamp_req)
    * beyond timestamp.end_aliases_inline[]. */
   struct util_dynarray timestamp_end_aliases;
   /* Exact VA ranges [lo, hi) (struct hk_qcopy_dst_write) written to private
    * host-visible coherent buffers (qcopy_dst_mem != NULL) or accessed (read
    * or written) via raw-address transfer wrappers, used for exact WAW/RAW
    * hazard checks against in-flight host-CPU async query copies without
    * failing closed on ordinary VRAM transfers. */
   struct util_dynarray qcopy_dst_writes;
   /* G17P uncoupled indirect compute launches queued after their helpers. */
   struct util_dynarray pending_indirect;
   struct util_dynarray scissor, depth_bias;
   /* Classic/HAL200 DEPTH_BIAS_SCISSOR PPP word sites for submit-time table
    * merging in hk_render_pack_runs(). */
   struct util_dynarray dbias_scissor_sites;
};

struct hk_qcopy_dst_write {
   uint64_t lo;
   uint64_t hi;
};

#define HK_QCOPY_DST_WRITES_MAX 256u

static inline void
hk_cs_note_qcopy_dst_write(struct hk_cs *cs, uint64_t addr, uint64_t size)
{
   if (!cs || !size || cs->qcopy_dst_write_untracked)
      return;

   const uint64_t hi = addr + size < addr ? UINT64_MAX : addr + size;
   if (!cs->qcopy_dst_writes.data)
      cs->qcopy_dst_writes = UTIL_DYNARRAY_INIT;

   struct hk_qcopy_dst_write *entries = cs->qcopy_dst_writes.data;
   const unsigned n = util_dynarray_num_elements(
      &cs->qcopy_dst_writes, struct hk_qcopy_dst_write);
   uint64_t new_lo = addr;
   uint64_t new_hi = hi;
   unsigned dst_idx = 0;
   bool merged = false;
   for (unsigned i = 0; i < n; ++i) {
      if (new_lo <= entries[i].hi && entries[i].lo <= new_hi) {
         new_lo = MIN2(new_lo, entries[i].lo);
         new_hi = MAX2(new_hi, entries[i].hi);
         merged = true;
      } else {
         if (dst_idx != i)
            entries[dst_idx] = entries[i];
         dst_idx++;
      }
   }
   if (merged) {
      entries[dst_idx++] =
         (struct hk_qcopy_dst_write){.lo = new_lo, .hi = new_hi};
      cs->qcopy_dst_writes.size = dst_idx * sizeof(*entries);
      return;
   }

   if (n >= HK_QCOPY_DST_WRITES_MAX) {
      cs->qcopy_dst_write_untracked = true;
      util_dynarray_clear(&cs->qcopy_dst_writes);
      return;
   }

   struct hk_qcopy_dst_write *slot = util_dynarray_grow(
      &cs->qcopy_dst_writes, struct hk_qcopy_dst_write, 1);
   if (!slot) {
      cs->qcopy_dst_write_untracked = true;
      util_dynarray_clear(&cs->qcopy_dst_writes);
      return;
   }
   *slot = (struct hk_qcopy_dst_write){.lo = addr, .hi = hi};
}

/* Descriptor for a single host-published end-timestamp alias fanout executed by
 * the queue's host worker after the kernel publishes src_offset_B. BOs are
 * referenced only when enqueued on a queue worker at submit time. */
struct hk_host_ts_alias_op {
   struct agx_bo *src_bo;
   const void *src_map;
   uint32_t src_handle;
   uint32_t src_offset_B;
   struct agx_bo *dst_bo;
   void *dst_map;
   uint32_t dst_handle;
   uint32_t dst_offset_B;
};

static inline bool
hk_timestamp_req_host_aliasable(const struct agx_timestamp_req *req)
{
   return req && req->handle != 0 && !req->event && req->pool_bo != NULL &&
          req->pool_map != NULL &&
          (((uintptr_t)req->pool_map | req->offset_B) &
           (alignof(uint64_t) - 1u)) == 0;
}

static inline unsigned
hk_cs_end_alias_count(const struct hk_cs *cs)
{
   if (!cs)
      return 0;
   const unsigned overflow =
      cs->timestamp_end_aliases.data
         ? util_dynarray_num_elements(&cs->timestamp_end_aliases,
                                      struct agx_timestamp_req)
         : 0;
   return (unsigned)cs->timestamp.end_alias_inline_count + overflow;
}

static inline const struct agx_timestamp_req *
hk_cs_end_alias_get(const struct hk_cs *cs, unsigned idx)
{
   assert(cs && idx < hk_cs_end_alias_count(cs));
   if (idx < cs->timestamp.end_alias_inline_count)
      return &cs->timestamp.end_aliases_inline[idx];
   const struct agx_timestamp_req *ov = cs->timestamp_end_aliases.data;
   return &ov[idx - cs->timestamp.end_alias_inline_count];
}

static inline void
hk_cs_end_aliases_clear(struct hk_cs *cs)
{
   if (!cs)
      return;
   cs->timestamp.end_alias_inline_count = 0;
   if (cs->timestamp_end_aliases.data)
      util_dynarray_clear(&cs->timestamp_end_aliases);
}

static inline bool
hk_cs_end_alias_add(struct hk_cs *cs, struct agx_timestamp_req req)
{
   if (!cs || !req.handle || req.event)
      return false;
   if (cs->timestamp.end.handle == req.handle &&
       cs->timestamp.end.offset_B == req.offset_B)
      return true;
   const unsigned count = hk_cs_end_alias_count(cs);
   for (unsigned i = 0; i < count; ++i) {
      const struct agx_timestamp_req *e = hk_cs_end_alias_get(cs, i);
      if (e->handle == req.handle && e->offset_B == req.offset_B)
         return true;
   }
   if (cs->timestamp.end_alias_inline_count < HK_CS_TS_END_ALIASES_INLINE) {
      cs->timestamp.end_aliases_inline[cs->timestamp.end_alias_inline_count++] =
         req;
      return true;
   }
   if (!cs->timestamp_end_aliases.data)
      cs->timestamp_end_aliases = UTIL_DYNARRAY_INIT;
   struct agx_timestamp_req *slot = util_dynarray_grow(
      &cs->timestamp_end_aliases, struct agx_timestamp_req, 1);
   if (!slot)
      return false;
   *slot = req;
   return true;
}

static inline bool
hk_cs_end_aliases_copy(struct hk_cs *dst, const struct hk_cs *src)
{
   if (!dst || !src)
      return false;
   const unsigned count = hk_cs_end_alias_count(src);
   for (unsigned i = 0; i < count; ++i) {
      if (!hk_cs_end_alias_add(dst, *hk_cs_end_alias_get(src, i)))
         return false;
   }
   return true;
}

/* Descriptor for a single vkCmdCopyQueryPoolResults call eligible for host-CPU
 * async execution. BOs are referenced only when enqueued on a queue worker at
 * submit time (never held across command buffer lifetime). */
struct hk_host_qcopy_op {
   struct agx_bo *pool_bo;
   const void *pool_map;
   uint64_t pool_offset;
   uint64_t pool_stride;
   uint32_t pool_handle;
   uint32_t first_query;
   uint32_t query_count;
   VkQueryResultFlags flags;
   struct agx_bo *dst_bo;
   void *dst_map;
   uint64_t dst_stride;
   uint64_t dst_va;
   uint64_t dst_size;
};

/* Whether every command recorded into cs is a host-copyable query copy op,
 * ignoring device alias generation (used during recording/merging). */
static inline bool
hk_cs_has_only_host_qcopies(const struct hk_cs *cs)
{
   if (!cs || cs->type != HK_CS_CDM || !cs->query_access ||
       cs->query_reset_pending || cs->has_host_flush || cs->stats.calls != 0 ||
       cs->stats.cmds == 0 ||
       cs->stats.query_copy_dispatches != cs->stats.cmds ||
       cs->timestamp.start.handle || cs->timestamp.end.handle ||
       cs->timestamp.vtx_end.handle || cs->imm_writes.size ||
       cs->gen1_native_rq || cs->m5_native_rq || cs->as_build ||
       cs->uses_global_atomics || cs->g18_dispatch_sealed ||
       cs->query_copy_dst_gpu_readable || !cs->query_copy_alias_gen_valid)
      return false;

   const unsigned n_ops =
      util_dynarray_num_elements(&cs->host_qcopies, struct hk_host_qcopy_op);
   return n_ops > 0 && n_ops == cs->stats.cmds;
}

/* Whether cs is a pure host-CPU query copy stream whose destination buffer
 * has not been aliased since recording (checked at submit time). */
static inline bool
hk_cs_is_pure_host_qcopy(const struct hk_cs *cs, uint32_t current_alias_gen)
{
   return hk_cs_has_only_host_qcopies(cs) &&
          cs->query_copy_alias_gen == current_alias_gen;
}

/* The size distinguishes the ordinary draw key from a complete mesh tuple.
 * On stream reuse it is zero even if the previous bytes are still present.
 */
static inline bool
hk_m5_update_render_resource_key(struct hk_cs *cs, const void *key, size_t size)
{
   assert(size <= sizeof(cs->m5_render_resources_last));
   if (cs->m5_render_resources_last_size == size &&
       !memcmp(cs->m5_render_resources_last, key, size))
      return true;

   memcpy(cs->m5_render_resources_last, key, size);
   cs->m5_render_resources_last_size = size;
   return false;
}

static inline bool
hk_m5_repeated_draw_resources(struct hk_cs *cs, bool v2, uint32_t vertex,
                              uint32_t secondary, uint32_t fragment)
{
   /* These are all the varying fields of the two non-mesh records, plus
    * their layout. Keep this in sync with hk_m5_note_render_resources_slow.
    */
   const uint32_t key[] = {
      vertex, secondary, fragment, cs->tile_resources.threadgroup_bytes,
      cs->tile_resources.imageblock_bytes, cs->tile_resources.multisample_bytes,
      v2,
   };
   static_assert(sizeof(key) < 3 * sizeof(struct drm_asahi_render_program_v2),
                 "draw keys and mesh records must differ in size");
   return hk_m5_update_render_resource_key(cs, key, sizeof(key));
}

struct hk_g17p_pending_indirect {
   struct agx3_compute_program launch;
   uint64_t geometry_va;
   bool can_overlap;
};

static inline unsigned
hk_sync_sq(const struct hk_cs *cs)
{
   return cs->type == HK_CS_VDM ? HK_SYNC_VDM : HK_SYNC_CDM;
}

/* The later of two streams in list order; NULL is earlier than anything. */
static inline struct hk_cs *
hk_sync_later(struct hk_cs *a, struct hk_cs *b)
{
   if (!a)
      return b;
   if (!b)
      return a;
   if (b->sync.seq != a->sync.seq)
      return b->sync.seq > a->sync.seq ? b : a;
   return b->sync.pre_seq > a->sync.pre_seq ? b : a;
}

/* Whether cs is a finalized CDM stream containing exclusively GPU query-reset
 * launches (libagx_reset_query_struct). Such streams touch only driver-internal
 * query pool and occlusion-query storage, never user-bound or host-aliased
 * device memory. */
static inline bool
hk_cs_is_pure_query_reset(const struct hk_cs *cs)
{
   return cs->type == HK_CS_CDM && cs->query_access &&
          !cs->query_reset_pending && !cs->pre_gfx_writes_preamble &&
          cs->stats.calls == 0 && cs->stats.cmds > 0 &&
          cs->stats.query_reset_dispatches == cs->stats.cmds &&
          cs->stats.query_reset_queries > 0;
}

/* Whether cs is a bare CDM timestamp carrier: a timestamp-only CDM command
 * with no dispatches, flushes, immediate writes, query accesses, start
 * timestamp, or VkEvent signal. On single-channel CDM queues with exact
 * priors, such a carrier can be absorbed onto the free end-timestamp slot of
 * the immediately preceding CDM command when that command already covers the
 * carrier's VDM dependency. */
static inline bool
hk_cs_is_bare_cdm_stamp_carrier_allow_aliases(const struct hk_cs *cs)
{
   return cs->type == HK_CS_CDM &&
          cs->stats.cmds == 0 &&
          cs->stats.flushes == 0 &&
          cs->imm_writes.size == 0 &&
          !cs->query_access &&
          !cs->query_access_untracked &&
          cs->query_access_ranges.size == 0 &&
          !cs->imm_write_query_untracked &&
          cs->imm_write_query_ranges.size == 0 &&
          !cs->query_reset_pending &&
          !cs->timestamp.start.handle &&
          cs->timestamp.end.handle != 0 &&
          !cs->timestamp.end.event &&
          !cs->gen1_native_rq &&
          !cs->m5_native_rq &&
          !cs->as_build &&
          !cs->scratch.cs.main &&
          !cs->scratch.cs.preamble &&
          !cs->uses_sampler_heap &&
          !cs->visible_completion &&
          !cs->cdm_barrier_split &&
          !cs->g17p_storage_no_merge &&
          !cs->g18_dispatch_sealed &&
          cs->compute_attachments.count == 0 &&
          cs->compute_resources.size == 0 &&
          (cs->sync.kind & ~HK_SYNC_GFX_MEM) == HK_SYNC_STAMP;
}

static inline bool
hk_cs_is_bare_cdm_stamp_carrier(const struct hk_cs *cs)
{
   return hk_cs_is_bare_cdm_stamp_carrier_allow_aliases(cs) &&
          hk_cs_end_alias_count(cs) == 0;
}

/* Whether the vertex program of a draw is published as an AGX3 VDM State
 * Update (hk_agx3_publish_vertex_state()): the record
 * agx_vdm_state_update_supported() admits. */
static inline bool
hk_agx3_vertex_state(enum agx_chip chip)
{
   return agx_chip_has_record(chip, AGX_RECORD_VDM_STATE);
}

/* Whether hk_agx3_publish_vertex_state() appends the native bind tail
 * (hk_g17p_emit_native_bind_tail()) after the VDM State Update: the native
 * AGX3 path. */
static inline bool
hk_vertex_state_has_bind_tail(enum agx_chip chip)
{
   return agx_chip_native_agx3(chip);
}

/* The bind-tail result of a draw that published its vertex state with
 * hk_agx3_publish_vertex_state(). Every flush that publishes vertex state
 * reports this, so none drops an emitted tail. */
static inline bool
hk_vertex_state_bind_tail(enum agx_chip chip, bool tail_emitted)
{
   return hk_vertex_state_has_bind_tail(chip) && tail_emitted;
}

/* Whether a draw that changes only root descriptors may take the root-only
 * flush of hk_flush_dynamic_state(): the stream has latched a HAL300 graphics
 * core (hk_flush_ppp_state()), so a new fragment program needs only its
 * program record, and the vertex program is published as an AGX3 VDM State
 * Update with no bind tail. A chip whose publication appends a tail takes
 * hk_flush_dynamic_state_slow(), which also republishes the PPP state the
 * tail belongs to. */
static inline bool
hk_root_only_flush_supported(enum agx_chip chip, const struct hk_cs *cs)
{
   return cs->m5_ppp_emitted_valid && hk_agx3_vertex_state(chip) &&
          !hk_vertex_state_has_bind_tail(chip);
}

void hk_cmd_buffer_mark_stream_linked_gpu(struct hk_cmd_buffer *cmd,
                                          uint64_t gpu);

void hk_g17p_queue_mesh_skip_link(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  const uint8_t *patch_cpu,
                                  uint64_t patch_addr, uint64_t grid,
                                  uint64_t count_address, uint64_t pred_addr,
                                  uint32_t draw_id, uint32_t inverted);

void *hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                                 uint64_t target, bool vdm);

static inline void hk_cmd_buffer_move_alias_sites(struct hk_cmd_buffer *cmd,
                                                  const void *from,
                                                  const void *from_end,
                                                  uint8_t *to, size_t skip);

/* As hk_cmd_buffer_move_alias_sites(), for the AGX2 sparse patch sites. */
void hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd,
                                     const void *from, const void *from_end,
                                     uint8_t *to, size_t skip);

/* As hk_cmd_buffer_move_alias_sites(), for late-desc lazy-twin CDM sites. */
static inline void hk_cmd_buffer_retarget_lazy_twin_sites(
   struct hk_cmd_buffer *cmd, const struct hk_cs *from_cs, struct hk_cs *to_cs);
static inline void hk_cmd_buffer_move_lazy_twin_sites(
   struct hk_cmd_buffer *cmd, const struct hk_cs *from_cs, struct hk_cs *to_cs,
   const void *from, const void *from_end, uint8_t *to, size_t skip);

/*
 * Helper to merge two compute control streams, concatenating the second control
 * stream, up to b_current, to the first one. Must sync with hk_cs.
 *
 * Submit packing (hk_pack_runs()) merges streams of other command buffers
 * into a submission-owned stream, stopping before their terminate; it only
 * merges inline, so the link path, which allocates from a's command buffer,
 * is never taken for it.
 */
/* Chunked linear arena for hk_compute_pair_dispatch records owned by a
 * command buffer. Fixed-size chunks keep cs->compute_pair pointers stable
 * across growth; normal resets rewind and retain the first chunk warm, while
 * RELEASE_RESOURCES_BIT and command-buffer destruction free all chunks. */
#define HK_COMPUTE_PAIR_ARENA_CHUNK_SLOTS 16u

struct hk_compute_pair_arena_chunk {
   struct hk_compute_pair_arena_chunk *next;
   uint32_t used;
   struct hk_compute_pair_dispatch entries[HK_COMPUTE_PAIR_ARENA_CHUNK_SLOTS];
};

struct hk_compute_pair_arena {
   struct hk_compute_pair_arena_chunk *head;
   struct hk_compute_pair_arena_chunk *current;
};

static inline struct hk_compute_pair_dispatch *
hk_compute_pair_arena_alloc(struct hk_compute_pair_arena *arena)
{
   if (!arena)
      return NULL;

   struct hk_compute_pair_arena_chunk *chunk = arena->current;
   if (!chunk || chunk->used >= HK_COMPUTE_PAIR_ARENA_CHUNK_SLOTS) {
      struct hk_compute_pair_arena_chunk *next = malloc(sizeof(*next));
      if (!next)
         return NULL;
      next->next = NULL;
      next->used = 0;
      if (chunk)
         chunk->next = next;
      else
         arena->head = next;
      arena->current = next;
      chunk = next;
   }

   return &chunk->entries[chunk->used++];
}

static inline void
hk_compute_pair_arena_reset(struct hk_compute_pair_arena *arena,
                            bool release_all)
{
   if (!arena || !arena->head)
      return;

   struct hk_compute_pair_arena_chunk *chunk;
   if (release_all) {
      chunk = arena->head;
      arena->head = NULL;
      arena->current = NULL;
   } else {
      chunk = arena->head->next;
      arena->head->next = NULL;
      arena->head->used = 0;
      arena->current = arena->head;
   }

   while (chunk) {
      struct hk_compute_pair_arena_chunk *next = chunk->next;
      free(chunk);
      chunk = next;
   }
}

static inline void
hk_compute_pair_arena_reclaim_last(struct hk_cmd_buffer *cmd,
                                   const struct hk_compute_pair_dispatch *record);

static inline void
hk_cs_invalidate_compute_pair(struct hk_cs *cs)
{
   if (!cs || !cs->compute_pair)
      return;
   hk_compute_pair_producer_unref(cs->compute_pair->producer);
   if (cs->cmd)
      hk_compute_pair_arena_reclaim_last(cs->cmd, cs->compute_pair);
   cs->compute_pair = NULL;
}

/* G18G: most dependent compute launches that share one CDM stream (one
 * submit, one fence; hk_dispatch_g17g_native(), merge_control_streams(),
 * hk_pack_runs()).
 *
 * 64 is where decode throughput stops rising, measured on one G18G with
 * llama-bench (7B Q4_0, -fa off -p 0 -n 32 -r 3) in 07a390b08a9: 1.83
 * (batch 8), 2.76 (16), 3.14 (32), 3.44 (64), 3.43 (128) and 3.40 (256)
 * tokens per second, with identical generated text and no G18 failure
 * lines. Prefill (pp512, pp2048 at -ub 512 and 2048) does not regress at
 * 64. The earlier ceiling of 8 (ba6b26abb75) came from a firmware stall
 * above 9 launches per stream on large flat grids (G18_RECOVERY_PB
 * restart loop -> G18_APP_JOB_FAILED EIO); it did not reproduce at batch
 * 10 to 256 on decode or at 64 on prefill, but its cause is not known.
 */
#define HK_G18_BATCH_LAUNCHES 64u

/* The stream must stay under the kernel's g18_compute_stream_max (64 KiB
 * with the G18 admission patch), which ba6b26abb75 put at 1400 launches. */
static_assert(HK_G18_BATCH_LAUNCHES <= 1400u,
              "G18G CDM stream exceeds the kernel's stream size limit");

/* Combine G18G compute resource requirements across launches in one stream:
 * take the running maximum of every scalar field and keep the local_size of
 * the launch with the largest x*y*z workgroup product (a per-axis max could
 * exceed the 1024-thread validator bound). */
static inline void
hk_g18_merge_compute_resources(struct drm_asahi_g18_compute_resources *dst,
                               const struct drm_asahi_g18_compute_resources *src)
{
   if (!src->version)
      return;
   if (!dst->version) {
      *dst = *src;
      return;
   }

   const uint64_t dst_prod =
      (uint64_t)dst->local_size[0] * dst->local_size[1] * dst->local_size[2];
   const uint64_t src_prod =
      (uint64_t)src->local_size[0] * src->local_size[1] * src->local_size[2];
   dst->version = MAX2(dst->version, src->version);
   dst->flags |= src->flags;
   dst->registers_16 = MAX2(dst->registers_16, src->registers_16);
   dst->scratch_bytes = MAX2(dst->scratch_bytes, src->scratch_bytes);
   dst->spectpr_scratch_bytes =
      MAX2(dst->spectpr_scratch_bytes, src->spectpr_scratch_bytes);
   dst->staging_16 = MAX2(dst->staging_16, src->staging_16);
   dst->constant_registers_16 =
      MAX2(dst->constant_registers_16, src->constant_registers_16);
   dst->constant_scratch_bytes =
      MAX2(dst->constant_scratch_bytes, src->constant_scratch_bytes);
   dst->constant_staging_16 =
      MAX2(dst->constant_staging_16, src->constant_staging_16);
   dst->local_bytes = MAX2(dst->local_bytes, src->local_bytes);
   dst->imageblock_stride = MAX2(dst->imageblock_stride, src->imageblock_stride);
   dst->variable_shared_bytes =
      MAX2(dst->variable_shared_bytes, src->variable_shared_bytes);
   if (src_prod >= dst_prod) {
      dst->local_size[0] = src->local_size[0];
      dst->local_size[1] = src->local_size[1];
      dst->local_size[2] = src->local_size[2];
   }
}

static inline void
hk_g18_note_render_stage_resources(struct drm_asahi_g18_render_resources *dst,
                                   bool fragment, uint32_t registers_16,
                                   uint32_t scratch_bytes, uint32_t staging_16)
{
   dst->version = 1u;
   if (fragment) {
      dst->flags |= 2u;
      dst->fragment_registers_16 = MAX2(dst->fragment_registers_16, registers_16);
      dst->fragment_scratch_bytes =
         MAX2(dst->fragment_scratch_bytes, scratch_bytes);
      dst->fragment_staging_16 = MAX2(dst->fragment_staging_16, staging_16);
   } else {
      dst->flags |= 1u;
      dst->vertex_registers_16 = MAX2(dst->vertex_registers_16, registers_16);
      dst->vertex_scratch_bytes = MAX2(dst->vertex_scratch_bytes, scratch_bytes);
      dst->vertex_staging_16 = MAX2(dst->vertex_staging_16, staging_16);
   }
}

static inline void
hk_g18_merge_render_resources(struct drm_asahi_g18_render_resources *dst,
                              const struct drm_asahi_g18_render_resources *src)
{
   if (!src->version)
      return;
   if (!dst->version) {
      *dst = *src;
      return;
   }

   dst->version = MAX2(dst->version, src->version);
   dst->flags |= src->flags;
   dst->vertex_registers_16 =
      MAX2(dst->vertex_registers_16, src->vertex_registers_16);
   dst->vertex_scratch_bytes =
      MAX2(dst->vertex_scratch_bytes, src->vertex_scratch_bytes);
   dst->vertex_staging_16 = MAX2(dst->vertex_staging_16, src->vertex_staging_16);
   dst->fragment_registers_16 =
      MAX2(dst->fragment_registers_16, src->fragment_registers_16);
   dst->fragment_scratch_bytes =
      MAX2(dst->fragment_scratch_bytes, src->fragment_scratch_bytes);
   dst->fragment_staging_16 =
      MAX2(dst->fragment_staging_16, src->fragment_staging_16);
   for (unsigned i = 0; i < 4u; ++i) {
      dst->tile_registers_16[i] =
         MAX2(dst->tile_registers_16[i], src->tile_registers_16[i]);
      dst->tile_staging_16[i] =
         MAX2(dst->tile_staging_16[i], src->tile_staging_16[i]);
   }
}

static inline bool
hk_cs_merge_cdm_until(struct hk_cs *a, const struct hk_cs *b, void *b_current)
{
   assert(a->type == HK_CS_CDM && b->type == HK_CS_CDM);
   assert(!a->pending_indirect.size && !b->pending_indirect.size);
   hk_cs_invalidate_compute_pair(a);
   assert(!a->timestamp.end.handle);
   a->m5_matrix_ops |= b->m5_matrix_ops;

   const size_t b_size = (uint8_t *)b_current - (uint8_t *)b->start;
   const size_t remaining = (uint8_t *)a->end - (uint8_t *)a->current;
   const bool inline_b = !a->stream_linked && !b->stream_linked &&
                         hk_cs_space_fits(remaining, b_size,
                                          AGX_CDM_STREAM_LINK_LENGTH);

   if (inline_b) {
      uint8_t *dst = a->current;

      /* Two barriers with no launch between them is not a shape Apple's CDM
       * emitter produces, and the G17P stream oracle rejects it. Within one
       * stream hk_cdm_cache_flush() already strengthens the trailing record
       * in place; do the same across a concatenation. b's leading barrier is
       * the strong flush, so copying its word over a's trailing barrier is
       * exactly that upgrade -- no encoder needed, and it removes a record
       * rather than adding one. */
      const bool b_opens_with_barrier =
         b->leading_barrier_end &&
         (uint8_t *)b->leading_barrier_end ==
            (uint8_t *)b->start + AGX3_CDM_BARRIER_SIZE;
      const bool a_ends_with_barrier =
         ((uint8_t *)a->current == (uint8_t *)a->strong_flush_end ||
          (uint8_t *)a->current == (uint8_t *)a->weak_barrier_end) &&
         (uint8_t *)a->current - (uint8_t *)a->start >= AGX3_CDM_BARRIER_SIZE;
      const size_t b_skip = (b_opens_with_barrier && a_ends_with_barrier)
                               ? AGX3_CDM_BARRIER_SIZE
                               : 0;
      const bool a_memory = (uint8_t *)a->current == (uint8_t *)a->memory_flush_end;
      if (b_skip) {
         /* b's strong flush must not drop the memory scope a's trailing
          * record carried for the work before it. */
         uint32_t word = agx3_cmdstream_load_le32(b->start);
         if (a_memory)
            word |= agx3_cmdstream_load_le32(dst - AGX3_CDM_BARRIER_SIZE) &
                    (AGX3_CDM_BARRIER_FLUSH_MEMORY |
                     AGX3_CDM_BARRIER_WIDE_VISIBILITY);
         agx3_cmdstream_store_le32(dst - AGX3_CDM_BARRIER_SIZE, word);
      }

      memcpy(dst, (const uint8_t *)b->start + b_skip, b_size - b_skip);
      a->current = dst + (b_size - b_skip);
      /* b's patch sites are in the copy now. Submit packing copies other
       * command buffers' streams, whose sites stay with their recording. */
      if (b->alias_sites && a->cmd == b->cmd)
         hk_cmd_buffer_move_alias_sites(a->cmd, b->start, b_current, dst,
                                        b_skip);
      a->alias_pin =
         b->alias_pin && a->cmd == b->cmd
            ? dst + ((uint8_t *)b->alias_pin - (uint8_t *)b->start) - b_skip
         : a->current == dst ? a->alias_pin
                             : NULL;
      if (b->sparse_sites && a->cmd == b->cmd)
         hk_cmd_buffer_move_sparse_sites(a->cmd, b->start, b_current, dst,
                                         b_skip);
      if (b->lazy_twin_sites && a->cmd == b->cmd)
         hk_cmd_buffer_move_lazy_twin_sites(a->cmd, b, a, b->start, b_current,
                                            dst, b_skip);

      /* These markers point just past an emitted barrier. Preserve them in
       * the destination root so another adjacent merge still has an exact
       * view of the stream tail. A marker on the folded record maps onto the
       * trailing record that absorbed it. */
      a->strong_flush_end =
         b->strong_flush_end
            ? dst + ((uint8_t *)b->strong_flush_end - (uint8_t *)b->start) -
                 b_skip
            : NULL;
      a->weak_barrier_end =
         b->weak_barrier_end
            ? dst + ((uint8_t *)b->weak_barrier_end - (uint8_t *)b->start) -
                 b_skip
            : NULL;
      a->memory_flush_end =
         b->memory_flush_end
            ? dst + ((uint8_t *)b->memory_flush_end - (uint8_t *)b->start) -
                 b_skip
         : (a_memory && b_skip && a->current == dst) ? dst
                                                     : NULL;
      a->app_dispatch_end = NULL;
      a->overlap_precomp_end = NULL;
      a->pending_ssbo_barrier_end = NULL;
      a->pending_ssbo_image_flush = false;
      a->has_unflushed_xfer_write = false;
      a->pending_xfer_visibility_flush = false;
      a->pending_xfer_requires_global_store = false;
   } else {
      void *link_end =
         hk_cmd_buffer_emit_cs_jump(a->cmd, a->current, b->addr, false);
      const bool linked = link_end != a->current;
      a->current = b_current;
      a->end = b->end;
      a->chunk = b->chunk;
      a->stream_linked |= linked || b->stream_linked;
      a->chunk_only_linked = false;
      a->strong_flush_end = b->strong_flush_end;
      a->weak_barrier_end = b->weak_barrier_end;
      a->memory_flush_end = b->memory_flush_end;
      a->alias_pin = b->alias_pin;
      if (b->lazy_twin_sites && a->cmd == b->cmd)
         hk_cmd_buffer_retarget_lazy_twin_sites(a->cmd, b, a);
      a->app_dispatch_end = NULL;
      a->overlap_precomp_end = NULL;
      a->pending_ssbo_barrier_end = NULL;
      a->pending_ssbo_image_flush = false;
      a->has_unflushed_xfer_write = false;
      a->pending_xfer_visibility_flush = false;
      a->pending_xfer_requires_global_store = false;
   }

   a->alias_sites += b->alias_sites;
   a->sparse_sites += b->sparse_sites;
   a->lazy_twin_sites += b->lazy_twin_sites;
   a->uses_sampler_heap |= b->uses_sampler_heap;
   if (b->gen1_native_rq) {
      assert(!a->gen1_native_rq || a->gen1_native_rq_compact == b->gen1_native_rq_compact);
      if (!a->gen1_native_rq)
         a->gen1_native_rq_compact = b->gen1_native_rq_compact;
      else
         a->gen1_native_rq_compact &= b->gen1_native_rq_compact;
      a->gen1_native_rq = true;
   }
   a->m5_native_rq |= b->m5_native_rq;
   a->m5_max_workgroup_threads =
      MAX2(a->m5_max_workgroup_threads, b->m5_max_workgroup_threads);
   hk_g18_merge_compute_resources(&a->g18_compute_resources,
                                  &b->g18_compute_resources);
   a->as_build |= b->as_build;
   a->uses_global_atomics |= b->uses_global_atomics;
   a->pack_loops |= b->pack_loops;
   a->calls_stream |= b->calls_stream;
   /* Indirect launches can leave pack_dispatches unchanged. A merged
    * stream no longer has a single known grid for kernel placement. */
   if (b->sib_indirect || b->sib_threads)
      a->placement_ops = 0;
   a->pack_dispatches += b->pack_dispatches;
   a->pack_threads = b->pack_threads > UINT64_MAX - a->pack_threads
                        ? UINT64_MAX : a->pack_threads + b->pack_threads;
   a->pack_static_work =
      b->pack_static_work > UINT64_MAX - a->pack_static_work
         ? UINT64_MAX : a->pack_static_work + b->pack_static_work;
   a->scratch.cs.main |= b->scratch.cs.main;
   a->scratch.cs.preamble |= b->scratch.cs.preamble;

   /* Submission sees only the merged root. Keep the destinations recorded
    * by both streams without changing their inline/link batching policy. */
   for (unsigned i = 0; i < b->compute_attachments.count; ++i) {
      const struct drm_asahi_attachment *attachment =
         &b->compute_attachments.list[i];
      hk_drm_attachment_set_add(&a->compute_attachments,
                                attachment->pointer, attachment->size);
   }
   a->compute_attachments.complete &= b->compute_attachments.complete;

   /* The merged command ends where b ended. It starts where a started; a
    * start stamp b carried was a top-of-pipe write, which any earlier value
    * also satisfies. The caller refuses the merge when both have one. */
   assert(hk_cs_end_alias_count(a) == 0);
   a->timestamp.end = b->timestamp.end;
   bool aliases_ok = true;
   if (hk_cs_end_alias_count(b) > 0 && !hk_cs_end_aliases_copy(a, b))
      aliases_ok = false;
   if (!a->timestamp.start.handle) {
      a->timestamp.start = b->timestamp.start;
      a->unordered_start_ts = b->unordered_start_ts;
   }

   util_dynarray_foreach(&b->compute_resources,
                         const struct drm_asahi_compute_program, b_entry) {
      bool seen = false;
      util_dynarray_foreach(&a->compute_resources,
                            const struct drm_asahi_compute_program, a_entry) {
         if (!memcmp(a_entry, b_entry, sizeof(*b_entry))) {
            seen = true;
            break;
         }
      }
      if (!seen)
         util_dynarray_append(&a->compute_resources, *b_entry);
   }

   a->g17p_timestamp_query |= b->g17p_timestamp_query;

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.flushes += b->stats.flushes;
   a->stats.robust_index_draws += b->stats.robust_index_draws;
   a->stats.robust_index_dispatches += b->stats.robust_index_dispatches;
   a->stats.robust_index_batches += b->stats.robust_index_batches;
   a->stats.merged++;
   a->stats.query_copy_dispatches += b->stats.query_copy_dispatches;
   a->stats.query_copy_queries += b->stats.query_copy_queries;
   a->stats.query_copy_counters += b->stats.query_copy_counters;
   a->stats.query_reset_dispatches += b->stats.query_reset_dispatches;
   a->stats.query_reset_queries += b->stats.query_reset_queries;
   a->stats.query_reset_flushes += b->stats.query_reset_flushes;
   a->query_access |= b->query_access;
   a->query_access_untracked |= b->query_access_untracked;
   a->query_copy_dst_gpu_readable |= b->query_copy_dst_gpu_readable;
   if (b->query_copy_alias_gen_valid) {
      if (!a->query_copy_alias_gen_valid) {
         a->query_copy_alias_gen_valid = true;
         a->query_copy_alias_gen = b->query_copy_alias_gen;
      } else if (a->query_copy_alias_gen != b->query_copy_alias_gen) {
         a->query_copy_dst_gpu_readable = true;
      }
   }
   if (b->query_access_ranges.size) {
      if (!a->query_access_ranges.data)
         a->query_access_ranges = UTIL_DYNARRAY_INIT;
      void *dst = util_dynarray_grow_bytes(&a->query_access_ranges, 1,
                                           b->query_access_ranges.size);
      if (dst)
         memcpy(dst, b->query_access_ranges.data, b->query_access_ranges.size);
      else
         a->query_access_untracked = true;
   }
   if (b->host_qcopies.size) {
      if (!a->host_qcopies.data)
         a->host_qcopies = UTIL_DYNARRAY_INIT;
      void *dst = util_dynarray_grow_bytes(&a->host_qcopies, 1,
                                           b->host_qcopies.size);
      if (dst)
         memcpy(dst, b->host_qcopies.data, b->host_qcopies.size);
      else
         util_dynarray_clear(&a->host_qcopies);
   }
   a->ts_qreset_overflow |= b->ts_qreset_overflow;
   a->has_host_flush |= b->has_host_flush;
   if (b->ts_qresets.size) {
      if (!a->ts_qresets.data)
         a->ts_qresets = UTIL_DYNARRAY_INIT;
      void *dst = util_dynarray_grow_bytes(&a->ts_qresets, 1,
                                           b->ts_qresets.size);
      if (dst)
         memcpy(dst, b->ts_qresets.data, b->ts_qresets.size);
      else {
         util_dynarray_clear(&a->ts_qresets);
         a->ts_qreset_overflow = true;
      }
   }
   a->qcopy_dst_write_untracked |= b->qcopy_dst_write_untracked;
   if (b->qcopy_dst_writes.size && !a->qcopy_dst_write_untracked) {
      util_dynarray_foreach(&b->qcopy_dst_writes, struct hk_qcopy_dst_write, w) {
         hk_cs_note_qcopy_dst_write(a, w->lo, w->hi - w->lo);
      }
   }
   assert(!a->query_reset_pending && !b->query_reset_pending);
   assert(!a->robust_index_pending.count && !b->robust_index_pending.count);
   assert(!a->g17p_mesh_skip_pending.count && !b->g17p_mesh_skip_pending.count);

   /* Frame anatomy: the merged command runs b's programs too. Without them
    * its whole duration is charged to a's programs alone. */
   for (unsigned j = 0; j < HK_FA_FS_MAX && b->anatomy_fs[j].fs; ++j) {
      unsigned i = 0;
      while (i < HK_FA_FS_MAX && a->anatomy_fs[i].fs &&
             a->anatomy_fs[i].fs != b->anatomy_fs[j].fs)
         ++i;
      if (i == HK_FA_FS_MAX) {
         a->anatomy_fs_other += b->anatomy_fs[j].draws;
         continue;
      }
      a->anatomy_fs[i].fs = b->anatomy_fs[j].fs;
      a->anatomy_fs[i].draws += b->anatomy_fs[j].draws;
      a->anatomy_fs[i].threads += b->anatomy_fs[j].threads;
      a->anatomy_fs[i].groups += b->anatomy_fs[j].groups;
      a->anatomy_fs[i].indirect += b->anatomy_fs[j].indirect;
   }
   a->anatomy_fs_other += b->anatomy_fs_other;

   for (unsigned j = 0; j < HK_FA_FS_MAX && b->anatomy_precomp[j].dispatches;
        ++j) {
      unsigned i = 0;
      while (i < HK_FA_FS_MAX && a->anatomy_precomp[i].dispatches &&
             a->anatomy_precomp[i].program != b->anatomy_precomp[j].program)
         ++i;
      if (i == HK_FA_FS_MAX) {
         a->anatomy_precomp_other += b->anatomy_precomp[j].dispatches;
         continue;
      }
      const uint64_t t = b->anatomy_precomp[j].threads;
      a->anatomy_precomp[i].threads =
         a->anatomy_precomp[i].dispatches == 0 ? t
         : (t == UINT64_MAX || a->anatomy_precomp[i].threads == UINT64_MAX)
            ? UINT64_MAX
            : a->anatomy_precomp[i].threads + t;
      a->anatomy_precomp[i].program = b->anatomy_precomp[j].program;
      a->anatomy_precomp[i].dispatches += b->anatomy_precomp[j].dispatches;
   }
   a->anatomy_precomp_other += b->anatomy_precomp_other;
   a->anatomy_m5_rt_trace_rays += b->anatomy_m5_rt_trace_rays;
   a->anatomy_m5_rt_inline_rq += b->anatomy_m5_rt_inline_rq;
   a->anatomy_m5_as_build += b->anatomy_m5_as_build;
   a->anatomy_m5_as_update += b->anatomy_m5_as_update;
   a->pre_gfx_writes_preamble |= b->pre_gfx_writes_preamble;
   a->render_pack_compute_internal |= b->render_pack_compute_internal;
   return aliases_ok;
}

static inline bool
hk_cs_merge_cdm(struct hk_cs *a, const struct hk_cs *b)
{
   assert(a->cmd == b->cmd);
   return hk_cs_merge_cdm_until(a, b, b->current);
}

static inline uint64_t
hk_cs_current_addr(struct hk_cs *cs)
{
   return cs->chunk.gpu + ((uint8_t *)cs->current - (uint8_t *)cs->chunk.cpu);
}

struct hk_uploader {
   /** List of hk_cmd_bo */
   struct list_head bos;

   /* Current backing object (BO for main/usc/root/streams, allocation for vdm). */
   struct hk_cmd_bo *current_bo;
   struct hk_vdm_allocation *current_vdm;

   /* Current addresses */
   uint8_t *map;
   uint64_t base;
   uint32_t offset;
   uint32_t capacity;

   /* VDM uploader only: low alias of base (its hk_vdm_allocation's alias). */
   uint64_t vdm_alias;

   /* Current backing BO is mapped CPU write-back (AGX_BO_WRITEBACK). */
   bool cpu_cached;

   /* Contiguous writes deferred their per-upload cache cleans to
    * vkEndCommandBuffer() (root uploader). */
   bool needs_clean;
};

#define HK_G17P_COMPUTE_MAX_RANGES (4u + 2u * AGX3_UNIFORM_DMA_MAX_SPANS)

/* Materialization record for a G18G oversized-RT-stack launch recorded into a
 * VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT command buffer.  Each
 * vkQueueSubmit() materializes a fresh submission-owned stack BO, root table
 * copy, transcoded Ioto program, and 48-byte CDM stream so concurrent
 * submissions of the same command buffer never share a stack. */
struct hk_rt_stack_replay {
   uint32_t stack_bytes;
   uint64_t orig_root_va;
   struct hk_root_descriptor_table root;
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   uint8_t range_count;
   uint32_t root_range_mask;
   uint64_t shader_va;
   uint32_t shader_binary_size;
   uint32_t scratch_size;
   uint16_t nr_gprs;
   bool compiler_d_valid;
   uint32_t compiler_d;
   uint32_t threadgroup_memory_size_B;
   uint8_t usc_clusters;
   bool uses_resource_info_query;
   struct agx3_compute_direct_grid direct;
   uint32_t word0_and;
   uint32_t word0_or;
};

/* Per-command-buffer steady-state compute launch cache: when consecutive
 * native AGX3 dispatches reuse the same shader, reuse the published Ioto
 * program directly (exact root hit) or patch the cached loader inline on
 * push-constant and descriptor-set/descriptor-buffer root updates. */
struct hk_g17p_compute_launch_cache {
   bool valid;
   bool has_non_fast_dma;
   uint8_t kind;
   uint16_t range_count;
   uint16_t program_length;
   uint32_t root_range_mask;
   uint32_t push_range_mask;
   uint32_t set_range_mask;
   uint32_t buffer_range_mask;
   const struct hk_shader *s;
   const struct hk_linked_shader *linked;
   const void *loader;
   const uint8_t *program_bytes;
   uint64_t root_ptr;
   uint64_t texture_pointers;
   uint64_t non_push_generation;
   uint64_t g18_cache_instance_id;
   uint64_t g18_entry_gen;
   struct agx3_compute_program launch;
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   uint8_t set_ids[HK_G17P_COMPUTE_MAX_RANGES];
   uint16_t buf_desc_offsets[HK_G17P_COMPUTE_MAX_RANGES];
   uint32_t set_offsets[HK_G17P_COMPUTE_MAX_RANGES];
};

/* Per-command-buffer cache for immutable native AGX3 compute control blocks
 * and texture-pointer tables so repeated dispatches reuse the same device VA
 * without redundant pool uploads or g17p_cs_cache misses. */
struct hk_g17p_cs_tex_cache {
   uint64_t write_control_va;
   uint64_t rw_control_va;
   uint64_t pointers[4];
   uint64_t pointers_va;
   uint8_t pointer_count;
};

/* A descriptor-set DMA relocation in a pre-baked AGX3 compute Ioto template
 * (hk_agx3_direct_dispatch_fast). Patches an LDIMM pair from
 * desc->root.sets[set] + span_offset_B (or AGX_ZERO_PAGE_ADDRESS when unbound)
 * when non_push_generation advances. */
struct hk_agx3_set_ioto_reloc {
   uint64_t dest[2];
   uint32_t span_offset_B;
   uint32_t delta;
   uint16_t offset;
   uint8_t set;
   uint8_t short_mask;
};

/* Steady-state direct-dispatch fast path for native AGX3 compute streams.
 * Armed after a standard direct dispatch on HAL200/G15-HAL200; consecutive
 * zero-base dispatches of the same shader reuse the published Ioto program (or
 * patch push-constant, root, and descriptor-set ranges inline) and pack the
 * 40-byte CDM launch + 4-byte weak barrier directly over the prior dispatch's
 * elidable weak barrier. */
struct hk_agx3_direct_dispatch_fast {
   const struct hk_api_shader *api_shader;
   struct hk_shader *s;
   struct hk_linked_shader *linked;
   struct hk_cs *cs;
   const void *loader;
   uint64_t cs_chunk_gpu;
   void *expected_cs_current;
   uint64_t sync_epoch;
   uint64_t non_push_generation;
   uint64_t root_generation;
   uint64_t last_root_ptr;
   const void *last_root_cpu;
   uint32_t last_root_size;
   uint64_t last_push_va;
   const void *last_push_cpu;
   uint64_t program_va;
   uint64_t wg_min_wgs;
   uint64_t max_static_work;
   uint32_t word0_base;
   uint32_t word1_base;
   uint32_t weak_barrier_word;
   uint32_t last_groups[3];
   uint32_t last_global[3];
   uint32_t max_wg_size[3];
   uint32_t wg_max_threads;
   uint32_t wg_target_threads;
   uint32_t num_cores;
   uint32_t instrs;
   uint16_t api_local[3];
   uint16_t launch_local[3];
   uint16_t last_local[3];
   uint16_t ioto_length;
   uint16_t push_min_B;
   uint16_t push_size_B;
   uint16_t sets_slice_size_B;
   uint8_t ioto_reloc_count;
   uint8_t root0_reloc_count;
   uint8_t set_reloc_count;
   bool valid;
   bool no_group_count;
   bool has_twin_sources;
   bool wg_coalesce_eligible;
   bool wg_render_dependent;
   bool push_bypass_ready;
   bool sets_slice_bypass;
   bool desc_rebind_ready;
   bool root_patch_ready;
   bool root_inline_ioto;
   bool cached_cmd_mem;
   bool has_loops;
   bool uses_global_atomics;
   bool uses_storage_images;
   bool writes_external_memory;
   /* Cold template and relocation tables last so hot metadata stays in the
    * first cache lines of the struct. */
   struct hk_agx3_push_ioto_reloc root0_relocs[8];
   struct hk_agx3_push_ioto_reloc ioto_relocs[HK_G17P_PATCH_MAX_RELOCS];
   struct hk_agx3_set_ioto_reloc set_relocs[HK_G17P_PATCH_MAX_RELOCS];
   uint8_t ioto_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
};

/*
 * Bump arena for the G17P Ioto programs one command buffer records. Semantic
 * program reuse happens before reservation; resource programs embed their
 * reserved address, so post-composition byte hashing cannot deduplicate them.
 * See hk_ioto_arena_core.h for why programs cannot each have a BO.
 */
struct hk_ioto_arena {
   /* Chunk currently being filled. Owned by hk_cmd_buffer::large_bos, unless
    * it is the span below, which has no bo of its own. */
   struct agx_bo *bo;
   struct hk_vdm_allocation *span;
   /* Earlier slab-backed spans retired during growth; lazily initialized when
    * non-empty (retired_spans.next != NULL) so zero-init stays valid. */
   struct list_head retired_spans;
   uint8_t *map;
   uint64_t base;
   uint32_t cursor;
   uint32_t capacity;

   /* Recording statistics, reported when the arena cannot grow. */
   uint32_t programs;
   uint64_t program_bytes;
   uint64_t chunk_bytes;
};

#define HK_MAX_DEFERRED_CLEARS 16

/* Buffer copy regions dispatched together (hk_cmd_meta.c). The regions
 * live in hk_cmd_buffer::copy_regions and are uploaded as one table when the
 * batch is dispatched. A bound on the table's size, not a tuned value. */
#define HK_COPY_BATCH_REGIONS 1024

/* One region of the table; wg_start is the batch's first workgroup copying
 * it. */
struct hk_copy_region {
   uint64_t src, dst;
   uint32_t size, wg_start;
};

/* The batch's regions and workgroups, and the bounds of the bytes they read
 * and write for the conflict check. */
struct hk_copy_batch {
   uint32_t count;
   uint32_t groups;
   uint64_t src_lo, src_hi;
   uint64_t dst_lo, dst_hi;
};

#define HK_COPY_PENDING_QCOPY_WRITES_MAX 16u

/* The copy batch of the vkCmdCopyBuffer2 calls recorded since the last
 * command that may observe them; crossed_barrier is set once a
 * transfer-only barrier was recorded after some of the regions. */
struct hk_copy_pending {
   struct hk_copy_batch batch;
   bool device_address;
   bool crossed_barrier;
   struct hk_qcopy_dst_write qcopy_dst_writes[HK_COPY_PENDING_QCOPY_WRITES_MAX];
   uint8_t qcopy_dst_count;
   bool qcopy_dst_untracked;
};

struct hk_qcopy_dst_capture {
   bool active;
   const struct hk_cs *cdm, *vdm;
   uint32_t before_seq, stop_seq;
   uint32_t cdm_cmds, vdm_cmds;
   size_t imm_size;
};

struct hk_qcopy_dst_capture
hk_qcopy_dst_capture_begin(struct hk_cmd_buffer *cmd, bool active);
void hk_qcopy_dst_capture_note(struct hk_cmd_buffer *cmd,
                               const struct hk_qcopy_dst_capture *cap,
                               uint64_t addr, uint64_t size, bool untracked);

struct hk_image;
bool hk_copy_image_to_buffer_region_size(const struct hk_image *src_image,
                                         const VkBufferImageCopy2 *region,
                                         uint64_t *size_out);

enum hk_cmd_submit_flag {
   /* Set by hk_cmd_buffer_finalize_submit_flags() in hk_EndCommandBuffer().
    * Command buffers without this bit (synthetic wrappers or unit-test CBs)
    * fall back conservatively to running all submit sub-passes. */
   HK_CMD_SUBMIT_FLAGS_VALID        = BITFIELD_BIT(0),
   HK_CMD_SUBMIT_HAS_VDM            = BITFIELD_BIT(1),
   HK_CMD_SUBMIT_HAS_COMPUTE        = BITFIELD_BIT(2),
   HK_CMD_SUBMIT_HAS_CDM_ATOMICS    = BITFIELD_BIT(3),
   HK_CMD_SUBMIT_HAS_ALIAS_SITES    = BITFIELD_BIT(4),
   HK_CMD_SUBMIT_HAS_SPARSE_SITES   = BITFIELD_BIT(5),
   HK_CMD_SUBMIT_HAS_HEAP_LEASED    = BITFIELD_BIT(6),
   HK_CMD_SUBMIT_HAS_ZCLEAR         = BITFIELD_BIT(7),
   HK_CMD_SUBMIT_HAS_LEAD_TS        = BITFIELD_BIT(8),
   HK_CMD_SUBMIT_HAS_PURE_TS_QRESET  = BITFIELD_BIT(9),
   HK_CMD_SUBMIT_HAS_UNORDERED_TS    = BITFIELD_BIT(10),
   HK_CMD_SUBMIT_HAS_COVER_COPIES    = BITFIELD_BIT(11),
   HK_CMD_SUBMIT_HAS_ALIAS_HOST_WAIT = BITFIELD_BIT(12),
   HK_CMD_SUBMIT_HAS_RT_REPLAY       = BITFIELD_BIT(13),
};

#define HK_CMD_SUBMIT_ALL_SLOW_MASK                                            \
   (HK_CMD_SUBMIT_HAS_VDM | HK_CMD_SUBMIT_HAS_COMPUTE |                        \
    HK_CMD_SUBMIT_HAS_CDM_ATOMICS | HK_CMD_SUBMIT_HAS_ALIAS_SITES |            \
    HK_CMD_SUBMIT_HAS_SPARSE_SITES | HK_CMD_SUBMIT_HAS_HEAP_LEASED |           \
    HK_CMD_SUBMIT_HAS_ZCLEAR | HK_CMD_SUBMIT_HAS_LEAD_TS |                     \
    HK_CMD_SUBMIT_HAS_PURE_TS_QRESET | HK_CMD_SUBMIT_HAS_UNORDERED_TS |        \
    HK_CMD_SUBMIT_HAS_COVER_COPIES | HK_CMD_SUBMIT_HAS_ALIAS_HOST_WAIT |       \
    HK_CMD_SUBMIT_HAS_RT_REPLAY)
/* Consecutive tiled CopyBufferToImage regions dispatched together
 * (hk_cmd_meta.c). The 64-byte GPU descriptor entries live in
 * hk_cmd_buffer::tiled_upload_regions and are uploaded as one table when the
 * batch is flushed. */
#define HK_TILED_UPLOAD_BATCH_REGIONS 256
#define HK_TILED_UPLOAD_BATCH_MAX_GROUPS 65535u

struct hk_tiled_upload_region {
   uint64_t src;
   uint64_t dst;
   uint32_t src_pitch_B;
   uint32_t x0;
   uint32_t y0;
   uint32_t width;
   uint32_t height;
   uint32_t tiles_per_row;
   uint32_t tile_x0;
   uint32_t tile_y0;
   /* tile_w_log2 | (tile_h_log2 << 8) | (groups_x_log2 << 16) */
   uint32_t tile_cfg;
   uint32_t wg_start;
   uint32_t tiles_x;
   /* 0 when tiles_x == 1, else ceil(2^32 / tiles_x) for exact 16-bit udiv. */
   uint32_t tiles_x_rcp;
};

struct hk_tiled_upload_attach {
   uint64_t base_dst;
   uint64_t size_B;
   uint32_t src_span_B;
   uint32_t dst_span_B;
};

struct hk_tiled_upload_pending {
   uint32_t count;
   uint32_t groups;
   uint32_t block_B;
   uint64_t img_bloom;
   uint64_t dst_lo;
   uint64_t dst_hi;
   uint64_t src_lo;
   uint64_t src_hi;
   VkPipelineStageFlags2 crossed_dst_stages;
   VkAccessFlags2 crossed_dst_access;
   bool dst_valid;
   bool src_valid;
   bool single_address_ok;
   bool crossed_barrier;
};

struct hk_cmd_buffer {
   struct vk_command_buffer vk;

   /* Intrusive link in hk_cmd_pool::dirty_cmds while non-pristine. Kept next
    * to `vk` so ResetCommandPool touches a single cacheline per dirty buffer. */
   struct list_head dirty_link;
   /* Set by hk_reset_cmd_buffer, cleared by vkBeginCommandBuffer. */
   bool g17p_pristine;

   /* Frame anatomy profiler only: API pipeline barriers recorded since the
    * last stream was created (see hk_cs::anatomy_api_barriers). */
   struct {
      uint32_t count;
      uint16_t mem, buf, img;
      uint64_t src, dst, src_access, dst_access;
   } anatomy_bar;

   /* frg-codegen v4: the per-recording BG/EOT cache (13.5 KiB) lives outside
    * `state` so the full-state memset of every reset no longer clears it;
    * hk_reset_cmd_buffer() invalidates the entries only when used. Entries are
    * only read when valid, so this is the same cache contract. */
   struct hk_g17p_bg_eot_cache_entry
      g17p_bg_eot_cache[HK_G17P_BG_EOT_CACHE_ENTRIES];
   uint8_t g17p_bg_eot_cache_next;
   bool g17p_bg_eot_cache_used;

   /* Fast 1-entry cache for zero-color-attachment (depth-only / attachmentless)
    * BG/EOT programs, keyed strictly by (tilebuffer, layered). Avoids cache-key
    * hashing, scan, and redundant partial-variant builds across consecutive
    * shadow cascades and Z-prepasses. */
   struct {
      struct agx_tilebuffer_layout tib;
      struct hk_bg_eot bg;
      struct hk_bg_eot eot;
      bool layered;
      bool valid;
   } empty_bg_eot_cache;

   /* Set when any of the four contiguous native graphics caches inside
    * state.gfx (g17p_ioto..g17p_spilled_rt_descs) is populated, so AGX2 and
    * compute-only recordings skip clearing their 8.5 KiB on reset. */
   bool g17p_gfx_caches_used;

   struct hk_g17p_compute_launch_cache g17p_cs_cache;
   struct hk_g17p_cs_tex_cache g17p_cs_tex_cache;
   struct hk_agx3_direct_dispatch_fast g17p_cs_fast;
   bool g17p_cs_cache_used;

   /* Ray-tracing bind point state lives outside `state` so graphics and
    * compute recordings skip clearing and tearing down its descriptors. */
   struct hk_ray_tracing_state rt;
   bool used_rt;
   /* Set when compute bind-point state (state.cs.shader or descriptors) is
    * touched so graphics-only recordings skip clearing and tearing it down. */
   bool used_cs;
   /* Set when graphics bind-point state (state.gfx) is touched so compute-only
    * recordings skip clearing and tearing it down. */
   bool used_gfx;

   /* M5: the render pass instance that ended last, while the next one may
    * continue in its render stream instead of storing and reloading the
    * attachments (hk_m5_pass_merge_begin()). Kept outside `state` because its
    * fields are read only when `valid` is set. */
   struct hk_pass_merge_candidate {
      bool valid;
      /* The instance's single render stream, where its draws ended and
       * where its terminator left the stream and chunk. */
      struct hk_cs *cs;
      void *resume_current;
      void *after_current;
      void *end;
      /* The tracked state when the instance ended; the next instance may
       * continue only if none of it moved. */
      uint32_t next_seq;
      uint32_t sync_epoch;
      struct hk_cs *open_cs;
      void *open_cs_current;
      /* A recorded dependency orders the next instance after this one
       * beyond attachment operations; continuing then needs the stronger
       * conditions of hk_m5_ordered_refusal(). */
      bool ordered;
      /* A recorded barrier between this instance and the next has a graphics
       * first scope outside the attachment stages
       * (hk_m5_pass_merge_non_local_src()), so a final-pass resolve may not
       * merge into this stream. */
      bool non_local_src;
      /* A recorded barrier between this instance and the next made attachment
       * writes available (hk_m5_barrier_makes_att_visible()). */
      bool att_available;
      /* Attachment-local availability stages reachable by a subsequent
       * barrier's srcStageMask without non-local visibility having occurred. */
      VkPipelineStageFlags2 att_local_avail_stages;
      /* Ordered execution/visibility chain edges recorded since this pass ended. */
      struct hk_pass_merge_chain chain;
      /* The render state the instance ended with. */
      struct hk_rendering_state render;
   } pass_merge, suspended_pass;

   /* How the command buffer begins and ends, for submit-time render packing
    * (hk_render_pack.h). */
   struct hk_render_pack_edges render_pack;
   /* Exact sorted, coalesced GPU VA intervals (`struct hk_render_pack_va_range`)
    * and unique image pointers (`const struct vk_image *`) of ALIAS_BIT images
    * transitioned from UNDEFINED before the command buffer's first render pass.
    * Kept outside `render_pack` so hk_render_pack_reset() never zeroes their
    * owned dynarray buffers. */
   struct util_dynarray render_pack_undef_alias_va;
   struct util_dynarray render_pack_undef_alias_images;

   /* Per-recording compute group-count cache (384 B) lives outside `state` so
    * empty and graphics-only command buffer resets skip zeroing it. */
   struct hk_group_count_cache_entry {
      uint32_t x, y, z, valid;
      uint64_t addr;
   } group_count_cache[16];
   bool used_group_count_cache;

   /* Per-recording draw-parameter and draw-ID upload caches, placed outside
    * `state` like group_count_cache so unused recordings skip zeroing them. */
   struct hk_draw_params_cache_entry {
      uint32_t first, first_instance, valid;
      uint64_t addr;
   } draw_params_cache[16];
   bool used_draw_params_cache;

   struct hk_draw_id_cache_entry {
      uint32_t draw_id, valid;
      uint64_t addr;
   } draw_id_cache[16];
   bool used_draw_id_cache;

   /* Per-recording PPP record upload cache (M5 HAL300 graphics core records
    * and G15/G16/G17P HAL200 standalone FS/CULL records). Records live in
    * immutable command-pool VDM memory for the command buffer's lifetime, so
    * exact byte matches reuse the uploaded GPU address without pool allocs. */
#define HK_PPP_RECORD_CACHE_SIZE 32u
#define HK_PPP_RECORD_MAX_BYTES  32u
   struct hk_ppp_record_cache_entry {
      uint64_t gpu_addr;
      uint8_t length;
      uint8_t valid;
      uint8_t bytes[HK_PPP_RECORD_MAX_BYTES];
   } ppp_record_cache[HK_PPP_RECORD_CACHE_SIZE];
   bool used_ppp_record_cache;

   /* 16-entry direct-mapped cache of packed M5 HAL300 graphics cores, keyed on
    * the zero-initialized fields struct with fragment_program normalized to 0
    * (a pure function of its inputs and the immutable device chip; fragment
    * program VA changes patch only AGX_PPP_HAL300_PROGRAM_RECORD). Lives
    * outside `state` and stays warm across command-buffer resets. */
#define HK_M5_PPP_PACK_MEMO_SIZE 16u
   struct hk_m5_ppp_pack_memo_entry {
      uint32_t hash;
      uint64_t fragment_program;
      struct agx_ppp_hal300_graphics_fields fields;
      struct agx_ppp_hal300_graphics_core state;
   } m5_ppp_pack_memo[HK_M5_PPP_PACK_MEMO_SIZE];
   uint16_t m5_ppp_pack_memo_valid;

   struct {
      struct hk_upload_stats upload_stats;
      bool compute_pair_simultaneous;
      struct {
         uint64_t id, addr;
      } constant_data[MESA_SHADER_STAGES];
      /* vkCmdBindDescriptorBuffersEXT() */
      uint64_t descriptor_buffers[HK_MAX_DESCRIPTOR_BUFFERS];
      struct hk_conditional_render_state conditional;

      uint8_t deferred_clear_count;
      bool deferred_clear_flushing;
      /* Flushing deferred clears at vkEndCommandBuffer(), where no subsequent
       * commands can interleave writes before the emitted fast clear. */
      bool deferred_clear_flushing_at_end;
      /* Recording a buffer-only command that does not touch their memory. */
      bool deferred_clear_hold;

      /* Suppress consumption of pending resets while recording another reset. */
      bool query_reset_recording;
      bool imm_write_recording;
      /* Adding to the pre-graphics stream's pending robust-index repairs. */
      bool robust_index_recording;
      /* Adding to the pre-graphics stream's GPU indirect-VDM build. */
      bool indirect_vdm_recording;
      /* Adding to the pre-graphics stream's pending G17P mesh skip jobs. */
      bool g17p_mesh_skip_recording;
      /* Adding to the pre-graphics stream's lazy Gen9 storage decompression. */
      bool g17p_storage_decomp_recording;
      /* Acquiring the compute stream for a G17P indirect dispatch batch. */
      bool pending_indirect_recording;

      /* An event is set, reset or waited on: the host or another queue can
       * observe this recording before its submission completes. */
      bool uses_events;

      /* Recording hk_CmdWaitEvents(): the event waits stay recorded for the
       * pipeline barrier that carries its barriers. */
      bool brl_legacy_event_wait;

      /* A wait for an event the host may set: its barriers name HOST or no
       * device stage as their source (hk_CmdWaitEvents2()). */
      bool alias_host_wait;

      /* This recording bound or accessed a buffer/image backed by an fd or
       * dma-buf import (scoped HK_ALIAS_CAUSE_FD). */
      bool touches_alias_fd;

      /* Scoped around direct/indirect AS builds, including their meta blits. */
      bool as_build_recording;

      /* Frame anatomy profiler only: HK_FA_AS_MODE_* bitmask of active M5 AS
       * build/update recording (zero when HK_FRAME_ANATOMY is unset). */
      uint8_t anatomy_as_mode;

      /* Scoped around independent transfer meta dispatches (e.g. tiled uploads)
       * whose consecutive launches may overlap on AGX3 CDM. */
      bool meta_overlap;

      /* Scoped around pure Buffer->Image transfer uploads so consecutive
       * independent uploads can skip a deferred TRANSFER -> non-TRANSFER flush. */
      bool xfer_upload_recording;
      bool xfer_global_store_recording;

      /* Render stream holding unstamped inline occlusion availability records
       * (cs->oq_pending). Cleared by hk_flush_oq_pending() or
       * hk_resolve_pending_oq_available(). */
      struct hk_cs *oq_pending_render;

      /* AGX3: the last render pass instance stored a whole depth/stencil image
       * that nothing recorded since may have read. A later instance or clear
       * that overwrites depth and/or stencil over the whole image makes those
       * aspect stores dead (hk_take_pending_z_store()). Kept across exactly
       * the commands deferred clears survive (deferred_clear_hold). */
      struct hk_pending_z_store {
         struct hk_cs *cs;
         const struct hk_image *image;
         VkImageAspectFlags aspects;
         bool empty_tiles_other;
         bool empty_tiles_z;
         bool empty_tiles_s;
      } pending_z_store;

      /* M5: the open render stream is an ordered continuation (hk_cs::
       * m5_ordered) and a command recorded since may read the instance's
       * attachments through memory; the next draw ends the stream first. */
      bool m5_ordered_split;

      /* M5/G17P: the open merged render stream continues a pass that stored
       * a compressed g17p_storage_decomp colour attachment. Any subsequent
       * storage-image draw must split the merged stream before pre_gfx
       * decompression so the earlier pass's compressed EOT completes first. */
      bool m5_g17p_storage_merged;

      /* Cumulative GPU-built indirect Ioto bytes reserved in this recording,
       * bounding LOW_VA pressure across repeated indirect-count commands. */
      size_t indirect_vdm_ioto_bytes;

      /* Per recording; reported at submission so reused command buffers are
       * counted each time. Reasons overlap, total counts physical splits. */
      struct {
         uint64_t kept, splits;
         uint64_t reason[HK_BARRIER_SPLIT_COUNT];
      } barrier_stats;

      /* Guarded tail of `state`, skipped by the bulk reset memset:
       * - deferred_clear[]: guarded by deferred_clear_count above
       * - pending_msaa_resolve: guarded by .cs (cleared explicitly on reset)
       * - cs: guarded by cmd->used_cs (cleared on reset only when used; the
       *   3 cdm_barrier/stream bools are cleared explicitly otherwise)
       * - gfx: guarded by cmd->used_gfx (cleared on reset only when used). */
      struct hk_deferred_clear {
         struct hk_image *image;
         VkImageAspectFlags aspects;
         uint32_t base_mip_level;
         uint32_t base_array_layer;
         VkFormat format;
         VkClearValue value;
         bool from_gfx;
         /* True if a barrier recorded after deferring made this clear's writes
          * visible or WAW-ordered to non-attachment stages/accesses/layouts,
          * so a disjoint following render pass must flush it first. */
         bool non_att_visible;
         /* Finalized clear-only VDM stream kept alive when an empty clear
          * pass is deferred on native AGX3 / M5. Dropped if every cleared
          * attachment it owns is absorbed or superseded; left in
          * control_streams when a later render pass flushes it, so the clear
          * stays on VDM without a VDM->CDM->VDM crossing; dropped for a
          * compute fill on any other flush. */
         struct hk_cs *vdm_cs;
         struct hk_sync_dep gfx_dep[HK_SYNC_NUM_SQ];
      } deferred_clear[HK_MAX_DEFERRED_CLEARS];

      /* AGX3: the last ended single-stream multisample render pass stored one
       * active colour attachment without resolving it. An immediately following
       * full-image vkCmdResolveImage2 of that attachment can fold into cs's
       * end-of-tile program via store_and_resolve, avoiding a meta resolve pass. */
      struct hk_pending_msaa_resolve {
         struct hk_cs *cs;
         const struct hk_image *src_image;
         const struct hk_image *z_image;
         const struct hk_image *s_image;
         struct hk_native_pbe_descriptor src_eot_pbe;
         struct agx_tilebuffer_layout tib;
         VkFormat src_format;
         VkAttachmentLoadOp src_load_op;
         uint32_t src_mip_level;
         uint32_t src_base_layer;
         uint32_t next_seq;
         bool fs_barrier_seen;
      } pending_msaa_resolve;

      struct hk_fs2cs_pending fs2cs;
      struct hk_compute_state cs;
      struct hk_graphics_state gfx;
   } state;

   struct {
      struct hk_uploader main, usc, root, vdm, streams;
   } uploader;

   /* Command-pool slab spans leased by this command buffer's VDM uploader. */
   struct list_head vdm_allocations;
   /* 4-entry MRU of recently addressed VDM spans (slot 0 stays in
    * g17p_vdm_last_allocation). Recording and submission often alternate
    * between a few active VDM chunks and stream/main BOs. */
   struct hk_vdm_allocation *g17p_vdm_last_allocation;
   struct hk_vdm_allocation *g17p_vdm_recent_allocations[3];
   /* 4-entry MRU of main/stream BOs whose GPU VA ranges are disjoint from
    * vdm_allocations, avoiding full vdm_allocations walks for stream roots
    * and links. */
   struct hk_cmd_bo *g17p_vdm_recent_bos[4];

   /* List of all recorded control streams */
   struct list_head control_streams;

   /* Current recorded control stream */
   struct {
      /* VDM stream for 3D */
      struct hk_cs *gfx;

      /* CDM stream for compute */
      struct hk_cs *cs;

      /* CDM stream that executes immediately before the current graphics
       * control stream. Used for geometry shading, tessellation, etc.
       */
      struct hk_cs *pre_gfx;

      /* CDM stream that will execute after the current graphics control stream
       * finishes. Used for queries.
       */
      struct hk_cs *post_gfx;
   } current_cs;

   /* Tessellation/GS/conservative-mesh stages not yet spliced into pre_gfx */
   struct hk_tess_batch tess_batch;
   struct hk_gs_batch gs_batch;
   struct hk_mesh_cons_batch mesh_cons_batch;

   /* Recorded dependencies between control streams, see hk_sync.h. */
   struct hk_sync_state sync;

   /* Tile hazards: struct hk_sync_pass_record for every recorded pass
    * instance footprint, in recording order. Cleared by hk_sync_reset. */
   struct util_dynarray sync_pass_records;
   /* True while non-NULL sync_pass_records[].last entries stay in
    * non-decreasing (seq, pre_seq) order, enabling reverse-scan early exit. */
   bool sync_pass_records_monotonic;
   /* True if any sync_pass_records entry has a CDM `last` stream. */
   bool sync_pass_has_cdm;

   /* struct hk_oq_end for every occlusion query this command buffer ends. */
   struct util_dynarray oq_ends;

   /* Recorded VK_QUERY_TYPE_TIMESTAMP vkCmdResetQueryPool ranges for
    * spec-strict host-side elision when a submission holds only pure timestamp
    * resets and no in-flight GPU work overlaps them. */
#define HK_CMD_TS_QRESET_INLINE 16u
   struct hk_ts_query_reset ts_qreset_inline[HK_CMD_TS_QRESET_INLINE];
   uint8_t ts_qreset_inline_count;
   bool ts_qreset_overflow;

   /* Segment counters this command buffer owns (uint16_t), and the additions
    * not yet recorded (uint32_t, destination | source << 16). */
   struct util_dynarray oq_segments;
   struct util_dynarray oq_merges;

   /* Availability addresses (uint64_t) of queries that ended overlapped. A
    * waiting copy must not start before the additions reach them. */
   struct util_dynarray oq_merged_available;

   /* Are we currently inside a vk_meta operation? This alters sample location
    * behaviour.
    */
   bool in_meta;

   /* Flags passed to vkBeginCommandBuffer(). */
   VkCommandBufferUsageFlags usage_flags;

   /* CmdClearAttachments is the sole vk_meta operation affected by
    * conditional rendering. */
   bool conditional_meta;

   /* True while recording the meta draw inside vkCmdClearAttachments. */
   bool in_clear_attachments;

   /* True while hk_begin_rendering() records its pass-start clear draw. */
   bool in_begin_rendering_clear;

   /* Depth layers that hold one value (struct hk_zclear_state). */
   struct hk_zclear_state zclear;

   /* Single-kick vkCmdTraceRays* on M5: while set, hk_dispatch_m5_native
    * writes the kernel's launch record (40-byte direct launch + barrier) here
    * instead of into the control stream. */
   uint8_t *m5_rt_capture;
   bool m5_rt_captured;

   /* While non-zero, hk_dispatch_g17g_native() records a sealed single-launch
    * stream with hk_rt_stack_replay metadata for submit-time materialization. */
   uint32_t rt_stack_replay_size;
   /* At least one hk_cs in control_streams carries rt_stack_replay. */
   bool has_rt_stack_replay;

   /* XXX: move me?
    *
    * Indirect draw generated by the indirect GS translator.
    */
   uint64_t geom_index_buffer;
   uint32_t geom_index_count;
   uint32_t geom_instance_count;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   bool heap_slot_assigned;
   uint8_t heap_slot;
   /* Bytes reserved from the command buffer pool for non-heap robust-index
    * fallback scratch buffers (hk_queue_robust_index()). */
   uint32_t robust_index_inline_used_B;
   /* Geometry heap ring slots this recording leases, one bit per slot,
    * returned by hk_cmd_release_heap_slots() on reset or free. */
   uint8_t heap_leased;
   /* Set by the first submission of this recording that leases heap slots
    * (hk_submit_count_heap_slots()); cleared on reset or free. */
   uint32_t heap_submitted;

   /* The push descriptor sets hk_meta_begin() saves, each only as long as
    * its layout, stacked in the order nested meta operations begin. */
   struct util_dynarray meta_push_saves;

   /* Buffer copy regions recorded but not yet dispatched, so consecutive
    * vkCmdCopyBuffer2 calls share one copy dispatch (hk_cmd_meta.c). */
   struct hk_copy_pending copy_pending;
   /* HK_COPY_BATCH_REGIONS entries, allocated on the first batched copy. */
   struct hk_copy_region *copy_regions;

   /* Tiled CopyBufferToImage regions queued across consecutive calls or
    * multi-region uploads (hk_cmd_meta.c). */
   struct hk_tiled_upload_pending tiled_upload_pending;
   struct hk_tiled_upload_region *tiled_upload_regions;
   struct hk_tiled_upload_attach *tiled_upload_attach;

   /* Owned BOs and retained references needed by recorded commands. */
   struct util_dynarray large_bos;
   /* Direct-mapped temporal cache avoids rescanning large_bos for the linked
    * vertex/fragment shader, setup and rodata BOs repeated by every draw. */
   struct agx_bo *recent_retained_bos[16];
   /* Open-addressed pointer set of the BOs hk_cmd_buffer_retain_bo() has
    * appended to large_bos (capacity a power of two, or zero). A recording
    * retains one BO per distinct shader/setup/program it publishes, so a
    * linear scan of large_bos on every temporal-cache miss grew quadratically
    * with the number of pipelines a command buffer uses. */
   struct agx_bo **retained_set;
   uint32_t retained_set_capacity;
   uint32_t retained_set_count;
   /* While retained_set_count == 0, up to HK_RETAINED_INLINE_MAX unique BOs
    * live inline in recent_retained_bos[0..retained_inline_count-1]. */
#define HK_RETAINED_INLINE_MAX 8u
   uint8_t retained_inline_count;

   /* M5: every attachment-capable image (hk_image) a graphics push descriptor
    * has referenced since recording began. Push descriptors stay valid until
    * overwritten, so an image recorded here may still be readable by the
    * bound shaders (hk_m5_ordered_refusal()). Created on first use. */
   struct set *m5_pushed_images;

   /* Executable USC-window arena the G17P Ioto programs recorded by this
    * command buffer are bump-allocated from. Its chunks are owned by
    * large_bos, so it dies with the recording like every other program
    * reference. */
   struct hk_ioto_arena ioto;

   /* Chunked linear arena backing cs->compute_pair records for this recording
    * (lazy on first compute-pair dispatch; first chunk stays warm on reset). */
   struct hk_compute_pair_arena compute_pair_arena;

   /* With hk_device::host_alias.dynamic: the application dependencies
    * recorded without memory scope (struct hk_alias_site), written once an
    * import may alias (hk_cdm_alias_scope()). alias_patched (atomic) once
    * they are; alias_registered (atomic) while alias_link is in
    * hk_device::host_alias.cmd_buffers. */
   struct util_dynarray alias_sites;
   uint32_t alias_patched;
   uint32_t alias_registered;
   /* True if this command buffer deferred a pure-SSBO visibility flush across a
    * read-only optimal texture dispatch assuming !dev->had_linear_shader_image. */
   bool linear_img_deferred_ro_tex;
   struct list_head alias_link;

   /* Device-monotonic generation set on hk_EndCommandBuffer, bumped if alias
    * or sparse patch sites are rewritten, and cleared on begin/reset/destroy. */
   uint64_t pack_gen;

   /* Summary of submit-time slow-path features (enum hk_cmd_submit_flag),
    * finalized once in hk_EndCommandBuffer() and cleared on begin/reset. */
   uint32_t submit_flags;
   /* Precomputed per-CB submit pre-scan and sync masks, valid iff
    * (submit_flags & HK_CMD_SUBMIT_FLAGS_VALID). Lets queue submission,
    * sync resolution, and render-pack edge refusal avoid walking
    * control_streams and touching cold hk_cs cache lines on vkd3d_queue. */
   struct hk_cmd_submit_summary {
      uint32_t sq_count[HK_SYNC_NUM_SQ];
      size_t est_payload_bytes;
      uint16_t req_mask[HK_SYNC_NUM_SQ];
      uint16_t last_mask[HK_SYNC_NUM_SQ];
      bool has_ts_alias;
      bool has_host_qcopy;
      bool has_host_qreset;
      bool has_vertex_rq;
      bool has_fragment_rq;
      bool has_vs_scratch;
      bool has_fs_scratch;
      bool has_cs_scratch;
      bool has_head_vdm_edge;
      bool has_tail_vdm_edge;
      bool has_single_stream;
   } submit_summary;

   /* AGX2 reduced-word CDM barrier records emitted while no sparse resource
    * existed (struct hk_sparse_site), upgraded to the full word at submit
    * when dev->sparse_used is set (hk_submit_patch_sparse_sites()). */
   struct util_dynarray sparse_sites;

   /* Gen9/G17P lazy-decompressed COLOR_ATTACHMENT | STORAGE tracking. */
   struct hk_g17p_storage_cmd_state g17p_storage;

   /* Small private-buffer uploads pending a submit-time snapshot. */
   struct util_dynarray cover_copies;

   /* Recorded draw/dispatch sites emitted with a border-free / minLod-free
    * lazy twin on a late-sampled-descriptor layout (struct hk_lazy_twin_site),
    * patched before submission if border/minLod emulation activates later. */
   struct util_dynarray lazy_twin_sites;
   struct util_dynarray lazy_twin_bos;
   struct util_dynarray lazy_twin_minmax_uab_sets;
   bool lazy_twin_needs_border;
   bool lazy_twin_needs_minmax;
   uint8_t lazy_twin_lod_bias_mask;
   bool lazy_twin_needs_long_texel;
   uint32_t lazy_twin_min_lod_mask;
   uint32_t lazy_twin_patched_border;
   uint32_t lazy_twin_patched_minmax;
   uint32_t lazy_twin_minmax_checked_gen;
   uint32_t lazy_twin_patched_lod_bias_mask;
   uint32_t lazy_twin_patched_long_texel;
   uint32_t lazy_twin_patched_min_lod_mask;
};

static inline void
hk_compute_pair_arena_reclaim_last(struct hk_cmd_buffer *cmd,
                                   const struct hk_compute_pair_dispatch *record)
{
   if (!cmd || !record)
      return;
   struct hk_compute_pair_arena_chunk *cur = cmd->compute_pair_arena.current;
   if (cur && cur->used > 0 && record == &cur->entries[cur->used - 1])
      cur->used--;
}

/* A patch site: the stream word of a barrier record an application
 * dependency was recorded with, without memory scope, because no host import
 * could alias then (hk_cdm_alias_scope()). `value` is the memory-scoped
 * strong flush (hk_device::host_alias.flush_word), which only strengthens
 * the record: a weak ordering record, or a strong flush, becomes the strong
 * flush with memory scope, as hk_cdm_flush() upgrades in place. A
 * site stays a barrier record for the life of the recording: an application
 * dispatch after it no longer drops it, and a merge that folds a leading
 * barrier over it writes a barrier. */
struct hk_alias_site {
   uint32_t *word;
   uint32_t value;
};

/* Moves the patch sites of cmd in [from, from_end), copied to `to` without
 * their first `skip` bytes, which were folded into the record just before
 * `to` (hk_cs_merge_cdm_until()). */
static inline void
hk_cmd_buffer_move_alias_sites(struct hk_cmd_buffer *cmd, const void *from,
                               const void *from_end, uint8_t *to, size_t skip)
{
   util_dynarray_foreach(&cmd->alias_sites, struct hk_alias_site, site) {
      const uint8_t *word = (const uint8_t *)site->word;
      if (word < (const uint8_t *)from || word >= (const uint8_t *)from_end)
         continue;

      /* A site in the folded leading record moves to the trailing record
       * that absorbed it. */
      const size_t offset = word - (const uint8_t *)from;
      site->word = (uint32_t *)(offset < skip ? to - AGX3_CDM_BARRIER_SIZE
                                              : to + offset - skip);
   }
}
/* A patch site: the stream word of an AGX2 barrier record emitted with the
 * reduced flag word while the device held no sparse resource. `value` is
 * the full-word record, written at submit when a sparse resource exists by
 * then (hk_submit_patch_sparse_sites()). */
struct hk_sparse_site {
   uint32_t *word;
   uint32_t value;
};

static inline void
hk_cmd_note_alias_fd(struct hk_cmd_buffer *cmd)
{
   cmd->state.touches_alias_fd = true;
}

#define hk_cmd_note_alias_fd_buffer(cmd, buf)                                  \
   do {                                                                        \
      if (unlikely((buf) && (buf)->alias_fd))                                  \
         hk_cmd_note_alias_fd(cmd);                                            \
   } while (0)

#define hk_cmd_note_alias_fd_image(cmd, img)                                   \
   do {                                                                        \
      if (unlikely((img) && (img)->alias_fd))                                  \
         hk_cmd_note_alias_fd(cmd);                                            \
   } while (0)

void hk_cmd_note_alias_fd_dep(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *dep);

/* Whether an application dependency recorded now needs memory scope: as
 * hk_cdm_alias_scope(), and also, with host_alias.dynamic, in a command
 * buffer that waits for an event the host may set. Such a wait is the one way
 * an execution that already started can reach memory aliased after it
 * started (VUID-vkCmdWaitEvents2-pEvents-03839), and by then the CDM may
 * have read the records past the wait (about 256 bytes of stream on G17P),
 * so writing its sites comes too late. Setting an event, as DXVK does for
 * its event queries, lets nothing in. */
bool hk_cmd_alias_scope(struct hk_cmd_buffer *cmd);

/* After an application dependency was recorded into cs without memory scope
 * because hk_cmd_alias_scope() was false: with host_alias.dynamic, records
 * the stream's last record as a patch site, or, without such a record,
 * flushes with memory scope now. */
void hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Before emitting an AGX3 compute dispatch: if a prior pure-SSBO barrier
 * deferred its visibility flush and this dispatch consumes images/texels/
 * indirect/meta, or consumes ray traversal after an unflushed AS build in the
 * open stream (`needs_flush`), emit the strong flush now; otherwise retain the
 * sticky obligation across unrelated SSBO-only dispatches until a strong flush
 * or stream close. Mark `cdm_stream_has_images` only when the dispatch can
 * write PBE/images or non-AS meta state (`writes_images`). */
bool hk_agx3_shader_needs_ssbo_flush_for_cdm(
   struct hk_cmd_buffer *cmd, const struct hk_shader *s,
   const struct hk_linked_shader *linked);
bool hk_agx3_shader_writes_images_for_cdm(const struct hk_cmd_buffer *cmd,
                                          const struct hk_shader *s);
void hk_agx3_prepare_cdm_dispatch_ex(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs, bool needs_flush,
                                     bool writes_images);
void hk_agx3_prepare_cdm_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  bool uses_images);
bool hk_g17p_indirect_needs_ssbo_flush(const struct hk_device *dev,
                                       uint64_t sparse_map_addr);

/* Writes the command buffer's patch sites, once. Callers ensure no reset
 * runs concurrently; two writers write the same words. */
void hk_cmd_buffer_patch_alias_sites(struct hk_cmd_buffer *cmd);

/* Records the just-emitted reduced-word AGX2 barrier record at `word` as a
 * sparse patch site in cs's stream (hk_cdm_flush()). */
void hk_cdm_note_sparse_site(struct hk_cs *cs, uint32_t *word);

void hk_cmd_buffer_finalize_submit_flags(struct hk_cmd_buffer *cmd);

/* Writes each submitted command buffer's sparse patch sites, once
 * dev->sparse_used is set: an upgrade only strengthens the record. */
void hk_submit_patch_sparse_sites(struct hk_device *dev,
                                  struct vk_command_buffer *const *cmds,
                                  unsigned count);

enum hk_lazy_twin_site_kind {
   HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
   HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT,
   HK_LAZY_TWIN_SITE_AGX2_CDM,
   HK_LAZY_TWIN_SITE_FS2CS,
   HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
   HK_LAZY_TWIN_SITE_AGX2_VDM_VS,
   HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
   HK_LAZY_TWIN_SITE_HAL300_PPP_FS,
   HK_LAZY_TWIN_SITE_LEGACY_PPP_FS,
};

static inline bool
hk_lazy_twin_site_is_cdm(enum hk_lazy_twin_site_kind kind)
{
   return kind == HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT ||
          kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT ||
          kind == HK_LAZY_TWIN_SITE_AGX2_CDM ||
          kind == HK_LAZY_TWIN_SITE_FS2CS;
}

struct hk_lazy_twin_site {
   enum hk_lazy_twin_site_kind kind;
   struct hk_lazy_twin_ref *ref;
   struct hk_cs *cs;
   void *record;

   bool needs_border;
   bool needs_minmax;
   uint8_t lod_bias_trigger_mask;
   bool needs_long_texel;
   bool minmax_scoped;
   bool minmax_desc_buf;
   bool patched_minmax;
   uint8_t minmax_uab_count;
   uint32_t minmax_uab_first;
   uint32_t min_lod_unemulated_mask;

   uint64_t root_gpu;
   const void *root_cpu;
   uint32_t root_size;

   union {
      struct {
         uint64_t texture_pointers;
         uint32_t global_size[3];
         uint16_t local_size[3];
         const void *push_cpu;
         uint16_t push_min_B;
         uint16_t push_size_B;
         uint8_t cdm_mode;
         bool coalesced_local;
         bool split_local;
         bool in_threads;
         bool g15_hal200_launch;
      } comp;
      struct {
         struct hk_fast_link_key_vs link_key;
         bool use_only_linked;
         uint32_t uvs_flat;
         uint32_t uvs_linear;
         uint64_t draw_params;
         uint64_t draw_id_ptr;
         const void *vb_base_cpu;
         const void *vb_clamp_cpu;
         const void *push_cpu;
         uint16_t vb_base_B;
         uint16_t vb_clamp_B;
         uint16_t push_min_B;
         uint16_t push_size_B;
         /* AGX3 VDM state update inputs (invariant across border/minLod twin) */
         enum agx_vdm_state_update_draw_path draw_path;
         bool rasterization_enabled;
         uint8_t provoking;
         bool primitive_id;
         bool ordinary;
         bool selector_valid;
         uint32_t selector;
      } vs;
      struct {
         struct hk_fast_link_key_fs link_key;
         uint8_t samples;
         uint8_t pass_type;
         bool uses_blend_constant;
         struct agx_tilebuffer_layout tilebuffer;
         uint64_t spilled_rt_descs_gpu;
         const void *blend_cpu;
         struct agx_ppp_hal200_fragment_fields hal200_fields;
         /* The site drew the first-provoking-fan form (gfx->first_fan). */
         bool first_fan;
      } fs;
      struct {
         struct hk_lazy_twin_ref *vs_ref;
         struct hk_lazy_twin_ref *fs_ref;
         struct hk_fs2cs_key key;
         uint32_t global_size[3];
         uint16_t local_size[3];
      } fs2cs;
   };
};

/* Thread-safe device-level bump allocator for submit-time lazy-twin patching.
 * Never touches cmd->pool (which may be recording another CB concurrently). */
struct hk_lazy_twin_patch_alloc {
   struct hk_device *dev;
   struct hk_cmd_buffer *cmd;
   struct agx_bo *bo;
   uint8_t *map;
   uint64_t base;
   uint32_t offset;
   uint32_t capacity;
   bool cached;
};

struct hk_lazy_twin_staged_patch {
   void *dst;
   struct hk_cs *cs;
   uint8_t bytes[40];
   uint8_t size;
   uint8_t offset; /* byte offset inside dst (e.g. 0, or 12 for HAL300 PPP) */
   uint8_t extra_offset;
   uint8_t extra_size;
   uint8_t extra_bytes[8];
   mesa_shader_stage hw_stage;
   bool has_scratch;
   bool has_preamble_scratch;
   bool uses_sampler_heap;
   uint32_t max_scratch_size;
   bool has_m5_compute_res;
   uint32_t m5_scratch_B;
   uint32_t m5_shared_B;
   uint32_t m5_threads;
   bool has_m5_render_res;
   bool m5_vertex_tps;
   uint32_t m5_render_primary_B;
   uint32_t m5_render_secondary_B;
   bool has_g18_compute_res;
   struct drm_asahi_g18_compute_resources g18_compute_res;
   bool has_g18_render_res;
   uint32_t g18_render_nr_gprs;
   uint32_t g18_render_scratch_B;
   uint32_t g18_render_staging_halfs;
};

struct agx_ptr hk_lazy_twin_patch_alloc_bytes(
   struct hk_lazy_twin_patch_alloc *alloc, uint32_t size, uint32_t alignment);
void hk_lazy_twin_patch_retain_bo(struct hk_lazy_twin_patch_alloc *alloc,
                                  struct agx_bo *bo);
uint64_t hk_lazy_twin_patch_build_root(
   struct hk_lazy_twin_patch_alloc *alloc, const struct hk_lazy_twin_site *site,
   const struct hk_shader *twin_s, mesa_shader_stage stage,
   const struct hk_root_descriptor_table **root_cpu_out);

void hk_cmd_lazy_twin_site_init_minmax(struct hk_cmd_buffer *cmd,
                                       struct hk_lazy_twin_site *site,
                                       const struct hk_descriptor_state *desc,
                                       uint16_t minmax_set_mask);
void hk_cmd_buffer_note_lazy_twin_site(struct hk_cmd_buffer *cmd,
                                       const struct hk_lazy_twin_site *site);

static inline void
hk_cmd_buffer_retarget_lazy_twin_sites(struct hk_cmd_buffer *cmd,
                                       const struct hk_cs *from_cs,
                                       struct hk_cs *to_cs)
{
   util_dynarray_foreach(&cmd->lazy_twin_sites, struct hk_lazy_twin_site,
                         site) {
      if (!hk_lazy_twin_site_is_cdm(site->kind))
         continue;
      if (site->cs == from_cs)
         site->cs = to_cs;
   }
}

static inline void
hk_cmd_buffer_move_lazy_twin_sites(struct hk_cmd_buffer *cmd,
                                   const struct hk_cs *from_cs,
                                   struct hk_cs *to_cs, const void *from,
                                   const void *from_end, uint8_t *to,
                                   size_t skip)
{
   util_dynarray_foreach(&cmd->lazy_twin_sites, struct hk_lazy_twin_site,
                         site) {
      if (!hk_lazy_twin_site_is_cdm(site->kind))
         continue;
      if (site->cs == from_cs)
         site->cs = to_cs;
      const uint8_t *rec = (const uint8_t *)site->record;
      if (rec < (const uint8_t *)from || rec >= (const uint8_t *)from_end)
         continue;
      const size_t offset = rec - (const uint8_t *)from;
      assert(offset >= skip);
      site->record = to + offset - skip;
   }
}
void hk_cmd_buffer_reset_lazy_twin_sites(struct hk_cmd_buffer *cmd);
VkResult hk_cmd_buffer_patch_lazy_twin_sites(struct hk_cmd_buffer *cmd,
                                             bool force_full);

bool hk_patch_compute_lazy_twin_site(struct hk_device *dev,
                                     struct hk_lazy_twin_patch_alloc *alloc,
                                     const struct hk_lazy_twin_site *site,
                                     struct hk_api_shader *twin,
                                     struct hk_lazy_twin_staged_patch *out);
bool hk_patch_fs2cs_lazy_twin_site(struct hk_device *dev,
                                   struct hk_lazy_twin_patch_alloc *alloc,
                                   const struct hk_lazy_twin_site *site,
                                   struct hk_api_shader *vs_twin,
                                   struct hk_api_shader *fs_twin,
                                   struct hk_lazy_twin_staged_patch *out);
bool hk_patch_graphics_lazy_twin_site(struct hk_device *dev,
                                      struct hk_lazy_twin_patch_alloc *alloc,
                                      const struct hk_lazy_twin_site *site,
                                      struct hk_api_shader *twin,
                                      struct hk_lazy_twin_staged_patch *out);
void hk_m5_compute_resources(struct hk_cs *cs, uint32_t scratch_B,
                             uint32_t secondary_B, uint32_t shared_B,
                             uint32_t threads);
void hk_m5_note_render_stage_resource(const struct hk_device *dev,
                                      struct hk_cs *cs, bool fragment,
                                      uint32_t primary_B,
                                      uint32_t secondary_B);
void hk_cmd_note_fs_lazy_twin_site(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs,
   enum hk_lazy_twin_site_kind kind, void *record,
   const struct agx_ppp_hal200_fragment_fields *hal200_fields);
struct hk_robust_index_batch;
uint32_t hk_agx3_emit_indirect_multi(struct hk_cmd_buffer *cmd,
                                     const struct agx_draw *template_draw,
                                     uint64_t buffer, uint32_t stride,
                                     uint32_t start, uint32_t draw_count,
                                     struct hk_robust_index_batch *batch);
bool hk_agx3_draw_indirect_gpu(struct hk_cmd_buffer *cmd, uint64_t in,
                               uint64_t count_addr, uint32_t max_draw_count,
                               uint32_t stride, bool indexed,
                               bool require_coalesce);
size_t hk_agx2_vs_usc_max_size(const struct hk_shader *s);
size_t hk_agx2_pack_vs_usc_into(uint8_t *dst, size_t dst_size,
                                const struct hk_shader *s,
                                const struct hk_linked_shader *linked,
                                uint64_t root_ptr, uint64_t draw_params,
                                uint64_t draw_id_ptr,
                                size_t *draw_params_off_out,
                                size_t *draw_id_off_out,
                                unsigned *vbo_count_out);
uint64_t hk_lazy_twin_upload_agx3_graphics_program(
   struct hk_device *dev, struct hk_lazy_twin_patch_alloc *alloc,
   struct hk_shader *s, struct hk_linked_shader *linked, uint64_t root_ptr,
   const struct hk_root_descriptor_table *root_cpu,
   const struct hk_lazy_twin_site *site);
uint64_t hk_lazy_twin_upload_agx2_fs_usc(
   struct hk_device *dev, struct hk_lazy_twin_patch_alloc *alloc,
   const struct hk_shader *s, const struct hk_linked_shader *linked,
   uint64_t root_ptr, const struct hk_lazy_twin_site *site);
bool hk_lazy_twin_dma_ranges(const struct hk_root_descriptor_table *root_cpu,
                             const struct hk_shader *s, uint64_t root_ptr,
                             struct agx3_ioto_uniform_range *ranges,
                             size_t max_ranges, size_t *count_io);

/* Depth layers that hold one value (struct hk_zclear_state). */
struct hk_image;
bool hk_zclear_device_enabled(const struct hk_device *dev);
void hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi);
void hk_zclear_write_image(struct hk_cmd_buffer *cmd,
                           const struct hk_image *image);
void hk_zclear_write_layers(struct hk_cmd_buffer *cmd,
                            const struct hk_image *image, unsigned plane,
                            unsigned first, unsigned count);
void hk_zclear_set(struct hk_cmd_buffer *cmd, const struct hk_image *image,
                   unsigned plane, unsigned first, unsigned count,
                   uint32_t value);
void hk_zclear_begin_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info);
void hk_zclear_resolve_mode(struct hk_device *dev,
                            struct vk_command_buffer *const *cmds,
                            unsigned count, bool enabled);
void hk_zclear_resolve(struct hk_device *dev,
                       struct vk_command_buffer *const *cmds, unsigned count);

static inline void
hk_zclear_write_all(struct hk_cmd_buffer *cmd, enum hk_zclear_stat why)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled)
      return;
   /* Unknown pre-graphics work runs ahead of the open render pass: do not
    * let that pass skip its depth load. */
   if (why == HK_ZCLEAR_STAT_ALL_PRE_GFX && cmd->current_cs.gfx)
      cmd->current_cs.gfx->zclear.use = HK_ZCLEAR_USE_NONE;
   if (z->wrote_unknown && !z->layer_count)
      return;
   hk_zclear_stat_inc(why);
   z->wrote_unknown = true;
   z->layer_count = 0;
}

/* An application's compute shader is dispatched: it may write whatever
 * buffer or storage image it is given. */
static inline void
hk_zclear_write_shader(struct hk_cmd_buffer *cmd)
{
   struct hk_zclear_state *z = &cmd->zclear;
   if (!z->enabled)
      return;
   if (!z->wrote_shader)
      hk_zclear_stat_inc(HK_ZCLEAR_STAT_SHADER);
   z->wrote_shader = true;
   for (unsigned i = 0; i < z->layer_count; ++i)
      z->layers[i].exposed = true;
}

/* The compute work recorded until the matching end writes only memory the
 * driver owns (its heaps, command memory, query pools), or ranges the
 * caller passes to hk_zclear_write() itself. */
static inline void
hk_zclear_internal_begin(struct hk_cmd_buffer *cmd)
{
   cmd->zclear.internal_depth++;
}

static inline void
hk_zclear_internal_end(struct hk_cmd_buffer *cmd)
{
   assert(cmd->zclear.internal_depth > 0);
   cmd->zclear.internal_depth--;
}

/* Whether this render stream starts its depth tiles from the value its
 * layer holds, for the submission hk_zclear_resolve() last ran for. */
static inline bool
hk_zclear_stream_starts(const struct hk_cs *cs)
{
   return cs->zclear.use && cs->zclear.start_from_value &&
          cs->g17p_pass_begins && !cs->m5_continued_pass &&
          !cs->m5_shader_writes_memory &&
          cs->cr.depth.buffer == cs->zclear.layer.data.lo &&
          cs->cr.depth.meta != 0 &&
          (cs->zclear.layer.meta.lo == 0 ||
           cs->cr.depth.meta == cs->zclear.layer.meta.lo);
}

/* Transfer entry points bracket their recording so the streams they create
 * belong to the transfer stage class (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT and
 * its sub-stages). Nesting is fine: meta helpers re-enter through the
 * dispatch table. */
static inline void
hk_sync_xfer_begin(struct hk_cmd_buffer *cmd)
{
   /* An outermost transfer without a known destination may write anything
    * (hk_sync_note_xfer_write()). */
   if (cmd->sync.xfer_depth++ == 0)
      cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){ .img_bloom = UINT64_MAX };
   else
      cmd->sync.xfer_dst.img_bloom = UINT64_MAX;
}

static inline void
hk_sync_xfer_begin_dst_bloom(struct hk_cmd_buffer *cmd, uint64_t lo,
                             uint64_t hi, bool device_address,
                             uint64_t img_bloom)
{
   struct hk_sync_xfer_dst *dst = &cmd->sync.xfer_dst;
   /* The destination is written now in recording order, whenever the
    * streams that write it run. A nested transfer keeps the outer transfer's
    * destination range for sync tracking, and notes its own range here when
    * lo < hi; an unknown-destination inner transfer falls back via the
    * outermost transfer or write_all when it does not write inside the outer
    * destination. */
   if (lo < hi)
      hk_zclear_write(cmd, lo, hi);
   if (cmd->sync.xfer_depth++ == 0) {
      *dst = (struct hk_sync_xfer_dst){
         .lo = lo,
         .hi = hi,
         .img_bloom = img_bloom,
         .valid = lo < hi,
         .device_address = device_address,
         .img_bloom_known = true,
      };
   } else {
      if (dst->valid && lo < hi) {
         dst->lo = MIN2(dst->lo, lo);
         dst->hi = MAX2(dst->hi, hi);
         dst->device_address |= device_address;
      }
      dst->img_bloom = dst->img_bloom_known ? (dst->img_bloom | img_bloom)
                                            : UINT64_MAX;
   }
}

/* As hk_sync_xfer_begin(), for a transfer whose writes stay inside the GPU
 * VA range [lo, hi). device_address says shaders may also reach the range
 * through a buffer device address. A nested transfer widens the range of the
 * outermost one. */
static inline void
hk_sync_xfer_begin_dst(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi,
                       bool device_address)
{
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, device_address, 0);
}

static inline void
hk_sync_xfer_end(struct hk_cmd_buffer *cmd)
{
   assert(cmd->sync.xfer_depth > 0);
   if (--cmd->sync.xfer_depth == 0)
      cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){0};
}

/* The latest stream of best and every noted stream: graphics work that may
 * access memory this command buffer cannot see. */
static inline struct hk_cs *
hk_sync_xfer_match_all(const struct hk_cmd_buffer *cmd, struct hk_cs *best)
{
   return hk_sync_later(best, cmd->sync.xfer_latest_cs);
}

/* The latest stream of best and the noted streams that write [lo, hi).
 * Rejects ranges outside the [xfer_min_lo, xfer_max_hi) bounding box in O(1)
 * without scanning xfer_writes[]. Empty ranges (lo == hi) never match a known
 * write; wrapped ranges (lo > hi) conservatively match all pending transfers. */
static inline struct hk_cs *
hk_sync_xfer_match(const struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi,
                   struct hk_cs *best)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (unlikely(lo >= hi)) {
      if (lo == hi)
         return st->xfer_any ? hk_sync_later(best, st->xfer_any) : best;
      return hk_sync_xfer_match_all(cmd, best);
   }
   if (likely(lo >= st->xfer_max_hi || hi <= st->xfer_min_lo))
      return st->xfer_any ? hk_sync_later(best, st->xfer_any) : best;
   return hk_sync_xfer_match_slow(cmd, lo, hi, best);
}

/*
 * One reservation inside the Ioto arena: where the program is to be composed,
 * and the address the composer must be given for it.
 */
struct hk_ioto_reservation {
   void *map;
   uint64_t va;
};

/*
 * Reserve `size` bytes of executable USC-window space for one Ioto program.
 * On failure the command buffer error is already set.
 */
bool hk_cmd_reserve_ioto_program_slow(struct hk_cmd_buffer *cmd, size_t size,
                                      const char *label,
                                      struct hk_ioto_reservation *reservation);

/* AGX_IOTO_PROGRAM_ALIGNMENT, checked in hk_ioto_arena.c. */
#define HK_IOTO_PROGRAM_ALIGNMENT 64u

static inline bool
hk_cmd_reserve_ioto_program(struct hk_cmd_buffer *cmd, size_t size,
                            const char *label,
                            struct hk_ioto_reservation *reservation)
{
   /* The placement hk_ioto_arena_place() computes, in the current chunk. */
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   if (likely(reservation && size != 0 && size <= UINT32_MAX && arena->map &&
              arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity &&
                 (uint32_t)size <= arena->capacity - offset)) {
         *reservation = (struct hk_ioto_reservation){
            .map = arena->map + offset,
            .va = arena->base + offset,
         };
         arena->cursor = offset + (uint32_t)size;
         return true;
      }
   }

   return hk_cmd_reserve_ioto_program_slow(cmd, size, label, reservation);
}

/*
 * Publish the `length` bytes composed at reservation->map and return the
 * reserved address for the launch record.
 */
uint64_t hk_cmd_publish_ioto_program(struct hk_cmd_buffer *cmd,
                                     const struct hk_ioto_reservation *
                                        reservation,
                                     size_t length);

/* Clean the current chunk's programs from the CPU cache (cached command
 * memory); hk_cmd_buffer_publish_cached_uploads() fences it. */
bool hk_ioto_arena_clean(struct hk_cmd_buffer *cmd);

/* Release the arena's bookkeeping. The chunks themselves are in large_bos. */
void hk_ioto_arena_finish(struct hk_cmd_buffer *cmd);

VK_DEFINE_HANDLE_CASTS(hk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops hk_cmd_buffer_ops;

static inline struct hk_cmd_pool *
hk_cmd_buffer_pool(struct hk_cmd_buffer *cmd)
{
   return (struct hk_cmd_pool *)cmd->vk.pool;
}

/* Whether the current blend state reads the blend constants. Derived from
 * the dynamic graphics state at each use rather than cached: the fragment
 * stage program (its blend-constant uniform range) is built by bind-time and
 * BeginRendering preparation as well as by the draw, and that preparation
 * runs before the draw-time dirty-state flush. A cached copy refreshed only
 * by that flush was stale there, so the first draw after a blend-equation
 * change published a fragment program without the blend-constant range and
 * the epilog read unwritten uniforms. Blend-constant value changes dirty and
 * re-upload the root (invalidating prepared->valid and moving the root
 * address), while changes in whether an epilog reads blend constants change
 * linked_fs. */
static inline bool
hk_uses_blend_constant(const struct vk_color_blend_state *cb)
{
   static_assert(VK_BLEND_FACTOR_CONSTANT_COLOR + 3 ==
                    VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
                 "constant factors are contiguous");

   for (unsigned i = 0; i < cb->attachment_count; ++i) {
      const unsigned factors[] = {
         cb->attachments[i].src_color_blend_factor,
         cb->attachments[i].src_alpha_blend_factor,
         cb->attachments[i].dst_color_blend_factor,
         cb->attachments[i].dst_alpha_blend_factor,
      };

      for (unsigned j = 0; j < ARRAY_SIZE(factors); ++j) {
         if (factors[j] >= VK_BLEND_FACTOR_CONSTANT_COLOR &&
             factors[j] <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA)
            return true;
      }
   }

   return false;
}

/* Upper bound on rasterized output primitives emitted per input primitive by a
 * geometry shader, or UINT64_MAX if unbounded (multistream or unknown mode).
 * poly_nir_lower_gs() already folds gs.invocations into gsi->max_indices. */
static inline uint64_t
hk_gs_max_output_primitives(const struct poly_gs_info *gsi)
{
   if (!gsi || gsi->multistream)
      return UINT64_MAX;

   const uint64_t idx = gsi->max_indices;
   switch (gsi->mode) {
   case MESA_PRIM_POINTS:
      return idx;
   case MESA_PRIM_LINES:
      return idx / 2;
   case MESA_PRIM_LINE_STRIP:
      return idx >= 1 ? idx - 1 : 0;
   case MESA_PRIM_TRIANGLES:
      return idx / 3;
   case MESA_PRIM_TRIANGLE_STRIP:
      return idx >= 2 ? idx - 2 : 0;
   default:
      return UINT64_MAX;
   }
}

/* An upper bound of the primitives one view of an API draw submits, or
 * UINT64_MAX when recording cannot bound it: an indirect count, tessellation
 * stages, multistream GS, or overflowing GS output amplification.
 * Primitive restart only lowers the true count; adjacency topologies without a
 * geometry shader rasterize their base primitives and are conservatively
 * counted as one primitive per vertex. */
static inline uint64_t
hk_draw_primitive_bound(const struct hk_cmd_buffer *cmd,
                        const struct agx_draw *draw)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (agx_is_indirect(draw->b) || gfx->shaders[MESA_SHADER_TESS_EVAL])
      return UINT64_MAX;

   const struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   const uint64_t n = draw->b.count[0];
   uint64_t primitives;
   switch (cmd->vk.dynamic_graphics_state.ia.primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      primitives = n / 2;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      primitives = n >= 1 ? n - 1 : 0;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      primitives = n / 3;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      primitives = n >= 2 ? n - 2 : 0;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      primitives = gs ? n / 4 : n;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      primitives = gs ? (n >= 3 ? n - 3 : 0) : n;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      primitives = gs ? n / 6 : n;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      primitives = gs ? (n >= 6 ? (n - 4) / 2 : 0) : n;
      break;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return UINT64_MAX;
   default:
      primitives = n;
      break;
   }

   /* Both factors are below 2^32, so the product fits. */
   const uint64_t input_prims = primitives * draw->b.count[1];
   if (!gs)
      return input_prims;

   if (gfx->conservative_gs)
      return UINT64_MAX;

   const uint64_t max_out =
      hk_gs_max_output_primitives(&gs->variants[HK_GS_VARIANT_COUNT].info.gs);
   if (max_out == UINT64_MAX)
      return UINT64_MAX;
   if (max_out > 0 && input_prims > UINT64_MAX / max_out)
      return UINT64_MAX;
   return input_prims * max_out;
}

static inline bool
hk_cmd_uses_blend_constant(const struct hk_cmd_buffer *cmd)
{
   return hk_uses_blend_constant(&cmd->vk.dynamic_graphics_state.cb);
}

/*
 * The hardware vertex shader is supplied by the last geometry stage. The
 * geometry pipeline is vertex->tess->geometry so we search backwards.
 */
static inline struct hk_shader *
hk_bound_hw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];

   /* A chained conservative passthrough GS rasterizes the dilated triangles
    * emitted after a user geometry shader or compute mesh shader. */
   if (gfx->conservative_gs)
      return &gfx->conservative_gs->variants[HK_GS_VARIANT_RAST];

   /* A mesh pipeline has no vertex, tessellation or geometry stage; its
    * native mesh variant is the hardware vertex program. */
   if (mesh)
      return &mesh->variants[HK_MESH_VARIANT_MAIN];
   else if (gs)
      return &gs->variants[HK_GS_VARIANT_RAST];
   else if (tes)
      return &tes->variants[HK_VS_VARIANT_HW];
   else
      return &vs->variants[HK_VS_VARIANT_HW];
}

static inline struct hk_shader *
hk_bound_sw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);

   /* Mesh pipelines: the raster variant is both the hardware and the only
    * vertex program (no attributes, no prolog remap). */
   if (!vs)
      return hw_vs;

   if (hw_vs == &vs->variants[HK_VS_VARIANT_HW])
      return hw_vs;
   else
      return hk_api_shader_sw_vs(vs);
}

static inline struct hk_shader *
hk_bound_sw_vs_before_gs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *api = tes ?: vs;

   /* Mesh pipelines have no software vertex stage. */
   if (!api)
      return NULL;

   return hk_api_shader_sw_vs(api);
}

struct agx_ptr hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                       struct hk_uploader *uploader,
                                       uint32_t size, uint32_t alignment,
                                       enum hk_cmd_bo_type type);

struct agx_ptr hk_pool_alloc_from_slow_cached(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type,
                                              bool *cpu_cached_out);

/* Bump allocation from the uploader's current BO; a new BO or a large
 * allocation takes hk_pool_alloc_from_slow(). */
static inline struct agx_ptr
hk_pool_alloc_from(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                   uint32_t size, uint32_t alignment,
                   enum hk_cmd_bo_type type)
{
   assert(alignment > 0);
   const uint32_t offset = align(uploader->offset, alignment);
   if (likely(uploader->map != NULL && offset <= uploader->capacity &&
              size <= uploader->capacity - offset)) {
      uploader->offset = offset + size;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   return hk_pool_alloc_from_slow(cmd, uploader, size, alignment, type);
}

static inline struct agx_ptr
hk_pool_alloc_from_cached(struct hk_cmd_buffer *cmd,
                          struct hk_uploader *uploader, uint32_t size,
                          uint32_t alignment, enum hk_cmd_bo_type type,
                          bool *cpu_cached_out)
{
   assert(alignment > 0);
   const uint32_t offset = align(uploader->offset, alignment);
   if (likely(uploader->map != NULL && offset <= uploader->capacity &&
              size <= uploader->capacity - offset)) {
      uploader->offset = offset + size;
      *cpu_cached_out = uploader->cpu_cached;
      return (struct agx_ptr){
         .gpu = uploader->base + offset,
         .cpu = uploader->map + offset,
      };
   }

   return hk_pool_alloc_from_slow_cached(cmd, uploader, size, alignment, type,
                                         cpu_cached_out);
}

struct agx_ptr hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                                uint32_t alignment);
struct agx_ptr hk_pool_vdm_primary_alloc(struct hk_cmd_buffer *cmd,
                                         uint32_t size, uint32_t alignment);

uint64_t hk_g17p_vdm_compact(struct hk_cmd_buffer *cmd, uint64_t primary);
uint64_t hk_g17p_vdm_alias(struct hk_cmd_buffer *cmd, uint64_t primary);

uint64_t hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                        uint32_t size, uint32_t alignment);

/*
 * G17P does not honour the low five bits of the texture-table pointer that
 * the combined-sampler ABIs publish in uniform halves 0..3: the 32-byte
 * texture state is read as if the pointer were 32-byte aligned.  Sampled-image
 * descriptors only have 8-byte alignment and a 72-byte stride in a descriptor
 * set, so set address + binding offset is generally not a valid table
 * pointer.  Measured on G17P with vkCmdBlitImage of D32_SFLOAT_S8_UINT, whose
 * pushed set holds the depth and stencil texture words at offsets 72 and 144:
 * every depth and stencil texel read back wrong, and when the qword before
 * the stencil texture word (the depth descriptor's last qword) was nonzero the
 * texture unit's read faulted (VM error at 0x40000000000, VK_ERROR_DEVICE_LOST
 * in Pokemon Scarlet).  The same descriptor bytes published at a 32-byte
 * aligned address -- including 32 mod 64 -- read back exactly and never
 * faulted, while 8 and 16 mod 32 still read back wrong.
 *
 * Returns texture_va when it is already aligned, otherwise the address of a
 * 32-byte-aligned command-buffer copy of the descriptor record (texture word
 * plus the software fields after it, which descriptor crawls through the
 * same pointer may read), or 0 on allocation failure.  The ABIs using this
 * that need a copy are not selected when sampled-image update-after-bind is
 * enabled.  The direct txf ABI may still publish an already aligned live set
 * pointer in that case.  The combined-sampler ABIs also snapshot the
 * descriptor's sampler index at record time, so their copies hold what the set
 * holds when the commands execute.
 */
#define HK_G17P_TEXTURE_STATE_ALIGN 32

/* Bytes of the record hk_g17p_texture_state_pointer() copies when its
 * available_B bytes start at a misaligned texture word. */
static inline uint32_t
hk_g17p_texture_state_copy_B(uint32_t available_B)
{
   return MIN2(available_B,
               (uint32_t)sizeof(struct hk_sampled_image_descriptor));
}

uint64_t hk_g17p_texture_state_pointer(struct hk_cmd_buffer *cmd,
                                       uint64_t texture_va,
                                       const void *descriptor,
                                       uint32_t available_B);
uint64_t hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data,
                            uint32_t size, uint32_t alignment);

/* Keep externally owned storage referenced by recorded GPU commands alive for
 * the command-buffer lifetime. Repeated uses of the same BO are deduplicated.
 */
void hk_cmd_buffer_retain_bo(struct hk_cmd_buffer *cmd, struct agx_bo *bo);
void hk_cmd_buffer_release_bos(struct hk_cmd_buffer *cmd,
                               struct agx_device *dev);

static inline struct agx_ptr
hk_pool_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_from(cmd, &cmd->uploader.main, size, alignment,
                             HK_CMD_BO_MAIN);
}

/* Barrier, selected launch, trailing barrier and Stream Return. */
#define HK_RT_LAUNCH_SLOT_B (13u * sizeof(uint32_t))

static inline struct agx_ptr
hk_pool_alloc_rt_launch(struct hk_cmd_buffer *cmd)
{
   /* The CDM fetches ahead of Stream Return. Keep the same mapped tail as
    * a regular control stream, even if the slot fits in the last cache line
    * of the upload BO. Later uploads can still use those bytes.
    */
   const uint32_t reserve = HK_RT_LAUNCH_SLOT_B + HK_CS_SPACE_PADDING;
   struct agx_ptr slot = hk_pool_alloc(cmd, reserve, 64);
   struct hk_uploader *u = &cmd->uploader.main;
   if (slot.cpu && (uint8_t *)slot.cpu + reserve == u->map + u->offset)
      u->offset -= HK_CS_SPACE_PADDING;

   return slot;
}

static inline struct agx_ptr
hk_pool_usc_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_from(cmd, &cmd->uploader.usc, size, alignment,
                             HK_CMD_BO_USC);
}

/*
 * Allocate a payload that a VDM record references through its 40-bit pointer.
 * HAL200 draw-state fields are narrower than the VDM control-stream pointer,
 * so those payloads retain a device-global low alias. Control-stream roots
 * themselves use the constrained main heap directly.
 */
static inline struct agx_ptr
hk_pool_vdm_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Bump-allocate from the current VDM chunk and derive its compact pointer
    * from the chunk's alias.  Allocations never overlap, so this is the
    * address hk_g17p_vdm_compact() resolves through the chunk's
    * hk_vdm_allocation; anything else takes the general path below. */
   struct hk_uploader *vdm = &cmd->uploader.vdm;
   const uint32_t vdm_offset = align(vdm->offset, alignment);
   uint32_t vdm_compact;
   if (likely(vdm->map && vdm_offset <= vdm->capacity &&
              size <= vdm->capacity - vdm_offset &&
              hk_g17p_vdm_low_window_enabled(&dev->dev) &&
              agx_g17p_vdm_alias_compact_inline(vdm->vdm_alias + vdm_offset,
                                                &vdm_compact) &&
              vdm_compact != 0)) {
      vdm->offset = vdm_offset + size;
      return (struct agx_ptr){
         .gpu = vdm_compact,
         .cpu = vdm->map + vdm_offset,
      };
   }

   struct agx_ptr T = hk_pool_vdm_primary_alloc(cmd, size, alignment);

   if (T.gpu && hk_g17p_vdm_low_window_enabled(&dev->dev)) {
      T.gpu = hk_g17p_vdm_compact(cmd, T.gpu);
      if (!T.gpu) {
         vk_command_buffer_set_error(&cmd->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
         T.cpu = NULL;
      }
   }

   return T;
}

bool hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_cs_add_direct_resolves(const struct hk_device *dev,
                               const struct hk_rendering_state *render,
                               struct hk_cs *cs);
void hk_cs_capture_fragment_attachments(const struct hk_device *dev,
                                        const struct hk_rendering_state *render,
                                        struct hk_cs *cs);
/* A depth/stencil clear touched the pass's attachment (ZLS elision). */
void hk_g17p_note_depth_clear(struct hk_cmd_buffer *cmd,
                              VkImageAspectFlags aspects);

uint64_t hk_default_sample_positions(unsigned nr_samples);

void hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why);

/* Dispatch the buffer copies queued by vkCmdCopyBuffer2 (hk_copy_pending).
 * Called on entry to every command that is not such a copy and may record
 * work or a dependency, before it changes any state. */
void hk_copy_pending_flush(struct hk_cmd_buffer *cmd);
void hk_tiled_upload_pending_flush(struct hk_cmd_buffer *cmd);

static inline void
hk_copy_pending_drain_buffers(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->copy_pending.batch.count))
      hk_copy_pending_flush(cmd);
}

static inline void
hk_tiled_upload_pending_drain(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->tiled_upload_pending.count))
      hk_tiled_upload_pending_flush(cmd);
}

static inline void
hk_copy_pending_drain(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->copy_pending.batch.count))
      hk_copy_pending_flush(cmd);
   if (unlikely(cmd->tiled_upload_pending.count))
      hk_tiled_upload_pending_flush(cmd);
}

/* A dependency that only orders transfer commands among themselves keeps
 * the queued copies open (hk_cmd_meta.c). */
bool hk_copy_pending_barrier_keeps(const VkDependencyInfo *dep);
#define hk_flush_deferred_clears(cmd) hk_flush_deferred_clears_why(cmd, __func__)

/* As hk_flush_deferred_clears(), for the deferred clears a render pass that
 * is being recorded did not absorb. */
void hk_flush_deferred_clears_before_render(struct hk_cmd_buffer *cmd);

/* Flush only deferred clears that conflict with `info`, became visible or
 * WAW-ordered to non-attachment stages, have no kept VDM stream, or overflow
 * the deferred-clear array; disjoint kept-VDM clears stay deferred across
 * vkCmdBeginRendering so back-to-back ClearRTV passes accumulate and absorb
 * into the following multi-RT pass (or batch into one CDM stream at EndCB). */
void hk_flush_deferred_clears_for_render(struct hk_cmd_buffer *cmd,
                                         const VkRenderingInfo *info);

/* Aspects of the depth/stencil image of the pending store are overwritten as a
 * whole before anything read them: drop those aspect stores (see
 * hk_take_pending_z_store()). */
static inline void
hk_kill_pending_z_store_aspects(struct hk_cmd_buffer *cmd,
                                VkImageAspectFlags kill_aspects)
{
   struct hk_pending_z_store *p = &cmd->state.pending_z_store;
   const VkImageAspectFlags kill = p->aspects & kill_aspects;
   if (!p->cs || !kill)
      return;

   agx_unpack(NULL, &p->cs->cr.zls_control, ZLS_CONTROL, control);
   if (kill & VK_IMAGE_ASPECT_DEPTH_BIT) {
      control.z_store = false;
      p->empty_tiles_z = false;
   }
   if (kill & VK_IMAGE_ASPECT_STENCIL_BIT) {
      control.s_store = false;
      p->empty_tiles_s = false;
   }
   agx_pack(&p->cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg = control;
   }

   p->aspects &= ~kill;
   p->cs->cr.process_empty_tiles =
      p->empty_tiles_other || p->empty_tiles_z || p->empty_tiles_s;
   if (!p->aspects)
      p->cs = NULL;
}
bool hk_deferred_clear_barrier_flushes(const struct hk_cmd_buffer *cmd,
                                       const VkDependencyInfo *info);
bool hk_deferred_clear_note_barrier(struct hk_cmd_buffer *cmd,
                                    const VkDependencyInfo *info);
void hk_deferred_clears_hold_buffer(struct hk_cmd_buffer *cmd, uint64_t addr,
                                    uint64_t size);
bool hk_defer_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                    VkImageAspectFlags aspects, const VkClearValue *value,
                    uint32_t range_count, const VkImageSubresourceRange *ranges);
const VkRenderingInfo *
hk_take_deferred_clears(struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
                        VkRenderingInfo *copy,
                        VkRenderingAttachmentInfo *color,
                        VkRenderingAttachmentInfo *depth,
                        VkRenderingAttachmentInfo *stencil);

/* Whether every pending deferred clear in `cmd` is already embodied by the
 * kept clear-only VDM stream `cs` (and at least one entry is pending). */
static inline bool
hk_deferred_clears_owned_by_vdm(const struct hk_cmd_buffer *cmd,
                                const struct hk_cs *cs)
{
   if (!cmd || !cs || !cmd->state.deferred_clear_count)
      return false;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].vdm_cs != cs)
         return false;
   }
   return true;
}

static inline bool
hk_deferred_clears_owned_by_vdm_unexposed(const struct hk_cmd_buffer *cmd,
                                          const struct hk_cs *cs)
{
   if (!hk_deferred_clears_owned_by_vdm(cmd, cs))
      return false;
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      if (cmd->state.deferred_clear[i].non_att_visible)
         return false;
   }
   return true;
}

void hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs);
void hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs);

/* Record the first command-buffer recording failure and its site without
 * pulling __vk_errorf from libvulkan_runtime into standalone unit tests. */
static inline VkResult
hk_cmd_buffer_record_error_at(struct hk_cmd_buffer *cmd, VkResult error,
                              const char *file, int line)
{
   assert(error != VK_SUCCESS);
   if (cmd->vk.record_result == VK_SUCCESS) {
      cmd->vk.record_result = error;
      cmd->vk.record_result_file = file;
      cmd->vk.record_result_line = line;
   }
   return error;
}

#define hk_cmd_buffer_set_error(cmd, error) \
   hk_cmd_buffer_record_error_at(cmd, error, __FILE__, __LINE__)

/* A control stream outside the command buffer's list of streams, on a root
 * of hk_cs_root_size() bytes. */
static inline void
hk_cs_record_dbias_scissor_site(struct hk_cs *cs, uint32_t *word,
                                uint16_t scissor, uint16_t depth_bias)
{
   if (unlikely(!word || cs->dbias_scissor_sites_oom))
      return;
   if (unlikely(!util_dynarray_ensure_cap(
          &cs->dbias_scissor_sites,
          cs->dbias_scissor_sites.size +
             sizeof(struct hk_dbias_scissor_site)))) {
      cs->dbias_scissor_sites_oom = true;
      return;
   }
   struct hk_dbias_scissor_site site = {
      .word = word,
      .scissor = scissor,
      .depth_bias = depth_bias,
   };
   util_dynarray_append(&cs->dbias_scissor_sites, site);
}

/* Puts the flush that a submission may start with at the start of an empty
 * compute stream, and the stream behind it. */
static inline void
hk_cs_put_host_write_flush(const struct hk_device *dev, struct hk_cs *cs)
{
   if (!dev->cdm_host_write_flush)
      return;

   assert(cs->current == cs->start);
   agx3_cmdstream_store_le32(cs->start, dev->cdm_host_write_flush);
   cs->start = cs->current = (uint8_t *)cs->start + HK_HOST_WRITE_FLUSH_SIZE;
   cs->addr += HK_HOST_WRITE_FLUSH_SIZE;
   cs->root_size -= HK_HOST_WRITE_FLUSH_SIZE;
   cs->host_write_flush = true;
}

static inline struct hk_cs *
hk_cs_create_at(struct hk_cmd_buffer *cmd, bool compute, struct agx_ptr root)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_cmd_pool *pool = cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
   size_t initial_size = hk_cs_root_size(dev->dev.chip, compute);

   /* Recycle a pool-owned hk_cs (keeping warm dynarray storage across resets)
    * when available to avoid per-stream heap traffic on steady-state recordings.
    *
    * struct hk_cs is partitioned into four contiguous sections:
    *   1. [0 .. tib): common CDM/VDM header and guard flags (always zeroed)
    *   2. [tib .. m5_ppp_emitted): graphics-only fields (zeroed for VDM only)
    *   3. [m5_ppp_emitted .. compute_resources): guarded tail buffers (never
    *      bulk-zeroed; attachment counts are cleared explicitly)
    *   4. [compute_resources .. end): recycled dynarrays (initialized only on
    *      fresh allocation; hk_cs_recycle() already clears them for reuse). */
   static_assert(offsetof(struct hk_cs, m5_ppp_emitted) >
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, compute_attachments) >
                    offsetof(struct hk_cs, fragment_attachments) &&
                 offsetof(struct hk_cs, compute_resources) >
                    offsetof(struct hk_cs, compute_attachments),
                 "hk_cs sections must stay ordered: common, graphics, tail, dynarrays");
   static_assert(offsetof(struct hk_cs, render_pack_has_full_programs) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, render_pack_zls_elided_aspects) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, m5_ppp_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, agx3_vdm_vs_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, agx2_vdm_vs_emitted_valid) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, m5_render_resources_last_size) <
                    offsetof(struct hk_cs, tib) &&
                 offsetof(struct hk_cs, oq_pending_count) <
                    offsetof(struct hk_cs, tib),
                 "guard flags must sit in the zeroed common prefix of hk_cs");

   struct hk_cs *cs;
   if (pool && !list_is_empty(&pool->free_cs)) {
      cs = list_first_entry(&pool->free_cs, struct hk_cs, node);
      list_del(&cs->node);
      pool->num_free_cs--;
   } else {
      cs = malloc(sizeof(*cs));
      if (!cs) {
         hk_cmd_buffer_set_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      cs->compute_resources = UTIL_DYNARRAY_INIT;
      cs->render_resources = UTIL_DYNARRAY_INIT;
      cs->imm_writes = UTIL_DYNARRAY_INIT;
      cs->imm_write_query_ranges = UTIL_DYNARRAY_INIT;
      cs->oq_stamps = UTIL_DYNARRAY_INIT;
      cs->oq_pending_extra = UTIL_DYNARRAY_INIT;
      cs->query_access_ranges = UTIL_DYNARRAY_INIT;
      cs->host_qcopies = UTIL_DYNARRAY_INIT;
      cs->ts_qresets = UTIL_DYNARRAY_INIT;
      cs->timestamp_end_aliases = UTIL_DYNARRAY_INIT;
      cs->qcopy_dst_writes = UTIL_DYNARRAY_INIT;
      cs->pending_indirect = UTIL_DYNARRAY_INIT;
      cs->scissor = UTIL_DYNARRAY_INIT;
      cs->depth_bias = UTIL_DYNARRAY_INIT;
      cs->dbias_scissor_sites = UTIL_DYNARRAY_INIT;
   }
   memset(cs, 0,
          compute ? offsetof(struct hk_cs, tib)
                  : offsetof(struct hk_cs, m5_ppp_emitted));
   cs->cmd = cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   cs->addr = root.gpu;
   cs->start = root.cpu;
   cs->root_size = initial_size;
   cs->chunk = root;
   cs->current = root.cpu;
   cs->end = root.cpu + initial_size;
   if (compute)
      hk_cs_put_host_write_flush(dev, cs);
   list_inithead(&cs->node);
   /* Only known meta destinations are collected so far. */
   cs->compute_attachments.count = 0;
   cs->compute_attachments.complete = false;
   cs->fragment_attachments.count = 0;
   cs->fragment_attachments.complete = false;
   return cs;
}

static inline struct hk_cs *
hk_cs_create(struct hk_cmd_buffer *cmd, bool compute)
{
   /* Allocate root control stream */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct agx_ptr root =
      hk_pool_cs_alloc(cmd, hk_cs_root_size(dev->dev.chip, compute), 1024);
   return root.cpu ? hk_cs_create_at(cmd, compute, root) : NULL;
}

static inline void hk_flush_oq_pending(struct hk_cmd_buffer *cmd);
static inline void hk_cs_destroy(struct hk_cs *cs);
static void hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                               struct hk_cs **ptr);
static inline bool
hk_agx3_can_batch_indirect_compute(enum agx_chip chip)
{
   return agx_chip_cdm_batched_indirect(chip);
}

void hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

static void hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd);

static inline struct hk_cs *
hk_cmd_buffer_get_cs_general(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                             bool compute)
{
   /* Never let ordinary compute/transfer work extend an open FS2CS CDM stream
    * whose close was deferred across an in-progress render pass. */
   if (compute && ptr == &cmd->current_cs.cs && *ptr && cmd->current_cs.gfx &&
       cmd->current_cs.gfx->sync.dep[HK_SYNC_CDM].cut == *ptr)
      hk_cmd_buffer_end_compute(cmd);

   /* Compute work may write anything unless its caller says what it writes:
    * a transfer with a known destination noted that range when it began. */
   if (compute && !cmd->zclear.internal_depth &&
       !(cmd->sync.xfer_depth && cmd->sync.xfer_dst.valid)) {
      if (cmd->zclear.shader_depth && ptr == &cmd->current_cs.cs) {
         hk_zclear_write_shader(cmd);
      } else {
         hk_zclear_write_all(cmd, ptr == &cmd->current_cs.pre_gfx
                                     ? HK_ZCLEAR_STAT_ALL_PRE_GFX
                                  : ptr == &cmd->current_cs.post_gfx
                                     ? HK_ZCLEAR_STAT_ALL_POST_GFX
                                     : HK_ZCLEAR_STAT_ALL_COMPUTE);
      }
   }

   /* Any recorded work may read an image with a deferred clear, or the
    * depth image of a pending store. */
   if (unlikely(cmd->state.deferred_clear_count) &&
       !cmd->state.deferred_clear_flushing && !cmd->state.deferred_clear_hold)
      hk_flush_deferred_clears(cmd);
   if (unlikely(cmd->state.pending_z_store.cs) &&
       !cmd->state.deferred_clear_hold)
      cmd->state.pending_z_store.cs = NULL;
   if (unlikely(cmd->state.pending_msaa_resolve.cs))
      cmd->state.pending_msaa_resolve.cs = NULL;
   if (unlikely(cmd->state.oq_pending_render) &&
       (ptr == &cmd->current_cs.post_gfx ||
        cmd->current_cs.gfx != cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);

   if (vk_command_buffer_has_error(&cmd->vk))
      return NULL;

   /* Other work for a pre-graphics stream follows the robust-index repairs
    * recorded before it. Launched here, before this call can decide to end
    * the stream, so the launch never runs inside the stream's own end. */
   if (compute && *ptr && !cmd->state.robust_index_recording) {
      if (unlikely((*ptr)->robust_index_pending.count)) {
         hk_flush_robust_index_pending(cmd, *ptr);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }
      if (ptr == &cmd->current_cs.pre_gfx && *ptr &&
          unlikely((*ptr)->robust_index_only)) {
         (*ptr)->robust_index_only = false;
         (*ptr)->overlap_precomp_end = NULL;
         if ((*ptr)->sync.robust_index_pre_gfx) {
            if (cmd->state.indirect_vdm_recording) {
               (*ptr)->sync.robust_index_pre_gfx = false;
               (*ptr)->sync.indirect_vdm_pre_gfx = true;
            } else {
               hk_sync_promote_robust_index_pre_gfx(cmd, *ptr);
            }
         }
      }
   }
   if (compute && ptr == &cmd->current_cs.pre_gfx && *ptr &&
       !cmd->state.indirect_vdm_recording &&
       !cmd->state.robust_index_recording &&
       unlikely((*ptr)->sync.indirect_vdm_pre_gfx)) {
      hk_sync_promote_robust_index_pre_gfx(cmd, *ptr);
   }
   if (compute && *ptr && unlikely((*ptr)->g17p_mesh_skip_pending.count) &&
       !cmd->state.g17p_mesh_skip_recording) {
      hk_flush_g17p_mesh_skip_pending(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if (compute && *ptr && unlikely((*ptr)->pending_indirect.size) &&
       !cmd->state.pending_indirect_recording) {
      hk_flush_pending_indirect(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if (*ptr && (*ptr)->g18_dispatch_sealed) {
      if ((*ptr)->imm_writes.size)
         hk_dispatch_imm_writes(cmd, *ptr);
      *ptr = NULL;
   }

   /* A recorded dependency may have ordered the open general compute stream
    * after work that follows it in the list. It is then ended, and the work
    * goes into a stream positioned after that requirement. Work of a new
    * stage class must also update the reused stream's kind and dependencies,
    * so later barriers include transfers and meta graphics emitted there. */
   if (*ptr && ptr == &cmd->current_cs.cs &&
       (cmd->sync.cs_check_pending ||
        (hk_sync_general_cs_kind(cmd) & ~(*ptr)->sync.kind)))
      hk_sync_check_cs(cmd);

   /* Work for the pre-graphics stream follows batched tessellation, geometry,
    * or conservative-mesh stages of the draws recorded before it. Queueing a
    * G17P mesh-skip job only appends CPU metadata without emitting CDM work. */
   if (ptr == &cmd->current_cs.pre_gfx &&
       !cmd->state.g17p_mesh_skip_recording &&
       ((cmd->tess_batch.draws && !cmd->tess_batch.recording) ||
        (cmd->gs_batch.draws && !cmd->gs_batch.recording) ||
        (cmd->mesh_cons_batch.draws && !cmd->mesh_cons_batch.recording)))
      hk_tess_batch_flush(cmd);

   /* Drain queued imm_writes on the general compute stream before any non-imm
    * compute work or query reset acquires it, and rotate off if draining
    * sealed the stream on G18G/HAL300. */
   if (compute && ptr == &cmd->current_cs.cs && *ptr &&
       unlikely((*ptr)->imm_writes.size) &&
       (!cmd->state.imm_write_recording || cmd->state.query_reset_recording)) {
      hk_dispatch_imm_writes(cmd, *ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
      if (*ptr && (*ptr)->g18_dispatch_sealed)
         *ptr = NULL;
   }

   /* On G18G/HAL300, precompiled helper dispatches rotate off an occupied
    * compute stream. Give queued imm_writes their own empty stream before
    * publishing it as a source dependency so draining later emits in place
    * rather than appending a helper after later dependent streams. */
   if (compute && *ptr && cmd->state.imm_write_recording &&
       (*ptr)->stats.cmds > 0 &&
       agx_chip_isa_encoding(hk_cmd_buffer_device(cmd)->dev.chip) ==
          AGX_ISA_ENCODING_AGX3D) {
      hk_cmd_buffer_end_compute_internal(cmd, ptr);
      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   if ((*ptr) != NULL && compute && ptr == &cmd->current_cs.post_gfx &&
       (*ptr)->sync.heap_reset_only && !cmd->sync.heap_reset_recording &&
       !cmd->sync.pin_cs) {
      hk_sync_promote_heap_reset(cmd, *ptr);
   }

   if ((*ptr) == NULL) {
      /* Close any earlier post-graphics stream before creating a new render
       * stream (for example, a resumed pass that recorded a marker before its
       * first draw) so post-render writes such as query availability, geometry
       * heap resets, and later markers always sit after the new VDM stream. */
      if (!compute && cmd->current_cs.post_gfx) {
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      if (compute && unlikely(cmd->sync.lead_ts.handle)) {
         hk_sync_flush_lead_timestamp(cmd);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      if (unlikely(cmd->sync.stamp_copy_count) &&
          !(cmd->sync.kind_override & HK_SYNC_STAMP) &&
          (ptr == &cmd->current_cs.cs || ptr == &cmd->current_cs.gfx)) {
         hk_sync_flush_stamp_copies_as_carriers(cmd);
         if (vk_command_buffer_has_error(&cmd->vk))
            return NULL;
      }

      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_cs *cs = hk_cs_create(cmd, compute);
      if (!cs)
         return NULL;

      bool before_gfx = (ptr == &cmd->current_cs.pre_gfx);

      if (!compute) {
         const bool initialized = hk_cs_init_graphics(cmd, cs);
         if (!hk_graphics_cs_publishable(
                dev->dev.chip, initialized,
                cs->agx3_active_context_selector_valid)) {
            hk_cs_destroy(cs);
            return NULL;
         }
      }

      /* Insert into the command buffer. We usually append to the end of the
       * command buffer, except for pre-graphics streams which go right before
       * the graphics workload. (This implies a level of out-of-order processing
       * that's allowed by Vulkan and required for efficient
       * geometry/tessellation shaders.)
       */
      if (before_gfx && cmd->current_cs.gfx) {
         list_addtail(&cs->node, &cmd->current_cs.gfx->node);
      } else {
         list_addtail(&cs->node, &cmd->control_streams);
      }

      *ptr = cs;

      if (compute && before_gfx && cmd->state.robust_index_recording)
         cs->robust_index_only = true;

      const bool rpack_head_cs_ok =
         compute && ptr == &cmd->current_cs.cs && !cmd->in_meta &&
         !cmd->current_cs.gfx && !cmd->current_cs.pre_gfx &&
         !cmd->current_cs.post_gfx && cmd->render_pack.head_open &&
         cmd->render_pack.head_epoch == cmd->sync.epoch &&
         !cmd->sync.xfer_depth && !cmd->sync.brl_transition_active &&
         !cmd->sync.kind_override;
      hk_sync_stream_created(cmd, cs, ptr, compute);
      if (!compute && cmd->used_gfx &&
          cmd->state.gfx.occlusion.begin_render_seq == UINT32_MAX)
         cmd->state.gfx.occlusion.begin_render_seq = cs->sync.seq;
      if (rpack_head_cs_ok)
         cmd->render_pack.head_epoch = cmd->sync.epoch;
   } else if (ptr == &cmd->current_cs.cs &&
              unlikely(cmd->sync.stamp_copy_count) &&
              !(cmd->sync.kind_override & HK_SYNC_STAMP)) {
      /* Intervening compute/transfer work is being appended to an already-open
       * earlier stream while timestamp copies are pending; lock those copies
       * to a value-copy launch so closing the open stream later cannot make
       * them convert into post-work carriers. */
      cmd->sync.stamp_copy_must_copy = true;
   }

   assert(*ptr != NULL);
   if (compute && unlikely((*ptr)->query_reset_pending) &&
       !cmd->state.query_reset_recording)
      hk_flush_query_resets(cmd, *ptr);
   if (compute && cmd->state.as_build_recording)
      (*ptr)->as_build = true;
   /* Transfer entry points also reuse an open CDM stream, so note each use,
    * not just stream creation (hk_sync_note_xfer_write()). Update
    * xfer_img_bloom on every chip so TRANSFER image barriers never drop
    * matching M5/AGX3 CDM transfers. */
   if (compute && unlikely(cmd->sync.xfer_depth) && !cmd->sync.in_pass) {
      (*ptr)->sync.xfer_img_bloom |=
         cmd->sync.xfer_dst.img_bloom_known ? cmd->sync.xfer_dst.img_bloom
                                            : UINT64_MAX;
      (*ptr)->has_unflushed_xfer_write = true;
      if (agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip))
         hk_sync_note_xfer_write(cmd, *ptr);
   }
   return *ptr;
}

static inline struct hk_cs *
hk_cmd_buffer_get_cs(struct hk_cmd_buffer *cmd, bool compute)
{
   if (!compute && likely(cmd->current_cs.gfx != NULL))
      return cmd->current_cs.gfx;
   struct hk_cs **ptr = compute ? &cmd->current_cs.cs : &cmd->current_cs.gfx;
   return hk_cmd_buffer_get_cs_general(cmd, ptr, compute);
}

void hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            size_t space);

static inline uint64_t
hk_cs_alloc_for_indirect(struct hk_cs *cs, size_t size_B)
{
   hk_ensure_cs_has_space(cs->cmd, cs, size_B);

   uint64_t addr = hk_cs_current_addr(cs);
   cs->current += size_B;
   return addr;
}

/* The cached direct draw (hk_agx3_direct_draw_fast) stands for the state the
 * draw that armed it published. Any other draw or bind that publishes or
 * consumes graphics state drops it; only a re-arm makes it valid again. */
static inline void
hk_agx3_direct_draw_fast_drop(struct hk_graphics_state *gfx)
{
   gfx->direct_draw_fast.valid = false;
}

enum hk_agx3_direct_draw_arm_state {
   HK_AGX3_ARM_NONE = 0, /* not armed: declined or skipped */
   HK_AGX3_ARM_UNUSED,   /* armed, no fast draw yet */
   HK_AGX3_ARM_USED,     /* armed and served at least one fast draw */
};

/* Arming costs a slow-path draw about as much as a fast draw saves, so a
 * stream that changes state the cached draw keys on between every pair of
 * draws (a pipeline per draw) pays for an arm on every draw and never uses
 * one. After HK_AGX3_ARM_WASTE_LIMIT arms in a row that served no fast draw,
 * arm only every HK_AGX3_ARM_BACKOFF-th slow-path draw until an arm is used
 * again. Skipping an arm only routes the next draw through the general path,
 * which is always correct. */
#define HK_AGX3_ARM_WASTE_LIMIT 4
#define HK_AGX3_ARM_BACKOFF 8

static inline bool
hk_agx3_direct_draw_fast_should_arm(struct hk_agx3_direct_draw_fast *fast)
{
   if (fast->arm_state == HK_AGX3_ARM_UNUSED) {
      if (fast->wasted_arms < UINT8_MAX)
         fast->wasted_arms++;
   } else if (fast->arm_state == HK_AGX3_ARM_USED) {
      fast->wasted_arms = 0;
   }
   fast->arm_state = HK_AGX3_ARM_NONE;

   if (likely(fast->wasted_arms < HK_AGX3_ARM_WASTE_LIMIT))
      return true;
   if (++fast->arm_backoff < HK_AGX3_ARM_BACKOFF)
      return false;
   fast->arm_backoff = 0;
   return true;
}

static inline uint32_t
hk_ppp_record_cache_slot(const void *bytes, uint8_t length)
{
   const uint8_t *p = bytes;
   uint32_t h = 2166136261u ^ length;
   uint8_t i = 0;
   for (; i + 4u <= length; i += 4u) {
      uint32_t w;
      memcpy(&w, p + i, sizeof(w));
      h = (h ^ w) * 16777619u;
   }
   for (; i < length; ++i)
      h = (h ^ p[i]) * 16777619u;
   return (h ^ (h >> 16)) & (HK_PPP_RECORD_CACHE_SIZE - 1u);
}

static inline bool
hk_ppp_record_cache_lookup_slot(const struct hk_cmd_buffer *cmd,
                                const void *bytes, uint8_t length,
                                uint32_t *slot_out, uint64_t *gpu_out)
{
   if (unlikely(!length || length > HK_PPP_RECORD_MAX_BYTES)) {
      *slot_out = HK_PPP_RECORD_CACHE_SIZE;
      return false;
   }

   const uint32_t slot = hk_ppp_record_cache_slot(bytes, length);
   *slot_out = slot;
   if (!cmd->used_ppp_record_cache)
      return false;

   const struct hk_ppp_record_cache_entry *e = &cmd->ppp_record_cache[slot];
   if (e->valid && e->length == length && memcmp(e->bytes, bytes, length) == 0) {
      *gpu_out = e->gpu_addr;
      return true;
   }
   return false;
}

static inline void
hk_ppp_record_cache_insert_slot(struct hk_cmd_buffer *cmd, uint32_t slot,
                                const void *bytes, uint8_t length,
                                uint64_t gpu_addr)
{
   if (unlikely(!gpu_addr || slot >= HK_PPP_RECORD_CACHE_SIZE || !length ||
                length > HK_PPP_RECORD_MAX_BYTES))
      return;

   struct hk_ppp_record_cache_entry *e = &cmd->ppp_record_cache[slot];
   e->gpu_addr = gpu_addr;
   e->length = length;
   e->valid = 1;
   memcpy(e->bytes, bytes, length);
   cmd->used_ppp_record_cache = true;
}

static inline bool
hk_ppp_record_cache_lookup(const struct hk_cmd_buffer *cmd, const void *bytes,
                           uint8_t length, uint64_t *gpu_out)
{
   uint32_t slot;
   return hk_ppp_record_cache_lookup_slot(cmd, bytes, length, &slot, gpu_out);
}

static inline void
hk_ppp_record_cache_insert(struct hk_cmd_buffer *cmd, const void *bytes,
                           uint8_t length, uint64_t gpu_addr)
{
   if (!gpu_addr || !length || length > HK_PPP_RECORD_MAX_BYTES)
      return;

   hk_ppp_record_cache_insert_slot(
      cmd, hk_ppp_record_cache_slot(bytes, length), bytes, length, gpu_addr);
}

static inline uint32_t
hk_m5_ppp_pack_memo_hash(const struct agx_ppp_hal300_graphics_fields *key)
{
   const uint8_t *p = (const uint8_t *)key;
   uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
   size_t i = 0;
   for (; i + 8u <= sizeof(*key); i += 8u) {
      uint64_t w;
      memcpy(&w, p + i, sizeof(w));
      h = (h ^ w) * UINT64_C(0xbf58476d1ce4e5b9);
   }
   for (; i < sizeof(*key); ++i)
      h = (h ^ p[i]) * UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 32;
   return (uint32_t)h;
}

static inline unsigned
hk_m5_ppp_pack_memo_slot(uint32_t hash)
{
   return (hash ^ (hash >> 16)) & (HK_M5_PPP_PACK_MEMO_SIZE - 1u);
}

static inline const struct hk_m5_ppp_pack_memo_entry *
hk_m5_ppp_pack_memo_lookup_entry(
   const struct hk_cmd_buffer *cmd,
   const struct agx_ppp_hal300_graphics_fields *key, uint32_t hash)
{
   const unsigned slot = hk_m5_ppp_pack_memo_slot(hash);
   if (cmd->m5_ppp_pack_memo_valid & BITFIELD_BIT(slot)) {
      const struct hk_m5_ppp_pack_memo_entry *e = &cmd->m5_ppp_pack_memo[slot];
      if (e->hash == hash && memcmp(&e->fields, key, sizeof(*key)) == 0)
         return e;
   }
   return NULL;
}

static inline const struct agx_ppp_hal300_graphics_core *
hk_m5_ppp_pack_memo_lookup(const struct hk_cmd_buffer *cmd,
                           const struct agx_ppp_hal300_graphics_fields *fields)
{
   struct agx_ppp_hal300_graphics_fields key;
   memcpy(&key, fields, sizeof(key));
   key.fragment_program = 0;
   const uint32_t hash = hk_m5_ppp_pack_memo_hash(&key);
   const struct hk_m5_ppp_pack_memo_entry *e =
      hk_m5_ppp_pack_memo_lookup_entry(cmd, &key, hash);
   if (e && e->fragment_program == fields->fragment_program)
      return &e->state;
   return NULL;
}

static inline void
hk_m5_ppp_pack_memo_insert_keyed(
   struct hk_cmd_buffer *cmd,
   const struct agx_ppp_hal300_graphics_fields *key, uint32_t hash,
   uint64_t fragment_program, const struct agx_ppp_hal300_graphics_core *state)
{
   const unsigned slot = hk_m5_ppp_pack_memo_slot(hash);
   struct hk_m5_ppp_pack_memo_entry *e = &cmd->m5_ppp_pack_memo[slot];
   e->hash = hash;
   e->fragment_program = fragment_program;
   memcpy(&e->fields, key, sizeof(e->fields));
   e->state = *state;
   cmd->m5_ppp_pack_memo_valid |= BITFIELD_BIT(slot);
}

static inline void
hk_m5_ppp_pack_memo_insert(struct hk_cmd_buffer *cmd,
                           const struct agx_ppp_hal300_graphics_fields *fields,
                           const struct agx_ppp_hal300_graphics_core *state)
{
   struct agx_ppp_hal300_graphics_fields key;
   memcpy(&key, fields, sizeof(key));
   key.fragment_program = 0;
   const uint32_t hash = hk_m5_ppp_pack_memo_hash(&key);
   hk_m5_ppp_pack_memo_insert_keyed(cmd, &key, hash, fields->fragment_program,
                                    state);
}

static inline bool
hk_m5_ppp_pack_memo_get_or_pack(
   struct hk_cmd_buffer *cmd, enum agx_chip chip,
   const struct agx_ppp_hal300_graphics_fields *fields,
   struct agx_ppp_hal300_graphics_core *state)
{
   struct agx_ppp_hal300_graphics_fields key;
   memcpy(&key, fields, sizeof(key));
   key.fragment_program = 0;
   const uint32_t hash = hk_m5_ppp_pack_memo_hash(&key);
   const struct hk_m5_ppp_pack_memo_entry *e =
      hk_m5_ppp_pack_memo_lookup_entry(cmd, &key, hash);
   if (likely(e != NULL)) {
      *state = e->state;
      if (e->fragment_program != fields->fragment_program &&
          unlikely(!agx_ppp_hal300_graphics_core_patch_program(
             chip, state, fields->fragment_program)))
         return false;
      return true;
   }

   if (unlikely(!agx_ppp_hal300_graphics_core_pack(chip, fields, state)))
      return false;
   hk_m5_ppp_pack_memo_insert_keyed(cmd, &key, hash, fields->fragment_program,
                                    state);
   return true;
}

static inline void
hk_cs_invalidate_vdm_vertex_state(struct hk_cs *cs)
{
   if (cs) {
      cs->agx3_vdm_vs_emitted_valid = false;
      cs->agx2_vdm_vs_emitted_valid = false;
   }
}

/* Record an AGX3 VDM Vertex State Update on `cs`. Returns true when it
 * differs from the stream's latched update (caller must emit it) and false
 * when the stream already latched the exact same bytes. */
static inline bool
hk_cs_should_emit_agx3_vdm_vs(struct hk_cs *cs, const void *bytes,
                              uint8_t length)
{
   assert(length <= sizeof(cs->agx3_vdm_vs_emitted));
   if (cs->agx3_vdm_vs_emitted_valid &&
       cs->agx3_vdm_vs_emitted_len == length &&
       memcmp(cs->agx3_vdm_vs_emitted, bytes, length) == 0)
      return false;

   memcpy(cs->agx3_vdm_vs_emitted, bytes, length);
   cs->agx3_vdm_vs_emitted_len = length;
   cs->agx3_vdm_vs_emitted_valid = true;
   return true;
}

static inline bool
hk_cs_should_emit_agx2_vdm_vs(struct hk_cs *cs, const void *bytes,
                              size_t length)
{
   assert(length == sizeof(cs->agx2_vdm_vs_emitted));
   if (cs->agx2_vdm_vs_emitted_valid &&
       memcmp(cs->agx2_vdm_vs_emitted, bytes, length) == 0)
      return false;

   memcpy(cs->agx2_vdm_vs_emitted, bytes, length);
   cs->agx2_vdm_vs_emitted_valid = true;
   return true;
}

static void
hk_cmd_buffer_dirty_all(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   vk_dynamic_graphics_state_dirty_all(dyn);
   gfx->dirty = ~0;
   gfx->shaders_dirty = ~0;
   gfx->linked_dirty = ~0;
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->g17p_bind_tail.valid = false;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
   gfx->g17p_bind_tail_memo.valid = false;
   gfx->g17p_bind_tail_memo.viewport_valid = false;
   gfx->g17p_bind_tail_memo.fs_record_words[0] = 0;
   gfx->direct_draw_fast.valid = false;
   gfx->direct_draw_fast.unsupported_linked_vs = NULL;
   if (cmd->current_cs.gfx) {
      cmd->current_cs.gfx->g17p_bind_tail.valid = false;
      hk_cs_invalidate_vdm_vertex_state(cmd->current_cs.gfx);
   }
}

/* Mark graphics bind-point state as used on the first graphics command of a
 * recording, deferring hk_cmd_buffer_dirty_all() off compute-only recordings. */
static inline void
hk_cmd_mark_gfx_used(struct hk_cmd_buffer *cmd)
{
   if (likely(cmd->used_gfx))
      return;

   cmd->used_gfx = true;
   hk_cmd_buffer_dirty_all(cmd);
}

static inline struct hk_api_shader *
hk_bound_fs_obj(struct hk_graphics_state *gfx)
{
   if (gfx->mesh_fs)
      return gfx->mesh_fs;
   return gfx->fbl_fs ? gfx->fbl_fs : gfx->shaders[MESA_SHADER_FRAGMENT];
}

static inline struct hk_shader *
hk_bound_fs(struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *fs =
      hk_fs_variant(hk_bound_fs_obj(&cmd->state.gfx), dyn->ms.rasterization_samples);
   /* The main folds the coefficient select that only first-provoking
    * triangle fans need; those draws take the form that keeps it. */
   if (fs && fs->first_fan_variant && cmd->state.gfx.first_fan)
      return fs->first_fan_variant;
   if (fs && fs->static_tests_variant && !fs->info.fs.has_input_attachments &&
       hk_fragment_main_tests_for_draw(
          dyn->ms.rasterization_samples, dyn->ms.alpha_to_coverage_enable,
          dyn->ds.depth.test_enable, dyn->ds.depth.write_enable,
          dyn->ds.depth.compare_op == VK_COMPARE_OP_ALWAYS,
          dyn->ds.depth.bounds_test.enable, dyn->ds.stencil.test_enable,
          hk_stencil_face_writes(&dyn->ds.stencil.front) ||
             hk_stencil_face_writes(&dyn->ds.stencil.back),
          dyn->ds.stencil.front.op.compare == VK_COMPARE_OP_ALWAYS &&
             dyn->ds.stencil.back.op.compare == VK_COMPARE_OP_ALWAYS))
      return fs->static_tests_variant;
   return fs;
}

/* The root prefix a launch of s reads from: its trimmed size, or the whole
 * table when it was not trimmed. Every root uploaded for s holds at least
 * this much. */
static inline uint32_t
hk_shader_root_size(const struct hk_shader *s)
{
   const uint32_t full = sizeof(struct hk_root_descriptor_table);
   return s->root_descriptor_size ? MIN2(s->root_descriptor_size, full) : full;
}

static inline size_t
hk_gfx_root_descriptor_size(const struct hk_cmd_buffer *cmd)
{
   const size_t full = sizeof(struct hk_root_descriptor_table);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;

   /* A G16G fragment program with host-evaluated uniforms reads them from
    * g16_host_unif, the last root field, through a uniform range that the
    * NIR root-size scan does not see. */
   const struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   if (linked_fs && linked_fs->g16_host.n_out)
      return full;
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] ||
       gfx->shaders[MESA_SHADER_TASK] ||
       gfx->shaders[MESA_SHADER_MESH] ||
       !gfx->shaders[MESA_SHADER_VERTEX])
      return full;

   const struct hk_shader *vs =
      &gfx->shaders[MESA_SHADER_VERTEX]->variants[HK_VS_VARIANT_HW];
   if (!vs->compiled)
      return full;

   struct hk_api_shader *fs_obj =
      gfx->mesh_fs ? gfx->mesh_fs
      : (gfx->fbl_fs ? gfx->fbl_fs : gfx->shaders[MESA_SHADER_FRAGMENT]);
   uint32_t fs_size = 0;
   if (fs_obj) {
      const struct hk_shader *fs = hk_fs_variant(
         fs_obj, cmd->vk.dynamic_graphics_state.ms.rasterization_samples);
      if (!fs || !fs->compiled)
         return full;
      fs_size = fs->root_descriptor_size;
      /* Either form may draw from this root (0: the whole table). */
      const struct hk_shader *fan = fs->first_fan_variant;
      if (fan && fs_size)
         fs_size = fan->root_descriptor_size
                      ? MAX2(fs_size, fan->root_descriptor_size)
                      : 0;
   }

   return hk_gfx_root_size_from_stages(vs->root_descriptor_size, fs_obj != NULL,
                                       fs_size, full);
}

struct hk_query_access_range {
   uint32_t handle;
   uint64_t start_B;
   uint64_t end_B;
};

/* Record a bound query-pool byte range in ranges. Handle 0 (no kernel
 * timestamp binding) and empty ranges have nothing the kernel publishes and
 * record nothing; a range that cannot be recorded sets *untracked, which
 * fails closed (no DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS). */
static inline void
hk_query_ranges_note(struct util_dynarray *ranges, bool *untracked,
                     uint32_t handle, uint64_t start_B, uint64_t size_B)
{
   if (!handle || !size_B)
      return;

   if (size_B > UINT64_MAX - start_B) {
      *untracked = true;
      return;
   }

   if (!ranges->data)
      *ranges = UTIL_DYNARRAY_INIT;

   struct hk_query_access_range *slot =
      util_dynarray_grow_bytes(ranges, 1, sizeof(*slot));
   if (!slot) {
      *untracked = true;
      return;
   }

   *slot = (struct hk_query_access_range){
      .handle = handle,
      .start_B = start_B,
      .end_B = start_B + size_B,
   };
}

/* A query word this stream reads or writes. Only decides
 * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS; it does not set query_access, which
 * records copies and resets alone. Recording paths use the hk_cmd_ forms
 * below. */
static inline void
hk_cs_note_query_range(struct hk_cs *cs, uint32_t handle, uint64_t start_B,
                       uint64_t size_B)
{
   if (cs)
      hk_query_ranges_note(&cs->query_access_ranges,
                           &cs->query_access_untracked, handle, start_B,
                           size_B);
}

/* A query word written by a queued immediate write (imm_writes). Moves to
 * query_access_ranges when the writes are dispatched. */
static inline void
hk_cs_note_imm_write_query_range(struct hk_cs *cs, uint32_t handle,
                                 uint64_t start_B, uint64_t size_B)
{
   if (cs)
      hk_query_ranges_note(&cs->imm_write_query_ranges,
                           &cs->imm_write_query_untracked, handle, start_B,
                           size_B);
}

/* Words are recorded only where the kernel accepts
 * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS: elsewhere nothing reads them. */
static inline bool
hk_cmd_tracks_query_ranges(const struct hk_cmd_buffer *cmd)
{
   return hk_cmd_buffer_device(cmd)->dev.params.features &
          DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
}

static inline bool
hk_cs_has_query_access(const struct hk_cs *cs)
{
   return cs && (cs->query_access_ranges.size > 0 ||
                 cs->query_access_untracked ||
                 cs->imm_write_query_ranges.size > 0 ||
                 cs->imm_write_query_untracked);
}

static inline void
hk_cmd_note_query_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        uint32_t handle, uint64_t start_B, uint64_t size_B)
{
   if (hk_cmd_tracks_query_ranges(cmd))
      hk_cs_note_query_range(cs, handle, start_B, size_B);
}

static inline void
hk_cmd_note_imm_write_query_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  uint32_t handle, uint64_t start_B,
                                  uint64_t size_B)
{
   if (hk_cmd_tracks_query_ranges(cmd))
      hk_cs_note_imm_write_query_range(cs, handle, start_B, size_B);
}

bool hk_gen1_trace_rays_indirect_setup_info_valid(
   const struct agx_precompiled_kernel_info *info);

void hk_cmd_buffer_merge_control_streams(struct hk_cmd_buffer *cmd);

static inline void
hk_cs_destroy(struct hk_cs *cs)
{
   hk_cs_invalidate_compute_pair(cs);
   util_dynarray_fini(&cs->compute_resources);
   util_dynarray_fini(&cs->render_resources);
   util_dynarray_fini(&cs->scissor);
   util_dynarray_fini(&cs->depth_bias);
   util_dynarray_fini(&cs->dbias_scissor_sites);
   util_dynarray_fini(&cs->imm_writes);
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;
   util_dynarray_fini(&cs->imm_write_query_ranges);
   util_dynarray_fini(&cs->oq_stamps);
   util_dynarray_fini(&cs->oq_pending_extra);
   util_dynarray_fini(&cs->query_access_ranges);
   util_dynarray_fini(&cs->host_qcopies);
   util_dynarray_fini(&cs->ts_qresets);
   util_dynarray_fini(&cs->timestamp_end_aliases);
   util_dynarray_fini(&cs->qcopy_dst_writes);
   util_dynarray_fini(&cs->pending_indirect);
   free(cs->rt_stack_replay);
   cs->rt_stack_replay = NULL;
   cs->rt_global_stack_bo = NULL;

   free(cs);
}

/* Multi-pass frames routinely record dozens to ~100 render/compute streams per
 * command pool before vkResetCommandPool(). Capping at 4 destroyed almost every
 * hk_cs and its 8 dynarrays on every reset only to reallocate and regrow them
 * next frame. The cache fills lazily to the pool's active stream count (typical
 * warm hk_cs is ~4 KiB struct + a few KiB of dynarrays; each dynarray is
 * capped at HK_CS_DYNARRAY_MAX_RETAIN and all entries are freed on trim,
 * release-resources reset, or pool destruction). */
#define HK_CMD_POOL_CS_CACHE_MAX 128u
#define HK_CS_DYNARRAY_MAX_RETAIN (64u * 1024u)

static inline void
hk_cs_recycle_dynarray(struct util_dynarray *buf)
{
   if (buf->capacity > HK_CS_DYNARRAY_MAX_RETAIN)
      util_dynarray_fini(buf);
   else
      util_dynarray_clear(buf);
}

static inline void
hk_cs_recycle(struct hk_cmd_pool *pool, struct hk_cs *cs)
{
   if (!pool || pool->num_free_cs >= HK_CMD_POOL_CS_CACHE_MAX) {
      hk_cs_destroy(cs);
      return;
   }

   hk_cs_invalidate_compute_pair(cs);
   hk_cs_recycle_dynarray(&cs->compute_resources);
   hk_cs_recycle_dynarray(&cs->render_resources);
   hk_cs_recycle_dynarray(&cs->imm_writes);
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;
   hk_cs_recycle_dynarray(&cs->imm_write_query_ranges);
   hk_cs_recycle_dynarray(&cs->oq_stamps);
   hk_cs_recycle_dynarray(&cs->oq_pending_extra);
   hk_cs_recycle_dynarray(&cs->query_access_ranges);
   hk_cs_recycle_dynarray(&cs->host_qcopies);
   hk_cs_recycle_dynarray(&cs->ts_qresets);
   hk_cs_recycle_dynarray(&cs->timestamp_end_aliases);
   hk_cs_recycle_dynarray(&cs->qcopy_dst_writes);
   hk_cs_recycle_dynarray(&cs->pending_indirect);
   hk_cs_recycle_dynarray(&cs->scissor);
   hk_cs_recycle_dynarray(&cs->depth_bias);
   hk_cs_recycle_dynarray(&cs->dbias_scissor_sites);
   free(cs->rt_stack_replay);
   cs->rt_stack_replay = NULL;
   cs->rt_global_stack_bo = NULL;
   list_add(&cs->node, &pool->free_cs);
   pool->num_free_cs++;
}

static inline void
hk_cs_recycle_for_cmd(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cmd && cs)
      hk_g17p_storage_cmd_forget_cs(&cmd->g17p_storage, cs);
   struct hk_cmd_pool *pool =
      cmd && cmd->vk.pool ? hk_cmd_buffer_pool(cmd) : NULL;
   hk_cs_recycle(pool, cs);
}

void hk_reset_cmd_buffer_quiesced(struct hk_cmd_buffer *cmd,
                                  VkCommandBufferResetFlags flags,
                                  bool already_reaped);
bool hk_cmd_buffer_publish_cached_uploads(struct hk_cmd_buffer *cmd);

bool hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_resolve_pending_oq_available(struct hk_cmd_buffer *cmd);
void hk_resolve_deferred_oq_available(struct hk_cmd_buffer *cmd);

bool hk_g17p_smooth_varyings_supported(
   struct hk_cmd_buffer *cmd, const struct hk_linked_shader *linked);

void *hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd,
                                       void *current);

/* Ends a compute stream holding launches with a flush that has memory scope
 * while hk_cmd_alias_scope() asks for it; otherwise its last record is a
 * patch site (hk_cdm_note_alias_site()). */
void hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

/* Whether a VkDependencyInfo requires a CDM cache writeback or invalidate
 * (any write access in src, any read/host-write access in dst, QFOT, or
 * metadata init). Pure WAR and execution-only barriers return false. */
bool hk_dependency_needs_cache_flush(const struct hk_cmd_buffer *cmd,
                                     const VkDependencyInfo *info);
bool hk_dependency_needs_cdm_cache_flush(const struct hk_cmd_buffer *cmd,
                                         const VkDependencyInfo *info);

/* Record a non-native pipeline barrier against the open compute stream.
 * Returns true when the caller must end the open compute stream (non-AGX2
 * command streams such as G18G/HAL300, fullcdmbarrier, host-access barriers,
 * or an open graphics batch). */
bool hk_cdm_record_pipeline_barrier(struct hk_cmd_buffer *cmd,
                                    const VkDependencyInfo *dep);

static void
hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **ptr)
{
   if (*ptr) {
      struct hk_cs *cs = *ptr;
      if (unlikely(cs->robust_index_pending.count)) {
         hk_flush_robust_index_pending(cmd, cs);
         if (*ptr != cs) {
            /* The launch opened a stream after this one, which ended this
             * one. End the one that took its place. */
            hk_cmd_buffer_end_compute_internal(cmd, ptr);
            return;
         }
      }
      if (unlikely(cs->g17p_mesh_skip_pending.count)) {
         hk_flush_g17p_mesh_skip_pending(cmd, cs);
         if (*ptr != cs) {
            hk_cmd_buffer_end_compute_internal(cmd, ptr);
            return;
         }
      }
      if (unlikely(cs->pending_indirect.size))
         hk_flush_pending_indirect(cmd, cs);
      if (unlikely(cs->query_reset_pending))
         hk_flush_query_resets(cmd, cs);

      /* This control stream may write immediates as it ends. Queue the writes
       * now that we're done emitting everything else. Occlusion availability
       * alone may instead wait for the end of the command buffer, which
       * keeps the (still empty) stream in the list.
       */
      if (cs->imm_writes.size) {
         if (hk_defer_oq_available(cmd, cs)) {
            *ptr = NULL;
            return;
         }
         hk_dispatch_imm_writes(cmd, cs);
      }

      hk_cdm_end_stream_flush(cmd, cs);

      /* A transformed draw may reserve a pre-graphics stream and then prove
       * that it has no vertices to process. Do not leave an empty CDM job in
       * the submission list. A stream that only carries a timestamp stays:
       * that is the one job the stamp can ride on. */
      if (cs->stats.cmds == 0 && cs->stats.flushes == 0 &&
          !cs->timestamp.end.handle && !cs->timestamp.start.handle) {
         hk_sync_forget_stream(cmd, cs);
         list_del(&cs->node);
         hk_cs_recycle_for_cmd(cmd, cs);
      }
   }

   *ptr = NULL;
}

static inline void
hk_flush_oq_pending(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *render = cmd->state.oq_pending_render;
   if (!render)
      return;

   cmd->state.oq_pending_render = NULL;
   const uint8_t count = render->oq_pending_count;
   render->oq_pending_count = 0;
   const unsigned extra_count =
      util_dynarray_num_elements(&render->oq_pending_extra,
                                 struct hk_oq_pending);
   if (!count && !extra_count)
      return;

   const uint16_t saved_kind = cmd->sync.kind_override;
   const bool saved_oq_single = cmd->sync.oq_single_render_post_gfx;
   const bool saved_heap_rec = cmd->sync.heap_reset_recording;
   cmd->sync.kind_override = HK_SYNC_STAMP;
   cmd->sync.oq_single_render_post_gfx = true;
   cmd->sync.heap_reset_recording = false;
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.post_gfx, true);
   cmd->sync.heap_reset_recording = saved_heap_rec;
   cmd->sync.oq_single_render_post_gfx = saved_oq_single;
   cmd->sync.kind_override = saved_kind;
   if (!cs || vk_command_buffer_has_error(&cmd->vk)) {
      util_dynarray_clear(&render->oq_pending_extra);
      return;
   }

   if (!cs->imm_writes.data)
      cs->imm_writes = UTIL_DYNARRAY_INIT;
   if (!cs->oq_stamps.data)
      cs->oq_stamps = UTIL_DYNARRAY_INIT;

   const struct hk_oq_pending *extra =
      extra_count ? render->oq_pending_extra.data : NULL;
   for (unsigned i = 0; i < count + extra_count; ++i) {
      const struct hk_oq_pending *p =
         i < count ? &render->oq_pending[i] : &extra[i - count];
      const struct libagx_imm_write imm = {
         .address = p->avail_addr,
         .value = 1,
      };
      util_dynarray_append(&cs->imm_writes, imm);
      cs->imm_writes_need_flush = true;
      hk_cmd_note_imm_write_query_range(cmd, cs, p->handle, p->offset_B,
                                        p->avail_size);
      const struct hk_oq_stamp stamp = {
         .handle = p->handle,
         .offset_B = p->offset_B,
         .render_seq = render->sync.seq,
      };
      util_dynarray_append(&cs->oq_stamps, stamp);
   }
   util_dynarray_clear(&render->oq_pending_extra);

   if (cmd->current_cs.gfx != render)
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
}

static inline uint32_t
hk_compute_attachment_limit(const struct hk_device *dev)
{
   if (!agx_chip_uses_attachment_hints(dev->dev.chip) ||
       !dev->dev.params.max_attachments)
      return 0;

   return MIN2(dev->dev.params.max_attachments,
               HK_DRM_MAX_FRAGMENT_ATTACHMENTS);
}

void hk_cmd_reserve_compute_attachments(struct hk_cmd_buffer *cmd,
                                        const struct drm_asahi_attachment *spans,
                                        uint32_t count);

static inline void
hk_cmd_reserve_compute_attachment(struct hk_cmd_buffer *cmd,
                                  uint64_t pointer, uint64_t size)
{
   const struct drm_asahi_attachment span = {
      .pointer = pointer,
      .size = size,
   };
   hk_cmd_reserve_compute_attachments(cmd, &span, 1);
}

static void
hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd)
{
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
}

/* Keep user compute dispatches off query-access CDM streams so user compute
 * retains DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS. */
static inline void
hk_cmd_split_query_access_cs(struct hk_cmd_buffer *cmd)
{
   if (!cmd->in_meta && !cmd->sync.pin_cs &&
       hk_cmd_tracks_query_ranges(cmd) &&
       hk_cs_has_query_access(cmd->current_cs.cs))
      hk_cmd_buffer_end_compute(cmd);
}

/* Close an active query-free user compute stream before recording a bound
 * query reset, copy, or AS-property write so the preceding user compute
 * retains DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS while back-to-back query meta
 * commands stay coalesced in one stream. */
static inline void
hk_cmd_split_compute_before_query_access(struct hk_cmd_buffer *cmd,
                                         uint32_t pool_handle)
{
   if (pool_handle && !cmd->sync.pin_cs && cmd->current_cs.cs &&
       cmd->current_cs.cs->stats.calls > 0 &&
       !hk_cs_has_query_access(cmd->current_cs.cs) &&
       hk_cmd_tracks_query_ranges(cmd))
      hk_cmd_buffer_end_compute(cmd);
}

/* The stream for an M5 launch that does or does not drive the intersector
 * and runs workgroups of `threads`, given the open stream `cs` at *ptr. When
 * the launch would take that stream's command out of its SCS window
 * (hk_m5_rt_window_holds()), the stream ends as every compute stream does
 * and the launch opens the next one. That one waits on the ended stream:
 * what the launch recorded before the split, such as its conditional
 * rendering grid, stays there, and the kernel may otherwise run the two
 * commands at once (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL). */
static inline struct hk_cs *
hk_cmd_buffer_m5_window_cs(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                           struct hk_cs *cs, bool drives_intersector,
                           uint32_t threads)
{
   const uint32_t window =
      hk_m5_rt_window_threads(&hk_cmd_buffer_device(cmd)->m5_rt);
   if (hk_m5_rt_window_holds(window, cs->m5_native_rq || drives_intersector,
                             MAX2(cs->m5_max_workgroup_threads, threads)))
      return cs;

   hk_cmd_buffer_end_compute_internal(cmd, ptr);
   struct hk_cs *next = hk_cmd_buffer_get_cs_general(cmd, ptr, true);
   if (next) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
      dep[hk_sync_sq(cs)].cut = cs;
      hk_sync_apply_dep(cmd, next, dep);
   }
   return next;
}

/* The stream for an AGX3B compute ray-query launch, given the open stream
 * `cs` at *ptr. Each Gen1 CDM kick publishes one packed scs_layout, so when
 * adjacent dispatches switch between compact (88 B/thread) and candidate
 * (304 B/thread) profiles, end the open stream and open the next one waiting
 * on it so the two kicks never share per-core SCS[0x600c] or overlap on
 * multi-channel compute. */
static inline struct hk_cs *
hk_cmd_buffer_agx3b_rq_profile_cs(struct hk_cmd_buffer *cmd,
                                  struct hk_cs **ptr, struct hk_cs *cs,
                                  bool uses_ray_traversal,
                                  bool shader_rq_compact)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool rq_compact = shader_rq_compact && dev->gen1_rq_instances;
   if (!uses_ray_traversal || !dev->gen1_native_rq || !cs->gen1_native_rq ||
       cs->gen1_native_rq_compact == rq_compact)
      return cs;

   hk_cmd_buffer_end_compute_internal(cmd, ptr);
   struct hk_cs *next = hk_cmd_buffer_get_cs_general(cmd, ptr, true);
   if (next) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {0};
      dep[hk_sync_sq(cs)].cut = cs;
      hk_sync_apply_dep(cmd, next, dep);
   }
   return next;
}

/* Return true when the VDM was replaced/removed, false when it needs normal
 * graphics finalization (for example, a native background clear). */
bool hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd);

const char *hk_m5_pass_merge_refusal_ex(struct hk_cmd_buffer *cmd,
                                        const struct hk_cs *cs,
                                        bool allow_suspend_resume,
                                        bool allow_pregfx_heap);
const char *hk_m5_ordered_draw_hazard(struct hk_cmd_buffer *cmd);
bool hk_m5_pass_merge_begin_ex(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info,
                               bool allow_owned_deferred_clear);
bool hk_m5_g17p_storage_split_before_draw(struct hk_cmd_buffer *cmd);

/* Return whether a physical render was finalized (empty renders can vanish). */
static inline void
hk_fs2cs_flush_pending(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->state.fs2cs.pending))
      hk_fs2cs_flush_pending_slow(cmd);
}

/* Whether an open CDM control stream may coalesce a following FS2CS render
 * pass (either an existing FS2CS batch or a plain compute stream). Excludes
 * transfers, queries, end/vertex timestamps, AS builds, ray queries, immediate
 * writes, host-flush / visible-completion / barrier-split streams, RT global
 * stacks, geometry-heap slots, and streams already at the coalescing batch
 * cap. A TOP_OF_PIPE start timestamp already attached to the stream stays
 * valid at the start of the coalesced batch. */
static inline bool
hk_fs2cs_cs_coalesceable(const struct hk_cs *cs)
{
   if (!cs || cs->type != HK_CS_CDM)
      return false;

   const uint16_t allowed_kinds =
      HK_SYNC_GFX | HK_SYNC_GFX_MEM | HK_SYNC_COMPUTE;

   return (cs->sync.kind & (HK_SYNC_GFX | HK_SYNC_COMPUTE)) &&
          !(cs->sync.kind & ~allowed_kinds) &&
          cs->stats.cmds < HK_FS2CS_MAX_COALESCED_BATCH &&
          !cs->g18_dispatch_sealed && !cs->as_build && !cs->m5_native_rq &&
          !cs->gen1_native_rq && !cs->imm_writes.size &&
          !cs->query_reset_pending && !cs->query_access &&
          !cs->stats.query_copy_dispatches && !cs->host_qcopies.size &&
          !cs->cdm_barrier_split && !cs->rt_global_stack_bo &&
          !cs->rt_stack_replay && !cs->visible_completion &&
          !cs->has_host_flush && !cs->sync.heap_slot &&
          !cs->timestamp.end.handle && !cs->timestamp.vtx_end.handle &&
          !cs->timestamp.end.event;
}

static inline void
hk_fs2cs_end_deferred_cdm(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (unlikely(cmd->current_cs.gfx && cmd->current_cs.cs && dev &&
                hk_fs2cs_supported_chip(dev->dev.chip) &&
                cmd->current_cs.gfx->sync.dep[HK_SYNC_CDM].cut ==
                   cmd->current_cs.cs))
      hk_cmd_buffer_end_compute(cmd);
}

static bool
hk_cmd_buffer_end_graphics_ex(struct hk_cmd_buffer *cmd, bool final_end)
{
   hk_fs2cs_flush_pending(cmd);
   hk_tess_batch_flush(cmd);
   if (cmd->current_cs.pre_gfx &&
       unlikely(cmd->current_cs.pre_gfx->robust_index_pending.count))
      hk_flush_robust_index_pending(cmd, cmd->current_cs.pre_gfx);
   if (cmd->current_cs.pre_gfx &&
       unlikely(cmd->current_cs.pre_gfx->g17p_mesh_skip_pending.count))
      hk_flush_g17p_mesh_skip_pending(cmd, cmd->current_cs.pre_gfx);

   struct hk_cs *cs = cmd->current_cs.gfx;

   if (cs && cs->stats.cmds == 0 && hk_optimize_empty_vdm(cmd))
      cs = NULL;

   if (cs)
      hk_fs2cs_end_deferred_cdm(cmd);

   if (cs) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool full_usc_state = agx_chip_native_agx3(dev->dev.chip);
      /* Scissor and depth bias arrays are staged to dynamic arrays on the
       * CPU. When we end the control stream, they're done growing and are
       * ready for upload. G17P's ISP consumes these as full bit-40-set GART
       * addresses, matching native's USC-window allocations; a main-heap
       * address has bit 39 set and incorrectly selects the upper root.
       */
      if (!cs->uploaded_scissor ||
          cs->uploaded_scissor_size != cs->scissor.size) {
         cs->uploaded_scissor =
            full_usc_state
               ? hk_pool_usc_upload(cmd, cs->scissor.data, cs->scissor.size, 64)
               : hk_pool_upload(cmd, cs->scissor.data, cs->scissor.size, 64);
         cs->uploaded_scissor_size = cs->scissor.size;
      }

      if (!cs->uploaded_zbias ||
          cs->uploaded_zbias_size != cs->depth_bias.size) {
         cs->uploaded_zbias =
            full_usc_state
               ? hk_pool_usc_upload(cmd, cs->depth_bias.data,
                                    cs->depth_bias.size, 64)
               : hk_pool_upload(cmd, cs->depth_bias.data,
                                cs->depth_bias.size, 64);
         cs->uploaded_zbias_size = cs->depth_bias.size;
      }

      /* TODO: maybe free scissor/depth_bias now? */
      cs->current = hk_cmd_buffer_emit_vdm_terminate(cmd, cs->current);

      /* A mid-pass physical render end (e.g. an intra-pass BY_REGION barrier
       * split) stores every non-spilled colour attachment through partial EOT
       * while the API render pass remains active. Mark Gen9 lazy-decompressed
       * storage+RT attachments dirty immediately so a subsequent storage-image
       * draw in the same API render pass decompresses them in pre_gfx. */
      if (!final_end && cmd->sync.in_pass &&
          dev->g17p_storage_decomp.enabled)
         hk_g17p_storage_mark_render_dirty(cmd, &cmd->state.gfx.render, true);
   }

   cmd->current_cs.gfx = NULL;
   cmd->state.m5_g17p_storage_merged = false;
   if (cmd->used_gfx) {
      hk_agx3_direct_draw_fast_drop(&cmd->state.gfx);
      cmd->state.gfx.render.kept_local_read_barrier = false;
   }

   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.pre_gfx);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   assert(cmd->current_cs.pre_gfx == NULL);
   assert(cmd->current_cs.post_gfx == NULL);

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   cmd->uses_heap = false;
   cmd->heap_slot_assigned = false;
   cmd->heap_slot = 0;
   return cs != NULL;
}

static bool
hk_cmd_buffer_end_graphics(struct hk_cmd_buffer *cmd)
{
   return hk_cmd_buffer_end_graphics_ex(cmd, false);
}

static inline uint64_t
hk_pipeline_stat_addr(struct hk_cmd_buffer *cmd,
                      VkQueryPipelineStatisticFlagBits stat)
{
   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   VkQueryPipelineStatisticFlags flags = root->draw.pipeline_stats_flags;

   if (flags & stat) {
      assert(!cmd->in_meta && "queries paused for meta");
      assert(util_bitcount(stat) == 1 && "by construction");

      uint32_t index;
      UNUSED const bool present =
         hk_pipeline_statistics_report_index(flags, stat, &index);
      assert(present && "enabled statistic has a compact report index");

      return root->draw.pipeline_stats + (sizeof(uint64_t) * index);
   } else {
      /* Query disabled */
      return AGX_SCRATCH_PAGE_ADDRESS;
   }
}

static inline bool
hk_stat_enabled(uint64_t addr)
{
   return addr != AGX_SCRATCH_PAGE_ADDRESS;
}

/* A shader part stored in the disk cache (hk_cmd_draw.c) is its
 * agx_shader_info followed by the binary. The cache does not authenticate
 * what it returns, so a record whose info does not fit its binary or binding
 * array (agx_shader_part_info_valid()) yields NULL: a miss, and the part is
 * rebuilt. The part and its binary are owned by mem_ctx and malloc. */
struct agx_shader_part *hk_part_from_blob(const uint8_t *data, size_t size,
                                          void *mem_ctx);

/* AGX3 render pass continuation (hk_cmd_draw.c): a pipeline barrier recorded
 * while an ended instance is still continuable decides whether the next one
 * may continue in its stream. */
void hk_m5_pass_merge_barrier(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info);

/* Submit-time render packing (hk_render_pack.h, hk_cmd_draw.c): a pipeline
 * barrier beside the command buffer's first or last render pass instance
 * (and its end), and the edges of a command buffer whose recording ends. */
void hk_render_pack_begin(struct hk_cmd_buffer *cmd,
                          const VkRenderingInfo *info);
void hk_render_pack_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info);
void hk_render_pack_barrier_done(struct hk_cmd_buffer *cmd);
void hk_render_pack_end_cmd(struct hk_cmd_buffer *cmd);
bool hk_try_fold_msaa_resolve(struct hk_cmd_buffer *cmd,
                              const VkResolveImageInfo2 *info);

/* An ordered continuation (hk_cs::m5_ordered) ends at a command that may
 * break its memory equivalence (reason names the command). */
void hk_m5_pass_merge_end_ordered(struct hk_cmd_buffer *cmd,
                                  const char *reason);

/* Graphics descriptor updates while an ordered continuation is open, and
 * bookkeeping of the images graphics push descriptors reference. */
void hk_m5_pass_merge_note_push(struct hk_cmd_buffer *cmd,
                                struct hk_image_view *iview);
static inline void
hk_m5_pass_merge_note_set_bind(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.gfx;
   if (unlikely(cs && cs->m5_ordered_needs_att_split && !cs->m5_layout_proof))
      cmd->state.m5_ordered_split = true;
}

/* The vertex stage program of record draw_id > 0 of a multi-draw
 * (hk_cmd_buffer.c): only the draw parameters and draw index may differ from
 * the program the previous record of the same multi-draw published. */
uint64_t hk_m5_multi_draw_vertex_program(struct hk_cmd_buffer *cmd,
                                         struct hk_shader *s,
                                         struct hk_linked_shader *linked);

struct hk_agx3_multi_draw_ioto_reloc {
   uint64_t dest[2];
   uint32_t delta;
   uint16_t offset;
   uint8_t short_mask;
   bool is_draw_id;
};

/* Pre-patched vertex-stage Ioto template for a multi-draw indirect loop.
 * Static uniform ranges are patched into `bytes` once; each record only
 * reserves arena space, copies `bytes`, and patches `dyn_relocs`. */
struct hk_agx3_multi_draw_ioto_tpl {
   uint8_t bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
   uint16_t length;
   bool cached_cmd_mem;
   uint8_t dyn_reloc_count;
   uint32_t draw_params_mask;
   uint32_t draw_id_mask;
   struct hk_agx3_multi_draw_ioto_reloc dyn_relocs[HK_G17P_PATCH_MAX_RELOCS];
};

bool hk_agx3_multi_draw_ioto_prepare(struct hk_cmd_buffer *cmd,
                                     struct hk_shader *s,
                                     struct hk_linked_shader *linked,
                                     bool uses_base_param, bool uses_draw_id,
                                     struct hk_agx3_multi_draw_ioto_tpl *tpl);

void hk_agx3_multi_draw_ioto_finish(struct hk_cmd_buffer *cmd,
                                    const struct hk_agx3_multi_draw_ioto_tpl *tpl,
                                    uint64_t pipeline_program,
                                    uint64_t draw_params, uint64_t draw_id_ptr);

void hk_agx3_arm_direct_draw_fast(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint16_t draw_id, struct agx_draw draw,
                                 bool needs_idx_robust, bool geom, bool tess,
                                 bool adj);

bool hk_agx3_push_bypass_ioto_prepare(struct hk_cmd_buffer *cmd,
                                      struct hk_shader *s,
                                      struct hk_linked_shader *linked,
                                      struct hk_agx3_direct_draw_fast *fast);

void hk_agx3_fast_sync_vs_template(struct hk_cmd_buffer *cmd,
                                   struct hk_agx3_direct_draw_fast *fast);

bool hk_agx3_fast_desc_rebind_programs(struct hk_cmd_buffer *cmd,
                                       struct hk_agx3_direct_draw_fast *fast,
                                       bool vb_base_changed,
                                       bool vb_clamp_changed,
                                       bool draw_params_changed,
                                       uint64_t current_fs_program,
                                       uint64_t *vs_prog_out,
                                       uint64_t *fs_prog_out,
                                       bool *uploaded_root_out);

bool hk_agx3_try_fast_direct_draw_indexed(struct hk_cmd_buffer *cmd,
                                          uint32_t indexCount,
                                          uint32_t instanceCount,
                                          uint32_t firstIndex,
                                          int32_t vertexOffset,
                                          uint32_t firstInstance);

bool hk_agx3_try_fast_direct_dispatch(struct hk_cmd_buffer *cmd,
                                      uint32_t baseGroupX, uint32_t baseGroupY,
                                      uint32_t baseGroupZ, uint32_t groupCountX,
                                      uint32_t groupCountY,
                                      uint32_t groupCountZ);

struct libagx_indirect_ioto_reloc;

/* Prepare a GPU-patchable Ioto vertex-program template and its varying
 * relocations (draw parameters / draw ID) for a multi-draw indirect VDM
 * builder. Returns false when the active vertex launch cannot be patched
 * cleanly across [0, max_draw_count). */
bool hk_agx3_indirect_ioto_prepare(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t in_va, uint32_t stride_B,
   uint32_t param_offset_B, uint64_t draw_ids_va, uint32_t max_draw_count,
   uint64_t *ioto_template_gpu, uint32_t *ioto_copy_dwords,
   uint32_t *ioto_stride_B, struct libagx_indirect_ioto_reloc *relocs,
   uint32_t *reloc_count);

/* Dispatch a 1-thread PREGFX compute kernel to materialize a hoisted AGX3
 * vertex preamble from root_ptr into out_ptr before the render pass runs. */
bool hk_dispatch_preamble_cs(struct hk_cmd_buffer *cmd,
                             struct hk_shader *preamble_cs, uint64_t root_ptr,
                             uint64_t out_ptr);

void hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                                  const VkCommandBufferBeginInfo *pBeginInfo);
void hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                                 const VkCommandBufferBeginInfo *pBeginInfo);

void hk_cmd_invalidate_graphics_state(struct hk_cmd_buffer *cmd);
void hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd);
/* Non-static for unit tests (hk_cpu_upload_bench). */
void hk_xfer_check_draw_slow(struct hk_cmd_buffer *cmd, uint64_t extra_lo,
                             uint64_t extra_hi);

void hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                         const mesa_shader_stage *stages,
                         struct vk_shader **const shaders);

void hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                                 const mesa_shader_stage stage,
                                 struct hk_api_shader *shader);

void hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                                struct hk_api_shader *shader);

void hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                               struct hk_addr_range addr_range);

static inline struct hk_descriptor_state *
hk_get_descriptors_state(struct hk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      hk_cmd_mark_gfx_used(cmd);
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      cmd->used_cs = true;
      return &cmd->state.cs.descriptors;
   case VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR:
      cmd->used_rt = true;
      return &cmd->rt.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                          struct hk_descriptor_state *desc);

static inline bool
hk_agx3_push_dirty_flushable(const struct hk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      if (unlikely(desc->push[set_idx] == NULL))
         return false;
   }
   return true;
}
void hk_flush_oq_merges(struct hk_cmd_buffer *cmd);
void hk_release_oq_segments(struct hk_cmd_buffer *cmd);

void hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

void hk_cmd_upload_draw_params(struct hk_cmd_buffer *cmd, uint32_t first,
                               uint32_t first_instance);
void hk_cmd_upload_draw_id(struct hk_cmd_buffer *cmd, uint32_t draw_id);
uint64_t hk_cmd_upload_constants(struct hk_cmd_buffer *cmd,
                                 const struct hk_shader *shader,
                                 mesa_shader_stage stage);
uint64_t hk_cmd_upload_group_count(struct hk_cmd_buffer *cmd,
                                   VkDispatchIndirectCommand group_count);
void hk_cmd_print_upload_stats(struct hk_cmd_buffer *cmd);

uint64_t hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);
uint64_t hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                           const struct hk_shader *s);

void hk_reserve_scratch_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s);

static inline void
hk_reserve_scratch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   struct hk_shader *s)
{
   /* Not scratch but this is the most convenient place for this... */
   cs->uses_sampler_heap |= s->b.info.uses_sampler_heap;
   if (s->info.stage == MESA_SHADER_FRAGMENT &&
       (s->b.info.uses_txf || s->b.info.uses_sampler_heap ||
        s->b.info.texture_state_count || s->b.info.sampler_state_count ||
        s->info.fs.has_input_attachments || s->info.fs.writes_memory ||
        s->info.writes_external_memory))
      cs->fs_reads_images = true;

   /* G17P, M5, and G18G publish a shader's spill frame as thread-private
    * storage in their SPECTPR. There is no helper-program stack, and the
    * kernel rejects a command that names one. */
   if ((s->b.info.scratch_size == 0 && s->b.info.preamble_scratch_size == 0) ||
       agx_chip_agx3_path(hk_cmd_buffer_device(cmd)->dev.chip))
      return;

   hk_reserve_scratch_slow(cmd, cs, s);
}

/* Whether non-NULL stream a precedes b in recording/list order, matching
 * hk_sync_later(). */
static inline bool
hk_sync_before(const struct hk_cs *a, const struct hk_cs *b)
{
   assert(a && b);
   if (a->sync.seq != b->sync.seq)
      return a->sync.seq < b->sync.seq;
   return a->sync.pre_seq < b->sync.pre_seq;
}

/* Whether image barriers of the command buffer order only the vertex work
 * that reads images (hk_sync.h, HK_SYNC_GFX_IMG). */
static inline bool
hk_sync_image_class(const struct hk_cmd_buffer *cmd)
{
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;
   return agx_chip_agx3_path(chip);
}

/* Check whether any bound pre-rasterization stage reads images or writes
 * external memory when a non-VS pre-raster stage (TCS/TES/GS/Task/Mesh) is
 * active. Returns true when image sync is needed; sets *writes_mem_out when
 * any active pre-raster stage writes external memory (or XFB is enabled). */
static inline bool
hk_pre_raster_non_vs_image_sync(const struct hk_graphics_state *gfx,
                                bool *writes_mem_out)
{
   const bool non_vs =
      gfx->shaders[MESA_SHADER_TESS_CTRL] ||
      gfx->shaders[MESA_SHADER_TESS_EVAL] ||
      gfx->shaders[MESA_SHADER_GEOMETRY] ||
      gfx->shaders[MESA_SHADER_TASK] ||
      gfx->shaders[MESA_SHADER_MESH];
   if (!non_vs)
      return false;

   if (gfx->xfb_enabled) {
      if (writes_mem_out)
         *writes_mem_out = true;
      return true;
   }

   static const mesa_shader_stage pre_raster_stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_TESS_CTRL,
      MESA_SHADER_TESS_EVAL,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_TASK,
      MESA_SHADER_MESH,
   };
   bool reads_img = false;
   for (unsigned i = 0; i < ARRAY_SIZE(pre_raster_stages); ++i) {
      const mesa_shader_stage stage = pre_raster_stages[i];
      const struct hk_api_shader *api = gfx->shaders[stage];
      if (!api)
         continue;
      const unsigned n = hk_num_variants(stage);
      for (unsigned v = 0; v < n; ++v) {
         const struct hk_shader *s = &api->variants[v];
         if (s->info.writes_external_memory) {
            if (writes_mem_out)
               *writes_mem_out = true;
            return true;
         }
         if (s->info.reads_images)
            reads_img = true;
      }
   }
   return reads_img;
}

static inline bool
hk_sync_cs_covers_frag_img(const struct hk_cmd_buffer *cmd,
                           const struct hk_cs *cs)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->frag_img_barrier_count)
      return true;
   const struct hk_cs *cur_cut = cs->sync.dep[HK_SYNC_VDM].cut;
   return !st->frag_img_barrier_max_vdm ||
          (cur_cut &&
           cur_cut->sync.seq >= st->frag_img_barrier_max_vdm->sync.seq);
}

static inline bool
hk_sync_cs_covers_cdm_ro_frag(const struct hk_cmd_buffer *cmd,
                              const struct hk_cs *cs)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->cdm_ro_img_barrier_frag_count)
      return true;
   const struct hk_sync_dep *cur = &cs->sync.dep[HK_SYNC_CDM];
   if (st->cdm_ro_img_barrier_frag_max_cdm &&
       (!cur->cut ||
        cur->cut->sync.seq < st->cdm_ro_img_barrier_frag_max_cdm->sync.seq))
      return false;
   if ((cur->prior & st->cdm_ro_img_barrier_frag_prior) !=
       st->cdm_ro_img_barrier_frag_prior)
      return false;
   return true;
}

/* Record the bloom of images read by any graphics stage of this render so
 * narrowed COLOR_ATTACHMENT_OUTPUT barriers preserve WAR execution order when
 * a later render writes one of those images as an attachment, and materialize
 * any deferred attachment->fragment-read or compute->read-only barriers that
 * overlap the render's read set. Texel buffer descriptors mark their set
 * gfx_img_unsafe. */
static inline void
hk_note_gfx_read_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        const struct hk_shader *hw_vs,
                        const struct hk_shader *fs, bool pre_raster_complex)
{
   if (!hk_sync_image_class(cmd))
      return;

   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   if (cs->sync.read_img_bloom != UINT64_MAX &&
       (pre_raster_complex ||
        (hw_vs &&
         (hw_vs->info.reads_images || hw_vs->info.reads_texel_buffers)) ||
        (fs && (fs->info.reads_images || fs->info.reads_texel_buffers)))) {
      if (unlikely(pre_raster_complex || desc->buffer_active)) {
         cs->sync.read_img_bloom = UINT64_MAX;
         cs->sync.read_img_def_gen = 0;
      } else if (unlikely(desc->push_dirty) ||
                 cs->sync.read_img_desc_gen !=
                    desc->non_dynbuf_generation + 1) {
         uint64_t gfx_bloom = 0;
         uint32_t active_sets = desc->bound_sets_mask | desc->push_active;
         u_foreach_bit(s, active_sets) {
            if (desc->push_active & BITFIELD_BIT(s)) {
               if (!desc->push[s] || desc->push[s]->gfx_img_unsafe) {
                  gfx_bloom = UINT64_MAX;
                  break;
               }
               gfx_bloom |= desc->push[s]->gfx_img_bloom;
            } else {
               const struct hk_descriptor_set *set = desc->sets[s];
               if (!set || !set->layout || set->layout->has_uab_gfx_images ||
                   __atomic_load_n(&set->gfx_img_unsafe, __ATOMIC_RELAXED)) {
                  gfx_bloom = UINT64_MAX;
                  break;
               }
               gfx_bloom |=
                  __atomic_load_n(&set->gfx_img_bloom, __ATOMIC_RELAXED);
            }
         }
         const uint64_t prev_bloom = cs->sync.read_img_bloom;
         cs->sync.read_img_bloom = prev_bloom | gfx_bloom;
         if (cs->sync.read_img_bloom != prev_bloom)
            cs->sync.read_img_def_gen = 0;
         if (likely(!desc->push_dirty))
            cs->sync.read_img_desc_gen = desc->non_dynbuf_generation + 1;
      }
   }
   const bool need_frag_img =
      unlikely(cmd->sync.frag_img_barrier_count) &&
      !hk_sync_cs_covers_frag_img(cmd, cs);
   const bool need_cdm_ro =
      unlikely(cmd->sync.cdm_ro_img_barrier_frag_count) &&
      !hk_sync_cs_covers_cdm_ro_frag(cmd, cs);
   if (unlikely(need_frag_img || need_cdm_ro)) {
      if (unlikely(cmd->in_meta)) {
         hk_sync_frag_images(cmd, cs, UINT64_MAX);
      } else if (fs && cs->sync.read_img_def_gen !=
                          cmd->sync.def_img_barrier_gen + 1) {
         const uint64_t def_bloom =
            (need_frag_img ? cmd->sync.frag_img_barrier_bloom : 0) |
            (need_cdm_ro ? cmd->sync.cdm_ro_img_barrier_frag_bloom : 0);
         if (cs->sync.read_img_bloom == UINT64_MAX)
            hk_sync_frag_images(cmd, cs, UINT64_MAX);
         else if (cs->sync.read_img_bloom & def_bloom)
            hk_sync_frag_images(cmd, cs, cs->sync.read_img_bloom);
         cs->sync.read_img_def_gen = cmd->sync.def_img_barrier_gen + 1;
      }
   }
}

/* G17P and M5: a draw whose pre-rasterization shaders may read images
 * orders its render's vertex half after the image barriers before it
 * (HK_SYNC_GFX_IMG). Software tessellation, geometry, task, and mesh stages
 * check per-stage reads_images / writes_external_memory instead of forcing
 * image sync unconditionally, and texel-buffer-only vertex shaders
 * (reads_texel_buffers) do not trigger image sync.
 *
 * An image or buffer barrier's memory dependency covers only its resource,
 * but its execution dependency covers all work in its stages, so pre-raster
 * work that writes external memory (stores, atomics, transform feedback) is
 * ordered after all earlier graphics barriers (hk_sync_vertex_exec). */
static inline void
hk_note_pre_raster_images_ex(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             bool indexed)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   if (!hk_sync_image_class(cmd))
      return;

   const struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   const bool non_vs_pre_raster =
      gfx->shaders[MESA_SHADER_TESS_CTRL] ||
      gfx->shaders[MESA_SHADER_TESS_EVAL] ||
      gfx->shaders[MESA_SHADER_GEOMETRY] ||
      gfx->shaders[MESA_SHADER_TASK] ||
      gfx->shaders[MESA_SHADER_MESH];
   const bool pre_raster_complex =
      !hw_vs || hw_vs->info.writes_external_memory || gfx->xfb_enabled ||
      non_vs_pre_raster;
   const struct hk_descriptor_state *desc = &gfx->descriptors;
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);

   hk_note_gfx_read_images(cmd, cs, hw_vs, hk_bound_fs(cmd),
                           pre_raster_complex);

   if ((pre_raster_complex || hw_vs->info.reads_external_memory) &&
       (!cs->sync.vtx_mem || cs->sync.vtx_mem_epoch != cmd->sync.epoch))
      hk_sync_vertex_mem(cmd, cs);
   if ((pre_raster_complex || indexed || hw_vs->info.vs.attribs_read != 0) &&
       (!cs->sync.vtx_vb || cs->sync.vtx_vb_epoch != cmd->sync.epoch))
      hk_sync_vertex_vb(cmd, cs);
   if ((pre_raster_complex || hw_vs->info.reads_ubo) &&
       (!cs->sync.vtx_ubo || cs->sync.vtx_ubo_epoch != cmd->sync.epoch))
      hk_sync_vertex_ubo(cmd, cs);

   struct hk_cs *pre = cmd->current_cs.pre_gfx;
   const bool pre_before = pre && hk_sync_before(pre, cs);
   const bool upgrade_pre_exec =
      pre_before &&
      (pre->sync.pre_gfx_no_img_sync || pre->sync.depth_only_pre_gfx ||
       pre->sync.indirect_vdm_pre_gfx);
   if (cs->sync.vtx_exec && cs->sync.vtx_images_epoch == cmd->sync.epoch &&
       !upgrade_pre_exec)
      return;

   if (!hw_vs || hw_vs->info.writes_external_memory || gfx->xfb_enabled) {
      hk_sync_vertex_exec(cmd, cs);
      return;
   }

   if (non_vs_pre_raster) {
      bool writes_mem = false;
      if (!hk_pre_raster_non_vs_image_sync(gfx, &writes_mem))
         return;
      if (writes_mem)
         hk_sync_vertex_exec(cmd, cs);
      else
         hk_sync_vertex_images(cmd, cs);
      return;
   }

   const bool upgrade_pre_img = pre_before && pre->sync.pre_gfx_no_img_sync;
   if (cs->sync.vtx_img_unsafe && cs->sync.vtx_images_epoch == cmd->sync.epoch &&
       !upgrade_pre_img)
      return;

   if (!hw_vs->info.reads_images)
      return;

   /* From here on the only pre-rasterization stage is a hardware vertex
    * shader that writes no memory: where its image reads cannot be
    * enumerated, it still cannot read an attachment cs binds in an
    * attachment-only layout (hk_sync_vertex_images_readonly()). */
   if (desc->buffer_active) {
      hk_sync_vertex_images_readonly(cmd, cs);
      return;
   }

   uint64_t draw_bloom = 0;
   for (unsigned s = 0; s < HK_MAX_SETS; ++s) {
      if (desc->push_active & BITFIELD_BIT(s)) {
         if (!desc->push[s] || desc->push[s]->vs_img_unsafe) {
            hk_sync_vertex_images_readonly(cmd, cs);
            return;
         }
         const uint64_t push_state = desc->push[s]->vs_img_alias_state;
         if (push_state != HK_VS_IMG_ALIAS_NONE) {
            if (push_state == HK_VS_IMG_ALIAS_UNSAFE || !dev ||
                (push_state - 1) !=
                   __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE)) {
               hk_sync_vertex_images_readonly(cmd, cs);
               return;
            }
            hk_sync_note_alias_att_bloom(cmd, push_state - 1);
         }
         draw_bloom |= desc->push[s]->vs_img_bloom;
      } else if (desc->sets[s]) {
         const struct hk_descriptor_set *set = desc->sets[s];
         if (!set->layout || set->layout->has_uab_vs_images ||
             __atomic_load_n(&set->vs_img_unsafe, __ATOMIC_RELAXED)) {
            hk_sync_vertex_images_readonly(cmd, cs);
            return;
         }
         const uint64_t set_state =
            __atomic_load_n(&set->vs_img_alias_state, __ATOMIC_ACQUIRE);
         if (set_state != HK_VS_IMG_ALIAS_NONE) {
            if (set_state == HK_VS_IMG_ALIAS_UNSAFE || !dev ||
                (set_state - 1) !=
                   __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE)) {
               hk_sync_vertex_images_readonly(cmd, cs);
               return;
            }
            hk_sync_note_alias_att_bloom(cmd, set_state - 1);
         }
         draw_bloom |= __atomic_load_n(&set->vs_img_bloom, __ATOMIC_RELAXED);
      }
   }

   hk_sync_vertex_images_bloom(cmd, cs, draw_bloom);
}

static inline void
hk_note_pre_raster_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   hk_note_pre_raster_images_ex(cmd, cs, false);
}

/* AGX2 returns its shader-base-relative USC offset.  G17P returns the absolute
 * 48-bit Ioto program VA consumed by HAL200 VDM state. */
struct agx3_ioto_uniform_range;

bool hk_m5_compute_uniform_dma_ranges_for_bind_point(
   struct hk_cmd_buffer *cmd, VkPipelineBindPoint bind_point,
   const struct hk_root_descriptor_table *root_override,
   const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t capacity, size_t *count);
bool hk_m5_compute_uniform_dma_ranges(
   struct hk_cmd_buffer *cmd, const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t capacity, size_t *count);
bool hk_fs2cs_build_uniform_ranges(
   struct hk_cmd_buffer *cmd,
   const struct hk_root_descriptor_table *root_copy,
   struct hk_shader *s, uint64_t root_gpu, uint64_t texture_pointers,
   struct agx3_ioto_uniform_range *ranges, size_t max_ranges,
   size_t *count_out);

int8_t hk_g17p_dma_set_index(const struct hk_shader *s);
uint64_t hk_g17p_dma_set_base(const struct hk_cmd_buffer *cmd,
                              const struct hk_shader *s);

static inline uint64_t
hk_g17p_dma_set_base_from_index(const struct hk_cmd_buffer *cmd, int8_t set_idx)
{
   if (set_idx < 0)
      return 0;

   const uint64_t base = cmd->state.gfx.descriptors.root.sets[set_idx];
   return base ? base : AGX_ZERO_PAGE_ADDRESS;
}

struct agx3_ioto_uniform_range;
bool hk_g17p_dma_buffer_in(const struct hk_descriptor_state *desc, int set,
                           unsigned descriptor_B,
                           struct hk_buffer_address *buffer);
bool hk_g17p_dma_ranges_with_root(
   const struct hk_descriptor_state *desc,
   const struct hk_root_descriptor_table *root_override,
   const struct hk_shader *s, uint64_t root_ptr,
   struct agx3_ioto_uniform_range *ranges, size_t max_ranges, size_t *count_io,
   uint8_t *sources);
bool hk_g17p_dma_ranges(const struct hk_descriptor_state *desc,
                        const struct hk_shader *s, uint64_t root_ptr,
                        struct agx3_ioto_uniform_range *ranges,
                        size_t max_ranges, size_t *count_io,
                        uint8_t *sources);
bool hk_g17p_graphics_uniform_ranges(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   const struct hk_linked_shader *linked, uint64_t root_ptr,
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES],
   size_t *range_count, uint8_t *sources);

uint64_t hk_upload_native_mesh_program(struct hk_cmd_buffer *cmd,
                                      struct hk_shader *s,
                                      struct hk_linked_shader *linked, bool object,
                                      bool task);
uint64_t hk_upload_usc_words(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                             struct hk_linked_shader *linked);

struct hk_agx2_vs_usc_template {
   uint8_t *buf;
   size_t size;
   size_t draw_params_off;
   size_t draw_id_off;
   unsigned vbo_count;
   bool has_draw_params;
   bool has_draw_id;
};

bool hk_agx2_build_vs_usc_template(struct hk_cmd_buffer *cmd,
                                   struct hk_shader *s,
                                   struct hk_linked_shader *linked,
                                   bool uses_base_param, bool uses_draw_id,
                                   uint8_t *stack_buf, size_t stack_buf_size,
                                   struct hk_agx2_vs_usc_template *out);
uint64_t hk_agx3_try_push_only_vs_program(struct hk_cmd_buffer *cmd,
                                          struct hk_shader *s,
                                          struct hk_linked_shader *linked);
uint64_t hk_agx3_try_blend_const_only_fs_program(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, const struct hk_shader *hw_vs);

void hk_usc_upload_spilled_rt_descs(struct agx_usc_builder *b,
                                    struct hk_cmd_buffer *cmd);

void hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs);

/* Initializes compression metadata during a layout transition
 * (brl_sync_transition_begin()):
 *  - compressed storage images moved out of UNDEFINED on chips where storage
 *    PBEs cannot merge partial writes over stale metadata, and
 *  - compressed images moved out of ZERO_INITIALIZED_EXT on chips where zeroed
 *    metadata does not decode as zero (initializing compressed levels to solid
 *    zero).
 * brl_discard_init_prepare() returns whether the dependency has such an image
 * and takes its first scope; call it before the dependency's hk_sync_barrier(),
 * and brl_discard_init_record() with the returned second scope after it.
 * ax03_src joins the first scope of an AX03 acquire, whose own source stages
 * an ownership transfer ignores: an event wait passes its first scope there
 * when no poll orders the transition after it. */
bool brl_discard_init_prepare(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info, uint16_t ax03_src,
                              uint16_t *dst_kinds);
void brl_discard_init_record(struct hk_cmd_buffer *cmd,
                             const VkDependencyInfo *info, uint16_t dst_kinds);

/* As hk_cdm_cache_flush(), for a flush an application dependency asks for.
 * With `memory`, the flush also has memory scope on G17P and M5: needed for
 * host availability, and for device dependencies once the same memory may be
 * reached through more than one virtual address (hk_cdm_alias_scope()). A
 * trailing strong flush without memory scope is upgraded in place. The caller
 * ensures space for one barrier record. */
void hk_cdm_visibility_flush(struct hk_device *dev, struct hk_cs *cs,
                             bool memory);

/* The AGX3 strong flush record hk_cdm_visibility_flush(dev, cs, memory)
 * appends, for a stream the driver builds outside a command buffer. False
 * where the chip has no grounded encoding. */
bool hk_cdm_pack_visibility_flush(const struct hk_device *dev, bool memory,
                                  uint8_t packed[AGX3_CDM_BARRIER_SIZE]);

/* hk_device::cdm_host_write_flush. */
uint32_t hk_cdm_host_write_flush_word(const struct hk_device *dev);

/* Whether hk_cdm_visibility_flush(dev, cs, memory) would record anything. */
bool hk_cdm_visibility_flush_needed(const struct hk_device *dev,
                                    const struct hk_cs *cs, bool memory);

void hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                                 struct agx_cdm_launch_word_0_packed launch,
                                 uint32_t usc, struct agx_grid grid,
                                 struct agx_workgroup local_size,
                                 bool allow_defer);

void hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                          struct agx_shader_info *info, uint32_t usc,
                          struct agx_grid grid,
                          struct agx_workgroup local_size);

void hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, struct agx_grid grid,
                            struct agx_workgroup local_size);

void hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s, struct agx_grid grid,
                             struct agx_workgroup local_size);
void hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_shader *s, struct agx_grid grid,
                             struct agx_workgroup local_size);
bool hk_g18_materialize_rt_stack_launch(
   struct hk_device *dev, const struct hk_rt_stack_replay *replay,
   uint64_t stack_va, uint8_t *root_cpu, uint64_t root_va,
   uint8_t *ioto_cpu, uint64_t ioto_va, size_t ioto_cap,
   size_t *ioto_len_out, uint8_t *stream_cpu, size_t stream_cap,
   size_t *stream_len_out);

bool hk_gen1_upload_fragment_query_state(struct hk_cmd_buffer *cmd, bool vertex_stage,
   struct agx3_ioto_uniform_range *range);
bool hk_gen1_upload_rq_uniforms(struct hk_cmd_buffer *cmd, uint32_t *context,
                                unsigned context_words, bool profile,
                                struct agx3_ioto_uniform_range *range);
bool hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd, uint32_t *context,
                                   unsigned context_words, bool profile,
                                   bool candidates,
                                   struct agx3_ioto_uniform_range *range);

void hk_g17p_prewarm_linked_compute_shader(struct hk_device *dev,
                                            struct hk_shader *s,
                                            struct hk_linked_shader *linked);
void hk_g17p_linked_compute_cache_finish(struct hk_linked_shader *linked);
void hk_g17p_linked_graphics_cache_finish(struct hk_device *dev,
                                          struct hk_linked_shader *linked);

/*
 * Saved application state around a driver-internal meta operation.  The
 * acceleration-structure builder needs this as much as a blit does: the
 * common build shaders bind their own compute pipeline and push constants,
 * so a build recorded between two application dispatches would otherwise
 * silently clobber them.
 */
struct hk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];
   bool folded_gs;
   struct hk_addr_range vb0;
   struct hk_descriptor_set *desc0;
   uint32_t desc0_update_seq;
   /* Nested meta must retain the outer query/conditional-rendering scope. */
   bool in_meta;
   bool has_push_desc0;
   bool push_active0;
   /* Set 0 bound from a descriptor buffer */
   bool buffer_active0;
   bool minmax_set0;
   bool embedded_samplers0;
   uint64_t buffer_set0;
   uint32_t buffer_set_size0;
   enum agx_visibility_mode occlusion;
   /* Where in hk_cmd_buffer::meta_push_saves the saved push set 0 starts */
   uint32_t push_desc0_offset;
   VkQueryPipelineStatisticFlags pipeline_stats_flags;
   uint8_t push[HK_MAX_PUSH_SIZE];
   /* The runtime's record of stages bound from a pipeline. */
   VkShaderStageFlags pipeline_shader_stages;
};

void hk_meta_begin(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                   VkPipelineBindPoint bind_point);
void hk_meta_end(struct hk_cmd_buffer *cmd, struct hk_meta_save *save,
                 VkPipelineBindPoint bind_point);

void hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd,
                          struct hk_api_shader *shader, uint64_t record_addr,
                          uint64_t rt_stack_addr, uint64_t group_count_addr,
                          struct agx_grid grid);

void hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer,
                               uint32_t invocations_x, uint32_t invocations_y,
                               uint32_t invocations_z);

/* Driver-owned, resident indirect arguments addressed through their primary
 * GPU VA. Sparse application buffers must use the public entrypoint. */
void hk_cmd_dispatch_indirect_addr(VkCommandBuffer command_buffer,
                                   VkDeviceAddress address);

/* Whether a compute launch on this device can take the scratch frame its
 * shader's register spills need. hk_dispatch_g17g_native() carries G18G
 * scratch through g18_compute_resources only when the kernel advertises
 * DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES, while hk_dispatch_m5_native()
 * takes it only with the kernel's compute resources (and refuses scratch
 * by this same rule). The compiler only spills to an occupancy cap
 * (optional_spills) where this holds. */
static inline bool
hk_compute_launch_takes_scratch(const struct agx_device *dev)
{
   if (agx_chip_g17_m5(dev->chip))
      return dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   if (agx_chip_is_agx3d(dev->chip))
      return agx_g18_compute_resources(dev);
   return true;
}

/* Record a G17P inline flags=5 strong tail: clears cdm_stream_has_images for
 * the open compute stream without advancing memory_flush_end or dropping
 * pending memory-scoped/transfer visibility flushes. */
static inline void
hk_cdm_note_g17p_inline_strong_tail(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs)
{
   cs->strong_flush_end = cs->current;
   cs->weak_barrier_end = NULL;
   if (cs == cmd->current_cs.cs) {
      cmd->state.cs.cdm_stream_has_images = false;
      cmd->state.cs.cdm_stream_has_as_build = false;
   }
}

static inline bool
hk_agx2_shader_uses_images(const struct hk_shader *s,
                           const struct hk_linked_shader *linked)
{
   return s->info.reads_images || s->info.writes_images ||
          s->info.reads_texel_buffers ||
          s->b.info.texture_state_count != 0 ||
          s->b.info.sampler_state_count != 0 || s->b.info.uses_sampler_heap ||
          s->b.info.uses_txf || (linked && linked->b.uses_txf) ||
          s->b.info.uses_ray_traversal;
}

static inline void
hk_dispatch_with_local_size(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            struct hk_shader *s, struct agx_grid grid,
                            struct agx_workgroup local_size)
{
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      hk_dispatch_g17g_native(cmd, cs, s, grid, local_size);
      return;
   }
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   if (m5 || agx_chip_native_agx3(dev->dev.chip)) {
      if (m5) {
         hk_dispatch_m5_native(cmd, cs, s, grid, local_size);
      } else {
         hk_reserve_scratch(cmd, cs, s);
         hk_dispatch_g17p_native(cmd, cs, s, grid, local_size);
      }
      /* Software graphics stages communicate through memory: VS outputs,
       * geometry counts and XFB bases are consumed by the next dispatch.
       * The application cannot supply barriers between these internal
       * stages. Preserve the AGX2 flush-after-launch contract, including
       * indirect launches, by strengthening the native ordering barrier.
       * Every M5 part needs this as G17P does. On M5 the flush has memory
       * scope (hk_cdm_cache_flush(): 0x6000157c, where G17P writes the plain
       * 0x60001560); without it, tessellated draws of the render CTS fail
       * on the M5 Ultra (G17D). */
      if (s->info.stage != MESA_SHADER_COMPUTE) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_cache_flush(dev, cs);
      }
      return;
   }

   uint64_t uploaded = hk_upload_usc_words(cmd, s, s->only_linked);
   if (uploaded > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint32_t usc = uploaded;

   const bool non_compute_or_meta =
      s->info.stage != MESA_SHADER_COMPUTE || cmd->in_meta;
   const bool uses_images =
      non_compute_or_meta || hk_agx2_shader_uses_images(s, s->only_linked);
   const bool needs_full_barrier = uses_images || agx_is_indirect(grid);
   if (cs == cmd->current_cs.cs && !HK_PERF(dev, FULLCDMBARRIER)) {
      if (non_compute_or_meta) {
         cmd->state.cs.cdm_barrier_full_needed = true;
         cmd->state.cs.cdm_barrier_war_only = false;
      } else if (needs_full_barrier && cs->pending_ssbo_image_flush) {
         cmd->state.cs.cdm_barrier_pending = true;
         cmd->state.cs.cdm_barrier_full_needed = true;
         cmd->state.cs.cdm_barrier_war_only = false;
      } else if (needs_full_barrier && !cmd->state.cs.cdm_barrier_war_only) {
         cmd->state.cs.cdm_barrier_full_needed = true;
      }
   }

   hk_reserve_scratch(cmd, cs, s);
   hk_dispatch_with_usc(dev, cs, &s->b.info, usc, grid, local_size);
   if (uses_images && cs == cmd->current_cs.cs &&
       cs->current != cs->strong_flush_end)
      cmd->state.cs.cdm_stream_has_images = true;
}

void hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         void *data, size_t data_size);
void hk_dispatch_precomp_m5(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                            enum agx_barrier barrier, enum libagx_program idx,
                            const void *data, size_t data_size);
struct agx_ptr hk_g18_indirect_stream_alloc(struct hk_cmd_buffer *cmd,
                                            const void *noop_tmpl,
                                            size_t tmpl_size);
bool hk_g18_emit_indirect_launch(
   struct hk_cmd_buffer *cmd, struct hk_cs **target,
   const struct agx3_compute_program *launch, struct agx_grid grid,
   struct agx_workgroup local_size,
   const struct drm_asahi_g18_compute_resources *target_res,
   void **tmpl_cpu_out);
void hk_dispatch_precomp_g17p(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                              enum agx_barrier barrier,
                              enum libagx_program idx, const void *data,
                              size_t data_size);

/* Turn a three/four/five-word indirect argument record into an execution-time
 * conditional record. `barrier` selects the ordered compute stream which must
 * precede its consumer. */
uint64_t hk_apply_conditional_rendering(struct hk_cmd_buffer *cmd,
                                        uint64_t source, uint32_t words,
                                        enum agx_barrier barrier);

#define MESA_DISPATCH_PRECOMP hk_dispatch_precomp

void hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
                    bool after_gfx);
void hk_queue_reset_heap(struct hk_cmd_buffer *cmd, uint64_t heap_addr);
/* Launch libagx_copy_timestamps for count copies in cs, the open
 * timestamp-only compute stream, which is ordered after the stamps they
 * read. */
void hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            const struct hk_stamp_copy *copies,
                            unsigned count);
bool hk_ensure_occlusion_query_for_draw(struct hk_cmd_buffer *cmd);

/* Dispatch the native G17P raw-address fill meta shader into an explicitly
 * selected compute stream.  The target may be the ordinary or post-graphics
 * stream; the latter preserves query-availability ordering. */
void hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                            uint64_t address, uint64_t size, uint32_t value);

/* Poll a naturally aligned 32-bit device address from a native G17P compute
 * stream until it reaches value. */
void hk_g17p_meta_wait_addr(struct hk_cmd_buffer *cmd, uint64_t address,
                            uint32_t value);

void agx_fill_velem_keys(const struct vk_vertex_input_state *vi,
                         uint64_t attribs_read, struct agx_velem_key *keys);

#define HK_ROBUST_INDEX_INLINE_MAX_B        (64u * 1024u)
#define HK_ROBUST_INDEX_INLINE_CB_BUDGET_B  (512u * 1024u)

bool hk_needs_index_robustness(struct hk_cmd_buffer *cmd,
                               struct agx_draw *draw,
                               const struct agx_draw *conditional_direct);

bool hk_direct_oob_can_lower_to_hw_indirect(struct hk_cmd_buffer *cmd,
                                            const struct agx_draw *draw);

bool hk_robust_index_inline_eligible(const struct hk_cmd_buffer *cmd,
                                     const struct agx_draw *draw,
                                     enum agx_primitive topology,
                                     uint32_t *alloc_B);

bool hk_robust_index_rewrite_admitted(const struct hk_device *dev,
                                      struct agx_draw draw,
                                      enum agx_primitive topology);

bool hk_robust_index_inline_eligible(const struct hk_cmd_buffer *cmd,
                                     const struct agx_draw *draw,
                                     enum agx_primitive topology,
                                     uint32_t *alloc_B);

struct agx_robustness hk_prolog_robustness(struct hk_device *dev);

bool hk_attachmentless_render(const struct hk_cs *cs);

void hk_attachmentless_vdm_bounds(const struct hk_cs *cs, uint32_t *width_px,
                                  uint32_t *height_px, uint32_t *layers);

bool hk_agx3_decompress_layout_level(struct hk_cmd_buffer *cmd,
                                     VkImageType image_type,
                                     const struct ail_layout *layout_in,
                                     uint64_t base, unsigned level,
                                     unsigned layer, uint32_t layer_count,
                                     bool reset_only, unsigned barrier);

bool hk_agx3_decompress_image_level(struct hk_cmd_buffer *cmd,
                                    const struct hk_image *image,
                                    unsigned plane, unsigned level,
                                    unsigned layer, uint32_t layer_count,
                                    bool reset_only, unsigned barrier);

/* VK_KHR_device_address_commands: the buffer and offset that the buffer
 * commands use for the address range. A range that may lie in a sparse
 * buffer (no FULLY_BOUND flag) is the sparse buffer itself, so its read-only
 * shadow and residency map apply. Any other range is a buffer owned by the
 * command buffer, placed at the address. VK_NULL_HANDLE on allocation failure,
 * which is recorded as the command buffer's error. */
VkBuffer hk_address_range_buffer(struct hk_cmd_buffer *cmd, uint64_t address,
                                 uint64_t size_B,
                                 VkAddressCommandFlagsKHR flags,
                                 uint64_t *offset_B);

/* Folds a VkMemoryRangeBarriersInfoKHR into buffer barriers; see
 * hk_cmd_buffer.c. */
VkBufferMemoryBarrier2 *hk_lower_range_barriers(const VkDependencyInfo *in,
                                                VkDependencyInfo *out);

/* Half-pixel dilation in NDC plus 1/256 px subpixel rounding margin for
 * VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT. A pixel touching a
 * bottom/right triangle edge has its pixel center exactly 0.5 px outside the
 * original edge; exact 0.5 px dilation (1 / |viewport| in NDC) places the
 * dilated edge directly on that pixel center, where the top-left fill rule
 * excludes it (and 8-bit subpixel snapping can round inward). Adding 1/256 px
 * (1/128 in NDC) keeps the pixel center strictly inside while staying well
 * within primitiveOverestimationSize = 0.5. */
static inline float
hk_conservative_ndc_half_px(float viewport_extent)
{
   const float abs_extent = fabsf(viewport_extent);
   return abs_extent > 0.0f ? ((1.0f + (1.0f / 128.0f)) / abs_extent) : 0.0f;
}

/* CULL bit 15 ("Primitive MSAA") selects 1x pixel-center rasterization
 * broadcast to all samples in a multisampled target. Required for Bresenham
 * lines and for VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT so
 * conservatively covered pixels have full sample coverage before pSampleMask
 * and shader SampleMask are applied. */
static inline bool
hk_primitive_msaa_enable(enum agx_object_type object_type,
                         bool bresenham_line, bool conservative_rast)
{
   return (object_type == AGX_OBJECT_TYPE_LINE && bresenham_line) ||
          conservative_rast;
}
