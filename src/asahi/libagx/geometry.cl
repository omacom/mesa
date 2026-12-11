/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl_vk.h"
#include "poly/cl/restart.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "util/macros.h"
#include "util/u_math.h"

KERNEL(1)
libagx_increment_ia(global uint32_t *ia_vertices,
                    global uint32_t *ia_primitives,
                    global uint32_t *vs_invocations, global uint32_t *c_prims,
                    global uint32_t *c_invs, constant uint32_t *draw,
                    enum mesa_prim prim, unsigned verts_per_patch)
{
   poly_increment_ia(ia_vertices, ia_primitives, vs_invocations, c_prims,
                     c_invs, draw, prim, verts_per_patch);
}

static inline void
increment_ia_restart(global uint32_t *ia_vertices,
                     global uint32_t *ia_primitives,
                     global uint32_t *vs_invocations,
                     global uint32_t *c_prims, global uint32_t *c_invs,
                     constant uint32_t *draw, uint64_t index_buffer,
                     uint32_t index_buffer_range_el, uint32_t restart_index,
                     uint32_t index_size_B, enum mesa_prim prim,
                     unsigned verts_per_patch, bool pointers_nonnull,
                     local uint *scratch)
{
   uint tid = cl_global_id.x;
   unsigned count = draw[0];

   uint start = draw[2];
   uint partial = 0;

   /* Count non-restart indices */
   for (uint i = tid; i < count; i += 1024) {
      uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                   start + i, index_size_B);

      if (index != restart_index)
         partial++;
   }

   /* Reduce within each subgroup first, then accumulate across subgroups
    * with a single atomic per subgroup instead of one per thread. */
   uint sg_partial = sub_group_scan_exclusive_add(partial) + partial;
   sg_partial = sub_group_broadcast(sg_partial, get_sub_group_size() - 1u);
   *scratch = 0;
   barrier(CLK_LOCAL_MEM_FENCE);
   if (get_sub_group_local_id() == 0)
      atomic_add(scratch, sg_partial);
   barrier(CLK_LOCAL_MEM_FENCE);

   /* Elect a single thread from the workgroup to increment the counters */
   if (tid == 0) {
      uint count = *scratch * draw[1];
      if (pointers_nonnull) {
         *ia_vertices += count;
         *vs_invocations += count;
      } else {
         poly_increment_counters(ia_vertices, vs_invocations, NULL, count);
      }
   }

   /* TODO: We should vectorize this */
   if ((pointers_nonnull || ia_primitives || c_prims || c_invs) && tid == 0) {
      uint accum = 0;
      int last_restart = -1;
      for (uint i = 0; i < count; ++i) {
         uint index = poly_load_index(index_buffer, index_buffer_range_el,
                                      start + i, index_size_B);

         if (index == restart_index) {
            accum += poly_decomposed_prims_for_vertices_with_tess(
               prim, i - last_restart - 1, verts_per_patch);
            last_restart = i;
         }
      }

      {
         accum += poly_decomposed_prims_for_vertices_with_tess(
            prim, count - last_restart - 1, verts_per_patch);
      }

      uint count = accum * draw[1];
      if (pointers_nonnull) {
         *ia_primitives += count;
         *c_prims += count;
         *c_invs += count;
      } else {
         poly_increment_counters(ia_primitives, c_prims, c_invs, count);
      }
   }
}

KERNEL(1024)
libagx_increment_ia_restart(global uint32_t *ia_vertices,
                            global uint32_t *ia_primitives,
                            global uint32_t *vs_invocations,
                            global uint32_t *c_prims, global uint32_t *c_invs,
                            constant uint32_t *draw, uint64_t index_buffer,
                            uint32_t index_buffer_range_el,
                            uint32_t restart_index, uint32_t index_size_B,
                            enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch;
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        false, &scratch);
}

/* Honeykrisp's native G17P path passes the scratch page for every disabled
 * counter and does not expose geometry or tessellation.  All five addresses
 * are therefore valid and non-null, allowing this specialization to avoid
 * pointer-presence reductions while preserving the exact restart accounting. */
KERNEL(1024)
libagx_increment_ia_restart_nonnull(
   global uint32_t *ia_vertices, global uint32_t *ia_primitives,
   global uint32_t *vs_invocations, global uint32_t *c_prims,
   global uint32_t *c_invs, constant uint32_t *draw, uint64_t index_buffer,
   uint32_t index_buffer_range_el, uint32_t restart_index,
   uint32_t index_size_B, enum mesa_prim prim, unsigned verts_per_patch)
{
   local uint scratch;
   increment_ia_restart(ia_vertices, ia_primitives, vs_invocations, c_prims,
                        c_invs, draw, index_buffer, index_buffer_range_el,
                        restart_index, index_size_B, prim, verts_per_patch,
                        true, &scratch);
}

KERNEL(1024)
libagx_unroll_restart(global struct poly_heap *heap, uint64_t index_buffer,
                      constant uint *in_draw, global uint32_t *out_draw,
                      uint32_t max_draws, uint32_t restart_index,
                      uint32_t index_buffer_size_el, uint32_t index_size_log2,
                      uint32_t flatshade_first, uint mode__11)
{
   uint32_t index_size_B = 1 << index_size_log2;
   enum mesa_prim mode = poly_uncompact_prim(mode__11);

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);
   poly_unroll_restart(out_draw, heap, in_draw, index_buffer,
                       index_buffer_size_el, index_size_B, restart_index,
                       flatshade_first, mode, scratch);
}

/* Unroll primitive restart for MESA_PRIM_PATCHES: each contiguous non-restart
 * run emits floor(subcount / verts_per_patch) complete patches and discards
 * any trailing incomplete control points before a restart or end of draw. */
KERNEL(1024)
libagx_unroll_restart_patches(global struct poly_heap *heap,
                              uint64_t index_buffer, constant uint *in_draw,
                              global uint32_t *out_draw, uint32_t restart_index,
                              uint32_t index_buffer_size_el,
                              uint32_t index_size_log2,
                              uint32_t verts_per_patch)
{
   uint tid = cl_local_id.x;
   uint count = in_draw[0];
   uint index_size_B = 1u << index_size_log2;

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, 1024);

   uintptr_t out_ptr = 0;
   if (tid == 0) {
      uint max_patches = verts_per_patch ? (count / verts_per_patch) : 0;
      uint64_t max_verts = (uint64_t)max_patches * verts_per_patch;
      uint old_heap_bottom_B = 0;
      if (poly_heap_try_alloc_offs(heap, max_verts * index_size_B,
                                   &old_heap_bottom_B)) {
         out_draw[1] = in_draw[1];                       /* instance count */
         out_draw[2] = old_heap_bottom_B / index_size_B; /* index offset */
         out_draw[3] = in_draw[3];                       /* index bias */
         out_draw[4] = in_draw[4];                       /* base instance */
         out_ptr = (uintptr_t)((global uchar *)heap->base + old_heap_bottom_B);
      } else {
         out_draw[0] = 0;
         out_draw[1] = 0;
         out_draw[2] = 0;
         out_draw[3] = 0;
         out_draw[4] = 0;
      }
      if (get_num_sub_groups() > 1)
         *(uintptr_t *)scratch = out_ptr;
   }

   if (get_num_sub_groups() > 1) {
      barrier(CLK_LOCAL_MEM_FENCE);
      out_ptr = *(uintptr_t *)scratch;
   } else {
      out_ptr = sub_group_broadcast(out_ptr, 0);
   }

   if (out_ptr == 0)
      return;

   uintptr_t in_ptr = (uintptr_t)(poly_index_buffer(
      index_buffer, index_buffer_size_el, in_draw[2], index_size_B,
      nir_load_ro_sink_address_poly()));
   uint in_range_el =
      poly_index_buffer_range_el(index_buffer_size_el, in_draw[2]);

   uint out_verts = 0;
   uint needle = 0;
   while (needle < count) {
      uint next_restart = needle;
      for (;;) {
         uint idx = next_restart + tid;
         bool restart =
            idx >= count || poly_load_index(in_ptr, in_range_el, idx,
                                            index_size_B) == restart_index;

         uint next_offs = poly_work_group_first_true(restart, scratch);

         next_restart += next_offs;
         if (next_offs < cl_local_size.x)
            break;
      }

      uint subcount = next_restart - needle;
      uint subverts =
         verts_per_patch ? ((subcount / verts_per_patch) * verts_per_patch) : 0;
      for (uint i = tid; i < subverts; i += cl_local_size.x) {
         uint idx = poly_load_index(in_ptr, in_range_el, needle + i,
                                    index_size_B);
         poly_store_index(out_ptr, index_size_B, out_verts + i, idx);
      }

      out_verts += subverts;
      if (next_restart >= count)
         break;
      needle = next_restart + 1;
   }

   if (tid == 0)
      out_draw[0] = out_verts;
}

KERNEL(1)
libagx_gs_setup_indirect(
   uint64_t index_buffer, constant uint *draw,
   global struct poly_vertex_params *vp /* output */,
   global struct poly_geometry_params *p /* output */,
   global struct poly_heap *heap,
   uint64_t vs_outputs /* Vertex (TES) output mask */,
   uint32_t index_size_B /* 0 if no index bffer */,
   uint32_t index_buffer_range_el,
   uint32_t prim /* Input primitive type, enum mesa_prim */,
   int is_prefix_summing, uint max_indices, enum poly_gs_shape shape)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, p, heap,
                          vs_outputs, index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices, shape);
}

KERNEL(1024)
libagx_prefix_sum_geom(constant struct poly_geometry_params *p)
{
   local uint scratch[32];
   poly_prefix_sum(scratch, p->count_buffer, p->input_primitives,
                   p->count_buffer_stride / 4, cl_group_id.x, 1024);
}

KERNEL(1024)
libagx_prefix_sum_tess(global struct poly_tess_params *p, global uint *c_prims,
                       global uint *c_invs, global uint *prims_generated,
                       uint increment_stats__2)
{
   local uint scratch[32];
   /* Each workgroup sums at most 1024 patches of bounded tessellation
    * output. Across groups the index count can exceed 32 bits. */
   uint64_t total = poly_prefix_sum(scratch, p->counts, p->nr_patches,
                                    1 /* words */, 0 /* word */, 1024);

   /* After prefix summing, we know the total # of indices, so allocate the
    * index buffer now. Elect a thread for the allocation.
    */
   if (cl_local_id.x != 0)
      return;

   /* Allocate 4-byte indices */
   uint32_t elsize_B = sizeof(uint32_t);
   uint64_t size_B = total * elsize_B;
   uint alloc_B = 0;
   bool allocated = poly_heap_try_alloc_offs(p->heap, size_B, &alloc_B);
   if (!allocated) {
      total = 0;
      p->nr_patches = 0;
   }
   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + alloc_B);

   /* ...and now we can generate the API indexed draw */
   global uint32_t *desc = p->out_draws;

   desc[0] = (uint)total;        /* count fits the allocated index buffer */
   desc[1] = 1;                  /* instance_count */
   desc[2] = alloc_B / elsize_B; /* start */
   desc[3] = 0;                  /* index_bias */
   desc[4] = 0;                  /* start_instance */

   if (!allocated)
      abort();

   /* If necessary, increment clipper statistics too. This is only used when
    * there's no geometry shader following us. See poly_nir_lower_gs.c for more
    * info on the emulation. We just need to calculate the # of primitives
    * tessellated.
    */
   if (increment_stats__2) {
      uint prims = p->points_mode ? total
                   : p->isolines  ? (total / 2)
                                  : (total / 3);

      poly_increment_counters(c_prims, c_invs, prims_generated, prims);
   }
}

static inline bool
line_stipple_clip_plane(float a, float b, float *t0, float *t1)
{
   if (b == 0.0f)
      return a >= 0.0f;
   float t = -a / b;
   if (b > 0.0f) {
      if (t > *t0)
         *t0 = t;
   } else {
      if (t < *t1)
         *t1 = t;
   }
   return *t0 <= *t1;
}

static inline bool
line_stipple_diamond_inside(float x, float y, float cx, float cy)
{
   return (fabs(x - cx) + fabs(y - cy)) < 0.5f;
}

static inline bool
line_stipple_exits_diamond(float x0, float y0, float x1, float y1,
                           float cx, float cy)
{
   if (line_stipple_diamond_inside(x1, y1, cx, cy))
      return false;
   if (line_stipple_diamond_inside(x0, y0, cx, cy))
      return true;

   float dx = x1 - x0;
   float dy = y1 - y0;
   float rx = x0 - cx;
   float ry = y0 - cy;

   float t0 = 0.0f, t1 = 1.0f;
   if (!line_stipple_clip_plane(0.5f - (rx + ry), -(dx + dy), &t0, &t1))
      return false;
   if (!line_stipple_clip_plane(0.5f - (rx - ry), -(dx - dy), &t0, &t1))
      return false;
   if (!line_stipple_clip_plane(0.5f - (-rx + ry), -(-dx + dy), &t0, &t1))
      return false;
   if (!line_stipple_clip_plane(0.5f - (-rx - ry), -(-dx - dy), &t0, &t1))
      return false;

   return t0 < t1;
}

static inline bool
line_stipple_col_exits(float u0, float v0, float u1, float v1, int col)
{
   float du = u1 - u0;
   float v_mid = v0 + (v1 - v0) * (((float)col + 0.5f - u0) / du);
   int j_mid = (int)floor(v_mid);
   float cu = (float)col + 0.5f;
   for (int dj = -1; dj <= 1; ++dj) {
      if (line_stipple_exits_diamond(u0, v0, u1, v1, cu,
                                     (float)(j_mid + dj) + 0.5f))
         return true;
   }
   return false;
}

/* Compute {start_coord, (step_count << 1) | is_y_major} for a single clip-space
 * line segment (p0 -> p1). Returns step_count == 0 when clipped or empty. */
static inline uint2
line_stipple_segment_record(float4 p0, float4 p1, uint32_t depth_clip_flags,
                            bool even_line_width,
                            float vp_scale_x, float vp_scale_y,
                            float vp_trans_x, float vp_trans_y)
{
   float4 d = p1 - p0;
   float t0 = 0.0f, t1 = 1.0f;

   /* Clip against frustum planes in homogeneous clip space. */
   if (!line_stipple_clip_plane(p0.x + p0.w, d.x + d.w, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.w - p0.x, d.w - d.x, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.y + p0.w, d.y + d.w, &t0, &t1))
      return (uint2)(0u, 0u);
   if (!line_stipple_clip_plane(p0.w - p0.y, d.w - d.y, &t0, &t1))
      return (uint2)(0u, 0u);

   if (depth_clip_flags & 1u) {
      if (depth_clip_flags & 2u) {
         if (!line_stipple_clip_plane(p0.z + p0.w, d.z + d.w, &t0, &t1))
            return (uint2)(0u, 0u);
      } else {
         if (!line_stipple_clip_plane(p0.z, d.z, &t0, &t1))
            return (uint2)(0u, 0u);
      }
      if (!line_stipple_clip_plane(p0.w - p0.z, d.w - d.z, &t0, &t1))
         return (uint2)(0u, 0u);
   }

   float4 c0 = p0 + d * t0;
   float4 c1 = p0 + d * t1;
   if (!(c0.w > 0.0f) || !(c1.w > 0.0f))
      return (uint2)(0u, 0u);

   float x0 = (c0.x / c0.w) * vp_scale_x + vp_trans_x;
   float y0 = (c0.y / c0.w) * vp_scale_y + vp_trans_y;
   float x1 = (c1.x / c1.w) * vp_scale_x + vp_trans_x;
   float y1 = (c1.y / c1.w) * vp_scale_y + vp_trans_y;

   float dx = x1 - x0;
   float dy = y1 - y0;
   if (dx == 0.0f && dy == 0.0f)
      return (uint2)(0u, 0u);

   bool is_y_major = fabs(dy) > fabs(dx);
   float u0 = is_y_major ? y0 : x0;
   float v0 = is_y_major ? x0 : y0;
   float u1 = is_y_major ? y1 : x1;
   float v1 = is_y_major ? x1 : y1;

   /* Vulkan §27.6.1.2: even-width Bresenham lines shift the minor coordinate
    * by -0.5 before applying the diamond-exit rule. */
   if (even_line_width) {
      v0 -= 0.5f;
      v1 -= 0.5f;
   }

   int dir = (u1 > u0) ? 1 : -1;
   int i0 = (int)floor(u0);
   int i1 = (int)floor(u1);

   int start_c;
   if (line_stipple_col_exits(u0, v0, u1, v1, i0))
      start_c = i0;
   else if (line_stipple_col_exits(u0, v0, u1, v1, i0 + dir))
      start_c = i0 + dir;
   else
      return (uint2)((uint)i0, is_y_major ? 1u : 0u);

   int end_c;
   if (line_stipple_col_exits(u0, v0, u1, v1, i1))
      end_c = i1;
   else if (line_stipple_col_exits(u0, v0, u1, v1, i1 - dir))
      end_c = i1 - dir;
   else
      return (uint2)((uint)start_c, is_y_major ? 1u : 0u);

   uint steps = 0u;
   if (dir > 0) {
      if (start_c <= end_c)
         steps = (uint)(end_c - start_c + 1);
   } else {
      if (start_c >= end_c)
         steps = (uint)(start_c - end_c + 1);
   }

   return (uint2)((uint)start_c, (steps << 1) | (is_y_major ? 1u : 0u));
}

static inline void
line_stipple_scan_range(global uint2 *records, uint base, uint start, uint len,
                        uint period, uint tid, local uint *s_chunk)
{
   uint chunk = (len + 63u) / 64u;
   uint c_start = min(tid * chunk, len);
   uint c_end = min(c_start + chunk, len);

   uint local_s = 0u;
   for (uint i = c_start; i < c_end; ++i) {
      uint2 r = records[base + start + i];
      uint steps = r.y >> 1;
      records[base + start + i] = (uint2)(r.x, (local_s << 1) | (r.y & 1u));
      local_s = (local_s + steps) % period;
   }
   s_chunk[tid] = local_s;
   barrier(CLK_LOCAL_MEM_FENCE);

   if (tid == 0) {
      uint acc = 0u;
      for (uint lane = 0; lane < 64u; ++lane) {
         uint t = s_chunk[lane];
         s_chunk[lane] = acc;
         acc = (acc + t) % period;
      }
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   uint offset = s_chunk[tid];
   if (offset != 0u) {
      for (uint i = c_start; i < c_end; ++i) {
         uint2 r = records[base + start + i];
         uint s = ((r.y >> 1) + offset) % period;
         records[base + start + i] = (uint2)(r.x, (s << 1) | (r.y & 1u));
      }
   }
}

KERNEL(64)
libagx_line_stipple_setup(
   global uint64_t *out_table_ptr, uint64_t fixed_table,
   global struct poly_heap *heap, constant struct poly_vertex_params *vp,
   constant struct poly_geometry_params *gp, uint64_t orig_index_buffer,
   constant uint *orig_draw, uint32_t orig_index_buffer_range_el,
   uint32_t orig_index_size_B, uint32_t orig_restart_index, uint32_t flags,
   uint32_t orig_mode, uint32_t stipple_period, float vp_scale_x,
   float vp_scale_y, float vp_trans_x, float vp_trans_y)
{
   uint tid = cl_local_id.x;
   uint verts_per_inst = vp->verts_per_instance;
   uint prims_per_inst = gp->grid[0];
   uint inst_count = gp->grid[1];
   uint total_prims = prims_per_inst * inst_count;

   local uint64_t s_table_va;
   local uint s_chunk[64];
   local uint s_sub[2];
   if (tid == 0) {
      uint64_t ptr = fixed_table;
      if (!ptr && total_prims > 0) {
         uint offs = 0;
         if (poly_heap_try_alloc_offs(heap, (uint64_t)total_prims * 8u, &offs))
            ptr = (uint64_t)(uintptr_t)((global uchar *)heap->base + offs);
      }
      if (ptr)
         *out_table_ptr = ptr;
      s_table_va = ptr;
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   uint64_t table_va = s_table_va;
   if (!table_va || total_prims == 0)
      return;

   global uint2 *records = (global uint2 *)(uintptr_t)table_va;
   global float4 *out_buf = (global float4 *)(uintptr_t)vp->output_buffer;
   uint64_t vs_outputs = vp->outputs;

   bool is_strip = (flags & 1u) != 0u;
   bool is_adj = (flags & 2u) != 0u;
   bool orig_restart = (flags & 4u) != 0u;
   uint32_t depth_clip_flags = (flags >> 3) & 3u;
   bool even_line_width = (flags & 32u) != 0u;
   bool unrolled_list = !is_strip || orig_restart;
   uint period = stipple_period ? stipple_period : 16u;

   for (uint p = tid; p < total_prims; p += 64u) {
      uint inst = p / prims_per_inst;
      uint prim_in_inst = p - inst * prims_per_inst;
      uint lv0, lv1;
      if (is_adj) {
         lv0 = (unrolled_list ? (prim_in_inst * 4u) : prim_in_inst) + 1u;
         lv1 = lv0 + 1u;
      } else {
         lv0 = unrolled_list ? (prim_in_inst * 2u) : prim_in_inst;
         lv1 = lv0 + 1u;
      }

      uint gv0 = inst * verts_per_inst + lv0;
      uint gv1 = inst * verts_per_inst + lv1;
      float4 p0 = out_buf[poly_tcs_in_offs_el(gv0, VARYING_SLOT_POS, vs_outputs)];
      float4 p1 = out_buf[poly_tcs_in_offs_el(gv1, VARYING_SLOT_POS, vs_outputs)];

      uint2 rec = line_stipple_segment_record(p0, p1, depth_clip_flags,
                                              even_line_width,
                                              vp_scale_x, vp_scale_y,
                                              vp_trans_x, vp_trans_y);
      if (!is_strip)
         rec.y &= 1u;
      records[p] = rec;
   }

   if (!is_strip)
      return;

   barrier(CLK_GLOBAL_MEM_FENCE);

   if (!orig_restart) {
      if (inst_count >= 64u) {
         for (uint inst = tid; inst < inst_count; inst += 64u) {
            uint base = inst * prims_per_inst;
            uint s0 = 0u;
            for (uint i = 0; i < prims_per_inst; ++i) {
               uint2 r = records[base + i];
               uint steps = r.y >> 1;
               records[base + i] = (uint2)(r.x, (s0 << 1) | (r.y & 1u));
               s0 = (s0 + steps) % period;
            }
         }
      } else {
         for (uint inst = 0; inst < inst_count; ++inst) {
            line_stipple_scan_range(records, inst * prims_per_inst, 0u,
                                    prims_per_inst, period, tid, s_chunk);
         }
      }
   } else {
      uint count = orig_draw[0];
      uint first_idx = orig_draw[2];
      uintptr_t in_ptr = (uintptr_t)poly_index_buffer(
         orig_index_buffer, orig_index_buffer_range_el, first_idx,
         orig_index_size_B, nir_load_ro_sink_address_poly());
      uint in_range =
         poly_index_buffer_range_el(orig_index_buffer_range_el, first_idx);

      /* Scan the index buffer once to find sub-strip runs; every instance
       * shares the same index boundaries and scans its own records in
       * parallel. */
      uint needle = 0u;
      uint out_p = 0u;
      while (true) {
         if (tid == 0) {
            uint sub_start = out_p;
            uint sub_len = 0u;
            while (needle < count && out_p < prims_per_inst && sub_len == 0u) {
               uint next_r = needle;
               while (next_r < count &&
                      poly_load_index(in_ptr, in_range, next_r,
                                      orig_index_size_B) !=
                         orig_restart_index) {
                  next_r++;
               }
               uint subcount = next_r - needle;
               uint subprims =
                  u_decomposed_prims_for_vertices((enum mesa_prim)orig_mode,
                                                  subcount);
               uint avail = prims_per_inst - out_p;
               sub_len = min(subprims, avail);
               sub_start = out_p;
               out_p += sub_len;
               needle = next_r + 1u;
            }
            s_sub[0] = sub_start;
            s_sub[1] = sub_len;
         }
         barrier(CLK_LOCAL_MEM_FENCE);

         uint sub_start = s_sub[0];
         uint sub_len = s_sub[1];
         if (sub_len == 0u)
            break;

         if (inst_count >= 8u || sub_len < 64u) {
            for (uint inst = tid; inst < inst_count; inst += 64u) {
               uint base = inst * prims_per_inst + sub_start;
               uint s0 = 0u;
               for (uint k = 0; k < sub_len; ++k) {
                  uint2 r = records[base + k];
                  uint steps = r.y >> 1;
                  records[base + k] = (uint2)(r.x, (s0 << 1) | (r.y & 1u));
                  s0 = (s0 + steps) % period;
               }
            }
         } else {
            for (uint inst = 0; inst < inst_count; ++inst) {
               line_stipple_scan_range(records, inst * prims_per_inst,
                                       sub_start, sub_len, period, tid,
                                       s_chunk);
            }
         }
         barrier(CLK_LOCAL_MEM_FENCE);
      }
   }
}
