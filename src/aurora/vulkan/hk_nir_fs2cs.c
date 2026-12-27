/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * NIR eligibility analysis and VS+FS -> CS fusion pass for HK_FS2CS.
 */

#include "hk_fs2cs.h"

#include <math.h>
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_shader.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/ralloc.h"

static bool
vs_intrinsic_allowed(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   /* Side effects and unsupported cross-lane / stage operations. */
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_barrier:
   case nir_intrinsic_printf:
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_load:
   case nir_intrinsic_ballot:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_patch_vertices_in:
   case nir_intrinsic_load_invocation_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_vertex_param_buffer_poly:
      return false;

   case nir_intrinsic_load_input: {
      if (!nir_src_is_const(intr->src[0]))
         return false;
      unsigned slot = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
      if (slot >= AGX_MAX_ATTRIBS)
         return false;
      if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
         return false;
      return true;
   }

   case nir_intrinsic_store_output: {
      if (!nir_src_is_const(intr->src[1]))
         return false;
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      if (loc >= VARYING_SLOT_MAX)
         return false;
      unsigned bs = intr->src[0].ssa->bit_size;
      if (bs != 16 && bs != 32)
         return false;
      return true;
   }

   default:
      return true;
   }
}

bool
hk_fs2cs_vs_eligible(const nir_shader *vs)
{
   if (!vs || vs->info.stage != MESA_SHADER_VERTEX)
      return false;

   if (vs->info.has_transform_feedback_varyings || vs->info.writes_memory ||
       vs->info.clip_distance_array_size || vs->info.cull_distance_array_size ||
       vs->info.uses_wide_subgroup_intrinsics ||
       vs->info.ray_queries)
      return false;

   if (!(vs->info.outputs_written & VARYING_BIT_POS))
      return false;

   const uint64_t forbidden_out =
      VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
      VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1 |
      VARYING_BIT_CLIP_VERTEX | VARYING_BIT_LAYER |
      VARYING_BIT_VIEWPORT | VARYING_BIT_VIEWPORT_MASK;
   if (vs->info.outputs_written & forbidden_out)
      return false;

   /* Reject shaders with residual global/shared shader variables. */
   nir_foreach_variable_in_shader(var, vs) {
      if (var->data.mode & (nir_var_mem_shared | nir_var_mem_global))
         return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)vs);
   if (!impl)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;

         if (instr->type == nir_instr_type_intrinsic) {
            if (!vs_intrinsic_allowed(nir_instr_as_intrinsic(instr)))
               return false;
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                tex->op == nir_texop_lod)
               return false;
         }
      }
   }

   return true;
}

static bool
fs_intrinsic_allowed(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_barrier:
   case nir_intrinsic_printf:
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_load:
   case nir_intrinsic_ballot:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_coord_at_offset:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_input_vertex:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_fully_covered:
   case nir_intrinsic_load_frag_coord_z:
   case nir_intrinsic_load_frag_coord_w:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_frag_size:
   case nir_intrinsic_load_frag_invocation_count:
   case nir_intrinsic_load_frag_shading_rate:
   case nir_intrinsic_load_is_first_fan_agx:
   case nir_intrinsic_load_is_point_agx:
      return false;

   case nir_intrinsic_load_interpolated_input: {
      if (!nir_src_is_const(intr->src[1]))
         return false;
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      if (!bary || (bary->intrinsic != nir_intrinsic_load_barycentric_pixel &&
                    bary->intrinsic != nir_intrinsic_load_barycentric_centroid))
         return false;
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      if (loc >= VARYING_SLOT_MAX)
         return false;
      if (loc == VARYING_SLOT_PRIMITIVE_ID || loc == VARYING_SLOT_LAYER ||
          loc == VARYING_SLOT_VIEWPORT)
         return intr->def.num_components == 1 && intr->def.bit_size == 32;
      if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
         return false;
      return true;
   }

   case nir_intrinsic_load_input: {
      if (!nir_src_is_const(intr->src[0]))
         return false;
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[0]);
      if (loc >= VARYING_SLOT_MAX)
         return false;
      if (loc == VARYING_SLOT_PRIMITIVE_ID || loc == VARYING_SLOT_LAYER ||
          loc == VARYING_SLOT_VIEWPORT)
         return intr->def.num_components == 1 && intr->def.bit_size == 32;
      if (intr->def.bit_size != 16 && intr->def.bit_size != 32)
         return false;
      return true;
   }

   case nir_intrinsic_store_output: {
      if (!nir_src_is_const(intr->src[1]))
         return false;
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (sem.dual_source_blend_index != 0)
         return false;
      unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
      if (loc == FRAG_RESULT_DEPTH || loc == FRAG_RESULT_STENCIL ||
          loc == FRAG_RESULT_SAMPLE_MASK)
         return false;
      unsigned bs = intr->src[0].ssa->bit_size;
      if (bs != 16 && bs != 32)
         return false;
      return true;
   }

   default:
      return true;
   }
}

bool
hk_fs2cs_fs_eligible(const nir_shader *fs, const struct hk_shader *shader)
{
   if (!fs || fs->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   if (fs->info.fs.uses_discard || fs->info.fs.uses_sample_shading ||
       fs->info.fs.uses_sample_qualifier || fs->info.fs.uses_fbfetch_output ||
       fs->info.fs.needs_full_quad_helper_invocations ||
       fs->info.writes_memory || fs->info.ray_queries ||
       fs->info.uses_wide_subgroup_intrinsics)
      return false;

   if (shader && (shader->info.fs.has_input_attachments ||
                  shader->info.writes_external_memory ||
                  shader->info.writes_images ||
                  shader->info.agx3_gen1_fragment_rq))
      return false;

   const uint64_t forbidden_out =
      BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
      BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
      BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   if (fs->info.outputs_written & forbidden_out)
      return false;

   uint64_t allowed_out = BITFIELD64_BIT(FRAG_RESULT_COLOR);
   for (unsigned i = 0; i < HK_FS2CS_MAX_RTS; ++i)
      allowed_out |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
   if (!(fs->info.outputs_written & allowed_out))
      return false;

   nir_foreach_variable_in_shader(var, fs) {
      if (var->data.mode & (nir_var_mem_shared | nir_var_mem_global))
         return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)fs);
   if (!impl)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;

         if (instr->type == nir_instr_type_intrinsic) {
            if (!fs_intrinsic_allowed(nir_instr_as_intrinsic(instr)))
               return false;
         } else if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_lod)
               return false;
            if (tex->op == nir_texop_tex || tex->op == nir_texop_txb) {
               if (tex->is_sparse ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_BUF ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
                  return false;
               int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
               if (coord_idx < 0)
                  coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
               if (coord_idx < 0)
                  return false;
               unsigned grad_comps =
                  glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
               if ((grad_comps != 2 && grad_comps != 3) ||
                   tex->src[coord_idx].src.ssa->num_components < grad_comps ||
                   tex->src[coord_idx].src.ssa->bit_size != 32)
                  return false;
            }
         }
      }
   }

   return true;
}

static nir_def *
load_root_field(nir_builder *b, unsigned num_components, unsigned bit_size,
                unsigned offset_B, unsigned align_B)
{
   nir_def *addr = nir_iadd_imm(b, nir_load_root_agx(b), offset_B);
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align_B,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_params_field(nir_builder *b, nir_def *params_addr, unsigned num_components,
                  unsigned bit_size, unsigned offset_B, unsigned align_B)
{
   nir_def *addr = nir_iadd_imm(b, params_addr, offset_B);
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align_B,
                                   .access = ACCESS_CAN_SPECULATE);
}

/* Lower AGX VBO intrinsics in VS to direct loads from root.draw.attrib_*. */
static bool
lower_vs_vbo_intrinsics(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vbo_base_agx: {
      unsigned slot = nir_src_as_uint(intr->src[0]);
      nir_def *val = load_root_field(
         b, 1, 64,
         hk_root_descriptor_offset(draw.attrib_base) + slot * sizeof(uint64_t),
         8);
      nir_def_replace(&intr->def, val);
      return true;
   }
   case nir_intrinsic_load_attrib_clamp_agx: {
      unsigned slot = nir_src_as_uint(intr->src[0]);
      nir_def *val = load_root_field(
         b, 1, 32,
         hk_root_descriptor_offset(draw.attrib_clamps) + slot * sizeof(uint32_t),
         4);
      nir_def_replace(&intr->def, val);
      return true;
   }
   case nir_intrinsic_load_vbo_stride_agx: {
      unsigned slot = nir_src_as_uint(intr->src[0]);
      nir_def *val = load_root_field(
         b, 1, 32,
         hk_root_descriptor_offset(draw.attrib_strides) + slot * sizeof(uint32_t),
         4);
      nir_def_replace(&intr->def, val);
      return true;
   }
   default:
      return false;
   }
}

struct vs_lower_ctx {
   nir_variable *out_vars[VARYING_SLOT_MAX];
   uint64_t needed_outputs;
   nir_variable *sys_vid;
   nir_variable *sys_vid_zb;
   nir_variable *sys_base_v;
   nir_variable *sys_base_i;
};

static bool
lower_vs_io_and_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct vs_lower_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      nir_def_replace(&intr->def, nir_load_var(b, ctx->sys_vid));
      return true;
   case nir_intrinsic_load_vertex_id_zero_base:
      nir_def_replace(&intr->def, nir_load_var(b, ctx->sys_vid_zb));
      return true;
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      nir_def_replace(&intr->def, nir_load_var(b, ctx->sys_base_v));
      return true;
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_view_index:
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, nir_load_var(b, ctx->sys_base_i));
      return true;

   case nir_intrinsic_store_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      if (loc >= VARYING_SLOT_MAX ||
          !(ctx->needed_outputs & BITFIELD64_BIT(loc))) {
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *val = intr->src[0].ssa;
      nir_alu_type src_type = nir_intrinsic_src_type(intr);
      if (val->bit_size == 16) {
         if (nir_alu_type_get_base_type(src_type) == nir_type_float)
            val = nir_f2f32(b, val);
         else if (nir_alu_type_get_base_type(src_type) == nir_type_int)
            val = nir_i2i32(b, val);
         else
            val = nir_u2u32(b, val);
      }

      unsigned comp = nir_intrinsic_component(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      nir_def *cur = nir_load_var(b, ctx->out_vars[loc]);
      nir_def *chans[4];
      for (unsigned c = 0; c < 4; ++c) {
         if (c >= comp && c < comp + val->num_components &&
             (wmask & BITFIELD_BIT(c - comp)))
            chans[c] = nir_channel(b, val, c - comp);
         else
            chans[c] = nir_channel(b, cur, c);
      }
      nir_store_var(b, ctx->out_vars[loc], nir_vec(b, chans, 4), 0xf);
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

/* Compute exact 2x2 quad horizontal/vertical finite difference using 1-cycle
 * shuffle_xor on our quad-swizzled 1D (64,1,1) workgroup layout:
 *   lid & 1 -> x within 2x2 quad (xor 1 swaps horizontal partner)
 *   lid & 2 -> y within 2x2 quad (xor 2 swaps vertical partner)
 */
static nir_def *
emit_quad_deriv(nir_builder *b, nir_def *val, bool is_y)
{
   const unsigned orig_bs = val->bit_size;
   if (orig_bs == 16)
      val = nir_f2f32(b, val);

   nir_def *lid = nir_load_local_invocation_index(b);
   const unsigned mask = is_y ? 2u : 1u;
   nir_def *is_hi = nir_ine_imm(b, nir_iand_imm(b, lid, mask), 0);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < val->num_components; ++c) {
      nir_def *v = nir_channel(b, val, c);
      nir_def *other = nir_shuffle_xor(b, v, nir_imm_int(b, mask));
      comps[c] = nir_bcsel(b, is_hi, nir_fsub(b, v, other),
                           nir_fsub(b, other, v));
   }

   nir_def *res = nir_vec(b, comps, val->num_components);
   if (orig_bs == 16)
      res = nir_f2f16(b, res);
   return res;
}

static bool
lower_fs_derivs_and_tex(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   b->cursor = nir_before_instr(instr);

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
         nir_def_replace(&intr->def,
                         emit_quad_deriv(b, intr->src[0].ssa, false));
         return true;
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
         nir_def_replace(&intr->def,
                         emit_quad_deriv(b, intr->src[0].ssa, true));
         return true;
      default:
         return false;
      }
   }

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
         return false;

      int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
      if (coord_idx < 0)
         coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      assert(coord_idx >= 0);
      nir_def *coord = tex->src[coord_idx].src.ssa;
      unsigned grad_comps =
         glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
      assert((grad_comps == 2 || grad_comps == 3) &&
             coord->num_components >= grad_comps);
      nir_def *grad_coord = nir_trim_vector(b, coord, grad_comps);

      nir_def *ddx = emit_quad_deriv(b, grad_coord, false);
      nir_def *ddy = emit_quad_deriv(b, grad_coord, true);

      int lbm_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx);
      if (lbm_idx >= 0) {
         nir_def *packed = tex->src[lbm_idx].src.ssa;
         nir_def *bias = nir_unpack_32_2x16_split_x(b, packed);
         nir_def *min_lod = nir_unpack_32_2x16_split_y(b, packed);
         if (bias->bit_size != ddx->bit_size)
            bias = ddx->bit_size == 32 ? nir_f2f32(b, bias)
                                       : nir_f2f16(b, bias);
         nir_def *scale = nir_fexp2(b, bias);
         ddx = nir_fmul(b, ddx, scale);
         ddy = nir_fmul(b, ddy, scale);
         nir_tex_instr_remove_src(tex, lbm_idx);
         nir_tex_instr_add_src(tex, nir_tex_src_min_lod, min_lod);
      } else if (tex->op == nir_texop_txb) {
         int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
         if (bias_idx >= 0) {
            nir_def *bias = tex->src[bias_idx].src.ssa;
            if (bias->bit_size != ddx->bit_size)
               bias = ddx->bit_size == 32 ? nir_f2f32(b, bias)
                                          : nir_f2f16(b, bias);
            nir_def *scale = nir_fexp2(b, bias);
            ddx = nir_fmul(b, ddx, scale);
            ddy = nir_fmul(b, ddy, scale);
            nir_tex_instr_remove_src(tex, bias_idx);
         }
      }

      nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
      tex->op = nir_texop_txd;
      return true;
   }

   return false;
}


/* Collect all SSA defs that depend on per-thread/per-workgroup state or
 * non-uniform memory/texture reads. Everything NOT in @non_uniform is
 * guaranteed dispatch-uniform (including backend root/descriptor/constant loads). */
static void
fs2cs_collect_non_uniform_defs(nir_shader *cs, struct set *non_uniform)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(cs);
   bool progress = true;
   while (progress) {
      progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || _mesa_set_search(non_uniform, def))
               continue;

            bool nu = false;
            switch (instr->type) {
            case nir_instr_type_load_const:
            case nir_instr_type_undef:
               nu = false;
               break;
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               unsigned n = nir_op_infos[alu->op].num_inputs;
               for (unsigned i = 0; i < n; ++i) {
                  if (_mesa_set_search(non_uniform, alu->src[i].src.ssa)) {
                     nu = true;
                     break;
                  }
               }
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_load_local_invocation_id:
               case nir_intrinsic_load_local_invocation_index:
               case nir_intrinsic_load_global_invocation_id:
               case nir_intrinsic_load_workgroup_id:
               case nir_intrinsic_load_subgroup_invocation:
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddy_fine:
               case nir_intrinsic_ddy_coarse:
               case nir_intrinsic_shuffle:
               case nir_intrinsic_shuffle_xor:
               case nir_intrinsic_quad_broadcast:
               case nir_intrinsic_vote_any:
               case nir_intrinsic_load_shared:
               case nir_intrinsic_load_scratch:
               case nir_intrinsic_load_ssbo:
               case nir_intrinsic_image_load:
               case nir_intrinsic_bindless_image_load:
                  nu = true;
                  break;
               default: {
                  unsigned n = nir_intrinsic_infos[intr->intrinsic].num_srcs;
                  for (unsigned i = 0; i < n; ++i) {
                     if (_mesa_set_search(non_uniform, intr->src[i].ssa)) {
                        nu = true;
                        break;
                     }
                  }
                  break;
               }
               }
               break;
            }
            case nir_instr_type_tex: {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op != nir_texop_txs &&
                   tex->op != nir_texop_query_levels &&
                   tex->op != nir_texop_texture_samples) {
                  nu = true;
               } else {
                  for (unsigned i = 0; i < tex->num_srcs; ++i) {
                     if (_mesa_set_search(non_uniform, tex->src[i].src.ssa)) {
                        nu = true;
                        break;
                     }
                  }
               }
               break;
            }
            case nir_instr_type_phi: {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               nir_foreach_phi_src(psrc, phi) {
                  if (_mesa_set_search(non_uniform, psrc->src.ssa)) {
                     nu = true;
                     break;
                  }
               }
               /* Conservatively mark phis inside non-uniform control flow. */
               nu = true;
               break;
            }
            default:
               nu = true;
               break;
            }

            if (nu) {
               _mesa_set_add(non_uniform, def);
               progress = true;
            }
         }
      }
   }
}

static inline bool
fs2cs_is_uniform(const struct set *non_uniform, const nir_def *def)
{
   return def && !_mesa_set_search(non_uniform, def);
}

struct fs2cs_grad_ctx {
   nir_def *px_f;
   nir_def *py_f;
   nir_def *px_f_alt;
   nir_def *py_f_alt;
   nir_def *raw_x, *raw_y;
   nir_def *raw_x_alt, *raw_y_alt;
   struct set *uniforms;
   bool has_tex_extent_spare;
};

static bool
fs2cs_scalar_affine_grad(nir_builder *b, nir_def *def, unsigned comp,
                         const struct fs2cs_grad_ctx *ctx, unsigned depth,
                         nir_def **out_dx, nir_def **out_dy)
{
   if (depth > 24 || !def)
      return false;

   if (comp == 0 && (def == ctx->px_f || def == ctx->px_f_alt ||
                     def == ctx->raw_x || def == ctx->raw_x_alt)) {
      *out_dx = nir_imm_float(b, 1.0f);
      *out_dy = nir_imm_float(b, 0.0f);
      return true;
   }
   if (comp == 0 && (def == ctx->py_f || def == ctx->py_f_alt ||
                     def == ctx->raw_y || def == ctx->raw_y_alt)) {
      *out_dx = nir_imm_float(b, 0.0f);
      *out_dy = nir_imm_float(b, 1.0f);
      return true;
   }
   if (fs2cs_is_uniform(ctx->uniforms, def)) {
      *out_dx = nir_imm_float(b, 0.0f);
      *out_dy = nir_imm_float(b, 0.0f);
      return true;
   }

   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_f2f32:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_def *s = alu->src[0].src.ssa;
      unsigned sc = alu->src[0].swizzle[comp];
      return fs2cs_scalar_affine_grad(b, s, sc, ctx, depth + 1, out_dx, out_dy);
   }
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      if (comp >= nir_op_infos[alu->op].num_inputs)
         return false;
      nir_def *s = alu->src[comp].src.ssa;
      unsigned sc = alu->src[comp].swizzle[0];
      return fs2cs_scalar_affine_grad(b, s, sc, ctx, depth + 1, out_dx, out_dy);
   }
   case nir_op_fneg: {
      nir_def *dx, *dy;
      if (!fs2cs_scalar_affine_grad(b, alu->src[0].src.ssa,
                                    alu->src[0].swizzle[comp], ctx, depth + 1,
                                    &dx, &dy))
         return false;
      *out_dx = nir_fneg(b, dx);
      *out_dy = nir_fneg(b, dy);
      return true;
   }
   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *ax, *ay, *bx, *by;
      if (!fs2cs_scalar_affine_grad(b, alu->src[0].src.ssa,
                                    alu->src[0].swizzle[comp], ctx, depth + 1,
                                    &ax, &ay) ||
          !fs2cs_scalar_affine_grad(b, alu->src[1].src.ssa,
                                    alu->src[1].swizzle[comp], ctx, depth + 1,
                                    &bx, &by))
         return false;
      if (alu->op == nir_op_fadd) {
         *out_dx = nir_fadd(b, ax, bx);
         *out_dy = nir_fadd(b, ay, by);
      } else {
         *out_dx = nir_fsub(b, ax, bx);
         *out_dy = nir_fsub(b, ay, by);
      }
      return true;
   }
   case nir_op_fmul: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      unsigned c0 = alu->src[0].swizzle[comp];
      unsigned c1 = alu->src[1].swizzle[comp];
      bool u0 = fs2cs_is_uniform(ctx->uniforms, s0);
      bool u1 = fs2cs_is_uniform(ctx->uniforms, s1);
      if (u0 && u1) {
         *out_dx = nir_imm_float(b, 0.0f);
         *out_dy = nir_imm_float(b, 0.0f);
         return true;
      }
      if (!u0 && !u1)
         return false;
      nir_def *var_s = u0 ? s1 : s0;
      unsigned var_c = u0 ? c1 : c0;
      nir_def *uni_s = u0 ? s0 : s1;
      unsigned uni_c = u0 ? c0 : c1;
      nir_def *dx, *dy;
      if (!fs2cs_scalar_affine_grad(b, var_s, var_c, ctx, depth + 1, &dx, &dy))
         return false;
      nir_def *u = nir_channel(b, uni_s, uni_c);
      if (u->bit_size != 32)
         u = nir_f2f32(b, u);
      *out_dx = nir_fmul(b, dx, u);
      *out_dy = nir_fmul(b, dy, u);
      return true;
   }
   case nir_op_ffma: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      nir_def *s2 = alu->src[2].src.ssa;
      unsigned c0 = alu->src[0].swizzle[comp];
      unsigned c1 = alu->src[1].swizzle[comp];
      unsigned c2 = alu->src[2].swizzle[comp];
      bool u0 = fs2cs_is_uniform(ctx->uniforms, s0);
      bool u1 = fs2cs_is_uniform(ctx->uniforms, s1);
      if (!u0 && !u1)
         return false;
      nir_def *bx, *by;
      if (!fs2cs_scalar_affine_grad(b, s2, c2, ctx, depth + 1, &bx, &by))
         return false;
      if (u0 && u1) {
         *out_dx = bx;
         *out_dy = by;
         return true;
      }
      nir_def *var_s = u0 ? s1 : s0;
      unsigned var_c = u0 ? c1 : c0;
      nir_def *uni_s = u0 ? s0 : s1;
      unsigned uni_c = u0 ? c0 : c1;
      nir_def *ax, *ay;
      if (!fs2cs_scalar_affine_grad(b, var_s, var_c, ctx, depth + 1, &ax, &ay))
         return false;
      nir_def *u = nir_channel(b, uni_s, uni_c);
      if (u->bit_size != 32)
         u = nir_f2f32(b, u);
      *out_dx = nir_ffma(b, ax, u, bx);
      *out_dy = nir_ffma(b, ay, u, by);
      return true;
   }
   case nir_op_fdiv: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      unsigned c0 = alu->src[0].swizzle[comp];
      unsigned c1 = alu->src[1].swizzle[comp];
      if (!fs2cs_is_uniform(ctx->uniforms, s1))
         return false;
      nir_def *dx, *dy;
      if (!fs2cs_scalar_affine_grad(b, s0, c0, ctx, depth + 1, &dx, &dy))
         return false;
      nir_def *u = nir_channel(b, s1, c1);
      if (u->bit_size != 32)
         u = nir_f2f32(b, u);
      *out_dx = nir_fdiv(b, dx, u);
      *out_dy = nir_fdiv(b, dy, u);
      return true;
   }
   case nir_op_bcsel: {
      nir_def *cond = alu->src[0].src.ssa;
      if (!fs2cs_is_uniform(ctx->uniforms, cond))
         return false;
      nir_def *ax, *ay, *bx, *by;
      if (!fs2cs_scalar_affine_grad(b, alu->src[1].src.ssa,
                                    alu->src[1].swizzle[comp], ctx, depth + 1,
                                    &ax, &ay) ||
          !fs2cs_scalar_affine_grad(b, alu->src[2].src.ssa,
                                    alu->src[2].swizzle[comp], ctx, depth + 1,
                                    &bx, &by))
         return false;
      nir_def *cc = nir_channel(b, cond, alu->src[0].swizzle[comp]);
      *out_dx = nir_bcsel(b, cc, ax, bx);
      *out_dy = nir_bcsel(b, cc, ay, by);
      return true;
   }
   default:
      return false;
   }
}

static bool
fs2cs_try_lower_tex_to_uniform_txl(nir_builder *b, nir_tex_instr *tex,
                                   const struct fs2cs_grad_ctx *ctx)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
      return false;

   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   if (coord_idx < 0)
      coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return false;

   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (coord->num_components < 2)
      return false;

   int tex_h_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (tex_h_idx >= 0 && !fs2cs_is_uniform(ctx->uniforms, tex->src[tex_h_idx].src.ssa))
      return false;
   int tex_off_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   if (tex_off_idx >= 0 && !fs2cs_is_uniform(ctx->uniforms, tex->src[tex_off_idx].src.ssa))
      return false;

   nir_def *du_dx, *du_dy, *dv_dx, *dv_dy;
   if (!fs2cs_scalar_affine_grad(b, coord, 0, ctx, 0, &du_dx, &du_dy) ||
       !fs2cs_scalar_affine_grad(b, coord, 1, ctx, 0, &dv_dx, &dv_dy))
      return false;

   nir_def *desc_ptr = NULL;
   if (tex_h_idx >= 0) {
      desc_ptr =
         nir_load_from_texture_handle_agx(b, tex->src[tex_h_idx].src.ssa);
   } else if (tex_off_idx >= 0 &&
              tex->src[tex_off_idx].src.ssa->bit_size == 64) {
      desc_ptr = tex->src[tex_off_idx].src.ssa;
   } else {
      return false;
   }

   nir_def *tx_w = NULL;
   nir_def *tx_h = NULL;
   if (ctx->has_tex_extent_spare) {
      /* Read Gen9/Gen10 packed level-0 extent (w | (h << 16)) at
       * AGX_GEN10_IMAGE_EXTENT_OFFSET of the 32-byte texture descriptor
       * (hoists cleanly to CProg preamble and CSEs across taps). */
      nir_def *extent = nir_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, desc_ptr, AGX_GEN10_IMAGE_EXTENT_OFFSET),
         .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
      tx_w = nir_i2f32(b, nir_iand_imm(b, extent, 0xffff));
      tx_h = nir_i2f32(b, nir_ushr_imm(b, extent, 16));
   } else {
      /* AGX2 24-byte texture descriptors have no spare word at offset 28.
       * Unpack Width (bits 28..41, minus 1), Height (bits 42..55, minus 1),
       * and First level (bits 56..59) from words 0..1 of struct Texture and
       * minify by First level to recover the view's level-0 extent. */
      nir_def *w01 = nir_load_global_constant(
         b, 2, 32, desc_ptr, .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
      nir_def *u0 = nir_channel(b, w01, 0);
      nir_def *u1 = nir_channel(b, w01, 1);
      nir_def *w_m1 =
         nir_ior(b, nir_ushr_imm(b, u0, 28),
                 nir_ishl_imm(b, nir_iand_imm(b, u1, 0x3ff), 4));
      nir_def *h_m1 = nir_ubfe_imm(b, u1, 10, 14);
      nir_def *first_lvl = nir_ubfe_imm(b, u1, 24, 4);
      nir_def *w0 = nir_iadd_imm(b, w_m1, 1);
      nir_def *h0 = nir_iadd_imm(b, h_m1, 1);
      nir_def *one = nir_imm_int(b, 1);
      tx_w = nir_u2f32(b, nir_umax(b, nir_ushr(b, w0, first_lvl), one));
      tx_h = nir_u2f32(b, nir_umax(b, nir_ushr(b, h0, first_lvl), one));
   }

   nir_def *sx = nir_fmul(b, du_dx, tx_w);
   nir_def *sy = nir_fmul(b, dv_dx, tx_h);
   nir_def *tx = nir_fmul(b, du_dy, tx_w);
   nir_def *ty = nir_fmul(b, dv_dy, tx_h);

   nir_def *rho2_x = nir_ffma(b, sx, sx, nir_fmul(b, sy, sy));
   nir_def *rho2_y = nir_ffma(b, tx, tx, nir_fmul(b, ty, ty));
   nir_def *rho2 = nir_fmax(b, rho2_x, rho2_y);
   nir_def *lod =
      nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, rho2, nir_imm_float(b, 1e-30f))),
                   0.5f);

   int lbm_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod_bias_min_agx);
   if (lbm_idx >= 0) {
      nir_def *packed = tex->src[lbm_idx].src.ssa;
      nir_def *bias = nir_f2f32(b, nir_unpack_32_2x16_split_x(b, packed));
      nir_def *min_lod = nir_f2f32(b, nir_unpack_32_2x16_split_y(b, packed));
      lod = nir_fmax(b, nir_fadd(b, lod, bias), min_lod);
      nir_tex_instr_remove_src(tex, lbm_idx);
   } else if (tex->op == nir_texop_txb) {
      int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bias_idx >= 0) {
         nir_def *bias = tex->src[bias_idx].src.ssa;
         if (bias->bit_size != 32)
            bias = nir_f2f32(b, bias);
         lod = nir_fadd(b, lod, bias);
         nir_tex_instr_remove_src(tex, bias_idx);
      }
   }
   int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (min_idx >= 0) {
      nir_def *min_lod = tex->src[min_idx].src.ssa;
      if (min_lod->bit_size != 32)
         min_lod = nir_f2f32(b, min_lod);
      lod = nir_fmax(b, lod, min_lod);
      nir_tex_instr_remove_src(tex, min_idx);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_f2f16(b, lod));
   tex->op = nir_texop_txl;
   return true;
}

static bool
lower_cs_derivs_and_tex(nir_builder *b, nir_instr *instr, void *data)
{
   const struct fs2cs_grad_ctx *ctx = data;
   b->cursor = nir_before_instr(instr);

   if (instr->type == nir_instr_type_intrinsic && ctx) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse: {
         bool is_y = (intr->intrinsic == nir_intrinsic_ddy ||
                      intr->intrinsic == nir_intrinsic_ddy_fine ||
                      intr->intrinsic == nir_intrinsic_ddy_coarse);
         nir_def *s0 = intr->src[0].ssa;
         unsigned n = intr->def.num_components;
         nir_def *chans[4];
         bool ok = true;
         for (unsigned c = 0; c < n; ++c) {
            nir_def *dx, *dy;
            if (!fs2cs_scalar_affine_grad(b, s0, c, ctx, 0, &dx, &dy)) {
               ok = false;
               break;
            }
            nir_def *d = is_y ? dy : dx;
            if (intr->def.bit_size == 16)
               d = nir_f2f16(b, d);
            chans[c] = d;
         }
         if (ok) {
            nir_def_replace(&intr->def, nir_vec(b, chans, n));
            return true;
         }
         break;
      }
      default:
         break;
      }
   }

   if (instr->type == nir_instr_type_tex && ctx) {
      if (fs2cs_try_lower_tex_to_uniform_txl(b, nir_instr_as_tex(instr), ctx))
         return true;
   }

   return lower_fs_derivs_and_tex(b, instr, NULL);
}

#define HK_FS2CS_MAX_FS_INPUTS 64

enum hk_fs2cs_interp {
   HK_FS2CS_INTERP_SMOOTH = 0,
   HK_FS2CS_INTERP_LINEAR = 1,
   HK_FS2CS_INTERP_FLAT = 2,
};

struct fs_input_req {
   unsigned location;
   enum hk_fs2cs_interp interp;
   nir_variable *fs_var;
   nir_variable *cs_var;
};

struct fs_lower_ctx {
   struct fs_input_req inputs[HK_FS2CS_MAX_FS_INPUTS];
   unsigned input_count;
   bool overflow;
   bool uses_prim_id;

   nir_variable *fs_frag_coord;
   nir_variable *fs_front_facing;
   nir_variable *fs_prim_id;
   nir_variable *fs_helper;
   nir_variable *fs_out_color[HK_FS2CS_MAX_RTS];

   uint8_t rt_count;
   uint8_t rt_base_type[HK_FS2CS_MAX_RTS];
   uint8_t rt_fs_loc[HK_FS2CS_MAX_RTS];
};

static nir_variable *
fs_get_input_var(nir_shader *fs, struct fs_lower_ctx *ctx, unsigned loc,
                 enum hk_fs2cs_interp interp)
{
   for (unsigned i = 0; i < ctx->input_count; ++i) {
      if (ctx->inputs[i].location == loc && ctx->inputs[i].interp == interp)
         return ctx->inputs[i].fs_var;
   }
   if (ctx->input_count >= HK_FS2CS_MAX_FS_INPUTS) {
      ctx->overflow = true;
      return NULL;
   }

   nir_variable *v = nir_variable_create(
      fs, nir_var_shader_temp, glsl_uvec4_type(), "fs2cs_in");
   ctx->inputs[ctx->input_count++] = (struct fs_input_req){
      .location = loc,
      .interp = interp,
      .fs_var = v,
   };
   return v;
}

static bool
lower_fs_io_and_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct fs_lower_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input: {
      enum hk_fs2cs_interp interp = HK_FS2CS_INTERP_FLAT;
      unsigned loc;
      if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
         nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
         enum glsl_interp_mode mode = nir_intrinsic_interp_mode(bary);
         if (mode == INTERP_MODE_FLAT)
            interp = HK_FS2CS_INTERP_FLAT;
         else if (mode == INTERP_MODE_NOPERSPECTIVE)
            interp = HK_FS2CS_INTERP_LINEAR;
         else
            interp = HK_FS2CS_INTERP_SMOOTH;
         loc = nir_intrinsic_io_semantics(intr).location +
               nir_src_as_uint(intr->src[1]);
      } else {
         loc = nir_intrinsic_io_semantics(intr).location +
               nir_src_as_uint(intr->src[0]);
      }

      /* Vulkan SPIR-V -> NIR represents fragment gl_PrimitiveID, gl_Layer, and
       * gl_ViewportIndex as load_input(VARYING_SLOT_*) before backend lowering.
       * FS2CS runs only on single-layer, single-viewport VS+FS draws (no GS or
       * Mesh), so PrimitiveID is always the implicit rasterized primitive ID
       * and Layer/ViewportIndex are always 0. */
      if (loc == VARYING_SLOT_PRIMITIVE_ID) {
         ctx->uses_prim_id = true;
         nir_def_replace(&intr->def, nir_load_var(b, ctx->fs_prim_id));
         return true;
      }
      if (loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT) {
         nir_def_replace(&intr->def, nir_imm_int(b, 0));
         return true;
      }

      nir_variable *var = fs_get_input_var(b->shader, ctx, loc, interp);
      if (!var)
         return false;

      nir_def *vec4 = nir_load_var(b, var);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned n = intr->def.num_components;
      nir_def *chans[4];
      for (unsigned c = 0; c < n; ++c)
         chans[c] = nir_channel(b, vec4, comp + c);
      nir_def *res = nir_vec(b, chans, n);
      if (intr->def.bit_size == 16) {
         if (interp == HK_FS2CS_INTERP_FLAT) {
            nir_alu_type dst_type = nir_intrinsic_dest_type(intr);
            if (nir_alu_type_get_base_type(dst_type) == nir_type_float)
               res = nir_f2f16(b, res);
            else
               res = nir_u2u16(b, res);
         } else {
            res = nir_f2f16(b, res);
         }
      }
      nir_def_replace(&intr->def, res);
      return true;
   }

   case nir_intrinsic_load_frag_coord: {
      nir_def *fc = nir_load_var(b, ctx->fs_frag_coord);
      if (intr->def.num_components < 4)
         fc = nir_trim_vector(b, fc, intr->def.num_components);
      nir_def_replace(&intr->def, fc);
      return true;
   }

   case nir_intrinsic_load_front_face:
      nir_def_replace(&intr->def,
                      nir_ine_imm(b, nir_load_var(b, ctx->fs_front_facing), 0));
      return true;

   case nir_intrinsic_load_back_face_agx: {
      nir_def *bf = nir_ieq_imm(b, nir_load_var(b, ctx->fs_front_facing), 0);
      if (intr->def.bit_size != 1)
         bf = nir_b2iN(b, bf, intr->def.bit_size);
      nir_def_replace(&intr->def, bf);
      return true;
   }

   case nir_intrinsic_load_primitive_id:
      ctx->uses_prim_id = true;
      nir_def_replace(&intr->def, nir_load_var(b, ctx->fs_prim_id));
      return true;

   case nir_intrinsic_load_layer_id:
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;

   case nir_intrinsic_load_helper_invocation:
      nir_def_replace(&intr->def,
                      nir_ine_imm(b, nir_load_var(b, ctx->fs_helper), 0));
      return true;

   case nir_intrinsic_store_output: {
      unsigned loc = nir_intrinsic_io_semantics(intr).location +
                     nir_src_as_uint(intr->src[1]);
      unsigned comp = nir_intrinsic_component(intr);
      unsigned wmask = nir_intrinsic_write_mask(intr);
      for (unsigned rt = 0; rt < ctx->rt_count; ++rt) {
         if (loc != FRAG_RESULT_COLOR &&
             loc != FRAG_RESULT_DATA0 + ctx->rt_fs_loc[rt])
            continue;

         nir_def *val = intr->src[0].ssa;
         if (val->bit_size == 16) {
            if (ctx->rt_base_type[rt] == HK_FS2CS_RT_FLOAT)
               val = nir_f2f32(b, val);
            else if (ctx->rt_base_type[rt] == HK_FS2CS_RT_SINT)
               val = nir_i2i32(b, val);
            else
               val = nir_u2u32(b, val);
         }

         nir_def *cur = nir_load_var(b, ctx->fs_out_color[rt]);
         nir_def *chans[4];
         for (unsigned c = 0; c < 4; ++c) {
            if (c >= comp && c < comp + val->num_components &&
                (wmask & BITFIELD_BIT(c - comp)))
               chans[c] = nir_channel(b, val, c - comp);
            else
               chans[c] = nir_channel(b, cur, c);
         }
         nir_store_var(b, ctx->fs_out_color[rt], nir_vec(b, chans, 4), 0xf);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

struct fs2cs_tri_setup {
   nir_def *a[3], *b[3], *c[3];
   nir_def *ea[3], *eb[3], *ec[3];
   nir_def *abs_rcp_det;
   nir_def *tl[3];
   nir_def *w[3], *z[3];
   nir_def *is_front;
   nir_def *culled;
   nir_def *det_gt0;
   nir_def *same_w;
   nir_def *inv_w0;
   nir_def *z_min;
   nir_def *verts_in_z;
   nir_def *za, *zb, *zc;
};

struct fs2cs_tri_result {
   nir_def *covered;
   nir_def *is_front;
   nir_def *z_ndc;
   nir_def *rhw;
   nir_def *lp[3]; /* perspective-correct barycentrics */
   nir_def *ll[3]; /* linear (noperspective) barycentrics */
};

static struct fs2cs_tri_setup
emit_tri_setup(nir_builder *b, nir_def *pos0, nir_def *pos1, nir_def *pos2,
               nir_def *vp_scale_x, nir_def *vp_scale_y, nir_def *vp_trans_x,
               nir_def *vp_trans_y, nir_def *cull_front, nir_def *cull_back,
               nir_def *front_ccw, nir_def *z_neg1_to_1)
{
   nir_def *x0 = nir_channel(b, pos0, 0), *y0 = nir_channel(b, pos0, 1);
   nir_def *z0 = nir_channel(b, pos0, 2), *w0 = nir_channel(b, pos0, 3);
   nir_def *x1 = nir_channel(b, pos1, 0), *y1 = nir_channel(b, pos1, 1);
   nir_def *z1 = nir_channel(b, pos1, 2), *w1 = nir_channel(b, pos1, 3);
   nir_def *x2 = nir_channel(b, pos2, 0), *y2 = nir_channel(b, pos2, 1);
   nir_def *z2 = nir_channel(b, pos2, 2), *w2 = nir_channel(b, pos2, 3);

   /* Map clip-space vertices to homogeneous viewport coordinates (X, Y, W).
    * Uniform across the entire dispatch -> hoisted to CProg preamble. */
   nir_def *X0 = nir_ffma(b, vp_scale_x, x0, nir_fmul(b, vp_trans_x, w0));
   nir_def *Y0 = nir_ffma(b, vp_scale_y, y0, nir_fmul(b, vp_trans_y, w0));
   nir_def *X1 = nir_ffma(b, vp_scale_x, x1, nir_fmul(b, vp_trans_x, w1));
   nir_def *Y1 = nir_ffma(b, vp_scale_y, y1, nir_fmul(b, vp_trans_y, w1));
   nir_def *X2 = nir_ffma(b, vp_scale_x, x2, nir_fmul(b, vp_trans_x, w2));
   nir_def *Y2 = nir_ffma(b, vp_scale_y, y2, nir_fmul(b, vp_trans_y, w2));

   /* 3x3 cofactor matrix of M = [X0 X1 X2; Y0 Y1 Y2; w0 w1 w2].
    * Keep the 2x2 determinants exact (no FMA contraction) so a shared edge
    * evaluated in opposite vertex order (Va, Vb) vs (Vb, Va) produces an exact
    * IEEE-754 bitwise negation: fl(fl(p) - fl(q)) == -fl(fl(q) - fl(p)). */
   uint32_t prev_fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *A0 = nir_fsub(b, nir_fmul(b, Y1, w2), nir_fmul(b, Y2, w1));
   nir_def *B0 = nir_fsub(b, nir_fmul(b, w1, X2), nir_fmul(b, w2, X1));
   nir_def *C0 = nir_fsub(b, nir_fmul(b, X1, Y2), nir_fmul(b, X2, Y1));

   nir_def *A1 = nir_fsub(b, nir_fmul(b, Y2, w0), nir_fmul(b, Y0, w2));
   nir_def *B1 = nir_fsub(b, nir_fmul(b, w2, X0), nir_fmul(b, w0, X2));
   nir_def *C1 = nir_fsub(b, nir_fmul(b, X2, Y0), nir_fmul(b, X0, Y2));

   nir_def *A2 = nir_fsub(b, nir_fmul(b, Y0, w1), nir_fmul(b, Y1, w0));
   nir_def *B2 = nir_fsub(b, nir_fmul(b, w0, X1), nir_fmul(b, w1, X0));
   nir_def *C2 = nir_fsub(b, nir_fmul(b, X0, Y1), nir_fmul(b, X1, Y0));
   b->fp_math_ctrl = prev_fp;

   /* det(M) = w0*C0 + w1*C1 + w2*C2. Positive = CW, negative = CCW. */
   nir_def *f0 = nir_imm_float(b, 0.0f);
   nir_def *det = nir_ffma(b, w0, C0, nir_ffma(b, w1, C1, nir_fmul(b, w2, C2)));
   nir_def *det_nonzero = nir_fneu(b, det, f0);
   nir_def *det_gt0 = nir_flt(b, f0, det);
   nir_def *det_lt0 = nir_flt(b, det, f0);
   nir_def *is_front = nir_bcsel(b, front_ccw, det_lt0, det_gt0);
   nir_def *culled = nir_ior(b, nir_inot(b, det_nonzero),
                             nir_bcsel(b, is_front, cull_front, cull_back));

   nir_def *safe_det = nir_bcsel(b, det_nonzero, det, nir_imm_float(b, 1.0f));
   nir_def *rcp_det = nir_frcp(b, safe_det);
   nir_def *abs_rcp_det = nir_fabs(b, rcp_det);

   nir_def *a0 = nir_fmul(b, A0, rcp_det), *b0 = nir_fmul(b, B0, rcp_det),
           *c0 = nir_fmul(b, C0, rcp_det);
   nir_def *a1 = nir_fmul(b, A1, rcp_det), *b1 = nir_fmul(b, B1, rcp_det),
           *c1 = nir_fmul(b, C1, rcp_det);
   nir_def *a2 = nir_fmul(b, A2, rcp_det), *b2 = nir_fmul(b, B2, rcp_det),
           *c2 = nir_fmul(b, C2, rcp_det);

   /* Keep unscaled, winding-oriented edge equations (ea, eb, ec) for watertight
    * coverage tests. Two triangles sharing an edge in opposite order (Va, Vb)
    * vs (Vb, Va) with the same winding produce exact IEEE-754 negations for
    * (ea, eb, ec) independent of det(M) and the third vertex's w, preventing
    * cracks/overlaps along shared diagonals of projected quads. */
   nir_def *ea0 = nir_bcsel(b, det_gt0, A0, nir_fneg(b, A0));
   nir_def *eb0 = nir_bcsel(b, det_gt0, B0, nir_fneg(b, B0));
   nir_def *ec0 = nir_bcsel(b, det_gt0, C0, nir_fneg(b, C0));
   nir_def *ea1 = nir_bcsel(b, det_gt0, A1, nir_fneg(b, A1));
   nir_def *eb1 = nir_bcsel(b, det_gt0, B1, nir_fneg(b, B1));
   nir_def *ec1 = nir_bcsel(b, det_gt0, C1, nir_fneg(b, C1));
   nir_def *ea2 = nir_bcsel(b, det_gt0, A2, nir_fneg(b, A2));
   nir_def *eb2 = nir_bcsel(b, det_gt0, B2, nir_fneg(b, B2));
   nir_def *ec2 = nir_bcsel(b, det_gt0, C2, nir_fneg(b, C2));

   /* Top-left fill rule on unscaled inward edge normals (ea_i, eb_i). */
   nir_def *tl0 = nir_ior(b, nir_flt(b, f0, ea0),
                          nir_iand(b, nir_feq(b, ea0, f0), nir_flt(b, f0, eb0)));
   nir_def *tl1 = nir_ior(b, nir_flt(b, f0, ea1),
                          nir_iand(b, nir_feq(b, ea1, f0), nir_flt(b, f0, eb1)));
   nir_def *tl2 = nir_ior(b, nir_flt(b, f0, ea2),
                          nir_iand(b, nir_feq(b, ea2, f0), nir_flt(b, f0, eb2)));

   nir_def *same_w = nir_iand(
      b, nir_flt(b, f0, w0),
      nir_iand(b, nir_feq(b, w0, w1), nir_feq(b, w1, w2)));
   nir_def *safe_w0 = nir_bcsel(b, same_w, w0, nir_imm_float(b, 1.0f));
   nir_def *inv_w0 = nir_frcp(b, safe_w0);
   nir_def *z_min = nir_bcsel(b, z_neg1_to_1, nir_imm_float(b, -1.0f), f0);

   /* If every clip-space vertex has w > 0 and z_min * w <= z <= w, the entire
    * triangle lies inside the near/far clip planes by convexity. Bypassing
    * per-pixel z_ndc bounds clipping avoids spurious depth-clipped holes from
    * floating-point rounding on triangles lying on z = 0 or z = 1. */
   nir_def *verts_in_z = nir_imm_true(b);
   nir_def *zs[3] = {z0, z1, z2};
   nir_def *ws[3] = {w0, w1, w2};
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *in_z = nir_iand(
         b, nir_flt(b, f0, ws[i]),
         nir_iand(b, nir_fge(b, zs[i], nir_fmul(b, z_min, ws[i])),
                  nir_fge(b, ws[i], zs[i])));
      verts_in_z = nir_iand(b, verts_in_z, in_z);
   }

   /* Pre-collapsed affine z_ndc = za*px_f + zb*py_f + zc. */
   nir_def *za = nir_ffma(b, a0, z0, nir_ffma(b, a1, z1, nir_fmul(b, a2, z2)));
   nir_def *zb = nir_ffma(b, b0, z0, nir_ffma(b, b1, z1, nir_fmul(b, b2, z2)));
   nir_def *zc = nir_ffma(b, c0, z0, nir_ffma(b, c1, z1, nir_fmul(b, c2, z2)));

   return (struct fs2cs_tri_setup){
      .a = {a0, a1, a2},
      .b = {b0, b1, b2},
      .c = {c0, c1, c2},
      .ea = {ea0, ea1, ea2},
      .eb = {eb0, eb1, eb2},
      .ec = {ec0, ec1, ec2},
      .abs_rcp_det = abs_rcp_det,
      .tl = {tl0, tl1, tl2},
      .w = {w0, w1, w2},
      .z = {z0, z1, z2},
      .is_front = is_front,
      .culled = culled,
      .det_gt0 = det_gt0,
      .same_w = same_w,
      .inv_w0 = inv_w0,
      .z_min = z_min,
      .verts_in_z = verts_in_z,
      .za = za,
      .zb = zb,
      .zc = zc,
   };
}

static nir_def *
emit_linear_min_rect(nir_builder *b, nir_def *a, nir_def *bb, nir_def *c,
                     nir_def *cx0, nir_def *cx1, nir_def *cy0, nir_def *cy1)
{
   nir_def *f0 = nir_imm_float(b, 0.0f);
   nir_def *xm = nir_bcsel(b, nir_fge(b, a, f0), cx0, cx1);
   nir_def *ym = nir_bcsel(b, nir_fge(b, bb, f0), cy0, cy1);
   return nir_ffma(b, a, xm, nir_ffma(b, bb, ym, c));
}

static nir_def *
emit_linear_max_rect(nir_builder *b, nir_def *a, nir_def *bb, nir_def *c,
                     nir_def *cx0, nir_def *cx1, nir_def *cy0, nir_def *cy1)
{
   nir_def *f0 = nir_imm_float(b, 0.0f);
   nir_def *xm = nir_bcsel(b, nir_fge(b, a, f0), cx1, cx0);
   nir_def *ym = nir_bcsel(b, nir_fge(b, bb, f0), cy1, cy0);
   return nir_ffma(b, a, xm, nir_ffma(b, bb, ym, c));
}

static nir_def *
emit_tri_z_all_ok(nir_builder *b, const struct fs2cs_tri_setup *s,
                  nir_def *cx0, nir_def *cx1, nir_def *cy0, nir_def *cy1,
                  nir_def *depth_clip_disable)
{
   nir_def *zmin_r =
      emit_linear_min_rect(b, s->za, s->zb, s->zc, cx0, cx1, cy0, cy1);
   nir_def *zmax_r =
      emit_linear_max_rect(b, s->za, s->zb, s->zc, cx0, cx1, cy0, cy1);
   return nir_ior(
      b, nir_ior(b, depth_clip_disable, s->verts_in_z),
      nir_iand(b, nir_fge(b, zmin_r, s->z_min),
               nir_fge(b, nir_imm_float(b, 1.0f), zmax_r)));
}

static void
emit_affine_plane_vec4(nir_builder *b, const struct fs2cs_tri_setup *s,
                       nir_def *v0, nir_def *v1, nir_def *v2,
                       nir_def *dx[4], nir_def *dy[4], nir_def *cc[4])
{
   for (unsigned ch = 0; ch < 4; ++ch) {
      nir_def *p0 = nir_channel(b, v0, ch);
      nir_def *p1 = nir_channel(b, v1, ch);
      nir_def *p2 = nir_channel(b, v2, ch);
      dx[ch] = nir_fmul(
         b, s->w[0],
         nir_ffma(b, s->a[0], p0,
                  nir_ffma(b, s->a[1], p1, nir_fmul(b, s->a[2], p2))));
      dy[ch] = nir_fmul(
         b, s->w[0],
         nir_ffma(b, s->b[0], p0,
                  nir_ffma(b, s->b[1], p1, nir_fmul(b, s->b[2], p2))));
      cc[ch] = nir_fmul(
         b, s->w[0],
         nir_ffma(b, s->c[0], p0,
                  nir_ffma(b, s->c[1], p1, nir_fmul(b, s->c[2], p2))));
   }
}

static nir_def *
eval_affine_plane_vec4(nir_builder *b, nir_def *dx[4], nir_def *dy[4],
                       nir_def *cc[4], nir_def *px_f, nir_def *py_f)
{
   nir_def *chans[4];
   for (unsigned ch = 0; ch < 4; ++ch)
      chans[ch] = nir_ffma(b, px_f, dx[ch], nir_ffma(b, py_f, dy[ch], cc[ch]));
   return nir_vec(b, chans, 4);
}

static nir_def *
emit_plane_close_ch(nir_builder *b, nir_def *dx0, nir_def *dy0, nir_def *cc0,
                    nir_def *dx1, nir_def *dy1, nir_def *cc1)
{
   nir_def *eps = nir_imm_float(b, 1e-5f);
   nir_def *d0 = nir_fge(b, eps, nir_fabs(b, nir_fsub(b, dx0, dx1)));
   nir_def *d1 = nir_fge(b, eps, nir_fabs(b, nir_fsub(b, dy0, dy1)));
   nir_def *d2 = nir_fge(b, eps, nir_fabs(b, nir_fsub(b, cc0, cc1)));
   return nir_iand(b, d0, nir_iand(b, d1, d2));
}

static struct fs2cs_tri_result
emit_tri_eval_pixel(nir_builder *b, const struct fs2cs_tri_setup *s,
                    nir_def *px_f, nir_def *py_f, nir_def *in_clip_xy,
                    nir_def *depth_clip_disable)
{
   nir_def *f0 = nir_imm_float(b, 0.0f);

   /* Per-pixel watertight unscaled edge evaluation, then scale by |1/det|
    * for homogeneous barycentrics u_i = E_i / |det|. */
   nir_def *E0 = nir_ffma(b, s->ea[0], px_f, nir_ffma(b, s->eb[0], py_f, s->ec[0]));
   nir_def *E1 = nir_ffma(b, s->ea[1], px_f, nir_ffma(b, s->eb[1], py_f, s->ec[1]));
   nir_def *E2 = nir_ffma(b, s->ea[2], px_f, nir_ffma(b, s->eb[2], py_f, s->ec[2]));

   nir_def *e0 = nir_ior(b, nir_flt(b, f0, E0),
                         nir_iand(b, nir_feq(b, E0, f0), s->tl[0]));
   nir_def *e1 = nir_ior(b, nir_flt(b, f0, E1),
                         nir_iand(b, nir_feq(b, E1, f0), s->tl[1]));
   nir_def *e2 = nir_ior(b, nir_flt(b, f0, E2),
                         nir_iand(b, nir_feq(b, E2, f0), s->tl[2]));

   nir_def *u0 = nir_fmul(b, E0, s->abs_rcp_det);
   nir_def *u1 = nir_fmul(b, E1, s->abs_rcp_det);
   nir_def *u2 = nir_fmul(b, E2, s->abs_rcp_det);

   nir_def *sum_u = nir_fadd(b, u0, nir_fadd(b, u1, u2));
   nir_def *w_pos = nir_flt(b, f0, sum_u);

   nir_def *z_ndc =
      nir_ffma(b, u0, s->z[0], nir_ffma(b, u1, s->z[1], nir_fmul(b, u2, s->z[2])));
   nir_def *z_ok = nir_ior(
      b, nir_ior(b, depth_clip_disable, s->verts_in_z),
      nir_iand(b, nir_fge(b, z_ndc, s->z_min),
               nir_fge(b, nir_imm_float(b, 1.0f), z_ndc)));

   nir_def *covered = nir_iand(
      b, nir_iand(b, nir_inot(b, s->culled), in_clip_xy),
      nir_iand(b, nir_iand(b, e0, nir_iand(b, e1, e2)),
               nir_iand(b, w_pos, z_ok)));

   nir_def *sum_ok = nir_fneu(b, sum_u, f0);
   nir_def *safe_sum = nir_bcsel(b, sum_ok, sum_u, nir_imm_float(b, 1.0f));
   nir_def *inv_sum = nir_bcsel(b, s->same_w, s->w[0], nir_frcp(b, safe_sum));

   struct fs2cs_tri_result r = {
      .covered = covered,
      .is_front = s->is_front,
      .z_ndc = z_ndc,
      .rhw = sum_u,
      .lp = {
         nir_fmul(b, u0, inv_sum),
         nir_fmul(b, u1, inv_sum),
         nir_fmul(b, u2, inv_sum),
      },
      .ll = {
         nir_fmul(b, u0, s->w[0]),
         nir_fmul(b, u1, s->w[1]),
         nir_fmul(b, u2, s->w[2]),
      },
   };
   return r;
}

static bool
fs_uses_implicit_derivs(const nir_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)fs);
   if (!impl)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_tex || tex->op == nir_texop_txb)
               return true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_ddx:
            case nir_intrinsic_ddx_fine:
            case nir_intrinsic_ddx_coarse:
            case nir_intrinsic_ddy:
            case nir_intrinsic_ddy_fine:
            case nir_intrinsic_ddy_coarse:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

static bool
fs2cs_block_list_uses_shuffle_xor(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_shuffle_xor)
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (fs2cs_block_list_uses_shuffle_xor(&nif->then_list) ||
             fs2cs_block_list_uses_shuffle_xor(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (fs2cs_block_list_uses_shuffle_xor(&loop->body))
            return true;
      }
   }
   return false;
}

static nir_def *
interp_vec4(nir_builder *b, nir_def *v0, nir_def *v1, nir_def *v2,
            nir_def *l0, nir_def *l1, nir_def *l2)
{
   nir_def *chans[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *a = nir_channel(b, v0, c);
      nir_def *bb = nir_channel(b, v1, c);
      nir_def *cc = nir_channel(b, v2, c);
      chans[c] = nir_ffma(b, l0, a, nir_ffma(b, l1, bb, nir_fmul(b, l2, cc)));
   }
   return nir_vec(b, chans, 4);
}

static nir_def *
load_draw_index(nir_builder *b, nir_def *ib_addr, nir_def *ib_range_B,
                nir_def *idx_size_B, nir_def *idx_pos)
{
   nir_def *off_B = nir_imul(b, idx_pos, idx_size_B);
   nir_def *end_B = nir_iadd(b, off_B, idx_size_B);
   nir_def *in_bounds = nir_iand(b, nir_uge(b, end_B, off_B),
                                 nir_uge(b, ib_range_B, end_B));

   nir_def *addr = nir_iadd(b, ib_addr, nir_u2u64(b, off_B));
   nir_def *is_u8 = nir_ieq_imm(b, idx_size_B, 1);
   nir_def *is_u16 = nir_ieq_imm(b, idx_size_B, 2);

   nir_variable *res = nir_local_variable_create(b->impl, glsl_uint_type(), "idx");
   nir_store_var(b, res, nir_imm_int(b, 0), 1);

   nir_push_if(b, in_bounds);
   {
      nir_push_if(b, is_u8);
      {
         nir_def *v8 = nir_load_global_constant(b, 1, 8, addr, .align_mul = 1);
         nir_store_var(b, res, nir_u2u32(b, v8), 1);
      }
      nir_push_else(b, NULL);
      {
         nir_push_if(b, is_u16);
         {
            nir_def *v16 =
               nir_load_global_constant(b, 1, 16, addr, .align_mul = 2);
            nir_store_var(b, res, nir_u2u32(b, v16), 1);
         }
         nir_push_else(b, NULL);
         {
            nir_def *v32 =
               nir_load_global_constant(b, 1, 32, addr, .align_mul = 4);
            nir_store_var(b, res, v32, 1);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, res);
}

static nir_def *
emit_fs2cs_clamp(nir_builder *b, nir_def *v, uint8_t clamp_mode)
{
   if (clamp_mode == HK_FS2CS_CLAMP_UNORM)
      return nir_fsat(b, v);
   if (clamp_mode == HK_FS2CS_CLAMP_SNORM)
      return nir_fclamp(b, v, nir_imm_float(b, -1.0f), nir_imm_float(b, 1.0f));
   return v;
}

static nir_def *
emit_fs2cs_blend_factor(nir_builder *b, uint8_t factor, nir_def *src,
                        nir_def *dst, nir_def *bc, bool is_alpha)
{
   nir_def *src_rgb = nir_trim_vector(b, src, 3);
   nir_def *dst_rgb = nir_trim_vector(b, dst, 3);
   nir_def *bc_rgb = nir_trim_vector(b, bc, 3);
   nir_def *src_a = nir_channel(b, src, 3);
   nir_def *dst_a = nir_channel(b, dst, 3);
   nir_def *bc_a = nir_channel(b, bc, 3);
   nir_def *one = is_alpha ? nir_imm_float(b, 1.0f)
                           : nir_imm_vec3(b, 1.0f, 1.0f, 1.0f);
   nir_def *zero = is_alpha ? nir_imm_float(b, 0.0f)
                            : nir_imm_vec3(b, 0.0f, 0.0f, 0.0f);
   nir_def *sa = is_alpha ? src_a : nir_vec3(b, src_a, src_a, src_a);
   nir_def *da = is_alpha ? dst_a : nir_vec3(b, dst_a, dst_a, dst_a);
   nir_def *ba = is_alpha ? bc_a : nir_vec3(b, bc_a, bc_a, bc_a);
   nir_def *sc = is_alpha ? src_a : src_rgb;
   nir_def *dc = is_alpha ? dst_a : dst_rgb;
   nir_def *cc = is_alpha ? bc_a : bc_rgb;

   switch (factor) {
   case VK_BLEND_FACTOR_ZERO:
      return zero;
   case VK_BLEND_FACTOR_ONE:
      return one;
   case VK_BLEND_FACTOR_SRC_COLOR:
      return sc;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:
      return nir_fsub(b, one, sc);
   case VK_BLEND_FACTOR_DST_COLOR:
      return dc;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
      return nir_fsub(b, one, dc);
   case VK_BLEND_FACTOR_SRC_ALPHA:
      return sa;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:
      return nir_fsub(b, one, sa);
   case VK_BLEND_FACTOR_DST_ALPHA:
      return da;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
      return nir_fsub(b, one, da);
   case VK_BLEND_FACTOR_CONSTANT_COLOR:
      return cc;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
      return nir_fsub(b, one, cc);
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:
      return ba;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
      return nir_fsub(b, one, ba);
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: {
      if (is_alpha)
         return one;
      nir_def *f = nir_fmin(b, src_a, nir_fsub(b, nir_imm_float(b, 1.0f), dst_a));
      return nir_vec3(b, f, f, f);
   }
   default:
      return one;
   }
}

static nir_def *
emit_fs2cs_blend_op(nir_builder *b, uint8_t op, nir_def *src, nir_def *dst,
                    nir_def *sf, nir_def *df)
{
   switch (op) {
   case VK_BLEND_OP_ADD:
      return nir_ffma(b, src, sf, nir_fmul(b, dst, df));
   case VK_BLEND_OP_SUBTRACT:
      return nir_fsub(b, nir_fmul(b, src, sf), nir_fmul(b, dst, df));
   case VK_BLEND_OP_REVERSE_SUBTRACT:
      return nir_fsub(b, nir_fmul(b, dst, df), nir_fmul(b, src, sf));
   case VK_BLEND_OP_MIN:
      return nir_fmin(b, src, dst);
   case VK_BLEND_OP_MAX:
      return nir_fmax(b, src, dst);
   default:
      return nir_ffma(b, src, sf, nir_fmul(b, dst, df));
   }
}

static nir_def *
emit_fs2cs_txf_dst(nir_builder *b, unsigned rt, const struct hk_fs2cs_key *key,
                   nir_def *px, nir_def *py)
{
   STATIC_ASSERT(offsetof(struct hk_fs2cs_desc_table, tex_heap) >=
                 AGX_G17P_STORAGE_HEAP_INDEX_OFFSET);
   STATIC_ASSERT((HK_FS2CS_TEX_DESC_OFF(0) & 7u) == 0);
   STATIC_ASSERT(HK_FS2CS_TEX_DESC_OFF(0) + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET ==
                 offsetof(struct hk_fs2cs_desc_table, tex_heap[0].index));
   unsigned desc_off =
      key->raw_tex_desc
         ? (unsigned)offsetof(struct hk_fs2cs_desc_table, tex[rt])
         : HK_FS2CS_TEX_DESC_OFF(rt);
   nir_def *handle =
      nir_bindless_image_agx(b, nir_imm_int(b, desc_off), .desc_set = key->pbe_set);
   nir_def *coord =
      nir_vec4(b, px, py, nir_imm_int(b, 0), nir_imm_int(b, 0));
   nir_alu_type load_type =
      key->rts[rt].base_type == HK_FS2CS_RT_UINT   ? nir_type_uint32
      : key->rts[rt].base_type == HK_FS2CS_RT_SINT ? nir_type_int32
                                                   : nir_type_float32;
   enum pipe_format load_fmt =
      key->rts[rt].base_type == HK_FS2CS_RT_UINT   ? PIPE_FORMAT_R32G32B32A32_UINT
      : key->rts[rt].base_type == HK_FS2CS_RT_SINT ? PIPE_FORMAT_R32G32B32A32_SINT
                                                   : PIPE_FORMAT_R32G32B32A32_FLOAT;
   return nir_bindless_image_load(b, 4, 32, handle, coord,
                                  nir_imm_intN_t(b, 0, 16),
                                  nir_imm_intN_t(b, 0, 16),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .image_array = false,
                                  .format = load_fmt,
                                  .dest_type = load_type,
                                  .access = 0);
}

enum hk_fs2cs_block_fmt
hk_fs2cs_block_fmt_for_pipe(enum pipe_format fmt)
{
   switch (fmt) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return HK_FS2CS_BLOCK_U8NORM_4;
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_B8G8R8A8_SNORM:
      return HK_FS2CS_BLOCK_S8NORM_4;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      return HK_FS2CS_BLOCK_SRGBA8_4;
   case PIPE_FORMAT_R8_UNORM:
      return HK_FS2CS_BLOCK_U8NORM_1;
   case PIPE_FORMAT_R8_SNORM:
      return HK_FS2CS_BLOCK_S8NORM_1;
   case PIPE_FORMAT_R8_SRGB:
      return HK_FS2CS_BLOCK_SRGBA8_1;
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_B8G8R8A8_UINT:
   case PIPE_FORMAT_B8G8R8A8_SINT:
      return HK_FS2CS_BLOCK_I8_4;
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
      return HK_FS2CS_BLOCK_I8_1;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      return HK_FS2CS_BLOCK_RGB10A2;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      return HK_FS2CS_BLOCK_RG11B10F;
   case PIPE_FORMAT_R16_FLOAT:
      return HK_FS2CS_BLOCK_F16_1;
   case PIPE_FORMAT_R16G16_FLOAT:
      return HK_FS2CS_BLOCK_F16_2;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      return HK_FS2CS_BLOCK_F16_4;
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
      return HK_FS2CS_BLOCK_I16_1;
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
      return HK_FS2CS_BLOCK_I16_2;
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
      return HK_FS2CS_BLOCK_I16_4;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      return HK_FS2CS_BLOCK_I32_1;
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
      return HK_FS2CS_BLOCK_I32_2;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return HK_FS2CS_BLOCK_I32_4;
   default:
      return HK_FS2CS_BLOCK_NONE;
   }
}

unsigned
hk_fs2cs_block_fmt_stride_B(enum hk_fs2cs_block_fmt fmt)
{
   switch (fmt) {
   case HK_FS2CS_BLOCK_U8NORM_4:
   case HK_FS2CS_BLOCK_S8NORM_4:
   case HK_FS2CS_BLOCK_SRGBA8_4:
   case HK_FS2CS_BLOCK_U8NORM_1:
   case HK_FS2CS_BLOCK_S8NORM_1:
   case HK_FS2CS_BLOCK_SRGBA8_1:
   case HK_FS2CS_BLOCK_I8_4:
   case HK_FS2CS_BLOCK_I8_1:
   case HK_FS2CS_BLOCK_RGB10A2:
   case HK_FS2CS_BLOCK_RG11B10F:
   case HK_FS2CS_BLOCK_F16_1:
   case HK_FS2CS_BLOCK_F16_2:
   case HK_FS2CS_BLOCK_I16_1:
   case HK_FS2CS_BLOCK_I16_2:
   case HK_FS2CS_BLOCK_I32_1:
      return 4;
   case HK_FS2CS_BLOCK_F16_4:
   case HK_FS2CS_BLOCK_I16_4:
   case HK_FS2CS_BLOCK_I32_2:
      return 8;
   case HK_FS2CS_BLOCK_I32_4:
      return 16;
   default:
      return 0;
   }
}

static enum pipe_format
fs2cs_block_imgwblk_format(enum hk_fs2cs_block_fmt fmt)
{
   switch (fmt) {
   case HK_FS2CS_BLOCK_U8NORM_4:
   case HK_FS2CS_BLOCK_S8NORM_4:
   case HK_FS2CS_BLOCK_SRGBA8_4:
   case HK_FS2CS_BLOCK_U8NORM_1:
   case HK_FS2CS_BLOCK_S8NORM_1:
   case HK_FS2CS_BLOCK_SRGBA8_1:
   case HK_FS2CS_BLOCK_RGB10A2:
   case HK_FS2CS_BLOCK_RG11B10F:
      /* IMGWBLK lane_class = 3 (0x75): 8-bit norm, RGB10A2, and R11G11B10F.
       * On native AGX3B, hk_eot_r11g11b10_own_class() packs R11G11B10F's EOT
       * PBE in its own class and selects lane_class = 3 via hk_eot_key_format(). */
      return (enum pipe_format)AIL_ISA_FORMAT_U8NORM;
   case HK_FS2CS_BLOCK_I8_4:
   case HK_FS2CS_BLOCK_I8_1:
      /* IMGWBLK lane_class = 0 (0x55): 8-bit integer. */
      return (enum pipe_format)AIL_ISA_FORMAT_I8;
   case HK_FS2CS_BLOCK_F16_1:
   case HK_FS2CS_BLOCK_F16_2:
   case HK_FS2CS_BLOCK_F16_4:
   case HK_FS2CS_BLOCK_I16_1:
   case HK_FS2CS_BLOCK_I16_2:
   case HK_FS2CS_BLOCK_I16_4:
      /* IMGWBLK lane_class = 1 (0x15): 16-bit float or integer. */
      return (enum pipe_format)AIL_ISA_FORMAT_F16;
   case HK_FS2CS_BLOCK_I32_1:
   case HK_FS2CS_BLOCK_I32_2:
   case HK_FS2CS_BLOCK_I32_4:
      /* IMGWBLK lane_class = 2 (0x35): 32-bit raw words. */
      return (enum pipe_format)AIL_ISA_FORMAT_I32;
   default:
      return PIPE_FORMAT_NONE;
   }
}

static unsigned
fs2cs_block_var_components(enum hk_fs2cs_block_fmt fmt)
{
   switch (fmt) {
   case HK_FS2CS_BLOCK_U8NORM_1:
   case HK_FS2CS_BLOCK_S8NORM_1:
   case HK_FS2CS_BLOCK_SRGBA8_1:
   case HK_FS2CS_BLOCK_I8_1:
   case HK_FS2CS_BLOCK_F16_1:
   case HK_FS2CS_BLOCK_F16_2:
   case HK_FS2CS_BLOCK_I16_1:
   case HK_FS2CS_BLOCK_I16_2:
   case HK_FS2CS_BLOCK_I32_1:
      return 1;
   case HK_FS2CS_BLOCK_F16_4:
   case HK_FS2CS_BLOCK_I16_4:
   case HK_FS2CS_BLOCK_I32_2:
      return 2;
   default:
      return 4;
   }
}

static const struct glsl_type *
fs2cs_block_var_type(enum hk_fs2cs_block_fmt fmt)
{
   unsigned n = fs2cs_block_var_components(fmt);
   if (n == 1)
      return glsl_uint_type();
   if (n == 2)
      return glsl_uvec2_type();
   return glsl_uvec4_type();
}

static nir_def *
emit_fs2cs_float_rtz(nir_builder *b, nir_def *v, uint8_t float_rtz)
{
   if (float_rtz == HK_FS2CS_FLOAT_RTZ_NONE)
      return v;

   const uint32_t prev_fp_ctrl = b->fp_math_ctrl;
   if (float_rtz == HK_FS2CS_FLOAT_RTZ_F16) {
      b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
      nir_def *res = nir_f2f32(b, nir_f2f16_rtz(b, v));
      b->fp_math_ctrl = prev_fp_ctrl;
      return res;
   }

   /* HK_FS2CS_FLOAT_RTZ_R11G11B10F: clamp finite RGB to [0, 65024]/[0, 64512],
    * map -Inf to 0, preserve +Inf and NaN before scalar PBE store. */
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *inf = nir_imm_float(b, INFINITY);
   nir_def *ninf = nir_imm_float(b, -INFINITY);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *max_rg = nir_imm_float(b, 65024.0f);
   nir_def *max_b = nir_imm_float(b, 64512.0f);
   nir_def *ch[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *x = nir_channel(b, v, c);
      if (c < 3) {
         nir_def *is_finite = nir_flt(b, nir_fabs(b, x), inf);
         nir_def *is_ninf = nir_feq(b, x, ninf);
         nir_def *hi = (c == 2) ? max_b : max_rg;
         nir_def *clamped = nir_fclamp(b, x, zero, hi);
         ch[c] = nir_bcsel(b, is_finite, clamped,
                           nir_bcsel(b, is_ninf, zero, x));
      } else {
         ch[c] = x;
      }
   }
   b->fp_math_ctrl = prev_fp_ctrl;
   return nir_vec(b, ch, 4);
}

static nir_def *
emit_fs2cs_f2f16(nir_builder *b, nir_def *x, bool rtz)
{
   if (!rtz)
      return nir_f2f16(b, x);
   const uint32_t prev_fp_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_sz_inf_nan;
   nir_def *res = nir_f2f16_rtz(b, x);
   b->fp_math_ctrl = prev_fp_ctrl;
   return res;
}

static nir_def *
emit_fs2cs_block_pack_val(nir_builder *b, enum hk_fs2cs_block_fmt fmt,
                          nir_def *v, bool f16_rtz)
{
   switch (fmt) {
   case HK_FS2CS_BLOCK_U8NORM_1:
   case HK_FS2CS_BLOCK_S8NORM_1:
   case HK_FS2CS_BLOCK_SRGBA8_1:
   case HK_FS2CS_BLOCK_I8_1:
   case HK_FS2CS_BLOCK_I32_1:
      return nir_channel(b, v, 0);
   case HK_FS2CS_BLOCK_I32_2:
      return nir_trim_vector(b, v, 2);
   case HK_FS2CS_BLOCK_F16_1:
      return nir_u2u32(b, emit_fs2cs_f2f16(b, nir_channel(b, v, 0), f16_rtz));
   case HK_FS2CS_BLOCK_F16_2:
      return nir_pack_32_2x16_split(
         b, emit_fs2cs_f2f16(b, nir_channel(b, v, 0), f16_rtz),
         emit_fs2cs_f2f16(b, nir_channel(b, v, 1), f16_rtz));
   case HK_FS2CS_BLOCK_F16_4: {
      nir_def *w0 = nir_pack_32_2x16_split(
         b, emit_fs2cs_f2f16(b, nir_channel(b, v, 0), f16_rtz),
         emit_fs2cs_f2f16(b, nir_channel(b, v, 1), f16_rtz));
      nir_def *w1 = nir_pack_32_2x16_split(
         b, emit_fs2cs_f2f16(b, nir_channel(b, v, 2), f16_rtz),
         emit_fs2cs_f2f16(b, nir_channel(b, v, 3), f16_rtz));
      return nir_vec2(b, w0, w1);
   }
   case HK_FS2CS_BLOCK_I16_1:
      return nir_u2u32(b, nir_u2u16(b, nir_channel(b, v, 0)));
   case HK_FS2CS_BLOCK_I16_2:
      return nir_pack_32_2x16_split(b, nir_u2u16(b, nir_channel(b, v, 0)),
                                    nir_u2u16(b, nir_channel(b, v, 1)));
   case HK_FS2CS_BLOCK_I16_4: {
      nir_def *w0 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, v, 0)),
         nir_u2u16(b, nir_channel(b, v, 1)));
      nir_def *w1 = nir_pack_32_2x16_split(
         b, nir_u2u16(b, nir_channel(b, v, 2)),
         nir_u2u16(b, nir_channel(b, v, 3)));
      return nir_vec2(b, w0, w1);
   }
   default:
      return v;
   }
}

static void
emit_fs2cs_block_pixel_store(nir_builder *b, enum hk_fs2cs_block_fmt fmt,
                             nir_def *val, nir_def *coord16)
{
   nir_def *sample1 = nir_imm_intN_t(b, 1, 16);
   switch (fmt) {
   case HK_FS2CS_BLOCK_U8NORM_4:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0xf,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_S8NORM_4:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0xf,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_S8NORM,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_SRGBA8_4:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0xf,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_SRGBA8,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_U8NORM_1:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_U8NORM,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_S8NORM_1:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_S8NORM,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_SRGBA8_1:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_SRGBA8,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_I8_4:
      nir_store_local_pixel_agx(b, nir_u2u16(b, val), sample1, coord16,
                                .base = 0, .write_mask = 0xf,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I8,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_I8_1:
      nir_store_local_pixel_agx(b, nir_u2u16(b, val), sample1, coord16,
                                .base = 0, .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I8,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_RGB10A2:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0xf,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_RGB10A2,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_RG11B10F:
      nir_store_local_pixel_agx(b, nir_trim_vector(b, val, 3), sample1, coord16,
                                .base = 0, .write_mask = 0x7,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_RG11B10F,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_F16_1:
   case HK_FS2CS_BLOCK_F16_2:
   case HK_FS2CS_BLOCK_I16_1:
   case HK_FS2CS_BLOCK_I16_2:
   case HK_FS2CS_BLOCK_I32_1:
      nir_store_local_pixel_agx(b, val, sample1, coord16, .base = 0,
                                .write_mask = 0x1,
                                .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                .explicit_coord = true);
      break;
   case HK_FS2CS_BLOCK_F16_4:
   case HK_FS2CS_BLOCK_I16_4:
   case HK_FS2CS_BLOCK_I32_2:
      for (unsigned w = 0; w < 2; ++w) {
         nir_store_local_pixel_agx(b, nir_channel(b, val, w), sample1, coord16,
                                   .base = w * 4, .write_mask = 0x1,
                                   .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                   .explicit_coord = true);
      }
      break;
   case HK_FS2CS_BLOCK_I32_4:
      for (unsigned w = 0; w < 4; ++w) {
         nir_store_local_pixel_agx(b, nir_channel(b, val, w), sample1, coord16,
                                   .base = w * 4, .write_mask = 0x1,
                                   .format = (enum pipe_format)AIL_ISA_FORMAT_I32,
                                   .explicit_coord = true);
      }
      break;
   default:
      UNREACHABLE("invalid FS2CS block format");
   }
}

static void
emit_fs2cs_local_quad_coords(nir_builder *b, unsigned wg_sz, nir_def **out_lx,
                             nir_def **out_ly)
{
   nir_def *lid = nir_load_local_invocation_index(b);
   nir_def *quad_id = nir_ushr_imm(b, lid, 2);
   const unsigned qx_mask = (wg_sz >> 1) - 1;
   const unsigned qy_shift = wg_sz == 16 ? 3 : 2;
   *out_lx =
      nir_ior(b, nir_ishl_imm(b, nir_iand_imm(b, quad_id, qx_mask), 1),
              nir_iand_imm(b, lid, 1));
   *out_ly =
      nir_ior(b, nir_ishl_imm(b, nir_ushr_imm(b, quad_id, qy_shift), 1),
              nir_iand_imm(b, nir_ushr_imm(b, lid, 1), 1));
}

static void
emit_fs2cs_quad_coords(nir_builder *b, unsigned wg_sz, nir_def *origin_x,
                       nir_def *origin_y, nir_def **out_px, nir_def **out_py)
{
   nir_def *wg_id = nir_load_workgroup_id(b);
   nir_def *lx, *ly;
   emit_fs2cs_local_quad_coords(b, wg_sz, &lx, &ly);
   const unsigned wg_shift = wg_sz == 16 ? 4 : 3;
   *out_px = nir_iadd(
      b, origin_x,
      nir_iadd(b, nir_ishl_imm(b, nir_channel(b, wg_id, 0), wg_shift), lx));
   *out_py = nir_iadd(
      b, origin_y,
      nir_iadd(b, nir_ishl_imm(b, nir_channel(b, wg_id, 1), wg_shift), ly));
}

static nir_def *
emit_fs2cs_blend_and_mask(nir_builder *b, const struct hk_fs2cs_rt_key *rk,
                          nir_def *src, nir_def *dst, nir_def *blend_constants)
{
   nir_def *out_val = src;
   if (rk->blend_enable) {
      nir_def *src_c = emit_fs2cs_clamp(b, src, rk->clamp_mode);
      nir_def *dst_c = emit_fs2cs_clamp(b, dst, rk->clamp_mode);
      nir_def *bc_c = emit_fs2cs_clamp(b, blend_constants, rk->clamp_mode);
      nir_def *sf_rgb = emit_fs2cs_blend_factor(
         b, rk->src_color, src_c, dst_c, bc_c, false);
      nir_def *df_rgb = emit_fs2cs_blend_factor(
         b, rk->dst_color, src_c, dst_c, bc_c, false);
      nir_def *sf_a = emit_fs2cs_blend_factor(
         b, rk->src_alpha, src_c, dst_c, bc_c, true);
      nir_def *df_a = emit_fs2cs_blend_factor(
         b, rk->dst_alpha, src_c, dst_c, bc_c, true);

      nir_def *res_rgb = emit_fs2cs_blend_op(
         b, rk->color_op, nir_trim_vector(b, src_c, 3),
         nir_trim_vector(b, dst_c, 3), sf_rgb, df_rgb);
      nir_def *res_a = emit_fs2cs_blend_op(
         b, rk->alpha_op, nir_channel(b, src_c, 3),
         nir_channel(b, dst_c, 3), sf_a, df_a);
      out_val = emit_fs2cs_clamp(
         b,
         nir_vec4(b, nir_channel(b, res_rgb, 0), nir_channel(b, res_rgb, 1),
                  nir_channel(b, res_rgb, 2), res_a),
         rk->clamp_mode);
   }

   if (rk->write_mask != 0xf && dst) {
      nir_def *chans[4];
      for (unsigned c = 0; c < 4; ++c) {
         chans[c] = (rk->write_mask & BITFIELD_BIT(c))
                       ? nir_channel(b, out_val, c)
                       : nir_channel(b, dst, c);
      }
      out_val = nir_vec(b, chans, 4);
   }
   return out_val;
}

static nir_def *
emit_fs2cs_block_rt_val(nir_builder *b, const struct hk_fs2cs_key *key,
                        nir_def *px, nir_def *py, nir_def *in_mip,
                        nir_def *in_ra, nir_def *covered,
                        nir_def *load_clear_mask, nir_def *clear_color,
                        nir_def *fs_color, nir_def *blend_constants)
{
   const struct hk_fs2cs_rt_key *rk = &key->rts[0];
   nir_def *rt_clear =
      nir_ine_imm(b, nir_iand_imm(b, load_clear_mask, BITFIELD_BIT(0)), 0);
   nir_def *in_ra_clear = nir_iand(b, in_ra, rt_clear);

   nir_def *dst_val = clear_color;
   if (key->needs_dst_read) {
      const bool covered_needs_dst =
         rk->write_mask == 0 || rk->blend_enable || rk->write_mask != 0xf;
      nir_def *need_read =
         covered_needs_dst
            ? nir_iand(b, in_mip, nir_inot(b, in_ra_clear))
            : nir_iand(b, nir_inot(b, covered),
                       nir_iand(b, in_mip, nir_inot(b, in_ra_clear)));
      nir_variable *dv = nir_local_variable_create(
         b->impl, glsl_uvec4_type(), "fs2cs_blk_dst");
      nir_store_var(b, dv, clear_color, 0xf);
      nir_push_if(b, need_read);
      {
         nir_store_var(b, dv, emit_fs2cs_txf_dst(b, 0, key, px, py), 0xf);
      }
      nir_pop_if(b, NULL);
      dst_val = nir_load_var(b, dv);
   }

   if (rk->write_mask == 0)
      return dst_val;

   nir_def *out_val =
      emit_fs2cs_blend_and_mask(b, rk, fs_color, dst_val, blend_constants);
   return nir_bcsel(b, covered, out_val, dst_val);
}

static void
emit_fs2cs_rt_stores(nir_builder *b, const struct hk_fs2cs_key *key,
                     nir_def *px, nir_def *py, nir_def *in_ra, nir_def *covered,
                     nir_def *load_clear_mask,
                     nir_def *clear_colors[HK_FS2CS_MAX_RTS],
                     nir_def *fs_colors[HK_FS2CS_MAX_RTS],
                     nir_def *blend_constants, bool fast_covered)
{
   nir_def *dst_vals[HK_FS2CS_MAX_RTS] = {NULL};
   if (key->needs_dst_read) {
      for (unsigned rt = 0; rt < key->rt_count; ++rt) {
         const struct hk_fs2cs_rt_key *rk = &key->rts[rt];
         const bool rt_needs_dst =
            rk->write_mask != 0 && (rk->blend_enable || rk->write_mask != 0xf);
         if (!rt_needs_dst)
            continue;
         nir_def *rt_clear = nir_ine_imm(
            b, nir_iand_imm(b, load_clear_mask, BITFIELD_BIT(rt)), 0);
         nir_variable *dv = nir_local_variable_create(
            b->impl, glsl_uvec4_type(), "fs2cs_dst");
         nir_store_var(b, dv, clear_colors[rt], 0xf);
         nir_def *need_read = nir_iand(b, covered, nir_inot(b, rt_clear));
         nir_push_if(b, need_read);
         {
            nir_store_var(b, dv, emit_fs2cs_txf_dst(b, rt, key, px, py), 0xf);
         }
         nir_pop_if(b, NULL);
         dst_vals[rt] = nir_load_var(b, dv);
      }
      /* Ensure every thread in the 16x16 compression tile has completed its
       * texture read before any thread in the tile issues a PBE store. */
      nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);
   }

   for (unsigned rt = 0; rt < key->rt_count; ++rt) {
      const struct hk_fs2cs_rt_key *rk = &key->rts[rt];
      nir_def *rt_clear = nir_ine_imm(
         b, nir_iand_imm(b, load_clear_mask, BITFIELD_BIT(rt)), 0);
      const bool rt_needs_dst = dst_vals[rt] != NULL;

      nir_def *do_store;
      nir_def *store_val;
      if (rk->write_mask == 0) {
         do_store = nir_iand(b, in_ra, rt_clear);
         store_val = clear_colors[rt];
      } else {
         nir_def *out_val = emit_fs2cs_blend_and_mask(
            b, rk, fs_colors[rt], dst_vals[rt], blend_constants);
         out_val = emit_fs2cs_float_rtz(b, out_val, rk->float_rtz);

         do_store = fast_covered
                       ? covered
                       : nir_iand(b, in_ra, nir_ior(b, covered, rt_clear));
         store_val = fast_covered
                        ? out_val
                        : nir_bcsel(b, covered, out_val, clear_colors[rt]);
      }

      nir_alu_type store_type =
         rk->base_type == HK_FS2CS_RT_UINT   ? nir_type_uint32
         : rk->base_type == HK_FS2CS_RT_SINT ? nir_type_int32
                                             : nir_type_float32;
      enum pipe_format store_fmt =
         rk->base_type == HK_FS2CS_RT_UINT   ? PIPE_FORMAT_R32G32B32A32_UINT
         : rk->base_type == HK_FS2CS_RT_SINT ? PIPE_FORMAT_R32G32B32A32_SINT
                                             : PIPE_FORMAT_R32G32B32A32_FLOAT;

      nir_push_if(b, do_store);
      {
         nir_def *handle = nir_bindless_image_agx(
            b, nir_imm_int(b, rt * sizeof(struct hk_native_pbe_descriptor)),
            .desc_set = key->pbe_set);
         nir_def *coord =
            nir_vec4(b, px, py, nir_imm_int(b, 0), nir_imm_int(b, 0));
         nir_bindless_image_store(b, handle, coord, nir_imm_intN_t(b, 0, 16),
                                  store_val, nir_imm_intN_t(b, 0, 16),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .image_array = false,
                                  .format = store_fmt,
                                  .src_type = store_type,
                                  .access = rt_needs_dst ? 0 : ACCESS_NON_READABLE);
      }
      nir_pop_if(b, NULL);
   }
}

nir_shader *
hk_nir_build_fs2cs(const nir_shader *vs_src, const nir_shader *fs_src,
                   const struct hk_fs2cs_key *key,
                   struct agx_robustness vbo_rs, bool *out_uses_txd)
{
   if (out_uses_txd)
      *out_uses_txd = false;
   if (!vs_src || !fs_src || !key)
      return NULL;

   const unsigned num_verts = key->num_verts;
   const enum hk_fs2cs_block_fmt block_fmt =
      (enum hk_fs2cs_block_fmt)key->block_fmt;
   const bool block_store = block_fmt != HK_FS2CS_BLOCK_NONE;
   if ((num_verts != 3 && num_verts != 4 && num_verts != 6) ||
       key->rt_count < 1 || key->rt_count > HK_FS2CS_MAX_RTS)
      return NULL;
   if (block_store &&
       (key->rt_count != 1 || hk_fs2cs_block_fmt_stride_B(block_fmt) == 0))
      return NULL;

   nir_shader *vs = nir_shader_clone(NULL, vs_src);
   nir_shader *fs = nir_shader_clone(NULL, fs_src);
   if (!vs || !fs) {
      ralloc_free(vs);
      ralloc_free(fs);
      return NULL;
   }

   /* Lower VS VBO fetches before inlining. AGX2 uses legacy VBO lowering
    * (agx_nir_lower_vbo); AGX3 uses raw device loads (agx_nir_lower_vbo_raw)
    * which emit AGX_NIR_MEMORY_PACKED_COUNT_MASK unsupported on AGX2. */
   if (key->attribs_read != 0) {
      if (key->legacy_vbo)
         agx_nir_lower_vbo(vs, key->attribs, vbo_rs,
                           key->dynamic_strides != 0);
      else
         agx_nir_lower_vbo_raw(vs, key->attribs, vbo_rs,
                               key->dynamic_strides != 0);
      NIR_PASS(_, vs, nir_shader_intrinsics_pass, lower_vs_vbo_intrinsics,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, vs, nir_lower_returns);
   NIR_PASS(_, fs, nir_lower_returns);

   /* Prepare FS: lower I/O + sysvals to shader_temp vars. */
   struct fs_lower_ctx fs_ctx = {
      .rt_count = key->rt_count,
   };
   for (unsigned i = 0; i < key->rt_count; ++i) {
      fs_ctx.rt_base_type[i] = key->rts[i].base_type;
      fs_ctx.rt_fs_loc[i] = key->rts[i].fs_loc;
   }
   fs_ctx.fs_frag_coord = nir_variable_create(
      fs, nir_var_shader_temp, glsl_vec4_type(), "fs2cs_frag_coord");
   fs_ctx.fs_front_facing = nir_variable_create(
      fs, nir_var_shader_temp, glsl_uint_type(), "fs2cs_front_facing");
   fs_ctx.fs_prim_id = nir_variable_create(
      fs, nir_var_shader_temp, glsl_uint_type(), "fs2cs_prim_id");
   fs_ctx.fs_helper = nir_variable_create(
      fs, nir_var_shader_temp, glsl_uint_type(), "fs2cs_helper");
   for (unsigned i = 0; i < key->rt_count; ++i) {
      fs_ctx.fs_out_color[i] = nir_variable_create(
         fs, nir_var_shader_temp, glsl_uvec4_type(), "fs2cs_out_color");
   }

   NIR_PASS(_, fs, nir_shader_intrinsics_pass, lower_fs_io_and_sysvals,
            nir_metadata_control_flow, &fs_ctx);

   if (fs_ctx.overflow) {
      ralloc_free(vs);
      ralloc_free(fs);
      return NULL;
   }

   /* Determine which VS output slots FS actually consumes (plus POS). */
   uint64_t needed_outputs = VARYING_BIT_POS;
   for (unsigned i = 0; i < fs_ctx.input_count; ++i) {
      if (fs_ctx.inputs[i].location < VARYING_SLOT_MAX)
         needed_outputs |= BITFIELD64_BIT(fs_ctx.inputs[i].location);
   }

   /* Prepare VS: lower outputs and vertex/instance sysvals to shader_temp. */
   struct vs_lower_ctx vs_ctx = {
      .needed_outputs = needed_outputs,
   };
   vs_ctx.sys_vid =
      nir_variable_create(vs, nir_var_shader_temp, glsl_uint_type(), "vs_vid");
   vs_ctx.sys_vid_zb = nir_variable_create(
      vs, nir_var_shader_temp, glsl_uint_type(), "vs_vid_zb");
   vs_ctx.sys_base_v = nir_variable_create(
      vs, nir_var_shader_temp, glsl_uint_type(), "vs_base_v");
   vs_ctx.sys_base_i = nir_variable_create(
      vs, nir_var_shader_temp, glsl_uint_type(), "vs_base_i");

   u_foreach_bit64(slot, needed_outputs) {
      vs_ctx.out_vars[slot] = nir_variable_create(
         vs, nir_var_shader_temp, glsl_uvec4_type(), "vs_out");
   }

   NIR_PASS(_, vs, nir_shader_intrinsics_pass, lower_vs_io_and_sysvals,
            nir_metadata_control_flow, &vs_ctx);

   /* Eliminate dead load_barycentric_* / unused ops before inlining. */
   NIR_PASS(_, vs, nir_opt_dce);
   NIR_PASS(_, fs, nir_opt_dce);

   /* Build the fused MESA_SHADER_COMPUTE shader:
    * - Scalar PBE mode: 8x8 workgroups for pure PBE writes, or 16x16
    *   compression-tile-aligned workgroups when blending/masking.
    * - AGX3B compressed block-store mode: 16x16 workgroups covering one 32x32
    *   imageblock tile (4 quadrants per thread), flushed via IMGWBLK. */
   const unsigned wg_sz = (block_store || key->needs_dst_read) ? 16u : 8u;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk_fs2cs");
   nir_shader *cs = b.shader;
   cs->info.workgroup_size[0] = wg_sz;
   cs->info.workgroup_size[1] = wg_sz;
   cs->info.workgroup_size[2] = 1;
   cs->info.workgroup_size_variable = false;
   cs->info.api_subgroup_size = 32;
   cs->info.min_subgroup_size = 32;
   cs->info.max_subgroup_size = 32;

   /* Merge resource counts conservatively so downstream passes (like M5 CProg
    * admission and image tracking) see all resources from VS + FS + PBE.
    * Preserve merged num_textures/num_images across nir_shader_gather_info(). */
   cs->info.num_ubos = vs->info.num_ubos + fs->info.num_ubos;
   cs->info.num_ssbos = vs->info.num_ssbos + fs->info.num_ssbos;
   const uint32_t merged_num_textures =
      vs->info.num_textures + fs->info.num_textures +
      (key->needs_dst_read ? key->rt_count : 0);
   const uint32_t merged_num_images =
      vs->info.num_images + fs->info.num_images + key->rt_count;
   cs->info.num_textures = merged_num_textures;
   cs->info.num_images = merged_num_images;
   cs->info.writes_memory = true;
   cs->info.bit_sizes_float = vs->info.bit_sizes_float | fs->info.bit_sizes_float;
   cs->info.bit_sizes_int = vs->info.bit_sizes_int | fs->info.bit_sizes_int;

   /* Load struct hk_fs2cs_params pointer from root.draw.geometry_params. */
   nir_def *params_addr = load_root_field(
      &b, 1, 64, hk_root_descriptor_offset(draw.geometry_params), 8);

#define LOAD_P_F32(field)                                                      \
   load_params_field(&b, params_addr, 1, 32,                                   \
                     offsetof(struct hk_fs2cs_params, field), 4)
#define LOAD_P_U32(field)                                                      \
   load_params_field(&b, params_addr, 1, 32,                                   \
                     offsetof(struct hk_fs2cs_params, field), 4)
#define LOAD_P_U64(field)                                                      \
   load_params_field(&b, params_addr, 1, 64,                                   \
                     offsetof(struct hk_fs2cs_params, field), 8)

   nir_def *vp_scale_x = LOAD_P_F32(vp_scale_x);
   nir_def *vp_scale_y = LOAD_P_F32(vp_scale_y);
   nir_def *vp_trans_x = LOAD_P_F32(vp_trans_x);
   nir_def *vp_trans_y = LOAD_P_F32(vp_trans_y);
   nir_def *vp_z_scale = LOAD_P_F32(vp_z_scale);
   nir_def *vp_z_bias = LOAD_P_F32(vp_z_bias);
   nir_def *vp_min_z = LOAD_P_F32(vp_min_z);
   nir_def *vp_max_z = LOAD_P_F32(vp_max_z);
   nir_def *vp_min_x = LOAD_P_F32(vp_min_x);
   nir_def *vp_max_x = LOAD_P_F32(vp_max_x);
   nir_def *vp_min_y = LOAD_P_F32(vp_min_y);
   nir_def *vp_max_y = LOAD_P_F32(vp_max_y);

   nir_def *origin_x = LOAD_P_U32(origin_x);
   nir_def *origin_y = LOAD_P_U32(origin_y);
   nir_def *disp_x0 = LOAD_P_U32(disp_x0);
   nir_def *disp_y0 = LOAD_P_U32(disp_y0);
   nir_def *disp_x1 = LOAD_P_U32(disp_x1);
   nir_def *disp_y1 = LOAD_P_U32(disp_y1);
   nir_def *ra_x0 = LOAD_P_U32(ra_x0);
   nir_def *ra_y0 = LOAD_P_U32(ra_y0);
   nir_def *ra_x1 = LOAD_P_U32(ra_x1);
   nir_def *ra_y1 = LOAD_P_U32(ra_y1);
   nir_def *sc_x0 = LOAD_P_U32(sc_x0);
   nir_def *sc_y0 = LOAD_P_U32(sc_y0);
   nir_def *sc_x1 = LOAD_P_U32(sc_x1);
   nir_def *sc_y1 = LOAD_P_U32(sc_y1);

   nir_def *clear_colors[HK_FS2CS_MAX_RTS] = {NULL};
   for (unsigned i = 0; i < key->rt_count; ++i) {
      clear_colors[i] = load_params_field(
         &b, params_addr, 4, 32,
         offsetof(struct hk_fs2cs_params, clear_color) + i * 16u, 4);
   }
   nir_def *blend_constants = load_params_field(
      &b, params_addr, 4, 32, offsetof(struct hk_fs2cs_params, blend_constants),
      4);

   nir_def *first_vertex = LOAD_P_U32(first_vertex);
   nir_def *vertex_offset = LOAD_P_U32(vertex_offset);
   nir_def *first_instance = LOAD_P_U32(first_instance);
   nir_def *flags = LOAD_P_U32(flags);
   nir_def *load_clear_mask = LOAD_P_U32(load_clear_mask);

   nir_def *cull_front =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_CULL_FRONT), 0);
   nir_def *cull_back =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_CULL_BACK), 0);
   nir_def *front_ccw =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_FRONT_CCW), 0);
   nir_def *depth_clamp =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_DEPTH_CLAMP), 0);
   nir_def *depth_clip_disable = nir_ine_imm(
      &b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE), 0);
   nir_def *z_neg1_to_1 =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_Z_NEG1_TO_1), 0);
   nir_def *provoking_last =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, HK_FS2CS_FLAG_PROVOKING_LAST), 0);

   nir_def *ib_addr = key->indexed ? LOAD_P_U64(index_buffer_addr) : NULL;
   nir_def *ib_range = key->indexed ? LOAD_P_U32(index_buffer_range_B) : NULL;
   nir_def *ib_size = key->indexed ? LOAD_P_U32(index_size_B) : NULL;
   nir_def *mip_w = block_store ? LOAD_P_U32(mip_w) : NULL;
   nir_def *mip_h = block_store ? LOAD_P_U32(mip_h) : NULL;

#undef LOAD_P_F32
#undef LOAD_P_U32
#undef LOAD_P_U64

   /* Evaluate the vertex shader for vertices k = 0 .. num_verts - 1.
    * Everything here is dispatch-uniform and hoists cleanly to CProg. */
   nir_def *vs_pos[6] = {NULL};
   nir_def *vs_vary[6][VARYING_SLOT_MAX] = {{NULL}};

   nir_function_impl *vs_impl = nir_shader_get_entrypoint(vs);
   nir_variable *cs_vs_vid =
      nir_variable_create(cs, nir_var_shader_temp, glsl_uint_type(), "cs_vid");
   nir_variable *cs_vs_vid_zb = nir_variable_create(
      cs, nir_var_shader_temp, glsl_uint_type(), "cs_vid_zb");
   nir_variable *cs_vs_base_v = nir_variable_create(
      cs, nir_var_shader_temp, glsl_uint_type(), "cs_base_v");
   nir_variable *cs_vs_base_i = nir_variable_create(
      cs, nir_var_shader_temp, glsl_uint_type(), "cs_base_i");

   nir_def *base_v = key->indexed ? vertex_offset : first_vertex;
   nir_store_var(&b, cs_vs_base_v, base_v, 1);
   nir_store_var(&b, cs_vs_base_i, first_instance, 1);

   for (unsigned k = 0; k < num_verts; ++k) {
      nir_def *vid_zb, *vid;
      if (key->indexed) {
         nir_def *raw_idx = load_draw_index(&b, ib_addr, ib_range, ib_size,
                                            nir_iadd_imm(&b, first_vertex, k));
         vid_zb = raw_idx;
         vid = nir_iadd(&b, raw_idx, vertex_offset);
      } else {
         vid_zb = nir_imm_int(&b, k);
         vid = nir_iadd_imm(&b, first_vertex, k);
      }

      nir_store_var(&b, cs_vs_vid, vid, 1);
      nir_store_var(&b, cs_vs_vid_zb, vid_zb, 1);

      struct hash_table *remap = _mesa_pointer_hash_table_create(cs);
      _mesa_hash_table_insert(remap, vs_ctx.sys_vid, cs_vs_vid);
      _mesa_hash_table_insert(remap, vs_ctx.sys_vid_zb, cs_vs_vid_zb);
      _mesa_hash_table_insert(remap, vs_ctx.sys_base_v, cs_vs_base_v);
      _mesa_hash_table_insert(remap, vs_ctx.sys_base_i, cs_vs_base_i);

      nir_variable *cs_outs[VARYING_SLOT_MAX] = {NULL};
      u_foreach_bit64(slot, needed_outputs) {
         cs_outs[slot] = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_vs_out");
         nir_store_var(&b, cs_outs[slot],
                       slot == VARYING_SLOT_POS
                          ? nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f)
                          : nir_imm_ivec4(&b, 0, 0, 0, 0),
                       0xf);
         _mesa_hash_table_insert(remap, vs_ctx.out_vars[slot], cs_outs[slot]);
      }

      nir_inline_function_impl(&b, vs_impl, NULL, remap);
      _mesa_hash_table_destroy(remap, NULL);

      vs_pos[k] = nir_load_var(&b, cs_outs[VARYING_SLOT_POS]);
      u_foreach_bit64(slot, needed_outputs) {
         vs_vary[k][slot] = nir_load_var(&b, cs_outs[slot]);
      }
   }

   nir_def *px = NULL, *py = NULL;
   nir_def *raw_x = NULL, *raw_y = NULL;
   nir_def *px_f = NULL, *py_f = NULL;
   nir_def *tile_x = NULL, *tile_y = NULL;
   nir_variable *blk_out_q[4] = {NULL};
   nir_variable *blk_lx_var = NULL, *blk_ly_var = NULL;
   const unsigned blk_ncomps =
      block_store ? fs2cs_block_var_components(block_fmt) : 4;
   const unsigned blk_wmask = nir_component_mask(blk_ncomps);
   if (block_store) {
      nir_def *wg_id = nir_load_workgroup_id(&b);
      tile_x = nir_iadd(&b, origin_x,
                        nir_ishl_imm(&b, nir_channel(&b, wg_id, 0), 5));
      tile_y = nir_iadd(&b, origin_y,
                        nir_ishl_imm(&b, nir_channel(&b, wg_id, 1), 5));
      const struct glsl_type *vtype = fs2cs_block_var_type(block_fmt);
      nir_def *zero = nir_imm_zero(&b, blk_ncomps, 32);
      for (unsigned q = 0; q < 4; ++q) {
         blk_out_q[q] =
            nir_local_variable_create(b.impl, vtype, "fs2cs_blk_out_q");
         nir_store_var(&b, blk_out_q[q], zero, blk_wmask);
      }
      blk_lx_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "fs2cs_blk_lx");
      blk_ly_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "fs2cs_blk_ly");
      nir_store_var(&b, blk_lx_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, blk_ly_var, nir_imm_int(&b, 0), 1);
   } else {
      emit_fs2cs_quad_coords(&b, wg_sz, origin_x, origin_y, &px, &py);

      /* nir_lower_wpos_center already adds the sample position in the FS.
       * Supply the integer pixel as a float to load_frag_coord, but evaluate
       * coverage, depth and interpolation at the pixel center.
       */
      raw_x = nir_i2f32(&b, px);
      raw_y = nir_i2f32(&b, py);
      px_f = nir_fadd_imm(&b, raw_x, 0.5f);
      py_f = nir_fadd_imm(&b, raw_y, 0.5f);
   }

   /* Assemble 1 or 2 triangles according to Vulkan topology & provoking rules. */
   unsigned t0_v[3] = {0, 1, 2};
   unsigned t0_pf = 0, t0_pl = 2;
   unsigned t1_v[3] = {0, 0, 0};
   unsigned t1_pf = 0, t1_pl = 0;
   bool has_tri1 = false;

   if (key->topology == HK_FS2CS_TOPO_TRI_FAN) {
      t0_pf = 1;
      t0_pl = 2;
      if (num_verts == 4) {
         has_tri1 = true;
         t1_v[0] = 0;
         t1_v[1] = 2;
         t1_v[2] = 3;
         t1_pf = 2;
         t1_pl = 3;
      }
   } else if (key->topology == HK_FS2CS_TOPO_TRI_STRIP) {
      t0_pf = 0;
      t0_pl = 2;
      if (num_verts == 4) {
         has_tri1 = true;
         /* Odd triangle in a Vulkan strip reverses (v1, v2) -> (v2, v1, v3). */
         t1_v[0] = 2;
         t1_v[1] = 1;
         t1_v[2] = 3;
         t1_pf = 1;
         t1_pl = 3;
      }
   } else { /* HK_FS2CS_TOPO_TRI_LIST */
      t0_pf = 0;
      t0_pl = 2;
      if (num_verts == 6) {
         has_tri1 = true;
         t1_v[0] = 3;
         t1_v[1] = 4;
         t1_v[2] = 5;
         t1_pf = 3;
         t1_pl = 5;
      }
   }

   /* Dispatch-uniform triangle setup & 4-corner full-cover test (hoists to CProg). */
   struct fs2cs_tri_setup t0s = emit_tri_setup(
      &b, vs_pos[t0_v[0]], vs_pos[t0_v[1]], vs_pos[t0_v[2]], vp_scale_x,
      vp_scale_y, vp_trans_x, vp_trans_y, cull_front, cull_back, front_ccw,
      z_neg1_to_1);

   struct fs2cs_tri_setup t1s = {0};
   if (has_tri1) {
      t1s = emit_tri_setup(
         &b, vs_pos[t1_v[0]], vs_pos[t1_v[1]], vs_pos[t1_v[2]], vp_scale_x,
         vp_scale_y, vp_trans_x, vp_trans_y, cull_front, cull_back, front_ccw,
         z_neg1_to_1);
   }

   nir_def *cx0 = nir_fadd_imm(&b, nir_i2f32(&b, disp_x0), 0.5f);
   nir_def *cx1 = nir_fadd_imm(
      &b, nir_i2f32(&b, nir_isub(&b, disp_x1, nir_imm_int(&b, 1))), 0.5f);
   nir_def *cy0 = nir_fadd_imm(&b, nir_i2f32(&b, disp_y0), 0.5f);
   nir_def *cy1 = nir_fadd_imm(
      &b, nir_i2f32(&b, nir_isub(&b, disp_y1, nir_imm_int(&b, 1))), 0.5f);

   nir_def *clip_rect_ok = nir_iand(
      &b,
      nir_iand(&b,
               nir_iand(&b, nir_ige(&b, disp_x0, ra_x0),
                        nir_ige(&b, ra_x1, disp_x1)),
               nir_iand(&b, nir_ige(&b, disp_y0, ra_y0),
                        nir_ige(&b, ra_y1, disp_y1))),
      nir_iand(&b,
               nir_iand(&b,
                        nir_iand(&b, nir_ige(&b, disp_x0, sc_x0),
                                 nir_ige(&b, sc_x1, disp_x1)),
                        nir_iand(&b, nir_ige(&b, disp_y0, sc_y0),
                                 nir_ige(&b, sc_y1, disp_y1))),
               nir_iand(&b,
                        nir_iand(&b, nir_fge(&b, cx0, vp_min_x),
                                 nir_fge(&b, vp_max_x, cx1)),
                        nir_iand(&b, nir_fge(&b, cy0, vp_min_y),
                                 nir_fge(&b, vp_max_y, cy1)))));

   /* Pre-collapse affine varying planes for t0 (and t1 if 2-tri quad) in CProg. */
   nir_def *t0_dx[HK_FS2CS_MAX_FS_INPUTS][4];
   nir_def *t0_dy[HK_FS2CS_MAX_FS_INPUTS][4];
   nir_def *t0_cc[HK_FS2CS_MAX_FS_INPUTS][4];
   nir_def *t0_flat[HK_FS2CS_MAX_FS_INPUTS] = {NULL};
   nir_def *t1_flat[HK_FS2CS_MAX_FS_INPUTS] = {NULL};
   nir_def *plane_match_ch[HK_FS2CS_MAX_FS_INPUTS][4] = {{NULL}};
   nir_def *planes_match = nir_imm_true(&b);

   for (unsigned i = 0; i < fs_ctx.input_count; ++i) {
      unsigned slot = fs_ctx.inputs[i].location;
      enum hk_fs2cs_interp interp = fs_ctx.inputs[i].interp;
      for (unsigned ch = 0; ch < 4; ++ch)
         plane_match_ch[i][ch] = nir_imm_true(&b);
      if (interp == HK_FS2CS_INTERP_FLAT) {
         t0_flat[i] = nir_bcsel(&b, provoking_last, vs_vary[t0_pl][slot],
                                vs_vary[t0_pf][slot]);
         if (has_tri1) {
            t1_flat[i] = nir_bcsel(&b, provoking_last, vs_vary[t1_pl][slot],
                                   vs_vary[t1_pf][slot]);
            nir_def *eq4 = nir_ieq(&b, t0_flat[i], t1_flat[i]);
            for (unsigned ch = 0; ch < 4; ++ch) {
               plane_match_ch[i][ch] = nir_channel(&b, eq4, ch);
               planes_match = nir_iand(&b, planes_match, plane_match_ch[i][ch]);
            }
         }
      } else {
         emit_affine_plane_vec4(&b, &t0s, vs_vary[t0_v[0]][slot],
                                vs_vary[t0_v[1]][slot], vs_vary[t0_v[2]][slot],
                                t0_dx[i], t0_dy[i], t0_cc[i]);
         if (has_tri1) {
            nir_def *t1_dx[4], *t1_dy[4], *t1_cc[4];
            emit_affine_plane_vec4(&b, &t1s, vs_vary[t1_v[0]][slot],
                                   vs_vary[t1_v[1]][slot],
                                   vs_vary[t1_v[2]][slot], t1_dx, t1_dy, t1_cc);
            for (unsigned ch = 0; ch < 4; ++ch) {
               plane_match_ch[i][ch] = emit_plane_close_ch(
                  &b, t0_dx[i][ch], t0_dy[i][ch], t0_cc[i][ch], t1_dx[ch],
                  t1_dy[ch], t1_cc[ch]);
               planes_match = nir_iand(&b, planes_match, plane_match_ch[i][ch]);
            }
         }
      }
   }

   nir_def *both_ok = nir_imm_false(&b);
   if (has_tri1) {
      both_ok = nir_iand(
         &b,
         nir_iand(&b, nir_inot(&b, t0s.culled), nir_inot(&b, t1s.culled)),
         nir_iand(&b, nir_iand(&b, t0s.same_w, t1s.same_w),
                  nir_iand(&b, nir_feq(&b, t0s.w[0], t1s.w[0]),
                           nir_ieq(&b, t0s.det_gt0, t1s.det_gt0))));
   }
   nir_def *affine_geom_ok =
      has_tri1 ? both_ok : nir_iand(&b, nir_inot(&b, t0s.culled), t0s.same_w);

   nir_def *eps_edge = nir_imm_float(&b, 1e-6f);
   nir_def *full_cover;
   if (!has_tri1) {
      nir_def *e0_all = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t0s.a[0], t0s.b[0], t0s.c[0], cx0, cx1, cy0,
                              cy1));
      nir_def *e1_all = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t0s.a[1], t0s.b[1], t0s.c[1], cx0, cx1, cy0,
                              cy1));
      nir_def *e2_all = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t0s.a[2], t0s.b[2], t0s.c[2], cx0, cx1, cy0,
                              cy1));
      nir_def *z_all =
         emit_tri_z_all_ok(&b, &t0s, cx0, cx1, cy0, cy1, depth_clip_disable);
      full_cover = nir_iand(
         &b,
         nir_iand(&b, nir_inot(&b, t0s.culled),
                  nir_iand(&b, t0s.same_w, clip_rect_ok)),
         nir_iand(&b, nir_iand(&b, e0_all, nir_iand(&b, e1_all, e2_all)),
                  z_all));
   } else if ((key->topology == HK_FS2CS_TOPO_TRI_STRIP ||
               key->topology == HK_FS2CS_TOPO_TRI_FAN) &&
              !fs_ctx.uses_prim_id &&
              !BITSET_TEST(fs->info.system_values_read,
                           SYSTEM_VALUE_PRIMITIVE_ID)) {
      /* For a convex 4-vert strip/fan split along a shared diagonal with
       * matching winding, every pixel inside the 4 exterior edges is covered
       * by t0 or t1. When both triangles share identical affine varying planes,
       * t0's plane is exact across the entire dispatch rectangle. */
      unsigned ext0_idx = key->topology == HK_FS2CS_TOPO_TRI_STRIP ? 1 : 0;
      nir_def *ext0 = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t0s.a[ext0_idx], t0s.b[ext0_idx],
                              t0s.c[ext0_idx], cx0, cx1, cy0, cy1));
      nir_def *ext1 = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t0s.a[2], t0s.b[2], t0s.c[2], cx0, cx1, cy0,
                              cy1));
      nir_def *ext2 = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t1s.a[0], t1s.b[0], t1s.c[0], cx0, cx1, cy0,
                              cy1));
      nir_def *ext3 = nir_flt(
         &b, eps_edge,
         emit_linear_min_rect(&b, t1s.a[1], t1s.b[1], t1s.c[1], cx0, cx1, cy0,
                              cy1));
      nir_def *z0_all =
         emit_tri_z_all_ok(&b, &t0s, cx0, cx1, cy0, cy1, depth_clip_disable);
      nir_def *z1_all =
         emit_tri_z_all_ok(&b, &t1s, cx0, cx1, cy0, cy1, depth_clip_disable);
      nir_def *z_match = nir_iand(
         &b,
         nir_fge(&b, nir_imm_float(&b, 1e-5f),
                 nir_fabs(&b, nir_fsub(&b, t0s.za, t1s.za))),
         nir_iand(
            &b,
            nir_fge(&b, nir_imm_float(&b, 1e-5f),
                    nir_fabs(&b, nir_fsub(&b, t0s.zb, t1s.zb))),
            nir_fge(&b, nir_imm_float(&b, 1e-5f),
                    nir_fabs(&b, nir_fsub(&b, t0s.zc, t1s.zc)))));
      full_cover = nir_iand(
         &b,
         nir_iand(&b, both_ok, nir_iand(&b, clip_rect_ok, planes_match)),
         nir_iand(&b, nir_iand(&b, nir_iand(&b, ext0, ext1),
                               nir_iand(&b, ext2, ext3)),
                  nir_iand(&b, nir_iand(&b, z0_all, z1_all), z_match)));
   } else {
      full_cover = nir_imm_false(&b);
   }

   nir_function_impl *fs_impl = nir_shader_get_entrypoint(fs);
   const bool fs_has_derivs = fs_uses_implicit_derivs(fs);

   /* Split cleanly on dispatch-uniform full_cover for BOTH 1-tri and 2-tri:
    * - Fast branch (full_cover): ZERO per-pixel raster/clip ops, strictly affine
    *   varying planes (2 FMAs/ch) with zero phis so ALL 2D textures lower to
    *   fast uniform txl even when VS reads gl_Position dynamically from UBO/VBO,
    *   and direct global_invocation_id.xy when no shuffle_xor remains.
    * - Slow branch (!full_cover): exact general homogeneous rasterizer. */
   nir_def *px_fast = NULL, *py_fast = NULL;
   nir_def *lx_fast = NULL, *ly_fast = NULL;
   nir_def *px_f_fast = NULL, *py_f_fast = NULL;
   nir_def *raw_x_fast = NULL, *raw_y_fast = NULL;
   nir_if *full_cover_if = nir_push_if(&b, full_cover);
   {
      nir_variable *fast_q_var = NULL;
      nir_loop *fast_loop = NULL;
      if (block_store) {
         emit_fs2cs_local_quad_coords(&b, 16u, &lx_fast, &ly_fast);
         nir_store_var(&b, blk_lx_var, lx_fast, 1);
         nir_store_var(&b, blk_ly_var, ly_fast, 1);
         fast_q_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "fs2cs_fast_q");
         nir_store_var(&b, fast_q_var, nir_imm_int(&b, 0), 1);
         fast_loop = nir_push_loop(&b);
         nir_def *q = nir_load_var(&b, fast_q_var);
         nir_push_if(&b, nir_uge_imm(&b, q, 4));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *qx = nir_ishl_imm(&b, nir_iand_imm(&b, q, 1), 4);
         nir_def *qy = nir_ishl_imm(&b, nir_iand_imm(&b, q, 2), 3);
         px_fast = nir_iadd(&b, tile_x, nir_iadd(&b, lx_fast, qx));
         py_fast = nir_iadd(&b, tile_y, nir_iadd(&b, ly_fast, qy));
      } else {
         emit_fs2cs_quad_coords(&b, wg_sz, origin_x, origin_y, &px_fast,
                                &py_fast);
      }
      raw_x_fast = nir_i2f32(&b, px_fast);
      raw_y_fast = nir_i2f32(&b, py_fast);
      px_f_fast = nir_fadd_imm(&b, raw_x_fast, 0.5f);
      py_f_fast = nir_fadd_imm(&b, raw_y_fast, 0.5f);

      nir_def *in_disp = nir_iand(
         &b,
         nir_iand(&b, nir_ige(&b, px_fast, disp_x0),
                  nir_ilt(&b, px_fast, disp_x1)),
         nir_iand(&b, nir_ige(&b, py_fast, disp_y0),
                  nir_ilt(&b, py_fast, disp_y1)));

      struct hash_table *fs_remap = _mesa_pointer_hash_table_create(cs);
      nir_variable *cs_frag_coord = nir_variable_create(
         cs, nir_var_shader_temp, glsl_vec4_type(), "cs_frag_coord_fast");
      nir_variable *cs_front_facing = nir_variable_create(
         cs, nir_var_shader_temp, glsl_uint_type(), "cs_front_facing_fast");
      nir_variable *cs_prim_id = nir_variable_create(
         cs, nir_var_shader_temp, glsl_uint_type(), "cs_prim_id_fast");
      nir_variable *cs_helper = nir_variable_create(
         cs, nir_var_shader_temp, glsl_uint_type(), "cs_helper_fast");
      nir_variable *cs_out_color[HK_FS2CS_MAX_RTS] = {NULL};

      nir_def *z_ndc_f =
         nir_ffma(&b, px_f_fast, t0s.za, nir_ffma(&b, py_f_fast, t0s.zb, t0s.zc));
      nir_def *z_frag_f = nir_ffma(&b, vp_z_scale, z_ndc_f, vp_z_bias);
      z_frag_f = nir_bcsel(&b, depth_clamp,
                           nir_fclamp(&b, z_frag_f, vp_min_z, vp_max_z),
                           z_frag_f);
      nir_store_var(&b, cs_frag_coord,
                    nir_vec4(&b, raw_x_fast, raw_y_fast, z_frag_f, t0s.inv_w0),
                    0xf);
      nir_store_var(&b, cs_front_facing, nir_b2i32(&b, t0s.is_front), 1);
      nir_store_var(&b, cs_prim_id, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, cs_helper, nir_b2i32(&b, nir_inot(&b, in_disp)), 1);

      _mesa_hash_table_insert(fs_remap, fs_ctx.fs_frag_coord, cs_frag_coord);
      _mesa_hash_table_insert(fs_remap, fs_ctx.fs_front_facing,
                              cs_front_facing);
      _mesa_hash_table_insert(fs_remap, fs_ctx.fs_prim_id, cs_prim_id);
      _mesa_hash_table_insert(fs_remap, fs_ctx.fs_helper, cs_helper);
      for (unsigned rt = 0; rt < key->rt_count; ++rt) {
         cs_out_color[rt] = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_out_color_fast");
         nir_store_var(&b, cs_out_color[rt], nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
         _mesa_hash_table_insert(fs_remap, fs_ctx.fs_out_color[rt],
                                 cs_out_color[rt]);
      }

      for (unsigned i = 0; i < fs_ctx.input_count; ++i) {
         nir_variable *cs_in = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_fs_in_fast");
         nir_def *val_aff =
            fs_ctx.inputs[i].interp == HK_FS2CS_INTERP_FLAT
               ? t0_flat[i]
               : eval_affine_plane_vec4(&b, t0_dx[i], t0_dy[i], t0_cc[i],
                                        px_f_fast, py_f_fast);
         nir_store_var(&b, cs_in, val_aff, 0xf);
         _mesa_hash_table_insert(fs_remap, fs_ctx.inputs[i].fs_var, cs_in);
      }

      nir_inline_function_impl(&b, fs_impl, NULL, fs_remap);
      _mesa_hash_table_destroy(fs_remap, NULL);

      nir_def *fs_colors[HK_FS2CS_MAX_RTS] = {NULL};
      for (unsigned rt = 0; rt < key->rt_count; ++rt)
         fs_colors[rt] = nir_load_var(&b, cs_out_color[rt]);

      if (block_store) {
         nir_def *in_ra_q = nir_iand(
            &b,
            nir_iand(&b, nir_ige(&b, px_fast, ra_x0),
                     nir_ilt(&b, px_fast, ra_x1)),
            nir_iand(&b, nir_ige(&b, py_fast, ra_y0),
                     nir_ilt(&b, py_fast, ra_y1)));
         nir_def *in_mip_q = nir_iand(&b, nir_ult(&b, px_fast, mip_w),
                                      nir_ult(&b, py_fast, mip_h));
         nir_def *val_q = emit_fs2cs_block_rt_val(
            &b, key, px_fast, py_fast, in_mip_q, in_ra_q, in_disp,
            load_clear_mask, clear_colors[0], fs_colors[0], blend_constants);
         nir_def *packed_q = emit_fs2cs_block_pack_val(
            &b, block_fmt, val_q,
            key->rts[0].float_rtz == HK_FS2CS_FLOAT_RTZ_F16);
         nir_def *q = nir_load_var(&b, fast_q_var);
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *sel = nir_bcsel(&b, nir_ieq_imm(&b, q, k), packed_q,
                                     nir_load_var(&b, blk_out_q[k]));
            nir_store_var(&b, blk_out_q[k], sel, blk_wmask);
         }
         nir_store_var(&b, fast_q_var, nir_iadd_imm(&b, q, 1), 1);
         nir_pop_loop(&b, fast_loop);
      } else {
         emit_fs2cs_rt_stores(&b, key, px_fast, py_fast, in_disp, in_disp,
                              load_clear_mask, clear_colors, fs_colors,
                              blend_constants, true);
      }
   }
   nir_push_else(&b, NULL);
   {
      nir_variable *slow_q_var = NULL;
      nir_loop *slow_loop = NULL;
      if (block_store) {
         nir_def *lx_slow, *ly_slow;
         emit_fs2cs_local_quad_coords(&b, 16u, &lx_slow, &ly_slow);
         nir_store_var(&b, blk_lx_var, lx_slow, 1);
         nir_store_var(&b, blk_ly_var, ly_slow, 1);
         slow_q_var =
            nir_local_variable_create(b.impl, glsl_uint_type(), "fs2cs_slow_q");
         nir_store_var(&b, slow_q_var, nir_imm_int(&b, 0), 1);
         slow_loop = nir_push_loop(&b);
         nir_def *q = nir_load_var(&b, slow_q_var);
         nir_push_if(&b, nir_uge_imm(&b, q, 4));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *qx = nir_ishl_imm(&b, nir_iand_imm(&b, q, 1), 4);
         nir_def *qy = nir_ishl_imm(&b, nir_iand_imm(&b, q, 2), 3);
         px = nir_iadd(&b, tile_x, nir_iadd(&b, lx_slow, qx));
         py = nir_iadd(&b, tile_y, nir_iadd(&b, ly_slow, qy));
         raw_x = nir_i2f32(&b, px);
         raw_y = nir_i2f32(&b, py);
         px_f = nir_fadd_imm(&b, raw_x, 0.5f);
         py_f = nir_fadd_imm(&b, raw_y, 0.5f);
      }

      nir_def *in_ra = nir_iand(
         &b, nir_iand(&b, nir_ige(&b, px, ra_x0), nir_ilt(&b, px, ra_x1)),
         nir_iand(&b, nir_ige(&b, py, ra_y0), nir_ilt(&b, py, ra_y1)));
      nir_def *in_sc = nir_iand(
         &b, nir_iand(&b, nir_ige(&b, px, sc_x0), nir_ilt(&b, px, sc_x1)),
         nir_iand(&b, nir_ige(&b, py, sc_y0), nir_ilt(&b, py, sc_y1)));
      nir_def *in_vp = nir_iand(
         &b,
         nir_iand(&b, nir_fge(&b, px_f, vp_min_x), nir_fge(&b, vp_max_x, px_f)),
         nir_iand(&b, nir_fge(&b, py_f, vp_min_y), nir_fge(&b, vp_max_y, py_f)));
      nir_def *in_clip_xy = nir_iand(&b, in_ra, nir_iand(&b, in_sc, in_vp));

      struct fs2cs_tri_result t0 = emit_tri_eval_pixel(
         &b, &t0s, px_f, py_f, in_clip_xy, depth_clip_disable);

      nir_def *covered = t0.covered;
      nir_def *use_t1 = nir_imm_false(&b);
      nir_def *is_front = t0.is_front;
      nir_def *z_ndc = t0.z_ndc;
      nir_def *rhw = t0.rhw;
      nir_def *prim_id = nir_imm_int(&b, 0);

      struct fs2cs_tri_result t1 = {0};
      if (has_tri1) {
         t1 = emit_tri_eval_pixel(
            &b, &t1s, px_f, py_f, in_clip_xy, depth_clip_disable);
         use_t1 = t1.covered;
         covered = nir_ior(&b, t0.covered, t1.covered);
         is_front = nir_bcsel(&b, use_t1, t1.is_front, t0.is_front);
         z_ndc = nir_bcsel(&b, use_t1, t1.z_ndc, t0.z_ndc);
         rhw = nir_bcsel(&b, use_t1, t1.rhw, t0.rhw);
         prim_id =
            nir_bcsel(&b, use_t1, nir_imm_int(&b, 1), nir_imm_int(&b, 0));
      }

      nir_def *fs_colors[HK_FS2CS_MAX_RTS] = {NULL};

      if (has_tri1 && fs_has_derivs) {
         /* Evaluate t0 and t1 in separate subgroup-uniform passes when the FS
          * computes implicit 2x2 quad derivatives (ddx/ddy or implicit-LOD
          * texture ops). Merging t0 and t1 before shuffle_xor would mix t0's
          * plane with t1's plane across the shared diagonal and on helper lanes
          * outside t1, corrupting mipmap gradients on projected/non-planar
          * 2-triangle draws. */
         nir_variable *merged_out[HK_FS2CS_MAX_RTS] = {NULL};
         for (unsigned rt = 0; rt < key->rt_count; ++rt) {
            merged_out[rt] = nir_variable_create(
               cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_merged_out");
            nir_store_var(&b, merged_out[rt], nir_imm_ivec4(&b, 0, 0, 0, 0),
                          0xf);
         }

         for (unsigned tri = 0; tri < 2; ++tri) {
            const struct fs2cs_tri_result *tr = tri == 0 ? &t0 : &t1;
            const unsigned *tv = tri == 0 ? t0_v : t1_v;
            nir_def *any_cov = nir_vote_any(&b, 1, tr->covered);

            nir_push_if(&b, any_cov);
            {
               nir_def *z_frag_t = nir_ffma(&b, vp_z_scale, tr->z_ndc, vp_z_bias);
               z_frag_t = nir_bcsel(&b, depth_clamp,
                                    nir_fclamp(&b, z_frag_t, vp_min_z, vp_max_z),
                                    z_frag_t);
               nir_def *fc_t = nir_vec4(&b, raw_x, raw_y, z_frag_t, tr->rhw);

               struct hash_table *fs_remap = _mesa_pointer_hash_table_create(cs);
               nir_variable *cs_frag_coord = nir_variable_create(
                  cs, nir_var_shader_temp, glsl_vec4_type(), "cs_frag_coord_t");
               nir_variable *cs_front_facing = nir_variable_create(
                  cs, nir_var_shader_temp, glsl_uint_type(), "cs_front_facing_t");
               nir_variable *cs_prim_id = nir_variable_create(
                  cs, nir_var_shader_temp, glsl_uint_type(), "cs_prim_id_t");
               nir_variable *cs_helper = nir_variable_create(
                  cs, nir_var_shader_temp, glsl_uint_type(), "cs_helper_t");
               nir_variable *cs_out_color[HK_FS2CS_MAX_RTS] = {NULL};

               nir_store_var(&b, cs_frag_coord, fc_t, 0xf);
               nir_store_var(&b, cs_front_facing, nir_b2i32(&b, tr->is_front), 1);
               nir_store_var(&b, cs_prim_id, nir_imm_int(&b, tri), 1);
               nir_store_var(&b, cs_helper,
                             nir_b2i32(&b, nir_inot(&b, tr->covered)), 1);

               _mesa_hash_table_insert(fs_remap, fs_ctx.fs_frag_coord,
                                       cs_frag_coord);
               _mesa_hash_table_insert(fs_remap, fs_ctx.fs_front_facing,
                                       cs_front_facing);
               _mesa_hash_table_insert(fs_remap, fs_ctx.fs_prim_id, cs_prim_id);
               _mesa_hash_table_insert(fs_remap, fs_ctx.fs_helper, cs_helper);
               for (unsigned rt = 0; rt < key->rt_count; ++rt) {
                  cs_out_color[rt] = nir_variable_create(
                     cs, nir_var_shader_temp, glsl_uvec4_type(),
                     "cs_out_color_t");
                  nir_store_var(&b, cs_out_color[rt],
                                nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);
                  _mesa_hash_table_insert(fs_remap, fs_ctx.fs_out_color[rt],
                                          cs_out_color[rt]);
               }

               for (unsigned i = 0; i < fs_ctx.input_count; ++i) {
                  unsigned slot = fs_ctx.inputs[i].location;
                  enum hk_fs2cs_interp interp = fs_ctx.inputs[i].interp;
                  nir_def *val;
                  if (interp == HK_FS2CS_INTERP_FLAT) {
                     val = tri == 0 ? t0_flat[i] : t1_flat[i];
                  } else {
                     if (interp == HK_FS2CS_INTERP_LINEAR) {
                        val = interp_vec4(&b, vs_vary[tv[0]][slot],
                                          vs_vary[tv[1]][slot],
                                          vs_vary[tv[2]][slot], tr->ll[0],
                                          tr->ll[1], tr->ll[2]);
                     } else {
                        val = interp_vec4(&b, vs_vary[tv[0]][slot],
                                          vs_vary[tv[1]][slot],
                                          vs_vary[tv[2]][slot], tr->lp[0],
                                          tr->lp[1], tr->lp[2]);
                     }
                     nir_def *val_aff = eval_affine_plane_vec4(
                        &b, t0_dx[i], t0_dy[i], t0_cc[i], px_f, py_f);
                     nir_def *chans[4];
                     for (unsigned ch = 0; ch < 4; ++ch) {
                        nir_def *use_aff =
                           nir_iand(&b, affine_geom_ok, plane_match_ch[i][ch]);
                        chans[ch] = nir_bcsel(&b, use_aff,
                                              nir_channel(&b, val_aff, ch),
                                              nir_channel(&b, val, ch));
                     }
                     val = nir_vec(&b, chans, 4);
                  }

                  nir_variable *cs_in = nir_variable_create(
                     cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_fs_in_t");
                  nir_store_var(&b, cs_in, val, 0xf);
                  _mesa_hash_table_insert(fs_remap, fs_ctx.inputs[i].fs_var,
                                          cs_in);
               }

               nir_inline_function_impl(&b, fs_impl, NULL, fs_remap);
               _mesa_hash_table_destroy(fs_remap, NULL);

               for (unsigned rt = 0; rt < key->rt_count; ++rt) {
                  nir_def *out_t = nir_load_var(&b, cs_out_color[rt]);
                  if (tri == 0) {
                     nir_store_var(&b, merged_out[rt], out_t, 0xf);
                  } else {
                     nir_def *prev = nir_load_var(&b, merged_out[rt]);
                     nir_store_var(&b, merged_out[rt],
                                   nir_bcsel(&b, tr->covered, out_t, prev), 0xf);
                  }
               }
            }
            nir_pop_if(&b, NULL);
         }

         for (unsigned rt = 0; rt < key->rt_count; ++rt)
            fs_colors[rt] = nir_load_var(&b, merged_out[rt]);
      } else {
         nir_def *z_frag = nir_ffma(&b, vp_z_scale, z_ndc, vp_z_bias);
         z_frag = nir_bcsel(&b, depth_clamp,
                            nir_fclamp(&b, z_frag, vp_min_z, vp_max_z), z_frag);
         nir_def *frag_coord = nir_vec4(&b, raw_x, raw_y, z_frag, rhw);

         struct hash_table *fs_remap = _mesa_pointer_hash_table_create(cs);
         nir_variable *cs_frag_coord = nir_variable_create(
            cs, nir_var_shader_temp, glsl_vec4_type(), "cs_frag_coord");
         nir_variable *cs_front_facing = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uint_type(), "cs_front_facing");
         nir_variable *cs_prim_id = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uint_type(), "cs_prim_id");
         nir_variable *cs_helper = nir_variable_create(
            cs, nir_var_shader_temp, glsl_uint_type(), "cs_helper");
         nir_variable *cs_out_color[HK_FS2CS_MAX_RTS] = {NULL};

         nir_store_var(&b, cs_frag_coord, frag_coord, 0xf);
         nir_store_var(&b, cs_front_facing, nir_b2i32(&b, is_front), 1);
         nir_store_var(&b, cs_prim_id, prim_id, 1);
         nir_store_var(&b, cs_helper, nir_b2i32(&b, nir_inot(&b, covered)), 1);

         _mesa_hash_table_insert(fs_remap, fs_ctx.fs_frag_coord, cs_frag_coord);
         _mesa_hash_table_insert(fs_remap, fs_ctx.fs_front_facing,
                                 cs_front_facing);
         _mesa_hash_table_insert(fs_remap, fs_ctx.fs_prim_id, cs_prim_id);
         _mesa_hash_table_insert(fs_remap, fs_ctx.fs_helper, cs_helper);
         for (unsigned rt = 0; rt < key->rt_count; ++rt) {
            cs_out_color[rt] = nir_variable_create(
               cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_out_color");
            nir_store_var(&b, cs_out_color[rt], nir_imm_ivec4(&b, 0, 0, 0, 0),
                          0xf);
            _mesa_hash_table_insert(fs_remap, fs_ctx.fs_out_color[rt],
                                    cs_out_color[rt]);
         }

         for (unsigned i = 0; i < fs_ctx.input_count; ++i) {
            unsigned slot = fs_ctx.inputs[i].location;
            enum hk_fs2cs_interp interp = fs_ctx.inputs[i].interp;

            nir_def *val0;
            if (interp == HK_FS2CS_INTERP_FLAT) {
               val0 = t0_flat[i];
            } else if (interp == HK_FS2CS_INTERP_LINEAR) {
               val0 = interp_vec4(&b, vs_vary[t0_v[0]][slot],
                                  vs_vary[t0_v[1]][slot], vs_vary[t0_v[2]][slot],
                                  t0.ll[0], t0.ll[1], t0.ll[2]);
            } else {
               val0 = interp_vec4(&b, vs_vary[t0_v[0]][slot],
                                  vs_vary[t0_v[1]][slot], vs_vary[t0_v[2]][slot],
                                  t0.lp[0], t0.lp[1], t0.lp[2]);
            }

            nir_def *val = val0;
            if (has_tri1) {
               nir_def *val1;
               if (interp == HK_FS2CS_INTERP_FLAT) {
                  val1 = t1_flat[i];
               } else if (interp == HK_FS2CS_INTERP_LINEAR) {
                  val1 = interp_vec4(&b, vs_vary[t1_v[0]][slot],
                                     vs_vary[t1_v[1]][slot],
                                     vs_vary[t1_v[2]][slot], t1.ll[0], t1.ll[1],
                                     t1.ll[2]);
               } else {
                  val1 = interp_vec4(&b, vs_vary[t1_v[0]][slot],
                                     vs_vary[t1_v[1]][slot],
                                     vs_vary[t1_v[2]][slot], t1.lp[0], t1.lp[1],
                                     t1.lp[2]);
               }
               val = nir_bcsel(&b, use_t1, val1, val0);
            }

            if (interp != HK_FS2CS_INTERP_FLAT) {
               /* Keep per-channel interpolation bit-exact with the fast branch
                * whenever that individual varying channel forms a matching
                * affine plane, even when sibling channels packed in the same
                * varying slot (or sibling varyings) force the slow path. */
               nir_def *val_aff = eval_affine_plane_vec4(
                  &b, t0_dx[i], t0_dy[i], t0_cc[i], px_f, py_f);
               nir_def *chans[4];
               for (unsigned ch = 0; ch < 4; ++ch) {
                  nir_def *use_aff =
                     nir_iand(&b, affine_geom_ok, plane_match_ch[i][ch]);
                  chans[ch] = nir_bcsel(&b, use_aff,
                                        nir_channel(&b, val_aff, ch),
                                        nir_channel(&b, val, ch));
               }
               val = nir_vec(&b, chans, 4);
            }

            nir_variable *cs_in = nir_variable_create(
               cs, nir_var_shader_temp, glsl_uvec4_type(), "cs_fs_in");
            nir_store_var(&b, cs_in, val, 0xf);
            _mesa_hash_table_insert(fs_remap, fs_ctx.inputs[i].fs_var, cs_in);
         }

         nir_inline_function_impl(&b, fs_impl, NULL, fs_remap);
         _mesa_hash_table_destroy(fs_remap, NULL);

         for (unsigned rt = 0; rt < key->rt_count; ++rt)
            fs_colors[rt] = nir_load_var(&b, cs_out_color[rt]);
      }

      if (block_store) {
         nir_def *in_mip_q =
            nir_iand(&b, nir_ult(&b, px, mip_w), nir_ult(&b, py, mip_h));
         nir_def *val_q = emit_fs2cs_block_rt_val(
            &b, key, px, py, in_mip_q, in_ra, covered, load_clear_mask,
            clear_colors[0], fs_colors[0], blend_constants);
         nir_def *packed_q = emit_fs2cs_block_pack_val(
            &b, block_fmt, val_q,
            key->rts[0].float_rtz == HK_FS2CS_FLOAT_RTZ_F16);
         nir_def *q = nir_load_var(&b, slow_q_var);
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *sel = nir_bcsel(&b, nir_ieq_imm(&b, q, k), packed_q,
                                     nir_load_var(&b, blk_out_q[k]));
            nir_store_var(&b, blk_out_q[k], sel, blk_wmask);
         }
         nir_store_var(&b, slow_q_var, nir_iadd_imm(&b, q, 1), 1);
         nir_pop_loop(&b, slow_loop);
      } else {
         emit_fs2cs_rt_stores(&b, key, px, py, in_ra, covered, load_clear_mask,
                              clear_colors, fs_colors, blend_constants, false);
      }
   }
   nir_pop_if(&b, NULL);

   if (block_store) {
      /* Single straight-line imageblock writeout sequence so AGX3B's final
       * st_tile sets f41 (transaction release) cleanly before the workgroup
       * imageblock barrier and invocation-0 compressed IMGWBLK. */
      nir_def *tlx = nir_load_var(&b, blk_lx_var);
      nir_def *tly = nir_load_var(&b, blk_ly_var);
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *cx = nir_u2u16(&b, nir_iadd_imm(&b, tlx, (q & 1) << 4));
         nir_def *cy = nir_u2u16(&b, nir_iadd_imm(&b, tly, (q & 2) << 3));
         emit_fs2cs_block_pixel_store(&b, block_fmt,
                                      nir_load_var(&b, blk_out_q[q]),
                                      nir_vec2(&b, cx, cy));
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP);
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
      {
         nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                                  .desc_set = key->pbe_set);
         nir_bindless_image_store_block_agx(
            &b, handle, nir_imm_int(&b, 0), nir_vec2(&b, tile_x, tile_y),
            .format = fs2cs_block_imgwblk_format(block_fmt),
            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
            .explicit_coord = true);
      }
      nir_pop_if(&b, NULL);
   }

   ralloc_free(vs);
   ralloc_free(fs);

   /* Promote all shader_temp / local variables to pure SSA and fold VS/barycentric
    * constants first so uniform-gradient textures lower to fast txl instead of txd. */
   NIR_PASS(_, cs, nir_lower_global_vars_to_local);
   NIR_PASS(_, cs, nir_lower_vars_to_ssa);
   NIR_PASS(_, cs, nir_opt_copy_prop);
   NIR_PASS(_, cs, nir_opt_dce);
   for (unsigned pass = 0; pass < 3; ++pass) {
      NIR_PASS(_, cs, nir_opt_constant_folding);
      NIR_PASS(_, cs, nir_opt_algebraic);
      NIR_PASS(_, cs, nir_opt_copy_prop);
      NIR_PASS(_, cs, nir_opt_dce);
   }

   struct set *non_uniform = _mesa_pointer_set_create(NULL);
   fs2cs_collect_non_uniform_defs(cs, non_uniform);
   /* Recognize both coordinate pairs directly so the offset doesn't
    * consume a step of the affine gradient walk for interpolated inputs.
    */
   struct fs2cs_grad_ctx grad_ctx = {
      .px_f = px_f,
      .py_f = py_f,
      .px_f_alt = px_f_fast,
      .py_f_alt = py_f_fast,
      .raw_x = raw_x,
      .raw_y = raw_y,
      .raw_x_alt = raw_x_fast,
      .raw_y_alt = raw_y_fast,
      .uniforms = non_uniform,
      .has_tex_extent_spare = !key->no_tex_extent_spare,
   };
   NIR_PASS(_, cs, nir_shader_instructions_pass, lower_cs_derivs_and_tex,
            nir_metadata_control_flow, &grad_ctx);
   _mesa_set_destroy(non_uniform, NULL);

   /* If the fast branch lowered every texture/derivative cleanly (no
    * shuffle_xor inside then_list), replace (px_fast, py_fast) with direct
    * hardware global_invocation_id.xy, eliminating all 2x2 quad bit-twiddling! */
   const bool fast_uses_txd =
      fs2cs_block_list_uses_shuffle_xor(&full_cover_if->then_list);
   if (out_uses_txd)
      *out_uses_txd = fast_uses_txd;
   if (!fast_uses_txd) {
      if (block_store) {
         b.cursor = nir_before_instr(nir_def_instr(lx_fast));
         nir_def *lid2d = nir_load_local_invocation_id(&b);
         nir_def_rewrite_uses(lx_fast, nir_channel(&b, lid2d, 0));
         nir_def_rewrite_uses(ly_fast, nir_channel(&b, lid2d, 1));
      } else {
         b.cursor = nir_before_instr(nir_def_instr(px_fast));
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *fast_px = nir_iadd(&b, origin_x, nir_channel(&b, gid, 0));
         nir_def *fast_py = nir_iadd(&b, origin_y, nir_channel(&b, gid, 1));
         nir_def_rewrite_uses(px_fast, fast_px);
         nir_def_rewrite_uses(py_fast, fast_py);
      }
   }

   NIR_PASS(_, cs, nir_opt_dead_cf);

   NIR_PASS(_, cs, nir_opt_copy_prop);
   NIR_PASS(_, cs, nir_opt_algebraic);
   NIR_PASS(_, cs, nir_opt_constant_folding);
   NIR_PASS(_, cs, nir_opt_cse);
   NIR_PASS(_, cs, nir_opt_dce);
   NIR_PASS(_, cs, nir_remove_dead_variables, nir_var_all, NULL);

   nir_shader_gather_info(cs, nir_shader_get_entrypoint(cs));
   if (block_store) {
      cs->info.cs.image_block_size_per_thread_agx =
         hk_fs2cs_block_fmt_stride_B(block_fmt);
   }
   cs->info.num_textures = MAX2(cs->info.num_textures, merged_num_textures);
   cs->info.num_images = MAX2(cs->info.num_images, merged_num_images);
   nir_validate_shader(cs, "hk_nir_build_fs2cs");
   return cs;
}
