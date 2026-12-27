/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "pipe/p_defines.h"
#include "util/u_debug.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"
#include "agx_abi.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_sampler.h"
#include "hk_sampler_index.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "hk_nir_sampler_bias.h"
#include "layout/layout.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

struct lower_descriptors_ctx {
   const struct hk_descriptor_set_layout *set_layouts[HK_MAX_SETS];

   bool clamp_desc_array_bounds;
   bool sparse_buffer_residency;
   /* Unbound pages are unmapped and soft faults read them as zero, so only
    * stores and atomics consult the residency map. */
   bool sparse_soft_unmapped;
   /* With sparse_soft_unmapped: the stores whose binding the shader also
    * reads. */
   struct set *sparse_guarded_stores;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
   uint64_t sparse_ro_offset;
   unsigned descriptor_generation;
   bool border_swizzle_from_image;
   bool scaled_sampling;
   /* Whether the hardware sampler word applies the API LOD bias. */
   bool sampler_has_lod_bias;
   bool d3d_nearest_mip;
   /* Coherent image loads and stores access memory directly instead of the
    * texture cache and PBE (see image_access_needs_memory_path()). */
   bool coherent_images_in_memory;
   /* Layered stores and atomics check the M5 store window record
    * (lower_m5_store_window()). */
   bool m5_store_window;
   /* AGX3D hardware LOD queries do not support array or cube textures;
    * lower fragment array/cube nir_texop_lod from derivatives and sampler
    * descriptor fields. */
   bool lower_array_cube_lod_query;
   /* Lower Gen5/Gen10 custom-border depth-compare gathers by probing raw depth
    * with clamp-to-0/clamp-to-1 and evaluating the sampler compare op against
    * the custom border directly in the shader. */
   bool gen5_shadow_gather_border;
   bool gen10_alt_border;
   bool defer_g17p_lod_bias;
   /* Hardware soft faults turn unmapped loads into zero, so uniform
    * EXT_descriptor_buffer buffer descriptors (without
    * UPDATE_UNUSED_WHILE_PENDING) can carry ACCESS_BUFFER_DESCRIPTOR_AGX for
    * speculative preamble hoisting guarded by guard_speculative_load(). */
   bool soft_fault;
   mesa_shader_stage stage;
};

static bool
storage_address_has_map(const struct lower_descriptors_ctx *ctx)
{
   return ctx->ssbo_addr_format == nir_address_format_64bit_global_32bit_offset_map ||
          ctx->ssbo_addr_format == nir_address_format_64bit_bounded_global_map;
}

static bool
storage_address_is_64bit(const struct lower_descriptors_ctx *ctx)
{
   return ctx->ssbo_addr_format == nir_address_format_64bit_global_64bit_offset ||
          ctx->ssbo_addr_format == nir_address_format_64bit_bounded_global_64bit_offset;
}

static nir_def *
storage_address(nir_builder *b, nir_def *desc,
                const struct lower_descriptors_ctx *ctx)
{
   nir_def *parts[] = {nir_channel(b, desc, 0), nir_channel(b, desc, 1),
      nir_channel(b, desc, 2), nir_imm_int(b, 0),
      ctx->sparse_buffer_residency ? nir_channel(b, desc, 3) : nir_imm_int(b, 0)};
   return nir_vec(b, parts, 5);
}

static nir_def *
storage_address_64bit(nir_builder *b, nir_def *desc, nir_def *size64,
                      const struct lower_descriptors_ctx *ctx)
{
   nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, desc, 2));
   nir_def *map_word =
      ctx->sparse_buffer_residency
         ? nir_u2u64(b, nir_channel(b, desc, 3))
         : nir_imm_int64(b, 0);
   return nir_vec4(b, base, size64, nir_imm_int64(b, 0), map_word);
}

static const struct hk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < HK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct hk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static const struct hk_descriptor_set_binding_layout *
layout_get_binding(uint32_t set, uint32_t binding, uint32_t set_layout_count,
                   struct vk_descriptor_set_layout *const *set_layouts)
{
   if (set >= MIN2(set_layout_count, HK_MAX_SETS) || set_layouts[set] == NULL)
      return NULL;

   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(set_layouts[set]);
   if (binding >= set_layout->binding_count)
      return NULL;

   const struct hk_descriptor_set_binding_layout *bl =
      &set_layout->binding[binding];
   if (bl->array_size == 0)
      return NULL;

   return bl;
}

static bool
binding_matches_resource_index(
   const struct hk_descriptor_set_binding_layout *bl,
   nir_descriptor_type desc_type)
{
   if (bl == NULL)
      return false;

   switch (desc_type) {
   case nir_descriptor_type_uniform_buffer:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         return true;
      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         return bl->stride == 1;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0;
      default:
         return false;
      }

   case nir_descriptor_type_storage_buffer:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         return true;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0 && bl->stride <= UINT8_MAX;
      default:
         return false;
      }

   case nir_descriptor_type_acceleration_structure:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0;
      default:
         return false;
      }

   default:
      return false;
   }
}

static bool
binding_matches_deref(const struct hk_descriptor_set_binding_layout *bl)
{
   if (bl == NULL || bl->stride == 0)
      return false;

   switch (bl->type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return true;
   default:
      return false;
   }
}

/* Every descriptor the shader reaches must exist in the pipeline layout with a
 * compatible binding. Vulkan makes the opposite invalid usage, but descriptor
 * lowering would dereference a missing set layout or abort on an empty or
 * mismatched binding and kill the process. */
bool
hk_nir_layout_has_descriptors(const nir_shader *nir, uint32_t set_layout_count,
                              struct vk_descriptor_set_layout *const *set_layouts)
{
   if (set_layout_count > HK_MAX_SETS ||
       (set_layout_count > 0 && set_layouts == NULL))
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
                  const struct hk_descriptor_set_binding_layout *bl =
                     layout_get_binding(nir_intrinsic_desc_set(intr),
                                        nir_intrinsic_binding(intr),
                                        set_layout_count, set_layouts);
                  if (!binding_matches_resource_index(
                         bl, nir_intrinsic_desc_type(intr)))
                     return false;
               }
            } else if (instr->type == nir_instr_type_deref) {
               const nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type != nir_deref_type_var ||
                   !(deref->var->data.mode & (nir_var_uniform | nir_var_image)))
                  continue;
               const struct glsl_type *type = glsl_without_array(deref->type);
               if (glsl_type_is_image(type) || glsl_type_is_sampler(type) ||
                   glsl_type_is_texture(type)) {
                  const struct hk_descriptor_set_binding_layout *bl =
                     layout_get_binding(deref->var->data.descriptor_set,
                                        deref->var->data.binding,
                                        set_layout_count, set_layouts);
                  if (!binding_matches_deref(bl))
                     return false;
               }
            }
         }
      }
   }
   return true;
}

static nir_def *
clamp_desc_array_index(nir_builder *b, nir_def *index, uint32_t array_size)
{
   const uint32_t max_idx = array_size > 0 ? array_size - 1 : 0;
   if (nir_def_is_const(index)) {
      return nir_imm_int(b, MIN2(nir_src_as_uint(nir_src_for_ssa(index)),
                                 max_idx));
   }
   return nir_umin(b, index, nir_imm_int(b, max_idx));
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   nir_def *addr = nir_iadd(b, nir_load_root_agx(b), nir_u2u64(b, offset));

   return load_speculatable(b, num_components, bit_size, addr, align);
}

static bool
lower_load_constant(nir_builder *b, nir_intrinsic_instr *load,
                    const struct lower_descriptors_ctx *ctx)
{
   assert(load->intrinsic == nir_intrinsic_load_constant);

   unsigned root_offset;
   switch (ctx->stage) {
   case MESA_SHADER_COMPUTE:
      root_offset = hk_root_descriptor_offset(cs.constant_data_addr);
      break;
   case MESA_SHADER_VERTEX:
      root_offset = hk_root_descriptor_offset(draw.vs_constant_data_addr);
      break;
   case MESA_SHADER_FRAGMENT:
      root_offset = hk_root_descriptor_offset(draw.fs_constant_data_addr);
      break;
   default:
      return false;
   }

   uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *constant_data =
      load_root(b, 1, 64, nir_imm_int(b, root_offset), 8);
   nir_def *offset = nir_iadd_imm(b, load->src[0].ssa, base);
   nir_def *addr = nir_iadd(b, constant_data, nir_u2u64(b, offset));
   nir_def *data = nir_load_global_constant(
      b, load->def.num_components, load->def.bit_size, addr,
      .align_mul = nir_intrinsic_align_mul(load),
      .align_offset = nir_intrinsic_align_offset(load),
      .access = ACCESS_CAN_SPECULATE);

   nir_def_rewrite_uses(&load->def, data);

   return true;
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm += ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         hk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static bool
is_uniform_desc_index(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return true;
   if (depth == 0)
      return false;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      if (intr->intrinsic == nir_intrinsic_load_push_constant)
         return is_uniform_desc_index(nir_get_scalar(intr->src[0].ssa, 0),
                                      depth - 1);
      if (intr->intrinsic == nir_intrinsic_load_preamble ||
          intr->intrinsic == nir_intrinsic_load_root_agx)
         return true;
      if (intr->intrinsic == nir_intrinsic_load_global_constant) {
         return (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) &&
                is_uniform_desc_index(nir_get_scalar(intr->src[0].ssa, 0),
                                      depth - 1);
      }
      if (intr->intrinsic == nir_intrinsic_load_global_constant_offset) {
         nir_intrinsic_instr *base = nir_src_as_intrinsic(intr->src[0]);
         if (base && base->intrinsic == nir_intrinsic_load_root_agx)
            return is_uniform_desc_index(nir_get_scalar(intr->src[1].ssa, 0),
                                         depth - 1);
      }
      return false;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_u2u16:
   case nir_op_i2i32:
   case nir_op_bcsel:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      break;
   default:
      return false;
   }

   const unsigned num_srcs = nir_op_infos[op].num_inputs;
   for (unsigned i = 0; i < num_srcs; i++) {
      if (!is_uniform_desc_index(nir_scalar_chase_alu_src(s, i), depth - 1))
         return false;
   }
   return true;
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, bool buffer_binding,
                const struct lower_descriptors_ctx *ctx)
{
   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);
   /* A mutable descriptor read as a storage buffer holds the same record as a
    * storage buffer descriptor; past it are the bytes of whatever it held
    * before. */
   const bool map_address = storage_address_has_map(ctx) &&
      (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
       binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
       (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
        num_components == 5));
   const bool ssbo_64bit = storage_address_is_64bit(ctx) &&
      (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
       binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
       (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
        num_components == 4 && bit_size == 64));
   const unsigned load_components =
      (map_address || ssbo_64bit) ? 4 : num_components;
   const unsigned load_bit_size = ssbo_64bit ? 32 : bit_size;

   if (ctx->clamp_desc_array_bounds)
      index = clamp_desc_array_index(b, index, binding_layout->array_size);

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Statically indexed non-partially-bound dynamic descriptors are valid
       * (or null with size == 0) on every path, matching static buffers below.
       */
      const bool always_valid =
         (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
          ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) &&
         nir_def_is_const(index) &&
         !(binding_layout->flags &
           (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT));

      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *root_desc_offset = nir_iadd_imm(
         b, nir_amul_imm(b, index, sizeof(struct hk_buffer_address)),
         hk_root_descriptor_offset(dynamic_buffers));

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
          ctx->ssbo_addr_format == nir_address_format_64bit_global) {
         assert(num_components == 1 && bit_size == 64);
         nir_def *desc = load_root(b, 1, 64, root_desc_offset, 16);
         if (buffer_binding || always_valid) {
            nir_intrinsic_instr *desc_intr = nir_def_as_intrinsic(desc);
            nir_intrinsic_set_access(
               desc_intr, nir_intrinsic_access(desc_intr) |
                             (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                             (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
         }
         return desc;
      }

      assert((ssbo_64bit ? num_components == 4 && bit_size == 64
                         : num_components == (map_address ? 5 : 4) &&
                              bit_size == 32));
      nir_def *desc = load_root(b, 4, 32, root_desc_offset, 16);
      if (buffer_binding || always_valid) {
         nir_intrinsic_instr *desc_intr = nir_def_as_intrinsic(desc);
         nir_intrinsic_set_access(
            desc_intr, nir_intrinsic_access(desc_intr) |
                          (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                          (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
      }

      if (ssbo_64bit) {
         nir_def *root_size_offset = nir_iadd_imm(
            b, nir_amul_imm(b, index, sizeof(uint64_t)),
            hk_root_descriptor_offset(dynamic_buffer_sizes));
         nir_def *size64 = load_root(b, 1, 64, root_size_offset, 8);
         if (buffer_binding || always_valid) {
            nir_intrinsic_instr *size_intr = nir_def_as_intrinsic(size64);
            nir_intrinsic_set_access(
               size_intr, nir_intrinsic_access(size_intr) |
                             (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                             (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
         }
         return storage_address_64bit(b, desc, size64, ctx);
      }

      if (map_address)
         return storage_address(b, desc, ctx);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
          ctx->sparse_buffer_residency &&
          (ctx->descriptor_generation == 9 || ctx->descriptor_generation == 10))
         return desc;

      /* We know a priori that the .w component (offset) is zero. */
      return nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(b, nir_load_descriptor_set_agx(b, set),
                                        binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == (map_address ? 5 : 4) && bit_size == 32);
      return nir_vec4(b, nir_unpack_64_2x32_split_x(b, base_addr),
                      nir_unpack_64_2x32_split_y(b, base_addr),
                      nir_imm_int(b, binding_size), nir_imm_int(b, 0));
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      /* Unless it may be partly bound, a statically used descriptor in a
       * bound set is valid on every path (VUID-vkCmdDraw-None-08114), so
       * G17P can hoist constant reads through it past the branches that guard
       * them, see agx_nir_opt_preamble. A descriptor buffer only has to hold
       * valid descriptors where they are dynamically used
       * (VUID-vkCmdDraw-None-08116), and a descriptor updated while the
       * command runs (UPDATE_UNUSED_WHILE_PENDING) may be read half old and
       * half new, so neither is always valid on hard-fault GPUs.
       *
       * On descriptor-generation 9/10 GPUs with agx_has_soft_fault()
       * (not strictly G17P-only), speculating a constant-offset load
       * through a uniform EXT_descriptor_buffer descriptor (without
       * UPDATE_UNUSED_WHILE_PENDING) cannot fault: guard_speculative_load()
       * redirects bound <= offset (including null descriptors) to
       * AGX_ZERO_PAGE_ADDRESS, and soft-fault hardware turns any unmapped VA
       * from an uninitialized untaken slot (or OOB tail words of a widened
       * robust load) into zero without side effects.
       */
      const bool desc_buf_only =
         (ctx->set_layouts[set]->vk.flags &
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) &&
         !(ctx->set_layouts[set]->vk.flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR);
      const bool is_std_buf_desc =
         binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
         binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      const bool is_buf_desc =
         is_std_buf_desc ||
         (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          buffer_binding);
      const bool static_set_valid =
         !desc_buf_only && nir_def_is_const(index) && is_std_buf_desc &&
         !(binding_layout->flags &
           (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT));
      const bool soft_fault_db_valid =
         ctx->soft_fault && desc_buf_only && is_buf_desc &&
         !(binding_layout->flags &
           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT) &&
         is_uniform_desc_index(nir_get_scalar(index, 0), 8);
      const bool always_valid =
         (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
          ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) &&
         (static_set_valid || soft_fault_db_valid);

      nir_def *desc;
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      desc = nir_load_global_constant_offset(
         b, load_components, load_bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = ACCESS_CAN_SPECULATE |
                   (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                   (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));

      if (ssbo_64bit) {
         assert(num_components == 4 && bit_size == 64);
         nir_def *size64;
         if (binding_layout->stride >= sizeof(struct hk_storage_buffer_address)) {
            unsigned size_align_mul = MIN2(desc_align_mul, 8);
            unsigned size_align_offset =
               (desc_align_offset +
                offsetof(struct hk_storage_buffer_address, size64)) %
               size_align_mul;
            size64 = nir_load_global_constant_offset(
               b, 1, 64, set_addr,
               nir_iadd_imm(b, desc_ubo_offset,
                            offsetof(struct hk_storage_buffer_address, size64)),
               .align_mul = size_align_mul,
               .align_offset = size_align_offset,
               .access = ACCESS_CAN_SPECULATE |
                         (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                         (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
         } else {
            size64 = nir_u2u64(b, nir_channel(b, desc, 2));
         }
         return storage_address_64bit(b, desc, size64, ctx);
      }

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          map_address)
         return storage_address(b, desc, ctx);

      if ((binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
           (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
            buffer_binding && num_components == 1 && bit_size == 64)) &&
          ctx->ssbo_addr_format == nir_address_format_64bit_global) {
         assert(num_components == 1 && bit_size == 64);
         return desc;
      }

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         assert(num_components == (map_address ? 5 : 4) && bit_size == 32);
         if (map_address)
            return storage_address(b, desc, ctx);

         if (!(binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
               ctx->sparse_buffer_residency &&
               (ctx->descriptor_generation == 9 ||
                ctx->descriptor_generation == 10))) {
            /* We know a priori that the .w component (offset) is zero. */
            desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
         }
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   /* load_descriptor tells a constant index from a dynamic one. */
   b->constant_fold_alu = true;
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);
   b->constant_fold_alu = false;

   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);

   /* A buffer descriptor is a vec4 (address, size, ...); an acceleration
    * structure is a bare 64-bit BVH address, and rq_initialize consumes it
    * as one.  Loading it as a vec4 would both read past the descriptor and
    * hand the ray-query lowering the wrong-shaped value. */
   if (desc_type == nir_descriptor_type_acceleration_structure)
      return load_descriptor(b, 1, 64, set, binding, index, 0, false, ctx);

   if (desc_type == nir_descriptor_type_storage_buffer &&
       ctx->ssbo_addr_format == nir_address_format_64bit_global)
      return load_descriptor(b, 1, 64, set, binding, index, 0, true, ctx);

   if (desc_type == nir_descriptor_type_storage_buffer &&
       storage_address_is_64bit(ctx))
      return load_descriptor(b, 4, 64, set, binding, index, 0, true, ctx);

   const unsigned components =
      desc_type == nir_descriptor_type_storage_buffer &&
      storage_address_has_map(ctx) ? 5 : 4;
   nir_def *desc =
      load_descriptor(b, components, 32, set, binding, index, 0, true, ctx);
   const bool ssbo_uses_sparse_word =
      desc_type == nir_descriptor_type_storage_buffer &&
      !storage_address_has_map(ctx) &&
      ctx->sparse_buffer_residency &&
      (ctx->descriptor_generation == 9 || ctx->descriptor_generation == 10);
   if ((desc_type == nir_descriptor_type_uniform_buffer ||
        (desc_type == nir_descriptor_type_storage_buffer &&
         !ssbo_uses_sparse_word)) &&
       !nir_scalar_is_const(nir_scalar_resolved(desc, 3))) {
      /* Every buffer descriptor (including mutable slots written as
       * VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER or VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
       * leaves the .w offset word zero unless M5 sparse residency consumes it. */
      desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }
   return desc;
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   ASSERTED const nir_descriptor_type desc_type =
      nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(b, idx_intrin, ctx);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, hk_root_descriptor_offset(member))

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = hk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root(b, load->def.num_components, load->def.bit_size,
                            offset, load->def.bit_size / 8);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, false, ctx);
}

static nir_def *
load_image_handle(nir_builder *b, const struct lower_descriptors_ctx *ctx,
                  nir_src src, unsigned offset_B)

{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, nir_src_as_deref(src), &set, &binding, &index);

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index = clamp_desc_array_index(b, index, binding_layout->array_size);

   assert(binding_layout->stride > 0);
   nir_def *desc_offs_B =
      nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_bindless_image_agx(b, desc_offs_B, .desc_set = set);
}

/*
 * On GPUs with several clusters and the AGX2 cache operations (G13 and G14
 * Pro/Max/Ultra), PBE stores and texture-path loads are not coherent between
 * clusters: with the full device-scope release/acquire barrier train, an
 * image texel written on one cluster can still read stale on another (the
 * message-passing memory-model tests fail there and pass on the
 * single-cluster G14G). Device memory accesses that are encoded coherent do
 * reach the other clusters. So coherent and volatile image loads and stores
 * (ACCESS_COHERENT also marks the accesses that MakeAvailable/MakeVisible
 * cover, see nir_lower_memory_model) access the texel in memory directly,
 * through the address computation that image atomics use. Only plain
 * 32-bit-channel and non-atomic 64-bit integer formats, whose texels are
 * their memory words, take this path; storage images are never compressed.
 * 64-bit ACCESS_ATOMIC loads and stores stay on the bindless PBE path so
 * lower_bindless_image_atomic64_load_store() and agx_nir_lower_global_atomic64()
 * serialize them through the striped spinlock table alongside 64-bit atomics.
 */
static bool
image_access_needs_memory_path(nir_intrinsic_instr *intr,
                               const struct lower_descriptors_ctx *ctx,
                               enum pipe_format *format_out)
{
   if (!ctx->coherent_images_in_memory)
      return false;

   const bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load;
   const bool is_store = intr->intrinsic == nir_intrinsic_image_deref_store;
   if (!is_load && !is_store)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (!(access & (ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;

   const unsigned bit_size =
      is_load ? intr->def.bit_size : nir_src_bit_size(intr->src[3]);
   if ((access & ACCESS_ATOMIC) && bit_size == 64)
      return false;

   switch (nir_intrinsic_image_dim(intr)) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
      break;
   default:
      return false;
   }

   enum pipe_format format = nir_intrinsic_format(intr);
   if (format == PIPE_FORMAT_NONE) {
      nir_variable *var = nir_intrinsic_get_var(intr, 0);
      if (var)
         format = var->data.image.format;
   }
   if (format == PIPE_FORMAT_NONE && bit_size == 64)
      format = PIPE_FORMAT_R64_UINT;

   switch (format) {
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
      if (bit_size != 32)
         return false;
      *format_out = format;
      return true;
   case PIPE_FORMAT_R64_SINT:
   case PIPE_FORMAT_R64_UINT:
      if (bit_size != 64)
         return false;
      *format_out = format;
      return true;
   default:
      return false;
   }
}

static nir_def *
agx3_pbe_words_blocksize_valid(nir_builder *b, nir_def *w0, nir_def *w3,
                               unsigned blocksize_B)
{
   nir_def *layout = nir_iand_imm(b, nir_ushr_imm(b, w0, 4), 0x3u);
   nir_def *channels = nir_iand_imm(b, nir_ushr_imm(b, w0, 6), 0x7fu);
   nir_def *not_extended = nir_ieq_imm(b, nir_iand_imm(b, w3, 1u << 31), 0);
   nir_def *not_interchange = nir_ine_imm(b, layout, AGX_LAYOUT_INTERCHANGE);

   nir_def *fmt_ok;
   if (blocksize_B == 4) {
      fmt_ok = nir_iand(b, nir_uge_imm(b, channels, AGX_CHANNELS_R32),
                        nir_ule_imm(b, channels, AGX_CHANNELS_R8G8B8A8));
   } else if (blocksize_B == 8) {
      fmt_ok = nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32),
                       nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16B16A16));
   } else if (blocksize_B == 16) {
      fmt_ok = nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32B32A32);
   } else {
      fmt_ok = nir_imm_false(b);
   }

   return nir_iand(b, nir_iand(b, not_extended, not_interchange), fmt_ok);
}

static nir_def *
agx3_pbe_blocksize_valid(nir_builder *b, nir_def *pbe,
                         unsigned descriptor_generation, unsigned blocksize_B)
{
   if (descriptor_generation != AGX_DESCRIPTOR_GENERATION_9 &&
       descriptor_generation != AGX_DESCRIPTOR_GENERATION_10)
      return nir_imm_true(b);

   nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
   nir_def *w0 = nir_load_global_constant(b, 1, 32, desc, .align_mul = 4);
   nir_def *w3 = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, desc, 12),
                                          .align_mul = 4);
   return agx3_pbe_words_blocksize_valid(b, w0, w3, blocksize_B);
}

static void
lower_image_load_from_memory(nir_builder *b, nir_intrinsic_instr *intr,
                             enum pipe_format format,
                             const struct lower_descriptors_ctx *ctx)
{
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const unsigned coord_comps =
      glsl_get_sampler_dim_coordinate_components(dim) + (array ? 1 : 0);
   const unsigned channels = util_format_get_nr_components(format);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);

   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   nir_def *texture = load_image_handle(b, ctx, intr->src[0], native.texture);
   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coord_comps);

   /* Out-of-bounds texels read as zero, as robust image loads do. */
   nir_def *size = nir_bindless_image_size(b, coord_comps, 32, texture,
                                           nir_imm_int(b, 0),
                                           .image_dim = dim,
                                           .image_array = array);
   nir_def *in_bounds = nir_ball(b, nir_ult(b, coord, size));
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_bindless_image_samples(b, 32, texture,
                                                    .image_dim = dim,
                                                    .image_array = array);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, intr->src[2].ssa, samples));
   }
   in_bounds = nir_iand(
      b, in_bounds,
      agx3_pbe_blocksize_valid(b, pbe, ctx->descriptor_generation,
                               util_format_get_blocksize(format)));
   if (intr->def.bit_size == 64) {
      assert(channels == 1);
      nir_def *zero = nir_imm_zero(b, intr->def.num_components, 64);

      nir_push_if(b, in_bounds);
      nir_def *address = nir_bindless_image_texel_address(
         b, 64, pbe, intr->src[1].ssa, intr->src[2].ssa, .image_dim = dim,
         .image_array = array, .format = format, .access = access);
      nir_def *val = nir_load_global(b, 1, 64, address, .align_mul = 8,
                                     .access = access & (ACCESS_COHERENT |
                                                         ACCESS_VOLATILE));
      b->shader->info.use_lowered_image_to_global = true;
      nir_def *loaded;
      if (intr->def.num_components == 1) {
         loaded = val;
      } else {
         nir_def *chans[4] = {
            val,
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 1),
         };
         loaded = nir_vec(b, chans, intr->def.num_components);
      }
      nir_pop_if(b, NULL);

      nir_def_replace(&intr->def, nir_if_phi(b, loaded, zero));
      return;
   }

   nir_def *zero = nir_imm_zero(b, channels, 32);

   nir_push_if(b, in_bounds);
   nir_def *address = nir_bindless_image_texel_address(
      b, 64, pbe, intr->src[1].ssa, intr->src[2].ssa, .image_dim = dim,
      .image_array = array, .format = format, .access = access);
   nir_def *texel = nir_load_global(b, channels, 32, address, .align_mul = 4,
                                    .access = access & (ACCESS_COHERENT |
                                                        ACCESS_VOLATILE));
   b->shader->info.use_lowered_image_to_global = true;
   nir_pop_if(b, NULL);
   texel = nir_if_phi(b, texel, zero);

   /* Missing channels read as 0, 0, 1. */
   const bool is_float =
      nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) ==
      nir_type_float;
   nir_def *chans[4];
   for (unsigned c = 0; c < 4; ++c) {
      if (c < channels)
         chans[c] = nir_channel(b, texel, c);
      else if (c == 3)
         chans[c] = is_float ? nir_imm_float(b, 1.0) : nir_imm_int(b, 1);
      else
         chans[c] = nir_imm_int(b, 0);
   }

   nir_def_replace(&intr->def,
                   nir_vec(b, chans, intr->def.num_components));
}

static void
lower_image_store_to_memory(nir_builder *b, nir_intrinsic_instr *intr,
                            enum pipe_format format,
                            const struct lower_descriptors_ctx *ctx)
{
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const unsigned coord_comps =
      glsl_get_sampler_dim_coordinate_components(dim) + (array ? 1 : 0);
   const unsigned channels = util_format_get_nr_components(format);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);

   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   nir_def *texture = load_image_handle(b, ctx, intr->src[0], native.texture);
   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coord_comps);

   /* Out-of-bounds stores are dropped, as robust image stores are. */
   nir_def *size = nir_bindless_image_size(b, coord_comps, 32, texture,
                                           nir_imm_int(b, 0),
                                           .image_dim = dim,
                                           .image_array = array);
   nir_def *in_bounds = nir_ball(b, nir_ult(b, coord, size));
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_bindless_image_samples(b, 32, texture,
                                                    .image_dim = dim,
                                                    .image_array = array);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, intr->src[2].ssa, samples));
   }
   in_bounds = nir_iand(
      b, in_bounds,
      agx3_pbe_blocksize_valid(b, pbe, ctx->descriptor_generation,
                               util_format_get_blocksize(format)));
   nir_push_if(b, in_bounds);
   nir_def *address = nir_bindless_image_texel_address(
      b, 64, pbe, intr->src[1].ssa, intr->src[2].ssa, .image_dim = dim,
      .image_array = array, .format = format, .access = access);
   nir_store_global(b, nir_trim_vector(b, intr->src[3].ssa, channels),
                    address, .align_mul = nir_src_bit_size(intr->src[3]) / 8,
                    .write_mask = BITFIELD_MASK(channels),
                    .access = access & (ACCESS_COHERENT | ACCESS_VOLATILE));
   b->shader->info.use_lowered_image_to_global = true;
   nir_pop_if(b, NULL);

   /* Later texture-path reads of the image in this invocation must see the
    * store, as after an image atomic. */
   if (!(access & ACCESS_NON_READABLE))
      nir_fence_mem_to_tex_agx(b);

   nir_instr_remove(&intr->instr);
}

/* Interleave the low 16 bits of v with zeros: bit i moves to bit 2i. */
static nir_def *
spread_bits_16(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ff);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0f);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555);
   return v;
}

/*
 * The M5 and M5 Pro (G17G, G17S) store to a layer of an array as a 3D store,
 * which addresses at most HK_M5_STORE_MAX_SLICES slices. When a storage
 * view's level needs more, its PBE is a linear window over that level of
 * every layer of the view, and the descriptor's store window record says so
 * (hk_native_descriptor.h). Layered stores check the record's layer count
 * and atomics its layer stride: at zero (every other descriptor, and the null
 * descriptor) they take the native path; otherwise they store through the
 * window at the texel's element index, or update the texel in memory. The
 * index is the tiled address arithmetic of image atomics
 * (libagx_twiddle_coordinates_gen9) plus the layer times the layer stride.
 * Texels outside the view are dropped, as the native store drops them.
 *
 * A one-layer view of a compressed image has a 2D PBE instead, which its
 * record marks (HK_M5_STORE_2D): layered stores store to it at (x, y), with
 * the same bounds check, so layers other than 0 are dropped. Its record's
 * word 0 is zero, so atomics keep the native op.
 *
 * Block stores (image_store_block_agx) are not windowed: on M5 nothing emits
 * them for an application storage view (meta copies take the tiled or
 * graphics paths), and a window PBE would take them as linear.
 */
static bool
lower_m5_store_window(nir_builder *b, nir_intrinsic_instr *intr,
                      const struct lower_descriptors_ctx *ctx)
{
   if (!ctx->m5_store_window)
      return false;

   const bool atomic_rmw = intr->intrinsic == nir_intrinsic_image_deref_atomic ||
                           intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
   const bool atomic_load64 =
      intr->intrinsic == nir_intrinsic_image_deref_load &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      intr->def.bit_size == 64;
   const bool atomic_store64 =
      intr->intrinsic == nir_intrinsic_image_deref_store &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      nir_src_bit_size(intr->src[3]) == 64;
   const bool atomic = atomic_rmw || atomic_load64 || atomic_store64;
   const bool has_result = atomic_rmw || atomic_load64;
   if (intr->intrinsic != nir_intrinsic_image_deref_store && !atomic)
      return false;

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool is_1d = dim == GLSL_SAMPLER_DIM_1D;
   if (dim != GLSL_SAMPLER_DIM_CUBE &&
       !(nir_intrinsic_image_array(intr) &&
         (is_1d || dim == GLSL_SAMPLER_DIM_2D)))
      return false;

   uint32_t set, binding;
   nir_def *unused_index;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   get_resource_deref_binding(b, deref, &set, &binding, &unused_index);
   if (get_binding_layout(set, binding, ctx)->stride <
       HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
      return false;

   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   nir_def *window = load_resource_deref_desc(
      b, 4, 32, deref, HK_M5_STORE_WINDOW_OFFSET, ctx);

   nir_def *coord = intr->src[1].ssa;
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *y = is_1d ? nir_imm_int(b, 0) : nir_channel(b, coord, 1);
   nir_def *z = nir_channel(b, coord, is_1d ? 1 : 2);

   nir_def *layer_stride_el = nir_channel(b, window, 0);
   nir_def *layers = nir_channel(b, window, 3);
   nir_def *window_result = NULL;
   nir_push_if(b, nir_ine_imm(b, atomic ? layer_stride_el : layers, 0));
   {
      nir_def *tiles = nir_channel(b, window, 1);
      nir_def *size = nir_channel(b, window, 2);
      nir_def *width = nir_iand_imm(b, size, 0xffff);
      nir_def *height = nir_ushr_imm(b, size, 16);
      nir_def *in_bounds =
         nir_iand(b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)),
                  nir_ult(b, z, layers));
      /* Window atomics bypass bindless image atomic lowering. Check the
       * linear PBE against the byte stride used for the global address.
       */
      const unsigned blocksize_B =
         atomic_rmw ? intr->def.bit_size / 8 : (atomic ? 8 : 0);
      nir_def *desc = NULL;
      if (atomic) {
         desc = load_resource_deref_desc(b, 4, 32, deref, native.pbe, ctx);
         nir_def *valid = agx3_pbe_words_blocksize_valid(
            b, nir_channel(b, desc, 0), nir_channel(b, desc, 3),
            blocksize_B);
         in_bounds = nir_iand(b, in_bounds, valid);
      }
      nir_def *zero =
         has_result ? nir_imm_zero(b, intr->def.num_components,
                                   intr->def.bit_size)
                    : NULL;

      nir_push_if(b, in_bounds);
      nir_def *tile_w = nir_ishl(b, nir_imm_int(b, 1),
                                 nir_iand_imm(b, tiles, 0xf));
      nir_def *tile_h = nir_ishl(b, nir_imm_int(b, 1),
                                 nir_ubitfield_extract_imm(b, tiles, 4, 4));
      nir_def *mask_w = nir_iadd_imm(b, tile_w, -1);
      nir_def *mask_h = nir_iadd_imm(b, tile_h, -1);
      nir_def *aligned_width =
         nir_iand(b, nir_iadd(b, width, mask_w), nir_inot(b, mask_w));
      nir_def *within =
         nir_ior(b, spread_bits_16(b, nir_iand(b, x, mask_w)),
                 nir_ishl_imm(b, spread_bits_16(b, nir_iand(b, y, mask_h)), 1));
      nir_def *index = nir_iadd(
         b, nir_imul(b, nir_iand(b, y, nir_inot(b, mask_h)), aligned_width),
         nir_iadd(b, nir_imul(b, nir_iand(b, x, nir_inot(b, mask_w)), tile_h),
                  within));
      index = nir_iadd(b, index, nir_imul(b, z, layer_stride_el));

      nir_def *in_window = NULL;
      if (atomic) {
         /* The linear PBE keeps its address >> 4 in the low 40 bits of its
          * second 64-bit word (agx_pbe_agx3_2d_pack()). */
         nir_def *pbe_word1 = nir_pack_64_2x32_split(
            b, nir_channel(b, desc, 2), nir_channel(b, desc, 3));
         nir_def *base = nir_ishl_imm(
            b, nir_iand_imm(b, pbe_word1, UINT64_C(0xffffffffff)), 4);
         nir_def *address = nir_iadd(
            b, base, nir_imul_imm(b, nir_u2u64(b, index), blocksize_B));
         const enum gl_access_qualifier access = nir_intrinsic_access(intr);
         if (atomic_load64) {
            nir_def *val = nir_load_global(b, 1, 64, address, .align_mul = 8,
                                           .access = access);
            if (intr->def.num_components == 1) {
               in_window = val;
            } else {
               nir_def *chans[4] = {
                  val,
                  nir_imm_int64(b, 0),
                  nir_imm_int64(b, 0),
                  nir_imm_int64(b, 1),
               };
               in_window = nir_vec(b, chans, intr->def.num_components);
            }
            b->shader->info.use_lowered_image_to_global = true;
         } else if (atomic_store64) {
            nir_store_global(b, nir_channel(b, intr->src[3].ssa, 0), address,
                             .align_mul = 8, .access = access);
            b->shader->info.use_lowered_image_to_global = true;
            if (!(access & ACCESS_NON_READABLE))
               nir_fence_mem_to_tex_agx(b);
         } else {
            const unsigned bit_size = intr->def.bit_size;
            const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
            if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
               in_window = nir_global_atomic_swap(
                  b, bit_size, address, intr->src[3].ssa, intr->src[4].ssa,
                  .atomic_op = op, .access = access);
            } else {
               in_window = nir_global_atomic(b, bit_size, address,
                                             intr->src[3].ssa, .atomic_op = op,
                                             .access = access);
            }
            b->shader->info.use_lowered_image_to_global = true;
            /* Later texture-path reads of the image in this invocation must see
             * the update, as after a native image atomic (fence_image()). */
            if (!(access & ACCESS_NON_READABLE))
               nir_fence_mem_to_tex_agx(b);
         }
      } else {
         nir_def *store_2d = nir_test_mask(b, tiles, HK_M5_STORE_2D);
         nir_def *window_coord = nir_vec4(
            b,
            nir_bcsel(b, store_2d, x,
                      nir_iand_imm(b, index, HK_M5_STORE_WINDOW_WIDTH - 1)),
            nir_bcsel(b, store_2d, y,
                      nir_ushr_imm(b, index,
                                   util_logbase2(HK_M5_STORE_WINDOW_WIDTH))),
            nir_imm_int(b, 0), nir_imm_int(b, 0));
         nir_intrinsic_instr *store =
            nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
         nir_builder_instr_insert(b, &store->instr);
         nir_rewrite_image_intrinsic(store, pbe,
                                     nir_image_intrinsic_type_bindless);
         nir_src_rewrite(&store->src[1], window_coord);
         nir_intrinsic_set_image_dim(store, GLSL_SAMPLER_DIM_2D);
         nir_intrinsic_set_image_array(store, false);
      }
      nir_pop_if(b, NULL);
      if (has_result)
         window_result = nir_if_phi(b, in_window, zero);
   }
   nir_push_else(b, NULL);
   nir_intrinsic_instr *native_op =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_builder_instr_insert(b, &native_op->instr);
   nir_rewrite_image_intrinsic(native_op, pbe,
                               nir_image_intrinsic_type_bindless);
   nir_pop_if(b, NULL);

   if (has_result) {
      nir_def_replace(&intr->def,
                      nir_if_phi(b, window_result, &native_op->def));
   } else {
      nir_instr_remove(&intr->instr);
   }
   return true;
}

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (lower_m5_store_window(b, intr, ctx))
      return true;

   enum pipe_format memory_format;
   if (image_access_needs_memory_path(intr, ctx, &memory_format)) {
      if (intr->intrinsic == nir_intrinsic_image_deref_load)
         lower_image_load_from_memory(b, intr, memory_format, ctx);
      else
         lower_image_store_to_memory(b, intr, memory_format, ctx);
      return true;
   }

   /* Reads and queries use the texture descriptor; writes and atomics PBE. */
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   /* 64-bit atomic image loads lower to global memory via the PBE descriptor,
    * matching image atomics and atomic stores. */
   const bool atomic_load64 =
      intr->intrinsic == nir_intrinsic_image_deref_load &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      intr->def.bit_size == 64;
   unsigned offs;
   if (atomic_load64 ||
       (intr->intrinsic != nir_intrinsic_image_deref_load &&
        intr->intrinsic != nir_intrinsic_image_deref_sparse_load &&
        intr->intrinsic != nir_intrinsic_image_deref_size &&
        intr->intrinsic != nir_intrinsic_image_deref_samples)) {

      offs = native.pbe;
   } else {
      offs = native.texture;
   }

   nir_rewrite_image_intrinsic(intr,
                               load_image_handle(b, ctx, intr->src[0], offs),
                               nir_image_intrinsic_type_bindless);

   return true;
}

static VkQueryPipelineStatisticFlagBits
translate_pipeline_stat_bit(enum pipe_statistics_query_index pipe)
{
   switch (pipe) {
   case PIPE_STAT_QUERY_IA_VERTICES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
   case PIPE_STAT_QUERY_IA_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_VS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_C_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_C_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_PS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_HS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT;
   case PIPE_STAT_QUERY_DS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_CS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_TS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;
   case PIPE_STAT_QUERY_MS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
   default:
      UNREACHABLE("invalid statistic");
   }
}

struct lower_uvs_args {
   mesa_shader_stage sw_stage;
   unsigned nr_vbos;
   unsigned uniform_base;
};

static bool
lower_uvs_index(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_uvs_args *args = data;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_uvs_index_agx: {
      gl_varying_slot slot = nir_intrinsic_io_semantics(intrin).location;
      unsigned offset = hk_root_descriptor_offset(draw.uvs_index[slot]);
      b->cursor = nir_instr_remove(&intrin->instr);

      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_u2u16(b, val));
      return true;
   }

   case nir_intrinsic_load_shader_part_tests_zs_agx:
      return lower_sysval_to_root_table(b, intrin, draw.no_epilog_discard);

   case nir_intrinsic_load_clip_z_coeff:
      return lower_sysval_to_root_table(b, intrin, clip_z_coeff);

   case nir_intrinsic_load_api_sample_mask_agx:
      return lower_sysval_to_root_table(b, intrin, draw.api_sample_mask);

   case nir_intrinsic_load_alpha_to_coverage_agx:
      return lower_sysval_to_root_table(b, intrin, draw.alpha_to_coverage);

   case nir_intrinsic_load_sample_positions_agx:
      return lower_sysval_to_root_table(b, intrin, draw.ppp_multisamplectl);

   case nir_intrinsic_load_sample_positions_hi_agx:
      return lower_sysval_to_root_table(b, intrin, ppp_multisamplectl_hi);

   case nir_intrinsic_load_depth_never_agx:
      return lower_sysval_to_root_table(b, intrin, draw.force_never_in_shader);

   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.geometry_params);

   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_root_table(b, intrin, draw.vertex_outputs);

   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.tess_params);

   case nir_intrinsic_load_vertex_param_buffer_poly:
      if (args->sw_stage == MESA_SHADER_VERTEX) {
         b->cursor = nir_instr_remove(&intrin->instr);

         unsigned base = args->uniform_base +
                         AGX_ABI_VUNI_VERTEX_PARAMS(args->nr_vbos);
         nir_def *val = nir_load_preamble(b, 1, 64, .base = base);
         nir_def_rewrite_uses(&intrin->def, val);

         return true;
      } else {
         return lower_sysval_to_root_table(b, intrin, draw.vertex_params);
      }

   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_root_table(b, intrin, draw.rasterization_stream);

   case nir_intrinsic_load_vbo_stride_agx:
      return lower_sysval_to_root_table(
         b, intrin, draw.attrib_strides[nir_src_as_uint(intrin->src[0])]);

   case nir_intrinsic_load_is_first_fan_agx: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_is_point_agx: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 3));
      return true;
   }

   case nir_intrinsic_load_provoking_last: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_b2b32(b, nir_ieq_imm(b, val, 2)));
      return true;
   }

   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      b->cursor = nir_instr_remove(&intrin->instr);

      /* Mesh programs have no vertex uniform ABI; the draw root carries
       * the draw index of each vkCmdDrawMeshTasks* draw. */
      if ((args->sw_stage == MESA_SHADER_MESH ||
           args->sw_stage == MESA_SHADER_TASK) &&
          intrin->intrinsic == nir_intrinsic_load_draw_id) {
         unsigned offset = hk_root_descriptor_offset(mesh_draw_id);
         nir_def *val = load_root(b, 1, 32, nir_imm_int(b, offset), 4);
         nir_def_rewrite_uses(&intrin->def, nir_u2uN(b, val, intrin->def.bit_size));
         return true;
      }

      unsigned base = args->uniform_base +
                      AGX_ABI_VUNI_FIRST_VERTEX(args->nr_vbos);
      unsigned size = 32;

      if (intrin->intrinsic == nir_intrinsic_load_base_instance) {
         base = args->uniform_base +
                AGX_ABI_VUNI_BASE_INSTANCE(args->nr_vbos);
      } else if (intrin->intrinsic == nir_intrinsic_load_draw_id) {
         base = args->uniform_base + AGX_ABI_VUNI_DRAW_ID(args->nr_vbos);
         size = 16;
      }

      nir_def *val = nir_load_preamble(b, 1, size, .base = base);
      nir_def_rewrite_uses(&intrin->def,
                           nir_u2uN(b, val, intrin->def.bit_size));
      return true;
   }

   case nir_intrinsic_load_stat_query_address_poly: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned off1 = hk_root_descriptor_offset(draw.pipeline_stats);
      unsigned off2 = hk_root_descriptor_offset(draw.pipeline_stats_flags);
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats) ==
                       304 + 8 * HK_MAX_SETS,
                    "pipeline-statistics compiler oracle ABI");
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats_flags) ==
                       312 + 8 * HK_MAX_SETS,
                    "pipeline-statistics compiler oracle ABI");

      nir_def *base = load_root(b, 1, 64, nir_imm_int(b, off1), 8);
      /* Keep the VkFlags field at its native 32-bit width. Besides preserving
       * every public statistic bit, G17P has an exact live-source U32 popcount
       * form for the compact report index. A U16 load instead leaves this
       * value live across both the popcount and presence test and requires an
       * unwitnessed cached-half popcount. */
      nir_def *flags = load_root(b, 1, 32, nir_imm_int(b, off2), 4);

      unsigned query = nir_intrinsic_base(intrin);
      VkQueryPipelineStatisticFlagBits bit = translate_pipeline_stat_bit(query);

      /* Prefix sum to find the compacted offset */
      nir_def *idx = nir_bit_count(b, nir_iand_imm(b, flags, bit - 1));
      nir_def *addr = nir_iadd(
         b, base, nir_amul_imm(b, nir_u2u64(b, idx), sizeof(uint64_t)));

      /* The above returns garbage if the query isn't actually enabled, handle
       * that case.
       *
       * TODO: Optimize case where we *know* the query is present?
       */
      nir_def *present = nir_ine_imm(b, nir_iand_imm(b, flags, bit), 0);

      /* Sometimes we insert a GS internally, it should not contribute to GS
       * statistics. This is not strictly needed for Vulkan but vkd3d-proton
       * tests it and we should avoid the surprising behaviour.
       */
      if (query == PIPE_STAT_QUERY_GS_INVOCATIONS ||
          query == PIPE_STAT_QUERY_GS_PRIMITIVES) {

         unsigned api_gs_offset = hk_root_descriptor_offset(draw.api_gs);
         nir_def *api_gs =
            load_root(b, 1, 16, nir_imm_int(b, api_gs_offset), 4);

         present = nir_iand(b, present, nir_ine_imm(b, api_gs, 0));
      }

      addr = nir_bcsel(b, present, addr,
                       nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS));

      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   case nir_intrinsic_load_line_stipple_buf_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 64,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_buf)),
                   8));
      return true;

   case nir_intrinsic_load_line_stipple_params_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 32,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_params)),
                   4));
      return true;

   case nir_intrinsic_load_line_stipple_recip_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 32,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_recip)),
                   4));
      return true;

   default:
      return false;
   }
}

bool
hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage, unsigned nr_vbos,
                   unsigned uniform_base)
{
   struct lower_uvs_args args = {
      .sw_stage = sw_stage,
      .nr_vbos = nr_vbos,
      .uniform_base = uniform_base,
   };
   return nir_shader_intrinsics_pass(s, lower_uvs_index,
                                     nir_metadata_control_flow, &args);
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 const struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_constant:
      return lower_load_constant(b, intrin, ctx);

   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_view_index:
      return lower_sysval_to_root_table(b, intrin, draw.view_index);

   case nir_intrinsic_load_printf_buffer_address:
      return lower_sysval_to_root_table(b, intrin, printf_buffer_address);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
      return lower_image_intrin(b, intrin, ctx);

   case nir_intrinsic_load_image_descriptor_word_agx: {
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_storage_image_descriptor_layout native =
         hk_storage_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_texture_descriptor_word_agx: {
      /* First word of the (plane 0) texture descriptor of a sampled image. */
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_sampled_image_descriptor_layout native =
         hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_num_workgroups: {
      b->cursor = nir_instr_remove(&intrin->instr);

      /* Mesh and task shaders run under the graphics root, whose cs arm
       * overlays the draw arm: read the draw's own grid instead. With a task
       * stage this is the API task grid, which only the task stage reads. */
      if (b->shader->info.stage == MESA_SHADER_MESH ||
          b->shader->info.stage == MESA_SHADER_TASK) {
         unsigned offset = hk_root_descriptor_offset(mesh_grid_addr);
         nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 8);
         nir_def_rewrite_uses(&intrin->def, load_speculatable(b, 3, 32, ptr, 4));
         return true;
      }

      unsigned offset = hk_root_descriptor_offset(cs.group_count_addr);
      nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 4);
      nir_def *val = load_speculatable(b, 3, 32, ptr, 4);

      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx);

static nir_def *
compute_lod_lambda(nir_builder *b, nir_tex_instr *tex, nir_def *size,
                   bool fragment)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   /* nir_texop_lod coordinates never carry an array layer component. */
   const unsigned comps = tex->coord_components;
   nir_def *c = nir_f2f32(b, nir_trim_vector(b, tex->src[coord_idx].src.ssa,
                                             comps));
   nir_def *dx = fragment ? nir_ddx(b, c) : agx_nir_quad_ddx(b, c);
   nir_def *dy = fragment ? nir_ddy(b, c) : agx_nir_quad_ddy(b, c);

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *abs_p = nir_fabs(b, c);
      nir_def *abs_x = nir_channel(b, abs_p, 0);
      nir_def *abs_y = nir_channel(b, abs_p, 1);
      nir_def *abs_z = nir_channel(b, abs_p, 2);
      nir_def *cond_z = nir_fge(b, abs_z, nir_fmax(b, abs_x, abs_y));
      nir_def *cond_y = nir_fge(b, abs_y, nir_fmax(b, abs_x, abs_z));
      const unsigned yzx[3] = {1, 2, 0};
      const unsigned xzy[3] = {0, 2, 1};
      nir_def *q = nir_bcsel(b, cond_z, c,
                             nir_bcsel(b, cond_y, nir_swizzle(b, c, xzy, 3),
                                       nir_swizzle(b, c, yzx, 3)));
      nir_def *dqdx = nir_bcsel(b, cond_z, dx,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dx, xzy, 3),
                                          nir_swizzle(b, dx, yzx, 3)));
      nir_def *dqdy = nir_bcsel(b, cond_z, dy,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dy, xzy, 3),
                                          nir_swizzle(b, dy, yzx, 3)));
      nir_def *recip = nir_frcp(b, nir_channel(b, q, 2));
      nir_def *qxy = nir_trim_vector(b, q, 2);
      nir_def *fdx = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdx, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdx, 2), recip))));
      nir_def *fdy = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdy, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdy, 2), recip))));
      nir_def *m = nir_fmax(b, nir_fdot(b, fdx, fdx), nir_fdot(b, fdy, fdy));
      nir_def *l = nir_channel(b, size, 0);
      return nir_fadd_imm(
         b, nir_fmul_imm(b, nir_flog2(b, nir_fmul(b, nir_fmul(b, l, l), m)), 0.5),
         -1.0);
   }

   nir_def *s = nir_trim_vector(b, size, comps);
   nir_def *sx = nir_fmul(b, dx, s);
   nir_def *sy = nir_fmul(b, dy, s);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, sx, sx), nir_fdot(b, sy, sy));
   return nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);
}

/* The address of an entry of the sampler heap. */
static nir_def *
sampler_heap_entry(nir_builder *b, nir_def *index, unsigned element_size_B)
{
   nir_def *heap = load_root(
      b, 1, 64, nir_imm_int(b, hk_root_descriptor_offset(sampler_heap_address)),
      8);

   return nir_iadd(b, heap,
                   nir_imul_imm(b, nir_u2u64(b, index), element_size_B));
}

static bool
lower_compute_lod_query(nir_builder *b, nir_tex_instr *tex,
                        const struct lower_descriptors_ctx *ctx)
{
   /* Task and mesh shaders with a derivative group take the compute
    * derivatives (meshAndTaskShaderDerivatives). AGX3D fragment shaders
    * also use this path for array/cube LOD queries, which hardware SMP
    * does not encode. */
   const bool compute_like =
      mesa_shader_stage_uses_workgroup(b->shader->info.stage) &&
      b->shader->info.derivative_group != DERIVATIVE_GROUP_NONE;
   const bool frag_array_cube =
      b->shader->info.stage == MESA_SHADER_FRAGMENT &&
      ctx->lower_array_cube_lod_query &&
      (tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE);
   if (tex->op != nir_texop_lod ||
       (!hk_descriptor_generation_is_agx2(ctx->descriptor_generation) &&
        ctx->descriptor_generation != 9 && ctx->descriptor_generation != 10) ||
       (!compute_like && !frag_array_cube))
      return false;

   const int sampler_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (sampler_idx < 0 || coord_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   const unsigned size_comps =
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1
       : tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2) +
      (tex->is_array ? 1 : 0);
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, size_comps,
                                           nir_type_int32, false, true);
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_int32, false, false);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(size)), ctx);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(levels)), ctx);
   b->cursor = nir_before_instr(&tex->instr);

   nir_deref_instr *sampler = nir_src_as_deref(tex->src[sampler_idx].src);
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   const uint64_t plane_offset_B = plane * native.stride;

   nir_def *word, *api_bias;
   if (hk_descriptor_generation_is_agx2(ctx->descriptor_generation)) {
      api_bias = nir_f2f32(
         b, load_resource_deref_desc(b, 1, 16, sampler,
                                     plane_offset_B + native.lod_bias, ctx));
      word = load_resource_deref_desc(b, 1, 32, sampler,
                                      plane_offset_B + native.sampler, ctx);
   } else {
      /* Both Gen9 and Gen10 descriptors store the unbiased sampler indices and
       * float API bias in sw.g17p (overlapping sw.sampler), while the hardware
       * sampler state word lives in the 32-byte-per-entry native sampler heap. */
      static_assert(AGX_SAMPLER_GEN5_LENGTH <= HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE,
                    "Gen5 sampler fits in native heap slot");
      nir_def *index = load_resource_deref_desc(
         b, 1, 16, sampler, plane_offset_B + native.sampler_index, ctx);
      api_bias = load_resource_deref_desc(
         b, 1, 32, sampler,
         plane_offset_B + native.sampler +
            offsetof(struct hk_sampled_image_descriptor_sw, g17p.lod_bias),
         ctx);
      nir_def *addr =
         sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
      word = load_speculatable(b, 1, 32, addr, 8);
   }
   nir_def *min_lod =
      nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, word, 0x3ff)), 1.0 / 64.0);
   nir_def *max_lod = nir_fmul_imm(
      b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, word, 10), 0x3ff)),
      1.0 / 64.0);
   nir_def *mip_filter = nir_iand_imm(b, nir_ushr_imm(b, word, 27), 3);

   nir_def *lambda = nir_fadd(
      b, compute_lod_lambda(b, tex, nir_i2f32(b, size), frag_array_cube),
      api_bias);
   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   nir_def *nearest =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, clamped, 0.5)), -1.0);
   nir_def *level = nir_bcsel(
      b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST), nearest,
      nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR), clamped,
                nir_imm_float(b, 0.0)));
   nir_def *last = nir_i2f32(b, nir_iadd_imm(b, levels, -1));
   level = nir_fclamp(b, level, nir_imm_float(b, 0.0), last);

   /* The nearest-mip rounding bias picks the level but is not API bias. */
   if (ctx->d3d_nearest_mip) {
      lambda = nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST),
                         nir_fadd_imm(b, lambda, -HK_D3D_NEAREST_MIP_BIAS),
                         lambda);
   }

   nir_def *result = nir_bcsel(b, nir_ieq_imm(b, levels, 0),
                               nir_imm_zero(b, 2, 32),
                               nir_vec2(b, level, lambda));
   if (tex->def.bit_size != 32)
      result = nir_f2fN(b, result, tex->def.bit_size);
   nir_def_replace(&tex->def, result);
   return true;
}

/*
 * A Gen4 sampler word has no LOD-bias field, so NIR's sampler-bias lowering
 * hands a LOD query the API bias as an instruction operand. G15's native
 * query does not apply that operand correctly: a null texture reports a
 * nonzero LOD. Query without it, add the bias to the query's unclamped LOD
 * and select the accessed level from the sampler's LOD range and mip filter,
 * as lower_compute_lod_query does. A view without levels (a null descriptor)
 * reports zero.
 */
static void
lower_gen4_biased_lod_query(nir_builder *b, nir_tex_instr *tex,
                            const struct lower_descriptors_ctx *ctx)
{
   if (tex->op != nir_texop_lod || ctx->descriptor_generation != 9 ||
       ctx->sampler_has_lod_bias ||
       nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) < 0)
      return;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *bias = nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_bias));

   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_int32, false, false);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(levels)), ctx);
   b->cursor = nir_before_instr(&tex->instr);

   const int sampler_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   nir_deref_instr *sampler = nir_src_as_deref(tex->src[sampler_idx].src);
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);

   nir_def *index = load_resource_deref_desc(
      b, 1, 16, sampler, plane * native.stride + native.sampler_index, ctx);
   nir_def *addr =
      sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
   nir_def *word = load_speculatable(b, 1, 32, addr, 8);
   nir_def *min_lod =
      nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, word, 0x3ff)), 1.0 / 64.0);
   nir_def *max_lod = nir_fmul_imm(
      b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, word, 10), 0x3ff)),
      1.0 / 64.0);
   nir_def *mip_filter = nir_iand_imm(b, nir_ushr_imm(b, word, 27), 3);

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *lambda =
      nir_fadd(b, nir_f2f32(b, nir_channel(b, &tex->def, 1)), bias);
   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   nir_def *nearest =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, clamped, 0.5)), -1.0);
   nir_def *level = nir_bcsel(
      b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST), nearest,
      nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR), clamped,
                nir_imm_float(b, 0.0)));
   nir_def *last = nir_i2f32(b, nir_iadd_imm(b, levels, -1));
   level = nir_fclamp(b, level, nir_imm_float(b, 0.0), last);

   nir_def *result = nir_bcsel(b, nir_ieq_imm(b, levels, 0),
                               nir_imm_zero(b, 2, 32),
                               nir_vec2(b, level, lambda));
   if (tex->def.bit_size != 32)
      result = nir_f2fN(b, result, tex->def.bit_size);
   nir_def_rewrite_uses_after(&tex->def, result);
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex,
               const struct lower_descriptors_ctx *ctx,
               bool allow_shadow_gather_border);

static nir_tex_instr *
clone_shadow_gather_tex(nir_builder *b, nir_tex_instr *tex, bool compare)
{
   nir_tex_instr *clone =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &clone->instr);
   if (!compare) {
      nir_tex_instr_remove_src(
         clone, nir_tex_instr_src_index(clone, nir_tex_src_comparator));
      clone->is_shadow = false;
      clone->is_new_style_shadow = false;
      clone->component = 0;
      clone->def.bit_size = 32;
      clone->dest_type = nir_type_float32;
   }
   return clone;
}

/* Gen5 samplers (M5 and G18G) carry no hardware custom border colour: the API
 * sampler borders with opaque white (1.0) and the clamp-to-0 twin borders with
 * transparent black (0.0). Because Gen5 leaves depth comparison to the texture
 * instruction, two raw non-comparing gathers return bit-identical depths for
 * interior texels (including interior NaNs) and 0.0 vs 1.0 for border texels.
 * For border texels, compare Dref directly against the custom border using the
 * sampler's compare_func from its sampler heap entry, clamping both for
 * fixed-point depth formats (Texture Gen10 Type != FLOAT) per Vulkan 16.3.6. */
static bool
lower_gen5_custom_border_shadow_gather(nir_builder *b, nir_tex_instr *tex,
                                       const struct lower_descriptors_ctx *ctx)
{
   const int comparator =
      nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (comparator < 0 || tex_idx < 0 || samp_idx < 0 ||
       tex->def.num_components != 4)
      return false;

   nir_deref_instr *texture = nir_src_as_deref(tex->src[tex_idx].src);
   nir_deref_instr *sampler = nir_src_as_deref(tex->src[samp_idx].src);
   if (hk_sampler_deref_known_no_custom_border(sampler, ctx->set_layouts, NULL,
                                               HK_MAX_SETS))
      return false;
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   const uint64_t plane_offset_B = plane * native.stride;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *clamp_0 = load_resource_deref_desc(
      b, 1, 16, sampler, plane_offset_B + native.clamp_0_sampler_index, ctx);
   nir_def *has_custom = nir_ige_imm(b, clamp_0, 0);

   nir_tex_instr *ordinary_tex = clone_shadow_gather_tex(b, tex, true);
   lower_tex_impl(b, ordinary_tex, ctx, false);
   b->cursor = nir_after_instr(&ordinary_tex->instr);

   nir_push_if(b, has_custom);
   nir_def *replaced;
   {
      nir_tex_instr *raw_one = clone_shadow_gather_tex(b, tex, false);
      lower_tex_impl(b, raw_one, ctx, false);
      b->cursor = nir_after_instr(&raw_one->instr);

      nir_tex_instr *raw_zero = clone_shadow_gather_tex(b, tex, false);
      raw_zero->backend_flags |= AGX_TEXTURE_FLAG_CLAMP_TO_0;
      lower_tex_impl(b, raw_zero, ctx, false);
      b->cursor = nir_after_instr(&raw_zero->instr);

      nir_def *border = load_resource_deref_desc(
         b, 1, 32, sampler, plane_offset_B + native.border, ctx);
      nir_def *tex_word0 = load_resource_deref_desc(
         b, 1, 32, texture, plane_offset_B + native.texture, ctx);
      nir_def *tex_type = nir_iand_imm(b, nir_ushr_imm(b, tex_word0, 13), 7);
      nir_def *is_fixed = nir_ine_imm(b, tex_type, AGX_TEXTURE_TYPE_FLOAT);

      /* A Gen10 descriptor holds the unbiased sampler indices and the API LOD
       * bias where AGX2 embeds the sampler word (sw.g17p), so the compare func,
       * bits 39..41, comes from the heap entry of the published index. That
       * index is only known to be valid here, so do not speculate the load. */
      nir_def *index = load_resource_deref_desc(
         b, 1, 16, sampler, plane_offset_B + native.sampler_index, ctx);
      nir_def *entry =
         sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
      nir_def *samp_word1 = nir_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, entry, 4), .align_mul = 8,
         .align_offset = 4);
      nir_def *func = nir_iand_imm(b, nir_ushr_imm(b, samp_word1, 7), 7);

      nir_def *ref = nir_f2f32(b, tex->src[comparator].src.ssa);
      ref = nir_bcsel(b, is_fixed, nir_fsat(b, ref), ref);
      border = nir_bcsel(b, is_fixed, nir_fsat(b, border), border);

      nir_def *compared = nir_ieq_imm(b, func, AGX_COMPARE_FUNC_ALWAYS);
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_LEQUAL),
                  nir_fge(b, border, ref)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_GEQUAL),
                  nir_fge(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_LESS),
                  nir_flt(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_GREATER),
                  nir_flt(b, border, ref)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_EQUAL),
                  nir_feq(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_NOT_EQUAL),
                  nir_fneu(b, ref, border)));

      nir_def *border_val = nir_b2fN(b, compared, tex->def.bit_size);
      nir_def *is_interior = nir_ieq(b, &raw_zero->def, &raw_one->def);
      replaced = nir_bcsel(b, is_interior, &ordinary_tex->def,
                           nir_replicate(b, border_val, 4));
   }
   nir_pop_if(b, NULL);

   nir_def *result = nir_if_phi(b, replaced, &ordinary_tex->def);
   nir_def_replace(&tex->def, result);
   return true;
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex,
               const struct lower_descriptors_ctx *ctx,
               bool allow_shadow_gather_border)
{
   if (allow_shadow_gather_border && ctx->gen5_shadow_gather_border &&
       ctx->descriptor_generation == 10 && tex->is_shadow &&
       tex->op == nir_texop_tg4 &&
       lower_gen5_custom_border_shadow_gather(b, tex, ctx))
      return true;

   if (lower_compute_lod_query(b, tex, ctx))
      return true;

   lower_gen4_biased_lod_query(b, tex, ctx);

   b->cursor = nir_before_instr(&tex->instr);

   /* nir_lower_input_attachments passes the input attachment array index as
    * a texture offset, but the attachment array deref already encodes it
    * (it is part of the texture handle), so drop the offset. It also sets
    * texture_index to the attachment index; our bindful (table index) fetch
    * path and the AGX texture passes read texture_index, so reset it too.
    */
   if (tex->input_attachment_index) {
      nir_steal_tex_src(tex, nir_tex_src_texture_offset);
      tex->texture_index = 0;
   }

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   const uint64_t plane_offset_B = plane * native.stride;

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. There's no spot in the hardware descriptor,
    * plus this saves on precious sampler heap spots.
    */
   if (tex->op == nir_texop_lod_bias) {
      /* G17P carries API LOD bias in its native sampler word. Avoid a
       * redundant software load, including for dynamically indexed sets.
       * A Gen4 sampler has no such field, so the shader loads the bias. */
      if ((ctx->descriptor_generation == 9 ||
           ctx->descriptor_generation == 10) &&
          ctx->sampler_has_lod_bias &&
          !(tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)) {
         nir_def_replace(&tex->def, nir_imm_float16(b, 0.0));
         return true;
      }
      const bool combined =
         tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS;
      unsigned offs = combined
         ? native.sampler + offsetof(struct hk_sampled_image_descriptor_sw,
                                     g17p.lod_bias)
         : native.lod_bias;

      nir_def *bias = load_resource_deref_desc(
         b, 1, combined ? 32 : 16,
         nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, bias);
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      unsigned offs = tex->dest_type == nir_type_float16
                         ? native.min_lod
                         : native.min_lod_uint;

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, min);
      return true;
   }

   if (tex->op == nir_texop_has_custom_border_color_agx) {
      unsigned offs = native.clamp_0_sampler_index;

      nir_def *res = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      if (tex->backend_flags & HK_TEXTURE_FLAG_CLAMP_TO_1_ALT) {
         nir_def_replace(
            &tex->def,
            nir_ine_imm(b, nir_iand_imm(b, res, HK_BORDER_CLAMP_1_ALT_BIT), 0));
      } else {
         nir_def_replace(&tex->def, nir_ige_imm(b, res, 0));
      }
      return true;
   }

   if (tex->op == nir_texop_custom_border_color_agx) {
      unsigned offs = native.border;

      nir_def *border = load_resource_deref_desc(
         b, 4, 32, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
      nir_def *kind = NULL;
      if (ctx->descriptor_generation == 9 && ctx->scaled_sampling &&
          T == nir_type_float) {
         /* An integer border (INT_OPAQUE_*, INT_CUSTOM) sampled as float
          * names the texel value, so it is converted rather than
          * reinterpreted; on a scaled view that is before the scale
          * division below. */
         nir_def *clamp_0 = load_resource_deref_desc(
            b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
            plane_offset_B + native.clamp_0_sampler_index, ctx);
         nir_def *is_int = nir_ine_imm(
            b, nir_iand_imm(b, clamp_0, HK_BORDER_IS_INT_BIT), 0);
         nir_def *as_int = nir_u2f32(b, border);

         /* Only a scaled view has a nonzero scaled_conversion kind. Look up the
          * image independently: separate samplers have no format. */
         kind = load_resource_deref_desc(
            b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
            plane_offset_B + native.texture + 32 +
               offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion), ctx);
         as_int = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 1),
                            nir_i2f32(b, border), as_int);
         border = nir_bcsel(b, is_int, as_int, border);
      }
      if (kind && !(tex->backend_flags & AGX_TEXTURE_FLAG_BORDER_UNFILTERED)) {
         /* Scaled samples rescale the zero/one border probes as well as
          * interior texels. Divide only their interpolation coefficient. */
         nir_def *normalized = nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 3);
         nir_def *reciprocal = nir_bcsel(b,
            nir_ine_imm(b, nir_iand_imm(b, kind, 4), 0),
            nir_imm_float(b, 1.0 / 65535.0), nir_imm_float(b, 1.0 / 255.0));
         reciprocal = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, 128), 0),
                                  nir_imm_float(b, 1.0 / 1023.0), reciprocal);
         nir_def *channels[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *scaled = nir_iand(b, normalized,
               nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(3 + c)), 0));
            channels[c] = nir_fmul(b, nir_channel(b, border, c),
               nir_bcsel(b, scaled,
                  nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(8 + c)), 0),
                                nir_imm_float(b, 1.0 / 3.0), reciprocal),
                  nir_imm_float(b, 1)));
         }
         border = nir_vec(b, channels, 4);
      }
      /* See hk_border_swizzle_word(). A combined image sampler applied the
       * mapping when it was written. */
      if ((ctx->descriptor_generation == 9 || ctx->border_swizzle_from_image) &&
          texture != sampler) {
         nir_def *word = load_resource_deref_desc(
            b, 1, 32, nir_src_as_deref(nir_src_for_ssa(texture)),
            plane_offset_B + native.texture + 32 +
               offsetof(struct hk_sampled_image_descriptor_sw, border), ctx);
         nir_def *known = nir_ine_imm(b, nir_iand_imm(b, word, BITFIELD_BIT(31)), 0);
         nir_def *one = T == nir_type_float ? nir_imm_float(b, 1.0f)
                                            : nir_imm_int(b, 1);
         nir_def *channels[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *code = nir_iand_imm(b, nir_ushr_imm(b, word, 3 * c), 7);
            nir_def *value = nir_bcsel(b, nir_ieq_imm(b, code, 5), one,
                                       nir_imm_int(b, 0));
            for (unsigned i = 0; i < 4; ++i) {
               value = nir_bcsel(b, nir_ieq_imm(b, code, i),
                                 nir_channel(b, border, i), value);
            }
            channels[c] = nir_bcsel(b, known, value, nir_channel(b, border, c));
         }
         border = nir_vec(b, channels, 4);
      }

      border = nir_convert_to_bit_size(b, border, T, tex->def.bit_size);

      nir_def_replace(&tex->def, border);
      return true;
   }

   {
      unsigned offset_B = plane_offset_B + native.texture;

      nir_def *handle =
         load_image_handle(b, ctx, nir_src_for_ssa(texture), offset_B);

      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   }

   if (sampler != NULL) {
      unsigned offs = native.sampler_index;
      bool clamp_to_0 = tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0;
      const bool marked = tex->backend_flags & HK_TEXTURE_FLAG_CLAMP_TO_1_ALT;
      const bool clamp_to_1_alt = marked && !ctx->gen10_alt_border;

      if (clamp_to_0) {
         offs = native.clamp_0_sampler_index;
      } else if (clamp_to_1_alt) {
         offs = native.lod_bias;
      }

      if ((ctx->descriptor_generation == 9 ||
           ctx->descriptor_generation == 10) &&
          (tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)) {
         if (clamp_to_1_alt) {
            offs = native.min_lod;
         } else {
            offs = native.sampler +
                   (clamp_to_0
                       ? offsetof(struct hk_sampled_image_descriptor_sw,
                                  g17p.unbiased_clamp_0_sampler_index)
                       : offsetof(struct hk_sampled_image_descriptor_sw,
                                  g17p.unbiased_sampler_index));
         }
      }

      nir_def *index = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);
      if (clamp_to_0) {
         const uint32_t mask =
            (ctx->descriptor_generation == 9 || ctx->gen10_alt_border)
               ? HK_BORDER_INDEX_MASK
               : HK_BORDER_IS_INT_BIT - 1;
         index = nir_iand_imm(b, index, mask);
      }

      if (!clamp_to_0) {
         uint32_t set, binding;
         nir_def *idx;
         get_resource_deref_binding(b,
                                    nir_src_as_deref(nir_src_for_ssa(sampler)),
                                    &set, &binding, &idx);

         const struct hk_descriptor_set_binding_layout *binding_layout =
            get_binding_layout(set, binding, ctx);

         if (ctx->clamp_desc_array_bounds)
            idx = clamp_desc_array_index(b, idx, binding_layout->array_size);

         assert(binding_layout->stride > 0);
         nir_def *desc_offs_B = nir_iadd_imm(
            b, nir_amul_imm(b, idx, binding_layout->stride),
            binding_layout->offset + plane_offset_B + native.sampler);

         if (ctx->gen10_alt_border && marked &&
             binding_layout->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
            /* Combined descriptors already choose a sampler for their view.
             * The flag is in the biased field even on explicit-LOD samples. */
            nir_deref_instr *deref = nir_src_as_deref(nir_src_for_ssa(sampler));
            nir_def *flags = load_resource_deref_desc(
               b, 1, 16, deref, plane_offset_B + native.clamp_0_sampler_index, ctx);
            const unsigned alt_off =
               (tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)
                  ? native.min_lod : native.lod_bias;
            nir_def *white = load_resource_deref_desc(
               b, 1, 16, deref, plane_offset_B + alt_off, ctx);
            index = nir_hk_border_sampler_agx(b, index, flags, white);
         }

         index =
            nir_bindless_sampler_agx(b, desc_offs_B, index, .desc_set = set);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, index);
   }

   /* The HK descriptor selection is complete; do not leak private flags
    * into shared native texture-shape validation. When AGX3 hardware-bias
    * lowering is deferred to hk_lower_nir_post_tex(), keep both flags until
    * post-desc bias lowering completes and clears them. */
   if (!ctx->defer_g17p_lod_bias) {
      tex->backend_flags &=
         ~(HK_TEXTURE_FLAG_COMBINED_BIAS | HK_TEXTURE_FLAG_CLAMP_TO_1_ALT);
   }
   return true;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx)
{
   return lower_tex_impl(b, tex, ctx, true);
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   nir_def *binding_addr;
   uint32_t binding_stride;
   nir_def *dyn_size_base = nir_imm_int64(b, 0);
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      const uint32_t root_desc_addr_offset =
         hk_root_descriptor_offset(root_desc_addr);

      nir_def *root_desc_addr =
         load_root(b, 1, 64, nir_imm_int(b, root_desc_addr_offset), 8);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_iadd_imm(b,
                      nir_amul_imm(b, dynamic_buffer_start,
                                   sizeof(struct hk_buffer_address)),
                      hk_root_descriptor_offset(dynamic_buffers));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct hk_buffer_address);

      nir_def *dynamic_size_offset =
         nir_iadd_imm(b, nir_amul_imm(b, dynamic_buffer_start, sizeof(uint64_t)),
                      hk_root_descriptor_offset(dynamic_buffer_sizes));
      dyn_size_base =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_size_offset));
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride in the top 8 bits of the binding address */
   assert(binding_stride <= UINT8_MAX);
   binding_addr = nir_ior_imm(b, binding_addr, (uint64_t)binding_stride << 56);

   const uint32_t binding_size =
      MIN2((uint64_t)binding_layout->array_size * binding_stride, UINT32_MAX);
   nir_def *offset_in_binding = nir_amul_imm(b, index, binding_stride);

   nir_def *addr;
   if (storage_address_is_64bit(ctx)) {
      addr = nir_vec4(b, binding_addr, nir_imm_int64(b, binding_size),
                      nir_u2u64(b, offset_in_binding), dyn_size_base);
   } else {
      addr = nir_vec4(b, nir_unpack_64_2x32_split_x(b, binding_addr),
                      nir_unpack_64_2x32_split_y(b, binding_addr),
                      nir_imm_int(b, binding_size), offset_in_binding);

      if (storage_address_has_map(ctx)) {
         nir_def *parts[] = {nir_channel(b, addr, 0), nir_channel(b, addr, 1),
            nir_channel(b, addr, 2), nir_channel(b, addr, 3), nir_imm_int(b, 0)};
         addr = nir_vec(b, parts, 5);
      }
   }
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   nir_def *offset;
   if (storage_address_is_64bit(ctx)) {
      nir_def *stride = nir_u2u64(b, nir_ushr_imm(b, nir_channel(b, addr, 0), 56));
      offset = nir_imul(b, nir_u2u64(b, index), stride);
   } else {
      nir_def *addr_high32 = nir_channel(b, addr, 1);
      nir_def *stride = nir_ushr_imm(b, addr_high32, 24);
      offset = nir_imul(b, index, stride);
   }

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 1, 64, base, offset, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_global_64bit_offset: {
      nir_def *base = nir_channel(b, addr, 0);
      nir_def *offset = nir_channel(b, addr, 2);
      nir_def *dyn_size_base = nir_channel(b, addr, 3);
      nir_def *stride = nir_u2u32(b, nir_ushr_imm(b, base, 56));
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 4, 32, base, nir_u2u32(b, offset), .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);

      nir_def *is_dyn = nir_ine_imm(b, dyn_size_base, 0);
      nir_def *size64_base = nir_bcsel(b, is_dyn, dyn_size_base, base);
      nir_def *size64_offset = nir_bcsel(
         b, is_dyn, nir_ushr_imm(b, offset, 1),
         nir_iadd_imm(b, offset,
                      offsetof(struct hk_storage_buffer_address, size64)));
      nir_def *size64 = nir_load_global_constant_offset(
         b, 1, 64, size64_base, nir_u2u32(b, size64_offset),
         .align_mul = 8, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      nir_def *has_size64 = nir_ior(
         b, is_dyn,
         nir_ige_imm(b, stride, sizeof(struct hk_storage_buffer_address)));
      size64 = nir_bcsel(b, has_size64, size64,
                         nir_u2u64(b, nir_channel(b, desc, 2)));
      desc = storage_address_64bit(b, desc, size64, ctx);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_bounded_global_64bit_offset: {
      nir_def *base = nir_channel(b, addr, 0);
      nir_def *size = nir_channel(b, addr, 1);
      nir_def *offset = nir_channel(b, addr, 2);
      nir_def *dyn_size_base = nir_channel(b, addr, 3);
      nir_def *stride = nir_u2u32(b, nir_ushr_imm(b, base, 56));
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      nir_def *bounded_off = nir_u2u32(b, nir_umin(b, offset, size));
      nir_def *bounded_size = nir_u2u32(b, size);
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, bounded_off, bounded_size, .align_mul = 16,
         .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);

      nir_def *is_dyn = nir_ine_imm(b, dyn_size_base, 0);
      nir_def *size64_base = nir_bcsel(b, is_dyn, dyn_size_base, base);
      nir_def *size64_offset = nir_bcsel(
         b, is_dyn, nir_ushr_imm(b, offset, 1),
         nir_iadd_imm(b, offset,
                      offsetof(struct hk_storage_buffer_address, size64)));
      nir_def *size64_bound = nir_bcsel(b, is_dyn, nir_ushr_imm(b, size, 1), size);
      nir_def *bounded_s64_off =
         nir_u2u32(b, nir_umin(b, size64_offset, size64_bound));
      nir_def *bounded_s64_size = nir_u2u32(b, size64_bound);
      nir_def *size64 = nir_load_global_constant_bounded(
         b, 1, 64, size64_base, bounded_s64_off, bounded_s64_size,
         .align_mul = 8, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      nir_def *has_size64 = nir_ior(
         b, is_dyn,
         nir_ige_imm(b, stride, sizeof(struct hk_storage_buffer_address)));
      size64 = nir_bcsel(b, has_size64, size64,
                         nir_u2u64(b, nir_channel(b, desc, 2)));
      desc = storage_address_64bit(b, desc, size64, ctx);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_global_32bit_offset:
   case nir_address_format_64bit_global_32bit_offset_map: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 4, 32, base, offset, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      break;
   }

   case nir_address_format_64bit_bounded_global:
   case nir_address_format_64bit_bounded_global_map: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   if (storage_address_has_map(ctx)) {
      desc = storage_address(b, desc, ctx);
   } else if (!(ctx->sparse_buffer_residency &&
                (ctx->descriptor_generation == 9 ||
                 ctx->descriptor_generation == 10))) {
      /* We know a priori that the .w component (offset) is zero. */
      desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }
   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

static bool
is_buffer_deref_access(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_deref_block_intel:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_store_deref_block_intel:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_deref_buffer_offset:
      return true;
   default:
      return false;
   }
}

static bool
is_buffer_deref_atomic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_deref_atomic ||
          op == nir_intrinsic_deref_atomic_swap;
}

/* The (set, binding) of a storage-buffer deref before descriptor lowering,
 * or -1 if it cannot be identified. */
static int64_t
ssbo_deref_binding(nir_deref_instr *deref)
{
   while (deref && (deref->deref_type != nir_deref_type_cast ||
                    nir_src_is_deref(deref->parent))) {
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref)
      return -1;

   nir_intrinsic_instr *desc = nir_src_as_intrinsic(deref->parent);
   if (!desc || desc->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return -1;

   nir_intrinsic_instr *index = nir_src_as_intrinsic(desc->src[0]);
   while (index && index->intrinsic == nir_intrinsic_vulkan_resource_reindex)
      index = nir_src_as_intrinsic(index->src[0]);
   if (!index || index->intrinsic != nir_intrinsic_vulkan_resource_index)
      return -1;

   return ((int64_t)nir_intrinsic_desc_set(index) << 32) |
          nir_intrinsic_binding(index);
}

static bool
binding_in(const struct util_dynarray *bindings, int64_t binding)
{
   util_dynarray_foreach(bindings, int64_t, b) {
      if (*b == binding)
         return true;
   }
   return false;
}

/* A store dropped by an unmapped page stays visible in the cache to later
 * reads of the same address, so a store needs a residency guard when the
 * shader can read its binding back. Collect those stores before descriptor
 * lowering hides the binding, or with stores == NULL only report whether
 * there is one. */
static bool
collect_sparse_guarded_stores(nir_shader *nir, struct set *stores)
{
   struct util_dynarray read = UTIL_DYNARRAY_INIT;
   bool read_unknown = false;
   bool found = false;

   for (unsigned pass = 0; pass < 2; ++pass) {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               const bool load =
                  intr->intrinsic == nir_intrinsic_load_deref ||
                  intr->intrinsic == nir_intrinsic_load_deref_block_intel ||
                  intr->intrinsic == nir_intrinsic_deref_atomic ||
                  intr->intrinsic == nir_intrinsic_deref_atomic_swap;
               const bool store =
                  intr->intrinsic == nir_intrinsic_store_deref ||
                  intr->intrinsic == nir_intrinsic_store_deref_block_intel;
               if (!load && !store)
                  continue;

               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (!deref)
                  continue;

               /* A BDA load or atomic can alias any storage buffer in the
                * shader, so every SSBO store must be guarded when the shader
                * also reads through nir_var_mem_global. */
               if (pass == 0 && load && (deref->modes & nir_var_mem_global)) {
                  read_unknown = true;
                  continue;
               }

               if (!(deref->modes & nir_var_mem_ssbo))
                  continue;

               const int64_t binding = ssbo_deref_binding(deref);
               if (pass == 0 && load) {
                  if (binding < 0)
                     read_unknown = true;
                  else if (!binding_in(&read, binding))
                     util_dynarray_append(&read, binding);
               } else if (pass == 1 && store &&
                          (read_unknown || binding < 0 ||
                           binding_in(&read, binding))) {
                  found = true;
                  if (!stores)
                     goto out;
                  _mesa_set_add(stores, intr);
               }
            }
         }
      }
   }

out:
   util_dynarray_fini(&read);
   return found;
}

bool
hk_nir_has_sparse_guarded_ssbo_stores(nir_shader *nir)
{
   return collect_sparse_guarded_stores(nir, NULL);
}

/* Rebuild the derefs from root to deref on top of lowered.
 *
 * Use the parent chain, not nir_deref_path: the path leaves out casts that
 * keep the type, and such a cast can still set the pointer stride. An untyped
 * pointer is cast to a byte pointer that way (ptr_stride 0 to 1), so a
 * ptr_as_array rebuilt from the path would index with stride 0 and drop its
 * offset.
 */
static nir_deref_instr *
rebuild_buffer_deref(nir_builder *b, nir_deref_instr *lowered,
                     nir_deref_instr *root, nir_deref_instr *deref)
{
   if (deref == root)
      return lowered;

   nir_deref_instr *parent =
      rebuild_buffer_deref(b, lowered, root, nir_deref_instr_parent(deref));
   return nir_build_deref_follower(b, parent, deref);
}

static bool
lower_sparse_buffer_deref(nir_builder *b, nir_intrinsic_instr *intr,
                          void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;
   if (!is_buffer_deref_access(intr->intrinsic))
      return false;

   const bool is_load = intr->intrinsic == nir_intrinsic_load_deref ||
                        intr->intrinsic == nir_intrinsic_load_deref_block_intel;
   const bool is_store =
      intr->intrinsic == nir_intrinsic_store_deref ||
      intr->intrinsic == nir_intrinsic_store_deref_block_intel;
   if (ctx->sparse_soft_unmapped &&
       (is_load ||
        (is_store && ctx->sparse_guarded_stores &&
         !_mesa_set_search(ctx->sparse_guarded_stores, intr))))
      return false;

   nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (!leaf || !(leaf->modes & nir_var_mem_ssbo))
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, leaf, NULL);
   nir_deref_instr *root = path.path[0];
   const unsigned expected_comps =
      storage_address_is_64bit(ctx) ? 4 : (storage_address_has_map(ctx) ? 5 : 4);
   const unsigned expected_bits = storage_address_is_64bit(ctx) ? 64 : 32;
   if (root->deref_type != nir_deref_type_cast ||
       root->parent.ssa->num_components != expected_comps ||
       root->parent.ssa->bit_size != expected_bits) {
      nir_deref_path_finish(&path);
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = root->parent.ssa;
   nir_def *base =
      storage_address_is_64bit(ctx)
         ? nir_channel(b, addr, 0)
         : nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
   nir_def *resident = NULL;

   if (is_load || is_buffer_deref_atomic(intr->intrinsic) ||
       (is_store && ctx->sparse_soft_unmapped)) {
      static_assert(AIL_PAGESIZE == (1u << 14), "update shader lookup");

      nir_def *map_page =
         storage_address_is_64bit(ctx)
            ? nir_u2u32(b, nir_channel(b, addr, 3))
            : nir_channel(b, addr, storage_address_has_map(ctx) ? 4 : 3);
      nir_def *has_map = nir_ine_imm(b, map_page, 0);

      /* Ordinary buffers have no residency map. Keep their loads on the
       * direct path instead of executing the sparse address translation and
       * reading the zero page for every access. */
      nir_if *map_if = nir_push_if(b, has_map);
      nir_def *map_base =
         nir_ishl_imm(b, nir_u2u64(b, map_page), 14);
      nir_def *safe_map_base = nir_bcsel(
         b, has_map, map_base, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *resource_base = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, safe_map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               resource_base)),
         .align_mul = alignof(uint64_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *page_count = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, safe_map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               page_count)),
         .align_mul = alignof(uint32_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *cur_addr =
         storage_address_is_64bit(ctx)
            ? nir_vector_insert_imm(b, addr, nir_imm_int64(b, 0), 3)
            : (storage_address_has_map(ctx)
                  ? addr
                  : nir_vector_insert_imm(b, addr, nir_imm_int(b, 0), 3));
      for (unsigned k = 1; path.path[k]; ++k) {
         cur_addr = nir_explicit_io_address_from_deref(
            b, path.path[k], cur_addr, ctx->ssbo_addr_format);
      }
      nir_def *byte_offset =
         nir_channel(b, cur_addr, storage_address_is_64bit(ctx) ? 2 : 3);
      nir_def *rw_base = nir_iand_imm(b, base, ~ctx->sparse_ro_offset);
      nir_def *access_addr =
         nir_iadd(b, rw_base,
                  storage_address_is_64bit(ctx) ? byte_offset
                                                : nir_u2u64(b, byte_offset));
      nir_def *resource_offset = nir_isub(b, access_addr, resource_base);
      nir_def *page = nir_ushr_imm(b, resource_offset, 14);
      nir_def *page_in_range = nir_ult(b, page, nir_u2u64(b, page_count));
      nir_def *valid_map = nir_iand(b, has_map, page_in_range);
      nir_def *word = nir_ushr_imm(b, page, 5);
      nir_def *map_addr = nir_iadd_imm(
         b, nir_iadd(b, map_base,
                     nir_imul_imm(b, word, sizeof(uint32_t))),
         sizeof(struct hk_sparse_buffer_map_header));
      nir_def *safe_map_addr = nir_bcsel(
         b, valid_map, map_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *resident_word = nir_load_global_constant(
         b, 1, 32, safe_map_addr, .align_mul = sizeof(uint32_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      /* A variable MASK, not `(word >> (page & 31)) & 1`: that shape folds
       * into a one-bit ubitfield_extract whose offset never gets AGX's shift
       * mask back, so a buffer past the first bitmap word (512 KB) reads its
       * residency from the raw page number.  See the same note in
       * agx_nir_lower_texture.c's lower_sparse_buffer_texture(). */
      nir_def *resident_bit = nir_iand(
         b, resident_word,
         nir_ishl(b, nir_imm_int(b, 1),
                  nir_iand_imm(b, nir_u2u32(b, page), 31)));
      resident = nir_ior(
         b, nir_inot(b, has_map),
         nir_iand(b, page_in_range, nir_ine_imm(b, resident_bit, 0)));

      if (is_load) {
         nir_def *zero_base = nir_ior_imm(b, base, ctx->sparse_ro_offset);
         base = nir_bcsel(b, resident, base, zero_base);
      }

      nir_def *mapped_base = base;
      nir_def *mapped_resident = resident;
      nir_push_else(b, map_if);
      nir_def *direct_base =
         storage_address_is_64bit(ctx)
            ? nir_channel(b, addr, 0)
            : nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *direct_resident = nir_imm_true(b);
      nir_pop_if(b, map_if);
      base = nir_if_phi(b, mapped_base, direct_base);
      resident = nir_if_phi(b, mapped_resident, direct_resident);
   }

   nir_def *lowered_addr;
   if (storage_address_is_64bit(ctx)) {
      lowered_addr = nir_vec4(b, base, nir_channel(b, addr, 1),
                              nir_channel(b, addr, 2), nir_imm_int64(b, 0));
   } else {
      lowered_addr =
         nir_vec4(b, nir_unpack_64_2x32_split_x(b, base),
                  nir_unpack_64_2x32_split_y(b, base), nir_channel(b, addr, 2),
                  nir_imm_int(b, 0));
      if (storage_address_has_map(ctx)) {
         nir_def *parts[] = {nir_channel(b, lowered_addr, 0),
            nir_channel(b, lowered_addr, 1), nir_channel(b, lowered_addr, 2),
            nir_channel(b, addr, 3), nir_imm_int(b, 0)};
         lowered_addr = nir_vec(b, parts, 5);
      }
   }
   nir_deref_instr *lowered = nir_build_deref_cast_with_alignment(
      b, lowered_addr, root->modes, root->type, root->cast.ptr_stride,
      root->cast.align_mul, root->cast.align_offset);

   lowered = rebuild_buffer_deref(b, lowered, root, leaf);

   nir_src_rewrite(&intr->src[0], &lowered->def);
   nir_deref_path_finish(&path);

   if (is_store && resident) {
      if (ctx->sparse_guarded_stores)
         _mesa_set_remove_key(ctx->sparse_guarded_stores, intr);
      nir_if *nif = nir_push_if(b, resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      nir_pop_if(b, nif);
   }

   if (is_buffer_deref_atomic(intr->intrinsic)) {
      assert(resident != NULL);
      const bool return_value = !nir_def_is_unused(&intr->def);
      nir_def old_result;

      if (return_value) {
         old_result = intr->def;
         list_replace(&intr->def.uses, &old_result.uses);
         nir_def_init(&intr->instr, &intr->def, old_result.num_components,
                      old_result.bit_size);
      }

      nir_if *nif = nir_push_if(b, resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);

      if (return_value) {
         nir_push_else(b, nif);
         nir_def *zero =
            nir_imm_zero(b, old_result.num_components, old_result.bit_size);
         nir_pop_if(b, nif);
         nir_def *result = nir_if_phi(b, &intr->def, zero);
         result->divergent = old_result.divergent;
         nir_def_rewrite_uses(&old_result, result);
      } else {
         nir_pop_if(b, nif);
      }
   }

   return true;
}

bool
hk_desc_index_clamped(const struct vk_pipeline_robustness_state *rs)
{
   return rs->storage_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
          rs->uniform_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
          rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
}

bool
hk_nir_lower_descriptors_ex(nir_shader *nir,
                            const struct vk_pipeline_robustness_state *rs,
                            uint32_t set_layout_count,
                            struct vk_descriptor_set_layout *const *set_layouts,
                            bool sparse_buffer_residency,
                            bool sparse_soft_unmapped,
                            bool defer_sparse_ssbo,
                            bool ssbo_addr_has_map,
                            uint64_t sparse_ro_offset, bool scaled_sampling,
                            bool sampler_has_lod_bias, bool d3d_nearest_mip,
                            bool coherent_images_in_memory,
                            bool m5_store_window,
                            bool lower_array_cube_lod_query,
                            bool gen5_shadow_gather_border,
                            bool soft_fault, bool gen10_alt_border,
                            bool defer_g17p_lod_bias)
{
   struct lower_descriptors_ctx ctx = {
      .stage = nir->info.stage,
      .coherent_images_in_memory = coherent_images_in_memory,
      .m5_store_window = m5_store_window,
      .lower_array_cube_lod_query = lower_array_cube_lod_query,
      .gen5_shadow_gather_border = gen5_shadow_gather_border,
      .gen10_alt_border = gen10_alt_border,
      .defer_g17p_lod_bias = defer_g17p_lod_bias,
      .soft_fault = soft_fault,
      .scaled_sampling = scaled_sampling,
      .sampler_has_lod_bias = sampler_has_lod_bias,
      .d3d_nearest_mip = d3d_nearest_mip,
      .sparse_buffer_residency = sparse_buffer_residency,
      .sparse_soft_unmapped = sparse_soft_unmapped,
      .sparse_ro_offset = sparse_ro_offset,
      .clamp_desc_array_bounds = hk_desc_index_clamped(rs),

      .ssbo_addr_format = hk_buffer_addr_format(
         rs->storage_buffers, rs->null_storage_buffer_descriptor, false,
         rs->shader_64bit_indexing || nir->info.shader_64bit_indexing),
      .ubo_addr_format = hk_ubo_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= HK_MAX_SETS);
   for (uint32_t s = 0; set_layouts && s < MIN2(set_layout_count, HK_MAX_SETS); s++) {
      if (set_layouts[s] != NULL) {
         ctx.set_layouts[s] = vk_to_hk_descriptor_set_layout(set_layouts[s]);
         const unsigned generation =
            ctx.set_layouts[s]->descriptor_generation;
         assert(!ctx.descriptor_generation ||
                ctx.descriptor_generation == generation);
         ctx.descriptor_generation = generation;
         ctx.border_swizzle_from_image |=
            ctx.set_layouts[s]->border_swizzle_from_image;
      }
   }

   ctx.ssbo_addr_format = hk_buffer_addr_format(
      rs->storage_buffers, rs->null_storage_buffer_descriptor,
      ssbo_addr_has_map ||
      ctx.descriptor_generation == AGX_DESCRIPTOR_GENERATION_10,
      rs->shader_64bit_indexing || nir->info.shader_64bit_indexing);

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   const nir_metadata preserved =
      ctx.coherent_images_in_memory || ctx.m5_store_window ||
      ctx.gen5_shadow_gather_border
         ? nir_metadata_none : nir_metadata_control_flow;
   const bool lower_sparse =
      ctx.sparse_buffer_residency && !defer_sparse_ssbo &&
      (ctx.descriptor_generation == 9 || ctx.descriptor_generation == 10);
   bool pass_sparse_opt = false;
   if (lower_sparse && ctx.sparse_soft_unmapped) {
      /* Loads that only feed a partial store back, and dead loads, must not
       * make their binding look read. */
      pass_sparse_opt |= nir_opt_copy_prop_vars(nir);
      pass_sparse_opt |= nir_opt_dead_write_vars(nir);
      pass_sparse_opt |= nir_opt_copy_prop(nir);
      pass_sparse_opt |= nir_opt_dce(nir);
      ctx.sparse_guarded_stores = _mesa_pointer_set_create(NULL);
      collect_sparse_guarded_stores(nir, ctx.sparse_guarded_stores);
   }

   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, try_lower_descriptors_instr, preserved, &ctx);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   bool pass_sparse_buffers = false;
   if (lower_sparse) {
      pass_sparse_buffers = nir_shader_intrinsics_pass(
         nir, lower_sparse_buffer_deref, nir_metadata_none, &ctx);
   }
   if (ctx.sparse_guarded_stores)
      _mesa_set_destroy(ctx.sparse_guarded_stores, NULL);

   return pass_sparse_opt || pass_lower_descriptors || pass_lower_ssbo ||
          pass_sparse_buffers;
}

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_buffer_residency,
                         bool sparse_soft_unmapped,
                         uint64_t sparse_ro_offset, bool scaled_sampling,
                         bool sampler_has_lod_bias, bool d3d_nearest_mip,
                         bool coherent_images_in_memory,
                         bool m5_store_window,
                         bool lower_array_cube_lod_query,
                         bool gen5_shadow_gather_border)
{
   return hk_nir_lower_descriptors_ex(
      nir, rs, set_layout_count, set_layouts, sparse_buffer_residency,
      sparse_soft_unmapped, false, false, sparse_ro_offset, scaled_sampling,
      sampler_has_lod_bias, d3d_nearest_mip, coherent_images_in_memory,
      m5_store_window, lower_array_cube_lod_query,
      gen5_shadow_gather_border, false, false, false);
}

/* Insert the storage-buffer guards that hk_nir_lower_descriptors_ex() left
 * out with defer_sparse_ssbo. Each store is guarded on the page of its first
 * byte, like there; hk_lower_nir_ex() keeps deferred stores from merging
 * across a page boundary. */
bool
hk_nir_lower_sparse_ssbo_derefs(nir_shader *nir,
                                nir_address_format ssbo_addr_format,
                                bool sparse_soft_unmapped,
                                uint64_t sparse_ro_offset)
{
   struct lower_descriptors_ctx ctx = {
      .descriptor_generation = AGX_DESCRIPTOR_GENERATION_10,
      .ssbo_addr_format = ssbo_addr_format,
      .sparse_buffer_residency = true,
      .sparse_soft_unmapped = sparse_soft_unmapped,
      .sparse_ro_offset = sparse_ro_offset,
   };

   if (sparse_soft_unmapped) {
      ctx.sparse_guarded_stores = _mesa_pointer_set_create(NULL);
      collect_sparse_guarded_stores(nir, ctx.sparse_guarded_stores);
   }

   bool progress = nir_shader_intrinsics_pass(
      nir, lower_sparse_buffer_deref, nir_metadata_none, &ctx);

   if (ctx.sparse_guarded_stores)
      _mesa_set_destroy(ctx.sparse_guarded_stores, NULL);

   return progress;
}
