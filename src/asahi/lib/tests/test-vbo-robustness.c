/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_abi.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
 fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static void
fold(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

/* Evaluate the produced addresses and bounds checks with an explicit load
 * model. This tests lowering semantics; it does not execute GPU instructions
 * or establish what a real soft fault returns. */
static void
check_fetch(enum pipe_format format, unsigned components, unsigned size_B,
             unsigned vertex, bool soft_fault, bool native)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "robust vertex fetch");
   nir_def *value = nir_load_input(&b, components, 32, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = BITFIELD_MASK(components));
   struct agx_velem_key attrib = {.format = format, .stride = 4 * components};
   struct agx_robustness rs = {
      .level = AGX_ROBUSTNESS_D3D, .soft_fault = soft_fault,
   };
   uint64_t address;
   uint32_t clamp = agx_calculate_vbo_clamp(0x10005000000ull, format,
      size_B, attrib.stride, 0, &address);
   CHECK(native ? agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false) :
                  agx_nir_lower_vbo(b.shader, &attrib, rs, false));
   /* One read attribute uses a four-half pointer followed by a two-half
    * inclusive clamp. Exercise the texture and ray-query prefixes too. */
   const unsigned uniform_base = (native ? 8 : 0) + (soft_fault ? 168 : 0);
   CHECK(agx_nir_lower_non_monolithic_uniforms_at(b.shader, 1, uniform_base));
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_preamble:
            if (nir_intrinsic_base(intr) == uniform_base) {
               CHECK(intr->def.bit_size == 64);
               replacement = nir_imm_int64(&c, address);
            } else {
               CHECK(nir_intrinsic_base(intr) == uniform_base + 4);
               CHECK(intr->def.bit_size == 32);
               replacement = nir_imm_int(&c, clamp);
            }
            break;
         case nir_intrinsic_load_attrib_clamp_agx:
            replacement = nir_imm_int(&c, clamp); break;
         case nir_intrinsic_load_vbo_base_agx:
            replacement = nir_imm_int64(&c, address); break;
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex); break;
         default: break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         uint64_t offset = (uint64_t)index << (2 + nir_intrinsic_base(intr));
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *channels[4];
         for (unsigned i = 0; i < intr->def.num_components; ++i) {
            /* Emulate the zero page and the documented zero-fill soft-fault
             * contract; give live memory a unique value in every component. */
            /* This optional control deliberately violates soft-fault zero
             * fill to distinguish explicit masking from address redirection.
             * It is not a claim about the actual hardware's fault result. */
            const char *poison_env = getenv("AURORA_TEST_POISON_NATIVE_FAULT");
            if (!poison_env)
               poison_env = getenv("ASAHI_TEST_POISON_NATIVE_FAULT");
            bool poison = native && poison_env;
            bool zero = base == AGX_ZERO_PAGE_ADDRESS ||
                        (base == 0 && !poison);
            CHECK(zero || base == 0 || base == 0x10005000000ull);
            channels[i] = nir_imm_int(&c, zero ? 0 : 3 + offset + 4 * i);
         }
         nir_def_rewrite_uses(&intr->def,
            nir_vec(&c, channels, intr->def.num_components));
         nir_instr_remove(instr);
      }
   }
   fold(b.shader);
   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         bool in_bounds = (uint64_t)(vertex + 1) * attrib.stride <= size_B;
         for (unsigned i = 0; i < components; ++i)
            CHECK(nir_src_comp_as_uint(intr->src[0], i) ==
                  (in_bounds ? 3 + vertex * attrib.stride + 4 * i : 0));
         ++stores;
      }
   }
   CHECK(stores == 1);
   nir_validate_shader(b.shader, "robust fetch control");
   ralloc_free(b.shader);
}

static void
check_fetch_64(enum pipe_format format, unsigned load_comps, unsigned load_bits,
               unsigned size_B, unsigned vertex, bool soft_fault, bool native,
               bool unaligned)
{
   const unsigned format_words = util_format_get_blocksize(format) / 4;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      &agx_nir_options, "64-bit vertex fetch");
   nir_def *value = nir_load_input(&b, load_comps, load_bits, nir_imm_int(&b, 0),
      .base = 0, .dest_type = nir_type_uint32);
   nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = load_bits / 8, .write_mask = BITFIELD_MASK(load_comps));
   struct agx_velem_key attrib = {
      .format = format,
      .stride = util_format_get_blocksize(format) + (unaligned ? 1 : 0),
      .unaligned = unaligned,
   };
   struct agx_robustness rs = {
      .level = AGX_ROBUSTNESS_D3D, .soft_fault = soft_fault,
   };
   uint64_t address;
   uint32_t clamp = agx_calculate_vbo_clamp(0x10005000000ull, format,
      size_B, attrib.stride, 0, &address);
   CHECK(native ? agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false) :
                  agx_nir_lower_vbo(b.shader, &attrib, rs, false));
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *replacement = NULL;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         switch (intr->intrinsic) {
         case nir_intrinsic_load_attrib_clamp_agx:
            replacement = nir_imm_int(&c, clamp); break;
         case nir_intrinsic_load_vbo_base_agx:
            replacement = nir_imm_int64(&c, address); break;
         case nir_intrinsic_load_vertex_id:
            replacement = nir_imm_int(&c, vertex); break;
         default: break;
         }
         if (replacement) {
            nir_def_rewrite_uses(&intr->def, replacement);
            nir_instr_remove(instr);
         }
      }
   }
   fold(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_constant_agx)
            continue;
         CHECK(intr->def.bit_size == 32);
         CHECK(nir_src_is_const(intr->src[0]));
         CHECK(nir_src_is_const(intr->src[1]));
         uint64_t base = nir_src_as_uint(intr->src[0]);
         uint32_t index = nir_src_as_uint(intr->src[1]);
         bool zero = base == AGX_ZERO_PAGE_ADDRESS || base == 0;
         CHECK(zero || base == 0x10005000000ull);
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         if (unaligned) {
            CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R8_UINT);
            CHECK(intr->def.num_components == 1);
            unsigned packed =
               nir_intrinsic_base(intr) >> AGX_NIR_MEMORY_PACKED_COUNT_SHIFT;
            uint32_t val = 0;
            if (!zero) {
               unsigned bytes = packed ? packed : 1;
               for (unsigned i = 0; i < bytes; ++i)
                  val |= ((uint32_t)((3 + index + i) & 0xffu)) << (8 * i);
            }
            nir_def_rewrite_uses(&intr->def, nir_imm_int(&c, val));
         } else {
            CHECK(nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT);
            CHECK(intr->def.num_components == format_words);
            uint64_t offset = (uint64_t)index << (2 + nir_intrinsic_base(intr));
            nir_def *channels[4];
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               channels[i] = nir_imm_int(&c, zero ? 0 : 3 + offset + 4 * i);
            nir_def_rewrite_uses(&intr->def,
               nir_vec(&c, channels, intr->def.num_components));
         }
         nir_instr_remove(instr);
      }
   }
   fold(b.shader);
   unsigned stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         bool in_bounds =
            (uint64_t)vertex * attrib.stride +
               util_format_get_blocksize(format) <= size_B;
         for (unsigned i = 0; i < load_comps; ++i) {
            if (load_bits == 32) {
               uint32_t expected = 0;
               if (in_bounds && i < format_words) {
                  uint32_t off = vertex * attrib.stride + 4 * i;
                  if (unaligned) {
                     for (unsigned b_i = 0; b_i < 4; ++b_i)
                        expected |= ((uint32_t)((3 + off + b_i) & 0xffu))
                                    << (8 * b_i);
                  } else {
                     expected = 3 + off;
                  }
               }
               CHECK(nir_src_comp_as_uint(intr->src[0], i) == expected);
            } else {
               uint64_t lo = 0, hi = 0;
               if (in_bounds) {
                  uint32_t off = vertex * attrib.stride + 8 * i;
                  if (unaligned) {
                     for (unsigned b_i = 0; b_i < 4; ++b_i) {
                        lo |= ((uint64_t)((3 + off + b_i) & 0xffu)) << (8 * b_i);
                        hi |= ((uint64_t)((3 + off + 4 + b_i) & 0xffu))
                              << (8 * b_i);
                     }
                  } else {
                     lo = 3 + off;
                     hi = 3 + off + 4;
                  }
               }
               CHECK(nir_src_comp_as_uint(intr->src[0], i) == (lo | (hi << 32)));
            }
         }
         ++stores;
      }
   }
   CHECK(stores == 1);
   nir_validate_shader(b.shader, "64-bit fetch control");
   ralloc_free(b.shader);
}

/* Verify OOB alpha=1.0 for 3-component normalized/packed/float formats and
 * alpha=0.0 for 4-component formats under native_raw + soft_fault, as well as
 * unclamped el + same-binding dynamic-stride sharing. */
static void
check_oob_alpha_and_binding_sharing(void)
{
   /* 1. OOB alpha behavior on 3-comp (missing alpha -> 1.0f) vs 4-comp (0.0f). */
   const struct {
      enum pipe_format fmt;
      bool alpha_one;
   } alpha_cases[] = {
      {PIPE_FORMAT_R32G32B32_FLOAT, true},
      {PIPE_FORMAT_R8G8B8_UNORM, true},
      {PIPE_FORMAT_R16G16B16_SNORM, true},
      {PIPE_FORMAT_R11G11B10_FLOAT, true},
      {PIPE_FORMAT_R32G32B32A32_FLOAT, false},
      {PIPE_FORMAT_R8G8B8A8_UNORM, false},
      {PIPE_FORMAT_R16G16B16A16_SNORM, false},
      {PIPE_FORMAT_R10G10B10A2_UNORM, false},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(alpha_cases); ++ci) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_oob_alpha");
      nir_def *value = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                      .base = 0, .dest_type = nir_type_float32);
      nir_store_global(&b, value, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 0xf);
      struct agx_velem_key attrib = {
         .format = alpha_cases[ci].fmt,
         .stride = util_format_get_blocksize(alpha_cases[ci].fmt),
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, &attrib, rs, false));

      /* Verify el is NOT clamped before imul (only result bcsel remains) and
       * force vertex_id=5 > clamp=1 (OOB) with non-zero dummy memory loads. */
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_imul) {
                  /* Neither source of imul may be a bcsel clamp. */
                  for (unsigned s = 0; s < 2; ++s) {
                     nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
                     CHECK(!(si->type == nir_instr_type_alu &&
                             nir_instr_as_alu(si)->op == nir_op_bcsel));
                  }
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               nir_builder c = nir_builder_at(nir_before_instr(instr));
               nir_def *rep = NULL;
               if (intr->intrinsic == nir_intrinsic_load_attrib_clamp_agx)
                  rep = nir_imm_int(&c, 1);
               else if (intr->intrinsic == nir_intrinsic_load_vbo_base_agx)
                  rep = nir_imm_int64(&c, 0x10005000000ull);
               else if (intr->intrinsic == nir_intrinsic_load_vertex_id)
                  rep = nir_imm_int(&c, 5);
               if (rep) {
                  nir_def_rewrite_uses(&intr->def, rep);
                  nir_instr_remove(instr);
               }
            }
         }
      }
      fold(b.shader);
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_constant_agx)
               continue;
            nir_builder c = nir_builder_at(nir_before_instr(instr));
            nir_def *ch[4];
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               ch[i] = nir_imm_int(&c, 0x3f000000u + i);
            nir_def_rewrite_uses(&intr->def,
                                 nir_vec(&c, ch, intr->def.num_components));
            nir_instr_remove(instr);
         }
      }
      fold(b.shader);

      unsigned stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(intr->src[0]));
            CHECK(nir_src_comp_as_uint(intr->src[0], 0) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 1) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 2) == 0u);
            CHECK(nir_src_comp_as_uint(intr->src[0], 3) ==
                  (alpha_cases[ci].alpha_one ? 0x3f800000u : 0u));
            ++stores;
         }
      }
      CHECK(stores == 1);
      nir_validate_shader(b.shader, "vbo_oob_alpha");
      ralloc_free(b.shader);
   }

   /* 2. Same-binding dynamic-stride sharing:
    *    - slots 0, 1, 2: R32G32B32A32_FLOAT (align 4) on binding 2 -> all share slot 0
    *    - slot 3: R16G16_FLOAT (align 2) on binding 2 -> must NOT share slot 0
    *    - slot 4: R32G32B32A32_FLOAT (align 4) on binding 3 -> must NOT share slot 0 */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vbo_binding_stride_share");
      nir_def *a0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 0, .dest_type = nir_type_float32);
      nir_def *a1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 1, .dest_type = nir_type_float32);
      nir_def *a2 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 2, .dest_type = nir_type_float32);
      nir_def *a3 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = 3, .dest_type = nir_type_float32);
      nir_def *a4 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .base = 4, .dest_type = nir_type_float32);
      nir_def *sum = nir_fadd(&b, nir_fadd(&b, a0, a1), nir_fadd(&b, a2, a4));
      nir_def *out = nir_fadd(&b, nir_channel(&b, sum, 0), nir_channel(&b, a3, 0));
      nir_store_global(&b, out, nir_imm_int64(&b, 0x10004000000ull),
                       .align_mul = 4, .write_mask = 1);

      struct agx_velem_key attribs[5] = {
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R16G16_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 2},
         {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .instanced = true, .divisor = 1,
          .has_binding = true, .binding = 3},
      };
      struct agx_robustness rs = {
         .level = AGX_ROBUSTNESS_D3D,
         .soft_fault = true,
      };
      CHECK(agx_nir_lower_vbo_raw(b.shader, attribs, rs, true));
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "vbo_binding_stride_share");

      unsigned stride_loads = 0, imuls = 0;
      uint32_t seen_slots = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_vbo_stride_agx) {
                  stride_loads++;
                  seen_slots |= BITFIELD_BIT(nir_src_as_uint(intr->src[0]));
               }
            } else if (instr->type == nir_instr_type_alu &&
                       nir_instr_as_alu(instr)->op == nir_op_imul) {
               imuls++;
            }
         }
      }
      /* Slots 0, 1, 2 share slot 0; slot 3 (align 2) and slot 4 (binding 3) separate. */
      CHECK(stride_loads == 3);
      CHECK(imuls == 3);
      CHECK(seen_slots == (BITFIELD_BIT(0) | BITFIELD_BIT(3) | BITFIELD_BIT(4)));
      ralloc_free(b.shader);
   }
}

int main(void)
{
   glsl_type_singleton_init_or_ref();
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_FLOAT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_UINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64_SINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_FLOAT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_UINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64_SINT) == PIPE_FORMAT_R32_UINT);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64B64_FLOAT) == PIPE_FORMAT_NONE);
   CHECK(agx_vbo_internal_format(PIPE_FORMAT_R64G64B64A64_FLOAT) == PIPE_FORMAT_NONE);
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_FLOAT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_UINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64_SINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_FLOAT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_UINT));
   CHECK(agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64_SINT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64B64_FLOAT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R64G64B64A64_FLOAT));
   CHECK(!agx_vbo_format_is_raw_64bit(PIPE_FORMAT_R32_FLOAT));
   /* Gallium u_vbuf must still convert GL_DOUBLE vertex arrays. */
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64_FLOAT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64G64_FLOAT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64_UINT));
   CHECK(!agx_vbo_supports_format(PIPE_FORMAT_R64G64_SINT));
   CHECK(agx_vbo_supports_format(PIPE_FORMAT_R32_FLOAT));
   const enum pipe_format formats[][4] = {
      {PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32G32_FLOAT,
       PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT},
      {PIPE_FORMAT_R32_SINT, PIPE_FORMAT_R32G32_SINT,
       PIPE_FORMAT_R32G32B32_SINT, PIPE_FORMAT_R32G32B32A32_SINT},
   };
   unsigned count = 0;
   const unsigned sizes[] = {0, 4, 8, 12, 16, 31, 32, 33, 256};
   const unsigned vertices[] = {0, 1, 2, 15, 16, 17, 999};
   for (unsigned kind = 0; kind < ARRAY_SIZE(formats); ++kind)
      for (unsigned c = 1; c <= 4; ++c)
         for (unsigned size = 0; size < ARRAY_SIZE(sizes); ++size)
            for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v)
               for (unsigned soft = 0; soft < 2; ++soft)
                  for (unsigned native = 0; native < 2; ++native) {
                     check_fetch(formats[kind][c - 1], c, sizes[size],
                        vertices[v], soft, native);
                     ++count;
                  }
   const struct {
      enum pipe_format format;
      unsigned load_comps;
      unsigned load_bits;
   } formats64[] = {
      {PIPE_FORMAT_R64_FLOAT, 2, 32},
      {PIPE_FORMAT_R64_FLOAT, 4, 32},
      {PIPE_FORMAT_R64_FLOAT, 1, 64},
      {PIPE_FORMAT_R64_UINT, 2, 32},
      {PIPE_FORMAT_R64_SINT, 2, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 4, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 2, 32},
      {PIPE_FORMAT_R64G64_FLOAT, 2, 64},
      {PIPE_FORMAT_R64G64_UINT, 4, 32},
      {PIPE_FORMAT_R64G64_SINT, 4, 32},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats64); ++i)
      for (unsigned size = 0; size < ARRAY_SIZE(sizes); ++size)
         for (unsigned v = 0; v < ARRAY_SIZE(vertices); ++v)
            for (unsigned soft = 0; soft < 2; ++soft)
               for (unsigned native = 0; native < 2; ++native)
                  for (unsigned unaligned = 0; unaligned < 2; ++unaligned) {
                     check_fetch_64(formats64[i].format,
                        formats64[i].load_comps, formats64[i].load_bits,
                        sizes[size], vertices[v], soft, native, unaligned);
                     ++count;
                  }
   check_oob_alpha_and_binding_sharing();
   glsl_type_singleton_decref();
   printf("Robust vertex fetch controls: %u passed\n", count);
   return 0;
}
