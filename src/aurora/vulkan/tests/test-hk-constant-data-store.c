/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for VK_KHR_shader_constant_data (OpConstantDataKHR /
 * OpSpecConstantDataKHR + OpCopyLogical + whole-array OpStore) and
 * multi-block backend compilation scaling on AGX2 (G13G) and AGX3 (G17P).
 */
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "util/u_dynarray.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct spv_buf {
   struct util_dynarray words;
};

static void
spv_emit(struct spv_buf *s, uint32_t w)
{
   util_dynarray_append(&s->words, w);
}

static void
spv_op(struct spv_buf *s, uint16_t op, unsigned nwords)
{
   spv_emit(s, ((uint32_t)nwords << 16) | op);
}

static unsigned
spv_str_words(const char *str)
{
   return (unsigned)(strlen(str) / 4 + 1);
}

static void
spv_emit_str(struct spv_buf *s, const char *str)
{
   size_t len = strlen(str);
   unsigned nw = spv_str_words(str);
   for (unsigned i = 0; i < nw; i++) {
      uint32_t w = 0;
      for (unsigned b = 0; b < 4; b++) {
         size_t off = (size_t)i * 4 + b;
         if (off < len)
            w |= (uint32_t)(uint8_t)str[off] << (b * 8);
      }
      spv_emit(s, w);
   }
}

static void
fill_pattern(uint8_t *buf, size_t nbytes, uint8_t seed)
{
   for (size_t i = 0; i < nbytes; i++)
      buf[i] = (uint8_t)((i * 37u + (i >> 8) * 13u + seed) & 0xffu);
}

struct spv_const_data_desc {
   mesa_shader_stage stage;
   unsigned elem_bytes;
   unsigned decl_count;
   unsigned array_stride;
   bool spec_count;
   bool spec_data;
   bool utf_encode;
   const uint8_t *initial_data;
};

/* Build a valid SPIR-V 1.5 module matching VK-GL-CTS spirv_assembly.constant_data:
 *   %data = Op[Spec]ConstantDataKHR %data_array_type <bytes>
 *   %strided = OpCopyLogical %strided_array_type %data
 *   %ptr = OpAccessChain %ssbo_arr_ptr %ssbo %uint_0
 *   OpStore %ptr %strided
 */
static void
build_constant_data_spv(struct spv_buf *s, const struct spv_const_data_desc *d)
{
   util_dynarray_init(&s->words, NULL);

   enum {
      ID_VOID = 1,
      ID_UINT = 2,
      ID_ELEM = 3,
      ID_FUNC_T = 4,
      ID_COUNT = 5,
      ID_UINT_0 = 6,
      ID_DATA_ARR_T = 7,
      ID_STRIDED_ARR_T = 8,
      ID_DATA = 9,
      ID_SSBO_BLOCK = 10,
      ID_SSBO_PTR_T = 11,
      ID_ARR_PTR_T = 12,
      ID_SSBO = 13,
      ID_MAIN = 14,
      ID_LABEL = 15,
      ID_STRIDED_DATA = 16,
      ID_ARR_PTR = 17,
      ID_BOUND = 18,
   };

   /* Header */
   spv_emit(s, SpvMagicNumber);
   spv_emit(s, 0x00010500u); /* SPIR-V 1.5 */
   spv_emit(s, 0);
   spv_emit(s, ID_BOUND);
   spv_emit(s, 0);

   /* Capabilities */
   spv_op(s, SpvOpCapability, 2);
   spv_emit(s, SpvCapabilityShader);
   spv_op(s, SpvOpCapability, 2);
   spv_emit(s, SpvCapabilityConstantDataKHR);
   if (d->elem_bytes == 1) {
      spv_op(s, SpvOpCapability, 2);
      spv_emit(s, SpvCapabilityInt8);
      spv_op(s, SpvOpCapability, 2);
      spv_emit(s, SpvCapabilityStorageBuffer8BitAccess);
   } else if (d->elem_bytes == 2) {
      spv_op(s, SpvOpCapability, 2);
      spv_emit(s, SpvCapabilityInt16);
      spv_op(s, SpvOpCapability, 2);
      spv_emit(s, SpvCapabilityStorageBuffer16BitAccess);
   } else if (d->elem_bytes == 8) {
      spv_op(s, SpvOpCapability, 2);
      spv_emit(s, SpvCapabilityInt64);
   }

   /* Extensions */
   const char *ext_cd = "SPV_KHR_constant_data";
   spv_op(s, SpvOpExtension, 1 + spv_str_words(ext_cd));
   spv_emit_str(s, ext_cd);
   if (d->elem_bytes == 1) {
      const char *ext8 = "SPV_KHR_8bit_storage";
      spv_op(s, SpvOpExtension, 1 + spv_str_words(ext8));
      spv_emit_str(s, ext8);
   } else if (d->elem_bytes == 2) {
      const char *ext16 = "SPV_KHR_16bit_storage";
      spv_op(s, SpvOpExtension, 1 + spv_str_words(ext16));
      spv_emit_str(s, ext16);
   }

   /* Memory model */
   spv_op(s, SpvOpMemoryModel, 3);
   spv_emit(s, SpvAddressingModelLogical);
   spv_emit(s, SpvMemoryModelGLSL450);

   /* EntryPoint */
   SpvExecutionModel em = SpvExecutionModelGLCompute;
   if (d->stage == MESA_SHADER_FRAGMENT)
      em = SpvExecutionModelFragment;
   else if (d->stage == MESA_SHADER_VERTEX)
      em = SpvExecutionModelVertex;

   spv_op(s, SpvOpEntryPoint, 3 + spv_str_words("main") + 1);
   spv_emit(s, em);
   spv_emit(s, ID_MAIN);
   spv_emit_str(s, "main");
   spv_emit(s, ID_SSBO);

   /* ExecutionMode */
   if (d->stage == MESA_SHADER_COMPUTE) {
      spv_op(s, SpvOpExecutionMode, 6);
      spv_emit(s, ID_MAIN);
      spv_emit(s, SpvExecutionModeLocalSize);
      spv_emit(s, 1);
      spv_emit(s, 1);
      spv_emit(s, 1);
   } else if (d->stage == MESA_SHADER_FRAGMENT) {
      spv_op(s, SpvOpExecutionMode, 3);
      spv_emit(s, ID_MAIN);
      spv_emit(s, SpvExecutionModeOriginUpperLeft);
   }

   /* Decorations */
   spv_op(s, SpvOpDecorate, 4);
   spv_emit(s, ID_SSBO);
   spv_emit(s, SpvDecorationDescriptorSet);
   spv_emit(s, 0);

   spv_op(s, SpvOpDecorate, 4);
   spv_emit(s, ID_SSBO);
   spv_emit(s, SpvDecorationBinding);
   spv_emit(s, 0);

   spv_op(s, SpvOpDecorate, 3);
   spv_emit(s, ID_SSBO_BLOCK);
   spv_emit(s, SpvDecorationBlock);

   spv_op(s, SpvOpMemberDecorate, 5);
   spv_emit(s, ID_SSBO_BLOCK);
   spv_emit(s, 0);
   spv_emit(s, SpvDecorationOffset);
   spv_emit(s, 0);

   spv_op(s, SpvOpDecorate, 4);
   spv_emit(s, ID_STRIDED_ARR_T);
   spv_emit(s, SpvDecorationArrayStride);
   spv_emit(s, d->array_stride ? d->array_stride : d->elem_bytes);

   if (d->utf_encode) {
      spv_op(s, SpvOpDecorate, 3);
      spv_emit(s, ID_DATA);
      spv_emit(s, SpvDecorationUTFEncodedKHR);
   }
   if (d->spec_count) {
      spv_op(s, SpvOpDecorate, 4);
      spv_emit(s, ID_COUNT);
      spv_emit(s, SpvDecorationSpecId);
      spv_emit(s, 0);
   }
   if (d->spec_data) {
      spv_op(s, SpvOpDecorate, 4);
      spv_emit(s, ID_DATA);
      spv_emit(s, SpvDecorationSpecId);
      spv_emit(s, 1);
   }

   /* Types */
   spv_op(s, SpvOpTypeVoid, 2);
   spv_emit(s, ID_VOID);

   spv_op(s, SpvOpTypeInt, 4);
   spv_emit(s, ID_UINT);
   spv_emit(s, 32);
   spv_emit(s, 0);

   spv_op(s, SpvOpTypeInt, 4);
   spv_emit(s, ID_ELEM);
   spv_emit(s, d->elem_bytes * 8);
   spv_emit(s, 0);

   spv_op(s, SpvOpTypeFunction, 3);
   spv_emit(s, ID_FUNC_T);
   spv_emit(s, ID_VOID);

   spv_op(s, d->spec_count ? SpvOpSpecConstant : SpvOpConstant, 4);
   spv_emit(s, ID_UINT);
   spv_emit(s, ID_COUNT);
   spv_emit(s, d->decl_count);

   spv_op(s, SpvOpConstant, 4);
   spv_emit(s, ID_UINT);
   spv_emit(s, ID_UINT_0);
   spv_emit(s, 0);

   spv_op(s, SpvOpTypeArray, 4);
   spv_emit(s, ID_DATA_ARR_T);
   spv_emit(s, ID_ELEM);
   spv_emit(s, ID_COUNT);

   spv_op(s, SpvOpTypeArray, 4);
   spv_emit(s, ID_STRIDED_ARR_T);
   spv_emit(s, ID_ELEM);
   spv_emit(s, ID_COUNT);

   /* ConstantDataKHR payload */
   const size_t data_bytes = (size_t)d->decl_count * d->elem_bytes;
   const size_t data_words = (data_bytes + 3) / 4;
   /* SPIR-V word count field is 16-bit (max 65535); for >= 65532 words we must
    * use specialization or <= 65532 bytes per literal; wait: 262128 bytes is
    * 65532 words, + 3 header words = 65535 (fits in uint16_t!). */
   CHECK(3 + data_words <= 0xffffu);
   spv_op(s, d->spec_data ? SpvOpSpecConstantDataKHR : SpvOpConstantDataKHR,
          (unsigned)(3 + data_words));
   spv_emit(s, ID_DATA_ARR_T);
   spv_emit(s, ID_DATA);
   for (size_t wi = 0; wi < data_words; wi++) {
      uint32_t w = 0;
      for (unsigned b = 0; b < 4; b++) {
         size_t off = wi * 4 + b;
         if (off < data_bytes)
            w |= (uint32_t)d->initial_data[off] << (b * 8);
      }
      spv_emit(s, w);
   }

   spv_op(s, SpvOpTypeStruct, 3);
   spv_emit(s, ID_SSBO_BLOCK);
   spv_emit(s, ID_STRIDED_ARR_T);

   spv_op(s, SpvOpTypePointer, 4);
   spv_emit(s, ID_SSBO_PTR_T);
   spv_emit(s, SpvStorageClassStorageBuffer);
   spv_emit(s, ID_SSBO_BLOCK);

   spv_op(s, SpvOpTypePointer, 4);
   spv_emit(s, ID_ARR_PTR_T);
   spv_emit(s, SpvStorageClassStorageBuffer);
   spv_emit(s, ID_STRIDED_ARR_T);

   spv_op(s, SpvOpVariable, 4);
   spv_emit(s, ID_SSBO_PTR_T);
   spv_emit(s, ID_SSBO);
   spv_emit(s, SpvStorageClassStorageBuffer);

   /* Function body */
   spv_op(s, SpvOpFunction, 5);
   spv_emit(s, ID_VOID);
   spv_emit(s, ID_MAIN);
   spv_emit(s, SpvFunctionControlMaskNone);
   spv_emit(s, ID_FUNC_T);

   spv_op(s, SpvOpLabel, 2);
   spv_emit(s, ID_LABEL);

   spv_op(s, SpvOpCopyLogical, 4);
   spv_emit(s, ID_STRIDED_ARR_T);
   spv_emit(s, ID_STRIDED_DATA);
   spv_emit(s, ID_DATA);

   spv_op(s, SpvOpAccessChain, 5);
   spv_emit(s, ID_ARR_PTR_T);
   spv_emit(s, ID_ARR_PTR);
   spv_emit(s, ID_SSBO);
   spv_emit(s, ID_UINT_0);

   spv_op(s, SpvOpStore, 3);
   spv_emit(s, ID_ARR_PTR);
   spv_emit(s, ID_STRIDED_DATA);

   spv_op(s, SpvOpReturn, 1);
   spv_op(s, SpvOpFunctionEnd, 1);
}

static nir_shader *
run_spirv(const struct spv_buf *s, mesa_shader_stage stage,
          struct nir_spirv_specialization *spec,
          uint32_t threshold_bytes, bool robust)
{
   static const struct spirv_capabilities caps = {
      .Shader = true,
      .Int8 = true,
      .Int16 = true,
      .Int64 = true,
      .StorageBuffer8BitAccess = true,
      .StorageBuffer16BitAccess = true,
      .ConstantDataKHR = true,
   };

   struct spirv_to_nir_options opts = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ssbo_addr_format = robust ? nir_address_format_64bit_bounded_global
                                 : nir_address_format_64bit_global_32bit_offset,
      .ubo_addr_format = nir_address_format_64bit_bounded_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 16,
      .min_ubo_alignment = 16,
      .skip_os_break_in_debug_build = true,
      .large_constant_store_threshold_bytes = threshold_bytes,
   };

   const uint32_t *words = s->words.data;
   size_t count = util_dynarray_num_elements(&s->words, uint32_t);
   nir_shader *nir = spirv_to_nir(words, count, spec, stage, "main", &opts,
                                  &agx_nir_options);
   CHECK(nir != NULL);
   nir_validate_shader(nir, "after spirv_to_nir");
   return nir;
}

struct nir_shape {
   unsigned loops;
   unsigned dont_unroll_loops;
   unsigned load_constants;
   unsigned store_derefs;
   unsigned deref_array_stride;
};

static struct nir_shape
inspect_nir(const nir_shader *nir)
{
   struct nir_shape sh = {0};
   nir_foreach_function_impl(impl, nir) {
      foreach_list_typed(nir_cf_node, cf, node, &impl->body) {
         if (cf->type == nir_cf_node_loop) {
            sh.loops++;
            if (nir_cf_node_as_loop(cf)->control == nir_loop_control_dont_unroll)
               sh.dont_unroll_loops++;
         }
      }
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type == nir_deref_type_array) {
                  nir_deref_instr *parent = nir_deref_instr_parent(d);
                  if (parent && glsl_type_is_array(parent->type))
                     sh.deref_array_stride = glsl_get_explicit_stride(parent->type);
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_constant) {
                  sh.load_constants++;
               } else if (in->intrinsic == nir_intrinsic_store_deref) {
                  nir_deref_instr *dst = nir_src_as_deref(in->src[0]);
                  if (dst && nir_deref_mode_is(dst, nir_var_mem_ssbo))
                     sh.store_derefs++;
               }
            }
         }
      }
   }
   return sh;
}

/* Lower descriptors and load_constant synthetically so we can compile end-to-end
 * through agx_compile_shader_nir() on both G13G (AGX2) and G17P (AGX3B). */
static bool
lower_synthetic_intrinsics(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const bool robust = *(const bool *)data;
   b->cursor = nir_before_instr(&in->instr);

   if (in->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
      nir_def *lo = nir_load_preamble(b, 1, 32, .base = 0);
      nir_def *hi = nir_load_preamble(b, 1, 32, .base = 2);
      nir_def *size = nir_load_preamble(b, 1, 32, .base = 4);
      nir_def *res = robust
                        ? nir_vec4(b, lo, hi, size, nir_imm_int(b, 0))
                        : nir_vec4(b, lo, hi, nir_imm_int(b, 0), nir_imm_int(b, 0));
      nir_def_replace(&in->def, res);
      return true;
   }

   if (in->intrinsic == nir_intrinsic_load_constant) {
      nir_def *base_ptr = nir_load_preamble(b, 1, 64, .base = 8);
      nir_def *off = nir_iadd_imm(b, in->src[0].ssa, nir_intrinsic_base(in));
      nir_def *addr = nir_iadd(b, base_ptr, nir_u2u64(b, off));
      nir_def *val = nir_load_global_constant(
         b, in->def.num_components, in->def.bit_size, addr,
         .align_mul = nir_intrinsic_align_mul(in),
         .align_offset = nir_intrinsic_align_offset(in),
         .access = ACCESS_CAN_SPECULATE);
      nir_def_replace(&in->def, val);
      return true;
   }

   return false;
}

static void
compile_for_chip(nir_shader *src_nir, enum agx_isa_encoding enc,
                 enum agx_chip chip, bool robust)
{
   nir_shader *nir = nir_shader_clone(NULL, src_nir);
   nir_address_format fmt = robust ? nir_address_format_64bit_bounded_global
                                   : nir_address_format_64bit_global_32bit_offset;
   nir_shader_intrinsics_pass(nir, lower_synthetic_intrinsics,
                              nir_metadata_control_flow, &robust);
   nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt);
   if (robust) {
      /* Replace load/store_global_bounded with simple bounds-checked store_global
       * matching Borealis's lowering so agx_compile_shader_nir compiles both
       * robust and non-robust pipelines cleanly. */
      nir_foreach_function_impl(impl, nir) {
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_store_global_bounded)
                  continue;
               b.cursor = nir_before_instr(instr);
               nir_def *val = in->src[0].ssa;
               nir_def *base = in->src[1].ssa;
               nir_def *off = in->src[2].ssa;
               nir_def *bound = in->src[3].ssa;
               nir_def *end = nir_iadd_imm(&b, off, val->bit_size / 8);
               nir_push_if(&b, nir_uge(&b, bound, end));
               nir_store_global(&b, val, nir_iadd(&b, base, nir_u2u64(&b, off)),
                                .write_mask = nir_intrinsic_write_mask(in),
                                .align_mul = nir_intrinsic_align_mul(in),
                                .align_offset = nir_intrinsic_align_offset(in));
               nir_pop_if(&b, NULL);
               nir_instr_remove(instr);
            }
         }
         nir_progress(true, impl, nir_metadata_none);
      }
   }

   if (enc == AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir(nir);
   else
      agx_preprocess_nir_native(nir, chip);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && enc != AGX_ISA_ENCODING_AGX2)
      nir_lower_helper_writes(nir, true);

   struct agx_shader_key key = {
      .dev = { .encoding = enc, .chip = chip },
      .reserved_preamble = 32,
   };
   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(nir, &key, &part);
   CHECK(ok);
   CHECK(part.binary != NULL && part.info.binary_size > 0);
   free(part.binary);
   ralloc_free(nir);
}

static void
test_spirv_options_gating(void)
{
   struct vk_pipeline_robustness_state rs = {
      .storage_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
   };
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G17P,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      struct hk_physical_device pdev = {
         .dev.chip = chips[i],
      };
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_COMPUTE, &rs)
               .large_constant_store_threshold_bytes == AGX_SCRATCH_ARRAY_THRESHOLD_B);
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_VERTEX, &rs)
               .large_constant_store_threshold_bytes == AGX_SCRATCH_ARRAY_THRESHOLD_B);
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_FRAGMENT, &rs)
               .large_constant_store_threshold_bytes == AGX_SCRATCH_ARRAY_THRESHOLD_B);
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_GEOMETRY, &rs)
               .large_constant_store_threshold_bytes == 0);
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_TESS_CTRL, &rs)
               .large_constant_store_threshold_bytes == 0);
      CHECK(hk_get_spirv_options(&pdev.vk, MESA_SHADER_MESH, &rs)
               .large_constant_store_threshold_bytes == 0);
   }
}

static void
test_large_constant_widths_and_stages(void)
{
   const size_t total_bytes = 262128;
   uint8_t *payload = malloc(total_bytes);
   CHECK(payload != NULL);
   fill_pattern(payload, total_bytes, 0x5au);

   const unsigned widths[] = { 1, 2, 4, 8 };
   const mesa_shader_stage stages[] = {
      MESA_SHADER_COMPUTE,
      MESA_SHADER_FRAGMENT,
   };

   for (unsigned si = 0; si < ARRAY_SIZE(stages); si++) {
      for (unsigned wi = 0; wi < ARRAY_SIZE(widths); wi++) {
         unsigned w = widths[wi];
         unsigned count = (unsigned)(total_bytes / w);
         struct spv_buf s;
         struct spv_const_data_desc desc = {
            .stage = stages[si],
            .elem_bytes = w,
            .decl_count = count,
            .utf_encode = (w == 1 && stages[si] == MESA_SHADER_FRAGMENT),
            .initial_data = payload,
         };
         build_constant_data_spv(&s, &desc);

         nir_shader *nir = run_spirv(&s, stages[si], NULL,
                                     AGX_SCRATCH_ARRAY_THRESHOLD_B, true);
         CHECK(nir->constant_data != NULL);
         CHECK(nir->constant_data_size == total_bytes);
         CHECK(memcmp(nir->constant_data, payload, total_bytes) == 0);

         struct nir_shape sh = inspect_nir(nir);
         CHECK(sh.loops == 1);
         CHECK(sh.dont_unroll_loops == 1);
         CHECK(sh.load_constants == 1);
         CHECK(sh.store_derefs == 1);
         CHECK(sh.deref_array_stride == w);

         compile_for_chip(nir, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, true);
         compile_for_chip(nir, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, true);

         ralloc_free(nir);
         util_dynarray_fini(&s.words);
      }
   }

   free(payload);
}

static void
test_specialization_up_down_and_threshold(void)
{
   /* 1. Specialize UP: decl=32 -> actual=262128 (width=1) and
    *    decl=1 -> actual=131064 (width=2). */
   const size_t big_bytes = 262128;
   uint8_t *init_buf = malloc(big_bytes);
   uint8_t *spec_buf = malloc(big_bytes);
   CHECK(init_buf && spec_buf);
   fill_pattern(init_buf, big_bytes, 0x11u);
   fill_pattern(spec_buf, big_bytes, 0x77u);

   const struct {
      unsigned width;
      unsigned decl_count;
      unsigned actual_count;
   } up_cases[] = {
      { 1, 32, 262128 },
      { 2, 1, 131064 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(up_cases); i++) {
      struct spv_buf s;
      struct spv_const_data_desc desc = {
         .stage = MESA_SHADER_COMPUTE,
         .elem_bytes = up_cases[i].width,
         .decl_count = up_cases[i].decl_count,
         .spec_count = true,
         .spec_data = true,
         .initial_data = init_buf,
      };
      build_constant_data_spv(&s, &desc);

      uint32_t actual = up_cases[i].actual_count;
      struct nir_spirv_specialization_entry entries[2] = {
         { .id = 0, .size = sizeof(actual), .data = (uint8_t *)&actual, .defined_on_module = true },
         { .id = 1, .size = (uint32_t)big_bytes, .data = spec_buf, .defined_on_module = true },
      };
      struct nir_spirv_specialization spec = {
         .num_entries = 2,
         .entries = entries,
      };

      nir_shader *nir = run_spirv(&s, MESA_SHADER_COMPUTE, &spec,
                                  AGX_SCRATCH_ARRAY_THRESHOLD_B, true);
      CHECK(nir->constant_data != NULL);
      CHECK(nir->constant_data_size == big_bytes);
      CHECK(memcmp(nir->constant_data, spec_buf, big_bytes) == 0);

      struct nir_shape sh = inspect_nir(nir);
      CHECK(sh.dont_unroll_loops == 1);
      CHECK(sh.load_constants == 1);
      CHECK(sh.store_derefs == 1);

      compile_for_chip(nir, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, true);
      compile_for_chip(nir, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, true);

      ralloc_free(nir);
      util_dynarray_fini(&s.words);
   }

   /* 2. Specialize DOWN: decl=131064 -> actual=32 (width=2 => 64 B < 256 B):
    *    must take the unrolled path with constant_data_size == 0. */
   {
      struct spv_buf s;
      struct spv_const_data_desc desc = {
         .stage = MESA_SHADER_COMPUTE,
         .elem_bytes = 2,
         .decl_count = 131064,
         .spec_count = true,
         .spec_data = true,
         .initial_data = init_buf,
      };
      build_constant_data_spv(&s, &desc);

      uint32_t actual = 32;
      struct nir_spirv_specialization_entry entries[2] = {
         { .id = 0, .size = sizeof(actual), .data = (uint8_t *)&actual, .defined_on_module = true },
         { .id = 1, .size = 64, .data = spec_buf, .defined_on_module = true },
      };
      struct nir_spirv_specialization spec = {
         .num_entries = 2,
         .entries = entries,
      };

      nir_shader *nir = run_spirv(&s, MESA_SHADER_COMPUTE, &spec,
                                  AGX_SCRATCH_ARRAY_THRESHOLD_B, false);
      CHECK(nir->constant_data_size == 0);
      struct nir_shape sh = inspect_nir(nir);
      CHECK(sh.loops == 0);
      CHECK(sh.load_constants == 0);
      CHECK(sh.store_derefs == 32);

      ralloc_free(nir);
      util_dynarray_fini(&s.words);
   }

   /* 3. Exact threshold boundary (255 B vs 256 B) and disabled (threshold=0)
    *    plus padded ArrayStride (elem_bytes=1, stride=4). */
   {
      struct spv_buf s255, s256, spadded;
      struct spv_const_data_desc d255 = {
         .stage = MESA_SHADER_COMPUTE,
         .elem_bytes = 1,
         .decl_count = 255,
         .initial_data = init_buf,
      };
      struct spv_const_data_desc d256 = {
         .stage = MESA_SHADER_COMPUTE,
         .elem_bytes = 1,
         .decl_count = 256,
         .initial_data = init_buf,
      };
      struct spv_const_data_desc dpadded = {
         .stage = MESA_SHADER_COMPUTE,
         .elem_bytes = 1,
         .decl_count = 512,
         .array_stride = 4,
         .initial_data = init_buf,
      };
      build_constant_data_spv(&s255, &d255);
      build_constant_data_spv(&s256, &d256);
      build_constant_data_spv(&spadded, &dpadded);

      nir_shader *n255 = run_spirv(&s255, MESA_SHADER_COMPUTE, NULL, 256, false);
      CHECK(n255->constant_data_size == 0);
      CHECK(inspect_nir(n255).store_derefs == 255);
      ralloc_free(n255);

      nir_shader *n256 = run_spirv(&s256, MESA_SHADER_COMPUTE, NULL, 256, false);
      CHECK(n256->constant_data_size == 256);
      CHECK(memcmp(n256->constant_data, init_buf, 256) == 0);
      CHECK(inspect_nir(n256).dont_unroll_loops == 1);
      ralloc_free(n256);

      /* Disabled knob (threshold=0) keeps normal unrolled lowering while
       * OpCopyLogical still preserves the constant cleanly. */
      nir_shader *ndis = run_spirv(&s256, MESA_SHADER_COMPUTE, NULL, 0, false);
      CHECK(ndis->constant_data_size == 0);
      CHECK(inspect_nir(ndis).loops == 0);
      CHECK(inspect_nir(ndis).store_derefs == 256);
      ralloc_free(ndis);

      /* Padded ArrayStride: densely packed 512 B constant_data, stride 4 deref. */
      nir_shader *npad = run_spirv(&spadded, MESA_SHADER_COMPUTE, NULL, 256, true);
      CHECK(npad->constant_data_size == 512);
      CHECK(memcmp(npad->constant_data, init_buf, 512) == 0);
      struct nir_shape sh_pad = inspect_nir(npad);
      CHECK(sh_pad.dont_unroll_loops == 1);
      CHECK(sh_pad.deref_array_stride == 4);
      compile_for_chip(npad, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, true);
      compile_for_chip(npad, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, true);
      ralloc_free(npad);

      util_dynarray_fini(&s255.words);
      util_dynarray_fini(&s256.words);
      util_dynarray_fini(&spadded.words);
   }

   free(init_buf);
   free(spec_buf);
}

/* Compile a 512-if guarded-store shader (with empty else blocks) through the
 * full NIR + AGX2 + AGX3B backend to exercise the O(blocks * alloc) fixes in
 * uniform_matmul, CSE, pressure_schedule, RA, agx3_apply_early_compares, and
 * nir_opt_if. */
static void
test_many_guarded_blocks_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "many_guarded_stores");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bound = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *guard = nir_ult(&b, gid, bound);

   for (unsigned i = 0; i < 512; i++) {
      nir_push_if(&b, guard);
      nir_def *addr = nir_iadd_imm(&b, base, (uint64_t)i * 4u);
      nir_store_global(&b, nir_imm_int(&b, 0x1000u + i), addr,
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }

   nir_validate_shader(b.shader, "many_guarded_stores");

   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } targets[] = {
      { AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G },
      { AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P },
   };

   for (unsigned t = 0; t < ARRAY_SIZE(targets); t++) {
      nir_shader *nir = nir_shader_clone(NULL, b.shader);
      nir_opt_if(nir, (nir_opt_if_options)0);
      if (targets[t].enc == AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir(nir);
      else
         agx_preprocess_nir_native(nir, targets[t].chip);

      struct agx_shader_key key = {
         .dev = { .encoding = targets[t].enc, .chip = targets[t].chip },
         .reserved_preamble = 32,
      };
      struct agx_shader_part part = {0};
      bool ok = agx_compile_shader_nir(nir, &key, &part);
      CHECK(ok);
      CHECK(part.binary != NULL && part.info.binary_size > 0);
      free(part.binary);
      ralloc_free(nir);
   }

   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_spirv_options_gating();
   test_large_constant_widths_and_stages();
   test_specialization_up_down_and_threshold();
   test_many_guarded_blocks_compile();

   glsl_type_singleton_decref();
   printf("PASS\n");
   return 0;
}
