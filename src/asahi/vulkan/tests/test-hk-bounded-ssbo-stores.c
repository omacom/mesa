/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "hk_shader.h"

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

struct store_counts {
   unsigned store_derefs;
   unsigned store_global_vec;
   unsigned store_global_scalar;
   unsigned ifs;
   unsigned usub_sat;
   unsigned uge;
};

static struct store_counts
count_stores(nir_shader *nir)
{
   struct store_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            c.ifs++;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_deref)
                  c.store_derefs++;
               else if (in->intrinsic == nir_intrinsic_store_global) {
                  if (in->num_components > 1)
                     c.store_global_vec++;
                  else
                     c.store_global_scalar++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_usub_sat)
                  c.usub_sat++;
               else if (alu->op == nir_op_uge)
                  c.uge++;
            }
         }
      }
   }
   return c;
}

static nir_def *
make_ssbo_desc(nir_builder *b, unsigned preamble_base)
{
   nir_def *base_lo = nir_load_preamble(b, 1, 32, .base = preamble_base);
   nir_def *base_hi = nir_load_preamble(b, 1, 32, .base = preamble_base + 2);
   nir_def *bound = nir_load_preamble(b, 1, 32, .base = preamble_base + 4);
   return nir_vec4(b, base_lo, base_hi, bound, nir_imm_int(b, 0));
}

static bool
compile_agx3(nir_shader *nir, enum agx_isa_encoding enc, enum agx_chip chip)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   agx_preprocess_nir(clone);
   struct agx_shader_key key = {
      .dev =
         {
            .encoding = enc,
            .chip = chip,
         },
      .reserved_preamble = 32,
   };
   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(clone, &key, &part);
   free(part.binary);
   ralloc_free(clone);
   return ok;
}

static void
test_null_only_vec4_and_scalar_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "null_only_ssbo_stores");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *d0 = nir_build_deref_array(&b, root, tid);
   nir_deref_instr *d1 =
      nir_build_deref_array(&b, root, nir_iadd_imm(&b, tid, 1));
   nir_def *val = nir_vec4(&b, tid, nir_iadd_imm(&b, tid, 1),
                           nir_iadd_imm(&b, tid, 2), nir_iadd_imm(&b, tid, 3));
   nir_store_deref(&b, d0, val, 0xf);
   nir_store_deref(&b, d1, val, 0x1);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after null_only lower");

   /* Preprocessing + nir_opt_if_merge (as run by agx_optimize_nir) merges both
    * identical `if (bound != 0)` guards into one single uniform branch. */
   agx_preprocess_nir(b.shader);
   NIR_PASS(_, b.shader, nir_opt_if_merge);

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 1);
   CHECK(c.ifs == 1);
   CHECK(c.usub_sat == 0);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);
}

static void
test_robust2_vec4_fast_path_and_partial_tail(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec4_ssbo_store");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
   nir_def *val = nir_vec4(&b, tid, nir_iadd_imm(&b, tid, 1),
                           nir_iadd_imm(&b, tid, 2), nir_iadd_imm(&b, tid, 3));
   nir_store_deref(&b, elem, val, 0xf);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after robust2 vec4 lower");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 3);
   CHECK(c.ifs == 4);
   CHECK(c.usub_sat == 4);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);
}

static void
test_robust2_vec2_f16_and_vec4_u8(void)
{
   /* vec2 16-bit */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec2_f16_store");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_UINT16, 2);
      const struct glsl_type *arr_type = glsl_array_type(vec2_type, 0, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
      nir_def *t16 = nir_u2u16(&b, tid);
      nir_store_deref(&b, elem, nir_vec2(&b, t16, nir_iadd_imm(&b, t16, 1)),
                      0x3);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "after vec2 f16");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_derefs == 0);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 1);
      CHECK(c.ifs == 2);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }

   /* vec4 8-bit */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec4_u8_store");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT8, 4);
      const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
      nir_def *t8 = nir_u2u8(&b, tid);
      nir_store_deref(
         &b, elem,
         nir_vec4(&b, t8, nir_iadd_imm(&b, t8, 1), nir_iadd_imm(&b, t8, 2),
                  nir_iadd_imm(&b, t8, 3)),
         0xf);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "after vec4 u8");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_derefs == 0);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      /* j=0 uses offset < bound (bytes == 1, no usub_sat), j=1,2,total use usub_sat. */
      CHECK(c.usub_sat == 3);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }
}

static void
test_robust2_const_offset_and_overflow(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_const_offset");
   nir_def *desc = make_ssbo_desc(&b, 0);
   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *e0 = nir_build_deref_array_imm(&b, root, 1);
   nir_store_deref(&b, e0, nir_imm_ivec4(&b, 1, 2, 3, 4), 0xf);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after const offset");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.usub_sat == 0);
   CHECK(c.uge == 4);
   ralloc_free(b.shader);
}

static void
test_non_contiguous_mask_and_unbounded_skipped(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "skipped_stores");
   nir_def *desc = make_ssbo_desc(&b, 0);
   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *e0 = nir_build_deref_array_imm(&b, root, 0);
   nir_store_deref(&b, e0, nir_imm_ivec4(&b, 1, 2, 3, 4), 0x5); /* x,z */

   CHECK(!hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   CHECK(!hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      nir_address_format_64bit_global_32bit_offset));
   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 1);
   ralloc_free(b.shader);
}

static void
test_merge_bounded_scalar_stores(void)
{
   /* 1. Four consecutive scalar bounded store_global ifs (using algebraic-folded
    * offsets and a swizzled descriptor bound channel) merge into a fast-path
    * vec4 store guarded by off0 < usub_sat(bound, 15) with scalar fallbacks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);

      for (unsigned k = 0; k < 4; k++) {
         nir_def *offk = k ? nir_iadd_imm(&b, off0, k * 4) : off0;
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, offk));
         nir_def *end_m1 = nir_iadd_imm(&b, off0, k * 4 + 3);
         nir_def *val = nir_iadd_imm(&b, tid, k + 1);
         nir_push_if(&b, nir_ult(&b, end_m1, bound));
         nir_store_global(&b, val, addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 4);
      CHECK(c.usub_sat == 1);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }

   /* 2. An intervening memory load prevents merging across the load. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_barrier");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);
      nir_def *off4 = nir_iadd_imm(&b, off0, 4);

      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off0, 3), bound));
      nir_store_global(&b, tid, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_def *mid = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                                     .align_mul = 4);

      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off4, 3), bound));
      nir_store_global(&b, mid, nir_iadd(&b, base, nir_u2u64(&b, off4)),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(!progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores_barrier");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 0);
      CHECK(c.store_global_scalar == 2);
      ralloc_free(b.shader);
   }

   /* 3. Three consecutive scalar bounded store_global ifs merge into a
    * fast-path vec3 store guarded by off0 < usub_sat(bound, 11) with three
    * scalar fallback ifs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_vec3");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);

      for (unsigned k = 0; k < 3; k++) {
         nir_def *offk = k ? nir_iadd_imm(&b, off0, k * 4) : off0;
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, offk));
         nir_def *end_m1 = nir_iadd_imm(&b, off0, k * 4 + 3);
         nir_def *val = nir_iadd_imm(&b, tid, k + 10);
         nir_push_if(&b, nir_ult(&b, end_m1, bound));
         nir_store_global(&b, val, addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores_vec3");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      CHECK(c.usub_sat == 1);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }
}


static void
eval_coalesced_stores_for_bound(const nir_shader *lowered, unsigned bit_size,
                                unsigned total_elems, uint32_t tid_val,
                                uint32_t test_bound, const uint32_t *vals)
{
   const unsigned elem_B = bit_size / 8;
   const uint32_t off0 = tid_val << 8;
   nir_shader *ev = nir_shader_clone(NULL, lowered);
   nir_function_impl *impl = nir_shader_get_entrypoint(ev);
   nir_builder eb = nir_builder_at(nir_before_impl(impl));

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_load_global_invocation_id) {
            nir_def *repl = nir_vec3(&eb, nir_imm_int(&eb, tid_val),
                                     nir_imm_int(&eb, 0), nir_imm_int(&eb, 0));
            nir_def_rewrite_uses(&in->def, repl);
            nir_instr_remove(&in->instr);
         } else if (in->intrinsic == nir_intrinsic_load_preamble) {
            uint32_t imm = nir_intrinsic_base(in) == 4 ? test_bound : 0;
            nir_def_rewrite_uses(&in->def, nir_imm_int(&eb, imm));
            nir_instr_remove(&in->instr);
         }
      }
   }

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, ev, nir_opt_constant_folding);
      NIR_PASS(progress, ev, nir_opt_copy_prop);
      NIR_PASS(progress, ev, nir_opt_algebraic);
      NIR_PASS(progress, ev, nir_opt_dce);
      NIR_PASS(progress, ev, nir_opt_dead_cf);
   } while (progress);

   uint8_t got[512];
   uint8_t expected[512];
   memset(got, 0xcc, sizeof(got));
   memset(expected, 0xcc, sizeof(expected));

   for (unsigned e = 0; e < total_elems; e++) {
      uint32_t byte_pos = off0 + e * elem_B;
      if (byte_pos + elem_B <= test_bound) {
         for (unsigned k = 0; k < elem_B; k++)
            expected[byte_pos + k] = (uint8_t)((vals[e] >> (8 * k)) & 0xffu);
      }
   }

   nir_foreach_block(block, impl) {
      nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
      CHECK(!prev || prev->type != nir_cf_node_if);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_store_global)
            continue;
         nir_scalar addr_s = nir_scalar_resolved(in->src[1].ssa, 0);
         CHECK(nir_scalar_is_const(addr_s));
         uint64_t addr = nir_scalar_as_uint(addr_s);
         unsigned comps = in->num_components;
         CHECK(addr >= off0);
         CHECK(addr + (uint64_t)comps * elem_B <= test_bound);
         CHECK(addr + (uint64_t)comps * elem_B <= sizeof(got));
         for (unsigned c = 0; c < comps; c++) {
            nir_scalar vs = nir_scalar_resolved(in->src[0].ssa, c);
            CHECK(nir_scalar_is_const(vs));
            uint64_t v = nir_scalar_as_uint(vs);
            for (unsigned k = 0; k < elem_B; k++)
               got[addr + c * elem_B + k] = (uint8_t)((v >> (8 * k)) & 0xffu);
         }
      }
   }

   CHECK(memcmp(got, expected, sizeof(got)) == 0);
   ralloc_free(ev);
}

static void
verify_coalesced_tail_semantics(unsigned bit_size, const unsigned *widths,
                                unsigned nr_stores)
{
   const unsigned elem_B = bit_size / 8;
   const unsigned shift = bit_size == 32 ? 2 : (bit_size == 16 ? 1 : 0);
   const enum glsl_base_type bt =
      bit_size == 32 ? GLSL_TYPE_UINT
                     : (bit_size == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT8);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_coalesced_semantic");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *scalar_type = glsl_scalar_type(bt);
   const struct glsl_type *arr_type = glsl_array_type(scalar_type, 0, elem_B);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);

   nir_def *base_byte = nir_ishl_imm(&b, tid, 8); /* 256B aligned */
   uint32_t vals[64];
   unsigned elem_idx = 0;
   for (unsigned s = 0; s < nr_stores; s++) {
      unsigned w = widths[s];
      uint32_t byte_off = elem_idx * elem_B;
      nir_def *off_b =
         byte_off ? nir_ior_imm(&b, base_byte, byte_off) : base_byte;
      nir_def *idx = shift ? nir_ushr_imm(&b, off_b, shift) : off_b;
      const struct glsl_type *vtype = glsl_vector_type(bt, w);
      nir_deref_instr *d = nir_build_deref_cast(
         &b, &nir_build_deref_array(&b, root, idx)->def, nir_var_mem_ssbo,
         vtype, elem_B);
      nir_def *comps[4];
      for (unsigned c = 0; c < w; c++) {
         uint32_t v = bit_size == 32
                         ? (0x11223300u + elem_idx)
                         : (bit_size == 16 ? (0x2100u + elem_idx)
                                           : (0x31u + elem_idx));
         vals[elem_idx++] = v;
         comps[c] = nir_imm_intN_t(&b, v, bit_size);
      }
      nir_store_deref(&b, d, nir_vec(&b, comps, w), BITFIELD_MASK(w));
   }

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after semantic coalesced vec stores");

   const uint32_t total_B = elem_idx * elem_B;
   for (uint32_t bound = 0; bound <= total_B + elem_B; bound++)
      eval_coalesced_stores_for_bound(b.shader, bit_size, elem_idx, 0, bound,
                                      vals);
   const uint32_t off1_rems[] = {0, elem_B - 1, elem_B, 4 * elem_B - 1,
                                 4 * elem_B, total_B - 1, total_B};
   for (unsigned i = 0; i < ARRAY_SIZE(off1_rems); i++)
      eval_coalesced_stores_for_bound(b.shader, bit_size, elem_idx, 1,
                                      256u + off1_rems[i], vals);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);
}

static void
test_robust2_coalesced_vector_stores_shared_tail(void)
{
   /* Two contiguous vec4 + one vec3 stores at a 64B-aligned dynamic offset
    * (44B total, non-wrapping) coalesce under one fast-path check and a single
    * shared 3-dword partial-tail ladder instead of 3 separate ladders. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_coalesced_vec_stores");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *u32_type = glsl_scalar_type(GLSL_TYPE_UINT);
   const struct glsl_type *arr_type = glsl_array_type(u32_type, 0, 4);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);

   nir_def *base_byte = nir_ishl_imm(&b, tid, 6); /* 64B aligned */
   nir_def *w0 = nir_ushr_imm(&b, base_byte, 2);
   nir_def *w1 = nir_ushr_imm(&b, nir_ior_imm(&b, base_byte, 16), 2);
   nir_def *w2 = nir_ushr_imm(&b, nir_ior_imm(&b, base_byte, 32), 2);

   const struct glsl_type *v4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *v3_type = glsl_vector_type(GLSL_TYPE_UINT, 3);
   nir_deref_instr *d0 = nir_build_deref_cast(
      &b, &nir_build_deref_array(&b, root, w0)->def, nir_var_mem_ssbo, v4_type, 4);
   nir_deref_instr *d1 = nir_build_deref_cast(
      &b, &nir_build_deref_array(&b, root, w1)->def, nir_var_mem_ssbo, v4_type, 4);
   nir_deref_instr *d2 = nir_build_deref_cast(
      &b, &nir_build_deref_array(&b, root, w2)->def, nir_var_mem_ssbo, v3_type, 4);

   nir_def *val4_a = nir_vec4(&b, tid, nir_iadd_imm(&b, tid, 1),
                              nir_iadd_imm(&b, tid, 2), nir_iadd_imm(&b, tid, 3));
   nir_def *val4_b = nir_vec4(&b, nir_iadd_imm(&b, tid, 10),
                              nir_iadd_imm(&b, tid, 11),
                              nir_iadd_imm(&b, tid, 12),
                              nir_iadd_imm(&b, tid, 13));
   nir_def *val3 = nir_vec3(&b, nir_iadd_imm(&b, tid, 20),
                            nir_iadd_imm(&b, tid, 21),
                            nir_iadd_imm(&b, tid, 22));
   nir_store_deref(&b, d0, val4_a, 0xf);
   nir_store_deref(&b, d1, val4_b, 0xf);
   nir_store_deref(&b, d2, val3, 0x7);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after coalesced robust2 vec stores");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   /* Fast path: 3 vector stores; else path: 2 leading vec4 stores + 1 shared
    * 3-scalar tail ladder (3 scalars instead of 3+3+2=8). */
   CHECK(c.store_global_vec == 5);
   CHECK(c.store_global_scalar == 3);
   /* Only 2 usub_sat: fast limit (bound - 43) and else rem (bound - off0). */
   CHECK(c.usub_sat == 2);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);

   /* Semantic byte-exact checks across every bound value around chunk
    * boundaries for 32-bit, 16-bit, 8-bit, and 1-element final chunks. */
   const unsigned w_32_443[] = {4, 4, 3};
   const unsigned w_32_432[] = {4, 3, 2}; /* repacks to chunks {4, 4, 1} */
   const unsigned w_16_43[] = {4, 3};     /* repacks to chunks {4, 3} */
   const unsigned w_8_32[] = {3, 2};      /* repacks to chunks {4, 1} */
   const unsigned w_8_24[] = {2, 4};      /* repacks to chunks {4, 2} */
   verify_coalesced_tail_semantics(32, w_32_443, ARRAY_SIZE(w_32_443));
   verify_coalesced_tail_semantics(32, w_32_432, ARRAY_SIZE(w_32_432));
   verify_coalesced_tail_semantics(16, w_16_43, ARRAY_SIZE(w_16_43));
   verify_coalesced_tail_semantics(8, w_8_32, ARRAY_SIZE(w_8_32));
   verify_coalesced_tail_semantics(8, w_8_24, ARRAY_SIZE(w_8_24));
}

static void
test_merge_bounded_scalar_stores_with_readonly_and_then_alu(void)
{
   /* 1. Scalar bounded store ifs with address ALU inside then blocks and an
    *    unconditional intervening readonly+reorderable bounded load merge
    *    cleanly without speculating any conditional loads. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_ro_alu");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *ro_desc = make_ssbo_desc(&b, 8);
   nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *ro_base = nir_pack_64_2x32(&b, nir_trim_vector(&b, ro_desc, 2));
   nir_def *ro_bound = nir_channel(&b, ro_desc, 2);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *off0 = nir_iand_imm(&b, tid, ~3u);

   nir_def *v0 = nir_load_global_bounded(
      &b, 1, 32, ro_base, off0, ro_bound,
      .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off0, 3), bound));
   {
      nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, off0));
      nir_store_global(&b, v0, a0, .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_def *v1 = nir_load_global_bounded(
      &b, 1, 32, ro_base, nir_iadd_imm(&b, off0, 4), ro_bound,
      .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off0, 7), bound));
   {
      nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, off0, 4)));
      nir_store_global(&b, v1, a1, .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
   CHECK(progress);
   nir_validate_shader(b.shader, "after merge_scalar_stores_ro_alu");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 2);
   CHECK(c.usub_sat == 1);
   ralloc_free(b.shader);

   /* 2. A conditional load_global_bounded inside a then block must NOT be
    *    speculatively hoisted above the store guard. */
   {
      nir_builder bn = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_no_spec_load");
      nir_def *dn = make_ssbo_desc(&bn, 0);
      nir_def *ron = make_ssbo_desc(&bn, 8);
      nir_def *basen = nir_pack_64_2x32(&bn, nir_trim_vector(&bn, dn, 2));
      nir_def *boundn = nir_channel(&bn, dn, 2);
      nir_def *ro_basen = nir_pack_64_2x32(&bn, nir_trim_vector(&bn, ron, 2));
      nir_def *ro_boundn = nir_channel(&bn, ron, 2);
      nir_def *tidn = nir_channel(&bn, nir_load_global_invocation_id(&bn, 32), 0);
      nir_def *offn = nir_iand_imm(&bn, tidn, ~3u);

      nir_push_if(&bn, nir_ult(&bn, nir_iadd_imm(&bn, offn, 3), boundn));
      {
         nir_def *vn0 = nir_load_global_bounded(
            &bn, 1, 32, ro_basen, offn, ro_boundn,
            .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_def *an0 = nir_iadd(&bn, basen, nir_u2u64(&bn, offn));
         nir_store_global(&bn, vn0, an0, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&bn, NULL);

      nir_push_if(&bn, nir_ult(&bn, nir_iadd_imm(&bn, offn, 7), boundn));
      {
         nir_def *an1 =
            nir_iadd(&bn, basen, nir_u2u64(&bn, nir_iadd_imm(&bn, offn, 4)));
         nir_store_global(&bn, tidn, an1, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&bn, NULL);

      bool pn = false;
      NIR_PASS(pn, bn.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(!pn);
      ralloc_free(bn.shader);
   }

   /* 3. Verify intervening readonly load_global hoists cleanly and compiles on
    *    AGX3B and AGX3C. */

   nir_builder b2 = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_ro_compile");
   nir_def *d2 = make_ssbo_desc(&b2, 0);
   nir_def *ro2 = make_ssbo_desc(&b2, 8);
   nir_def *base2 = nir_pack_64_2x32(&b2, nir_trim_vector(&b2, d2, 2));
   nir_def *bound2 = nir_channel(&b2, d2, 2);
   nir_def *ro_base2 = nir_pack_64_2x32(&b2, nir_trim_vector(&b2, ro2, 2));
   nir_def *tid2 = nir_channel(&b2, nir_load_global_invocation_id(&b2, 32), 0);
   nir_def *off2 = nir_iand_imm(&b2, tid2, ~3u);

   nir_push_if(&b2, nir_ult(&b2, nir_iadd_imm(&b2, off2, 3), bound2));
   {
      nir_def *a0 = nir_iadd(&b2, base2, nir_u2u64(&b2, off2));
      nir_store_global(&b2, tid2, a0, .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(&b2, NULL);

   nir_def *mid_ro = nir_load_global(
      &b2, 1, 32, nir_iadd(&b2, ro_base2, nir_u2u64(&b2, off2)),
      .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_push_if(&b2, nir_ult(&b2, nir_iadd_imm(&b2, off2, 7), bound2));
   {
      nir_def *a1 = nir_iadd(&b2, base2, nir_u2u64(&b2, nir_iadd_imm(&b2, off2, 4)));
      nir_store_global(&b2, mid_ro, a1, .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(&b2, NULL);

   bool p2 = false;
   NIR_PASS(p2, b2.shader, hk_nir_merge_bounded_scalar_stores);
   CHECK(p2);
   nir_validate_shader(b2.shader, "after merge_scalar_stores_ro_compile");
   CHECK(compile_agx3(b2.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b2.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b2.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_null_only_vec4_and_scalar_merge();
   test_robust2_vec4_fast_path_and_partial_tail();
   test_robust2_vec2_f16_and_vec4_u8();
   test_robust2_const_offset_and_overflow();
   test_non_contiguous_mask_and_unbounded_skipped();
   test_merge_bounded_scalar_stores();
   test_robust2_coalesced_vector_stores_shared_tail();
   test_merge_bounded_scalar_stores_with_readonly_and_then_alu();
   glsl_type_singleton_decref();
   return 0;
}
