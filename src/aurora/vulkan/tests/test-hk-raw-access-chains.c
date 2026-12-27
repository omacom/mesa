/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests VK_NV_raw_access_chains (OpRawAccessChainNV) lowering in Borealis:
 * - RobustnessPerElementNV routes multi-component bounded loads through
 *   lower_load_global_constant_offset_instr() on soft-fault targets (preamble-
 *   hoistable usub_sat limit + zero-latency device_load + single whole-element
 *   ult + bcsel, zero zero-page refs) and lower_load_global_bounded() on
 *   hard-fault targets, and coalesces consecutive bounded vector stores under
 *   a single span check with a per-element (non-scalarized) else fallback.
 * - RobustnessPerComponentNV preserves exact per-component load bounds and
 *   per-component partial-tail store fallback.
 * - Non-overflowing bounds semantics at exact boundaries, partial tails,
 *   null descriptors, and 32-bit wrap-around.
 * - Robustness disabled (unbounded and nullDescriptor-only) and pre-lower
 *   vectorization separation.
 */
#include "../hk_shader.c"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static nir_builder
make_shader(const char *name)
{
   return nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "%s", name);
}

static nir_def *
load_descriptor(nir_builder *b, unsigned offset_B)
{
   nir_def *set = nir_load_preamble(b, 1, 64, .base = 0);
   return nir_load_global_constant(
      b, 4, 32, nir_iadd_imm(b, set, offset_B),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                           ACCESS_BUFFER_DESCRIPTOR_AGX),
      .align_mul = 16);
}

struct lower_counts {
   unsigned load_global_vec;
   unsigned load_global_scalar;
   unsigned load_global_bounded;
   unsigned store_global_vec;
   unsigned store_global_scalar;
   unsigned bounds_agx;
   unsigned bounds_lt_agx;
   unsigned usub_sat;
   unsigned ult;
   unsigned bcsel_vec;
   unsigned ifs;
   unsigned zero_page_refs;
};

static struct lower_counts
count_nir(nir_shader *nir)
{
   struct lower_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            c.ifs++;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 64 && lc->def.num_components == 1 &&
                   lc->value[0].u64 == AGX_ZERO_PAGE_ADDRESS)
                  c.zero_page_refs++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_global) {
                  if (in->num_components > 1)
                     c.load_global_vec++;
                  else
                     c.load_global_scalar++;
               } else if (in->intrinsic == nir_intrinsic_load_global_bounded) {
                  c.load_global_bounded++;
               } else if (in->intrinsic == nir_intrinsic_store_global) {
                  if (in->num_components > 1)
                     c.store_global_vec++;
                  else
                     c.store_global_scalar++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bounds_agx)
                  c.bounds_agx++;
               else if (alu->op == nir_op_bounds_lt_agx)
                  c.bounds_lt_agx++;
               else if (alu->op == nir_op_usub_sat)
                  c.usub_sat++;
               else if (alu->op == nir_op_ult)
                  c.ult++;
               else if (alu->op == nir_op_bcsel && alu->def.num_components > 1)
                  c.bcsel_vec++;
            }
         }
      }
   }
   return c;
}

static bool
compile_chip(nir_shader *nir, enum agx_isa_encoding enc, enum agx_chip chip)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   if (enc == AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir(clone);
   else if (enc == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5(clone);
   else
      agx_preprocess_nir_native(clone, chip);
   nir_shader_intrinsics_pass(clone, hk_lower_base_global_invocation_id,
                              nir_metadata_control_flow, NULL);

   struct agx_shader_key key = {
      .dev = { .encoding = enc, .chip = chip },
      .reserved_preamble = 32,
   };
   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(clone, &key, &part);
   free(part.binary);
   ralloc_free(clone);
   return ok;
}

/* Replace load_vulkan_descriptor(vulkan_resource_index(set, binding)) with
 * synthetic 64bit_bounded_global / 64bit_global_32bit_offset preamble
 * descriptors so tests exercise the full SPIR-V -> Borealis pipeline without
 * needing a live Vulkan device. */
static void
replace_descriptors_with_preamble(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_vulkan_descriptor)
               continue;
            nir_intrinsic_instr *idx = nir_src_as_intrinsic(in->src[0]);
            unsigned binding =
               (idx && idx->intrinsic == nir_intrinsic_vulkan_resource_index)
                  ? nir_intrinsic_binding(idx)
                  : 0;
            unsigned base_u = binding * 8;
            b.cursor = nir_before_instr(instr);
            nir_def *lo = nir_load_preamble(&b, 1, 32, .base = base_u);
            nir_def *hi = nir_load_preamble(&b, 1, 32, .base = base_u + 2);
            nir_def *sz = nir_load_preamble(&b, 1, 32, .base = base_u + 4);
            nir_def *desc = nir_vec4(&b, lo, hi, sz, nir_imm_int(&b, 0));
            nir_def_replace(&in->def, desc);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   nir_opt_dce(nir);
}

/* Same spirv-val-verified modules as raw_access_chains.cpp. */
static const uint32_t spv_per_element_ssbo[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000017, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
   0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
   0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
   0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
   0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
   0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000a, 0x00000009, 0x00000003, 0x00040017,
   0x0000000b, 0x00000009, 0x00000004, 0x0003001d, 0x00000005, 0x00000009, 0x0003001e, 0x00000006,
   0x00000005, 0x00040020, 0x0000000c, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c,
   0x0000000b, 0x00040020, 0x0000000e, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000e, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000c, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000c, 0x00000004,
   0x0000000c, 0x0004002b, 0x00000009, 0x0000000f, 0x00000018, 0x0004002b, 0x00000009, 0x00000010,
   0x00000008, 0x00050036, 0x00000007, 0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x00000011,
   0x0004003d, 0x0000000a, 0x00000012, 0x00000002, 0x00050051, 0x00000009, 0x00000013, 0x00000012,
   0x00000000, 0x00081516, 0x0000000d, 0x00000014, 0x00000003, 0x0000000f, 0x00000013, 0x00000010,
   0x00000002, 0x0006003d, 0x0000000b, 0x00000015, 0x00000014, 0x00000002, 0x00000004, 0x00081516,
   0x0000000d, 0x00000016, 0x00000004, 0x0000000f, 0x00000013, 0x00000010, 0x00000002, 0x0005003e,
   0x00000016, 0x00000015, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

static const uint32_t spv_per_component_bab[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000016, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
   0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
   0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
   0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
   0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
   0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000a, 0x00000009, 0x00000003, 0x00040017,
   0x0000000b, 0x00000009, 0x00000004, 0x0003001d, 0x00000005, 0x00000009, 0x0003001e, 0x00000006,
   0x00000005, 0x00040020, 0x0000000c, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c,
   0x0000000b, 0x00040020, 0x0000000e, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000e, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000c, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000c, 0x00000004,
   0x0000000c, 0x0004002b, 0x00000009, 0x0000000f, 0x00000000, 0x00050036, 0x00000007, 0x00000001,
   0x00000000, 0x00000008, 0x000200f8, 0x00000010, 0x0004003d, 0x0000000a, 0x00000011, 0x00000002,
   0x00050051, 0x00000009, 0x00000012, 0x00000011, 0x00000000, 0x00081516, 0x0000000d, 0x00000013,
   0x00000003, 0x0000000f, 0x0000000f, 0x00000012, 0x00000001, 0x0006003d, 0x0000000b, 0x00000014,
   0x00000013, 0x00000002, 0x00000004, 0x00081516, 0x0000000d, 0x00000015, 0x00000004, 0x0000000f,
   0x0000000f, 0x00000012, 0x00000001, 0x0005003e, 0x00000015, 0x00000014, 0x00000002, 0x00000004,
   0x000100fd, 0x00010038,
};

static const uint32_t spv_no_bounds_ssbo[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000017, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
   0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
   0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
   0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
   0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
   0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
   0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00040015,
   0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000a, 0x00000009, 0x00000003, 0x00040017,
   0x0000000b, 0x00000009, 0x00000004, 0x0003001d, 0x00000005, 0x00000009, 0x0003001e, 0x00000006,
   0x00000005, 0x00040020, 0x0000000c, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c,
   0x0000000b, 0x00040020, 0x0000000e, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000e, 0x00000002,
   0x00000001, 0x0004003b, 0x0000000c, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000c, 0x00000004,
   0x0000000c, 0x0004002b, 0x00000009, 0x0000000f, 0x00000000, 0x0004002b, 0x00000009, 0x00000010,
   0x00000010, 0x00050036, 0x00000007, 0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x00000011,
   0x0004003d, 0x0000000a, 0x00000012, 0x00000002, 0x00050051, 0x00000009, 0x00000013, 0x00000012,
   0x00000000, 0x00081516, 0x0000000d, 0x00000014, 0x00000003, 0x00000010, 0x00000013, 0x0000000f,
   0x00000000, 0x0006003d, 0x0000000b, 0x00000015, 0x00000014, 0x00000002, 0x00000004, 0x00081516,
   0x0000000d, 0x00000016, 0x00000004, 0x00000010, 0x00000013, 0x0000000f, 0x00000000, 0x0005003e,
   0x00000016, 0x00000015, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
};

static const uint32_t spv_varptr_desc_indexing[] = {
   0x07230203, 0x00010600, 0x00070000, 0x00000026, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
   0x00001159, 0x00020011, 0x000014b6, 0x00020011, 0x000014bc, 0x00020011, 0x00001526, 0x0008000a,
   0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961, 0x00000000, 0x0003000e,
   0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
   0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
   0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005, 0x00000006, 0x00000004,
   0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000, 0x00000023, 0x00000000,
   0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003, 0x00000021, 0x00000000,
   0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000001,
   0x00030047, 0x00000007, 0x000014b4, 0x00020013, 0x00000008, 0x00030021, 0x00000009, 0x00000008,
   0x00020014, 0x0000000a, 0x00040015, 0x0000000b, 0x00000020, 0x00000000, 0x00040017, 0x0000000c,
   0x0000000b, 0x00000003, 0x00040017, 0x0000000d, 0x0000000b, 0x00000004, 0x0003001d, 0x00000005,
   0x0000000b, 0x0003001e, 0x00000006, 0x00000005, 0x0003001d, 0x0000000e, 0x00000006, 0x00040020,
   0x0000000f, 0x0000000c, 0x0000000e, 0x00040020, 0x00000010, 0x0000000c, 0x00000006, 0x00040020,
   0x00000011, 0x0000000c, 0x0000000b, 0x00040020, 0x00000012, 0x0000000c, 0x0000000d, 0x00040020,
   0x00000013, 0x00000001, 0x0000000c, 0x0004003b, 0x00000013, 0x00000002, 0x00000001, 0x0004003b,
   0x0000000f, 0x00000003, 0x0000000c, 0x0004003b, 0x00000010, 0x00000004, 0x0000000c, 0x0004002b,
   0x0000000b, 0x00000014, 0x00000000, 0x0004002b, 0x0000000b, 0x00000015, 0x00000001, 0x0004002b,
   0x0000000b, 0x00000016, 0x00000004, 0x0004002b, 0x0000000b, 0x00000017, 0x00000010, 0x00050036,
   0x00000008, 0x00000001, 0x00000000, 0x00000009, 0x000200f8, 0x00000018, 0x0004003d, 0x0000000c,
   0x00000019, 0x00000002, 0x00050051, 0x0000000b, 0x0000001a, 0x00000019, 0x00000000, 0x000500aa,
   0x0000000a, 0x0000001b, 0x0000001a, 0x00000014, 0x00050041, 0x00000010, 0x00000007, 0x00000003,
   0x0000001a, 0x00050041, 0x00000010, 0x0000001c, 0x00000003, 0x00000015, 0x000600a9, 0x00000010,
   0x0000001d, 0x0000001b, 0x00000007, 0x0000001c, 0x00081516, 0x00000011, 0x0000001e, 0x0000001d,
   0x00000016, 0x0000001a, 0x00000014, 0x00000001, 0x0006003d, 0x0000000b, 0x0000001f, 0x0000001e,
   0x00000002, 0x00000004, 0x00081516, 0x00000011, 0x00000020, 0x00000004, 0x00000016, 0x0000001a,
   0x00000014, 0x00000001, 0x0005003e, 0x00000020, 0x0000001f, 0x00000002, 0x00000004, 0x00081516,
   0x00000012, 0x00000021, 0x00000007, 0x00000017, 0x0000001a, 0x00000014, 0x00000002, 0x00081516,
   0x00000012, 0x00000022, 0x0000001c, 0x00000017, 0x0000001a, 0x00000014, 0x00000002, 0x000600a9,
   0x00000012, 0x00000023, 0x0000001b, 0x00000021, 0x00000022, 0x0006003d, 0x0000000d, 0x00000024,
   0x00000023, 0x00000002, 0x00000004, 0x00081516, 0x00000012, 0x00000025, 0x00000004, 0x00000017,
   0x0000001a, 0x00000014, 0x00000002, 0x0005003e, 0x00000025, 0x00000024, 0x00000002, 0x00000004,
   0x000100fd, 0x00010038,
};

static nir_shader *
parse_spv_raw(const uint32_t *words, size_t count, nir_address_format ssbo_fmt)
{
   struct spirv_capabilities caps = {
      .Shader = true,
      .VariablePointersStorageBuffer = true,
      .RuntimeDescriptorArray = true,
      .StorageBufferArrayNonUniformIndexing = true,
      .ShaderNonUniform = true,
      .UntypedPointersKHR = true,
      .RawAccessChainsNV = true,
   };
   struct spirv_to_nir_options opts = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ssbo_addr_format = ssbo_fmt,
      .ubo_addr_format = ssbo_fmt,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 16,
      .min_ubo_alignment = 16,
      .skip_os_break_in_debug_build = true,
   };
   return spirv_to_nir(words, count, NULL, MESA_SHADER_COMPUTE,
                       "main", &opts, &agx_nir_options);
}

static nir_shader *
parse_spv(const uint32_t *words, size_t count, nir_address_format ssbo_fmt)
{
   nir_shader *nir = parse_spv_raw(words, count, ssbo_fmt);
   CHECK(nir != NULL);
   nir_lower_system_values(nir);
   nir_lower_compute_system_values(nir, NULL);
   replace_descriptors_with_preamble(nir);
   return nir;
}

static void
test_per_element_soft_and_hard_fault(void)
{
   for (unsigned sf = 0; sf < 2; sf++) {
      const bool soft_fault = sf != 0;
      nir_shader *nir = parse_spv(spv_per_element_ssbo,
                                  ARRAY_SIZE(spv_per_element_ssbo),
                                  nir_address_format_64bit_bounded_global);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         nir, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo,
                                  nir_address_format_64bit_bounded_global));
      nir_validate_shader(nir, "per-element explicit io");

      struct lower_counts c_before = count_nir(nir);

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = soft_fault,
         .storage_result_select = soft_fault,
      };
      CHECK(nir_shader_intrinsics_pass(
         nir, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(nir, "per-element bounded load lower");

      struct lower_counts c = count_nir(nir);
      /* Single vector load (zero per-component bounds_agx) and single guarded
       * vector store (zero partial-tail scalar fallbacks). Soft-fault emits
       * post-load ult + vector bcsel with zero-latency device_load and zero
       * zero-page refs; hard-fault uses lower_load_global_bounded zero-page
       * muxing. */
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_vec == 1);
      CHECK(c.load_global_scalar == 0);
      CHECK(c.bounds_agx == 0);
      CHECK(c.bounds_lt_agx == 0);
      CHECK(c.usub_sat - c_before.usub_sat == 1);
      CHECK(c.ult - c_before.ult == 1);
      CHECK(c.usub_sat == 2); /* 1 for load + 1 for store */
      if (soft_fault) {
         CHECK(c.zero_page_refs == 0);
         CHECK(c.bcsel_vec == 1);
      } else {
         CHECK(c.zero_page_refs > 0);
         CHECK(c.bcsel_vec == 0);
      }
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 0);
      CHECK(c.ifs == 1);

      /* Verify AGX2, AGX3B (G17P), and AGX3C (G17S) compile cleanly. */
      CHECK(compile_chip(nir, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G));
      CHECK(compile_chip(nir, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_chip(nir, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(nir);
   }
}

static void
test_per_component_preserves_scalar_robustness(void)
{
   nir_shader *nir = parse_spv(spv_per_component_bab,
                               ARRAY_SIZE(spv_per_component_bab),
                               nir_address_format_64bit_bounded_global);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      nir, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo,
                               nir_address_format_64bit_bounded_global));
   nir_validate_shader(nir, "per-component explicit io");

   struct global_load_lowering state = {
      .fold_field = false,
      .soft_fault = true,
      .storage_result_select = true,
   };
   CHECK(nir_shader_intrinsics_pass(
      nir, lower_load_global_constant_offset_instr, nir_metadata_none, &state));
   nir_validate_shader(nir, "per-component bounded load lower");

   struct lower_counts c = count_nir(nir);
   /* PerComponentNV keeps 4 per-component load checks and preserves the
    * partial-tail scalar store fallback (3 scalar stores in the else ladder)
    * so in-bounds components write cleanly without corrupting OOB lanes. */
   CHECK(c.load_global_bounded == 0);
   CHECK(c.bounds_agx + c.bounds_lt_agx == 4);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 3);
   CHECK(c.ifs == 4); /* 1 fast-path vector if + 3 nested scalar tail ifs */

   CHECK(compile_chip(nir, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
   ralloc_free(nir);
}

static bool
eval_per_element_in_bounds(uint32_t stride, uint32_t index, uint32_t offset,
                           unsigned vec_comps, uint32_t bound)
{
   nir_builder b = make_shader("eval-rawac-bounds");
   nir_def *base = nir_imm_int64(&b, 0x100000000ull);
   nir_def *byte_off =
      nir_iadd(&b, nir_amul_imm(&b, nir_imm_int(&b, index), stride),
               nir_imm_int(&b, offset));
   nir_def *val = nir_load_global_bounded(
      &b, vec_comps, 32, base, byte_off, nir_imm_int(&b, bound),
      .align_mul = 4, .access = ACCESS_ROBUST_PER_ELEMENT);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(val);
   b.cursor = nir_before_instr(&intr->instr);
   nir_def *ok = check_in_bounds(&b, intr);
   nir_store_global(&b, nir_b2i32(&b, ok), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);
   nir_instr_remove(&intr->instr);
   nir_opt_constant_folding(b.shader);

   bool result = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_global) {
            nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
            CHECK(nir_src_is_const(st->src[0]));
            result = nir_src_as_uint(st->src[0]) != 0;
         }
      }
   }
   ralloc_free(b.shader);
   return result;
}

static void
test_bounds_edge_cases(void)
{
   /* Stride=24, idx=2, off=8 -> byte_off=56, vec4=16B -> end=72. */
   CHECK(eval_per_element_in_bounds(24, 2, 8, 4, 72));
   CHECK(!eval_per_element_in_bounds(24, 2, 8, 4, 71));
   CHECK(!eval_per_element_in_bounds(24, 2, 8, 4, 64));
   CHECK(!eval_per_element_in_bounds(24, 2, 8, 4, 0)); /* null descriptor */

   /* Partial tail: stride=16, idx=1, off=0, vec4=16B, bound=24 -> OOB. */
   CHECK(!eval_per_element_in_bounds(16, 1, 0, 4, 24));
   CHECK(eval_per_element_in_bounds(16, 1, 0, 2, 24)); /* vec2 [16,24) fits */

   /* 32-bit wrap near UINT32_MAX must NEVER falsely pass in-bounds. */
   CHECK(!eval_per_element_in_bounds(0, 0, 0xfffffffcu, 4, 0xffffffffu));
   CHECK(!eval_per_element_in_bounds(0, 0, 0xfffffffcu, 4, 64));

   /* 32-bit wrapping stride*index: 16 * 0x10000001u == 16 (mod 2^32). */
   CHECK(eval_per_element_in_bounds(16, 0x10000001u, 0, 4, 32));
   CHECK(!eval_per_element_in_bounds(16, 0x10000001u, 0, 4, 16));
   CHECK(!eval_per_element_in_bounds(16, 0x10000001u, 0, 4, 0));
}

static void
test_robustness_disabled_and_null_only(void)
{
   const struct vk_pipeline_robustness_state disabled_no_null = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = false,
   };

   /* 1. Non-robust OpRawAccessChainNV (Operands = None) with device robustness
    *    disabled stays unbounded (zero overhead). */
   {
      nir_shader *nir = parse_spv(spv_no_bounds_ssbo,
                                  ARRAY_SIZE(spv_no_bounds_ssbo),
                                  nir_address_format_64bit_global_32bit_offset);
      const struct vk_pipeline_robustness_state eff =
         hk_effective_raw_access_robustness(nir, &disabled_no_null);
      CHECK(eff.storage_buffers ==
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
      const nir_address_format fmt = hk_buffer_addr_format(
         eff.storage_buffers, eff.null_storage_buffer_descriptor, false, false);
      CHECK(fmt == nir_address_format_64bit_global_32bit_offset);

      CHECK(!hk_nir_lower_bounded_ssbo_vector_stores(nir, eff.storage_buffers,
                                                     fmt));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt));
      nir_validate_shader(nir, "unbounded rawac");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_vec == 1);
      CHECK(c.store_global_vec == 1);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.ifs == 0);
      CHECK(c.usub_sat == 0);
      ralloc_free(nir);
   }

   /* 2. Non-robust OpRawAccessChainNV with nullDescriptor enabled uses bounded
    *    format with null-only store guard. */
   {
      struct vk_pipeline_robustness_state null_rs = vk_robustness_disabled;
      null_rs.null_storage_buffer_descriptor = true;
      nir_shader *nir = parse_spv(spv_no_bounds_ssbo,
                                  ARRAY_SIZE(spv_no_bounds_ssbo),
                                  nir_address_format_64bit_bounded_global);
      const struct vk_pipeline_robustness_state eff =
         hk_effective_raw_access_robustness(nir, &null_rs);
      CHECK(eff.storage_buffers ==
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
      const nir_address_format fmt = hk_buffer_addr_format(
         eff.storage_buffers, eff.null_storage_buffer_descriptor, false, false);
      CHECK(fmt == nir_address_format_64bit_bounded_global);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(nir, eff.storage_buffers,
                                                    fmt));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt));
      nir_validate_shader(nir, "null-only rawac");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_bounded == 4);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 0);
      CHECK(c.ifs == 1);
      ralloc_free(nir);
   }
}

static void
test_device_robustness_disabled_enforces_raw_access_bounds(void)
{
   const struct vk_pipeline_robustness_state disabled_no_null = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .null_storage_buffer_descriptor = false,
   };

   /* 1. RobustnessPerComponentNV under device robustBufferAccess = false:
    *    must upgrade to ROBUST_BUFFER_ACCESS_2 and emit per-component bounds
    *    checks on both loads and stores. */
   {
      nir_shader *nir = parse_spv(spv_per_component_bab,
                                  ARRAY_SIZE(spv_per_component_bab),
                                  nir_address_format_64bit_global_32bit_offset);
      const struct vk_pipeline_robustness_state eff =
         hk_effective_raw_access_robustness(nir, &disabled_no_null);
      CHECK(eff.storage_buffers ==
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
      const nir_address_format fmt = hk_buffer_addr_format(
         eff.storage_buffers, eff.null_storage_buffer_descriptor, false, false);
      CHECK(fmt == nir_address_format_64bit_bounded_global);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(nir, eff.storage_buffers,
                                                    fmt));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt));

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(nir_shader_intrinsics_pass(
         nir, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(nir, "disabled-dev per-component");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_scalar == 4);
      CHECK(c.bounds_lt_agx == 4);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      CHECK(c.ifs == 4);
      ralloc_free(nir);
   }

   /* 2. RobustnessPerElementNV under device robustBufferAccess = false:
    *    must upgrade to ROBUST_BUFFER_ACCESS_2 and emit a single whole-element
    *    bounded check for both load and store. */
   {
      nir_shader *nir = parse_spv(spv_per_element_ssbo,
                                  ARRAY_SIZE(spv_per_element_ssbo),
                                  nir_address_format_64bit_global_32bit_offset);
      const struct vk_pipeline_robustness_state eff =
         hk_effective_raw_access_robustness(nir, &disabled_no_null);
      CHECK(eff.storage_buffers ==
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
      const nir_address_format fmt = hk_buffer_addr_format(
         eff.storage_buffers, eff.null_storage_buffer_descriptor, false, false);
      CHECK(fmt == nir_address_format_64bit_bounded_global);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(nir, eff.storage_buffers,
                                                    fmt));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt));

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(nir_shader_intrinsics_pass(
         nir, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(nir, "disabled-dev per-element");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_vec == 1);
      CHECK(c.load_global_scalar == 0);
      CHECK(c.bounds_agx == 0);
      CHECK(c.bounds_lt_agx == 0);
      CHECK(c.zero_page_refs == 0);
      CHECK(c.bcsel_vec == 1);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 0);
      CHECK(c.ifs == 1);
      CHECK(c.usub_sat == 2);
      ralloc_free(nir);
   }

   /* 3. VariablePointers (OpSelect on base SSBO pointers and on
    *    OpRawAccessChainNV pointers) + descriptor indexing (NonUniform) under
    *    device robustBufferAccess = false: preserves ACCESS_ROBUST_PER_* and
    *    ACCESS_NON_UNIFORM and enforces bounded loads/stores. */
   {
      nir_shader *nir = parse_spv(spv_varptr_desc_indexing,
                                  ARRAY_SIZE(spv_varptr_desc_indexing),
                                  nir_address_format_64bit_global_32bit_offset);
      bool saw_per_comp_non_uniform = false;
      bool saw_per_elem_non_uniform = false;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_load_deref)
                  continue;
               enum gl_access_qualifier acc = nir_intrinsic_access(in);
               if ((acc & ACCESS_ROBUST_PER_COMPONENT) &&
                   (acc & ACCESS_NON_UNIFORM))
                  saw_per_comp_non_uniform = true;
               if ((acc & ACCESS_ROBUST_PER_ELEMENT) &&
                   (acc & ACCESS_NON_UNIFORM))
                  saw_per_elem_non_uniform = true;
            }
         }
      }
      CHECK(saw_per_comp_non_uniform);
      CHECK(saw_per_elem_non_uniform);

      const struct vk_pipeline_robustness_state eff =
         hk_effective_raw_access_robustness(nir, &disabled_no_null);
      CHECK(eff.storage_buffers ==
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
      const nir_address_format fmt = hk_buffer_addr_format(
         eff.storage_buffers, eff.null_storage_buffer_descriptor, false, false);
      CHECK(fmt == nir_address_format_64bit_bounded_global);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(nir, eff.storage_buffers,
                                                    fmt));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo, fmt));

      struct lower_counts c_before = count_nir(nir);

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(nir_shader_intrinsics_pass(
         nir, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(nir, "disabled-dev varptr desc-indexing");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_scalar == 1);
      CHECK(c.bounds_lt_agx == 1);
      CHECK(c.load_global_vec == 1);
      CHECK(c.zero_page_refs == 0);
      CHECK(c.bcsel_vec - c_before.bcsel_vec == 1);
      CHECK(c.store_global_scalar == 1);
      CHECK(c.store_global_vec == 1);
      CHECK(c.ifs == 2);
      CHECK(compile_chip(nir, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      ralloc_free(nir);
   }
}

static void
test_pre_lower_vectorize_does_not_merge_per_element(void)
{
   nir_builder b = make_shader("rawac-no-merge");
   nir_def *desc = load_descriptor(&b, 0);
   const struct glsl_type *uvec2_t = glsl_vector_type(GLSL_TYPE_UINT, 2);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
   nir_deref_instr *d0 =
      nir_build_deref_cast(&b, &root->def, nir_var_mem_ssbo, uvec2_t, 0);
   nir_deref_instr *off8 =
      nir_build_deref_ptr_as_array(&b, root, nir_imm_int(&b, 8));
   nir_deref_instr *d1 =
      nir_build_deref_cast(&b, &off8->def, nir_var_mem_ssbo, uvec2_t, 0);

   nir_def *v0 =
      nir_load_deref_with_access(&b, d0, ACCESS_ROBUST_PER_ELEMENT);
   nir_def *v1 =
      nir_load_deref_with_access(&b, d1, ACCESS_ROBUST_PER_ELEMENT);
   nir_store_global(&b, nir_iadd(&b, v0, v1), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 8);

   /* Adjacent PerElement loads belong to distinct elements and must NOT merge. */
   hk_nir_pre_lower_vectorize(b.shader, nir_var_mem_ssbo, nir_var_mem_ssbo,
                              false, true);
   nir_validate_shader(b.shader, "rawac-no-merge");

   unsigned load_derefs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_deref) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            CHECK(in->num_components == 2);
            CHECK(nir_intrinsic_access(in) & ACCESS_ROBUST_PER_ELEMENT);
            load_derefs++;
         }
      }
   }
   CHECK(load_derefs == 2);
   ralloc_free(b.shader);

   /* Adjacent PerComponent + non-robust loads must also NOT merge. */
   nir_builder b2 = make_shader("rawac-no-merge-per-comp");
   nir_def *desc2 = load_descriptor(&b2, 0);
   nir_deref_instr *r2 =
      nir_build_deref_cast(&b2, desc2, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
   nir_deref_instr *c0 =
      nir_build_deref_cast(&b2, &r2->def, nir_var_mem_ssbo, glsl_uint_type(), 0);
   nir_deref_instr *o4 =
      nir_build_deref_ptr_as_array(&b2, r2, nir_imm_int(&b2, 4));
   nir_deref_instr *c1 =
      nir_build_deref_cast(&b2, &o4->def, nir_var_mem_ssbo, glsl_uint_type(), 0);
   nir_def *s0 = nir_load_deref_with_access(&b2, c0, ACCESS_ROBUST_PER_COMPONENT);
   nir_def *s1 = nir_load_deref_with_access(&b2, c1, 0);
   nir_store_global(&b2, nir_iadd(&b2, s0, s1), nir_imm_int64(&b2, 0x200000000ull),
                    .align_mul = 4);
   hk_nir_pre_lower_vectorize(b2.shader, nir_var_mem_ssbo, 0, false, false);
   nir_validate_shader(b2.shader, "rawac-no-merge-per-comp");

   unsigned c_loads = 0;
   nir_foreach_block(block, b2.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_deref) {
            CHECK(nir_instr_as_intrinsic(instr)->num_components == 1);
            c_loads++;
         }
      }
   }
   CHECK(c_loads == 2);
   ralloc_free(b2.shader);
}

static void
test_untyped_base_and_invalid_operands_rejected(void)
{
   /* 1. Untyped OpUntypedVariableKHR Base in OpRawAccessChainNV must fail
    *    cleanly without dereferencing NULL pointed type. */
   static const uint32_t spv_untyped_base_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000000f, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001179, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x5f52484b, 0x79746e75, 0x5f646570,
      0x6e696f70, 0x73726574, 0x00000000, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363,
      0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
      0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004,
      0x00000002, 0x00050048, 0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002,
      0x00000022, 0x00000000, 0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005,
      0x00030021, 0x00000006, 0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x0003001d,
      0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00031141, 0x00000008, 0x0000000c,
      0x00040020, 0x00000009, 0x0000000c, 0x00000007, 0x00051142, 0x00000008, 0x00000002, 0x0000000c,
      0x00000004, 0x0004002b, 0x00000007, 0x0000000a, 0x00000000, 0x0004002b, 0x00000007, 0x0000000b,
      0x00000004, 0x00050036, 0x00000005, 0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000c,
      0x00081516, 0x00000009, 0x0000000d, 0x00000002, 0x0000000b, 0x0000000a, 0x0000000a, 0x00000002,
      0x0006003d, 0x00000007, 0x0000000e, 0x0000000d, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   CHECK(parse_spv_raw(spv_untyped_base_rawac,
                       ARRAY_SIZE(spv_untyped_base_rawac),
                       nir_address_format_64bit_bounded_global) == NULL);

   /* 2. Reserved RawAccessChainOperands bit (0x4) must be rejected. */
   {
      uint32_t bad[ARRAY_SIZE(spv_per_element_ssbo)];
      memcpy(bad, spv_per_element_ssbo, sizeof(bad));
      bool patched = false;
      for (size_t i = 5; i + 7 < ARRAY_SIZE(bad);) {
         uint32_t op = bad[i] & 0xffffu;
         uint32_t wc = bad[i] >> 16;
         if (op == 5398 && wc == 8) {
            bad[i + 7] = 0x4u;
            patched = true;
            break;
         }
         i += wc;
      }
      CHECK(patched);
      CHECK(parse_spv_raw(bad, ARRAY_SIZE(bad),
                          nir_address_format_64bit_bounded_global) == NULL);
   }

   /* 3. Float Index and float Offset must be rejected. */
   static const uint32_t spv_float_index_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000011, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
      0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004, 0x00000002, 0x00050048,
      0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002, 0x00000022, 0x00000000,
      0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005, 0x00030021, 0x00000006,
      0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000020,
      0x0003001d, 0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x00000009,
      0x0000000c, 0x00000004, 0x00040020, 0x0000000a, 0x0000000c, 0x00000007, 0x0004003b, 0x00000009,
      0x00000002, 0x0000000c, 0x0004002b, 0x00000007, 0x0000000b, 0x00000000, 0x0004002b, 0x00000007,
      0x0000000c, 0x00000004, 0x0004002b, 0x00000008, 0x0000000d, 0x3f800000, 0x00050036, 0x00000005,
      0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000e, 0x00081516, 0x0000000a, 0x0000000f,
      0x00000002, 0x0000000c, 0x0000000d, 0x0000000b, 0x00000002, 0x0006003d, 0x00000007, 0x00000010,
      0x0000000f, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   CHECK(parse_spv_raw(spv_float_index_rawac,
                       ARRAY_SIZE(spv_float_index_rawac),
                       nir_address_format_64bit_bounded_global) == NULL);

   static const uint32_t spv_float_offset_rawac[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000011, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001,
      0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047, 0x00000004, 0x00000002, 0x00050048,
      0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000002, 0x00000022, 0x00000000,
      0x00040047, 0x00000002, 0x00000021, 0x00000000, 0x00020013, 0x00000005, 0x00030021, 0x00000006,
      0x00000005, 0x00040015, 0x00000007, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000020,
      0x0003001d, 0x00000003, 0x00000007, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x00000009,
      0x0000000c, 0x00000004, 0x00040020, 0x0000000a, 0x0000000c, 0x00000007, 0x0004003b, 0x00000009,
      0x00000002, 0x0000000c, 0x0004002b, 0x00000007, 0x0000000b, 0x00000000, 0x0004002b, 0x00000007,
      0x0000000c, 0x00000004, 0x0004002b, 0x00000008, 0x0000000d, 0x3f800000, 0x00050036, 0x00000005,
      0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x0000000e, 0x00081516, 0x0000000a, 0x0000000f,
      0x00000002, 0x0000000c, 0x0000000b, 0x0000000d, 0x00000002, 0x0006003d, 0x00000007, 0x00000010,
      0x0000000f, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   CHECK(parse_spv_raw(spv_float_offset_rawac,
                       ARRAY_SIZE(spv_float_offset_rawac),
                       nir_address_format_64bit_bounded_global) == NULL);
}

static void
test_select_and_phi_mixed_robustness_prefers_per_component(void)
{
   /* 1. OpSelect combining RobustnessPerElementNV and RobustnessPerComponentNV:
    *    ACCESS_ROBUST_PER_COMPONENT must supersede ACCESS_ROBUST_PER_ELEMENT,
    *    and Borealis lowering must emit per-component load/store checks. */
   static const uint32_t spv_select_mixed_robustness[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001159, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363,
      0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001,
      0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c,
      0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048,
      0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000,
      0x00040047, 0x00000003, 0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000,
      0x00040047, 0x00000004, 0x00000021, 0x00000001, 0x00020013, 0x00000007, 0x00030021, 0x00000008,
      0x00000007, 0x00020014, 0x00000009, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x00040017,
      0x0000000b, 0x0000000a, 0x00000003, 0x00040017, 0x0000000c, 0x0000000a, 0x00000004, 0x0003001d,
      0x00000005, 0x0000000a, 0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x0000000d, 0x0000000c,
      0x00000006, 0x00040020, 0x0000000e, 0x0000000c, 0x0000000c, 0x00040020, 0x0000000f, 0x00000001,
      0x0000000b, 0x0004003b, 0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d, 0x00000003,
      0x0000000c, 0x0004003b, 0x0000000d, 0x00000004, 0x0000000c, 0x0004002b, 0x0000000a, 0x00000010,
      0x00000000, 0x0004002b, 0x0000000a, 0x00000011, 0x00000010, 0x00050036, 0x00000007, 0x00000001,
      0x00000000, 0x00000008, 0x000200f8, 0x00000012, 0x0004003d, 0x0000000b, 0x00000013, 0x00000002,
      0x00050051, 0x0000000a, 0x00000014, 0x00000013, 0x00000000, 0x000500aa, 0x00000009, 0x00000015,
      0x00000014, 0x00000010, 0x00081516, 0x0000000e, 0x00000016, 0x00000003, 0x00000011, 0x00000014,
      0x00000010, 0x00000002, 0x00081516, 0x0000000e, 0x00000017, 0x00000003, 0x00000010, 0x00000010,
      0x00000014, 0x00000001, 0x000600a9, 0x0000000e, 0x00000018, 0x00000015, 0x00000016, 0x00000017,
      0x0006003d, 0x0000000c, 0x00000019, 0x00000018, 0x00000002, 0x00000004, 0x00081516, 0x0000000e,
      0x0000001a, 0x00000004, 0x00000011, 0x00000014, 0x00000010, 0x00000002, 0x00081516, 0x0000000e,
      0x0000001b, 0x00000004, 0x00000010, 0x00000010, 0x00000014, 0x00000001, 0x000600a9, 0x0000000e,
      0x0000001c, 0x00000015, 0x0000001a, 0x0000001b, 0x0005003e, 0x0000001c, 0x00000019, 0x00000002,
      0x00000004, 0x000100fd, 0x00010038,
   };
   {
      nir_shader *nir = parse_spv(spv_select_mixed_robustness,
                                  ARRAY_SIZE(spv_select_mixed_robustness),
                                  nir_address_format_64bit_bounded_global);
      unsigned loads = 0, stores = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_deref) {
                  enum gl_access_qualifier acc = nir_intrinsic_access(in);
                  CHECK(acc & ACCESS_ROBUST_PER_COMPONENT);
                  CHECK(!(acc & ACCESS_ROBUST_PER_ELEMENT));
                  loads++;
               } else if (in->intrinsic == nir_intrinsic_store_deref) {
                  enum gl_access_qualifier acc = nir_intrinsic_access(in);
                  CHECK(acc & ACCESS_ROBUST_PER_COMPONENT);
                  CHECK(!(acc & ACCESS_ROBUST_PER_ELEMENT));
                  stores++;
               }
            }
         }
      }
      CHECK(loads == 1 && stores == 1);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         nir, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      CHECK(nir_lower_explicit_io(nir, nir_var_mem_ssbo,
                                  nir_address_format_64bit_bounded_global));

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(nir_shader_intrinsics_pass(
         nir, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(nir, "select mixed robustness");

      struct lower_counts c = count_nir(nir);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global_vec == 0);
      CHECK(c.load_global_scalar == 4);
      CHECK(c.bounds_lt_agx == 4);
      CHECK(c.zero_page_refs == 0);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      CHECK(c.ifs == 4);
      ralloc_free(nir);
   }

   /* 2. OpPhi combining NonUniform RobustnessPerElementNV and
    *    RobustnessPerComponentNV preserves both NonUniform and PerComponent
    *    and drops PerElement. */
   static const uint32_t spv_phi_mixed_robustness[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000001e, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001159, 0x00020011, 0x000014b5, 0x00020011, 0x00001526, 0x0008000a, 0x5f565053, 0x725f564e,
      0x615f7761, 0x73656363, 0x68635f73, 0x736e6961, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
      0x0008000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004,
      0x00060010, 0x00000001, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000002,
      0x0000000b, 0x0000001c, 0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006,
      0x00000002, 0x00050048, 0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003,
      0x00000022, 0x00000000, 0x00040047, 0x00000003, 0x00000021, 0x00000000, 0x00040047, 0x00000004,
      0x00000022, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000001, 0x00030047, 0x00000007,
      0x000014b4, 0x00020013, 0x00000008, 0x00030021, 0x00000009, 0x00000008, 0x00020014, 0x0000000a,
      0x00040015, 0x0000000b, 0x00000020, 0x00000000, 0x00040017, 0x0000000c, 0x0000000b, 0x00000003,
      0x00040017, 0x0000000d, 0x0000000b, 0x00000004, 0x0003001d, 0x00000005, 0x0000000b, 0x0003001e,
      0x00000006, 0x00000005, 0x00040020, 0x0000000e, 0x0000000c, 0x00000006, 0x00040020, 0x0000000f,
      0x0000000c, 0x0000000d, 0x00040020, 0x00000010, 0x00000001, 0x0000000c, 0x0004003b, 0x00000010,
      0x00000002, 0x00000001, 0x0004003b, 0x0000000e, 0x00000003, 0x0000000c, 0x0004003b, 0x0000000e,
      0x00000004, 0x0000000c, 0x0004002b, 0x0000000b, 0x00000011, 0x00000000, 0x0004002b, 0x0000000b,
      0x00000012, 0x00000010, 0x00050036, 0x00000008, 0x00000001, 0x00000000, 0x00000009, 0x000200f8,
      0x00000013, 0x0004003d, 0x0000000c, 0x00000014, 0x00000002, 0x00050051, 0x0000000b, 0x00000015,
      0x00000014, 0x00000000, 0x000500aa, 0x0000000a, 0x00000016, 0x00000015, 0x00000011, 0x000300f7,
      0x00000017, 0x00000000, 0x000400fa, 0x00000016, 0x00000018, 0x00000019, 0x000200f8, 0x00000018,
      0x00081516, 0x0000000f, 0x00000007, 0x00000003, 0x00000012, 0x00000015, 0x00000011, 0x00000002,
      0x000200f9, 0x00000017, 0x000200f8, 0x00000019, 0x00081516, 0x0000000f, 0x0000001a, 0x00000003,
      0x00000011, 0x00000011, 0x00000015, 0x00000001, 0x000200f9, 0x00000017, 0x000200f8, 0x00000017,
      0x000700f5, 0x0000000f, 0x0000001b, 0x00000007, 0x00000018, 0x0000001a, 0x00000019, 0x0006003d,
      0x0000000d, 0x0000001c, 0x0000001b, 0x00000002, 0x00000004, 0x00081516, 0x0000000f, 0x0000001d,
      0x00000004, 0x00000012, 0x00000015, 0x00000011, 0x00000002, 0x0005003e, 0x0000001d, 0x0000001c,
      0x00000002, 0x00000004, 0x000100fd, 0x00010038,
   };
   {
      nir_shader *nir = parse_spv(spv_phi_mixed_robustness,
                                  ARRAY_SIZE(spv_phi_mixed_robustness),
                                  nir_address_format_64bit_bounded_global);
      bool saw_phi_load = false;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_load_deref)
                  continue;
               nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
               if (!deref || !nir_deref_mode_is(deref, nir_var_mem_ssbo))
                  continue;
               enum gl_access_qualifier acc = nir_intrinsic_access(in);
               CHECK(acc & ACCESS_ROBUST_PER_COMPONENT);
               CHECK(!(acc & ACCESS_ROBUST_PER_ELEMENT));
               CHECK(acc & ACCESS_NON_UNIFORM);
               saw_phi_load = true;
            }
         }
      }
      CHECK(saw_phi_load);
      ralloc_free(nir);
   }

   /* 3. Defensive downstream guard: even if both ACCESS_ROBUST_PER_ELEMENT and
    *    ACCESS_ROBUST_PER_COMPONENT appear together in NIR, every Borealis and
    *    explicit-IO pass must enforce per-component semantics. */
   {
      nir_builder b = make_shader("rawac-both-bits-defensive");
      nir_def *desc = load_descriptor(&b, 0);
      const struct glsl_type *uvec4_t = glsl_vector_type(GLSL_TYPE_UINT, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, uvec4_t, 0);
      const enum gl_access_qualifier both =
         (enum gl_access_qualifier)(ACCESS_ROBUST_PER_ELEMENT |
                                    ACCESS_ROBUST_PER_COMPONENT);
      nir_def *val = nir_load_deref_with_access(&b, root, both);
      nir_store_deref_with_access(&b, root, val, 0xf, both);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      CHECK(nir_lower_explicit_io(b.shader, nir_var_mem_ssbo,
                                  nir_address_format_64bit_bounded_global));

      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(nir_shader_intrinsics_pass(
         b.shader, lower_load_global_constant_offset_instr, nir_metadata_none,
         &state));
      nir_validate_shader(b.shader, "both-bits defensive");

      struct lower_counts c = count_nir(b.shader);
      CHECK(c.load_global_vec == 0);
      CHECK(c.load_global_scalar == 4);
      CHECK(c.bounds_lt_agx == 4);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      CHECK(c.ifs == 4);
      ralloc_free(b.shader);
   }

   /* 4. Direct takes_bounded_check() check with both bits set on uvec4 load. */
   {
      nir_builder b = make_shader("rawac-takes-bounded-both-bits");
      nir_def *addr = nir_imm_int64(&b, 0x100000000ull);
      nir_def *off = nir_imm_int(&b, 8);
      nir_def *bound = nir_imm_int(&b, 16);
      const enum gl_access_qualifier both =
         (enum gl_access_qualifier)(ACCESS_ROBUST_PER_ELEMENT |
                                    ACCESS_ROBUST_PER_COMPONENT);
      nir_def *v = nir_load_global_bounded(
         &b, 4, 32, addr, off, bound, .align_mul = 4, .access = both);
      nir_intrinsic_instr *load = nir_def_as_intrinsic(v);
      struct global_load_lowering state = {
         .fold_field = false,
         .soft_fault = true,
         .storage_result_select = true,
      };
      CHECK(!takes_bounded_check(load, &state));
      ralloc_free(b.shader);
   }
}

static void
test_aliased_decoration_clears_inherited_restrict(void)
{
   static const uint32_t spv_aliased_clears_restrict[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000019, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
      0x00001526, 0x0008000a, 0x5f565053, 0x725f564e, 0x615f7761, 0x73656363, 0x68635f73, 0x736e6961,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
      0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b, 0x0000001c, 0x00040047, 0x00000005,
      0x00000006, 0x00000004, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006, 0x00000000,
      0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003,
      0x00000021, 0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000004,
      0x00000021, 0x00000001, 0x00030047, 0x00000007, 0x00000013, 0x00030047, 0x00000008, 0x00000014,
      0x00020013, 0x00000009, 0x00030021, 0x0000000a, 0x00000009, 0x00040015, 0x0000000b, 0x00000020,
      0x00000000, 0x00040017, 0x0000000c, 0x0000000b, 0x00000003, 0x0003001d, 0x00000005, 0x0000000b,
      0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x0000000d, 0x0000000c, 0x00000006, 0x00040020,
      0x0000000e, 0x0000000c, 0x0000000b, 0x00040020, 0x0000000f, 0x00000001, 0x0000000c, 0x0004003b,
      0x0000000f, 0x00000002, 0x00000001, 0x0004003b, 0x0000000d, 0x00000003, 0x0000000c, 0x0004003b,
      0x0000000d, 0x00000004, 0x0000000c, 0x0004002b, 0x0000000b, 0x00000010, 0x00000000, 0x0004002b,
      0x0000000b, 0x00000011, 0x00000004, 0x00050036, 0x00000009, 0x00000001, 0x00000000, 0x0000000a,
      0x000200f8, 0x00000012, 0x0004003d, 0x0000000c, 0x00000013, 0x00000002, 0x00050051, 0x0000000b,
      0x00000014, 0x00000013, 0x00000000, 0x00081516, 0x0000000e, 0x00000007, 0x00000003, 0x00000011,
      0x00000014, 0x00000010, 0x00000002, 0x00081516, 0x0000000e, 0x00000008, 0x00000007, 0x00000011,
      0x00000010, 0x00000010, 0x00000002, 0x0006003d, 0x0000000b, 0x00000015, 0x00000007, 0x00000002,
      0x00000004, 0x0006003d, 0x0000000b, 0x00000016, 0x00000008, 0x00000002, 0x00000004, 0x00050080,
      0x0000000b, 0x00000017, 0x00000015, 0x00000016, 0x00081516, 0x0000000e, 0x00000018, 0x00000004,
      0x00000011, 0x00000014, 0x00000010, 0x00000002, 0x0005003e, 0x00000018, 0x00000017, 0x00000002,
      0x00000004, 0x000100fd, 0x00010038,
   };
   nir_shader *nir = parse_spv(spv_aliased_clears_restrict,
                               ARRAY_SIZE(spv_aliased_clears_restrict),
                               nir_address_format_64bit_bounded_global);
   unsigned seen = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
            if (!deref || !nir_deref_mode_is(deref, nir_var_mem_ssbo))
               continue;
            if (seen == 0)
               CHECK(nir_intrinsic_access(in) & ACCESS_RESTRICT);
            else if (seen == 1)
               CHECK(!(nir_intrinsic_access(in) & ACCESS_RESTRICT));
            seen++;
         }
      }
   }
   CHECK(seen == 2);
   ralloc_free(nir);
}

static nir_def *
make_bounded_ssbo_desc(nir_builder *b, unsigned preamble_base)
{
   nir_def *lo = nir_load_preamble(b, 1, 32, .base = preamble_base);
   nir_def *hi = nir_load_preamble(b, 1, 32, .base = preamble_base + 2);
   nir_def *sz = nir_load_preamble(b, 1, 32, .base = preamble_base + 4);
   return nir_vec4(b, lo, hi, sz, nir_imm_int(b, 0));
}

static unsigned
eval_coalesced_per_element_store_count(unsigned nr_vecs, uint32_t bound)
{
   nir_builder b = make_shader("eval-rawac-coalesce-stores");
   const struct glsl_type *uvec4_t = glsl_vector_type(GLSL_TYPE_UINT, 4);
   nir_def *desc = nir_vec4(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                            nir_imm_int(&b, bound), nir_imm_int(&b, 0));
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
   nir_def *base_off = nir_ishl_imm(
      &b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 6);
   for (unsigned k = 0; k < nr_vecs; k++) {
      nir_def *off = k ? nir_iadd_imm(&b, base_off, k * 16u) : base_off;
      nir_deref_instr *ptr = nir_build_deref_ptr_as_array(&b, root, off);
      nir_deref_instr *elem =
         nir_build_deref_cast(&b, &ptr->def, nir_var_mem_ssbo, uvec4_t, 0);
      nir_def *val = nir_imm_ivec4(&b, k + 1, k + 2, k + 3, k + 4);
      nir_store_deref_with_access(&b, elem, val, 0xf,
                                  ACCESS_ROBUST_PER_ELEMENT);
   }

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "eval-rawac-coalesce-stores");

   /* Specialize invocation id to 0 (off0 = 0) and fold control flow. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_load_global_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&in->def, nir_imm_zero(&b, 3, 32));
         }
      }
   }
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   struct lower_counts c = count_nir(b.shader);
   CHECK(c.store_global_scalar == 0);
   CHECK(c.ifs == 0);
   ralloc_free(b.shader);
   return c.store_global_vec;
}

static void
test_per_element_coalesced_vector_stores(void)
{
   const struct glsl_type *uvec4_t = glsl_vector_type(GLSL_TYPE_UINT, 4);

   /* 1. Two consecutive ACCESS_ROBUST_PER_ELEMENT vec4 stores coalesce under
    *    1 outer span check + 1 whole-element (non-scalarized) else fallback. */
   {
      nir_builder b = make_shader("rawac-coalesce-2vec4");
      nir_def *desc = make_bounded_ssbo_desc(&b, 0);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 5);

      for (unsigned k = 0; k < 2; k++) {
         nir_def *off = k ? nir_iadd_imm(&b, off0, k * 16u) : off0;
         nir_deref_instr *ptr = nir_build_deref_ptr_as_array(&b, root, off);
         nir_deref_instr *elem =
            nir_build_deref_cast(&b, &ptr->def, nir_var_mem_ssbo, uvec4_t, 0);
         nir_def *val = nir_imm_ivec4(&b, k + 1, k + 2, k + 3, k + 4);
         nir_store_deref_with_access(&b, elem, val, 0xf,
                                     ACCESS_ROBUST_PER_ELEMENT);
      }

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "rawac-coalesce-2vec4");

      /* Exactly 1 outer if in function body. */
      unsigned top_ifs = 0;
      nir_if *outer = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if) {
            top_ifs++;
            outer = nir_cf_node_as_if(node);
         }
      }
      CHECK(top_ifs == 1);
      CHECK(outer != NULL);

      /* Fast path (then_list): 2 vec4 stores, 0 scalar stores, 0 nested ifs. */
      unsigned then_vec = 0, then_scalar = 0, then_ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &outer->then_list) {
         if (node->type == nir_cf_node_if) {
            then_ifs++;
         } else if (node->type == nir_cf_node_block) {
            nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_global) {
                  if (in->num_components == 4)
                     then_vec++;
                  else
                     then_scalar++;
               }
            }
         }
      }
      CHECK(then_ifs == 0);
      CHECK(then_vec == 2);
      CHECK(then_scalar == 0);

      /* Fallback (else_list): 1 per-element vec4 guard (elem 0), 0 scalar stores. */
      struct lower_counts c = count_nir(b.shader);
      CHECK(c.ifs == 2); /* 1 outer + 1 inner per-element guard for elem 0 */
      CHECK(c.store_global_vec == 3); /* 2 fast-path + 1 else elem 0 */
      CHECK(c.store_global_scalar == 0);

      CHECK(compile_chip(b.shader, AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G));
      CHECK(compile_chip(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_chip(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }

   /* 2. Boundary exactness for 3 coalesced per-element vec4 stores (48B span):
    *    partial-element bounds drop the straddling element completely with
    *    zero scalar tail writes while preserving all fully in-bounds elements. */
   CHECK(eval_coalesced_per_element_store_count(3, 48) == 3);
   CHECK(eval_coalesced_per_element_store_count(3, 47) == 2);
   CHECK(eval_coalesced_per_element_store_count(3, 40) == 2);
   CHECK(eval_coalesced_per_element_store_count(3, 32) == 2);
   CHECK(eval_coalesced_per_element_store_count(3, 31) == 1);
   CHECK(eval_coalesced_per_element_store_count(3, 24) == 1);
   CHECK(eval_coalesced_per_element_store_count(3, 16) == 1);
   CHECK(eval_coalesced_per_element_store_count(3, 15) == 0);
   CHECK(eval_coalesced_per_element_store_count(3, 0) == 0);

   /* 3. Mixed access (ACCESS_ROBUST_PER_ELEMENT + ACCESS_ROBUST_PER_COMPONENT)
    *    must NOT coalesce across differing robustness semantics. */
   {
      nir_builder b = make_shader("rawac-no-coalesce-mixed");
      nir_def *desc = make_bounded_ssbo_desc(&b, 0);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, glsl_uint8_t_type(), 1);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 5);
      nir_deref_instr *p0 = nir_build_deref_ptr_as_array(&b, root, off0);
      nir_deref_instr *e0 =
         nir_build_deref_cast(&b, &p0->def, nir_var_mem_ssbo, uvec4_t, 0);
      nir_store_deref_with_access(&b, e0, nir_imm_ivec4(&b, 1, 2, 3, 4), 0xf,
                                  ACCESS_ROBUST_PER_ELEMENT);

      nir_deref_instr *p1 =
         nir_build_deref_ptr_as_array(&b, root, nir_iadd_imm(&b, off0, 16u));
      nir_deref_instr *e1 =
         nir_build_deref_cast(&b, &p1->def, nir_var_mem_ssbo, uvec4_t, 0);
      nir_store_deref_with_access(&b, e1, nir_imm_ivec4(&b, 5, 6, 7, 8), 0xf,
                                  ACCESS_ROBUST_PER_COMPONENT);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "rawac-no-coalesce-mixed");

      unsigned top_ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if)
            top_ifs++;
      }
      CHECK(top_ifs == 2); /* kept separate */

      struct lower_counts c = count_nir(b.shader);
      CHECK(c.store_global_vec == 2);
      CHECK(c.store_global_scalar == 3); /* only from the per-component store */
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_per_element_soft_and_hard_fault();
   test_per_component_preserves_scalar_robustness();
   test_bounds_edge_cases();
   test_robustness_disabled_and_null_only();
   test_device_robustness_disabled_enforces_raw_access_bounds();
   test_pre_lower_vectorize_does_not_merge_per_element();
   test_untyped_base_and_invalid_operands_rejected();
   test_select_and_phi_mixed_robustness_prefers_per_component();
   test_aliased_decoration_clears_inherited_restrict();
   test_per_element_coalesced_vector_stores();
   glsl_type_singleton_decref();
   return 0;
}
