/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_test.h"

#include <vector>

class nir_lower_explicit_io_test : public nir_test {
protected:
   nir_lower_explicit_io_test()
      : nir_test::nir_test("nir_lower_explicit_io_test")
   {
      options.has_load_global_bounded = true;
   }

   /* Loads a vec4 from a bounds-checked storage buffer and returns the
    * component counts of the load_global_bounded it lowers to. */
   std::vector<unsigned> lower_ssbo_vec4_load(enum gl_access_qualifier access)
   {
      nir_def *idx = nir_load_local_invocation_index(b);
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *addr = nir_vec4(b, idx, zero, nir_imm_int(b, 64), zero);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         b, addr, nir_var_mem_ssbo, glsl_vec4_type(), 16, 16, 0);
      nir_load_deref_with_access(b, deref, access);

      nir_lower_explicit_io(b->shader, nir_var_mem_ssbo,
                            nir_address_format_64bit_bounded_global);

      std::vector<unsigned> comps;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_bounded)
               comps.push_back(nir_instr_as_intrinsic(instr)->num_components);
         }
      }
      return comps;
   }
};

TEST_F(nir_lower_explicit_io_test, ssbo_load_split_per_component)
{
   EXPECT_EQ(lower_ssbo_vec4_load((enum gl_access_qualifier)0),
             std::vector<unsigned>({1, 1, 1, 1}));
}

TEST_F(nir_lower_explicit_io_test, ssbo_load_whole_access)
{
   options.bounded_ssbo_loads_whole_access = true;
   EXPECT_EQ(lower_ssbo_vec4_load((enum gl_access_qualifier)0), std::vector<unsigned>({4}));
}

TEST_F(nir_lower_explicit_io_test, ssbo_load_whole_access_per_component)
{
   options.bounded_ssbo_loads_whole_access = true;
   EXPECT_EQ(lower_ssbo_vec4_load(ACCESS_ROBUST_PER_COMPONENT),
             std::vector<unsigned>({1, 1, 1, 1}));
}

TEST_F(nir_lower_explicit_io_test, in_bounds_64bit_array_index_widens)
{
   nir_def *base = nir_load_local_invocation_index(b);
   base = nir_u2u64(b, base);
   nir_def *idx = nir_u2u64(b, nir_load_local_invocation_index(b));
   const struct glsl_type *elem_type = glsl_uint_type();
   const struct glsl_type *arr_type = glsl_array_type(elem_type, 0, 210);
   nir_deref_instr *ptr = nir_build_deref_cast(b, base, nir_var_mem_ssbo, arr_type, 210);
   nir_deref_instr *arr = nir_build_deref_array(b, ptr, idx);
   arr->arr.in_bounds = true;
   nir_load_deref(b, arr);

   nir_lower_explicit_io(b->shader, nir_var_mem_ssbo,
                         nir_address_format_64bit_global);

   bool saw_64bit_mul = false;
   bool saw_32bit_mul = false;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_imul || alu->op == nir_op_amul) {
            if (alu->def.bit_size == 64)
               saw_64bit_mul = true;
            else if (alu->def.bit_size == 32)
               saw_32bit_mul = true;
         }
      }
   }
   EXPECT_TRUE(saw_64bit_mul);
   EXPECT_FALSE(saw_32bit_mul);
}

TEST_F(nir_lower_explicit_io_test, array_length_64bit_address_formats)
{
   for (nir_address_format fmt :
        {nir_address_format_64bit_global_64bit_offset,
         nir_address_format_64bit_bounded_global_64bit_offset}) {
      for (unsigned dst_bits : {32u, 64u}) {
         nir_builder tb = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &options, "arr-len-64");
         nir_def *size = nir_imm_int64(&tb, UINT64_C(5) << 30); /* 5 GiB */
         nir_def *off = nir_imm_int64(&tb, 16);
         nir_def *addr = nir_vec4(&tb, nir_imm_int64(&tb, 0x100000000ULL),
                                  size, off, nir_imm_int64(&tb, 0));
         const struct glsl_type *arr_type =
            glsl_array_type(glsl_uint_type(), 0, 4);
         nir_deref_instr *deref = nir_build_deref_cast(
            &tb, addr, nir_var_mem_ssbo, arr_type, 0);
         nir_def *len = nir_deref_buffer_array_length(&tb, dst_bits, &deref->def);
         nir_store_global(&tb, nir_u2u64(&tb, len),
                          nir_imm_int64(&tb, 0x200000000ULL));

         EXPECT_TRUE(nir_lower_explicit_io(tb.shader, nir_var_mem_ssbo, fmt));
         nir_validate_shader(tb.shader, "after 64-bit array length lowering");

         NIR_PASS(_, tb.shader, nir_opt_constant_folding);
         uint64_t folded_len = 0;
         bool found_store = false;
         nir_foreach_block(block, tb.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_global) {
                  found_store = true;
                  folded_len = nir_src_as_uint(intr->src[0]);
               }
            }
         }
         EXPECT_TRUE(found_store);
         uint64_t expected = ((UINT64_C(5) << 30) - 16) / 4;
         EXPECT_EQ(folded_len, expected);
         ralloc_free(tb.shader);
      }
   }
}

TEST_F(nir_lower_explicit_io_test, bounded_64bit_offset_load_and_store)
{
   nir_def *base = nir_imm_int64(b, 0x100000000ULL);
   nir_def *size = nir_imm_int64(b, UINT64_C(5) << 30);
   nir_def *off = nir_u2u64(b, nir_load_local_invocation_index(b));
   nir_def *addr = nir_vec4(b, base, size, off, nir_imm_int64(b, 0));
   nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
      b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_def *val = nir_load_deref(b, deref);
   nir_store_deref(b, deref, val, 0x1);

   EXPECT_TRUE(nir_lower_explicit_io(
      b->shader, nir_var_mem_ssbo,
      nir_address_format_64bit_bounded_global_64bit_offset));
   nir_validate_shader(b->shader, "after bounded 64-bit IO lowering");

   unsigned global_loads = 0;
   unsigned global_stores = 0;
   unsigned if_count = 0;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global)
               global_loads++;
            else if (intr->intrinsic == nir_intrinsic_store_global)
               global_stores++;
         }
      }
   }
   foreach_list_typed(nir_cf_node, node, node, &b->impl->body) {
      if (node->type == nir_cf_node_if)
         if_count++;
   }
   EXPECT_EQ(global_loads, 1u);
   EXPECT_EQ(global_stores, 1u);
   EXPECT_EQ(if_count, 2u);
}
