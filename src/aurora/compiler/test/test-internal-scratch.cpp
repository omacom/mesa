/* SPDX-License-Identifier: MIT */

#include <tuple>
#include <gtest/gtest.h>
#include "agx3_local_tps_core.h"
#include "agx3_pack.h"
#include "agx_test.h"
#include "agx_debug.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
}

class InternalScratch
    : public testing::TestWithParam<std::tuple<agx_chip, unsigned>> {
 protected:
   void SetUp() override
   {
      glsl_type_singleton_init_or_ref();
   }
   void TearDown() override
   {
      glsl_type_singleton_decref();
   }
};

/* Specialize the optimized shader to one invocation. With constant indices,
 * scratch accesses in the large-array case can also be folded to a value. */
static void
check_result(nir_shader *optimized, unsigned x, unsigned y, unsigned expected)
{
   nir_shader *nir = nir_shader_clone(optimized, optimized);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_intrinsic_instr *store = nullptr;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_ivec3(&b, x, y, 0));
         } else if (intr->intrinsic == nir_intrinsic_store_agx) {
            store = intr;
         }
      }
   }

   ASSERT_NE(store, nullptr);
   bool progress;
   do {
      progress = nir_opt_constant_folding(nir);
      progress |= nir_opt_dead_cf(nir);
      progress |= nir_opt_remove_phis(nir);
      progress |= nir_lower_scratch_to_var(nir);
   } while (progress);

   ASSERT_TRUE(nir_src_is_const(store->src[0]));
   EXPECT_EQ(nir_src_as_uint(store->src[0]), expected);
   ralloc_free(nir);
}

TEST_P(InternalScratch, IndexedPrivateArray)
{
   const auto [chip, bytes] = GetParam();
   const unsigned words = bytes / 4;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "internal scratch");
   b.shader->info.workgroup_size[0] = 32;
   ASSERT_TRUE(b.shader->info.internal);

   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, id, 0);
   nir_def *y = nir_channel(&b, id, 1);
   nir_def *i = nir_iand_imm(&b, x, words - 1);
   nir_def *j = nir_iand_imm(&b, y, words - 1);
   nir_def *off_i = nir_ishl_imm(&b, i, 2);
   nir_def *off_j = nir_ishl_imm(&b, j, 2);

   /* The result is y when the indices alias, x otherwise. */
   b.shader->scratch_size = bytes;
   nir_store_scratch(&b, x, off_i, .align_mul = 4);
   nir_store_scratch(&b, y, off_j, .align_mul = 4);
   nir_def *result = nir_load_scratch(&b, 1, 32, off_i, .align_mul = 4);
   nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
   nir_store_global(&b, result, addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before compiling internal scratch");

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.has_scratch = true;
   key.no_preamble = true;
   key.reserved_preamble = 4;
   agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);
   agx_shader_part part = {};
   nir_shader *optimized = nullptr;
   ASSERT_TRUE(agx_compile_shader_nir_capture_ex(b.shader, &key, &part, nullptr,
                                                 &optimized));
   ASSERT_NE(optimized, nullptr);
   nir_validate_shader(optimized, "after optimizing internal scratch");
   nir_foreach_block(block, nir_shader_get_entrypoint(optimized)) {
      nir_foreach_instr(instr, block)
         EXPECT_NE(instr->type, nir_instr_type_deref);
   }
   EXPECT_EQ(optimized->scratch_size, bytes <= 256 ? 0u : bytes);
   EXPECT_NE(part.binary, nullptr);
   EXPECT_GT(part.info.main_size, 0u);
   const unsigned last = words - 1;
   check_result(optimized, last, last + words, last + words);
   check_result(optimized, last, 0, last);
   free(part.binary);
   ralloc_free(optimized);
   ralloc_free(b.shader);
}

INSTANTIATE_TEST_SUITE_P(
   AGX, InternalScratch,
   testing::Combine(testing::Values(AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S,
                                    AGX_CHIP_G18G),
                    testing::Values(16u, 64u, 256u, 512u)));

/* An indirect read may choose either half of a word, including the final
 * half of the private frame. Give all eight halves different values. */
static void
check_dynamic_half_load(agx_chip chip)
{
   SCOPED_TRACE(chip);
   for (bool cprog : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "indexed half");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->scratch_size = 16;
      nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *offset = nir_iand_imm(&b, x, 14);
      for (int i = 0; i < 4; ++i)
         nir_store_scratch(&b, nir_imm_int(&b, 0x12345675 + i * 0x10001),
                           nir_imm_int(&b, 4 * i), .align_mul = 4);
      nir_def *read = nir_load_scratch(&b, 1, 16, offset, .align_mul = 2);
      nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                               nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
      nir_store_global(&b, nir_u2u32(&b, read), addr, .align_mul = 4);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;
      key.no_preamble = !cprog;
      key.agx3_native_cprog = cprog;
      key.reserved_preamble = 4;
      agx_preprocess_nir_m5_chip(b.shader, key.dev.chip);
      agx_shader_part part = {};
      nir_shader *optimized = nullptr;
      const bool compiled = agx_compile_shader_nir_capture_ex(
         b.shader, &key, &part, nullptr, &optimized);
      EXPECT_TRUE(compiled)
         << "cprog=" << cprog << " " << agx_last_compile_refusal();
      if (compiled) {
         EXPECT_GT(part.info.main_size, 0u);
         /* Post-opt NIR is available only without a preamble. */
         if (!cprog) {
            EXPECT_NE(optimized, nullptr);
            if (optimized) {
               for (unsigned i = 0; i < 4; ++i) {
                  check_result(optimized, 4 * i, 0, 0x5675 + i);
                  check_result(optimized, 4 * i + 2, 0, 0x1234 + i);
               }
            }
         }
      }
      free(part.binary);
      ralloc_free(optimized);
      ralloc_free(b.shader);
   }
}

TEST(M5Scratch, DynamicHalfLoad)
{
   glsl_type_singleton_init_or_ref();
   for (auto chip :
        {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G})
      check_dynamic_half_load(chip);
   glsl_type_singleton_decref();
}

static void
check_scalar_byte_scratch(agx_chip chip, bool dynamic_offset)
{
   SCOPED_TRACE(chip);
   SCOPED_TRACE(dynamic_offset);
   for (bool cprog : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "scalar byte scratch");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->scratch_size = 16;
      nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = dynamic_offset ? nir_iand_imm(&b, x, 15)
                                    : nir_imm_int(&b, 3);
      nir_def *val = nir_u2u8(&b, nir_iadd_imm(&b, x, 0x2a));
      nir_store_scratch(&b, val, off, .align_mul = 1);
      nir_def *read = nir_load_scratch(&b, 1, 8, off, .align_mul = 1);
      nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                               nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
      nir_store_global(&b, nir_u2u32(&b, read), addr, .align_mul = 4);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.has_scratch = true;
      key.no_preamble = !cprog;
      key.agx3_native_cprog = cprog;
      key.reserved_preamble = 4;
      agx_preprocess_nir_m5_chip(b.shader, key.dev.chip);
      agx_shader_part part = {};
      const bool compiled =
         agx_compile_shader_nir_capture_ex(b.shader, &key, &part, nullptr, nullptr);
      EXPECT_TRUE(compiled)
         << "cprog=" << cprog << " dynamic=" << dynamic_offset << " "
         << agx_last_compile_refusal();
      if (compiled)
         EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(M5Scratch, ScalarByteLoadStore)
{
   glsl_type_singleton_init_or_ref();
   for (auto chip :
        {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D, AGX_CHIP_G18G}) {
      check_scalar_byte_scratch(chip, false);
      check_scalar_byte_scratch(chip, true);
   }
   glsl_type_singleton_decref();
}

/* A local array of 8-bit vectors, read at a dynamic index, lowered by the
 * preprocessing that AGX3B mesh shaders get (agx_preprocess_nir_for_encoding;
 * subgroups.ballot_broadcast.mesh.subgroupbroadcast_{i,u}8vec{3,4}_mesh).
 * AGX3B's stack forms move whole 16-bit or 32-bit components, so its scratch
 * must reach the backend as words, never as byte vectors. */
static void
check_byte_vector_array(agx_chip chip, unsigned comps)
{
   SCOPED_TRACE(chip);
   SCOPED_TRACE(comps);
   const unsigned n = 128;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "byte vector array");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   nir_variable *var = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT8, comps), n, 0),
      "ops");
   nir_deref_instr *array = nir_build_deref_var(&b, var);
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   for (unsigned i = 0; i < n; ++i) {
      nir_def *c[4];
      for (unsigned k = 0; k < comps; ++k)
         c[k] = nir_u2u8(&b, nir_iadd_imm(&b, x, i * 4 + k));
      nir_store_deref(&b, nir_build_deref_array_imm(&b, array, i),
                      nir_vec(&b, c, comps), BITFIELD_MASK(comps));
   }
   nir_def *v = nir_load_deref(
      &b, nir_build_deref_array(&b, array, nir_iand_imm(&b, x, n - 1)));
   nir_def *sum = nir_u2u32(&b, nir_channel(&b, v, 0));
   for (unsigned k = 1; k < comps; ++k)
      sum = nir_iadd(&b, sum, nir_u2u32(&b, nir_channel(&b, v, k)));
   nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
   nir_store_global(&b, sum, addr, .align_mul = 4);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   ASSERT_EQ(key.dev.encoding, AGX_ISA_ENCODING_AGX3B);
   key.has_scratch = true;
   key.no_preamble = true;
   key.reserved_preamble = 4;
   agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);

   unsigned accesses = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch) {
            EXPECT_EQ(intr->def.bit_size, 32u);
            ++accesses;
         } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
            EXPECT_EQ(nir_src_bit_size(intr->src[0]), 32u);
            ++accesses;
         }
      }
   }
   EXPECT_GT(accesses, 0u);

   agx_shader_part part = {};
   const bool compiled =
      agx_compile_shader_nir_capture_ex(b.shader, &key, &part, nullptr, nullptr);
   EXPECT_TRUE(compiled) << agx_last_compile_refusal();
   if (compiled)
      EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(AGX3BScratch, ByteVectorArray)
{
   glsl_type_singleton_init_or_ref();
   for (auto chip : {AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      check_byte_vector_array(chip, 3);
      check_byte_vector_array(chip, 4);
   }
   glsl_type_singleton_decref();
}

TEST(M5Scratch, DynamicHalfStore)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned n : {1u, 2u, 3u, 4u}) {
      for (unsigned align : {2u, 4u}) {
         SCOPED_TRACE(n);
         SCOPED_TRACE(align);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "indexed half store");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->scratch_size = 16;
         nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *offset = nir_iand_imm(&b, x, n == 1 ? 16 - align : 8 - align);
         nir_store_scratch(&b, nir_imm_int(&b, 0x12345678), nir_imm_int(&b, 0),
                           .align_mul = 4);
         nir_def *values[4];
         for (unsigned i = 0; i < n; ++i)
            values[i] = nir_imm_intN_t(&b, 0x3210 + i, 16);
         nir_store_scratch(&b, nir_vec(&b, values, n), offset,
                           .align_mul = align);
         nir_def *read = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0),
                                          .align_mul = 4);
         nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                                  nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
         nir_store_global(&b, read, addr, .align_mul = 4);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G17C);
         key.has_scratch = true;
         key.no_preamble = true;
         key.reserved_preamble = 4;
         agx_preprocess_nir_m5_chip(b.shader, key.dev.chip);
         agx_shader_part part = {};
         nir_shader *optimized = nullptr;
         const bool ok = agx_compile_shader_nir_capture_ex(
            b.shader, &key, &part, nullptr, &optimized);
         EXPECT_TRUE(ok) << agx_last_compile_refusal();
         if (ok && optimized) {
            check_result(optimized, 0, 0, n == 1 ? 0x12343210 : 0x32113210);
            if (align == 2)
               check_result(optimized, 2, 0, 0x32105678);
            check_result(optimized, n == 1 ? 16 - align : 4, 0, 0x12345678);
         }
         free(part.binary);
         ralloc_free(optimized);
         ralloc_free(b.shader);
      }
   }
   glsl_type_singleton_decref();
}

TEST(M5Scratch, DynamicTripleHalfLoad)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "indexed triple load");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->scratch_size = 16;
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *offset = nir_iand_imm(&b, x, 10);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = nir_imm_int(&b, 0x00020001 + i * 0x00020002);
      nir_store_scratch(&b, v, nir_imm_int(&b, 4 * i), .align_mul = 4);
   }
   nir_def *v = nir_load_scratch(&b, 3, 16, offset, .align_mul = 2);
   nir_def *sum = nir_u2u32(&b, nir_channel(&b, v, 0));
   for (unsigned i = 1; i < 3; ++i) {
      nir_def *c = nir_u2u32(&b, nir_channel(&b, v, i));
      sum = nir_iadd(&b, sum, nir_ishl_imm(&b, c, i * 8));
   }
   nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
   nir_store_global(&b, sum, addr, .align_mul = 4);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17C);
   key.has_scratch = true;
   key.no_preamble = true;
   key.reserved_preamble = 4;
   agx_preprocess_nir_m5_chip(b.shader, key.dev.chip);
   agx_shader_part part = {};
   nir_shader *optimized = nullptr;
   const bool ok = agx_compile_shader_nir_capture_ex(
      b.shader, &key, &part, nullptr, &optimized);
   EXPECT_TRUE(ok) << agx_last_compile_refusal();
   EXPECT_NE(optimized, nullptr);
   if (ok && optimized) {
      check_result(optimized, 0, 0, 0x030201);
      check_result(optimized, 2, 0, 0x040302);
      check_result(optimized, 10, 0, 0x080706);
   }
   free(part.binary);
   ralloc_free(optimized);
   ralloc_free(b.shader);
   glsl_type_singleton_decref();
}

TEST(M5Scratch, DynamicHalfVectorLoadAlignment)
{
   glsl_type_singleton_init_or_ref();
   struct case_spec {
      unsigned align_mul;
      unsigned align_offset;
      bool expect_w8;
   };
   const case_spec cases[] = {
      {2u, 0u, true},
      {16u, 2u, true},
      {4u, 0u, false},
   };
   for (auto chip : {AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      const bool g18g = chip == AGX_CHIP_G18G;
      const agx3_table *table =
         g18g ? &agx3d_table : &agx3c_table;
      for (unsigned nr : {2u, 4u}) {
         for (const auto &c : cases) {
            SCOPED_TRACE(chip);
            SCOPED_TRACE(nr);
            SCOPED_TRACE(c.align_mul);
            SCOPED_TRACE(c.align_offset);
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options,
               "indexed half vector load");
            b.shader->info.internal = false;
            b.shader->info.workgroup_size[0] = 32;
            b.shader->scratch_size = 32;
            nir_def *x =
               nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *offset;
            if (c.align_offset != 0)
               offset = nir_iadd_imm(&b, nir_iand_imm(&b, x, 16), 2);
            else if (c.align_mul < 4)
               offset = nir_iand_imm(&b, x, 6);
            else
               offset = nir_iand_imm(&b, x, 4);

            for (unsigned i = 0; i < 8; ++i) {
               nir_def *v = nir_imm_int(&b, 0x00020001 + i * 0x00020002);
               nir_store_scratch(&b, v, nir_imm_int(&b, 4 * i), .align_mul = 4);
            }
            nir_def *v = nir_load_scratch(&b, nr, 16, offset,
                                          .align_mul = c.align_mul,
                                          .align_offset = c.align_offset);
            nir_def *sum = nir_u2u32(&b, nir_channel(&b, v, 0));
            for (unsigned i = 1; i < nr; ++i) {
               nir_def *ch = nir_u2u32(&b, nir_channel(&b, v, i));
               sum = nir_iadd(&b, sum, nir_ishl_imm(&b, ch, i * 8));
            }
            nir_def *addr = nir_iadd(&b, agx_test_load_preamble(&b, 1, 64, 0),
                                     nir_u2u64(&b, nir_ishl_imm(&b, x, 2)));
            nir_store_global(&b, sum, addr, .align_mul = 4);

            agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, chip);
            key.has_scratch = true;
            key.no_preamble = true;
            key.reserved_preamble = 4;
            agx_preprocess_nir_m5_chip(b.shader, key.dev.chip);

            agx_shader_part part = {};
            nir_shader *optimized = nullptr;
            const bool ok = agx_compile_shader_nir_capture_ex(
               b.shader, &key, &part, nullptr, &optimized);
            EXPECT_TRUE(ok) << agx_last_compile_refusal();
            ASSERT_NE(optimized, nullptr);
            ASSERT_NE(part.binary, nullptr);

            if (c.align_offset != 0) {
               check_result(optimized, 0, 0,
                            nr == 2 ? 0x0302u : 0x05040302u);
               check_result(optimized, 16, 0,
                            nr == 2 ? 0x0b0au : 0x0d0c0b0au);
            } else {
               check_result(optimized, 0, 0,
                            nr == 2 ? 0x0201u : 0x04030201u);
               check_result(optimized, 4, 0,
                            nr == 2 ? 0x0403u : 0x06050403u);
               if (c.align_mul < 4)
                  check_result(optimized, 2, 0,
                               nr == 2 ? 0x0302u : 0x05040302u);
            }

            const uint8_t *code = static_cast<const uint8_t *>(part.binary);
            unsigned off = 0;
            unsigned w8_loads = 0;
            unsigned w32_loads = 0;
            while (off < part.info.main_size) {
               const int len =
                  g18g ? agx3d_instr_length(code + off,
                                            part.info.main_size - off, nullptr)
                       : agx3c_instr_length(code + off,
                                            part.info.main_size - off, nullptr);
               ASSERT_GT(len, 0) << "failed to step instruction at " << off;
               uint64_t f[AGX3_MAX_FIELDS] = {};
               if (agx3_decode(table, code + off, (unsigned)len,
                               AGX3_MN_ldtps, f) >= 0) {
                  if (f[10] == AGX3_MEM_W8) {
                     EXPECT_EQ(f[54], 0xfu);
                     ++w8_loads;
                  } else if (f[10] == AGX3_MEM_W32) {
                     EXPECT_EQ(f[54], (1u << (nr / 2)) - 1u);
                     ++w32_loads;
                  }
               }
               off += (unsigned)len;
            }
            if (c.expect_w8) {
               EXPECT_EQ(w8_loads, nr / 2);
               EXPECT_EQ(w32_loads, 0u);
            } else {
               EXPECT_EQ(w8_loads, 0u);
               EXPECT_EQ(w32_loads, 1u);
            }

            free(part.binary);
            ralloc_free(optimized);
            ralloc_free(b.shader);
         }
      }
   }
   glsl_type_singleton_decref();
}
