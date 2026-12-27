/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr unsigned access_flags = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                                  ACCESS_CAN_SPECULATE |
                                  ACCESS_ROBUST_PER_ELEMENT;

static nir_def *
field(nir_builder *b, nir_def *base, nir_def *index, unsigned width, int offset,
      unsigned flags = access_flags)
{
   return nir_load_agx(b, width, 32, base, index,
                       .access = (enum gl_access_qualifier)flags,
                       .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                     ((uint32_t)(uint16_t)offset
                                      << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                       .format = PIPE_FORMAT_R32_UINT);
}

TEST(PairRecordLoads, PreserveBothFields)
{
   for (unsigned n : {1u, 3u}) {
      for (bool reverse : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "record loads");
         nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_loop *loop = nir_push_loop(&b);
         nir_def *first = field(&b, base, index, reverse ? 1 : n,
                                reverse ? -16 + 4 * (int)n : -16);
         nir_def *second = field(&b, base, index, reverse ? n : 1,
                                 reverse ? -16 : -16 + 4 * (int)n);
         nir_intrinsic_instr *lo =
            nir_store_global(&b, reverse ? second : first,
                             nir_imm_int64(&b, 0x1000), .align_mul = 4);
         nir_intrinsic_instr *hi =
            nir_store_global(&b, reverse ? first : second,
                             nir_imm_int64(&b, 0x2000), .align_mul = 4);
         nir_jump(&b, nir_jump_break);
         nir_pop_loop(&b, loop);

         nir_validate_shader(b.shader, "before pairing");
         ASSERT_TRUE(agx_nir_pair_record_loads(b.shader));
         nir_validate_shader(b.shader, "after pairing");
         nir_scalar last = nir_scalar_resolved(hi->src[0].ssa, 0);
         ASSERT_EQ(nir_def_instr(last.def)->type, nir_instr_type_intrinsic);
         nir_intrinsic_instr *load =
            nir_instr_as_intrinsic(nir_def_instr(last.def));
         ASSERT_EQ(load->intrinsic, nir_intrinsic_load_agx);
         EXPECT_EQ(last.comp, n);
         EXPECT_EQ(last.def->num_components, n + 1);
         EXPECT_EQ((int16_t)(nir_intrinsic_base(load) >>
                             AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT),
                   -16);
         EXPECT_EQ(load->src[0].ssa, base);
         EXPECT_EQ(load->src[1].ssa, index);
         for (unsigned i = 0; i < n; ++i) {
            nir_scalar lane = nir_scalar_resolved(lo->src[0].ssa, i);
            EXPECT_EQ(lane.def, last.def);
            EXPECT_EQ(lane.comp, i);
         }
         EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
         ralloc_free(b.shader);
      }
   }
}

TEST(PairRecordLoads, RequireMatchingAddressAndSafeAccess)
{
   for (unsigned flags :
        {access_flags, access_flags ^ ACCESS_CAN_SPECULATE,
         access_flags | ACCESS_VOLATILE, access_flags | ACCESS_COHERENT,
         access_flags | ACCESS_KEEP_SCALAR}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unpaired fields");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *other = nir_iadd_imm(&b, index, 16);
      nir_def *cond = nir_ine_imm(&b, index, 0);
      nir_loop *loop = nir_push_loop(&b);
      field(&b, base, index, 3, 0, flags);
      field(&b, base, other, 1, 12, flags);
      field(&b, base, index, 1, 16, flags);
      if (flags != access_flags)
         field(&b, base, index, 1, 12, flags);
      nir_if *branch = nir_push_if(&b, cond);
      field(&b, base, index, 3, 32);
      nir_pop_if(&b, branch);
      field(&b, base, index, 1, 44);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);

      EXPECT_FALSE(agx_nir_pair_record_loads(b.shader));
      ralloc_free(b.shader);
   }
}

} // namespace
