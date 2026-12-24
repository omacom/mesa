/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
}

namespace {

static const nir_shader_compiler_options test_nir_options = {
   .has_cs_global_id = true,
};

TEST(WorkgroupOrigin, FoldsGlobalPlusBaseMinusLocalToConvergent)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &test_nir_options, "wg-origin-base");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *base_x = nir_load_preamble(&b, 1, 32, .base = 48);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *orig_x = nir_isub(&b, nir_iadd(&b, nir_channel(&b, gid, 0), base_x),
                              nir_channel(&b, lid, 0));
   nir_def *scaled = nir_f2i32(&b, nir_fmul_imm(&b, nir_u2f32(&b, orig_x), 0.5f));
   nir_store_global(&b, scaled, ptr);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(orig_x->divergent);
   EXPECT_TRUE(scaled->divergent);

   EXPECT_TRUE(agx_nir_opt_workgroup_origin(b.shader));
   nir_validate_shader(b.shader, "after workgroup origin");
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(scaled->divergent);

   ralloc_free(b.shader);
}

TEST(WorkgroupOrigin, FoldsChainedOffsetAndNonPow2WorkgroupSize)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &test_nir_options, "wg-origin-chained");
   b.shader->info.workgroup_size[0] = 12;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *base_x = nir_load_preamble(&b, 1, 32, .base = 16);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *shifted = nir_iadd_imm(&b, nir_iadd(&b, nir_channel(&b, gid, 0), base_x), -4);
   nir_def *orig_x = nir_isub(&b, shifted, nir_channel(&b, lid, 0));
   nir_store_global(&b, orig_x, ptr);

   EXPECT_TRUE(agx_nir_opt_workgroup_origin(b.shader));
   nir_validate_shader(b.shader, "after chained workgroup origin");
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);

   bool saw_imul = false;
   bool saw_wgid = false;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_imul)
            saw_imul = true;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_workgroup_id)
            saw_wgid = true;
      }
   }
   EXPECT_TRUE(saw_imul);
   EXPECT_TRUE(saw_wgid);

   ralloc_free(b.shader);
}

TEST(WorkgroupOrigin, SkipsMismatchedAxisAndVariableWorkgroupSize)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &test_nir_options, "wg-origin-mismatch");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   /* gid.x - lid.y must NOT fold. */
   nir_def *bad = nir_isub(&b, nir_channel(&b, gid, 0), nir_channel(&b, lid, 1));
   nir_store_global(&b, bad, ptr);
   EXPECT_FALSE(agx_nir_opt_workgroup_origin(b.shader));

   /* Variable workgroup size must NOT fold. */
   b.shader->info.workgroup_size_variable = true;
   nir_def *ok = nir_isub(&b, nir_channel(&b, gid, 0), nir_channel(&b, lid, 0));
   nir_store_global(&b, ok, ptr);
   EXPECT_FALSE(agx_nir_opt_workgroup_origin(b.shader));

   ralloc_free(b.shader);
}

} // namespace
