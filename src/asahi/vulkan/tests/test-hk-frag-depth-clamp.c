/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_nir_clamp_frag_depth() clamps shader-written FRAG_RESULT_DEPTH to the
 * draw's fs_depth_clamp range while preserving NaN. AGX2 depth-NEVER side-effect
 * emulation relies on exporting NaN depth; if the NaN test lacks
 * nir_fp_preserve_nan, nir_opt_algebraic folds it away and clamps NaN to the
 * viewport min depth.
 */
#undef NDEBUG
#include "hk_shader.h"

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_compiler.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include <assert.h>

static void
opt_loop(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_fp_math_ctrl(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
}

static void
assert_nan_passthrough_survives(nir_shader *nir)
{
   nir_intrinsic_instr *depth_store = NULL;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_DEPTH) {
               depth_store = intr;
            }
         }
      }
   }

   assert(depth_store != NULL);

   nir_def *stored = depth_store->src[0].ssa;
   assert(nir_def_instr(stored)->type == nir_instr_type_alu);
   nir_alu_instr *sel = nir_def_as_alu(stored);
   assert(sel->op == nir_op_bcsel);

   nir_def *cond = sel->src[0].src.ssa;
   assert(nir_def_instr(cond)->type == nir_instr_type_alu);
   nir_alu_instr *cmp = nir_def_as_alu(cond);
   assert(cmp->op == nir_op_fneu || cmp->op == nir_op_feq);
   assert(nir_alu_instr_is_nan_preserve(cmp));
   assert(cmp->src[0].src.ssa == cmp->src[1].src.ssa);
}

static void
test_agx2_sidefx_depth_never_nan_preserved(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2-sidefx-depth-never");
   b.shader->info.internal = false;
   b.shader->info.writes_memory = true;
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);

   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .src_type = nir_type_float32);

   assert(agx_nir_lower_frag_sidefx(b.shader, false));
   assert(hk_nir_clamp_frag_depth(b.shader));
   opt_loop(b.shader);

   assert_nan_passthrough_survives(b.shader);
   ralloc_free(b.shader);
}

static void
test_explicit_frag_depth_nan_preserved(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "explicit-frag-depth");
   b.shader->info.internal = false;
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DEPTH);

   nir_def *z = nir_load_global(&b, 1, 32, nir_load_root_agx(&b));
   nir_store_output(&b, z, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DEPTH,
                    .src_type = nir_type_float32);

   assert(hk_nir_clamp_frag_depth(b.shader));
   opt_loop(b.shader);

   assert_nan_passthrough_survives(b.shader);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_agx2_sidefx_depth_never_nan_preserved();
   test_explicit_frag_depth_nan_preserved();
   glsl_type_singleton_decref();
   return 0;
}
