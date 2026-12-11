/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_nir_lower_ray_queries() lowers software BVH box intersection with an
 * inactive-AABB check on bounds.min.x == NaN. If that NaN check lacks
 * nir_fp_preserve_nan, nir_opt_algebraic folds fneu(min_x, min_x) to false
 * and rays can falsely intersect inactive AABBs whose remaining bounds are
 * finite.
 */
#undef NDEBUG
#include "hk_nir_ray_tracing.h"

#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include <assert.h>
#include <stdio.h>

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

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rt-inactive-aabb-nan");

   nir_variable *rq_var =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   rq_var->data.ray_query = true;
   b.shader->info.ray_queries = 1;
   nir_def *rq = &nir_build_deref_var(&b, rq_var)->def;

   nir_def *as = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x1000),
                                 .align_mul = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0.0f),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10.0f));
   nir_def *proceed = nir_rq_proceed(&b, 1, rq);
   nir_store_global(&b, nir_b2i32(&b, proceed), nir_imm_int64(&b, 0x2000),
                    .align_mul = 4, .write_mask = 1);

   assert(hk_nir_lower_ray_queries(b.shader));
   opt_loop(b.shader);

   unsigned nan_checks = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
             nir_alu_instr_is_nan_preserve(alu) &&
             alu->src[0].src.ssa == alu->src[1].src.ssa) {
            nan_checks++;
         }
      }
   }

   /* Each internal BVH box node tests two child AABBs for min.x == NaN. */
   if (nan_checks < 2) {
      fprintf(stderr,
              "hk_nir_lower_ray_queries: expected >= 2 NaN-preserving AABB "
              "checks after nir_opt_algebraic, found %u\n",
              nan_checks);
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
      return 1;
   }

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
   return 0;
}
