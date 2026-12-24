/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Match the NIR library's build mode when including nir_builder.h.
 * CHECK below still evaluates every test assertion in release builds. */
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "hk_instance.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static nir_def *
decode_unorm16_fma(nir_builder *b, nir_def *u, uint32_t scale_bits)
{
   nir_def *f = nir_u2f32(b, u);
   return nir_ffma(b, nir_imm_int(b, scale_bits), f, nir_imm_float(b, -1.0f));
}

static nir_def *
decode_unorm16_unfused(nir_builder *b, nir_def *u, bool use_fsub)
{
   nir_def *f = nir_u2f32(b, u);
   nir_def *scaled = nir_fmul(b, f, nir_imm_int(b, 0x38000080u));
   if (use_fsub)
      return nir_fsub(b, scaled, nir_imm_float(b, 1.0f));
   return nir_fadd(b, scaled, nir_imm_float(b, -1.0f));
}

static unsigned
count_clamped_fsqrt_ex(nir_shader *nir, bool accept_fsat)
{
   unsigned clamped = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fsqrt)
               continue;
            nir_scalar s =
               nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                                    alu->src[0].swizzle[0]));
            if (!s.def || !nir_scalar_is_alu(s))
               continue;
            nir_op sop = nir_scalar_alu_op(s);
            if (accept_fsat && sop == nir_op_fsat) {
               clamped++;
            } else if (sop == nir_op_fmax || sop == nir_op_fmax_agx) {
               nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
               nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
               if ((nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0u) ||
                   (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0u))
                  clamped++;
            }
         }
      }
   }
   return clamped;
}

static unsigned
count_clamped_fsqrt(nir_shader *nir)
{
   return count_clamped_fsqrt_ex(nir, false);
}

static void
test_fma_form(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "fma_form");
   nir_def *in = nir_load_global_invocation_id(&b, 32);
   nir_def *x = decode_unorm16_fma(&b, nir_channel(&b, in, 0), 0x38000080u);
   nir_def *y = decode_unorm16_fma(&b, nir_channel(&b, in, 1), 0x38000080u);
   nir_def *t = nir_ffma(&b, nir_fneg(&b, x), x, nir_imm_float(&b, 1.0f));
   nir_def *rad = nir_ffma(&b, nir_fneg(&b, y), y, t);
   nir_def *z = nir_fsqrt(&b, rad);
   nir_store_global(&b, z, nir_imm_int64(&b, 0x1000), .write_mask = 1);

   CHECK(agx_nir_clamp_unorm16_unit_z(b.shader));
   nir_validate_shader(b.shader, "fma_form");
   CHECK(count_clamped_fsqrt(b.shader) == 1);
   /* Re-running must be idempotent. */
   CHECK(!agx_nir_clamp_unorm16_unit_z(b.shader));
   ralloc_free(b.shader);
}

static void
test_unfused_and_sum_forms(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "unfused_forms");
   nir_def *in = nir_load_global_invocation_id(&b, 32);

   /* Form 1: fsub(fsub(1.0, x*x), y*y) with unfused fadd(-1.0) / fsub(1.0). */
   nir_def *x1 = decode_unorm16_unfused(&b, nir_channel(&b, in, 0), false);
   nir_def *y1 = decode_unorm16_unfused(&b, nir_channel(&b, in, 1), true);
   nir_def *rad1 = nir_fsub(&b,
                            nir_fsub(&b, nir_imm_float(&b, 1.0f),
                                     nir_fmul(&b, x1, x1)),
                            nir_fmul(&b, y1, y1));
   nir_def *z1 = nir_fsqrt(&b, rad1);

   /* Form 2: 1.0 - (x*x + y*y). */
   nir_def *x2 = decode_unorm16_fma(&b, nir_channel(&b, in, 0), 0x38000080u);
   nir_def *y2 = decode_unorm16_fma(&b, nir_channel(&b, in, 2), 0x38000080u);
   nir_def *sum = nir_ffma(&b, x2, x2, nir_fmul(&b, y2, y2));
   nir_def *rad2 = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, sum));
   nir_def *z2 = nir_fsqrt(&b, rad2);

   nir_store_global(&b, nir_fadd(&b, z1, z2), nir_imm_int64(&b, 0x1000),
                    .write_mask = 1);

   CHECK(agx_nir_clamp_unorm16_unit_z(b.shader));
   nir_validate_shader(b.shader, "unfused_forms");
   CHECK(count_clamped_fsqrt(b.shader) == 2);
   ralloc_free(b.shader);
}

static void
test_non_matching(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "non_matching");
   nir_def *in = nir_load_global_invocation_id(&b, 32);

   /* Wrong scale (not 2/65535). */
   nir_def *x_bad = decode_unorm16_fma(&b, nir_channel(&b, in, 0), 0x3b808081u);
   nir_def *y_bad = decode_unorm16_fma(&b, nir_channel(&b, in, 1), 0x3b808081u);
   nir_def *rad_bad = nir_ffma(&b, nir_fneg(&b, y_bad), y_bad,
                               nir_ffma(&b, nir_fneg(&b, x_bad), x_bad,
                                        nir_imm_float(&b, 1.0f)));
   nir_def *z_bad = nir_fsqrt(&b, rad_bad);

   /* Already clamped with fsat. */
   nir_def *x_ok = decode_unorm16_fma(&b, nir_channel(&b, in, 0), 0x38000080u);
   nir_def *y_ok = decode_unorm16_fma(&b, nir_channel(&b, in, 1), 0x38000080u);
   nir_def *rad_ok = nir_ffma(&b, nir_fneg(&b, y_ok), y_ok,
                              nir_ffma(&b, nir_fneg(&b, x_ok), x_ok,
                                       nir_imm_float(&b, 1.0f)));
   nir_def *z_sat = nir_fsqrt(&b, nir_fsat(&b, rad_ok));

   /* Only one of x/y decoded from unorm16 (y is arbitrary float). */
   nir_def *y_raw = nir_u2f32(&b, nir_channel(&b, in, 2));
   nir_def *rad_half = nir_ffma(&b, nir_fneg(&b, y_raw), y_raw,
                                nir_ffma(&b, nir_fneg(&b, x_ok), x_ok,
                                         nir_imm_float(&b, 1.0f)));
   nir_def *z_half = nir_fsqrt(&b, rad_half);

   nir_store_global(&b, nir_fadd(&b, nir_fadd(&b, z_bad, z_sat), z_half),
                    nir_imm_int64(&b, 0x1000), .write_mask = 1);

   CHECK(!agx_nir_clamp_unorm16_unit_z(b.shader));
   nir_validate_shader(b.shader, "non_matching");
   CHECK(count_clamped_fsqrt(b.shader) == 0);
   ralloc_free(b.shader);
}

static void
test_vec2_partial_and_late_form(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "vec2_and_late");
   nir_def *in = nir_load_global_invocation_id(&b, 32);
   nir_def *x = decode_unorm16_fma(&b, nir_channel(&b, in, 0), 0x38000080u);
   nir_def *y = decode_unorm16_fma(&b, nir_channel(&b, in, 1), 0x38000080u);

   /* Late algebraic form: fadd(ffma(-x, x, -(y*y)), 1.0). */
   nir_def *neg_y2 = nir_fneg(&b, nir_fmul(&b, y, y));
   nir_def *rad_late = nir_fadd(&b, nir_ffma(&b, nir_fneg(&b, x), x, neg_y2),
                                nir_imm_float(&b, 1.0f));
   nir_def *other = nir_u2f32(&b, nir_channel(&b, in, 2));

   /* vec2 fsqrt where only channel 1 matches (with non-identity swizzle). */
   nir_def *pair = nir_vec2(&b, rad_late, other);
   nir_def *swz = nir_swizzle(&b, pair, (unsigned[]){1, 0}, 2);
   nir_def *z = nir_fsqrt(&b, swz);
   nir_store_global(&b, z, nir_imm_int64(&b, 0x1000), .write_mask = 3);

   CHECK(agx_nir_clamp_unorm16_unit_z(b.shader));
   nir_validate_shader(b.shader, "vec2_and_late");

   /* Verify channel 0 was left unclamped and channel 1 got fmax(..., 0.0). */
   bool checked = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fsqrt)
               continue;
            nir_scalar c0 = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
            nir_scalar c1 = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[1]));
            CHECK(!nir_scalar_is_alu(c0) || nir_scalar_alu_op(c0) != nir_op_fmax);
            CHECK(nir_scalar_is_alu(c1) && nir_scalar_alu_op(c1) == nir_op_fmax);
            checked = true;
         }
      }
   }
   CHECK(checked);
   ralloc_free(b.shader);
}

static void
test_after_agx_preprocess(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "after_preprocess");
   nir_def *in = nir_load_global_invocation_id(&b, 32);
   nir_def *x = decode_unorm16_unfused(&b, nir_channel(&b, in, 0), true);
   nir_def *y = decode_unorm16_unfused(&b, nir_channel(&b, in, 1), true);
   nir_def *rad = nir_fsub(&b,
                           nir_fsub(&b, nir_imm_float(&b, 1.0f),
                                    nir_fmul(&b, x, x)),
                           nir_fmul(&b, y, y));
   nir_def *z = nir_fsqrt(&b, rad);
   nir_store_global(&b, z, nir_imm_int64(&b, 0x1000), .write_mask = 1);

   agx_preprocess_nir_m5_defer_idiv_chip(b.shader, AGX_CHIP_G17C);
   CHECK(agx_nir_clamp_unorm16_unit_z(b.shader));
   nir_validate_shader(b.shader, "after_preprocess");
   CHECK(count_clamped_fsqrt(b.shader) == 1);
   ralloc_free(b.shader);
}

/* End-to-end compile with fdiv(u2f32(u), 65535.0f) * 2.0f - 1.0f, matching
 * SPIR-V shaders where fdiv lowers to * (2/65535) only inside
 * agx_compile_shader_nir(). */
static void
test_fdiv_end_to_end_compile(bool enable_clamp)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "fdiv_e2e");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   nir_def *in = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_fsub(&b,
                         nir_fmul(&b,
                                  nir_fdiv(&b,
                                           nir_u2f32(&b, nir_channel(&b, in, 0)),
                                           nir_imm_float(&b, 65535.0f)),
                                  nir_imm_float(&b, 2.0f)),
                         nir_imm_float(&b, 1.0f));
   nir_def *y = nir_fsub(&b,
                         nir_fmul(&b,
                                  nir_fdiv(&b,
                                           nir_u2f32(&b, nir_channel(&b, in, 1)),
                                           nir_imm_float(&b, 65535.0f)),
                                  nir_imm_float(&b, 2.0f)),
                         nir_imm_float(&b, 1.0f));
   nir_def *rad = nir_fsub(&b,
                           nir_fsub(&b, nir_imm_float(&b, 1.0f),
                                    nir_fmul(&b, x, x)),
                           nir_fmul(&b, y, y));
   nir_def *z = nir_fsqrt(&b, rad);
   nir_def *addr = nir_iadd(&b,
                            nir_load_preamble(&b, 1, 64, .base = 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, nir_channel(&b, in, 0), 2)));
   nir_store_global(&b, z, addr, .align_mul = 4);

   agx_preprocess_nir_m5_defer_idiv_chip(b.shader, AGX_CHIP_G17C);

   struct agx_shader_key key = {0};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17C);
   key.no_preamble = true;
   key.reserved_preamble = 4;
   key.clamp_unorm16_unit_z_sqrt = enable_clamp;

   struct agx_shader_part part = {0};
   nir_shader *optimized = NULL;
   CHECK(agx_compile_shader_nir_capture_ex(b.shader, &key, &part, NULL,
                                           &optimized));
   CHECK(optimized != NULL);
   CHECK(count_clamped_fsqrt_ex(optimized, true) == (enable_clamp ? 1u : 0u));

   free(part.binary);
   ralloc_free(optimized);
   ralloc_free(b.shader);
}

static void
check_drirc_option(const char *app_name, bool expect_clamp)
{
   struct hk_instance instance = {0};
   const driConfigFileParseParams params = {
      .driverName = "hk",
      .applicationName = app_name,
   };
   hk_parse_dri_options(&instance.drirc, &params);
   CHECK(instance.drirc.misc.clamp_unorm16_unit_z_sqrt == expect_clamp);
   driDestroyOptionCache(&instance.drirc.options);
   driDestroyOptionInfo(&instance.drirc.available_options);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_fma_form();
   test_unfused_and_sum_forms();
   test_non_matching();
   test_vec2_partial_and_late_form();
   test_after_agx_preprocess();
   test_fdiv_end_to_end_compile(true);
   test_fdiv_end_to_end_compile(false);
   glsl_type_singleton_decref();

   check_drirc_option("DOOMTheDarkAges", true);
   check_drirc_option("other", false);
   check_drirc_option(NULL, false);

   printf("hk_clamp_unorm16_unit_z: OK\n");
   return 0;
}
