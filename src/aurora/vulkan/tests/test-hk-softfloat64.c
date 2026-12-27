/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_softfloat64.h"

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/os_time.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static uint64_t
double_to_bits(double d)
{
   uint64_t bits;
   memcpy(&bits, &d, sizeof(bits));
   return bits;
}

static unsigned
count_nir_instrs(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            (void)instr;
            n++;
         }
      }
   }
   return n;
}

static uint16_t
eval_f64_to_f16(const nir_shader *lib, uint64_t bits, bool rtz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f16_const");
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *h = rtz ? nir_f2f16_rtz(&b, x) : nir_f2f16_rtne(&b, x);
   nir_store_global(&b, h, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "f64_to_f16_const");

   bool found = false;
   uint16_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint16_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
test_f64_to_f16_single_rounding(const nir_shader *lib)
{
   /* Exact values and signs. */
   CHECK(eval_f64_to_f16(lib, double_to_bits(0.0), false) == 0x0000);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-0.0), false) == 0x8000);
   CHECK(eval_f64_to_f16(lib, double_to_bits(1.5), false) == 0x3e00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-1.5), false) == 0xbe00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(INFINITY), false) == 0x7c00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(-INFINITY), false) == 0xfc00);
   CHECK((eval_f64_to_f16(lib, 0x7ff8000000000001ull, false) & 0x7e00) == 0x7e00);

   /* Overflow: 65504 stays finite, 65520 -> Inf under RTE, max finite under RTZ. */
   CHECK(eval_f64_to_f16(lib, double_to_bits(65504.0), false) == 0x7bff);
   CHECK(eval_f64_to_f16(lib, double_to_bits(65520.0), false) == 0x7c00);
   CHECK(eval_f64_to_f16(lib, double_to_bits(65520.0), true) == 0x7bff);
   CHECK(eval_f64_to_f16(lib, double_to_bits(1e100), true) == 0x7bff);

   /* Subnormal midpoint: 2^-25 ties to even (0), 2^-25 + 1 ulp64 rounds to
    * smallest subnormal (0x0001) with zero double-rounding. */
   uint64_t half_min_sub = double_to_bits(ldexp(1.0, -25));
   CHECK(eval_f64_to_f16(lib, half_min_sub, false) == 0x0000);
   CHECK(eval_f64_to_f16(lib, half_min_sub + 1, false) == 0x0001);
   CHECK(eval_f64_to_f16(lib, half_min_sub + 1, true) == 0x0000);

   /* Double-rounding canary: 1.0 + 2^-11 + 2^-40 in f64 rounds to 1.0 + 2^-10
    * (0x3c01) in single-rounding RTE, whereas f64->f32->f16 would lose the
    * 2^-40 sticky bit and round to even (0x3c00). */
   uint64_t dr_canary = 0x3ff0020000000001ull;
   CHECK(eval_f64_to_f16(lib, dr_canary, false) == 0x3c01);

   /* Subnormal-to-normal carry: (1 - 2^-12) * 2^-14 rounds up to 2^-14 (0x0400). */
   double sub_to_norm = ldexp(1.0 - ldexp(1.0, -12), -14);
   CHECK(eval_f64_to_f16(lib, double_to_bits(sub_to_norm), false) == 0x0400);
}

static uint32_t
eval_f64_to_f32_rtz(const nir_shader *lib, uint64_t bits, bool ftz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "f64_to_f32_rtz_const");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 |
      (ftz ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32
           : FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
   nir_def *x = nir_imm_int64(&b, bits);
   nir_def *f = nir_f2f32(&b, x);
   nir_store_global(&b, f, nir_imm_int64(&b, 0x10000), .write_mask = 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "f64_to_f32_rtz_const");

   bool found = false;
   uint32_t out = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));
         out = (uint32_t)nir_src_as_uint(intr->src[0]);
         found = true;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return out;
}

static void
test_f64_to_f32_rtz(const nir_shader *lib)
{
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(0.0), false) == 0x00000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-0.0), false) == 0x80000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(INFINITY), false) == 0x7f800000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-INFINITY), false) == 0xff800000u);
   CHECK((eval_f64_to_f32_rtz(lib, 0x7ff8000000000001ull, false) & 0x7fc00000u) == 0x7fc00000u);

   /* Values that would round up under RTE must truncate toward zero under RTZ. */
   double up = 1.0 + ldexp(1.0, -24) + ldexp(1.0, -50);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(up), false) == 0x3f800000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-up), false) == 0xbf800000u);

   /* Overflow clamps to max finite fp32 under RTZ. */
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, 128)), false) == 0x7f7fffffu);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-ldexp(1.0, 128)), false) == 0xff7fffffu);

   /* Subnormals preserved vs flushed to zero. */
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -127)), false) == 0x00400000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -149)), false) == 0x00000001u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(ldexp(1.0, -150)), false) == 0x00000000u);
   CHECK(eval_f64_to_f32_rtz(lib, double_to_bits(-ldexp(1.0, -127)), true) == 0x80000000u);
}

static void
test_non_fp64_fast_path(const nir_shader *lib)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "no_fp64");
   nir_def *addr = nir_imm_int64(&b, 0x10000);
   nir_def *v = nir_load_global(&b, 1, 64, addr);
   nir_def *s = nir_iadd_imm(&b, v, 1);
   nir_store_global(&b, s, addr, .write_mask = 1);

   CHECK(!hk_nir_uses_float64(b.shader));
   CHECK(!hk_nir_lower_fp64_subgroups(b.shader));
   CHECK(!hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   ralloc_free(b.shader);
}

struct target_spec {
   const char *name;
   enum agx_chip chip;
   enum agx_isa_encoding enc;
};

static void
preprocess_for_target(nir_shader *nir, const struct target_spec *t)
{
   if (t->enc == AGX_ISA_ENCODING_AGX2)
      agx_preprocess_nir_for_encoding(nir, AGX_ISA_ENCODING_AGX2);
   else if (t->enc == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5_chip(nir, t->chip);
   else
      agx_preprocess_nir_native(nir, t->chip);
}

/* Follow the exact driver order:
 *   hk_nir_lower_fp64_subgroups() -> agx_preprocess_nir*()
 *   -> hk_nir_lower_softfloat64_with_lib() -> agx_compile_shader_nir(). */
static void
lower_and_compile_target(const nir_shader *lib, nir_shader *nir,
                         const struct target_spec *t, const char *label,
                         bool print_stats)
{
   CHECK(hk_nir_uses_float64(nir));

   int64_t t0 = os_time_get_nano();
   hk_nir_lower_fp64_subgroups(nir);
   preprocess_for_target(nir, t);

   bool lowered = hk_nir_lower_softfloat64_with_lib(nir, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(nir));
   nir_validate_shader(nir, label);

   unsigned nir_instrs = count_nir_instrs(nir);

   struct agx_shader_key key = {0};
   key.dev.chip = t->chip;
   key.dev.encoding = t->enc;
   struct agx_shader_part out = {0};
   bool ok = agx_compile_shader_nir(nir, &key, &out);
   if (!ok) {
      fprintf(stderr, "agx_compile_shader_nir FAILED for %s (%s)\n",
              label, t->name);
      nir_print_shader(nir, stderr);
      abort();
   }
   int64_t elapsed_us = (os_time_get_nano() - t0) / 1000;
   CHECK(out.info.binary_size > 0);
   if (print_stats) {
      fprintf(stderr, "hk_softfloat64 stats [%s/%s]: %u NIR instrs, %u B binary, %.2f ms\n",
              label, t->name, nir_instrs, out.info.binary_size,
              (double)elapsed_us / 1000.0);
   }
   free(out.binary);
   ralloc_free(nir);
}

/* Verify that hk_nir_lower_fp64_subgroups() runs before agx_preprocess_nir*()
 * and keeps a 64-bit float subgroup reduce inside a single dont_unroll loop
 * with one fadd@64 rather than letting agx_nir_lower_subgroups unroll it. */
static void
test_subgroup_loop_preserved_before_preprocess(const nir_shader *lib)
{
   static const struct target_spec g17p = {
      "G17P", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_reduce_loop_check");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
   nir_def *r = nir_reduce(&b, a, .reduction_op = nir_op_fadd, .cluster_size = 32);
   nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);

   bool sg_lowered = hk_nir_lower_fp64_subgroups(b.shader);
   CHECK(sg_lowered);
   preprocess_for_target(b.shader, &g17p);
   nir_validate_shader(b.shader, "fp64_reduce_after_preprocess");

   unsigned fadd64_count = 0;
   unsigned dont_unroll_loops = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control == nir_loop_control_dont_unroll)
            dont_unroll_loops++;
      }
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd && alu->def.bit_size == 64)
               fadd64_count++;
         }
      }
   }
   CHECK(dont_unroll_loops == 1);
   CHECK(fadd64_count == 1);

   bool lowered = hk_nir_lower_softfloat64_with_lib(b.shader, lib);
   CHECK(lowered);
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "fp64_reduce_after_softfloat64");

   struct agx_shader_key key = {0};
   key.dev.chip = g17p.chip;
   key.dev.encoding = g17p.enc;
   struct agx_shader_part out = {0};
   bool ok = agx_compile_shader_nir(b.shader, &key, &out);
   CHECK(ok && out.info.binary_size > 0);
   free(out.binary);
   ralloc_free(b.shader);
}

/* Exercise the compute kernel produced by RT lowering. Keep all components
 * live across traversal and bound expansion by shader size, independent of
 * the speed or load of the test host.
 */
static void
test_clustered_rt_compile(const nir_shader *lib, nir_op op, unsigned width)
{
   const struct target_spec target = {
      "G17P", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "clustered_fp64_rt");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *addr = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 0),
                            nir_u2u64(&b, nir_ishl_imm(&b, lane, 5)));
   nir_def *v = nir_load_global(&b, width, 64, addr, .align_mul = 8);
   nir_def *result = nir_reduce(&b, v, .reduction_op = op, .cluster_size = 32);
   nir_intersect_ray_gen1_agx(&b, nir_imm_int64(&b, 1),
                              nir_load_preamble(&b, 1, 64, .base = 12),
                              lane, nir_imm_int(&b, 0), .base = 123);
   nir_store_global(&b, result, addr, .write_mask = BITFIELD_MASK(width),
                    .align_mul = 8);

   CHECK(hk_nir_lower_fp64_subgroups(b.shader));
   preprocess_for_target(b.shader, &target);
   CHECK(hk_nir_lower_softfloat64_with_lib(b.shader, lib));
   CHECK(!hk_nir_uses_float64(b.shader));
   nir_validate_shader(b.shader, "clustered_fp64_rt");

   struct agx_shader_key key = {0};
   key.dev.chip = target.chip;
   key.dev.encoding = target.enc;
   key.has_scratch = true;
   key.max_scratch_B = 4096;
   key.no_preamble = true;
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.uses_ray_traversal);
   CHECK(out.info.binary_size > 0);
   CHECK(out.info.stats.instrs > 0 && out.info.stats.instrs < 1024 * width);
   free(out.binary);
   ralloc_free(b.shader);
}

static void
test_full_ops_and_compile(const nir_shader *lib, const struct target_spec *t,
                          bool print_stats)
{
   /* 1. Basic arithmetic + rounding + comparisons + conversions. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_arith");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *d = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 16), .align_mul = 8);
      nir_def *h_in = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 24), .align_mul = 2);
      nir_def *i16_in = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 26), .align_mul = 2);

      nir_def *r = nir_fadd(&b, a, c);
      r = nir_fsub(&b, r, d);
      r = nir_fmul(&b, r, c);
      r = nir_fmad(&b, r, a, nir_fneg(&b, c));
      r = nir_fmin(&b, r, nir_fmax(&b, a, d));
      r = nir_fadd(&b, r, nir_ftrunc(&b, a));
      r = nir_fadd(&b, r, nir_ffloor(&b, c));
      r = nir_fadd(&b, r, nir_fceil(&b, d));
      r = nir_fadd(&b, r, nir_fround_even(&b, a));
      r = nir_fadd(&b, r, nir_f2f64(&b, h_in));
      r = nir_fadd(&b, r, nir_i2f64(&b, i16_in));
      r = nir_fadd(&b, r, nir_ldexp(&b, a, nir_imm_int(&b, 2)));
      r = nir_fadd(&b, r, nir_frexp_sig(&b, c));

      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      nir_store_global(&b, nir_f2f32(&b, r), nir_iadd_imm(&b, base, 40), .write_mask = 1, .align_mul = 4);
      nir_store_global(&b, nir_f2f16(&b, r), nir_iadd_imm(&b, base, 44), .write_mask = 1, .align_mul = 2);
      nir_store_global(&b, nir_f2i64(&b, r), nir_iadd_imm(&b, base, 48), .write_mask = 1, .align_mul = 8);
      nir_store_global(&b, nir_f2u16(&b, r), nir_iadd_imm(&b, base, 56), .write_mask = 1, .align_mul = 2);
      lower_and_compile_target(lib, b.shader, t, "fp64_arith", print_stats);
   }

   /* 2a. Division. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_div");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_store_global(&b, nir_fdiv(&b, a, c), nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_div", print_stats);
   }

   /* 2b. Sqrt + rsq. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_sqrt_rsq");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *r = nir_fadd(&b, nir_fsqrt(&b, nir_fabs(&b, a)), nir_frsq(&b, nir_fabs(&b, c)));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_sqrt_rsq", print_stats);
   }

   /* 2c. Mod + flrp. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_mod_flrp");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *c = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 8), .align_mul = 8);
      nir_def *d = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, base, 16), .align_mul = 8);
      nir_def *r = nir_fadd(&b, nir_fmod(&b, a, c), nir_flrp(&b, a, c, d));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_mod_flrp", print_stats);
   }

   /* 3. Subgroup FP64 reduction + clustered + scan + partitioned + vote_feq. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp64_subgroups");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *a = nir_load_global(&b, 1, 64, base, .align_mul = 8);
      nir_def *r = nir_reduce(&b, a, .reduction_op = nir_op_fadd, .cluster_size = 4);
      nir_def *inc = nir_inclusive_scan(&b, a, .reduction_op = nir_op_fmin);
      nir_def *exc = nir_exclusive_scan(&b, a, .reduction_op = nir_op_fmax);
      nir_def *part = nir_subgroup_partition_nv(&b, a, .src_type = nir_type_float64);
      nir_def *pr = nir_partitioned_reduce_nv(&b, a, part, .reduction_op = nir_op_fmul);
      nir_def *all_eq = nir_vote_feq(&b, 1, r);
      r = nir_fadd(&b, r, inc);
      r = nir_fadd(&b, r, exc);
      r = nir_fadd(&b, r, pr);
      r = nir_fadd(&b, r, nir_b2f64(&b, all_eq));
      nir_store_global(&b, r, nir_iadd_imm(&b, base, 32), .write_mask = 1, .align_mul = 8);
      lower_and_compile_target(lib, b.shader, t, "fp64_subgroups", print_stats);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   nir_shader *lib = hk_create_softfloat64_shader();
   CHECK(lib != NULL);

   test_non_fp64_fast_path(lib);
   test_f64_to_f16_single_rounding(lib);
   test_f64_to_f32_rtz(lib);
   test_subgroup_loop_preserved_before_preprocess(lib);
   test_clustered_rt_compile(lib, nir_op_fadd, 4);
   test_clustered_rt_compile(lib, nir_op_fmul, 3);

   static const struct target_spec targets[] = {
      {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2},
      {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B},
      {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i)
      test_full_ops_and_compile(lib, &targets[i], targets[i].chip == AGX_CHIP_G17P);

   ralloc_free(lib);
   glsl_type_singleton_decref();
   return 0;
}
