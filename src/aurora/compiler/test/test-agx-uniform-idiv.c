/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned
count_op(nir_shader *nir, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static uint32_t
ref_op(nir_op op, uint32_t nu, uint32_t du)
{
   int32_t ns = (int32_t)nu;
   int32_t ds = (int32_t)du;
   switch (op) {
   case nir_op_udiv:
      return nu / du;
   case nir_op_umod:
      return nu % du;
   case nir_op_idiv:
      if (ns == INT32_MIN && ds == -1)
         return (uint32_t)INT32_MIN;
      return (uint32_t)(ns / ds);
   case nir_op_irem:
      if (ns == INT32_MIN && ds == -1)
         return 0;
      return (uint32_t)(ns % ds);
   case nir_op_imod: {
      if (ns == INT32_MIN && ds == -1)
         return 0;
      int32_t r = ns % ds;
      if (r != 0 && ((r ^ ds) < 0))
         r += ds;
      return (uint32_t)r;
   }
   default:
      abort();
   }
}

static uint32_t
eval_lowered(nir_shader *lowered, uint32_t n_val, uint32_t d_val)
{
   nir_shader *clone = nir_shader_clone(NULL, lowered);
   nir_function_impl *impl = nir_shader_get_entrypoint(clone);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def *v = nir_imm_ivec3(&b, (int)n_val, 0, 0);
            nir_def_replace(&intr->def, v);
         } else if (intr->intrinsic == nir_intrinsic_load_global) {
            b.cursor = nir_before_instr(instr);
            nir_def *v = nir_imm_int(&b, (int)n_val);
            nir_def_replace(&intr->def, v);
         } else if (intr->intrinsic == nir_intrinsic_load_push_constant ||
                    intr->intrinsic == nir_intrinsic_load_preamble) {
            b.cursor = nir_before_instr(instr);
            nir_def *v = nir_imm_int(&b, (int)d_val);
            nir_def_replace(&intr->def, v);
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(clone);
      progress |= nir_opt_copy_prop(clone);
      progress |= nir_opt_dce(clone);
   } while (progress);

   uint32_t result = 0;
   bool found = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global) {
            nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
            if (!nir_src_is_const(st->src[0])) {
               fprintf(stderr, "FAIL: lowered shader did not constant-fold for n=0x%x d=0x%x\n",
                       n_val, d_val);
               nir_print_shader(clone, stderr);
               exit(1);
            }
            result = nir_src_as_uint(st->src[0]);
            found = true;
         }
      }
   }
   if (!found) {
      fprintf(stderr, "FAIL: store_global missing\n");
      exit(1);
   }
   ralloc_free(clone);
   return result;
}

static void
check_op(nir_op op)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "uniform_idiv");
   /* Use an unbounded divergent load_global so range analysis cannot assume
    * workgroup_size[0] == 1 bounds the dividend to 0. */
   nir_def *n = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x2000));
   nir_def *div = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *res = nir_build_alu2(&b, op, n, div);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

   bool progress = agx_nir_opt_uniform_idiv(b.shader);
   nir_validate_shader(b.shader, "after agx_nir_opt_uniform_idiv");
   if (!progress || count_op(b.shader, op) != 0) {
      fprintf(stderr, "FAIL: op %s was not lowered\n", nir_op_infos[op].name);
      exit(1);
   }

   static const uint32_t dividends[] = {
      0u, 1u, 2u, 7u, 15u, 16u, 1000u, 0x7ffffffeu, 0x7fffffffu,
      0x80000000u, 0x80000001u, 0xfffffff9u, 0xfffffffeu, 0xffffffffu,
   };
   static const uint32_t divisors[] = {
      1u, 2u, 3u, 5u, 7u, 16u, 255u, 65535u, 0x7fffffffu,
      0x80000000u, 0x80000001u, 0xfffffff9u, 0xfffffffeu, 0xffffffffu,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(dividends); ++i) {
      for (unsigned j = 0; j < ARRAY_SIZE(divisors); ++j) {
         uint32_t got = eval_lowered(b.shader, dividends[i], divisors[j]);
         uint32_t exp = ref_op(op, dividends[i], divisors[j]);
         if (got != exp) {
            fprintf(stderr, "FAIL: %s(0x%08x, 0x%08x) = 0x%08x, expected 0x%08x\n",
                    nir_op_infos[op].name, dividends[i], divisors[j], got, exp);
            exit(1);
         }
      }
   }

   ralloc_free(b.shader);
}

static void
check_skipped_cases(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "uniform_idiv_skip");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *lid1 = nir_channel(&b, nir_load_local_invocation_id(&b), 1);
   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *ssbo = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *sh = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *pc0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *pc1 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));

   /* Divergent, const, non-preamble-movable (wgid, ssbo, shared), and
    * preamble-movable/preamble-movable divisions must all stay untouched. */
   nir_def *q1 = nir_udiv(&b, lid, lid1);
   nir_def *q2 = nir_udiv(&b, lid, nir_imm_int(&b, 7));
   nir_def *q3 = nir_udiv(&b, lid, wgid);
   nir_def *q4 = nir_udiv(&b, lid, ssbo);
   nir_def *q5 = nir_udiv(&b, lid, sh);
   nir_def *q6 = nir_udiv(&b, pc0, pc1);

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, q1, q2), nir_iadd(&b, q3, q4));
   sum = nir_iadd(&b, sum, nir_iadd(&b, q5, q6));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));

   bool progress = agx_nir_opt_uniform_idiv(b.shader);
   nir_validate_shader(b.shader, "after skipped agx_nir_opt_uniform_idiv");
   if (progress || count_op(b.shader, nir_op_udiv) != 6) {
      fprintf(stderr, "FAIL: non-preamble/const/uniform-uniform divisors should be skipped (progress=%d udivs=%u)\n",
              progress, count_op(b.shader, nir_op_udiv));
      exit(1);
   }
   ralloc_free(b.shader);
}

static void
check_agx_intrinsic_coexistence(void)
{
   /* Presence of AGX intrinsics unknown to nir_divergence_analysis must not
    * crash or prevent lowering a valid push-constant divisor. */
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "uniform_idiv_agx_intr");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *sys = nir_load_sysval_agx(&b, 1, 32, .binding = 0, .desc_set = 0);
   nir_def *div = nir_iadd_imm(&b, sys, 1);
   nir_def *q = nir_udiv(&b, lid, div);
   nir_store_global(&b, q, nir_imm_int64(&b, 0x1000));

   bool progress = agx_nir_opt_uniform_idiv(b.shader);
   nir_validate_shader(b.shader, "after agx intrinsic uniform_idiv");
   if (!progress || count_op(b.shader, nir_op_udiv) != 0) {
      fprintf(stderr, "FAIL: load_sysval_agx divisor should lower cleanly\n");
      exit(1);
   }
   ralloc_free(b.shader);
}


static const uint32_t edge_dividends[] = {
   0u, 1u, 2u, 7u, 15u, 16u, 1000u, 0x7ffffffeu, 0x7fffffffu,
   0x80000000u, 0x80000001u, 0xfffffff9u, 0xfffffffeu, 0xffffffffu,
};
static const uint32_t edge_divisors[] = {
   1u, 2u, 3u, 5u, 7u, 16u, 255u, 65535u, 0x7fffffffu,
   0x80000000u, 0x80000001u, 0xfffffff9u, 0xfffffffeu, 0xffffffffu,
};

static void
check_exact(nir_shader *lowered, nir_op op, const char *what)
{
   for (unsigned i = 0; i < ARRAY_SIZE(edge_dividends); ++i) {
      for (unsigned j = 0; j < ARRAY_SIZE(edge_divisors); ++j) {
         uint32_t got = eval_lowered(lowered, edge_dividends[i], edge_divisors[j]);
         uint32_t exp = ref_op(op, edge_dividends[i], edge_divisors[j]);
         if (got != exp) {
            fprintf(stderr, "FAIL: %s: %s(0x%08x, 0x%08x) = 0x%08x, expected 0x%08x\n",
                    what, nir_op_infos[op].name, edge_dividends[i],
                    edge_divisors[j], got, exp);
            exit(1);
         }
      }
   }
}

/* A signed division of an invocation's index by a push constant, as a
 * reshaping copy computes its store index. */
static nir_shader *
signed_division_shader(nir_op op, bool preamble_divisor)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "uniform_idiv_compile");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *div = preamble_divisor
                     ? nir_load_preamble(&b, 1, 32, .base = 20)
                     : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_store_global(&b, nir_build_alu2(&b, op, lid, div),
                    nir_imm_int64(&b, 0x1000));
   return b.shader;
}

/* Compile-time lowering picks the exact reciprocal only when the compile forms
 * a preamble to compute it in. Without one, the reciprocal calculation would
 * run in every invocation, so nir_lower_idiv handles the division as before.
 * umax marks the exact-reciprocal sequence (it clamps the divisor and the
 * first estimate); nir_lower_idiv does not use it. Both lowerings must stay
 * exact. */
static void
check_lowering_follows_preamble(void)
{
   static const nir_op ops[] = {nir_op_idiv, nir_op_imod, nir_op_irem};
   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      for (unsigned forms = 0; forms < 2; ++forms) {
         nir_shader *s = signed_division_shader(ops[i], false);
         agx_nir_lower_integer_division(s, forms);
         nir_validate_shader(s, "after agx_nir_lower_integer_division");
         const unsigned left = count_op(s, nir_op_idiv) + count_op(s, nir_op_imod) +
                               count_op(s, nir_op_irem);
         const unsigned exact = count_op(s, nir_op_umax);
         if (left || (forms ? exact == 0 : exact != 0)) {
            fprintf(stderr, "FAIL: %s with%s a preamble: %u divisions left, "
                            "%u umax (expected %s)\n",
                    nir_op_infos[ops[i]].name, forms ? "" : "out", left, exact,
                    forms ? "the exact reciprocal" : "nir_lower_idiv");
            exit(1);
         }
         check_exact(s, ops[i], forms ? "with a preamble" : "without a preamble");
         ralloc_free(s);
      }
   }
}

/* Borealis loads push constants through a push-constant variable until it
 * lowers shader I/O, after preprocessing. Preprocessing rewrites a signed
 * division with a nonnegative dividend to udiv; the compile step, which then
 * sees load_push_constant, must give it the exact reciprocal. */
static void
check_push_constant_survives_preprocess(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "uniform_idiv_deref");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_variable *pc =
      nir_variable_create(b.shader, nir_var_mem_push_const, glsl_uint_type(), "pc");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *div = nir_load_deref(&b, nir_build_deref_var(&b, pc));
   nir_store_global(&b, nir_idiv(&b, lid, div), nir_imm_int64(&b, 0x1000));

   agx_preprocess_nir_native(b.shader, AGX_CHIP_G17P);
   if (count_op(b.shader, nir_op_idiv) != 0 ||
       count_op(b.shader, nir_op_udiv) != 1) {
      fprintf(stderr, "FAIL: preprocessing did not leave one udiv by the "
                      "push constant for the key to lower\n");
      exit(1);
   }

   /* A scalar is explicitly laid out already, at offset 0. */
   NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   agx_nir_lower_integer_division(b.shader, true);
   if (count_op(b.shader, nir_op_udiv) != 0 ||
       count_op(b.shader, nir_op_umax) == 0) {
      fprintf(stderr, "FAIL: the lowered push-constant divisor did not get "
                      "the exact reciprocal\n");
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Borealis' uniform copies put push constants in preamble registers. */
static void
check_preamble_register_divisor(void)
{
   nir_shader *s = signed_division_shader(nir_op_idiv, true);
   if (!agx_nir_opt_uniform_idiv(s) || count_op(s, nir_op_idiv) != 0) {
      fprintf(stderr, "FAIL: a load_preamble divisor was not lowered\n");
      exit(1);
   }
   check_exact(s, nir_op_idiv, "load_preamble divisor");
   ralloc_free(s);
}

/* Bounded 32-bit udiv/umod (max_n * max_d <= UINT32_MAX) uses M_ceil with zero
 * main-shader correction step (1 uge total, inside the preamble reciprocal, vs
 * 2 uge in the unbounded path). When d >= 2 is proven, udiv has no main-shader
 * bcsel either. */
static void
check_bounded_32bit_zero_correction(void)
{
   static const uint32_t ns16[] = {0u, 1u, 2u, 3u, 255u, 1000u, 65534u, 65535u};
   static const uint32_t ds_any[] = {
      1u, 2u, 3u, 5u, 7u, 16u, 255u, 65534u, 65535u, 65536u, 65537u,
      0x7fffffffu, 0x80000000u, 0xffffffffu,
   };
   static const uint32_t ns20[] = {
      0u, 1u, 65535u, 65536u, 500000u, 1048574u, 1048575u,
   };
   static const uint32_t ds12[] = {1u, 2u, 3u, 7u, 255u, 4094u, 4095u};

   /* Modes 0-2: n <= 65535 with completely unbounded 32-bit d (udiv, udiv d>=2,
    * umod). Mode 3: n <= 0xfffff (20-bit) with d <= 0xfff (12-bit, product < 2^32). */
   for (unsigned mode = 0; mode < 4; ++mode) {
      const nir_op op = mode == 2 ? nir_op_umod : nir_op_udiv;
      const bool force_ge2 = (mode == 1);
      const bool wide_pair = (mode == 3);
      const nir_shader_compiler_options opts = {0};
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                     "uniform_idiv_bounded");
      nir_def *raw_n = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x2000));
      nir_def *div = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *n = nir_iand_imm(&b, raw_n, wide_pair ? 0xfffffu : 0xffffu);
      nir_def *d = wide_pair ? nir_iand_imm(&b, div, 0xfffu) : div;
      if (force_ge2)
         d = nir_umax(&b, d, nir_imm_int(&b, 2));
      nir_def *res = nir_build_alu2(&b, op, n, d);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x1000));

      bool progress = agx_nir_opt_uniform_idiv(b.shader);
      nir_validate_shader(b.shader, "after bounded uniform_idiv");
      if (!progress || count_op(b.shader, op) != 0) {
         fprintf(stderr, "FAIL: bounded mode %u not lowered\n", mode);
         exit(1);
      }
      /* Only 1 uge (inside uniform_floor_recip_ge2); no main-shader correction. */
      if (count_op(b.shader, nir_op_uge) != 1) {
         fprintf(stderr, "FAIL: bounded mode %u expected 1 uge, got %u\n",
                 mode, count_op(b.shader, nir_op_uge));
         exit(1);
      }
      /* force_ge2: only 2 bcsels (both inside uniform_ceil_recip_ge2). */
      if (force_ge2 && count_op(b.shader, nir_op_bcsel) != 2) {
         fprintf(stderr, "FAIL: bounded ge2 expected 2 bcsels, got %u\n",
                 count_op(b.shader, nir_op_bcsel));
         exit(1);
      }

      const uint32_t *ns = wide_pair ? ns20 : ns16;
      const unsigned n_cnt = wide_pair ? ARRAY_SIZE(ns20) : ARRAY_SIZE(ns16);
      const uint32_t *ds = wide_pair ? ds12 : ds_any;
      const unsigned d_cnt = wide_pair ? ARRAY_SIZE(ds12) : ARRAY_SIZE(ds_any);

      for (unsigned i = 0; i < n_cnt; ++i) {
         for (unsigned j = 0; j < d_cnt; ++j) {
            if (force_ge2 && ds[j] < 2)
               continue;
            uint32_t got = eval_lowered(b.shader, ns[i], ds[j]);
            uint32_t exp = ref_op(op, ns[i], ds[j]);
            if (got != exp) {
               fprintf(stderr, "FAIL: bounded mode %u (%u, %u) = %u, exp %u\n",
                       mode, ns[i], ds[j], got, exp);
               exit(1);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

/* 16-bit uniform division and modulo (unsigned and signed) lower via exact
 * zero-correction M_ceil and match 16-bit edge semantics including INT16_MIN. */
static void
check_16bit_ops(void)
{
   static const nir_op ops[] = {
      nir_op_udiv, nir_op_umod, nir_op_idiv, nir_op_irem, nir_op_imod,
   };
   static const uint16_t u_ns[] = {0, 1, 2, 7, 255, 32767, 32768, 65534, 65535};
   static const uint16_t u_ds[] = {1, 2, 3, 5, 7, 16, 255, 32768, 65535};
   static const int16_t s_ns[] = {0, 1, -1, 7, -7, 32767, -32767, -32768};
   static const int16_t s_ds[] = {1, -1, 2, -2, 3, -3, 255, -255, 32767, -32768};

   for (unsigned o = 0; o < ARRAY_SIZE(ops); ++o) {
      const nir_op op = ops[o];
      const bool is_unsigned = (op == nir_op_udiv || op == nir_op_umod);
      const nir_shader_compiler_options opts = {0};
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                     "uniform_idiv_16bit");
      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *div = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *n16 = nir_u2u16(&b, lid);
      nir_def *d16 = nir_u2u16(&b, div);
      nir_def *res16 = nir_build_alu2(&b, op, n16, d16);
      nir_def *res32 = is_unsigned ? nir_u2u32(&b, res16) : nir_i2i32(&b, res16);
      nir_store_global(&b, res32, nir_imm_int64(&b, 0x1000));

      bool progress = agx_nir_opt_uniform_idiv(b.shader);
      nir_validate_shader(b.shader, "after 16-bit uniform_idiv");
      if (!progress || count_op(b.shader, op) != 0) {
         fprintf(stderr, "FAIL: 16-bit %s not lowered\n", nir_op_infos[op].name);
         exit(1);
      }

      if (is_unsigned) {
         for (unsigned i = 0; i < ARRAY_SIZE(u_ns); ++i) {
            for (unsigned j = 0; j < ARRAY_SIZE(u_ds); ++j) {
               uint32_t got = eval_lowered(b.shader, u_ns[i], u_ds[j]);
               uint32_t exp = op == nir_op_udiv ? (uint32_t)(u_ns[i] / u_ds[j])
                                                : (uint32_t)(u_ns[i] % u_ds[j]);
               if (got != exp) {
                  fprintf(stderr, "FAIL: 16-bit %s(%u, %u) = %u, exp %u\n",
                          nir_op_infos[op].name, u_ns[i], u_ds[j], got, exp);
                  exit(1);
               }
            }
         }
      } else {
         for (unsigned i = 0; i < ARRAY_SIZE(s_ns); ++i) {
            for (unsigned j = 0; j < ARRAY_SIZE(s_ds); ++j) {
               int32_t ns = s_ns[i];
               int32_t ds = s_ds[j];
               int16_t exp16;
               if (op == nir_op_idiv) {
                  exp16 = (ns == INT16_MIN && ds == -1) ? INT16_MIN
                                                        : (int16_t)(ns / ds);
               } else if (op == nir_op_irem) {
                  exp16 = (ns == INT16_MIN && ds == -1) ? 0
                                                        : (int16_t)(ns % ds);
               } else {
                  int32_t r = (ns == INT16_MIN && ds == -1) ? 0 : (ns % ds);
                  if (r != 0 && ((r ^ ds) < 0))
                     r += ds;
                  exp16 = (int16_t)r;
               }
               uint32_t got = eval_lowered(b.shader, (uint32_t)(uint16_t)s_ns[i],
                                           (uint32_t)(uint16_t)s_ds[j]);
               uint32_t exp = (uint32_t)(int32_t)exp16;
               if (got != exp) {
                  fprintf(stderr, "FAIL: 16-bit %s(%d, %d) = %d, exp %d\n",
                          nir_op_infos[op].name, ns, ds, (int32_t)got, (int32_t)exp);
                  exit(1);
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

/* Readonly CAN_REORDER SSBO loads and get_ssbo_size are preamble-movable and
 * must lower cleanly while non-CAN_REORDER SSBO loads stay skipped. */
static void
check_readonly_ssbo_and_size_divisors(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "uniform_idiv_ssbo_ro");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ro = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                               .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   nir_def *sz = nir_get_ssbo_size(&b, 32, nir_imm_int(&b, 0));
   nir_def *q1 = nir_udiv(&b, lid, ro);
   nir_def *q2 = nir_umod(&b, lid, sz);
   nir_store_global(&b, nir_iadd(&b, q1, q2), nir_imm_int64(&b, 0x1000));

   bool progress = agx_nir_opt_uniform_idiv(b.shader);
   nir_validate_shader(b.shader, "after readonly ssbo uniform_idiv");
   if (!progress || count_op(b.shader, nir_op_udiv) != 0 ||
       count_op(b.shader, nir_op_umod) != 0) {
      fprintf(stderr, "FAIL: CAN_REORDER load_ssbo / get_ssbo_size should lower\n");
      exit(1);
   }
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_op(nir_op_udiv);
   check_op(nir_op_idiv);
   check_op(nir_op_umod);
   check_op(nir_op_irem);
   check_op(nir_op_imod);
   check_skipped_cases();
   check_agx_intrinsic_coexistence();
   check_lowering_follows_preamble();
   check_push_constant_survives_preprocess();
   check_preamble_register_divisor();
   check_bounded_32bit_zero_correction();
   check_16bit_ops();
   check_readonly_ssbo_and_size_divisors();
   glsl_type_singleton_decref();
   return 0;
}
