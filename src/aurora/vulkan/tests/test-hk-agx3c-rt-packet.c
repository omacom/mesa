/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The M5 intersector ray packet folds to the expected words: the tmax
 * admission rule for zero and subnormal maxima, the callback control word's
 * FORCE_CALLBACK/COMMIT_OPAQUE bits, shear axes and cull mask, and the setup
 * word's major axis and rounded-up error bound.
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "hk_nir_agx3c_rt_packet.h"
#include "compiler/spirv/spirv.h"

static const nir_shader_compiler_options options = {
   .lower_fdiv = true,
};

static nir_builder b;

static uint32_t
fold(nir_def *def)
{
   nir_store_global(&b, def, nir_imm_int64(&b, 0x1000), .align_mul = 4,
                    .write_mask = 1);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
            store = nir_instr_as_intrinsic(instr);
      }
   }
   if (!store || !nir_src_is_const(store->src[0])) {
      fprintf(stderr, "did not fold\n");
      nir_print_shader(b.shader, stderr);
      exit(1);
   }
   uint32_t v = nir_src_as_uint(store->src[0]);
   nir_instr_remove(&store->instr);
   b.cursor = nir_after_impl(b.impl);
   return v;
}

static uint32_t
fbits(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

static int failures;
#define EXPECT(a, e)                                                              do {                                                                              uint32_t a_ = (a), e_ = (e);                                                   if (a_ != e_) {                                                                   fprintf(stderr, "%s:%d: %s = 0x%08x, expected 0x%08x\n", __FILE__,                    __LINE__, #a, a_, e_);                                                 failures++;                                                                 }                                                                           } while (0)

static nir_def *
v3(float x, float y, float z)
{
   return nir_imm_vec3(&b, x, y, z);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "packet");

   /* tmax admission: zero and positive subnormals become FLT_MIN. */
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_float(&b, 0.0f))), fbits(FLT_MIN));
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_int(&b, 1))), fbits(FLT_MIN));
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_int(&b, 0x007fffff))), fbits(FLT_MIN));
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_float(&b, FLT_MIN))), fbits(FLT_MIN));
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_float(&b, 10.0f))), fbits(10.0f));
   EXPECT(fold(hk_m5_rt_admit_tmax(&b, nir_imm_float(&b, INFINITY))), fbits(INFINITY));

   /* Callback control word: always sets FORCE_CALLBACK and COMMIT_OPAQUE,
    * shear axes (swapped on negative major component), mutually-exclusive
    * facing cull (bits 8..9), and low 8 bits of cull_mask. */
   const uint32_t cb_base =
      HK_M5_RT_CTRL_FORCE_CALLBACK | HK_M5_RT_CTRL_COMMIT_OPAQUE;
   /* +Z major: kx = 0 (x), ky = 1 (y). */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0xff), v3(0, 0, 1))),
          cb_base | (0u << 2) | (1u << 4) | (0xffu << 18));
   /* -Z major: shear axes swap -> kx = 1 (y), ky = 0 (x). */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0xff), v3(0, 0, -1))),
          cb_base | (1u << 2) | (0u << 4) | (0xffu << 18));
   /* +X major: kx = 1 (y), ky = 2 (z); only low 8 bits of cull_mask kept. */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0x1f0), v3(2, 1, 0))),
          cb_base | (1u << 2) | (2u << 4) | (0xf0u << 18));
   /* -X major: kx = 2 (z), ky = 1 (y). */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0x3c), v3(-2, 1, 0))),
          cb_base | (2u << 2) | (1u << 4) | (0x3cu << 18));
   /* -Y major: kx = 0 (x), ky = 2 (z). */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 1), v3(0, -3, 1))),
          cb_base | (0u << 2) | (2u << 4) | (1u << 18));
   /* +Y major: kx = 2 (z), ky = 0 (x). */
   EXPECT(fold(hk_m5_rt_callback_control(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0x5a), v3(0, 3, 1))),
          cb_base | (2u << 2) | (0u << 4) | (0x5au << 18));
   /* Facing cull flags: back -> 1, front -> 2, both -> 0 (software fallback). */
   EXPECT(fold(hk_m5_rt_callback_control(
             &b, nir_imm_int(&b, SpvRayFlagsCullBackFacingTrianglesKHRMask),
             nir_imm_int(&b, 0xff), v3(0, 0, 1))),
          cb_base | (0u << 2) | (1u << 4) | (1u << 8) | (0xffu << 18));
   EXPECT(fold(hk_m5_rt_callback_control(
             &b, nir_imm_int(&b, SpvRayFlagsCullFrontFacingTrianglesKHRMask),
             nir_imm_int(&b, 0xff), v3(0, 0, 1))),
          cb_base | (0u << 2) | (1u << 4) | (2u << 8) | (0xffu << 18));
   EXPECT(fold(hk_m5_rt_callback_control(
             &b,
             nir_imm_int(&b, SpvRayFlagsCullBackFacingTrianglesKHRMask |
                             SpvRayFlagsCullFrontFacingTrianglesKHRMask),
             nir_imm_int(&b, 0xff), v3(0, 0, 1))),
          cb_base | (0u << 2) | (1u << 4) | (0xffu << 18));

   /* Exhaustive check across all 1024 Vulkan ray-flag combinations:
    * - FORCE_CALLBACK is set iff NoOpaque, CullOpaque, or SkipTriangles is
    *   set, and GEOMETRY_OPAQUE (bit 14) is ALWAYS clear when FORCE_CALLBACK
    *   is set;
    * - otherwise FORCE_OPAQUE (bit 0) iff Opaque, else GEOMETRY_OPAQUE (bit 14);
    * - FIRST_HIT (bit 11) is set iff TerminateOnFirstHit and !FORCE_CALLBACK;
    * - facing cull bits 8..9 set iff back XOR front. */
   for (uint32_t f = 0; f < 0x400; ++f) {
      struct hk_m5_rt_flag_bits known = {.ones = f, .zeros = ~f};
      uint32_t got = fold(hk_m5_rt_control(&b, nir_imm_int(&b, f),
                                           nir_imm_int(&b, 0xaa), v3(0, 0, 1),
                                           &known));
      const bool need_cb = (f & SpvRayFlagsNoOpaqueKHRMask) ||
                           (f & SpvRayFlagsCullOpaqueKHRMask) ||
                           (f & SpvRayFlagsSkipTrianglesKHRMask);
      const bool cb_back = f & SpvRayFlagsCullBackFacingTrianglesKHRMask;
      const bool cb_front = f & SpvRayFlagsCullFrontFacingTrianglesKHRMask;
      uint32_t exp = HK_M5_RT_CTRL_COMMIT_OPAQUE | (0u << 2) | (1u << 4) |
                     (0xaau << 18);
      if (need_cb)
         exp |= HK_M5_RT_CTRL_FORCE_CALLBACK;
      else if (f & SpvRayFlagsOpaqueKHRMask)
         exp |= HK_M5_RT_CTRL_FORCE_OPAQUE;
      else
         exp |= HK_M5_RT_CTRL_GEOMETRY_OPAQUE;
      if (cb_back && !cb_front)
         exp |= 1u << HK_M5_RT_CTRL_CULL_SHIFT;
      else if (cb_front && !cb_back)
         exp |= 2u << HK_M5_RT_CTRL_CULL_SHIFT;
      if (!need_cb && (f & SpvRayFlagsTerminateOnFirstHitKHRMask))
         exp |= HK_M5_RT_CTRL_FIRST_HIT;
      EXPECT(got, exp);

      /* Also verify enable_first_hit=false clears bit 11. */
      nir_def *kz = NULL;
      uint32_t got_nofh = fold(hk_m5_rt_control_with_kz(
         &b, nir_imm_int(&b, f), nir_imm_int(&b, 0xaa), v3(0, 0, 1), &known,
         false, false, &kz));
      EXPECT(got_nofh, exp & ~HK_M5_RT_CTRL_FIRST_HIT);
   }

   /* Static flag analysis through xor, not, shifts and add. */
   {
      nir_builder db =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "flags");
      nir_def *u = nir_load_global(&db, 1, 32, nir_imm_int64(&db, 0x2000), .align_mul = 4);
      nir_def *v = nir_load_global(&db, 1, 32, nir_imm_int64(&db, 0x2004), .align_mul = 4);
      nir_def *dyn_cull = nir_iadd_imm(
         &db,
         nir_iand_imm(&db, nir_ushr_imm(&db, v, 4),
                      SpvRayFlagsCullBackFacingTrianglesKHRMask),
         SpvRayFlagsCullBackFacingTrianglesKHRMask);
      nir_def *dyn_facing = nir_ior_imm(
         &db, nir_ior(&db, nir_iand_imm(&db, u, SpvRayFlagsOpaqueKHRMask), dyn_cull),
         SpvRayFlagsTerminateOnFirstHitKHRMask);
      struct hk_m5_rt_flag_bits fb1 =
         hk_m5_rt_analyze_flags(nir_get_scalar(dyn_facing, 0));
      EXPECT(fb1.ones, SpvRayFlagsTerminateOnFirstHitKHRMask);
      EXPECT(fb1.zeros & (SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask |
                          SpvRayFlagsCullNoOpaqueKHRMask |
                          SpvRayFlagsSkipTrianglesKHRMask),
             SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask |
                SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipTrianglesKHRMask);
      EXPECT(hk_m5_rt_no_nonopaque_triangles(nir_get_scalar(dyn_facing, 0)), 0);

      nir_def *dyn_xor = nir_ior_imm(
         &db,
         nir_ixor(&db,
                  nir_iand_imm(&db, nir_ishl_imm(&db, u, 2),
                               SpvRayFlagsTerminateOnFirstHitKHRMask),
                  nir_imm_int(&db, SpvRayFlagsTerminateOnFirstHitKHRMask)),
         SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask);
      struct hk_m5_rt_flag_bits fb2 =
         hk_m5_rt_analyze_flags(nir_get_scalar(dyn_xor, 0));
      EXPECT(fb2.ones, SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask);
      EXPECT(fb2.zeros & SpvRayFlagsNoOpaqueKHRMask, SpvRayFlagsNoOpaqueKHRMask);
      EXPECT(hk_m5_rt_no_nonopaque_triangles(nir_get_scalar(dyn_xor, 0)), 1);
      ralloc_free(db.shader);
   }

   /* Bound encoding rounds up. */
   EXPECT(fold(hk_m5_rt_encode_bound(&b, nir_imm_int(&b, 0x3a800000))), 0x1d40);
   EXPECT(fold(hk_m5_rt_encode_bound(&b, nir_imm_int(&b, 0x3a800001))), 0x1d41);
   /* Infinity keeps its exponent; past it the field saturates at 14 bits. */
   EXPECT(fold(hk_m5_rt_encode_bound(&b, nir_imm_int(&b, 0x7f800000))), 0x3fc0);
   EXPECT(fold(hk_m5_rt_encode_bound(&b, nir_imm_int(&b, 0x7fffffff))), 0x3fff);

   /* Setup word: kz = 2; the root box is at most 2 away, so the bound is
    * 2^-19 plus one ulp. */
   struct hk_m5_rt_ray ray = {
      .origin = v3(0, 0, 0), .direction = v3(0, 0.5f, 1),
      .tmin = nir_imm_float(&b, 0), .tmax = nir_imm_float(&b, 10),
      .flags = nir_imm_int(&b, 0), .cull_mask = nir_imm_int(&b, 0xff),
      .root_min = v3(-1, -1, -1), .root_max = v3(1, 1, 2),
   };
   EXPECT(fold(hk_m5_rt_setup(&b, &ray)), (2u << 16) | (0x1b01u << 18));
   /* NaN root bounds (an empty structure) give the smallest bound. Folding
    * removed the earlier sources, so build them again. */
   ray.origin = v3(0, 0, 0);
   ray.direction = v3(0, 0.5f, 1);
   ray.root_min = v3(NAN, NAN, NAN);
   ray.root_max = v3(NAN, NAN, NAN);
   EXPECT(fold(hk_m5_rt_setup(&b, &ray)), (2u << 16) | (1u << 18));
   /* Zero distance and +inf distance root bounds match encode_bound(d*2^-20 + 1). */
   ray.origin = v3(1, 2, 3);
   ray.direction = v3(0, 0.5f, 1);
   ray.root_min = v3(1, 2, 3);
   ray.root_max = v3(1, 2, 3);
   EXPECT(fold(hk_m5_rt_setup(&b, &ray)), (2u << 16) | (1u << 18));
   ray.origin = v3(0, 0, 0);
   ray.direction = v3(0, 0.5f, 1);
   ray.root_min = v3(-INFINITY, -1, -1);
   ray.root_max = v3(1, 1, 1);
   EXPECT(fold(hk_m5_rt_setup(&b, &ray)), (2u << 16) | (0x3fc1u << 18));

   /* Dynamic (non-constant) root bounds must keep a NaN-preserving guard
    * through nir_opt_algebraic; otherwise feq(d, d) folds to true and empty
    * structures emit saturated NaN bounds at runtime. */
   {
      nir_builder db =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "dyn");
      nir_def *addr = nir_imm_int64(&db, 0x2000);
      nir_def *b0 = nir_load_global(&db, 4, 32, addr, .align_mul = 16);
      nir_def *b1 =
         nir_load_global(&db, 2, 32, nir_iadd_imm(&db, addr, 16), .align_mul = 8);
      struct hk_m5_rt_ray dray = {
         .origin = nir_imm_vec3(&db, 0, 0, 0),
         .direction = nir_imm_vec3(&db, 0, 0.5f, 1),
         .tmin = nir_imm_float(&db, 0),
         .tmax = nir_imm_float(&db, 10),
         .flags = nir_imm_int(&db, 0),
         .cull_mask = nir_imm_int(&db, 0xff),
         .root_min = nir_vec3(&db, nir_channel(&db, b0, 0),
                              nir_channel(&db, b0, 1), nir_channel(&db, b0, 2)),
         .root_max = nir_vec3(&db, nir_channel(&db, b0, 3),
                              nir_channel(&db, b1, 0), nir_channel(&db, b1, 1)),
      };
      nir_store_global(&db, hk_m5_rt_setup(&db, &dray),
                       nir_imm_int64(&db, 0x3000), .align_mul = 4,
                       .write_mask = 1);
      bool progress;
      do {
         progress = false;
         progress |= nir_opt_copy_prop(db.shader);
         progress |= nir_opt_fp_math_ctrl(db.shader);
         progress |= nir_opt_algebraic(db.shader);
         progress |= nir_opt_constant_folding(db.shader);
         progress |= nir_opt_dce(db.shader);
      } while (progress);

      bool found_nan_check = false;
      nir_foreach_block(block, db.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
                nir_alu_instr_is_nan_preserve(alu) &&
                alu->src[0].src.ssa == alu->src[1].src.ssa) {
               found_nan_check = true;
            }
         }
      }
      if (!found_nan_check) {
         fprintf(stderr, "hk_m5_rt_setup: NaN guard folded away by nir_opt_algebraic\n");
         failures++;
      }
      ralloc_free(db.shader);
   }

   ralloc_free(b.shader);
   glsl_type_singleton_decref();
   if (failures)
      return 1;
   printf("ok\n");
   return 0;
}
