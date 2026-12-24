/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_agx3c_rt_packet.h"
#include "nir_builtin_builder.h"

#include <float.h>

#include "compiler/spirv/spirv.h"
#include "util/bitscan.h"
#include "util/macros.h"

/* Relative size of the setup word's error bound: the bound is this fraction
 * of the largest distance, along any axis, from the ray origin to the root
 * box. Eight ulps of binary32 at that distance, then one more ulp outward. */
#define HK_M5_RT_BOUND_SCALE (1.0f / (1 << 20))

static struct hk_m5_rt_flag_bits
common_flag_bits(struct hk_m5_rt_flag_bits a, struct hk_m5_rt_flag_bits b)
{
   return (struct hk_m5_rt_flag_bits){a.ones & b.ones, a.zeros & b.zeros};
}

static struct hk_m5_rt_flag_bits
analyze_flags_rec(nir_scalar flags, unsigned *budget)
{
   if (!flags.def || !*budget)
      return (struct hk_m5_rt_flag_bits){0};
   --(*budget);

   if (nir_scalar_is_const(flags)) {
      uint32_t v = nir_scalar_as_uint(flags);
      return (struct hk_m5_rt_flag_bits){v, ~v};
   }
   if (!nir_scalar_is_alu(flags))
      return (struct hk_m5_rt_flag_bits){0};

   switch (nir_scalar_alu_op(flags)) {
   case nir_op_iand: {
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), budget);
      return (struct hk_m5_rt_flag_bits){a.ones & b.ones, a.zeros | b.zeros};
   }
   case nir_op_ior: {
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), budget);
      return (struct hk_m5_rt_flag_bits){a.ones | b.ones, a.zeros & b.zeros};
   }
   case nir_op_bcsel: {
      struct hk_m5_rt_flag_bits t =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), budget);
      struct hk_m5_rt_flag_bits f =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 2), budget);
      return common_flag_bits(t, f);
   }
   case nir_op_ixor: {
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), budget);
      return (struct hk_m5_rt_flag_bits){
         (a.ones & b.zeros) | (a.zeros & b.ones),
         (a.ones & b.ones) | (a.zeros & b.zeros),
      };
   }
   case nir_op_inot: {
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      return (struct hk_m5_rt_flag_bits){a.zeros, a.ones};
   }
   case nir_op_ishl:
   case nir_op_ushr: {
      nir_scalar shift = nir_scalar_chase_alu_src(flags, 1);
      if (!nir_scalar_is_const(shift))
         return (struct hk_m5_rt_flag_bits){0};
      const unsigned n = nir_scalar_as_uint(shift) & 31;
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      if (nir_scalar_alu_op(flags) == nir_op_ishl)
         return (struct hk_m5_rt_flag_bits){a.ones << n,
                                           (a.zeros << n) | BITFIELD_MASK(n)};
      return (struct hk_m5_rt_flag_bits){a.ones >> n,
                                        (a.zeros >> n) | ~(UINT32_MAX >> n)};
   }
   case nir_op_iadd: {
      /* A sum has no set bit below the lowest bit either addend may set, nor
       * above one past the highest. */
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), budget);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), budget);
      const uint32_t maybe = ~a.zeros | ~b.zeros;
      if (!maybe)
         return (struct hk_m5_rt_flag_bits){0, UINT32_MAX};
      const unsigned top = util_last_bit(maybe);
      const unsigned low = ffs(maybe) - 1;
      const uint32_t zeros = BITFIELD_MASK(low) |
                             (top < 32 ? ~BITFIELD_MASK(top + 1) : 0);
      return (struct hk_m5_rt_flag_bits){0, zeros};
   }
   default:
      return (struct hk_m5_rt_flag_bits){0};
   }
}

struct hk_m5_rt_flag_bits
hk_m5_rt_analyze_flags(nir_scalar flags)
{
   unsigned budget = 64;
   return analyze_flags_rec(flags, &budget);
}

static bool
no_nonopaque_triangles_rec(nir_scalar flags, unsigned *budget)
{
   if (!flags.def || !*budget)
      return false;
   --(*budget);

   const uint32_t elim = SpvRayFlagsOpaqueKHRMask |
                         SpvRayFlagsCullNoOpaqueKHRMask |
                         SpvRayFlagsSkipTrianglesKHRMask;
   unsigned sub_budget = 64;
   struct hk_m5_rt_flag_bits bits = analyze_flags_rec(flags, &sub_budget);
   if ((bits.zeros & SpvRayFlagsNoOpaqueKHRMask) && (bits.ones & elim))
      return true;
   if (!nir_scalar_is_alu(flags))
      return false;

   switch (nir_scalar_alu_op(flags)) {
   case nir_op_bcsel:
      return no_nonopaque_triangles_rec(nir_scalar_chase_alu_src(flags, 1),
                                        budget) &&
             no_nonopaque_triangles_rec(nir_scalar_chase_alu_src(flags, 2),
                                        budget);
   case nir_op_ior: {
      unsigned b0 = 64, b1 = 64;
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), &b0);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), &b1);
      if (!((a.zeros & b.zeros) & SpvRayFlagsNoOpaqueKHRMask))
         return false;
      return no_nonopaque_triangles_rec(nir_scalar_chase_alu_src(flags, 0),
                                        budget) ||
             no_nonopaque_triangles_rec(nir_scalar_chase_alu_src(flags, 1),
                                        budget);
   }
   case nir_op_iand: {
      unsigned b0 = 64, b1 = 64;
      struct hk_m5_rt_flag_bits a =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 0), &b0);
      struct hk_m5_rt_flag_bits b =
         analyze_flags_rec(nir_scalar_chase_alu_src(flags, 1), &b1);
      return ((a.zeros | b.zeros) & SpvRayFlagsNoOpaqueKHRMask) &&
             ((a.ones & b.ones) & elim);
   }
   default:
      return false;
   }
}

bool
hk_m5_rt_no_nonopaque_triangles(nir_scalar flags)
{
   unsigned budget = 32;
   return no_nonopaque_triangles_rec(flags, &budget);
}

nir_def *
hk_m5_rt_trace_ray_query_flags(nir_builder *b, nir_def *flags,
                               bool pipeline_skip_aabbs,
                               bool pipeline_skip_triangles,
                               bool *has_isec, bool *has_ahit,
                               bool promote_opaque,
                               bool *out_drain_only)
{
   struct hk_m5_rt_flag_bits in_bits =
      hk_m5_rt_analyze_flags(nir_get_scalar(flags, 0));

   if (*has_isec && (pipeline_skip_aabbs ||
                     (in_bits.ones & SpvRayFlagsSkipAABBsKHRMask)))
      *has_isec = false;

   if (*has_ahit) {
      const bool no_opaque_clear =
         (in_bits.zeros & SpvRayFlagsNoOpaqueKHRMask) != 0;
      const bool forced_or_culled =
         no_opaque_clear &&
         (in_bits.ones & (SpvRayFlagsOpaqueKHRMask |
                          SpvRayFlagsCullNoOpaqueKHRMask)) != 0;
      const bool all_skipped =
         !*has_isec &&
         (pipeline_skip_triangles ||
          (in_bits.ones & SpvRayFlagsSkipTrianglesKHRMask) != 0);
      if (forced_or_culled || all_skipped)
         *has_ahit = false;
   }

   /* SkipClosestHitShader selects a pipeline stage after traversal; it
    * does not change the native intersection query. */
   nir_def *query_flags =
      nir_iand_imm(b, flags, ~SpvRayFlagsSkipClosestHitShaderKHRMask);
   if (!*has_isec || pipeline_skip_aabbs)
      query_flags = nir_ior_imm(b, query_flags, SpvRayFlagsSkipAABBsKHRMask);
   if (pipeline_skip_triangles)
      query_flags = nir_ior_imm(b, query_flags, SpvRayFlagsSkipTrianglesKHRMask);

   /* When neither intersection nor any-hit shaders can run, every non-opaque
    * triangle candidate would be unconditionally confirmed. Unless the ray
    * culls by opacity (CullOpaque/CullNoOpaque), promote it to OpaqueKHR
    * (clearing NoOpaqueKHR) so hardware commits triangles directly without
    * suspending on non-opaque leaves. */
   if (!*has_isec && !*has_ahit && promote_opaque) {
      const uint32_t opacity_cull_mask =
         SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask;
      struct hk_m5_rt_flag_bits qf_bits =
         hk_m5_rt_analyze_flags(nir_get_scalar(query_flags, 0));
      if ((qf_bits.zeros & opacity_cull_mask) == opacity_cull_mask) {
         query_flags = nir_ior_imm(
            b, nir_iand_imm(b, query_flags, ~SpvRayFlagsNoOpaqueKHRMask),
            SpvRayFlagsOpaqueKHRMask);
      } else if (!(qf_bits.ones & opacity_cull_mask)) {
         nir_def *no_opacity_cull =
            nir_ieq_imm(b, nir_iand_imm(b, query_flags, opacity_cull_mask), 0);
         nir_def *promoted = nir_ior_imm(
            b, nir_iand_imm(b, query_flags, ~SpvRayFlagsNoOpaqueKHRMask),
            SpvRayFlagsOpaqueKHRMask);
         query_flags = nir_bcsel(b, no_opacity_cull, promoted, query_flags);
      }
   }

   if (out_drain_only) {
      *out_drain_only =
         !*has_isec && !*has_ahit &&
         hk_m5_rt_no_nonopaque_triangles(nir_get_scalar(query_flags, 0));
   }
   return query_flags;
}

static nir_def *
flag_test_known(nir_builder *b, nir_def *flags,
                const struct hk_m5_rt_flag_bits *known, uint32_t mask)
{
   if (known) {
      if (known->ones & mask)
         return nir_imm_true(b);
      mask &= ~known->zeros;
      if (!mask)
         return nir_imm_false(b);
   }
   return nir_test_mask(b, flags, mask);
}

nir_def *
hk_m5_rt_admit_tmax(nir_builder *b, nir_def *tmax)
{
   /* Unsigned view: positive zero and positive subnormals are below FLT_MIN
    * (0x00800000); negatives and -0 have bit 31 set, so they are above it. */
   nir_def *small = nir_ult_imm(b, tmax, 0x00800000);
   return nir_bcsel(b, small, nir_imm_float(b, FLT_MIN), tmax);
}

/* The major axis of the direction and the pre-shifted shear-axis bits
 * ((kx << KX_SHIFT) | (ky << KY_SHIFT)) for the control word, swapped when
 * the major component is negative (watertight test). */
static void
shear_axes(nir_builder *b, nir_def *direction, nir_def **xy_bits, nir_def **kz)
{
   nir_def *ax = nir_fabs(b, nir_channel(b, direction, 0));
   nir_def *ay = nir_fabs(b, nir_channel(b, direction, 1));
   nir_def *az = nir_fabs(b, nir_channel(b, direction, 2));
   nir_def *z_major = nir_iand(b, nir_fge(b, az, ax), nir_fge(b, az, ay));
   nir_def *y_major = nir_fge(b, ay, ax);
   *kz = nir_bcsel(b, z_major, nir_imm_int(b, 2),
                   nir_bcsel(b, y_major, nir_imm_int(b, 1), nir_imm_int(b, 0)));
   if (!xy_bits)
      return;
   nir_def *dkz = nir_bcsel(b, z_major, nir_channel(b, direction, 2),
                            nir_bcsel(b, y_major, nir_channel(b, direction, 1),
                                      nir_channel(b, direction, 0)));
   nir_def *negative = nir_flt_imm(b, dkz, 0.0);
   const uint32_t pos_z = (0u << HK_M5_RT_CTRL_KX_SHIFT) | (1u << HK_M5_RT_CTRL_KY_SHIFT);
   const uint32_t pos_y = (2u << HK_M5_RT_CTRL_KX_SHIFT) | (0u << HK_M5_RT_CTRL_KY_SHIFT);
   const uint32_t pos_x = (1u << HK_M5_RT_CTRL_KX_SHIFT) | (2u << HK_M5_RT_CTRL_KY_SHIFT);
   const uint32_t neg_z = (1u << HK_M5_RT_CTRL_KX_SHIFT) | (0u << HK_M5_RT_CTRL_KY_SHIFT);
   const uint32_t neg_y = (0u << HK_M5_RT_CTRL_KX_SHIFT) | (2u << HK_M5_RT_CTRL_KY_SHIFT);
   const uint32_t neg_x = (2u << HK_M5_RT_CTRL_KX_SHIFT) | (1u << HK_M5_RT_CTRL_KY_SHIFT);
   nir_def *pos_xy = nir_bcsel(b, z_major, nir_imm_int(b, pos_z),
                               nir_bcsel(b, y_major, nir_imm_int(b, pos_y),
                                         nir_imm_int(b, pos_x)));
   nir_def *neg_xy = nir_bcsel(b, z_major, nir_imm_int(b, neg_z),
                               nir_bcsel(b, y_major, nir_imm_int(b, neg_y),
                                         nir_imm_int(b, neg_x)));
   *xy_bits = nir_bcsel(b, negative, neg_xy, pos_xy);
}

static nir_def *
m5_rt_control_with_axes(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                        nir_def *xy_bits,
                        const struct hk_m5_rt_flag_bits *known,
                        bool force_callback, bool enable_first_hit)
{
   /* Hardware facing cull: 1 = back, 2 = front. Leave 0 if neither or both are
    * set so Stage-B handles any dual-cull edge case. */
   nir_def *cull_back =
      flag_test_known(b, flags, known, SpvRayFlagsCullBackFacingTrianglesKHRMask);
   nir_def *cull_front =
      flag_test_known(b, flags, known, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
   nir_def *cull = nir_bcsel(
      b, nir_iand(b, cull_back, nir_inot(b, cull_front)),
      nir_imm_int(b, 1u << HK_M5_RT_CTRL_CULL_SHIFT),
      nir_bcsel(b, nir_iand(b, cull_front, nir_inot(b, cull_back)),
                nir_imm_int(b, 2u << HK_M5_RT_CTRL_CULL_SHIFT),
                nir_imm_int(b, 0)));

   nir_def *w;
   if (force_callback) {
      w = nir_ior_imm(b, cull, HK_M5_RT_CTRL_FORCE_CALLBACK |
                               HK_M5_RT_CTRL_COMMIT_OPAQUE);
   } else {
      nir_def *no_opaque =
         flag_test_known(b, flags, known, SpvRayFlagsNoOpaqueKHRMask);
      nir_def *cull_opaque =
         flag_test_known(b, flags, known, SpvRayFlagsCullOpaqueKHRMask);
      nir_def *skip_tri =
         flag_test_known(b, flags, known, SpvRayFlagsSkipTrianglesKHRMask);
      nir_def *need_callback =
         nir_ior(b, nir_ior(b, no_opaque, cull_opaque), skip_tri);
      nir_def *force_opaque =
         flag_test_known(b, flags, known, SpvRayFlagsOpaqueKHRMask);

      /* When the ray allows hardware opaque commits, force opaque sets
       * bits 1:0 = 1 and leaves bit 14 clear; otherwise per-geometry opacity
       * sets bit 14 and leaves bits 1:0 = 0. When FORCE_CALLBACK is active
       * (NoOpaque, CullOpaque, or SkipTriangles), bit 14 MUST stay clear so
       * hardware never bypasses Stage-B on FORCE_OPAQUE instances. */
      nir_def *hw_opacity = nir_bcsel(b, force_opaque,
                                      nir_imm_int(b, HK_M5_RT_CTRL_FORCE_OPAQUE),
                                      nir_imm_int(b, HK_M5_RT_CTRL_GEOMETRY_OPAQUE));
      nir_def *opacity = nir_bcsel(b, need_callback,
                                   nir_imm_int(b, HK_M5_RT_CTRL_FORCE_CALLBACK),
                                   hw_opacity);
      w = nir_ior(b, opacity, cull);
      w = nir_ior_imm(b, w, HK_M5_RT_CTRL_COMMIT_OPAQUE);

      /* Hardware FIRST_HIT (bit 11) terminates on the first hardware-committed
       * opaque triangle hit while continuing past Stage-B non-opaque callbacks.
       * Enable it for TerminateOnFirstHit whenever FORCE_CALLBACK is not set. */
      if (enable_first_hit) {
         nir_def *term_first =
            flag_test_known(b, flags, known, SpvRayFlagsTerminateOnFirstHitKHRMask);
         nir_def *hw_first = nir_iand(b, term_first, nir_inot(b, need_callback));
         w = nir_bcsel(b, hw_first, nir_ior_imm(b, w, HK_M5_RT_CTRL_FIRST_HIT), w);
      }
   }
   w = nir_ior(b, w, xy_bits);
   w = nir_ior(b, w, nir_ishl_imm(b, nir_iand_imm(b, cull_mask, 0xff),
                                  HK_M5_RT_CTRL_MASK_SHIFT));
   return w;
}

nir_def *
hk_m5_rt_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                 nir_def *direction, const struct hk_m5_rt_flag_bits *known)
{
   nir_def *kz = NULL;
   return hk_m5_rt_control_with_kz(b, flags, cull_mask, direction, known,
                                   false, true, &kz);
}

nir_def *
hk_m5_rt_callback_control(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                          nir_def *direction)
{
   nir_def *kz = NULL;
   return hk_m5_rt_control_with_kz(b, flags, cull_mask, direction, NULL,
                                   true, false, &kz);
}

nir_def *
hk_m5_rt_encode_bound(nir_builder *b, nir_def *bound)
{
   /* Round the float's bits 17..30 up; a bound past the field saturates. */
   nir_def *bits = nir_iand_imm(b, bound, 0x7fffffff);
   nir_def *field = nir_ushr_imm(b, nir_iadd_imm(b, bits, 0x1ffff), 17);
   return nir_umin(b, field, nir_imm_int(b, 0x3fff));
}

nir_def *
hk_m5_rt_setup_with_kz(nir_builder *b, const struct hk_m5_rt_ray *ray, nir_def *kz)
{
   static_assert(HK_M5_RT_SETUP_BOUND_SHIFT == 18u, "bound field shift");
   nir_def *lo = nir_fabs(b, nir_fsub(b, ray->root_min, ray->origin));
   nir_def *hi = nir_fabs(b, nir_fsub(b, ray->root_max, ray->origin));
   nir_def *d = nir_fmax(b, lo, hi);
   d = nir_fmax(b, nir_channel(b, d, 0),
                nir_fmax(b, nir_channel(b, d, 1), nir_channel(b, d, 2)));
   /* An empty structure's NaN bounds give no distance. Use nir_fisnan()
    * (nir_fp_preserve_nan) so nir_opt_algebraic does not fold the check away. */
   d = nir_bcsel(b, nir_fisnan(b, d), nir_imm_float(b, 0.0), d);
   /* d is nonnegative and non-NaN, so bound = d * 2^-20 lies in [0, 0x7f800000]
    * (sign bit clear). Adding one ulp (+1) then rounding up bits 17..30
    * (+0x1ffff, >> 17, << 18) never saturates 14 bits (max 0x3fc1 <= 0x3fff)
    * and folds to ((bound + 0x20000) << 1) & 0xfffc0000. */
   nir_def *bound = nir_fmul_imm(b, d, HK_M5_RT_BOUND_SCALE);
   nir_def *bound_shifted =
      nir_iand_imm(b, nir_ishl_imm(b, nir_iadd_imm(b, bound, 0x20000u), 1),
                   0xfffc0000u);

   return nir_ior(b, nir_ishl_imm(b, kz, HK_M5_RT_SETUP_KZ_SHIFT), bound_shifted);
}

nir_def *
hk_m5_rt_setup(nir_builder *b, const struct hk_m5_rt_ray *ray)
{
   nir_def *kz;
   shear_axes(b, ray->direction, NULL, &kz);
   return hk_m5_rt_setup_with_kz(b, ray, kz);
}

nir_def *
hk_m5_rt_control_with_kz(nir_builder *b, nir_def *flags, nir_def *cull_mask,
                         nir_def *direction,
                         const struct hk_m5_rt_flag_bits *known,
                         bool force_callback, bool enable_first_hit,
                         nir_def **out_kz)
{
   nir_def *xy_bits, *kz;
   shear_axes(b, direction, &xy_bits, &kz);
   *out_kz = kz;
   return m5_rt_control_with_axes(b, flags, cull_mask, xy_bits, known,
                                  force_callback, enable_first_hit);
}

void
hk_m5_rt_control_and_setup(nir_builder *b, const struct hk_m5_rt_ray *ray,
                           const struct hk_m5_rt_flag_bits *known,
                           bool force_callback, bool enable_first_hit,
                           nir_def **out_control, nir_def **out_setup)
{
   nir_def *kz = NULL;
   *out_control = hk_m5_rt_control_with_kz(b, ray->flags, ray->cull_mask,
                                           ray->direction, known,
                                           force_callback, enable_first_hit,
                                           &kz);
   *out_setup = hk_m5_rt_setup_with_kz(b, ray, kz);
}
