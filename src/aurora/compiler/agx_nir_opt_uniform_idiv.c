/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"

/*
 * Lower 16- and 32-bit integer division and modulo with a divergent dividend
 * and a non-constant preamble-movable uniform divisor d through an exact
 * reciprocal computed in @preamble:
 *
 * - General 32-bit udiv/umod: M = floor(2^32 / d) (M = UINT32_MAX for d == 1).
 *   Because 2^32 / d - 1 < M <= 2^32 / d, umul_high(n, M) is the quotient or
 *   one below it for every n, needing one correction step in the main shader.
 * - Bounded 32-bit (max_n <= UINT16_MAX for any 32-bit d, or
 *   max_n * max_d <= UINT32_MAX) and all 16-bit divisions:
 *   M_ceil = ceil(2^32 / d) for d >= 2. When n <= 65535 and d >= 2, either
 *   d <= 65535 (so n * (d - 1) <= 65535 * 65534 < 2^32) or d >= 65536 (so
 *   M_ceil <= 65536 and n * M_ceil <= 65535 * 65536 < 2^32, giving 0). When
 *   max_n * max_d <= UINT32_MAX, n * (d - 1) < 2^32 directly. In all cases,
 *   umul_high(n, M_ceil) equals floor(n / d) with ZERO correction step (one
 *   umul_high for udiv when d >= 2, or umul_high + uniform-cond bcsel when d
 *   may be 1; plus one imsub for umod).
 * - Signed: the same on |n| and |d|, then nir_lower_idiv's sign fixups.
 *
 * Division by zero is undefined in GLSL/SPIR-V; nothing hangs or faults.
 */

/* floor(2^32 / d_safe) for d_safe >= 2:
 *
 *  1. q0 from a float reciprocal scaled by 2^32 - 2^14, so it stays below
 *     2^32 / d even with the reciprocal 16 ULP high: 1 <= q0 and
 *     q0 * d <= 2^32, so the exact error e = 2^32 - q0 * d is -(q0 * d) in
 *     32-bit arithmetic. The hardware reciprocal is within 2.5 ULP, so the
 *     correctly rounded one is not needed.
 *  2. One integer Newton-Raphson step, q1 = q0 + umul_high(q0, e), leaves q1
 *     at M or M - 1.
 *  3. One exact step up when the remainder 2^32 - q1 * d is still >= d.
 *
 * Checked exhaustively on the CPU, mirroring these operations in float32 with
 * round-to-nearest and truncating conversions: every d in [1, 2^32) with the
 * reciprocal off by up to 16 ULP either way, 1.4e11 cases, all exact, with
 * the invariants above holding throughout.
 */
static nir_def *
uniform_floor_recip_ge2(nir_builder *b, nir_def *d_safe)
{
   nir_def *q0 = nir_f2u32(
      b, nir_fmul_imm(b, nir_frcp(b, nir_u2f32(b, d_safe)), 4294950912.0));
   q0 = nir_umax(b, q0, nir_imm_int(b, 1));

   nir_def *q1 =
      nir_iadd(b, q0, nir_umul_high(b, q0, nir_ineg(b, nir_imul(b, q0, d_safe))));
   nir_def *rem = nir_ineg(b, nir_imul(b, q1, d_safe));
   return nir_bcsel(b, nir_uge(b, rem, d_safe), nir_iadd_imm(b, q1, 1), q1);
}

static nir_def *
uniform_reciprocal(nir_builder *b, nir_def *d)
{
   nir_def *d_safe = nir_umax(b, d, nir_imm_int(b, 2));
   nir_def *q2 = uniform_floor_recip_ge2(b, d_safe);
   return nir_bcsel(b, nir_ieq_imm(b, d, 1), nir_imm_int(b, UINT32_MAX), q2);
}

/* ceil(2^32 / d_safe) for d_safe >= 2: equals floor(2^32 / d_safe) iff d_safe
 * divides 2^32 (i.e. 2^32 - q2 * d_safe == 0 mod 2^32), else q2 + 1. */
static nir_def *
uniform_ceil_recip_ge2(nir_builder *b, nir_def *d)
{
   nir_def *d_safe = nir_umax(b, d, nir_imm_int(b, 2));
   nir_def *q2 = uniform_floor_recip_ge2(b, d_safe);
   nir_def *rem2 = nir_ineg(b, nir_imul(b, q2, d_safe));
   return nir_bcsel(b, nir_ieq_imm(b, rem2, 0), q2, nir_iadd_imm(b, q2, 1));
}

static bool
scalar_proven_ge2(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) >= 2;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_umax) {
      return scalar_proven_ge2(nir_scalar_chase_alu_src(s, 0)) ||
             scalar_proven_ge2(nir_scalar_chase_alu_src(s, 1));
   }
   return false;
}

/* Exact zero-correction udiv/umod when n * d <= UINT32_MAX (e.g. all 16-bit
 * inputs and bounded 32-bit inputs). */
static nir_def *
udivmod_bounded(nir_builder *b, nir_def *n, nir_def *d, bool modulo,
                bool d_ge2)
{
   nir_def *q_raw = nir_umul_high(b, n, uniform_ceil_recip_ge2(b, d));
   nir_def *q = d_ge2 ? q_raw : nir_bcsel(b, nir_ieq_imm(b, d, 1), n, q_raw);
   return modulo ? nir_isub(b, n, nir_imul(b, q, d)) : q;
}

/* n / d or n % d from the quotient estimate umul_high(n, M), which is exact or
 * one low. */
static nir_def *
udivmod(nir_builder *b, nir_def *n, nir_def *d, bool modulo)
{
   nir_def *q = nir_umul_high(b, n, uniform_reciprocal(b, d));
   nir_def *r = nir_isub(b, n, nir_imul(b, q, d));
   nir_def *ge = nir_uge(b, r, d);
   return modulo ? nir_bcsel(b, ge, nir_isub(b, r, d), r)
                 : nir_bcsel(b, ge, nir_iadd_imm(b, q, 1), q);
}

static nir_def *
lower_divmod_scalar(nir_builder *b, nir_op op, nir_def *n, nir_def *d,
                    bool bounded_exact, bool d_ge2)
{
   if (op == nir_op_udiv || op == nir_op_umod) {
      const bool modulo = (op == nir_op_umod);
      return bounded_exact ? udivmod_bounded(b, n, d, modulo, d_ge2)
                           : udivmod(b, n, d, modulo);
   }

   /* Signed, as nir_lower_idiv: divide magnitudes, then fix the signs. */
   nir_def *n_neg = nir_ilt_imm(b, n, 0);
   nir_def *abs_n = nir_iabs(b, n);
   nir_def *abs_d = nir_iabs(b, d);
   nir_def *res = bounded_exact
                     ? udivmod_bounded(b, abs_n, abs_d, op != nir_op_idiv, false)
                     : udivmod(b, abs_n, abs_d, op != nir_op_idiv);

   switch (op) {
   case nir_op_idiv:
      return nir_bcsel(b, nir_ine(b, n_neg, nir_ilt_imm(b, d, 0)),
                       nir_ineg(b, res), res);
   case nir_op_irem:
      return nir_bcsel(b, n_neg, nir_ineg(b, res), res);
   case nir_op_imod: {
      nir_def *r = nir_bcsel(b, n_neg, nir_ineg(b, res), res);
      nir_def *need_adj = nir_iand(b, nir_ine_imm(b, r, 0),
                                   nir_ilt_imm(b, nir_ixor(b, r, d), 0));
      return nir_bcsel(b, need_adj, nir_iadd(b, r, d), r);
   }
   default:
      UNREACHABLE("unexpected op");
   }
}

/* Check whether a def can be hoisted into @preamble by nir_opt_preamble.
 * Only constant/ALU chains rooted in genuinely preamble-movable uniform loads
 * (push constants, UBOs, constant globals, CAN_REORDER readonly SSBO/global
 * loads, uniforms, num_workgroups, image/buffer sizes) qualify. Subgroup-
 * uniform values that cannot hoist to @preamble (e.g. load_workgroup_id,
 * writable SSBOs, shared loads, subgroup ops, loop phis) return false so we
 * never leave the reciprocal calculation in the main shader body. Checking
 * movability directly also avoids calling nir_divergence_analysis before
 * backend/poly intrinsics are lowered. */
static bool
is_preamble_movable(nir_def *def, struct hash_table *cache, unsigned depth)
{
   struct hash_entry *he = _mesa_hash_table_search(cache, def);
   if (he)
      return (uintptr_t)he->data != 0;

   if (depth == 0)
      return false;

   /* Break cycles conservatively before recursing. */
   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)0);

   bool ok = false;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      ok = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!is_preamble_movable(alu->src[i].src.ssa, cache, depth - 1)) {
            ok = false;
            break;
         }
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      bool check_srcs = false;
      switch (intr->intrinsic) {
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
      case nir_intrinsic_load_constant:
      case nir_intrinsic_load_kernel_input:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_work_dim:
      case nir_intrinsic_load_ray_launch_size:
      case nir_intrinsic_load_base_instance:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_first_vertex:
      case nir_intrinsic_load_draw_id:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_load_ssbo_address:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_bindless_image_size:
      case nir_intrinsic_image_levels:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_bindless_image_levels:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_bindless_image_samples:
         check_srcs = true;
         break;
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_agx:
         check_srcs = (nir_intrinsic_access(intr) & ACCESS_CAN_REORDER) != 0;
         break;
      default:
         break;
      }

      if (check_srcs) {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         ok = true;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!is_preamble_movable(intr->src[i].ssa, cache, depth - 1)) {
               ok = false;
               break;
            }
         }
      }
      break;
   }
   default:
      ok = false;
      break;
   }

   _mesa_hash_table_insert(cache, def, (void *)(uintptr_t)(ok ? 1 : 0));
   return ok;
}

struct uniform_idiv_ctx {
   struct hash_table *movable_cache;
   struct hash_table *range_ht;
};

/* Only optimize non-preamble-movable dividend / non-constant preamble-movable
 * divisor. Constant divisors are handled by nir_opt_idiv_const, and
 * preamble-movable/preamble-movable divisions hoist directly to @preamble. */
static bool
uniform_idiv_applies(nir_alu_instr *alu, struct hash_table *cache)
{
   return !nir_src_is_const(alu->src[1].src) &&
          is_preamble_movable(alu->src[1].src.ssa, cache, 32) &&
          !is_preamble_movable(alu->src[0].src.ssa, cache, 32);
}

static bool
lower_uniform_idiv_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct uniform_idiv_ctx *ctx = data;

   const unsigned bit_size = alu->def.bit_size;
   if ((bit_size != 16 && bit_size != 32) || alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_udiv:
   case nir_op_umod:
   case nir_op_idiv:
   case nir_op_irem:
   case nir_op_imod:
      break;
   default:
      return false;
   }

   if (nir_src_is_const(alu->src[1].src))
      return false;

   if (!ctx->movable_cache)
      ctx->movable_cache = _mesa_pointer_hash_table_create(NULL);
   if (!uniform_idiv_applies(alu, ctx->movable_cache))
      return false;

   const bool is_unsigned = (alu->op == nir_op_udiv || alu->op == nir_op_umod);
   bool bounded_exact = false;
   bool d_ge2 = false;

   if (bit_size == 16) {
      /* 65535 * 65535 < 2^32 (unsigned) and 32768 * 32768 < 2^32 (signed). */
      bounded_exact = true;
      if (is_unsigned) {
         d_ge2 = scalar_proven_ge2(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      }
   } else if (is_unsigned) {
      if (!ctx->range_ht)
         ctx->range_ht = _mesa_pointer_hash_table_create(NULL);
      nir_scalar sn =
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar sd =
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      uint64_t max_n = nir_unsigned_upper_bound(b->shader, ctx->range_ht, sn);
      uint64_t max_d = nir_unsigned_upper_bound(b->shader, ctx->range_ht, sd);
      if (max_n <= UINT16_MAX ||
          (max_n <= UINT32_MAX && max_d <= UINT32_MAX &&
           max_n * max_d <= UINT32_MAX)) {
         bounded_exact = true;
         d_ge2 = scalar_proven_ge2(sd);
      }
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *n = nir_mov_alu(b, alu->src[0], 1);
   nir_def *d = nir_mov_alu(b, alu->src[1], 1);
   if (bit_size == 16) {
      n = is_unsigned ? nir_u2u32(b, n) : nir_i2i32(b, n);
      d = is_unsigned ? nir_u2u32(b, d) : nir_i2i32(b, d);
   }

   nir_def *out =
      lower_divmod_scalar(b, alu->op, n, d, bounded_exact, d_ge2);
   if (bit_size == 16)
      out = is_unsigned ? nir_u2u16(b, out) : nir_i2i16(b, out);

   nir_def_replace(&alu->def, out);
   return true;
}

bool
agx_nir_opt_uniform_idiv(nir_shader *shader)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      struct uniform_idiv_ctx ctx = {0};
      nir_builder b = nir_builder_create(impl);
      bool progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            progress |=
               lower_uniform_idiv_instr(&b, nir_instr_as_alu(instr), &ctx);
         }
      }

      if (ctx.movable_cache)
         _mesa_hash_table_destroy(ctx.movable_cache, NULL);
      if (ctx.range_ht)
         _mesa_hash_table_destroy(ctx.range_ht, NULL);

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}
