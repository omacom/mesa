/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_lower_softfloat64.h"
#include "hk_device.h"
#include "hk_physical_device.h"

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/macros.h"

#include "float64_spv.h"

static bool
is_fp64_alu_op(const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (alu->def.bit_size == 64 &&
       nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      return true;

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (nir_src_bit_size(alu->src[i].src) == 64 &&
          nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
         return true;
   }

   return false;
}

static bool
is_fp64_subgroup_op(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return intr->src[0].ssa->bit_size == 64;
   case nir_intrinsic_subgroup_partition_nv:
      return intr->src[0].ssa->bit_size == 64 &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float;
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_partitioned_reduce_nv:
   case nir_intrinsic_partitioned_inclusive_scan_nv:
   case nir_intrinsic_partitioned_exclusive_scan_nv: {
      if (intr->def.bit_size != 64)
         return false;
      nir_op red_op = nir_intrinsic_reduction_op(intr);
      return nir_alu_type_get_base_type(nir_op_infos[red_op].output_type) ==
             nir_type_float;
   }
   default:
      return false;
   }
}

static bool
is_fp64_subgroup_pre_lower_op(const nir_intrinsic_instr *intr,
                              UNUSED const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_feq:
      return intr->src[0].ssa->bit_size == 64;
   case nir_intrinsic_subgroup_partition_nv:
      return intr->src[0].ssa->bit_size == 64 &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float;
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_partitioned_reduce_nv:
   case nir_intrinsic_partitioned_inclusive_scan_nv:
   case nir_intrinsic_partitioned_exclusive_scan_nv:
      return intr->def.num_components > 1 && is_fp64_subgroup_op(intr, NULL);
   default:
      return false;
   }
}

bool
hk_nir_instr_uses_float64(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu)
      return is_fp64_alu_op(nir_instr_as_alu(instr));
   if (instr->type == nir_instr_type_intrinsic)
      return is_fp64_subgroup_op(nir_instr_as_intrinsic(instr), NULL);
   return false;
}

bool
hk_nir_uses_float64(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (hk_nir_instr_uses_float64(instr))
               return true;
         }
      }
   }

   return false;
}

/* Exact IEEE-754 binary64 -> binary16 conversion with single rounding
 * (round-to-nearest-even or round-toward-zero), avoiding the double rounding
 * that a two-step f64 -> f32 -> f16 conversion would introduce. */
static nir_def *
lower_f64_to_f16(nir_builder *b, nir_def *src, bool rtz)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, src);

   nir_def *sign16 = nir_iand_imm(b, nir_ushr_imm(b, hi, 16), 0x8000u);
   nir_def *exp64 = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ffu);
   nir_def *frac_hi = nir_iand_imm(b, hi, 0x000fffffu);
   nir_def *frac_nz = nir_ine_imm(b, nir_ior(b, frac_hi, lo), 0);

   /* NaN / Inf (exp64 == 0x7ff). */
   nir_def *nan_bits =
      nir_ior(b, nir_ior_imm(b, sign16, 0x7e00u), nir_ushr_imm(b, frac_hi, 10));
   nir_def *inf_bits = nir_ior_imm(b, sign16, 0x7c00u);
   nir_def *nan_or_inf = nir_bcsel(b, frac_nz, nan_bits, inf_bits);

   /* Overflow (exp64 >= 1039, i.e. biased fp16 exponent >= 31). */
   nir_def *ovf_bits =
      nir_ior_imm(b, sign16, rtz ? 0x7bffu : 0x7c00u);

   /* Normal fp16 (1009 <= exp64 <= 1038). */
   nir_def *e16 = nir_iadd_imm(b, exp64, -1008);
   nir_def *norm_m10 = nir_ushr_imm(b, frac_hi, 10);
   nir_def *norm_base = nir_iadd(b, nir_ishl_imm(b, e16, 10), norm_m10);
   nir_def *norm_val;
   if (rtz) {
      norm_val = nir_ior(b, sign16, norm_base);
   } else {
      nir_def *round_bit = nir_iand_imm(b, nir_ushr_imm(b, frac_hi, 9), 1u);
      nir_def *sticky =
         nir_b2i32(b, nir_ine_imm(b, nir_ior(b, nir_iand_imm(b, frac_hi, 0x1ffu), lo), 0));
      nir_def *inc = nir_iand(b, round_bit, nir_ior(b, sticky, nir_iand_imm(b, norm_m10, 1u)));
      norm_val = nir_ior(b, sign16, nir_iadd(b, norm_base, inc));
   }

   /* Subnormal fp16 (998 <= exp64 <= 1008): shift s = 1009 - exp64 in [1..11].
    * Clamp s to [1..11] so shifts are always well-defined even on other lanes. */
   nir_def *s_raw = nir_isub(b, nir_imm_int(b, 1009), exp64);
   nir_def *s = nir_umin(b, nir_umax(b, s_raw, nir_imm_int(b, 1)),
                         nir_imm_int(b, 11));
   nir_def *sig = nir_ior_imm(b, frac_hi, 0x00100000u);
   nir_def *sh_m10 = nir_iadd_imm(b, s, 10); /* [11..21] */
   nir_def *sub_m10 = nir_ushr(b, sig, sh_m10);
   nir_def *sub_val;
   if (rtz) {
      sub_val = nir_ior(b, sign16, sub_m10);
   } else {
      nir_def *sh_rnd = nir_iadd_imm(b, s, 9); /* [10..20] */
      nir_def *round_bit = nir_iand_imm(b, nir_ushr(b, sig, sh_rnd), 1u);
      nir_def *rem_mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), sh_rnd), -1);
      nir_def *sticky =
         nir_b2i32(b, nir_ine_imm(b, nir_ior(b, nir_iand(b, sig, rem_mask), lo), 0));
      nir_def *inc = nir_iand(b, round_bit, nir_ior(b, sticky, nir_iand_imm(b, sub_m10, 1u)));
      sub_val = nir_ior(b, sign16, nir_iadd(b, sub_m10, inc));
   }

   /* Underflow (exp64 < 998): strictly below 2^-25, rounds to signed zero. */
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, exp64, 998), sign16, sub_val);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1009), norm_val, res);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1039), ovf_bits, res);
   res = nir_bcsel(b, nir_ieq_imm(b, exp64, 0x7ffu), nan_or_inf, res);
   return nir_u2u16(b, res);
}

/* Exact IEEE-754 binary64 -> binary32 conversion with round-toward-zero
 * (used when the shader requests RoundingModeRTZ on 32-bit floats, since
 * float64.glsl's __fp64_to_fp32 always rounds to nearest-even). */
static nir_def *
lower_f64_to_f32_rtz(nir_builder *b, nir_def *src, bool ftz)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, src);

   nir_def *sign32 = nir_iand_imm(b, hi, 0x80000000u);
   nir_def *exp64 = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ffu);
   nir_def *frac_hi = nir_iand_imm(b, hi, 0x000fffffu);
   nir_def *frac_nz = nir_ine_imm(b, nir_ior(b, frac_hi, lo), 0);
   nir_def *mant23 =
      nir_ior(b, nir_ishl_imm(b, frac_hi, 3), nir_ushr_imm(b, lo, 29));

   /* NaN / Inf (exp64 == 0x7ff). */
   nir_def *nan_bits = nir_ior(b, nir_ior_imm(b, sign32, 0x7fc00000u), mant23);
   nir_def *inf_bits = nir_ior_imm(b, sign32, 0x7f800000u);
   nir_def *nan_or_inf = nir_bcsel(b, frac_nz, nan_bits, inf_bits);

   /* Overflow (exp64 >= 1151, i.e. |x| >= 2^128): RTZ clamps to max finite. */
   nir_def *ovf_bits = nir_ior_imm(b, sign32, 0x7f7fffffu);

   /* Normal fp32 (897 <= exp64 <= 1150). */
   nir_def *e32 = nir_iadd_imm(b, exp64, -896);
   nir_def *norm_val =
      nir_ior(b, sign32, nir_ior(b, nir_ishl_imm(b, e32, 23), mant23));

   /* Subnormal fp32 (874 <= exp64 <= 896): shift s = 897 - exp64 in [1..23]. */
   nir_def *sub_val;
   if (ftz) {
      sub_val = sign32;
   } else {
      nir_def *s_raw = nir_isub(b, nir_imm_int(b, 897), exp64);
      nir_def *s = nir_umin(b, nir_umax(b, s_raw, nir_imm_int(b, 1)),
                            nir_imm_int(b, 23));
      nir_def *sig24 = nir_ior_imm(b, mant23, 0x00800000u);
      sub_val = nir_ior(b, sign32, nir_ushr(b, sig24, s));
   }

   /* Underflow (exp64 < 874): strictly below 2^-149, truncates to +-0.0. */
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, exp64, 874), sign32, sub_val);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 897), norm_val, res);
   res = nir_bcsel(b, nir_uge_imm(b, exp64, 1151), ovf_bits, res);
   res = nir_bcsel(b, nir_ieq_imm(b, exp64, 0x7ffu), nan_or_inf, res);
   return res;
}

static bool
lower_fp64_extra_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *rep = NULL;

   switch (alu->op) {
   case nir_op_f2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 16)
         rep = nir_f2f64(b, nir_f2f32(b, src));
      break;
   }
   case nir_op_f2f32: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size != 64)
         return false;
      if (nir_is_rounding_mode_rtz(
             b->shader->info.float_controls_execution_mode, 32)) {
         bool ftz = nir_is_denorm_flush_to_zero(
            b->shader->info.float_controls_execution_mode, 32);
         rep = lower_f64_to_f32_rtz(b, src, ftz);
      }
      break;
   }
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size != 64)
         return false;
      bool rtz = alu->op == nir_op_f2f16_rtz ||
                 (alu->op == nir_op_f2f16 &&
                  nir_is_rounding_mode_rtz(
                     b->shader->info.float_controls_execution_mode, 16));
      rep = lower_f64_to_f16(b, src, rtz);
      break;
   }
   case nir_op_i2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size < 32)
         rep = nir_i2f64(b, nir_i2i32(b, src));
      break;
   }
   case nir_op_u2f64: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size < 32)
         rep = nir_u2f64(b, nir_u2u32(b, src));
      break;
   }
   case nir_op_f2i8:
   case nir_op_f2i16: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 64)
         rep = nir_i2iN(b, nir_f2i32(b, src), alu->def.bit_size);
      break;
   }
   case nir_op_f2u8:
   case nir_op_f2u16: {
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      if (src->bit_size == 64)
         rep = nir_u2uN(b, nir_f2u32(b, src), alu->def.bit_size);
      break;
   }
   case nir_op_ffma:
   case nir_op_ffma_weak: {
      if (alu->def.bit_size == 64) {
         rep = nir_fmad(b, nir_ssa_for_alu_src(b, alu, 0),
                        nir_ssa_for_alu_src(b, alu, 1),
                        nir_ssa_for_alu_src(b, alu, 2));
      }
      break;
   }
   default:
      return false;
   }

   if (!rep)
      return false;

   nir_def_replace(&alu->def, rep);
   return true;
}

nir_shader *
hk_create_softfloat64_shader(void)
{
   const struct spirv_to_nir_options spirv_options = {
      .create_library = true,
   };

   nir_shader *nir = spirv_to_nir(float64_spv_source,
                                  ARRAY_SIZE(float64_spv_source), NULL,
                                  MESA_SHADER_COMPUTE, "main", &spirv_options,
                                  &agx_nir_options);
   if (!nir)
      return NULL;

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);

   nir_lower_constant_to_temp(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, (nir_variable_mode)~0);
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   const nir_opt_peephole_select_options peephole_select_options = {
      .limit = 16,
      .indirect_load_ok = false,
      .expensive_alu_ok = true,
   };

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &peephole_select_options);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_gcm, true);
   NIR_PASS(_, nir, nir_opt_dce);

   return nir;
}

/* Lower scalar 64-bit float subgroup reduce/scan intrinsics using a compact
 * log2(cluster_size)-iteration loop rather than nir_lower_subgroups()'s
 * unrolled full+partial dual expansion (which would emit up to 10 inlined
 * copies of each software FP64 helper per subgroup op). */
static bool
lower_fp64_subgroup_reduce_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                 UNUSED void *data)
{
   bool partitioned = false;
   nir_intrinsic_op base_op = intr->intrinsic;

   switch (intr->intrinsic) {
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      break;
   case nir_intrinsic_partitioned_reduce_nv:
      partitioned = true;
      base_op = nir_intrinsic_reduce;
      break;
   case nir_intrinsic_partitioned_inclusive_scan_nv:
      partitioned = true;
      base_op = nir_intrinsic_inclusive_scan;
      break;
   case nir_intrinsic_partitioned_exclusive_scan_nv:
      partitioned = true;
      base_op = nir_intrinsic_exclusive_scan;
      break;
   default:
      return false;
   }

   if (intr->def.bit_size != 64)
      return false;

   const nir_op red_op = nir_intrinsic_reduction_op(intr);
   if (nir_alu_type_get_base_type(nir_op_infos[red_op].output_type) !=
       nir_type_float)
      return false;

   assert(intr->def.num_components == 1);

   b->cursor = nir_before_instr(&intr->instr);

   const unsigned subgroup_size = 32;
   unsigned cluster_size = subgroup_size;
   if (!partitioned && nir_intrinsic_has_cluster_size(intr)) {
      cluster_size = nir_intrinsic_cluster_size(intr);
      if (cluster_size == 0 || cluster_size > subgroup_size)
         cluster_size = subgroup_size;
   }

   nir_def *val = intr->src[0].ssa;
   if (!partitioned && base_op == nir_intrinsic_reduce && cluster_size == 1) {
      nir_def_replace(&intr->def, val);
      return true;
   }

   nir_def *mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   if (partitioned) {
      nir_def *pmask = nir_u2u32(b, nir_channel(b, intr->src[1].ssa, 0));
      mask = nir_iand(b, mask, pmask);
   } else if (cluster_size < subgroup_size) {
      nir_def *idx = nir_load_subgroup_invocation(b);
      nir_def *cluster = nir_iand_imm(b, idx, ~(uint32_t)(cluster_size - 1));
      nir_def *cmask =
         nir_ishl(b, nir_imm_int(b, BITFIELD_MASK(cluster_size)), cluster);
      mask = nir_iand(b, mask, cmask);
   }

   nir_def *lt_mask = nir_load_subgroup_lt_mask(b, 1, 32);
   nir_def *init_rem = nir_iand(b, mask, lt_mask);
   const unsigned steps = util_logbase2(cluster_size);

   nir_def *accum_data = val;
   if (steps > 0) {
      nir_variable *data_var =
         nir_local_variable_create(b->impl, glsl_uint64_t_type(), "fp64_sg_d");
      nir_variable *rem_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "fp64_sg_r");
      nir_variable *step_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "fp64_sg_i");

      nir_store_var(b, data_var, val, 1);
      nir_store_var(b, rem_var, init_rem, 1);
      nir_store_var(b, step_var, nir_imm_int(b, 0), 1);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *step = nir_load_var(b, step_var);
         nir_push_if(b, nir_uge_imm(b, step, steps));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);

         nir_def *cur_data = nir_load_var(b, data_var);
         nir_def *cur_rem = nir_load_var(b, rem_var);
         nir_def *has_buddy = nir_ine_imm(b, cur_rem, 0);
         nir_def *buddy = nir_ufind_msb(b, cur_rem);
         nir_def *buddy_data = nir_shuffle(b, cur_data, buddy);
         nir_def *combined = nir_build_alu2(b, red_op, cur_data, buddy_data);
         nir_store_var(b, data_var,
                       nir_bcsel(b, has_buddy, combined, cur_data), 1);

         nir_def *buddy_rem = nir_shuffle(b, cur_rem, buddy);
         nir_store_var(b, rem_var,
                       nir_bcsel(b, has_buddy, buddy_rem, nir_imm_int(b, 0)),
                       1);
         nir_store_var(b, step_var, nir_iadd_imm(b, step, 1), 1);
      }
      nir_pop_loop(b, loop);

      accum_data = nir_load_var(b, data_var);
   }

   nir_def *res;
   switch (base_op) {
   case nir_intrinsic_inclusive_scan:
      res = accum_data;
      break;
   case nir_intrinsic_reduce: {
      nir_def *top = nir_ufind_msb(b, mask);
      res = nir_shuffle(b, accum_data, top);
      break;
   }
   case nir_intrinsic_exclusive_scan: {
      nir_def *has_buddy = nir_ine_imm(b, init_rem, 0);
      nir_def *buddy = nir_ufind_msb(b, init_rem);
      nir_def *buddy_data = nir_shuffle(b, accum_data, buddy);
      nir_const_value ident = nir_alu_binop_identity(red_op, 64);
      nir_def *identity = nir_build_imm(b, 1, 64, &ident);
      res = nir_bcsel(b, has_buddy, buddy_data, identity);
      break;
   }
   default:
      UNREACHABLE("unhandled subgroup op");
   }

   nir_def_replace(&intr->def, res);
   return true;
}

static bool
hk_nir_uses_fp64_subgroups(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                is_fp64_subgroup_op(nir_instr_as_intrinsic(instr), NULL))
               return true;
         }
      }
   }

   return false;
}

bool
hk_nir_lower_fp64_subgroups(nir_shader *nir)
{
   if (!hk_nir_uses_fp64_subgroups(nir))
      return false;

   const nir_lower_subgroups_options subgroup_opts = {
      .subgroup_size = 32,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_to_scalar = true,
      .lower_vote_feq = true,
      .lower_partitioned = true,
      .filter = is_fp64_subgroup_pre_lower_op,
   };
   bool progress = false;
   bool sg_progress;
   do {
      sg_progress = false;
      NIR_PASS(sg_progress, nir, nir_lower_subgroups, &subgroup_opts);
      progress |= sg_progress;
   } while (sg_progress);

   if (nir_shader_intrinsics_pass(nir, lower_fp64_subgroup_reduce_instr,
                                  nir_metadata_none, NULL)) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      progress = true;
   }

   return progress;
}

static bool
lower_fadd_rtne64(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_fadd_rtne || alu->def.bit_size != 64)
      return false;

   alu->op = nir_op_fadd;
   return true;
}

static bool
lower_softfloat64_impl(nir_shader *nir, const nir_shader *softfp64)
{
   assert(softfp64 != NULL);

   /* Scalarize vector FP64 ALU (including fdot/fdph) and expand high-level
    * 64-bit float ops before software FP64 inlining. */
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_frexp);

   /* Fallback for shaders that bypass hk_preprocess_nir_internal() (such as
    * ray-tracing megakernels); ordinary shaders already ran this pass before
    * agx_preprocess_nir(). */
   NIR_PASS(_, nir, hk_nir_lower_fp64_subgroups);

   NIR_PASS(_, nir, nir_lower_flrp, 64, false);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_fp64_extra_alu,
            nir_metadata_control_flow, NULL);

   /* First expand compound FP64 operations that float64.glsl does not define
    * directly (fdiv, frcp, fsqrt, frsq, fceil, fmod, fsub, fsat) into
    * primitive ops (fadd, fmul, fmad, fneg, fmin, fmax, etc.).
    *
    * Also take ftrunc, ffloor, ffract and fround_even from nir_lower_doubles
    * rather than float64.glsl: __ftrunc64() returns +0.0 for every negative
    * value above -1.0, and __fround64() rounds -0.75 to 0.0, ignores the low
    * word when it detects a tie and never rounds ties to even past 2^20.
    * nir_lower_doubles builds them from integer masks and a 2^52 add, keeping
    * the sign of zero and rounding ties to even. */
   const nir_lower_doubles_options compound_opts =
      nir_lower_ddiv | nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq |
      nir_lower_dceil | nir_lower_dmod | nir_lower_dsub | nir_lower_dsat |
      nir_lower_dtrunc | nir_lower_dfloor | nir_lower_dfract |
      nir_lower_dround_even;
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_doubles, NULL, compound_opts);
   } while (progress);

   /* lower_round_even adds 2^52 with fadd_rtne so the add rounds to nearest
    * even whatever the shader's FP64 rounding mode. float64.glsl's fadd always
    * rounds to nearest even. */
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_fadd_rtne64,
            nir_metadata_control_flow, NULL);

   /* Inline float64.glsl implementations for all remaining FP64 primitives. */
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_doubles, softfp64,
               nir_lower_fp64_full_software);
   } while (progress);

   /* Clean up the inlined softfp64 helper temporaries and dead branches. */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_dce);

   nir->info.bit_sizes_float &= ~64;
   assert(!hk_nir_uses_float64(nir) && "unlowered 64-bit float op remains");
   return true;
}

bool
hk_nir_lower_softfloat64_with_lib(nir_shader *nir, const nir_shader *softfp64)
{
   if (!hk_nir_uses_float64(nir))
      return false;

   return lower_softfloat64_impl(nir, softfp64);
}

static const nir_shader *
hk_ensure_softfloat64(struct hk_physical_device *pdev)
{
   simple_mtx_lock(&pdev->float64_lock);
   if (!pdev->float64_shader)
      pdev->float64_shader = hk_create_softfloat64_shader();
   const nir_shader *lib = pdev->float64_shader;
   simple_mtx_unlock(&pdev->float64_lock);
   return lib;
}

bool
hk_nir_lower_softfloat64(struct hk_device *dev, nir_shader *nir)
{
   if (!hk_nir_uses_float64(nir))
      return false;

   const nir_shader *lib = hk_ensure_softfloat64(hk_device_physical(dev));
   if (!lib)
      return false;

   return lower_softfloat64_impl(nir, lib);
}
