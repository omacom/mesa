/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include <string.h>

/*
 * AGX generally flushes FP32 denorms. However, the min/max instructions do not
 * as they are implemented with cmpsel. We need to flush the results of fp32
 * min/max for correctness. Doing so naively will generate redundant flushes, so
 * this pass tries to be clever and elide flushes when possible.
 *
 */
static bool
normal_bound(nir_scalar value, bool is_max)
{
   value = nir_scalar_chase_movs(value);
   if (!nir_scalar_is_const(value))
      return false;
   const uint32_t bits = nir_scalar_as_uint(value);
   const unsigned exponent = (bits >> 23) & 255;
   return exponent > 0 && exponent < 255 && (bits >> 31) == !is_max;
}

static bool
could_be_denorm(nir_scalar s, unsigned depth, unsigned *budget)
{
   if (!*budget)
      return true;
   --*budget;
   s = nir_scalar_chase_movs(s);
   /* Constants can be denorms only if they are denorms. */
   if (nir_scalar_is_const(s)) {
      /* Classify FP32 bits before promotion to double normalizes them. */
      uint32_t bits = nir_scalar_as_uint(s);
      return (bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0;
   }

   if (!depth)
      return true;
   if (nir_def_instr(s.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(s.def));
      nir_foreach_phi_src(src, phi) {
         if (could_be_denorm(nir_get_scalar(src->src.ssa, s.comp), depth - 1,
                             budget))
            return true;
      }
      return false;
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel)
      return could_be_denorm(nir_scalar_chase_alu_src(s, 1), depth - 1,
                             budget) ||
             could_be_denorm(nir_scalar_chase_alu_src(s, 2), depth - 1, budget);

   /* Floating-point instructions flush denormals, so ALU results can only be
    * denormal if they are not from a float instruction. Crucially fmin/fmax
    * flushes in NIR, so this pass handles chains of fmin/fmax properly.
    */
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_fmin_agx || op == nir_op_fmax_agx) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         const bool is_max = op == nir_op_fmax_agx;
         if (normal_bound(a, is_max) || normal_bound(b, is_max))
            return false;
         return could_be_denorm(a, depth - 1, budget) ||
                could_be_denorm(b, depth - 1, budget);
      }
      nir_alu_type T = nir_op_infos[op].output_type;
      return nir_alu_type_get_base_type(T) != nir_type_float;
   }

   /* Otherwise, assume it could be denormal (say, loading from a buffer). */
   return true;
}

/* Whether the result of a min/max of scalar sources s0 and s1 needs an
 * explicit denormal flush. */
static bool
needs_flush(const nir_shader *shader, nir_scalar src0, nir_scalar src1,
            bool is_max, bool ftz_only)
{
   /* Without a flush-to-zero execution mode, whether a denormal result is
    * flushed is implementation-defined (Vulkan, "Precision and Operation of
    * SPIR-V Instructions": any denormal an instruction produces may be
    * flushed), so the min/max result may stay denormal. Only a shader that
    * asks for flushing needs it. Callers that keep flushing every min/max
    * pass false.
    */
   const unsigned mode = shader->info.float_controls_execution_mode;
   if (ftz_only && !(mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32))
      return false;

   if (normal_bound(src0, is_max) || normal_bound(src1, is_max))
      return false;

   unsigned budget = 64;
   return could_be_denorm(src0, 8, &budget) || could_be_denorm(src1, 8, &budget);
}

static nir_def *
flush(nir_builder *b, nir_def *def)
{
   b->fp_math_ctrl = nir_fp_no_fast_math;
   return nir_fadd_imm(b, def, -0.0);
}

static bool
lower(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fmin && alu->op != nir_op_fmax) ||
       (alu->def.bit_size != 32))
      return false;

   /* Lower the op, we'll fix up the denorms right after. */
   if (alu->op == nir_op_fmax)
      alu->op = nir_op_fmax_agx;
   else
      alu->op = nir_op_fmin_agx;

   const bool *ftz_only = data;
   bool canonicalize = false;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar scalar = nir_get_scalar(&alu->def, c);
      canonicalize |= needs_flush(b->shader, nir_scalar_chase_alu_src(scalar, 0),
                                  nir_scalar_chase_alu_src(scalar, 1),
                                  alu->op == nir_op_fmax_agx, *ftz_only);
   }

   if (canonicalize) {
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *canonicalized = flush(b, &alu->def);
      nir_def_rewrite_uses_after(&alu->def, canonicalized);
   }

   return true;
}

/* A tie between a nonzero, non-denormal constant and anything is between
 * identical bits. */
static bool
nonzero_constant(nir_scalar s)
{
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & 0x7f800000u) != 0;
}

static bool
zero_constant(nir_scalar s)
{
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & 0x7fffffffu) == 0;
}

/* fcmpsel returns one of its operands unchanged, so the hardware min/max is
 * already exact for signed zeros except when +0 and -0 tie: then it returns
 * its second operand. Integer min/max of the bits orders the two zeros as
 * IEEE 754-2019 does (-0 < +0) and returns either operand of any other tie,
 * as they are identical. That needs feq to compare denormals exactly when
 * the shader preserves them (AGX_CAP_SIGNED_ZERO_MINMAX_SELECT): a compare
 * that flushed its inputs would tie two different denormals of one sign and
 * imin/imax would pick by bit pattern. Where denormals may be flushed, such
 * a pick differs from the exact result only by a denormal. NaNs never
 * tie. This replaces the generic lower_fminmax_signed_zero emulation (up to
 * 9 instructions) with 3, with the bare min/max when a source is a nonzero
 * constant, or with one select against a zero constant.
 */
static bool
lower_signed_zero(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fmin && alu->op != nir_op_fmax) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1 ||
       !nir_alu_instr_is_signed_zero_preserve(alu))
      return false;

   const bool *ftz_only = data;
   const bool is_max = alu->op == nir_op_fmax;
   nir_scalar src0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   nir_scalar src1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *s0 = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *s1 = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *res;

   const int zero = zero_constant(src0) ? 0 : zero_constant(src1) ? 1 : -1;
   if (zero >= 0) {
      /* One select, ordered so a NaN or a tie picks the right zero:
       *    max(x, +0) = 0 < x ? x : +0      min(x, -0) = x < 0 ? x : -0
       *    max(x, -0) = x >= 0 ? x : -0     min(x, +0) = 0 >= x ? x : +0
       */
      nir_def *z = zero ? s1 : s0;
      nir_def *x = zero ? s0 : s1;
      const bool negative = nir_scalar_as_uint(zero ? src1 : src0) >> 31;
      nir_def *take_x = is_max ? (negative ? nir_fge(b, x, z) : nir_flt(b, z, x))
                               : (negative ? nir_flt(b, x, z) : nir_fge(b, z, x));
      res = nir_bcsel(b, take_x, x, z);
   } else {
      res = is_max ? nir_fmax_agx(b, s0, s1) : nir_fmin_agx(b, s0, s1);
      if (!nonzero_constant(src0) && !nonzero_constant(src1)) {
         nir_def *tie = is_max ? nir_imax(b, s0, s1) : nir_imin(b, s0, s1);
         res = nir_bcsel(b, nir_feq(b, s0, s1), tie, res);
      }
   }

   if (needs_flush(b->shader, src0, src1, is_max, *ftz_only))
      res = flush(b, res);

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_lower_fminmax_signed_zero(nir_shader *s, bool ftz_only)
{
   return nir_shader_alu_pass(s, lower_signed_zero, nir_metadata_control_flow,
                              &ftz_only);
}

bool
agx_nir_lower_fminmax(nir_shader *s, bool ftz_only)
{
   return nir_shader_alu_pass(s, lower, nir_metadata_control_flow, &ftz_only);
}

/* A shared-memory load cannot introduce a denormal if every writer stores
 * canonical FP32 values. Uninitialized shared reads have undefined values;
 * this analysis never relies on a particular value for them. Integer/partial
 * writes and atomics conservatively disable the shared-memory proof. */
struct canonical_state {
   bool shared_canonical;
   unsigned removed;
};

static bool
canonical_value(nir_scalar value, bool shared_canonical, nir_scalar *path,
                unsigned depth, unsigned *budget)
{
   if (!*budget)
      return false;
   (*budget)--;
   value = nir_scalar_chase_movs(value);
   if (value.def->bit_size != 32 || depth >= 64)
      return false;
   for (unsigned i = 0; i < depth; ++i)
      if (path[i].def == value.def && path[i].comp == value.comp)
         return false;
   path[depth++] = value;

   if (nir_scalar_is_const(value)) {
      uint32_t bits = nir_scalar_as_uint(value);
      if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0)
         return false; /* Do not remove a possible signalling-NaN quieting. */
      return (bits & 0x7f800000u) != 0 || (bits & 0x007fffffu) == 0;
   }

   if (nir_def_instr(value.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_def_as_phi(value.def);
      nir_foreach_phi_src(src, phi) {
         if (!canonical_value(nir_get_scalar(src->src.ssa, value.comp),
                              shared_canonical, path, depth, budget))
            return false;
      }
      return true;
   }

   if (nir_scalar_is_intrinsic(value)) {
      if (!shared_canonical ||
          nir_scalar_intrinsic_op(value) != nir_intrinsic_load_shared)
         return false;
      nir_intrinsic_instr *load = nir_def_as_intrinsic(value.def);
      return nir_intrinsic_align_mul(load) >= 4 &&
             (nir_intrinsic_align_offset(load) & 3) == 0;
   }

   if (!nir_scalar_is_alu(value))
      return false;

   nir_op op = nir_scalar_alu_op(value);
   switch (op) {
   case nir_op_bcsel:
   case nir_op_b32csel:
      return canonical_value(nir_scalar_chase_alu_src(value, 1),
                             shared_canonical, path, depth, budget) &&
             canonical_value(nir_scalar_chase_alu_src(value, 2),
                             shared_canonical, path, depth, budget);
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      return canonical_value(nir_scalar_chase_alu_src(value, 0),
                             shared_canonical, path, depth, budget) &&
             canonical_value(nir_scalar_chase_alu_src(value, 1),
                             shared_canonical, path, depth, budget);
   case nir_op_fneg:
   case nir_op_fabs:
      return canonical_value(nir_scalar_chase_alu_src(value, 0),
                             shared_canonical, path, depth, budget);
   case nir_op_f2f32:
      return nir_scalar_chase_alu_src(value, 0).def->bit_size == 16;
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_i2f32:
   case nir_op_u2f32:
      return true;
   default:
      return false;
   }
}

static bool
canonical(nir_def *def, unsigned component, bool shared_canonical)
{
   nir_scalar path[64];
   unsigned budget = 1024;
   return canonical_value(nir_get_scalar(def, component), shared_canonical,
                          path, 0, &budget);
}

static bool
remove_canonical_minmax(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct canonical_state *state = data;
   if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar zero = nir_scalar_chase_alu_src(self, i);
      nir_scalar value = nir_scalar_chase_alu_src(self, 1 - i);
      if (!nir_scalar_is_const(zero) ||
          nir_scalar_as_uint(zero) != 0x80000000u || !nir_scalar_is_alu(value))
         continue;
      nir_op op = nir_scalar_alu_op(value);
      if (op != nir_op_fmin_agx && op != nir_op_fmax_agx)
         continue;
      if (!canonical(value.def, value.comp, state->shared_canonical))
         continue;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *replacement = nir_channel(b, value.def, value.comp);
      nir_def_rewrite_uses(&alu->def, replacement);
      nir_instr_remove(&alu->instr);
      state->removed++;
      return true;
   }
   return false;
}

bool
agx_nir_opt_canonical_minmax(nir_shader *s)
{
   if (nir_is_denorm_preserve(s->info.float_controls_execution_mode, 32))
      return false;

   bool seen_store = false, shared_canonical = true;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_shared) {
               seen_store = true;
               nir_def *value = intr->src[0].ssa;
               if (value->bit_size != 32 || nir_intrinsic_align_mul(intr) < 4 ||
                   (nir_intrinsic_align_offset(intr) & 3) != 0) {
                  shared_canonical = false;
                  continue;
               }
               for (unsigned c = 0; c < value->num_components; ++c)
                  if ((nir_intrinsic_write_mask(intr) & (1u << c)) &&
                      !canonical(value, c, false))
                     shared_canonical = false;
            } else {
               const char *name = nir_intrinsic_infos[intr->intrinsic].name;
               if ((strstr(name, "shared") &&
                    (strstr(name, "atomic") || strstr(name, "store"))) ||
                   (strstr(name, "deref") &&
                    (strstr(name, "atomic") || strstr(name, "store") ||
                     strstr(name, "copy"))))
                  shared_canonical = false;
            }
         }
      }
   }
   struct canonical_state state = {seen_store && shared_canonical, 0};
   return nir_shader_alu_pass(s, remove_canonical_minmax,
                              nir_metadata_control_flow, &state);
}

/* On AGX3C (M5), compare-select (fmin_agx / fmax_agx) has no source negate
 * modifier on its comparands, so fmax_agx(fneg(x), c) materializes an fmov
 * for -x. Push the negation out when the other operand is a non-NaN constant
 * and every use either cancels the sign (squaring, fneg, fabs) or folds .neg
 * natively on AGX3C:
 *
 *    fmax_agx(fneg(x), c) -> fneg(fmin_agx(x, -c))
 *    fmin_agx(fneg(x), c) -> fneg(fmax_agx(x, -c))
 *
 * Preserving operand order makes this bit-exact for all IEEE-754 inputs,
 * including ties (+0 == -0 and FTZ denormals return the second operand on
 * both fmin_agx and fmax_agx), ±inf, and NaN (since c is not NaN, NaN always
 * returns c = fneg(-c)). When c == +0.0 and every use is insensitive to the
 * sign of zero (fmul(y, y), ffma(y, y, z), fabs(y), fexp2(y)), keep +0.0 so
 * M5 encodes the zero comparand inline without materializing -0.0.
 */
static bool
push_out_fminmax_neg(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fmax_agx && alu->op != nir_op_fmin_agx) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   if (list_is_empty(&alu->def.uses))
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   int neg_idx = -1;
   nir_scalar neg_src = {0}, const_src = {0};
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s = nir_scalar_chase_alu_src(self, i);
      nir_scalar o = nir_scalar_chase_alu_src(self, 1 - i);
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg &&
          nir_scalar_is_const(o)) {
         neg_idx = (int)i;
         neg_src = s;
         const_src = o;
         break;
      }
   }
   if (neg_idx < 0)
      return false;

   const uint32_t c_bits = nir_scalar_as_uint(const_src);
   if ((c_bits & 0x7f800000u) == 0x7f800000u && (c_bits & 0x007fffffu) != 0)
      return false; /* NaN constant */

   bool all_sign_insensitive = true;
   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *user = nir_instr_as_alu(parent);
      if (user->def.bit_size != 32 || user->def.num_components != 1)
         return false;

      switch (user->op) {
      case nir_op_fmul:
         if (user->src[0].src.ssa != &alu->def ||
             user->src[1].src.ssa != &alu->def)
            all_sign_insensitive = false;
         break;
      case nir_op_ffma:
         if (user->src[0].src.ssa != &alu->def ||
             user->src[1].src.ssa != &alu->def ||
             user->src[2].src.ssa == &alu->def)
            all_sign_insensitive = false;
         break;
      case nir_op_fabs:
      case nir_op_fexp2:
         break;
      case nir_op_fneg:
      case nir_op_fadd:
      case nir_op_frcp:
      case nir_op_ffloor:
      case nir_op_fround_even:
      case nir_op_ftrunc:
         all_sign_insensitive = false;
         break;
      default:
         return false;
      }
   }

   /* Turning +0.0 into -0.0 requires materializing -0.0 on M5; only do so
    * when it actually kills the fneg instruction (single use). */
   if (c_bits == 0x00000000u && !all_sign_insensitive &&
       !list_is_singular(&neg_src.def->uses))
      return false;

   const uint32_t neg_c_bits =
      (c_bits == 0x00000000u && all_sign_insensitive) ? 0x00000000u
                                                      : (c_bits ^ 0x80000000u);

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_scalar x = nir_scalar_chase_alu_src(neg_src, 0);
   nir_def *x_def = nir_channel(b, x.def, x.comp);
   nir_def *neg_c = nir_imm_int(b, neg_c_bits);
   nir_def *s0 = neg_idx == 0 ? x_def : neg_c;
   nir_def *s1 = neg_idx == 0 ? neg_c : x_def;
   nir_def *flipped = (alu->op == nir_op_fmax_agx) ? nir_fmin_agx(b, s0, s1)
                                                   : nir_fmax_agx(b, s0, s1);

   nir_def *neg_flipped = NULL;
   while (!list_is_empty(&alu->def.uses)) {
      nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
      nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));
      if (user->op == nir_op_fmul &&
          user->src[0].src.ssa == &alu->def &&
          user->src[1].src.ssa == &alu->def) {
         nir_src_rewrite(&user->src[0].src, flipped);
         nir_src_rewrite(&user->src[1].src, flipped);
      } else if (user->op == nir_op_ffma &&
                 user->src[0].src.ssa == &alu->def &&
                 user->src[1].src.ssa == &alu->def) {
         nir_src_rewrite(&user->src[0].src, flipped);
         nir_src_rewrite(&user->src[1].src, flipped);
         if (user->src[2].src.ssa == &alu->def) {
            if (!neg_flipped)
               neg_flipped = nir_fneg(b, flipped);
            nir_src_rewrite(&user->src[2].src, neg_flipped);
         }
      } else if (user->op == nir_op_fneg) {
         nir_def_rewrite_uses(&user->def, flipped);
         /* Detach from alu->def without unlinking user so nir_shader_alu_pass's
          * cached next pointer stays valid; nir_opt_dce removes the dead fneg. */
         nir_src_rewrite(&user->src[0].src, flipped);
      } else if (user->op == nir_op_fabs) {
         nir_src_rewrite(&user->src[0].src, flipped);
      } else {
         if (!neg_flipped)
            neg_flipped = nir_fneg(b, flipped);
         nir_src_rewrite(use, neg_flipped);
      }
   }

   nir_instr_remove(&alu->instr);
   return true;
}

bool
agx_nir_opt_fminmax_neg(nir_shader *s)
{
   /* Canceling fneg around fmin_agx/fmax_agx can expose an unflushed subnormal
    * input when FP32 flush-to-zero is requested. */
   if (s->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32)
      return false;

   return nir_shader_alu_pass(s, push_out_fminmax_neg,
                              nir_metadata_control_flow, NULL);
}

static bool
is_float_zero_const(nir_scalar s, unsigned bits)
{
   if (!nir_scalar_is_const(s))
      return false;
   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   return ((nir_scalar_as_uint(s) & mask) & ~sign) == 0;
}

static bool
is_float_pos_zero_const(nir_scalar s, unsigned bits)
{
   if (!nir_scalar_is_const(s))
      return false;
   const uint64_t mask = (UINT64_C(1) << bits) - 1;
   return (nir_scalar_as_uint(s) & mask) == 0;
}

static bool
classify_float_const(nir_scalar s, unsigned bits, bool *is_zero,
                     bool *is_neg, bool *is_subnorm, bool *is_inf, bool *is_nan)
{
   if (!nir_scalar_is_const(s))
      return false;
   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   const uint64_t mant = (UINT64_C(1) << (bits == 16 ? 10 : 23)) - 1;
   const uint64_t exp = (sign - 1) & ~mant;
   const uint64_t w = nir_scalar_as_uint(s) & mask;
   *is_neg = (w & sign) != 0;
   *is_zero = (w & ~sign) == 0;
   *is_subnorm = (w & exp) == 0 && (w & mant) != 0;
   *is_inf = (w & exp) == exp && (w & mant) == 0;
   *is_nan = (w & exp) == exp && (w & mant) != 0;
   return true;
}

static nir_scalar
strip_abs_neg_for_zero_cmp(nir_scalar s)
{
   while (nir_scalar_is_alu(s) &&
          (nir_scalar_alu_op(s) == nir_op_fabs ||
           nir_scalar_alu_op(s) == nir_op_fneg))
      s = nir_scalar_chase_alu_src(s, 0);
   return s;
}

/* True if s is provably >= 0.0 (or NaN, never strictly negative < 0.0).
 * Safe for rewriting minNum(a, b) == 0.0 -> a == 0.0 || b == 0.0. */
static bool
scalar_is_nonneg_or_nan(nir_scalar s, unsigned bits, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return is_zero || is_nan || !is_neg;

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_u2f32:
   case nir_op_u2f16:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_fsqrt:
   case nir_op_fexp2:
      return true;
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      bool z, ng, sub, inf, nan;
      if (classify_float_const(a, bits, &z, &ng, &sub, &inf, &nan) &&
          !nan && (z || !ng))
         return true;
      if (classify_float_const(b, bits, &z, &ng, &sub, &inf, &nan) &&
          !nan && (z || !ng))
         return true;
      return scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(b, bits, depth + 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx:
   case nir_op_fadd:
      return scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 0), bits,
                                     depth + 1) &&
             scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 1), bits,
                                     depth + 1);
   case nir_op_fmul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_equal(a, b))
         return true;
      return scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(b, bits, depth + 1);
   }
   case nir_op_bcsel:
      return scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 1), bits,
                                     depth + 1) &&
             scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 2), bits,
                                     depth + 1);
   default:
      return false;
   }
}

/* True if s is provably finite (never +-inf and never NaN). */
static bool
scalar_is_finite(nir_scalar s, unsigned bits, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return !is_inf && !is_nan;

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_u2f32:
   case nir_op_i2f32:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_fsat:
      return true;
   case nir_op_fabs:
   case nir_op_fneg:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 0), bits, depth + 1);
   case nir_op_fmin:
   case nir_op_fmin_agx:
   case nir_op_fmax:
   case nir_op_fmax_agx:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 0), bits, depth + 1) &&
             scalar_is_finite(nir_scalar_chase_alu_src(s, 1), bits, depth + 1);
   case nir_op_bcsel:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 1), bits, depth + 1) &&
             scalar_is_finite(nir_scalar_chase_alu_src(s, 2), bits, depth + 1);
   default:
      return false;
   }
}

/* True if s is provably != 0.0 (and != subnormal when ftz is enabled). */
static bool
scalar_is_nonzero(nir_scalar s, unsigned bits, bool ftz, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return !is_zero && !is_nan && (!ftz || !is_subnorm);

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_fneg:
      return scalar_is_nonzero(nir_scalar_chase_alu_src(s, 0), bits, ftz,
                               depth + 1);
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar o = nir_scalar_chase_alu_src(s, i);
         if (classify_float_const(o, bits, &is_zero, &is_neg, &is_subnorm,
                                  &is_inf, &is_nan) &&
             !is_nan && !is_neg && !is_zero && (!ftz || !is_subnorm))
            return true;
      }
      return false;
   }
   case nir_op_fadd: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = i == 0 ? a : b;
         nir_scalar o = i == 0 ? b : a;
         if (classify_float_const(c, bits, &is_zero, &is_neg, &is_subnorm,
                                  &is_inf, &is_nan) &&
             !is_nan && !is_inf && !is_neg && !is_zero &&
             (!ftz || !is_subnorm) &&
             scalar_is_finite(o, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(o, bits, depth + 1))
            return true;
      }
      return false;
   }
   case nir_op_bcsel:
      return scalar_is_nonzero(nir_scalar_chase_alu_src(s, 1), bits, ftz,
                               depth + 1) &&
             scalar_is_nonzero(nir_scalar_chase_alu_src(s, 2), bits, ftz,
                               depth + 1);
   default:
      return false;
   }
}

static bool
shader_ftz(const nir_shader *s, unsigned bits)
{
   unsigned mode = s->info.float_controls_execution_mode;
   if (bits == 16)
      return (mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16) != 0;
   return (mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32) != 0;
}

/* True if s (32-bit float) cannot hold -0.0 (bit pattern 0x80000000).
 *
 * fsat is deliberately absent: NIR defines it as fmin(fmax(x, 0.0), 1.0) and
 * does not specify which zero fmax(-0.0, 0.0) returns, so fsat(-0.0) may be
 * -0.0.
 */
static bool
scalar_cannot_be_neg_zero(nir_scalar s, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & 0xffffffffu) != 0x80000000u;
   if (!nir_scalar_is_alu(s))
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_u2f32:
   case nir_op_i2f32:
   case nir_op_b2f32:
   case nir_op_fexp2:
      return true;
   case nir_op_bcsel:
      return scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 1),
                                       depth + 1) &&
             scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 2),
                                       depth + 1);
   default:
      return false;
   }
}

/* True if s (32-bit float) cannot hold +0.0 (bit pattern 0x00000000). */
static bool
scalar_cannot_be_pos_zero(nir_scalar s, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & 0xffffffffu) != 0x00000000u;
   if (!nir_scalar_is_alu(s))
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fneg:
      return scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 0),
                                       depth + 1);
   case nir_op_bcsel:
      return scalar_cannot_be_pos_zero(nir_scalar_chase_alu_src(s, 1),
                                       depth + 1) &&
             scalar_cannot_be_pos_zero(nir_scalar_chase_alu_src(s, 2),
                                       depth + 1);
   default:
      return false;
   }
}

/* Match iand(x, mask_val) returning x (order-independent). */
static bool
match_iand_const(nir_scalar s, uint64_t *mask_out, nir_scalar *x_out)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(b)) {
      *mask_out = nir_scalar_as_uint(b);
      *x_out = a;
      return true;
   }
   if (nir_scalar_is_const(a)) {
      *mask_out = nir_scalar_as_uint(a);
      *x_out = b;
      return true;
   }
   return false;
}

/* Recognize open-coded IEEE signed-zero fmin/fmax tiebreakers emitted by
 * frontends:
 *
 * 1. Exact integer bit identity:
 *      ieq/ine(iand(ior(a, #c), #mask), 0) -> false/true whenever (c & mask) != 0
 *
 * 2. Two-operand signed-zero tiebreaker (32-bit):
 *      bcsel(ieq(iand(ior(a, b), 0x7fffffff), 0), iand/ior(a, b), fmax_agx/fmin_agx(a, b))
 *    -> bare fmax_agx/fmin_agx when either operand is provably non-zero (exact
 *       bits) or both operands share the same zero sign, or
 *       bcsel(feq(a, b), iand/ior(a, b), fmax_agx/fmin_agx(a, b)) otherwise
 *       when FP32 denorms are not preserved (3 instructions instead of 6,
 *       dropping the 0x7fffffff literal).
 */
static bool
try_opt_open_coded_signed_zero_fminmax(nir_builder *b, nir_alu_instr *alu)
{
   if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
      nir_scalar self = nir_get_scalar(&alu->def, 0);
      nir_scalar s0 = nir_scalar_chase_alu_src(self, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(self, 1);
      nir_scalar expr;
      if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
         expr = s0;
      else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
         expr = s1;
      else
         return false;

      uint64_t mask = 0;
      nir_scalar inner;
      if (!match_iand_const(expr, &mask, &inner))
         return false;
      if (nir_scalar_is_alu(inner) && nir_scalar_alu_op(inner) == nir_op_ior) {
         nir_scalar o0 = nir_scalar_chase_alu_src(inner, 0);
         nir_scalar o1 = nir_scalar_chase_alu_src(inner, 1);
         bool always_nz =
            (nir_scalar_is_const(o0) && (nir_scalar_as_uint(o0) & mask) != 0) ||
            (nir_scalar_is_const(o1) && (nir_scalar_as_uint(o1) & mask) != 0);
         if (always_nz) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def_rewrite_uses(&alu->def,
                                 nir_imm_bool(b, alu->op == nir_op_ine));
            nir_instr_remove(&alu->instr);
            return true;
         }
      }
      return false;
   }

   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   if (!nir_scalar_is_alu(cond) || cond.def->num_components != 1)
      return false;

   nir_op cop = nir_scalar_alu_op(cond);
   if (cop != nir_op_ieq && cop != nir_op_ine)
      return false;

   nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
   nir_scalar masked;
   if (nir_scalar_is_const(c1) && nir_scalar_as_uint(c1) == 0)
      masked = c0;
   else if (nir_scalar_is_const(c0) && nir_scalar_as_uint(c0) == 0)
      masked = c1;
   else
      return false;

   uint64_t mask = 0;
   nir_scalar arg;
   if (!match_iand_const(masked, &mask, &arg) ||
       (mask & 0xffffffffu) != 0x7fffffffu)
      return false;

   const bool is_eq = (cop == nir_op_ieq);
   nir_scalar tie_arm = nir_scalar_chase_alu_src(self, is_eq ? 1 : 2);
   nir_scalar mm_arm = nir_scalar_chase_alu_src(self, is_eq ? 2 : 1);

   if (!nir_scalar_is_alu(mm_arm))
      return false;
   nir_op mop = nir_scalar_alu_op(mm_arm);
   if (mop != nir_op_fmax_agx && mop != nir_op_fmin_agx &&
       mop != nir_op_fmax && mop != nir_op_fmin)
      return false;
   const bool is_max = (mop == nir_op_fmax_agx || mop == nir_op_fmax);
   nir_scalar ma = nir_scalar_chase_alu_src(mm_arm, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mm_arm, 1);

   if (!nir_scalar_is_alu(arg) || nir_scalar_alu_op(arg) != nir_op_ior)
      return false;
   nir_scalar oa = nir_scalar_chase_alu_src(arg, 0);
   nir_scalar ob = nir_scalar_chase_alu_src(arg, 1);
   bool pair_match = (nir_scalar_equal(oa, ma) && nir_scalar_equal(ob, mb)) ||
                     (nir_scalar_equal(oa, mb) && nir_scalar_equal(ob, ma));
   if (!pair_match)
      return false;

   if (!nir_scalar_is_alu(tie_arm))
      return false;
   nir_op top = nir_scalar_alu_op(tie_arm);
   if (top != (is_max ? nir_op_iand : nir_op_ior))
      return false;
   nir_scalar ta = nir_scalar_chase_alu_src(tie_arm, 0);
   nir_scalar tb = nir_scalar_chase_alu_src(tie_arm, 1);
   bool tie_match = (nir_scalar_equal(ta, ma) && nir_scalar_equal(tb, mb)) ||
                    (nir_scalar_equal(ta, mb) && nir_scalar_equal(tb, ma));
   if (!tie_match)
      return false;

   /* The tiebreak tests raw bits, so the non-zero proof must hold for the
    * bits the hardware writes. An fadd/fmax bounded by a subnormal constant
    * can flush to +-0, so pass ftz = true and never count a subnormal bound
    * as non-zero, whatever the shader's denorm mode.
    */
   bool tie_dead =
      scalar_is_nonzero(ma, 32, true, 0) ||
      scalar_is_nonzero(mb, 32, true, 0) ||
      (is_max ? (scalar_cannot_be_neg_zero(ma, 0) &&
                 scalar_cannot_be_neg_zero(mb, 0))
              : (scalar_cannot_be_pos_zero(ma, 0) &&
                 scalar_cannot_be_pos_zero(mb, 0)));
   if (tie_dead) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_rewrite_uses(&alu->def, nir_channel(b, mm_arm.def, mm_arm.comp));
      nir_instr_remove(&alu->instr);
      return true;
   }

   const bool denorm_preserve =
      (b->shader->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_PRESERVE_FP32) != 0;
   if (!denorm_preserve) {
      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_instr_as_alu(nir_def_instr(mm_arm.def))->fp_math_ctrl;
      nir_def *ad = nir_channel(b, ma.def, ma.comp);
      nir_def *bd = nir_channel(b, mb.def, mb.comp);
      nir_def *td = nir_channel(b, tie_arm.def, tie_arm.comp);
      nir_def *md = nir_channel(b, mm_arm.def, mm_arm.comp);
      nir_def *res = nir_bcsel(b, nir_feq(b, ad, bd), td, md);
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }
   return false;
}

/* Try to eliminate a redundant zero-guard bcsel(feq/fneu(x, 0.0), 0.0, other)
 * around fmul(a, b) (optionally wrapped in a nested zero-guard or fsat/fabs/fneg).
 *
 * 1. Always bit-exact (even under preserve_signed_zero and FTZ):
 *      bcsel(feq(x, 0.0), +0.0, fmul(x, x)) -> fmul(x, x)
 *    (and fsat/fabs(fmul(x, x))), because (+0)*(+0) == (-0)*(-0) == +0.0.
 * 2. When signed zero does not need to be preserved (nsz):
 *      bcsel(feq(x, 0.0), +-0.0, fmul(x, y)) -> fmul(x, y)
 *    whenever y is provably finite (never +-inf or NaN), and likewise when
 *    other is a nested bcsel(feq(y, 0.0), +-0.0, fmul(x, y)).
 */
static bool
try_fold_redundant_fmul_zero_guard(nir_builder *b, nir_alu_instr *alu,
                                   nir_alu_instr *cond_alu, nir_scalar x,
                                   nir_scalar zero_arm, nir_scalar other_arm,
                                   unsigned bits)
{
   if (!is_float_zero_const(zero_arm, bits))
      return false;

   nir_scalar sx = strip_abs_neg_for_zero_cmp(x);
   nir_scalar mul = other_arm;

   bool unwrapped_nested = false;
   if (nir_scalar_is_alu(mul) && nir_scalar_alu_op(mul) == nir_op_bcsel) {
      nir_alu_instr *inner = nir_instr_as_alu(nir_def_instr(mul.def));
      nir_scalar icond = nir_scalar_chase_alu_src(mul, 0);
      if (nir_scalar_is_alu(icond) &&
          (nir_scalar_alu_op(icond) == nir_op_feq ||
           nir_scalar_alu_op(icond) == nir_op_fneu)) {
         nir_scalar ic0 = nir_scalar_chase_alu_src(icond, 0);
         nir_scalar ic1 = nir_scalar_chase_alu_src(icond, 1);
         if (is_float_zero_const(ic0, bits) || is_float_zero_const(ic1, bits)) {
            bool ieq = nir_scalar_alu_op(icond) == nir_op_feq;
            nir_scalar iz = nir_scalar_chase_alu_src(mul, ieq ? 1 : 2);
            nir_scalar io = nir_scalar_chase_alu_src(mul, ieq ? 2 : 1);
            if (is_float_zero_const(iz, bits) &&
                !(inner->fp_math_ctrl & nir_fp_preserve_signed_zero)) {
               mul = io;
               unwrapped_nested = true;
            }
         }
      }
   }

   bool wrapped_fneg = false;
   bool wrapped_sz_pres = false;
   if (nir_scalar_is_alu(mul) &&
       (nir_scalar_alu_op(mul) == nir_op_fsat ||
        nir_scalar_alu_op(mul) == nir_op_fneg ||
        nir_scalar_alu_op(mul) == nir_op_fabs)) {
      nir_alu_instr *walu = nir_instr_as_alu(nir_def_instr(mul.def));
      wrapped_fneg = (walu->op == nir_op_fneg);
      if (wrapped_fneg && (walu->fp_math_ctrl & nir_fp_preserve_signed_zero))
         wrapped_sz_pres = true;
      mul = nir_scalar_chase_alu_src(mul, 0);
   }

   if (!nir_scalar_is_alu(mul) || nir_scalar_alu_op(mul) != nir_op_fmul)
      return false;

   nir_alu_instr *mul_alu = nir_instr_as_alu(nir_def_instr(mul.def));
   nir_scalar ma = nir_scalar_chase_alu_src(mul, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mul, 1);
   nir_scalar sma = strip_abs_neg_for_zero_cmp(ma);
   nir_scalar smb = strip_abs_neg_for_zero_cmp(mb);

   bool redundant = false;
   if (!unwrapped_nested && !wrapped_fneg &&
       is_float_pos_zero_const(zero_arm, bits) &&
       nir_scalar_equal(ma, mb) && nir_scalar_equal(sma, sx)) {
      redundant = true;
   } else {
      bool sz_pres = wrapped_sz_pres ||
                     (alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                     (cond_alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                     (mul_alu->fp_math_ctrl & nir_fp_preserve_signed_zero);
      if (!sz_pres) {
         if (nir_scalar_equal(sma, sx) && scalar_is_finite(mb, bits, 0))
            redundant = true;
         else if (nir_scalar_equal(smb, sx) && scalar_is_finite(ma, bits, 0))
            redundant = true;
      }
   }

   if (!redundant)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *res = nir_channel(b, other_arm.def, other_arm.comp);
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

/* On AGX3, tied fmin_agx/fmax_agx compare-selects cannot fold source fabs
 * modifiers, so the lowered fmulz/ffmaz idiom
 *
 *    bcsel(feq(fmin_agx(fabs(a), fabs(b)), 0.0), zero_arm, other_arm)
 *
 * materializes separate fabs(a), fabs(b), and fmin_agx instructions and keeps
 * their results live alongside a and b. Because minNum(a, b) == 0.0 holds iff
 * a == 0.0 || b == 0.0 for all non-negative (or NaN) IEEE-754 values, rewrite
 * the select into cascaded zero compares:
 *
 *    bcsel(feq(b, 0.0), zero_arm, bcsel(feq(a, 0.0), zero_arm, other_arm))
 *
 * Also folds redundant zero guards around fmul(x, x) and (under nsz) fmul with
 * a provably finite partner, strips redundant fabs/fneg under feq/fneu(x, 0.0),
 * folds provably non-zero comparisons, and simplifies open-coded signed-zero
 * fmin/fmax tiebreakers.
 */
static bool
opt_fmulz_abs_min_alu(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1)
      return false;

   if (try_opt_open_coded_signed_zero_fminmax(b, alu))
      return true;

   /* Strip redundant fabs/fneg on any zero equality comparison, or fold
    * provably non-zero comparisons. */
   if (alu->op == nir_op_feq || alu->op == nir_op_fneu) {
      const unsigned bits = nir_src_bit_size(alu->src[0].src);
      if (bits != 16 && bits != 32)
         return false;
      nir_scalar self = nir_get_scalar(&alu->def, 0);
      nir_scalar s0 = nir_scalar_chase_alu_src(self, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(self, 1);
      int var_idx = -1;
      if (is_float_zero_const(s1, bits))
         var_idx = 0;
      else if (is_float_zero_const(s0, bits))
         var_idx = 1;
      if (var_idx < 0)
         return false;
      nir_scalar orig = var_idx == 0 ? s0 : s1;
      if (scalar_is_nonzero(orig, bits, shader_ftz(b->shader, bits), 0)) {
         b->cursor = nir_before_instr(&alu->instr);
         nir_def_rewrite_uses(&alu->def,
                              nir_imm_bool(b, alu->op == nir_op_fneu));
         nir_instr_remove(&alu->instr);
         return true;
      }
      nir_scalar stripped = strip_abs_neg_for_zero_cmp(orig);
      if (nir_scalar_equal(orig, stripped))
         return false;
      nir_src_rewrite(&alu->src[var_idx].src, stripped.def);
      alu->src[var_idx].swizzle[0] = stripped.comp;
      return true;
   }

   if (alu->op != nir_op_bcsel)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   if (nir_scalar_is_const(cond)) {
      nir_scalar picked =
         nir_scalar_chase_alu_src(self, nir_scalar_as_bool(cond) ? 1 : 2);
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_rewrite_uses(&alu->def, nir_channel(b, picked.def, picked.comp));
      nir_instr_remove(&alu->instr);
      return true;
   }
   if (!nir_scalar_is_alu(cond) || cond.def->num_components != 1)
      return false;

   nir_alu_instr *cond_alu = nir_instr_as_alu(nir_def_instr(cond.def));
   if (cond_alu->op != nir_op_feq && cond_alu->op != nir_op_fneu)
      return false;

   const unsigned bits = nir_src_bit_size(cond_alu->src[0].src);
   if (bits != 16 && bits != 32)
      return false;

   nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
   nir_scalar m;
   if (is_float_zero_const(c1, bits))
      m = c0;
   else if (is_float_zero_const(c0, bits))
      m = c1;
   else
      return false;

   const bool is_eq = cond_alu->op == nir_op_feq;
   nir_scalar zero_arm = nir_scalar_chase_alu_src(self, is_eq ? 1 : 2);
   nir_scalar other_arm = nir_scalar_chase_alu_src(self, is_eq ? 2 : 1);

   if (try_fold_redundant_fmul_zero_guard(b, alu, cond_alu, m, zero_arm,
                                          other_arm, bits))
      return true;

   if (!list_is_singular(&cond.def->uses))
      return false;

   if (!nir_scalar_is_alu(m) || m.def->num_components != 1 ||
       !list_is_singular(&m.def->uses))
      return false;

   nir_alu_instr *m_alu = nir_instr_as_alu(nir_def_instr(m.def));
   if (m_alu->op != nir_op_fmin_agx && m_alu->op != nir_op_fmin)
      return false;

   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   const uint64_t mant = (UINT64_C(1) << (bits == 16 ? 10 : 23)) - 1;
   const uint64_t exp = (sign - 1) & ~mant;
   const bool ftz = shader_ftz(b->shader, bits);

   bool has_var[2] = {false, false};
   nir_scalar vars[2] = {};
   bool always_zero = false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s = nir_scalar_chase_alu_src(m, i);
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fabs) {
         nir_scalar inner = strip_abs_neg_for_zero_cmp(nir_scalar_chase_alu_src(s, 0));
         if (!scalar_is_nonzero(inner, bits, ftz, 0)) {
            has_var[i] = true;
            vars[i] = inner;
         }
      } else if (nir_scalar_is_const(s)) {
         const uint64_t w = nir_scalar_as_uint(s) & mask;
         const bool is_zero = (w & ~sign) == 0;
         const bool is_subnorm = (w & exp) == 0 && (w & mant) != 0;
         const bool is_nan = (w & exp) == exp && (w & mant) != 0;
         if (is_zero)
            always_zero = true;
         else if (is_subnorm)
            return false; /* flushes to 0 under FTZ, non-zero otherwise */
         else if (!is_nan && (w & sign))
            return false; /* negative non-zero constant */
      } else if (scalar_is_nonneg_or_nan(s, bits, 0)) {
         nir_scalar inner = strip_abs_neg_for_zero_cmp(s);
         if (!scalar_is_nonzero(inner, bits, ftz, 0)) {
            has_var[i] = true;
            vars[i] = inner;
         }
      } else {
         return false;
      }
   }

   b->cursor = nir_before_instr(&alu->instr);
   const unsigned saved_fp_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = cond_alu->fp_math_ctrl | m_alu->fp_math_ctrl;
   nir_def *zero_def = nir_channel(b, zero_arm.def, zero_arm.comp);
   nir_def *other_def = nir_channel(b, other_arm.def, other_arm.comp);
   nir_def *res;

   if (always_zero) {
      res = zero_def;
   } else if (!has_var[0] && !has_var[1]) {
      res = other_def;
   } else if (has_var[0] && has_var[1] && !nir_scalar_equal(vars[0], vars[1])) {
      nir_def *z = nir_imm_floatN_t(b, 0.0, bits);
      nir_def *a = nir_channel(b, vars[0].def, vars[0].comp);
      nir_def *c = nir_channel(b, vars[1].def, vars[1].comp);
      nir_def *t = nir_bcsel(b, nir_feq(b, a, z), zero_def, other_def);
      res = nir_bcsel(b, nir_feq(b, c, z), zero_def, t);
   } else {
      nir_scalar u = has_var[0] ? vars[0] : vars[1];
      nir_def *z = nir_imm_floatN_t(b, 0.0, bits);
      nir_def *a = nir_channel(b, u.def, u.comp);
      res = nir_bcsel(b, nir_feq(b, a, z), zero_def, other_def);
   }
   b->fp_math_ctrl = saved_fp_ctrl;

   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

bool
agx_nir_opt_fmulz_abs_min(nir_shader *s)
{
   bool progress = false;
   for (unsigned iter = 0; iter < 4; ++iter) {
      bool p = nir_shader_alu_pass(s, opt_fmulz_abs_min_alu,
                                   nir_metadata_control_flow, NULL);
      if (!p)
         break;
      progress = true;
      /* Folding a vector ALU whose sources all became constant (for example
       * through a folded compare) yields a vector load_const, and the backend
       * only takes scalar ones. Rescalarize only when folding made progress,
       * so other folds leave existing constants alone.
       */
      if (nir_opt_constant_folding(s))
         nir_lower_load_const_to_scalar(s);
      nir_opt_dce(s);
   }
   return progress;
}
