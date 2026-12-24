/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "util/u_math.h"

/*
 * Fold 16- and 32-bit float and integer selects with uniform conditions whose
 * arms are affine functions of the same divergent scalar `x` with uniform
 * coefficients:
 *
 *   bcsel(u_cond, x, (x + u_b) * u_a)  ->  (x + k_add) * k_mul
 *   bcsel(u_cond, x, x * u_a + u_b)    ->  ffma(x, k_mul, k_add) / imad
 *   bcsel(u_cond, x, u_b - x)          ->  ffma(x, k_mul, k_add) / imad
 *   bcsel(u_cond, x, x * u_a)          ->  fmul/imul(x, k_mul)
 *   bcsel(u_cond, x, x + u_b)          ->  fadd/iadd(x, k_add)
 *
 * where k_mul and k_add are uniform expressions (selected by u_cond) that
 * agx_nir_opt_preamble() hoists into the constant program (0 main ALU, 0 GPRs).
 * For floats, an arm without an addend contributes -0.0, the IEEE additive
 * identity: x + -0.0 == x for every non-NaN x, including -0.0.
 *
 * An arm that is x itself has no float instruction whose relaxed controls
 * permit changing its bits, and x need not be a float at all. The replacement
 * still runs x through an fadd, fmul or ffma on that arm, which may quiet or
 * canonicalize a NaN and flush a denormal. Such a float select is folded only
 * when every use provably cannot observe that (identity_arm_uses_are_relaxed_fp)
 * or when x is an integer conversion, whose values the identity op returns bit
 * for bit (identity_arm_is_exact_int_to_float).
 *
 * Keep a float scale outside an addition. Distributing it rounds the scaled
 * bias independently, so even exact cancellation can leave a nonzero residual.
 * For integers in Z / 2^B Z (16- and 32-bit modular arithmetic), multiplication
 * distributes over addition bit-exactly, so `(x +/- u_b) * u_a` normalizes to
 * `x * u_a +/- (u_b * u_a)` with zero rounding or NaN/denormal hazards.
 *
 * Also factor shared-bias negated step chains in the same basic block:
 *
 *   (bias - (z + dz))                  ->  (bias - z) - dz
 *   (bias - (dz * k + z))              ->  ffma(-dz, k, bias - z)
 *
 * when (bias - z) is already computed in the same block and the intermediate
 * step is single-use.
 */

struct affine_form {
   nir_scalar base;
   nir_scalar mul;        /* def == NULL means implicit +1.0 (or -1.0 if neg_base) */
   nir_scalar add;        /* def == NULL means implicit -0.0 */
   nir_def *pre_add;      /* inner fadd for (base + add) * mul */
   bool neg_base;         /* mul is implicit -1.0 (from fadd(u, fneg(x))) */
   unsigned ops;          /* number of divergent ALU ops matched */
   nir_def *single_use_def; /* outer divergent ALU def, if any */
};

struct int_affine_form {
   nir_scalar base;
   nir_scalar mul;        /* def == NULL means constant `mul_const` */
   int64_t mul_const;     /* positive scale when mul.def == NULL (default 1) */
   bool mul_neg;          /* negate mul */
   nir_scalar add;        /* def == NULL means constant 0 */
   bool add_neg;          /* negate add */
   bool add_pre_mul;      /* scale add by un-negated mul: (x +/- add) * mul */
   unsigned ops;          /* number of divergent ALU ops matched */
   nir_def *outer_def;    /* outer divergent ALU def, if any */
   nir_def *inner_def;    /* inner divergent ALU def when ops == 2 */
};

/* Check whether `def` can be hoisted into @preamble by nir_opt_preamble().
 * Rejects loop-variant uniform values (phis) and non-hoistable uniform ops
 * (workgroup_id, workgroup_size, subgroup ops, writable memory) so new
 * coefficient expressions always hoist out of the main shader body. */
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
      switch (intr->intrinsic) {
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_bindless_image_size: {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         ok = true;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!is_preamble_movable(intr->src[i].ssa, cache, depth - 1)) {
               ok = false;
               break;
            }
         }
         break;
      }
      default:
         ok = false;
         break;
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

static bool
scalar_is_preamble(nir_scalar s, unsigned bit_size, struct hash_table *cache)
{
   return s.def && s.def->bit_size == bit_size &&
          is_preamble_movable(s.def, cache, 16);
}

static bool
scalar_is_main(nir_scalar s, unsigned bit_size, struct hash_table *cache)
{
   return s.def && s.def->bit_size == bit_size &&
          !is_preamble_movable(s.def, cache, 16);
}

static bool
scalar_bits_equal(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   if (nir_scalar_equal(a, b))
      return true;
   return nir_scalar_is_const(a) && nir_scalar_is_const(b) &&
          a.def->bit_size == b.def->bit_size &&
          nir_scalar_as_uint(a) == nir_scalar_as_uint(b);
}

static bool
def_has_single_alu_use(const nir_def *def)
{
   return list_is_singular(&def->uses);
}

static unsigned
collect_affine_forms(nir_scalar raw, unsigned bit_size,
                     struct affine_form out[4], struct hash_table *cache)
{
   unsigned n = 0;
   nir_scalar s = nir_scalar_chase_movs(raw);
   if (!scalar_is_main(s, bit_size, cache))
      return 0;

   /* Depth 0: identity x. No instruction on this arm licenses a change to x,
    * so try_fold_uniform_affine_bcsel() pairs it only under the proofs at
    * identity_arm_uses_are_relaxed_fp() and identity_arm_is_exact_int_to_float().
    */
   out[n++] = (struct affine_form){
      .base = s,
      .ops = 0,
   };

   if (!nir_scalar_is_alu(s))
      return n;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->fp_math_ctrl != nir_fp_fast_math)
      return n;

   if (alu->op == nir_op_fadd) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      if (scalar_is_main(s0, bit_size, cache) &&
          scalar_is_preamble(s1, bit_size, cache)) {
         d = s0;
         u = s1;
      } else if (scalar_is_main(s1, bit_size, cache) &&
                 scalar_is_preamble(s0, bit_size, cache)) {
         d = s1;
         u = s0;
      }
      if (d.def) {
         out[n++] = (struct affine_form){
            .base = d,
            .add = u,
            .ops = 1,
            .single_use_def = &alu->def,
         };
         /* Depth 2: fadd(fneg(x), u_b) -> ffma(x, -1.0, u_b) */
         if (nir_scalar_is_alu(d) && nir_scalar_alu_op(d) == nir_op_fneg) {
            nir_scalar x =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
            if (scalar_is_main(x, bit_size, cache)) {
               out[n++] = (struct affine_form){
                  .base = x,
                  .neg_base = true,
                  .add = u,
                  .ops = 1,
                  .single_use_def = &alu->def,
               };
            }
         } else if (nir_scalar_is_alu(d)) {
            /* Depth 2: fadd(fmul(x, u_a), u_b) */
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->fp_math_ctrl == nir_fp_fast_math &&
                inner->op == nir_op_fmul) {
               nir_scalar m0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar m1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main(m0, bit_size, cache) &&
                   scalar_is_preamble(m1, bit_size, cache)) {
                  out[n++] = (struct affine_form){
                     .base = m0,
                     .mul = m1,
                     .add = u,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               } else if (scalar_is_main(m1, bit_size, cache) &&
                          scalar_is_preamble(m0, bit_size, cache)) {
                  out[n++] = (struct affine_form){
                     .base = m1,
                     .mul = m0,
                     .add = u,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               }
            }
         }
      }
   } else if (alu->op == nir_op_fmul) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      if (scalar_is_main(s0, bit_size, cache) &&
          scalar_is_preamble(s1, bit_size, cache)) {
         d = s0;
         u = s1;
      } else if (scalar_is_main(s1, bit_size, cache) &&
                 scalar_is_preamble(s0, bit_size, cache)) {
         d = s1;
         u = s0;
      }
      if (d.def) {
         out[n++] = (struct affine_form){
            .base = d,
            .mul = u,
            .ops = 1,
            .single_use_def = &alu->def,
         };
         /* Depth 2: fmul(fadd(x, u_b), u_a) */
         if (nir_scalar_is_alu(d)) {
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->fp_math_ctrl == nir_fp_fast_math &&
                inner->op == nir_op_fadd) {
               nir_scalar a0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar a1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main(a0, bit_size, cache) &&
                   scalar_is_preamble(a1, bit_size, cache)) {
                  out[n++] = (struct affine_form){
                     .base = a0,
                     .mul = u,
                     .add = a1,
                     .pre_add = d.def,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               } else if (scalar_is_main(a1, bit_size, cache) &&
                          scalar_is_preamble(a0, bit_size, cache)) {
                  out[n++] = (struct affine_form){
                     .base = a1,
                     .mul = u,
                     .add = a0,
                     .pre_add = d.def,
                     .ops = 2,
                     .single_use_def = &alu->def,
                  };
               }
            }
         }
      }
   } else if (alu->op == nir_op_ffma) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar s2 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (scalar_is_preamble(s2, bit_size, cache)) {
         if (scalar_is_main(s0, bit_size, cache) &&
             scalar_is_preamble(s1, bit_size, cache)) {
            out[n++] = (struct affine_form){
               .base = s0,
               .mul = s1,
               .add = s2,
               .ops = 1,
               .single_use_def = &alu->def,
            };
         } else if (scalar_is_main(s1, bit_size, cache) &&
                    scalar_is_preamble(s0, bit_size, cache)) {
            out[n++] = (struct affine_form){
               .base = s1,
               .mul = s0,
               .add = s2,
               .ops = 1,
               .single_use_def = &alu->def,
            };
         }
      }
   }

   return n;
}

static nir_def *
emit_uniform_scalar(nir_builder *b, nir_scalar s, double fallback,
                    unsigned bit_size)
{
   if (!s.def) {
      nir_def *c = nir_imm_floatN_t(b, fallback, bit_size);
      c->divergent = false;
      return c;
   }
   nir_def *d = nir_mov_scalar(b, s);
   d->divergent = false;
   return d;
}

static bool
is_const_float_one(nir_def *def, unsigned bit_size)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_const(s))
      return false;
   uint64_t one_bits = bit_size == 16 ? 0x3c00u : 0x3f800000u;
   return nir_scalar_as_uint(s) == one_bits;
}

static bool
is_const_float_zero(nir_def *def, unsigned bit_size)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_const(s))
      return false;
   uint64_t mag_mask = bit_size == 16 ? 0x7fffu : 0x7fffffffu;
   return (nir_scalar_as_uint(s) & mag_mask) == 0;
}

/* Count only directly consumed operations. A move skipped by the matcher
 * may itself have other uses, keeping the original arithmetic live.
 */
static unsigned
dead_arm_ops(const struct affine_form *arm, nir_def *src)
{
   if (arm->single_use_def != src || !def_has_single_alu_use(src))
      return 0;

   if (!arm->pre_add || !def_has_single_alu_use(arm->pre_add))
      return 1;

   nir_alu_instr *mul = nir_def_as_alu(src);
   return 1 + (mul->src[0].src.ssa == arm->pre_add ||
               mul->src[1].src.ssa == arm->pre_add);
}

/* Whether every use of `def`, through moves, vecs and the data sources of
 * selects, is a source of fadd, fmul or ffma with no float controls set. Such a
 * user's own controls already let it treat a zero input as either sign and
 * leave its result undefined for an Inf or NaN input. These ops may flush
 * denormal operands unless the shader preserves denormals, and under
 * preservation x + -0.0, x * 1.0 and fma(x, 1.0, -0.0) return a denormal x
 * unchanged. So a user cannot tell x from the identity op applied to x, and the
 * replacement can keep relaxed controls itself.
 *
 * Anything else may observe the raw bits and fails: stores, other intrinsics,
 * texture sources, phis, if conditions, integer ops, conversions, comparisons,
 * and float ops that pass bits through rather than round (fneg, fabs, fmin...).
 */
static bool
identity_arm_uses_are_relaxed_fp(nir_def *def, unsigned depth)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *user = nir_src_use_instr(src);
      if (user->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(user);
      unsigned index = (nir_alu_src *)container_of(src, nir_alu_src, src) -
                       alu->src;

      switch (alu->op) {
      case nir_op_fadd:
      case nir_op_fmul:
      case nir_op_ffma:
         if (alu->fp_math_ctrl != nir_fp_fast_math)
            return false;
         break;
      case nir_op_bcsel:
         if (index == 0)
            return false;
         FALLTHROUGH;
      default:
         if (alu->op != nir_op_bcsel && !nir_op_is_vec_or_mov(alu->op))
            return false;
         if (depth == 0 || !identity_arm_uses_are_relaxed_fp(&alu->def,
                                                              depth - 1))
            return false;
         break;
      }
   }

   return true;
}

/* Whether x is u2f32/i2f32 (or u2f16/i2f16 for fp16). Every value they produce
 * is not NaN and not denormal: zero or at least 1.0 in magnitude, for any
 * source size. The identity op on such an x, x + -0.0, x * 1.0 or
 * fma(x, 1.0, -0.0), returns x bit for bit, including either sign of zero (and
 * Inf for fp16). The replacement must then not relax its own result, so it is
 * built with signed zeros preserved and exact (plus preserve_inf for fp16).
 */
static bool
identity_arm_is_exact_int_to_float(nir_scalar x, unsigned bit_size)
{
   if (!nir_scalar_is_alu(x))
      return false;

   nir_op op = nir_scalar_alu_op(x);
   if (bit_size == 16)
      return op == nir_op_u2f16 || op == nir_op_i2f16;
   return op == nir_op_u2f32 || op == nir_op_i2f32;
}

static bool
try_fold_uniform_float_affine_bcsel(nir_builder *b, nir_alu_instr *sel,
                                    nir_scalar cond, struct hash_table *cache)
{
   const unsigned bit_size = sel->def.bit_size;
   nir_scalar t_sc =
      nir_get_scalar(sel->src[1].src.ssa, sel->src[1].swizzle[0]);
   nir_scalar f_sc =
      nir_get_scalar(sel->src[2].src.ssa, sel->src[2].swizzle[0]);

   struct affine_form tf[4], ff[4];
   unsigned nt = collect_affine_forms(t_sc, bit_size, tf, cache);
   unsigned nf = collect_affine_forms(f_sc, bit_size, ff, cache);
   if (!nt || !nf)
      return false;

   int best_ti = -1, best_fi = -1;
   unsigned best_ops = 0;
   for (unsigned ti = 0; ti < nt; ++ti) {
      for (unsigned fi = 0; fi < nf; ++fi) {
         if (!nir_scalar_equal(tf[ti].base, ff[fi].base))
            continue;
         unsigned ops = tf[ti].ops + ff[fi].ops;
         if (ops > best_ops) {
            best_ops = ops;
            best_ti = (int)ti;
            best_fi = (int)fi;
         }
      }
   }
   if (best_ti < 0 || best_ops == 0)
      return false;

   const struct affine_form *ft = &tf[best_ti];
   const struct affine_form *ff_sel = &ff[best_fi];

   /* An identity, a lone add or a lone multiply fits either order. A
    * multiply with a following bias cannot share an add-first sequence.
    */
   bool add_first = ft->pre_add || ff_sel->pre_add;
   if (add_first && ((!ft->pre_add && (ft->mul.def || ft->neg_base) && ft->add.def) ||
                     (!ff_sel->pre_add && (ff_sel->mul.def || ff_sel->neg_base) &&
                      ff_sel->add.def)))
      return false;

   /* Removing the select must strictly reduce the divergent ALU count. */
   unsigned dead = dead_arm_ops(ft, t_sc.def) + dead_arm_ops(ff_sel, f_sc.def);
   if (dead < (add_first ? 2 : 1))
      return false;

   /* An identity arm needs one of the two proofs. Decide before emitting
    * anything so a rejected select is left untouched. */
   uint32_t res_fp_math_ctrl = nir_fp_fast_math;
   if (ft->ops == 0 || ff_sel->ops == 0) {
      if (identity_arm_uses_are_relaxed_fp(&sel->def, 8)) {
         /* Keep relaxed controls: later folds rely on them. */
      } else if (identity_arm_is_exact_int_to_float(ft->base, bit_size)) {
         /* Selecting one channel of a uniform vector for a lone exact
          * add increased native instruction counts on AGX3C. Keep scalar
          * biases and scaled arms eligible.
          */
         const struct affine_form *arm = ft->ops ? ft : ff_sel;
         if (!arm->mul.def && !arm->neg_base && arm->add.def &&
             arm->add.def->num_components > 1)
            return false;

         res_fp_math_ctrl = nir_fp_preserve_signed_zero | nir_fp_exact;
         if (bit_size == 16)
            res_fp_math_ctrl |= nir_fp_preserve_inf;
      } else {
         return false;
      }
   }

   b->cursor = nir_before_instr(&sel->instr);

   nir_def *cond_def = nir_mov_scalar(b, cond);
   cond_def->divergent = false;
   _mesa_hash_table_insert(cache, cond_def, (void *)(uintptr_t)1);

   nir_def *a_t =
      emit_uniform_scalar(b, ft->mul, ft->neg_base ? -1.0 : 1.0, bit_size);
   nir_def *a_f = emit_uniform_scalar(b, ff_sel->mul,
                                      ff_sel->neg_base ? -1.0 : 1.0, bit_size);
   nir_def *b_t = emit_uniform_scalar(b, ft->add, -0.0, bit_size);
   nir_def *b_f = emit_uniform_scalar(b, ff_sel->add, -0.0, bit_size);
   _mesa_hash_table_insert(cache, a_t, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, a_f, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, b_t, (void *)(uintptr_t)1);
   _mesa_hash_table_insert(cache, b_f, (void *)(uintptr_t)1);

   nir_def *k_mul;
   if (scalar_bits_equal(nir_get_scalar(a_t, 0), nir_get_scalar(a_f, 0))) {
      k_mul = a_t;
   } else {
      k_mul = nir_bcsel(b, cond_def, a_t, a_f);
      k_mul->divergent = false;
      _mesa_hash_table_insert(cache, k_mul, (void *)(uintptr_t)1);
   }

   nir_def *k_add;
   if (scalar_bits_equal(nir_get_scalar(b_t, 0), nir_get_scalar(b_f, 0))) {
      k_add = b_t;
   } else {
      k_add = nir_bcsel(b, cond_def, b_t, b_f);
      k_add->divergent = false;
      _mesa_hash_table_insert(cache, k_add, (void *)(uintptr_t)1);
   }

   nir_def *x = nir_mov_scalar(b, ft->base);
   _mesa_hash_table_insert(cache, x, (void *)(uintptr_t)0);

   /* Dropping a +0.0 addend changes -0.0 results, which only two relaxed
    * arithmetic arms permit; an identity arm contributes -0.0. */
   uint32_t saved_fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = res_fp_math_ctrl;
   nir_def *res;
   if (is_const_float_one(k_mul, bit_size)) {
      res = nir_fadd(b, x, k_add);
   } else if (is_const_float_zero(k_add, bit_size)) {
      res = nir_fmul(b, x, k_mul);
   } else if (add_first) {
      nir_def *sum = nir_fadd(b, x, k_add);
      sum->divergent = sel->def.divergent;
      res = nir_fmul(b, sum, k_mul);
   } else {
      res = nir_ffma(b, x, k_mul, k_add);
   }
   b->fp_math_ctrl = saved_fp_math_ctrl;
   res->divergent = sel->def.divergent;
   _mesa_hash_table_insert(cache, res, (void *)(uintptr_t)0);

   nir_def_replace(&sel->def, res);
   return true;
}

static unsigned
collect_int_affine_forms(nir_scalar raw, unsigned bit_size,
                         struct int_affine_form out[4],
                         struct hash_table *cache)
{
   unsigned n = 0;
   nir_scalar s = nir_scalar_chase_movs(raw);
   if (!scalar_is_main(s, bit_size, cache))
      return 0;

   out[n++] = (struct int_affine_form){
      .base = s,
      .mul_const = 1,
      .ops = 0,
   };

   if (!nir_scalar_is_alu(s))
      return n;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op == nir_op_ineg) {
      nir_scalar d = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (scalar_is_main(d, bit_size, cache)) {
         out[n++] = (struct int_affine_form){
            .base = d,
            .mul_const = 1,
            .mul_neg = true,
            .ops = 1,
            .outer_def = &alu->def,
         };
      }
      return n;
   }

   if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      bool d_neg = false, u_neg = false;

      if (scalar_is_main(s0, bit_size, cache) &&
          scalar_is_preamble(s1, bit_size, cache)) {
         d = s0;
         u = s1;
         u_neg = (alu->op == nir_op_isub);
      } else if (scalar_is_main(s1, bit_size, cache) &&
                 scalar_is_preamble(s0, bit_size, cache)) {
         d = s1;
         u = s0;
         d_neg = (alu->op == nir_op_isub);
      }

      if (d.def) {
         out[n++] = (struct int_affine_form){
            .base = d,
            .mul_const = 1,
            .mul_neg = d_neg,
            .add = u,
            .add_neg = u_neg,
            .ops = 1,
            .outer_def = &alu->def,
         };

         if (nir_scalar_is_alu(d)) {
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->op == nir_op_ineg) {
               nir_scalar x =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               if (scalar_is_main(x, bit_size, cache)) {
                  out[n++] = (struct int_affine_form){
                     .base = x,
                     .mul_const = 1,
                     .mul_neg = !d_neg,
                     .add = u,
                     .add_neg = u_neg,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               }
            } else if (inner->op == nir_op_imul || inner->op == nir_op_amul) {
               nir_scalar m0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar m1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main(m0, bit_size, cache) &&
                   scalar_is_preamble(m1, bit_size, cache)) {
                  out[n++] = (struct int_affine_form){
                     .base = m0,
                     .mul = m1,
                     .mul_neg = d_neg,
                     .add = u,
                     .add_neg = u_neg,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               } else if (scalar_is_main(m1, bit_size, cache) &&
                          scalar_is_preamble(m0, bit_size, cache)) {
                  out[n++] = (struct int_affine_form){
                     .base = m1,
                     .mul = m0,
                     .mul_neg = d_neg,
                     .add = u,
                     .add_neg = u_neg,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               }
            } else if (inner->op == nir_op_ishl) {
               nir_scalar x =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar sh =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main(x, bit_size, cache) && nir_scalar_is_const(sh)) {
                  unsigned k =
                     (unsigned)nir_scalar_as_uint(sh) & (bit_size - 1);
                  out[n++] = (struct int_affine_form){
                     .base = x,
                     .mul_const = (int64_t)(UINT64_C(1) << k),
                     .mul_neg = d_neg,
                     .add = u,
                     .add_neg = u_neg,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               }
            }
         }
      }
   } else if (alu->op == nir_op_imul || alu->op == nir_op_amul ||
              alu->op == nir_op_ishl) {
      nir_scalar d = {NULL, 0}, u = {NULL, 0};
      int64_t mul_const = 1;
      bool matched = false;

      if (alu->op == nir_op_ishl) {
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         if (scalar_is_main(s0, bit_size, cache) && nir_scalar_is_const(s1)) {
            unsigned k = (unsigned)nir_scalar_as_uint(s1) & (bit_size - 1);
            d = s0;
            mul_const = (int64_t)(UINT64_C(1) << k);
            matched = true;
         }
      } else {
         nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         if (scalar_is_main(s0, bit_size, cache) &&
             scalar_is_preamble(s1, bit_size, cache)) {
            d = s0;
            u = s1;
            matched = true;
         } else if (scalar_is_main(s1, bit_size, cache) &&
                    scalar_is_preamble(s0, bit_size, cache)) {
            d = s1;
            u = s0;
            matched = true;
         }
      }

      if (matched) {
         out[n++] = (struct int_affine_form){
            .base = d,
            .mul = u,
            .mul_const = mul_const,
            .ops = 1,
            .outer_def = &alu->def,
         };

         /* Depth 2: (x +/- u_b) * u_a == x * u_a +/- u_b * u_a (exact in Z/2^B Z). */
         if (nir_scalar_is_alu(d)) {
            nir_alu_instr *inner = nir_def_as_alu(d.def);
            if (inner->op == nir_op_iadd || inner->op == nir_op_isub) {
               nir_scalar a0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 0));
               nir_scalar a1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(d, 1));
               if (scalar_is_main(a0, bit_size, cache) &&
                   scalar_is_preamble(a1, bit_size, cache)) {
                  out[n++] = (struct int_affine_form){
                     .base = a0,
                     .mul = u,
                     .mul_const = mul_const,
                     .add = a1,
                     .add_neg = (inner->op == nir_op_isub),
                     .add_pre_mul = true,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               } else if (scalar_is_main(a1, bit_size, cache) &&
                          scalar_is_preamble(a0, bit_size, cache)) {
                  out[n++] = (struct int_affine_form){
                     .base = a1,
                     .mul = u,
                     .mul_const = mul_const,
                     .mul_neg = (inner->op == nir_op_isub),
                     .add = a0,
                     .add_pre_mul = true,
                     .ops = 2,
                     .outer_def = &alu->def,
                     .inner_def = d.def,
                  };
               }
            }
         }
      }
   }

   return n;
}

static unsigned
dead_int_arm_ops(const struct int_affine_form *arm, nir_def *src)
{
   if (arm->outer_def != src || !def_has_single_alu_use(src))
      return 0;

   if (!arm->inner_def || !def_has_single_alu_use(arm->inner_def))
      return 1;

   nir_alu_instr *outer = nir_def_as_alu(src);
   unsigned n_inputs = nir_op_infos[outer->op].num_inputs;
   for (unsigned i = 0; i < n_inputs; ++i) {
      if (outer->src[i].src.ssa == arm->inner_def)
         return 2;
   }
   return 1;
}

static void
emit_int_coeff(nir_builder *b, const struct int_affine_form *form,
               unsigned bit_size, struct hash_table *cache,
               nir_def **out_mul, nir_def **out_add)
{
   nir_def *m_pos;
   if (form->mul.def) {
      m_pos = nir_mov_scalar(b, form->mul);
   } else {
      m_pos = nir_imm_intN_t(b, (uint64_t)form->mul_const, bit_size);
   }
   m_pos->divergent = false;
   _mesa_hash_table_insert(cache, m_pos, (void *)(uintptr_t)1);

   nir_def *m = m_pos;
   if (form->mul_neg) {
      m = nir_ineg(b, m_pos);
      m->divergent = false;
      _mesa_hash_table_insert(cache, m, (void *)(uintptr_t)1);
   }

   nir_def *a;
   if (form->add.def) {
      a = nir_mov_scalar(b, form->add);
      a->divergent = false;
      _mesa_hash_table_insert(cache, a, (void *)(uintptr_t)1);
      if (form->add_neg) {
         a = nir_ineg(b, a);
         a->divergent = false;
         _mesa_hash_table_insert(cache, a, (void *)(uintptr_t)1);
      }
      if (form->add_pre_mul) {
         a = nir_imul(b, a, m_pos);
         a->divergent = false;
         _mesa_hash_table_insert(cache, a, (void *)(uintptr_t)1);
      }
   } else {
      a = nir_imm_intN_t(b, 0, bit_size);
      a->divergent = false;
      _mesa_hash_table_insert(cache, a, (void *)(uintptr_t)1);
   }

   *out_mul = m;
   *out_add = a;
}

static bool
is_const_uint_val(nir_def *def, uint64_t *val_out)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_const(s))
      return false;
   *val_out = nir_scalar_as_uint(s);
   return true;
}

static bool
try_fold_uniform_int_affine_bcsel(nir_builder *b, nir_alu_instr *sel,
                                  nir_scalar cond, struct hash_table *cache)
{
   const unsigned bit_size = sel->def.bit_size;
   const uint64_t mask = BITFIELD64_MASK(bit_size);
   nir_scalar t_sc =
      nir_get_scalar(sel->src[1].src.ssa, sel->src[1].swizzle[0]);
   nir_scalar f_sc =
      nir_get_scalar(sel->src[2].src.ssa, sel->src[2].swizzle[0]);
   if (nir_scalar_equal(t_sc, f_sc))
      return false;

   struct int_affine_form tf[4], ff[4];
   unsigned nt = collect_int_affine_forms(t_sc, bit_size, tf, cache);
   unsigned nf = collect_int_affine_forms(f_sc, bit_size, ff, cache);
   if (!nt || !nf)
      return false;

   int best_ti = -1, best_fi = -1;
   unsigned best_ops = 0;
   for (unsigned ti = 0; ti < nt; ++ti) {
      for (unsigned fi = 0; fi < nf; ++fi) {
         if (!nir_scalar_equal(tf[ti].base, ff[fi].base))
            continue;
         unsigned ops = tf[ti].ops + ff[fi].ops;
         if (ops > best_ops) {
            best_ops = ops;
            best_ti = (int)ti;
            best_fi = (int)fi;
         }
      }
   }
   if (best_ti < 0 || best_ops == 0)
      return false;

   const struct int_affine_form *ft = &tf[best_ti];
   const struct int_affine_form *ff_sel = &ff[best_fi];

   unsigned dead =
      dead_int_arm_ops(ft, t_sc.def) + dead_int_arm_ops(ff_sel, f_sc.def);
   if (dead < 1)
      return false;

   b->cursor = nir_before_instr(&sel->instr);

   nir_def *cond_def = nir_mov_scalar(b, cond);
   cond_def->divergent = false;
   _mesa_hash_table_insert(cache, cond_def, (void *)(uintptr_t)1);

   nir_def *m_t, *a_t, *m_f, *a_f;
   emit_int_coeff(b, ft, bit_size, cache, &m_t, &a_t);
   emit_int_coeff(b, ff_sel, bit_size, cache, &m_f, &a_f);

   nir_def *k_mul;
   if (scalar_bits_equal(nir_get_scalar(m_t, 0), nir_get_scalar(m_f, 0))) {
      k_mul = m_t;
   } else {
      k_mul = nir_bcsel(b, cond_def, m_t, m_f);
      k_mul->divergent = false;
      _mesa_hash_table_insert(cache, k_mul, (void *)(uintptr_t)1);
   }

   nir_def *k_add;
   if (scalar_bits_equal(nir_get_scalar(a_t, 0), nir_get_scalar(a_f, 0))) {
      k_add = a_t;
   } else {
      k_add = nir_bcsel(b, cond_def, a_t, a_f);
      k_add->divergent = false;
      _mesa_hash_table_insert(cache, k_add, (void *)(uintptr_t)1);
   }

   nir_def *x = nir_mov_scalar(b, ft->base);
   _mesa_hash_table_insert(cache, x, (void *)(uintptr_t)0);

   uint64_t mul_c = 0, add_c = 0;
   const bool mul_is_const = is_const_uint_val(k_mul, &mul_c);
   const bool add_is_zero = is_const_uint_val(k_add, &add_c) && (add_c & mask) == 0;

   nir_def *res;
   if (mul_is_const && (mul_c & mask) == 0) {
      res = k_add;
   } else if (mul_is_const && (mul_c & mask) == 1) {
      res = add_is_zero ? x : nir_iadd(b, x, k_add);
   } else if (mul_is_const && (mul_c & mask) == mask) {
      res = add_is_zero ? nir_ineg(b, x) : nir_isub(b, k_add, x);
   } else {
      nir_def *scaled;
      if (mul_is_const && util_is_power_of_two_nonzero64(mul_c & mask)) {
         unsigned sh = (unsigned)(ffsll((long long)(mul_c & mask)) - 1);
         scaled = nir_ishl_imm(b, x, sh);
      } else {
         scaled = nir_imul(b, x, k_mul);
      }
      scaled->divergent = sel->def.divergent;
      res = add_is_zero ? scaled : nir_iadd(b, scaled, k_add);
   }
   res->divergent = sel->def.divergent;
   _mesa_hash_table_insert(cache, res, (void *)(uintptr_t)0);

   nir_def_replace(&sel->def, res);
   return true;
}

static bool
try_fold_uniform_affine_bcsel(nir_builder *b, nir_alu_instr *sel,
                              struct hash_table **cache_ptr)
{
   if (sel->op != nir_op_bcsel || sel->def.num_components != 1 ||
       (sel->def.bit_size != 16 && sel->def.bit_size != 32))
      return false;

   if (!*cache_ptr)
      *cache_ptr = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *cache = *cache_ptr;

   nir_scalar cond = nir_scalar_chase_movs(nir_get_scalar(
      sel->src[0].src.ssa, sel->src[0].swizzle[0]));
   if (!cond.def || !is_preamble_movable(cond.def, cache, 16))
      return false;

   if (try_fold_uniform_float_affine_bcsel(b, sel, cond, cache))
      return true;

   return try_fold_uniform_int_affine_bcsel(b, sel, cond, cache);
}

struct bias_sub_entry {
   nir_scalar bias;
   nir_scalar z;
   nir_def *diff; /* fadd(bias, fneg(z)) */
};

static bool
match_fneg_scalar(nir_scalar s, nir_scalar *inner_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op != nir_op_fneg || alu->fp_math_ctrl != nir_fp_fast_math)
      return false;
   *inner_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   return true;
}

static bool
try_factor_shared_bias_sub(nir_builder *b, nir_alu_instr *add,
                           struct bias_sub_entry *entries, unsigned *n_entries,
                           unsigned max_entries)
{
   if (add->op != nir_op_fadd || add->fp_math_ctrl != nir_fp_fast_math ||
       (add->def.bit_size != 16 && add->def.bit_size != 32) ||
       add->def.num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(add->src[0].src.ssa, add->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(add->src[1].src.ssa, add->src[1].swizzle[0]));

   nir_scalar bias = {NULL, 0}, neg_src = {NULL, 0}, neg_inner = {NULL, 0};
   if (match_fneg_scalar(s1, &neg_inner)) {
      bias = s0;
      neg_src = s1;
   } else if (match_fneg_scalar(s0, &neg_inner)) {
      bias = s1;
      neg_src = s0;
   } else {
      return false;
   }

   /* Check if neg_inner is single-use fadd(z, dz) or ffma(dz, k, z) where
    * (bias - z) is already computed earlier in this block. */
   if (nir_scalar_is_alu(neg_inner) && def_has_single_alu_use(neg_src.def) &&
       def_has_single_alu_use(neg_inner.def)) {
      nir_alu_instr *step = nir_def_as_alu(neg_inner.def);
      if (step->fp_math_ctrl == nir_fp_fast_math &&
          (step->op == nir_op_fadd || step->op == nir_op_ffma)) {
         for (unsigned i = 0; i < *n_entries; ++i) {
            if (!nir_scalar_equal(entries[i].bias, bias))
               continue;
            if (step->op == nir_op_fadd) {
               nir_scalar a0 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 0));
               nir_scalar a1 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 1));
               nir_scalar dz = {NULL, 0};
               if (nir_scalar_equal(a0, entries[i].z))
                  dz = a1;
               else if (nir_scalar_equal(a1, entries[i].z))
                  dz = a0;
               if (dz.def) {
                  b->cursor = nir_before_instr(&add->instr);
                  nir_def *ndz = nir_fneg(b, nir_mov_scalar(b, dz));
                  nir_def *res = nir_fadd(b, entries[i].diff, ndz);
                  res->divergent = add->def.divergent;
                  nir_def_replace(&add->def, res);
                  return true;
               }
            } else {
               nir_scalar a0 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 0));
               nir_scalar a1 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 1));
               nir_scalar a2 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(neg_inner, 2));
               if (nir_scalar_equal(a2, entries[i].z)) {
                  b->cursor = nir_before_instr(&add->instr);
                  nir_def *ndz = nir_fneg(b, nir_mov_scalar(b, a0));
                  nir_def *res =
                     nir_ffma(b, ndz, nir_mov_scalar(b, a1), entries[i].diff);
                  res->divergent = add->def.divergent;
                  nir_def_replace(&add->def, res);
                  return true;
               }
            }
         }
      }
   }

   if (*n_entries < max_entries) {
      entries[(*n_entries)++] = (struct bias_sub_entry){
         .bias = bias,
         .z = neg_inner,
         .diff = &add->def,
      };
   }
   return false;
}

bool
agx_nir_opt_uniform_affine_bcsel(nir_shader *shader)
{
   struct hash_table *cache = NULL;
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         struct bias_sub_entry subs[16];
         unsigned n_subs = 0;

         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);

            if (try_fold_uniform_affine_bcsel(&b, alu, &cache)) {
               impl_progress = true;
               continue;
            }
            if (try_factor_shared_bias_sub(&b, alu, subs, &n_subs,
                                           ARRAY_SIZE(subs))) {
               impl_progress = true;
               continue;
            }
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   if (cache)
      _mesa_hash_table_destroy(cache, NULL);
   return progress;
}
