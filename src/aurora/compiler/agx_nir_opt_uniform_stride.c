/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Rows of a 2D array read at (row + c, col + d) (an unrolled loop's rows,
 * a 2D stencil's neighbours, a bilinear fetch, a GEMM tile's rows) address
 * (x + c) * stride + (y + d) with iadd(imul(iadd(x, #c), s), y [+ #d]) after
 * agx_nir_lower_address, which later fuses into an add and a multiply-add per
 * row. When the stride s is uniform, rewrite the group as
 *
 *    (x * s + y) + (c * s + d)
 *
 * The base (x * s + y) is computed once per group (or reused directly when
 * row c == 0 already exists), and (c * s + d) is uniform and moves into the
 * preamble (with c == 1, d == 0 reusing s directly), so every tap costs one
 * add. Exact: both sides are the same 32-bit modular sum. Run before the
 * preamble is formed.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

#define MAX_BLOCK_ROWS 128

struct row {
   nir_alu_instr *add;    /* iadd(imul(x [+ #c], s), y_base [+ #d]) */
   nir_def *mul;          /* imul result def */
   nir_scalar x, s;
   nir_scalar y_raw;      /* original y operand of add */
   nir_scalar y_base;     /* y0 if y_raw == iadd(y0, #d), else y_raw */
   uint32_t c;            /* row offset (0 for bare x * s) */
   uint32_t d;            /* col offset (0 if y_raw is not iadd(y0, #d)) */
};

static unsigned
count_def_uses(nir_def *def)
{
   unsigned count = 0;
   nir_foreach_use_including_if(use, def) {
      (void)use;
      ++count;
   }
   return count;
}

static bool
match_add_const(nir_scalar val, nir_scalar *base_out, uint32_t *c_out)
{
   if (!nir_scalar_is_alu(val) || nir_scalar_alu_op(val) != nir_op_iadd ||
       val.def->bit_size != 32 || val.def->num_components != 1)
      return false;

   for (unsigned k = 0; k < 2; ++k) {
      nir_scalar cc = nir_scalar_chase_alu_src(val, k);
      nir_scalar xx = nir_scalar_chase_alu_src(val, 1 - k);
      if (nir_scalar_is_const(cc) && nir_scalar_as_uint(cc) != 0) {
         *base_out = xx;
         *c_out = (uint32_t)nir_scalar_as_uint(cc);
         return true;
      }
   }
   return false;
}

/* Match imul(iadd(x, #c), s) or imul(x, s) with s uniform and x divergent. */
static bool
match_row_mul(nir_scalar mul, nir_scalar *x, nir_scalar *stride, uint32_t *c,
              nir_def **mul_out)
{
   if (!nir_scalar_is_alu(mul) || nir_scalar_alu_op(mul) != nir_op_imul ||
       mul.def->bit_size != 32 || mul.def->num_components != 1)
      return false;
   nir_alu_instr *mul_alu = nir_def_as_alu(mul.def);

   /* Prefer shifted form imul(iadd(x, #c), s) over bare imul(x, s). */
   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar sum = nir_scalar_chase_alu_src(mul, m);
      nir_scalar s = nir_scalar_chase_alu_src(mul, 1 - m);
      if (nir_src_is_divergent(&mul_alu->src[1 - m].src))
         continue;
      nir_scalar xx;
      uint32_t cc = 0;
      if (match_add_const(sum, &xx, &cc) && xx.def->divergent) {
         *x = xx;
         *stride = s;
         *c = cc;
         *mul_out = mul.def;
         return true;
      }
   }

   for (unsigned m = 0; m < 2; ++m) {
      nir_scalar xx = nir_scalar_chase_alu_src(mul, m);
      nir_scalar s = nir_scalar_chase_alu_src(mul, 1 - m);
      if (!nir_src_is_divergent(&mul_alu->src[1 - m].src) &&
          nir_src_is_divergent(&mul_alu->src[m].src)) {
         *x = xx;
         *stride = s;
         *c = 0;
         *mul_out = mul.def;
         return true;
      }
   }

   return false;
}

/* The row this add is, from the IR as it is now. */
static bool
match_add(nir_alu_instr *alu, struct row *r)
{
   if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_scalar def = nir_get_scalar(&alu->def, 0);
   for (unsigned m = 0; m < 2; ++m) {
      if (match_row_mul(nir_scalar_chase_alu_src(def, m), &r->x, &r->s, &r->c,
                        &r->mul)) {
         nir_scalar y_raw = nir_scalar_chase_alu_src(def, 1 - m);
         if (y_raw.def == r->mul)
            continue;
         r->add = alu;
         r->y_raw = y_raw;
         if (!match_add_const(y_raw, &r->y_base, &r->d)) {
            r->y_base = y_raw;
            r->d = 0;
         }
         return true;
      }
   }
   return false;
}

static bool
same_scalar(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

/* Rows/taps of one array in one block: iadd(imul(x [+ #c], s), y [+ #d]) with
 * the same (x, s, y). Rewrites when at least 1 shifted imul dies alongside an
 * existing base row (c == 0, d == 0) or at least 2 shifted imuls die together. */
static bool
opt_block(nir_builder *b, nir_block *block, struct util_dynarray *rows)
{
   util_dynarray_clear(rows);
   nir_foreach_instr(instr, block) {
      struct row r;
      /* Bounded per block: grouping below is quadratic. */
      if (instr->type == nir_instr_type_alu &&
          util_dynarray_num_elements(rows, struct row) < MAX_BLOCK_ROWS &&
          match_add(nir_instr_as_alu(instr), &r))
         util_dynarray_append(rows, r);
   }

   const unsigned n = util_dynarray_num_elements(rows, struct row);
   if (n < 2)
      return false;
   struct row *r = rows->data;
   bool progress = false;
   for (unsigned i = 0; i < n; ++i) {
      if (!r[i].add)
         continue;
      /* A rewritten group replaced its rows' results, which a later row may
       * use as its x or y: read every remaining row from the IR again. */
      for (unsigned j = i; j < n; ++j) {
         if (r[j].add && !match_add(r[j].add, &r[j]))
            r[j].add = NULL;
      }
      if (!r[i].add)
         continue;

      bool cand[MAX_BLOCK_ROWS] = {false};
      bool all_same_d = true;
      for (unsigned j = i; j < n; ++j) {
         if (r[j].add && same_scalar(r[i].x, r[j].x) &&
             same_scalar(r[i].s, r[j].s) &&
             same_scalar(r[i].y_base, r[j].y_base)) {
            cand[j] = true;
            if (r[j].d != r[i].d)
               all_same_d = false;
         }
      }

      /* Include a shifted row (c != 0) only when every use of its imul is
       * inside this group so the imul actually becomes dead. */
      bool in_group[MAX_BLOCK_ROWS] = {false};
      int existing_base_idx = -1;
      unsigned eliminated_muls = 0;
      for (unsigned j = i; j < n; ++j) {
         if (!cand[j])
            continue;
         if (r[j].c == 0) {
            in_group[j] = true;
            const uint32_t eff_d = all_same_d ? 0u : r[j].d;
            if (eff_d == 0 && existing_base_idx < 0)
               existing_base_idx = (int)j;
            continue;
         }

         unsigned mul_uses_in_group = 0;
         bool first_for_mul = true;
         for (unsigned k = i; k < n; ++k) {
            if (!cand[k] || r[k].mul != r[j].mul)
               continue;
            if (k < j)
               first_for_mul = false;
            ++mul_uses_in_group;
         }
         if (mul_uses_in_group == count_def_uses(r[j].mul)) {
            in_group[j] = true;
            if (first_for_mul)
               ++eliminated_muls;
         }
      }

      const unsigned min_muls = existing_base_idx >= 0 ? 1u : 2u;
      if (eliminated_muls < min_muls)
         continue;

      unsigned first_idx = n;
      for (unsigned j = i; j < n; ++j) {
         if (in_group[j]) {
            first_idx = j;
            break;
         }
      }
      assert(first_idx < n);

      nir_scalar base_y = all_same_d ? r[i].y_raw : r[i].y_base;
      nir_def *base;
      if (existing_base_idx == (int)first_idx) {
         base = &r[first_idx].add->def;
      } else {
         b->cursor = nir_before_instr(&r[first_idx].add->instr);
         nir_def *s_def = nir_mov_scalar(b, r[i].s);
         s_def->divergent = false;
         nir_def *x_def = nir_mov_scalar(b, r[i].x);
         x_def->divergent = true;
         nir_def *mul_base = nir_imul(b, x_def, s_def);
         mul_base->divergent = true;
         base = nir_iadd(b, mul_base, nir_mov_scalar(b, base_y));
         base->divergent = true;
      }

      for (unsigned j = n; j-- > i;) {
         if (!in_group[j])
            continue;
         if ((int)j == existing_base_idx && existing_base_idx == (int)first_idx) {
            r[j].add = NULL;
            continue;
         }

         const uint32_t c = r[j].c;
         const uint32_t d = all_same_d ? 0u : r[j].d;
         b->cursor = nir_before_instr(&r[j].add->instr);

         nir_def *rep;
         if (c == 0 && d == 0) {
            rep = base;
         } else if (c == 0) {
            rep = nir_iadd_imm(b, base, d);
            rep->divergent = true;
         } else {
            nir_def *s_def = nir_mov_scalar(b, r[i].s);
            s_def->divergent = false;
            nir_def *off =
               c == 1u ? s_def : nir_imul(b, nir_imm_int(b, c), s_def);
            off->divergent = false;
            if (d != 0) {
               off = nir_iadd_imm(b, off, d);
               off->divergent = false;
            }
            rep = nir_iadd(b, base, off);
            rep->divergent = true;
         }

         nir_def_replace(&r[j].add->def, rep);
         r[j].add = NULL;
      }
      progress = true;
   }
   return progress;
}

static bool
scalar_is_i32_imul(nir_scalar s)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_imul &&
          s.def->bit_size == 32 && s.def->num_components == 1;
}

static bool
impl_has_uniform_stride_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
             alu->def.num_components != 1)
            continue;
         nir_scalar def = nir_get_scalar(&alu->def, 0);
         if (scalar_is_i32_imul(nir_scalar_chase_alu_src(def, 0)) ||
             scalar_is_i32_imul(nir_scalar_chase_alu_src(def, 1))) {
            if (++count >= 2)
               return true;
         }
      }
   }
   return false;
}

bool
agx_nir_opt_uniform_stride(nir_shader *shader)
{
   bool any = false;
   const nir_divergence_options div_opts =
      shader->options ? shader->options->divergence_analysis_options : 0;
   struct util_dynarray rows = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_uniform_stride_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      if (!(impl->valid_metadata & nir_metadata_divergence))
         nir_divergence_analysis_impl(impl, div_opts);

      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl)
         progress |= opt_block(&b, block, &rows);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   util_dynarray_fini(&rows);
   return any;
}
