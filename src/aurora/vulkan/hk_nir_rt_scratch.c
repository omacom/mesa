/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Partial scratch-to-SSA promotion for Borealis ray-tracing megakernels.
 *
 * Per-stage lowering places payloads, hit attributes, and any surviving local
 * arrays into one flat scratch buffer. When a shader has even one dynamic
 * scratch offset (for example a small local array), nir_lower_scratch_to_var()
 * cannot run on the whole shader, leaving all static-offset RT payload words
 * in thread-private scratch memory.
 *
 * This pass:
 *   1. Splits small constant-only bcsel scratch offsets (<= 4 constant
 *      outcomes) into conditional constant-offset scratch ops; if no indirect
 *      scratch remains, delegates to nir_lower_scratch_to_var() for full
 *      elimination.
 *   2. Computes a sound conservative unsigned byte range for every remaining
 *      dynamic scratch access (failing closed on any possible 32-bit wrap or
 *      unbounded offset), and taints every 4-byte word touched by a dynamic,
 *      sub-32-bit, unaligned, or out-of-bounds access.
 *   3. Promotes every remaining untainted 4-byte word exclusively accessed by
 *      aligned 32-bit/64-bit constant-offset ops to a function_temp variable
 *      and runs SSA promotion + cleanup.
 */

#include "hk_nir_ray_tracing.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include "nir_builder.h"
#include "nir_deref.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"

#define MAX_PROMOTE_SCRATCH_BYTES         (1u << 20)
#define MAX_BCSEL_CONDS                   2u
#define MAX_RANGE_DEPTH                   16u
#define MAX_RANGE_VISITS                  256u
#define MAX_STRIDED_INDICES               8u
#define MAX_SMALL_ARRAY_BCSEL_ELEMS       4u
#define MAX_SMALL_ARRAY_BCSEL_BYTES       64u
#define MAX_SMALL_ARRAY_BCSEL_VAR_LOADS   64u
#define MAX_SMALL_ARRAY_BCSEL_TOTAL_LOADS 512u

DEBUG_GET_ONCE_BOOL_OPTION(hk_m5_rt_scratch_stats,
                           "HK_M5_RT_SCRATCH_STATS", false)

static nir_def *
emit_uindex_bcsel_select(nir_builder *b, nir_def *idx, uint32_t idx_lo,
                         unsigned count, nir_def *const vals[MAX_SMALL_ARRAY_BCSEL_ELEMS])
{
   assert(count >= 1 && count <= MAX_SMALL_ARRAY_BCSEL_ELEMS);
   const unsigned bits = idx->bit_size;
   switch (count) {
   case 1:
      return vals[0];
   case 2:
      return nir_bcsel(b, nir_ieq(b, idx, nir_imm_intN_t(b, idx_lo, bits)),
                       vals[0], vals[1]);
   case 3: {
      nir_def *hi = nir_bcsel(
         b, nir_ieq(b, idx, nir_imm_intN_t(b, idx_lo + 1u, bits)),
         vals[1], vals[2]);
      return nir_bcsel(b, nir_ieq(b, idx, nir_imm_intN_t(b, idx_lo, bits)),
                       vals[0], hi);
   }
   case 4: {
      nir_def *lo = nir_bcsel(
         b, nir_ieq(b, idx, nir_imm_intN_t(b, idx_lo, bits)),
         vals[0], vals[1]);
      nir_def *hi = nir_bcsel(
         b, nir_ieq(b, idx, nir_imm_intN_t(b, idx_lo + 2u, bits)),
         vals[2], vals[3]);
      return nir_bcsel(
         b, nir_ult(b, idx, nir_imm_intN_t(b, idx_lo + 2u, bits)), lo, hi);
   }
   default:
      UNREACHABLE("invalid small array bcsel count");
   }
}

struct small_ro_var_state {
   nir_variable *var;
   bool disqualified;
   unsigned dyn_loads;
   unsigned expanded_loads;
};

static nir_variable *
deref_root_var_through_casts(nir_deref_instr *deref, bool *saw_cast)
{
   while (deref && deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type == nir_deref_type_cast) {
         if (saw_cast)
            *saw_cast = true;
      }
      deref = nir_deref_instr_parent(deref);
   }
   return deref ? deref->var : NULL;
}

static nir_def *
emit_small_ro_load_deref_rec(nir_builder *b, nir_intrinsic_instr *orig,
                             nir_deref_instr *parent,
                             nir_deref_instr **path_step)
{
   for (; *path_step; ++path_step) {
      nir_deref_instr *step = *path_step;
      if (step->deref_type == nir_deref_type_array &&
          !nir_src_is_const(step->arr.index)) {
         const unsigned len = glsl_get_length(parent->type);
         assert(len >= 1 && len <= MAX_SMALL_ARRAY_BCSEL_ELEMS);
         nir_def *vals[MAX_SMALL_ARRAY_BCSEL_ELEMS];
         for (unsigned k = 0; k < len; ++k) {
            nir_deref_instr *elem = nir_build_deref_array_imm(b, parent, k);
            vals[k] = emit_small_ro_load_deref_rec(b, orig, elem,
                                                   path_step + 1);
         }
         return emit_uindex_bcsel_select(b, step->arr.index.ssa, 0, len, vals);
      }
      parent = nir_build_deref_follower(b, parent, step);
   }

   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_deref);
   load->num_components = orig->num_components;
   load->src[0] = nir_src_for_ssa(&parent->def);
   nir_intrinsic_set_access(load, nir_intrinsic_access(orig));
   nir_def_init(&load->instr, &load->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &load->instr);
   return &load->def;
}

bool
hk_nir_lower_small_readonly_temp_arrays(nir_shader *shader,
                                        unsigned *out_expanded)
{
   if (out_expanded)
      *out_expanded = 0;

   if (exec_list_length(&shader->functions) != 1)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *vars_ht = _mesa_pointer_hash_table_create(mem_ctx);
   struct util_dynarray candidates;
   util_dynarray_init(&candidates, mem_ctx);

   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.mode != nir_var_function_temp ||
          var->data.ray_query || var->data.hit_object ||
          glsl_type_is_cmat(var->type))
         continue;
      unsigned size = 0, align = 0;
      glsl_get_natural_size_align_bytes(var->type, &size, &align);
      if (size == 0 || size > MAX_SMALL_ARRAY_BCSEL_BYTES)
         continue;
      struct small_ro_var_state *st =
         rzalloc(mem_ctx, struct small_ro_var_state);
      st->var = var;
      _mesa_hash_table_insert(vars_ht, var, st);
      util_dynarray_append(&candidates, st);
   }

   if (util_dynarray_num_elements(&candidates, struct small_ro_var_state *) == 0) {
      ralloc_free(mem_ctx);
      return false;
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            bool saw_cast = false;
            nir_variable *var = deref_root_var_through_casts(deref, &saw_cast);
            if (!var)
               continue;
            struct hash_entry *he = _mesa_hash_table_search(vars_ht, var);
            if (!he)
               continue;
            struct small_ro_var_state *st = he->data;
            if (st->disqualified)
               continue;
            if (saw_cast ||
                (deref->deref_type != nir_deref_type_var &&
                 deref->deref_type != nir_deref_type_array &&
                 deref->deref_type != nir_deref_type_struct)) {
               st->disqualified = true;
               continue;
            }
            nir_foreach_use_including_if(src, &deref->def) {
               if (nir_src_is_if(src)) {
                  st->disqualified = true;
                  break;
               }
               nir_instr *user = nir_src_use_instr(src);
               if (user->type == nir_instr_type_deref) {
                  nir_deref_instr *child = nir_instr_as_deref(user);
                  if ((child->deref_type != nir_deref_type_array &&
                       child->deref_type != nir_deref_type_struct) ||
                      src != &child->parent) {
                     st->disqualified = true;
                     break;
                  }
               } else if (user->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
                  if ((intr->intrinsic != nir_intrinsic_load_deref &&
                       intr->intrinsic != nir_intrinsic_store_deref) ||
                      src != &intr->src[0] ||
                      (nir_intrinsic_access(intr) &
                       (ACCESS_VOLATILE | ACCESS_COHERENT))) {
                     st->disqualified = true;
                     break;
                  }
               } else {
                  st->disqualified = true;
                  break;
               }
            }
            continue;
         }

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref &&
             intr->intrinsic != nir_intrinsic_store_deref)
            continue;

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref)
            continue;
         bool saw_cast = false;
         nir_variable *var = deref_root_var_through_casts(deref, &saw_cast);
         if (!var)
            continue;
         struct hash_entry *he = _mesa_hash_table_search(vars_ht, var);
         if (!he)
            continue;
         struct small_ro_var_state *st = he->data;
         if (st->disqualified)
            continue;
         if (saw_cast) {
            st->disqualified = true;
            continue;
         }

         if (intr->intrinsic == nir_intrinsic_store_deref) {
            for (nir_deref_instr *d = deref;
                 d && d->deref_type != nir_deref_type_var;
                 d = nir_deref_instr_parent(d)) {
               if (d->deref_type == nir_deref_type_array &&
                   !nir_src_is_const(d->arr.index)) {
                  st->disqualified = true;
                  break;
               }
               if (d->deref_type != nir_deref_type_array &&
                   d->deref_type != nir_deref_type_struct) {
                  st->disqualified = true;
                  break;
               }
            }
         } else {
            uint64_t choices = 1;
            for (nir_deref_instr *d = deref;
                 d && d->deref_type != nir_deref_type_var;
                 d = nir_deref_instr_parent(d)) {
               if (d->deref_type == nir_deref_type_array) {
                  if (!nir_src_is_const(d->arr.index)) {
                     nir_deref_instr *parent = nir_deref_instr_parent(d);
                     if (!parent ||
                         (!glsl_type_is_array_or_matrix(parent->type) &&
                          !glsl_type_is_vector(parent->type))) {
                        st->disqualified = true;
                        break;
                     }
                     unsigned len = glsl_get_length(parent->type);
                     if (len == 0 || len > MAX_SMALL_ARRAY_BCSEL_ELEMS) {
                        st->disqualified = true;
                        break;
                     }
                     choices *= len;
                     if (choices > MAX_SMALL_ARRAY_BCSEL_ELEMS) {
                        st->disqualified = true;
                        break;
                     }
                  }
               } else if (d->deref_type != nir_deref_type_struct) {
                  st->disqualified = true;
                  break;
               }
            }
            if (!st->disqualified && choices > 1) {
               st->dyn_loads++;
               st->expanded_loads += (unsigned)choices;
            }
         }
      }
   }

   unsigned total_expanded_loads = 0;
   bool any_eligible = false;
   util_dynarray_foreach(&candidates, struct small_ro_var_state *, stp) {
      struct small_ro_var_state *st = *stp;
      if (st->disqualified || st->dyn_loads == 0 ||
          st->expanded_loads > MAX_SMALL_ARRAY_BCSEL_VAR_LOADS ||
          total_expanded_loads + st->expanded_loads >
             MAX_SMALL_ARRAY_BCSEL_TOTAL_LOADS) {
         st->disqualified = true;
         continue;
      }
      total_expanded_loads += st->expanded_loads;
      any_eligible = true;
   }

   if (!any_eligible) {
      ralloc_free(mem_ctx);
      return false;
   }

   unsigned expanded_count = 0;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!deref)
            continue;
         nir_variable *var = deref_root_var_through_casts(deref, NULL);
         if (!var)
            continue;
         struct hash_entry *he = _mesa_hash_table_search(vars_ht, var);
         if (!he)
            continue;
         struct small_ro_var_state *st = he->data;
         if (st->disqualified)
            continue;

         bool has_indirect = false;
         for (nir_deref_instr *d = deref;
              d && d->deref_type != nir_deref_type_var;
              d = nir_deref_instr_parent(d)) {
            if (d->deref_type == nir_deref_type_array &&
                !nir_src_is_const(d->arr.index)) {
               has_indirect = true;
               break;
            }
         }
         if (!has_indirect)
            continue;

         nir_deref_path path;
         nir_deref_path_init(&path, deref, NULL);
         assert(path.path[0]->deref_type == nir_deref_type_var);

         b.cursor = nir_before_instr(&intr->instr);
         nir_def *res =
            emit_small_ro_load_deref_rec(&b, intr, path.path[0], &path.path[1]);
         nir_def_rewrite_uses(&intr->def, res);
         nir_instr_remove(&intr->instr);
         nir_deref_instr_remove_if_unused(deref);
         nir_deref_path_finish(&path);
         expanded_count++;
      }
   }

   ralloc_free(mem_ctx);
   if (out_expanded)
      *out_expanded = expanded_count;
   if (expanded_count > 0) {
      nir_progress(true, impl, nir_metadata_control_flow);
      return true;
   }
   return false;
}

static inline bool
is_supported_int_bits(unsigned bit_size)
{
   return bit_size == 8 || bit_size == 16 || bit_size == 32;
}

static inline uint32_t
uintN_max_u32(unsigned bit_size)
{
   return bit_size == 32 ? UINT32_MAX : ((1u << bit_size) - 1u);
}

static inline bool
scalar_same(nir_scalar a, nir_scalar b)
{
   return a.def == b.def && a.comp == b.comp;
}

static bool
record_bcsel_cond(nir_scalar c, nir_def *conds[MAX_BCSEL_CONDS],
                  unsigned *ncond)
{
   if (!c.def || c.def->bit_size != 1 || c.comp != 0 ||
       c.def->num_components != 1)
      return false;
   for (unsigned i = 0; i < *ncond; ++i) {
      if (conds[i] == c.def)
         return true;
   }
   if (*ncond >= MAX_BCSEL_CONDS)
      return false;
   conds[(*ncond)++] = c.def;
   return true;
}

static bool
collect_offset_bcsels(nir_scalar s, nir_def *conds[MAX_BCSEL_CONDS],
                      unsigned *ncond, unsigned depth)
{
   if (depth > 8)
      return false;
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel: {
      if (!record_bcsel_cond(nir_scalar_chase_alu_src(s, 0), conds, ncond))
         return false;
      return collect_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 2), conds, ncond,
                                   depth + 1);
   }
   case nir_op_b2i32:
      return record_bcsel_cond(nir_scalar_chase_alu_src(s, 0), conds, ncond);
   case nir_op_u2u32: {
      nir_scalar src0 = nir_scalar_chase_alu_src(s, 0);
      if (src0.def && src0.def->bit_size == 1)
         return record_bcsel_cond(src0, conds, ncond);
      return false;
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ior:
   case nir_op_iand:
   case nir_op_umin:
   case nir_op_umax:
      return collect_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                                   depth + 1);
   case nir_op_imad:
   case nir_op_iadd3:
      return collect_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                                   depth + 1) &&
             collect_offset_bcsels(nir_scalar_chase_alu_src(s, 2), conds, ncond,
                                   depth + 1);
   default:
      return false;
   }
}

static bool
eval_offset_bcsels(nir_scalar s, nir_def *const conds[MAX_BCSEL_CONDS],
                   unsigned ncond, unsigned mask, uint32_t *out)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_uint(s);
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_bcsel: {
      nir_scalar c = nir_scalar_chase_alu_src(s, 0);
      for (unsigned i = 0; i < ncond; ++i) {
         if (conds[i] == c.def) {
            bool take_then = ((mask >> i) & 1u) != 0;
            return eval_offset_bcsels(
               nir_scalar_chase_alu_src(s, take_then ? 1 : 2), conds, ncond,
               mask, out);
         }
      }
      return false;
   }
   case nir_op_b2i32:
   case nir_op_u2u32: {
      nir_scalar c = nir_scalar_chase_alu_src(s, 0);
      if (!c.def || c.def->bit_size != 1)
         return false;
      for (unsigned i = 0; i < ncond; ++i) {
         if (conds[i] == c.def) {
            *out = ((mask >> i) & 1u) != 0 ? 1u : 0u;
            return true;
         }
      }
      return false;
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ior:
   case nir_op_iand:
   case nir_op_umin:
   case nir_op_umax: {
      uint32_t a = 0, b = 0;
      if (!eval_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                              mask, &a) ||
          !eval_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                              mask, &b))
         return false;
      switch (nir_scalar_alu_op(s)) {
      case nir_op_iadd:
         *out = a + b;
         return true;
      case nir_op_isub:
         *out = a - b;
         return true;
      case nir_op_imul:
      case nir_op_amul:
         *out = a * b;
         return true;
      case nir_op_ishl:
         *out = a << (b & 31u);
         return true;
      case nir_op_ushr:
         *out = a >> (b & 31u);
         return true;
      case nir_op_ior:
         *out = a | b;
         return true;
      case nir_op_iand:
         *out = a & b;
         return true;
      case nir_op_umin:
         *out = MIN2(a, b);
         return true;
      case nir_op_umax:
         *out = MAX2(a, b);
         return true;
      default:
         return false;
      }
   }
   case nir_op_imad:
   case nir_op_iadd3: {
      uint32_t a = 0, b = 0, c = 0;
      if (!eval_offset_bcsels(nir_scalar_chase_alu_src(s, 0), conds, ncond,
                              mask, &a) ||
          !eval_offset_bcsels(nir_scalar_chase_alu_src(s, 1), conds, ncond,
                              mask, &b) ||
          !eval_offset_bcsels(nir_scalar_chase_alu_src(s, 2), conds, ncond,
                              mask, &c))
         return false;
      *out = nir_scalar_alu_op(s) == nir_op_imad ? (a * b + c) : (a + b + c);
      return true;
   }
   default:
      return false;
   }
}

static uint32_t
const_offset_align_mul(uint32_t off)
{
   if (off == 0)
      return 16u;
   unsigned shift = ffs(off) - 1;
   return shift >= 4 ? 16u : (1u << shift);
}

static nir_def *
emit_const_bcsel_scratch_rec(nir_builder *b, nir_intrinsic_instr *orig,
                             nir_def *const conds[MAX_BCSEL_CONDS],
                             unsigned ncond, unsigned level, unsigned mask,
                             const uint32_t offsets[1u << MAX_BCSEL_CONDS])
{
   if (level == ncond) {
      const uint32_t off = offsets[mask];
      const uint32_t align_mul = const_offset_align_mul(off);
      if (orig->intrinsic == nir_intrinsic_load_scratch) {
         return nir_load_scratch(b, orig->def.num_components,
                                 orig->def.bit_size, nir_imm_int(b, off),
                                 .align_mul = align_mul, .align_offset = 0);
      } else {
         nir_store_scratch(b, orig->src[0].ssa, nir_imm_int(b, off),
                           .align_mul = align_mul, .align_offset = 0,
                           .write_mask = nir_intrinsic_write_mask(orig));
         return NULL;
      }
   }

   nir_push_if(b, conds[level]);
   nir_def *t_val = emit_const_bcsel_scratch_rec(
      b, orig, conds, ncond, level + 1, mask | (1u << level), offsets);
   nir_push_else(b, NULL);
   nir_def *e_val = emit_const_bcsel_scratch_rec(
      b, orig, conds, ncond, level + 1, mask, offsets);
   nir_pop_if(b, NULL);
   return t_val ? nir_if_phi(b, t_val, e_val) : NULL;
}

struct bcsel_scratch_fold {
   nir_intrinsic_instr *intr;
   nir_def *conds[MAX_BCSEL_CONDS];
   unsigned ncond;
   uint32_t offsets[1u << MAX_BCSEL_CONDS];
};

static bool
fold_const_bcsel_scratch(nir_shader *shader, nir_function_impl *impl,
                         unsigned *out_folded_count)
{
   struct util_dynarray folds;
   util_dynarray_init(&folds, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         if (nir_src_is_const(*off_src))
            continue;

         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         if (bit_size < 8 || (bit_size % 8) != 0 || num_comps == 0)
            continue;
         const uint64_t access_bytes = (uint64_t)(bit_size / 8) * num_comps;

         struct bcsel_scratch_fold f = { .intr = intr };
         nir_scalar off_s = nir_get_scalar(off_src->ssa, 0);
         if (!collect_offset_bcsels(off_s, f.conds, &f.ncond, 0) ||
             f.ncond == 0)
            continue;

         bool all_ok = true;
         for (unsigned m = 0; m < (1u << f.ncond); ++m) {
            if (!eval_offset_bcsels(off_s, f.conds, f.ncond, m, &f.offsets[m]) ||
                (uint64_t)f.offsets[m] + access_bytes > shader->scratch_size) {
               all_ok = false;
               break;
            }
         }
         if (!all_ok)
            continue;

         util_dynarray_append(&folds, f);
      }
   }

   const unsigned num_folded =
      util_dynarray_num_elements(&folds, struct bcsel_scratch_fold);
   if (out_folded_count)
      *out_folded_count = num_folded;
   bool progress = num_folded > 0;
   if (progress) {
      nir_builder b = nir_builder_create(impl);
      util_dynarray_foreach(&folds, struct bcsel_scratch_fold, f) {
         b.cursor = nir_before_instr(&f->intr->instr);
         nir_def *res = emit_const_bcsel_scratch_rec(
            &b, f->intr, f->conds, f->ncond, 0, 0, f->offsets);
         if (res)
            nir_def_rewrite_uses(&f->intr->def, res);
         nir_instr_remove(&f->intr->instr);
      }
      nir_progress(true, impl, nir_metadata_none);
   }

   util_dynarray_fini(&folds);
   return progress;
}

/* Condition-derived bound hint valid inside one arm of a bcsel. */
struct bound_hint {
   nir_scalar s;
   uint32_t min_val;
   uint32_t max_val;
   bool active;
   bool require_nonneg;
};

static void
extract_bcsel_hints(nir_scalar cond_s, struct bound_hint *true_hint,
                    struct bound_hint *false_hint)
{
   true_hint->active = false;
   false_hint->active = false;

   cond_s = nir_scalar_chase_movs(cond_s);
   bool negated = false;
   for (unsigned i = 0; i < 4 && cond_s.def && nir_scalar_is_alu(cond_s) &&
                        nir_scalar_alu_op(cond_s) == nir_op_inot;
        ++i) {
      negated = !negated;
      cond_s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond_s, 0));
   }
   if (!cond_s.def || !nir_scalar_is_alu(cond_s))
      return;

   nir_op op = nir_scalar_alu_op(cond_s);
   if (op != nir_op_ult && op != nir_op_uge && op != nir_op_ieq &&
       op != nir_op_ine && op != nir_op_ilt && op != nir_op_ige)
      return;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond_s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond_s, 1));
   if (!a.def || !b.def || a.def->bit_size != b.def->bit_size ||
       !is_supported_int_bits(a.def->bit_size))
      return;

   const uint32_t sign_bit = 1u << (a.def->bit_size - 1u);
   struct bound_hint *when_true = negated ? false_hint : true_hint;
   struct bound_hint *when_false = negated ? true_hint : false_hint;

   switch (op) {
   case nir_op_ult:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         if (k > 0)
            *when_true = (struct bound_hint){
               .s = a, .min_val = 0, .max_val = k - 1u, .active = true
            };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         *when_false = (struct bound_hint){
            .s = b, .min_val = 0, .max_val = k, .active = true
         };
      }
      break;
   case nir_op_uge:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         if (k > 0)
            *when_false = (struct bound_hint){
               .s = a, .min_val = 0, .max_val = k - 1u, .active = true
            };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         *when_true = (struct bound_hint){
            .s = b, .min_val = 0, .max_val = k, .active = true
         };
      }
      break;
   case nir_op_ieq:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         *when_true = (struct bound_hint){
            .s = a, .min_val = k, .max_val = k, .active = true
         };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         *when_true = (struct bound_hint){
            .s = b, .min_val = k, .max_val = k, .active = true
         };
      }
      break;
   case nir_op_ine:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         *when_false = (struct bound_hint){
            .s = a, .min_val = k, .max_val = k, .active = true
         };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         *when_false = (struct bound_hint){
            .s = b, .min_val = k, .max_val = k, .active = true
         };
      }
      break;
   case nir_op_ilt:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         if (k > 0 && k < sign_bit)
            *when_true = (struct bound_hint){
               .s = a, .min_val = 0, .max_val = k - 1u,
               .active = true, .require_nonneg = true
            };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         if (k < sign_bit)
            *when_false = (struct bound_hint){
               .s = b, .min_val = 0, .max_val = k,
               .active = true, .require_nonneg = true
            };
      }
      break;
   case nir_op_ige:
      if (nir_scalar_is_const(b)) {
         uint32_t k = nir_scalar_as_uint(b);
         if (k > 0 && k < sign_bit)
            *when_false = (struct bound_hint){
               .s = a, .min_val = 0, .max_val = k - 1u,
               .active = true, .require_nonneg = true
            };
      } else if (nir_scalar_is_const(a)) {
         uint32_t k = nir_scalar_as_uint(a);
         if (k < sign_bit)
            *when_true = (struct bound_hint){
               .s = b, .min_val = 0, .max_val = k,
               .active = true, .require_nonneg = true
            };
      }
      break;
   default:
      break;
   }
}

static bool
scratch_certain_bounds(nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                       nir_phi_instr **visited_phis, unsigned num_visited,
                       unsigned depth, unsigned *budget,
                       const struct bound_hint *hint);

static bool
scratch_u64_upper_bound(nir_scalar s, uint32_t *out_hi,
                        nir_phi_instr **visited_phis, unsigned num_visited,
                        unsigned depth, unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 64)
      return false;
   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v <= UINT32_MAX) {
         *out_hi = (uint32_t)v;
         return true;
      }
      return false;
   }
   if (*budget == 0 || depth >= MAX_RANGE_DEPTH)
      return false;
   (*budget)--;

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_b2i64:
      *out_hi = 1;
      return true;
   case nir_op_u2u64: {
      nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!src0.def)
         return false;
      if (src0.def->bit_size == 1) {
         *out_hi = 1;
         return true;
      }
      if (!is_supported_int_bits(src0.def->bit_size))
         return false;
      uint32_t lo = 0, hi = 0;
      if (scratch_certain_bounds(src0, &lo, &hi, visited_phis, num_visited,
                                 depth + 1, budget, NULL)) {
         *out_hi = hi;
         return true;
      }
      if (src0.def->bit_size < 32) {
         *out_hi = uintN_max_u32(src0.def->bit_size);
         return true;
      }
      return false;
   }
   case nir_op_umin:
   case nir_op_iand: {
      uint32_t ahi = UINT32_MAX, bhi = UINT32_MAX;
      bool a_ok = scratch_u64_upper_bound(nir_scalar_chase_alu_src(s, 0), &ahi,
                                          visited_phis, num_visited, depth + 1,
                                          budget);
      bool b_ok = scratch_u64_upper_bound(nir_scalar_chase_alu_src(s, 1), &bhi,
                                          visited_phis, num_visited, depth + 1,
                                          budget);
      if (!a_ok && !b_ok)
         return false;
      *out_hi = MIN2(a_ok ? ahi : UINT32_MAX, b_ok ? bhi : UINT32_MAX);
      return true;
   }
   case nir_op_bcsel: {
      uint32_t ahi = 0, bhi = 0;
      if (!scratch_u64_upper_bound(nir_scalar_chase_alu_src(s, 1), &ahi,
                                   visited_phis, num_visited, depth + 1,
                                   budget) ||
          !scratch_u64_upper_bound(nir_scalar_chase_alu_src(s, 2), &bhi,
                                   visited_phis, num_visited, depth + 1,
                                   budget))
         return false;
      *out_hi = MAX2(ahi, bhi);
      return true;
   }
   default:
      return false;
   }
}

static void
scratch_offset_bounds(nir_shader *shader, struct hash_table *range_ht,
                      nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                      nir_phi_instr **visited_phis, unsigned num_visited,
                      unsigned depth, unsigned *budget,
                      const struct bound_hint *hint);

static void
scratch_offset_bounds_raw(nir_shader *shader, struct hash_table *range_ht,
                          nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                          nir_phi_instr **visited_phis, unsigned num_visited,
                          unsigned depth, unsigned *budget,
                          const struct bound_hint *hint)
{
   const unsigned bits = s.def->bit_size;
   const uint32_t max_val = uintN_max_u32(bits);
   const uint32_t sign_bit = 1u << (bits - 1u);
   const uint32_t shift_mask = bits - 1u;

   *out_lo = 0;
   *out_hi = max_val;

   if (nir_scalar_is_const(s)) {
      *out_lo = *out_hi = nir_scalar_as_uint(s);
      return;
   }
   if (*budget == 0 || depth >= MAX_RANGE_DEPTH) {
      *out_hi = MIN2(max_val, nir_unsigned_upper_bound(shader, range_ht, s));
      return;
   }
   (*budget)--;

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned i = 0; i < num_visited; ++i) {
         if (visited_phis[i] == phi) {
            *out_hi = MIN2(max_val,
                           nir_unsigned_upper_bound(shader, range_ht, s));
            return;
         }
      }
      if (num_visited >= MAX_RANGE_DEPTH) {
         *out_hi = MIN2(max_val, nir_unsigned_upper_bound(shader, range_ht, s));
         return;
      }
      visited_phis[num_visited] = phi;
      uint32_t lo = max_val, hi = 0;
      bool any = false;
      nir_foreach_phi_src(psrc, phi) {
         uint32_t slo, shi;
         scratch_offset_bounds(shader, range_ht,
                               nir_get_scalar(psrc->src.ssa, s.comp), &slo,
                               &shi, visited_phis, num_visited + 1, depth + 1,
                               budget, NULL);
         lo = MIN2(lo, slo);
         hi = MAX2(hi, shi);
         any = true;
      }
      if (any) {
         uint32_t uub = MIN2(max_val,
                             nir_unsigned_upper_bound(shader, range_ht, s));
         *out_hi = MIN2(hi, uub);
         *out_lo = MIN2(lo, *out_hi);
      }
      return;
   }

   if (!nir_scalar_is_alu(s)) {
      *out_hi = MIN2(max_val, nir_unsigned_upper_bound(shader, range_ht, s));
      return;
   }

   switch (nir_scalar_alu_op(s)) {
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
      *out_lo = 0;
      *out_hi = 1;
      return;
   case nir_op_extract_u8:
      *out_lo = 0;
      *out_hi = MIN2(max_val, 0xffu);
      return;
   case nir_op_extract_u16:
      *out_lo = 0;
      *out_hi = MIN2(max_val, 0xffffu);
      return;
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32: {
      nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!src0.def)
         return;
      if (src0.def->bit_size == 1) {
         *out_lo = 0;
         *out_hi = 1;
         return;
      }
      if (is_supported_int_bits(src0.def->bit_size)) {
         uint32_t slo, shi;
         scratch_offset_bounds(shader, range_ht, src0, &slo, &shi, visited_phis,
                               num_visited, depth + 1, budget, hint);
         if (src0.def->bit_size <= bits || shi <= max_val) {
            *out_lo = slo;
            *out_hi = shi;
         }
         return;
      }
      if (src0.def->bit_size == 64) {
         uint32_t u64_hi = 0;
         if (scratch_u64_upper_bound(src0, &u64_hi, visited_phis, num_visited,
                                     depth + 1, budget) &&
             u64_hi <= max_val) {
            *out_lo = 0;
            *out_hi = u64_hi;
         }
         return;
      }
      return;
   }
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32: {
      nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!src0.def)
         return;
      if (is_supported_int_bits(src0.def->bit_size)) {
         uint32_t slo, shi;
         scratch_offset_bounds(shader, range_ht, src0, &slo, &shi, visited_phis,
                               num_visited, depth + 1, budget, hint);
         if (src0.def->bit_size < bits) {
            uint32_t src_sign = 1u << (src0.def->bit_size - 1u);
            if (shi < src_sign) {
               *out_lo = slo;
               *out_hi = shi;
            }
         } else if (src0.def->bit_size == bits || shi <= max_val) {
            *out_lo = slo;
            *out_hi = shi;
         }
         return;
      }
      if (src0.def->bit_size == 64) {
         uint32_t u64_hi = 0;
         if (scratch_u64_upper_bound(src0, &u64_hi, visited_phis, num_visited,
                                     depth + 1, budget) &&
             u64_hi <= max_val) {
            *out_lo = 0;
            *out_hi = u64_hi;
         }
         return;
      }
      return;
   }
   case nir_op_iadd: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      uint64_t wa = (uint64_t)ahi - alo;
      uint64_t wb = (uint64_t)bhi - blo;
      uint32_t r_lo = (alo + blo) & max_val;
      if ((uint64_t)r_lo + wa + wb <= max_val) {
         *out_lo = r_lo;
         *out_hi = (uint32_t)((uint64_t)r_lo + wa + wb);
      }
      return;
   }
   case nir_op_iadd3: {
      uint32_t alo, ahi, blo, bhi, clo, chi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 2),
                            &clo, &chi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      uint64_t wa = (uint64_t)ahi - alo;
      uint64_t wb = (uint64_t)bhi - blo;
      uint64_t wc = (uint64_t)chi - clo;
      uint32_t r_lo = (alo + blo + clo) & max_val;
      if ((uint64_t)r_lo + wa + wb + wc <= max_val) {
         *out_lo = r_lo;
         *out_hi = (uint32_t)((uint64_t)r_lo + wa + wb + wc);
      }
      return;
   }
   case nir_op_uadd_sat: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = (uint32_t)MIN2((uint64_t)alo + blo, (uint64_t)max_val);
      *out_hi = (uint32_t)MIN2((uint64_t)ahi + bhi, (uint64_t)max_val);
      return;
   }
   case nir_op_iadd_sat: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      if (ahi < sign_bit && bhi < sign_bit) {
         uint32_t smax = sign_bit - 1u;
         *out_lo = (uint32_t)MIN2((uint64_t)alo + blo, (uint64_t)smax);
         *out_hi = (uint32_t)MIN2((uint64_t)ahi + bhi, (uint64_t)smax);
      }
      return;
   }
   case nir_op_isub: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      if (alo >= bhi) {
         *out_lo = alo - bhi;
         *out_hi = ahi - blo;
      } else {
         uint64_t wa = (uint64_t)ahi - alo;
         uint64_t wb = (uint64_t)bhi - blo;
         uint32_t r_lo = (alo - bhi) & max_val;
         if ((uint64_t)r_lo + wa + wb <= max_val) {
            *out_lo = r_lo;
            *out_hi = (uint32_t)((uint64_t)r_lo + wa + wb);
         }
      }
      return;
   }
   case nir_op_usub_sat: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = alo > bhi ? alo - bhi : 0;
      *out_hi = ahi > blo ? ahi - blo : 0;
      return;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      if ((uint64_t)ahi * (uint64_t)bhi <= max_val) {
         *out_lo = alo * blo;
         *out_hi = ahi * bhi;
      }
      return;
   }
   case nir_op_imad: {
      uint32_t alo, ahi, blo, bhi, clo, chi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 2),
                            &clo, &chi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      uint64_t prod_hi = (uint64_t)ahi * (uint64_t)bhi;
      if (prod_hi <= max_val) {
         uint32_t plo = alo * blo;
         uint32_t phi = (uint32_t)prod_hi;
         uint64_t wp = (uint64_t)phi - plo;
         uint64_t wc = (uint64_t)chi - clo;
         uint32_t r_lo = (plo + clo) & max_val;
         if ((uint64_t)r_lo + wp + wc <= max_val) {
            *out_lo = r_lo;
            *out_hi = (uint32_t)((uint64_t)r_lo + wp + wc);
         }
      }
      return;
   }
   case nir_op_umul24:
   case nir_op_umad24: {
      if (bits != 32)
         return;
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      uint32_t a24_lo = ahi <= 0xffffffu ? alo : 0;
      uint32_t a24_hi = MIN2(ahi, 0xffffffu);
      uint32_t b24_lo = bhi <= 0xffffffu ? blo : 0;
      uint32_t b24_hi = MIN2(bhi, 0xffffffu);
      uint64_t prod_hi = (uint64_t)a24_hi * (uint64_t)b24_hi;
      if (prod_hi > UINT32_MAX)
         return;
      uint32_t plo = a24_lo * b24_lo;
      uint32_t phi = (uint32_t)prod_hi;
      if (nir_scalar_alu_op(s) == nir_op_umul24) {
         *out_lo = plo;
         *out_hi = phi;
      } else {
         uint32_t clo, chi;
         scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 2),
                               &clo, &chi, visited_phis, num_visited, depth + 1,
                               budget, hint);
         uint64_t wp = (uint64_t)phi - plo;
         uint64_t wc = (uint64_t)chi - clo;
         uint32_t r_lo = plo + clo;
         if ((uint64_t)r_lo + wp + wc <= UINT32_MAX) {
            *out_lo = r_lo;
            *out_hi = (uint32_t)((uint64_t)r_lo + wp + wc);
         }
      }
      return;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
         uint32_t alo, ahi;
         scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                               &alo, &ahi, visited_phis, num_visited, depth + 1,
                               budget, hint);
         if (((uint64_t)ahi << k) <= max_val) {
            *out_lo = alo << k;
            *out_hi = ahi << k;
         }
      }
      return;
   }
   case nir_op_ushr: {
      uint32_t alo, ahi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
         *out_lo = alo >> k;
         *out_hi = ahi >> k;
      } else {
         *out_lo = 0;
         *out_hi = ahi;
      }
      return;
   }
   case nir_op_ishr: {
      uint32_t alo, ahi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      if (ahi < sign_bit) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
            *out_lo = alo >> k;
            *out_hi = ahi >> k;
         } else {
            *out_lo = 0;
            *out_hi = ahi;
         }
      }
      return;
   }
   case nir_op_ubfe: {
      if (bits == 32) {
         nir_scalar w_s = nir_scalar_chase_alu_src(s, 2);
         if (nir_scalar_is_const(w_s)) {
            uint32_t w = nir_scalar_as_uint(w_s) & 31u;
            *out_lo = 0;
            *out_hi = w == 0 ? 0 : ((1u << w) - 1u);
            return;
         }
      }
      *out_hi = MIN2(max_val, nir_unsigned_upper_bound(shader, range_ht, s));
      return;
   }
   case nir_op_iand: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = 0;
      *out_hi = MIN2(ahi, bhi);
      return;
   }
   case nir_op_ior: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = MAX2(alo, blo);
      uint64_t sum = (uint64_t)ahi + (uint64_t)bhi;
      *out_hi = sum <= max_val ? (uint32_t)sum : max_val;
      return;
   }
   case nir_op_umin: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = MIN2(alo, blo);
      *out_hi = MIN2(ahi, bhi);
      return;
   }
   case nir_op_umax: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      *out_lo = MAX2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return;
   }
   case nir_op_imin: {
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, hint);
      if (ahi < sign_bit && bhi < sign_bit) {
         *out_lo = MIN2(alo, blo);
         *out_hi = MIN2(ahi, bhi);
      }
      return;
   }
   case nir_op_imax: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, s0, &alo, &ahi, visited_phis,
                            num_visited, depth + 1, budget, hint);
      scratch_offset_bounds(shader, range_ht, s1, &blo, &bhi, visited_phis,
                            num_visited, depth + 1, budget, hint);
      if (ahi < sign_bit && bhi < sign_bit) {
         *out_lo = MAX2(alo, blo);
         *out_hi = MAX2(ahi, bhi);
         return;
      }
      /* Handle clamp idiom imax(imin(x, hi_cap), lo_cap) where lo_cap >= 0 and
       * at least one operand of imin is proven non-negative. */
      if (bhi < sign_bit) {
         uint32_t cap_hi = sign_bit - 1u;
         if (s0.def && nir_scalar_is_alu(s0) &&
             nir_scalar_alu_op(s0) == nir_op_imin) {
            uint32_t xlo, xhi, ylo, yhi;
            scratch_offset_bounds(shader, range_ht,
                                  nir_scalar_chase_alu_src(s0, 0), &xlo, &xhi,
                                  visited_phis, num_visited, depth + 2, budget,
                                  hint);
            scratch_offset_bounds(shader, range_ht,
                                  nir_scalar_chase_alu_src(s0, 1), &ylo, &yhi,
                                  visited_phis, num_visited, depth + 2, budget,
                                  hint);
            if (xhi < sign_bit)
               cap_hi = MIN2(cap_hi, xhi);
            if (yhi < sign_bit)
               cap_hi = MIN2(cap_hi, yhi);
         }
         *out_lo = blo;
         *out_hi = MAX2(cap_hi, bhi);
         return;
      }
      if (ahi < sign_bit) {
         uint32_t cap_hi = sign_bit - 1u;
         if (s1.def && nir_scalar_is_alu(s1) &&
             nir_scalar_alu_op(s1) == nir_op_imin) {
            uint32_t xlo, xhi, ylo, yhi;
            scratch_offset_bounds(shader, range_ht,
                                  nir_scalar_chase_alu_src(s1, 0), &xlo, &xhi,
                                  visited_phis, num_visited, depth + 2, budget,
                                  hint);
            scratch_offset_bounds(shader, range_ht,
                                  nir_scalar_chase_alu_src(s1, 1), &ylo, &yhi,
                                  visited_phis, num_visited, depth + 2, budget,
                                  hint);
            if (xhi < sign_bit)
               cap_hi = MIN2(cap_hi, xhi);
            if (yhi < sign_bit)
               cap_hi = MIN2(cap_hi, yhi);
         }
         *out_lo = alo;
         *out_hi = MAX2(cap_hi, ahi);
         return;
      }
      return;
   }
   case nir_op_umod: {
      nir_scalar m = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(m) && nir_scalar_as_uint(m) > 0) {
         *out_lo = 0;
         *out_hi = nir_scalar_as_uint(m) - 1u;
      }
      return;
   }
   case nir_op_udiv: {
      nir_scalar d = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(d) && nir_scalar_as_uint(d) > 0) {
         uint32_t dv = nir_scalar_as_uint(d);
         uint32_t alo, ahi;
         scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 0),
                               &alo, &ahi, visited_phis, num_visited, depth + 1,
                               budget, hint);
         *out_lo = alo / dv;
         *out_hi = ahi / dv;
      }
      return;
   }
   case nir_op_bcsel: {
      struct bound_hint t_hint, f_hint;
      extract_bcsel_hints(nir_scalar_chase_alu_src(s, 0), &t_hint, &f_hint);
      uint32_t alo, ahi, blo, bhi;
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 1),
                            &alo, &ahi, visited_phis, num_visited, depth + 1,
                            budget, t_hint.active ? &t_hint : hint);
      scratch_offset_bounds(shader, range_ht, nir_scalar_chase_alu_src(s, 2),
                            &blo, &bhi, visited_phis, num_visited, depth + 1,
                            budget, f_hint.active ? &f_hint : hint);
      *out_lo = MIN2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return;
   }
   default:
      *out_hi = MIN2(max_val, nir_unsigned_upper_bound(shader, range_ht, s));
      return;
   }
}

/* Sound conservative unsigned interval [out_lo, out_hi] for `s` (8/16/32-bit).
 * Any possible wrap-around falls back to [0, uintN_max]. */
static void
scratch_offset_bounds(nir_shader *shader, struct hash_table *range_ht,
                      nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                      nir_phi_instr **visited_phis, unsigned num_visited,
                      unsigned depth, unsigned *budget,
                      const struct bound_hint *hint)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !is_supported_int_bits(s.def->bit_size)) {
      *out_lo = 0;
      *out_hi = UINT32_MAX;
      return;
   }

   const uint32_t max_val = uintN_max_u32(s.def->bit_size);
   const uint32_t sign_bit = 1u << (s.def->bit_size - 1u);

   if (hint && hint->active && !hint->require_nonneg &&
       scalar_same(s, hint->s)) {
      uint32_t lo = 0, hi = max_val;
      if (*budget > 0)
         scratch_offset_bounds_raw(shader, range_ht, s, &lo, &hi, visited_phis,
                                   num_visited, depth, budget, NULL);
      uint32_t nlo = MAX2(lo, hint->min_val);
      uint32_t nhi = MIN2(hi, hint->max_val);
      if (nlo <= nhi) {
         *out_lo = nlo;
         *out_hi = nhi;
      } else {
         *out_lo = hint->min_val;
         *out_hi = hint->max_val;
      }
      return;
   }

   uint32_t lo = 0, hi = max_val;
   scratch_offset_bounds_raw(shader, range_ht, s, &lo, &hi, visited_phis,
                             num_visited, depth, budget, hint);
   if (hint && hint->active && hint->require_nonneg &&
       scalar_same(s, hint->s) && hi < sign_bit) {
      uint32_t nlo = MAX2(lo, hint->min_val);
      uint32_t nhi = MIN2(hi, hint->max_val);
      if (nlo <= nhi) {
         lo = nlo;
         hi = nhi;
      }
   }
   *out_lo = lo;
   *out_hi = hi;
}

/* Proven sound unsigned bounds [out_lo, out_hi] for a strided index.
 * Returns false (refusing strided narrowing) on any uncertain source, phi
 * cycle, depth/visit limit, or possible overflow/underflow. */
static bool
scratch_certain_bounds_raw(nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                           nir_phi_instr **visited_phis, unsigned num_visited,
                           unsigned depth, unsigned *budget,
                           const struct bound_hint *hint)
{
   const unsigned bits = s.def->bit_size;
   const uint32_t max_val = uintN_max_u32(bits);
   const uint32_t sign_bit = 1u << (bits - 1u);
   const uint32_t shift_mask = bits - 1u;

   if (nir_scalar_is_const(s)) {
      *out_lo = *out_hi = nir_scalar_as_uint(s);
      return true;
   }
   if (*budget == 0 || depth >= MAX_RANGE_DEPTH)
      return false;
   (*budget)--;

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      for (unsigned i = 0; i < num_visited; ++i) {
         if (visited_phis[i] == phi)
            return false;
      }
      if (num_visited >= MAX_RANGE_DEPTH)
         return false;
      visited_phis[num_visited] = phi;
      uint32_t lo = max_val, hi = 0;
      bool any = false;
      nir_foreach_phi_src(psrc, phi) {
         uint32_t slo, shi;
         if (!scratch_certain_bounds(nir_get_scalar(psrc->src.ssa, s.comp),
                                     &slo, &shi, visited_phis, num_visited + 1,
                                     depth + 1, budget, NULL))
            return false;
         lo = MIN2(lo, slo);
         hi = MAX2(hi, shi);
         any = true;
      }
      if (!any)
         return false;
      *out_lo = lo;
      *out_hi = hi;
      return true;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
      *out_lo = 0;
      *out_hi = 1;
      return true;
   case nir_op_extract_u8:
      *out_lo = 0;
      *out_hi = MIN2(max_val, 0xffu);
      return true;
   case nir_op_extract_u16:
      *out_lo = 0;
      *out_hi = MIN2(max_val, 0xffffu);
      return true;
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32: {
      nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!src0.def)
         return false;
      if (src0.def->bit_size == 1) {
         *out_lo = 0;
         *out_hi = 1;
         return true;
      }
      if (is_supported_int_bits(src0.def->bit_size)) {
         uint32_t slo, shi;
         if (scratch_certain_bounds(src0, &slo, &shi, visited_phis, num_visited,
                                    depth + 1, budget, hint)) {
            if (src0.def->bit_size <= bits || shi <= max_val) {
               *out_lo = slo;
               *out_hi = shi;
               return true;
            }
         }
         if (src0.def->bit_size < bits) {
            *out_lo = 0;
            *out_hi = uintN_max_u32(src0.def->bit_size);
            return true;
         }
         return false;
      }
      if (src0.def->bit_size == 64) {
         uint32_t u64_hi = 0;
         if (scratch_u64_upper_bound(src0, &u64_hi, visited_phis, num_visited,
                                     depth + 1, budget) &&
             u64_hi <= max_val) {
            *out_lo = 0;
            *out_hi = u64_hi;
            return true;
         }
         return false;
      }
      return false;
   }
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32: {
      nir_scalar src0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!src0.def)
         return false;
      if (is_supported_int_bits(src0.def->bit_size)) {
         uint32_t slo, shi;
         if (!scratch_certain_bounds(src0, &slo, &shi, visited_phis,
                                     num_visited, depth + 1, budget, hint))
            return false;
         if (src0.def->bit_size < bits) {
            uint32_t src_sign = 1u << (src0.def->bit_size - 1u);
            if (shi >= src_sign)
               return false;
            *out_lo = slo;
            *out_hi = shi;
            return true;
         }
         if (src0.def->bit_size == bits || shi <= max_val) {
            *out_lo = slo;
            *out_hi = shi;
            return true;
         }
         return false;
      }
      if (src0.def->bit_size == 64) {
         uint32_t u64_hi = 0;
         if (scratch_u64_upper_bound(src0, &u64_hi, visited_phis, num_visited,
                                     depth + 1, budget) &&
             u64_hi <= max_val) {
            *out_lo = 0;
            *out_hi = u64_hi;
            return true;
         }
         return false;
      }
      return false;
   }
   case nir_op_iadd: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if ((uint64_t)ahi + (uint64_t)bhi > max_val)
         return false;
      *out_lo = alo + blo;
      *out_hi = ahi + bhi;
      return true;
   }
   case nir_op_iadd3: {
      uint32_t alo, ahi, blo, bhi, clo, chi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 2), &clo, &chi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if ((uint64_t)ahi + (uint64_t)bhi + (uint64_t)chi > max_val)
         return false;
      *out_lo = alo + blo + clo;
      *out_hi = ahi + bhi + chi;
      return true;
   }
   case nir_op_uadd_sat: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      *out_lo = (uint32_t)MIN2((uint64_t)alo + blo, (uint64_t)max_val);
      *out_hi = (uint32_t)MIN2((uint64_t)ahi + bhi, (uint64_t)max_val);
      return true;
   }
   case nir_op_iadd_sat: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if (ahi >= sign_bit || bhi >= sign_bit)
         return false;
      uint32_t smax = sign_bit - 1u;
      *out_lo = (uint32_t)MIN2((uint64_t)alo + blo, (uint64_t)smax);
      *out_hi = (uint32_t)MIN2((uint64_t)ahi + bhi, (uint64_t)smax);
      return true;
   }
   case nir_op_isub: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if (alo < bhi)
         return false;
      *out_lo = alo - bhi;
      *out_hi = ahi - blo;
      return true;
   }
   case nir_op_usub_sat: {
      uint32_t alo = 0, ahi = 0, blo = 0, bhi = max_val;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      bool b_ok = scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo,
                                         &bhi, visited_phis, num_visited,
                                         depth + 1, budget, hint);
      *out_lo = (b_ok && alo > bhi) ? alo - bhi : 0;
      *out_hi = b_ok ? (ahi > blo ? ahi - blo : 0) : ahi;
      return true;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if ((uint64_t)ahi * (uint64_t)bhi > max_val)
         return false;
      *out_lo = alo * blo;
      *out_hi = ahi * bhi;
      return true;
   }
   case nir_op_imad: {
      uint32_t alo, ahi, blo, bhi, clo, chi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 2), &clo, &chi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      uint64_t prod_hi = (uint64_t)ahi * (uint64_t)bhi;
      if (prod_hi > max_val || prod_hi + (uint64_t)chi > max_val)
         return false;
      *out_lo = alo * blo + clo;
      *out_hi = (uint32_t)(prod_hi + chi);
      return true;
   }
   case nir_op_umul24:
   case nir_op_umad24: {
      if (bits != 32)
         return false;
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      uint32_t a24_lo = ahi <= 0xffffffu ? alo : 0;
      uint32_t a24_hi = MIN2(ahi, 0xffffffu);
      uint32_t b24_lo = bhi <= 0xffffffu ? blo : 0;
      uint32_t b24_hi = MIN2(bhi, 0xffffffu);
      uint64_t prod_hi = (uint64_t)a24_hi * (uint64_t)b24_hi;
      if (prod_hi > UINT32_MAX)
         return false;
      if (nir_scalar_alu_op(s) == nir_op_umul24) {
         *out_lo = a24_lo * b24_lo;
         *out_hi = (uint32_t)prod_hi;
         return true;
      }
      uint32_t clo, chi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 2), &clo, &chi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          prod_hi + (uint64_t)chi > UINT32_MAX)
         return false;
      *out_lo = a24_lo * b24_lo + clo;
      *out_hi = (uint32_t)(prod_hi + chi);
      return true;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
      uint32_t alo, ahi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if (((uint64_t)ahi << k) > max_val)
         return false;
      *out_lo = alo << k;
      *out_hi = ahi << k;
      return true;
   }
   case nir_op_ushr: {
      uint32_t alo, ahi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
         *out_lo = alo >> k;
         *out_hi = ahi >> k;
      } else {
         *out_lo = 0;
         *out_hi = ahi;
      }
      return true;
   }
   case nir_op_ishr: {
      uint32_t alo, ahi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          ahi >= sign_bit)
         return false;
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         uint32_t k = nir_scalar_as_uint(sh) & shift_mask;
         *out_lo = alo >> k;
         *out_hi = ahi >> k;
      } else {
         *out_lo = 0;
         *out_hi = ahi;
      }
      return true;
   }
   case nir_op_ubfe: {
      if (bits != 32)
         return false;
      nir_scalar w_s = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(w_s))
         return false;
      uint32_t w = nir_scalar_as_uint(w_s) & 31u;
      *out_lo = 0;
      *out_hi = w == 0 ? 0 : ((1u << w) - 1u);
      return true;
   }
   case nir_op_iand: {
      uint32_t alo = 0, ahi = max_val, blo = 0, bhi = max_val;
      bool a_ok = scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo,
                                         &ahi, visited_phis, num_visited,
                                         depth + 1, budget, hint);
      bool b_ok = scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo,
                                         &bhi, visited_phis, num_visited,
                                         depth + 1, budget, hint);
      if (!a_ok && !b_ok)
         return false;
      *out_lo = 0;
      *out_hi = MIN2(a_ok ? ahi : max_val, b_ok ? bhi : max_val);
      return true;
   }
   case nir_op_umin: {
      uint32_t alo = 0, ahi = max_val, blo = 0, bhi = max_val;
      bool a_ok = scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo,
                                         &ahi, visited_phis, num_visited,
                                         depth + 1, budget, hint);
      bool b_ok = scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo,
                                         &bhi, visited_phis, num_visited,
                                         depth + 1, budget, hint);
      if (!a_ok && !b_ok)
         return false;
      *out_lo = (a_ok && b_ok) ? MIN2(alo, blo) : 0;
      *out_hi = MIN2(a_ok ? ahi : max_val, b_ok ? bhi : max_val);
      return true;
   }
   case nir_op_umax: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      *out_lo = MAX2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return true;
   }
   case nir_op_imin: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if (ahi >= sign_bit || bhi >= sign_bit)
         return false;
      *out_lo = MIN2(alo, blo);
      *out_hi = MIN2(ahi, bhi);
      return true;
   }
   case nir_op_imax: {
      nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      uint32_t alo = 0, ahi = max_val, blo = 0, bhi = max_val;
      bool a_ok = scratch_certain_bounds(s0, &alo, &ahi, visited_phis,
                                         num_visited, depth + 1, budget, hint);
      bool b_ok = scratch_certain_bounds(s1, &blo, &bhi, visited_phis,
                                         num_visited, depth + 1, budget, hint);
      bool a_nonneg = a_ok && ahi < sign_bit;
      bool b_nonneg = b_ok && bhi < sign_bit;
      if (a_nonneg && b_nonneg) {
         *out_lo = MAX2(alo, blo);
         *out_hi = MAX2(ahi, bhi);
         return true;
      }
      if (b_nonneg) {
         uint32_t cap_hi = sign_bit - 1u;
         if (s0.def && nir_scalar_is_alu(s0) &&
             nir_scalar_alu_op(s0) == nir_op_imin) {
            uint32_t xlo, xhi, ylo, yhi;
            if (scratch_certain_bounds(nir_scalar_chase_alu_src(s0, 0), &xlo,
                                       &xhi, visited_phis, num_visited,
                                       depth + 2, budget, hint) &&
                xhi < sign_bit)
               cap_hi = MIN2(cap_hi, xhi);
            if (scratch_certain_bounds(nir_scalar_chase_alu_src(s0, 1), &ylo,
                                       &yhi, visited_phis, num_visited,
                                       depth + 2, budget, hint) &&
                yhi < sign_bit)
               cap_hi = MIN2(cap_hi, yhi);
         }
         *out_lo = blo;
         *out_hi = MAX2(cap_hi, bhi);
         return true;
      }
      if (a_nonneg) {
         uint32_t cap_hi = sign_bit - 1u;
         if (s1.def && nir_scalar_is_alu(s1) &&
             nir_scalar_alu_op(s1) == nir_op_imin) {
            uint32_t xlo, xhi, ylo, yhi;
            if (scratch_certain_bounds(nir_scalar_chase_alu_src(s1, 0), &xlo,
                                       &xhi, visited_phis, num_visited,
                                       depth + 2, budget, hint) &&
                xhi < sign_bit)
               cap_hi = MIN2(cap_hi, xhi);
            if (scratch_certain_bounds(nir_scalar_chase_alu_src(s1, 1), &ylo,
                                       &yhi, visited_phis, num_visited,
                                       depth + 2, budget, hint) &&
                yhi < sign_bit)
               cap_hi = MIN2(cap_hi, yhi);
         }
         *out_lo = alo;
         *out_hi = MAX2(cap_hi, ahi);
         return true;
      }
      return false;
   }
   case nir_op_umod: {
      nir_scalar m = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(m) || nir_scalar_as_uint(m) == 0)
         return false;
      *out_lo = 0;
      *out_hi = nir_scalar_as_uint(m) - 1u;
      return true;
   }
   case nir_op_udiv: {
      nir_scalar d = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(d) || nir_scalar_as_uint(d) == 0)
         return false;
      uint32_t dv = nir_scalar_as_uint(d);
      uint32_t alo = 0, ahi = max_val;
      if (scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                 visited_phis, num_visited, depth + 1, budget,
                                 hint)) {
         *out_lo = alo / dv;
         *out_hi = ahi / dv;
      } else {
         *out_lo = 0;
         *out_hi = max_val / dv;
      }
      return true;
   }
   case nir_op_ior: {
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 0), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  hint))
         return false;
      if ((uint64_t)ahi + (uint64_t)bhi > max_val)
         return false;
      *out_lo = MAX2(alo, blo);
      *out_hi = ahi + bhi;
      return true;
   }
   case nir_op_bcsel: {
      struct bound_hint t_hint, f_hint;
      extract_bcsel_hints(nir_scalar_chase_alu_src(s, 0), &t_hint, &f_hint);
      uint32_t alo, ahi, blo, bhi;
      if (!scratch_certain_bounds(nir_scalar_chase_alu_src(s, 1), &alo, &ahi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  t_hint.active ? &t_hint : hint) ||
          !scratch_certain_bounds(nir_scalar_chase_alu_src(s, 2), &blo, &bhi,
                                  visited_phis, num_visited, depth + 1, budget,
                                  f_hint.active ? &f_hint : hint))
         return false;
      *out_lo = MIN2(alo, blo);
      *out_hi = MAX2(ahi, bhi);
      return true;
   }
   default:
      return false;
   }
}

static bool
scratch_certain_bounds(nir_scalar s, uint32_t *out_lo, uint32_t *out_hi,
                       nir_phi_instr **visited_phis, unsigned num_visited,
                       unsigned depth, unsigned *budget,
                       const struct bound_hint *hint)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || !is_supported_int_bits(s.def->bit_size))
      return false;

   const uint32_t sign_bit = 1u << (s.def->bit_size - 1u);
   if (hint && hint->active && !hint->require_nonneg &&
       scalar_same(s, hint->s)) {
      uint32_t lo = hint->min_val, hi = hint->max_val;
      uint32_t raw_lo = 0, raw_hi = 0;
      if (*budget > 0 &&
          scratch_certain_bounds_raw(s, &raw_lo, &raw_hi, visited_phis,
                                     num_visited, depth, budget, NULL)) {
         uint32_t nlo = MAX2(lo, raw_lo);
         uint32_t nhi = MIN2(hi, raw_hi);
         if (nlo <= nhi) {
            lo = nlo;
            hi = nhi;
         }
      }
      *out_lo = lo;
      *out_hi = hi;
      return true;
   }

   uint32_t lo = 0, hi = 0;
   if (!scratch_certain_bounds_raw(s, &lo, &hi, visited_phis, num_visited,
                                   depth, budget, hint))
      return false;
   if (hint && hint->active && hint->require_nonneg &&
       scalar_same(s, hint->s) && hi < sign_bit) {
      uint32_t nlo = MAX2(lo, hint->min_val);
      uint32_t nhi = MIN2(hi, hint->max_val);
      if (nlo <= nhi) {
         lo = nlo;
         hi = nhi;
      }
   }
   *out_lo = lo;
   *out_hi = hi;
   return true;
}

/* Match a proven 32-bit-wrap-free strided affine offset:
 *   base + stride * bounded_index
 * with at most MAX_STRIDED_INDICES possible index values [idx_lo, idx_hi]
 * and checked 64-bit arithmetic at every step. */
static bool
match_strided_offset(nir_scalar s, uint64_t *out_base, uint64_t *out_stride,
                     uint32_t *out_idx_lo, uint32_t *out_idx_hi,
                     nir_scalar *out_idx_s, bool allow_unit_stride,
                     unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32 || depth >= MAX_RANGE_DEPTH)
      return false;

   if (nir_scalar_is_alu(s)) {
      switch (nir_scalar_alu_op(s)) {
      case nir_op_imul:
      case nir_op_amul: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar idx_s;
         uint64_t stride;
         if (nir_scalar_is_const(a)) {
            stride = nir_scalar_as_uint(a);
            idx_s = b;
         } else if (nir_scalar_is_const(b)) {
            stride = nir_scalar_as_uint(b);
            idx_s = a;
         } else {
            return false;
         }
         if (stride == 0)
            return false;
         nir_phi_instr *visited[MAX_RANGE_DEPTH];
         unsigned budget = MAX_RANGE_VISITS;
         uint32_t lo = 0, hi = 0;
         if (!scratch_certain_bounds(idx_s, &lo, &hi, visited, 0, 0, &budget,
                                     NULL) ||
             lo > hi || (uint64_t)hi - (uint64_t)lo >= MAX_STRIDED_INDICES)
            return false;
         if ((uint64_t)hi * stride > UINT32_MAX)
            return false;
         *out_base = 0;
         *out_stride = stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = nir_scalar_chase_movs(idx_s);
         return true;
      }
      case nir_op_imad: {
         nir_scalar c = nir_scalar_chase_alu_src(s, 2);
         if (!nir_scalar_is_const(c))
            return false;
         uint64_t base = nir_scalar_as_uint(c);
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar idx_s;
         uint64_t stride;
         if (nir_scalar_is_const(a)) {
            stride = nir_scalar_as_uint(a);
            idx_s = b;
         } else if (nir_scalar_is_const(b)) {
            stride = nir_scalar_as_uint(b);
            idx_s = a;
         } else {
            return false;
         }
         if (stride == 0)
            return false;
         nir_phi_instr *visited[MAX_RANGE_DEPTH];
         unsigned budget = MAX_RANGE_VISITS;
         uint32_t lo = 0, hi = 0;
         if (!scratch_certain_bounds(idx_s, &lo, &hi, visited, 0, 0, &budget,
                                     NULL) ||
             lo > hi || (uint64_t)hi - (uint64_t)lo >= MAX_STRIDED_INDICES)
            return false;
         if (base + (uint64_t)hi * stride > UINT32_MAX)
            return false;
         *out_base = base;
         *out_stride = stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = nir_scalar_chase_movs(idx_s);
         return true;
      }
      case nir_op_ishl: {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(sh))
            return false;
         uint32_t shift = nir_scalar_as_uint(sh) & 31u;
         if (shift == 0)
            return false;
         uint64_t stride = UINT64_C(1) << shift;
         nir_scalar idx_s = nir_scalar_chase_alu_src(s, 0);
         nir_phi_instr *visited[MAX_RANGE_DEPTH];
         unsigned budget = MAX_RANGE_VISITS;
         uint32_t lo = 0, hi = 0;
         if (!scratch_certain_bounds(idx_s, &lo, &hi, visited, 0, 0, &budget,
                                     NULL) ||
             lo > hi || (uint64_t)hi - (uint64_t)lo >= MAX_STRIDED_INDICES)
            return false;
         if (((uint64_t)hi << shift) > UINT32_MAX)
            return false;
         *out_base = 0;
         *out_stride = stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = nir_scalar_chase_movs(idx_s);
         return true;
      }
      case nir_op_iadd: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar dyn_s;
         uint64_t k;
         if (nir_scalar_is_const(a)) {
            k = nir_scalar_as_uint(a);
            dyn_s = b;
         } else if (nir_scalar_is_const(b)) {
            k = nir_scalar_as_uint(b);
            dyn_s = a;
         } else {
            return false;
         }
         uint64_t sub_base = 0, sub_stride = 0;
         uint32_t lo = 0, hi = 0;
         nir_scalar sub_idx = { .def = NULL, .comp = 0 };
         if (!match_strided_offset(dyn_s, &sub_base, &sub_stride, &lo, &hi,
                                   &sub_idx, allow_unit_stride, depth + 1)) {
            if (!allow_unit_stride)
               return false;
            nir_phi_instr *visited[MAX_RANGE_DEPTH];
            unsigned budget = MAX_RANGE_VISITS;
            if (!scratch_certain_bounds(dyn_s, &lo, &hi, visited, 0, 0,
                                        &budget, NULL) ||
                lo > hi || (uint64_t)hi - (uint64_t)lo >= MAX_STRIDED_INDICES ||
                k + (uint64_t)hi > UINT32_MAX)
               return false;
            *out_base = k;
            *out_stride = 1;
            *out_idx_lo = lo;
            *out_idx_hi = hi;
            if (out_idx_s)
               *out_idx_s = nir_scalar_chase_movs(dyn_s);
            return true;
         }
         uint64_t r_base = (uint32_t)(sub_base + k);
         if (r_base + sub_stride * (uint64_t)hi > UINT32_MAX)
            return false;
         *out_base = r_base;
         *out_stride = sub_stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = sub_idx;
         return true;
      }
      case nir_op_isub: {
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(b))
            return false;
         uint64_t k = nir_scalar_as_uint(b);
         uint64_t sub_base = 0, sub_stride = 0;
         uint32_t lo = 0, hi = 0;
         nir_scalar sub_idx = { .def = NULL, .comp = 0 };
         if (!match_strided_offset(nir_scalar_chase_alu_src(s, 0), &sub_base,
                                   &sub_stride, &lo, &hi, &sub_idx,
                                   allow_unit_stride, depth + 1))
            return false;
         if (sub_base < k)
            return false;
         *out_base = sub_base - k;
         *out_stride = sub_stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = sub_idx;
         return true;
      }
      case nir_op_ior: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         nir_scalar dyn_s;
         uint64_t k;
         if (nir_scalar_is_const(a)) {
            k = nir_scalar_as_uint(a);
            dyn_s = b;
         } else if (nir_scalar_is_const(b)) {
            k = nir_scalar_as_uint(b);
            dyn_s = a;
         } else {
            return false;
         }
         uint64_t sub_base = 0, sub_stride = 0;
         uint32_t lo = 0, hi = 0;
         nir_scalar sub_idx = { .def = NULL, .comp = 0 };
         if (!match_strided_offset(dyn_s, &sub_base, &sub_stride, &lo, &hi,
                                   &sub_idx, allow_unit_stride, depth + 1))
            return false;
         uint64_t max_sub = sub_base + sub_stride * (uint64_t)hi;
         if (max_sub + k > UINT32_MAX)
            return false;
         /* Proven exact only when bit-OR equals addition for every possible
          * index value in [lo, hi]. */
         const uint32_t count = hi - lo + 1u;
         for (uint32_t i = 0; i < count; ++i) {
            uint64_t val = sub_base + sub_stride * ((uint64_t)lo + i);
            if ((val & k) != 0)
               return false;
         }
         *out_base = sub_base + k;
         *out_stride = sub_stride;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = sub_idx;
         return true;
      }
      default:
         break;
      }
   }

   if (allow_unit_stride && depth == 0) {
      nir_phi_instr *visited[MAX_RANGE_DEPTH];
      unsigned budget = MAX_RANGE_VISITS;
      uint32_t lo = 0, hi = 0;
      if (scratch_certain_bounds(s, &lo, &hi, visited, 0, 0, &budget, NULL) &&
          lo <= hi && (uint64_t)hi - (uint64_t)lo < MAX_SMALL_ARRAY_BCSEL_ELEMS) {
         *out_base = 0;
         *out_stride = 1;
         *out_idx_lo = lo;
         *out_idx_hi = hi;
         if (out_idx_s)
            *out_idx_s = s;
         return true;
      }
   }

   return false;
}

struct expr_fmt_buf {
   char *buf;
   size_t cap;
   size_t len;
};

static void
expr_fmt_appendf(struct expr_fmt_buf *f, const char *fmt, ...)
{
   if (f->len + 1 >= f->cap)
      return;
   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(f->buf + f->len, f->cap - f->len, fmt, ap);
   va_end(ap);
   if (n > 0) {
      size_t added = (size_t)n;
      f->len = MIN2(f->len + added, f->cap - 1);
   }
}

static void
format_nir_offset_expr_rec(struct expr_fmt_buf *f, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def) {
      expr_fmt_appendf(f, "null");
      return;
   }
   if (nir_scalar_is_const(s)) {
      uint64_t v = nir_scalar_as_uint(s);
      if (v > 65535u)
         expr_fmt_appendf(f, "imm:0x%" PRIx64, v);
      else
         expr_fmt_appendf(f, "imm:%" PRIu64, v);
      return;
   }

   nir_instr *instr = nir_def_instr(s.def);
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_op op = nir_scalar_alu_op(s);
      expr_fmt_appendf(f, "%s", nir_op_infos[op].name);
      if (s.def->bit_size != 32)
         expr_fmt_appendf(f, "@%u", s.def->bit_size);
      if (depth == 0) {
         expr_fmt_appendf(f, "(...)");
         return;
      }
      expr_fmt_appendf(f, "(");
      unsigned nsrcs = nir_op_infos[op].num_inputs;
      for (unsigned i = 0; i < nsrcs; ++i) {
         if (i > 0)
            expr_fmt_appendf(f, ",");
         if (nir_op_infos[op].input_sizes[i] != 0)
            expr_fmt_appendf(f, "...");
         else
            format_nir_offset_expr_rec(f, nir_scalar_chase_alu_src(s, i),
                                       depth - 1);
      }
      expr_fmt_appendf(f, ")");
      return;
   }
   case nir_instr_type_phi: {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      expr_fmt_appendf(f, "phi");
      if (s.def->bit_size != 32)
         expr_fmt_appendf(f, "@%u", s.def->bit_size);
      if (depth == 0) {
         expr_fmt_appendf(f, "(...)");
         return;
      }
      expr_fmt_appendf(f, "(");
      unsigned idx = 0;
      nir_foreach_phi_src(psrc, phi) {
         if (idx > 0)
            expr_fmt_appendf(f, ",");
         if (idx >= 4) {
            expr_fmt_appendf(f, "...");
            break;
         }
         format_nir_offset_expr_rec(f, nir_get_scalar(psrc->src.ssa, s.comp),
                                    depth - 1);
         idx++;
      }
      expr_fmt_appendf(f, ")");
      return;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      expr_fmt_appendf(f, "intr:%s", nir_intrinsic_infos[intr->intrinsic].name);
      if (s.def->bit_size != 32)
         expr_fmt_appendf(f, "@%u", s.def->bit_size);
      return;
   }
   case nir_instr_type_undef:
      expr_fmt_appendf(f, "undef");
      return;
   case nir_instr_type_tex:
      expr_fmt_appendf(f, "tex");
      return;
   default:
      expr_fmt_appendf(f, "instr:%d", instr->type);
      return;
   }
}

static void
format_nir_offset_expr(nir_scalar s, char *buf, size_t cap, unsigned depth)
{
   if (cap == 0)
      return;
   buf[0] = '\0';
   struct expr_fmt_buf f = { .buf = buf, .cap = cap, .len = 0 };
   format_nir_offset_expr_rec(&f, s, depth);
}

static void
taint_byte_range(BITSET_WORD *tainted, uint32_t num_words,
                 uint64_t byte_lo, uint64_t byte_hi)
{
   if (byte_lo >= byte_hi)
      return;
   uint32_t w_lo = (uint32_t)MIN2((uint64_t)num_words, byte_lo / 4);
   uint32_t w_hi = (uint32_t)MIN2((uint64_t)num_words, (byte_hi + 3) / 4);
   for (uint32_t w = w_lo; w < w_hi; ++w)
      BITSET_SET(tainted, w);
}

static bool
try_taint_strided_access(nir_shader *shader, BITSET_WORD *tainted,
                         uint32_t num_words, nir_scalar off_s,
                         uint64_t access_bytes)
{
   uint64_t base = 0, stride = 0;
   uint32_t idx_lo = 0, idx_hi = 0;
   if (!match_strided_offset(off_s, &base, &stride, &idx_lo, &idx_hi, NULL,
                             false, 0))
      return false;

   if (stride <= access_bytes)
      return false;

   /* Checked 64-bit bounds across the full enumerated superset: require every
    * span [off_k, off_k + access_bytes) to stay in-frame without 32-bit wrap. */
   const uint64_t max_off = base + stride * (uint64_t)idx_hi;
   const uint64_t max_end = max_off + access_bytes;
   if (max_end > UINT32_MAX || max_end > shader->scratch_size)
      return false;

   const uint32_t count = idx_hi - idx_lo + 1u;
   for (uint32_t i = 0; i < count; ++i) {
      const uint64_t off_k = base + stride * ((uint64_t)idx_lo + i);
      taint_byte_range(tainted, num_words, off_k, off_k + access_bytes);
   }
   return true;
}

static bool
shader_has_scratch(nir_shader *shader, bool *out_indirect)
{
   bool any = false, indirect = false;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scratch) {
               any = true;
               indirect |= !nir_src_is_const(intr->src[0]);
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               any = true;
               indirect |= !nir_src_is_const(intr->src[1]);
            }
         }
      }
   }
   if (out_indirect)
      *out_indirect = indirect;
   return any;
}

static bool
store_scratch_val_is_const(const nir_intrinsic_instr *intr)
{
   const unsigned wmask = nir_intrinsic_write_mask(intr);
   if (wmask == 0)
      return false;
   u_foreach_bit(c, wmask) {
      if (c >= intr->src[0].ssa->num_components)
         break;
      if (!nir_scalar_is_const(nir_scalar_resolved(intr->src[0].ssa, c)))
         return false;
   }
   return true;
}

static void
count_scratch_ldst(nir_shader *shader, unsigned *const_ld, unsigned *const_st,
                   unsigned *dyn_ld, unsigned *dyn_st,
                   unsigned *const_val_st)
{
   *const_ld = *const_st = *dyn_ld = *dyn_st = 0;
   if (const_val_st)
      *const_val_st = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scratch) {
               if (nir_src_is_const(intr->src[0]))
                  (*const_ld)++;
               else
                  (*dyn_ld)++;
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               if (nir_src_is_const(intr->src[1]))
                  (*const_st)++;
               else
                  (*dyn_st)++;
               if (const_val_st && store_scratch_val_is_const(intr))
                  (*const_val_st)++;
            }
         }
      }
   }
}

struct small_scratch_load_exp {
   nir_intrinsic_instr *intr;
   nir_scalar idx_s;
   uint32_t idx_lo;
   unsigned count;
   unsigned bit_size;
   uint64_t access_bytes;
   uint32_t offsets[MAX_SMALL_ARRAY_BCSEL_ELEMS];
   bool dropped;
};

static bool
byte_range_overlaps_bitset(const BITSET_WORD *bits, uint32_t num_words,
                           uint64_t byte_lo, uint64_t byte_hi)
{
   if (byte_lo >= byte_hi)
      return false;
   uint32_t w_lo = (uint32_t)MIN2((uint64_t)num_words, byte_lo / 4);
   uint32_t w_hi = (uint32_t)MIN2((uint64_t)num_words, (byte_hi + 3) / 4);
   for (uint32_t w = w_lo; w < w_hi; ++w) {
      if (BITSET_TEST(bits, w))
         return true;
   }
   return false;
}

static bool
taint_dynamic_access(nir_shader *shader, struct hash_table *range_ht,
                     BITSET_WORD *tainted, uint32_t num_words,
                     nir_scalar off_s, uint64_t access_bytes)
{
   if (try_taint_strided_access(shader, tainted, num_words, off_s,
                                access_bytes))
      return true;
   nir_phi_instr *visited[MAX_RANGE_DEPTH];
   unsigned budget = MAX_RANGE_VISITS;
   uint32_t off_lo = 0, off_hi = UINT32_MAX;
   scratch_offset_bounds(shader, range_ht, off_s, &off_lo, &off_hi, visited, 0,
                         0, &budget, NULL);
   uint64_t byte_hi = (uint64_t)off_hi + access_bytes;
   if (byte_hi > UINT32_MAX)
      return false;
   taint_byte_range(tainted, num_words, off_lo, byte_hi);
   return true;
}

/* Expand read-only-dynamic load_scratch ops whose offset is proven to select
 * among <= 4 in-frame, naturally aligned constant slots disjoint from every
 * dynamic store into constant load_scratch ops combined with bcsel. Downstream
 * promotion (nir_lower_scratch_to_var or partial slot_vars) then eliminates
 * both the constant stores and expanded loads into SSA registers. */
static bool
expand_small_readonly_scratch_loads(nir_shader *shader, nir_function_impl *impl,
                                    unsigned *out_expanded)
{
   if (out_expanded)
      *out_expanded = 0;

   void *mem_ctx = ralloc_context(NULL);
   const uint32_t num_words = DIV_ROUND_UP(shader->scratch_size, 4);
   const unsigned bwords = BITSET_WORDS(num_words);
   BITSET_WORD *dyn_store_tainted = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   BITSET_WORD *unexpanded_tainted = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   BITSET_WORD *const_non32_tainted = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   struct hash_table *range_ht = _mesa_pointer_hash_table_create(mem_ctx);

   bool any_dyn_store = false;
   bool fail_closed = false;

   /* Pass 1: conservatively taint every word any dynamic store_scratch can
    * touch (failing closed on any unbounded/wrapping dynamic store), and track
    * sub-32-bit or unaligned constant accesses for partial-promotion checks. */
   nir_foreach_block(block, impl) {
      if (fail_closed)
         break;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components
                     : intr->def.num_components;
         if (bit_size < 8 || (bit_size % 8) != 0 || num_comps == 0) {
            fail_closed = true;
            break;
         }
         const uint64_t access_bytes = (uint64_t)(bit_size / 8) * num_comps;

         if (nir_src_is_const(*off_src)) {
            const uint64_t const_off = nir_src_as_uint(*off_src);
            const bool clean32 =
               (const_off % 4 == 0) &&
               (bit_size == 32 || bit_size == 64) &&
               (const_off + access_bytes <= shader->scratch_size);
            if (!clean32)
               taint_byte_range(const_non32_tainted, num_words, const_off,
                                const_off + access_bytes);
         } else if (is_store) {
            any_dyn_store = true;
            nir_scalar off_s = nir_get_scalar(off_src->ssa, 0);
            if (!taint_dynamic_access(shader, range_ht, dyn_store_tainted,
                                      num_words, off_s, access_bytes)) {
               fail_closed = true;
               break;
            }
         }
      }
   }

   if (fail_closed) {
      ralloc_free(mem_ctx);
      return false;
   }

   memcpy(unexpanded_tainted, dyn_store_tainted, bwords * sizeof(BITSET_WORD));

   /* Pass 2: collect candidate <= 4-choice dynamic load_scratch ops. */
   struct util_dynarray candidates;
   util_dynarray_init(&candidates, mem_ctx);
   unsigned total_emitted = 0;
   bool any_unexpanded_indirect = any_dyn_store;
   bool unexpanded_unbounded = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch ||
             nir_src_is_const(intr->src[0]))
            continue;

         const unsigned bit_size = intr->def.bit_size;
         const unsigned num_comps = intr->def.num_components;
         const uint64_t elem_bytes = bit_size / 8;
         const uint64_t access_bytes = elem_bytes * num_comps;
         nir_scalar off_s = nir_get_scalar(intr->src[0].ssa, 0);

         bool ok = !(nir_intrinsic_access(intr) &
                     (ACCESS_VOLATILE | ACCESS_COHERENT)) &&
                   (bit_size == 8 || bit_size == 16 || bit_size == 32 ||
                    bit_size == 64) &&
                   num_comps >= 1 && num_comps <= 4 &&
                   access_bytes > 0 && access_bytes <= 16;

         uint64_t base = 0, stride = 0;
         uint32_t idx_lo = 0, idx_hi = 0;
         nir_scalar idx_s = { .def = NULL, .comp = 0 };
         if (ok) {
            ok = match_strided_offset(off_s, &base, &stride, &idx_lo, &idx_hi,
                                      &idx_s, true, 0) &&
                 idx_s.def != NULL && idx_s.def->bit_size == 32 &&
                 idx_lo <= idx_hi;
         }

         uint64_t count = ok ? ((uint64_t)idx_hi - (uint64_t)idx_lo + 1u) : 0;
         if (ok && (count == 0 || count > MAX_SMALL_ARRAY_BCSEL_ELEMS ||
                    total_emitted + count > MAX_SMALL_ARRAY_BCSEL_TOTAL_LOADS))
            ok = false;

         struct small_scratch_load_exp exp = {
            .intr = intr,
            .idx_s = idx_s,
            .idx_lo = idx_lo,
            .count = (unsigned)count,
            .bit_size = bit_size,
            .access_bytes = access_bytes,
         };

         if (ok) {
            const uint64_t req_align = MIN2(elem_bytes, (uint64_t)4);
            for (unsigned i = 0; i < exp.count; ++i) {
               const uint64_t off_k = base + stride * ((uint64_t)idx_lo + i);
               const uint64_t end_k = off_k + access_bytes;
               if (end_k > UINT32_MAX || end_k > shader->scratch_size ||
                   (off_k % req_align) != 0 ||
                   byte_range_overlaps_bitset(dyn_store_tainted, num_words,
                                              off_k, end_k)) {
                  ok = false;
                  break;
               }
               exp.offsets[i] = (uint32_t)off_k;
            }
         }

         if (ok) {
            util_dynarray_append(&candidates, exp);
            total_emitted += exp.count;
         } else {
            any_unexpanded_indirect = true;
            if (!taint_dynamic_access(shader, range_ht, unexpanded_tainted,
                                      num_words, off_s, access_bytes))
               unexpanded_unbounded = true;
         }
      }
   }

   /* Pass 3: if any indirect scratch remains after expansion, drop candidates
    * that partial promotion cannot promote to SSA (sub-32-bit, overlapping an
    * unexpanded dynamic access, or overlapping a sub-32-bit/unaligned constant
    * access), iterating to a fixed point so we never bloat unpromoted loads. */
   if (any_unexpanded_indirect) {
      if (unexpanded_unbounded) {
         util_dynarray_foreach(&candidates, struct small_scratch_load_exp, e)
            e->dropped = true;
      } else {
         bool changed;
         do {
            changed = false;
            util_dynarray_foreach(&candidates, struct small_scratch_load_exp, e) {
               if (e->dropped)
                  continue;
               bool promotable = (e->bit_size == 32 || e->bit_size == 64);
               for (unsigned i = 0; promotable && i < e->count; ++i) {
                  const uint64_t off_k = e->offsets[i];
                  const uint64_t end_k = off_k + e->access_bytes;
                  if ((off_k % 4) != 0 ||
                      byte_range_overlaps_bitset(unexpanded_tainted, num_words,
                                                 off_k, end_k) ||
                      byte_range_overlaps_bitset(const_non32_tainted, num_words,
                                                 off_k, end_k))
                     promotable = false;
               }
               if (!promotable) {
                  e->dropped = true;
                  changed = true;
                  for (unsigned i = 0; i < e->count; ++i) {
                     taint_byte_range(unexpanded_tainted, num_words,
                                      e->offsets[i],
                                      (uint64_t)e->offsets[i] + e->access_bytes);
                  }
               }
            }
         } while (changed);
      }
   }

   unsigned expanded = 0;
   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&candidates, struct small_scratch_load_exp, e) {
      if (e->dropped)
         continue;
      b.cursor = nir_before_instr(&e->intr->instr);
      nir_def *vals[MAX_SMALL_ARRAY_BCSEL_ELEMS];
      for (unsigned i = 0; i < e->count; ++i) {
         const uint32_t off = e->offsets[i];
         vals[i] = nir_load_scratch(&b, e->intr->def.num_components,
                                    e->intr->def.bit_size,
                                    nir_imm_int(&b, off),
                                    .access = nir_intrinsic_access(e->intr),
                                    .align_mul = const_offset_align_mul(off),
                                    .align_offset = 0);
      }
      nir_def *idx = nir_channel(&b, e->idx_s.def, e->idx_s.comp);
      nir_def *res =
         emit_uindex_bcsel_select(&b, idx, e->idx_lo, e->count, vals);
      nir_def_rewrite_uses(&e->intr->def, res);
      nir_instr_remove(&e->intr->instr);
      expanded++;
   }

   ralloc_free(mem_ctx);
   if (out_expanded)
      *out_expanded = expanded;
   if (expanded > 0) {
      nir_progress(true, impl, nir_metadata_control_flow);
      return true;
   }
   return false;
}

bool
hk_nir_promote_disjoint_scratch(nir_shader *shader)
{
   const bool log_stats = debug_get_option_hk_m5_rt_scratch_stats();
   const uint32_t scratch_in_B = shader->scratch_size;
   const char *sname = shader->info.name ? shader->info.name : "rt";

   if (exec_list_length(&shader->functions) != 1 ||
       shader->scratch_size == 0 ||
       shader->scratch_size > MAX_PROMOTE_SCRATCH_BYTES) {
      if (log_stats) {
         const char *reason =
            exec_list_length(&shader->functions) != 1 ? "multi_func" :
            shader->scratch_size == 0 ? "zero_scratch" : "exceeds_max_scratch";
         fprintf(stderr,
                 "[rt-scratch] %s extent=%u->%u fail=%s\n",
                 sname, scratch_in_B, shader->scratch_size, reason);
      }
      return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return false;

   unsigned folded_bcsel = 0;
   bool folded = fold_const_bcsel_scratch(shader, impl, &folded_bcsel);

   unsigned bcsel_exp = 0;
   bool has_ind = false;
   if (shader_has_scratch(shader, &has_ind) && has_ind)
      folded |= expand_small_readonly_scratch_loads(shader, impl, &bcsel_exp);

   bool indirect = false;
   if (!shader_has_scratch(shader, &indirect)) {
      shader->scratch_size = 0;
      if (log_stats) {
         fprintf(stderr,
                 "[rt-scratch] %s extent=%u->0 folded=%u bcsel_exp=%u "
                 "fail=empty_after_fold\n",
                 sname, scratch_in_B, folded_bcsel, bcsel_exp);
      }
      return folded;
   }
   if (!indirect) {
      NIR_PASS(_, shader, nir_lower_scratch_to_var);
      if (log_stats) {
         unsigned cld, cst, dld, dst, cvst;
         count_scratch_ldst(shader, &cld, &cst, &dld, &dst, &cvst);
         fprintf(stderr,
                 "[rt-scratch] %s extent=%u->%u folded=%u bcsel_exp=%u "
                 "full_lower=1 res_c=%u/%u res_d=%u/%u const_val_st=%u "
                 "const_B=%u fail=none\n",
                 sname, scratch_in_B, shader->scratch_size, folded_bcsel,
                 bcsel_exp, cld, cst, dld, dst, cvst,
                 shader->constant_data_size);
      }
      return true;
   }

   void *mem_ctx = ralloc_context(NULL);
   const uint32_t num_words = DIV_ROUND_UP(shader->scratch_size, 4);
   const unsigned bwords = BITSET_WORDS(num_words);
   BITSET_WORD *tainted = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   BITSET_WORD *static_used = rzalloc_array(mem_ctx, BITSET_WORD, bwords);
   struct hash_table *range_ht = _mesa_pointer_hash_table_create(mem_ctx);

   unsigned pre_c_ld = 0, pre_c_st = 0, pre_d_ld = 0, pre_d_st = 0;
   unsigned strided_tainted = 0, interval_tainted = 0;
   const char *first_fail = "none";
   nir_scalar fail_off_s = { .def = NULL, .comp = 0 };

   bool fail_closed = false;
   nir_foreach_block(block, impl) {
      if (fail_closed)
         break;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         if (bit_size < 8 || (bit_size % 8) != 0 || num_comps == 0) {
            first_fail = "unsupported_width";
            fail_closed = true;
            break;
         }
         const uint64_t elem_bytes = bit_size / 8;
         const uint64_t access_bytes = elem_bytes * num_comps;

         if (!nir_src_is_const(*off_src)) {
            if (is_store)
               pre_d_st++;
            else
               pre_d_ld++;
            nir_scalar off_s = nir_get_scalar(off_src->ssa, 0);
            if (try_taint_strided_access(shader, tainted, num_words, off_s,
                                         access_bytes)) {
               strided_tainted++;
            } else {
               nir_phi_instr *visited[MAX_RANGE_DEPTH];
               unsigned budget = MAX_RANGE_VISITS;
               uint32_t off_lo = 0, off_hi = UINT32_MAX;
               scratch_offset_bounds(shader, range_ht, off_s,
                                     &off_lo, &off_hi, visited, 0, 0, &budget,
                                     NULL);
               uint64_t byte_hi = (uint64_t)off_hi + access_bytes;
               if (byte_hi > UINT32_MAX) {
                  first_fail = "dynamic_offset_wrap_or_unbounded";
                  fail_off_s = off_s;
                  fail_closed = true;
                  break;
               }
               taint_byte_range(tainted, num_words, off_lo, byte_hi);
               interval_tainted++;
            }
         } else {
            if (is_store)
               pre_c_st++;
            else
               pre_c_ld++;
            const uint64_t const_off = nir_src_as_uint(*off_src);
            const bool clean_aligned =
               (const_off % 4 == 0) &&
               (bit_size == 32 || bit_size == 64) &&
               (const_off + access_bytes <= shader->scratch_size);
            if (!clean_aligned) {
               taint_byte_range(tainted, num_words, const_off,
                                const_off + access_bytes);
            } else {
               const unsigned wmask =
                  is_store ? nir_intrinsic_write_mask(intr)
                           : nir_component_mask(num_comps);
               const uint32_t base_w = (uint32_t)(const_off / 4);
               for (unsigned c = 0; c < num_comps; ++c) {
                  if (!(wmask & (1u << c)))
                     continue;
                  if (bit_size == 32) {
                     BITSET_SET(static_used, base_w + c);
                  } else {
                     BITSET_SET(static_used, base_w + 2 * c);
                     BITSET_SET(static_used, base_w + 2 * c + 1);
                  }
               }
            }
         }
      }
   }

   if (fail_closed) {
      if (log_stats) {
         unsigned cld, cst, dld, dst, cvst;
         count_scratch_ldst(shader, &cld, &cst, &dld, &dst, &cvst);
         char fail_expr[256] = "";
         if (fail_off_s.def)
            format_nir_offset_expr(fail_off_s, fail_expr, sizeof(fail_expr), 3);
         fprintf(stderr,
                 "[rt-scratch] %s extent=%u->%u folded=%u bcsel_exp=%u "
                 "pre_c=%u/%u pre_d=%u/%u "
                 "strided=%u interval=%u words=%u tainted=all promoted=0 "
                 "const_val_st=%u const_B=%u fail=%s%s%s\n",
                 sname, scratch_in_B, shader->scratch_size, folded_bcsel,
                 bcsel_exp, pre_c_ld, pre_c_st, pre_d_ld, pre_d_st,
                 strided_tainted, interval_tainted, num_words, cvst,
                 shader->constant_data_size, first_fail,
                 fail_expr[0] ? " expr=" : "", fail_expr);
      }
      ralloc_free(mem_ctx);
      return folded;
   }

   unsigned static_words = 0, tainted_words = 0, promoted_words = 0;
   bool any_promotable = false;
   nir_variable **slot_vars = rzalloc_array(mem_ctx, nir_variable *, num_words);
   for (uint32_t w = 0; w < num_words; ++w) {
      if (BITSET_TEST(tainted, w))
         tainted_words++;
      if (BITSET_TEST(static_used, w)) {
         static_words++;
         if (!BITSET_TEST(tainted, w)) {
            slot_vars[w] = nir_local_variable_create(impl, glsl_uint_type(),
                                                     "rt.scratch_slot");
            promoted_words++;
            any_promotable = true;
         }
      }
   }

   if (!any_promotable) {
      if (log_stats) {
         unsigned cld, cst, dld, dst, cvst;
         count_scratch_ldst(shader, &cld, &cst, &dld, &dst, &cvst);
         fprintf(stderr,
                 "[rt-scratch] %s extent=%u->%u folded=%u bcsel_exp=%u "
                 "pre_c=%u/%u pre_d=%u/%u "
                 "strided=%u interval=%u words=%u static=%u tainted=%u promoted=0 "
                 "res_c=%u/%u res_d=%u/%u const_val_st=%u const_B=%u "
                 "fail=no_promotable_words\n",
                 sname, scratch_in_B, shader->scratch_size, folded_bcsel,
                 bcsel_exp, pre_c_ld, pre_c_st, pre_d_ld, pre_d_st,
                 strided_tainted, interval_tainted, num_words, static_words,
                 tainted_words, pre_c_ld, pre_c_st, pre_d_ld, pre_d_st, cvst,
                 shader->constant_data_size);
      }
      ralloc_free(mem_ctx);
      return folded;
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         const bool is_store = intr->intrinsic == nir_intrinsic_store_scratch;
         nir_src *off_src = is_store ? &intr->src[1] : &intr->src[0];
         if (!nir_src_is_const(*off_src))
            continue;

         const unsigned bit_size =
            is_store ? intr->src[0].ssa->bit_size : intr->def.bit_size;
         const unsigned num_comps =
            is_store ? intr->src[0].ssa->num_components : intr->def.num_components;
         const uint64_t const_off = nir_src_as_uint(*off_src);
         const uint64_t access_bytes = (uint64_t)(bit_size / 8) * num_comps;
         if ((const_off % 4 != 0) ||
             (bit_size != 32 && bit_size != 64) ||
             (const_off + access_bytes > shader->scratch_size))
            continue;

         const unsigned wmask =
            is_store ? nir_intrinsic_write_mask(intr)
                     : nir_component_mask(num_comps);
         const uint32_t base_w = (uint32_t)(const_off / 4);
         bool touches_promoted = false;
         for (unsigned c = 0; c < num_comps; ++c) {
            if (!(wmask & (1u << c)))
               continue;
            if (bit_size == 32) {
               if (slot_vars[base_w + c]) {
                  touches_promoted = true;
                  break;
               }
            } else {
               if (slot_vars[base_w + 2 * c] || slot_vars[base_w + 2 * c + 1]) {
                  touches_promoted = true;
                  break;
               }
            }
         }
         if (!touches_promoted)
            continue;

         b.cursor = nir_before_instr(instr);
         if (!is_store) {
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < num_comps; ++c) {
               if (bit_size == 32) {
                  uint32_t w = base_w + c;
                  comps[c] = slot_vars[w]
                     ? nir_load_var(&b, slot_vars[w])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w),
                                        .align_mul = 4);
               } else {
                  uint32_t w0 = base_w + 2 * c, w1 = w0 + 1;
                  nir_def *lo = slot_vars[w0]
                     ? nir_load_var(&b, slot_vars[w0])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w0),
                                        .align_mul = 4);
                  nir_def *hi = slot_vars[w1]
                     ? nir_load_var(&b, slot_vars[w1])
                     : nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4 * w1),
                                        .align_mul = 4);
                  comps[c] = nir_pack_64_2x32_split(&b, lo, hi);
               }
            }
            nir_def_rewrite_uses(&intr->def, nir_vec(&b, comps, num_comps));
         } else {
            nir_def *val = intr->src[0].ssa;
            for (unsigned c = 0; c < num_comps; ++c) {
               if (!(wmask & (1u << c)))
                  continue;
               nir_def *cv = nir_channel(&b, val, c);
               if (bit_size == 32) {
                  uint32_t w = base_w + c;
                  if (slot_vars[w]) {
                     nir_store_var(&b, slot_vars[w], cv, 0x1);
                  } else {
                     nir_store_scratch(&b, cv, nir_imm_int(&b, 4 * w),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
               } else {
                  uint32_t w0 = base_w + 2 * c, w1 = w0 + 1;
                  nir_def *lo = nir_unpack_64_2x32_split_x(&b, cv);
                  nir_def *hi = nir_unpack_64_2x32_split_y(&b, cv);
                  if (slot_vars[w0]) {
                     nir_store_var(&b, slot_vars[w0], lo, 0x1);
                  } else {
                     nir_store_scratch(&b, lo, nir_imm_int(&b, 4 * w0),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
                  if (slot_vars[w1]) {
                     nir_store_var(&b, slot_vars[w1], hi, 0x1);
                  } else {
                     nir_store_scratch(&b, hi, nir_imm_int(&b, 4 * w1),
                                       .align_mul = 4, .write_mask = 0x1);
                  }
               }
            }
         }
         nir_instr_remove(instr);
      }
   }

   ralloc_free(mem_ctx);
   nir_progress(true, impl, nir_metadata_control_flow);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_copy_prop_vars);
      NIR_PASS(progress, shader, nir_lower_vars_to_ssa);
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_algebraic);
      NIR_PASS(progress, shader, nir_opt_copy_prop);
      NIR_PASS(progress, shader, nir_opt_cse);
      NIR_PASS(progress, shader, nir_opt_dce);
   } while (progress);
   NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   if (!shader_has_scratch(shader, NULL))
      shader->scratch_size = 0;

   if (log_stats) {
      unsigned post_c_ld, post_c_st, post_d_ld, post_d_st, post_cvst;
      count_scratch_ldst(shader, &post_c_ld, &post_c_st, &post_d_ld,
                         &post_d_st, &post_cvst);
      fprintf(stderr,
              "[rt-scratch] %s extent=%u->%u folded=%u bcsel_exp=%u "
              "pre_c=%u/%u pre_d=%u/%u "
              "strided=%u interval=%u words=%u static=%u tainted=%u promoted=%u "
              "res_c=%u/%u res_d=%u/%u const_val_st=%u const_B=%u fail=%s\n",
              sname, scratch_in_B, shader->scratch_size, folded_bcsel,
              bcsel_exp, pre_c_ld, pre_c_st, pre_d_ld, pre_d_st,
              strided_tainted, interval_tainted, num_words, static_words,
              tainted_words, promoted_words, post_c_ld, post_c_st, post_d_ld,
              post_d_st, post_cvst, shader->constant_data_size, first_fail);
   }

   return true;
}
