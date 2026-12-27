/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"

/*
 * Pressure-reducing fan-in hoisting for spilling shaders.
 *
 * Shaders with deferred packing or selection (for example, packing per-texture
 * coordinates and LOD fields into a single 32-bit word or selecting among
 * several earlier results in a tail block) often keep many independent values
 * live across dozens of intervening blocks only to reduce them to a single
 * scalar via pure side-effect-free ALU operations.
 *
 * When invoked as a spill-recovery pass, compute each pure instruction's
 * earliest dominating block (where all of its operands are already available
 * without crossing into a loop) and hoist pure fan-in cones whose hoisting
 * kills strictly more live register halves than the hoisted outputs keep live.
 */

#define MAX_CONE_INSTRS 192

static bool
is_cheap_invariant(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   }
   return false;
}

static bool
is_hoistable_pure(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;

   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_instance_id:
         return true;
      case nir_intrinsic_load_constant_agx: {
         const enum gl_access_qualifier acc = nir_intrinsic_access(intr);
         return (acc & (ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE)) ==
                (ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      }
      default:
         return false;
      }
   }

   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_uadd_sat:
      case nir_op_usub_sat:
      case nir_op_iadd_sat:
      case nir_op_isub_sat:
      case nir_op_imul:
      case nir_op_umul_high:
      case nir_op_imul_high:
      case nir_op_imadshl_agx:
      case nir_op_imsubshl_agx:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_inot:
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr:
      case nir_op_ubitfield_extract:
      case nir_op_ibitfield_extract:
      case nir_op_ubfe:
      case nir_op_extr_agx:
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_umin:
      case nir_op_umax:
      case nir_op_ineg:
      case nir_op_iabs:
      case nir_op_ieq:
      case nir_op_ine:
      case nir_op_ilt:
      case nir_op_ige:
      case nir_op_ult:
      case nir_op_uge:
      case nir_op_bcsel:
      case nir_op_b2i32:
      case nir_op_b2i16:
      case nir_op_i2i32:
      case nir_op_u2u32:
      case nir_op_i2i16:
      case nir_op_u2u16:
      case nir_op_b2b1:
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_pack_32_2x16_split:
      case nir_op_unpack_32_2x16_split_x:
      case nir_op_unpack_32_2x16_split_y:
      case nir_op_bounds_agx:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fmin_agx:
      case nir_op_fmax_agx:
      case nir_op_fsat:
      case nir_op_fabs:
      case nir_op_fneg:
      case nir_op_fround_even:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ftrunc:
      case nir_op_ffract:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_fexp2:
      case nir_op_flog2:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_f2f32:
      case nir_op_i2f32:
      case nir_op_u2f32:
      case nir_op_f2i32:
      case nir_op_f2u32:
      case nir_op_b2f32:
      case nir_op_b2f16:
      case nir_op_feq:
      case nir_op_fneu:
      case nir_op_flt:
      case nir_op_fge:
         return true;
      default:
         return false;
      }
   }

   default:
      return false;
   }
}

static unsigned
def_halves(const nir_def *def)
{
   return MAX2(1u, (def->bit_size * def->num_components + 15u) / 16u);
}

static unsigned
cf_node_loop_depth(const nir_cf_node *node)
{
   unsigned depth = 0;
   for (const nir_cf_node *p = node->parent; p; p = p->parent) {
      if (p->type == nir_cf_node_loop)
         depth++;
   }
   return depth;
}

struct earliest_ctx {
   nir_block **earliest;
   nir_block *cur_best;
   nir_block *orig_blk;
   bool ok;
};

static bool
earliest_src_cb(nir_src *src, void *state)
{
   struct earliest_ctx *c = state;
   nir_block *sb = c->earliest[src->ssa->index];
   if (!sb)
      sb = nir_def_instr(src->ssa)->block;
   if (!nir_block_dominates(sb, c->orig_blk)) {
      c->ok = false;
      return false;
   }
   if (sb->index > c->cur_best->index) {
      if (!nir_block_dominates(c->cur_best, sb)) {
         c->ok = false;
         return false;
      }
      c->cur_best = sb;
   }
   return true;
}

struct cone_build_ctx {
   nir_block *target;
   nir_block **earliest;
   nir_instr **cone;
   unsigned cone_count;
   nir_def **ext_inputs;
   unsigned ext_count;
   bool *in_cone;
   unsigned ssa_alloc;
   bool ok;
};

static bool
cone_src_cb(nir_src *src, void *state)
{
   struct cone_build_ctx *c = state;
   nir_def *d = src->ssa;
   nir_instr *pi = nir_def_instr(d);

   if (c->in_cone[d->index])
      return true;

   /* Already dominates target -> external input, stays where it is. */
   if (nir_block_dominates(pi->block, c->target)) {
      for (unsigned i = 0; i < c->ext_count; ++i) {
         if (c->ext_inputs[i] == d)
            return true;
      }
      if (c->ext_count >= MAX_CONE_INSTRS) {
         c->ok = false;
         return false;
      }
      c->ext_inputs[c->ext_count++] = d;
      return true;
   }

   /* Must be pulled along with the cone. */
   nir_block *eb = c->earliest[d->index];
   if (!is_hoistable_pure(pi) || !eb || !nir_block_dominates(eb, c->target) ||
       c->cone_count >= MAX_CONE_INSTRS) {
      c->ok = false;
      return false;
   }

   c->in_cone[d->index] = true;
   c->cone[c->cone_count++] = pi;
   return true;
}

static bool
has_use_outside_cone_after(const nir_def *def, const bool *in_cone,
                           nir_block *target)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         nir_if *nif = nir_src_use_if(use);
         nir_block *prev = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
         if (prev->index > target->index)
            return true;
         continue;
      }
      nir_instr *u = nir_src_use_instr(use);
      nir_def *udef = nir_instr_def(u);
      if (udef && in_cone[udef->index])
         continue;
      if (u->block->index > target->index)
         return true;
   }
   return false;
}

static bool
has_any_use_outside_cone(const nir_def *def, const bool *in_cone)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return true;
      nir_instr *u = nir_src_use_instr(use);
      nir_def *udef = nir_instr_def(u);
      if (!udef || !in_cone[udef->index])
         return true;
   }
   return false;
}

struct place_ctx {
   nir_block *best;
   nir_block *orig_blk;
   bool ok;
};

static bool
place_src_cb(nir_src *src, void *state)
{
   struct place_ctx *c = state;
   nir_block *sb = nir_def_instr(src->ssa)->block;
   if (!nir_block_dominates(sb, c->orig_blk)) {
      c->ok = false;
      return false;
   }
   if (sb->index > c->best->index) {
      if (!nir_block_dominates(c->best, sb)) {
         c->ok = false;
         return false;
      }
      c->best = sb;
   }
   return true;
}

static bool
hoist_fanin_impl(nir_function_impl *impl)
{
   if (exec_list_is_singular(&impl->body))
      return false;

   nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_block_index |
                                 nir_metadata_instr_index);
   nir_index_ssa_defs(impl);

   const unsigned nr_blocks = impl->num_blocks;
   const unsigned ssa_alloc = impl->ssa_alloc;
   if (nr_blocks < 2 || ssa_alloc == 0)
      return false;

   unsigned stack_loop_depth[256];
   uint32_t stack_block_next_idx[256];
   nir_block *stack_earliest[2048];
   bool stack_in_cone[2048];

   unsigned *loop_depth = nr_blocks <= ARRAY_SIZE(stack_loop_depth)
                             ? stack_loop_depth
                             : malloc(nr_blocks * sizeof(*loop_depth));
   uint32_t *block_next_idx =
      nr_blocks <= ARRAY_SIZE(stack_block_next_idx)
         ? stack_block_next_idx
         : malloc(nr_blocks * sizeof(*block_next_idx));
   nir_block **earliest = ssa_alloc <= ARRAY_SIZE(stack_earliest)
                             ? stack_earliest
                             : calloc(ssa_alloc, sizeof(*earliest));
   bool *in_cone = ssa_alloc <= ARRAY_SIZE(stack_in_cone)
                      ? stack_in_cone
                      : calloc(ssa_alloc, sizeof(*in_cone));

   if (!loop_depth || !block_next_idx || !earliest || !in_cone) {
      if (loop_depth != stack_loop_depth)
         free(loop_depth);
      if (block_next_idx != stack_block_next_idx)
         free(block_next_idx);
      if (earliest != stack_earliest)
         free(earliest);
      if (in_cone != stack_in_cone)
         free(in_cone);
      return false;
   }

   if (in_cone == stack_in_cone)
      memset(in_cone, 0, ssa_alloc * sizeof(*in_cone));

   nir_instr *cone[MAX_CONE_INSTRS];
   nir_def *ext_inputs[MAX_CONE_INSTRS];

   /* Hoisting only moves existing instructions across existing blocks without
    * adding blocks or SSA definitions, so loop depth, SSA indices, and the
    * per-block next instruction index counter remain valid across iterations.
    */
   nir_foreach_block(block, impl) {
      loop_depth[block->index] = cf_node_loop_depth(&block->cf_node);
      nir_instr *last = nir_block_last_instr(block);
      block_next_idx[block->index] = last ? last->index + 1 : 0;
   }

   nir_block *entry = nir_start_block(impl);
   struct util_dynarray work = UTIL_DYNARRAY_INIT;
   bool impl_progress = false;

   /* Run up to four passes so hoisted packs expose enclosing selection
    * chains whose selector can now hoist together with them. */
   for (unsigned iter = 0; iter < 4; ++iter) {
      if (iter > 0 || earliest == stack_earliest)
         memset(earliest, 0, ssa_alloc * sizeof(*earliest));

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;
            if (!is_hoistable_pure(instr) || loop_depth[block->index] > 0) {
               earliest[def->index] = block;
               continue;
            }
            struct earliest_ctx ec = {
               .earliest = earliest,
               .cur_best = entry,
               .orig_blk = block,
               .ok = true,
            };
            nir_foreach_src(instr, earliest_src_cb, &ec);
            if (!ec.ok ||
                loop_depth[ec.cur_best->index] > loop_depth[block->index] ||
                !nir_block_dominates(ec.cur_best, block))
               earliest[def->index] = block;
            else
               earliest[def->index] = ec.cur_best;
         }
      }

      bool iter_progress = false;

      /* Collect candidate blocks (outside loops, strictly dominated by entry). */
      nir_foreach_block(block, impl) {
         if (block == entry || loop_depth[block->index] > 0)
            continue;

         /* Snapshot instructions in this block because hoisting moves
          * instructions out of the block (and possibly out of dominating
          * intermediate blocks). */
         util_dynarray_clear(&work);
         nir_foreach_instr(instr, block)
            util_dynarray_append(&work, instr);

         util_dynarray_foreach(&work, nir_instr *, ip) {
            nir_instr *root = *ip;
            if (root->block != block)
               continue;

            nir_def *rdef = nir_instr_def(root);
            if (!rdef || !is_hoistable_pure(root) || is_cheap_invariant(root))
               continue;

            nir_block *target = earliest[rdef->index];
            if (!target || target == block || loop_depth[target->index] > 0 ||
                !nir_block_dominates(target, block))
               continue;

            struct cone_build_ctx cb = {
               .target = target,
               .earliest = earliest,
               .cone = cone,
               .cone_count = 0,
               .ext_inputs = ext_inputs,
               .ext_count = 0,
               .in_cone = in_cone,
               .ssa_alloc = ssa_alloc,
               .ok = true,
            };

            in_cone[rdef->index] = true;
            cone[cb.cone_count++] = root;

            for (unsigned qi = 0; qi < cb.cone_count && cb.ok; ++qi)
               nir_foreach_src(cone[qi], cone_src_cb, &cb);

            if (cb.ok && cb.ext_count > 0) {
               unsigned killed_halves = 0;
               for (unsigned i = 0; i < cb.ext_count; ++i) {
                  nir_def *x = cb.ext_inputs[i];
                  if (is_cheap_invariant(nir_def_instr(x)))
                     continue;
                  if (!has_use_outside_cone_after(x, in_cone, target))
                     killed_halves += def_halves(x);
               }

               unsigned added_halves = 0;
               for (unsigned i = 0; i < cb.cone_count; ++i) {
                  nir_instr *ci = cb.cone[i];
                  if (is_cheap_invariant(ci))
                     continue;
                  nir_def *cd = nir_instr_def(ci);
                  if (cd && has_any_use_outside_cone(cd, in_cone))
                     added_halves += def_halves(cd);
               }

               if (killed_halves >= added_halves + 2) {
                  /* Sort cone in original (block->index, instr->index) order so
                   * every definition moves before its consumers. */
                  for (unsigned i = 1; i < cb.cone_count; ++i) {
                     nir_instr *key = cb.cone[i];
                     unsigned j = i;
                     while (j > 0) {
                        nir_instr *prev = cb.cone[j - 1];
                        bool prev_after =
                           prev->block->index > key->block->index ||
                           (prev->block->index == key->block->index &&
                            prev->index > key->index);
                        if (!prev_after)
                           break;
                        cb.cone[j] = prev;
                        j--;
                     }
                     cb.cone[j] = key;
                  }

                  bool moved_any = false;
                  for (unsigned i = 0; i < cb.cone_count; ++i) {
                     nir_instr *ci = cb.cone[i];
                     struct place_ctx pc = {
                        .best = entry,
                        .orig_blk = ci->block,
                        .ok = true,
                     };
                     nir_foreach_src(ci, place_src_cb, &pc);
                     nir_block *dest_blk =
                        (pc.ok && loop_depth[pc.best->index] <=
                                     loop_depth[ci->block->index] &&
                         nir_block_dominates(pc.best, ci->block))
                           ? pc.best
                           : ci->block;
                     if (ci->block != dest_blk) {
                        nir_instr_move(nir_after_block_before_jump(dest_blk),
                                       ci);
                        ci->index = block_next_idx[dest_blk->index]++;
                        moved_any = true;
                     }
                  }
                  if (moved_any) {
                     iter_progress = true;
                     impl_progress = true;
                  }
               }
            }

            for (unsigned i = 0; i < cb.cone_count; ++i) {
               nir_def *cd = nir_instr_def(cb.cone[i]);
               if (cd)
                  in_cone[cd->index] = false;
            }
         }
      }

      if (!iter_progress)
         break;
   }

   util_dynarray_fini(&work);
   if (loop_depth != stack_loop_depth)
      free(loop_depth);
   if (block_next_idx != stack_block_next_idx)
      free(block_next_idx);
   if (earliest != stack_earliest)
      free(earliest);
   if (in_cone != stack_in_cone)
      free(in_cone);
   return impl_progress;
}

bool
agx_nir_opt_hoist_fanin_alu(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || exec_list_is_singular(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = hoist_fanin_impl(impl);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
