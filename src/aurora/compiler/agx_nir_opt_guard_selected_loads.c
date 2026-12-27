/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"

/*
 * Two general control-flow / memory-access optimizations for AGX:
 *
 * 1. agx_nir_opt_guard_selected_loads:
 *    When a chain of scalar selects yields a fallback value whenever a base
 *    value already equals that fallback:
 *
 *       r = bcsel(c1, bcsel(c2, base_val, fallback), fallback)
 *
 *    then whenever bitwise (base_val == fallback), r is unconditionally equal
 *    to fallback regardless of c1, c2, and any instructions used exclusively
 *    to compute them. If that exclusive backward slice inside the same basic
 *    block contains at least two readonly, reorderable device loads (and no
 *    side effects, barriers, subgroup ops, or derivatives), wrap the slice in
 *    `if (base_val != fallback)` so invocations whose base value already
 *    matches the fallback skip those loads and address calculations.
 *
 * 2. agx_nir_opt_forward_merge_loads:
 *    Forward non-volatile, non-coherent raw-format store_agx values to
 *    matching load_agx instructions instead of round-tripping through global
 *    memory:
 *    - Within a single basic block, track the latest store_agx in a linear
 *      forward walk and forward it to matching load_agx instructions with no
 *      intervening aliasing store or synchronization instruction, and into
 *      the unaliased prefix of an immediately following `if` arm.
 *    - Across an if/else merge, when both arms end with matching store_agx
 *      instructions to the exact same base pointer, format, and canonical
 *      index expression, and the merge block re-reads that location before
 *      any intervening memory write or barrier, forward via a phi.
 */

static bool
is_readonly_reorderable_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      return !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }

   if (intr->intrinsic == nir_intrinsic_load_agx) {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      return (access & ACCESS_CAN_REORDER) && (access & ACCESS_NON_WRITEABLE) &&
             !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }

   return false;
}

static bool
instr_safe_for_guarded_slice(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;

   return is_readonly_reorderable_load(instr);
}

static bool
all_uses_in_slice(const nir_def *def, const BITSET_WORD *in_slice,
                  unsigned max_instr_idx)
{
   if (list_is_empty(&def->uses))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->index >= max_instr_idx || !BITSET_TEST(in_slice, user->index))
         return false;
   }
   return true;
}

static bool
try_guard_select_in_block(nir_builder *b, nir_block *block,
                          unsigned max_instr_idx, BITSET_WORD *in_slice,
                          struct set *guarded_roots)
{
   /* Walk backward so we catch the outermost select of a chain first. */
   nir_foreach_instr_reverse(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *root = nir_instr_as_alu(instr);
      if (root->op != nir_op_bcsel || root->def.num_components != 1 ||
          root->def.bit_size > 32 || _mesa_set_search(guarded_roots, root))
         continue;

      /* Identify a chain of selects sharing one fallback arm:
       *   bcsel(c1, bcsel(c2, ..., base_val, fallback), fallback)
       * or with the fallback in src[1] at any level. */
      for (unsigned fb_side = 2; fb_side >= 1; --fb_side) {
         nir_scalar fb_sc =
            nir_get_scalar(root->src[fb_side].src.ssa, root->src[fb_side].swizzle[0]);
         nir_scalar cur = nir_get_scalar(root->src[3 - fb_side].src.ssa,
                                         root->src[3 - fb_side].swizzle[0]);

         /* Collect intermediate selects in the chain. */
         nir_alu_instr *chain[8];
         unsigned chain_len = 0;
         chain[chain_len++] = root;

         while (chain_len < ARRAY_SIZE(chain) &&
                cur.def->num_components == 1 &&
                nir_def_block(cur.def) == block &&
                nir_scalar_is_alu(cur) &&
                nir_scalar_alu_op(cur) == nir_op_bcsel &&
                list_is_singular(&cur.def->uses)) {
            nir_alu_instr *inner = nir_def_as_alu(cur.def);
            nir_scalar s1 =
               nir_get_scalar(inner->src[1].src.ssa, inner->src[1].swizzle[0]);
            nir_scalar s2 =
               nir_get_scalar(inner->src[2].src.ssa, inner->src[2].swizzle[0]);

            if (nir_scalar_equal(s2, fb_sc)) {
               chain[chain_len++] = inner;
               cur = s1;
            } else if (nir_scalar_equal(s1, fb_sc)) {
               chain[chain_len++] = inner;
               cur = s2;
            } else {
               break;
            }
         }

         /* A lone select has no shared fallback. Guarding it can turn a
          * predicate such as "set this bit" into an extra divergent branch
          * around the loads that produce the condition. */
         if (chain_len < 2)
            continue;

         nir_def *base_val = cur.def;
         nir_def *fallback = fb_sc.def;
         if (base_val->num_components != 1 || fallback->num_components != 1 ||
             base_val->bit_size != root->def.bit_size ||
             fallback->bit_size != root->def.bit_size ||
             base_val == fallback)
            continue;

         /* Avoid guarding when base_val is already a constant (nothing to skip
          * dynamically unless base_val varies per invocation). */
         if (nir_def_instr(base_val)->type == nir_instr_type_load_const)
            continue;

         /* Close the exclusive backward slice in this block. */
         memset(in_slice, 0, BITSET_BYTES(max_instr_idx));
         for (unsigned i = 0; i < chain_len; ++i)
            BITSET_SET(in_slice, chain[i]->instr.index);

         unsigned slice_loads = 0;
         unsigned slice_count = chain_len;
         nir_foreach_instr_reverse(cand, block) {
            if (cand->index >= max_instr_idx || cand->index >= root->instr.index)
               continue;
            if (BITSET_TEST(in_slice, cand->index))
               continue;
            if (!instr_safe_for_guarded_slice(cand))
               continue;

            nir_def *def = nir_instr_def(cand);
            if (!def || def == base_val || def == fallback)
               continue;

            if (!all_uses_in_slice(def, in_slice, max_instr_idx))
               continue;

            BITSET_SET(in_slice, cand->index);
            slice_count++;
            if (is_readonly_reorderable_load(cand))
               slice_loads++;
         }

         if (slice_loads < 2 || slice_count > 128)
            continue;

         /* Collect slice instructions in forward program order. */
         nir_instr *ordered[128];
         unsigned n_ordered = 0;
         nir_foreach_instr(it, block) {
            if (it->index < max_instr_idx && BITSET_TEST(in_slice, it->index))
               ordered[n_ordered++] = it;
         }
         assert(n_ordered == slice_count);

         /* Insert `if (base_val != fallback)` right before `root`, move the
          * exclusive slice into the `then` branch, and merge via a phi. */
         b->cursor = nir_before_instr(&root->instr);
         nir_def *guard = nir_ine(b, base_val, fallback);
         nir_if *nif = nir_push_if(b, guard);
         nir_block *then_block = nir_if_first_then_block(nif);
         for (unsigned i = 0; i < n_ordered; ++i)
            nir_instr_move(nir_after_block(then_block), ordered[i]);
         nir_pop_if(b, nif);

         nir_def *merged = nir_if_phi(b, &root->def, fallback);
         nir_instr *phi_instr = nir_def_instr(merged);
         nir_foreach_use_including_if_safe(use, &root->def) {
            if (!nir_src_is_if(use) && nir_src_use_instr(use) == phi_instr)
               continue;
            nir_src_rewrite(use, merged);
         }
         _mesa_set_add(guarded_roots, root);
         return true;
      }
   }

   return false;
}

static bool
impl_has_guard_select_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      bool has_bcsel = false;
      unsigned loads = 0;
      nir_foreach_instr(instr, block) {
         if (!has_bcsel && instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
                alu->def.bit_size <= 32)
               has_bcsel = true;
         } else if (loads < 2 && is_readonly_reorderable_load(instr)) {
            loads++;
         }
         if (has_bcsel && loads >= 2)
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_guard_selected_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_guard_select_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      struct set *guarded_roots = _mesa_pointer_set_create(NULL);
      bool changed;
      do {
         changed = false;
         nir_metadata_require(impl, nir_metadata_dominance);
         nir_index_instrs(impl);
         unsigned max_idx = 0;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block)
               max_idx = MAX2(max_idx, instr->index + 1);
         }
         if (!max_idx)
            break;

         BITSET_WORD *in_slice = rzalloc_array(NULL, BITSET_WORD,
                                               BITSET_WORDS(max_idx));
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block_safe(block, impl) {
            if (nir_block_is_unreachable(block))
               continue;
            if (try_guard_select_in_block(&b, block, max_idx, in_slice,
                                          guarded_roots)) {
               changed = true;
               impl_progress = true;
               break;
            }
         }
         ralloc_free(in_slice);
      } while (changed);
      _mesa_set_destroy(guarded_roots, NULL);

      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

static bool instr_may_alias_or_sync(const nir_instr *instr);

static bool
is_diamond_shareable_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_constant_agx &&
       intr->intrinsic != nir_intrinsic_load_agx)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (!(access & ACCESS_NON_WRITEABLE) || !(access & ACCESS_CAN_REORDER) ||
       !(access & ACCESS_CAN_SPECULATE))
      return false;
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
      return false;

   return intr->def.bit_size <= 32 && intr->def.num_components <= 4;
}

static bool
diamond_alu_commutative(nir_op op)
{
   switch (op) {
   case nir_op_iadd:
   case nir_op_imul:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
      return true;
   default:
      return false;
   }
}

static bool
diamond_scalars_equal(nir_scalar a, nir_scalar b, nir_block *pre,
                      nir_block *then_blk, nir_block *merge_blk,
                      unsigned depth, unsigned *budget)
{
   if (*budget == 0)
      return false;
   (*budget)--;

   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);

   if (a.def->bit_size != b.def->bit_size)
      return false;

   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   if (a.def == b.def && a.comp == b.comp)
      return nir_block_dominates(nir_def_block(a.def), pre);

   if (depth == 0)
      return false;

   nir_instr *ia = nir_def_instr(a.def);
   nir_instr *ib = nir_def_instr(b.def);

   if (ia->type == nir_instr_type_intrinsic &&
       ib->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ina = nir_instr_as_intrinsic(ia);
      nir_intrinsic_instr *inb = nir_instr_as_intrinsic(ib);
      return ina->intrinsic == nir_intrinsic_load_preamble &&
             inb->intrinsic == nir_intrinsic_load_preamble &&
             nir_intrinsic_base(ina) == nir_intrinsic_base(inb) &&
             nir_intrinsic_preamble_class(ina) ==
                nir_intrinsic_preamble_class(inb) &&
             a.comp == b.comp && nir_block_dominates(ia->block, pre) &&
             nir_block_dominates(ib->block, pre);
   }

   if (ia->type != nir_instr_type_alu || ib->type != nir_instr_type_alu)
      return false;

   /* Non-dominating nodes on the `then` side must live in `then_blk` so we can
    * clone them into `pre`; on the `merge` side they must live in `merge_blk`
    * or dominate `pre`. */
   if (!nir_block_dominates(ia->block, pre) && ia->block != then_blk)
      return false;
   if (!nir_block_dominates(ib->block, pre) && ib->block != merge_blk)
      return false;

   nir_alu_instr *aa = nir_instr_as_alu(ia);
   nir_alu_instr *ab = nir_instr_as_alu(ib);
   if (aa->op != ab->op || aa->fp_math_ctrl != ab->fp_math_ctrl)
      return false;

   const nir_op_info *info = &nir_op_infos[aa->op];
   if (info->output_size > 1 && a.comp != b.comp)
      return false;

   if (info->num_inputs == 2 && info->input_sizes[0] == 0 &&
       info->input_sizes[1] == 0 && diamond_alu_commutative(aa->op)) {
      nir_scalar a0 = nir_get_scalar(aa->src[0].src.ssa, aa->src[0].swizzle[a.comp]);
      nir_scalar a1 = nir_get_scalar(aa->src[1].src.ssa, aa->src[1].swizzle[a.comp]);
      nir_scalar b0 = nir_get_scalar(ab->src[0].src.ssa, ab->src[0].swizzle[b.comp]);
      nir_scalar b1 = nir_get_scalar(ab->src[1].src.ssa, ab->src[1].swizzle[b.comp]);
      return (diamond_scalars_equal(a0, b0, pre, then_blk, merge_blk,
                                    depth - 1, budget) &&
              diamond_scalars_equal(a1, b1, pre, then_blk, merge_blk,
                                    depth - 1, budget)) ||
             (diamond_scalars_equal(a0, b1, pre, then_blk, merge_blk,
                                    depth - 1, budget) &&
              diamond_scalars_equal(a1, b0, pre, then_blk, merge_blk,
                                    depth - 1, budget));
   }

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (info->input_sizes[i] != 0) {
         for (unsigned c = 0; c < info->input_sizes[i]; ++c) {
            nir_scalar sa = nir_get_scalar(aa->src[i].src.ssa, aa->src[i].swizzle[c]);
            nir_scalar sb = nir_get_scalar(ab->src[i].src.ssa, ab->src[i].swizzle[c]);
            if (!diamond_scalars_equal(sa, sb, pre, then_blk, merge_blk,
                                       depth - 1, budget))
               return false;
         }
      } else {
         nir_scalar sa =
            nir_get_scalar(aa->src[i].src.ssa, aa->src[i].swizzle[a.comp]);
         nir_scalar sb =
            nir_get_scalar(ab->src[i].src.ssa, ab->src[i].swizzle[b.comp]);
         if (!diamond_scalars_equal(sa, sb, pre, then_blk, merge_blk,
                                    depth - 1, budget))
            return false;
      }
   }

   return true;
}

static bool
diamond_dag_cloneable(nir_def *def, nir_block *pre, nir_block *then_blk,
                      unsigned depth, unsigned *budget)
{
   if (*budget == 0)
      return false;
   (*budget)--;

   if (nir_block_dominates(nir_def_block(def), pre))
      return true;

   if (depth == 0)
      return false;

   nir_instr *instr = nir_def_instr(def);
   if (instr->block != then_blk)
      return false;

   if (instr->type == nir_instr_type_load_const)
      return true;

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (!diamond_dag_cloneable(alu->src[i].src.ssa, pre, then_blk, depth - 1,
                                 budget))
         return false;
   }

   return true;
}

static bool
diamond_loads_match(const nir_intrinsic_instr *then_ld,
                    const nir_intrinsic_instr *merge_ld, nir_block *pre,
                    nir_block *then_blk, nir_block *merge_blk)
{
   if (then_ld->intrinsic != merge_ld->intrinsic ||
       then_ld->def.num_components != merge_ld->def.num_components ||
       then_ld->def.bit_size != merge_ld->def.bit_size ||
       nir_intrinsic_base(then_ld) != nir_intrinsic_base(merge_ld) ||
       nir_intrinsic_format(then_ld) != nir_intrinsic_format(merge_ld) ||
       nir_intrinsic_sign_extend(then_ld) != nir_intrinsic_sign_extend(merge_ld) ||
       nir_intrinsic_access(then_ld) != nir_intrinsic_access(merge_ld))
      return false;

   if (nir_intrinsic_has_align_mul(then_ld) &&
       (nir_intrinsic_align_mul(then_ld) != nir_intrinsic_align_mul(merge_ld) ||
        nir_intrinsic_align_offset(then_ld) !=
           nir_intrinsic_align_offset(merge_ld)))
      return false;

   if (then_ld->src[0].ssa->num_components != 1 ||
       merge_ld->src[0].ssa->num_components != 1 ||
       then_ld->src[1].ssa->num_components != 1 ||
       merge_ld->src[1].ssa->num_components != 1)
      return false;

   unsigned clone_budget = 4096;
   if (!diamond_dag_cloneable(then_ld->src[0].ssa, pre, then_blk, 16,
                              &clone_budget) ||
       !diamond_dag_cloneable(then_ld->src[1].ssa, pre, then_blk, 16,
                              &clone_budget))
      return false;

   unsigned budget = 4096;
   return diamond_scalars_equal(nir_get_scalar(then_ld->src[0].ssa, 0),
                                nir_get_scalar(merge_ld->src[0].ssa, 0), pre,
                                then_blk, merge_blk, 16, &budget) &&
          diamond_scalars_equal(nir_get_scalar(then_ld->src[1].ssa, 0),
                                nir_get_scalar(merge_ld->src[1].ssa, 0), pre,
                                then_blk, merge_blk, 16, &budget);
}

static nir_def *
clone_diamond_dag(nir_builder *b, nir_def *def, nir_block *pre,
                  struct hash_table *remap)
{
   if (nir_block_dominates(nir_def_block(def), pre))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(remap, def);
   if (he)
      return he->data;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i)
         clone_diamond_dag(b, alu->src[i].src.ssa, pre, remap);
   }

   nir_instr *clone = nir_instr_clone_deep(b->shader, instr, remap);
   if (clone->type == nir_instr_type_alu) {
      nir_alu_instr *cloned_alu = nir_instr_as_alu(clone);
      cloned_alu->no_signed_wrap = false;
      cloned_alu->no_unsigned_wrap = false;
   }
   nir_builder_instr_insert(b, clone);
   nir_def *res = nir_instr_def(clone);
   _mesa_hash_table_insert(remap, def, res);
   return res;
}

static bool
try_share_diamond_in_merge(nir_builder *b, nir_block *merge)
{
   nir_cf_node *prev = nir_cf_node_prev(&merge->cf_node);
   if (!prev || prev->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(prev);
   nir_cf_node *pre_node = nir_cf_node_prev(&nif->cf_node);
   if (!pre_node || pre_node->type != nir_cf_node_block)
      return false;
   nir_block *pre = nir_cf_node_as_block(pre_node);

   /* Require an empty else arm, single-block straight-line then arm, and an
    * unconditional merge block postdominating the branch. */
   if (!exec_list_is_singular(&nif->else_list) ||
       !exec_list_is_singular(&nif->then_list))
      return false;

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   if (!exec_list_is_empty(&else_blk->instr_list) ||
       nir_block_ends_in_jump(then_blk))
      return false;

   if (util_dynarray_num_elements(&merge->predecessors, nir_block *) != 2)
      return false;
   bool has_then = false, has_else = false;
   util_dynarray_foreach(&merge->predecessors, nir_block *, pred) {
      has_then |= (*pred == then_blk);
      has_else |= (*pred == else_blk);
   }
   if (!has_then || !has_else)
      return false;

   /* Reject any discard, demote, barrier, aliasing store, or jump in then. */
   nir_intrinsic_instr *then_loads[32];
   unsigned n_then = 0;
   nir_foreach_instr(instr, then_blk) {
      if (instr->type == nir_instr_type_jump || instr_may_alias_or_sync(instr))
         return false;
      if (is_diamond_shareable_load(instr) && n_then < ARRAY_SIZE(then_loads))
         then_loads[n_then++] = nir_instr_as_intrinsic(instr);
   }
   if (!n_then)
      return false;

   /* Collect shareable loads in merge before any aliasing store, discard,
    * demote, or barrier. */
   nir_intrinsic_instr *merge_loads[32];
   unsigned n_merge = 0;
   nir_foreach_instr(instr, merge) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (instr->type == nir_instr_type_jump || instr_may_alias_or_sync(instr))
         break;
      if (is_diamond_shareable_load(instr) && n_merge < ARRAY_SIZE(merge_loads))
         merge_loads[n_merge++] = nir_instr_as_intrinsic(instr);
   }
   if (!n_merge)
      return false;

   bool progress = false;
   struct hash_table *remap = NULL;
   if (b) {
      remap = _mesa_pointer_hash_table_create(NULL);
      b->cursor = nir_after_block_before_jump(pre);
   }

   for (unsigned i = 0; i < n_then; ++i) {
      nir_intrinsic_instr *tld = then_loads[i];
      if (!tld)
         continue;

      /* Find all matching loads in merge (and any duplicate in then). */
      bool matched_any = false;
      for (unsigned j = 0; j < n_merge; ++j) {
         if (merge_loads[j] &&
             diamond_loads_match(tld, merge_loads[j], pre, then_blk, merge)) {
            matched_any = true;
            break;
         }
      }
      if (!matched_any)
         continue;

      if (!b)
         return true;

      /* Clone the address/index DAG into `pre`, then clone the load itself. */
      clone_diamond_dag(b, tld->src[0].ssa, pre, remap);
      clone_diamond_dag(b, tld->src[1].ssa, pre, remap);
      nir_instr *cloned_ld = nir_instr_clone_deep(b->shader, &tld->instr, remap);
      nir_builder_instr_insert(b, cloned_ld);
      nir_def *hoisted_def = nir_instr_def(cloned_ld);

      for (unsigned j = 0; j < n_merge; ++j) {
         if (merge_loads[j] &&
             diamond_loads_match(tld, merge_loads[j], pre, then_blk, merge)) {
            nir_def_replace(&merge_loads[j]->def, hoisted_def);
            merge_loads[j] = NULL;
         }
      }
      for (unsigned k = i + 1; k < n_then; ++k) {
         if (then_loads[k] &&
             diamond_loads_match(tld, then_loads[k], pre, then_blk, then_blk)) {
            nir_def_replace(&then_loads[k]->def, hoisted_def);
            then_loads[k] = NULL;
         }
      }
      nir_def_replace(&tld->def, hoisted_def);
      then_loads[i] = NULL;
      progress = true;
   }

   if (remap)
      _mesa_hash_table_destroy(remap, NULL);
   return progress;
}

static bool
cf_list_has_diamond_load_if(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (exec_list_is_singular(&nif->else_list) &&
             exec_list_is_singular(&nif->then_list)) {
            nir_block *then_blk = nir_if_first_then_block(nif);
            nir_block *else_blk = nir_if_first_else_block(nif);
            if (exec_list_is_empty(&else_blk->instr_list) &&
                !nir_block_ends_in_jump(then_blk)) {
               nir_foreach_instr(instr, then_blk) {
                  if (is_diamond_shareable_load(instr))
                     return true;
               }
            }
         } else {
            if (cf_list_has_diamond_load_if(&nif->then_list) ||
                cf_list_has_diamond_load_if(&nif->else_list))
               return true;
         }
      } else if (node->type == nir_cf_node_loop) {
         if (cf_list_has_diamond_load_if(&nir_cf_node_as_loop(node)->body))
            return true;
      }
   }
   return false;
}

bool
agx_nir_has_shareable_diamond_loads(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!cf_list_has_diamond_load_if(&impl->body))
      return false;

   nir_metadata_require(impl, nir_metadata_dominance);
   nir_foreach_block(block, impl) {
      if (nir_block_is_unreachable(block))
         continue;
      if (try_share_diamond_in_merge(NULL, block))
         return true;
   }

   return false;
}

bool
agx_nir_opt_share_diamond_guarded_loads(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!cf_list_has_diamond_load_if(&impl->body)) {
      nir_no_progress(impl);
      return false;
   }

   bool impl_progress = false;
   nir_metadata_require(impl, nir_metadata_dominance);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      if (nir_block_is_unreachable(block))
         continue;
      impl_progress |= try_share_diamond_in_merge(&b, block);
   }

   return nir_progress(impl_progress, impl, nir_metadata_control_flow);
}

/*
 * Canonical representation of a 32-bit integer address/index expression for
 * store-to-load forwarding across an if/else merge.
 *
 * A leaf is either:
 *   - a uniform preamble word identified by its half-register offset, or
 *   - an SSA scalar (def->index, comp).
 * A product term is either a single leaf (a, 0) or a sorted product of two
 * leaves (a, b), plus an additive constant.
 */
struct idx_atom {
   uint8_t kind; /* 0 = none, 1 = preamble_base, 2 = ssa, 3 = sum_hash */
   uint32_t a;
   uint32_t b;
};

struct idx_term {
   int32_t sign; /* +1 or -1 */
   struct idx_atom x;
   struct idx_atom y; /* kind=0 for linear leaf, else product x*y */
};

struct idx_expr {
   struct idx_term terms[16];
   unsigned n;
   uint32_t constant;
   bool valid;
};

static int
atom_cmp(struct idx_atom u, struct idx_atom v)
{
   if (u.kind != v.kind)
      return u.kind < v.kind ? -1 : 1;
   if (u.a != v.a)
      return u.a < v.a ? -1 : 1;
   if (u.b != v.b)
      return u.b < v.b ? -1 : 1;
   return 0;
}

static int
term_cmp(const void *pa, const void *pb)
{
   const struct idx_term *a = pa, *b = pb;
   int c = atom_cmp(a->x, b->x);
   if (c)
      return c;
   c = atom_cmp(a->y, b->y);
   if (c)
      return c;
   if (a->sign != b->sign)
      return a->sign < b->sign ? -1 : 1;
   return 0;
}

static struct idx_atom
scalar_atom(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble) {
         unsigned half_stride = DIV_ROUND_UP(intr->def.bit_size, 16);
         unsigned base = nir_intrinsic_base(intr) + s.comp * half_stride;
         return (struct idx_atom){.kind = 1, .a = base, .b = intr->def.bit_size};
      }
   }
   return (struct idx_atom){.kind = 2, .a = s.def->index, .b = s.comp};
}

static bool
expr_add_term(struct idx_expr *e, int32_t sign, struct idx_atom x,
              struct idx_atom y)
{
   if (y.kind && atom_cmp(x, y) > 0) {
      struct idx_atom tmp = x;
      x = y;
      y = tmp;
   }
   if (e->n >= ARRAY_SIZE(e->terms)) {
      e->valid = false;
      return false;
   }
   e->terms[e->n++] = (struct idx_term){.sign = sign, .x = x, .y = y};
   return true;
}

static void
parse_idx_expr(struct idx_expr *e, nir_scalar s, int32_t sign, unsigned depth);

static bool
parse_product(struct idx_expr *e, nir_scalar a, nir_scalar b, int32_t sign,
              unsigned depth)
{
   if (depth == 0)
      return false;

   /* Distribute over a small sum on either side: (p + q) * r = p*r + q*r. */
   struct idx_expr ea = {.valid = true};
   struct idx_expr eb = {.valid = true};
   parse_idx_expr(&ea, a, 1, depth - 1);
   parse_idx_expr(&eb, b, 1, depth - 1);
   if (!ea.valid || !eb.valid)
      return false;

   /* Reject quadratic+ nested products to keep expansion bounded. */
   for (unsigned i = 0; i < ea.n; ++i)
      if (ea.terms[i].y.kind)
         return false;
   for (unsigned j = 0; j < eb.n; ++j)
      if (eb.terms[j].y.kind)
         return false;

   struct idx_expr saved = *e;
   e->constant += (uint32_t)(sign * (int64_t)(ea.constant * eb.constant));

   if (eb.constant != 0) {
      /* Only handle constant 1/-1 trivially; otherwise bail to avoid scale factor. */
      if (eb.constant == 1) {
         for (unsigned i = 0; i < ea.n; ++i)
            expr_add_term(e, sign * ea.terms[i].sign, ea.terms[i].x,
                          (struct idx_atom){0});
      } else if (eb.constant == (uint32_t)-1) {
         for (unsigned i = 0; i < ea.n; ++i)
            expr_add_term(e, -sign * ea.terms[i].sign, ea.terms[i].x,
                          (struct idx_atom){0});
      } else if (ea.n > 0) {
         *e = saved;
         return false;
      }
   }
   if (ea.constant != 0) {
      if (ea.constant == 1) {
         for (unsigned j = 0; j < eb.n; ++j)
            expr_add_term(e, sign * eb.terms[j].sign, eb.terms[j].x,
                          (struct idx_atom){0});
      } else if (ea.constant == (uint32_t)-1) {
         for (unsigned j = 0; j < eb.n; ++j)
            expr_add_term(e, -sign * eb.terms[j].sign, eb.terms[j].x,
                          (struct idx_atom){0});
      } else if (eb.n > 0) {
         *e = saved;
         return false;
      }
   }

   for (unsigned i = 0; i < ea.n; ++i) {
      for (unsigned j = 0; j < eb.n; ++j) {
         if (!expr_add_term(e, sign * ea.terms[i].sign * eb.terms[j].sign,
                            ea.terms[i].x, eb.terms[j].x)) {
            *e = saved;
            return false;
         }
      }
   }
   if (!e->valid) {
      *e = saved;
      return false;
   }
   return true;
}

static void
parse_idx_expr(struct idx_expr *e, nir_scalar s, int32_t sign, unsigned depth)
{
   if (!e->valid)
      return;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      uint32_t c = nir_scalar_as_uint(s);
      e->constant += sign > 0 ? c : -c;
      return;
   }

   if (depth > 0 && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         parse_idx_expr(e, nir_scalar_chase_alu_src(s, 0), sign, depth - 1);
         parse_idx_expr(e, nir_scalar_chase_alu_src(s, 1), sign, depth - 1);
         return;
      } else if (op == nir_op_isub) {
         parse_idx_expr(e, nir_scalar_chase_alu_src(s, 0), sign, depth - 1);
         parse_idx_expr(e, nir_scalar_chase_alu_src(s, 1), -sign, depth - 1);
         return;
      } else if (op == nir_op_imul) {
         if (parse_product(e, nir_scalar_chase_alu_src(s, 0),
                           nir_scalar_chase_alu_src(s, 1), sign, depth - 1))
            return;
      } else if (op == nir_op_imadshl_agx) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
         if (nir_scalar_is_const(sh) && nir_scalar_as_uint(sh) == 0) {
            if (parse_product(e, nir_scalar_chase_alu_src(s, 0),
                              nir_scalar_chase_alu_src(s, 1), sign, depth - 1)) {
               parse_idx_expr(e, nir_scalar_chase_alu_src(s, 2), sign,
                              depth - 1);
               return;
            }
         }
      }
   }

   expr_add_term(e, sign, scalar_atom(s), (struct idx_atom){0});
}

static bool
same_index_expr(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;
   if (a->num_components != 1 || b->num_components != 1 ||
       a->bit_size != 32 || b->bit_size != 32)
      return false;

   struct idx_expr ea = {.valid = true};
   struct idx_expr eb = {.valid = true};
   parse_idx_expr(&ea, nir_get_scalar(a, 0), 1, 6);
   parse_idx_expr(&eb, nir_get_scalar(b, 0), 1, 6);
   if (!ea.valid || !eb.valid || ea.constant != eb.constant || ea.n != eb.n)
      return false;

   qsort(ea.terms, ea.n, sizeof(ea.terms[0]), term_cmp);
   qsort(eb.terms, eb.n, sizeof(eb.terms[0]), term_cmp);
   for (unsigned i = 0; i < ea.n; ++i) {
      if (term_cmp(&ea.terms[i], &eb.terms[i]) != 0)
         return false;
   }
   return true;
}

static bool
same_base_ptr(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;
   if (a->bit_size != b->bit_size || a->num_components != b->num_components)
      return false;

   nir_instr *ia = nir_def_instr(a);
   nir_instr *ib = nir_def_instr(b);
   if (ia->type == nir_instr_type_intrinsic &&
       ib->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ina = nir_instr_as_intrinsic(ia);
      nir_intrinsic_instr *inb = nir_instr_as_intrinsic(ib);
      if (ina->intrinsic == nir_intrinsic_load_preamble &&
          inb->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_base(ina) == nir_intrinsic_base(inb))
         return true;
   }
   if (ia->type == nir_instr_type_alu && ib->type == nir_instr_type_alu) {
      nir_alu_instr *aa = nir_instr_as_alu(ia);
      nir_alu_instr *ab = nir_instr_as_alu(ib);
      if (aa->op == nir_op_pack_64_2x32_split &&
          ab->op == nir_op_pack_64_2x32_split) {
         return atom_cmp(scalar_atom(nir_scalar_resolved(
                            aa->src[0].src.ssa, aa->src[0].swizzle[0])),
                         scalar_atom(nir_scalar_resolved(
                            ab->src[0].src.ssa, ab->src[0].swizzle[0]))) == 0 &&
                atom_cmp(scalar_atom(nir_scalar_resolved(
                            aa->src[1].src.ssa, aa->src[1].swizzle[0])),
                         scalar_atom(nir_scalar_resolved(
                            ab->src[1].src.ssa, ab->src[1].swizzle[0]))) == 0;
      }
   }
   return false;
}

static bool
instr_may_alias_or_sync(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return true;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_subgroup_invocation:
      return false;
   default:
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
}

static bool
is_raw_forwarding_format(enum pipe_format fmt, unsigned bit_size,
                         unsigned num_components)
{
   if (!util_format_is_pure_integer(fmt) ||
       util_format_get_blocksizebits(fmt) != bit_size * num_components)
      return false;

   const struct util_format_description *desc = util_format_description(fmt);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->nr_channels != num_components)
      return false;

   for (unsigned c = 0; c < num_components; ++c) {
      if (desc->channel[c].size != bit_size ||
          desc->channel[c].type == UTIL_FORMAT_TYPE_VOID)
         return false;
   }
   return true;
}

static bool
store_matches_load(const nir_intrinsic_instr *store,
                   const nir_intrinsic_instr *load)
{
   enum pipe_format fmt = nir_intrinsic_format(load);
   return (nir_intrinsic_access(store) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)) == 0 &&
          (nir_intrinsic_access(load) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)) == 0 &&
          is_raw_forwarding_format(fmt, load->def.bit_size,
                                   load->def.num_components) &&
          nir_intrinsic_base(store) == nir_intrinsic_base(load) &&
          nir_intrinsic_format(store) == fmt &&
          nir_intrinsic_sign_extend(store) == nir_intrinsic_sign_extend(load) &&
          store->src[0].ssa->bit_size == load->def.bit_size &&
          store->src[0].ssa->num_components == load->def.num_components &&
          same_base_ptr(store->src[1].ssa, load->src[0].ssa) &&
          same_index_expr(store->src[2].ssa, load->src[1].ssa);
}

static bool
forward_store_into_block_prefix(nir_intrinsic_instr *store, nir_block *block)
{
   bool progress = false;
   nir_foreach_instr_safe(instr, block) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_agx &&
             store_matches_load(store, intr)) {
            nir_def_replace(&intr->def, store->src[0].ssa);
            progress = true;
            continue;
         }
      }
      if (instr_may_alias_or_sync(instr))
         break;
   }
   return progress;
}

static nir_intrinsic_instr *
find_trailing_matching_store(nir_block *block, nir_intrinsic_instr *load)
{
   if (nir_block_ends_in_jump(block))
      return NULL;

   nir_foreach_instr_reverse(instr, block) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_agx) {
            if (store_matches_load(intr, load))
               return intr;
            return NULL;
         }
      }
      if (instr_may_alias_or_sync(instr))
         return NULL;
   }
   return NULL;
}

static bool
impl_has_store_and_load_agx(nir_function_impl *impl)
{
   bool has_store = false;
   bool has_load = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_store_agx)
            has_store = true;
         else if (op == nir_intrinsic_load_agx)
            has_load = true;
         if (has_store && has_load)
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_forward_merge_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_store_and_load_agx(impl)) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_index_ssa_defs(impl);

      nir_foreach_block(block, impl) {
         if (nir_block_is_unreachable(block))
            continue;
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if &&
             util_dynarray_num_elements(&block->predecessors, nir_block *) == 2) {
            nir_if *nif = nir_cf_node_as_if(prev);
            nir_block *then_blk = nir_if_last_then_block(nif);
            nir_block *else_blk = nir_if_last_else_block(nif);
            bool has_then = false, has_else = false;
            util_dynarray_foreach(&block->predecessors, nir_block *, pred) {
               has_then |= (*pred == then_blk);
               has_else |= (*pred == else_blk);
            }
            if (has_then && has_else) {
               nir_foreach_instr_safe(instr, block) {
                  if (instr->type == nir_instr_type_phi)
                     continue;

                  if (instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
                     if (load->intrinsic == nir_intrinsic_load_agx &&
                         !(nir_intrinsic_access(load) &
                           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))) {
                        if (is_raw_forwarding_format(
                               nir_intrinsic_format(load), load->def.bit_size,
                               load->def.num_components)) {
                           nir_intrinsic_instr *ts =
                              find_trailing_matching_store(then_blk, load);
                           nir_intrinsic_instr *es =
                              ts ? find_trailing_matching_store(else_blk, load)
                                 : NULL;
                           if (ts && es) {
                              nir_phi_instr *phi = nir_phi_instr_create(shader);
                              nir_def_init(&phi->instr, &phi->def,
                                           load->def.num_components,
                                           load->def.bit_size);
                              nir_phi_instr_add_src(phi, then_blk,
                                                    ts->src[0].ssa);
                              nir_phi_instr_add_src(phi, else_blk,
                                                    es->src[0].ssa);
                              nir_instr_insert_before_block(block, &phi->instr);
                              nir_def_replace(&load->def, &phi->def);
                              impl_progress = true;
                              continue;
                           }
                        }
                     }
                  }

                  if (instr_may_alias_or_sync(instr))
                     break;
               }
            }
         }

         /* Also forward same-block straight-line non-coherent store_agx to
          * subsequent load_agx of the identical address and format (for
          * example after unswitching a diamond outside a loop), and into the
          * unaliased prefix of an immediately following `if` arm. */
         nir_intrinsic_instr *cur_store = NULL;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_agx) {
                  cur_store = NULL;
                  enum pipe_format fmt = nir_intrinsic_format(intr);
                  if (!(nir_intrinsic_access(intr) &
                        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)) &&
                      is_raw_forwarding_format(
                         fmt, intr->src[0].ssa->bit_size,
                         intr->src[0].ssa->num_components))
                     cur_store = intr;
                  continue;
               }
               if (cur_store && intr->intrinsic == nir_intrinsic_load_agx &&
                   store_matches_load(cur_store, intr)) {
                  nir_def_replace(&intr->def, cur_store->src[0].ssa);
                  impl_progress = true;
                  continue;
               }
            }
            if (instr_may_alias_or_sync(instr))
               cur_store = NULL;
         }

         if (cur_store && !nir_block_ends_in_jump(block)) {
            nir_cf_node *next = nir_cf_node_next(&block->cf_node);
            if (next && next->type == nir_cf_node_if) {
               nir_if *nif = nir_cf_node_as_if(next);
               impl_progress |= forward_store_into_block_prefix(
                  cur_store, nir_if_first_then_block(nif));
               impl_progress |= forward_store_into_block_prefix(
                  cur_store, nir_if_first_else_block(nif));
            }
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * 3. agx_nir_fold_const_select_alu:
 *    When a unary or constant-operand binary integer ALU op consumes a
 *    single-use tree of scalar bcsels whose leaves are all compile-time
 *    constants, push the operation into the constant leaves and fold it away.
 */
static bool
is_const_select_tree(nir_def *def, unsigned bit_size, unsigned depth)
{
   if (def->num_components != 1 || def->bit_size != bit_size)
      return false;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return true;

   if (depth == 0 || instr->type != nir_instr_type_alu ||
       !list_is_singular(&def->uses))
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel)
      return false;

   return is_const_select_tree(alu->src[1].src.ssa, bit_size, depth - 1) &&
          is_const_select_tree(alu->src[2].src.ssa, bit_size, depth - 1);
}

static uint64_t
eval_const_int_op(nir_op op, uint64_t x, uint64_t k, bool k_on_lhs,
                  unsigned bit_size)
{
   uint64_t mask = BITFIELD64_MASK(bit_size);
   uint64_t lhs = k_on_lhs ? k : x;
   uint64_t rhs = k_on_lhs ? x : k;
   uint64_t res = 0;

   switch (op) {
   case nir_op_iadd:
      res = lhs + rhs;
      break;
   case nir_op_isub:
      res = lhs - rhs;
      break;
   case nir_op_iand:
      res = lhs & rhs;
      break;
   case nir_op_ior:
      res = lhs | rhs;
      break;
   case nir_op_ixor:
      res = lhs ^ rhs;
      break;
   case nir_op_ishl:
      res = lhs << (rhs & (bit_size - 1));
      break;
   case nir_op_ushr:
      res = (lhs & mask) >> (rhs & (bit_size - 1));
      break;
   default:
      UNREACHABLE("unsupported const-select op");
   }
   return res & mask;
}

static nir_def *
rewrite_const_select_tree(nir_builder *b, nir_def *def, nir_op op, uint64_t k,
                          bool k_on_lhs, unsigned bit_size)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      uint64_t v = nir_src_as_uint(nir_src_for_ssa(def));
      uint64_t folded = eval_const_int_op(op, v, k, k_on_lhs, bit_size);
      return nir_imm_intN_t(b, folded, bit_size);
   }

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   assert(alu->op == nir_op_bcsel);
   b->cursor = nir_before_instr(instr);
   nir_def *t = rewrite_const_select_tree(b, alu->src[1].src.ssa, op, k,
                                          k_on_lhs, bit_size);
   nir_def *f = rewrite_const_select_tree(b, alu->src[2].src.ssa, op, k,
                                          k_on_lhs, bit_size);
   b->cursor = nir_before_instr(instr);
   nir_src_rewrite(&alu->src[1].src, t);
   alu->src[1].swizzle[0] = 0;
   nir_src_rewrite(&alu->src[2].src, f);
   alu->src[2].swizzle[0] = 0;
   return def;
}

bool
agx_nir_fold_const_select_alu(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1 || alu->def.bit_size > 32)
               continue;

            switch (alu->op) {
            case nir_op_iadd:
            case nir_op_isub:
            case nir_op_iand:
            case nir_op_ior:
            case nir_op_ixor:
            case nir_op_ishl:
            case nir_op_ushr:
               break;
            default:
               continue;
            }

            nir_scalar s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
            nir_scalar s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
            bool k_on_lhs = false;
            nir_def *tree = NULL;
            uint64_t k = 0;

            if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0) &&
                s0.def->num_components == 1) {
               tree = s0.def;
               k = nir_scalar_as_uint(s1);
               k_on_lhs = false;
            } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1) &&
                       s1.def->num_components == 1) {
               tree = s1.def;
               k = nir_scalar_as_uint(s0);
               k_on_lhs = true;
            } else {
               continue;
            }

            if (nir_def_instr(tree)->type != nir_instr_type_alu ||
                nir_def_as_alu(tree)->op != nir_op_bcsel)
               continue;

            if (!is_const_select_tree(tree, alu->def.bit_size, 8))
               continue;

            nir_def *res = rewrite_const_select_tree(&b, tree, alu->op, k,
                                                     k_on_lhs, alu->def.bit_size);
            nir_def_replace(&alu->def, res);
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/*
 * 4. agx_nir_opt_narrow_u8_fadd_tree:
 *    Narrow exact-integer FP32 linear combinations of u2f32(u8) leaves
 *    (fadd, fsub, fadd(a, fneg(b)), ffma(±2.0, a, b), fmul(2.0, a)) into
 *    16-bit integer arithmetic with i2f32 at the root exits when doing so
 *    strictly eliminates u2f32 conversions.
 *
 *    In IEEE-754 round-to-nearest-even (standard FP32 mode), every node in the
 *    matched DAG is an exact integer in [-16384, +16384] and never -0.0, so
 *    the integer evaluation is bit-for-bit identical including signed zero.
 */
struct u8_int_node {
   bool valid;
   bool is_leaf;
   int32_t min_v;
   int32_t max_v;
   uint8_t op; /* 0=leaf, 1=add, 2=sub, 3=add_shl1, 4=sub_shl1, 5=shl1_sub, 6=shl1 */
   uint32_t lhs_idx;
   uint32_t rhs_idx;
   nir_def *leaf_u8;
   nir_def *i16_def;
};

static bool
is_exact_fconst(nir_scalar s, float val)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) && nir_scalar_as_float(s) == val;
}

static bool
chase_nonneg_u8_fneg(nir_scalar s, const struct u8_int_node *nodes,
                     unsigned ssa_alloc, uint32_t *out_idx)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->num_components != 1 || !nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op != nir_op_fneg)
      return false;
   nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
   inner = nir_scalar_chase_movs(inner);
   if (inner.def->num_components != 1 || inner.def->index >= ssa_alloc)
      return false;
   if (!nodes[inner.def->index].valid)
      return false;
   *out_idx = inner.def->index;
   return true;
}

static bool
range_fits_i16(int32_t lo, int32_t hi)
{
   return lo >= -16384 && hi <= 16384;
}

static nir_def *
materialize_u8_int_node(nir_builder *b, struct u8_int_node *nodes,
                        nir_def **defs_by_idx, uint32_t idx)
{
   struct u8_int_node *n = &nodes[idx];
   if (n->i16_def)
      return n->i16_def;

   nir_instr *orig = nir_def_instr(defs_by_idx[idx]);
   if (n->is_leaf) {
      b->cursor = nir_before_instr(orig);
      n->i16_def = nir_u2u32(b, n->leaf_u8);
      return n->i16_def;
   }

   nir_def *lhs = materialize_u8_int_node(b, nodes, defs_by_idx, n->lhs_idx);
   nir_def *rhs =
      n->op == 6 ? NULL : materialize_u8_int_node(b, nodes, defs_by_idx, n->rhs_idx);

   b->cursor = nir_before_instr(orig);
   switch (n->op) {
   case 1: /* lhs + rhs */
      n->i16_def = nir_iadd(b, lhs, rhs);
      break;
   case 2: /* lhs - rhs */
      n->i16_def = nir_isub(b, lhs, rhs);
      break;
   case 3: /* lhs + (rhs << 1) */
      n->i16_def = nir_iadd(b, lhs, nir_ishl_imm(b, rhs, 1));
      break;
   case 4: /* lhs - (rhs << 1) */
      n->i16_def = nir_isub(b, lhs, nir_ishl_imm(b, rhs, 1));
      break;
   case 5: /* (lhs << 1) - rhs */
      n->i16_def = nir_isub(b, nir_ishl_imm(b, lhs, 1), rhs);
      break;
   case 6: /* lhs << 1 */
      n->i16_def = nir_ishl_imm(b, lhs, 1);
      break;
   default:
      UNREACHABLE("invalid u8_int_node op");
   }
   return n->i16_def;
}

static bool
impl_has_u8_to_f32_leaf(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_u2f32 && alu->def.num_components == 1 &&
             alu->def.bit_size == 32 &&
             alu->src[0].src.ssa->num_components == 1 &&
             alu->src[0].src.ssa->bit_size == 8)
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_narrow_u8_fadd_tree(nir_shader *shader)
{
   /* Require standard RNE so (+0.0) + (-0.0) == +0.0. */
   if (shader->info.float_controls_execution_mode &
       FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32)
      return false;

   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!impl_has_u8_to_f32_leaf(impl)) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_ssa_defs(impl);
      unsigned n_defs = impl->ssa_alloc;
      if (!n_defs) {
         nir_no_progress(impl);
         continue;
      }

      struct u8_int_node *nodes = rzalloc_array(NULL, struct u8_int_node, n_defs);
      nir_def **defs_by_idx = rzalloc_array(NULL, nir_def *, n_defs);
      bool any_nonleaf = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || def->index >= n_defs)
               continue;
            defs_by_idx[def->index] = def;

            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1 ||
                alu->def.bit_size != 32)
               continue;

            struct u8_int_node *cur = &nodes[def->index];
            if (alu->op == nir_op_u2f32) {
               nir_scalar s = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
               if (s.def->num_components == 1 && s.def->bit_size == 8) {
                  cur->valid = true;
                  cur->is_leaf = true;
                  cur->min_v = 0;
                  cur->max_v = 255;
                  cur->leaf_u8 = s.def;
               }
               continue;
            }

            if (alu->op == nir_op_fadd) {
               nir_scalar s0 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
               nir_scalar s1 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
               bool v0 = s0.def->num_components == 1 && s0.def->index < n_defs &&
                         nodes[s0.def->index].valid;
               bool v1 = s1.def->num_components == 1 && s1.def->index < n_defs &&
                         nodes[s1.def->index].valid;
               uint32_t neg_idx = 0;
               if (v0 && v1) {
                  int32_t lo = nodes[s0.def->index].min_v + nodes[s1.def->index].min_v;
                  int32_t hi = nodes[s0.def->index].max_v + nodes[s1.def->index].max_v;
                  if (range_fits_i16(lo, hi)) {
                     cur->valid = true;
                     cur->op = 1;
                     cur->lhs_idx = s0.def->index;
                     cur->rhs_idx = s1.def->index;
                     cur->min_v = lo;
                     cur->max_v = hi;
                     any_nonleaf = true;
                  }
               } else if (v0 && chase_nonneg_u8_fneg(s1, nodes, n_defs, &neg_idx)) {
                  int32_t lo = nodes[s0.def->index].min_v - nodes[neg_idx].max_v;
                  int32_t hi = nodes[s0.def->index].max_v - nodes[neg_idx].min_v;
                  if (range_fits_i16(lo, hi)) {
                     cur->valid = true;
                     cur->op = 2;
                     cur->lhs_idx = s0.def->index;
                     cur->rhs_idx = neg_idx;
                     cur->min_v = lo;
                     cur->max_v = hi;
                     any_nonleaf = true;
                  }
               } else if (v1 && chase_nonneg_u8_fneg(s0, nodes, n_defs, &neg_idx)) {
                  int32_t lo = nodes[s1.def->index].min_v - nodes[neg_idx].max_v;
                  int32_t hi = nodes[s1.def->index].max_v - nodes[neg_idx].min_v;
                  if (range_fits_i16(lo, hi)) {
                     cur->valid = true;
                     cur->op = 2;
                     cur->lhs_idx = s1.def->index;
                     cur->rhs_idx = neg_idx;
                     cur->min_v = lo;
                     cur->max_v = hi;
                     any_nonleaf = true;
                  }
               }
            } else if (alu->op == nir_op_fsub) {
               nir_scalar s0 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
               nir_scalar s1 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
               bool v0 = s0.def->num_components == 1 && s0.def->index < n_defs &&
                         nodes[s0.def->index].valid;
               bool v1 = s1.def->num_components == 1 && s1.def->index < n_defs &&
                         nodes[s1.def->index].valid;
               if (v0 && v1) {
                  int32_t lo = nodes[s0.def->index].min_v - nodes[s1.def->index].max_v;
                  int32_t hi = nodes[s0.def->index].max_v - nodes[s1.def->index].min_v;
                  if (range_fits_i16(lo, hi)) {
                     cur->valid = true;
                     cur->op = 2;
                     cur->lhs_idx = s0.def->index;
                     cur->rhs_idx = s1.def->index;
                     cur->min_v = lo;
                     cur->max_v = hi;
                     any_nonleaf = true;
                  }
               }
            } else if (alu->op == nir_op_fmul) {
               nir_scalar s0 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
               nir_scalar s1 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
               nir_scalar v = {0};
               if (is_exact_fconst(s0, 2.0f))
                  v = s1;
               else if (is_exact_fconst(s1, 2.0f))
                  v = s0;
               if (v.def && v.def->num_components == 1 && v.def->index < n_defs &&
                   nodes[v.def->index].valid) {
                  int32_t lo = 2 * nodes[v.def->index].min_v;
                  int32_t hi = 2 * nodes[v.def->index].max_v;
                  if (range_fits_i16(lo, hi)) {
                     cur->valid = true;
                     cur->op = 6;
                     cur->lhs_idx = v.def->index;
                     cur->min_v = lo;
                     cur->max_v = hi;
                     any_nonleaf = true;
                  }
               }
            } else if (alu->op == nir_op_ffma) {
               nir_scalar s0 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
               nir_scalar s1 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
               nir_scalar s2 = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));

               int factor = 0;
               nir_scalar mul_v = {0};
               if (is_exact_fconst(s0, 2.0f)) {
                  factor = 2;
                  mul_v = s1;
               } else if (is_exact_fconst(s1, 2.0f)) {
                  factor = 2;
                  mul_v = s0;
               } else if (is_exact_fconst(s0, -2.0f)) {
                  factor = -2;
                  mul_v = s1;
               } else if (is_exact_fconst(s1, -2.0f)) {
                  factor = -2;
                  mul_v = s0;
               }

               if (factor != 0 && mul_v.def->num_components == 1 &&
                   mul_v.def->index < n_defs && nodes[mul_v.def->index].valid) {
                  uint32_t m_idx = mul_v.def->index;
                  bool v2 = s2.def->num_components == 1 && s2.def->index < n_defs &&
                            nodes[s2.def->index].valid;
                  uint32_t neg_idx = 0;
                  if (factor == 2 && v2) {
                     int32_t lo = nodes[s2.def->index].min_v + 2 * nodes[m_idx].min_v;
                     int32_t hi = nodes[s2.def->index].max_v + 2 * nodes[m_idx].max_v;
                     if (range_fits_i16(lo, hi)) {
                        cur->valid = true;
                        cur->op = 3; /* s2 + (m << 1) */
                        cur->lhs_idx = s2.def->index;
                        cur->rhs_idx = m_idx;
                        cur->min_v = lo;
                        cur->max_v = hi;
                        any_nonleaf = true;
                     }
                  } else if (factor == 2 &&
                             chase_nonneg_u8_fneg(s2, nodes, n_defs, &neg_idx)) {
                     int32_t lo = 2 * nodes[m_idx].min_v - nodes[neg_idx].max_v;
                     int32_t hi = 2 * nodes[m_idx].max_v - nodes[neg_idx].min_v;
                     if (range_fits_i16(lo, hi)) {
                        cur->valid = true;
                        cur->op = 5; /* (m << 1) - neg_idx */
                        cur->lhs_idx = m_idx;
                        cur->rhs_idx = neg_idx;
                        cur->min_v = lo;
                        cur->max_v = hi;
                        any_nonleaf = true;
                     }
                  } else if (factor == -2 && v2) {
                     /* (-2.0 * m) + s2: since s2 is never -0.0, (-0.0)+(+0.0)=+0.0 */
                     int32_t lo = nodes[s2.def->index].min_v - 2 * nodes[m_idx].max_v;
                     int32_t hi = nodes[s2.def->index].max_v - 2 * nodes[m_idx].min_v;
                     if (range_fits_i16(lo, hi)) {
                        cur->valid = true;
                        cur->op = 4; /* s2 - (m << 1) */
                        cur->lhs_idx = s2.def->index;
                        cur->rhs_idx = m_idx;
                        cur->min_v = lo;
                        cur->max_v = hi;
                        any_nonleaf = true;
                     }
                  }
               }
            }
         }
      }

      bool impl_progress = false;
      if (any_nonleaf) {
         /* Check profitability: count exclusive u2f32 leaves vs root exits. */
         bool *is_root = rzalloc_array(NULL, bool, n_defs);
         unsigned root_exits = 0;
         unsigned excl_leaves = 0;

         for (unsigned i = 0; i < n_defs; ++i) {
            if (!nodes[i].valid)
               continue;

            bool used_outside = false;
            bool used_inside = false;
            nir_foreach_use_including_if(use, defs_by_idx[i]) {
               if (nir_src_is_if(use)) {
                  used_outside = true;
                  continue;
               }
               nir_instr *u = nir_src_use_instr(use);
               if (u->type == nir_instr_type_alu &&
                   nir_instr_as_alu(u)->op == nir_op_fneg) {
                  /* An fneg is inside if all of its uses are valid nodes. */
                  nir_def *fdef = &nir_instr_as_alu(u)->def;
                  bool fneg_in = false, fneg_out = false;
                  nir_foreach_use_including_if(fuse, fdef) {
                     if (nir_src_is_if(fuse)) {
                        fneg_out = true;
                     } else {
                        nir_def *fud = nir_instr_def(nir_src_use_instr(fuse));
                        if (fud && fud->index < n_defs && nodes[fud->index].valid)
                           fneg_in = true;
                        else
                           fneg_out = true;
                     }
                  }
                  if (fneg_in)
                     used_inside = true;
                  if (fneg_out)
                     used_outside = true;
                  continue;
               }
               nir_def *ud = nir_instr_def(u);
               if (ud && ud->index < n_defs && nodes[ud->index].valid)
                  used_inside = true;
               else
                  used_outside = true;
            }

            if (nodes[i].is_leaf) {
               if (used_inside && !used_outside)
                  excl_leaves++;
            } else if (used_outside) {
               is_root[i] = true;
               root_exits++;
            }
         }

         if (excl_leaves > root_exits && root_exits > 0) {
            nir_builder b = nir_builder_create(impl);
            for (unsigned i = 0; i < n_defs; ++i) {
               if (!is_root[i])
                  continue;
               nir_def *val_i16 = materialize_u8_int_node(&b, nodes, defs_by_idx, i);
               b.cursor = nir_before_instr(nir_def_instr(defs_by_idx[i]));
               nir_def *fval = nir_i2f32(&b, val_i16);
               nir_def_replace(defs_by_idx[i], fval);
               impl_progress = true;
            }
         }
         ralloc_free(is_root);
      }

      ralloc_free(nodes);
      ralloc_free(defs_by_idx);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

/* A uniform blend mode can select between two complete RGB or RGBA
 * expressions. Only move private scalar arithmetic, keeping fetches, shared
 * subexpressions and all side effects where they were.
 */
struct blend_arm {
   nir_instr *ops[96];
   unsigned count, cost, sfu;
};

/* Scalar, side-effect-free operations that can run under a narrower
 * execution mask. In particular, no derivatives or subgroup operations.
 */
static bool
blend_alu(nir_op op)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fsat:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_ffloor:
   case nir_op_bcsel:
   case nir_op_u2f32:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fabs:
   case nir_op_ftrunc:
   case nir_op_f2i32:
   case nir_op_i2f32:
   case nir_op_imadshl_agx:
      return true;
   default:
      return false;
   }
}

static bool
blend_private(nir_def *def, nir_alu_instr **sels, unsigned n,
              const struct blend_arm *arm, unsigned side)
{
   if (nir_def_is_unused(def))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      bool found = false;
      for (unsigned i = 0; i < n; i++)
         found |= use == &sels[i]->src[side].src;
      for (unsigned i = 0; i < arm->count && !found; i++)
         found = nir_src_use_instr(use) == arm->ops[i];
      if (!found)
         return false;
   }
   return true;
}

static bool
guard_blend(nir_builder *b, nir_alu_instr *first)
{
   nir_def *cond = first->src[0].src.ssa;
   if (cond->num_components != 1 || cond->divergent)
      return false;

   nir_alu_instr *sels[8];
   nir_instr *last = &first->instr;
   unsigned n = 0;
   /* Each block can select different values with the same condition.
    * Bound the walk even for a predicate shared throughout a shader.
    */
   unsigned uses = 0;
   nir_foreach_use_including_if(use, cond) {
      if (++uses > 32)
         return false;
      if (nir_src_is_if(use))
         continue;
      nir_instr *i = nir_src_use_instr(use);
      if (i->block != first->instr.block)
         continue;
      if (n == ARRAY_SIZE(sels) || i->type != nir_instr_type_alu ||
          i->index < first->instr.index)
         return false;
      nir_alu_instr *sel = nir_instr_as_alu(i);
      if (sel->op != nir_op_bcsel || use != &sel->src[0].src ||
          sel->def.num_components != 1 || sel->def.bit_size != 32 ||
          sel->src[1].src.ssa->num_components != 1 ||
          sel->src[2].src.ssa->num_components != 1)
         return false;
      sels[n++] = sel;
      if (i->index > last->index)
         last = i;
   }
   if (n < 3)
      return false;

   /* Insert the merge at the last select. No earlier consumer may lose
    * dominance, including a use in another channel's expression.
    */
   for (unsigned j = 0; j < n; j++) {
      nir_foreach_use(use, &sels[j]->def) {
         nir_instr *i = nir_src_use_instr(use);
         if (i->block == last->block && i->index <= last->index)
            return false;
      }
   }

   struct blend_arm arms[2] = {0};
   unsigned budget = 160;
   for (nir_instr *i = nir_instr_prev(last); i && budget;
        i = nir_instr_prev(i), budget--) {
      if (i->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          !blend_alu(alu->op))
         continue;

      for (unsigned j = 0; j < 2; j++) {
         struct blend_arm *arm = &arms[j];
         if (arm->count < ARRAY_SIZE(arm->ops) &&
             blend_private(&alu->def, sels, n, arm, j + 1)) {
            arm->ops[arm->count++] = i;
            arm->cost += alu->op != nir_op_fneg && alu->op != nir_op_fabs;
            arm->sfu += alu->op == nir_op_fexp2 || alu->op == nir_op_flog2;
            break;
         }
      }
   }

   /* For a one-sided effect, require twice the usual work or an
    * expensive transfer function (for example, three LOG2/EXP2 pairs).
    */
   bool profitable = MIN2(arms[0].cost, arms[1].cost) >= 16;
   for (unsigned j = 0; j < 2; ++j) {
      profitable |= arms[j].cost >= 32 || arms[j].sfu >= 6 ||
                    (arms[j].cost >= 24 && arms[j].sfu >= 2);
   }
   if (!profitable)
      return false;

   b->cursor = nir_before_instr(last);
   nir_if *nif = nir_push_if(b, cond);
   for (unsigned j = 0; j < 2; j++) {
      nir_block *dest = j ? nir_if_first_else_block(nif)
                          : nir_if_first_then_block(nif);
      struct blend_arm *arm = &arms[j];
      while (arm->count)
         nir_instr_move(nir_after_block(dest), arm->ops[--arm->count]);
   }
   nir_pop_if(b, nif);

   for (unsigned j = 0; j < n; j++) {
      nir_alu_instr *sel = sels[j];
      nir_def *result = nir_if_phi(b, sel->src[1].src.ssa, sel->src[2].src.ssa);
      nir_def_replace(&sel->def, result);
   }
   return true;
}

static bool
impl_has_uniform_blend_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *first = nir_instr_as_alu(instr);
         if (first->op != nir_op_bcsel || first->def.num_components != 1 ||
             first->def.bit_size != 32 ||
             first->src[0].src.ssa->num_components != 1 ||
             first->src[1].src.ssa->num_components != 1 ||
             first->src[2].src.ssa->num_components != 1)
            continue;

         nir_def *cond = first->src[0].src.ssa;
         unsigned uses = 0;
         unsigned n = 0;
         bool ok = true;
         nir_foreach_use_including_if(use, cond) {
            if (++uses > 32) {
               ok = false;
               break;
            }
            if (nir_src_is_if(use))
               continue;
            nir_instr *u = nir_src_use_instr(use);
            if (u->block != block)
               continue;
            if (u->type != nir_instr_type_alu) {
               ok = false;
               break;
            }
            nir_alu_instr *sel = nir_instr_as_alu(u);
            if (sel->op != nir_op_bcsel || use != &sel->src[0].src ||
                sel->def.num_components != 1 || sel->def.bit_size != 32 ||
                sel->src[1].src.ssa->num_components != 1 ||
                sel->src[2].src.ssa->num_components != 1) {
               ok = false;
               break;
            }
            if (++n > 8) {
               ok = false;
               break;
            }
         }
         if (ok && n >= 3)
            return true;
      }
   }
   return false;
}

bool
agx_nir_guard_uniform_blend(nir_shader *s)
{
   nir_shader_preserve_all_metadata(s);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl_has_uniform_blend_candidate(impl))
      return false;

   nir_metadata_require(impl, nir_metadata_divergence);
   nir_index_instrs(impl);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_bcsel &&
             guard_blend(&b, nir_instr_as_alu(instr)))
            return nir_progress(true, impl, nir_metadata_none);
      }
   }
   return false;
}

static bool
mux_block_in_loop(nir_block *block, nir_loop *loop)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
mux_extract_split(nir_def *cond, nir_def **idx_out, int64_t *split_out,
                  bool *lt_is_true_out, bool *is_eq_out)
{
   if (cond->bit_size != 1 || cond->num_components != 1)
      return false;
   nir_instr *ci = nir_def_instr(cond);
   if (ci->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (nir_op_infos[alu->op].num_inputs != 2)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (alu->src[s].src.ssa->bit_size != 32 ||
          alu->src[s].src.ssa->num_components != 1 ||
          alu->src[s].swizzle[0] != 0)
         return false;
   }

   nir_scalar a = nir_scalar_resolved(alu->src[0].src.ssa, 0);
   nir_scalar b = nir_scalar_resolved(alu->src[1].src.ssa, 0);
   bool a_const = nir_scalar_is_const(a);
   bool b_const = nir_scalar_is_const(b);
   if (a_const == b_const)
      return false;

   nir_def *idx = a_const ? b.def : a.def;
   int64_t k = a_const ? nir_scalar_as_int(a) : nir_scalar_as_int(b);
   bool idx_left = !a_const;

   *idx_out = idx;
   *is_eq_out = false;

   switch (alu->op) {
   case nir_op_ilt:
   case nir_op_ult:
      if (idx_left) {
         *split_out = k;
         *lt_is_true_out = true;
      } else {
         *split_out = k + 1;
         *lt_is_true_out = false;
      }
      return true;
   case nir_op_ige:
   case nir_op_uge:
      if (idx_left) {
         *split_out = k;
         *lt_is_true_out = false;
      } else {
         *split_out = k + 1;
         *lt_is_true_out = true;
      }
      return true;
   case nir_op_ieq:
   case nir_op_ine:
      *is_eq_out = true;
      *split_out = k;
      *lt_is_true_out = (alu->op == nir_op_ieq);
      return true;
   default:
      return false;
   }
}

static unsigned
mux_index_bound(nir_def *idx)
{
   if (idx->bit_size != 32 || idx->num_components != 1)
      return 0;
   nir_instr *instr = nir_def_instr(idx);
   if (instr->type != nir_instr_type_alu)
      return 0;
   nir_alu_instr *alu = nir_instr_as_alu(instr);

   if (alu->op == nir_op_iand) {
      for (unsigned s = 0; s < 2; ++s) {
         nir_scalar c = nir_scalar_resolved(alu->src[s].src.ssa, alu->src[s].swizzle[0]);
         if (!nir_scalar_is_const(c))
            continue;
         uint32_t mask = nir_scalar_as_uint(c);
         if (mask == 7 || mask == 15 || mask == 31)
            return mask + 1;
      }
   } else if (alu->op == nir_op_umod) {
      nir_scalar c = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (nir_scalar_is_const(c)) {
         uint32_t m = nir_scalar_as_uint(c);
         if (m == 8 || m == 16 || m == 32)
            return m;
      }
   } else if (alu->op == nir_op_umin) {
      for (unsigned s = 0; s < 2; ++s) {
         nir_scalar c = nir_scalar_resolved(alu->src[s].src.ssa, alu->src[s].swizzle[0]);
         if (!nir_scalar_is_const(c))
            continue;
         uint32_t m = nir_scalar_as_uint(c);
         if (m == 7 || m == 15 || m == 31)
            return m + 1;
      }
   } else if (alu->op == nir_op_ubitfield_extract) {
      nir_scalar bits = nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
      if (nir_scalar_is_const(bits)) {
         uint32_t b = nir_scalar_as_uint(bits);
         if (b >= 3 && b <= 5)
            return 1u << b;
      }
   }

   return 0;
}

static bool
mux_leaf_invariant(nir_def *def, nir_loop *loop)
{
   if (def->bit_size != 8 || def->num_components != 1)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return true;
   return !mux_block_in_loop(instr->block, loop);
}

static bool
mux_resolve_range(nir_def *cur, nir_def *idx, nir_block *root_block,
                  nir_loop *loop, int64_t lo, int64_t hi,
                  nir_def **leaves, unsigned *internal_nodes, bool is_root)
{
   if (hi <= lo)
      return false;

   if (mux_leaf_invariant(cur, loop)) {
      for (int64_t i = lo; i < hi; ++i)
         leaves[i] = cur;
      return true;
   }

   if (hi - lo == 1)
      return false;

   nir_instr *instr = nir_def_instr(cur);
   if (instr->type != nir_instr_type_alu || instr->block != root_block)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel || cur->bit_size != 8 || cur->num_components != 1)
      return false;

   if (!is_root && !list_is_singular(&cur->uses))
      return false;

   for (unsigned s = 0; s < 3; ++s) {
      if (alu->src[s].src.ssa->num_components != 1 || alu->src[s].swizzle[0] != 0)
         return false;
   }

   nir_def *cur_idx = NULL;
   int64_t k = 0;
   bool lt_is_true = false;
   bool is_eq = false;
   if (!mux_extract_split(alu->src[0].src.ssa, &cur_idx, &k, &lt_is_true, &is_eq))
      return false;
   if (cur_idx != idx)
      return false;

   nir_def *t_val = alu->src[1].src.ssa;
   nir_def *f_val = alu->src[2].src.ssa;
   (*internal_nodes)++;

   if (is_eq) {
      if (hi - lo != 2)
         return false;
      nir_def *eq_val = lt_is_true ? t_val : f_val;
      nir_def *ne_val = lt_is_true ? f_val : t_val;
      if (k == lo) {
         return mux_resolve_range(eq_val, idx, root_block, loop, lo, lo + 1,
                                  leaves, internal_nodes, false) &&
                mux_resolve_range(ne_val, idx, root_block, loop, lo + 1, hi,
                                  leaves, internal_nodes, false);
      } else if (k == lo + 1) {
         return mux_resolve_range(ne_val, idx, root_block, loop, lo, lo + 1,
                                  leaves, internal_nodes, false) &&
                mux_resolve_range(eq_val, idx, root_block, loop, lo + 1, hi,
                                  leaves, internal_nodes, false);
      }
      return false;
   }

   if (k <= lo || k >= hi)
      return false;

   nir_def *lo_val = lt_is_true ? t_val : f_val;
   nir_def *hi_val = lt_is_true ? f_val : t_val;
   return mux_resolve_range(lo_val, idx, root_block, loop, lo, k,
                            leaves, internal_nodes, false) &&
          mux_resolve_range(hi_val, idx, root_block, loop, k, hi,
                            leaves, internal_nodes, false);
}

static nir_def *
mux_build_word_select(nir_builder *b, nir_def *sel_idx, unsigned step,
                      nir_def **words, unsigned lo, unsigned hi)
{
   if (hi - lo == 1)
      return words[lo];
   unsigned mid = lo + (hi - lo) / 2;
   nir_def *left = mux_build_word_select(b, sel_idx, step, words, lo, mid);
   nir_def *right = mux_build_word_select(b, sel_idx, step, words, mid, hi);
   nir_def *cond = nir_ilt_imm(b, sel_idx, (int32_t)(mid * step));
   return nir_bcsel(b, cond, left, right);
}

/* Estimate peak live pre-pack leaves + partial/complete words at preheader
 * entry and through preheader instructions for contiguous vs strided packing. */
static bool
mux_prefer_strided_layout(nir_block *pre, nir_def **leaves, unsigned n)
{
   unsigned nwords = n / 4;
   unsigned contig_entry_packed = 0;
   unsigned strided_entry_packed = 0;

   for (unsigned w = 0; w < nwords; ++w) {
      bool all_pre_c = true;
      bool all_pre_s = true;
      for (unsigned c = 0; c < 4; ++c) {
         nir_instr *ic = nir_def_instr(leaves[4 * w + c]);
         nir_instr *is = nir_def_instr(leaves[c * nwords + w]);
         if (ic->block == pre && ic->type != nir_instr_type_load_const)
            all_pre_c = false;
         if (is->block == pre && is->type != nir_instr_type_load_const)
            all_pre_s = false;
      }
      if (all_pre_c)
         contig_entry_packed++;
      if (all_pre_s)
         strided_entry_packed++;
   }

   /* If strided grouping lets us immediately pack 4 pre-existing leaves into a
    * word at preheader entry while contiguous grouping cannot, prefer strided
    * so those 4 values collapse to 1 register before the preheader body runs. */
   return strided_entry_packed > contig_entry_packed;
}

static nir_cursor
mux_cursor_after_pair(nir_block *pre, nir_def *d0, nir_def *d1)
{
   nir_instr *i0 = nir_def_instr(d0);
   nir_instr *i1 = nir_def_instr(d1);
   nir_instr *latest = NULL;
   nir_foreach_instr(pi, pre) {
      if (pi == i0 || pi == i1)
         latest = pi;
   }
   return latest ? nir_after_instr_and_phis(latest) : nir_after_phis(pre);
}

static bool
pack_mux_trees_in_cf_list(nir_function_impl *impl, struct exec_list *cf_list,
                          nir_loop *enclosing_loop)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= pack_mux_trees_in_cf_list(impl, &nif->then_list, enclosing_loop);
         progress |= pack_mux_trees_in_cf_list(impl, &nif->else_list, enclosing_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= pack_mux_trees_in_cf_list(impl, &loop->body, loop);
         break;
      }
      case nir_cf_node_block: {
         if (!enclosing_loop)
            break;
         nir_cf_node *prev = nir_cf_node_prev(&enclosing_loop->cf_node);
         if (!prev || prev->type != nir_cf_node_block)
            break;
         nir_block *pre = nir_cf_node_as_block(prev);
         nir_block *block = nir_cf_node_as_block(node);

         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *root = nir_instr_as_alu(instr);
            if (root->op != nir_op_bcsel || root->def.bit_size != 8 ||
                root->def.num_components != 1 || nir_def_is_unused(&root->def))
               continue;

            nir_def *idx = NULL;
            int64_t k = 0;
            bool lt_is_true = false;
            bool is_eq = false;
            if (!mux_extract_split(root->src[0].src.ssa, &idx, &k, &lt_is_true, &is_eq))
               continue;

            unsigned n = mux_index_bound(idx);
            if (n < 8 || n > 32)
               continue;

            nir_def *leaves[32] = {0};
            unsigned internal_nodes = 0;
            if (!mux_resolve_range(&root->def, idx, block, enclosing_loop,
                                   0, n, leaves, &internal_nodes, true))
               continue;

            const unsigned nwords = n / 4;
            /* The packed lookup emits (nwords - 1) word selects plus 3 fixed
             * extraction ops (word index, byte bit-shift, ubitfield_extract).
             * Require strictly more original in-loop selects than that cost. */
            const unsigned packed_in_loop_ops = (nwords - 1) + 3;
            if (internal_nodes <= packed_in_loop_ops)
               continue;

            /* Count distinct non-constant leaves defined outside the loop. */
            unsigned distinct = 0;
            nir_def *seen[32];
            for (unsigned i = 0; i < n; ++i) {
               if (nir_def_instr(leaves[i])->type == nir_instr_type_load_const)
                  continue;
               bool dup = false;
               for (unsigned j = 0; j < distinct; ++j) {
                  if (seen[j] == leaves[i]) {
                     dup = true;
                     break;
                  }
               }
               if (!dup)
                  seen[distinct++] = leaves[i];
            }
            /* Each packed 32-bit word holds 2 16-bit half-registers across the
             * loop, whereas each distinct runtime 8-bit leaf holds 1 half. Only
             * pack when distinct runtime leaves strictly exceed 2 * nwords. */
            const unsigned packed_halves = nwords * 2;
            if (distinct <= packed_halves)
               continue;

            /* Pack every 4 loop-invariant bytes into one 32-bit word in the
             * loop preheader, placing each pack right after the latest defining
             * instruction of its operands in `pre` so the narrow source bytes
             * can die immediately instead of overlapping across the entire
             * preheader. */
            nir_builder b = nir_builder_create(impl);
            bool strided = mux_prefer_strided_layout(pre, leaves, n);
            nir_def *words[8];
            for (unsigned w = 0; w < nwords; ++w) {
               nir_def *bytes[4];
               for (unsigned c = 0; c < 4; ++c) {
                  nir_def *leaf = strided ? leaves[c * nwords + w]
                                          : leaves[4 * w + c];
                  nir_instr *li = nir_def_instr(leaf);
                  if (li->type == nir_instr_type_load_const) {
                     b.cursor = nir_after_phis(pre);
                     uint8_t val = nir_instr_as_load_const(li)->value[0].u8;
                     bytes[c] = nir_imm_int(&b, val);
                  } else {
                     b.cursor = (li->block == pre) ? nir_after_instr_and_phis(li)
                                                   : nir_after_phis(pre);
                     bytes[c] = nir_u2u32(&b, leaf);
                  }
               }
               b.cursor = mux_cursor_after_pair(pre, bytes[0], bytes[1]);
               nir_def *acc = nir_imadshl_agx(&b, bytes[1], nir_imm_int(&b, 256),
                                              bytes[0], nir_imm_int(&b, 0));
               b.cursor = mux_cursor_after_pair(pre, acc, bytes[2]);
               acc = nir_imadshl_agx(&b, bytes[2], nir_imm_int(&b, 65536),
                                     acc, nir_imm_int(&b, 0));
               b.cursor = mux_cursor_after_pair(pre, acc, bytes[3]);
               words[w] = nir_imadshl_agx(&b, bytes[3], nir_imm_int(&b, 16777216),
                                          acc, nir_imm_int(&b, 0));
            }

            /* Peel a redundant power-of-two mask (e.g. (i & 15) & 3 -> i & 3)
             * when extracting bit subfields of the index. */
            nir_def *raw_idx = idx;
            nir_instr *idx_instr = nir_def_instr(idx);
            if (idx_instr->type == nir_instr_type_alu) {
               nir_alu_instr *ia = nir_instr_as_alu(idx_instr);
               if (ia->op == nir_op_iand) {
                  for (unsigned s = 0; s < 2; ++s) {
                     nir_scalar c = nir_scalar_resolved(ia->src[s].src.ssa,
                                                        ia->src[s].swizzle[0]);
                     if (nir_scalar_is_const(c) &&
                         nir_scalar_as_uint(c) == n - 1 &&
                         ia->src[1 - s].src.ssa->num_components == 1 &&
                         ia->src[1 - s].swizzle[0] == 0) {
                        raw_idx = ia->src[1 - s].src.ssa;
                        break;
                     }
                  }
               }
            }

            b.cursor = nir_before_instr(&root->instr);
            nir_def *word;
            nir_def *bit_off;
            if (strided) {
               nir_def *word_idx = nir_iand_imm(&b, raw_idx, nwords - 1);
               word = mux_build_word_select(&b, word_idx, 1, words, 0, nwords);
               nir_def *hi_bits = nir_iand_imm(&b, raw_idx, 3u * nwords);
               unsigned shift = (nwords == 2) ? 2 : (nwords == 4) ? 1 : 0;
               bit_off = shift ? nir_imadshl_agx(&b, nir_imm_int(&b, 0),
                                                 nir_imm_int(&b, 1), hi_bits,
                                                 nir_imm_int(&b, shift))
                               : hi_bits;
            } else {
               word = mux_build_word_select(&b, idx, 4, words, 0, nwords);
               nir_def *byte_lane = nir_iand_imm(&b, raw_idx, 3);
               bit_off = nir_imadshl_agx(&b, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 1), byte_lane,
                                         nir_imm_int(&b, 3));
            }
            nir_def *byte32 = nir_ubitfield_extract(&b, word, bit_off,
                                                    nir_imm_int(&b, 8));

            bool need_u8 = false;
            nir_foreach_use_safe(use, &root->def) {
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->type == nir_instr_type_alu) {
                  nir_alu_instr *ualu = nir_instr_as_alu(ui);
                  if (ualu->op == nir_op_u2u32 && ualu->def.num_components == 1 &&
                      ualu->src[0].swizzle[0] == 0) {
                     nir_def_replace(&ualu->def, byte32);
                     continue;
                  }
               }
               need_u8 = true;
            }
            if (need_u8 || !list_is_empty(&root->def.uses)) {
               nir_def *byte8 = nir_u2u8(&b, byte32);
               nir_def_replace(&root->def, byte8);
            } else {
               nir_instr_remove(&root->instr);

               /* If the extracted byte feeds a loop-invariant signed difference
                * `inv_cond ? -(c - byte) : (c - byte)` with c in [0, 255],
                * pre-complement the packed words and c in the preheader using
                * `(255 - b) - (255 - c) == c - b`, collapsing the in-loop
                * negation + select to a single `isub(byte, c_eff)`. */
               if (list_is_singular(&byte32->uses)) {
                  nir_src *buse = list_first_entry(&byte32->uses, nir_src, use_link);
                  if (!nir_src_is_if(buse) &&
                      nir_src_use_instr(buse)->type == nir_instr_type_alu) {
                     nir_alu_instr *sub = nir_instr_as_alu(nir_src_use_instr(buse));
                     if (sub->op == nir_op_isub && sub->instr.block == block &&
                         sub->def.num_components == 1 && sub->def.bit_size == 32 &&
                         sub->src[0].swizzle[0] == 0 && sub->src[1].swizzle[0] == 0) {
                        bool byte_is_rhs = (sub->src[1].src.ssa == byte32);
                        nir_def *c = byte_is_rhs ? sub->src[0].src.ssa
                                                 : sub->src[1].src.ssa;
                        bool c_u8 = false;
                        nir_instr *ci = nir_def_instr(c);
                        if (c->num_components == 1) {
                           if (ci->type == nir_instr_type_load_const) {
                              c_u8 = nir_instr_as_load_const(ci)->value[0].u32 <= 255;
                           } else if (ci->type == nir_instr_type_alu) {
                              nir_alu_instr *ca = nir_instr_as_alu(ci);
                              if (ca->op == nir_op_u2u32 &&
                                  ca->src[0].src.ssa->bit_size == 8)
                                 c_u8 = true;
                           }
                        }
                        if (c_u8 && !mux_block_in_loop(ci->block, enclosing_loop)) {
                           nir_alu_instr *neg = NULL;
                           nir_alu_instr *sel = NULL;
                           unsigned sub_uses = 0;
                           nir_foreach_use_including_if(su, &sub->def) {
                              sub_uses++;
                              if (nir_src_is_if(su) ||
                                  nir_src_use_instr(su)->type != nir_instr_type_alu) {
                                 sub_uses = 99;
                                 break;
                              }
                              nir_alu_instr *ua = nir_instr_as_alu(nir_src_use_instr(su));
                              if (ua->op == nir_op_ineg && ua->instr.block == block &&
                                  ua->def.num_components == 1 &&
                                  list_is_singular(&ua->def.uses))
                                 neg = ua;
                              else if (ua->op == nir_op_bcsel && ua->instr.block == block &&
                                       ua->def.num_components == 1)
                                 sel = ua;
                           }
                           if (sub_uses == 2 && neg && sel &&
                               sel->src[0].swizzle[0] == 0 &&
                               sel->src[1].swizzle[0] == 0 &&
                               sel->src[2].swizzle[0] == 0 &&
                               ((sel->src[1].src.ssa == &neg->def &&
                                 sel->src[2].src.ssa == &sub->def) ||
                                (sel->src[1].src.ssa == &sub->def &&
                                 sel->src[2].src.ssa == &neg->def))) {
                              nir_def *inv_cond = sel->src[0].src.ssa;
                              if (inv_cond->num_components == 1 &&
                                  !mux_block_in_loop(nir_def_instr(inv_cond)->block,
                                                     enclosing_loop)) {
                                 bool neg_is_true = (sel->src[1].src.ssa == &neg->def);
                                 bool flip_when_true = (byte_is_rhs != neg_is_true);
                                 b.cursor = nir_after_block_before_jump(pre);
                                 for (unsigned w = 0; w < nwords; ++w) {
                                    nir_def *inv_w = nir_inot(&b, words[w]);
                                    nir_def *w_eff = flip_when_true
                                       ? nir_bcsel(&b, inv_cond, inv_w, words[w])
                                       : nir_bcsel(&b, inv_cond, words[w], inv_w);
                                    nir_foreach_use_safe(wu, words[w]) {
                                       if (mux_block_in_loop(nir_src_get_block(wu),
                                                             enclosing_loop))
                                          nir_src_rewrite(wu, w_eff);
                                    }
                                 }
                                 nir_def *inv_c = nir_isub(&b, nir_imm_int(&b, 255), c);
                                 nir_def *c_eff = flip_when_true
                                    ? nir_bcsel(&b, inv_cond, inv_c, c)
                                    : nir_bcsel(&b, inv_cond, c, inv_c);
                                 b.cursor = nir_before_instr(&sel->instr);
                                 nir_def *new_diff = nir_isub(&b, byte32, c_eff);
                                 nir_def_replace(&sel->def, new_diff);
                                 nir_instr_remove(&neg->instr);
                                 nir_instr_remove(&sub->instr);
                              }
                           }
                        }
                     }
                  }
               }
            }

            progress = true;
         }
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

/* Fold canonicalized 32-bit iadd(a, ineg(b)) back into native isub. */
static bool
fold_iadd_ineg_to_isub(nir_function_impl *impl)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *add = nir_instr_as_alu(instr);
         if (add->op != nir_op_iadd || add->def.bit_size != 32 ||
             add->def.num_components != 1)
            continue;

         for (unsigned s = 0; s < 2; ++s) {
            nir_def *neg_def = add->src[s].src.ssa;
            nir_def *other = add->src[1 - s].src.ssa;
            if (add->src[s].swizzle[0] != 0 || add->src[1 - s].swizzle[0] != 0)
               continue;
            if (other->num_components != 1 || neg_def->num_components != 1)
               continue;
            if (nir_def_instr(other)->type == nir_instr_type_load_const)
               continue;
            nir_instr *ni = nir_def_instr(neg_def);
            if (ni->type != nir_instr_type_alu || !list_is_singular(&neg_def->uses))
               continue;
            nir_alu_instr *neg = nir_instr_as_alu(ni);
            if (neg->op != nir_op_ineg || neg->src[0].swizzle[0] != 0 ||
                neg->src[0].src.ssa->bit_size != 32 ||
                neg->src[0].src.ssa->num_components != 1)
               continue;

            b.cursor = nir_before_instr(&add->instr);
            nir_def *sub = nir_isub(&b, other, neg->src[0].src.ssa);
            nir_def_replace(&add->def, sub);
            nir_instr_remove(&neg->instr);
            progress = true;
            break;
         }
      }
   }
   return progress;
}

/*
 * Pack loop-invariant 8-bit bcsel mux trees inside loops into 32-bit words in
 * the loop preheader, replacing an N-way byte decision tree with an (N/4)-way
 * 32-bit word select and a single byte extract. This shrinks live-across-loop
 * scalar 8-bit register pressure (where each 8-bit value otherwise occupies a
 * full 16-bit half-register slot on AGX) and replaces up to 15 selects per
 * loop iteration with 3 selects plus one bitfield extract.
 */
bool
agx_nir_opt_pack_narrow_mux_tree(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = fold_iadd_ineg_to_isub(impl);
      impl_progress |= pack_mux_trees_in_cf_list(impl, &impl->body, NULL);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
