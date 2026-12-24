/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* Move whole ALU expressions across control flow. Unlike sinking each op to
 * its uses' common dominator, we can also separate two disjoint consumers.
 * Only duplicate substantial expressions and bound total code growth.
 */
#define MAX_OPS       128
#define MAX_EXTRA     4
#define MIN_CLONE_OPS 8
#define CLONE_BUDGET  256

struct cone {
   nir_block *from, *to[2];
   nir_alu_instr *ops[MAX_OPS];
   nir_def *extra[MAX_EXTRA];
   unsigned count, extra_count, extra_halves, root_halves;
};

/* An empty else arm paired with a non-empty then arm can be elided by
 * agx_opt_empty_else; sinking into it populates the else branch and adds
 * extra control-flow and drain boundaries.
 */
static bool
is_empty_else_arm(nir_block *b)
{
   if (!b || !b->cf_node.parent || b->cf_node.parent->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(b->cf_node.parent);
   if (b != nir_if_first_else_block(nif) ||
       !exec_list_is_singular(&nif->else_list) ||
       !exec_list_is_empty(&b->instr_list))
      return false;
   nir_block *then_blk = nir_if_first_then_block(nif);
   return !exec_list_is_singular(&nif->then_list) ||
          !exec_list_is_empty(&then_blk->instr_list);
}

/* A use in a nested loop needs the value at its outermost new preheader.
 * Never leave the defining loop either. This also handles sibling loops.
 */
static nir_block *
destination(nir_block *from, nir_src *use)
{
   nir_block *to = nir_src_get_block(use);
   if (from == to || nir_block_is_unreachable(to))
      return NULL;

   /* Don't narrow the set of lanes computing a cross-lane operand. */
   if (!nir_src_is_if(use)) {
      nir_instr *instr = nir_src_use_instr(use);
      if (instr->type == nir_instr_type_tex &&
          nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(instr)))
         return NULL;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nir_intrinsic_has_semantic(
                intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP) ||
             intr->intrinsic == nir_intrinsic_quad_ballot_agx)
            return NULL;
      }
   }

   nir_cf_node *scope = from->cf_node.parent;
   while (scope->type == nir_cf_node_if)
      scope = scope->parent;

   for (nir_cf_node *n = to->cf_node.parent; n != scope; n = n->parent) {
      if (!n)
         return NULL;
      if (n->type == nir_cf_node_loop)
         to = nir_loop_predecessor_block(nir_cf_node_as_loop(n));
   }

   if (to == from || !nir_block_dominates(from, to) || is_empty_else_arm(to))
      return NULL;
   return to;
}

static bool
exclusive(nir_block *a, nir_block *b)
{
   for (nir_cf_node *n = a->cf_node.parent; n; n = n->parent) {
      if (n->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(n);
      nir_block *then = nir_if_first_then_block(nif);
      nir_block *els = nir_if_first_else_block(nif);
      if ((nir_block_dominates(then, a) && nir_block_dominates(els, b)) ||
          (nir_block_dominates(els, a) && nir_block_dominates(then, b)))
         return true;
   }
   return false;
}

/* Constants and preamble values are immediate/uniform operands. Every GPR
 * input must already be live at BOTH destinations. No load, derivative or
 * other intrinsic is ever moved or cloned.
 */
static unsigned
halves(nir_def *def)
{
   nir_intrinsic_instr *intr = nir_def_as_intrinsic_or_null(def);
   if (nir_def_instr(def)->type == nir_instr_type_load_const ||
       (intr && intr->intrinsic == nir_intrinsic_load_preamble))
      return 0;

   return def->num_components * DIV_ROUND_UP(def->bit_size, 16);
}

static bool
add_op(struct cone *c, nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu || alu->instr.block != c->from || nir_alu_instr_is_exact(alu))
      return false;

   for (unsigned i = 0; i < c->count; i++) {
      if (c->ops[i] == alu)
         return true;
   }

   if (c->count == MAX_OPS)
      return false;

   c->ops[c->count++] = alu;
   return true;
}

static int
compare_order(const void *a, const void *b)
{
   const nir_alu_instr *x = *(nir_alu_instr *const *)a;
   const nir_alu_instr *y = *(nir_alu_instr *const *)b;
   return (x->instr.index > y->instr.index) - (x->instr.index < y->instr.index);
}

static bool
dest_covered(const struct cone *c, nir_block *to)
{
   return nir_block_dominates(c->to[0], to) ||
          (c->to[1] && nir_block_dominates(c->to[1], to));
}

static bool
can_absorb(const struct cone *c, nir_def *start)
{
   nir_alu_instr *seed = nir_def_as_alu_or_null(start);
   if (!seed || seed->instr.block != c->from || nir_alu_instr_is_exact(seed))
      return false;

   nir_alu_instr *work[MAX_OPS];
   unsigned n = 0;
   work[n++] = seed;
   for (unsigned i = 0; i < n; i++) {
      nir_foreach_use_including_if(use, &work[i]->def) {
         if (nir_src_get_block(use) == c->from) {
            if (nir_src_is_if(use) ||
                nir_src_use_instr(use)->type != nir_instr_type_alu)
               return false;
            nir_alu_instr *u = nir_instr_as_alu(nir_src_use_instr(use));
            if (nir_alu_instr_is_exact(u))
               return false;
            bool seen = false;
            for (unsigned k = 0; k < c->count && !seen; k++)
               seen = (c->ops[k] == u);
            for (unsigned k = 0; k < n && !seen; k++)
               seen = (work[k] == u);
            if (!seen) {
               if (n == MAX_OPS)
                  return false;
               work[n++] = u;
            }
         } else {
            nir_block *to = destination(c->from, use);
            if (!to || !dest_covered(c, to))
               return false;
         }
      }
   }
   return true;
}

static bool
add_extra(struct cone *c, nir_def *def)
{
   /* Allow a dominating non-cross-lane value to stay in place as an input
    * when its total size does not exceed the sunk root (zero net live
    * pressure increase across intervening blocks).
    */
   nir_instr *instr = nir_def_instr(def);
   if (!nir_block_dominates(instr->block, c->from))
      return false;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_has_semantic(
             intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP) ||
          intr->intrinsic == nir_intrinsic_quad_ballot_agx)
         return false;
   }

   for (unsigned i = 0; i < c->extra_count; i++) {
      if (c->extra[i] == def)
         return true;
   }

   unsigned h = halves(def);
   if (c->extra_count == MAX_EXTRA || c->extra_halves + h > c->root_halves)
      return false;

   c->extra[c->extra_count++] = def;
   c->extra_halves += h;
   return true;
}

static bool
pick_destinations(struct cone *c, nir_def *root)
{
   nir_block *all_lca = NULL;
   nir_foreach_use_including_if(use, root) {
      nir_block *to = destination(c->from, use);
      if (!to)
         return false;
      all_lca = nir_dominance_lca(all_lca, to);
   }

   if (!all_lca)
      return false;

   /* If all uses share a common dominator strictly below c->from, sink once
    * to that dominator with zero code duplication. */
   if (all_lca != c->from) {
      if (!nir_block_dominates(c->from, all_lca) || is_empty_else_arm(all_lca))
         return false;
      c->to[0] = all_lca;
      return true;
   }

   /* Uses diverge immediately after c->from: partition them into two mutually
    * exclusive subtrees, taking each side's dominator LCA so arms containing
    * nested control flow still split cleanly. */
   nir_block *sides[2] = {NULL, NULL};
   nir_foreach_use_including_if(use, root) {
      nir_block *to = destination(c->from, use);
      if (!to)
         return false;

      bool placed = false;
      for (unsigned s = 0; s < 2; s++) {
         if (!sides[s]) {
            sides[s] = to;
            placed = true;
            break;
         }
         nir_block *merged = nir_dominance_lca(sides[s], to);
         if (merged && merged != c->from &&
             nir_block_dominates(c->from, merged)) {
            sides[s] = merged;
            placed = true;
            break;
         }
      }
      if (!placed)
         return false;
   }

   if (!sides[0] || !sides[1] || !exclusive(sides[0], sides[1]) ||
       is_empty_else_arm(sides[0]) || is_empty_else_arm(sides[1]))
      return false;

   c->to[0] = sides[0];
   c->to[1] = sides[1];
   return true;
}

static bool
collect(struct cone *c, nir_def *root)
{
   c->root_halves = halves(root);
   if (!pick_destinations(c, root) || !add_op(c, root))
      return false;

   /* Close over shared intermediates too, e.g. the components of a
    * normalization. Reject any escaping use outside these destinations.
    */
   for (unsigned i = 0; i < c->count; i++) {
      nir_alu_instr *alu = c->ops[i];
      for (unsigned j = 0; j < nir_op_infos[alu->op].num_inputs; j++) {
         nir_def *src = alu->src[j].src.ssa;
         if (!halves(src) ||
             (u_sparse_bitset_test(&c->to[0]->live_in, src->index) &&
              (!c->to[1] ||
               u_sparse_bitset_test(&c->to[1]->live_in, src->index))))
            continue;

         if (can_absorb(c, src)) {
            if (!add_op(c, src))
               return false;
         } else if (!add_extra(c, src)) {
            return false;
         }
      }

      nir_foreach_use_including_if(use, &alu->def) {
         if (nir_src_get_block(use) == c->from) {
            if (nir_src_is_if(use) ||
                nir_src_use_instr(use)->type != nir_instr_type_alu ||
                !add_op(c, nir_instr_def(nir_src_use_instr(use))))
               return false;
         } else {
            nir_block *to = destination(c->from, use);
            if (!to || !dest_covered(c, to))
               return false;
         }
      }
   }

   qsort(c->ops, c->count, sizeof(c->ops[0]), compare_order);
   return true;
}

/* In addition to shortening live ranges across blocks, bound temporary
 * pressure inside the moved tree. Use the original peak across block
 * boundaries as a conservative lower bound on the shader's peak.
 */
static unsigned
pressure(struct u_sparse_bitset *live, const uint8_t *sizes)
{
   unsigned total = 0;
   U_SPARSE_BITSET_FOREACH_SET(live, i)
      total += sizes[i];

   return total;
}

static bool
fits(struct cone *c, nir_block *to, unsigned peak, const uint8_t *sizes)
{
   unsigned live = pressure(&to->live_in, sizes);
   bool needed[MAX_OPS] = {0};
   bool extra_needed[MAX_EXTRA] = {0};
   for (int i = c->count - 1; i >= 0; i--) {
      nir_alu_instr *alu = c->ops[i];
      if (u_sparse_bitset_test(&to->live_in, alu->def.index) || needed[i])
         live -= halves(&alu->def);
      else
         return false;

      for (unsigned j = 0; j < nir_op_infos[alu->op].num_inputs; j++) {
         nir_def *src = alu->src[j].src.ssa;
         if (!halves(src) || u_sparse_bitset_test(&to->live_in, src->index))
            continue;
         bool matched = false;
         for (int k = i - 1; k >= 0; k--) {
            if (&c->ops[k]->def == src) {
               matched = true;
               if (!needed[k]) {
                  needed[k] = true;
                  live += halves(src);
               }
               break;
            }
         }
         if (!matched) {
            for (unsigned e = 0; e < c->extra_count; e++) {
               if (c->extra[e] == src && !extra_needed[e]) {
                  extra_needed[e] = true;
                  live += halves(src);
                  break;
               }
            }
         }
      }
      if (live > peak)
         return false;
   }
   return true;
}

static void
sink(nir_shader *shader, struct cone *c)
{
   if (c->to[1]) {
      struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
      nir_builder b = nir_builder_at(nir_before_block_after_phis(c->to[1]));
      for (unsigned i = 0; i < c->count; i++) {
         nir_alu_instr *alu = c->ops[i];
         nir_instr *copy = nir_instr_clone_deep(shader, &alu->instr, map);
         nir_builder_instr_insert(&b, copy);
         nir_foreach_use_including_if_safe(use, &alu->def) {
            if (nir_block_dominates(c->to[1], nir_src_get_block(use)))
               nir_src_rewrite(use, nir_instr_def(copy));
         }
      }
      _mesa_hash_table_destroy(map, NULL);
   }

   for (int i = c->count - 1; i >= 0; i--)
      nir_instr_move(nir_before_block_after_phis(c->to[0]), &c->ops[i]->instr);
}

static bool
impl_has_cross_block_alu_root(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_def *def = nir_instr_def(instr);
         bool has_use = false;
         bool has_same_block = false;
         nir_foreach_use_including_if(use, def) {
            has_use = true;
            if (nir_src_get_block(use) == block) {
               has_same_block = true;
               break;
            }
         }
         if (has_use && !has_same_block)
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_sink_branch_alu(nir_shader *shader, bool keep_light_phi)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl->structured || exec_list_is_singular(&impl->body) ||
       !impl_has_cross_block_alu_root(impl))
      return nir_no_progress(impl);

   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_dominance |
                           nir_metadata_dominance_lca | nir_metadata_live_defs |
                           nir_metadata_instr_index);
   uint8_t *sizes = calloc(impl->ssa_alloc, sizeof(*sizes));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            sizes[def->index] = halves(def);
      }
   }

   unsigned peak = 0;
   nir_foreach_block(block, impl) {
      peak = MAX2(peak, pressure(&block->live_in, sizes));
      peak = MAX2(peak, pressure(&block->live_out, sizes));
   }

   /* Visit destinations first. Moved defs are never reconsidered. Only
    * outputs lose liveness, so the original live sets conservatively bound
    * later insertions at the same block entry.
    */
   bool progress = false;
   unsigned budget = CLONE_BUDGET;
   struct util_dynarray roots = UTIL_DYNARRAY_INIT;
   nir_foreach_block_reverse(block, impl) {
      util_dynarray_clear(&roots);
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             u_sparse_bitset_test(&block->live_out,
                                  nir_instr_def(instr)->index))
            util_dynarray_append(&roots, nir_instr_def(instr));
      }
      util_dynarray_foreach(&roots, nir_def *, root) {
         struct cone c = {.from = block};
         if (nir_def_block(*root) != block || !collect(&c, *root))
            continue;
         if (c.to[1] && (c.count < MIN_CLONE_OPS || c.count > budget))
            continue;
         if (!fits(&c, c.to[0], peak, sizes) ||
             (c.to[1] && !fits(&c, c.to[1], peak, sizes)))
            continue;

         /* In the lighting shaders, extending a scalar phi's
          * lifetime to sink these short expressions prevents flattening
          * the intervening branch. Keep the add and multiply trees together.
          */
         if (keep_light_phi && !c.to[1] && c.extra_count == 1 &&
             c.extra[0]->bit_size == 32 && c.extra[0]->num_components == 1 &&
             nir_def_instr(c.extra[0])->type == nir_instr_type_phi) {
            nir_op op = nir_def_as_alu_or_null(*root)->op;
            if ((op == nir_op_fadd && c.count == 3) ||
                (op == nir_op_fmul && c.count == 2))
               continue;
         }

         sink(shader, &c);
         if (c.to[1])
            budget -= c.count;
         progress = true;
      }
   }

   util_dynarray_fini(&roots);
   free(sizes);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
