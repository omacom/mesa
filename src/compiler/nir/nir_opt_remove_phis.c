/*
 * Copyright © 2015 Connor Abbott
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *
 * Authors:
 *    Connor Abbott (cwabbott0@gmail.com)
 *
 */

#include "nir.h"
#include "nir_builder.h"
#include "util/hash_table.h"

static bool
phi_srcs_equal(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;

   nir_instr *a_instr = nir_def_instr(a);
   nir_instr *b_instr = nir_def_instr(b);

   if (a_instr->type != b_instr->type)
      return false;

   if (a_instr->type != nir_instr_type_alu &&
       a_instr->type != nir_instr_type_load_const)
      return false;

   if (!nir_instrs_equal(a_instr, b_instr))
      return false;

   /* nir_instrs_equal ignores fp_math_ctrl */
   if (a_instr->type == nir_instr_type_alu) {
      nir_alu_instr *a_alu = nir_def_as_alu(a);
      nir_alu_instr *b_alu = nir_def_as_alu(b);
      if (a_alu->fp_math_ctrl != b_alu->fp_math_ctrl)
         return false;
   }

   return true;
}

static bool
src_dominates_block(nir_src *src, void *state)
{
   nir_block *block = state;
   return nir_block_dominates(nir_def_block(src->ssa), block);
}

static bool
can_rematerialize_phi_src(nir_block *imm_dom, nir_def *def)
{
   if (nir_def_is_alu(def)) {
      return nir_foreach_src(nir_def_instr(def), src_dominates_block, imm_dom);
   } else if (nir_def_is_const(def)) {
      return true;
   }
   return false;
}

/*
 * This is a pass for removing phi nodes that look like:
 * a = phi(b, b, b, ...)
 *
 * Note that we can't always ignore undef sources here, or else we may create a
 * situation where the definition of b isn't dominated by its uses. We're
 * allowed to do this since the definition of b must dominate all of the
 * phi node's predecessors, which means it must dominate the phi node as well
 * as all of the phi node's uses. In essence, the phi node acts as a copy
 * instruction. b can't be another phi node in the same block, since the only
 * time when phi nodes can source other phi nodes defined in the same block is
 * at the loop header, and in that case one of the sources of the phi has to
 * be from before the loop and that source can't be b.
 */

static bool
remove_phis_instr(nir_builder *b, nir_phi_instr *phi, void *unused)
{
   nir_block *block = phi->instr.block;
   nir_def *def = NULL;
   bool needs_remat = false;
   nir_phi_instr *nested_phi = NULL;

   /* Skip unreachable phis, they should be removed by nir_opt_dead_cf. */
   if (nir_block_is_unreachable(block))
      return false;

   nir_foreach_phi_src(src, phi) {
      /* For phi nodes at the beginning of loops, we may encounter some
       * sources from backedges that point back to the destination of the
       * same phi, i.e. something like:
       *
       * b = phi(a, b)
       *
       * We can safely ignore these sources, since if all of the normal
       * sources point to the same definition, then that definition must
       * still dominate the phi node, and the phi will still always take
       * the value of that definition.
       */
      if (src->src.ssa == &phi->def)
         continue;

      /* Ignore undef sources. */
      if (nir_src_is_undef(src->src))
         continue;

      /* This src is from a loop back-edge and itself is another phi. */
      if (src->pred->index > block->index && nir_src_is_phi(src->src)) {
         if (nested_phi)
            return false;

         nested_phi = nir_src_as_phi(src->src);
         continue;
      }

      if (def == NULL) {
         def = src->src.ssa;
         if (!nir_block_dominates(nir_def_block(def), block->imm_dom)) {
            if (!can_rematerialize_phi_src(block->imm_dom, def))
               return false;
            needs_remat = true;
         }
      } else if (!phi_srcs_equal(src->src.ssa, def)) {
         return false;
      }
   }

   if (nested_phi) {
      if (!def)
         return false;

      /* For phi-sources from loop back-edges, if the source is another phi,
       * check if the source-phi only uses this phi's definition or equal
       * sources, i.e. something like:
       *
       * b = phi (a, c)
       * ...
       * c = phi (b, a)
       */
      nir_foreach_phi_src(src, nested_phi) {
         if (src->src.ssa != &phi->def && !phi_srcs_equal(src->src.ssa, def))
            return false;
      }
   }

   if (!def) {
      /* In this case, the phi had no non undef sources. So turn it into an undef. */
      b->cursor = nir_after_phis(block);
      def = nir_undef(b, phi->def.num_components, phi->def.bit_size);
   } else if (needs_remat) {
      b->cursor = nir_after_block_before_jump(block->imm_dom);
      nir_instr *remat = nir_instr_clone(b->shader, nir_def_instr(def));
      nir_builder_instr_insert(b, remat);
      def = nir_instr_def(remat);
   }

   nir_def_replace(&phi->def, def);
   return true;
}

struct undef_phi_key {
   nir_block *pred;
   nir_def *def;
   uint64_t meta;
};

static uint32_t
hash_undef_phi_key(const void *key)
{
   const struct undef_phi_key *k = key;
   uintptr_t parts[3] = {
      (uintptr_t)k->pred,
      (uintptr_t)k->def,
      (uintptr_t)k->meta,
   };
   return _mesa_hash_data(parts, sizeof(parts));
}

static bool
cmp_undef_phi_key(const void *a, const void *b)
{
   const struct undef_phi_key *ka = a;
   const struct undef_phi_key *kb = b;
   return ka->pred == kb->pred && ka->def == kb->def && ka->meta == kb->meta;
}

static nir_def *
phi_src_for_pred(nir_phi_instr *phi, nir_block *pred)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred)
         return src->src.ssa;
   }
   return NULL;
}

static bool
phi_can_refine_to(nir_phi_instr *phi_u, nir_phi_instr *phi_d,
                  bool has_divergence)
{
   if (phi_u == phi_d ||
       phi_u->def.num_components != phi_d->def.num_components ||
       phi_u->def.bit_size != phi_d->def.bit_size)
      return false;

   if (has_divergence && !phi_u->def.divergent && phi_d->def.divergent)
      return false;

   /* Avoid introducing a self-cycle if phi_d directly references phi_u. */
   nir_foreach_phi_src(src_d, phi_d) {
      if (src_d->src.ssa == &phi_u->def)
         return false;
   }

   nir_foreach_phi_src(src_u, phi_u) {
      nir_def *su = src_u->src.ssa;
      nir_def *sd = phi_src_for_pred(phi_d, src_u->pred);
      if (!sd)
         return false;

      if (su == sd || phi_srcs_equal(su, sd))
         continue;

      if (!nir_def_is_undef(su))
         return false;

      /* Without valid divergence metadata, only refine undef to values
       * guaranteed uniform (constants or undef) so a convergent phi cannot
       * become divergent. */
      if (!has_divergence && !nir_def_is_const(sd) && !nir_def_is_undef(sd))
         return false;
   }

   return true;
}

/* Merge sibling phis in the same block where one phi refines undef edges of
 * another (e.g. phi(undef, x) alongside phi(0, x)). Uses an O(N) bucket index
 * keyed by (pred, def, num_components, bit_size) and allocates nothing when a
 * block has no phis with undef sources. */
static bool
merge_undef_phis_block(nir_block *block, bool has_divergence)
{
   const unsigned num_preds = nir_block_num_preds(block);
   if (num_preds < 2 || num_preds > 8 || nir_block_is_unreachable(block))
      return false;

   const nir_cf_node *prev_cf = nir_cf_node_prev(&block->cf_node);
   const bool is_if_merge = prev_cf && prev_cf->type == nir_cf_node_if;

   unsigned num_phis = 0;
   unsigned num_undef_phis = 0;
   nir_foreach_phi(phi, block) {
      unsigned undefs = 0;
      nir_foreach_phi_src(src, phi) {
         if (nir_src_is_undef(src->src))
            undefs++;
      }
      if (undefs > 0 && undefs < num_preds)
         num_undef_phis++;
      num_phis++;
   }

   if (num_undef_phis == 0 || num_phis < 2)
      return false;

   struct phi_bucket_node {
      nir_phi_instr *phi;
      unsigned phi_idx;
      int next;
   };

   const unsigned max_entries = num_phis * num_preds;
   struct undef_phi_key *keys = malloc(max_entries * sizeof(*keys));
   struct phi_bucket_node *nodes = malloc(max_entries * sizeof(*nodes));
   bool *is_defined = calloc(num_phis, sizeof(*is_defined));
   bool *removed = calloc(num_phis, sizeof(*removed));
   struct hash_table *ht =
      _mesa_hash_table_create(NULL, hash_undef_phi_key, cmp_undef_phi_key);
   if (!keys || !nodes || !is_defined || !removed || !ht) {
      free(keys);
      free(nodes);
      free(is_defined);
      free(removed);
      _mesa_hash_table_destroy(ht, NULL);
      return false;
   }

   unsigned idx_counter = 0;
   nir_foreach_phi(phi, block) {
      bool has_undef = false;
      nir_foreach_phi_src(src, phi) {
         if (nir_src_is_undef(src->src)) {
            has_undef = true;
            break;
         }
      }
      phi->instr.pass_flags = idx_counter;
      is_defined[idx_counter] = !has_undef;
      idx_counter++;
   }

   unsigned node_count = 0;
   /* Index fully-defined phis first so undef-bearing phis prefer merging into
    * a fully-defined sibling regardless of instruction order in the block. */
   for (unsigned pass = 0; pass < 2; pass++) {
      nir_foreach_phi(phi, block) {
         unsigned p_idx = phi->instr.pass_flags;
         if ((pass == 0) != is_defined[p_idx])
            continue;

         const uint64_t meta =
            ((uint64_t)phi->def.num_components << 16) | phi->def.bit_size;
         nir_foreach_phi_src(src, phi) {
            if (nir_src_is_undef(src->src) || src->src.ssa == &phi->def)
               continue;
            keys[node_count] = (struct undef_phi_key){
               .pred = src->pred,
               .def = src->src.ssa,
               .meta = meta,
            };
            struct hash_entry *he =
               _mesa_hash_table_search(ht, &keys[node_count]);
            int head = he ? (int)(intptr_t)he->data : 0;
            nodes[node_count].phi = phi;
            nodes[node_count].phi_idx = p_idx;
            /* Store (idx + 1) in hash table so 0 is never confused with NULL. */
            nodes[node_count].next = head - 1;
            _mesa_hash_table_insert(ht, &keys[node_count],
                                    (void *)(intptr_t)(node_count + 1));
            node_count++;
         }
      }
   }

   bool progress = false;
   nir_foreach_phi_safe(phi_u, block) {
      unsigned u_idx = phi_u->instr.pass_flags;
      if (is_defined[u_idx])
         continue;

      nir_phi_src *first_def = NULL;
      unsigned defined_srcs = 0;
      nir_foreach_phi_src(src, phi_u) {
         if (!nir_src_is_undef(src->src)) {
            defined_srcs++;
            if (!first_def && src->src.ssa != &phi_u->def)
               first_def = src;
         }
      }
      if (!first_def)
         continue;

      /* Without valid divergence metadata, skip 1-defined-src non-boolean
       * if-merge phis so nir_divergence_ignore_undef_if_phi_srcs cannot lose
       * uniformity by refining undef to a second defined edge. */
      if (!has_divergence && is_if_merge && defined_srcs == 1 &&
          phi_u->def.bit_size != 1)
         continue;

      struct undef_phi_key k = {
         .pred = first_def->pred,
         .def = first_def->src.ssa,
         .meta = ((uint64_t)phi_u->def.num_components << 16) |
                 phi_u->def.bit_size,
      };
      struct hash_entry *he = _mesa_hash_table_search(ht, &k);
      if (!he)
         continue;

      nir_phi_instr *best = NULL;
      bool best_is_defined = false;
      for (int idx = (int)(intptr_t)he->data - 1; idx >= 0;
           idx = nodes[idx].next) {
         unsigned cand_idx = nodes[idx].phi_idx;
         if (removed[cand_idx] || cand_idx == u_idx)
            continue;
         nir_phi_instr *cand = nodes[idx].phi;
         if (!phi_can_refine_to(phi_u, cand, has_divergence))
            continue;
         if (!best || (is_defined[cand_idx] && !best_is_defined)) {
            best = cand;
            best_is_defined = is_defined[cand_idx];
            if (best_is_defined)
               break;
         }
      }

      if (best) {
         removed[u_idx] = true;
         nir_def_replace(&phi_u->def, &best->def);
         progress = true;
      }
   }

   free(keys);
   free(nodes);
   free(is_defined);
   free(removed);
   _mesa_hash_table_destroy(ht, NULL);
   return progress;
}

static bool
nir_opt_remove_phis_impl(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_dominance);
   const bool has_divergence =
      (impl->valid_metadata & nir_metadata_divergence) != 0;

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_phi_safe(phi, block) {
         if (remove_phis_instr(&b, phi, NULL))
            progress = true;
      }
      if (merge_undef_phis_block(block, has_divergence))
         progress = true;
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
nir_opt_remove_phis(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (nir_opt_remove_phis_impl(impl))
         progress = true;
   }

   return progress;
}

bool
nir_remove_single_src_phis_block(nir_block *block)
{
   assert(nir_block_num_preds(block) <= 1);
   bool progress = false;
   nir_foreach_phi_safe(phi, block) {
      nir_def *def = NULL;
      nir_foreach_phi_src(src, phi) {
         def = src->src.ssa;
         break;
      }

      if (!def) {
         nir_builder b = nir_builder_create(block->impl);
         b.cursor = nir_after_phis(block);
         def = nir_undef(&b, phi->def.num_components, phi->def.bit_size);
      }

      nir_def_replace(&phi->def, def);
      progress = true;
   }
   return progress;
}
