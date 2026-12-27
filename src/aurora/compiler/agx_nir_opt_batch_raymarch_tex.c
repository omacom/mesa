/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "util/set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

/*
 * Batch independent explicit-LOD texture fetches across deeply nested
 * early-exit raymarch ladders:
 *
 *    t0 = txl(lod, coord0, tex, samp)
 *    if (hit0) {
 *    } else {
 *       t1 = txl(lod, coord1, tex, samp)    // independent of t0, same tex/samp
 *       if (hit1) {
 *       } else {
 *          t2 = txl(lod, coord2, tex, samp) // independent of t0/t1
 *          if (hit2) { ... } else { ... }
 *       }
 *    }
 *
 * Unrolled screen-space raymarchers emit 16-32 levels of nested early-exit ifs
 * where every control-flow boundary drains the texture scoreboard before
 * issuing the next step's independent texture fetch. Merging up to batch_size
 * consecutive steps sharing the exact same texture/sampler handles issues
 * batch_size fetches back-to-back in one block, cuts CF depth by batch_size,
 * and selects the first-hitting step's outputs with bcsel.
 *
 * Safety:
 * - Only fires on confirmed ladders of >= 3 consecutive matching steps
 *   (4 total fetches) so ordinary shallow branches are untouched.
 * - Only speculates explicit-LOD nir_texop_txl (non-sparse, non-nonuniform)
 *   whose texture and sampler handles match an unconditionally executed anchor
 *   txl already in the dominating block, guaranteeing live bound descriptors.
 * - Only merges steps whose texture operands do not depend on any texture
 *   already in the batch, ensuring real memory-level parallelism.
 */

#define MAX_STEP_INSTRS 32u
#define MAX_LADDER_PHIS 8u
#define MIN_LADDER_STEPS 3u

static bool
cf_list_is_single_block(struct exec_list *list, nir_block **block_out)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (node->type != nir_cf_node_block)
      return false;
   *block_out = nir_cf_node_as_block(node);
   return true;
}

static bool
block_has_only_phis(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_phi)
         return false;
   }
   return true;
}

static bool
alu_is_trap_free(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static bool
tex_is_batchable_txl(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_txl || tex->is_sparse ||
       tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->texture_2_non_uniform || tex->sampler_2_non_uniform ||
       nir_tex_instr_has_implicit_derivative(tex))
      return false;

   /* Keep live register pressure modest by limiting to narrow reads (e.g.
    * scalar depth/mask raymarch taps). */
   if (util_bitcount(nir_def_components_read(&tex->def)) > 2)
      return false;

   return true;
}

static bool
tex_src_must_match(nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_projector:
   case nir_tex_src_comparator:
   case nir_tex_src_bias:
   case nir_tex_src_lod:
   case nir_tex_src_min_lod:
   case nir_tex_src_ms_index:
   case nir_tex_src_ddx:
   case nir_tex_src_ddy:
   case nir_tex_src_backend1:
   case nir_tex_src_backend2:
      return false;
   default:
      return true;
   }
}

static bool
tex_same_resource(const nir_tex_instr *a, const nir_tex_instr *b)
{
   if (a->op != b->op || a->sampler_dim != b->sampler_dim ||
       a->is_array != b->is_array || a->is_shadow != b->is_shadow ||
       a->texture_index != b->texture_index ||
       a->sampler_index != b->sampler_index ||
       a->texture_array_size != b->texture_array_size ||
       a->backend_flags != b->backend_flags ||
       a->embedded_sampler != b->embedded_sampler ||
       a->embedded_sampler_2 != b->embedded_sampler_2 ||
       a->num_srcs != b->num_srcs)
      return false;

   for (unsigned s = 0; s < a->num_srcs; ++s) {
      if (a->src[s].src_type != b->src[s].src_type)
         return false;
      if (tex_src_must_match(a->src[s].src_type) &&
          a->src[s].src.ssa != b->src[s].src.ssa)
         return false;
   }
   return true;
}

struct dep_check {
   const struct set *deps;
   bool found;
};

static bool
dep_src_cb(nir_src *src, void *state)
{
   struct dep_check *chk = state;
   if (_mesa_set_search(chk->deps, nir_def_instr(src->ssa))) {
      chk->found = true;
      return false;
   }
   return true;
}

static bool
instr_depends_on_set(nir_instr *instr, const struct set *deps)
{
   struct dep_check chk = {.deps = deps, .found = false};
   nir_foreach_src(instr, dep_src_cb, &chk);
   return chk.found;
}

static nir_tex_instr *
find_anchor_tex_in_block(nir_block *block, unsigned *tex_count_out)
{
   nir_tex_instr *last_txl = NULL;
   unsigned count = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex) {
         count++;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex_is_batchable_txl(tex))
            last_txl = tex;
      }
   }
   *tex_count_out = count;
   return last_txl;
}

struct matched_step {
   bool arm_a_is_then;
   bool arm_b_is_then;
   nir_block *exit_a_blk;
   nir_block *exit_b_blk;
   nir_block *pre_blk;
   nir_if *inner_if;
   nir_block *post_blk;
   nir_block *outer_merge_blk;
   struct exec_list *other_list;
   nir_tex_instr *step_tex;
};

static bool
match_nested_step(nir_if *outer_if, const nir_tex_instr *anchor_tex,
                  struct matched_step *out)
{
   nir_block *exit_a_blk = NULL;
   bool arm_a_is_then = false;
   struct exec_list *other_list = NULL;

   nir_block *cand_blk = NULL;
   if (cf_list_is_single_block(&outer_if->then_list, &cand_blk) &&
       exec_list_is_empty(&cand_blk->instr_list)) {
      arm_a_is_then = true;
      exit_a_blk = cand_blk;
      other_list = &outer_if->else_list;
   } else if (cf_list_is_single_block(&outer_if->else_list, &cand_blk) &&
              exec_list_is_empty(&cand_blk->instr_list)) {
      arm_a_is_then = false;
      exit_a_blk = cand_blk;
      other_list = &outer_if->then_list;
   } else {
      return false;
   }

   /* other_list must be exactly [pre_blk, inner_if, post_blk]. */
   if (exec_list_length(other_list) != 3)
      return false;

   nir_cf_node *n0 =
      exec_node_data(nir_cf_node, exec_list_get_head(other_list), node);
   nir_cf_node *n1 = nir_cf_node_next(n0);
   nir_cf_node *n2 = nir_cf_node_next(n1);
   if (n0->type != nir_cf_node_block || n1->type != nir_cf_node_if ||
       n2->type != nir_cf_node_block)
      return false;

   nir_block *pre_blk = nir_cf_node_as_block(n0);
   nir_if *inner_if = nir_cf_node_as_if(n1);
   nir_block *post_blk = nir_cf_node_as_block(n2);

   if (nir_block_ends_in_jump(pre_blk) || !block_has_only_phis(post_blk))
      return false;

   /* pre_blk must contain pure trap-free ALU + exactly one matching txl. */
   nir_tex_instr *step_tex = NULL;
   unsigned n_instrs = 0;
   nir_foreach_instr(instr, pre_blk) {
      if (++n_instrs > MAX_STEP_INSTRS)
         return false;

      switch (instr->type) {
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_alu:
         if (!alu_is_trap_free(nir_instr_as_alu(instr)))
            return false;
         break;
      case nir_instr_type_tex: {
         if (step_tex)
            return false;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (!tex_is_batchable_txl(tex) || !tex_same_resource(anchor_tex, tex))
            return false;
         step_tex = tex;
         break;
      }
      default:
         return false;
      }
   }
   if (!step_tex)
      return false;

   /* inner_if must also have an empty single-block exit arm. */
   nir_block *exit_b_blk = NULL;
   bool arm_b_is_then = false;
   if (cf_list_is_single_block(&inner_if->then_list, &cand_blk) &&
       exec_list_is_empty(&cand_blk->instr_list)) {
      arm_b_is_then = true;
      exit_b_blk = cand_blk;
   } else if (cf_list_is_single_block(&inner_if->else_list, &cand_blk) &&
              exec_list_is_empty(&cand_blk->instr_list)) {
      arm_b_is_then = false;
      exit_b_blk = cand_blk;
   } else {
      return false;
   }

   nir_cf_node *after_outer = nir_cf_node_next(&outer_if->cf_node);
   if (!after_outer || after_outer->type != nir_cf_node_block)
      return false;
   nir_block *outer_merge_blk = nir_cf_node_as_block(after_outer);

   /* Every phi in post_blk may only feed phis in outer_merge_blk. */
   nir_foreach_phi(inner_phi, post_blk) {
      nir_foreach_use_including_if(src, &inner_phi->def) {
         if (nir_src_is_if(src))
            return false;
         nir_instr *use = nir_src_use_instr(src);
         if (use->type != nir_instr_type_phi || use->block != outer_merge_blk)
            return false;
      }
   }

   nir_block *inner_body_end = arm_b_is_then
                                  ? nir_if_last_else_block(inner_if)
                                  : nir_if_last_then_block(inner_if);

   unsigned n_phis = 0;
   nir_foreach_phi(outer_phi, outer_merge_blk) {
      if (++n_phis > MAX_LADDER_PHIS)
         return false;
      nir_phi_src *src_a = nir_phi_get_src_from_block(outer_phi, exit_a_blk);
      nir_phi_src *src_post = nir_phi_get_src_from_block(outer_phi, post_blk);
      if (!src_a || !src_post)
         return false;

      nir_def *val_post = src_post->src.ssa;
      if (nir_def_instr(val_post)->type == nir_instr_type_phi &&
          nir_def_block(val_post) == post_blk) {
         nir_phi_instr *inner_phi = nir_instr_as_phi(nir_def_instr(val_post));
         if (!nir_phi_get_src_from_block(inner_phi, exit_b_blk) ||
             !nir_phi_get_src_from_block(inner_phi, inner_body_end))
            return false;
      }
   }

   out->arm_a_is_then = arm_a_is_then;
   out->arm_b_is_then = arm_b_is_then;
   out->exit_a_blk = exit_a_blk;
   out->exit_b_blk = exit_b_blk;
   out->pre_blk = pre_blk;
   out->inner_if = inner_if;
   out->post_blk = post_blk;
   out->outer_merge_blk = outer_merge_blk;
   out->other_list = other_list;
   out->step_tex = step_tex;
   return true;
}

static bool
step_tex_is_independent_of_prev_tex(nir_block *prev_blk, nir_block *pre_blk,
                                    nir_tex_instr *step_tex)
{
   void *mem_ctx = ralloc_context(NULL);
   struct set *deps = _mesa_pointer_set_create(mem_ctx);

   nir_foreach_instr(instr, prev_blk) {
      if (instr->type == nir_instr_type_tex ||
          instr_depends_on_set(instr, deps))
         _mesa_set_add(deps, instr);
   }

   bool dependent = false;
   nir_foreach_instr(instr, pre_blk) {
      if (instr == &step_tex->instr) {
         dependent = instr_depends_on_set(instr, deps);
         break;
      }
      if (instr_depends_on_set(instr, deps))
         _mesa_set_add(deps, instr);
   }

   ralloc_free(mem_ctx);
   return !dependent;
}

static unsigned
count_ladder_steps(nir_if *outer_if, const nir_tex_instr *anchor_tex,
                   unsigned limit)
{
   unsigned depth = 0;
   nir_if *cur = outer_if;
   while (depth < limit) {
      struct matched_step st;
      if (!match_nested_step(cur, anchor_tex, &st))
         break;
      depth++;
      cur = st.inner_if;
   }
   return depth;
}

struct phi_batch_rewire {
   nir_phi_instr *outer_phi;
   nir_def *val_a;
   nir_def *val_b;
   nir_def *val_body;
};

static bool
apply_step_merge(nir_if *outer_if, const struct matched_step *st)
{
   nir_block *inner_body_end = st->arm_b_is_then
                                  ? nir_if_last_else_block(st->inner_if)
                                  : nir_if_last_then_block(st->inner_if);

   struct util_dynarray rewires;
   util_dynarray_init(&rewires, NULL);

   nir_foreach_phi(outer_phi, st->outer_merge_blk) {
      nir_phi_src *src_a = nir_phi_get_src_from_block(outer_phi, st->exit_a_blk);
      nir_phi_src *src_post =
         nir_phi_get_src_from_block(outer_phi, st->post_blk);
      nir_def *val_a = src_a->src.ssa;
      nir_def *val_post = src_post->src.ssa;
      nir_def *val_b = val_post;
      nir_def *val_body = val_post;

      if (nir_def_instr(val_post)->type == nir_instr_type_phi &&
          nir_def_block(val_post) == st->post_blk) {
         nir_phi_instr *inner_phi = nir_instr_as_phi(nir_def_instr(val_post));
         val_b = nir_phi_get_src_from_block(inner_phi, st->exit_b_blk)->src.ssa;
         val_body =
            nir_phi_get_src_from_block(inner_phi, inner_body_end)->src.ssa;
      }

      struct phi_batch_rewire rw = {
         .outer_phi = outer_phi,
         .val_a = val_a,
         .val_b = val_b,
         .val_body = val_body,
      };
      util_dynarray_append(&rewires, rw);
   }

   /* 1. Hoist step instructions before outer_if. */
   nir_cursor before_outer = nir_before_cf_node(&outer_if->cf_node);
   nir_foreach_instr_safe(instr, st->pre_blk) {
      nir_instr_move(before_outer, instr);
   }

   /* 2. Build merged exit condition and first-hit selects before outer_if. */
   nir_builder b = nir_builder_at(nir_before_cf_node(&outer_if->cf_node));
   nir_def *outer_cond = outer_if->condition.ssa;
   nir_def *inner_cond = st->inner_if->condition.ssa;
   nir_def *exit_a = st->arm_a_is_then ? outer_cond : nir_inot(&b, outer_cond);
   nir_def *exit_b = st->arm_b_is_then ? inner_cond : nir_inot(&b, inner_cond);
   nir_def *merged_exit = nir_ior(&b, exit_a, exit_b);
   nir_def *new_outer_cond =
      st->arm_a_is_then ? merged_exit : nir_inot(&b, merged_exit);
   nir_src_rewrite(&outer_if->condition, new_outer_cond);

   /* 3. Rewire outer_merge_blk phis: exit_a selects first hit (exit_a ? a : b);
    *    post_blk takes inner_body_end's value. */
   util_dynarray_foreach(&rewires, struct phi_batch_rewire, rw) {
      nir_def *win = rw->val_a == rw->val_b
                        ? rw->val_a
                        : nir_bcsel(&b, exit_a, rw->val_a, rw->val_b);
      nir_phi_src *src_a =
         nir_phi_get_src_from_block(rw->outer_phi, st->exit_a_blk);
      nir_phi_src *src_post =
         nir_phi_get_src_from_block(rw->outer_phi, st->post_blk);
      nir_src_rewrite(&src_a->src, win);
      nir_src_rewrite(&src_post->src, rw->val_body);
   }
   util_dynarray_fini(&rewires);

   /* 4. Remove inner_if's dead phis in post_blk, extract inner body, and
    *    splice it into outer_if's continue arm. */
   nir_foreach_phi_safe(inner_phi, st->post_blk) {
      nir_instr_remove(&inner_phi->instr);
   }

   struct exec_list *inner_body_list =
      st->arm_b_is_then ? &st->inner_if->else_list : &st->inner_if->then_list;
   nir_cf_list body_cf;
   nir_cf_extract(&body_cf, nir_before_cf_list(inner_body_list),
                  nir_after_cf_list(inner_body_list));

   nir_cf_node_remove(&st->inner_if->cf_node);
   nir_cf_reinsert(&body_cf, nir_after_cf_list(st->other_list));

   nir_foreach_phi_safe(outer_phi, st->outer_merge_blk) {
      nir_def *first = NULL;
      bool all_same = true;
      nir_foreach_phi_src(ps, outer_phi) {
         if (!first)
            first = ps->src.ssa;
         else if (ps->src.ssa != first)
            all_same = false;
      }
      if (all_same && first)
         nir_def_replace(&outer_phi->def, first);
   }

   return true;
}

static bool
batch_raymarch_in_list(struct exec_list *cf_list, unsigned batch_size,
                       bool in_ladder)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_cf_node *prev_node = nir_cf_node_prev(&nif->cf_node);
         bool child_in_ladder = false;

         if (prev_node && prev_node->type == nir_cf_node_block) {
            nir_block *prev_blk = nir_cf_node_as_block(prev_node);
            unsigned prev_tex_count = 0;
            nir_tex_instr *anchor_tex =
               find_anchor_tex_in_block(prev_blk, &prev_tex_count);
            if (anchor_tex && prev_tex_count < batch_size) {
               const bool ok_ladder =
                  in_ladder ||
                  count_ladder_steps(nif, anchor_tex, MIN_LADDER_STEPS) >=
                     MIN_LADDER_STEPS;
               if (ok_ladder) {
                  unsigned merged = 0;
                  while (prev_tex_count + merged < batch_size) {
                     struct matched_step st;
                     if (!match_nested_step(nif, anchor_tex, &st))
                        break;
                     if (!step_tex_is_independent_of_prev_tex(
                            prev_blk, st.pre_blk, st.step_tex))
                        break;
                     apply_step_merge(nif, &st);
                     merged++;
                     progress = true;
                  }
                  if (merged > 0)
                     child_in_ladder = true;
               }
            }
         }

         progress |= batch_raymarch_in_list(&nif->then_list, batch_size,
                                            child_in_ladder);
         progress |= batch_raymarch_in_list(&nif->else_list, batch_size,
                                            child_in_ladder);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= batch_raymarch_in_list(&loop->body, batch_size, false);
         progress |= batch_raymarch_in_list(&loop->continue_list,
                                            batch_size, false);
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

bool
agx_nir_opt_batch_raymarch_tex(nir_shader *nir, unsigned batch_size)
{
   if (batch_size < 2u)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      const bool impl_progress =
         !impl->function->is_preamble &&
         batch_raymarch_in_list(&impl->body, batch_size, false);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }
   return progress;
}
