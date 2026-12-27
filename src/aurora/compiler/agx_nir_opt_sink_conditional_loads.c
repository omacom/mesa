/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Sink non-volatile, non-atomic, non-coherent buffer/shared/image loads and
 * explicit-LOD texture fetches into a strictly dominated conditional branch
 * when no intervening instruction or control-flow node may write memory or
 * synchronize.
 *
 * nir_opt_sink only moves buffer loads marked ACCESS_CAN_REORDER and does not
 * sink shared loads, storage-image loads, load_constant_agx, or texture
 * fetches. Shaders that read input SSBOs, shared memory, or storage images
 * without readonly/restrict qualifiers and write memory elsewhere leave those
 * loads without ACCESS_CAN_REORDER even when no store, atomic, barrier, or
 * call exists between the load and the branch that exclusively consumes it.
 * Sinking such loads and derivative-free texture fetches into the consuming
 * branch avoids issuing them on skipped SIMD groups, shortens live ranges
 * across the branch, and keeps nir_opt_peephole_select from flattening the
 * guarded body.
 */

#include "agx_nir.h"
#include "agx_shader_profile.h"
#include "agx_texture_loop.h"
#include "compiler/nir/nir.h"

#define MAX_CF_DEPTH 32

static bool
is_sinkable_load(nir_instr *instr, bool *can_reorder_out,
                 bool *preserve_uniform_preamble_out)
{
   *can_reorder_out = false;
   *preserve_uniform_preamble_out = false;

   if (instr->type == nir_instr_type_tex) {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (nir_tex_instr_has_implicit_derivative(tex))
         return false;

      switch (tex->op) {
      case nir_texop_txf:
      case nir_texop_txf_ms:
      case nir_texop_txl:
      case nir_texop_txd:
      case nir_texop_tg4:
         /* Keep uniform texture reads outside divergent ifs so
          * agx_nir_opt_preamble can hoist them into the constant program, and
          * require a hazard-free path (can_reorder = false). */
         *preserve_uniform_preamble_out = true;
         return true;
      default:
         return false;
      }
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref: {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!deref ||
          !nir_deref_mode_is_one_of(deref, nir_var_mem_ssbo |
                                            nir_var_mem_global |
                                            nir_var_mem_shared))
         return false;
      break;
   }
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_bounded:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_image_load:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_image_deref_load:
      break;
   case nir_intrinsic_load_constant_agx:
      *preserve_uniform_preamble_out = true;
      break;
   default:
      return false;
   }

   if (nir_intrinsic_has_access(intr)) {
      const enum gl_access_qualifier access = nir_intrinsic_access(intr);
      if (access & (ACCESS_VOLATILE | ACCESS_ATOMIC | ACCESS_COHERENT))
         return false;
   }

   *can_reorder_out = nir_intrinsic_can_reorder(intr);
   return true;
}

static bool
use_is_cross_lane_or_deriv(const nir_src *use)
{
   if (nir_src_is_if(use))
      return false;

   const nir_instr *user = nir_src_use_instr(use);
   if (user->type == nir_instr_type_tex)
      return nir_tex_instr_has_implicit_derivative(nir_instr_as_tex(user));

   if (user->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
      if (nir_intrinsic_has_semantic(
             intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP) ||
          intr->intrinsic == nir_intrinsic_quad_ballot_agx)
         return true;

      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddy_coarse:
         return true;
      default:
         break;
      }
   }

   return false;
}

static bool
def_is_known_divergent(nir_def *def, unsigned depth)
{
   if (!def || depth >= 8)
      return false;

   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; i++) {
         if (def_is_known_divergent(alu->src[i].src.ssa, depth + 1))
            return true;
      }
      return false;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      for (unsigned i = 0; i < tex->num_srcs; i++) {
         if (def_is_known_divergent(tex->src[i].src.ssa, depth + 1))
            return true;
      }
      return false;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_global_invocation_index:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_primitive_id:
      case nir_intrinsic_load_sample_id:
      case nir_intrinsic_load_sample_pos:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_coefficients_agx:
         return true;

      case nir_intrinsic_load_shared:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_agx:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_image_load:
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_image_deref_load: {
         unsigned num_srcs = nir_intrinsic_infos[intr->intrinsic].num_srcs;
         for (unsigned i = 0; i < num_srcs; i++) {
            if (def_is_known_divergent(intr->src[i].ssa, depth + 1))
               return true;
         }
         return false;
      }

      default:
         return false;
      }
   }

   default:
      return false;
   }
}

static bool
instr_may_interfere(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (!(nir_intrinsic_infos[intr->intrinsic].flags &
         NIR_INTRINSIC_CAN_ELIMINATE))
      return true;

   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
      return true;

   return false;
}

static bool
cf_node_may_interfere(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (instr_may_interfere(instr))
            return true;
      }
   }
   return false;
}

static nir_loop *
innermost_loop(nir_cf_node *node)
{
   for (; node != NULL; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

static bool
path_is_safe(nir_instr *load, nir_block *def_block, nir_block *target,
             bool can_reorder, bool has_div, bool forbid_divergent_if)
{
   nir_cf_node *parent = def_block->cf_node.parent;
   nir_cf_node *chain[MAX_CF_DEPTH];
   unsigned depth = 0;

   for (nir_cf_node *node = &target->cf_node; node != parent;
        node = node->parent) {
      if (!node || depth == MAX_CF_DEPTH)
         return false;
      /* Require strictly nested ifs (never cross a loop boundary). */
      if (depth > 0) {
         if (node->type != nir_cf_node_if)
            return false;
         if (forbid_divergent_if &&
             (!has_div || nir_cf_node_as_if(node)->condition.ssa->divergent))
            return false;
      }
      chain[depth++] = node;
   }

   /* Must descend into at least one nir_if strictly below def_block's parent. */
   if (depth < 2)
      return false;

   if (can_reorder)
      return true;

   /* 1. Remaining instructions in def_block after load. */
   for (struct exec_node *n = load->node.next; !exec_node_is_tail_sentinel(n);
        n = n->next) {
      if (instr_may_interfere(exec_node_data(nir_instr, n, node)))
         return false;
   }

   /* 2. Sibling CF nodes in parent strictly between def_block and the
    * outermost enclosing if. */
   nir_cf_node *outer_if = chain[depth - 1];
   bool reached = false;
   for (nir_cf_node *s = nir_cf_node_next(&def_block->cf_node); s != NULL;
        s = nir_cf_node_next(s)) {
      if (s == outer_if) {
         reached = true;
         break;
      }
      if (cf_node_may_interfere(s))
         return false;
   }
   if (!reached)
      return false;

   /* 3. Within each enclosing if arm, all CF nodes preceding the child
    * containing target. */
   for (unsigned d = depth - 1; d-- > 0;) {
      for (nir_cf_node *s = nir_cf_node_prev(chain[d]); s != NULL;
           s = nir_cf_node_prev(s)) {
         if (cf_node_may_interfere(s))
            return false;
      }
   }

   return true;
}

static nir_block *
find_sink_target(nir_instr *load, bool can_reorder,
                 bool preserve_uniform_preamble, bool has_div)
{
   nir_def *def = nir_instr_def(load);
   if (!def)
      return NULL;

   nir_block *def_block = load->block;
   if (nir_block_is_unreachable(def_block))
      return NULL;

   bool forbid_divergent_if =
      preserve_uniform_preamble &&
      !(has_div ? def->divergent : def_is_known_divergent(def, 0));

   nir_block *lca = NULL;
   nir_foreach_use_including_if(use, def) {
      /* nir_dominance_lca() ignores unreachable blocks, which would sink the
       * load past an unreachable instruction, if-condition, or phi predecessor
       * edge and break SSA dominance in NIR validation. */
      nir_block *use_block = nir_src_get_block(use);
      if (nir_block_is_unreachable(use_block))
         return NULL;

      if (use_is_cross_lane_or_deriv(use))
         forbid_divergent_if = true;

      lca = nir_dominance_lca(lca, use_block);
   }

   if (!lca || lca == def_block)
      return NULL;

   /* Never sink into or out of a loop. */
   nir_loop *def_loop = innermost_loop(&def_block->cf_node);
   while (lca && lca != def_block && innermost_loop(&lca->cf_node) != def_loop)
      lca = lca->imm_dom;

   if (!lca || lca == def_block)
      return NULL;

   for (nir_block *target = lca; target && target != def_block;
        target = target->imm_dom) {
      if (target->cf_node.parent == def_block->cf_node.parent)
         break;
      if (path_is_safe(load, def_block, target, can_reorder, has_div,
                       forbid_divergent_if))
         return target;
   }

   return NULL;
}

static bool
cf_list_has_if(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if)
         return true;
      if (node->type == nir_cf_node_loop &&
          cf_list_has_if(&nir_cf_node_as_loop(node)->body))
         return true;
   }
   return false;
}

static bool
impl_has_cross_block_sinkable_load(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         bool can_reorder, preserve_uniform_preamble;
         if (!is_sinkable_load(instr, &can_reorder, &preserve_uniform_preamble))
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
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
agx_nir_opt_sink_conditional_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_if(&impl->body) ||
          !impl_has_cross_block_sinkable_load(impl)) {
         nir_no_progress(impl);
         continue;
      }

      /* Reuse existing divergence metadata when already valid instead of
       * invoking nir_divergence_analysis(), which asserts on nir_jump_return
       * and backend-specific AGX intrinsics present in post-lowering NIR. */
      const bool has_div =
         (impl->valid_metadata & nir_metadata_divergence) != 0;
      nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_dominance_lca);

      bool impl_progress = false;
      const bool light = agx_shader_profile(shader)->kind == AGX_PROFILE_LIGHT;
      nir_foreach_block_reverse(block, impl) {
         /* Keep compute fetches issued together when they already form a
          * batch. Sinking a member into a later branch splits the batch. */
         const bool batch = light ||
            (shader->info.stage == MESA_SHADER_COMPUTE &&
             !innermost_loop(&block->cf_node) &&
             agx_block_has_texture_pair(block));
         nir_foreach_instr_reverse_safe(instr, block) {
            if (batch && instr->type == nir_instr_type_tex)
               continue;
            /* In lighting, a constant read can feed a later texture batch. */
            if (light && instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx)
               continue;

            bool can_reorder, preserve_uniform_preamble;
            if (!is_sinkable_load(instr, &can_reorder,
                                  &preserve_uniform_preamble))
               continue;

            nir_block *target =
               find_sink_target(instr, can_reorder, preserve_uniform_preamble,
                                has_div);
            if (!target)
               continue;

            nir_instr_remove(instr);
            nir_instr_insert(nir_after_phis(target), instr);
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
