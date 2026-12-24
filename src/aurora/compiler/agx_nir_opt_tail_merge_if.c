/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Structural if/else tail merging (NIR CFG suffix sinking).
 *
 * DXIL->SPIR-V and structured control-flow legalization frequently emit large
 * if/else diamonds whose trailing suffix (blocks, nested ifs, and loops) is
 * structurally identical across both arms, differing only in a small set of
 * SSA inputs computed in the arm prefixes.
 *
 * Walk nir_if nodes bottom-up. Compare then_list and else_list backwards by
 * CF nodes and instructions (ignoring load_const placement differences), then
 * verify exact structural isomorphism and SSA bijection forwards from the
 * candidate split point. When the matched suffix is profitable, sink the
 * then-arm suffix immediately after the nir_if's merge phis, delete the
 * else-arm suffix, insert merge phis at the nir_if exit block for the
 * boundary inputs that differ between arms, and collapse after-if phis whose
 * inputs were paired definitions inside the merged suffix.
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include <string.h>

#define TAIL_MERGE_MIN_INSTRS          24u
#define TAIL_MERGE_MIN_LOOP_TEX_INSTRS 8u
#define TAIL_MERGE_MAX_BOUNDARY_PHIS   32u
#define TAIL_MERGE_MAX_RETRIES         8u
#define TAIL_MERGE_MAX_HOIST_PREFIX    8u
#define TAIL_MERGE_PREAMBLE_SLACK      4u

static bool
const_values_equal(const nir_def *a, const nir_def *b)
{
   if (a->num_components != b->num_components || a->bit_size != b->bit_size)
      return false;

   const nir_instr *ia = nir_def_instr(a);
   const nir_instr *ib = nir_def_instr(b);
   if (ia->type != nir_instr_type_load_const ||
       ib->type != nir_instr_type_load_const)
      return false;

   const nir_load_const_instr *ca = nir_instr_as_load_const(ia);
   const nir_load_const_instr *cb = nir_instr_as_load_const(ib);
   const uint64_t mask =
      a->bit_size == 64 ? UINT64_MAX : ((1ull << a->bit_size) - 1ull);

   for (unsigned i = 0; i < a->num_components; i++) {
      if (a->bit_size == 1) {
         if (ca->value[i].b != cb->value[i].b)
            return false;
      } else {
         if ((ca->value[i].u64 & mask) != (cb->value[i].u64 & mask))
            return false;
      }
   }
   return true;
}

static nir_instr *
prev_non_const_instr(nir_instr *instr)
{
   for (nir_instr *p = nir_instr_prev(instr); p; p = nir_instr_prev(p)) {
      if (p->type != nir_instr_type_load_const)
         return p;
   }
   return NULL;
}

static nir_instr *
last_non_const_instr(nir_block *block)
{
   for (nir_instr *p = nir_block_last_instr(block); p; p = nir_instr_prev(p)) {
      if (p->type != nir_instr_type_load_const)
         return p;
   }
   return NULL;
}

static nir_instr *
next_non_const_instr(nir_instr *instr)
{
   for (nir_instr *n = nir_instr_next(instr); n; n = nir_instr_next(n)) {
      if (n->type != nir_instr_type_load_const)
         return n;
   }
   return NULL;
}

static nir_instr *
first_non_const_instr(nir_block *block)
{
   for (nir_instr *n = nir_block_first_instr(block); n; n = nir_instr_next(n)) {
      if (n->type != nir_instr_type_load_const)
         return n;
   }
   return NULL;
}

static nir_cf_node *
cf_list_first(struct exec_list *list)
{
   if (exec_list_is_empty(list))
      return NULL;
   return exec_node_data(nir_cf_node, exec_list_get_head(list), node);
}

static bool
block_has_exact_two_preds(const nir_block *block, const nir_block *p0,
                          const nir_block *p1)
{
   if (util_dynarray_num_elements(&block->predecessors, nir_block *) != 2)
      return false;
   nir_block *const *preds = block->predecessors.data;
   return (preds[0] == p0 && preds[1] == p1) ||
          (preds[0] == p1 && preds[1] == p0);
}

static bool
intrinsic_disallowed(const nir_intrinsic_instr *intr, bool if_is_divergent)
{
   if (intr->intrinsic == nir_intrinsic_barrier &&
       nir_intrinsic_execution_scope(intr) != SCOPE_NONE)
      return true;

   /* Unconditionally reject workgroup/phase barriers, interlocks, paired
    * hardware transactions, shader-part boundary exports, and mesh/GS/helper
    * protocol intrinsics that must not be reordered across control flow. */
   switch (intr->intrinsic) {
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_allocate_mesh_uvb_agx:
   case nir_intrinsic_store_mesh_uvb_agx:
   case nir_intrinsic_store_object_childcount_agx:
   case nir_intrinsic_zs_transaction_agx:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_load_exported_agx:
   case nir_intrinsic_doorbell_agx:
   case nir_intrinsic_stack_map_agx:
   case nir_intrinsic_stack_unmap_agx:
   case nir_intrinsic_launch_mesh_workgroups:
   case nir_intrinsic_launch_mesh_workgroups_with_payload_deref:
   case nir_intrinsic_set_vertex_and_primitive_count:
   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_end_primitive:
   case nir_intrinsic_emit_vertex_with_counter:
   case nir_intrinsic_end_primitive_with_counter:
      return true;
   default:
      break;
   }

   if (if_is_divergent) {
      if (nir_intrinsic_has_semantic(
             intr, NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP))
         return true;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_active_subgroup_invocation_agx:
      case nir_intrinsic_load_active_subgroup_count_agx:
      case nir_intrinsic_quad_ballot_agx:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_eq_mask:
      case nir_intrinsic_load_subgroup_ge_mask:
      case nir_intrinsic_load_subgroup_gt_mask:
      case nir_intrinsic_load_subgroup_le_mask:
      case nir_intrinsic_load_subgroup_lt_mask:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
      case nir_intrinsic_sample_mask_agx:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_is_helper_invocation:
      case nir_intrinsic_load_helper_invocation:
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_intersect_ray_agx:
      case nir_intrinsic_continue_ray_agx:
      case nir_intrinsic_intersect_ray_gen1_agx:
      case nir_intrinsic_continue_ray_gen1_agx:
      case nir_intrinsic_enter_query_agx:
      case nir_intrinsic_load_scs_agx:
      case nir_intrinsic_store_scs_agx:
      case nir_intrinsic_load_scs_indexed_agx:
      case nir_intrinsic_store_scs_indexed_agx:
      case nir_intrinsic_load_scs_uniform_agx:
      case nir_intrinsic_store_scs_uniform_agx:
      case nir_intrinsic_load_scs_base_agx:
      case nir_intrinsic_store_scs_base_agx:
      case nir_intrinsic_load_scs_register_agx:
      case nir_intrinsic_shader_clock:
      case nir_intrinsic_as_uniform:
      case nir_intrinsic_terminate_ray:
      case nir_intrinsic_ignore_ray_intersection:
      case nir_intrinsic_accept_ray_intersection:
      case nir_intrinsic_report_ray_intersection:
      case nir_intrinsic_trace_ray:
      case nir_intrinsic_rt_trace_ray:
      case nir_intrinsic_execute_callable:
      case nir_intrinsic_rt_execute_callable:
      case nir_intrinsic_rt_resume:
      case nir_intrinsic_hit_object_trace_ray:
      case nir_intrinsic_hit_object_record_miss:
      case nir_intrinsic_hit_object_record_empty:
      case nir_intrinsic_hit_object_record_from_query:
      case nir_intrinsic_hit_object_execute_shader:
      case nir_intrinsic_hit_object_load:
      case nir_intrinsic_hit_object_load_attributes:
      case nir_intrinsic_hit_object_set_sbt_record_index:
      case nir_intrinsic_select_vertex_poly:
      case nir_intrinsic_debug_break:
      case nir_intrinsic_cmat_construct:
      case nir_intrinsic_cmat_load:
      case nir_intrinsic_cmat_store:
      case nir_intrinsic_cmat_length:
      case nir_intrinsic_cmat_muladd:
      case nir_intrinsic_cmat_convert:
      case nir_intrinsic_cmat_unary_op:
      case nir_intrinsic_cmat_binary_op:
      case nir_intrinsic_cmat_scalar_op:
      case nir_intrinsic_cmat_bitcast:
      case nir_intrinsic_cmat_extract:
      case nir_intrinsic_cmat_insert:
      case nir_intrinsic_cmat_copy:
      case nir_intrinsic_cmat_transpose:
      case nir_intrinsic_cmat_get_coordinate:
      case nir_intrinsic_cmat_muladd_agx:
         return true;
      default:
         break;
      }
   }

   return false;
}

static bool
instrs_structurally_equal(const nir_instr *a, const nir_instr *b,
                          bool allow_phi, unsigned nested_loop_depth,
                          bool if_is_divergent)
{
   if (a->type != b->type)
      return false;

   switch (a->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *aa = nir_instr_as_alu(a);
      const nir_alu_instr *ab = nir_instr_as_alu(b);

      if (aa->op != ab->op ||
          aa->fp_math_ctrl != ab->fp_math_ctrl ||
          aa->no_signed_wrap != ab->no_signed_wrap ||
          aa->no_unsigned_wrap != ab->no_unsigned_wrap ||
          aa->def.num_components != ab->def.num_components ||
          aa->def.bit_size != ab->def.bit_size)
         return false;

      const unsigned num_inputs = nir_op_infos[aa->op].num_inputs;
      for (unsigned i = 0; i < num_inputs; i++) {
         const unsigned ncomp = nir_ssa_alu_instr_src_components(aa, i);
         if (nir_ssa_alu_instr_src_components(ab, i) != ncomp)
            return false;
         if (aa->src[i].src.ssa->bit_size != ab->src[i].src.ssa->bit_size ||
             aa->src[i].src.ssa->num_components !=
                ab->src[i].src.ssa->num_components)
            return false;
         if (memcmp(aa->src[i].swizzle, ab->src[i].swizzle, ncomp) != 0)
            return false;
      }
      return true;
   }

   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *ia = nir_instr_as_intrinsic(a);
      const nir_intrinsic_instr *ib = nir_instr_as_intrinsic(b);

      if (ia->intrinsic != ib->intrinsic ||
          ia->num_components != ib->num_components)
         return false;

      if (intrinsic_disallowed(ia, if_is_divergent))
         return false;

      const nir_intrinsic_info *info = &nir_intrinsic_infos[ia->intrinsic];
      if (info->has_dest &&
          (ia->def.num_components != ib->def.num_components ||
           ia->def.bit_size != ib->def.bit_size))
         return false;

      if (memcmp(ia->const_index, ib->const_index,
                 info->num_index_slots * sizeof(ia->const_index[0])) != 0)
         return false;

      for (unsigned i = 0; i < info->num_srcs; i++) {
         if (ia->src[i].ssa->bit_size != ib->src[i].ssa->bit_size ||
             ia->src[i].ssa->num_components != ib->src[i].ssa->num_components)
            return false;
      }
      return true;
   }

   case nir_instr_type_tex: {
      const nir_tex_instr *ta = nir_instr_as_tex(a);
      const nir_tex_instr *tb = nir_instr_as_tex(b);

      if (if_is_divergent && nir_tex_instr_has_implicit_derivative(ta))
         return false;

      if (ta->op != tb->op ||
          ta->sampler_dim != tb->sampler_dim ||
          ta->dest_type != tb->dest_type ||
          ta->num_srcs != tb->num_srcs ||
          ta->coord_components != tb->coord_components ||
          ta->is_array != tb->is_array ||
          ta->is_shadow != tb->is_shadow ||
          ta->is_new_style_shadow != tb->is_new_style_shadow ||
          ta->is_sparse != tb->is_sparse ||
          ta->component != tb->component ||
          ta->array_is_lowered_cube != tb->array_is_lowered_cube ||
          ta->is_gather_implicit_lod != tb->is_gather_implicit_lod ||
          ta->skip_helpers != tb->skip_helpers ||
          ta->texture_non_uniform != tb->texture_non_uniform ||
          ta->sampler_non_uniform != tb->sampler_non_uniform ||
          ta->texture_2_non_uniform != tb->texture_2_non_uniform ||
          ta->sampler_2_non_uniform != tb->sampler_2_non_uniform ||
          ta->embedded_sampler != tb->embedded_sampler ||
          ta->embedded_sampler_2 != tb->embedded_sampler_2 ||
          ta->can_speculate != tb->can_speculate ||
          ta->input_attachment_index != tb->input_attachment_index ||
          ta->input_attachment_depth != tb->input_attachment_depth ||
          ta->input_attachment_stencil != tb->input_attachment_stencil ||
          ta->texture_index != tb->texture_index ||
          ta->texture_array_size != tb->texture_array_size ||
          ta->sampler_index != tb->sampler_index ||
          ta->backend_flags != tb->backend_flags ||
          ta->def.num_components != tb->def.num_components ||
          ta->def.bit_size != tb->def.bit_size)
         return false;

      if (memcmp(ta->tg4_offsets, tb->tg4_offsets, sizeof(ta->tg4_offsets)) !=
          0)
         return false;

      for (unsigned i = 0; i < ta->num_srcs; i++) {
         if (ta->src[i].src_type != tb->src[i].src_type ||
             ta->src[i].src.ssa->bit_size != tb->src[i].src.ssa->bit_size ||
             ta->src[i].src.ssa->num_components !=
                tb->src[i].src.ssa->num_components)
            return false;
      }
      return true;
   }

   case nir_instr_type_deref: {
      const nir_deref_instr *da = nir_instr_as_deref(a);
      const nir_deref_instr *db = nir_instr_as_deref(b);

      if (da->deref_type != db->deref_type ||
          da->modes != db->modes ||
          da->type != db->type ||
          da->def.num_components != db->def.num_components ||
          da->def.bit_size != db->def.bit_size)
         return false;

      if (da->deref_type == nir_deref_type_var)
         return da->var == db->var;

      if (da->parent.ssa->bit_size != db->parent.ssa->bit_size ||
          da->parent.ssa->num_components != db->parent.ssa->num_components)
         return false;

      switch (da->deref_type) {
      case nir_deref_type_struct:
         return da->strct.index == db->strct.index;
      case nir_deref_type_array:
      case nir_deref_type_ptr_as_array:
         return da->arr.in_bounds == db->arr.in_bounds &&
                da->arr.index.ssa->bit_size == db->arr.index.ssa->bit_size &&
                da->arr.index.ssa->num_components ==
                   db->arr.index.ssa->num_components;
      case nir_deref_type_cast:
         return da->cast.ptr_stride == db->cast.ptr_stride &&
                da->cast.align_mul == db->cast.align_mul &&
                da->cast.align_offset == db->cast.align_offset;
      case nir_deref_type_array_wildcard:
         return true;
      default:
         return false;
      }
   }

   case nir_instr_type_undef: {
      const nir_undef_instr *ua = nir_instr_as_undef(a);
      const nir_undef_instr *ub = nir_instr_as_undef(b);
      return ua->def.num_components == ub->def.num_components &&
             ua->def.bit_size == ub->def.bit_size;
   }

   case nir_instr_type_phi: {
      if (!allow_phi)
         return false;
      const nir_phi_instr *pa = nir_instr_as_phi(a);
      const nir_phi_instr *pb = nir_instr_as_phi(b);
      return pa->def.num_components == pb->def.num_components &&
             pa->def.bit_size == pb->def.bit_size &&
             exec_list_length(&pa->srcs) == exec_list_length(&pb->srcs);
   }

   case nir_instr_type_jump: {
      const nir_jump_instr *ja = nir_instr_as_jump(a);
      const nir_jump_instr *jb = nir_instr_as_jump(b);
      if (ja->type != jb->type)
         return false;
      if (nested_loop_depth == 0)
         return false;
      return ja->type == nir_jump_break || ja->type == nir_jump_continue;
   }

   default:
      return false;
   }
}

struct match_options {
   bool divergent;
   bool loop_pair;
};

static bool block_phis_structurally_equal(nir_block *ba, nir_block *bb);
static bool cf_lists_structurally_equal(struct exec_list *la,
                                        struct exec_list *lb,
                                        unsigned nested_loop_depth,
                                        struct match_options opts);

static bool
instr_is_hoistable_speculatable(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_deref:
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic((nir_instr *)instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble)
         return true;
      if (intrinsic_disallowed(intr, true))
         return false;
      if (!nir_intrinsic_can_reorder(intr))
         return false;
      return nir_intrinsic_has_access(intr) &&
             (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE);
   }
   default:
      return false;
   }
}

static bool
block_match_with_hoist_prefix(nir_block *ba, nir_block *bb, bool allow_phi,
                              unsigned nested_loop_depth,
                              struct match_options opts,
                              nir_instr **start_a_out, nir_instr **start_b_out)
{
   if (allow_phi && !block_phis_structurally_equal(ba, bb))
      return false;

   nir_instr *ia = first_non_const_instr(ba);
   nir_instr *ib = first_non_const_instr(bb);

   if (allow_phi) {
      while (ia && ia->type == nir_instr_type_phi)
         ia = next_non_const_instr(ia);
      while (ib && ib->type == nir_instr_type_phi)
         ib = next_non_const_instr(ib);
   }

   unsigned na = 0, nb = 0;
   for (nir_instr *i = ia; i; i = next_non_const_instr(i))
      na++;
   for (nir_instr *i = ib; i; i = next_non_const_instr(i))
      nb++;

   if (na != nb) {
      nir_instr **prefix = na > nb ? &ia : &ib;
      unsigned diff = na > nb ? na - nb : nb - na;

      /* Preamble loads read existing uniforms. Charge the usual budget for
       * real work and allow up to four extra uniform references.
       */
      unsigned slack = opts.loop_pair ? TAIL_MERGE_PREAMBLE_SLACK : 0;
      if (diff > TAIL_MERGE_MAX_HOIST_PREFIX + slack)
         return false;
      unsigned work = 0;
      for (unsigned k = 0; k < diff; k++) {
         nir_instr *i = *prefix;
         if (!instr_is_hoistable_speculatable(i))
            return false;
         if (i->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(i)->intrinsic != nir_intrinsic_load_preamble)
            work++;
         *prefix = next_non_const_instr(i);
      }
      if (work > TAIL_MERGE_MAX_HOIST_PREFIX)
         return false;
   }

   if (start_a_out)
      *start_a_out = ia;
   if (start_b_out)
      *start_b_out = ib;

   while (ia && ib) {
      if (!instrs_structurally_equal(ia, ib, false, nested_loop_depth,
                                     opts.divergent))
         return false;
      ia = next_non_const_instr(ia);
      ib = next_non_const_instr(ib);
   }

   return ia == NULL && ib == NULL;
}

static bool
blocks_structurally_equal(nir_block *ba, nir_block *bb, bool allow_phi,
                          unsigned nested_loop_depth, struct match_options opts)
{
   return block_match_with_hoist_prefix(ba, bb, allow_phi, nested_loop_depth,
                                        opts, NULL, NULL);
}

static bool
cf_nodes_structurally_equal(nir_cf_node *na, nir_cf_node *nb,
                            unsigned nested_loop_depth, struct match_options opts)
{
   if (na->type != nb->type)
      return false;

   switch (na->type) {
   case nir_cf_node_block:
      return blocks_structurally_equal(nir_cf_node_as_block(na),
                                       nir_cf_node_as_block(nb), true,
                                       nested_loop_depth, opts);

   case nir_cf_node_if: {
      nir_if *ifa = nir_cf_node_as_if(na);
      nir_if *ifb = nir_cf_node_as_if(nb);
      if (ifa->condition.ssa->bit_size != ifb->condition.ssa->bit_size ||
          ifa->condition.ssa->num_components !=
             ifb->condition.ssa->num_components)
         return false;
      return cf_lists_structurally_equal(&ifa->then_list, &ifb->then_list,
                                         nested_loop_depth, opts) &&
             cf_lists_structurally_equal(&ifa->else_list, &ifb->else_list,
                                         nested_loop_depth, opts);
   }

   case nir_cf_node_loop: {
      nir_loop *la = nir_cf_node_as_loop(na);
      nir_loop *lb = nir_cf_node_as_loop(nb);
      if (la->control != lb->control ||
          nir_loop_has_continue_construct(la) !=
             nir_loop_has_continue_construct(lb))
         return false;
      if (!cf_lists_structurally_equal(&la->body, &lb->body,
                                       nested_loop_depth + 1, opts))
         return false;
      if (nir_loop_has_continue_construct(la) &&
          !cf_lists_structurally_equal(&la->continue_list, &lb->continue_list,
                                       nested_loop_depth + 1, opts))
         return false;
      return true;
   }

   default:
      return false;
   }
}

static bool
cf_lists_structurally_equal(struct exec_list *la, struct exec_list *lb,
                            unsigned nested_loop_depth, struct match_options opts)
{
   nir_cf_node *na = cf_list_first(la);
   nir_cf_node *nb = cf_list_first(lb);

   while (na && nb) {
      if (!cf_nodes_structurally_equal(na, nb, nested_loop_depth,
                                       opts))
         return false;
      na = nir_cf_node_next(na);
      nb = nir_cf_node_next(nb);
   }

   return na == NULL && nb == NULL;
}

static bool
block_phis_structurally_equal(nir_block *ba, nir_block *bb)
{
   unsigned na = 0, nb = 0;
   nir_foreach_phi(p, ba)
      na++;
   nir_foreach_phi(p, bb)
      nb++;
   return na == nb;
}

enum boundary_kind {
   BOUNDARY_EQUAL_CONST,
   BOUNDARY_PHI,
   BOUNDARY_BINDLESS_IMAGE,
   BOUNDARY_BINDLESS_SAMPLER,
};

struct boundary_pair {
   enum boundary_kind kind;
   nir_def *t_def;
   nir_def *e_def;
   bool t_clone_const;
   bool e_clone_const;
   unsigned desc_set;
   int payload_boundary[2];
   nir_def *direct_payload[2];
   nir_def *replacement;
};

struct src_rewrite {
   nir_src *src;
   unsigned boundary_idx;
};

struct after_phi_action {
   nir_phi_instr *phi;
   enum {
      AFTER_PHI_KEEP,
      AFTER_PHI_REPLACE_WITH_THEN,
      AFTER_PHI_REPLACE_WITH_CONST,
      AFTER_PHI_KEEP_CLONE_THEN_CONST,
      AFTER_PHI_KEEP_CLONE_ELSE_CONST,
      AFTER_PHI_KEEP_CLONE_BOTH_CONST,
   } kind;
   nir_def *t_def;
   nir_def *e_def;
   bool old_divergent;
   bool had_uses;
};

struct tail_match_ctx {
   nir_shader *shader;
   nir_if *nif;
   nir_block *before_if;
   nir_block *split_t_block;
   nir_block *split_e_block;
   struct match_options opts;

   struct hash_table *t_to_e;
   struct hash_table *e_to_t;
   struct hash_table *block_t_to_e;
   struct set *const_in_t;
   struct set *const_in_e;

   struct util_dynarray boundaries;     /* struct boundary_pair */
   struct util_dynarray src_rewrites;   /* struct src_rewrite */
   struct util_dynarray after_actions;  /* struct after_phi_action */
   struct util_dynarray phi_blocks;     /* nir_block * (then blocks with phis) */
   struct util_dynarray hoist_t;        /* nir_instr * hoisted to then_prefix */
   struct util_dynarray hoist_e;        /* nir_instr * hoisted to else_prefix */
   struct hash_table *block_start_t;    /* nir_block * -> first matched nir_instr * */
   struct hash_table *block_start_e;    /* nir_block * -> first matched nir_instr * */

   unsigned matched_instrs;
   unsigned num_boundary_phis;
   bool has_tex;
   bool has_loop;

   /* If verification fails at an instruction in the split block, remember it
    * so the caller can advance the split point past it and retry. */
   nir_instr *fail_split_t;
   nir_instr *fail_split_e;
};

static bool
instr_counts_for_threshold(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return false;
   case nir_instr_type_alu:
      return nir_instr_as_alu(instr)->op != nir_op_mov;
   default:
      return true;
   }
}

static void
register_instr_pair(struct tail_match_ctx *ctx, nir_instr *it, nir_instr *ie)
{
   nir_def *dt = nir_instr_def(it);
   nir_def *de = nir_instr_def(ie);
   if (dt && de) {
      _mesa_hash_table_insert(ctx->t_to_e, dt, de);
      _mesa_hash_table_insert(ctx->e_to_t, de, dt);
   }
   if (instr_counts_for_threshold(it))
      ctx->matched_instrs++;
   if (it->type == nir_instr_type_tex)
      ctx->has_tex = true;
}

static void
register_block_consts(struct set *const_set, nir_block *block,
                      nir_instr *start_instr)
{
   for (nir_instr *i = start_instr ? start_instr : nir_block_first_instr(block);
        i; i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_load_const)
         _mesa_set_add(const_set, &nir_instr_as_load_const(i)->def);
   }
}

static void
collect_hoist_prefix(struct util_dynarray *hoist_arr, nir_block *block,
                     nir_instr *start_instr)
{
   nir_instr *i = nir_block_first_instr(block);
   while (i && i->type == nir_instr_type_phi)
      i = nir_instr_next(i);
   while (i && i != start_instr) {
      util_dynarray_append(hoist_arr, i);
      i = nir_instr_next(i);
   }
}

static void
register_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                 struct exec_list *le, unsigned nested_loop_depth);

static void
register_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt, nir_cf_node *ne,
                 unsigned nested_loop_depth)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      _mesa_hash_table_insert(ctx->block_t_to_e, bt, be);

      nir_instr *start_t = NULL, *start_e = NULL;
      bool ok = block_match_with_hoist_prefix(
         bt, be, true, nested_loop_depth, ctx->opts, &start_t, &start_e);
      assert(ok);
      (void)ok;

      _mesa_hash_table_insert(ctx->block_start_t, bt, start_t);
      _mesa_hash_table_insert(ctx->block_start_e, be, start_e);

      nir_instr *first_t = nir_block_first_instr(bt);
      nir_instr *first_e = nir_block_first_instr(be);
      if ((first_t && first_t->type == nir_instr_type_phi) ||
          (first_e && first_e->type == nir_instr_type_phi))
         util_dynarray_append(&ctx->phi_blocks, bt);

      if (start_t) {
         collect_hoist_prefix(&ctx->hoist_t, bt, start_t);
         register_block_consts(ctx->const_in_t, bt, start_t);
      } else {
         collect_hoist_prefix(&ctx->hoist_t, bt, NULL);
      }
      if (start_e) {
         collect_hoist_prefix(&ctx->hoist_e, be, start_e);
         register_block_consts(ctx->const_in_e, be, start_e);
      } else {
         collect_hoist_prefix(&ctx->hoist_e, be, NULL);
      }

      nir_instr *it = start_t;
      nir_instr *ie = start_e;
      while (it && ie) {
         register_instr_pair(ctx, it, ie);
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      register_cf_list(ctx, &ift->then_list, &ife->then_list, nested_loop_depth);
      register_cf_list(ctx, &ift->else_list, &ife->else_list, nested_loop_depth);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      ctx->has_loop = true;
      register_cf_list(ctx, &lt->body, &le->body, nested_loop_depth + 1);
      if (nir_loop_has_continue_construct(lt))
         register_cf_list(ctx, &lt->continue_list, &le->continue_list,
                          nested_loop_depth + 1);
      break;
   }
   default:
      UNREACHABLE("invalid cf node");
   }
}

static void
register_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                 struct exec_list *le, unsigned nested_loop_depth)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      register_cf_node(ctx, nt, ne, nested_loop_depth);
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
}

static bool
def_is_opaque_token(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_deref)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;
   default:
      return false;
   }
}

static bool
tex_src_requires_opaque_token(nir_tex_src_type st)
{
   switch (st) {
   case nir_tex_src_texture_handle:
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
      return true;
   default:
      return false;
   }
}

static bool
intrinsic_src_requires_opaque_token(const nir_intrinsic_instr *intr,
                                    unsigned src_idx)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_copy_deref:
      return src_idx == 0 || src_idx == 1;
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_format:
   case nir_intrinsic_bindless_image_order:
   case nir_intrinsic_bindless_image_texel_address:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_bindless_image_fragment_mask_load_amd:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_format:
   case nir_intrinsic_image_deref_order:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_deref_fragment_mask_load_amd:
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_generate_intersection:
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_load:
      return src_idx == 0;
   default:
      return false;
   }
}

static unsigned
find_or_add_boundary(struct tail_match_ctx *ctx, enum boundary_kind kind,
                     nir_def *ut, nir_def *ue, bool t_clone_const,
                     bool e_clone_const)
{
   unsigned n = util_dynarray_num_elements(&ctx->boundaries,
                                           struct boundary_pair);
   struct boundary_pair *arr = ctx->boundaries.data;
   for (unsigned i = 0; i < n; i++) {
      if (arr[i].kind == kind && arr[i].t_def == ut && arr[i].e_def == ue)
         return i;
   }

   struct boundary_pair bp = {
      .kind = kind,
      .t_def = ut,
      .e_def = ue,
      .t_clone_const = t_clone_const,
      .e_clone_const = e_clone_const,
      .payload_boundary = { -1, -1 },
      .direct_payload = { NULL, NULL },
      .replacement = NULL,
   };
   util_dynarray_append(&ctx->boundaries, bp);
   if (kind == BOUNDARY_PHI)
      ctx->num_boundary_phis++;
   return n;
}

static bool
block_inside_cf_node(const nir_block *b, const nir_cf_node *target)
{
   for (const nir_cf_node *p = b->cf_node.parent; p; p = p->parent) {
      if (p == target)
         return true;
   }
   return false;
}

/* Given a block `b` that already dominates some instruction inside one of
 * `nif`'s arms after `split_block` (a direct block child of `nif`), check
 * whether `b` dominates `split_block` without requiring shader-wide
 * dominance metadata. Conservatively returns false for blocks nested inside
 * inner CF nodes of `nif` (such as an inner loop header). */
static bool
block_dominates_arm_block(const nir_block *b, const nir_block *split_block,
                          const nir_if *nif)
{
   if (b == split_block)
      return true;
   if (!block_inside_cf_node(b, &nif->cf_node))
      return true;
   if (b->cf_node.parent != &nif->cf_node)
      return false;
   for (nir_cf_node *n = nir_cf_node_prev((nir_cf_node *)&split_block->cf_node);
        n; n = nir_cf_node_prev(n)) {
      if (n == &b->cf_node)
         return true;
   }
   return false;
}

static bool
resolve_payload_boundary(struct tail_match_ctx *ctx, nir_def *ut, nir_def *ue,
                         int *boundary_idx_out, nir_def **direct_def_out)
{
   if (ut->num_components != ue->num_components || ut->bit_size != ue->bit_size)
      return false;

   if (def_is_opaque_token(ut) || def_is_opaque_token(ue))
      return false;

   if (_mesa_hash_table_search(ctx->t_to_e, ut) ||
       _mesa_hash_table_search(ctx->e_to_t, ue) ||
       _mesa_set_search(ctx->const_in_t, ut) ||
       _mesa_set_search(ctx->const_in_e, ue))
      return false;

   if (ut == ue) {
      *boundary_idx_out = -1;
      *direct_def_out = ut;
      return true;
   }

   if (const_values_equal(ut, ue)) {
      if (!block_inside_cf_node(nir_def_instr(ut)->block, &ctx->nif->cf_node)) {
         *boundary_idx_out = -1;
         *direct_def_out = ut;
         return true;
      }
      *boundary_idx_out = (int)find_or_add_boundary(
         ctx, BOUNDARY_EQUAL_CONST, ut, ue, true, false);
      *direct_def_out = NULL;
      return true;
   }

   *boundary_idx_out =
      (int)find_or_add_boundary(ctx, BOUNDARY_PHI, ut, ue, false, false);
   *direct_def_out = NULL;
   return ctx->num_boundary_phis <= TAIL_MERGE_MAX_BOUNDARY_PHIS;
}

static bool
try_add_bindless_boundary(struct tail_match_ctx *ctx, nir_src *src_t,
                          nir_def *ut, nir_def *ue)
{
   nir_intrinsic_instr *it = nir_def_as_intrinsic_or_null(ut);
   nir_intrinsic_instr *ie = nir_def_as_intrinsic_or_null(ue);
   if (!it || !ie || it->intrinsic != ie->intrinsic)
      return false;

   enum boundary_kind kind;
   unsigned num_payloads;
   if (it->intrinsic == nir_intrinsic_bindless_image_agx) {
      kind = BOUNDARY_BINDLESS_IMAGE;
      num_payloads = 1;
   } else if (it->intrinsic == nir_intrinsic_bindless_sampler_agx) {
      kind = BOUNDARY_BINDLESS_SAMPLER;
      num_payloads = 2;
   } else {
      return false;
   }

   const unsigned desc_set = nir_intrinsic_desc_set(it);
   if (desc_set != nir_intrinsic_desc_set(ie))
      return false;

   /* Reuse an existing reconstructed bindless token for the same pair. */
   unsigned n = util_dynarray_num_elements(&ctx->boundaries,
                                           struct boundary_pair);
   struct boundary_pair *arr = ctx->boundaries.data;
   for (unsigned i = 0; i < n; i++) {
      if (arr[i].kind == kind && arr[i].t_def == ut && arr[i].e_def == ue) {
         struct src_rewrite rw = { .src = src_t, .boundary_idx = i };
         util_dynarray_append(&ctx->src_rewrites, rw);
         return true;
      }
   }

   int payload_idx[2] = { -1, -1 };
   nir_def *direct_payload[2] = { NULL, NULL };
   for (unsigned p = 0; p < num_payloads; p++) {
      if (!resolve_payload_boundary(ctx, it->src[p].ssa, ie->src[p].ssa,
                                    &payload_idx[p], &direct_payload[p]))
         return false;
   }

   unsigned idx = util_dynarray_num_elements(&ctx->boundaries,
                                             struct boundary_pair);
   struct boundary_pair bp = {
      .kind = kind,
      .t_def = ut,
      .e_def = ue,
      .desc_set = desc_set,
      .payload_boundary = { payload_idx[0], payload_idx[1] },
      .direct_payload = { direct_payload[0], direct_payload[1] },
      .replacement = NULL,
   };
   util_dynarray_append(&ctx->boundaries, bp);

   struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
   util_dynarray_append(&ctx->src_rewrites, rw);
   return true;
}

static bool
check_src_pair(struct tail_match_ctx *ctx, nir_src *src_t, nir_src *src_e,
               bool require_opaque)
{
   nir_def *ut = src_t->ssa;
   nir_def *ue = src_e->ssa;

   if (ut->num_components != ue->num_components || ut->bit_size != ue->bit_size)
      return false;

   /* Equal compile-time constants need no boundary phi. */
   if (const_values_equal(ut, ue)) {
      if (_mesa_set_search(ctx->const_in_t, ut) ||
          !block_inside_cf_node(nir_def_instr(ut)->block, &ctx->nif->cf_node))
         return true;

      unsigned idx = find_or_add_boundary(ctx, BOUNDARY_EQUAL_CONST, ut, ue,
                                          true, false);
      struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
      util_dynarray_append(&ctx->src_rewrites, rw);
      return true;
   }

   struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, ut);
   struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ue);
   if (et || ee) {
      if (!et || !ee)
         return false;
      return et->data == ue && ee->data == ut;
   }

   if (ut == ue)
      return true;

   /* Opaque tokens (derefs, bindless_image_agx, bindless_sampler_agx,
    * barycentrics, Vulkan resource descriptors) are never legal phi inputs.
    * For matching same-heap bindless_image_agx / bindless_sampler_agx pairs,
    * phi their integer payloads and recreate the opaque token in after_if;
    * otherwise reject this boundary pair. */
   if (def_is_opaque_token(ut) || def_is_opaque_token(ue) || require_opaque)
      return try_add_bindless_boundary(ctx, src_t, ut, ue);

   bool t_in_const = _mesa_set_search(ctx->const_in_t, ut) != NULL;
   bool e_in_const = _mesa_set_search(ctx->const_in_e, ue) != NULL;

   unsigned idx = find_or_add_boundary(ctx, BOUNDARY_PHI, ut, ue, t_in_const,
                                       e_in_const);
   if (ctx->num_boundary_phis > TAIL_MERGE_MAX_BOUNDARY_PHIS)
      return false;

   struct src_rewrite rw = { .src = src_t, .boundary_idx = idx };
   util_dynarray_append(&ctx->src_rewrites, rw);
   return true;
}

static bool
verify_instr_pair(struct tail_match_ctx *ctx, nir_instr *it, nir_instr *ie)
{
   switch (it->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *at = nir_instr_as_alu(it);
      nir_alu_instr *ae = nir_instr_as_alu(ie);
      unsigned num_inputs = nir_op_infos[at->op].num_inputs;
      for (unsigned i = 0; i < num_inputs; i++) {
         if (!check_src_pair(ctx, &at->src[i].src, &ae->src[i].src, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intrt = nir_instr_as_intrinsic(it);
      nir_intrinsic_instr *intre = nir_instr_as_intrinsic(ie);
      unsigned num_srcs = nir_intrinsic_infos[intrt->intrinsic].num_srcs;
      for (unsigned i = 0; i < num_srcs; i++) {
         bool req = intrinsic_src_requires_opaque_token(intrt, i);
         if (!check_src_pair(ctx, &intrt->src[i], &intre->src[i], req))
            return false;
      }
      return true;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tt = nir_instr_as_tex(it);
      nir_tex_instr *te = nir_instr_as_tex(ie);
      for (unsigned i = 0; i < tt->num_srcs; i++) {
         bool req = tex_src_requires_opaque_token(tt->src[i].src_type);
         if (!check_src_pair(ctx, &tt->src[i].src, &te->src[i].src, req))
            return false;
      }
      return true;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *dt = nir_instr_as_deref(it);
      nir_deref_instr *de = nir_instr_as_deref(ie);
      if (dt->deref_type == nir_deref_type_var)
         return true;
      if (!check_src_pair(ctx, &dt->parent, &de->parent, true))
         return false;
      if (dt->deref_type == nir_deref_type_array ||
          dt->deref_type == nir_deref_type_ptr_as_array) {
         if (!check_src_pair(ctx, &dt->arr.index, &de->arr.index, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_phi: {
      nir_phi_instr *pt = nir_instr_as_phi(it);
      nir_phi_instr *pe = nir_instr_as_phi(ie);
      nir_foreach_phi_src(st, pt) {
         struct hash_entry *be_ent =
            _mesa_hash_table_search(ctx->block_t_to_e, st->pred);
         if (!be_ent)
            return false;
         nir_block *e_pred = be_ent->data;
         nir_phi_src *se = nir_phi_get_src_from_block(pe, e_pred);
         if (!se)
            return false;
         if (!check_src_pair(ctx, &st->src, &se->src, false))
            return false;
      }
      return true;
   }

   case nir_instr_type_undef:
   case nir_instr_type_jump:
      return true;

   default:
      return false;
   }
}

static bool
verify_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
               struct exec_list *le);

static bool
try_pair_phi_defs(struct tail_match_ctx *ctx, nir_def *ut, nir_def *ue)
{
   nir_instr *it = nir_def_instr(ut);
   nir_instr *ie = nir_def_instr(ue);
   if (it->type != nir_instr_type_phi || ie->type != nir_instr_type_phi)
      return true;
   /* Phis in the split block itself remain in then_prefix / else_prefix and
    * are external boundary inputs, NOT internal suffix phis. */
   if (it->block == ctx->split_t_block || ie->block == ctx->split_e_block)
      return true;
   struct hash_entry *be_ent =
      _mesa_hash_table_search(ctx->block_t_to_e, it->block);
   if (!be_ent || be_ent->data != ie->block)
      return true;

   struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, ut);
   struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ue);
   if (et || ee)
      return et && ee && et->data == ue && ee->data == ut;

   nir_phi_instr *pt = nir_instr_as_phi(it);
   nir_phi_instr *pe = nir_instr_as_phi(ie);
   if (pt->def.num_components != pe->def.num_components ||
       pt->def.bit_size != pe->def.bit_size ||
       exec_list_length(&pt->srcs) != exec_list_length(&pe->srcs))
      return false;

   _mesa_hash_table_insert(ctx->t_to_e, ut, ue);
   _mesa_hash_table_insert(ctx->e_to_t, ue, ut);
   return true;
}

static bool
infer_phi_pairs_from_instr(struct tail_match_ctx *ctx, nir_instr *it,
                           nir_instr *ie)
{
   switch (it->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *at = nir_instr_as_alu(it);
      nir_alu_instr *ae = nir_instr_as_alu(ie);
      unsigned n = nir_op_infos[at->op].num_inputs;
      for (unsigned i = 0; i < n; i++) {
         if (!try_pair_phi_defs(ctx, at->src[i].src.ssa, ae->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intrt = nir_instr_as_intrinsic(it);
      nir_intrinsic_instr *intre = nir_instr_as_intrinsic(ie);
      unsigned n = nir_intrinsic_infos[intrt->intrinsic].num_srcs;
      for (unsigned i = 0; i < n; i++) {
         if (!try_pair_phi_defs(ctx, intrt->src[i].ssa, intre->src[i].ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_tex: {
      nir_tex_instr *tt = nir_instr_as_tex(it);
      nir_tex_instr *te = nir_instr_as_tex(ie);
      for (unsigned i = 0; i < tt->num_srcs; i++) {
         if (!try_pair_phi_defs(ctx, tt->src[i].src.ssa, te->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_deref: {
      nir_deref_instr *dt = nir_instr_as_deref(it);
      nir_deref_instr *de = nir_instr_as_deref(ie);
      if (dt->deref_type == nir_deref_type_var)
         return true;
      if (!try_pair_phi_defs(ctx, dt->parent.ssa, de->parent.ssa))
         return false;
      if (dt->deref_type == nir_deref_type_array ||
          dt->deref_type == nir_deref_type_ptr_as_array) {
         if (!try_pair_phi_defs(ctx, dt->arr.index.ssa, de->arr.index.ssa))
            return false;
      }
      return true;
   }
   default:
      return true;
   }
}

static bool
infer_phi_pairs_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                        struct exec_list *le);

static bool
infer_phi_pairs_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt,
                        nir_cf_node *ne)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      nir_instr *it = _mesa_hash_table_search(ctx->block_start_t, bt)->data;
      nir_instr *ie = _mesa_hash_table_search(ctx->block_start_e, be)->data;
      while (it && ie) {
         if (!infer_phi_pairs_from_instr(ctx, it, ie))
            return false;
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      return true;
   }
   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      if (!try_pair_phi_defs(ctx, ift->condition.ssa, ife->condition.ssa))
         return false;
      return infer_phi_pairs_cf_list(ctx, &ift->then_list, &ife->then_list) &&
             infer_phi_pairs_cf_list(ctx, &ift->else_list, &ife->else_list);
   }
   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      if (!infer_phi_pairs_cf_list(ctx, &lt->body, &le->body))
         return false;
      if (nir_loop_has_continue_construct(lt) &&
          !infer_phi_pairs_cf_list(ctx, &lt->continue_list, &le->continue_list))
         return false;
      return true;
   }
   default:
      return true;
   }
}

static bool
infer_phi_pairs_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
                        struct exec_list *le)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      if (!infer_phi_pairs_cf_node(ctx, nt, ne))
         return false;
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
   return true;
}

static bool
pair_remaining_phis(struct tail_match_ctx *ctx, nir_block *then_last,
                    nir_block *else_last, nir_block *after_if)
{
   /* Also infer phi pairs from after_if phis (e.g. a nested if merge phi used
    * directly by an after_if phi!). */
   nir_foreach_phi(phi, after_if) {
      nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
      nir_phi_src *se = nir_phi_get_src_from_block(phi, else_last);
      if (st && se && !try_pair_phi_defs(ctx, st->src.ssa, se->src.ssa))
         return false;
   }

   /* Propagate through phi->phi uses (fixed point). */
   bool changed;
   do {
      changed = false;
      util_dynarray_foreach(&ctx->phi_blocks, nir_block *, bt_ptr) {
         nir_block *bt = *bt_ptr;
         nir_foreach_phi(pt, bt) {
            struct hash_entry *he = _mesa_hash_table_search(ctx->t_to_e, &pt->def);
            if (!he)
               continue;
            nir_phi_instr *pe = nir_instr_as_phi(nir_def_instr((nir_def *)he->data));
            nir_foreach_phi_src(st, pt) {
               struct hash_entry *be_ent =
                  _mesa_hash_table_search(ctx->block_t_to_e, st->pred);
               if (!be_ent)
                  continue;
               nir_phi_src *se = nir_phi_get_src_from_block(pe, be_ent->data);
               if (!se)
                  continue;
               bool had = _mesa_hash_table_search(ctx->t_to_e, st->src.ssa) != NULL;
               if (!try_pair_phi_defs(ctx, st->src.ssa, se->src.ssa))
                  return false;
               if (!had && _mesa_hash_table_search(ctx->t_to_e, st->src.ssa))
                  changed = true;
            }
         }
      }
   } while (changed);

   /* Any still-unpaired (e.g. dead) phis in matched blocks: pair in order by
    * shape so every phi in bt has a partner in be. */
   util_dynarray_foreach(&ctx->phi_blocks, nir_block *, bt_ptr) {
      nir_block *bt = *bt_ptr;
      nir_block *be = _mesa_hash_table_search(ctx->block_t_to_e, bt)->data;
      nir_foreach_phi(pt, bt) {
         if (_mesa_hash_table_search(ctx->t_to_e, &pt->def))
            continue;
         bool matched = false;
         nir_foreach_phi(pe, be) {
            if (_mesa_hash_table_search(ctx->e_to_t, &pe->def))
               continue;
            if (pt->def.num_components == pe->def.num_components &&
                pt->def.bit_size == pe->def.bit_size &&
                exec_list_length(&pt->srcs) == exec_list_length(&pe->srcs)) {
               _mesa_hash_table_insert(ctx->t_to_e, &pt->def, &pe->def);
               _mesa_hash_table_insert(ctx->e_to_t, &pe->def, &pt->def);
               matched = true;
               break;
            }
         }
         if (!matched)
            return false;
      }
   }
   return true;
}

static bool
verify_cf_node(struct tail_match_ctx *ctx, nir_cf_node *nt, nir_cf_node *ne)
{
   switch (nt->type) {
   case nir_cf_node_block: {
      nir_block *bt = nir_cf_node_as_block(nt);
      nir_block *be = nir_cf_node_as_block(ne);
      nir_foreach_phi(pt, bt) {
         struct hash_entry *he = _mesa_hash_table_search(ctx->t_to_e, &pt->def);
         if (!he)
            return false;
         nir_instr *pe_instr = nir_def_instr((nir_def *)he->data);
         if (pe_instr->type != nir_instr_type_phi || pe_instr->block != be)
            return false;
         if (!verify_instr_pair(ctx, &pt->instr, pe_instr))
            return false;
      }
      nir_instr *it = _mesa_hash_table_search(ctx->block_start_t, bt)->data;
      nir_instr *ie = _mesa_hash_table_search(ctx->block_start_e, be)->data;
      while (it && ie) {
         if (!verify_instr_pair(ctx, it, ie))
            return false;
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      return it == NULL && ie == NULL;
   }

   case nir_cf_node_if: {
      nir_if *ift = nir_cf_node_as_if(nt);
      nir_if *ife = nir_cf_node_as_if(ne);
      if (!check_src_pair(ctx, &ift->condition, &ife->condition, false))
         return false;
      return verify_cf_list(ctx, &ift->then_list, &ife->then_list) &&
             verify_cf_list(ctx, &ift->else_list, &ife->else_list);
   }

   case nir_cf_node_loop: {
      nir_loop *lt = nir_cf_node_as_loop(nt);
      nir_loop *le = nir_cf_node_as_loop(ne);
      if (!verify_cf_list(ctx, &lt->body, &le->body))
         return false;
      if (nir_loop_has_continue_construct(lt) &&
          !verify_cf_list(ctx, &lt->continue_list, &le->continue_list))
         return false;
      return true;
   }

   default:
      return false;
   }
}

static bool
verify_cf_list(struct tail_match_ctx *ctx, struct exec_list *lt,
               struct exec_list *le)
{
   nir_cf_node *nt = cf_list_first(lt);
   nir_cf_node *ne = cf_list_first(le);
   while (nt && ne) {
      if (!verify_cf_node(ctx, nt, ne))
         return false;
      nt = nir_cf_node_next(nt);
      ne = nir_cf_node_next(ne);
   }
   return nt == NULL && ne == NULL;
}

static nir_def *
clone_load_const(nir_shader *shader, nir_cursor cursor, nir_def *const_def)
{
   nir_load_const_instr *orig =
      nir_instr_as_load_const(nir_def_instr(const_def));
   nir_load_const_instr *copy = nir_load_const_instr_create(
      shader, orig->def.num_components, orig->def.bit_size);
   memcpy(copy->value, orig->value,
          orig->def.num_components * sizeof(nir_const_value));
   nir_instr_insert(cursor, &copy->instr);
   return &copy->def;
}

struct hoist_src_check {
   struct set *hoisted_defs;
   struct hash_table *suffix_defs;
   struct set *suffix_consts;
   nir_block *split_block;
   nir_if *nif;
   bool ok;
};

static bool
check_hoist_src_cb(nir_src *src, void *state)
{
   struct hoist_src_check *c = state;
   nir_def *d = src->ssa;
   if (_mesa_set_search(c->hoisted_defs, d))
      return true;
   if (_mesa_hash_table_search(c->suffix_defs, d) ||
       _mesa_set_search(c->suffix_consts, d)) {
      c->ok = false;
      return false;
   }
   if (!block_dominates_arm_block(nir_def_instr(d)->block, c->split_block,
                                  c->nif)) {
      c->ok = false;
      return false;
   }
   return true;
}

static bool
verify_hoist_list(struct util_dynarray *hoist_arr,
                  struct hash_table *suffix_defs, struct set *suffix_consts,
                  nir_block *split_block, nir_if *nif)
{
   if (util_dynarray_num_elements(hoist_arr, nir_instr *) == 0)
      return true;
   struct set *hoisted_defs = _mesa_pointer_set_create(NULL);
   struct hoist_src_check chk = {
      .hoisted_defs = hoisted_defs,
      .suffix_defs = suffix_defs,
      .suffix_consts = suffix_consts,
      .split_block = split_block,
      .nif = nif,
      .ok = true,
   };
   util_dynarray_foreach(hoist_arr, nir_instr *, ip) {
      nir_instr *instr = *ip;
      nir_foreach_src(instr, check_hoist_src_cb, &chk);
      if (!chk.ok)
         break;
      nir_def *def = nir_instr_def(instr);
      if (def)
         _mesa_set_add(hoisted_defs, def);
   }
   _mesa_set_destroy(hoisted_defs, NULL);
   return chk.ok;
}

static bool
verify_suffix_and_after_phis(struct tail_match_ctx *ctx,
                             nir_block *split_t_block,
                             nir_instr *split_t_instr,
                             nir_block *split_e_block,
                             nir_instr *split_e_instr,
                             nir_block *then_last, nir_block *else_last,
                             nir_block *after_if)
{
   _mesa_hash_table_clear(ctx->t_to_e, NULL);
   _mesa_hash_table_clear(ctx->e_to_t, NULL);
   _mesa_hash_table_clear(ctx->block_t_to_e, NULL);
   _mesa_hash_table_clear(ctx->block_start_t, NULL);
   _mesa_hash_table_clear(ctx->block_start_e, NULL);
   _mesa_set_clear(ctx->const_in_t, NULL);
   _mesa_set_clear(ctx->const_in_e, NULL);
   util_dynarray_clear(&ctx->boundaries);
   util_dynarray_clear(&ctx->src_rewrites);
   util_dynarray_clear(&ctx->after_actions);
   util_dynarray_clear(&ctx->phi_blocks);
   util_dynarray_clear(&ctx->hoist_t);
   util_dynarray_clear(&ctx->hoist_e);
   ctx->matched_instrs = 0;
   ctx->num_boundary_phis = 0;
   ctx->has_tex = false;
   ctx->has_loop = false;
   ctx->fail_split_t = NULL;
   ctx->fail_split_e = NULL;

   ctx->split_t_block = split_t_block;
   ctx->split_e_block = split_e_block;

   /* Entry predecessor mapping for any loop immediately following the split
    * block. */
   _mesa_hash_table_insert(ctx->block_t_to_e, split_t_block, split_e_block);

   /* Pass 2a: register defs and blocks in the matched suffix. */
   if (split_t_instr) {
      assert(split_e_instr != NULL);
      register_block_consts(ctx->const_in_t, split_t_block, split_t_instr);
      register_block_consts(ctx->const_in_e, split_e_block, split_e_instr);
      nir_instr *it = split_t_instr;
      nir_instr *ie = split_e_instr;
      while (it && ie) {
         register_instr_pair(ctx, it, ie);
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
      if (it || ie)
         return false;
   }

   for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                    *ne = nir_cf_node_next(&split_e_block->cf_node);
        nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
      register_cf_node(ctx, nt, ne, 0);
   }

   /* Verify any hoisted speculatable nested-block prefixes only depend on
    * values dominating split_t_block / split_e_block. */
   if (!verify_hoist_list(&ctx->hoist_t, ctx->t_to_e, ctx->const_in_t,
                          split_t_block, ctx->nif) ||
       !verify_hoist_list(&ctx->hoist_e, ctx->e_to_t, ctx->const_in_e,
                          split_e_block, ctx->nif))
      return false;

   /* Quick profitability gate before full operand check. */
   if (ctx->opts.loop_pair && !ctx->has_loop)
      return false;

   if (ctx->matched_instrs < TAIL_MERGE_MIN_INSTRS &&
       !((ctx->has_loop || ctx->has_tex) &&
         ctx->matched_instrs >= TAIL_MERGE_MIN_LOOP_TEX_INSTRS))
      return false;

   /* Pass 2a.5: pair block phis independent of phi-list ordering. */
   if (util_dynarray_num_elements(&ctx->phi_blocks, nir_block *) > 0) {
      for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                       *ne = nir_cf_node_next(&split_e_block->cf_node);
           nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
         if (!infer_phi_pairs_cf_node(ctx, nt, ne))
            return false;
      }
      if (!pair_remaining_phis(ctx, then_last, else_last, after_if))
         return false;
   }

   /* Pass 2b: verify SSA bijection and collect boundary inputs. */
   if (split_t_instr) {
      nir_instr *it = split_t_instr;
      nir_instr *ie = split_e_instr;
      while (it && ie) {
         if (!verify_instr_pair(ctx, it, ie)) {
            ctx->fail_split_t = it;
            ctx->fail_split_e = ie;
            return false;
         }
         it = next_non_const_instr(it);
         ie = next_non_const_instr(ie);
      }
   }

   for (nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node),
                    *ne = nir_cf_node_next(&split_e_block->cf_node);
        nt && ne; nt = nir_cf_node_next(nt), ne = nir_cf_node_next(ne)) {
      if (!verify_cf_node(ctx, nt, ne))
         return false;
   }

   /* Pass 2c: verify after_if phis. */
   nir_foreach_phi(phi, after_if) {
      nir_phi_src *st = nir_phi_get_src_from_block(phi, then_last);
      nir_phi_src *se = nir_phi_get_src_from_block(phi, else_last);
      if (!st || !se)
         return false;

      nir_def *vt = st->src.ssa;
      nir_def *ve = se->src.ssa;

      if (const_values_equal(vt, ve)) {
         struct after_phi_action act = {
            .phi = phi,
            .kind = AFTER_PHI_REPLACE_WITH_CONST,
            .t_def = vt,
            .e_def = ve,
         };
         util_dynarray_append(&ctx->after_actions, act);
         continue;
      }

      struct hash_entry *et = _mesa_hash_table_search(ctx->t_to_e, vt);
      struct hash_entry *ee = _mesa_hash_table_search(ctx->e_to_t, ve);
      if (et && ee && et->data == ve && ee->data == vt) {
         struct after_phi_action act = {
            .phi = phi,
            .kind = AFTER_PHI_REPLACE_WITH_THEN,
            .t_def = vt,
            .e_def = ve,
         };
         util_dynarray_append(&ctx->after_actions, act);
         continue;
      }

      if (et || ee) {
         /* One side is defined in the suffix and the other is not its
          * matched partner: reject this split point. */
         return false;
      }

      bool t_in_c = _mesa_set_search(ctx->const_in_t, vt) != NULL;
      bool e_in_c = _mesa_set_search(ctx->const_in_e, ve) != NULL;
      struct after_phi_action act = {
         .phi = phi,
         .kind = (t_in_c && e_in_c) ? AFTER_PHI_KEEP_CLONE_BOTH_CONST
                 : t_in_c           ? AFTER_PHI_KEEP_CLONE_THEN_CONST
                 : e_in_c           ? AFTER_PHI_KEEP_CLONE_ELSE_CONST
                                    : AFTER_PHI_KEEP,
         .t_def = vt,
         .e_def = ve,
      };
      util_dynarray_append(&ctx->after_actions, act);
   }

   /* Profitability check with boundary phi count. */
   if (ctx->num_boundary_phis > TAIL_MERGE_MAX_BOUNDARY_PHIS)
      return false;
   if (ctx->matched_instrs < ctx->num_boundary_phis * 2u)
      return false;

   return true;
}

static void
ensure_divergence(nir_function_impl *impl, bool *divergence_valid)
{
   if (*divergence_valid)
      return;
   nir_shader *shader = impl->function->shader;
   if (shader->options) {
      nir_metadata_require(impl, nir_metadata_divergence);
   } else {
      nir_divergence_analysis_impl(impl, 0);
   }
   *divergence_valid = true;
}

static int
intrinsic_non_uniform_resource_src(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_ssbo:
      return 1;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_deref_buffer_address:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_load_heap_descriptor_deref:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_texel_address:
   case nir_intrinsic_image_samples_identical:
   case nir_intrinsic_image_format:
   case nir_intrinsic_image_order:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_deref_format:
   case nir_intrinsic_image_deref_order:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_bindless_image_samples:
   case nir_intrinsic_bindless_image_texel_address:
   case nir_intrinsic_bindless_image_samples_identical:
   case nir_intrinsic_bindless_image_format:
   case nir_intrinsic_bindless_image_order:
   case nir_intrinsic_bindless_image_store_block_agx:
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_levels:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_heap_texel_address:
   case nir_intrinsic_image_heap_samples_identical:
   case nir_intrinsic_image_heap_format:
   case nir_intrinsic_image_heap_order:
      return 0;
   default:
      return -1;
   }
}

struct div_src_check {
   struct set *div_defs;
   bool found;
};

static bool
check_src_in_div_set_cb(nir_src *src, void *state)
{
   struct div_src_check *c = state;
   if (_mesa_set_search(c->div_defs, src->ssa)) {
      c->found = true;
      return false;
   }
   return true;
}

static bool
mark_block_phis_div(nir_block *block, struct set *div_defs)
{
   bool changed = false;
   nir_foreach_phi(phi, block) {
      if (!_mesa_set_search(div_defs, &phi->def)) {
         _mesa_set_add(div_defs, &phi->def);
         changed = true;
      }
   }
   return changed;
}

static bool
cf_list_has_jump(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return true;
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_jump(&nif->then_list) ||
             cf_list_has_jump(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop:
         /* Jumps inside an inner loop target that inner loop. */
         break;
      default:
         break;
      }
   }
   return false;
}

static bool
propagate_div_cf_list(struct exec_list *list, struct set *div_defs,
                      bool *loop_div_jump_out)
{
   bool changed = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || _mesa_set_search(div_defs, def))
               continue;
            struct div_src_check chk = { .div_defs = div_defs, .found = false };
            nir_foreach_src(instr, check_src_in_div_set_cb, &chk);
            if (chk.found) {
               _mesa_set_add(div_defs, def);
               changed = true;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool cond_div = _mesa_set_search(div_defs, nif->condition.ssa) != NULL;
         changed |= propagate_div_cf_list(&nif->then_list, div_defs,
                                          loop_div_jump_out);
         changed |= propagate_div_cf_list(&nif->else_list, div_defs,
                                          loop_div_jump_out);
         if (cond_div) {
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block)
               changed |= mark_block_phis_div(nir_cf_node_as_block(next), div_defs);
            if (loop_div_jump_out &&
                (cf_list_has_jump(&nif->then_list) ||
                 cf_list_has_jump(&nif->else_list)))
               *loop_div_jump_out = true;
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool inner_div_jump = false;
         changed |= propagate_div_cf_list(&loop->body, div_defs, &inner_div_jump);
         if (nir_loop_has_continue_construct(loop))
            changed |= propagate_div_cf_list(&loop->continue_list, div_defs,
                                             &inner_div_jump);
         if (inner_div_jump) {
            changed |= mark_block_phis_div(nir_loop_first_block(loop), div_defs);
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block)
               changed |= mark_block_phis_div(nir_cf_node_as_block(next), div_defs);
         }
         break;
      }
      default:
         break;
      }
   }
   return changed;
}

static void
apply_non_uniform_flags_cf_list(struct exec_list *list, struct set *div_defs)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               for (unsigned i = 0; i < tex->num_srcs; i++) {
                  if (!_mesa_set_search(div_defs, tex->src[i].src.ssa))
                     continue;
                  switch (tex->src[i].src_type) {
                  case nir_tex_src_texture_deref:
                  case nir_tex_src_texture_handle:
                  case nir_tex_src_texture_offset:
                  case nir_tex_src_texture_heap_offset:
                  case nir_tex_src_texture_deref_intrinsic:
                     tex->texture_non_uniform = true;
                     break;
                  case nir_tex_src_sampler_deref:
                  case nir_tex_src_sampler_handle:
                  case nir_tex_src_sampler_offset:
                  case nir_tex_src_sampler_heap_offset:
                  case nir_tex_src_sampler_deref_intrinsic:
                     tex->sampler_non_uniform = true;
                     break;
                  case nir_tex_src_texture_2_deref:
                  case nir_tex_src_texture_2_handle:
                  case nir_tex_src_texture_2_heap_offset:
                     tex->texture_2_non_uniform = true;
                     break;
                  case nir_tex_src_sampler_2_deref:
                  case nir_tex_src_sampler_2_handle:
                  case nir_tex_src_sampler_2_heap_offset:
                     tex->sampler_2_non_uniform = true;
                     break;
                  default:
                     break;
                  }
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_copy_deref ||
                   intr->intrinsic == nir_intrinsic_memcpy_deref) {
                  if (_mesa_set_search(div_defs, intr->src[0].ssa)) {
                     nir_intrinsic_set_dst_access(
                        intr, nir_intrinsic_dst_access(intr) |
                                 ACCESS_NON_UNIFORM);
                  }
                  if (_mesa_set_search(div_defs, intr->src[1].ssa)) {
                     nir_intrinsic_set_src_access(
                        intr, nir_intrinsic_src_access(intr) |
                                 ACCESS_NON_UNIFORM);
                  }
               } else if (nir_intrinsic_has_access(intr)) {
                  int res_src =
                     intrinsic_non_uniform_resource_src(intr->intrinsic);
                  if (res_src >= 0 &&
                      _mesa_set_search(div_defs, intr->src[res_src].ssa)) {
                     nir_intrinsic_set_access(
                        intr, nir_intrinsic_access(intr) | ACCESS_NON_UNIFORM);
                  }
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         apply_non_uniform_flags_cf_list(&nif->then_list, div_defs);
         apply_non_uniform_flags_cf_list(&nif->else_list, div_defs);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         apply_non_uniform_flags_cf_list(&loop->body, div_defs);
         if (nir_loop_has_continue_construct(loop))
            apply_non_uniform_flags_cf_list(&loop->continue_list, div_defs);
         break;
      }
      default:
         break;
      }
   }
}

static bool
propagate_suffix_divergence(struct tail_match_ctx *ctx,
                            nir_cf_list *then_suffix, bool if_divergent)
{
   struct set *div_defs = _mesa_pointer_set_create(NULL);
   struct boundary_pair *bp_arr = ctx->boundaries.data;

   /* Seed with every boundary phi that is divergent across a divergent if
    * (needed for non-uniform resource flags) or newly became divergent
    * compared to the original then-arm value (for cached .divergent bits). */
   util_dynarray_foreach(&ctx->boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_PHI && bp->replacement &&
          (if_divergent || (bp->replacement->divergent && !bp->t_def->divergent)))
         _mesa_set_add(div_defs, bp->replacement);
   }

   /* Reconstructed bindless handles consuming a divergent boundary phi are
    * also divergent. */
   util_dynarray_foreach(&ctx->boundaries, struct boundary_pair, bp) {
      if (bp->kind != BOUNDARY_BINDLESS_IMAGE &&
          bp->kind != BOUNDARY_BINDLESS_SAMPLER)
         continue;
      unsigned num_payloads = bp->kind == BOUNDARY_BINDLESS_SAMPLER ? 2 : 1;
      for (unsigned p = 0; p < num_payloads; p++) {
         int pb = bp->payload_boundary[p];
         if (pb >= 0 && bp_arr[pb].replacement &&
             _mesa_set_search(div_defs, bp_arr[pb].replacement)) {
            _mesa_set_add(div_defs, bp->replacement);
            break;
         }
      }
   }

   bool need_recompute = false;
   if (div_defs->entries > 0) {
      while (propagate_div_cf_list(&then_suffix->list, div_defs, NULL))
         ;
      if (if_divergent)
         apply_non_uniform_flags_cf_list(&then_suffix->list, div_defs);
      set_foreach(div_defs, entry) {
         nir_def *d = (nir_def *)entry->key;
         if (!if_divergent) {
            nir_instr *parent = nir_def_instr(d);
            if (parent->type == nir_instr_type_intrinsic &&
                intrinsic_disallowed(nir_instr_as_intrinsic(parent), true)) {
               need_recompute = true;
               continue;
            }
         }
         d->divergent = true;
      }
   }

   _mesa_set_destroy(div_defs, NULL);
   return need_recompute;
}

static bool
try_tail_merge_if(nir_shader *shader, nir_function_impl *impl, nir_if *nif,
                  bool *divergence_valid, bool loop_pair,
                  nir_block **resume_block_out)
{
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   /* Both arms must fall through cleanly into after_if. */
   if (nir_block_ends_in_jump(then_last) || nir_block_ends_in_jump(else_last))
      return false;

   if (!block_has_exact_two_preds(after_if, then_last, else_last))
      return false;

   /* Fast pre-check before computing shader-wide divergence: if the arms
    * cannot even begin a suffix match under the most permissive (uniform)
    * rules, skip without forcing nir_divergence_analysis. */
   nir_instr *ti0 = last_non_const_instr(then_last);
   nir_instr *ei0 = last_non_const_instr(else_last);
   if (ti0 && ei0 && ti0->type != nir_instr_type_phi &&
       ei0->type != nir_instr_type_phi) {
      if (!instrs_structurally_equal(ti0, ei0, false, 0, false))
         return false;
   } else {
      const bool tb_done = !ti0 || ti0->type == nir_instr_type_phi;
      const bool eb_done = !ei0 || ei0->type == nir_instr_type_phi;
      if (!tb_done || !eb_done ||
          !nir_cf_node_prev(&then_last->cf_node) ||
          !nir_cf_node_prev(&else_last->cf_node))
         return false;
   }

   ensure_divergence(impl, divergence_valid);
   const struct match_options opts = {
      .divergent = nif->condition.ssa->divergent,
      .loop_pair = loop_pair,
   };

   /* Phase 1: walk backwards from the ends of then_list and else_list to find
    * the maximal structurally matching suffix. */
   nir_block *split_t_block = then_last;
   nir_instr *split_t_instr = NULL;
   nir_block *split_e_block = else_last;
   nir_instr *split_e_instr = NULL;

   nir_cf_node *tn = &then_last->cf_node;
   nir_cf_node *en = &else_last->cf_node;

   while (tn && en) {
      assert(tn->type == nir_cf_node_block && en->type == nir_cf_node_block);
      nir_block *tb = nir_cf_node_as_block(tn);
      nir_block *eb = nir_cf_node_as_block(en);

      nir_instr *ti = last_non_const_instr(tb);
      nir_instr *ei = last_non_const_instr(eb);

      while (ti && ei &&
             ti->type != nir_instr_type_phi &&
             ei->type != nir_instr_type_phi &&
             instrs_structurally_equal(ti, ei, false, 0, opts.divergent)) {
         split_t_block = tb;
         split_t_instr = ti;
         split_e_block = eb;
         split_e_instr = ei;
         ti = prev_non_const_instr(ti);
         ei = prev_non_const_instr(ei);
      }

      /* If either block still has unmatched non-phi instructions before the
       * split point, we cannot extend backwards across the preceding CF node. */
      const bool tb_done = !ti || ti->type == nir_instr_type_phi;
      const bool eb_done = !ei || ei->type == nir_instr_type_phi;
      if (!tb_done || !eb_done)
         break;

      nir_cf_node *t_prev = nir_cf_node_prev(tn);
      nir_cf_node *e_prev = nir_cf_node_prev(en);
      if (!t_prev || !e_prev)
         break;

      /* To pull t_prev/e_prev into the suffix, any phis at the start of tb/eb
       * (which merge t_prev/e_prev) must also match structurally. */
      if (!block_phis_structurally_equal(tb, eb))
         break;

      if (!cf_nodes_structurally_equal(t_prev, e_prev, 0, opts))
         break;

      /* In NIR, the node preceding an if or loop is always a block. */
      nir_cf_node *t_before = nir_cf_node_prev(t_prev);
      nir_cf_node *e_before = nir_cf_node_prev(e_prev);
      if (!t_before || !e_before ||
          t_before->type != nir_cf_node_block ||
          e_before->type != nir_cf_node_block)
         break;

      if (nir_block_ends_in_jump(nir_cf_node_as_block(t_before)) ||
          nir_block_ends_in_jump(nir_cf_node_as_block(e_before)))
         break;

      split_t_block = nir_cf_node_as_block(t_before);
      split_t_instr = NULL;
      split_e_block = nir_cf_node_as_block(e_before);
      split_e_instr = NULL;

      tn = t_before;
      en = e_before;
   }

   /* Nothing matched at all. */
   if (split_t_block == then_last && split_t_instr == NULL)
      return false;

   struct tail_match_ctx ctx = {
      .shader = shader,
      .nif = nif,
      .before_if = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node)),
      .opts = opts,
      .t_to_e = _mesa_pointer_hash_table_create(NULL),
      .e_to_t = _mesa_pointer_hash_table_create(NULL),
      .block_t_to_e = _mesa_pointer_hash_table_create(NULL),
      .block_start_t = _mesa_pointer_hash_table_create(NULL),
      .block_start_e = _mesa_pointer_hash_table_create(NULL),
      .const_in_t = _mesa_pointer_set_create(NULL),
      .const_in_e = _mesa_pointer_set_create(NULL),
   };
   util_dynarray_init(&ctx.boundaries, NULL);
   util_dynarray_init(&ctx.src_rewrites, NULL);
   util_dynarray_init(&ctx.after_actions, NULL);
   util_dynarray_init(&ctx.phi_blocks, NULL);
   util_dynarray_init(&ctx.hoist_t, NULL);
   util_dynarray_init(&ctx.hoist_e, NULL);

   bool valid = false;
   for (unsigned attempt = 0; attempt < TAIL_MERGE_MAX_RETRIES; attempt++) {
      if (split_t_block == then_last && split_t_instr == NULL)
         break;

      if (verify_suffix_and_after_phis(&ctx, split_t_block, split_t_instr,
                                       split_e_block, split_e_instr,
                                       then_last, else_last, after_if)) {
         valid = true;
         break;
      }

      /* If verification failed on an instruction in the split block, advance
       * the split point past that instruction and retry. */
      if (ctx.fail_split_t && ctx.fail_split_e) {
         split_t_instr = next_non_const_instr(ctx.fail_split_t);
         split_e_instr = next_non_const_instr(ctx.fail_split_e);
         continue;
      }

      /* Otherwise, if there are trailing CF nodes after split_t_block, try
       * dropping the partial split block (or advancing past the next CF node). */
      if (split_t_instr) {
         split_t_instr = NULL;
         split_e_instr = NULL;
         continue;
      }

      nir_cf_node *nt = nir_cf_node_next(&split_t_block->cf_node);
      nir_cf_node *ne = nir_cf_node_next(&split_e_block->cf_node);
      if (!nt || !ne)
         break;
      nir_cf_node *nt_after = nir_cf_node_next(nt);
      nir_cf_node *ne_after = nir_cf_node_next(ne);
      if (!nt_after || !ne_after ||
          nt_after->type != nir_cf_node_block ||
          ne_after->type != nir_cf_node_block)
         break;
      split_t_block = nir_cf_node_as_block(nt_after);
      split_e_block = nir_cf_node_as_block(ne_after);
      /* Start at first non-phi, non-const instruction of the block after the
       * skipped CF node so its phis remain attached to that CF node. */
      nir_instr *ti = first_non_const_instr(split_t_block);
      nir_instr *ei = first_non_const_instr(split_e_block);
      while (ti && ti->type == nir_instr_type_phi)
         ti = next_non_const_instr(ti);
      while (ei && ei->type == nir_instr_type_phi)
         ei = next_non_const_instr(ei);
      split_t_instr = ti;
      split_e_instr = ei;
      if ((split_t_instr == NULL) != (split_e_instr == NULL))
         break;
   }

   if (!valid) {
      _mesa_hash_table_destroy(ctx.t_to_e, NULL);
      _mesa_hash_table_destroy(ctx.e_to_t, NULL);
      _mesa_hash_table_destroy(ctx.block_t_to_e, NULL);
      _mesa_hash_table_destroy(ctx.block_start_t, NULL);
      _mesa_hash_table_destroy(ctx.block_start_e, NULL);
      _mesa_set_destroy(ctx.const_in_t, NULL);
      _mesa_set_destroy(ctx.const_in_e, NULL);
      util_dynarray_fini(&ctx.boundaries);
      util_dynarray_fini(&ctx.src_rewrites);
      util_dynarray_fini(&ctx.after_actions);
      util_dynarray_fini(&ctx.phi_blocks);
      util_dynarray_fini(&ctx.hoist_t);
      util_dynarray_fini(&ctx.hoist_e);
      return false;
   }

   /* Step 1: resolve after_if phis before extracting/deleting CF. */
   nir_cursor before_if_cursor = nir_before_cf_node(&nif->cf_node);
   util_dynarray_foreach(&ctx.after_actions, struct after_phi_action, act) {
      act->old_divergent = act->phi->def.divergent;
      act->had_uses = !nir_def_is_unused(&act->phi->def);
      switch (act->kind) {
      case AFTER_PHI_REPLACE_WITH_THEN:
         nir_def_rewrite_uses(&act->phi->def, act->t_def);
         nir_instr_remove(&act->phi->instr);
         break;
      case AFTER_PHI_REPLACE_WITH_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->t_def);
         c->divergent = false;
         nir_def_rewrite_uses(&act->phi->def, c);
         nir_instr_remove(&act->phi->instr);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_THEN_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->t_def);
         c->divergent = false;
         nir_phi_src *st = nir_phi_get_src_from_block(act->phi, then_last);
         nir_src_rewrite(&st->src, c);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_ELSE_CONST: {
         nir_def *c = clone_load_const(shader, before_if_cursor, act->e_def);
         c->divergent = false;
         nir_phi_src *se = nir_phi_get_src_from_block(act->phi, else_last);
         nir_src_rewrite(&se->src, c);
         break;
      }
      case AFTER_PHI_KEEP_CLONE_BOTH_CONST: {
         nir_def *ct = clone_load_const(shader, before_if_cursor, act->t_def);
         nir_def *ce = clone_load_const(shader, before_if_cursor, act->e_def);
         ct->divergent = false;
         ce->divergent = false;
         nir_phi_src *st = nir_phi_get_src_from_block(act->phi, then_last);
         nir_phi_src *se = nir_phi_get_src_from_block(act->phi, else_last);
         nir_src_rewrite(&st->src, ct);
         nir_src_rewrite(&se->src, ce);
         break;
      }
      case AFTER_PHI_KEEP:
         break;
      }
   }

   /* Step 2: clone any boundary constants that live inside the suffixes before
    * we extract/delete the suffixes. */
   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_EQUAL_CONST) {
         bp->replacement = clone_load_const(shader, before_if_cursor, bp->t_def);
         bp->replacement->divergent = false;
      } else if (bp->kind == BOUNDARY_PHI) {
         if (bp->t_clone_const) {
            bp->t_def = clone_load_const(shader, before_if_cursor, bp->t_def);
            bp->t_def->divergent = false;
         }
         if (bp->e_clone_const) {
            bp->e_def = clone_load_const(shader, before_if_cursor, bp->e_def);
            bp->e_def->divergent = false;
         }
      }
   }

   /* Step 2.5: hoist any matched speculatable nested-block prefixes to the end
    * of then_prefix / else_prefix before extracting/deleting the suffixes. */
   nir_cursor then_begin = split_t_instr ? nir_before_instr(split_t_instr)
                                         : nir_after_block(split_t_block);
   nir_cursor else_begin = split_e_instr ? nir_before_instr(split_e_instr)
                                         : nir_after_block(split_e_block);

   util_dynarray_foreach(&ctx.hoist_t, nir_instr *, ip) {
      nir_instr_move(then_begin, *ip);
   }
   util_dynarray_foreach(&ctx.hoist_e, nir_instr *, ip) {
      nir_instr_move(else_begin, *ip);
   }

   /* Step 3: extract then_suffix and delete else_suffix. */
   nir_cf_list then_suffix;
   nir_cf_extract(&then_suffix, then_begin, nir_after_block(then_last));

   nir_cf_list else_suffix;
   nir_cf_extract(&else_suffix, else_begin, nir_after_block(else_last));
   nir_cf_delete(&else_suffix);

   /* Step 4: insert boundary phis and reconstructed bindless handle tokens at
    * after_if, then rewrite uses in then_suffix. */
   nir_block *new_then_last = nir_if_last_then_block(nif);
   nir_block *new_else_last = nir_if_last_else_block(nif);

   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind != BOUNDARY_PHI)
         continue;
      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def, bp->t_def->num_components,
                   bp->t_def->bit_size);
      phi->def.divergent = opts.divergent || bp->t_def->divergent ||
                           bp->e_def->divergent;
      nir_phi_instr_add_src(phi, new_then_last, bp->t_def);
      nir_phi_instr_add_src(phi, new_else_last, bp->e_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);
      bp->replacement = &phi->def;
   }

   nir_cursor reinsert_cursor = nir_after_phis(after_if);
   struct boundary_pair *bp_arr = ctx.boundaries.data;
   util_dynarray_foreach(&ctx.boundaries, struct boundary_pair, bp) {
      if (bp->kind == BOUNDARY_BINDLESS_IMAGE) {
         nir_builder b = nir_builder_at(reinsert_cursor);
         nir_def *p0 = bp->payload_boundary[0] >= 0
                          ? bp_arr[bp->payload_boundary[0]].replacement
                          : bp->direct_payload[0];
         bp->replacement =
            nir_bindless_image_agx(&b, p0, .desc_set = bp->desc_set);
         bp->replacement->divergent = p0->divergent;
         reinsert_cursor = nir_after_instr(nir_def_instr(bp->replacement));
      } else if (bp->kind == BOUNDARY_BINDLESS_SAMPLER) {
         nir_builder b = nir_builder_at(reinsert_cursor);
         nir_def *p0 = bp->payload_boundary[0] >= 0
                          ? bp_arr[bp->payload_boundary[0]].replacement
                          : bp->direct_payload[0];
         nir_def *p1 = bp->payload_boundary[1] >= 0
                          ? bp_arr[bp->payload_boundary[1]].replacement
                          : bp->direct_payload[1];
         bp->replacement =
            nir_bindless_sampler_agx(&b, p0, p1, .desc_set = bp->desc_set);
         bp->replacement->divergent = p0->divergent || p1->divergent;
         reinsert_cursor = nir_after_instr(nir_def_instr(bp->replacement));
      }
   }

   util_dynarray_foreach(&ctx.src_rewrites, struct src_rewrite, rw) {
      nir_src_rewrite(rw->src, bp_arr[rw->boundary_idx].replacement);
   }

   /* Propagate boundary-phi divergence through then_suffix (and mark
    * non-uniform descriptor/resource handles when sinking across a divergent
    * if). Within this pass, only nif->condition.ssa->divergent is consulted
    * (nothing reads block->divergent, loop_invariant, or nir_src_is_divergent),
    * and any def escaping the suffix does so solely through ctx.after_actions.
    * Keep cached shader-wide divergence valid unless an escaping after-if phi
    * changed its divergence bit or (defensively) the suffix contains an outer
    * jump. */
   bool divergence_changed =
      propagate_suffix_divergence(&ctx, &then_suffix, opts.divergent);
   if (opts.divergent && split_t_block != then_last &&
       cf_list_has_jump(&then_suffix.list))
      divergence_changed = true;
   util_dynarray_foreach(&ctx.after_actions, struct after_phi_action, act) {
      if (!act->had_uses)
         continue;
      if (act->kind == AFTER_PHI_REPLACE_WITH_THEN &&
          act->t_def->divergent != act->old_divergent)
         divergence_changed = true;
      else if (act->kind == AFTER_PHI_REPLACE_WITH_CONST && act->old_divergent)
         divergence_changed = true;
   }

   /* Step 5: reinsert then_suffix right after after_if's phis and any
    * reconstructed bindless handle tokens. */
   nir_cursor end_cursor = nir_cf_reinsert(&then_suffix, reinsert_cursor);
   if (resume_block_out)
      *resume_block_out = nir_cursor_current_block(end_cursor);

   /* Invalidate block indices and dominance immediately after every merge so
    * subsequent merges recompute fresh dominance for split/moved blocks.
    * Only invalidate divergence when this merge could change an SSA def's
    * divergence bit (e.g. a boundary phi turning a uniform def divergent, a
    * collapsed after-if phi turning uniform, or moving nested CF out of a
    * divergent if); straight-line merges preserving divergence bits keep
    * cached divergence valid within this pass. */
   nir_progress(true, impl, nir_metadata_none);
   if (divergence_changed)
      *divergence_valid = false;

   _mesa_hash_table_destroy(ctx.t_to_e, NULL);
   _mesa_hash_table_destroy(ctx.e_to_t, NULL);
   _mesa_hash_table_destroy(ctx.block_t_to_e, NULL);
   _mesa_hash_table_destroy(ctx.block_start_t, NULL);
   _mesa_hash_table_destroy(ctx.block_start_e, NULL);
   _mesa_set_destroy(ctx.const_in_t, NULL);
   _mesa_set_destroy(ctx.const_in_e, NULL);
   util_dynarray_fini(&ctx.boundaries);
   util_dynarray_fini(&ctx.src_rewrites);
   util_dynarray_fini(&ctx.after_actions);
   util_dynarray_fini(&ctx.phi_blocks);
   util_dynarray_fini(&ctx.hoist_t);
   util_dynarray_fini(&ctx.hoist_e);

   return true;
}

static bool
tail_merge_cf_list(nir_shader *shader, nir_function_impl *impl,
                   struct exec_list *cf_list, bool *divergence_valid)
{
   bool progress = false;

   nir_cf_node *node = cf_list_first(cf_list);
   while (node) {
      switch (node->type) {
      case nir_cf_node_block:
         node = nir_cf_node_next(node);
         break;

      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            tail_merge_cf_list(shader, impl, &loop->body, divergence_valid);
         if (nir_loop_has_continue_construct(loop))
            progress |= tail_merge_cf_list(shader, impl, &loop->continue_list,
                                           divergence_valid);
         node = nir_cf_node_next(node);
         break;
      }

      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Bottom-up: process children before the enclosing if. */
         progress |= tail_merge_cf_list(shader, impl, &nif->then_list,
                                        divergence_valid);
         progress |= tail_merge_cf_list(shader, impl, &nif->else_list,
                                        divergence_valid);

         nir_block *resume_block = NULL;
         if (try_tail_merge_if(shader, impl, nif, divergence_valid, false,
                               &resume_block)) {
            progress = true;
            /* Advance past the reinserted suffix (whose nested ifs were
             * already visited while inside then_list). */
            node = nir_cf_node_next(&resume_block->cf_node);
         } else {
            node = nir_cf_node_next(node);
         }
         break;
      }

      default:
         UNREACHABLE("invalid cf node");
      }
   }

   return progress;
}

bool
agx_nir_opt_tail_merge_if(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool divergence_valid = false;
      if (tail_merge_cf_list(shader, impl, &impl->body, &divergence_valid)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}

/* Only retry the enclosing branch of an isolated loop pair. Merging a tail
 * when another loop is present can extend live ranges and lower occupancy.
 * Leave the preamble and any unrelated branches alone.
 */
bool
agx_nir_opt_tail_merge_loop_pair(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_cf_node *parents[2];
   unsigned count = 0;

   nir_foreach_loop(loop, impl) {
      if (count == ARRAY_SIZE(parents))
         return nir_no_progress(impl);
      parents[count++] = loop->cf_node.parent;
   }

   if (count != 2)
      return nir_no_progress(impl);

   /* Each loop may have its own guard. Matching suffixes have equal
    * nesting depth, so walk both arms up to their common branch together.
    */
   nir_cf_node *parent = parents[0], *other = parents[1];
   while (parent != other) {
      if (parent->type != nir_cf_node_if || other->type != nir_cf_node_if)
         return nir_no_progress(impl);
      parent = parent->parent;
      other = other->parent;
   }
   if (parent->type != nir_cf_node_if)
      return nir_no_progress(impl);

   bool divergence_valid = false;
   if (!try_tail_merge_if(shader, impl, nir_cf_node_as_if(parent),
                          &divergence_valid, true, NULL))
      return nir_no_progress(impl);

   /* try_tail_merge_if invalidated the entrypoint. Preserve the untouched
    * preamble and any other functions for the shader-wide pass validator.
    */
   nir_foreach_function_impl(other_impl, shader) {
      if (other_impl != impl)
         nir_no_progress(other_impl);
   }

   return true;
}

#define AGX_HOIST_IF_COMMON_MAX_PAIRS 64

struct hoist_if_pair {
   nir_instr *t;
   nir_instr *e;
};

static bool
hoist_if_instr_eligible(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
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
   default:
      return false;
   }
}

static bool
hoist_if_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
      return true;
   default:
      return false;
   }
}

static int
hoist_if_find_then_pair(const struct hoist_if_pair *pairs, unsigned n_pairs,
                        const nir_def *def)
{
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (nir_instr_def(pairs[i].t) == def)
         return (int)i;
   }
   return -1;
}

static int
hoist_if_find_else_pair(const struct hoist_if_pair *pairs, unsigned n_pairs,
                        const nir_instr *instr)
{
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].e == instr)
         return (int)i;
   }
   return -1;
}

static bool
hoist_if_defs_match(nir_def *d1, nir_def *d2, nir_block *pre_blk,
                    const struct hoist_if_pair *pairs, unsigned n_pairs)
{
   if (d1 == d2 && nir_block_dominates(nir_def_block(d1), pre_blk))
      return true;
   int idx = hoist_if_find_then_pair(pairs, n_pairs, d1);
   return idx >= 0 && nir_instr_def(pairs[idx].e) == d2;
}

static bool
hoist_if_alu_srcs_match(const nir_alu_instr *a1, unsigned s1,
                        const nir_alu_instr *a2, unsigned s2,
                        nir_block *pre_blk, const struct hoist_if_pair *pairs,
                        unsigned n_pairs)
{
   unsigned comps = nir_ssa_alu_instr_src_components(a1, s1);
   if (comps != nir_ssa_alu_instr_src_components(a2, s2))
      return false;
   for (unsigned c = 0; c < comps; ++c) {
      if (a1->src[s1].swizzle[c] != a2->src[s2].swizzle[c])
         return false;
   }
   return hoist_if_defs_match(a1->src[s1].src.ssa, a2->src[s2].src.ssa, pre_blk,
                              pairs, n_pairs);
}

static bool
hoist_if_instrs_match(const nir_instr *ti, const nir_instr *ei,
                      nir_block *pre_blk, const struct hoist_if_pair *pairs,
                      unsigned n_pairs)
{
   if (ti->type != ei->type)
      return false;

   switch (ti->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *c1 = nir_instr_as_load_const(ti);
      const nir_load_const_instr *c2 = nir_instr_as_load_const(ei);
      return c1->def.num_components == c2->def.num_components &&
             c1->def.bit_size == c2->def.bit_size &&
             memcmp(c1->value, c2->value,
                    c1->def.num_components * sizeof(nir_const_value)) == 0;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *i1 = nir_instr_as_intrinsic(ti);
      const nir_intrinsic_instr *i2 = nir_instr_as_intrinsic(ei);
      return i1->intrinsic == nir_intrinsic_load_preamble &&
             i2->intrinsic == nir_intrinsic_load_preamble &&
             i1->def.num_components == i2->def.num_components &&
             i1->def.bit_size == i2->def.bit_size &&
             nir_intrinsic_base(i1) == nir_intrinsic_base(i2);
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *a1 = nir_instr_as_alu(ti);
      const nir_alu_instr *a2 = nir_instr_as_alu(ei);
      if (a1->op != a2->op ||
          a1->def.num_components != a2->def.num_components ||
          a1->def.bit_size != a2->def.bit_size ||
          a1->fp_math_ctrl != a2->fp_math_ctrl ||
          a1->no_signed_wrap != a2->no_signed_wrap ||
          a1->no_unsigned_wrap != a2->no_unsigned_wrap)
         return false;

      unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
      bool direct = true;
      for (unsigned s = 0; s < num_inputs; ++s) {
         if (!hoist_if_alu_srcs_match(a1, s, a2, s, pre_blk, pairs, n_pairs)) {
            direct = false;
            break;
         }
      }
      if (direct)
         return true;

      if (nir_op_infos[a1->op].algebraic_properties & NIR_OP_IS_2SRC_COMMUTATIVE) {
         if (hoist_if_alu_srcs_match(a1, 0, a2, 1, pre_blk, pairs, n_pairs) &&
             hoist_if_alu_srcs_match(a1, 1, a2, 0, pre_blk, pairs, n_pairs)) {
            bool rest = true;
            for (unsigned s = 2; s < num_inputs; ++s) {
               if (!hoist_if_alu_srcs_match(a1, s, a2, s, pre_blk, pairs,
                                            n_pairs)) {
                  rest = false;
                  break;
               }
            }
            if (rest)
               return true;
         }
      }
      return false;
   }
   default:
      return false;
   }
}

static bool
hoist_if_then_srcs_ready(const nir_instr *ti, nir_block *pre_blk,
                         const struct hoist_if_pair *pairs, unsigned n_pairs)
{
   if (ti->type != nir_instr_type_alu)
      return true;
   const nir_alu_instr *a1 = nir_instr_as_alu(ti);
   unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
   for (unsigned s = 0; s < num_inputs; ++s) {
      nir_def *sd = a1->src[s].src.ssa;
      if (!nir_block_dominates(nir_def_block(sd), pre_blk) &&
          hoist_if_find_then_pair(pairs, n_pairs, sd) < 0)
         return false;
   }
   return true;
}

static bool
try_hoist_if_common_alu(nir_if *nif)
{
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_block *pre_blk = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   if (!then_blk || !else_blk || !pre_blk ||
       nir_block_is_unreachable(then_blk) ||
       nir_block_is_unreachable(else_blk) ||
       exec_list_is_empty(&then_blk->instr_list) ||
       exec_list_is_empty(&else_blk->instr_list))
      return false;

   struct hoist_if_pair pairs[AGX_HOIST_IF_COMMON_MAX_PAIRS];
   unsigned n_pairs = 0;

   nir_foreach_instr(ti, then_blk) {
      if (n_pairs >= AGX_HOIST_IF_COMMON_MAX_PAIRS)
         break;
      if (!hoist_if_instr_eligible(ti) ||
          !hoist_if_then_srcs_ready(ti, pre_blk, pairs, n_pairs))
         continue;

      nir_foreach_instr(ei, else_blk) {
         if (!hoist_if_instr_eligible(ei) ||
             hoist_if_find_else_pair(pairs, n_pairs, ei) >= 0)
            continue;
         if (hoist_if_instrs_match(ti, ei, pre_blk, pairs, n_pairs)) {
            pairs[n_pairs++] = (struct hoist_if_pair){.t = ti, .e = ei};
            break;
         }
      }
   }

   unsigned alu_pairs = 0;
   unsigned sfu_pairs = 0;
   unsigned exported_halves = 0;

   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].t->type != nir_instr_type_alu)
         continue;
      alu_pairs++;
      if (hoist_if_is_sfu(nir_instr_as_alu(pairs[i].t)->op))
         sfu_pairs++;

      bool exported = false;
      nir_def *td = nir_instr_def(pairs[i].t);
      nir_foreach_use_including_if(use, td) {
         if (nir_src_is_if(use) ||
             hoist_if_find_then_pair(pairs, n_pairs,
                                     nir_instr_def(nir_src_use_instr(use))) < 0) {
            exported = true;
            break;
         }
      }
      if (!exported) {
         nir_def *ed = nir_instr_def(pairs[i].e);
         nir_foreach_use_including_if(use, ed) {
            if (nir_src_is_if(use) ||
                hoist_if_find_else_pair(pairs, n_pairs,
                                        nir_src_use_instr(use)) < 0) {
               exported = true;
               break;
            }
         }
      }
      if (exported) {
         unsigned halves =
            td->num_components * DIV_ROUND_UP(td->bit_size, 16);
         exported_halves += halves ? util_next_power_of_two(halves) : 0;
      }
   }

   if ((alu_pairs < 4 && (sfu_pairs == 0 || alu_pairs < 2)) ||
       exported_halves > 8)
      return false;

   /* Count pre-branch GPR inputs that die completely once the matched pairs
    * hoist before the branch so we never inflate live-through pressure across
    * tight if/else diamonds for small subexpressions. */
   nir_def *seen_inputs[AGX_HOIST_IF_COMMON_MAX_PAIRS * 2];
   unsigned n_seen_inputs = 0;
   unsigned freed_input_halves = 0;
   for (unsigned i = 0; i < n_pairs; ++i) {
      if (pairs[i].t->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *a1 = nir_instr_as_alu(pairs[i].t);
      unsigned num_inputs = nir_op_infos[a1->op].num_inputs;
      for (unsigned s = 0; s < num_inputs; ++s) {
         nir_def *sd = a1->src[s].src.ssa;
         if (!nir_block_dominates(nir_def_block(sd), pre_blk))
            continue;
         nir_instr *si = nir_def_instr(sd);
         if (si->type == nir_instr_type_load_const ||
             si->type == nir_instr_type_undef ||
             (si->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(si)->intrinsic ==
                 nir_intrinsic_load_preamble))
            continue;
         bool dup = false;
         for (unsigned k = 0; k < n_seen_inputs; ++k) {
            if (seen_inputs[k] == sd) {
               dup = true;
               break;
            }
         }
         if (dup || n_seen_inputs >= ARRAY_SIZE(seen_inputs))
            continue;
         seen_inputs[n_seen_inputs++] = sd;

         bool all_in_pairs = true;
         nir_foreach_use_including_if(use, sd) {
            if (nir_src_is_if(use)) {
               all_in_pairs = false;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (hoist_if_find_then_pair(pairs, n_pairs, nir_instr_def(ui)) < 0 &&
                hoist_if_find_else_pair(pairs, n_pairs, ui) < 0) {
               all_in_pairs = false;
               break;
            }
         }
         if (all_in_pairs) {
            unsigned halves =
               sd->num_components * DIV_ROUND_UP(sd->bit_size, 16);
            freed_input_halves += halves ? util_next_power_of_two(halves) : 0;
         }
      }
   }

   unsigned max_net_growth = (alu_pairs >= 20) ? 2 : 0;
   if (exported_halves > freed_input_halves + max_net_growth)
      return false;

   nir_cursor cur = nir_after_block_before_jump(pre_blk);
   for (unsigned i = 0; i < n_pairs; ++i) {
      nir_instr *ti = pairs[i].t;
      nir_instr *ei = pairs[i].e;
      nir_instr_remove(ti);
      nir_instr_insert(cur, ti);
      cur = nir_after_instr(ti);
      nir_def_rewrite_uses(nir_instr_def(ei), nir_instr_def(ti));
      nir_instr_remove(ei);
   }

   return true;
}

static bool
hoist_if_common_in_cf_list(struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= try_hoist_if_common_alu(nif);
         progress |= hoist_if_common_in_cf_list(&nif->then_list);
         progress |= hoist_if_common_in_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_if_common_in_cf_list(&loop->body);
         progress |= hoist_if_common_in_cf_list(&loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/*
 * Hoist identical pure ALU subexpressions (along with their local constants
 * and preamble loads) out of both entry blocks of an if/else branch into the
 * predecessor block. Because both arms unconditionally evaluate the expression
 * before any branch-local control flow, hoisting never speculates and removes
 * duplicate execution whenever a subgroup diverges across the branch, while
 * capping the number of live halves exported into the arms (<= 8 halves).
 */
bool
agx_nir_opt_hoist_if_common_alu(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);

      if (hoist_if_common_in_cf_list(&impl->body)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

#define AGX_SINK_PHI_BCSEL_MAX_PHIS 64

struct phi_bcsel_match {
   nir_phi_instr *phi;
   nir_def *c_then; /* NULL => constant bool (inv_then) */
   bool inv_then;
   nir_def *c_else; /* NULL => constant bool (inv_else) */
   bool inv_else;
   nir_def *a;
   nir_def *b;
   bool both_arms_single_use_bcsel;
   unsigned group;
};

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
match_arm_scalar_bcsel(nir_def *val, nir_block *arm_blk, nir_block *pre_blk,
                       nir_def **cond_out, nir_def **a_out, nir_def **b_out,
                       bool *single_use_out)
{
   if (val->num_components != 1 || nir_def_block(val) != arm_blk)
      return false;
   nir_instr *instr = nir_def_instr(val);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bcsel)
      return false;

   nir_def *c = alu->src[0].src.ssa;
   nir_def *a = alu->src[1].src.ssa;
   nir_def *b = alu->src[2].src.ssa;
   if (c->bit_size != 1 || c->num_components != 1 || alu->src[0].swizzle[0] != 0 ||
       a->num_components != 1 || alu->src[1].swizzle[0] != 0 ||
       b->num_components != 1 || alu->src[2].swizzle[0] != 0)
      return false;
   if (!nir_block_dominates(nir_def_block(a), pre_blk) ||
       !nir_block_dominates(nir_def_block(b), pre_blk))
      return false;

   *cond_out = c;
   *a_out = a;
   *b_out = b;
   *single_use_out = list_is_singular(&val->uses);
   return true;
}

static bool
try_sink_phi_bcsel_if(nir_builder *b, nir_if *nif)
{
   nir_block *pre_blk = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *then_pred = nir_if_last_then_block(nif);
   nir_block *else_pred = nir_if_last_else_block(nif);
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   if (!pre_blk || !then_pred || !else_pred || !merge ||
       nir_block_is_unreachable(then_pred) ||
       nir_block_is_unreachable(else_pred) ||
       nir_block_is_unreachable(merge) ||
       nir_block_ends_in_jump(then_pred) ||
       nir_block_ends_in_jump(else_pred))
      return false;

   struct phi_bcsel_match matches[AGX_SINK_PHI_BCSEL_MAX_PHIS];
   unsigned n_matches = 0;

   struct {
      nir_def *c_then;
      bool inv_then;
      nir_def *c_else;
      bool inv_else;
      unsigned count;
      bool any_both_single;
   } groups[AGX_SINK_PHI_BCSEL_MAX_PHIS];
   unsigned n_groups = 0;

   nir_foreach_phi(phi, merge) {
      if (n_matches >= AGX_SINK_PHI_BCSEL_MAX_PHIS)
         break;
      if (phi->def.num_components != 1 || phi->def.bit_size == 1)
         continue;

      nir_def *vt = phi_src_for_pred(phi, then_pred);
      nir_def *ve = phi_src_for_pred(phi, else_pred);
      if (!vt || !ve || vt == ve)
         continue;

      nir_def *ct = NULL, *at = NULL, *bt = NULL;
      nir_def *ce = NULL, *ae = NULL, *be = NULL;
      bool su_t = false, su_e = false;
      bool mt = match_arm_scalar_bcsel(vt, then_pred, pre_blk, &ct, &at, &bt,
                                       &su_t);
      bool me = match_arm_scalar_bcsel(ve, else_pred, pre_blk, &ce, &ae, &be,
                                       &su_e);

      struct phi_bcsel_match m = {.phi = phi};
      bool ok = false;

      if (mt && me) {
         if (at == ae && bt == be) {
            m.c_then = ct;
            m.inv_then = false;
            m.c_else = ce;
            m.inv_else = false;
            m.a = at;
            m.b = bt;
            m.both_arms_single_use_bcsel = su_t && su_e;
            ok = true;
         } else if (at == be && bt == ae) {
            m.c_then = ct;
            m.inv_then = false;
            m.c_else = ce;
            m.inv_else = true;
            m.a = at;
            m.b = bt;
            m.both_arms_single_use_bcsel = su_t && su_e;
            ok = true;
         }
      } else if (mt && su_t && (ve == bt || ve == at)) {
         m.c_then = ct;
         m.inv_then = false;
         m.c_else = NULL;
         m.inv_else = (ve == at);
         m.a = at;
         m.b = bt;
         ok = true;
      } else if (me && su_e && (vt == be || vt == ae)) {
         m.c_then = NULL;
         m.inv_then = (vt == ae);
         m.c_else = ce;
         m.inv_else = false;
         m.a = ae;
         m.b = be;
         ok = true;
      }

      if (!ok)
         continue;

      unsigned g = n_groups;
      for (unsigned i = 0; i < n_groups; ++i) {
         if (groups[i].c_then == m.c_then &&
             groups[i].inv_then == m.inv_then &&
             groups[i].c_else == m.c_else &&
             groups[i].inv_else == m.inv_else) {
            g = i;
            break;
         }
      }
      if (g == n_groups) {
         groups[n_groups].c_then = m.c_then;
         groups[n_groups].inv_then = m.inv_then;
         groups[n_groups].c_else = m.c_else;
         groups[n_groups].inv_else = m.inv_else;
         groups[n_groups].count = 0;
         groups[n_groups].any_both_single = false;
         n_groups++;
      }
      groups[g].count++;
      groups[g].any_both_single |= m.both_arms_single_use_bcsel;
      m.group = g;
      matches[n_matches++] = m;
   }

   bool progress = false;
   for (unsigned g = 0; g < n_groups; ++g) {
      if (groups[g].count < 2 && !groups[g].any_both_single)
         continue;

      b->cursor = nir_after_block_before_jump(then_pred);
      nir_def *cond_t;
      if (!groups[g].c_then)
         cond_t = nir_imm_bool(b, groups[g].inv_then);
      else if (groups[g].inv_then)
         cond_t = nir_inot(b, groups[g].c_then);
      else
         cond_t = groups[g].c_then;

      b->cursor = nir_after_block_before_jump(else_pred);
      nir_def *cond_e;
      if (!groups[g].c_else)
         cond_e = nir_imm_bool(b, groups[g].inv_else);
      else if (groups[g].inv_else)
         cond_e = nir_inot(b, groups[g].c_else);
      else
         cond_e = groups[g].c_else;

      nir_phi_instr *cphi = nir_phi_instr_create(b->shader);
      nir_def_init(&cphi->instr, &cphi->def, 1, 1);
      nir_phi_instr_add_src(cphi, then_pred, cond_t);
      nir_phi_instr_add_src(cphi, else_pred, cond_e);
      nir_instr_insert(nir_before_block(merge), &cphi->instr);

      b->cursor = nir_after_phis(merge);
      for (unsigned i = 0; i < n_matches; ++i) {
         if (matches[i].group != g)
            continue;
         nir_def *sel =
            nir_bcsel(b, &cphi->def, matches[i].a, matches[i].b);
         nir_def_rewrite_uses(&matches[i].phi->def, sel);
         nir_instr_remove(&matches[i].phi->instr);
      }
      progress = true;
   }

   return progress;
}

static bool
sink_phi_bcsel_in_cf_list(nir_builder *b, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         /* Process inner branches first so sunk bcsels become visible to the
          * enclosing branch's merge phis in the same pass. */
         progress |= sink_phi_bcsel_in_cf_list(b, &nif->then_list);
         progress |= sink_phi_bcsel_in_cf_list(b, &nif->else_list);
         progress |= try_sink_phi_bcsel_if(b, nif);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= sink_phi_bcsel_in_cf_list(b, &loop->body);
         progress |= sink_phi_bcsel_in_cf_list(b, &loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

/*
 * Sink shared-condition bcsel trees across if/else merge phis:
 *
 *    phi(then: bcsel(c1, A, B), else: bcsel(c2, A, B))
 *       -> bcsel(phi(then: c1, else: c2), A, B)
 *
 * and likewise when one arm passes A or B directly or swaps (B, A). When many
 * wide (32-bit) phis select between pre-branch values under a small number of
 * per-arm boolean predicates, this collapses dozens of 32-bit phis into a
 * handful of 1-bit boolean phis, eliminates duplicate arm selects, and lets
 * the pre-branch inputs die in place at the merge block instead of staying
 * live alongside all arm outputs across divergent if/else execution.
 */
bool
agx_nir_opt_sink_phi_bcsel(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_dominance);

      nir_builder b = nir_builder_create(impl);
      if (sink_phi_bcsel_in_cf_list(&b, &impl->body)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
