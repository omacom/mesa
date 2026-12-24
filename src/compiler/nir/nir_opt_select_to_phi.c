/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

/*
 * After a loop, fold a select into a phi when its condition is a constant
 * along every edge into the block.
 *
 * Structurized loops with several exits leave an "exit reason" phi of
 * constants and select each live-out value from it after the loop:
 *
 *    loop { h = phi ...; ... if (a) break; ... x = ...; if (b) break; ... }
 *    r = phi b_a: 0, b_b: 1
 *    v = phi b_a: undef, b_b: x
 *    w = bcsel(r == 1, v, h)
 *
 * Along each edge the condition is a constant, so w = phi b_a: h, b_b: x.
 * Besides the select, this removes the uses that kept the unselected values
 * alive into the block. Above, h stayed live at the b_b exit next to x; with h
 * a loop-header phi and x its next value, the two could not share a register
 * and every iteration copied x back into h.
 *
 * nir_opt_if's opt_simplify_bcsel_of_phi does the same for a select in a loop
 * header on a phi of the entry and continue edges; this is the exit side. It
 * is a pass of its own so that backends whose register allocator gains from
 * it opt in.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"

/* Bounds the condition expressions evaluated per edge. */
#define MAX_DEPTH 8

/* The constant value of s along the edge from pred into block: a constant, a
 * phi of block whose source from pred is a constant, or a per-component ALU
 * instruction of block computing from such values.
 */
static bool
eval_on_edge(nir_scalar s, nir_block *block, nir_block *pred, unsigned depth,
             unsigned exec_mode, nir_const_value *out)
{
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_const_value(s);
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->block != block || depth == 0)
      return false;

   if (instr->type == nir_instr_type_phi) {
      nir_phi_src *src =
         nir_phi_get_src_from_block(nir_instr_as_phi(instr), pred);
      nir_scalar e = nir_get_scalar(src->src.ssa, s.comp);
      if (!nir_scalar_is_const(e))
         return false;
      *out = nir_scalar_as_const_value(e);
      return true;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (info->output_size != 0)
      return false;

   nir_const_value srcs[NIR_ALU_MAX_INPUTS];
   nir_const_value *ptrs[NIR_ALU_MAX_INPUTS];
   unsigned bit_size = nir_alu_type_get_type_size(info->output_type) ?
                       0 : alu->def.bit_size;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_sizes[i] != 0 ||
          !eval_on_edge(nir_scalar_chase_alu_src(s, i), block, pred,
                        depth - 1, exec_mode, &srcs[i]))
         return false;

      if (bit_size == 0 && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = alu->src[i].src.ssa->bit_size;
      ptrs[i] = &srcs[i];
   }

   /* The same choice nir_opt_constant_folding makes for the evaluated size. */
   if (bit_size == 0)
      bit_size = 32;

   nir_eval_const_opcode(alu->op, out, NULL, 1, bit_size, ptrs, exec_mode);
   return true;
}

/* The single-component value src of a select in block takes along the edge
 * from pred, or NULL when it is defined in block by something other than a
 * phi (and so is not available at the end of pred).
 */
static nir_def *
value_on_edge(nir_alu_src *src, nir_block *block, nir_block *pred)
{
   nir_def *def = src->src.ssa;
   if (def->num_components != 1)
      return NULL;

   nir_instr *instr = nir_def_instr(def);
   if (instr->block != block)
      return def; /* dominates block, so also the end of every predecessor */

   if (instr->type != nir_instr_type_phi)
      return NULL;

   return nir_phi_get_src_from_block(nir_instr_as_phi(instr), pred)->src.ssa;
}

static bool
opt_block(nir_shader *shader, nir_block *block, unsigned exec_mode)
{
   /* Only the block after a loop: there the fold ends the unselected values'
    * lives inside the loop. At other merges a phi only trades the select for
    * a copy on each edge whose value sits in another register.
    */
   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   const unsigned nr_preds = nir_block_num_preds(block);
   if (!prev || prev->type != nir_cf_node_loop || nr_preds < 2)
      return false;

   nir_block **preds = nir_block_get_predecessors_sorted(block, NULL);

   nir_def **edge = ralloc_array(preds, nir_def *, nr_preds);
   bool progress = false;

   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_bcsel || alu->def.num_components != 1)
         continue;

      nir_scalar cond = nir_get_scalar(alu->src[0].src.ssa,
                                       alu->src[0].swizzle[0]);
      bool ok = true;
      for (unsigned p = 0; p < nr_preds && ok; p++) {
         nir_const_value v;
         ok = eval_on_edge(cond, block, preds[p], MAX_DEPTH, exec_mode, &v);
         if (ok) {
            const bool c = nir_const_value_as_bool(v, cond.def->bit_size);
            edge[p] = value_on_edge(&alu->src[c ? 1 : 2], block, preds[p]);
            ok = edge[p] != NULL;
         }
      }
      if (!ok)
         continue;

      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def, 1, alu->def.bit_size);
      for (unsigned p = 0; p < nr_preds; p++)
         nir_phi_instr_add_src(phi, preds[p], edge[p]);
      nir_instr_insert(nir_before_block(block), &phi->instr);

      nir_def_replace(&alu->def, &phi->def);
      progress = true;
   }

   ralloc_free(preds);
   return progress;
}

static bool
opt_impl(nir_function_impl *impl)
{
   const unsigned exec_mode = impl->function->shader->info.float_controls_execution_mode;

   bool progress = false;
   nir_foreach_block(block, impl)
      progress |= opt_block(impl->function->shader, block, exec_mode);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
nir_opt_select_to_phi(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader)
      progress |= opt_impl(impl);

   return progress;
}
