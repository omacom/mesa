/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Fold `(global_invocation_id[c] + rest...) - local_invocation_id[c]` in
 * compute shaders with fixed workgroup size into
 * `(workgroup_id[c] * workgroup_size[c]) + rest...`.
 *
 * Because global_invocation_id[c] == workgroup_id[c] * workgroup_size[c] +
 * local_invocation_id[c] (mod 2^32) unconditionally (including under
 * vkCmdDispatchBase, where base_workgroup_id * workgroup_size is added
 * separately), cancelling local_invocation_id exposes workgroup uniformity on
 * tile origins and every downstream calculation derived from them.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/u_math.h"

#define MAX_ADD_DEPTH 4u

static bool
is_sysval_comp(nir_scalar s, nir_intrinsic_op op, unsigned *axis)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32 || s.comp >= 3)
      return false;
   if (!nir_def_is_intrinsic(s.def))
      return false;
   if (nir_def_as_intrinsic(s.def)->intrinsic != op)
      return false;
   *axis = s.comp;
   return true;
}

static bool
extract_gid_from_iadd(nir_scalar s, unsigned axis, nir_scalar *rest,
                      unsigned *n_rest, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32)
      return false;

   unsigned gid_axis = 0;
   if (is_sysval_comp(s, nir_intrinsic_load_global_invocation_id, &gid_axis))
      return gid_axis == axis;

   if (depth >= MAX_ADD_DEPTH || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_iadd)
      return false;

   nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);

   unsigned saved = *n_rest;
   if (extract_gid_from_iadd(s0, axis, rest, n_rest, depth + 1)) {
      if (*n_rest < MAX_ADD_DEPTH) {
         rest[(*n_rest)++] = nir_scalar_chase_movs(s1);
         return true;
      }
   }
   *n_rest = saved;

   if (extract_gid_from_iadd(s1, axis, rest, n_rest, depth + 1)) {
      if (*n_rest < MAX_ADD_DEPTH) {
         rest[(*n_rest)++] = nir_scalar_chase_movs(s0);
         return true;
      }
   }
   *n_rest = saved;
   return false;
}

static bool
match_negated_lid(nir_scalar s, unsigned *axis)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ineg)
      return false;
   return is_sysval_comp(nir_scalar_chase_alu_src(s, 0),
                         nir_intrinsic_load_local_invocation_id, axis);
}

static bool
pass(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   unsigned axis = 0;
   nir_scalar lhs;

   if (alu->op == nir_op_isub) {
      nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
      if (!is_sysval_comp(s1, nir_intrinsic_load_local_invocation_id, &axis))
         return false;
      lhs = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   } else if (alu->op == nir_op_iadd) {
      nir_scalar s0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
      if (match_negated_lid(s1, &axis)) {
         lhs = s0;
      } else if (match_negated_lid(s0, &axis)) {
         lhs = s1;
      } else {
         return false;
      }
   } else {
      return false;
   }

   const uint32_t wg_size = b->shader->info.workgroup_size[axis];
   if (wg_size == 0)
      return false;

   nir_scalar rest[MAX_ADD_DEPTH];
   unsigned n_rest = 0;
   if (!extract_gid_from_iadd(lhs, axis, rest, &n_rest, 0))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *wgid_c = nir_channel(b, nir_load_workgroup_id(b), axis);
   nir_def *origin;
   if (wg_size == 1)
      origin = wgid_c;
   else if (util_is_power_of_two_nonzero(wg_size))
      origin = nir_ishl_imm(b, wgid_c, ffs(wg_size) - 1);
   else
      origin = nir_imul_imm(b, wgid_c, wg_size);

   nir_def *res = origin;
   for (unsigned i = 0; i < n_rest; i++)
      res = nir_iadd(b, res, nir_mov_scalar(b, rest[i]));

   nir_def_replace(&alu->def, res);
   BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID);
   return true;
}

bool
agx_nir_opt_workgroup_origin(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return false;

   return nir_shader_alu_pass(shader, pass, nir_metadata_control_flow, NULL);
}
