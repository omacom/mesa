/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/shader_enums.h"
#include "agx_compile.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"

/*
 * In AGX, the values of fragment shader inputs are represented as coefficient
 * vectors <A, B, C>, which are dotted with <x, y, 1> to perform interpolation.
 * x and y are relative to the tile. In other words, A and B are the
 * screen-space partial derivatives of the input, and C is the value at the
 * corner of the tile.
 *
 * For some interpolation modes, the dot product happens in the iterator
 * hardware. Other modes are implemented in this file, by lowering to math on
 * the coefficient vectors.
 */

/*
 * Apple GPU hardware encodes constant interpolation planes by storing the
 * unscaled constant in C (channel 2) with a marker in A (channel 0): nonzero
 * significand and biased exponent 0 or 1. Test that marker directly on both
 * AGX2 and AGX3 so an ordinary plane with an axis-aligned zero derivative
 * (e.g. horizontal/vertical lines where B == 0.0) and an odd-ULP A is never
 * misclassified as constant.
 */
static nir_def *
cf_constant_marker(nir_builder *b, nir_def *cf)
{
   nir_def *a = nir_channel(b, cf, 0);
   nir_def *exponent_small =
      nir_ult_imm(b, nir_iand_imm(b, a, 0x7f800000), 0x01000000);
   nir_def *significand = nir_ine_imm(b, nir_iand_imm(b, a, 0x007fffff), 0);
   return nir_iand(b, exponent_small, significand);
}

static nir_def *
interpolate_at_offset(nir_builder *b, nir_def *cf, nir_def *offset,
                      bool perspective)
{
   /* Get the coordinate of the pixel within the tile */
   nir_def *pixel_coords = nir_load_pixel_coord(b);
   nir_def *tile_offs = nir_umod_imm(b, pixel_coords, 32);

   /* Convert to float, getting the center of the pixel */
   nir_def *center = nir_fadd_imm(b, nir_u2f32(b, tile_offs), 0.5);

   /* Calculate the location to interpolate. offset is defined relative to the
    * center of the pixel and is a float.
    */
   nir_def *pos = nir_fadd(b, center, nir_f2f32(b, offset));

   /* Interpolate with the given coefficients */
   nir_def *interp = nir_ffma_weak(b, nir_channel(b, pos, 1), nir_channel(b, cf, 1),
                                   nir_channel(b, cf, 2));

   interp = nir_ffma_weak(b, nir_channel(b, pos, 0), nir_channel(b, cf, 0), interp);

   /* Divide by RHW. This load will be lowered recursively. */
   if (perspective) {
      nir_def *bary = nir_load_barycentric_at_offset(
         b, 32, offset, .interp_mode = INTERP_MODE_NOPERSPECTIVE);

      nir_def *rhw = nir_load_interpolated_input(
         b, 1, 32, bary, nir_imm_int(b, 0), .component = 3,
         .io_semantics = {
            .location = VARYING_SLOT_POS,
            .num_slots = 1,
         });

      interp = nir_fdiv(b, interp, rhw);
   }

   return nir_bcsel(b, cf_constant_marker(b, cf), nir_channel(b, cf, 2),
                    interp);
}

static nir_def *
interpolate_flat(nir_builder *b, nir_def *coefficients)
{
   /* Same value anywhere, so just take the constant (affine) component. For
    * triangle fans with the first provoking vertex, the CF layout is slightly
    * different. I am unsure why, but Apple does the same and the bcsel is
    * required for corrctness.
    */
   return nir_bcsel(b, nir_load_is_first_fan_agx(b),
                    nir_channel(b, coefficients, 1),
                    nir_channel(b, coefficients, 2));
}

static nir_def *
interpolate_flat_explicit(nir_builder *b, nir_def *coefficients,
                          unsigned vertex)
{
   /* Logical vertex `vertex` maps to hardware vertex `(vertex + 1) % 3` for
    * first-provoking triangle fans (provoking == 1) and `vertex` otherwise in
    * agx_link_varyings_vs_fs(). AGX_SHADE_MODEL_FLAT_VERTEX_1 stores
    * (v0, v1, v2) in (A, B, C) for triangles, (v0, v1, 0) for lines and
    * (v0, 0, 0) for points, while FLAT_VERTEX_0 and FLAT_VERTEX_2 store the
    * flat value in C (channel 2).
    */
   assert(vertex < 3);

   if (vertex == 2)
      return nir_channel(b, coefficients, 2);

   nir_def *first_fan = nir_load_is_first_fan_agx(b);
   if (vertex == 0) {
      return nir_bcsel(b, first_fan, nir_channel(b, coefficients, 1),
                       nir_channel(b, coefficients, 2));
   }

   /* vertex == 1: hw vertex 2 (channel C) for first-provoking triangle fans,
    * hw vertex 1 otherwise — channel A for points (where FLAT_VERTEX_1 places
    * the point's sole vertex in A and zeroes B/C), channel B for lines and
    * triangles.
    */
   nir_def *non_fan = nir_bcsel(b, nir_load_is_point_agx(b),
                                nir_channel(b, coefficients, 0),
                                nir_channel(b, coefficients, 1));
   return nir_bcsel(b, first_fan, nir_channel(b, coefficients, 2), non_fan);
}

static bool
is_barycentric_coord_intrinsic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_barycentric_coord_at_offset:
      return true;
   default:
      return false;
   }
}

static bool
is_per_vertex_input_intrinsic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_load_input_vertex ||
          op == nir_intrinsic_load_per_vertex_input;
}

static nir_def *
barycentric_at(nir_builder *b, nir_intrinsic_instr *intr,
               enum glsl_interp_mode mode)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
      return nir_load_barycentric_pixel(b, 32, .interp_mode = mode);
   case nir_intrinsic_load_barycentric_coord_centroid:
      return nir_load_barycentric_centroid(b, 32, .interp_mode = mode);
   case nir_intrinsic_load_barycentric_coord_sample:
      return nir_load_barycentric_sample(b, 32, .interp_mode = mode);
   case nir_intrinsic_load_barycentric_coord_at_sample:
      return nir_load_barycentric_at_sample(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
   case nir_intrinsic_load_barycentric_coord_at_offset:
      return nir_load_barycentric_at_offset(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
   default:
      UNREACHABLE("not a barycentric coord intrinsic");
   }
}

static nir_def *
barycentric_coefficients(nir_builder *b, gl_varying_slot slot,
                         unsigned component, enum glsl_interp_mode mode)
{
   return nir_load_coefficients_agx(
      b, nir_imm_int(b, 0), .component = component, .interp_mode = mode,
      .io_semantics = {.location = slot, .num_slots = 1});
}

/*
 * The rasterizer's barycentric words of a vertex the clipper makes are those
 * of a perspective-correct varying, whatever the vertex stage's other
 * varyings are: measured on G17P, a clipped triangle and a clipped line read
 * BaryCoord exactly and BaryCoordNoPersp up to 0.13 off through the linear
 * coefficients. So derive the linear weights of hardware vertices 0 and 1
 * from the perspective ones.
 *
 * The perspective coefficients hold the planes of q_i = b_i / w, affine in
 * the screen, and those are the original primitive's however it was clipped;
 * so is the plane of 1 / w (W), and q_2 = 1 / w - q_0 - q_1. The linear weight
 * is l_i = w_i q_i with w_i the clip w of vertex i, and the l_i add to 1
 * everywhere: sum w_i q_i is the constant 1, whose x, y and constant terms
 * give w_i. A line's q_2 is 0 and its gradients parallel, so its two w_i
 * come from the constant term and the larger gradient term; a point's weights
 * are (1, 0). The linear planes, wrong values on a clipped primitive but
 * still adding to 1, tell the three apart.
 */
static nir_def *
linear_hw_weights(nir_builder *b, nir_intrinsic_instr *intr, nir_def *bary)
{
   nir_def *weights = nir_load_interpolated_input(
      b, 2, 32, barycentric_at(b, intr, INTERP_MODE_SMOOTH), nir_imm_int(b, 0),
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics = {.location = AGX_BARYCENTRIC_PERSP_SLOT, .num_slots = 1});
   nir_def *rhw = nir_load_interpolated_input(
      b, 1, 32, bary, nir_imm_int(b, 0), .component = 3,
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});

   nir_def *q[3];
   for (unsigned i = 0; i < 2; ++i) {
      q[i] = barycentric_coefficients(b, AGX_BARYCENTRIC_PERSP_SLOT, i,
                                      INTERP_MODE_SMOOTH);
   }
   nir_def *plane_w = barycentric_coefficients(b, VARYING_SLOT_POS, 3,
                                               INTERP_MODE_NOPERSPECTIVE);
   q[2] = nir_fsub(b, plane_w, nir_fadd(b, q[0], q[1]));

   /* Triangle: w = M^-1 (0, 0, 1) with M's columns the planes (A, B, C). */
   nir_def *A[3], *B[3], *C[3];
   for (unsigned i = 0; i < 3; ++i) {
      A[i] = nir_channel(b, q[i], 0);
      B[i] = nir_channel(b, q[i], 1);
      C[i] = nir_channel(b, q[i], 2);
   }
   nir_def *cross[3];
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned j = (i + 1) % 3, k = (i + 2) % 3;
      cross[i] = nir_fsub(b, nir_fmul(b, A[j], B[k]), nir_fmul(b, B[j], A[k]));
   }
   nir_def *det = nir_ffma(
      b, C[0], cross[0], nir_ffma(b, C[1], cross[1], nir_fmul(b, C[2], cross[2])));

   /* Line: [g_0 g_1; C_0 C_1] (w_0, w_1) = (0, 1), g the larger gradient. */
   nir_def *use_a = nir_fge(b, nir_fadd(b, nir_fabs(b, A[0]), nir_fabs(b, A[1])),
                            nir_fadd(b, nir_fabs(b, B[0]), nir_fabs(b, B[1])));
   nir_def *g0 = nir_bcsel(b, use_a, A[0], B[0]);
   nir_def *g1 = nir_bcsel(b, use_a, A[1], B[1]);
   nir_def *line_det = nir_fsub(b, nir_fmul(b, g0, C[1]), nir_fmul(b, g1, C[0]));

   /* A point's linear planes are the constant (1, 0); a line's b0 and b1
    * planes add to 1, so their gradients are parallel.
    *
    * Parallel means a cross term at most 2^-16 of the summed products, so a
    * triangle thinner than about 65536:1 counts as a line and gets a line's
    * weights, the third one 0.
    */
   nir_def *p0 = barycentric_coefficients(b, AGX_BARYCENTRIC_LINEAR_SLOT, 0,
                                          INTERP_MODE_NOPERSPECTIVE);
   nir_def *p1 = barycentric_coefficients(b, AGX_BARYCENTRIC_LINEAR_SLOT, 1,
                                          INTERP_MODE_NOPERSPECTIVE);
   nir_def *a0 = nir_channel(b, p0, 0), *b0 = nir_channel(b, p0, 1);
   nir_def *a1 = nir_channel(b, p1, 0), *b1 = nir_channel(b, p1, 1);
   nir_def *a0b1 = nir_fmul(b, a0, b1), *a1b0 = nir_fmul(b, a1, b0);
   nir_def *point = nir_ior(
      b, cf_constant_marker(b, p0),
      nir_feq_imm(b, nir_fadd(b, nir_fabs(b, a0), nir_fabs(b, b0)), 0.0));
   nir_def *line = nir_iand(
      b, nir_inot(b, point),
      nir_fge(b,
              nir_fmul_imm(b, nir_fadd(b, nir_fabs(b, a0b1), nir_fabs(b, a1b0)),
                           0x1.0p-16),
              nir_fabs(b, nir_fsub(b, a0b1, a1b0))));

   nir_def *w0 = nir_bcsel(b, line, nir_fneg(b, g1), cross[0]);
   nir_def *w1 = nir_bcsel(b, line, g0, cross[1]);
   nir_def *d = nir_bcsel(b, line, line_det, det);

   /* l_i = w_i q_i at the location, q_i = b_i / w there. */
   nir_def *scale = nir_fdiv(b, rhw, d);
   nir_def *l0 = nir_fmul(b, nir_fmul(b, w0, nir_channel(b, weights, 0)), scale);
   nir_def *l1 = nir_fmul(b, nir_fmul(b, w1, nir_channel(b, weights, 1)), scale);

   return nir_bcsel(b, point, nir_imm_vec2(b, 1.0, 0.0), nir_vec2(b, l0, l1));
}

static nir_def *
lower_barycentric_coord(nir_builder *b, nir_intrinsic_instr *intr,
                        bool clipped_barycentrics)
{
   bool perspective =
      nir_intrinsic_interp_mode(intr) != INTERP_MODE_NOPERSPECTIVE;
   nir_def *bary = barycentric_at(
      b, intr, perspective ? INTERP_MODE_SMOOTH : INTERP_MODE_NOPERSPECTIVE);

   /* Hardware AGX_COEFFICIENT_SOURCE_BARYCENTRIC_COORD provides 2 components
    * (u, v); reconstruct the third weight as (1 - u - v). Without
    * agx_chip_clipped_barycentrics(), read the rasterizer's linear/perspective
    * planes directly. For at_offset, the emitted load_interpolated_input is
    * lowered immediately on the next iteration of nir_shader_lower_instructions().
    */
   nir_def *uv =
      (perspective || !clipped_barycentrics)
         ? nir_load_interpolated_input(
              b, 2, 32, bary, nir_imm_int(b, 0), .component = 0,
              .dest_type = nir_type_float32,
              .io_semantics = {.location = perspective
                                              ? AGX_BARYCENTRIC_PERSP_SLOT
                                              : AGX_BARYCENTRIC_LINEAR_SLOT,
                               .num_slots = 1})
         : linear_hw_weights(b, intr, bary);

   nir_def *u = nir_channel(b, uv, 0);
   nir_def *v = nir_channel(b, uv, 1);
   nir_def *w = nir_fsub(b, nir_fsub(b, nir_imm_float(b, 1.0f), u), v);

   /* The weights are those of hardware vertices 0, 1 and 2. The hardware
    * numbers a fan's triangle (0, i + 1, i + 2), as Vulkan does with the last
    * vertex provoking; with the first, Vulkan numbers it (i + 1, i + 2, 0), so
    * API vertex k is hardware vertex k + 1.
    */
   nir_def *first_fan = nir_load_is_first_fan_agx(b);
   nir_def *res = nir_vec3(b, nir_bcsel(b, first_fan, v, u),
                           nir_bcsel(b, first_fan, w, v),
                           nir_bcsel(b, first_fan, u, w));
   return nir_f2fN(b, res, intr->def.bit_size);
}

static nir_def *
lower_per_vertex_channel(nir_builder *b, nir_intrinsic_instr *load,
                         unsigned channel)
{
   nir_src *vtx_src = &load->src[0];
   nir_def *offset = nir_get_io_offset_src(load)->ssa;
   unsigned comp = nir_intrinsic_component(load) + channel;
   nir_io_semantics sem = nir_intrinsic_io_semantics(load);

   nir_def *val;
   if (nir_src_is_const(*vtx_src)) {
      unsigned v = nir_src_as_uint(*vtx_src);
      if (v >= 3)
         v = 0;

      nir_def *cf = nir_load_coefficients_agx(
         b, offset, .component = comp, .interp_mode = INTERP_MODE_FLAT,
         .flags = v + 1, .io_semantics = sem);
      val = interpolate_flat_explicit(b, cf, v);
   } else {
      nir_def *vals[3];
      for (unsigned v = 0; v < 3; ++v) {
         nir_def *cf = nir_load_coefficients_agx(
            b, offset, .component = comp, .interp_mode = INTERP_MODE_FLAT,
            .flags = v + 1, .io_semantics = sem);
         vals[v] = interpolate_flat_explicit(b, cf, v);
      }

      nir_def *vtx = vtx_src->ssa;
      val = nir_bcsel(b, nir_ieq_imm(b, vtx, 0), vals[0],
                      nir_bcsel(b, nir_ieq_imm(b, vtx, 1), vals[1], vals[2]));
   }

   if (val->bit_size != load->def.bit_size) {
      assert(load->def.bit_size == 16 && val->bit_size == 32);

      val = nir_convert_to_bit_size(
         b, val, nir_alu_type_get_base_type(nir_intrinsic_dest_type(load)),
         load->def.bit_size);
   }

   return val;
}

static nir_def *
unwrap_bary_copy(nir_def *def)
{
   for (unsigned hop = 0; hop < 16 && def; ++hop) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_alu)
         break;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov && def->num_components == 2 &&
          alu->src[0].src.ssa->num_components == 2 &&
          alu->src[0].swizzle[0] == 0 && alu->src[0].swizzle[1] == 1) {
         def = alu->src[0].src.ssa;
         continue;
      }

      if (alu->op == nir_op_vec2 &&
          alu->src[0].src.ssa == alu->src[1].src.ssa &&
          alu->src[0].src.ssa->num_components == 2 &&
          alu->src[0].swizzle[0] == 0 && alu->src[1].swizzle[0] == 1) {
         def = alu->src[0].src.ssa;
         continue;
      }

      break;
   }

   return def;
}

static nir_def *
clone_load_interpolated(nir_builder *b, nir_intrinsic_instr *orig,
                        nir_def *bary, nir_def *offset)
{
   nir_intrinsic_instr *clone =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &orig->instr));
   clone->src[0] = nir_src_for_ssa(bary);
   clone->src[1] = nir_src_for_ssa(offset);
   nir_builder_instr_insert(b, &clone->instr);
   return &clone->def;
}

static nir_def *
emit_bary_intrinsic(nir_builder *b, nir_intrinsic_op op,
                    enum glsl_interp_mode mode, nir_def *arg)
{
   if (op == nir_intrinsic_load_barycentric_at_offset)
      return nir_load_barycentric_at_offset(b, 32, arg, .interp_mode = mode);
   if (op == nir_intrinsic_load_barycentric_at_sample)
      return nir_load_barycentric_at_sample(b, 32, arg, .interp_mode = mode);
   return nir_load_barycentric(b, op, mode);
}

static bool
resolve_bary_phi(nir_builder *b, nir_intrinsic_instr *load,
                 nir_phi_instr *phi, bool *need_repeat)
{
   struct set *visited = _mesa_pointer_set_create(NULL);
   struct util_dynarray worklist;
   util_dynarray_init(&worklist, NULL);

   _mesa_set_add(visited, phi);
   util_dynarray_append(&worklist, phi);

   unsigned num_leaves = 0;
   bool all_same_bary = true;
   bool same_arg = true;
   nir_intrinsic_op common_op = nir_num_intrinsics;
   enum glsl_interp_mode common_mode = INTERP_MODE_NONE;
   nir_def *common_arg = NULL;

   while (util_dynarray_num_elements(&worklist, nir_phi_instr *) > 0) {
      nir_phi_instr *cur = util_dynarray_pop(&worklist, nir_phi_instr *);
      nir_foreach_phi_src(phi_src, cur) {
         nir_def *s = unwrap_bary_copy(phi_src->src.ssa);
         nir_instr *si = nir_def_instr(s);

         if (si->type == nir_instr_type_undef)
            continue;

         if (si->type == nir_instr_type_phi) {
            nir_phi_instr *sp = nir_instr_as_phi(si);
            if (!_mesa_set_search(visited, sp)) {
               _mesa_set_add(visited, sp);
               util_dynarray_append(&worklist, sp);
            }
            continue;
         }

         num_leaves++;
         nir_intrinsic_instr *bary =
            si->type == nir_instr_type_intrinsic ? nir_instr_as_intrinsic(si)
                                                 : NULL;
         if (!bary || !nir_intrinsic_is_load_barycentric(bary->intrinsic)) {
            all_same_bary = false;
            continue;
         }

         enum glsl_interp_mode mode = nir_intrinsic_has_interp_mode(bary)
                                         ? nir_intrinsic_interp_mode(bary)
                                         : INTERP_MODE_NONE;
         nir_def *arg = nir_intrinsic_infos[bary->intrinsic].num_srcs > 0
                           ? bary->src[0].ssa
                           : NULL;

         if (common_op == nir_num_intrinsics) {
            common_op = bary->intrinsic;
            common_mode = mode;
            common_arg = arg;
         } else {
            if (bary->intrinsic != common_op || mode != common_mode)
               all_same_bary = false;
            if (arg != common_arg)
               same_arg = false;
         }
      }
   }

   util_dynarray_fini(&worklist);
   _mesa_set_destroy(visited, NULL);

   /* All reachable phi edges were undef (or self-cycles). */
   if (num_leaves == 0) {
      b->cursor = nir_before_instr(&load->instr);
      nir_def_replace(&load->def,
                      nir_undef(b, load->def.num_components, load->def.bit_size));
      return true;
   }

   if (all_same_bary && common_op != nir_num_intrinsics) {
      unsigned num_srcs = nir_intrinsic_infos[common_op].num_srcs;
      if (num_srcs == 0) {
         b->cursor = nir_before_instr(&load->instr);
         nir_def *fresh = emit_bary_intrinsic(b, common_op, common_mode, NULL);
         nir_src_rewrite(&load->src[0], fresh);
         return true;
      }

      if (same_arg && common_arg &&
          nir_block_dominates(nir_def_block(common_arg), load->instr.block)) {
         b->cursor = nir_before_instr(&load->instr);
         nir_def *fresh =
            emit_bary_intrinsic(b, common_op, common_mode, common_arg);
         nir_src_rewrite(&load->src[0], fresh);
         return true;
      }

      /* Direct phi of at_offset / at_sample with the same interp_mode: phi
       * their ordinary offset/sample operand and rematerialize the token. */
      bool direct_args_ok = true;
      unsigned arg_comps = 0, arg_bits = 0;
      nir_foreach_phi_src(phi_src, phi) {
         nir_def *s = unwrap_bary_copy(phi_src->src.ssa);
         if (nir_def_is_undef(s))
            continue;
         nir_intrinsic_instr *bi = nir_def_as_intrinsic_or_null(s);
         if (!bi || bi->intrinsic != common_op ||
             nir_intrinsic_interp_mode(bi) != common_mode) {
            direct_args_ok = false;
            break;
         }
         nir_def *arg = bi->src[0].ssa;
         if (!arg_comps) {
            arg_comps = arg->num_components;
            arg_bits = arg->bit_size;
         } else if (arg->num_components != arg_comps ||
                    arg->bit_size != arg_bits) {
            direct_args_ok = false;
            break;
         }
      }

      if (direct_args_ok && arg_comps) {
         nir_phi_instr *arg_phi = nir_phi_instr_create(b->shader);
         nir_def_init(&arg_phi->instr, &arg_phi->def, arg_comps, arg_bits);
         nir_foreach_phi_src(phi_src, phi) {
            nir_def *s = unwrap_bary_copy(phi_src->src.ssa);
            nir_def *arg;
            if (nir_def_is_undef(s)) {
               b->cursor = nir_before_impl(b->impl);
               arg = nir_undef(b, arg_comps, arg_bits);
            } else {
               arg = nir_def_as_intrinsic(s)->src[0].ssa;
            }
            nir_phi_instr_add_src(arg_phi, phi_src->pred, arg);
         }
         nir_instr_insert_before_block(phi->instr.block, &arg_phi->instr);

         b->cursor = nir_before_instr(&load->instr);
         nir_def *fresh =
            emit_bary_intrinsic(b, common_op, common_mode, &arg_phi->def);
         nir_src_rewrite(&load->src[0], fresh);
         return true;
      }
   }

   /* Heterogeneous barycentric phi: evaluate the load in each predecessor and
    * phi the interpolated values instead of the opaque barycentric tokens. */
   bool has_self_edge = false;
   bool offset_const = nir_src_is_const(load->src[1]);
   bool offset_dominates_preds = offset_const;
   if (!offset_const) {
      offset_dominates_preds = true;
      nir_block *off_blk = nir_def_block(load->src[1].ssa);
      nir_foreach_phi_src(phi_src, phi) {
         if (!nir_block_dominates(off_blk, phi_src->pred)) {
            offset_dominates_preds = false;
            break;
         }
      }
   }
   nir_foreach_phi_src(phi_src, phi) {
      if (unwrap_bary_copy(phi_src->src.ssa) == &phi->def)
         has_self_edge = true;
   }

   if (!has_self_edge && offset_dominates_preds) {
      nir_phi_instr *val_phi = nir_phi_instr_create(b->shader);
      nir_def_init(&val_phi->instr, &val_phi->def, load->def.num_components,
                   load->def.bit_size);
      nir_foreach_phi_src(phi_src, phi) {
         b->cursor = nir_after_block_before_jump(phi_src->pred);
         nir_def *s = unwrap_bary_copy(phi_src->src.ssa);
         nir_def *val;
         if (nir_def_is_undef(s)) {
            val = nir_undef(b, load->def.num_components, load->def.bit_size);
         } else {
            nir_def *off =
               offset_const
                  ? nir_imm_intN_t(b, nir_src_as_uint(load->src[1]),
                                   nir_src_bit_size(load->src[1]))
                  : load->src[1].ssa;
            val = clone_load_interpolated(b, load, s, off);
         }
         nir_phi_instr_add_src(val_phi, phi_src->pred, val);
      }
      nir_instr_insert_before_block(phi->instr.block, &val_phi->instr);
      nir_def_replace(&load->def, &val_phi->def);
      *need_repeat = true;
      return true;
   }

   return false;
}

static bool
resolve_bary_scalarized_vec2(nir_builder *b, nir_intrinsic_instr *load,
                             nir_alu_instr *vec, bool *need_repeat)
{
   if (vec->op != nir_op_vec2)
      return false;

   nir_instr *i0 = nir_def_instr(vec->src[0].src.ssa);
   nir_instr *i1 = nir_def_instr(vec->src[1].src.ssa);
   if (i0->type != nir_instr_type_phi || i1->type != nir_instr_type_phi ||
       i0->block != i1->block)
      return false;

   nir_phi_instr *p0 = nir_instr_as_phi(i0);
   nir_phi_instr *p1 = nir_instr_as_phi(i1);

   nir_phi_instr *vec_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&vec_phi->instr, &vec_phi->def, 2, 32);

   bool ok = true;
   nir_foreach_phi_src(s0, p0) {
      nir_phi_src *s1 = nir_phi_get_src_from_block(p1, s0->pred);
      if (!s1) {
         ok = false;
         break;
      }

      nir_scalar c0 = nir_scalar_resolved(s0->src.ssa, 0);
      nir_scalar c1 = nir_scalar_resolved(s1->src.ssa, 0);
      if (nir_def_is_undef(c0.def) && nir_def_is_undef(c1.def)) {
         b->cursor = nir_before_impl(b->impl);
         nir_phi_instr_add_src(vec_phi, s0->pred, nir_undef(b, 2, 32));
      } else if (c0.def == c1.def && c0.comp == 0 && c1.comp == 1 &&
                 c0.def->num_components == 2 && c0.def->bit_size == 32) {
         nir_phi_instr_add_src(vec_phi, s0->pred, c0.def);
      } else {
         ok = false;
         break;
      }
   }

   if (!ok) {
      ralloc_free(vec_phi);
      return false;
   }

   nir_instr_insert_before_block(p0->instr.block, &vec_phi->instr);
   bool resolved = resolve_bary_phi(b, load, vec_phi, need_repeat);
   if (nir_def_is_unused(&vec_phi->def))
      nir_instr_remove(&vec_phi->instr);
   return resolved;
}

static bool
canonicalize_barycentric_src(nir_builder *b, nir_intrinsic_instr *load,
                             bool *need_repeat)
{
   nir_def *src = unwrap_bary_copy(load->src[0].ssa);
   if (src != load->src[0].ssa) {
      nir_src_rewrite(&load->src[0], src);
      nir_intrinsic_instr *bi = nir_def_as_intrinsic_or_null(src);
      if (bi && nir_intrinsic_is_load_barycentric(bi->intrinsic))
         return true;
   }

   nir_instr *si = nir_def_instr(src);
   if (si->type == nir_instr_type_intrinsic &&
       nir_intrinsic_is_load_barycentric(nir_instr_as_intrinsic(si)->intrinsic))
      return false;

   if (si->type == nir_instr_type_undef) {
      b->cursor = nir_before_instr(&load->instr);
      nir_def_replace(&load->def,
                      nir_undef(b, load->def.num_components, load->def.bit_size));
      return true;
   }

   if (si->type == nir_instr_type_phi)
      return resolve_bary_phi(b, load, nir_instr_as_phi(si), need_repeat);

   if (si->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(si);
      if (alu->op == nir_op_vec2)
         return resolve_bary_scalarized_vec2(b, load, alu, need_repeat);

      if (alu->op == nir_op_bcsel &&
          alu->src[1].src.ssa->num_components == 2 &&
          alu->src[2].src.ssa->num_components == 2 &&
          alu->src[1].swizzle[0] == 0 && alu->src[1].swizzle[1] == 1 &&
          alu->src[2].swizzle[0] == 0 && alu->src[2].swizzle[1] == 1) {
         nir_def *arm_t = unwrap_bary_copy(alu->src[1].src.ssa);
         nir_def *arm_e = unwrap_bary_copy(alu->src[2].src.ssa);

         if (nir_def_is_undef(arm_t)) {
            nir_src_rewrite(&load->src[0], arm_e);
            *need_repeat = true;
            return true;
         }
         if (nir_def_is_undef(arm_e) || arm_t == arm_e) {
            nir_src_rewrite(&load->src[0], arm_t);
            *need_repeat = true;
            return true;
         }

         b->cursor = nir_before_instr(&load->instr);
         nir_def *cond =
            nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_def *val_t =
            clone_load_interpolated(b, load, arm_t, load->src[1].ssa);
         nir_def *val_e =
            clone_load_interpolated(b, load, arm_e, load->src[1].ssa);
         nir_def_replace(&load->def, nir_bcsel(b, cond, val_t, val_e));
         *need_repeat = true;
         return true;
      }
   }

   return false;
}

static bool
canonicalize_barycentric_srcs(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      bool impl_progress = false;
      bool dominance_ready = false;
      bool need_repeat = true;
      nir_builder b = nir_builder_create(impl);

      for (unsigned iter = 0; need_repeat && iter < 16; ++iter) {
         need_repeat = false;

         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
               if (load->intrinsic != nir_intrinsic_load_interpolated_input)
                  continue;

               nir_intrinsic_instr *direct = nir_src_as_intrinsic(load->src[0]);
               if (direct && nir_intrinsic_is_load_barycentric(direct->intrinsic))
                  continue;

               if (!dominance_ready) {
                  nir_metadata_require(impl, nir_metadata_dominance);
                  dominance_ready = true;
               }

               impl_progress |=
                  canonicalize_barycentric_src(&b, load, &need_repeat);
            }
         }
      }

      progress |=
         nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static enum glsl_interp_mode
interp_mode_for_load(nir_intrinsic_instr *load)
{
   if (load->intrinsic == nir_intrinsic_load_input)
      return INTERP_MODE_FLAT;

   nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
   assert(bary && nir_intrinsic_has_interp_mode(bary));
   return nir_intrinsic_interp_mode(bary);
}

static bool
needs_lower(const nir_instr *instr, UNUSED const void *_)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);

   if (is_barycentric_coord_intrinsic(load->intrinsic) ||
       is_per_vertex_input_intrinsic(load->intrinsic))
      return true;

   /* at_offset barycentrics need to be lowered */
   if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
      const nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
      return bary &&
             bary->intrinsic == nir_intrinsic_load_barycentric_at_offset;
   }

   /* Flat shading always lowered */
   return (load->intrinsic == nir_intrinsic_load_input);
}

static nir_def *
interpolate_channel(nir_builder *b, nir_intrinsic_instr *load,
                    unsigned channel, bool layer_as_varying)
{
   nir_def *coefficients = nir_load_coefficients_agx(
      b, nir_get_io_offset_src(load)->ssa,
      .component = nir_intrinsic_component(load) + channel,
      .interp_mode = interp_mode_for_load(load),
      .io_semantics = nir_intrinsic_io_semantics(load));

   if (load->intrinsic == nir_intrinsic_load_input) {
      nir_def *flat;

      if (nir_intrinsic_io_semantics(load).location == VARYING_SLOT_LAYER &&
          !layer_as_varying)
         flat = nir_load_layer_id(b);
      else
         flat = interpolate_flat(b, coefficients);

      /* A coefficient register is 32-bit, but storageInputOutput16 permits a
       * logical 16-bit fragment input.  agx_nir_lower_uvs.c widened the value
       * type-correctly before ST_VARY, so narrow it back the same way here.
       * The interpolated path does its own narrowing in agx_compile.c; this is
       * the flat half of the same contract.
       */
      if (flat->bit_size != load->def.bit_size) {
         assert(load->def.bit_size == 16 && flat->bit_size == 32);

         flat = nir_convert_to_bit_size(
            b, flat, nir_alu_type_get_base_type(nir_intrinsic_dest_type(load)),
            load->def.bit_size);
      }

      return flat;
   } else {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
      assert(bary && bary->intrinsic == nir_intrinsic_load_barycentric_at_offset);

      nir_def *interp = interpolate_at_offset(
         b, coefficients, bary->src[0].ssa,
         nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE);

      return nir_f2fN(b, interp, load->def.bit_size);
   }
}

struct lower_options {
   bool layer_as_varying;
   bool clipped_barycentrics;
};

static nir_def *
lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   const struct lower_options *opts = data;

   if (is_barycentric_coord_intrinsic(intr->intrinsic))
      return lower_barycentric_coord(b, intr, opts->clipped_barycentrics);

   /* Each component is loaded separated */
   nir_def *values[NIR_MAX_VEC_COMPONENTS] = {NULL};
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      if (is_per_vertex_input_intrinsic(intr->intrinsic))
         values[i] = lower_per_vertex_channel(b, intr, i);
      else
         values[i] = interpolate_channel(b, intr, i, opts->layer_as_varying);
   }

   return nir_vec(b, values, intr->def.num_components);
}

bool
agx_nir_lower_interpolation(nir_shader *s, bool layer_as_varying,
                            bool clipped_barycentrics)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   bool progress = canonicalize_barycentric_srcs(s);
   struct lower_options opts = {layer_as_varying, clipped_barycentrics};
   progress |= nir_shader_lower_instructions(s, needs_lower, lower, &opts);
   return progress;
}

/* The slots of the PerVertexKHR inputs. */
uint64_t
agx_nir_per_vertex_inputs(nir_shader *s)
{
   uint64_t slots = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_input_vertex)
               continue;

            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            slots |= BITFIELD64_RANGE(sem.location, sem.num_slots);
         }
      }
   }

   return slots;
}
