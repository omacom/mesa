/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_uvs.h"
#include "nir_builder.h"
#include <stdio.h>

/* A vertex shader compiled without its fragment shader writes every varying
 * at a constant placeholder UVS index, including an array it indexes at run
 * time, and linking places each varying in the range of the fragment shader's
 * qualifier. The same holds with the layer written as a varying and its
 * fixed-function copy sent to zero by a root table flag.
 */

static nir_shader *
build_vs(bool known_qualifiers, bool layer)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "uvs");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_float(&b, 1), zero, .write_mask = 1,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   /* VAR1..VAR3, indexed by the vertex ID */
   nir_store_output(&b, nir_imm_vec2(&b, 2, 3),
                    nir_umod_imm(&b, nir_load_vertex_id(&b), 3),
                    .write_mask = 0x3, .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR1,
                                     .num_slots = 3});
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 4);
   if (layer) {
      nir_store_output(&b, nir_load_instance_id(&b), zero, .write_mask = 1,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= VARYING_BIT_LAYER;
   }
   b.shader->info.known_interpolation_qualifiers = known_qualifiers;
   return b.shader;
}

/* NIR_PASS validates the lowered shader in debug builds: every placeholder
 * store must be dominated by its index. */
static bool
check_relocatable(bool layer)
{
   nir_shader *s = build_vs(false, layer);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(s, &layout, layer, true, layer ? 8 : -1);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_copy_prop);

   bool ok = layout.relocatable && layout.components[VARYING_SLOT_VAR0] == 1;
   for (unsigned i = 1; i <= 3; ++i)
      ok &= layout.components[VARYING_SLOT_VAR0 + i] == 2;

   unsigned stores = 0, layer_zero_flags = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            ok &= intr->intrinsic != nir_intrinsic_load_uvs_index_agx;
            if (intr->intrinsic == nir_intrinsic_store_uvs_agx) {
               ok &= nir_src_is_const(intr->src[1]);
               stores++;
            }
            layer_zero_flags +=
               intr->intrinsic == nir_intrinsic_load_global_constant;
         }
      }
   }
   /* Position, VAR0, and both components of each array element, then the
    * layer varying and the packed layer/viewport word. */
   ok &= stores == 4 + 1 + 3 * 2 + (layer ? 2 : 0);
   ok &= layer_zero_flags == layer;
   if (layer) {
      ralloc_free(s);
      return ok;
   }

   /* VAR0 flat and VAR2 noperspective: each moves to its range, after the
    * smooth words, and the map sends its placeholder there. */
   const uint64_t flat = VARYING_BIT_VAR(0), linear = VARYING_BIT_VAR(2);
   struct agx_varyings_vs placeholder, linked;
   uint8_t map[AGX3_UVS_RELOC_MAP_SIZE];
   agx_assign_uvs(&placeholder, &layout, 0, 0);
   agx_assign_uvs(&linked, &layout, flat, linear);
   agx_uvs_relocation_map(&layout, flat, linear, map);
   const unsigned smooth_end = layout.group_offs[UVS_VARYINGS] + 2 + 2;
   ok &= linked.slots[VARYING_SLOT_VAR0] == smooth_end;
   ok &= linked.slots[VARYING_SLOT_VAR2] == smooth_end + 1;
   for (unsigned i = 0; i <= 3; ++i) {
      const unsigned loc = VARYING_SLOT_VAR0 + i;
      for (unsigned c = 0; c < layout.components[loc]; ++c)
         ok &= map[placeholder.slots[loc] + c] == linked.slots[loc] + c;
   }

   ralloc_free(s);
   return ok;
}

/* A shader that knows its fragment shader's qualifiers is not relocated. */
static bool
check_linked(void)
{
   nir_shader *s = build_vs(true, false);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(s, &layout, false, true, -1);
   const bool ok = !layout.relocatable;
   ralloc_free(s);
   return ok;
}

/* Count vector extents before scalarization and check the final group
 * boundaries with one word left for Layer and with no space left. */
static bool
check_full_interface(unsigned tail, bool explicit_layer)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "full");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *vec = nir_imm_vec4(&b, 0, 0, 0, 1);
   nir_store_output(&b, vec, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   for (unsigned i = 0; i < 31; ++i) {
      nir_store_output(&b, vec, zero, .write_mask = i == 30 ? BITFIELD_MASK(tail) : 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0 + i,
                                        .num_slots = 1});
   }
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 31);
   if (explicit_layer) {
      nir_store_output(&b, nir_imm_int(&b, 1), zero, .write_mask = 1,
                       .src_type = nir_type_int32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      b.shader->info.outputs_written |= VARYING_BIT_LAYER;
   }

   const unsigned words = agx_nir_user_words(b.shader);
   bool ok = words == 120 + tail + explicit_layer;
   if (words < 124)
      agx_nir_lower_default_layer(b.shader);
   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, true, false, -1);
   struct agx_varyings_vs linked;
   agx_assign_uvs(&linked, &layout, VARYING_BIT_VAR(1), VARYING_BIT_VAR(2));
   ok &= layout.user_size == 124 && layout.group_offs[UVS_PSIZ] == 128;
   ok &= layout.size == 128 + (tail == 3);
   ok &= !!linked.slots[VARYING_SLOT_LAYER] == (tail == 3);
   ralloc_free(b.shader);
   return ok;
}

/* Constant non-zero slot offsets on a sub-vec4 varying array must fold into
 * io_semantics.location so store_uvs_agx targets the tightly packed UVS slot
 * (not base + offset * 4) in both relocatable and linked modes. */
static bool
check_const_offset_subvec4(bool linked_mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "const-off");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   for (unsigned i = 0; i < 3; ++i) {
      nir_store_output(&b, nir_imm_ivec2(&b, (int)(100 + i * 2), (int)(101 + i * 2)),
                       nir_imm_int(&b, i), .write_mask = 0x3,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0,
                                        .num_slots = 3});
   }
   b.shader->info.outputs_written =
      VARYING_BIT_POS | BITFIELD64_RANGE(VARYING_SLOT_VAR0, 3);
   b.shader->info.known_interpolation_qualifiers = linked_mode;
   b.shader->info.perspective_varyings = BITFIELD64_RANGE(VARYING_SLOT_VAR0, 3);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, !linked_mode, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   struct agx_varyings_vs assigned;
   agx_assign_uvs(&assigned, &layout, 0, 0);

   bool ok = layout.size == 4 + 3 * 2;
   unsigned matched_mask = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (nir_src_is_const(intr->src[0])) {
               const uint32_t val = nir_src_as_uint(intr->src[0]);
               if (val >= 100 && val < 106) {
                  const unsigned elem = (val - 100) / 2;
                  const unsigned comp = (val - 100) % 2;
                  const unsigned expect =
                     assigned.slots[VARYING_SLOT_VAR0 + elem] + comp;
                  ok &= idx == expect;
                  matched_mask |= 1u << (val - 100);
               }
            }
         }
      }
   }
   ok &= matched_mask == 0x3fu;
   ralloc_free(b.shader);
   return ok;
}

/* Writing only element 1 of a varying array yields a single written varying
 * slot (single_vary=true): store_uvs_agx must target group_offs[UVS_VARYINGS]
 * without adding offset * 4 past layout.size. */
static bool
check_const_offset_sparse_single_vary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "sparse");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_ivec2(&b, 200, 201), nir_imm_int(&b, 1),
                    .write_mask = 0x3, .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 3});
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(1);
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.perspective_varyings = VARYING_BIT_VAR(1);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, false, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   bool ok = layout.size == 6 && layout.components[VARYING_SLOT_VAR0] == 0 &&
             layout.components[VARYING_SLOT_VAR1] == 2;
   unsigned matched = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (nir_src_is_const(intr->src[0])) {
               const uint32_t val = nir_src_as_uint(intr->src[0]);
               if (val == 200 || val == 201) {
                  ok &= idx == layout.group_offs[UVS_VARYINGS] + (val - 200);
                  matched |= 1u << (val - 200);
               }
            }
         }
      }
   }
   ok &= matched == 0x3u;
   ralloc_free(b.shader);
   return ok;
}

/* Constant offset=1 on VARYING_SLOT_CLIP_DIST0 resolves to CLIP_DIST1:
 * - when clip_distance_array_size == 4 (cull distance in CLIP_DIST1), no
 *   out-of-bounds UVS_CLIP_DIST store may be emitted past clip_base + 3;
 * - when clip_distance_array_size == 6, clip components 4..5 write clip_base+4..5. */
static bool
check_const_offset_clip_cull(unsigned clip_size)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "clip-off");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});
   nir_store_output(&b, nir_imm_ivec2(&b, 300, 301), nir_imm_int(&b, 1),
                    .write_mask = 0x3, .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_CLIP_DIST0,
                                     .num_slots = 2});
   nir_store_output(&b, nir_imm_int(&b, 400), zero, .write_mask = 0x1,
                    .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});
   b.shader->info.outputs_written =
      VARYING_BIT_POS | VARYING_BIT_CLIP_DIST1 | VARYING_BIT_VAR(0);
   b.shader->info.clip_distance_array_size = clip_size;
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.perspective_varyings =
      VARYING_BIT_CLIP_DIST1 | VARYING_BIT_VAR(0);

   struct agx_unlinked_uvs_layout layout = {0};
   agx_nir_lower_uvs(b.shader, &layout, false, false, -1);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);

   const unsigned clip_base = layout.group_offs[UVS_CLIP_DIST];
   const unsigned vary_base = layout.group_offs[UVS_VARYINGS];
   const unsigned vary_end = vary_base + layout.user_size;
   unsigned clip_hits = 0, vary_300_hits = 0, vary_400_hits = 0;
   bool ok = clip_base == vary_end && clip_base + clip_size == layout.size;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;
            if (!nir_src_is_const(intr->src[1])) {
               ok = false;
               continue;
            }
            const unsigned idx = nir_src_as_uint(intr->src[1]);
            ok &= idx < layout.size;
            if (!nir_src_is_const(intr->src[0]))
               continue;
            const uint32_t val = nir_src_as_uint(intr->src[0]);
            if (val == 300 || val == 301) {
               if (idx >= clip_base && idx < clip_base + clip_size) {
                  ok &= clip_size == 6 && idx == clip_base + 4 + (val - 300);
                  clip_hits |= 1u << (val - 300);
               } else {
                  ok &= idx >= vary_base && idx < vary_end;
                  vary_300_hits++;
               }
            } else if (val == 400) {
               ok &= idx >= vary_base && idx < vary_end;
               vary_400_hits++;
            }
         }
      }
   }
   ok &= vary_300_hits == 2 && vary_400_hits == 1;
   ok &= clip_hits == (clip_size == 6 ? 0x3u : 0u);
   ralloc_free(b.shader);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool ok = true;
   if (!check_relocatable(false)) {
      fprintf(stderr, "relocatable layout: FAIL\n");
      ok = false;
   }
   if (!check_relocatable(true)) {
      fprintf(stderr, "relocatable layout, layer zeroed: FAIL\n");
      ok = false;
   }
   if (!check_linked()) {
      fprintf(stderr, "linked layout: FAIL\n");
      ok = false;
   }
   if (!check_full_interface(3, false) || !check_full_interface(3, true) ||
       !check_full_interface(4, false)) {
      fprintf(stderr, "full vertex interface: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_subvec4(false) || !check_const_offset_subvec4(true)) {
      fprintf(stderr, "const offset sub-vec4 array: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_sparse_single_vary()) {
      fprintf(stderr, "const offset sparse single vary: FAIL\n");
      ok = false;
   }
   if (!check_const_offset_clip_cull(4) || !check_const_offset_clip_cull(6)) {
      fprintf(stderr, "const offset clip/cull distance: FAIL\n");
      ok = false;
   }
   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
