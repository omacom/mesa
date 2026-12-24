/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for folding 1:1 passthrough layer/viewport-routing geometry
 * shaders into native vertex shaders (hk_nir_try_fold_passthrough_layer_gs
 * and end-to-end hk_compile_shaders / serialization / cmd bind integration).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_fold_passthrough_gs.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "poly/nir/poly_nir.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "vk_graphics_state.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

static unsigned
prim_verts(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
      return 2;
   case MESA_PRIM_TRIANGLES:
      return 3;
   default:
      abort();
   }
}

/* Build a lowered-IO vertex shader outputting POS (vec4), VAR0 (vec2 UV from
 * vertex_id), and VAR1 (scalar slice: either instance-uniform InstanceID +
 * push_const, or vertex-varying VertexID). */
static nir_shader *
build_lowered_vs(bool uniform_layer, bool with_push_const)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fold gs test vs");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *fvid = nir_u2f32(&b, vid);
   nir_def *pos = nir_vec4(&b, fvid, fvid, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});

   nir_def *uv = nir_vec2(&b, fvid, nir_fmul_imm(&b, fvid, 0.5f));
   nir_store_output(&b, uv, nir_imm_int(&b, 0), .base = 1, .write_mask = 0x3,
                    .src_type = nir_type_float32,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1});

   nir_def *slice;
   if (uniform_layer) {
      slice = nir_load_instance_id(&b);
      if (with_push_const) {
         nir_def *pc =
            nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                   .range = 4);
         slice = nir_iadd(&b, slice, pc);
      }
   } else {
      slice = nir_iadd_imm(&b, vid, 3);
   }

   nir_store_output(&b, slice, nir_imm_int(&b, 0), .base = 2, .write_mask = 0x1,
                    .src_type = nir_type_uint32,
                    .io_semantics = {.location = VARYING_SLOT_VAR1,
                                     .num_slots = 1});

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Build a lowered-IO 1:1 passthrough GS copying POS + VAR0 from in[v], and
 * routing LAYER (and optionally VIEWPORT) from in[layer_vtx_mode].VAR1.
 * layer_vtx_mode: -1 means per-vertex `v`; >= 0 means constant vertex index. */
static nir_shader *
build_lowered_gs(enum mesa_prim in_prim, enum mesa_prim out_prim,
                 unsigned verts_out, unsigned invocations,
                 int layer_vtx_mode, bool write_viewport,
                 bool explicit_end_prim, bool forward_var1, bool alu_layer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "fold gs test gs");
   b.shader->info.internal = false;
   b.shader->info.gs.input_primitive = in_prim;
   b.shader->info.gs.output_primitive = out_prim;
   b.shader->info.gs.vertices_in = prim_verts(in_prim);
   b.shader->info.gs.vertices_out = verts_out;
   b.shader->info.gs.invocations = invocations;
   b.shader->info.gs.active_stream_mask = 1;

   const unsigned n = prim_verts(in_prim);
   for (unsigned v = 0; v < n; ++v) {
      nir_def *pos = nir_load_per_vertex_input(
         &b, 4, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0), .base = 0,
         .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_def *uv = nir_load_per_vertex_input(
         &b, 2, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0), .base = 1,
         .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});

      const unsigned lv = layer_vtx_mode < 0 ? v : (unsigned)layer_vtx_mode;
      nir_def *raw_layer = nir_load_per_vertex_input(
         &b, 1, 32, nir_imm_int(&b, lv), nir_imm_int(&b, 0), .base = 2,
         .dest_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});

      nir_def *layer = alu_layer ? nir_iand_imm(&b, raw_layer, 63) : raw_layer;

      nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS,
                                        .num_slots = 1});
      nir_store_output(&b, uv, nir_imm_int(&b, 0), .base = 1, .write_mask = 0x3,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0,
                                        .num_slots = 1});
      if (forward_var1) {
         nir_def *v1 = nir_load_per_vertex_input(
            &b, 1, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0), .base = 2,
            .dest_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
         nir_store_output(&b, v1, nir_imm_int(&b, 0), .base = 2,
                          .write_mask = 0x1, .src_type = nir_type_uint32,
                          .io_semantics = {.location = VARYING_SLOT_VAR1,
                                           .num_slots = 1});
      }
      nir_store_output(&b, layer, nir_imm_int(&b, 0), .base = 3,
                       .write_mask = 0x1, .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      if (write_viewport) {
         nir_def *vp = nir_iadd_imm(&b, nir_ushr_imm(&b, raw_layer, 6), 1);
         nir_store_output(&b, vp, nir_imm_int(&b, 0), .base = 4,
                          .write_mask = 0x1, .src_type = nir_type_uint32,
                          .io_semantics = {.location = VARYING_SLOT_VIEWPORT,
                                           .num_slots = 1});
      }
      nir_emit_vertex(&b, .stream_id = 0);
   }

   if (explicit_end_prim)
      nir_end_primitive(&b, .stream_id = 0);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static bool
nir_writes_slot(const nir_shader *nir, gl_varying_slot slot)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(intr).location == slot)
               return true;
         }
      }
   }
   return false;
}

static void
test_nir_positive_cases(void)
{
   /* 1. Classic WriteToSliceGS: real SPIR-V TRIANGLES->TRIANGLE_STRIP,
    *    instance-uniform VAR1 (InstanceID + push_const) -> VARYING_SLOT_LAYER,
    *    VAR1 dropped. */
   {
      nir_shader *vs = build_lowered_vs(true, true);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        false, true, false, false);
      CHECK(hk_nir_try_fold_passthrough_layer_gs(vs, gs, false));
      CHECK(vs->info.outputs_written ==
            (VARYING_BIT_POS | VARYING_BIT_VAR(0) | VARYING_BIT_LAYER));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_POS));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_VAR0));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_LAYER));
      CHECK(!nir_writes_slot(vs, VARYING_SLOT_VAR1));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 2. LAYER + VIEWPORT together with pure ALU (iand, ushr, iadd), implicit
    *    EndPrimitive, and VAR1 forwarded. */
   {
      nir_shader *vs = build_lowered_vs(true, true);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        true, false, true, true);
      CHECK(hk_nir_try_fold_passthrough_layer_gs(vs, gs, false));
      CHECK(vs->info.outputs_written ==
            (VARYING_BIT_POS | VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1) |
             VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_LAYER));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_VIEWPORT));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 3. POINTS->POINTS, real SPIR-V TRIANGLES->TRIANGLE_STRIP, and synthetic
    *    TRIANGLES->TRIANGLES matching topologies. */
   const struct {
      enum mesa_prim in_prim;
      enum mesa_prim out_prim;
   } prim_pairs[] = {
      {MESA_PRIM_POINTS, MESA_PRIM_POINTS},
      {MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP},
      {MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLES},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(prim_pairs); ++i) {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(prim_pairs[i].in_prim,
                                        prim_pairs[i].out_prim,
                                        prim_verts(prim_pairs[i].in_prim), 1, 0,
                                        true, true, false, false);
      CHECK(hk_nir_try_fold_passthrough_layer_gs(vs, gs, false));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_LAYER));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_VIEWPORT));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 4. Per-vertex layer (in[v].VAR1) folds even under LAST_VERTEX / dynamic
    *    provoking vertex mode because each vertex evaluates its own value. */
   {
      nir_shader *vs = build_lowered_vs(false, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, -1,
                                        false, true, false, false);
      CHECK(hk_nir_try_fold_passthrough_layer_gs(vs, gs, false));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_LAYER));
      CHECK(!nir_writes_slot(vs, VARYING_SLOT_VAR1));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 5. Non-uniform in[0].VAR1 folds when provoking vertex is statically
    *    FIRST_VERTEX. */
   {
      nir_shader *vs = build_lowered_vs(false, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        false, true, false, false);
      CHECK(hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      CHECK(nir_writes_slot(vs, VARYING_SLOT_LAYER));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 6. Varying remapping + component extraction + constant padding:
    *    VS packs (UV.x, UV.y, slice) into VAR0.xyz; GS outputs UV to VAR2.xy,
    *    constant 1.0f to VAR2.z, and in[0].VAR0.z to VARYING_SLOT_LAYER. */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "remap vs");
      vb.shader->info.internal = false;
      nir_def *fvid = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      nir_def *pos = nir_vec4(&vb, fvid, fvid, nir_imm_float(&vb, 0.0f),
                              nir_imm_float(&vb, 1.0f));
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .base = 0,
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS,
                                        .num_slots = 1});
      nir_def *packed = nir_vec3(&vb, fvid, nir_fmul_imm(&vb, fvid, 2.0f),
                                 nir_load_instance_id(&vb));
      nir_store_output(&vb, packed, nir_imm_int(&vb, 0), .base = 1,
                       .write_mask = 0x7, .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_VAR0,
                                        .num_slots = 1});
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_builder gb = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "remap gs");
      gb.shader->info.internal = false;
      gb.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      gb.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      gb.shader->info.gs.vertices_in = 3;
      gb.shader->info.gs.vertices_out = 3;
      gb.shader->info.gs.invocations = 1;
      gb.shader->info.gs.active_stream_mask = 1;

      for (unsigned v = 0; v < 3; ++v) {
         nir_def *gp = nir_load_per_vertex_input(
            &gb, 4, 32, nir_imm_int(&gb, v), nir_imm_int(&gb, 0), .base = 0,
            .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_def *in0 = nir_load_per_vertex_input(
            &gb, 3, 32, nir_imm_int(&gb, v), nir_imm_int(&gb, 0), .base = 1,
            .dest_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         nir_def *in_slice = nir_load_per_vertex_input(
            &gb, 1, 32, nir_imm_int(&gb, 0), nir_imm_int(&gb, 0), .base = 1,
            .component = 2, .dest_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
         nir_def *remapped = nir_vec3(&gb, nir_channel(&gb, in0, 0),
                                      nir_channel(&gb, in0, 1),
                                      nir_imm_float(&gb, 1.0f));
         nir_store_output(&gb, gp, nir_imm_int(&gb, 0), .base = 0,
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_POS,
                                           .num_slots = 1});
         nir_store_output(&gb, remapped, nir_imm_int(&gb, 0), .base = 1,
                          .write_mask = 0x7, .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_VAR2,
                                           .num_slots = 1});
         nir_store_output(&gb, in_slice, nir_imm_int(&gb, 0), .base = 2,
                          .write_mask = 0x1, .src_type = nir_type_uint32,
                          .io_semantics = {.location = VARYING_SLOT_LAYER,
                                           .num_slots = 1});
         nir_emit_vertex(&gb, .stream_id = 0);
      }
      nir_end_primitive(&gb, .stream_id = 0);
      nir_shader_gather_info(gb.shader, gb.impl);

      CHECK(hk_nir_try_fold_passthrough_layer_gs(vb.shader, gb.shader, false));
      CHECK(vb.shader->info.outputs_written ==
            (VARYING_BIT_POS | VARYING_BIT_VAR(2) | VARYING_BIT_LAYER));
      CHECK(!nir_writes_slot(vb.shader, VARYING_SLOT_VAR0));
      CHECK(nir_writes_slot(vb.shader, VARYING_SLOT_VAR2));
      CHECK(nir_writes_slot(vb.shader, VARYING_SLOT_LAYER));
      ralloc_free(vb.shader);
      ralloc_free(gb.shader);
   }
}

static void
test_nir_negative_cases(void)
{
   /* 1. invocations > 1 must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 2, 0,
                                        false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      CHECK(!nir_writes_slot(vs, VARYING_SLOT_LAYER));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 2. Mismatched primitive topologies (POINTS -> TRIANGLE_STRIP,
    *    TRIANGLES -> LINE_STRIP), LINES (excluded for line-stipple safety),
    *    and vertices_out != vertices_in must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_POINTS,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_LINE_STRIP, 3, 1, 0, false,
                                        true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                                        2, 1, 0, false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_LINES, MESA_PRIM_LINES, 2, 1,
                                        0, false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 6, 1, 0,
                                        false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 3. Non-uniform per-vertex layer read via in[0] under LAST_VERTEX / dynamic
    *    provoking vertex (static_first_provoking == false) must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(false, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, false));
      CHECK(!nir_writes_slot(vs, VARYING_SLOT_LAYER));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 4. Non-uniform per-vertex layer read via in[1] must NOT fold even under
    *    static FIRST_VERTEX. */
   {
      nir_shader *vs = build_lowered_vs(false, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 1,
                                        false, true, false, false);
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 5. Conditional emit_vertex (if-branch) must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "cond emit gs");
      b.shader->info.internal = false;
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;

      nir_def *slice = nir_load_per_vertex_input(
         &b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .base = 2,
         .dest_type = nir_type_uint32,
         .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
      nir_push_if(&b, nir_ine_imm(&b, slice, 0));
      {
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .base = 0,
            .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0,
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_POS,
                                           .num_slots = 1});
         nir_store_output(&b, slice, nir_imm_int(&b, 0), .base = 1,
                          .write_mask = 0x1, .src_type = nir_type_uint32,
                          .io_semantics = {.location = VARYING_SLOT_LAYER,
                                           .num_slots = 1});
         nir_emit_vertex(&b, .stream_id = 0);
         nir_end_primitive(&b, .stream_id = 0);
      }
      nir_pop_if(&b, NULL);
      nir_shader_gather_info(b.shader, b.impl);

      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, b.shader, true));
      ralloc_free(vs);
      ralloc_free(b.shader);
   }

   /* 6. Loop in GS must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "loop gs");
      b.shader->info.internal = false;
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;

      nir_push_loop(&b);
      {
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .base = 0,
            .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0,
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_POS,
                                           .num_slots = 1});
         nir_emit_vertex(&b, .stream_id = 0);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_loop(&b, NULL);
      nir_end_primitive(&b, .stream_id = 0);
      nir_shader_gather_info(b.shader, b.impl);

      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, b.shader, true));
      ralloc_free(vs);
      ralloc_free(b.shader);
   }

   /* 7. Side effects (global/SSBO write) in GS must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_POINTS, MESA_PRIM_POINTS, 1,
                                        1, 0, false, true, false, false);
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(gs)));
      nir_store_global(&b, nir_imm_int(&b, 42), nir_imm_int64(&b, 0x10000),
                       .write_mask = 1);
      nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 8. PrimitiveID read or write in GS must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "primid read gs");
      b.shader->info.internal = false;
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;

      nir_def *pos = nir_load_per_vertex_input(
         &b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .base = 0,
         .dest_type = nir_type_float32,
         .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
      nir_def *pid = nir_load_primitive_id(&b);
      nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_POS,
                                        .num_slots = 1});
      nir_store_output(&b, pid, nir_imm_int(&b, 0), .base = 1, .write_mask = 0x1,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
      nir_emit_vertex(&b, .stream_id = 0);
      nir_end_primitive(&b, .stream_id = 0);
      nir_shader_gather_info(b.shader, b.impl);

      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, b.shader, true));
      ralloc_free(vs);
      ralloc_free(b.shader);
   }
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_POINTS, MESA_PRIM_POINTS, 1,
                                        1, 0, false, true, false, false);
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(gs)));
      nir_store_output(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 0), .base = 5,
                       .write_mask = 0x1, .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID,
                                        .num_slots = 1});
      nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }

   /* 9. Vertex position mutation (POS * 2.0) must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "mutate pos gs");
      b.shader->info.internal = false;
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 3;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned v = 0; v < 3; ++v) {
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0), .base = 0,
            .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_def *slice = nir_load_per_vertex_input(
            &b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .base = 2,
            .dest_type = nir_type_uint32,
            .io_semantics = {.location = VARYING_SLOT_VAR1, .num_slots = 1});
         nir_store_output(&b, nir_fmul_imm(&b, pos, 2.0f), nir_imm_int(&b, 0),
                          .base = 0, .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_POS,
                                           .num_slots = 1});
         nir_store_output(&b, slice, nir_imm_int(&b, 0), .base = 1,
                          .write_mask = 0x1, .src_type = nir_type_uint32,
                          .io_semantics = {.location = VARYING_SLOT_LAYER,
                                           .num_slots = 1});
         nir_emit_vertex(&b, .stream_id = 0);
      }
      nir_end_primitive(&b, .stream_id = 0);
      nir_shader_gather_info(b.shader, b.impl);

      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, b.shader, true));
      ralloc_free(vs);
      ralloc_free(b.shader);
   }

   /* 10. Swapped vertex order (in[2 - v]) must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &agx_nir_options, "swap vtx gs");
      b.shader->info.internal = false;
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 3;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned v = 0; v < 3; ++v) {
         nir_def *pos = nir_load_per_vertex_input(
            &b, 4, 32, nir_imm_int(&b, 2 - v), nir_imm_int(&b, 0), .base = 0,
            .dest_type = nir_type_float32,
            .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
         nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0,
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics = {.location = VARYING_SLOT_POS,
                                           .num_slots = 1});
         nir_emit_vertex(&b, .stream_id = 0);
      }
      nir_end_primitive(&b, .stream_id = 0);
      nir_shader_gather_info(b.shader, b.impl);

      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, b.shader, true));
      ralloc_free(vs);
      ralloc_free(b.shader);
   }

   /* 11. Active stream mask != 1 must NOT fold. */
   {
      nir_shader *vs = build_lowered_vs(true, false);
      nir_shader *gs = build_lowered_gs(MESA_PRIM_TRIANGLES,
                                        MESA_PRIM_TRIANGLE_STRIP, 3, 1, 0,
                                        false, true, false, false);
      gs->info.gs.active_stream_mask = 0x3;
      CHECK(!hk_nir_try_fold_passthrough_layer_gs(vs, gs, true));
      ralloc_free(vs);
      ralloc_free(gs);
   }
}

/* End-to-end compile fixture (modeled on test-hk-line-stipple-twins.c). */
struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

   struct hk_instance *instance = f->instance;
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT |
      VK_SHADER_STAGE_FRAGMENT_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.geometryShader = true;
   dev->vk.enabled_features.shaderOutputLayer = true;
   dev->vk.enabled_features.shaderOutputViewportIndex = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   u_rwlock_init(&dev->shader_binary_cache.lock);
}

static void
fixture_fini(struct fixture *f)
{
   hk_shader_binary_cache_finish(f->dev);
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

/* Build pre-lowered (deref-based) VS, GS, FS for hk_compile_shaders. */
static nir_shader *
build_deref_vs(bool uniform_layer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "e2e fold vs");
   b.shader->info.internal = false;

   nir_variable *out_pos = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_variable *out_uv = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec2_type(), "uv");
   out_uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *out_slice = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_uint_type(), "slice");
   out_slice->data.location = VARYING_SLOT_VAR1;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *fvid = nir_u2f32(&b, vid);
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, fvid, fvid, nir_imm_float(&b, 0.0f),
                          nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_store_var(&b, out_uv, nir_vec2(&b, fvid, fvid), 0x3);
   nir_def *slice =
      uniform_layer ? nir_iadd(&b, nir_load_instance_id(&b),
                               nir_load_push_constant(&b, 1, 32,
                                                      nir_imm_int(&b, 0),
                                                      .base = 0, .range = 4))
                    : nir_iadd_imm(&b, vid, 1);
   nir_store_var(&b, out_slice, slice, 0x1);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_deref_gs_mode(bool write_viewport, bool per_vertex_layer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "e2e fold gs");
   b.shader->info.internal = false;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 3, 0),
      "in_pos");
   in_pos->data.location = VARYING_SLOT_POS;
   nir_variable *in_uv = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_array_type(glsl_vec2_type(), 3, 0),
      "in_uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *in_slice = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_array_type(glsl_uint_type(), 3, 0),
      "in_slice");
   in_slice->data.location = VARYING_SLOT_VAR1;

   nir_variable *out_pos = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out_pos");
   out_pos->data.location = VARYING_SLOT_POS;
   nir_variable *out_uv = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec2_type(), "out_uv");
   out_uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *out_layer = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_int_type(), "gl_Layer");
   out_layer->data.location = VARYING_SLOT_LAYER;
   nir_variable *out_vp = NULL;
   if (write_viewport) {
      out_vp = nir_variable_create(b.shader, nir_var_shader_out, glsl_int_type(),
                                   "gl_ViewportIndex");
      out_vp->data.location = VARYING_SLOT_VIEWPORT;
   }

   nir_def *slice0 = nir_load_deref(
      &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, in_slice), 0));

   for (unsigned v = 0; v < 3; ++v) {
      nir_def *p = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, in_pos), v));
      nir_def *u = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, in_uv), v));
      nir_def *slice =
         per_vertex_layer
            ? nir_load_deref(&b, nir_build_deref_array_imm(
                                    &b, nir_build_deref_var(&b, in_slice), v))
            : slice0;
      nir_store_var(&b, out_pos, p, 0xf);
      nir_store_var(&b, out_uv, u, 0x3);
      nir_store_var(&b, out_layer, nir_iand_imm(&b, slice, 63), 0x1);
      if (out_vp)
         nir_store_var(&b, out_vp, nir_ushr_imm(&b, slice, 6), 0x1);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_deref_gs(bool write_viewport)
{
   return build_deref_gs_mode(write_viewport, false);
}

static nir_shader *
build_deref_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "e2e fold fs");
   b.shader->info.internal = false;

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_variable *out_col = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "color");
   out_col->data.location = FRAG_RESULT_DATA0;

   nir_def *uv = nir_load_var(&b, in_uv);
   nir_store_var(&b, out_col,
                 nir_vec4(&b, nir_channel(&b, uv, 0), nir_channel(&b, uv, 1),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_api_shader *
round_trip_shader(struct fixture *f, struct hk_api_shader *shader)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *deser = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &f->dev->vk, &reader, hk_shader_binary_version(f->pdev->dev.chip),
      &f->dev->vk.alloc, &deser);
   blob_finish(&blob);
   CHECK(res == VK_SUCCESS && deser != NULL);
   return container_of(deser, struct hk_api_shader, vk);
}

static void
test_e2e_compile_and_bind(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip);

   struct vk_input_assembly_state ia = {
      .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   struct vk_rasterization_state rs_first = {
      .provoking_vertex = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };
   struct vk_rasterization_state rs_last = {
      .provoking_vertex = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
   };
   struct vk_multisample_state ms = {
      .rasterization_samples = 1,
   };
   struct vk_render_pass_state rp = {
      .color_attachment_count = 1,
      .color_attachment_formats = {VK_FORMAT_R16G16B16A16_SFLOAT},
   };
   struct vk_multiview_state mv = {
      .view_mask = 0,
   };
   struct vk_color_blend_state cb = {
      .attachment_count = 1,
      .attachments = {{.write_mask = 0xf}},
   };
   struct vk_color_attachment_location_state cal = {
      .color_map = {0},
   };
   struct vk_graphics_pipeline_state state = {
      .ia = &ia,
      .rs = &rs_first,
      .ms = &ms,
      .rp = &rp,
      .mv = &mv,
      .cb = &cb,
      .cal = &cal,
   };

   /* Verify state hash distinguishes FIRST_VERTEX vs LAST_VERTEX and
    * TRIANGLE_LIST vs TRIANGLE_STRIP / TRIANGLE_FAN / dynamic topology when
    * VS+GS are compiled together. */
   blake3_hash h_first, h_last, h_strip, h_fan, h_dyn_topo;
   hk_device_shader_ops.hash_state(&f.pdev->vk, &state,
                                   &f.dev->vk.enabled_features,
                                   VK_SHADER_STAGE_VERTEX_BIT |
                                      VK_SHADER_STAGE_GEOMETRY_BIT,
                                   h_first);
   state.rs = &rs_last;
   hk_device_shader_ops.hash_state(&f.pdev->vk, &state,
                                   &f.dev->vk.enabled_features,
                                   VK_SHADER_STAGE_VERTEX_BIT |
                                      VK_SHADER_STAGE_GEOMETRY_BIT,
                                   h_last);
   CHECK(memcmp(h_first, h_last, sizeof(h_first)) != 0);
   state.rs = &rs_first;

   ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   hk_device_shader_ops.hash_state(&f.pdev->vk, &state,
                                   &f.dev->vk.enabled_features,
                                   VK_SHADER_STAGE_VERTEX_BIT |
                                      VK_SHADER_STAGE_GEOMETRY_BIT,
                                   h_strip);
   CHECK(memcmp(h_first, h_strip, sizeof(h_first)) != 0);

   ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   hk_device_shader_ops.hash_state(&f.pdev->vk, &state,
                                   &f.dev->vk.enabled_features,
                                   VK_SHADER_STAGE_VERTEX_BIT |
                                      VK_SHADER_STAGE_GEOMETRY_BIT,
                                   h_fan);
   CHECK(memcmp(h_first, h_fan, sizeof(h_first)) != 0);

   ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   hk_device_shader_ops.hash_state(&f.pdev->vk, &state,
                                   &f.dev->vk.enabled_features,
                                   VK_SHADER_STAGE_VERTEX_BIT |
                                      VK_SHADER_STAGE_GEOMETRY_BIT,
                                   h_dyn_topo);
   CHECK(memcmp(h_first, h_dyn_topo, sizeof(h_first)) != 0);
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);

   /* 1. Positive E2E fold. */
   {
      struct vk_shader_compile_info infos[3] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = build_deref_vs(true),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs(true),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = 0,
            .nir = build_deref_fs(),
            .robustness = &vk_robustness_disabled,
         },
      };
      struct vk_shader *out[3] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 3, infos, &state, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *vs = container_of(out[0], struct hk_api_shader, vk);
      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      struct hk_api_shader *fs = container_of(out[2], struct hk_api_shader, vk);

      CHECK(gs->folded_passthrough_gs);
      for (unsigned v = 0; v < HK_GS_VARIANTS; ++v)
         CHECK(!gs->variants[v].compiled);

      CHECK(vs->variants[HK_VS_VARIANT_HW].compiled);
      CHECK(!vs->variants[HK_VS_VARIANT_SW].compiled);
      CHECK(vs->variants[HK_VS_VARIANT_HW].b.info.outputs & VARYING_BIT_LAYER);
      CHECK(vs->variants[HK_VS_VARIANT_HW].b.info.outputs &
            VARYING_BIT_VIEWPORT);

      /* Serialize/deserialize round-trip (twice to also exercise the device's
       * shader binary cache clone path) preserves folded_passthrough_gs. */
      struct hk_api_shader *gs_rt = round_trip_shader(&f, gs);
      struct hk_api_shader *gs_rt2 = round_trip_shader(&f, gs);
      struct hk_api_shader *vs_rt = round_trip_shader(&f, vs);
      CHECK(gs_rt->folded_passthrough_gs);
      CHECK(gs_rt2->folded_passthrough_gs);
      for (unsigned v = 0; v < HK_GS_VARIANTS; ++v) {
         CHECK(!gs_rt->variants[v].compiled);
         CHECK(!gs_rt2->variants[v].compiled);
      }
      CHECK(vs_rt->variants[HK_VS_VARIANT_HW].compiled);
      CHECK(!vs_rt->variants[HK_VS_VARIANT_SW].compiled);

      /* Binding folded GS sets gfx->folded_gs = true and leaves
       * gfx->shaders[MESA_SHADER_GEOMETRY] == NULL (native VS->FS draw!). */
      struct hk_cmd_buffer cmd;
      memset(&cmd, 0, sizeof(cmd));
      cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      cmd.vk.base.device = &f.dev->vk;
      hk_cmd_bind_graphics_shader(&cmd, MESA_SHADER_VERTEX, vs_rt);
      hk_cmd_bind_graphics_shader(&cmd, MESA_SHADER_GEOMETRY, gs_rt2);
      hk_cmd_bind_graphics_shader(&cmd, MESA_SHADER_FRAGMENT, fs);
      CHECK(cmd.state.gfx.shaders[MESA_SHADER_VERTEX] == vs_rt);
      CHECK(cmd.state.gfx.shaders[MESA_SHADER_GEOMETRY] == NULL);
      CHECK(cmd.state.gfx.folded_gs);

      /* Unbinding GS clears folded_gs. */
      hk_cmd_bind_graphics_shader(&cmd, MESA_SHADER_GEOMETRY, NULL);
      CHECK(!cmd.state.gfx.folded_gs);
      CHECK(cmd.state.gfx.shaders[MESA_SHADER_GEOMETRY] == NULL);

      vk_shader_destroy(&f.dev->vk, &gs_rt2->vk, &f.dev->vk.alloc);
      vk_shader_destroy(&f.dev->vk, &gs_rt->vk, &f.dev->vk.alloc);
      vk_shader_destroy(&f.dev->vk, &vs_rt->vk, &f.dev->vk.alloc);
      for (unsigned i = 0; i < 3; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
   }

   /* 1b. UBO-backed WriteToSliceVS (InstanceID + BaseInstance + UBO.MinZ) with
    *     ROBUST_BUFFER_ACCESS_2 folds even under LAST_VERTEX provoking mode! */
   {
      uint32_t stride = 0, align = 0;
      hk_descriptor_stride_align_for_type(
         f.pdev, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &stride, &align);
      CHECK(stride > 0);
      struct hk_descriptor_set_layout *ubo_layout =
         calloc(1, sizeof(*ubo_layout) + sizeof(ubo_layout->binding[0]));
      CHECK(ubo_layout);
      ubo_layout->descriptor_generation = agx_chip_descriptor_generation(chip);
      ubo_layout->binding_count = 1;
      ubo_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .array_size = 1,
         .stride = stride,
         .offset = 0,
      };
      struct vk_descriptor_set_layout *layouts[1] = {&ubo_layout->vk};

      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "e2e ubo slice vs");
      vb.shader->info.internal = false;
      nir_variable *out_pos = nir_variable_create(
         vb.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;
      nir_variable *out_uv = nir_variable_create(
         vb.shader, nir_var_shader_out, glsl_vec2_type(), "uv");
      out_uv->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_slice = nir_variable_create(
         vb.shader, nir_var_shader_out, glsl_uint_type(), "slice");
      out_slice->data.location = VARYING_SLOT_VAR1;

      nir_def *fvid = nir_u2f32(&vb, nir_load_vertex_id(&vb));
      nir_store_var(&vb, out_pos,
                    nir_vec4(&vb, fvid, fvid, nir_imm_float(&vb, 0.0f),
                             nir_imm_float(&vb, 1.0f)),
                    0xf);
      nir_store_var(&vb, out_uv, nir_vec2(&vb, fvid, fvid), 0x3);
      struct vk_pipeline_robustness_state robust_ubo = vk_robustness_disabled;
      robust_ubo.uniform_buffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
      const struct spirv_to_nir_options spirv_opts =
         hk_device_shader_ops.get_spirv_options(&f.pdev->vk, MESA_SHADER_VERTEX,
                                                &robust_ubo);
      const unsigned ubo_comps =
         nir_address_format_num_components(spirv_opts.ubo_addr_format);

      nir_def *idx = nir_vulkan_resource_index(
         &vb, ubo_comps, 32, nir_imm_int(&vb, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &vb, ubo_comps, 32, idx,
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_deref_instr *ubo_deref =
         nir_build_deref_cast(&vb, desc, nir_var_mem_ubo, glsl_uint_type(), 4);
      nir_def *min_z = nir_load_deref(&vb, ubo_deref);
      nir_def *inst =
         nir_iadd(&vb, nir_load_instance_id(&vb), nir_load_base_instance(&vb));
      nir_store_var(&vb, out_slice, nir_iadd(&vb, inst, min_z), 0x1);
      nir_shader_gather_info(vb.shader, vb.impl);

      state.rs = &rs_last;
      struct vk_shader_compile_info infos[3] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = vb.shader,
            .robustness = &robust_ubo,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs(false),
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = 0,
            .nir = build_deref_fs(),
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
      };
      struct vk_shader *out[3] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 3, infos, &state, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *vs = container_of(out[0], struct hk_api_shader, vk);
      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      CHECK(gs->folded_passthrough_gs);
      CHECK(vs->variants[HK_VS_VARIANT_HW].compiled);
      CHECK(!vs->variants[HK_VS_VARIANT_SW].compiled);
      CHECK(vs->variants[HK_VS_VARIANT_HW].b.info.outputs & VARYING_BIT_LAYER);

      for (unsigned i = 0; i < 3; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
      free(ubo_layout);
      state.rs = &rs_first;
   }

   /* 2. Non-uniform in[0].VAR1 under LAST_VERTEX provoking mode must NOT fold
    *    even in full E2E compilation. */
   state.rs = &rs_last;
   {
      struct vk_shader_compile_info infos[3] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = build_deref_vs(false),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs(false),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = 0,
            .nir = build_deref_fs(),
            .robustness = &vk_robustness_disabled,
         },
      };
      struct vk_shader *out[3] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 3, infos, &state, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      CHECK(!gs->folded_passthrough_gs);
      CHECK(gs->variants[HK_GS_VARIANT_MAIN].compiled);

      for (unsigned i = 0; i < 3; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
   }
   state.rs = &rs_first;

   /* 3. Mode B2 topology gating: non-uniform in[0].VAR1 under static
    *    FIRST_VERTEX must FOLD only for static TRIANGLE_LIST, and must be
    *    REJECTED for TRIANGLE_STRIP, TRIANGLE_FAN, and dynamic topology.
    *    Meanwhile, instance-uniform in[0].VAR1 (Mode B1/C) and per-vertex
    *    in[v].VAR1 (Mode A) still FOLD on TRIANGLE_STRIP and TRIANGLE_FAN. */
   const struct {
      VkPrimitiveTopology topology;
      bool dynamic_topology;
      bool uniform_layer;
      bool per_vertex_layer;
      bool expect_fold;
   } topo_cases[] = {
      /* Mode B2 (non-uniform in[0]): only static TRIANGLE_LIST folds. */
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false, false, false, true},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false, false, false, false},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, false, false, false, false},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true, false, false, false},
      /* Mode B1/C (instance-uniform in[0]): folds across strip & fan. */
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false, true, false, true},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, false, true, false, true},
      /* Mode A (non-uniform per-vertex in[v]): folds across strip & fan. */
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, false, false, true, true},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, false, false, true, true},
   };
   for (unsigned t = 0; t < ARRAY_SIZE(topo_cases); ++t) {
      ia.primitive_topology = topo_cases[t].topology;
      if (topo_cases[t].dynamic_topology)
         BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
      else
         BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);

      struct vk_shader_compile_info infos[3] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = build_deref_vs(topo_cases[t].uniform_layer),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs_mode(false, topo_cases[t].per_vertex_layer),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = 0,
            .nir = build_deref_fs(),
            .robustness = &vk_robustness_disabled,
         },
      };
      struct vk_shader *out[3] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 3, infos, &state, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *vs = container_of(out[0], struct hk_api_shader, vk);
      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      CHECK(gs->folded_passthrough_gs == topo_cases[t].expect_fold);
      if (topo_cases[t].expect_fold) {
         CHECK(vs->variants[HK_VS_VARIANT_HW].compiled);
         CHECK(!vs->variants[HK_VS_VARIANT_SW].compiled);
      } else {
         CHECK(gs->variants[HK_GS_VARIANT_MAIN].compiled);
      }

      for (unsigned i = 0; i < 3; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
   }
   ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);

   /* 4. Unlinked shaders (missing VK_SHADER_CREATE_LINK_STAGE_BIT_EXT) must
    *    NOT fold. */
   {
      struct vk_shader_compile_info infos[2] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = 0,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = build_deref_vs(true),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = 0,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs(false),
            .robustness = &vk_robustness_disabled,
         },
      };
      struct vk_shader *out[2] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 2, infos, NULL, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      CHECK(!gs->folded_passthrough_gs);
      CHECK(gs->variants[HK_GS_VARIANT_MAIN].compiled);

      for (unsigned i = 0; i < 2; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
   }

   /* 5. Multiview pipeline (view_mask != 0) must NOT fold. */
   mv.view_mask = 0x3;
   {
      struct vk_shader_compile_info infos[3] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_GEOMETRY_BIT,
            .nir = build_deref_vs(true),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_GEOMETRY,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nir = build_deref_gs(false),
            .robustness = &vk_robustness_disabled,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .flags = VK_SHADER_CREATE_LINK_STAGE_BIT_EXT,
            .next_stage_mask = 0,
            .nir = build_deref_fs(),
            .robustness = &vk_robustness_disabled,
         },
      };
      struct vk_shader *out[3] = {NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 3, infos, &state, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, out);
      CHECK(res == VK_SUCCESS);

      struct hk_api_shader *gs = container_of(out[1], struct hk_api_shader, vk);
      CHECK(!gs->folded_passthrough_gs);
      CHECK(gs->variants[HK_GS_VARIANT_MAIN].compiled);

      for (unsigned i = 0; i < 3; ++i)
         vk_shader_destroy(&f.dev->vk, out[i], &f.dev->vk.alloc);
   }

   fixture_fini(&f);
}

#ifdef ENABLE_SHADER_CACHE
/* A single in-memory slot, independent of the user's system cache. Return its
 * contents even for the wrong key to exercise rejection of misplaced records.
 */
static struct {
   cache_key key;
   void *data;
   size_t size;
   unsigned gets, puts;
} cache_slot;

void __wrap_disk_cache_compute_key(struct disk_cache *, const void *, size_t,
                                   cache_key);
void *__wrap_disk_cache_get(struct disk_cache *, const cache_key, size_t *);
void __wrap_disk_cache_put(struct disk_cache *, const cache_key, const void *,
                           size_t, struct cache_item_metadata *);

void
__wrap_disk_cache_compute_key(struct disk_cache *cache, const void *data,
                              size_t size, cache_key key)
{
   CHECK(cache == (struct disk_cache *)&cache_slot);
   CHECK(size >= sizeof(cache_key));
   memcpy(key, data, sizeof(cache_key));
}

void *
__wrap_disk_cache_get(struct disk_cache *cache, const cache_key key,
                      size_t *size)
{
   CHECK(cache == (struct disk_cache *)&cache_slot);
   ++cache_slot.gets;
   memcpy(cache_slot.key, key, sizeof(cache_key));
   if (!cache_slot.data)
      return NULL;

   void *copy = malloc(cache_slot.size);
   CHECK(copy);
   *size = cache_slot.size;
   memcpy(copy, cache_slot.data, cache_slot.size);
   return copy;
}

void
__wrap_disk_cache_put(struct disk_cache *cache, const cache_key key,
                      const void *data, size_t size,
                      struct cache_item_metadata *metadata)
{
   CHECK(cache == (struct disk_cache *)&cache_slot);
   CHECK(!memcmp(key, cache_slot.key, sizeof(cache_key)));
   ++cache_slot.puts;
   free(cache_slot.data);
   cache_slot.data = malloc(size);
   CHECK(cache_slot.data);
   memcpy(cache_slot.data, data, size);
   cache_slot.size = size;
}

static void
test_generated_gs_keys(void)
{
   const size_t size = poly_passthrough_gs_key_size(1);
   struct poly_passthrough_gs_key *gs = calloc(1, size);
   uint8_t *first = malloc(1 + size);
   uint8_t *next = malloc(1 + size);
   CHECK(gs && first && next);
   gs->prim = MESA_PRIM_TRIANGLES;
   gs->xfb_info.output_count = 1;
   const size_t n = hk_meta_gs_pack_key(first, HK_META_GS_NATIVE, gs);
   CHECK(n <= size + 1);

   /* Poison only padding between the XFB buffer index and offset. */
   nir_xfb_output_info *out = &gs->xfb_info.outputs[0];
   memset((uint8_t *)out + sizeof(out->buffer), 0xa5,
          offsetof(nir_xfb_output_info, offset) - sizeof(out->buffer));
   CHECK(hk_meta_gs_pack_key(next, HK_META_GS_NATIVE, gs) == n);
   CHECK(!memcmp(first, next, n));

   CHECK(hk_meta_gs_pack_key(next, HK_META_GS_CONSERVATIVE, gs) == n);
   CHECK(memcmp(first, next, n));
   gs->prim = MESA_PRIM_LINES;
   CHECK(hk_meta_gs_pack_key(next, HK_META_GS_NATIVE, gs) == n);
   CHECK(memcmp(first, next, n));
   gs->prim = MESA_PRIM_TRIANGLES;
   out->offset = 4;
   CHECK(hk_meta_gs_pack_key(next, HK_META_GS_NATIVE, gs) == n);
   CHECK(memcmp(first, next, n));
   free(next);
   free(first);
   free(gs);
}

static void
test_generated_gs_cache(void)
{
   struct poly_passthrough_gs_key gs = {
      .prim = MESA_PRIM_TRIANGLES,
      .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0),
   };
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; ++i) {
      gs.output_components[i] = 4;
      gs.output_types[i] = nir_type_uint32;
   }

   /* Each iteration has a fresh device and kernel table. The cache wrapper
    * deliberately hands back the previous entry even when the key changes.
    */
   enum {
      COLD,
      WARM,
      CORRUPT,
      SHORT,
      TRUNCATED,
      TRAILING,
      WRONG_STAGE,
      OTHER_SHADER,
      OTHER_FEATURES,
      CONSERVATIVE,
      CONSERVATIVE_HIT,
      STIPPLE,
      STIPPLE_HIT,
      NO_CACHE,
      DISABLED,
   };
   enum hk_meta_gs_kind kind = HK_META_GS_NATIVE;
   for (unsigned i = COLD; i <= DISABLED; ++i) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17S);
      CHECK(hk_init_internal_shaders(&f.dev->kernels) == VK_SUCCESS);
      if (i != NO_CACHE)
         f.pdev->vk.disk_cache = (struct disk_cache *)&cache_slot;
      CHECK(setenv("MESA_SHADER_CACHE_DISABLE",
                   i == DISABLED ? "true" : "false", 1) == 0);
      f.dev->vk.enabled_features.depthClipControl = i >= OTHER_FEATURES;

      uint8_t *data = cache_slot.data;
      if (i == CORRUPT)
         data[cache_slot.size / 2] ^= 1;
      if (i == SHORT)
         cache_slot.size = 1;
      if (i == TRUNCATED) {
         /* Exercise a short read inside the shader deserializer too. */
         cache_slot.size--;
         const size_t payload = cache_slot.size - sizeof(blake3_hash);
         hk_meta_gs_digest(cache_slot.key, data, payload, data + payload);
      }
      if (i == TRAILING) {
         /* Valid digest, extra byte after the shader: reject after upload. */
         const size_t payload = cache_slot.size - sizeof(blake3_hash);
         data = realloc(data, ++cache_slot.size);
         CHECK(data);
         cache_slot.data = data;
         data[payload] = 0;
         hk_meta_gs_digest(cache_slot.key, data, payload + 1,
                           data + payload + 1);
      }
      if (i == WRONG_STAGE)
         data[0] = MESA_SHADER_COMPUTE;
      if (i == OTHER_SHADER)
         gs.outputs |= VARYING_BIT_VAR(1);
      if (i == CONSERVATIVE)
         kind = HK_META_GS_CONSERVATIVE;
      if (i == STIPPLE) {
         gs.prim = MESA_PRIM_LINES;
         kind = HK_META_GS_LINE_STIPPLE;
      }

      cache_key previous;
      memcpy(previous, cache_slot.key, sizeof(previous));
      cache_slot.gets = cache_slot.puts = 0;
      VkResult result;
      struct hk_api_shader *s = hk_meta_shader(f.dev, kind, &gs, &result);
      CHECK(result == VK_SUCCESS && s && s->is_passthrough);
      CHECK(s->vk.stage == MESA_SHADER_GEOMETRY && !s->folded_passthrough_gs);
      CHECK(hk_meta_shader(f.dev, kind, &gs, &result) == s);
      CHECK(result == VK_SUCCESS);
      const bool hit = i == WARM || i == CONSERVATIVE_HIT || i == STIPPLE_HIT;
      const bool enabled = i != NO_CACHE && i != DISABLED;
      CHECK(cache_slot.gets == enabled);
      CHECK(cache_slot.puts == (!hit && enabled));
      if (i != COLD && enabled) {
         const bool changed = i == OTHER_SHADER || i == OTHER_FEATURES ||
                              i == CONSERVATIVE || i == STIPPLE;
         CHECK((memcmp(previous, cache_slot.key, sizeof(previous)) != 0) ==
               changed);
      }
      if (hit) {
         struct blob blob;
         blob_init(&blob);
         CHECK(s->vk.ops->serialize(&f.dev->vk, &s->vk, &blob));
         CHECK(!blob.out_of_memory);
         CHECK(blob.size + sizeof(blake3_hash) == cache_slot.size);
         CHECK(!memcmp(blob.data, cache_slot.data, blob.size));
         blob_finish(&blob);
      }
      hk_destroy_internal_shaders(f.dev, &f.dev->kernels, false);
      fixture_fini(&f);
   }
   free(cache_slot.data);
   unsetenv("MESA_SHADER_CACHE_DISABLE");
}
#endif

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_nir_positive_cases();
   test_nir_negative_cases();

   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G14G};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i)
      test_e2e_compile_and_bind(chips[i]);

#ifdef ENABLE_SHADER_CACHE
   test_generated_gs_keys();
   test_generated_gs_cache();
#endif

   glsl_type_singleton_decref();
   printf("PASS: hk_fold_passthrough_gs\n");
   return 0;
}
