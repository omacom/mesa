/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "hk_fs2cs.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static struct hk_fs2cs_rt_key
make_rt_key(enum hk_fs2cs_rt_base_type base_type, uint8_t fs_loc)
{
   return (struct hk_fs2cs_rt_key){
      .base_type = base_type,
      .clamp_mode = HK_FS2CS_CLAMP_NONE,
      .write_mask = 0xf,
      .fs_loc = fs_loc,
   };
}

/* Build a standard fullscreen triangle/quad VS:
 *   pos = vec4(u * 2 - 1, v * 2 - 1, 0, 1)
 *   VAR0.xy = vec2(u, v)
 */
static nir_shader *
make_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fs2cs_vs");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *u = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *v = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *pos = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, u, 2.0f), -1.0f),
                           nir_fadd_imm(&b, nir_fmul_imm(&b, v, 2.0f), -1.0f),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_io_semantics pos_sem = {
      .location = VARYING_SLOT_POS,
      .num_slots = 1,
   };
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);

   nir_io_semantics uv_sem = {
      .location = VARYING_SLOT_VAR0,
      .num_slots = 1,
   };
   nir_store_output(&b, nir_vec2(&b, u, v), nir_imm_int(&b, 0),
                    .io_semantics = uv_sem, .write_mask = 0x3,
                    .src_type = nir_type_float32);

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_fullscreen_vs");
   return b.shader;
}

/* Build a 2D texture-sampling FS with either affine UV, non-affine UV (uv*uv),
 * or explicit ddx/ddy on affine UV. */
enum test_fs_mode {
   TEST_FS_AFFINE_TEX = 0,
   TEST_FS_NON_AFFINE_TEX,
   TEST_FS_AFFINE_DDX_DDY,
   TEST_FS_UINT_SOLID,
};

static nir_shader *
make_test_fs(enum test_fs_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs_fs");
   nir_def *color;

   if (mode == TEST_FS_UINT_SOLID) {
      color = nir_imm_ivec4(&b, 1, 2, 3, 4);
   } else {
      nir_def *bary =
         nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_io_semantics uv_sem = {
         .location = VARYING_SLOT_VAR0,
         .num_slots = 1,
      };
      nir_def *uv = nir_load_interpolated_input(
         &b, 2, 32, bary, nir_imm_int(&b, 0), .io_semantics = uv_sem,
         .dest_type = nir_type_float32);

      if (mode == TEST_FS_AFFINE_DDX_DDY) {
         nir_def *dx = nir_ddx(&b, uv);
         nir_def *dy = nir_ddy(&b, uv);
         color = nir_vec4(&b, nir_channel(&b, dx, 0), nir_channel(&b, dx, 1),
                          nir_channel(&b, dy, 0), nir_channel(&b, dy, 1));
      } else {
         nir_def *coord =
            (mode == TEST_FS_NON_AFFINE_TEX) ? nir_fmul(&b, uv, uv) : uv;
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[1] = nir_tex_src_for_ssa(
            nir_tex_src_texture_handle,
            nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0));
         tex->src[2] = nir_tex_src_for_ssa(
            nir_tex_src_sampler_handle,
            nir_bindless_sampler_agx(&b, nir_imm_int(&b, 0),
                                     nir_imm_intN_t(&b, 0, 16), .desc_set = 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         color = &tex->def;
      }
   }

   nir_io_semantics out_sem = {
      .location = FRAG_RESULT_DATA0,
      .num_slots = 1,
   };
   nir_store_output(&b, color, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf,
                    .src_type = mode == TEST_FS_UINT_SOLID ? nir_type_uint32
                                                           : nir_type_float32);

   nir_shader_gather_info(b.shader, b.impl);
   nir_validate_shader(b.shader, "make_test_fs");
   return b.shader;
}
