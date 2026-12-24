/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx3_ioto_uniform_program.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/layout/layout.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "compiler/nir/nir_builder.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "util/u_math.h"
#include "hk-fs2cs-test.h"

struct fs2cs_nir_counts {
   unsigned tex_tex;
   unsigned tex_txl;
   unsigned tex_txd;
   unsigned shuffle_xor;
   unsigned load_gid;
   unsigned load_lid_idx;
   unsigned bindless_image_load;
   unsigned bindless_image_store;
   unsigned bindless_image_store_block;
   unsigned store_local_pixel;
   unsigned wg_barriers;
   unsigned load_lid;
   enum pipe_format last_block_store_fmt;
   unsigned store_output;
   unsigned load_interp;
   unsigned load_vid;
   unsigned ddx_ddy;
   unsigned ifs;
   unsigned pbe_desc_set_matches;
   unsigned tex_desc_set_matches;
   unsigned load_non_writeable;
   unsigned fsat_count;
   nir_alu_type last_store_type;
};

static void
analyze_cf_list(struct exec_list *cf_list, unsigned expected_pbe_set,
                struct fs2cs_nir_counts *c)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         c->ifs++;
         analyze_cf_list(&nif->then_list, expected_pbe_set, c);
         analyze_cf_list(&nif->else_list, expected_pbe_set, c);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         analyze_cf_list(&loop->body, expected_pbe_set, c);
      } else if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               if (nir_instr_as_alu(instr)->op == nir_op_fsat)
                  c->fsat_count++;
            } else if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op == nir_texop_tex)
                  c->tex_tex++;
               else if (tex->op == nir_texop_txl)
                  c->tex_txl++;
               else if (tex->op == nir_texop_txd)
                  c->tex_txd++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_shuffle_xor:
                  c->shuffle_xor++;
                  break;
               case nir_intrinsic_load_global_invocation_id:
                  c->load_gid++;
                  break;
               case nir_intrinsic_load_local_invocation_index:
                  c->load_lid_idx++;
                  break;
               case nir_intrinsic_load_local_invocation_id:
                  c->load_lid++;
                  break;
               case nir_intrinsic_store_local_pixel_agx:
                  c->store_local_pixel++;
                  break;
               case nir_intrinsic_bindless_image_store_block_agx:
                  c->bindless_image_store_block++;
                  c->last_block_store_fmt = nir_intrinsic_format(intr);
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->pbe_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_barrier:
                  if (nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP)
                     c->wg_barriers++;
                  break;
               case nir_intrinsic_bindless_image_load:
                  c->bindless_image_load++;
                  if (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE)
                     c->load_non_writeable++;
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->tex_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_bindless_image_store:
                  c->bindless_image_store++;
                  c->last_store_type = nir_intrinsic_src_type(intr);
                  if (intr->src[0].ssa &&
                      nir_def_instr(intr->src[0].ssa)->type ==
                         nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *h =
                        nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
                     if (h->intrinsic == nir_intrinsic_bindless_image_agx &&
                         nir_intrinsic_desc_set(h) == expected_pbe_set)
                        c->pbe_desc_set_matches++;
                  }
                  break;
               case nir_intrinsic_store_output:
                  c->store_output++;
                  break;
               case nir_intrinsic_load_interpolated_input:
                  c->load_interp++;
                  break;
               case nir_intrinsic_load_vertex_id:
                  c->load_vid++;
                  break;
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddy_fine:
               case nir_intrinsic_ddy_coarse:
                  c->ddx_ddy++;
                  break;
               default:
                  break;
               }
            }
         }
      }
   }
}

static struct fs2cs_nir_counts
analyze_cs(nir_shader *cs, unsigned expected_pbe_set)
{
   struct fs2cs_nir_counts c = {0};
   nir_foreach_function_impl(impl, cs)
      analyze_cf_list(&impl->body, expected_pbe_set, &c);
   return c;
}

static nir_if *
find_first_top_if(nir_shader *cs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(cs);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static void
check_vs_eligibility(void)
{
   /* Eligible fullscreen VS. */
   nir_shader *ok = make_fullscreen_vs();
   CHECK(hk_fs2cs_vs_eligible(ok));
   ralloc_free(ok);

   /* Null / wrong stage. */
   CHECK(!hk_fs2cs_vs_eligible(NULL));
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   CHECK(!hk_fs2cs_vs_eligible(fs));
   ralloc_free(fs);

   /* Missing VARYING_BIT_POS. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "no_pos");
      nir_io_semantics sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(b.shader));
      ralloc_free(b.shader);
   }

   /* Forbidden output (layer). */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_io_semantics sem = {.location = VARYING_SLOT_LAYER, .num_slots = 1};
      nir_store_output(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0x1);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }

   /* Side effects (store_global). */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x1000));
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }

   /* Subgroup op in VS. */
   {
      nir_shader *s = make_fullscreen_vs();
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      (void)nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_vs_eligible(s));
      ralloc_free(s);
   }
}

static void
check_fs_eligibility(void)
{
   /* Eligible 2D tex FS. */
   nir_shader *ok = make_test_fs(TEST_FS_AFFINE_TEX);
   CHECK(hk_fs2cs_fs_eligible(ok, NULL));

   /* Shader metadata rejection (input attachments / image writes). */
   struct hk_shader meta = {0};
   meta.info.fs.has_input_attachments = true;
   CHECK(!hk_fs2cs_fs_eligible(ok, &meta));
   meta.info.fs.has_input_attachments = false;
   meta.info.writes_external_memory = true;
   CHECK(!hk_fs2cs_fs_eligible(ok, &meta));
   ralloc_free(ok);

   /* Discard / demote rejected. */
   {
      nir_shader *s = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
      nir_demote(&b);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(s, NULL));
      ralloc_free(s);
   }

   /* Depth write rejected. */
   {
      nir_shader *s = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
      nir_io_semantics sem = {.location = FRAG_RESULT_DEPTH, .num_slots = 1};
      nir_store_output(&b, nir_imm_float(&b, 0.5f), nir_imm_int(&b, 0),
                       .io_semantics = sem, .write_mask = 0x1);
      nir_shader_gather_info(s, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(s, NULL));
      ralloc_free(s);
   }

   /* Cube implicit-LOD texture rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "cube_fs");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
      tex->coord_components = 3;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec3(&b, 0, 0, 1));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Dual-source blend rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "dual_src_fs");
      nir_io_semantics out0 = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_io_semantics out1 = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
         .dual_source_blend_index = 1,
      };
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = out0, .write_mask = 0xf);
      nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1), nir_imm_int(&b, 0),
                       .io_semantics = out1, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* PerVertexKHR explicit vertex input (load_input_vertex) rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "per_vertex_fs");
      nir_io_semantics in_sem = {
         .location = VARYING_SLOT_VAR0,
         .num_slots = 1,
      };
      nir_def *v = nir_load_input_vertex(&b, 4, 32, nir_imm_int(&b, 0),
                                         nir_imm_int(&b, 0),
                                         .io_semantics = in_sem);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, v, nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }

   /* Fragment-only fully_covered / view_index / pixel_coord rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fully_covered_fs");
      nir_def *fc = nir_b2f32(&b, nir_load_fully_covered(&b));
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&b, nir_vec4(&b, fc, fc, fc, fc), nir_imm_int(&b, 0),
                       .io_semantics = out_sem, .write_mask = 0xf);
      nir_shader_gather_info(b.shader, b.impl);
      CHECK(!hk_fs2cs_fs_eligible(b.shader, NULL));
      ralloc_free(b.shader);
   }
}

static void
check_build_1tri_affine_txl_and_unswizzle(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);

   struct hk_fs2cs_key key = {
      .vs_id = 1,
      .fs_id = 2,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .indexed = 0,
      .rt_count = 1,
      .pbe_set = 2,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};

   bool uses_txd = true;
   nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs != NULL);
   CHECK(!uses_txd);
   CHECK(cs->info.stage == MESA_SHADER_COMPUTE);
   CHECK(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8 &&
         cs->info.workgroup_size[2] == 1);

   struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
   CHECK(c.tex_tex == 0);
   CHECK(c.tex_txd == 0);
   CHECK(c.tex_txl == 2); /* fast full_cover branch + slow fallback branch */
   CHECK(c.shuffle_xor == 0);
   CHECK(c.load_gid == 1);
   CHECK(c.bindless_image_store == 2);
   CHECK(c.pbe_desc_set_matches == 2);
   CHECK(c.last_store_type == nir_type_float32);
   CHECK(c.store_output == 0);
   CHECK(c.load_interp == 0);
   CHECK(c.load_vid == 0);
   CHECK(c.ifs >= 3); /* full_cover + fast/slow do_store */

   /* Fast full_cover branch must un-swizzle to global_invocation_id with zero
    * local_invocation_index or shuffle_xor and lower tex to txl. */
   nir_if *fc_if = find_first_top_if(cs);
   CHECK(fc_if != NULL);
   struct fs2cs_nir_counts fast = {0};
   analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
   CHECK(fast.tex_tex == 0);
   CHECK(fast.tex_txd == 0);
   CHECK(fast.tex_txl == 1);
   CHECK(fast.shuffle_xor == 0);
   CHECK(fast.load_gid == 1);
   CHECK(fast.load_lid_idx == 0);
   CHECK(fast.bindless_image_store == 1);
   CHECK(fast.pbe_desc_set_matches == 1);

   ralloc_free(cs);
   ralloc_free(vs);
   ralloc_free(fs);
}

static void
check_build_2tri_strip_fan_and_list(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   nir_shader *fs_uint = make_test_fs(TEST_FS_UINT_SOLID);
   struct agx_robustness vbo_rs = {0};

   /* 2-tri strip (4 verts) and 2-tri fan (4 verts): full_cover fast path gets
    * affine txl while slow path handles partial coverage. */
   const enum hk_fs2cs_topology topos[2] = {
      HK_FS2CS_TOPO_TRI_STRIP,
      HK_FS2CS_TOPO_TRI_FAN,
   };
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_fs2cs_key key = {
         .vs_id = 10 + i,
         .fs_id = 20,
         .num_verts = 4,
         .topology = topos[i],
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 3,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_tex == 0);
      CHECK(c.tex_txl >= 1); /* fast-path full_cover branch */
      CHECK(c.bindless_image_store == 2); /* fast path + slow path */
      CHECK(c.pbe_desc_set_matches == 2);
      CHECK(c.store_output == 0);
      CHECK(c.load_interp == 0);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.tex_txl == 1);
      CHECK(fast.shuffle_xor == 0);
      CHECK(fast.load_gid == 1);
      CHECK(fast.load_lid_idx == 0);
      ralloc_free(cs);
   }

   /* Indexed 2-tri list (6 verts) targeting UINT RT: full_cover is statically
    * false so dead_cf drops the fast branch and keeps the general path. */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 30,
         .fs_id = 31,
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 1,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_uint, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.shuffle_xor == 0);
      CHECK(c.bindless_image_store == 1);
      CHECK(c.pbe_desc_set_matches == 1);
      CHECK(c.last_store_type == nir_type_uint32);
      CHECK(c.store_output == 0);
      ralloc_free(cs);
   }

   ralloc_free(vs);
   ralloc_free(fs_tex);
   ralloc_free(fs_uint);
}

static void
check_build_non_uniform_fallback_and_affine_ddx(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Non-affine texture coordinates (uv * uv) must fall back to txd +
    * shuffle_xor quad derivatives and keep local_invocation_index swizzling. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 40,
         .fs_id = 41,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_tex == 0);
      CHECK(c.tex_txl == 0);
      CHECK(c.tex_txd == 2);
      CHECK(c.shuffle_xor >= 8); /* 2 branches x 2 comps x (ddx + ddy) */
      CHECK(c.load_gid == 0);
      CHECK(c.load_lid_idx >= 1);
      CHECK(c.bindless_image_store == 2);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Explicit ddx/ddy on affine varying must fold analytically without
    * shuffle_xor and un-swizzle the fast branch to global_invocation_id. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_DDX_DDY);
      struct hk_fs2cs_key key = {
         .vs_id = 42,
         .fs_id = 43,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .indexed = 0,
         .rt_count = 1,
         .pbe_set = 2,
         .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.ddx_ddy == 0);
      CHECK(c.shuffle_xor == 0);
      CHECK(c.load_gid == 1);
      CHECK(c.bindless_image_store == 2);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.shuffle_xor == 0);
      CHECK(fast.load_gid == 1);
      CHECK(fast.load_lid_idx == 0);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Invalid inputs return NULL cleanly. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key bad = {.num_verts = 5, .rt_count = 1};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad, vbo_rs, NULL) == NULL);
      struct hk_fs2cs_key bad_rt0 = {.num_verts = 3, .rt_count = 0};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad_rt0, vbo_rs, NULL) == NULL);
      struct hk_fs2cs_key bad_rt5 = {
         .num_verts = 3, .rt_count = HK_FS2CS_MAX_RTS + 1};
      CHECK(hk_nir_build_fs2cs(vs, fs, &bad_rt5, vbo_rs, NULL) == NULL);
      CHECK(hk_nir_build_fs2cs(NULL, fs, &bad, vbo_rs, NULL) == NULL);
      ralloc_free(fs);
   }

   ralloc_free(vs);
}

static void
check_back_face_agx_lowering(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "back_face_fs");
   nir_def *bf = nir_load_back_face_agx(&b, 1);
   nir_def *col = nir_bcsel(&b, bf, nir_imm_vec4(&b, 1, 0, 0, 1),
                            nir_imm_vec4(&b, 0, 1, 0, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&b, col, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   CHECK(hk_fs2cs_fs_eligible(b.shader, NULL));

   struct hk_fs2cs_key key = {
      .vs_id = 50,
      .fs_id = 51,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, b.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               CHECK(op != nir_intrinsic_load_back_face_agx);
               CHECK(op != nir_intrinsic_load_front_face);
            }
         }
      }
   }

   ralloc_free(cs);
   ralloc_free(b.shader);
   ralloc_free(vs);
}

static void
check_2tri_overlap_order_t1_wins(void)
{
   /* Two identical overlapping triangles (k=0..2 and k=3..5): primitive 1 must
    * win over primitive 0 when both cover the pixel. With the inverted
    * (!t0.covered && t1.covered) bug, CSE collapses t0.covered == t1.covered
    * and folds prim_id to constant 0. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "overlap_vs");
   nir_def *vid = nir_umod_imm(&vb, nir_load_vertex_id(&vb), 3);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "prim_id_fs");
   nir_def *pid = nir_load_primitive_id(&fb);
   nir_def *tag = nir_bcsel(&fb, nir_ieq_imm(&fb, pid, 1),
                            nir_imm_int(&fb, 0x1111),
                            nir_imm_int(&fb, 0x2222));
   nir_def *col = nir_vec4(&fb, tag, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                           nir_imm_int(&fb, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 60,
      .fs_id = 61,
      .num_verts = 6,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* With t1 winning overlap (use_t1 = t1.covered), covered pixels select
    * 0x1111 (primitive 1), never 0x2222 (primitive 0). */
   unsigned stores = 0;
   bool saw_prim1 = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_store)
               continue;
            stores++;
            nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
            if (nir_scalar_is_alu(ch0) &&
                nir_scalar_alu_op(ch0) == nir_op_bcsel) {
               nir_scalar tval = nir_scalar_chase_alu_src(ch0, 1);
               CHECK(!nir_scalar_is_const(tval) ||
                     nir_scalar_as_uint(tval) == 0x1111);
               if (nir_scalar_is_const(tval) &&
                   nir_scalar_as_uint(tval) == 0x1111)
                  saw_prim1 = true;
               else if (nir_scalar_is_alu(tval) &&
                        nir_scalar_alu_op(tval) == nir_op_bcsel) {
                  nir_scalar inner = nir_scalar_chase_alu_src(tval, 1);
                  if (nir_scalar_is_const(inner) &&
                      nir_scalar_as_uint(inner) == 0x1111)
                     saw_prim1 = true;
               }
            }
         }
      }
   }
   CHECK(stores == 1);
   CHECK(saw_prim1);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_varying_primitive_id_strip(void)
{
   /* Vulkan SPIR-V -> NIR delivers fragment gl_PrimitiveID as load_input at
    * VARYING_SLOT_PRIMITIVE_ID before backend lowering. On a 4-vertex
    * fullscreen TRIANGLE_STRIP (two triangles, prim 0 and prim 1), FS2CS must:
    *  1. route VARYING_SLOT_PRIMITIVE_ID to fs_prim_id (not an unwritten VS
    *     varying that folds to 0), and
    *  2. skip the convex-quad single-tri fast path (which hardcodes prim_id=0).
    */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "quad_strip_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *x = nir_bcsel(&vb, nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 1), 0),
                          nir_imm_float(&vb, 1.0f), nir_imm_float(&vb, -1.0f));
   nir_def *y = nir_bcsel(&vb, nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 2), 0),
                          nir_imm_float(&vb, 1.0f), nir_imm_float(&vb, -1.0f));
   nir_def *pos =
      nir_vec4(&vb, x, y, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "varying_prim_id_fs");
   nir_io_semantics pid_sem = {
      .location = VARYING_SLOT_PRIMITIVE_ID,
      .num_slots = 1,
   };
   nir_def *pid = nir_load_input(&fb, 1, 32, nir_imm_int(&fb, 0),
                                 .io_semantics = pid_sem,
                                 .dest_type = nir_type_uint32);
   nir_def *tag = nir_bcsel(&fb, nir_ieq_imm(&fb, pid, 1),
                            nir_imm_int(&fb, 0x3333),
                            nir_imm_int(&fb, 0x4444));
   nir_def *col = nir_vec4(&fb, tag, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                           nir_imm_int(&fb, 1));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   CHECK(hk_fs2cs_vs_eligible(vb.shader));
   CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

   struct hk_fs2cs_key key = {
      .vs_id = 62,
      .fs_id = 63,
      .num_verts = 4,
      .topology = HK_FS2CS_TOPO_TRI_STRIP,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_UINT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* Must emit a non-constant selection reaching 0x3333 (prim 1) and must NOT
    * take the convex-quad fast path (which emits a second store with prim=0). */
   unsigned stores = 0;
   bool saw_prim1_tag = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_load_const) {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               for (unsigned c = 0; c < lc->def.num_components; ++c) {
                  if (lc->def.bit_size == 32 && lc->value[c].u32 == 0x3333)
                     saw_prim1_tag = true;
               }
            }
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_bindless_image_store) {
               stores++;
            }
         }
      }
   }
   CHECK(stores == 1);
   CHECK(saw_prim1_tag);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_flat_f16_varying_narrowing(void)
{
   /* VS loads dynamic f16 and u16 from a global constant address so they cannot
    * constant-fold away, then stores them to VAR0 (f16) and VAR1 (u16). */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "flat16_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);

   nir_def *dyn_addr = nir_iadd_imm(&vb, nir_load_root_agx(&vb), 64);
   nir_def *f16_in = nir_load_global_constant(&vb, 1, 16, dyn_addr, .align_mul = 2);
   nir_def *u16_in =
      nir_load_global_constant(&vb, 1, 16, nir_iadd_imm(&vb, dyn_addr, 2),
                               .align_mul = 2);
   nir_io_semantics var0 = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
   nir_io_semantics var1 = {.location = VARYING_SLOT_VAR1, .num_slots = 1};
   nir_store_output(&vb, f16_in, nir_imm_int(&vb, 0), .io_semantics = var0,
                    .write_mask = 0x1, .src_type = nir_type_float16);
   nir_store_output(&vb, u16_in, nir_imm_int(&vb, 0), .io_semantics = var1,
                    .write_mask = 0x1, .src_type = nir_type_uint16);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "flat16_fs");
   nir_def *f16 = nir_load_input(&fb, 1, 16, nir_imm_int(&fb, 0),
                                 .io_semantics = var0,
                                 .dest_type = nir_type_float16);
   nir_def *u16 = nir_load_input(&fb, 1, 16, nir_imm_int(&fb, 0),
                                 .io_semantics = var1,
                                 .dest_type = nir_type_uint16);
   nir_def *col = nir_vec4(&fb, nir_f2f32(&fb, f16), nir_u2f32(&fb, u16),
                           nir_imm_float(&fb, 0.0f), nir_imm_float(&fb, 1.0f));
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 70,
      .fs_id = 71,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   /* Verify the flat float16 path does NOT use u2u16 on the float16 value
    * (f2f32(f2f16(f2f32(f16_in))) may fold to f2f32(f16_in) via algebraic opt,
    * whereas the broken path kept u2u16(f2f32(f16_in))). */
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_u2u16) {
               nir_instr *src_instr = nir_def_instr(alu->src[0].src.ssa);
               if (src_instr->type == nir_instr_type_alu)
                  CHECK(nir_instr_as_alu(src_instr)->op != nir_op_f2f32);
            }
         }
      }
   }

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static void
check_frag_coord_center(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragcoord_center_fs");
   nir_def *fc = nir_load_frag_coord(&fb);
   nir_def *x = nir_channel(&fb, fc, 0), *y = nir_channel(&fb, fc, 1);
   nir_def *color = nir_vec4(&fb, x, y, nir_ddx(&fb, x), nir_ddy(&fb, y));
   nir_io_semantics sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, color, nir_imm_int(&fb, 0), .io_semantics = sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   /* Match the single-sample fragment program retained for FS2CS. */
   nir_lower_wpos_center(fb.shader);
   agx_nir_lower_sample_intrinsics(fb.shader, false);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   unsigned stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(cs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_bindless_image_store)
            continue;

         /* Both paths must write (pixel.xy + 0.5, 1, 1). On the general
          * path take the covered value, ignoring the clear color.
          */
         for (unsigned i = 0; i < 4; ++i) {
            nir_scalar s = nir_scalar_resolved(intr->src[3].ssa, i);
            if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel)
               s = nir_scalar_chase_alu_src(s, 1);
            if (i >= 2) {
               CHECK(nir_scalar_is_const(s) && nir_scalar_as_float(s) == 1.0);
               continue;
            }
            CHECK(nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fadd);
            nir_scalar a = nir_scalar_chase_alu_src(s, 0);
            unsigned c = nir_scalar_is_const(a) ? 0 : 1;
            nir_scalar offset = nir_scalar_chase_alu_src(s, c);
            nir_scalar xy = nir_scalar_chase_alu_src(s, 1 - c);
            CHECK(nir_scalar_is_const(offset) &&
                  nir_scalar_as_float(offset) == 0.5);
            CHECK(nir_scalar_is_alu(xy) &&
                  nir_scalar_alu_op(xy) == nir_op_i2f32);
            CHECK(nir_scalar_equal(nir_scalar_chase_alu_src(xy, 0),
                                   nir_scalar_resolved(intr->src[1].ssa, i)));
         }
         stores++;
      }
   }
   CHECK(stores == 2);
   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_depth_clamp_and_clip_separation(void)
{
   /* Use z_ndc = 2.0 (outside [0, 1] and [-1, 1]) so depth clipping depends on
    * HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE while z_frag clamping independently
    * depends on HK_FS2CS_FLAG_DEPTH_CLAMP. */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "z2_vs");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *u = nir_u2f32(&vb, nir_ishl_imm(&vb, nir_iand_imm(&vb, vid, 1), 1));
   nir_def *v = nir_u2f32(&vb, nir_iand_imm(&vb, vid, 2));
   nir_def *pos = nir_vec4(&vb, nir_fadd_imm(&vb, nir_fmul_imm(&vb, u, 2.0f), -1.0f),
                           nir_fadd_imm(&vb, nir_fmul_imm(&vb, v, 2.0f), -1.0f),
                           nir_imm_float(&vb, 2.0f), nir_imm_float(&vb, 1.0f));
   nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(vb.shader, vb.impl);
   nir_shader *vs = vb.shader;
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fragcoord_fs");
   nir_def *fc = nir_load_frag_coord(&fb);
   nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
   nir_store_output(&fb, fc, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .vs_id = 80,
      .fs_id = 81,
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = { make_rt_key(HK_FS2CS_RT_FLOAT, 0) },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);

   bool saw_clamp_flag = false;
   bool saw_clip_disable_flag = false;
   bool saw_fmin = false;
   bool saw_fmax = false;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iand) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_is_const(alu->src[i].src)) {
                     uint64_t v = nir_src_as_uint(alu->src[i].src);
                     if (v == HK_FS2CS_FLAG_DEPTH_CLAMP)
                        saw_clamp_flag = true;
                     if (v == HK_FS2CS_FLAG_DEPTH_CLIP_DISABLE)
                        saw_clip_disable_flag = true;
                  }
               }
            } else if (alu->op == nir_op_fmin) {
               saw_fmin = true;
            } else if (alu->op == nir_op_fmax) {
               saw_fmax = true;
            }
         }
      }
   }
   CHECK(saw_clamp_flag);
   CHECK(saw_clip_disable_flag);
   CHECK(saw_fmin && saw_fmax);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_mrt_and_color_map_remapping(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* 4-RT MRT with mixed FLOAT/UINT/SINT types and distinct PBE descriptor
    * offsets (0, 32, 64, 96). */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt4_fs");
      for (unsigned rt = 0; rt < 4; ++rt) {
         nir_io_semantics sem = {
            .location = FRAG_RESULT_DATA0 + rt,
            .num_slots = 1,
         };
         nir_def *v =
            rt == 1 ? nir_imm_ivec4(&fb, 10, 20, 30, 40)
            : rt == 2 ? nir_imm_ivec4(&fb, -1, -2, -3, -4)
                      : nir_imm_vec4(&fb, 0.25f * (rt + 1), 0.5f, 0.75f, 1.0f);
         nir_alu_type st =
            rt == 1 ? nir_type_uint32
            : rt == 2 ? nir_type_int32
                      : nir_type_float32;
         nir_store_output(&fb, v, nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = st);
      }
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_fs2cs_key key = {
         .vs_id = 90,
         .fs_id = 91,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 4,
         .pbe_set = 2,
         .rts = {
            make_rt_key(HK_FS2CS_RT_FLOAT, 0),
            make_rt_key(HK_FS2CS_RT_UINT, 1),
            make_rt_key(HK_FS2CS_RT_SINT, 2),
            make_rt_key(HK_FS2CS_RT_FLOAT, 3),
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      CHECK(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8);
      CHECK(cs->info.num_images == 4);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_store == 4);
      CHECK(fast.pbe_desc_set_matches == 4);
      CHECK(fast.bindless_image_load == 0);
      CHECK(fast.wg_barriers == 0);

      /* Check distinct PBE descriptor offsets 0, 32, 64, 96 and per-RT types. */
      uint32_t seen_off_mask = 0;
      nir_alu_type rt_types[4] = {0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               CHECK(nir_src_is_const(h->src[0]));
               unsigned off = nir_src_as_uint(h->src[0]);
               CHECK(off % sizeof(struct hk_native_pbe_descriptor) == 0);
               unsigned idx = off / sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 4);
               seen_off_mask |= BITFIELD_BIT(idx);
               rt_types[idx] = nir_intrinsic_src_type(intr);
            }
         }
      }
      CHECK(seen_off_mask == 0xf);
      CHECK(rt_types[0] == nir_type_float32);
      CHECK(rt_types[1] == nir_type_uint32);
      CHECK(rt_types[2] == nir_type_int32);
      CHECK(rt_types[3] == nir_type_float32);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* 2-RT MRT with swapped color_map (att 0 <- DATA1, att 1 <- DATA0) and
    * FRAG_RESULT_COLOR broadcast check. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_remap_fs");
      nir_io_semantics sem0 = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
      nir_io_semantics sem1 = {.location = FRAG_RESULT_DATA1, .num_slots = 1};
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xAAAA, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem0,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xBBBB, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem1,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 92,
         .fs_id = 93,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .pbe_set = 1,
         .rts = {
            make_rt_key(HK_FS2CS_RT_UINT, 1), /* att 0 reads DATA1 (0xBBBB) */
            make_rt_key(HK_FS2CS_RT_UINT, 0), /* att 1 reads DATA0 (0xAAAA) */
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      uint32_t rt_val[2] = {0, 0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               unsigned idx =
                  nir_src_as_uint(h->src[0]) /
                  sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 2);
               nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
               CHECK(nir_scalar_is_const(ch0));
               rt_val[idx] = nir_scalar_as_uint(ch0);
            }
         }
      }
      CHECK(rt_val[0] == 0xBBBB);
      CHECK(rt_val[1] == 0xAAAA);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* 2-RT MRT FRAG_RESULT_COLOR broadcast: both RT0 and RT1 must receive the
    * broadcast color regardless of fs_loc mapping. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_bcast_fs");
      nir_io_semantics sem = {.location = FRAG_RESULT_COLOR, .num_slots = 1};
      nir_store_output(&fb, nir_imm_ivec4(&fb, 0xCAFE, 0, 0, 1),
                       nir_imm_int(&fb, 0), .io_semantics = sem,
                       .write_mask = 0xf, .src_type = nir_type_uint32);
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_fs2cs_key key = {
         .vs_id = 94,
         .fs_id = 95,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 2,
         .pbe_set = 1,
         .rts = {
            make_rt_key(HK_FS2CS_RT_UINT, 0),
            make_rt_key(HK_FS2CS_RT_UINT, 1),
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      uint32_t rt_val[2] = {0, 0};
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type != nir_cf_node_if)
            continue;
         nir_if *st_if = nir_cf_node_as_if(n);
         foreach_list_typed(nir_cf_node, bn, node, &st_if->then_list) {
            if (bn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(bn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               nir_intrinsic_instr *h =
                  nir_instr_as_intrinsic(nir_def_instr(intr->src[0].ssa));
               unsigned idx =
                  nir_src_as_uint(h->src[0]) /
                  sizeof(struct hk_native_pbe_descriptor);
               CHECK(idx < 2);
               nir_scalar ch0 = nir_scalar_resolved(intr->src[3].ssa, 0);
               CHECK(nir_scalar_is_const(ch0));
               rt_val[idx] = nir_scalar_as_uint(ch0);
            }
         }
      }
      CHECK(rt_val[0] == 0xCAFE);
      CHECK(rt_val[1] == 0xCAFE);

      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* FS writing only FRAG_RESULT_DATA1 is eligible for MRT; FS writing only
    * FRAG_RESULT_DATA4 (beyond HK_FS2CS_MAX_RTS) is rejected. */
   {
      nir_builder b1 = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "data1_only_fs");
      nir_io_semantics sem1 = {.location = FRAG_RESULT_DATA1, .num_slots = 1};
      nir_store_output(&b1, nir_imm_vec4(&b1, 1, 0, 0, 1), nir_imm_int(&b1, 0),
                       .io_semantics = sem1, .write_mask = 0xf);
      nir_shader_gather_info(b1.shader, b1.impl);
      CHECK(hk_fs2cs_fs_eligible(b1.shader, NULL));
      ralloc_free(b1.shader);

      nir_builder b4 = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "data4_only_fs");
      nir_io_semantics sem4 = {.location = FRAG_RESULT_DATA4, .num_slots = 1};
      nir_store_output(&b4, nir_imm_vec4(&b4, 1, 0, 0, 1), nir_imm_int(&b4, 0),
                       .io_semantics = sem4, .write_mask = 0xf);
      nir_shader_gather_info(b4.shader, b4.impl);
      CHECK(!hk_fs2cs_fs_eligible(b4.shader, NULL));
      ralloc_free(b4.shader);
   }

   ralloc_free(vs);
}

static void
check_blend_and_partial_writemask(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* 1-RT alpha blend on UNORM:
    * - 16x16 workgroup
    * - 1 bindless_image_load per branch at offset 1 * sizeof(pbe) with
    *   access == 0 (never ACCESS_NON_WRITEABLE)
    * - workgroup execution barrier strictly before bindless_image_store
    * - UNORM fsat clamping on src, dst, blend_constants, and output */
   {
      struct hk_fs2cs_key key = {
         .vs_id = 100,
         .fs_id = 101,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_CONSTANT_COLOR,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
            },
         },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      CHECK(cs->info.workgroup_size[0] == 16 && cs->info.workgroup_size[1] == 16);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_load == 1);
      CHECK(fast.tex_desc_set_matches == 1);
      CHECK(fast.load_non_writeable == 0);
      CHECK(fast.wg_barriers == 1);
      CHECK(fast.bindless_image_store == 1);
      CHECK(fast.pbe_desc_set_matches == 1);
      /* src, dst, blend_constants, and final output all clamped via fsat. */
      CHECK(fast.fsat_count >= 4);

      /* Verify load < barrier < store ordering in fast branch. */
      int phase = 0;
      foreach_list_typed(nir_cf_node, n, node, &fc_if->then_list) {
         if (n->type == nir_cf_node_if) {
            struct fs2cs_nir_counts sub = {0};
            analyze_cf_list(&nir_cf_node_as_if(n)->then_list, key.pbe_set, &sub);
            if (sub.bindless_image_load) {
               CHECK(phase == 0);
               phase = 1;
            }
            if (sub.bindless_image_store) {
               CHECK(phase == 2);
               phase = 3;
            }
         } else if (n->type == nir_cf_node_block) {
            nir_foreach_instr(instr, nir_cf_node_as_block(n)) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_barrier) {
                  CHECK(phase == 1);
                  phase = 2;
               }
            }
         }
      }
      CHECK(phase == 3);
      ralloc_free(cs);
   }

   /* Exercise all 5 blend ops + SNORM clamping + SRC_ALPHA_SATURATE. */
   const VkBlendOp ops[5] = {
      VK_BLEND_OP_ADD,
      VK_BLEND_OP_SUBTRACT,
      VK_BLEND_OP_REVERSE_SUBTRACT,
      VK_BLEND_OP_MIN,
      VK_BLEND_OP_MAX,
   };
   for (unsigned i = 0; i < 5; ++i) {
      struct hk_fs2cs_key key = {
         .vs_id = 110 + i,
         .fs_id = 115,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_SNORM,
               .write_mask = 0x7,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = (uint8_t)ops[i],
               .alpha_op = (uint8_t)ops[i],
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
               .dst_color = VK_BLEND_FACTOR_DST_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs_tex, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      CHECK(cs->info.workgroup_size[0] == 16 && cs->info.workgroup_size[1] == 16);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_load == 2);
      CHECK(c.wg_barriers == 2);
      CHECK(c.bindless_image_store == 2);
      ralloc_free(cs);
   }

   /* 3-RT MRT mixed pass:
    * - RT0: partial write_mask = 0x7, unblended -> reads dst (offset 3 * 32)
    * - RT1: full write_mask = 0xf, unblended (e.g. non-partial alpha-less RT)
    *        -> MUST NOT read dst!
    * - RT2: write_mask = 0x0 -> MUST NOT read dst! Only clear-gated store! */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_mixed_mask_fs");
      for (unsigned rt = 0; rt < 3; ++rt) {
         nir_io_semantics sem = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1};
         nir_store_output(&fb, nir_imm_vec4(&fb, 0.2f, 0.4f, 0.6f, 0.8f),
                          nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = nir_type_float32);
      }
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 120,
         .fs_id = 121,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 3,
         .needs_dst_read = 1,
         .pbe_set = 1,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x7,
               .fs_loc = 0,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 1,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x0,
               .fs_loc = 2,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);

      nir_if *fc_if = find_first_top_if(cs);
      CHECK(fc_if != NULL);
      struct fs2cs_nir_counts fast = {0};
      analyze_cf_list(&fc_if->then_list, key.pbe_set, &fast);
      CHECK(fast.bindless_image_load == 1); /* ONLY RT0 reads dst! */
      CHECK(fast.wg_barriers == 1);
      CHECK(fast.bindless_image_store == 3);
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   ralloc_free(fs_tex);
   ralloc_free(vs);
}

static void
check_clear_color_normalization(void)
{
   const uint32_t raw_f[4] = {fui(0.25f), fui(0.5f), fui(0.75f), fui(0.0f)};
   uint32_t out[4];

   /* Full RGBA / BGRA formats keep all 4 channels verbatim. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8A8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == raw_f[3]);
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_B8G8R8A8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == raw_f[3]);

   /* Alpha-less float/norm formats force missing alpha to 1.0f so LOAD_OP_CLEAR
    * + DST_ALPHA / ONE_MINUS_DST_ALPHA / SRC_ALPHA_SATURATE matches txf. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8X8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == fui(1.0f));
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R11G11B10_FLOAT, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == raw_f[2] &&
         out[3] == fui(1.0f));

   /* 1- and 2-channel formats zero missing RGB channels and set alpha to 1.0f. */
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8_UNORM, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == 0u && out[2] == 0u &&
         out[3] == fui(1.0f));
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R16G16_FLOAT, raw_f, out);
   CHECK(out[0] == raw_f[0] && out[1] == raw_f[1] && out[2] == 0u &&
         out[3] == fui(1.0f));

   /* Pure integer formats normalize missing channels to 0u / 1u. */
   const uint32_t raw_u[4] = {7u, 9u, 11u, 0u};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8_UINT, raw_u, out);
   CHECK(out[0] == 7u && out[1] == 0u && out[2] == 0u && out[3] == 1u);

   /* Unsigned float (R11G11B10_FLOAT) clamps negative/NaN channels to 0.0f
    * while preserving positive values > 1.0f and forcing alpha to 1.0f. */
   const uint32_t raw_uf[4] = {fui(-1.0f), fui(NAN), fui(3.5f), fui(0.0f)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R11G11B10_FLOAT, raw_uf, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 0.0f && uif(out[2]) == 3.5f &&
         uif(out[3]) == 1.0f);

   /* UNORM/sRGB clamp to [0, 1] in linear space; SNORM clamps to [-1, 1];
    * NaN clamps to 0.0f. */
   const uint32_t raw_oob[4] = {fui(-2.0f), fui(2.0f), fui(0.5f), fui(NAN)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_B8G8R8X8_SRGB, raw_oob, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 1.0f && uif(out[2]) == 0.5f &&
         uif(out[3]) == 1.0f);
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_R8G8B8A8_SNORM, raw_oob, out);
   CHECK(uif(out[0]) == -1.0f && uif(out[1]) == 1.0f && uif(out[2]) == 0.5f &&
         uif(out[3]) == 0.0f);

   /* A8_UNORM zeros missing RGB and clamps alpha to [0, 1]. */
   const uint32_t raw_a8[4] = {fui(1.0f), fui(1.0f), fui(1.0f), fui(1.5f)};
   hk_fs2cs_normalize_clear_color(PIPE_FORMAT_A8_UNORM, raw_a8, out);
   CHECK(uif(out[0]) == 0.0f && uif(out[1]) == 0.0f && uif(out[2]) == 0.0f &&
         uif(out[3]) == 1.0f);
}

static void
verify_m5_indexed_dst_loads(nir_shader *cs, unsigned pbe_set, unsigned rt_count,
                            uint32_t expected_rt_mask)
{
   CHECK(agx_nir_lower_g17g_indexed_reads(cs));
   NIR_PASS(_, cs, nir_opt_constant_folding);
   NIR_PASS(_, cs, nir_opt_copy_prop);
   nir_validate_shader(cs, "fs2cs_m5_indexed_reads");

   const size_t upload_B =
      offsetof(struct hk_fs2cs_desc_table, tex_heap[rt_count]);
   uint32_t seen_rt_mask = 0;
   unsigned load_count = 0;

   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;

            load_count++;
            /* M5 indexed read rewrites handle to desc_set 0 carrying u2u64(idx). */
            nir_intrinsic_instr *h =
               nir_src_as_intrinsic(intr->src[0]);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(nir_intrinsic_desc_set(h) == 0);

            nir_alu_instr *widen = nir_src_as_alu(h->src[0]);
            CHECK(widen && widen->op == nir_op_u2u64);

            nir_intrinsic_instr *idx_ld =
               nir_src_as_intrinsic(widen->src[0].src);
            CHECK(idx_ld &&
                  idx_ld->intrinsic == nir_intrinsic_load_global_constant);
            CHECK(idx_ld->def.bit_size == 32 &&
                  idx_ld->def.num_components == 1);

            /* Address must be load_descriptor_set_agx(pbe_set) + exact
             * tex_heap[rt].index offset within the uploaded desc table. */
            nir_alu_instr *add = nir_src_as_alu(idx_ld->src[0]);
            CHECK(add && add->op == nir_op_iadd);

            nir_intrinsic_instr *set_ld = NULL;
            uint64_t byte_off = 0;
            bool found_off = false;
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(add->src[s].src)) {
                  byte_off = nir_src_as_uint(add->src[s].src);
                  found_off = true;
               } else {
                  nir_intrinsic_instr *cand =
                     nir_src_as_intrinsic(add->src[s].src);
                  if (cand &&
                      cand->intrinsic == nir_intrinsic_load_descriptor_set_agx)
                     set_ld = cand;
               }
            }
            CHECK(set_ld != NULL && found_off);
            CHECK(nir_intrinsic_desc_set(set_ld) == pbe_set);
            CHECK(byte_off >= offsetof(struct hk_fs2cs_desc_table, tex_heap));
            CHECK(byte_off + sizeof(uint32_t) <= upload_B);

            const size_t rel =
               byte_off - offsetof(struct hk_fs2cs_desc_table, tex_heap);
            const size_t stride =
               sizeof(((struct hk_fs2cs_desc_table *)0)->tex_heap[0]);
            CHECK((rel % stride) == 0);
            unsigned rt = rel / stride;
            CHECK(rt < rt_count);
            seen_rt_mask |= BITFIELD_BIT(rt);
         }
      }
   }

   CHECK(seen_rt_mask == expected_rt_mask);
   CHECK(load_count == util_bitcount(expected_rt_mask) * 2u); /* fast + slow */
}

static void
check_m5_indexed_read_abi(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* 1-RT blended pass. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_UINT_SOLID);
      struct hk_fs2cs_key key = {
         .vs_id = 140,
         .fs_id = 141,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      verify_m5_indexed_dst_loads(cs, key.pbe_set, 1, BITFIELD_BIT(0));
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* 4-RT MRT with RT0 blended, RT1 full-mask unblended (no dst read),
    * RT2 partial write_mask=0x7, RT3 blended. Exercises all 4 tex_heap slots
    * and confirms zero OOB loads past tex_heap[4]. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt4_m5_abi_fs");
      for (unsigned rt = 0; rt < 4; ++rt) {
         nir_io_semantics sem = {.location = FRAG_RESULT_DATA0 + rt, .num_slots = 1};
         nir_store_output(&fb, nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 0.5f),
                          nir_imm_int(&fb, 0), .io_semantics = sem,
                          .write_mask = 0xf, .src_type = nir_type_float32);
      }
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 142,
         .fs_id = 143,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 4,
         .needs_dst_read = 1,
         .pbe_set = 3,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_UNORM,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_ONE,
               .dst_color = VK_BLEND_FACTOR_ONE,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE,
            },
            make_rt_key(HK_FS2CS_RT_FLOAT, 1),
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0x7,
               .fs_loc = 2,
            },
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_SNORM,
               .write_mask = 0xf,
               .fs_loc = 3,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_SRC_ALPHA,
               .dst_color = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ZERO,
            },
         },
      };
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      verify_m5_indexed_dst_loads(
         cs, key.pbe_set, 4,
         BITFIELD_BIT(0) | BITFIELD_BIT(2) | BITFIELD_BIT(3));
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   ralloc_free(vs);
}

static void
check_attachment_layout_feedback_guard(void)
{
   const VkImageUsageFlags rt_only =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags rt_fbl =
      rt_only | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   /* Ordinary COLOR_ATTACHMENT_OPTIMAL is always admitted. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt_only, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt_fbl, true,
      VK_IMAGE_ASPECT_COLOR_BIT));

   /* VK_KHR_unified_image_layouts (e.g. VKD3D-Proton): GENERAL layout without
    * VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT or per-attachment
    * VkAttachmentFeedbackLoopInfoEXT::feedbackLoopEnable is admitted even when
    * the pipeline sets VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, false, VK_IMAGE_ASPECT_COLOR_BIT));

   /* GENERAL layout with feedbackLoopEnable or FEEDBACK_LOOP_BIT_EXT is
    * admitted when color feedback loops are not enabled on the pipeline/
    * dynamic state. */
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, false, 0));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, true, VK_IMAGE_ASPECT_DEPTH_BIT));
   CHECK(hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, true, 0));

   /* GENERAL layout with active color feedback loop and either per-attachment
    * feedbackLoopEnable (even without FEEDBACK_LOOP_BIT_EXT) or image
    * FEEDBACK_LOOP_BIT_EXT must be refused. */
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_only, true, VK_IMAGE_ASPECT_COLOR_BIT));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, false, VK_IMAGE_ASPECT_COLOR_BIT));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_GENERAL, rt_fbl, true, VK_IMAGE_ASPECT_COLOR_BIT));

   /* Explicit ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT is always refused. */
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, rt_only, false, 0));
   CHECK(!hk_fs2cs_attachment_layout_ok(
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, rt_fbl, true,
      VK_IMAGE_ASPECT_COLOR_BIT));
}

static void
check_cs_coalesceable_guards(void)
{
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));
   cs.type = HK_CS_CDM;
   cs.sync.kind = HK_SYNC_GFX;
   cs.stats.cmds = 1;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Plain compute streams (with or without GFX_MEM) coalesce with FS2CS. */
   cs.sync.kind = HK_SYNC_COMPUTE;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Non-CDM or non-GFX/COMPUTE kinds must not coalesce. */
   CHECK(!hk_fs2cs_cs_coalesceable(NULL));
   cs.type = HK_CS_VDM;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.type = HK_CS_CDM;

   const uint16_t forbidden_kinds[] = {
      0,
      HK_SYNC_XFER,
      HK_SYNC_ALL,
      HK_SYNC_COMPUTE | HK_SYNC_XFER,
      HK_SYNC_GFX | HK_SYNC_STAMP,
      HK_SYNC_COMPUTE | HK_SYNC_QRESET,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(forbidden_kinds); ++i) {
      cs.sync.kind = forbidden_kinds[i];
      CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   }
   cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));

   /* Batch limit. */
   cs.stats.cmds = HK_FS2CS_MAX_COALESCED_BATCH;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.stats.cmds = 1;

   /* Unsafe special CDM stream flags must all refuse coalescing. */
   cs.g18_dispatch_sealed = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.g18_dispatch_sealed = false;

   cs.as_build = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.as_build = false;

   cs.m5_native_rq = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.m5_native_rq = false;

   cs.gen1_native_rq = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.gen1_native_rq = false;

   cs.imm_writes.size = 16;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.imm_writes.size = 0;

   cs.query_reset_pending = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.query_reset_pending = false;

   cs.query_access = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.query_access = false;

   cs.stats.query_copy_dispatches = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.stats.query_copy_dispatches = 0;

   cs.host_qcopies.size = 16;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.host_qcopies.size = 0;

   cs.cdm_barrier_split = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.cdm_barrier_split = false;

   cs.rt_global_stack_bo = (struct agx_bo *)(uintptr_t)0x1000;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.rt_global_stack_bo = NULL;

   cs.visible_completion = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.visible_completion = false;

   cs.has_host_flush = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.has_host_flush = false;

   cs.sync.heap_slot = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.heap_slot = 0;

   /* TOP_OF_PIPE start timestamp on an open CDM stream stays coalesceable
    * (HK_SYNC_GFX / HK_SYNC_COMPUTE are already in HK_SYNC_QRESET_SCOPE so
    * note_timestamp_on_stream() never adds HK_SYNC_STAMP), while HK_SYNC_STAMP
    * or any end/vertex/event stamp still disqualifies coalescing. */
   cs.timestamp.start.handle = 1;
   CHECK(hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind |= HK_SYNC_STAMP;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.sync.kind &= ~HK_SYNC_STAMP;
   cs.timestamp.start.handle = 0;

   cs.timestamp.end.handle = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.end.handle = 0;

   cs.timestamp.vtx_end.handle = 1;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.vtx_end.handle = 0;

   cs.timestamp.end.event = true;
   CHECK(!hk_fs2cs_cs_coalesceable(&cs));
   cs.timestamp.end.event = false;

   CHECK(hk_fs2cs_cs_coalesceable(&cs));
}

static void
check_lod_bias_min_lod_lowering(void)
{
   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Uniform affine UV with nir_tex_src_lod_bias_min_agx -> uniform txl with
    * fmax(lod + bias, min_lod) and no residual lod_bias_min_agx or min_lod. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      nir_function_impl *impl = nir_shader_get_entrypoint(fs);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            b.cursor = nir_before_instr(&tex->instr);
            tex->op = nir_texop_txb;
            nir_tex_instr_add_src(
               tex, nir_tex_src_lod_bias_min_agx,
               nir_pack_32_2x16_split(&b, nir_imm_float16(&b, 0.5f),
                                      nir_imm_float16(&b, 2.0f)));
         }
      }
      nir_validate_shader(fs, "fs_lbm_uniform");

      CHECK(hk_fs2cs_fs_eligible(fs, NULL));
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      nir_validate_shader(cs, "fs2cs_lbm_uniform");

      bool saw_txl = false;
      nir_foreach_function_impl(cimpl, cs) {
         nir_foreach_block(block, cimpl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(nir_tex_instr_src_index(t, nir_tex_src_lod_bias_min_agx) < 0);
               if (t->op == nir_texop_txl) {
                  saw_txl = true;
                  CHECK(nir_tex_instr_src_index(t, nir_tex_src_min_lod) < 0);
               }
            }
         }
      }
      CHECK(saw_txl);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Non-affine UV with nir_tex_src_lod_bias_min_agx -> txd with bias folded
    * into ddx/ddy and fp16 nir_tex_src_min_lod preserved. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      nir_function_impl *impl = nir_shader_get_entrypoint(fs);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            b.cursor = nir_before_instr(&tex->instr);
            tex->op = nir_texop_txb;
            nir_tex_instr_add_src(
               tex, nir_tex_src_lod_bias_min_agx,
               nir_pack_32_2x16_split(&b, nir_imm_float16(&b, 0.25f),
                                      nir_imm_float16(&b, 1.5f)));
         }
      }
      nir_validate_shader(fs, "fs_lbm_txd");

      CHECK(hk_fs2cs_fs_eligible(fs, NULL));
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      nir_validate_shader(cs, "fs2cs_lbm_txd");

      bool saw_txd_min = false;
      nir_foreach_function_impl(cimpl, cs) {
         nir_foreach_block(block, cimpl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(nir_tex_instr_src_index(t, nir_tex_src_lod_bias_min_agx) < 0);
               if (t->op == nir_texop_txd) {
                  int m_idx = nir_tex_instr_src_index(t, nir_tex_src_min_lod);
                  CHECK(m_idx >= 0);
                  CHECK(t->src[m_idx].src.ssa->bit_size == 16);
                  saw_txd_min = true;
               }
            }
         }
      }
      CHECK(saw_txd_min);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   ralloc_free(vs);
}

static void
check_fs2cs_raster_and_deriv_regressions(void)
{
   struct agx_robustness vbo_rs = {0};

   /* 1. Convexity depth-clip bypass (verts_in_z): dynamic XY triangle lying on
    *    the far plane z = 1.0, w = 1.0 must not emit per-pixel z_ndc <= 1.0
    *    clipping that would punch rounding holes inside the triangle. */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_z1");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *addr = nir_iadd(&vb, nir_imm_int64(&vb, 0x10000),
                               nir_u2u64(&vb, nir_ishl_imm(&vb, vid, 3)));
      nir_def *xy = nir_load_global_constant(&vb, 2, 32, addr, .align_mul = 8);
      nir_def *pos = nir_vec4(&vb, nir_channel(&vb, xy, 0),
                              nir_channel(&vb, xy, 1), nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, 1.0f));
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_shader *fs = make_test_fs(TEST_FS_UINT_SOLID);
      struct hk_fs2cs_key key = {
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_UINT, 0)},
      };
      nir_shader *cs = hk_nir_build_fs2cs(vb.shader, fs, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      nir_validate_shader(cs, "fs2cs_z1_convex");

      /* With z_i = 1.0, w_i = 1.0, verts_in_z folds to true for both [0, 1]
       * and [-1, 1] clip conventions, so no fge(1.0f, z_ndc) remains. */
      bool saw_z_clip_1 = false;
      nir_foreach_function_impl(impl, cs) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_fge &&
                   nir_src_is_const(alu->src[0].src) &&
                   nir_src_comp_as_float(alu->src[0].src,
                                         alu->src[0].swizzle[0]) == 1.0f) {
                  saw_z_clip_1 = true;
               }
            }
         }
      }
      CHECK(!saw_z_clip_1);
      ralloc_free(cs);
      ralloc_free(fs);
      ralloc_free(vb.shader);
   }

   /* 2. Watertight unscaled edge cofactors: 2x2 cofactor fsub/fmul must carry
    *    nir_fp_exact so FMA contraction cannot break exact antisymmetry along
    *    a shared diagonal of projected 2-triangle draws. */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_proj_quad");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *addr = nir_iadd(&vb, nir_imm_int64(&vb, 0x20000),
                               nir_u2u64(&vb, nir_ishl_imm(&vb, vid, 4)));
      nir_def *pos = nir_load_global_constant(&vb, 4, 32, addr, .align_mul = 16);
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_io_semantics uv_sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&vb, nir_trim_vector(&vb, pos, 2), nir_imm_int(&vb, 0),
                       .io_semantics = uv_sem, .write_mask = 0x3,
                       .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      /* 2a. With implicit-LOD texture op, slow branch emits two vote_any
       *     guarded per-triangle passes so shuffle_xor never crosses t0/t1. */
      nir_shader *fs_tex = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .num_verts = 6,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      nir_shader *cs_tex =
         hk_nir_build_fs2cs(vb.shader, fs_tex, &key, vbo_rs, NULL);
      CHECK(cs_tex != NULL);
      nir_validate_shader(cs_tex, "fs2cs_proj_2tri_tex");

      unsigned exact_fadd_sub = 0;
      unsigned vote_any_count = 0;
      unsigned txd_count = 0;
      nir_foreach_function_impl(impl, cs_tex) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if ((alu->op == nir_op_fsub || alu->op == nir_op_fadd) &&
                      (alu->fp_math_ctrl & nir_fp_exact))
                     exact_fadd_sub++;
               } else if (instr->type == nir_instr_type_intrinsic) {
                  if (nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_vote_any)
                     vote_any_count++;
               } else if (instr->type == nir_instr_type_tex) {
                  if (nir_instr_as_tex(instr)->op == nir_texop_txd)
                     txd_count++;
               }
            }
         }
      }
      /* 9 exact 2x2 cofactors per triangle x 2 triangles = 18 exact adds/subs. */
      CHECK(exact_fadd_sub >= 18);
      /* Two subgroup-uniform per-triangle passes, each with its own txd. */
      CHECK(vote_any_count == 2);
      CHECK(txd_count == 2);
      ralloc_free(cs_tex);
      ralloc_free(fs_tex);

      /* 2b. Without implicit derivatives, 2-tri slow branch stays single-pass
       *     with zero vote_any overhead. */
      nir_shader *fs_solid = make_test_fs(TEST_FS_UINT_SOLID);
      key.rts[0] = make_rt_key(HK_FS2CS_RT_UINT, 0);
      nir_shader *cs_solid =
         hk_nir_build_fs2cs(vb.shader, fs_solid, &key, vbo_rs, NULL);
      CHECK(cs_solid != NULL);
      nir_validate_shader(cs_solid, "fs2cs_proj_2tri_solid");
      unsigned solid_votes = 0;
      nir_foreach_function_impl(impl, cs_solid) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_vote_any)
                  solid_votes++;
            }
         }
      }
      CHECK(solid_votes == 0);
      ralloc_free(cs_solid);
      ralloc_free(fs_solid);
      ralloc_free(vb.shader);
   }

   /* 3. Per-channel affine plane invariance: packed varying slot with a
    *    non-affine saddle in .x and an affine plane in .y forces the slow
    *    branch, yet channel .y still folds to the exact same affine plane as
    *    the fast branch (no t0/t1 bcsel on .y). */
   {
      nir_builder vb = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs_mixed_pack");
      nir_def *vid = nir_load_vertex_id(&vb);
      nir_def *is_x = nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 1), 0);
      nir_def *is_y = nir_ine_imm(&vb, nir_iand_imm(&vb, vid, 2), 0);
      nir_def *px = nir_bcsel(&vb, is_x, nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, -1.0f));
      nir_def *py = nir_bcsel(&vb, is_y, nir_imm_float(&vb, 1.0f),
                              nir_imm_float(&vb, -1.0f));
      nir_def *pos =
         nir_vec4(&vb, px, py, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_output(&vb, pos, nir_imm_int(&vb, 0), .io_semantics = pos_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);

      /* .x = saddle (1,0,0,1), .y = affine (0,0,1,1) packed into VAR0.xy. */
      nir_def *ch_x = nir_bcsel(&vb, nir_ieq(&vb, is_x, is_y),
                                nir_imm_float(&vb, 1.0f),
                                nir_imm_float(&vb, 0.0f));
      nir_def *ch_y = nir_bcsel(&vb, is_y, nir_imm_float(&vb, 1.0f),
                                nir_imm_float(&vb, 0.0f));
      nir_io_semantics v0_sem = {.location = VARYING_SLOT_VAR0, .num_slots = 1};
      nir_store_output(&vb, nir_vec2(&vb, ch_x, ch_y), nir_imm_int(&vb, 0),
                       .io_semantics = v0_sem, .write_mask = 0x3,
                       .src_type = nir_type_float32);
      nir_shader_gather_info(vb.shader, vb.impl);

      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_mixed_pack");
      nir_def *bary =
         nir_load_barycentric_pixel(&fb, 32, .interp_mode = INTERP_MODE_SMOOTH);
      nir_def *v = nir_load_interpolated_input(
         &fb, 2, 32, bary, nir_imm_int(&fb, 0), .io_semantics = v0_sem,
         .dest_type = nir_type_float32);
      nir_io_semantics out_sem = {.location = FRAG_RESULT_DATA0, .num_slots = 1};
      nir_store_output(&fb,
                       nir_vec4(&fb, nir_channel(&fb, v, 0),
                                nir_channel(&fb, v, 1),
                                nir_imm_float(&fb, 0.0f),
                                nir_imm_float(&fb, 1.0f)),
                       nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .num_verts = 4,
         .topology = HK_FS2CS_TOPO_TRI_STRIP,
         .rt_count = 1,
         .pbe_set = 1,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      nir_shader *cs =
         hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
      CHECK(cs != NULL);
      nir_validate_shader(cs, "fs2cs_mixed_pack");

      /* Find the slow-branch bindless_image_store and verify channel 0 (saddle)
       * selects per-triangle values while channel 1 (affine) carries the
       * dispatch-uniform affine-plane fast path (ffma) in its true arm. */
      nir_if *top_if = find_first_top_if(cs);
      struct exec_list *slow_cf =
         top_if ? &top_if->else_list : &nir_shader_get_entrypoint(cs)->body;
      bool checked_store = false;
      foreach_list_typed(nir_cf_node, node, node, slow_cf) {
         if (node->type != nir_cf_node_if)
            continue;
         nir_if *store_if = nir_cf_node_as_if(node);
         foreach_list_typed(nir_cf_node, sn, node, &store_if->then_list) {
            if (sn->type != nir_cf_node_block)
               continue;
            nir_foreach_instr(instr, nir_cf_node_as_block(sn)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_bindless_image_store)
                  continue;
               /* Slow branch wraps out_val in vec4 bcsel(covered, out, clear). */
               nir_alu_instr *cov_sel = nir_def_as_alu_or_null(intr->src[3].ssa);
               CHECK(cov_sel && cov_sel->op == nir_op_bcsel);
               nir_alu_instr *vec =
                  nir_def_as_alu_or_null(cov_sel->src[1].src.ssa);
               CHECK(vec && vec->op == nir_op_vec4);
               /* Both channels have a dispatch-uniform bcsel(use_aff, aff, slow),
                * where the affine arm is an ffma plane; verify they do NOT share
                * the exact same use_aff condition (channel 0 saddle != channel 1
                * affine). */
               nir_alu_instr *r_aff_sel =
                  nir_def_as_alu_or_null(vec->src[0].src.ssa);
               nir_alu_instr *g_aff_sel =
                  nir_def_as_alu_or_null(vec->src[1].src.ssa);
               CHECK(r_aff_sel && r_aff_sel->op == nir_op_bcsel);
               CHECK(g_aff_sel && g_aff_sel->op == nir_op_bcsel);
               CHECK(r_aff_sel->src[0].src.ssa != g_aff_sel->src[0].src.ssa);
               nir_alu_instr *g_aff =
                  nir_def_as_alu_or_null(g_aff_sel->src[1].src.ssa);
               CHECK(g_aff && g_aff->op == nir_op_ffma);
               checked_store = true;
            }
         }
      }
      CHECK(checked_store);
      ralloc_free(cs);
      ralloc_free(fb.shader);
      ralloc_free(vb.shader);
   }
}

static void
check_unwritten_rt_suppression(void)
{
   /* 1. Direct loc_written mapping (sparse outputs: locations 0, 1, 3 written,
    *    location 2 omitted as in VK_KHR_dynamic_rendering / location_no_attachment). */
   struct agx_fs_epilog_link_info sparse = {
      .loc_written = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(3),
      .broadcast_rt0 = 0,
   };
   CHECK(hk_fs2cs_rt_written(&sparse, 0));
   CHECK(hk_fs2cs_rt_written(&sparse, 1));
   CHECK(!hk_fs2cs_rt_written(&sparse, 2));
   CHECK(hk_fs2cs_rt_written(&sparse, 3));

   /* 2. gl_FragColor broadcast_rt0 maps location 0 onto every attachment. */
   struct agx_fs_epilog_link_info broadcast = {
      .loc_written = BITFIELD_BIT(0),
      .broadcast_rt0 = 1,
   };
   for (unsigned loc = 0; loc < HK_FS2CS_MAX_RTS; ++loc)
      CHECK(hk_fs2cs_rt_written(&broadcast, (uint8_t)loc));

   /* 3. Verify NIR lowering with an unwritten RT (write_mask == 0) emits zero
    *    dst reads and guards the RT2 store solely on rt_clear (in_ra & clear),
    *    so LOAD_OP_LOAD leaves the unwritten attachment untouched. */
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_sparse_mrt");
   nir_def *c0 = nir_imm_vec4(&fb, 1.0f, 0.0f, 0.0f, 1.0f);
   nir_def *c1 = nir_imm_vec4(&fb, 0.0f, 1.0f, 0.0f, 1.0f);
   nir_def *c3 = nir_imm_vec4(&fb, 0.0f, 0.0f, 1.0f, 1.0f);
   nir_store_output(&fb, c0, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c1, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA1, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c3, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA3, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 4,
      .needs_dst_read = 0,
      .pbe_set = 1,
      .rts = {
         make_rt_key(HK_FS2CS_RT_FLOAT, 0),
         make_rt_key(HK_FS2CS_RT_FLOAT, 1),
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0,
            .fs_loc = 2,
         },
         make_rt_key(HK_FS2CS_RT_FLOAT, 3),
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);
   nir_validate_shader(cs, "fs2cs_sparse_mrt_unwritten");
   struct fs2cs_nir_counts counts = analyze_cs(cs, key.pbe_set);
   CHECK(counts.bindless_image_load == 0);
   CHECK(counts.wg_barriers == 0);
   CHECK(counts.bindless_image_store >= 4);
   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_agx3b_block_store_and_chip_support(void)
{
   /* Chip gate: AGX2 + AGX3B + HAL300 (M5 / G18G) supported; unsupported chips rejected. */
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G13G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G14G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17P));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G16G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15S));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15C));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17S));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17C));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17D));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G18G));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G15P));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G16S));

   /* Combined-sampler FS lowering zeroes fs->info.set_count after fs2cs_nir
    * was captured with set-0 accesses; hk_fs2cs_pbe_set() must stay >= 1. */
   {
      struct hk_shader vs_s = {0};
      struct hk_shader fs_s = {0};
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 0);
      fs_s.info.agx3_combined_sampler_valid = true;
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 1);
      vs_s.info.set_count = 2;
      CHECK(hk_fs2cs_pbe_set(&vs_s, &fs_s) == 2);
   }

   /* Block-store register/spill budget gate. */
   CHECK(hk_fs2cs_block_store_fs_ok(0));
   CHECK(hk_fs2cs_block_store_fs_ok(HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS));
   CHECK(!hk_fs2cs_block_store_fs_ok(HK_FS2CS_BLOCK_STORE_MAX_FS_GPRS + 1));
   CHECK(hk_fs2cs_block_store_cs_ok(HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS, 0, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(HK_FS2CS_BLOCK_STORE_MAX_CS_GPRS + 1, 0, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 16, 0, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 0, 1, 0));
   CHECK(!hk_fs2cs_block_store_cs_ok(48, 0, 0, 1));

   /* Block-format classification & stride contract. */
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_UNORM) ==
         HK_FS2CS_BLOCK_U8NORM_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_B8G8R8A8_SRGB) ==
         HK_FS2CS_BLOCK_SRGBA8_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_SNORM) ==
         HK_FS2CS_BLOCK_S8NORM_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8_UNORM) ==
         HK_FS2CS_BLOCK_U8NORM_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8B8A8_UINT) ==
         HK_FS2CS_BLOCK_I8_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8_SINT) ==
         HK_FS2CS_BLOCK_I8_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R10G10B10A2_UNORM) ==
         HK_FS2CS_BLOCK_RGB10A2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R11G11B10_FLOAT) ==
         HK_FS2CS_BLOCK_RG11B10F);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_FLOAT) ==
         HK_FS2CS_BLOCK_F16_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_UINT) ==
         HK_FS2CS_BLOCK_I16_4);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_1);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32G32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_2);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R32G32B32A32_FLOAT) ==
         HK_FS2CS_BLOCK_I32_4);
   /* Unsupported 2-channel 8-bit and 16-bit norm formats stay closed. */
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R8G8_UNORM) ==
         HK_FS2CS_BLOCK_NONE);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_UNORM) ==
         HK_FS2CS_BLOCK_NONE);
   CHECK(hk_fs2cs_block_fmt_for_pipe(PIPE_FORMAT_R16G16B16A16_SNORM) ==
         HK_FS2CS_BLOCK_NONE);

   nir_shader *vs = make_fullscreen_vs();
   struct agx_robustness vbo_rs = {0};

   /* Verify NIR structure and full AGX3B compilation across all block formats. */
   const struct {
      enum hk_fs2cs_block_fmt fmt;
      enum hk_fs2cs_rt_base_type base_type;
      enum pipe_format imgwblk_fmt;
      unsigned expected_st_tiles;
      uint16_t expected_stride;
   } cases[] = {
      {HK_FS2CS_BLOCK_U8NORM_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_S8NORM_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_SRGBA8_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_U8NORM_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_I8_4, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_I8, 4, 4},
      {HK_FS2CS_BLOCK_I8_1, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_I8, 4, 4},
      {HK_FS2CS_BLOCK_RGB10A2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_U8NORM, 4, 4},
      {HK_FS2CS_BLOCK_F16_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 4, 4},
      {HK_FS2CS_BLOCK_F16_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 4, 4},
      {HK_FS2CS_BLOCK_F16_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_F16, 8, 8},
      {HK_FS2CS_BLOCK_I16_4, HK_FS2CS_RT_UINT, (enum pipe_format)AIL_ISA_FORMAT_F16, 8, 8},
      {HK_FS2CS_BLOCK_I32_1, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 4, 4},
      {HK_FS2CS_BLOCK_I32_2, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 8, 8},
      {HK_FS2CS_BLOCK_I32_4, HK_FS2CS_RT_FLOAT, (enum pipe_format)AIL_ISA_FORMAT_I32, 16, 16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      CHECK(hk_fs2cs_block_fmt_stride_B(cases[i].fmt) ==
            cases[i].expected_stride);

      /* Solid FS (no external textures) lets us test full AGX3B backend
       * compilation directly through agx_compile_shader_nir(). */
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_blk_solid_fs");
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_def *col = cases[i].base_type == HK_FS2CS_RT_UINT
                        ? nir_imm_ivec4(&fb, 7, 13, 29, 255)
                        : nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 1.0f);
      nir_store_output(&fb, col, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf,
                       .src_type = cases[i].base_type == HK_FS2CS_RT_UINT
                                      ? nir_type_uint32
                                      : nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);

      struct hk_fs2cs_key key = {
         .vs_id = 300 + i,
         .fs_id = 400 + i,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .block_fmt = (uint8_t)cases[i].fmt,
         .pbe_set = 4,
         .rts = {make_rt_key(cases[i].base_type, 0)},
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      CHECK(cs->info.workgroup_size[0] == 16 &&
            cs->info.workgroup_size[1] == 16 &&
            cs->info.workgroup_size[2] == 1);
      CHECK(cs->info.cs.image_block_size_per_thread_agx ==
            cases[i].expected_stride);

      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.bindless_image_store == 0);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.pbe_desc_set_matches == 1);
      CHECK(c.last_block_store_fmt == cases[i].imgwblk_fmt);
      CHECK(c.store_local_pixel == cases[i].expected_st_tiles);
      CHECK(c.wg_barriers == 1);
      CHECK(c.load_lid >= 1);

      /* Lower load_root_agx to a preamble base load just as hk_shader.c does,
       * then compile all the way to AGX3B (G17P) binary to verify st_tile,
       * imageblock barrier, and IMGWBLK packing succeed for every format. */
      nir_function_impl *impl = nir_shader_get_entrypoint(cs);
      nir_builder rb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_root_agx) {
               rb.cursor = nir_before_instr(instr);
               nir_def *root = nir_load_preamble(&rb, 1, 64, .base = 0);
               nir_def_replace(&intr->def, root);
            }
         }
      }
      agx_preprocess_nir_native(cs, AGX_CHIP_G17P);
      struct agx_shader_key akey = {0};
      akey.dev.chip = AGX_CHIP_G17P;
      akey.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      akey.reserved_preamble = 64;
      struct agx_shader_part part = {0};
      CHECK(agx_compile_shader_nir(cs, &akey, &part));
      CHECK(part.binary != NULL && part.info.binary_size > 16);
      CHECK(part.info.imageblock_stride == cases[i].expected_stride);
      CHECK(part.info.agx3_staging_known);
      free(part.binary);
      ralloc_free(cs);
      ralloc_free(fb.shader);
   }

   /* Affine textured FS + RGBA16F additive blend (needs_dst_read=1) in
    * AGX3B compressed block-store mode: fast branch lowers to txl (no txd),
    * reads dst via bindless_image_load, writes 8 st_tiles + 1 IMGWBLK(F16). */
   {
      nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 500,
         .fs_id = 501,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .needs_dst_read = 1,
         .block_fmt = HK_FS2CS_BLOCK_F16_4,
         .pbe_set = 2,
         .rts = {
            {
               .base_type = HK_FS2CS_RT_FLOAT,
               .clamp_mode = HK_FS2CS_CLAMP_NONE,
               .write_mask = 0xf,
               .fs_loc = 0,
               .blend_enable = 1,
               .color_op = VK_BLEND_OP_ADD,
               .alpha_op = VK_BLEND_OP_ADD,
               .src_color = VK_BLEND_FACTOR_ONE,
               .dst_color = VK_BLEND_FACTOR_ONE,
               .src_alpha = VK_BLEND_FACTOR_ONE,
               .dst_alpha = VK_BLEND_FACTOR_ONE,
            },
         },
      };
      bool uses_txd = true;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(!uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_txl >= 1);
      CHECK(c.bindless_image_load >= 1);
      CHECK(c.tex_desc_set_matches == c.bindless_image_load);
      CHECK(c.bindless_image_store == 0);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.last_block_store_fmt == (enum pipe_format)AIL_ISA_FORMAT_F16);
      CHECK(c.store_local_pixel == 8);
      CHECK(c.wg_barriers == 1);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* Non-affine textured FS in AGX3B compressed block-store mode: keeps 2x2
    * quad layout for shuffle_xor derivatives across all 4 quadrants. */
   {
      nir_shader *fs = make_test_fs(TEST_FS_NON_AFFINE_TEX);
      struct hk_fs2cs_key key = {
         .vs_id = 510,
         .fs_id = 511,
         .num_verts = 3,
         .topology = HK_FS2CS_TOPO_TRI_LIST,
         .rt_count = 1,
         .block_fmt = HK_FS2CS_BLOCK_U8NORM_4,
         .pbe_set = 2,
         .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
      };
      bool uses_txd = false;
      nir_shader *cs = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
      CHECK(cs != NULL);
      CHECK(uses_txd);
      struct fs2cs_nir_counts c = analyze_cs(cs, key.pbe_set);
      CHECK(c.tex_txd >= 1);
      CHECK(c.shuffle_xor >= 2);
      CHECK(c.bindless_image_store_block == 1);
      CHECK(c.store_local_pixel == 4);
      CHECK(c.wg_barriers == 1);
      ralloc_free(cs);
      ralloc_free(fs);
   }

   /* AGX3B storage-image decompression guard: an FS with read-only
    * bindless_image_load is eligible for FS2CS NIR capture, so
    * hk_fs2cs_get_bound_shaders() must refuse fusion whenever
    * g17p_storage_decomp is enabled and either shader uses storage images
    * (preventing hk_fs2cs_try_defer_draw() from bypassing
    * hk_g17p_storage_flush_dirty_gfx()). */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_storage_load_fs");
      nir_def *coord = nir_imm_ivec4(&fb, 0, 0, 0, 0);
      nir_def *val = nir_bindless_image_load(
         &fb, 4, 32, nir_imm_int(&fb, 0), coord, nir_imm_int(&fb, 0),
         nir_imm_int(&fb, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
         .access = ACCESS_NON_WRITEABLE, .dest_type = nir_type_float32);
      nir_io_semantics out_sem = {
         .location = FRAG_RESULT_DATA0,
         .num_slots = 1,
      };
      nir_store_output(&fb, val, nir_imm_int(&fb, 0), .io_semantics = out_sem,
                       .write_mask = 0xf, .src_type = nir_type_float32);
      nir_shader_gather_info(fb.shader, fb.impl);
      CHECK(hk_fs2cs_fs_eligible(fb.shader, NULL));

      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      CHECK(pdev && dev && cmd && vs_api && fs_api);

      dev->vk.physical = &pdev->vk;
      cmd->vk.base.device = &dev->vk;
      vs_api->vk.stage = MESA_SHADER_VERTEX;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = vs;
      fs_api->variants[0].fs2cs_nir = fb.shader;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_shader *vs_out = NULL, *fs_out = NULL;
      dev->g17p_storage_decomp.enabled = true;
      CHECK(hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* FS reading a storage image must be refused while decomp is enabled. */
      fs_api->variants[0].info.reads_storage_images = true;
      CHECK(!hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* With storage decomp disabled (e.g. M5), the same shader is admitted. */
      dev->g17p_storage_decomp.enabled = false;
      CHECK(hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      /* VS reading a storage image must also be refused while enabled. */
      fs_api->variants[0].info.reads_storage_images = false;
      vs_api->variants[HK_VS_VARIANT_HW].info.reads_storage_images = true;
      dev->g17p_storage_decomp.enabled = true;
      CHECK(!hk_fs2cs_get_bound_shaders(cmd, &vs_out, &fs_out));

      free(fs_api);
      free(vs_api);
      free(cmd);
      free(dev);
      free(pdev);
      ralloc_free(fb.shader);
   }

   /* Native AGX3B uniform DMA range helper with root override: non-4-byte
    * UBO sizes round up to cover the trailing dword, and pointer spans follow
    * root_override->sets[]. */
   {
      struct hk_descriptor_state desc = {0};
      struct hk_root_descriptor_table root_override = {0};
      struct hk_shader s = {0};
      struct hk_buffer_address ubo = {
         .base_addr = 0x1000000ULL,
         .size = 6,
      };
      memcpy(&desc.root.dynamic_buffers[0], &ubo, sizeof(ubo));
      desc.root.sets[1] = 0x2000000ULL;
      root_override.sets[1] = 0x3000000ULL;

      s.info.agx3_root_uniform = 20;
      s.b.info.agx3_uniform_dma_count = 2;
      s.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = 20,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
         .offset_B = 0,
         .dest = 64,
         .halfs = 6,
      };
      s.b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 20 + 4 + 4 * 1,
         .offset_B = 16,
         .dest = 72,
         .halfs = 4,
      };

      struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
      size_t count = 0;
      CHECK(hk_g17p_dma_ranges_with_root(&desc, &root_override, &s,
                                         0x4000000ULL, ranges,
                                         ARRAY_SIZE(ranges), &count, NULL));
      /* 6-byte UBO rounds up to 8 bytes (4 halfs) from buffer + 2 halfs zero. */
      CHECK(count == 3);
      CHECK(ranges[0].start_halfs == 64 && ranges[0].size_halfs == 4 &&
            ranges[0].address == 0x1000000ULL);
      CHECK(ranges[1].start_halfs == 68 && ranges[1].size_halfs == 2 &&
            ranges[1].address == AGX_ZERO_PAGE_ADDRESS);
      CHECK(ranges[2].start_halfs == 72 && ranges[2].size_halfs == 4 &&
            ranges[2].address == 0x3000010ULL);
   }

   ralloc_free(vs);
}

static void
check_agx2_raw_tex_desc_and_chip_gate(void)
{
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G13G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G14G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G15G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G16G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17P));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G17G));
   CHECK(hk_fs2cs_supported_chip(AGX_CHIP_G18G));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G15P));
   CHECK(!hk_fs2cs_supported_chip(AGX_CHIP_G16S));

   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_agx2_blend_mrt");
   nir_def *c0 = nir_imm_vec4(&fb, 0.25f, 0.5f, 0.75f, 0.5f);
   nir_def *c1 = nir_imm_vec4(&fb, 1.0f, 0.0f, 0.0f, 1.0f);
   nir_store_output(&fb, c0, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_store_output(&fb, c1, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA1, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 2,
      .needs_dst_read = 1,
      .raw_tex_desc = 1,
      .pbe_set = 2,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0xf,
            .fs_loc = 0,
            .blend_enable = 1,
            .color_op = VK_BLEND_OP_ADD,
            .alpha_op = VK_BLEND_OP_ADD,
            .src_color = VK_BLEND_FACTOR_ONE,
            .dst_color = VK_BLEND_FACTOR_ONE,
            .src_alpha = VK_BLEND_FACTOR_ONE,
            .dst_alpha = VK_BLEND_FACTOR_ZERO,
         },
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_UNORM,
            .write_mask = 0x5,
            .fs_loc = 1,
         },
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs = hk_nir_build_fs2cs(vs, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs != NULL);
   nir_validate_shader(cs, "fs2cs_agx2_raw_tex_desc");

   uint32_t seen_rt_mask = 0;
   unsigned load_count = 0;
   nir_foreach_function_impl(impl, cs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_bindless_image_load)
               continue;
            load_count++;
            nir_intrinsic_instr *h = nir_src_as_intrinsic(intr->src[0]);
            CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx);
            CHECK(nir_intrinsic_desc_set(h) == key.pbe_set);
            CHECK(nir_src_is_const(h->src[0]));
            uint32_t off = nir_src_as_uint(h->src[0]);
            bool matched = false;
            for (unsigned rt = 0; rt < key.rt_count; ++rt) {
               if (off == offsetof(struct hk_fs2cs_desc_table, tex[rt])) {
                  seen_rt_mask |= BITFIELD_BIT(rt);
                  matched = true;
               }
            }
            CHECK(matched);
         }
      }
   }
   CHECK(load_count >= 2);
   CHECK(seen_rt_mask == 0x3u);

   ralloc_free(cs);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static unsigned
count_packed_vbo_loads(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_agx ||
                 intr->intrinsic == nir_intrinsic_load_constant_agx) &&
                (nir_intrinsic_base(intr) & AGX_NIR_MEMORY_PACKED_COUNT_MASK))
               n++;
         }
      }
   }
   return n;
}

static void
check_agx2_legacy_vbo_lowering(void)
{
   /* Build a fullscreen VS reading a packed R8G8_UINT vertex attribute (as in
    * dEQP-VK.draw.renderpass.output_location.array.r8g8-uint-mediump-output-uint).
    * With legacy_vbo=1 (AGX2), hk_nir_build_fs2cs() must use agx_nir_lower_vbo()
    * and emit zero AGX_NIR_MEMORY_PACKED_COUNT_MASK loads so AGX2 backend
    * compilation succeeds without asserting in agx_emit_load(). */
   nir_builder vb = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs_agx2_r8g8_uint");
   nir_def *vid = nir_load_vertex_id(&vb);
   nir_def *x = nir_bcsel(&vb, nir_ieq_imm(&vb, vid, 1),
                          nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
   nir_def *y = nir_bcsel(&vb, nir_ieq_imm(&vb, vid, 2),
                          nir_imm_float(&vb, 3.0f), nir_imm_float(&vb, -1.0f));
   nir_def *pos =
      nir_vec4(&vb, x, y, nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f));
   nir_store_output(&vb, pos, nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_def *attr = nir_load_input(
      &vb, 2, 16, nir_imm_int(&vb, 0),
      .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1},
      .dest_type = nir_type_uint16);
   nir_store_output(&vb, nir_u2u32(&vb, attr), nir_imm_int(&vb, 0),
                    .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
                    .write_mask = 0x3, .src_type = nir_type_uint32);
   nir_shader_gather_info(vb.shader, vb.impl);

   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_agx2_r8g8_uint");
   nir_def *v = nir_load_input(
      &fb, 2, 32, nir_imm_int(&fb, 0),
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1},
      .dest_type = nir_type_uint32);
   nir_def *out = nir_vec4(&fb, nir_channel(&fb, v, 0), nir_channel(&fb, v, 1),
                           nir_imm_int(&fb, 0), nir_imm_int(&fb, 1));
   nir_store_output(&fb, out, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_uint32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .attribs_read = BITFIELD_BIT(0),
      .attribs = {
         [0] = {
            .format = PIPE_FORMAT_R8G8_UINT,
         },
      },
      .dynamic_strides = 1,
      .legacy_vbo = 1,
      .rt_count = 1,
      .pbe_set = 0,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_UINT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0xf,
            .fs_loc = 0,
         },
      },
   };
   struct agx_robustness vbo_rs = {0};
   nir_shader *cs_agx2 = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs_agx2 != NULL);
   CHECK(count_packed_vbo_loads(cs_agx2) == 0);
   agx_preprocess_nir_for_encoding(cs_agx2, AGX_ISA_ENCODING_AGX2);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_legacy_vbo");
   CHECK(count_packed_vbo_loads(cs_agx2) == 0);

   /* Contrast: AGX3 path (legacy_vbo=0) uses raw packed VBO loads. */
   key.legacy_vbo = 0;
   nir_shader *cs_agx3 = hk_nir_build_fs2cs(vb.shader, fb.shader, &key, vbo_rs, NULL);
   CHECK(cs_agx3 != NULL);
   CHECK(count_packed_vbo_loads(cs_agx3) > 0);

   ralloc_free(cs_agx3);
   ralloc_free(cs_agx2);
   ralloc_free(fb.shader);
   ralloc_free(vb.shader);
}

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
check_d3d_float_rt_rtz(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_d3d_float_rtz");
   nir_def *p = nir_load_frag_coord(&fb);
   nir_def *c = nir_fmul_imm(&fb, p, 1000.0f);
   nir_store_output(&fb, c, nir_imm_int(&fb, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(fb.shader, fb.impl);

   struct agx_robustness vbo_rs = {0};

   /* 1. Block-store F16_4: float_rtz selects f2f16_rtz over f2f16. */
   struct hk_fs2cs_key blk_key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .rt_count = 1,
      .pbe_set = 1,
      .block_fmt = HK_FS2CS_BLOCK_F16_4,
      .rts = {
         {
            .base_type = HK_FS2CS_RT_FLOAT,
            .clamp_mode = HK_FS2CS_CLAMP_NONE,
            .write_mask = 0xf,
            .fs_loc = 0,
            .float_rtz = HK_FS2CS_FLOAT_RTZ_NONE,
         },
      },
   };
   nir_shader *cs_blk_off =
      hk_nir_build_fs2cs(vs, fb.shader, &blk_key, vbo_rs, NULL);
   CHECK(cs_blk_off != NULL);
   nir_validate_shader(cs_blk_off, "fs2cs_blk_f16_off");
   CHECK(count_alu_op(cs_blk_off, nir_op_f2f16) > 0);
   CHECK(count_alu_op(cs_blk_off, nir_op_f2f16_rtz) == 0);

   blk_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_F16;
   nir_shader *cs_blk_on =
      hk_nir_build_fs2cs(vs, fb.shader, &blk_key, vbo_rs, NULL);
   CHECK(cs_blk_on != NULL);
   nir_validate_shader(cs_blk_on, "fs2cs_blk_f16_on");
   CHECK(count_alu_op(cs_blk_on, nir_op_f2f16) == 0);
   CHECK(count_alu_op(cs_blk_on, nir_op_f2f16_rtz) > 0);

   /* 2. Scalar PBE F16: float_rtz narrows via f2f16_rtz before widening for PBE. */
   struct hk_fs2cs_key pbe_key = blk_key;
   pbe_key.block_fmt = HK_FS2CS_BLOCK_NONE;
   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_NONE;
   nir_shader *cs_pbe_off =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_off != NULL);
   nir_validate_shader(cs_pbe_off, "fs2cs_pbe_f16_off");
   CHECK(count_alu_op(cs_pbe_off, nir_op_f2f16_rtz) == 0);

   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_F16;
   nir_shader *cs_pbe_f16 =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_f16 != NULL);
   nir_validate_shader(cs_pbe_f16, "fs2cs_pbe_f16_on");
   CHECK(count_alu_op(cs_pbe_f16, nir_op_f2f16_rtz) > 0);

   /* 3. Scalar PBE R11G11B10F: float_rtz clamps finite RGB to [0, 65024]/[0, 64512]. */
   pbe_key.rts[0].float_rtz = HK_FS2CS_FLOAT_RTZ_R11G11B10F;
   nir_shader *cs_pbe_r11 =
      hk_nir_build_fs2cs(vs, fb.shader, &pbe_key, vbo_rs, NULL);
   CHECK(cs_pbe_r11 != NULL);
   nir_validate_shader(cs_pbe_r11, "fs2cs_pbe_r11_on");
   CHECK(count_alu_op(cs_pbe_r11, nir_op_fmin) > 0);
   CHECK(count_alu_op(cs_pbe_r11, nir_op_fmax) > 0);

   ralloc_free(cs_pbe_r11);
   ralloc_free(cs_pbe_f16);
   ralloc_free(cs_pbe_off);
   ralloc_free(cs_blk_on);
   ralloc_free(cs_blk_off);
   ralloc_free(fb.shader);
   ralloc_free(vs);
}

static void
check_agx2_tex_extent_unpack(void)
{
   nir_shader *vs = make_fullscreen_vs();
   nir_shader *fs = make_test_fs(TEST_FS_AFFINE_TEX);
   struct agx_robustness vbo_rs = {0};

   /* AGX2 24-byte texture descriptors have no spare extent word at offset 28:
    * with no_tex_extent_spare=1, uniform-gradient 2D tex must still lower to
    * txl by unpacking words 0..1 at descriptor offset 0, with zero loads at
    * AGX_GEN10_IMAGE_EXTENT_OFFSET. */
   struct hk_fs2cs_key key = {
      .num_verts = 3,
      .topology = HK_FS2CS_TOPO_TRI_LIST,
      .no_tex_extent_spare = 1,
      .rt_count = 1,
      .pbe_set = 1,
      .rts = {make_rt_key(HK_FS2CS_RT_FLOAT, 0)},
   };
   bool uses_txd = true;
   nir_shader *cs_agx2 = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs_agx2 != NULL);
   CHECK(!uses_txd);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_tex_extent");

   bool saw_txl = false;
   bool saw_w01_load = false;
   bool saw_spare_offset_load = false;
   nir_foreach_function_impl(impl, cs_agx2) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(instr);
               CHECK(t->op != nir_texop_tex);
               if (t->op == nir_texop_txl)
                  saw_txl = true;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            nir_def *addr = intr->src[0].ssa;
            nir_intrinsic_instr *ai = nir_src_as_intrinsic(intr->src[0]);
            if (ai && ai->intrinsic == nir_intrinsic_load_from_texture_handle_agx &&
                intr->def.num_components == 2 && intr->def.bit_size == 32) {
               saw_w01_load = true;
            } else if (nir_def_instr(addr)->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(addr));
               if (alu->op == nir_op_iadd) {
                  for (unsigned s = 0; s < 2; ++s) {
                     if (nir_src_is_const(alu->src[s].src) &&
                         nir_src_as_uint(alu->src[s].src) ==
                            AGX_GEN10_IMAGE_EXTENT_OFFSET) {
                        nir_intrinsic_instr *other =
                           nir_src_as_intrinsic(alu->src[1 - s].src);
                        if (other &&
                            other->intrinsic ==
                               nir_intrinsic_load_from_texture_handle_agx)
                           saw_spare_offset_load = true;
                     }
                  }
               }
            }
         }
      }
   }
   CHECK(saw_txl);
   CHECK(saw_w01_load);
   CHECK(!saw_spare_offset_load);

   agx_preprocess_nir_for_encoding(cs_agx2, AGX_ISA_ENCODING_AGX2);
   nir_validate_shader(cs_agx2, "fs2cs_agx2_tex_extent_preproc");

   /* Contrast: Gen9/Gen10 (no_tex_extent_spare=0) uses the single packed
    * level-0 extent load at AGX_GEN10_IMAGE_EXTENT_OFFSET. */
   key.no_tex_extent_spare = 0;
   uses_txd = true;
   nir_shader *cs_agx3 = hk_nir_build_fs2cs(vs, fs, &key, vbo_rs, &uses_txd);
   CHECK(cs_agx3 != NULL);
   CHECK(!uses_txd);

   bool saw_gen10_load = false;
   nir_foreach_function_impl(impl, cs_agx3) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant ||
                intr->def.num_components != 1 || intr->def.bit_size != 32)
               continue;
            nir_def *addr = intr->src[0].ssa;
            if (nir_def_instr(addr)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(addr));
            if (alu->op != nir_op_iadd)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_uint(alu->src[s].src) ==
                      AGX_GEN10_IMAGE_EXTENT_OFFSET) {
                  nir_intrinsic_instr *other =
                     nir_src_as_intrinsic(alu->src[1 - s].src);
                  if (other &&
                      other->intrinsic ==
                         nir_intrinsic_load_from_texture_handle_agx)
                     saw_gen10_load = true;
               }
            }
         }
      }
   }
   CHECK(saw_gen10_load);

   ralloc_free(cs_agx3);
   ralloc_free(cs_agx2);
   ralloc_free(fs);
   ralloc_free(vs);
}

static void
check_agx2_precomp_direct_cs_preserves_open_fs2cs(void)
{
   /* Regression test for AGX2 coalesced FS2CS compressed-metadata reset:
    * emitting the reset precomp directly onto open_cs while cmd->current_cs.gfx
    * depends on open_cs must keep cmd->current_cs.cs == &open_cs (never closing
    * open_cs via hk_cmd_buffer_get_cs_general()) and append both the precomp
    * launch and its trailing CDM flush directly into open_cs. */
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_cs *open_cs = calloc(1, sizeof(*open_cs));
   struct hk_cs *vdm_cs = calloc(1, sizeof(*vdm_cs));
   CHECK(dev && cmd && open_cs && vdm_cs);

   dev->dev.chip = AGX_CHIP_G13G;
   dev->dev.shader_base = 0x100000000ULL;
   dev->cdm_barrier_default_mask = AGX_CDM_BARRIER_FULL_WORD;

   struct agx_precompiled_shader prog = {0};
   prog.b.workgroup = agx_workgroup(8, 8, 1);
   const unsigned prog_idx = LIBAGX_RESET_COMPRESSION_METADATA(1);
   dev->bg_eot.precomp[prog_idx] = &prog;

   cmd->vk.base.device = &dev->vk;
   uint8_t usc_mem[4096] = {0};
   uint8_t main_mem[4096] = {0};
   uint8_t cs_mem[0x4000] = {0};

   cmd->uploader.usc.map = usc_mem;
   cmd->uploader.usc.base = dev->dev.shader_base + 0x1000;
   cmd->uploader.usc.capacity = sizeof(usc_mem);
   cmd->uploader.main.map = main_mem;
   cmd->uploader.main.base = 0x200000000ULL;
   cmd->uploader.main.capacity = sizeof(main_mem);

   open_cs->cmd = cmd;
   open_cs->type = HK_CS_CDM;
   open_cs->start = cs_mem;
   open_cs->current = cs_mem;
   open_cs->end = cs_mem + sizeof(cs_mem);
   open_cs->stats.cmds = 1;
   open_cs->sync.kind = HK_SYNC_GFX;
   open_cs->cdm_flush_pending = true;

   vdm_cs->cmd = cmd;
   vdm_cs->type = HK_CS_VDM;
   vdm_cs->sync.dep[HK_SYNC_CDM].cut = open_cs;

   cmd->current_cs.cs = open_cs;
   cmd->current_cs.gfx = vdm_cs;

   const uint64_t dummy_args[4] = {0x300000000ULL, 0x1234, 64, 16};
   CHECK(hk_fs2cs_dispatch_precomp_agx2(cmd, open_cs, 8, 8, 1, prog_idx,
                                        dummy_args, sizeof(dummy_args)));
   CHECK(cmd->current_cs.cs == open_cs);
   CHECK(cmd->current_cs.gfx == vdm_cs);
   CHECK(open_cs->stats.cmds == 2);
   CHECK(open_cs->stats.flushes == 2);
   CHECK(!open_cs->cdm_flush_pending);
   CHECK(open_cs->strong_flush_end == open_cs->current);
   CHECK(open_cs->current > open_cs->start);
   CHECK(hk_fs2cs_cs_coalesceable(open_cs));

   /* Non-AGX2 chips and non-CDM streams are rejected cleanly. */
   CHECK(!hk_fs2cs_dispatch_precomp_agx2(cmd, vdm_cs, 8, 8, 1, prog_idx,
                                         dummy_args, sizeof(dummy_args)));
   dev->dev.chip = AGX_CHIP_G17G;
   CHECK(!hk_fs2cs_dispatch_precomp_agx2(cmd, open_cs, 8, 8, 1, prog_idx,
                                         dummy_args, sizeof(dummy_args)));

   free(vdm_cs);
   free(open_cs);
   free(cmd);
   free(dev);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   check_vs_eligibility();
   check_fs_eligibility();
   check_build_1tri_affine_txl_and_unswizzle();
   check_build_2tri_strip_fan_and_list();
   check_build_non_uniform_fallback_and_affine_ddx();
   check_back_face_agx_lowering();
   check_2tri_overlap_order_t1_wins();
   check_varying_primitive_id_strip();
   check_flat_f16_varying_narrowing();
   check_frag_coord_center();
   check_depth_clamp_and_clip_separation();
   check_mrt_and_color_map_remapping();
   check_blend_and_partial_writemask();
   check_clear_color_normalization();
   check_m5_indexed_read_abi();
   check_attachment_layout_feedback_guard();
   check_cs_coalesceable_guards();
   check_lod_bias_min_lod_lowering();
   check_fs2cs_raster_and_deriv_regressions();
   check_unwritten_rt_suppression();
   check_agx3b_block_store_and_chip_support();
   check_agx2_raw_tex_desc_and_chip_gate();
   check_agx2_legacy_vbo_lowering();
   check_d3d_float_rt_rtz();
   check_agx2_tex_extent_unpack();
   check_agx2_precomp_direct_cs_preserves_open_fs2cs();

   glsl_type_singleton_decref();
   return 0;
}
