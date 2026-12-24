/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_select_load:
 *  - rejects scalar bcsel selecting different components of two vector loads
 *  - rejects vector bcsel whose lane 0 selects mismatched components
 *  - rejects loads whose index operands have mismatched bit sizes
 *  - rejects non-reorderable load_agx
 *  - folds scalar and vector bcsel over matching components and index widths
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_intrinsic(const nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static void
test_reject_scalar_mismatched_components(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_scalar_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);

   /* Component 0 on true side (.x) vs component 1 on false side (.y). */
   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 0), nir_channel(&b, lf, 1));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_vector_lane0_mismatched_components(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_vec_lane0_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);

   /* Lane 0 mismatches (.x vs .y) while lane 1 matches (.z vs .z). */
   nir_def *t_vec = nir_vec2(&b, nir_channel(&b, lt, 0), nir_channel(&b, lt, 2));
   nir_def *f_vec = nir_vec2(&b, nir_channel(&b, lf, 1), nir_channel(&b, lf, 2));
   nir_def *sel = nir_bcsel(&b, cond, t_vec, f_vec);
   nir_store_global(&b, sel, base, .write_mask = 0x3, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_mismatched_index_bit_size(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_index_bitsize_mismatch");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx16 = nir_u2u16(&b, nir_channel(&b, gid, 0));
   nir_def *idx32 = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_agx(&b, 4, 32, base, idx16,
                              .access = ACCESS_CAN_REORDER,
                              .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_agx(&b, 4, 32, base, idx32,
                              .access = ACCESS_CAN_REORDER,
                              .format = PIPE_FORMAT_R32_UINT);

   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 0), nir_channel(&b, lf, 0));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_reject_non_reorderable_load(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_non_reorderable");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt =
      nir_load_agx(&b, 4, 32, base, idx_t, .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf =
      nir_load_agx(&b, 4, 32, base, idx_f, .format = PIPE_FORMAT_R32_UINT);

   nir_def *sel =
      nir_bcsel(&b, cond, nir_channel(&b, lt, 1), nir_channel(&b, lf, 1));
   nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

   nir_validate_shader(b.shader, "before");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 2);

   ralloc_free(b.shader);
}

static void
test_fold_matching_scalar_and_vector_components(void)
{
   /* Scalar select on matching non-zero component (.y). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_scalar_match");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx_t = nir_channel(&b, gid, 0);
      nir_def *idx_f = nir_channel(&b, gid, 1);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      nir_def *lt = nir_load_constant_agx(&b, 4, 32, base, idx_t,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_def *lf = nir_load_constant_agx(&b, 4, 32, base, idx_f,
                                          .format = PIPE_FORMAT_R32_UINT);

      nir_def *sel =
         nir_bcsel(&b, cond, nir_channel(&b, lt, 1), nir_channel(&b, lf, 1));
      nir_intrinsic_instr *store =
         nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 1);

      nir_scalar stored = nir_scalar_resolved(store->src[0].ssa, 0);
      CHECK(nir_scalar_is_intrinsic(stored));
      CHECK(nir_scalar_intrinsic_op(stored) == nir_intrinsic_load_constant_agx);
      CHECK(stored.comp == 1);

      ralloc_free(b.shader);
   }

   /* Vector select on matching swizzled components (.zx). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_vector_match");

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx_t = nir_channel(&b, gid, 0);
      nir_def *idx_f = nir_channel(&b, gid, 1);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      nir_def *lt = nir_load_agx(&b, 4, 32, base, idx_t,
                                 .access = ACCESS_CAN_REORDER,
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *lf = nir_load_agx(&b, 4, 32, base, idx_f,
                                 .access = ACCESS_CAN_REORDER,
                                 .format = PIPE_FORMAT_R32_UINT);

      nir_def *t_vec =
         nir_vec2(&b, nir_channel(&b, lt, 2), nir_channel(&b, lt, 0));
      nir_def *f_vec =
         nir_vec2(&b, nir_channel(&b, lf, 2), nir_channel(&b, lf, 0));
      nir_def *sel = nir_bcsel(&b, cond, t_vec, f_vec);
      nir_intrinsic_instr *store =
         nir_store_global(&b, sel, base, .write_mask = 0x3, .align_mul = 4);

      nir_validate_shader(b.shader, "before");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_agx) == 1);

      nir_scalar s0 = nir_scalar_resolved(store->src[0].ssa, 0);
      nir_scalar s1 = nir_scalar_resolved(store->src[0].ssa, 1);
      CHECK(nir_scalar_is_intrinsic(s0) && s0.comp == 2);
      CHECK(nir_scalar_is_intrinsic(s1) && s1.comp == 0);
      CHECK(s0.def == s1.def);

      ralloc_free(b.shader);
   }
}

static unsigned
count_tex(const nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
make_tex2d(nir_builder *b, nir_texop op, nir_def *coord, unsigned tex_idx)
{
   const bool has_lod = (op == nir_texop_txl || op == nir_texop_txf);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, has_lod ? 2 : 1);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (has_lod) {
      nir_def *lod =
         op == nir_texop_txf ? nir_imm_int(b, 0) : nir_imm_float(b, 0.0f);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   }
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static void
test_reject_both_loads_live_no_duplication(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_no_dup");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *idx_t = nir_channel(&b, gid, 0);
   nir_def *idx_f = nir_channel(&b, gid, 1);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

   nir_def *lt = nir_load_constant_agx(&b, 1, 32, base, idx_t,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 1, 32, base, idx_f,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *sum = nir_iadd(&b, lt, lf);
   nir_def *sel = nir_bcsel(&b, cond, lt, lf);
   nir_store_global(&b, nir_vec2(&b, sum, sel), base, .write_mask = 0x3,
                    .align_mul = 4);

   nir_validate_shader(b.shader, "before no_dup");
   CHECK(!agx_nir_opt_select_load(b.shader));
   nir_validate_shader(b.shader, "after no_dup");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 2);
   ralloc_free(b.shader);
}

static void
test_fold_different_base_same_index(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "select_load_diff_base");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base_a = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *base_b = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

   nir_def *lt = nir_load_constant_agx(&b, 4, 32, base_a, idx,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, base_b, idx,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *sel = nir_bcsel(&b, cond, lt, lf);
   nir_store_global(&b, sel, base_a, .write_mask = 0xf, .align_mul = 4);

   nir_validate_shader(b.shader, "before diff_base");
   CHECK(agx_nir_opt_select_load(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after diff_base");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) == 1);
   ralloc_free(b.shader);
}

static void
test_ray_constant_bases(const uint8_t *module, bool nested, bool same_base,
                        bool uniform_cond, bool loop)
{
   const nir_shader_compiler_options opts = {
      .max_unroll_iterations_nested = nested ? 4 : 0,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &opts, "select_load_ray");
   b.shader->info.internal = false;
   if (module)
      memcpy(b.shader->info.source_blake3, module,
             sizeof(b.shader->info.source_blake3));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *value = uniform_cond ? nir_load_preamble(&b, 1, 32, .base = 8)
                                 : nir_channel(&b, gid, 0);
   nir_def *cond = nir_ine_imm(&b, value, 0);
   nir_def *a = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *z = same_base ? a : nir_load_preamble(&b, 1, 64, .base = 4);
   if (loop) {
      nir_push_loop(&b);
      nir_def *coord = nir_trim_vector(&b, gid, 2);
      make_tex2d(&b, nir_texop_txf, coord, 0);
      make_tex2d(&b, nir_texop_txf, coord, 1);
   }
   nir_def *lt = nir_load_constant_agx(&b, 4, 32, a, nir_imm_int(&b, 0),
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *lf = nir_load_constant_agx(&b, 4, 32, z, nir_imm_int(&b, 4),
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_store_global(&b, nir_bcsel(&b, cond, lt, lf), a, .write_mask = 0xf,
                    .align_mul = 4);

   if (loop) {
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }

   nir_validate_shader(b.shader, "before ray constant bases");
   const bool fold = same_base ||
                     ((!loop || uniform_cond) && (!module || !nested));
   CHECK(agx_nir_opt_select_load(b.shader) == fold);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after ray constant bases");
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_constant_agx) ==
         (fold ? 1 : 2));
   ralloc_free(b.shader);
}

static void
test_ray_select_policy(void)
{
   static const uint8_t ray4[32] = {
      0x13, 0x29, 0x52, 0x58, 0x8f, 0x1c, 0x57, 0x8c,
      0x91, 0x8a, 0x55, 0xe6, 0x0e, 0xa6, 0xb1, 0x88,
      0x8f, 0x84, 0xdc, 0xc5, 0x67, 0xb5, 0x5d, 0x7e,
      0x73, 0x49, 0xd7, 0x14, 0xeb, 0xd7, 0x2e, 0x55,
   };
   static const uint8_t ray3[32] = {
      0xce, 0xaf, 0x0f, 0xf8, 0x85, 0x4a, 0x19, 0x72,
      0x18, 0xd7, 0x34, 0xdd, 0x47, 0x75, 0xef, 0x70,
      0xe0, 0x91, 0xac, 0xfe, 0x0c, 0xee, 0x06, 0xb8,
      0x46, 0x1a, 0xa4, 0xab, 0x49, 0x7c, 0x1c, 0x23,
   };

   /* Moving the base selection into the unrolled loop keeps two addresses
    * live across the samples. Same-base index selection should still fold.
    */
   const uint8_t *modules[] = {ray3, ray4, NULL};
   for (unsigned i = 0; i < ARRAY_SIZE(modules); ++i) {
      for (unsigned nested = 0; nested < 2; ++nested) {
         for (unsigned uniform = 0; uniform < 2; ++uniform) {
            for (unsigned loop = 0; loop < 2; ++loop) {
               test_ray_constant_bases(modules[i], nested, false, uniform, loop);
               test_ray_constant_bases(modules[i], nested, true, uniform, loop);
            }
         }
      }
   }
}

static void
test_fold_reorderable_shared_load(void)
{
   for (unsigned reorder = 0; reorder < 2; ++reorder) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_load_shared");
      b.shader->info.shared_size = 256;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off_t = nir_ishl_imm(&b, nir_channel(&b, gid, 0), 2);
      nir_def *off_f = nir_ishl_imm(&b, nir_channel(&b, gid, 1), 2);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 2), 0);

      enum gl_access_qualifier acc =
         reorder ? ACCESS_CAN_REORDER : (enum gl_access_qualifier)0;
      nir_def *lt = nir_load_shared(&b, 1, 32, off_t, .access = acc,
                                    .align_mul = 4);
      nir_def *lf = nir_load_shared(&b, 1, 32, off_f, .access = acc,
                                    .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared");
      CHECK(agx_nir_opt_select_load(b.shader) == (bool)reorder);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after shared");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) ==
            (reorder ? 1u : 2u));
      ralloc_free(b.shader);
   }
}

static void
test_fold_explicit_lod_tex_and_guards(void)
{
   /* 1. Positive: two txl differing only in coord collapse into 1 txl. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_txl");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

      nir_def *t0 = make_tex2d(&b, nir_texop_txl, uv0, 0);
      nir_def *t1 = make_tex2d(&b, nir_texop_txl, uv1, 0);
      nir_def *sel = nir_bcsel(&b, cond, t0, t1);
      nir_store_global(&b, sel, base, .write_mask = 0xf, .align_mul = 4);

      nir_validate_shader(b.shader, "before tex_txl");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after tex_txl");
      CHECK(count_tex(b.shader) == 1);
      ralloc_free(b.shader);
   }

   /* 2. Negative controls: implicit-derivative tex, intervening store,
    *    differing texture_index, or surviving extra use must stay 2 tex ops. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_neg");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

      nir_texop op = mode == 0 ? nir_texop_tex : nir_texop_txl;
      nir_def *t0 = make_tex2d(&b, op, uv0, 0);
      nir_def *t1 = make_tex2d(&b, op, uv1, mode == 2 ? 1 : 0);
      if (mode == 1)
         nir_store_global(&b, nir_imm_int(&b, 0), base, .write_mask = 0x1,
                          .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, t0, t1);
      if (mode == 3)
         sel = nir_fadd(&b, sel, t0);
      nir_store_global(&b, sel, base, .write_mask = 0xf, .align_mul = 4);

      nir_validate_shader(b.shader, "before tex_neg");
      CHECK(!agx_nir_opt_select_load(b.shader));
      nir_validate_shader(b.shader, "after tex_neg");
      CHECK(count_tex(b.shader) == 2);
      ralloc_free(b.shader);
   }
}

static void
test_fold_scalarized_vec4_tex_and_reject_mismatched_sibling(void)
{
   /* Positive: 4 scalarized bcsels (including inot-inverted condition and one
    * lane in a dominated child if) collapse 2 vec4 txl fetches into 1 without
    * relying on CSE. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_scalarized_vec4");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);
      nir_def *ncond = nir_inot(&b, cond);

      nir_def *t0 = make_tex2d(&b, nir_texop_txl, uv0, 0);
      nir_def *t1 = make_tex2d(&b, nir_texop_txl, uv1, 0);

      nir_def *r0 =
         nir_bcsel(&b, cond, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0));
      nir_def *r1 =
         nir_bcsel(&b, ncond, nir_channel(&b, t1, 1), nir_channel(&b, t0, 1));
      nir_def *r2 =
         nir_bcsel(&b, cond, nir_channel(&b, t0, 2), nir_channel(&b, t1, 2));
      nir_store_global(&b, nir_vec3(&b, r0, r1, r2), base, .write_mask = 0x7,
                       .align_mul = 4);

      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, pos, 1), 8.0f));
      nir_def *r3 =
         nir_bcsel(&b, ncond, nir_channel(&b, t1, 3), nir_channel(&b, t0, 3));
      nir_store_global(&b, r3, nir_iadd_imm(&b, base, 16), .write_mask = 0x1,
                       .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_validate_shader(b.shader, "before scalarized_vec4");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after scalarized_vec4");
      CHECK(count_tex(b.shader) == 1);
      ralloc_free(b.shader);
   }

   /* Negative: a mismatched sibling bcsel (t0.x vs t1.y) keeps both original
    * texture fetches alive, so rewriting the matching lane would turn 2 tex
    * ops into 3. Must refuse and leave 2 tex ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, NULL, "select_tex_mismatch_sibling");
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *uv0 = nir_trim_vector(&b, pos, 2);
      nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.25f);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

      nir_def *t0 = make_tex2d(&b, nir_texop_txl, uv0, 0);
      nir_def *t1 = make_tex2d(&b, nir_texop_txl, uv1, 0);

      nir_def *r0 =
         nir_bcsel(&b, cond, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0));
      nir_def *r1 =
         nir_bcsel(&b, cond, nir_channel(&b, t0, 0), nir_channel(&b, t1, 1));
      nir_store_global(&b, nir_vec2(&b, r0, r1), base, .write_mask = 0x3,
                       .align_mul = 4);

      nir_validate_shader(b.shader, "before mismatch_sibling");
      CHECK(!agx_nir_opt_select_load(b.shader));
      nir_validate_shader(b.shader, "after mismatch_sibling");
      CHECK(count_tex(b.shader) == 2);
      ralloc_free(b.shader);
   }
}

static void
test_fold_txd_and_reordered_tex_srcs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "select_tex_txd_reordered");
   nir_def *pos = nir_load_frag_coord(&b);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *uv0 = nir_trim_vector(&b, pos, 2);
   nir_def *uv1 = nir_fadd_imm(&b, uv0, 0.5f);
   nir_def *ddx0 = nir_imm_vec2(&b, 0.01f, 0.0f);
   nir_def *ddx1 = nir_imm_vec2(&b, 0.02f, 0.0f);
   nir_def *ddy0 = nir_imm_vec2(&b, 0.0f, 0.01f);
   nir_def *ddy1 = nir_imm_vec2(&b, 0.0f, 0.02f);
   nir_def *cond = nir_flt_imm(&b, nir_channel(&b, pos, 0), 16.0f);

   nir_tex_instr *t0 = nir_tex_instr_create(b.shader, 3);
   t0->op = nir_texop_txd;
   t0->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t0->dest_type = nir_type_float32;
   t0->coord_components = 2;
   t0->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv0);
   t0->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx0);
   t0->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy0);
   nir_def_init(&t0->instr, &t0->def, 4, 32);
   nir_builder_instr_insert(&b, &t0->instr);

   /* Same txd op with srcs in a different order. */
   nir_tex_instr *t1 = nir_tex_instr_create(b.shader, 3);
   t1->op = nir_texop_txd;
   t1->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t1->dest_type = nir_type_float32;
   t1->coord_components = 2;
   t1->src[0] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy1);
   t1->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, uv1);
   t1->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx1);
   nir_def_init(&t1->instr, &t1->def, 4, 32);
   nir_builder_instr_insert(&b, &t1->instr);

   nir_def *sel = nir_bcsel(&b, cond, &t0->def, &t1->def);
   nir_store_global(&b, sel, base, .write_mask = 0xf, .align_mul = 4);

   nir_validate_shader(b.shader, "before txd");
   CHECK(agx_nir_opt_select_load(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after txd");
   CHECK(count_tex(b.shader) == 1);
   ralloc_free(b.shader);
}

static void
test_fold_shared_ping_pong_diff_base_and_align_guard(void)
{
   for (unsigned aligned = 0; aligned < 2; ++aligned) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_shared_ping_pong");
      b.shader->info.shared_size = 256;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_ishl_imm(&b, nir_channel(&b, gid, 0), 2);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

      unsigned align_mul = aligned ? 4u : 16u;
      int base_f = aligned ? 64 : 4;
      nir_def *lt = nir_load_shared(&b, 1, 32, off, .base = 0,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = align_mul);
      nir_def *lf = nir_load_shared(&b, 1, 32, off, .base = base_f,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = align_mul);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared_ping_pong");
      CHECK(agx_nir_opt_select_load(b.shader) == (bool)aligned);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after shared_ping_pong");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) ==
            (aligned ? 1u : 2u));
      ralloc_free(b.shader);
   }
}

static void
test_fold_shared_element_index_scaling_and_guards(void)
{
   /* Case A: AGX3 element-indexed 16-bit offset on 32-bit load_shared:
    * 64-byte base delta must scale by 64 / 4 = 16 elements (not 64). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_shared_elem_idx");
      b.shader->info.shared_size = 256;
      b.shader->info.shared_element_index_agx = true;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *elem_idx = nir_u2u16(&b, nir_channel(&b, gid, 0));
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

      nir_def *lt = nir_load_shared(&b, 1, 32, elem_idx, .base = 0,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 4);
      nir_def *lf = nir_load_shared(&b, 1, 32, elem_idx, .base = 64,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared_elem_idx");
      CHECK(agx_nir_opt_select_load(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after shared_elem_idx");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) == 1u);

      /* Verify the emitted load_shared offset adds bcsel(cond, 0u16, 16u16). */
      bool found_scaled_16 = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_shared)
                  continue;
               CHECK(nir_intrinsic_base(intr) == 0);
               nir_alu_instr *add = nir_def_as_alu_or_null(intr->src[0].ssa);
               if (!add || add->op != nir_op_iadd)
                  continue;
               for (unsigned s = 0; s < 2; ++s) {
                  nir_alu_instr *bsel =
                     nir_def_as_alu_or_null(add->src[s].src.ssa);
                  if (!bsel || bsel->op != nir_op_bcsel)
                     continue;
                  if (nir_src_is_const(bsel->src[1].src) &&
                      nir_src_is_const(bsel->src[2].src) &&
                      nir_src_as_uint(bsel->src[1].src) == 0u &&
                      nir_src_as_uint(bsel->src[2].src) == 16u) {
                     found_scaled_16 = true;
                  }
               }
            }
         }
      }
      CHECK(found_scaled_16);
      ralloc_free(b.shader);
   }

   /* Case B (negative): delta % (bit_size / 8) != 0 must be rejected even when
    * align_mul divides delta (e.g. delta = 66, align_mul = 2, bit_size = 32). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_shared_elem_misaligned");
      b.shader->info.shared_size = 256;
      b.shader->info.shared_element_index_agx = true;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *elem_idx = nir_u2u16(&b, nir_channel(&b, gid, 0));
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

      nir_def *lt = nir_load_shared(&b, 1, 32, elem_idx, .base = 0,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 2);
      nir_def *lf = nir_load_shared(&b, 1, 32, elem_idx, .base = 66,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 2);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared_elem_misaligned");
      CHECK(!agx_nir_opt_select_load(b.shader));
      nir_validate_shader(b.shader, "after shared_elem_misaligned");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) == 2u);
      ralloc_free(b.shader);
   }

   /* Case C (negative): scaled delta exceeding 16-bit offset range must be
    * rejected rather than truncating in nir_imm_intN_t. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, NULL, "select_shared_elem_overflow");
      b.shader->info.shared_size = 300000;
      b.shader->info.shared_element_index_agx = true;
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *elem_idx = nir_u2u16(&b, nir_channel(&b, gid, 0));
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, gid, 1), 0);

      nir_def *lt = nir_load_shared(&b, 1, 32, elem_idx, .base = 0,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 4);
      nir_def *lf = nir_load_shared(&b, 1, 32, elem_idx, .base = 262144,
                                    .access = ACCESS_CAN_REORDER,
                                    .align_mul = 4);
      nir_def *sel = nir_bcsel(&b, cond, lt, lf);
      nir_store_global(&b, sel, base, .write_mask = 0x1, .align_mul = 4);

      nir_validate_shader(b.shader, "before shared_elem_overflow");
      CHECK(!agx_nir_opt_select_load(b.shader));
      nir_validate_shader(b.shader, "after shared_elem_overflow");
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_shared) == 2u);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   test_reject_scalar_mismatched_components();
   test_reject_vector_lane0_mismatched_components();
   test_reject_mismatched_index_bit_size();
   test_reject_non_reorderable_load();
   test_fold_matching_scalar_and_vector_components();
   test_reject_both_loads_live_no_duplication();
   test_fold_different_base_same_index();
   test_ray_select_policy();
   test_fold_reorderable_shared_load();
   test_fold_explicit_lod_tex_and_guards();
   test_fold_scalarized_vec4_tex_and_reject_mismatched_sibling();
   test_fold_txd_and_reordered_tex_srcs();
   test_fold_shared_ping_pong_diff_base_and_align_guard();
   test_fold_shared_element_index_scaling_and_guards();

   if (failures) {
      fprintf(stderr, "test-opt-select-load: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   printf("test-opt-select-load: all checks passed\n");
   return EXIT_SUCCESS;
}
