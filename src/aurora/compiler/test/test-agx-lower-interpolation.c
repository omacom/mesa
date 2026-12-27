/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Regression tests for non-intrinsic barycentric sources on
 * load_interpolated_input (e.g. from loop peeling / LCSSA / dead CF /
 * scalarized phis / bcsel) reaching agx_nir_lower_interpolation(). */

#include "agx_compile.h"
#include "compiler/nir/nir_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static bool
is_barycentric_op(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_model:
      return true;
   default:
      return false;
   }
}

static void
assert_all_interp_loads_have_direct_bary(nir_shader *s, bool forbid_at_offset)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
               continue;

            nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
            CHECK(bary != NULL);
            CHECK(is_barycentric_op(bary->intrinsic));
            if (forbid_at_offset)
               CHECK(bary->intrinsic !=
                     nir_intrinsic_load_barycentric_at_offset);
         }
      }
   }
}

static unsigned
count_intrinsics(nir_shader *s, nir_intrinsic_op op)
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

static nir_io_semantics
var0_sem(void)
{
   return (nir_io_semantics){
      .location = VARYING_SLOT_VAR0,
      .num_slots = 1,
   };
}

static nir_io_semantics
out0_sem(void)
{
   return (nir_io_semantics){
      .location = FRAG_RESULT_DATA0,
      .num_slots = 1,
   };
}

static nir_builder
init_fs(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.io_lowered = true;
   return b;
}

/* Reproduces the exact GPL crash path: opt_peel_loop_initial_if() inside
 * nir_opt_if() peels a loop header containing load_barycentric_* whose
 * consumer load_interpolated_input sits after the initial if. Without
 * monolithic nir_opt_varyings_bulk's nir_opts() cleanup, a phi on src[0]
 * would reach nir_shader_gather_info() and agx_nir_lower_interpolation(). */
static void
test_opt_if_loop_peel_barycentric(bool at_offset)
{
   nir_builder b = init_fs(at_offset ? "opt_if_peel_at_offset"
                                     : "opt_if_peel_pixel");

   nir_def *cond_in = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);
   nir_def *init_true = nir_imm_true(&b);
   nir_def *init_val = nir_imm_float(&b, 0.0f);
   nir_def *off_init = nir_imm_vec2(&b, 0.25f, -0.25f);
   nir_block *pre_block = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *first_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&first_phi->instr, &first_phi->def, 1, 1);
   nir_phi_instr_add_src(first_phi, pre_block, init_true);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre_block, init_val);

   /* Placed in header_block, consumed after the initial if below. */
   nir_def *bary =
      at_offset
         ? nir_load_barycentric_at_offset(&b, 32, off_init,
                                          .interp_mode = INTERP_MODE_SMOOTH)
         : nir_load_barycentric_pixel(&b, 32,
                                      .interp_mode = INTERP_MODE_SMOOTH);

   nir_if *nif = nir_push_if(&b, &first_phi->def);
   nir_def *t_val = nir_fadd_imm(&b, &acc_phi->def, 1.0f);
   nir_push_else(&b, nif);
   nir_def *e_val = nir_fadd_imm(&b, &acc_phi->def, 2.0f);
   nir_pop_if(&b, nif);
   nir_def *step = nir_if_phi(&b, t_val, e_val);

   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_def *next_acc = nir_fadd(&b, step, v);

   nir_break_if(&b, nir_ior(&b, cond_in, nir_fge_imm(&b, next_acc, 10.0f)));

   nir_block *cont_block = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(first_phi, cont_block, nir_imm_false(&b));
   nir_phi_instr_add_src(acc_phi, cont_block, next_acc);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &first_phi->instr);
   nir_builder_instr_insert(&b, &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_output(&b, next_acc, nir_imm_int(&b, 0),
                    .src_type = nir_type_float32, .write_mask = 1,
                    .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before nir_opt_if");

   bool opt_progress = nir_opt_if(b.shader, nir_opt_if_optimize_phi_true_false |
                                               nir_opt_if_avoid_64bit_phis);
   CHECK(opt_progress);
   nir_validate_shader(b.shader, "after nir_opt_if");

   /* nir_opt_if must keep barycentric sources direct so gather_info still
    * classifies VAR0 as perspective (never silently misclassified as flat). */
   assert_all_interp_loads_have_direct_bary(b.shader, false);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   CHECK(b.shader->info.perspective_varyings & VARYING_BIT_VAR(0));

   agx_nir_lower_interpolation(b.shader, true, true);
   nir_validate_shader(b.shader, "after agx_nir_lower_interpolation");
   assert_all_interp_loads_have_direct_bary(b.shader, true);
   if (at_offset)
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_coefficients_agx) > 0);

   ralloc_free(b.shader);
}

static void
test_to_lcssa_barycentric(bool at_offset)
{
   nir_builder b = init_fs(at_offset ? "lcssa_at_offset" : "lcssa_pixel");

   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);
   nir_def *off = nir_imm_vec2(&b, 0.125f, 0.25f);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *bary =
      at_offset
         ? nir_load_barycentric_at_offset(&b, 32, off,
                                          .interp_mode = INTERP_MODE_SMOOTH)
         : nir_load_barycentric_pixel(&b, 32,
                                      .interp_mode = INTERP_MODE_SMOOTH);
   nir_break_if(&b, cond);
   nir_pop_loop(&b, loop);

   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before lcssa");
   nir_convert_to_lcssa(b.shader, false, false);
   nir_validate_shader(b.shader, "after lcssa");

   assert_all_interp_loads_have_direct_bary(b.shader, false);
   agx_nir_lower_interpolation(b.shader, true, true);
   nir_validate_shader(b.shader, "after lcssa interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_undef_barycentric(void)
{
   nir_builder b = init_fs("undef_bary");
   nir_def *undef_bary = nir_undef(&b, 2, 32);
   nir_def *v = nir_load_interpolated_input(
      &b, 2, 32, undef_bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 3, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before undef interp");
   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after undef interp");
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_interpolated_input) == 0);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_phi_same_barycentric(bool at_offset)
{
   nir_builder b = init_fs(at_offset ? "phi_same_at_offset" : "phi_same_pixel");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *b_then =
      at_offset
         ? nir_load_barycentric_at_offset(&b, 32, nir_imm_vec2(&b, 0.1f, 0.2f),
                                          .interp_mode = INTERP_MODE_SMOOTH)
         : nir_load_barycentric_pixel(&b, 32,
                                      .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_else(&b, nif);
   nir_def *b_else =
      at_offset
         ? nir_load_barycentric_at_offset(&b, 32, nir_imm_vec2(&b, -0.1f, -0.2f),
                                          .interp_mode = INTERP_MODE_SMOOTH)
         : nir_load_barycentric_pixel(&b, 32,
                                      .interp_mode = INTERP_MODE_SMOOTH);
   nir_pop_if(&b, nif);

   nir_def *bary = nir_if_phi(&b, b_then, b_else);
   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before phi_same interp");
   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after phi_same interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);
   if (at_offset)
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_coefficients_agx) > 0);
   else
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_interpolated_input) == 1);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_phi_mixed_barycentric(void)
{
   nir_builder b = init_fs("phi_mixed_bary");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *b_then = nir_load_barycentric_at_offset(
      &b, 32, nir_imm_vec2(&b, 0.25f, 0.0f), .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_else(&b, nif);
   nir_def *b_else =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_pop_if(&b, nif);

   nir_def *bary = nir_if_phi(&b, b_then, b_else);
   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before phi_mixed interp");
   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after phi_mixed interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_coefficients_agx) > 0);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_interpolated_input) >= 1);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_bcsel_and_mov_barycentric(void)
{
   nir_builder b = init_fs("bcsel_mov_bary");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);
   nir_def *b_off = nir_load_barycentric_at_offset(
      &b, 32, nir_imm_vec2(&b, 0.5f, 0.5f), .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *b_pix =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *sel = nir_bcsel(&b, cond, b_off, nir_mov(&b, b_pix));

   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, sel, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before bcsel interp");
   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after bcsel interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);
   CHECK(count_intrinsics(b.shader, nir_intrinsic_load_coefficients_agx) > 0);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_scalarized_phi_vec2(void)
{
   nir_builder b = init_fs("scalarized_phi_vec2");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *b_then =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_else(&b, nif);
   nir_def *b_else =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_pop_if(&b, nif);

   nir_def *bary = nir_if_phi(&b, b_then, b_else);
   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   /* Simulate agx_preprocess_nir_internal() scalarizing a vec2 barycentric phi. */
   nir_lower_all_phis_to_scalar(b.shader);
   nir_validate_shader(b.shader, "after lower_all_phis_to_scalar");

   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after scalarized vec2 interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);

   ralloc_free(b.shader);
}

static void
test_opt_loop_peel_initial_break_barycentric(void)
{
   nir_builder b = init_fs("opt_loop_peel_break");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);
   nir_def *init_val = nir_imm_float(&b, 0.0f);
   nir_block *pre_block = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre_block, init_val);

   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_break_if(&b, nir_ior(&b, cond, nir_fge_imm(&b, &acc_phi->def, 4.0f)));

   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_def *next_acc = nir_fadd(&b, &acc_phi->def, v);

   nir_block *cont_block = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(acc_phi, cont_block, next_acc);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_output(&b, &acc_phi->def, nir_imm_int(&b, 0),
                    .src_type = nir_type_float32, .write_mask = 1,
                    .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before nir_opt_loop");
   nir_opt_loop(b.shader);
   nir_validate_shader(b.shader, "after nir_opt_loop");

   assert_all_interp_loads_have_direct_bary(b.shader, false);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   CHECK(b.shader->info.perspective_varyings & VARYING_BIT_VAR(0));

   agx_nir_lower_interpolation(b.shader, true, true);
   nir_validate_shader(b.shader, "after opt_loop interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_phi_with_undef_edge(bool at_offset)
{
   nir_builder b =
      init_fs(at_offset ? "phi_undef_at_offset" : "phi_undef_pixel");
   nir_def *cond = nir_ine_imm(&b, nir_load_front_face(&b, 1), 0);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *b_then =
      at_offset
         ? nir_load_barycentric_at_offset(&b, 32, nir_imm_vec2(&b, 0.25f, 0.0f),
                                          .interp_mode = INTERP_MODE_SMOOTH)
         : nir_load_barycentric_pixel(&b, 32,
                                      .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_else(&b, nif);
   nir_def *b_else = nir_undef(&b, 2, 32);
   nir_pop_if(&b, nif);

   nir_def *bary = nir_if_phi(&b, b_then, b_else);
   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_store_output(&b, v, nir_imm_int(&b, 0), .src_type = nir_type_float32,
                    .write_mask = 1, .io_semantics = out0_sem());

   nir_validate_shader(b.shader, "before phi_undef interp");
   CHECK(agx_nir_lower_interpolation(b.shader, true, true));
   nir_validate_shader(b.shader, "after phi_undef interp");
   assert_all_interp_loads_have_direct_bary(b.shader, true);
   if (at_offset)
      CHECK(count_intrinsics(b.shader, nir_intrinsic_load_coefficients_agx) > 0);

   ralloc_free(b.shader);
}

static void
test_lower_interpolation_end_to_end_compile(enum agx_chip chip)
{
   nir_builder b = init_fs("end_to_end_gpl_peel");
   nir_def *cond = nir_load_back_face_agx(&b, 1);

   nir_if *nif = nir_push_if(&b, cond);
   nir_def *b_then = nir_load_barycentric_at_offset(
      &b, 32, nir_imm_vec2(&b, 0.25f, -0.25f),
      .interp_mode = INTERP_MODE_SMOOTH);
   nir_push_else(&b, nif);
   nir_def *b_else =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_pop_if(&b, nif);

   nir_def *bary = nir_if_phi(&b, b_then, b_else);
   nir_def *v = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = var0_sem());
   nir_export_agx(&b, v, .base = 0);

   CHECK(agx_nir_lower_interpolation(b.shader, agx_chip_agx3_path(chip),
                                     agx_chip_clipped_barycentrics(chip)));
   nir_validate_shader(b.shader, "before agx_compile_shader_nir");

   struct agx_shader_key key = {
      .dev = {
         .chip = chip,
         .encoding = agx_chip_isa_encoding(chip),
         .emit_agx3d = agx_chip_is_agx3d(chip),
      },
      .no_preamble = true,
   };
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.binary != NULL && out.info.binary_size > 0);
   free(out.binary);
   ralloc_free(b.shader);
}

int
main(void)
{
   test_opt_if_loop_peel_barycentric(false);
   test_opt_if_loop_peel_barycentric(true);
   test_opt_loop_peel_initial_break_barycentric();
   test_to_lcssa_barycentric(false);
   test_to_lcssa_barycentric(true);
   test_lower_interpolation_undef_barycentric();
   test_lower_interpolation_phi_same_barycentric(false);
   test_lower_interpolation_phi_same_barycentric(true);
   test_lower_interpolation_phi_with_undef_edge(false);
   test_lower_interpolation_phi_with_undef_edge(true);
   test_lower_interpolation_phi_mixed_barycentric();
   test_lower_interpolation_bcsel_and_mov_barycentric();
   test_lower_interpolation_scalarized_phi_vec2();
   test_lower_interpolation_end_to_end_compile(AGX_CHIP_G13G);
   test_lower_interpolation_end_to_end_compile(AGX_CHIP_G16S);
   test_lower_interpolation_end_to_end_compile(AGX_CHIP_G17G);
   printf("agx_lower_interpolation: all tests passed\n");
   return 0;
}
