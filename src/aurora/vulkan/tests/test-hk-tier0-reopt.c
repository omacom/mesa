/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host tests for cross-chip HK_TIER0_REOPT eligibility and fast_compile
 * backend compilation across AGX2 (G13/G14), AGX3B (G15/G16/G17P), AGX3C
 * (M5), and AGX3D (G18G).
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_debug.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

static void
check_cond(bool cond, const char *expr, int line)
{
   if (!cond) {
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
      exit(EXIT_FAILURE);
   }
}

#define CHECK(cond) check_cond((cond), #cond, __LINE__)

static void
test_tier0_reopt_policy(void)
{
   const struct vk_app_info game = {
      .app_name = "Game",
      .engine_name = "DXVK",
   };
   const struct vk_app_info unnamed = {0};
   const char *const names[] = {
      "fossilize_replay",
      "fossilize-replay",
      "Fossilize",
      "Fossilize-Replay",
   };

   unsetenv("HK_TIER0_REOPT");
   CHECK(hk_device_tier0_reopt_requested(&game, "game.exe"));
   CHECK(hk_device_tier0_reopt_requested(&unnamed, NULL));
   CHECK(hk_device_tier0_reopt_requested(&game, "fossilize-replay-helper"));
   CHECK(hk_device_tier0_reopt_requested(&game, "fossilize_capture"));
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      const struct vk_app_info app = {.app_name = names[i]};
      const struct vk_app_info engine = {.engine_name = names[i]};
      CHECK(!hk_device_tier0_reopt_requested(&game, names[i]));
      CHECK(!hk_device_tier0_reopt_requested(&app, NULL));
      CHECK(!hk_device_tier0_reopt_requested(&engine, "wrapper"));
   }

   setenv("HK_TIER0_REOPT", "1", 1);
   CHECK(hk_device_tier0_reopt_requested(&game, "fossilize_replay"));
   CHECK(hk_device_tier0_reopt_requested(&game, "game.exe"));
   setenv("HK_TIER0_REOPT", "0", 1);
   CHECK(!hk_device_tier0_reopt_requested(&game, "fossilize_replay"));
   CHECK(!hk_device_tier0_reopt_requested(&game, "game.exe"));
   unsetenv("HK_TIER0_REOPT");
}

static void
test_tier0_reopt_chip_matrix(void)
{
   static const enum agx_chip admitted[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D, AGX_CHIP_G18G,
   };
   static const enum agx_chip unadmitted[] = {
      AGX_CHIP_G15P, AGX_CHIP_G15D, AGX_CHIP_G16P, AGX_CHIP_G16S,
      AGX_CHIP_G16C, AGX_CHIP_G17A, AGX_CHIP_UNKNOWN,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(admitted); ++i) {
      const enum agx_chip chip = admitted[i];
      CHECK(hk_device_tier0_reopt_supported(chip, true, 0));
      CHECK(!hk_device_tier0_reopt_supported(chip, false, 0));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_SHADERDB));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_SHADERS));
      CHECK(!hk_device_tier0_reopt_supported(chip, true, AGX_DBG_NOOPT));
      CHECK(hk_device_tier0_reopt_supported(chip, true, AGX_DBG_VERBOSE));
   }

   for (unsigned i = 0; i < ARRAY_SIZE(unadmitted); ++i) {
      CHECK(!hk_device_tier0_reopt_supported(unadmitted[i], true, 0));
   }
}

static nir_shader *
build_looped_compute_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tier0_reopt_loop");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, gid, 4)));

   nir_variable *acc = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "acc");
   nir_variable *iter = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "iter");
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_push_if(&b, nir_uge_imm(&b, i, 16));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *elem_addr =
         nir_iadd(&b, addr, nir_u2u64(&b, nir_imul_imm(&b, i, 4)));
      nir_def *v = nir_load_global(&b, 1, 32, elem_addr, .align_mul = 4);
      nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc), addr, .align_mul = 4);
   return b.shader;
}

static void
test_fast_compile_cross_chip(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      const enum agx_isa_encoding enc = agx_chip_isa_encoding(chip);

      for (unsigned fast = 0; fast < 2; ++fast) {
         nir_shader *nir = build_looped_compute_nir();
         if (enc == AGX_ISA_ENCODING_AGX2)
            agx_preprocess_nir(nir);
         else
            agx_preprocess_nir_native(nir, chip);

         struct agx_shader_key key = {
            .dev = { .encoding = enc, .chip = chip },
            .reserved_preamble = 32,
            .fast_compile = fast != 0,
         };
         struct agx_shader_part part = {0};
         CHECK(agx_compile_shader_nir(nir, &key, &part));
         CHECK(part.binary != NULL && part.info.binary_size > 0);
         free(part.binary);
         ralloc_free(nir);
      }
   }
}

static void
test_texture_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "tier0_texture_loop");
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "tex");
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_txf(&b, idx, .texture_deref = deref);
   nir_txf(&b, nir_iadd_imm(&b, idx, 1), .texture_deref = deref);
   CHECK(!hk_compute_has_texture_loop(b.shader));

   nir_push_loop(&b);
   nir_push_if(&b, nir_ine_imm(&b, idx, 0));
   nir_txf(&b, idx, .texture_deref = deref);
   CHECK(!hk_compute_has_texture_loop(b.shader));
   nir_txf(&b, nir_iadd_imm(&b, idx, 1), .texture_deref = deref);
   nir_pop_if(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, NULL);
   CHECK(hk_compute_has_texture_loop(b.shader));
   ralloc_free(b.shader);
}

static void
test_reopt_budget_reservation(void)
{
   uint32_t jobs = 0;
   uint64_t bytes = 0;

   /* Single job exceeding byte cap is rejected without modifying counters. */
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 1025, 4, 1024));
   CHECK(jobs == 0 && bytes == 0);

   /* Byte cap rejection rolls back pending_jobs cleanly. */
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 600, 4, 1024));
   CHECK(jobs == 1 && bytes == 600);
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 500, 4, 1024));
   CHECK(jobs == 1 && bytes == 600);
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 424, 4, 1024));
   CHECK(jobs == 2 && bytes == 1024);

   /* Release restores exact budget. */
   hk_reopt_release(&jobs, &bytes, 600);
   hk_reopt_release(&jobs, &bytes, 424);
   CHECK(jobs == 0 && bytes == 0);

   /* Job-count cap enforced strictly. */
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(!hk_reopt_try_reserve(&jobs, &bytes, 100, 2, 1024));
   CHECK(jobs == 2 && bytes == 200);
   hk_reopt_release(&jobs, &bytes, 100);
   hk_reopt_release(&jobs, &bytes, 100);
   CHECK(jobs == 0 && bytes == 0);
}

static void
test_reopt_nested_nir_options_roundtrip(void)
{
   nir_shader_compiler_options custom_opts = agx_nir_options;
   custom_opts.bounded_ssbo_loads_whole_access = true;

   nir_shader *orig = build_looped_compute_nir();
   orig->options = &custom_opts;

   void *packed = NULL;
   size_t packed_size = 0;
   CHECK(hk_serialize_nested_nir(orig, &packed, &packed_size));
   CHECK(packed != NULL && packed_size > 0);

   nir_shader *restored = hk_deserialize_nested_nir_with_options(
      NULL, packed, packed_size, MESA_SHADER_COMPUTE, &custom_opts);
   free(packed);
   CHECK(restored != NULL);
   CHECK(restored->options == &custom_opts);
   CHECK(restored->info.stage == MESA_SHADER_COMPUTE);
   CHECK(restored->info.workgroup_size[0] == 32);

   ralloc_free(restored);
   ralloc_free(orig);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_tier0_reopt_policy();
   test_tier0_reopt_chip_matrix();
   test_fast_compile_cross_chip();
   test_texture_loop();
   test_reopt_budget_reservation();
   test_reopt_nested_nir_options_roundtrip();
   glsl_type_singleton_decref();
   puts("PASS hk_tier0_reopt");
   return 0;
}
