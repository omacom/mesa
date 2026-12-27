/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile.h"
#include "agx_linker.h"
#include "nir_builder.h"
#include "util/format/u_formats.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static unsigned
count_alu(nir_shader *s, nir_op op, unsigned bit_size)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == op && (!bit_size || alu->def.bit_size == bit_size))
               n++;
         }
      }
   }
   return n;
}

static bool
compile_epilog(nir_shader *shader, enum agx_chip chip, unsigned nr_samples,
               unsigned *out_instrs)
{
   const bool g18g = agx_chip_is_agx3d(chip);
   if (g18g)
      agx_preprocess_nir_g18g(shader);
   else
      agx_preprocess_nir(shader);

   struct agx_shader_key backend_key = {
      .fs.nr_samples = nr_samples,
      .secondary = true,
      .no_preamble = true,
   };
   agx_device_key_set_target(&backend_key.dev, chip);

   struct agx_shader_part part = {0};
   const bool ok = agx_compile_shader_nir(shader, &backend_key, &part);
   if (out_instrs)
      *out_instrs = part.info.stats.instrs;
   free(part.binary);
   return ok;
}

static struct agx_fs_epilog_key
make_key(enum agx_chip chip, enum pipe_format fmt, bool size_32, bool blend_add,
         unsigned nr_samples, bool d3d_clamp)
{
   struct agx_fs_epilog_key key = {
      .link = {
         .loc_written = 1,
         .size_32 = size_32 ? 1 : 0,
      },
      .nr_samples = nr_samples,
      .d3d_clamp_float_rt = d3d_clamp,
   };
   for (unsigned i = 0; i < 8; ++i)
      key.remap[i] = -1;
   key.remap[0] = 0;
   key.rt_formats[0] = fmt;
   key.blend.rt[0] = (struct agx_blend_rt_key){
      .colormask = 0xf,
      .mode = agx_pack_blend_standard(
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
         blend_add ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO,
         PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
         blend_add ? PIPE_BLENDFACTOR_ONE : PIPE_BLENDFACTOR_ZERO),
   };
   agx_fs_epilog_apply_device_policy(chip, &key);
   return key;
}

static nir_shader *
build_epilog(const struct agx_fs_epilog_key *key, const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(0, &agx_nir_options, "%s", name);
   agx_nir_fs_epilog(&b, key);
   nir_validate_shader(b.shader, name);
   return b.shader;
}

int
main(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G, /* AGX2 legacy epilog */
      AGX_CHIP_G16G, /* AGX3B native epilog (M4) */
      AGX_CHIP_G17G, /* AGX3C native epilog (M5) */
      AGX_CHIP_G18G, /* AGX3D native epilog (M6) */
   };

   /* 1. R16G16B16A16_FLOAT (32-bit, blended and unblended): emits f2f16_rtz
    * when d3d_clamp_float_rt=1 and compiles cleanly across all generations.
    * On AGX3B/AGX3C (native f2f16_rtz), the RTZ narrowing replaces the RTNE
    * narrowing at zero extra instructions. */
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      for (unsigned blend = 0; blend < 2; ++blend) {
         unsigned instrs_off = 0, instrs_on = 0;
         struct agx_fs_epilog_key k_off = make_key(
            chip, PIPE_FORMAT_R16G16B16A16_FLOAT, true, blend, 1, false);
         nir_shader *s_off = build_epilog(&k_off, "f16_off");
         CHECK(count_alu(s_off, nir_op_f2f16_rtz, 16) == 0);
         CHECK(compile_epilog(s_off, chip, 1, &instrs_off));
         ralloc_free(s_off);

         struct agx_fs_epilog_key k_on = make_key(
            chip, PIPE_FORMAT_R16G16B16A16_FLOAT, true, blend, 1, true);
         nir_shader *s_on = build_epilog(&k_on, "f16_on");
         CHECK(count_alu(s_on, nir_op_f2f16_rtz, 16) == 1);
         CHECK(compile_epilog(s_on, chip, 1, &instrs_on));
         ralloc_free(s_on);

         if (chip == AGX_CHIP_G16G || chip == AGX_CHIP_G17G) {
            /* Unblended replaces the RTNE narrowing 1:1 (0 extra instrs);
             * blended keeps f2f16_rtz separate from fadd (<= +4 instrs for
             * 4 channels, vs software step-back/clamping). */
            if (!blend)
               CHECK(instrs_on == instrs_off);
            else
               CHECK(instrs_on <= instrs_off + 4);
         }
      }
   }

   /* 2. 4x MSAA blended R16G16B16A16_FLOAT compiles cleanly on AGX2 & AGX3B. */
   for (unsigned i = 0; i < 2; ++i) {
      struct agx_fs_epilog_key k = make_key(
         chips[i], PIPE_FORMAT_R16G16B16A16_FLOAT, true, true, 4, true);
      nir_shader *s = build_epilog(&k, "f16_msaa4");
      CHECK(count_alu(s, nir_op_f2f16_rtz, 16) >= 1);
      CHECK(compile_epilog(s, chips[i], 4, NULL));
      ralloc_free(s);
   }

   /* 3. 16-bit (fp16) blended FS output widens to fp32 before nir_lower_blend
    * so finite sums cannot overflow in fp16 arithmetic before f2f16_rtz. */
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i];
      struct agx_fs_epilog_key k_blend = make_key(
         chip, PIPE_FORMAT_R16G16B16A16_FLOAT, false, true, 1, true);
      nir_shader *s_blend = build_epilog(&k_blend, "f16_src16_blend");
      CHECK(count_alu(s_blend, nir_op_fadd, 32) > 0);
      CHECK(count_alu(s_blend, nir_op_fadd, 16) == 0);
      CHECK(count_alu(s_blend, nir_op_f2f16_rtz, 16) == 1);
      CHECK(compile_epilog(s_blend, chip, 1, NULL));
      ralloc_free(s_blend);

      /* Unblended 16-bit output into R16*_FLOAT needs no widening or rtz. */
      struct agx_fs_epilog_key k_noblend = make_key(
         chip, PIPE_FORMAT_R16G16B16A16_FLOAT, false, false, 1, true);
      nir_shader *s_noblend = build_epilog(&k_noblend, "f16_src16_noblend");
      CHECK(count_alu(s_noblend, nir_op_f2f16_rtz, 16) == 0);
      CHECK(compile_epilog(s_noblend, chip, 1, NULL));
      ralloc_free(s_noblend);
   }

   /* 4. R11G11B10_FLOAT: unspilled native epilogs (AGX3B/AGX3C/G18G) already
    * round RTZ without extra software clamps; AGX2 and spilled native RTs
    * clamp finite RGB. */
   {
      struct agx_fs_epilog_key k_g16 = make_key(
         AGX_CHIP_G16G, PIPE_FORMAT_R11G11B10_FLOAT, true, false, 1, true);
      nir_shader *s_g16 = build_epilog(&k_g16, "r11_g16g");
      CHECK(count_alu(s_g16, nir_op_fmin, 32) == 0);
      CHECK(compile_epilog(s_g16, AGX_CHIP_G16G, 1, NULL));
      ralloc_free(s_g16);

      struct agx_fs_epilog_key k_agx2 = make_key(
         AGX_CHIP_G13G, PIPE_FORMAT_R11G11B10_FLOAT, true, false, 1, true);
      nir_shader *s_agx2 = build_epilog(&k_agx2, "r11_agx2");
      CHECK(count_alu(s_agx2, nir_op_fmin, 32) > 0);
      CHECK(count_alu(s_agx2, nir_op_fmax, 32) > 0);
      CHECK(compile_epilog(s_agx2, AGX_CHIP_G13G, 1, NULL));
      ralloc_free(s_agx2);

      /* Spilled R11G11B10_FLOAT on native epilog (RT4 when max_sample_size_B=16
       * and RT0 occupies 16B) goes through PBE image store and must clamp. */
      struct agx_fs_epilog_key k_spill = make_key(
         AGX_CHIP_G16G, PIPE_FORMAT_R32G32B32A32_FLOAT, true, false, 1, true);
      k_spill.max_sample_size_B = 16;
      k_spill.link.loc_written = 0x3;
      k_spill.link.size_32 = 0x3;
      k_spill.remap[1] = 1;
      k_spill.rt_formats[1] = PIPE_FORMAT_R11G11B10_FLOAT;
      k_spill.blend.rt[1] = k_spill.blend.rt[0];
      nir_shader *s_spill = build_epilog(&k_spill, "r11_spilled");
      CHECK(count_alu(s_spill, nir_op_fmin, 32) > 0);
      CHECK(count_alu(s_spill, nir_op_fmax, 32) > 0);
      ralloc_free(s_spill);
   }

   /* 5. Non-float and fp32 formats stay untouched. */
   {
      struct agx_fs_epilog_key k_u8 = make_key(
         AGX_CHIP_G16G, PIPE_FORMAT_R8G8B8A8_UNORM, true, false, 1, true);
      nir_shader *s_u8 = build_epilog(&k_u8, "u8_on");
      CHECK(count_alu(s_u8, nir_op_f2f16_rtz, 16) == 0);
      ralloc_free(s_u8);

      struct agx_fs_epilog_key k_f32 = make_key(
         AGX_CHIP_G16G, PIPE_FORMAT_R32G32B32A32_FLOAT, true, true, 1, true);
      nir_shader *s_f32 = build_epilog(&k_f32, "f32_on");
      CHECK(count_alu(s_f32, nir_op_f2f16_rtz, 16) == 0);
      CHECK(count_alu(s_f32, nir_op_fmin, 32) == 0);
      ralloc_free(s_f32);
   }

   printf("test-d3d-float-rt-rtz: OK\n");
   return 0;
}
