/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * find_lsb on AGX3B. NIR lowers it to ufind_msb(x & -x) (lower_find_lsb), and
 * AGX3B emulates a general ufind_msb with a five-step smear and a popcount.
 * The isolated bit needs neither: popcount(b - 1), with b - 1 itself as the
 * -1 result for b == 0. The shader copies one loaded word, or its find_lsb;
 * the difference is what find_lsb costs.
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

nir_shader *
build(bool find_lsb)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "find_lsb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *dst = agx_test_load_preamble(&b, 1, 64, 4);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *offs = nir_u2u64(&b, nir_imul_imm(&b, gid, 4));
   nir_def *x = nir_load_global(&b, 1, 32, nir_iadd(&b, src, offs));
   nir_def *v = find_lsb ? nir_find_lsb(&b, x) : x;
   nir_intrinsic_instr *st = nir_store_global(&b, v, nir_iadd(&b, dst, offs));
   nir_intrinsic_set_align(st, 4, 0);
   return b.shader;
}

unsigned
instrs(agx_chip chip, bool find_lsb)
{
   nir_shader *nir = build(find_lsb);
   agx_preprocess_nir(nir);

   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = chip;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   unsigned n = part.info.stats.instrs;
   free(part.binary);
   ralloc_free(nir);
   return n;
}

TEST(AGX3FindLsb, IsolatedBitSkipsTheSmear)
{
   for (agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      const unsigned base = instrs(chip, false);
      const unsigned lsb = instrs(chip, true);
      /* ineg, iand, iadd, popcount, icmpsel (plus a move in this tiny shader);
       * the smear form costs 14. */
      EXPECT_LT(lsb, base + 10) << "chip " << chip;
   }
}

} // namespace
